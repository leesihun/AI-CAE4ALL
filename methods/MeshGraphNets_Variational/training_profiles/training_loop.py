import os
import shutil
import contextlib
import time

import tqdm
import torch
import numpy as np
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from training_profiles.amp import build_grad_scaler, resolve_amp_dtype
from general_modules.mesh_utils_fast import (
    save_inference_results_fast,
    render_plot_data,
    edges_to_triangles_gpu,
    edges_to_triangles_optimized,
)
from model.conditional_prior import (
    analytical_prior_kl_loss,
    mixture_nll,
    sample_from_mixture,
)
from general_modules.time_integration import resolve_rollout_window
from model.latent import Latent, latent_parts, lmap, select_draw
from training_profiles.ar_rollout import (
    RolloutContext,
    ar_rt_enabled,
    describe_ar_rt,
    rollout_loss,
)


def _progress_disabled():
    """Draw progress bars on rank 0 only.

    Under DDP every rank would otherwise paint its own bar on the shared
    stderr, and those frames interleave with (and glue onto) the rank-0 epoch
    lines that the Studio's metrics parser reads.
    """
    dist = torch.distributed
    return dist.is_available() and dist.is_initialized() and dist.get_rank() != 0


def _unwrap_for_submodule(model):
    """Return the underlying MeshGraphNets module, peeling DDP / EMA / compile wrappers.

    The joint GNN E2E objective needs access to `model.prior` (a submodule on
    `MeshGraphNets`). DDP wraps it under `.module`; AveragedModel under `.module`;
    `torch.compile` under `._orig_mod`. Try each.
    """
    m = model
    for attr in ('module', '_orig_mod'):
        inner = getattr(m, attr, None)
        if inner is not None:
            m = inner
    return m


class _EmaModel(AveragedModel):
    """AveragedModel whose EMA update never syncs with the GPU.

    torch's update_parameters hands `n_averaged.to(device)` to multi_avg_fn; with
    the counter kept on the CPU (setup.py) that is a pageable host->device copy,
    which blocks until the queue drains, once per step. The EMA fn ignores the
    count, so it gets the CPU tensor. Same math otherwise (copy on the first
    update, foreach lerp per device/dtype group after, buffers copied)."""

    def update_parameters(self, model):
        from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype
        if self.multi_avg_fn is None:
            return super().update_parameters(model)
        mine = list(self.module.parameters()) + (list(self.module.buffers()) if self.use_buffers else [])
        theirs = list(model.parameters()) + (list(model.buffers()) if self.use_buffers else [])
        mine = [p.detach() for p in mine]
        theirs = [q.detach().to(p.device) for p, q in zip(mine, theirs)]
        if self.n_averaged == 0:
            for p, q in zip(mine, theirs):
                p.copy_(q)
        else:
            grouped = _group_tensors_by_device_and_dtype([mine, theirs])
            for (_device, _), ([ps, qs], _) in grouped.items():
                self.multi_avg_fn(ps, qs, self.n_averaged)
        if not self.use_buffers:
            for b_swa, b_model in zip(self.module.buffers(), model.buffers()):
                b_swa.detach().copy_(b_model.detach().to(b_swa.device))
        self.n_averaged += 1


def build_ema_model(model, config):
    """Create an EMA shadow model if use_ema is enabled.

    Returns the AveragedModel or None if EMA is disabled.
    The source model should be the raw nn.Module (before torch.compile or DDP wrapping).
    """
    if not config.get('use_ema', False):
        return None
    decay = float(config.get('ema_decay', 0.999))
    ema_model = _EmaModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay=decay))
    # Disable gradients on shadow parameters
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


def _build_loss_weights(config, device):
    """Build per-feature loss weights normalized to sum to 1 (weighted mean)."""
    loss_weights = config.get('feature_loss_weights', None)
    if loss_weights is not None:
        if not isinstance(loss_weights, list):
            loss_weights = [loss_weights]
        loss_weights = torch.tensor(loss_weights, dtype=torch.float32, device=device)
        loss_weights = loss_weights / loss_weights.sum()
    return loss_weights


def _per_node_loss(errors, loss_weights):
    """Reduce feature errors to one scalar per node (mean over features)."""
    if loss_weights is not None:
        return torch.sum(errors * loss_weights, dim=-1)
    return torch.mean(errors, dim=-1)


def _loss_from_errors(errors, loss_weights, sync=True):
    """Return mean loss used for backprop plus exact aggregation stats.

    sync=False returns the sum as a detached GPU scalar instead of a float: the
    training step must not wait on the GPU before it has queued the backward.
    """
    per_node = _per_node_loss(errors, loss_weights)
    loss_sum = per_node.sum()
    loss_count = per_node.numel()
    return loss_sum / loss_count, (loss_sum.item() if sync else loss_sum.detach()), loss_count


def _recon_errors(predicted, target, recon_loss='huber'):
    """Element-wise reconstruction errors. 'mse' (squared error) penalizes large,
    extreme-node errors far more than Huber(delta=1), which caps them — important
    for reproducing the warpage amplitude (peak-to-valley), an extreme-value
    statistic Huber systematically smooths. Default 'huber' keeps old behavior."""
    if str(recon_loss).lower().strip() == 'mse':
        return (predicted - target).pow(2)
    return torch.nn.functional.huber_loss(predicted, target, reduction='none', delta=1.0)


def _crps_from_samples(samples, target):
    """Fair (unbiased) CRPS estimator, per element.

    CRPS is the standard proper scoring rule for a probabilistic forecast scored
    against a single observation: it is minimized exactly when the generated
    distribution equals the true one, penalizing both a wrong mean AND wrong
    spread (too narrow OR too wide). This makes it the right validation metric
    for spread modeling, where recon-only metrics reward mean collapse.

        CRPS ≈ mean_s |x_s - y|  −  1/(2 S (S-1)) Σ_s Σ_j |x_s - x_j|

    The second (fair) normalization removes the finite-sample bias of the naive
    1/(2 S²) form, which otherwise rewards under-dispersion at small S.

    samples: [S, N, F] prior-sampled predictions. target: [N, F]. Returns [N, F].
    Uses absolute (L1) distance by definition, independent of `recon_loss`.

    Both terms accumulate pair-by-pair into an [N, F] buffer. The vectorized form
    (`samples.unsqueeze(0) - samples.unsqueeze(1)`) materializes [S, S, N, F] --
    at S=8 with a 16-graph validation batch of 50k-node meshes that is ~600 MB
    per intermediate, the largest single allocation anywhere in the run, and it
    lands on rank 0 only. S(S-1)/2 elementwise kernels cost nothing next to N.
    Summation order differs from the vectorized form, so values can move by
    float-rounding epsilon; the estimator is unchanged.
    """
    S = samples.shape[0]
    accuracy = torch.zeros_like(target)  # [N, F]
    for i in range(S):
        accuracy += (samples[i] - target).abs()
    accuracy /= S
    if S < 2:
        return accuracy
    # Σ over unordered pairs; the ordered double sum of the formula is exactly
    # twice this, so 1/(2 S (S-1)) becomes 1/(S (S-1)).
    spread = torch.zeros_like(accuracy)
    for i in range(S - 1):
        for j in range(i + 1, S):
            spread += (samples[i] - samples[j]).abs()
    return accuracy - spread / (S * (S - 1))


NOISE_LOSSES = ('crps', 'energy')


def _energy_score_from_samples(samples, target, batch, num_graphs, loss_weights=None, eps=1e-12):
    """Fair energy score of S draws, one value per graph.

    The multivariate proper scoring rule that the CRPS is the 1-D case of. The
    whole output field of a graph (all nodes x features) is ONE vector, so the
    score sees how the draws co-vary across nodes; the per-node CRPS is a sum
    of marginal scores and is blind to that joint structure.

        ES = mean_s d(x_s, y)  -  1/(2 S (S-1)) Σ_s Σ_j d(x_s, x_j)
        d(a, b) = sqrt( mean over the graph's nodes of Σ_f w_f (a - b)_f² )

    d is the Euclidean norm of the field difference divided by sqrt(n_nodes)
    (a constant per graph, so the score stays proper), with the same feature
    weights as every other loss: a 20k-node and a 100k-node graph then score
    on one scale. `eps` sits under the square root because two identical
    draws would otherwise give a 0/0 gradient.

    samples: [S, N, F]. target: [N, F]. batch: [N] graph index. Returns
    [num_graphs]. Pairs accumulate one by one, as in `_crps_from_samples`.
    """
    S = samples.shape[0]
    counts = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(target.dtype)

    def dist(a, b):
        sq = _per_node_loss((a - b).pow(2), loss_weights)                      # [N]
        per_graph = torch.zeros(num_graphs, dtype=sq.dtype, device=sq.device)
        return (per_graph.index_add_(0, batch, sq) / counts + eps).sqrt()     # [G]

    accuracy = dist(samples[0], target)
    for i in range(1, S):
        accuracy = accuracy + dist(samples[i], target)
    accuracy = accuracy / S
    if S < 2:
        return accuracy
    spread = torch.zeros_like(accuracy)
    for i in range(S - 1):
        for j in range(i + 1, S):
            spread = spread + dist(samples[i], samples[j])
    return accuracy - spread / (S * (S - 1))


def _mem_gb():
    """(peak allocated, reserved) in GB — the two numbers that explain an OOM.

    `memory_allocated()` sampled between batches reads near-zero: the optimizer
    step has already released the graph, so it reports the gap between batches
    rather than the footprint. The peak is what has to fit; `reserved` is the
    pool the allocator holds and roughly what nvidia-smi shows. A reserved that
    sits far above peak means fragmentation; a peak that keeps climbing across
    epochs means reshuffling is still finding heavier batches.
    """
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (torch.cuda.max_memory_allocated() / 1e9,
            torch.cuda.memory_reserved() / 1e9)


def _mem_str():
    peak, reserved = _mem_gb()
    return f'{peak:.1f}/{reserved:.1f}GB'


def _delta_stats(dataloader, device):
    """Fetch (delta_mean, delta_std) tensors from the loader's dataset (handles a
    Subset wrapper). Returns (None, None) if unavailable — used to denormalize
    predictions for the generated-amplitude tail metric."""
    ds = getattr(dataloader, 'dataset', None)
    for obj in (ds, getattr(ds, 'dataset', None)):
        dm = getattr(obj, 'delta_mean', None)
        st = getattr(obj, 'delta_std', None)
        if dm is not None and st is not None:
            return (torch.as_tensor(dm, dtype=torch.float32, device=device),
                    torch.as_tensor(st, dtype=torch.float32, device=device))
    return None, None



class _ObjectiveTerms:
    """Resolved weights and switches for one epoch's objective.

    Lifted out of the batch loop so the same composition serves both the
    one-step (AR-OT) path and each step of an AR-RT unroll -- the objective is
    defined once, and the time-integration scheme only decides how many times
    it is evaluated.
    """

    def __init__(self, config, inner_model, use_amp, amp_dtype, loss_weights, epoch=0):
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.loss_weights = loss_weights
        self.recon_loss_kind = config.get('recon_loss', 'huber')

        self.use_vae = config.get('use_vae', False)
        self.alpha_recon = float(config.get('alpha_recon', 1.0))
        # Latent regularizer: 'mmd' pins the AGGREGATE posterior to N(0,I)
        # (weight lambda_mmd); 'kl' is the per-sample KL(q(z|y) || N(0,I)) of a
        # beta-VAE, as a per-coordinate mean (weight kl_weight).
        self.latent_reg, self.reg_weight = latent_reg_weight(config)
        # beta_aux weights a peak-to-valley loss on the DECODED field
        # (MeshGraphNets._pv_loss), replacing the z-readout head that regressed
        # per-graph [mean, std]. Prediction and target are the same
        # representation, so the comparison is self-consistent either way. In the
        # STATIC case that representation IS the field (mesh_dataset sets
        # target_delta = y_raw), so the term optimises exactly the warpage
        # peak-to-valley the report scores. For T > 1 it optimises the step
        # INCREMENT's peak-to-valley -- a coherent objective, but no longer the
        # scored statistic, so say so rather than refuse.
        self.beta_aux = float(config.get('beta_aux', 1.0))
        n_steps = int(config.get('num_timesteps', 1) or 1)
        if self.beta_aux > 0.0 and n_steps > 1:
            print(f'  [pv] num_timesteps={n_steps}: graph.y is a step delta, so '
                  f'beta_aux optimises the INCREMENT peak-to-valley, not the '
                  f'field peak-to-valley the warpage report scores.')
        prior_type = str(config.get('prior_type', '')).lower().strip()
        self.inner_model = inner_model
        self.has_gnn_prior = (
            self.use_vae and prior_type == 'gnn_e2e'
            and getattr(inner_model, 'prior', None) is not None
        )
        prior_family = getattr(getattr(inner_model, 'prior', None), 'family', 'gmm')
        self.prior_loss_weight = float(config.get('prior_nll_weight', 1.0)) if self.has_gnn_prior else 0.0
        # How much of the prior's flow-matching gradient reaches the ENCODER.
        # 0.0 (default) = the historical one-way coupling: q is detached, the
        # prior chases a posterior that never moves toward it, and the CVAE rate
        # term KL(q(z|y,g) || p(z|g)) is simply absent from the objective.
        # 1.0 = full end-to-end, restoring that rate term.
        #
        # Opening it adds a pressure on q to be PREDICTABLE FROM g. MMD is not a
        # sufficient guard: it pins the AGGREGATE q(z) to N(0,I), which a
        # deterministic z = h(g) satisfies perfectly. What actually keeps y in z
        # is the reconstruction term and beta_aux (an explicit I(z;y) floor), so
        # beta_aux must stay > 0 whenever this is > 0.
        self.prior_grad_to_encoder = float(config.get('prior_grad_to_encoder', 0.0))
        self.prior_kl_reg_weight = (
            float(config.get('prior_kl_reg_weight', 0.02))
            if (self.has_gnn_prior and prior_family == 'gmm') else 0.0
        )
        self.compute_prior_path = self.has_gnn_prior and (
            self.prior_loss_weight > 0.0 or self.prior_kl_reg_weight > 0.0
        )
        # zg_anchor_weight: per-sample KL of the z_g posterior to the snapshot
        # taken when local_warmup_epochs ended (set_zg_anchor). Before that
        # snapshot exists the term is off.
        self.zg_anchor = getattr(inner_model, 'zg_anchor', None)
        self.zg_anchor_weight = (float(config.get('zg_anchor_weight', 0.0) or 0.0)
                                 if self.zg_anchor is not None else 0.0)
        self.num_timesteps = n_steps
        self.zg_anchor_sum = 0.0
        self.zg_anchor_count = 0
        # stochastic_mode noise: K forwards with independent z ~ N(0, I) per
        # batch, trained with the fair CRPS of the K draws against the one
        # target (engression / FGN). No regularizer, no aux, no prior.
        # noise_loss energy scores each graph's whole field as one vector
        # (fair energy score) instead of node by node.
        self.noise_mode = bool(getattr(inner_model, 'noise_mode', False))
        self.noise_draws = int(config.get('noise_draws', 4) or 4)
        if self.noise_mode and self.noise_draws < 2:
            raise ValueError('noise_draws must be >= 2: the CRPS spread term needs two draws')
        self.noise_loss = str(config.get('noise_loss', 'crps')).lower().strip()
        if self.noise_mode and self.noise_loss not in NOISE_LOSSES:
            raise ValueError(f"noise_loss must be one of {NOISE_LOSSES}, got '{self.noise_loss}'")


def _anchor_keys(graph, num_timesteps):
    """One integer per graph naming its training sample (and time step)."""
    keys = graph.sample_id.view(-1).long()
    t = getattr(graph, 'time_idx', None)
    if t is not None and num_timesteps > 1:
        keys = keys * int(num_timesteps) + t.view(-1).long()
    return keys


@torch.no_grad()
def snapshot_zg_posterior(model, dataloader, device, config):
    """The z_g posterior (mu, logvar) of every training sample, in eval mode.

    Taken once, when local_warmup_epochs ends: during the warmup the processor
    read z_g alone, so this posterior is one the decoder uses. zg_anchor_weight
    then keeps each sample's z_g near it while z_l comes in (TS-DSAE's second
    stage). Returns (sorted keys, mu, logvar) on `device`.
    """
    bare = _bare(model)
    inner = bare.model
    n_steps = int(config.get('num_timesteps', 1) or 1)
    was_training = bare.training
    bare.eval()
    keys, mus, lvs = [], [], []
    for g in dataloader:
        g = _move_graph_to_device(g, device, config)
        _, mu, lv = inner.posterior(g)
        keys.append(_anchor_keys(g, n_steps))
        mus.append(mu.g.float())
        lvs.append(lv.g.float())
    if was_training:
        bare.train()
    keys, order = torch.sort(torch.cat(keys))
    mu, lv = torch.cat(mus)[order], torch.cat(lvs)[order]
    first = torch.ones_like(keys, dtype=torch.bool)
    first[1:] = keys[1:] != keys[:-1]
    keys, mu, lv = keys[first], mu[first], lv[first]
    print(f"\n  [zg-anchor] z_g posterior of {keys.numel()} training samples kept: "
          f"sd(mu) {float(mu.std()):.4f}, mean sigma {float((0.5 * lv).exp().mean()):.4f}")
    return keys, mu, lv


def set_zg_anchor(model, anchor):
    """Attach (or with None, drop) the z_g snapshot the anchor term reads."""
    bare = _bare(model)
    if anchor is not None:
        device = next(bare.parameters()).device
        anchor = tuple(t.to(device) for t in anchor)
    bare.zg_anchor = anchor


def _zg_anchor_kl(graph, mu, logvar, terms):
    """Mean over graphs and coordinates of KL(q(z_g | y) || q_snapshot(z_g | y))."""
    keys_s, mu_s, lv_s = terms.zg_anchor
    keys = _anchor_keys(graph, terms.num_timesteps)
    idx = torch.searchsorted(keys_s, keys).clamp(max=keys_s.numel() - 1)
    hit = (keys_s[idx] == keys).to(torch.float32)
    mu, lv = mu.float(), logvar.float()
    m_s, l_s = mu_s[idx], lv_s[idx]
    kl = 0.5 * (l_s - lv + (lv.exp() + (mu - m_s).pow(2)) / l_s.exp() - 1.0)
    per_graph = kl.flatten(1).mean(1) * hit
    return per_graph.sum() / hit.sum().clamp(min=1.0)


def latent_reg_weight(config):
    """(latent_reg, its weight): ('mmd', lambda_mmd) or ('kl', kl_weight)."""
    reg = str(config.get('latent_reg', 'mmd')).lower().strip()
    if reg == 'kl':
        return reg, float(config.get('kl_weight', 1e-3))
    return reg, float(config.get('lambda_mmd', 1.0))


def _reg_term(vae_losses, latent_reg):
    """The active latent regularizer out of the model's losses dict."""
    if latent_reg == 'kl':
        return vae_losses.get('kl', vae_losses['mmd'])
    return vae_losses['mmd']


def _cat_latents(chunks):
    """torch.cat over batches, part-wise for Latent (z_g rows and z_l rows apart)."""
    if isinstance(chunks[0], Latent):
        return Latent(*(None if parts[0] is None else torch.cat(parts)
                        for parts in zip(*chunks)))
    return torch.cat(chunks)


def _reparam(mu, logvar):
    """mu + sigma * eps, part-wise."""
    return lmap(lambda m, lv: m + torch.exp(0.5 * lv) * torch.randn_like(m), mu, logvar)


def _compose_loss(model, graph, terms):
    """Evaluate the full objective on one forward pass.

    Returns `(prediction, loss, recon_sum, reg, aux, kl_anchor, prior_loss)` --
    all tensors, so an AR-RT step can be gradient-checkpointed wholesale. `reg`
    is the active latent regularizer (MMD or per-sample KL).
    """
    if terms.noise_mode:
        return _compose_noise_loss(model, graph, terms)
    with torch.amp.autocast('cuda', dtype=terms.amp_dtype, enabled=terms.use_amp):
        predicted_acc, target_acc, vae_losses, aux_loss_val, prior_outputs = model(
            graph, compute_prior_path=terms.compute_prior_path,
        )
        reg_loss_val = _reg_term(vae_losses, terms.latent_reg)

    # KL anchor for the gmm prior family. Computed in fp32 outside the autocast
    # region because analytical_prior_kl_loss does exp(log_var_k) and 1/var_k
    # which underflow in bfloat16. .detach() on mu, logvar so the encoder isn't
    # dragged by the anchor -- only the prior is constrained.
    kl_anchor_val = torch.zeros((), device=predicted_acc.device, dtype=torch.float32)
    if (prior_outputs is not None
            and prior_outputs.get('prior_params') is not None
            and terms.prior_kl_reg_weight > 0.0
            and vae_losses.get('mu') is not None):
        kl_anchor_val = analytical_prior_kl_loss(
            {k: v.float() for k, v in prior_outputs['prior_params'].items()},
            vae_losses['mu'].detach().float(),
            vae_losses['logvar'].detach().float(),
        )

    # Prior density-matching loss on a FRESH posterior sample (fp32).
    # Resampling z ~ q(z|y) every step makes the target the smoothed posterior
    # cloud rather than a fixed set of points. Gradient always reaches the prior
    # (for fm also its trunk, via the pooled conditioning vector); it reaches the
    # ENCODER too when prior_grad_to_encoder > 0, which is what turns this from a
    # one-way "prior chases q" regression into the CVAE rate term.
    prior_loss_val = torch.zeros((), device=predicted_acc.device, dtype=torch.float32)
    if (prior_outputs is not None
            and terms.prior_loss_weight > 0.0
            and vae_losses.get('mu') is not None):
        # Part-wise (lmap) so a Latent(z_g, z_l) posterior goes through the
        # same steps as the plain global tensor.
        mu_q = lmap(lambda t: t.float(), vae_losses['mu'])
        logvar_q = lmap(lambda t: t.float(), vae_losses['logvar'])
        g_enc = terms.prior_grad_to_encoder
        if g_enc <= 0.0:
            mu_q, logvar_q = lmap(torch.Tensor.detach, mu_q), lmap(torch.Tensor.detach, logvar_q)
        elif g_enc != 1.0:
            # Straight-through gradient scaling: the forward value is unchanged,
            # the backward pass through the encoder is multiplied by g_enc. Lets
            # the coupling be annealed or held weak without touching the loss.
            scale = lambda t: g_enc * t + (1.0 - g_enc) * t.detach()  # noqa: E731
            mu_q, logvar_q = lmap(scale, mu_q), lmap(scale, logvar_q)
        z_fresh = _reparam(mu_q, logvar_q)
        if prior_outputs.get('pooled') is not None:
            prior_loss_val = terms.inner_model.prior.fm_loss(
                prior_outputs['pooled'], z_fresh,
                target_mu=mu_q, target_logvar=logvar_q,
            )
        else:
            prior_loss_val = mixture_nll(
                {k: v.float() for k, v in prior_outputs['prior_params'].items()},
                z_fresh,
            )

    with torch.amp.autocast('cuda', dtype=terms.amp_dtype, enabled=terms.use_amp):
        errors = _recon_errors(predicted_acc, target_acc, terms.recon_loss_kind)
        recon_loss, batch_loss_sum, _ = _loss_from_errors(errors, terms.loss_weights, sync=False)
        if terms.use_vae:
            loss = (terms.alpha_recon * recon_loss
                    + terms.reg_weight * reg_loss_val
                    + terms.beta_aux * aux_loss_val)
            # Joint GNN E2E prior contribution: density matching (mixture NLL or
            # flow-matching MSE; + small KL anchor for gmm).
            if prior_outputs is not None and terms.prior_kl_reg_weight > 0.0:
                loss = loss + terms.prior_kl_reg_weight * kl_anchor_val
            if prior_outputs is not None and terms.prior_loss_weight > 0.0:
                loss = loss + terms.prior_loss_weight * prior_loss_val
            if terms.zg_anchor_weight > 0.0 and vae_losses.get('mu') is not None:
                anchor_val = _zg_anchor_kl(graph, vae_losses['mu'].g,
                                           vae_losses['logvar'].g, terms)
                loss = loss + terms.zg_anchor_weight * anchor_val
                terms.zg_anchor_sum = terms.zg_anchor_sum + anchor_val.detach()
                terms.zg_anchor_count += 1
        else:
            loss = recon_loss

    aux_tensor = torch.as_tensor(aux_loss_val, device=predicted_acc.device, dtype=torch.float32)
    return (predicted_acc, loss, batch_loss_sum,
            reg_loss_val, aux_tensor, kl_anchor_val, prior_loss_val)


def _compose_noise_loss(model, graph, terms):
    """stochastic_mode noise: the fair CRPS of K draws, z ~ N(0, I) each
    (noise_loss crps), or their fair energy score per graph (noise_loss energy).

    Only the first forward applies std_noise: it adds the input noise to
    graph.x / graph.y IN PLACE, so the other K-1 forwards then see the same
    noised input and target, which the CRPS needs (K draws of one conditional).
    Same return contract as _compose_loss; `prediction` is the first draw (an
    AR-RT unroll advances on it), `recon_sum` is the CRPS sum, and the
    regularizer, aux and prior terms are zeros. With the energy score
    `recon_sum` is the batch-mean score times the node count, so the caller's
    sum / node-count is that mean.
    """
    preds = []
    with torch.amp.autocast('cuda', dtype=terms.amp_dtype, enabled=terms.use_amp):
        for k in range(terms.noise_draws):
            pred, target, _, _, _ = model(graph, add_noise=(None if k == 0 else False))
            preds.append(pred)
    if terms.noise_loss == 'energy':
        target = target.float()
        batch = getattr(graph, 'batch', None)
        if batch is None:
            batch = torch.zeros(target.shape[0], dtype=torch.long, device=target.device)
        num_graphs = int(getattr(graph, 'num_graphs', 0) or (int(batch.max().item()) + 1))
        score = _energy_score_from_samples(torch.stack([p.float() for p in preds]), target,
                                           batch, num_graphs, terms.loss_weights)
        loss = score.mean()
        zero = torch.zeros((), device=loss.device, dtype=torch.float32)
        return preds[0], loss, loss.detach() * target.shape[0], zero, zero, zero, zero
    crps = _crps_from_samples(torch.stack([p.float() for p in preds]), target.float())
    loss, crps_sum, _ = _loss_from_errors(crps, terms.loss_weights, sync=False)
    zero = torch.zeros((), device=crps.device, dtype=torch.float32)
    return preds[0], loss, crps_sum, zero, zero, zero, zero


def _noise_loss_name(config):
    energy = str(config.get('noise_loss', 'crps')).lower().strip() == 'energy'
    return 'fair energy score per graph' if energy else 'fair CRPS'


def _build_rollout_context(config, device):
    """Return an AR-RT context, or None when the run is AR-OT."""
    return RolloutContext(config, device) if ar_rt_enabled(config) else None


def _objective_for_batch(model, graph, terms, rollout_ctx, training=True):
    """Apply the objective under whichever time-integration scheme is active.

    Returns `(loss, recon_sum, recon_count, reg, aux, kl_anchor, prior_loss)`.
    Under AR-RT every returned term is the trajectory average of the per-step
    term, so downstream logging and gradient scaling are unchanged.
    """
    if rollout_ctx is None:
        prediction, loss, recon_sum, reg, aux, kl_anchor, prior_loss = _compose_loss(
            model, graph, terms
        )
        return loss, recon_sum, prediction.shape[0], reg, aux, kl_anchor, prior_loss

    loss, _, recon_sum, recon_count, extras = rollout_loss(
        model, graph, rollout_ctx,
        lambda g: _compose_loss(model, g, terms),
        training=training,
    )
    return (loss, recon_sum, recon_count, *extras)


def _move_graph_to_device(graph, device, config):
    non_blocking = bool(config.get('_pin_memory', False)) and getattr(device, 'type', None) == 'cuda'
    return graph.to(device, non_blocking=non_blocking)


def _accum_window_size(batch_idx, total_batches, actual_accum):
    """Return the number of batches in the current accumulation window."""
    window_start = (batch_idx // actual_accum) * actual_accum
    window_end = min(window_start + actual_accum, total_batches)
    return window_end - window_start


def log_training_config(config):
    """Log per-feature loss weights and multiscale architecture to stdout."""
    loss_weights_cfg = config.get('feature_loss_weights', None)
    if loss_weights_cfg is not None:
        if not isinstance(loss_weights_cfg, list):
            loss_weights_cfg = [loss_weights_cfg]
        w = torch.tensor(loss_weights_cfg, dtype=torch.float32)
        w_normalized = (w / w.sum()).tolist()
        print(f"Per-feature loss weights (raw):         {loss_weights_cfg}")
        print(f"Per-feature loss weights (normalized):  {[f'{v:.4f}' for v in w_normalized]}")
    else:
        print("Per-feature loss weights: equal (default)")

    if ar_rt_enabled(config):
        print(describe_ar_rt(resolve_rollout_window(config, int(config.get('num_timesteps', 1)))))
    else:
        print("Time integration: AR-OT (one-step / teacher-forced training)")

    if (config.get('use_vae', False)
            and str(config.get('stochastic_mode', 'vae')).lower().strip() == 'noise'):
        print(f"Noise latent: ENABLED (latent_type={config.get('latent_type', 'global')}, "
              f"z_dim={config.get('vae_latent_dim', 32)}, z ~ N(0, I) in training and "
              f"inference, loss = {_noise_loss_name(config)} of "
              f"noise_draws={config.get('noise_draws', 4)} "
              f"draws; no posterior encoder, no prior)")
    elif config.get('use_vae', False):
        z_dim   = config.get('vae_latent_dim', 32)
        mp_enc  = config.get('vae_encoder_mp_layers', 5)
        reg, w  = latent_reg_weight(config)
        b_aux   = config.get('beta_aux', 1.0)
        alpha   = config.get('alpha_recon', 1.0)
        w_name  = 'kl_weight' if reg == 'kl' else 'lambda_mmd'
        print(f"VAE ({reg.upper()}): ENABLED (latent_type={config.get('latent_type', 'global')}, "
              f"z_dim={z_dim}, vae_encoder_mp_layers={mp_enc}, "
              f"{w_name}={w}, beta_aux={b_aux}, alpha_recon={alpha})")
        if str(config.get('prior_type', '')).lower().strip() == 'gnn_e2e':
            p_family = str(config.get('prior_family', 'fm')).lower().strip()
            p_w = config.get('prior_nll_weight', 1.0)
            if p_family == 'gmm':
                p_kl = config.get('prior_kl_reg_weight', 0.02)
                print(f"Prior (gnn_e2e, family=gmm): nll_weight={p_w} kl_anchor={p_kl}")
            elif str(config.get('latent_type', 'global')).lower().strip() != 'global':
                arch = str(config.get('prior_arch', 'gnn')).lower().strip()
                print(f"Prior (coarse FM): fm_weight={p_w} arch={arch} "
                      f"trunk={config.get('prior_trunk', 'fine')} "
                      f"blocks={config.get('prior_fm_blocks', 4)} "
                      + (f"heads={config.get('prior_tf_heads', 4)} " if arch == 'transformer' else "")
                      + f"velocity_hidden={config.get('prior_velocity_hidden_dim', config.get('prior_hidden_dim'))} "
                      f"param={config.get('prior_param', 'velocity')} "
                      f"fm_draws={config.get('prior_fm_draws', 1)} "
                      f"cond_noise={config.get('prior_cond_noise', 0.0)} "
                      + (f"tf_dropout={config.get('prior_tf_dropout', 0.0)} "
                         if arch == 'transformer' else "")
                      + f"local_inject={config.get('local_inject', 'all')} "
                      f"local_dropout={config.get('local_dropout', 0.0)} "
                      + (f"local_warmup={config.get('local_warmup_epochs')} "
                         f"zg_anchor={config.get('zg_anchor_weight', 0.0)} "
                         if int(config.get('local_warmup_epochs', 0) or 0) > 0 else "")
                      + f"solver={config.get('prior_fm_solver', 'heun')} "
                      f"steps={config.get('prior_fm_steps', 20)} "
                      f"time_power={config.get('prior_fm_time_power', 1.0)}")
            else:
                print(f"Prior (gnn_e2e, family=fm): fm_weight={p_w} "
                      f"velocity={config.get('prior_fm_velocity_arch', 'mlp')} "
                      f"velocity_hidden={config.get('prior_velocity_hidden_dim', config.get('prior_hidden_dim'))} "
                      f"moments={config.get('prior_fm_moments', False)} "
                      f"solver={config.get('prior_fm_solver', 'heun')} "
                      f"steps={config.get('prior_fm_steps', 20)} "
                      f"time_power={config.get('prior_fm_time_power', 1.0)}")
    else:
        print("VAE: disabled")

    if config.get('use_multiscale', False):
        _L = int(config.get('multiscale_levels', 1))
        _mp = config.get('mp_per_level', [])
        if not isinstance(_mp, list):
            _mp = [int(_mp)]
        print(f"Multi-Scale: ENABLED (V-cycle, {_L} coarsening levels, {sum(int(x) for x in _mp)} total GnBlocks)")
        for i in range(_L):
            print(f"  Level {i} pre:  {_mp[i]} blocks")
        print(f"  Coarsest:    {_mp[_L]} blocks")
        for i in range(_L - 1, -1, -1):
            print(f"  Level {i} post: {_mp[2 * _L - i]} blocks")
        print(f"  [message_passing_num is IGNORED when use_multiscale=True]")
    else:
        print(f"Multi-Scale: disabled (flat GNN, message_passing_num={config.get('message_passing_num')})")


def _bare(model):
    """The MeshGraphNets module under a torch.compile or DDP wrapper."""
    m = getattr(model, '_orig_mod', model)
    return getattr(m, 'module', m)


def _dist_world():
    """World size of an initialized process group, else 1 (single-process runs)."""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def _allreduce_mean_grads(params):
    """Average .grad over ranks in one flat collective (missing grads count as zero).

    The prior-only tail steps the bare prior, outside the DDP wrapper, so the
    reducer hooks never fire there; without this the ranks' priors drift apart.
    """
    import torch.distributed as dist
    params = [p for p in params if p.requires_grad]
    if not params:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    flat = torch._utils._flatten_dense_tensors([p.grad for p in params])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    for p, g in zip(params, torch._utils._unflatten_dense_tensors(flat, [p.grad for p in params])):
        p.grad.copy_(g)


@torch.no_grad()
def freeze_for_prior_fit(model, ema_model, dataloader, device, config, remaining_epochs,
                         fit_standardization=True):
    """Switch a joint run into its prior-only tail. Returns (optimizer, scheduler).

    Three things happen, and they are one intervention:

      1. Every simulator parameter (encoder, processor, decoder, posterior
         encoder) is frozen. From here the posterior q(z | y, g) stops moving,
         so the prior fits a FIXED target instead of chasing one that drifts
         under reconstruction gradients for the whole run.

      2. z_shift / z_scale (zl_shift / zl_scale for a coarse-node latent)
         are fitted from the frozen posterior over the
         training set. MMD pins the AGGREGATE q(z) to N(0,I); with many
         realizations of a few parts that aggregate is a mixture, and unit total
         variance is compatible with every per-part cloud -- what the prior must
         hit -- being far smaller and off-origin. The velocity net now regresses
         a unit-scale target and sample_n undoes the transform, so nothing
         downstream changes units.

      3. A fresh optimizer and cosine schedule over ONLY the prior's parameters
         and ONLY the remaining epochs. The joint run's cosine is near its floor
         by the time the tail begins; inheriting it would fit the prior at a
         dying learning rate.

    The EMA shadow does not track buffers (AveragedModel default), so the
    fitted standardization is copied into it explicitly -- rollout loads EMA
    weights, and a prior trained on whitened targets sampled through identity
    buffers would be wrong in a way nothing would flag.

    `fit_standardization=False` (a resumed tail) only re-applies the freeze and
    rebuilds the optimizer; the fitted buffers come back with the weights.
    """
    from training_profiles.setup import build_optimizer_scheduler

    bare = _bare(model)
    inner, prior = bare.model, bare.prior
    if prior is None:
        raise RuntimeError('prior_freeze_epoch set but the model has no conditional prior')

    for p in bare.parameters():
        p.requires_grad_(False)
    n_prior = 0
    for p in prior.parameters():
        p.requires_grad_(True)
        n_prior += p.numel()

    if not fit_standardization:
        standardization_note = 'restored with the resumed weights'
    else:
        # posterior over the training set, exactly as _encode_vae computes it
        was_training = bare.training
        bare.eval()
        mus, lvs = [], []
        for g in dataloader:
            g = _move_graph_to_device(g, device, config)
            _, mu, lv = inner.posterior(g)
            mus.append(lmap(lambda t: t.float(), mu))
            lvs.append(lmap(lambda t: t.float(), lv))
        if was_training:
            bare.train()
        world = _dist_world()
        if world > 1:
            # Under DDP each rank saw only its DistributedSampler shard. Fit on
            # the pooled training set so every rank gets the same buffers (and
            # the same ones a single-GPU run over this set would fit).
            import torch.distributed as dist
            shards = [None] * world
            dist.all_gather_object(shards, (
                [lmap(lambda t: t.cpu(), m) for m in mus],
                [lmap(lambda t: t.cpu(), v) for v in lvs]))
            mus = [m for shard_mus, _ in shards for m in shard_mus]
            lvs = [v for _, shard_lvs in shards for v in shard_lvs]
        if getattr(prior, 'use_conditional_moments', False):
            # The conditional moment head already supplies a graph-dependent
            # coordinate system. Changing a second, global affine transform at the
            # phase boundary would invalidate the moment head learned during joint
            # training and confound the P2 treatment with a coordinate reset.
            prior.z_shift.zero_()
            prior.z_scale.fill_(1.0)
            shift = prior.z_shift.detach().cpu()
            scale = prior.z_scale.detach().cpu()
            standardization_note = 'conditional moment base active; global transform kept identity'
        else:
            shift, scale = prior.fit_standardization(_cat_latents(mus), _cat_latents(lvs))
            standardization_note = (
                f'fitted |shift| rms {float(shift.norm() / shift.numel() ** 0.5):.4f}, '
                f'scale min {float(scale.min()):.4f} max {float(scale.max()):.4f}'
            )
        if ema_model is not None:
            ema_prior = _bare(ema_model.module).prior
            for name in ('z_shift', 'z_scale', 'zl_shift', 'zl_scale'):
                if hasattr(prior, name):
                    getattr(ema_prior, name).copy_(getattr(prior, name))

    optimizer, scheduler, _, _ = build_optimizer_scheduler(
        config, prior.parameters(), max(int(remaining_epochs), 1))
    print(f"\n  [prior-fit] simulator FROZEN; training {n_prior:,} prior parameters "
          f"for {remaining_epochs} epochs on a fresh cosine")
    print(f"  [prior-fit] latent coordinates: {standardization_note}")
    return optimizer, scheduler


def bank_joint_checkpoint(modelpath, saved_epoch, best_value, criterion):
    """Set the joint-phase best aside before the tail restarts checkpoint selection.

    `modelpath` holds ONE checkpoint, chosen by `best_by` over the whole run. The
    tail is the treatment: if no tail epoch beats the joint phase's best score,
    the tail is silently discarded and the arm evaluates a joint-phase model --
    an experiment that reports "no effect" by construction, with nothing in the
    output to say so. The joint best is therefore copied to <stem>.joint.pth,
    where it stays evaluable as the joint recipe's own product, and the caller
    resets its selection so `modelpath` ends up holding the tail's best.

    Returns the copy's path, or None when no checkpoint has been saved yet.
    """
    if saved_epoch < 0 or not os.path.exists(modelpath):
        return None
    stem, ext = os.path.splitext(modelpath)
    joint_path = f"{stem}.joint{ext or '.pth'}"
    shutil.copyfile(modelpath, joint_path)
    print(f"  [prior-fit] joint-phase best (epoch {saved_epoch}, {criterion} {best_value:.4e}) "
          f"kept at {joint_path}; checkpoint selection restarts for the tail")
    return joint_path


def freeze_moments_for_residual_fit(model, config, remaining_epochs):
    """Freeze P3's condition/moment base and optimize only residual velocity."""
    from training_profiles.setup import build_optimizer_scheduler

    prior = _bare(model).prior
    if prior is None or not getattr(prior, 'use_conditional_moments', False):
        raise RuntimeError('residual-only stage requires a conditional-moment FM prior')
    for p in prior.parameters():
        p.requires_grad_(False)
    for p in prior.velocity_net.parameters():
        p.requires_grad_(True)
    trainable = [p for p in prior.parameters() if p.requires_grad]
    optimizer, scheduler, _, _ = build_optimizer_scheduler(
        config, trainable, max(int(remaining_epochs), 1))
    print(f"\n  [prior-fit] condition trunk + moment head FROZEN; training "
          f"{sum(p.numel() for p in trainable):,} residual-velocity parameters "
          f"for {remaining_epochs} epochs on a fresh cosine")
    return optimizer, scheduler


def bank_moment_checkpoint(modelpath, saved_epoch, best_value, criterion):
    """Keep the moment-calibration best before residual-only selection starts."""
    if saved_epoch < 0 or not os.path.exists(modelpath):
        return None
    stem, ext = os.path.splitext(modelpath)
    moment_path = f"{stem}.moment{ext or '.pth'}"
    shutil.copyfile(modelpath, moment_path)
    print(f"  [prior-fit] moment-stage best (epoch {saved_epoch}, {criterion} "
          f"{best_value:.4e}) kept at {moment_path}; residual-stage checkpoint "
          f"selection restarts")
    return moment_path


def train_prior_epoch(model, dataloader, optimizer, device, config, epoch, ema_model=None):
    """One epoch of the prior-only tail. Same return contract as train_epoch.

    Per batch: the FROZEN posterior encoder gives (mu, logvar) under no_grad, a
    fresh sample mu + sigma*eps is the FM target -- the cloud the decoder was
    trained on -- and only prior.fm_loss(prior.condition(g), z) is optimised.
    No decoder forward at all, so an epoch here costs a fraction of a joint one.
    """
    bare = _bare(model)
    inner, prior = bare.model, bare.prior
    prior.train()
    weight = float(config.get('prior_nll_weight', 1.0))
    calibration_epochs = int(config.get('prior_moment_calibration_epochs', 0) or 0)
    freeze_epoch = int(config.get('prior_freeze_epoch', 0) or 0)
    if getattr(prior, 'use_conditional_moments', False) and calibration_epochs > 0:
        objective = 'moment' if epoch < freeze_epoch + calibration_epochs else 'flow'
    else:
        objective = 'all'
    world = _dist_world()
    total = torch.zeros((), device=device, dtype=torch.float32)
    n_graphs = 0
    pbar = tqdm.tqdm(dataloader, desc=f'PriorFit {epoch}', disable=_progress_disabled())
    for batch_idx, g in enumerate(pbar):
        g = _move_graph_to_device(g, device, config)
        with torch.no_grad():
            _, mu, lv = inner.posterior(g)
            z1 = _reparam(mu, lv)
        loss = weight * prior.fm_loss(
            prior.condition(g), z1, target_mu=mu, target_logvar=lv,
            objective=objective,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if world > 1:
            _allreduce_mean_grads(prior.parameters())
        torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=3.0)
        optimizer.step()
        if ema_model is not None:
            ema_model.update_parameters(_bare(model))
        total += loss.detach().float()
        n_graphs += int(getattr(g, 'num_graphs', 1))
        if batch_idx % 10 == 0:
            pbar.set_postfix({f'{objective}_p': f'{float(loss.detach()):.2e}',
                              'mem': _mem_str()})
    peak_gb, reserved_gb = _mem_gb()
    fm = float(total) / max(len(dataloader), 1)
    return {'mean': 0.0, 'total_mean': fm, 'sum': 0.0, 'count': max(n_graphs, 1),
            'reg_mean': 0.0, 'aux_mean': 0.0, 'prior_loss_mean': fm,
            'peak_gb': peak_gb, 'reserved_gb': reserved_gb}


def train_epoch(model, dataloader, optimizer, device, config, epoch, ema_model=None):
    model.train()
    # local_warmup_epochs: the first N epochs withhold every graph's z_l, so the
    # processor learns to read z_g before z_l is there to compete with it.
    enc = getattr(_bare(model), 'model', None)
    if hasattr(enc, 'local_withhold_all'):
        enc.local_withhold_all = (enc.latent_type == 'hybrid'
                                  and epoch < int(config.get('local_warmup_epochs', 0) or 0))
    total_loss_count = 0
    reg_count = 0

    loss_weights = _build_loss_weights(config, device)
    use_amp = config.get('use_amp', True)
    amp_dtype = resolve_amp_dtype(device)
    scaler = build_grad_scaler(amp_dtype, use_amp)
    recon_loss_kind = config.get('recon_loss', 'huber')

    # VAE config (latent regularizer: MMD to N(0,I) or per-sample KL)
    use_vae = config.get('use_vae', False)
    alpha_recon = float(config.get('alpha_recon', 1.0))
    latent_reg, reg_weight = latent_reg_weight(config)
    beta_aux = float(config.get('beta_aux', 1.0))

    # Joint GNN E2E prior config — only active when prior_type='gnn_e2e' and the
    # model carries a prior submodule.
    #
    # The prior's job is density matching: fit p(z|graph) to the cloud of
    # posterior latents so inference samples from the territory the decoder was
    # trained on. The matching objective depends on prior_family:
    #   - fm (default): conditional flow-matching MSE on a FRESH reparameterized
    #     posterior sample each step. The regression target averages over
    #     samples by construction, so there is no component-collapse mode and
    #     no KL anchor is needed.
    #   - gmm: mixture NLL of the fresh sample plus a small analytical-KL
    #     Jensen-bound anchor (prior_kl_reg_weight) for stability.
    # Both weights share the prior_nll_weight key. Fresh resampling makes the
    # target the smoothed posterior cloud rather than fixed points.
    prior_type = str(config.get('prior_type', '')).lower().strip()
    inner_model = _unwrap_for_submodule(model)
    has_gnn_prior = (
        use_vae and prior_type == 'gnn_e2e'
        and getattr(inner_model, 'prior', None) is not None
    )
    prior_family = getattr(getattr(inner_model, 'prior', None), 'family', 'gmm')
    prior_loss_weight = float(config.get('prior_nll_weight', 1.0)) if has_gnn_prior else 0.0
    prior_kl_reg_weight = (
        float(config.get('prior_kl_reg_weight', 0.02))
        if (has_gnn_prior and prior_family == 'gmm') else 0.0
    )
    compute_prior_path = has_gnn_prior and (
        prior_loss_weight > 0.0 or prior_kl_reg_weight > 0.0
    )
    # GPU accumulators: avoid per-batch .item() syncs (sync once per epoch at result).
    total_loss_sum_gpu = torch.zeros((), device=device, dtype=torch.float32)
    total_opt_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
    total_reg_gpu     = torch.zeros((), device=device, dtype=torch.float32) if use_vae else None
    total_aux_gpu     = torch.zeros((), device=device, dtype=torch.float32) if use_vae else None
    total_kl_anchor_gpu  = torch.zeros((), device=device, dtype=torch.float32) if has_gnn_prior else None
    total_prior_loss_gpu = torch.zeros((), device=device, dtype=torch.float32) if has_gnn_prior else None

    # Clip the prior's gradients separately from the simulator's. The prior
    # density loss can be large early in training (posteriors far from the
    # freshly initialized prior); under a shared global clip that gradient
    # would scale down the simulator's updates.
    if has_gnn_prior:
        prior_param_ids = {id(p) for p in inner_model.prior.parameters()}
        sim_params = [p for p in model.parameters() if id(p) not in prior_param_ids]
        prior_params_list = [p for p in model.parameters() if id(p) in prior_param_ids]
    else:
        sim_params = list(model.parameters())
        prior_params_list = []

    # Gradient accumulation: 0 = full epoch (1 step/epoch), 1 = per-batch (default), N = every N batches
    grad_accum_steps = config.get('grad_accum_steps', 1)
    total_batches = len(dataloader)
    actual_accum = total_batches if grad_accum_steps == 0 else grad_accum_steps

    objective_terms = _ObjectiveTerms(config, inner_model, use_amp, amp_dtype, loss_weights, epoch=epoch)
    rollout_ctx = _build_rollout_context(config, device)

    # Per-epoch peak: without the reset the peak is cumulative since process
    # start and can never reveal whether THIS epoch needed more than the last.
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm.tqdm(dataloader, total=total_batches, disable=_progress_disabled())
    for batch_idx, graph in enumerate(pbar):
        graph = _move_graph_to_device(graph, device, config)

        (loss, batch_loss_sum, batch_loss_count, reg_loss_val, aux_loss_val,
         kl_anchor_val, prior_loss_val) = _objective_for_batch(
            model, graph, objective_terms, rollout_ctx, training=True,
        )

        # Scale loss so accumulated gradients equal the mean within each accumulation window.
        scaled_loss = loss / _accum_window_size(batch_idx, total_batches, actual_accum)

        # Suppress DDP gradient all-reduce on non-step batches (accumulation window).
        # no_sync() is a no-op on non-DDP models; hasattr check keeps single-GPU path clean.
        is_step_batch = (batch_idx + 1) % actual_accum == 0 or (batch_idx == total_batches - 1)
        sync_ctx = (contextlib.nullcontext() if (is_step_batch or not hasattr(model, 'no_sync'))
                    else model.no_sync())
        with sync_ctx:
            scaler.scale(scaled_loss).backward()

        total_loss_sum_gpu += batch_loss_sum.float()
        total_loss_count += batch_loss_count
        # Accumulate on GPU; .item() deferred to epoch end (one sync per metric).
        total_opt_loss_gpu += loss.detach().float() * batch_loss_count
        if use_vae:
            total_reg_gpu += reg_loss_val.detach().float()
            total_aux_gpu += aux_loss_val.detach().float()
            reg_count += 1
            if compute_prior_path:
                total_kl_anchor_gpu  += kl_anchor_val.detach()
                total_prior_loss_gpu += prior_loss_val.detach()

        # Step optimizer at end of accumulation window or final batch
        if is_step_batch:
            # Unscale before clipping so max_norm is compared against true
            # gradients. No-op when the scaler is disabled (bf16 / AMP off).
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(sim_params, max_norm=3.0)
            if prior_params_list:
                torch.nn.utils.clip_grad_norm_(prior_params_list, max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()
            if ema_model is not None:
                ema_model.update_parameters(model)
            optimizer.zero_grad(set_to_none=True)

        # Update progress bar every 10 batches to reduce memory query overhead
        if batch_idx % 10 == 0:
            rec_key = objective_terms.noise_loss if objective_terms.noise_mode else 'rec'
            postfix = {rec_key: f'{batch_loss_sum.item() / batch_loss_count:.2e}', 'mem': _mem_str()}
            if use_vae and not objective_terms.noise_mode:
                postfix[latent_reg] = f'{float(reg_loss_val):.2e}'
                postfix['aux'] = f'{float(aux_loss_val):.2e}'
                postfix['λ']   = f'{reg_weight:.1e}'
                if compute_prior_path:
                    p_key = 'fm_p' if prior_family == 'fm' else 'nll_p'
                    postfix[p_key] = f'{prior_loss_val.item():.2e}'
                    if prior_kl_reg_weight > 0.0:
                        postfix['kl_a'] = f'{kl_anchor_val.item():.2e}'
                postfix['total'] = f'{loss.item():.2e}'
            pbar.set_postfix(postfix)

    # Sync GPU accumulators once per epoch (vs once per batch previously).
    peak_gb, reserved_gb = _mem_gb()
    total_loss_sum = total_loss_sum_gpu.item()
    result = {
        'mean': total_loss_sum / total_loss_count,
        'total_mean': total_opt_loss_gpu.item() / total_loss_count,
        'sum': total_loss_sum,
        'count': total_loss_count,
        'peak_gb': peak_gb,
        'reserved_gb': reserved_gb,
    }
    if use_vae and reg_count > 0:
        result['reg_mean'] = total_reg_gpu.item() / reg_count
        result['aux_mean'] = total_aux_gpu.item() / reg_count
        if has_gnn_prior:
            result['prior_loss_mean'] = total_prior_loss_gpu.item() / reg_count
            if prior_kl_reg_weight > 0.0:
                result['kl_anchor_mean'] = total_kl_anchor_gpu.item() / reg_count
    if objective_terms.zg_anchor_count > 0:
        result['zg_anchor_mean'] = (float(objective_terms.zg_anchor_sum)
                                    / objective_terms.zg_anchor_count)
    if getattr(enc, 'local_withhold_all', False):
        enc.local_withhold_all = False
    return result


def _evaluate_epoch(model, dataloader, device, config, epoch=0, *,
                    use_posterior=None, progress_name='Validation'):
    model.eval()

    loss_weights = _build_loss_weights(config, device)
    use_amp = config.get('use_amp', True)
    amp_dtype = resolve_amp_dtype(device)
    recon_loss_kind = config.get('recon_loss', 'huber')

    use_vae = config.get('use_vae', False)
    alpha_recon = float(config.get('alpha_recon', 1.0))
    latent_reg, reg_weight = latent_reg_weight(config)
    # Validation follows the training scheme: under AR-RT the reported loss is
    # the rollout loss, so best-checkpoint selection optimizes the quantity the
    # run is actually training for.
    rollout_ctx = _build_rollout_context(config, device)

    def compose_eval(g):
        """Validation's objective (reconstruction + latent regularizer) on one forward pass."""
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            predicted, target, vae_losses, _, _ = model(
                g, add_noise=False, use_posterior=use_posterior,
            )
            errors = _recon_errors(predicted, target, recon_loss_kind)
        reg = _reg_term(vae_losses, latent_reg)
        recon_loss, recon_sum, _ = _loss_from_errors(errors, loss_weights)
        opt = alpha_recon * recon_loss + reg_weight * reg if use_vae else recon_loss
        return predicted, opt, recon_sum, reg

    with torch.no_grad():
        total_loss_sum = 0.0
        total_loss_count = 0
        # GPU accumulators: avoid per-batch .item() syncs; sync once at epoch end.
        total_opt_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
        total_reg_gpu = torch.zeros((), device=device, dtype=torch.float32) if use_vae else None
        reg_count = 0

        pbar = tqdm.tqdm(dataloader, desc=progress_name, disable=_progress_disabled())
        for batch_idx, graph in enumerate(pbar):
            graph = _move_graph_to_device(graph, device, config)

            if rollout_ctx is None:
                predicted, opt_loss, batch_loss_sum, reg_loss_val = compose_eval(graph)
                batch_loss_count = predicted.shape[0]
            else:
                opt_loss, _, batch_loss_sum, batch_loss_count, extras = rollout_loss(
                    model, graph, rollout_ctx, compose_eval, training=False,
                )
                reg_loss_val = extras[0]

            total_opt_loss_gpu += opt_loss.detach() * batch_loss_count
            if use_vae:
                total_reg_gpu += reg_loss_val.detach().float()
                reg_count += 1

            total_loss_sum += batch_loss_sum
            total_loss_count += batch_loss_count

            # Throttle display to every 10 batches — avoids per-batch .item() GPU syncs.
            if batch_idx % 10 == 0:
                postfix = {'rec': f'{batch_loss_sum / max(batch_loss_count, 1):.2e}',
                           'mem': _mem_str()}
                if use_vae:
                    postfix[latent_reg] = f'{float(reg_loss_val):.2e}'
                    postfix['total'] = f'{float(opt_loss):.2e}'
                pbar.set_postfix(postfix)

    result = {
        'mean': total_loss_sum / total_loss_count,
        'total_mean': total_opt_loss_gpu.item() / max(total_loss_count, 1),
        'sum': total_loss_sum,
        'count': total_loss_count,
    }
    if use_vae and reg_count > 0:
        result['reg_mean'] = total_reg_gpu.item() / reg_count
    return result


def validate_epoch(model, dataloader, device, config, epoch=0):
    return _evaluate_epoch(
        model, dataloader, device, config, epoch,
        use_posterior=None, progress_name='Validation',
    )


def evaluate_vae_posterior_epoch(model, dataloader, device, config, epoch=0, progress_name='ValidationQ'):
    return _evaluate_epoch(
        model, dataloader, device, config, epoch,
        use_posterior=True, progress_name=progress_name,
    )


def evaluate_vae_learned_prior_epoch(model, dataloader, device, config, epoch=0,
                                     progress_name='ValidationLearnedPrior'):
    """Evaluate reconstruction quality using the joint-trained GNN prior.

    Mirrors inference: sample z from p(z|graph) with the hard (non-reparameterized)
    sampler, then run the simulator with that z. This is the most informative
    validation signal for spread modeling — it answers "if I sampled the way I
    sample at inference, how good would the reconstruction be?".

    Also collects the prior-collapse diagnostic: per z-slot, the width of the
    posterior cloud (std of μ_q across samples plus mean posterior σ) vs the
    prior's own std. `spread_ratio` (prior/posterior) near 1 is healthy; near 0
    means the prior has collapsed and generated samples will have far too
    little spread.

    stochastic_mode noise has no prior: its S draws are N(0, I) forwards (what
    inference does), scored the same way, with no prior diagnostic.

    No-op when there is no learned prior and no noise latent (returns None).
    """
    inner = _unwrap_for_submodule(model)
    noise_mode = bool(getattr(inner, 'noise_mode', False))
    if getattr(inner, 'prior', None) is None and not noise_mode:
        return None
    sim = getattr(inner, 'model', None)
    has_posterior = getattr(sim, 'vae_encoder', None) is not None
    is_fm_prior = (not noise_mode) and getattr(inner.prior, 'family', 'gmm') == 'fm'
    # Prior samples drawn per graph, used for (a) the CRPS estimate and (b) the
    # prior-spread diagnostic (fm has no closed-form variance, so it is estimated
    # from this sample cloud). Sample 0 doubles as the recon eval z.
    num_prior_samples = int(config.get('vae_valid_prior_samples', 8))

    model.eval()
    loss_weights = _build_loss_weights(config, device)
    use_amp = config.get('use_amp', True)
    amp_dtype = resolve_amp_dtype(device)
    prior_temperature = float(config.get('prior_temperature', 1.0))

    total_loss_sum = 0.0
    total_loss_count = 0
    total_crps_sum = 0.0
    total_crps_count = 0
    # Per latent part ('z' global, or 'g' / 'l' of a Latent): posterior means,
    # posterior variances and prior variance, each [rows, slots, D]. z_l rows
    # are coarsest nodes and count as one slot.
    mu_q_all, var_q_all, prior_var_all = {}, {}, {}

    # Generated-amplitude tail tracking (matches compare_histograms' metric):
    # per-graph max-min of denormalized z_disp from prior-sampled predictions.
    amp_gen_all, amp_gt_all, _track_tail, _zc = [], [], False, 2
    try:
        from torch_geometric.utils import scatter as _scatter
        _dm, _st = _delta_stats(dataloader, device)
        _track_tail = _dm is not None and _st is not None
    except Exception:
        _scatter = None

    with torch.no_grad():
        pbar = tqdm.tqdm(dataloader, desc=progress_name, disable=_progress_disabled())
        for graph in pbar:
            graph = _move_graph_to_device(graph, device, config)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                if noise_mode:
                    z_cloud = None  # each forward draws its own N(0, I)
                elif is_fm_prior:
                    z_cloud = inner.prior.sample_n(
                        graph, num_prior_samples, temperature=prior_temperature,
                    )  # [B, S, num_z, D], or Latent(g [B, S, ...], l [n_c, S, C])
                else:
                    prior_params = inner.prior(graph)
                    z_cloud = torch.stack(
                        [sample_from_mixture(prior_params, temperature=prior_temperature)
                         for _ in range(num_prior_samples)],
                        dim=1,
                    )  # [B, S, num_z, D]
                # Forward every prior sample: sample 0 is the recon eval z, and
                # all S feed the CRPS estimate (mirrors inference sampling).
                pred_samples = []
                target = None
                for s in range(num_prior_samples):
                    predicted, target, _, _, _ = model(
                        graph, add_noise=False, use_posterior=False,
                        fixed_z=None if z_cloud is None else select_draw(z_cloud, s),
                    )
                    pred_samples.append(predicted.float())
                predicted = pred_samples[0]
                errors = _recon_errors(predicted, target, config.get('recon_loss', 'huber'))

                # Posterior cloud sample (encoder sees the true target y).
                if has_posterior and getattr(graph, 'y', None) is not None:
                    _, mu_q, logvar_q = sim.posterior(graph)
                    for name, t in latent_parts(mu_q):
                        mu_q_all.setdefault(name, []).append(_as_slots(t.float()).cpu())
                    for name, t in latent_parts(logvar_q):
                        var_q_all.setdefault(name, []).append(_as_slots(t.float().exp()).cpu())

                if noise_mode:
                    pass
                elif is_fm_prior:
                    # Per-row prior variance from the sample cloud (draws on dim 1).
                    for name, t in latent_parts(z_cloud):
                        prior_var_all.setdefault(name, []).append(
                            _as_slots(t.float().var(dim=1, unbiased=False)).cpu())
                else:
                    # Prior mixture total variance per dim:
                    #   Var = Σ_k π_k (σ_k² + μ_k²) − (Σ_k π_k μ_k)²
                    pi = torch.softmax(prior_params['logits'].float(), dim=-1).unsqueeze(-1)
                    mu_p = prior_params['mu'].float()
                    var_p = (2.0 * prior_params['log_std'].float()).exp()
                    if prior_params.get('cov_factor') is not None:
                        # per-dim marginal variance: diag(L L^T) + diag part
                        var_p = var_p + prior_params['cov_factor'].float().pow(2).sum(dim=-1)
                    mean_mix = (pi * mu_p).sum(dim=-2)
                    var_mix = (pi * (var_p + mu_p.pow(2))).sum(dim=-2) - mean_mix.pow(2)
                    prior_var_all.setdefault('z', []).append(var_mix.clamp(min=0).cpu())

            _, batch_loss_sum, batch_loss_count = _loss_from_errors(errors, loss_weights)
            total_loss_sum += batch_loss_sum
            total_loss_count += batch_loss_count

            crps_elem = _crps_from_samples(torch.stack(pred_samples, dim=0), target.float())
            _, crps_sum, crps_count = _loss_from_errors(crps_elem, loss_weights)
            total_crps_sum += crps_sum
            total_crps_count += crps_count

            if _track_tail:
                try:
                    if predicted.shape[1] > _zc:
                        b = (graph.batch if getattr(graph, 'batch', None) is not None
                             else torch.zeros(predicted.shape[0], dtype=torch.long, device=device))
                        zg = predicted[:, _zc].float() * _st[_zc] + _dm[_zc]
                        amp_gen_all.append((_scatter(zg, b, dim=0, reduce='max')
                                            - _scatter(zg, b, dim=0, reduce='min')).cpu())
                        if getattr(graph, 'y', None) is not None:
                            zt = target[:, _zc].float() * _st[_zc] + _dm[_zc]
                            amp_gt_all.append((_scatter(zt, b, dim=0, reduce='max')
                                               - _scatter(zt, b, dim=0, reduce='min')).cpu())
                except Exception:
                    _track_tail = False

            pbar.set_postfix({'rec': f'{batch_loss_sum / max(batch_loss_count, 1):.2e}',
                              'mem': _mem_str()})

    result = {
        'mean': total_loss_sum / max(total_loss_count, 1),
        'sum': total_loss_sum,
        'count': total_loss_count,
        'crps': total_crps_sum / max(total_crps_count, 1),
    }

    if mu_q_all and prior_var_all:
        labels, posterior_std, prior_std = [], [], []
        for name in mu_q_all:
            if name not in prior_var_all:
                continue
            mu_q = torch.cat(mu_q_all[name], dim=0)        # [N, slots, D]
            var_q = torch.cat(var_q_all[name], dim=0)      # [N, slots, D]
            prior_var = torch.cat(prior_var_all[name], dim=0)
            # Aggregate posterior variance per dim: Var(μ_q) + E[σ_q²]
            part_var = mu_q.var(dim=0, unbiased=False) + var_q.mean(dim=0)  # [slots, D]
            posterior_std += part_var.mean(dim=-1).sqrt().tolist()
            prior_std += prior_var.mean(dim=0).mean(dim=-1).sqrt().tolist()
            labels += (['local'] if name == 'l'
                       else [f'slot{i}' for i in range(part_var.shape[0])])
        ratio = [p / max(q, 1e-8) for p, q in zip(prior_std, posterior_std)]
        result['posterior_std'] = [round(float(v), 4) for v in posterior_std]
        result['prior_std'] = [round(float(v), 4) for v in prior_std]
        result['spread_ratio'] = [round(float(v), 4) for v in ratio]
        ratio_str = ', '.join(
            f"{labels[i]}: q={result['posterior_std'][i]:.3f} p={result['prior_std'][i]:.3f} "
            f"ratio={result['spread_ratio'][i]:.2f}"
            for i in range(len(result['spread_ratio']))
        )
        tqdm.tqdm.write(f"  [PriorDiag] {ratio_str}")
        if min(result['spread_ratio']) < 0.5:
            tqdm.tqdm.write("  [PriorDiag] ⚠️  prior is narrower than half the posterior "
                            "cloud — generated spread will be too small.")

    if amp_gen_all:
        try:
            ag = torch.cat(amp_gen_all)
            gp99, gmax = float(torch.quantile(ag, 0.99)), float(ag.max())
            gkurt = float((ag - ag.mean()).pow(4).mean() / (ag.std().pow(4) + 1e-12) - 3.0)
            result['gen_amp_p99'] = round(gp99, 2)
            result['gen_amp_max'] = round(gmax, 2)
            result['gen_amp_kurt'] = round(gkurt, 2)
            line = f"  [PriorTail] gen amp  p99={gp99:.3e}  max={gmax:.3e}  kurt={gkurt:+.2f}"
            if amp_gt_all:
                tp99 = float(torch.quantile(torch.cat(amp_gt_all), 0.99))
                cov = gp99 / tp99 if tp99 > 1e-8 else float('nan')
                result['amp_p99_cov'] = round(cov, 3)
                line += f"  p99_cov={cov:.2f}  (1.0 = gen reaches GT extremes)"
            tqdm.tqdm.write(line)
        except Exception:
            pass

    return result


def _as_slots(t):
    """[rows, slots, D] view: a z_l block [n_c, C] is one slot per coarse node."""
    return t.unsqueeze(1) if t.dim() == 2 else t


def run_periodic_test(model, test_loader, device, config, epoch, train_dataset):
    """Test-set evaluation plus optional train-set reconstruction visualization.

    Shared by the single-GPU and DDP launchers at `test_interval` cadence.
    Returns the test loss.
    """
    start = time.time()
    if test_loader is None:
        # train_ratio 1.0: no test split. The training-sample pictures below
        # (display_trainset, default on) are what the periodic pass draws.
        test_loss = float('nan')
        print(f"  Epoch {epoch} Test pass skipped (no test split, train_ratio 1.0)")
    else:
        test_loss = test_model(model, test_loader, device, config, epoch, train_dataset)
        # The epoch makes this a chartable series in the Studio's Train Metrics;
        # an unanchored line is only readable in the raw log.
        print(f"  Epoch {epoch} Test loss: {test_loss:.2e} ({time.time() - start:.1f}s)")

    if config.get('display_trainset', True):
        viz_indices = config.get('test_batch_idx', [0, 1, 2, 3, 4, 5, 6, 7])
        viz_indices = [i for i in viz_indices if i < len(train_dataset)]
        if viz_indices:
            viz_loader = DataLoader(
                Subset(train_dataset, viz_indices),
                batch_size=1, shuffle=False, pin_memory=torch.cuda.is_available(),
            )
            viz_config = dict(config)
            viz_config['test_batch_idx'] = list(range(len(viz_indices)))
            viz_loss = test_model(model, viz_loader, device, viz_config, epoch,
                                  train_dataset, output_prefix='train')
            print(f"  Epoch {epoch} Train reconstruction loss: {viz_loss:.2e}")
    return test_loss


def _scalar_attr(graph, name):
    """Extract a scalar graph attribute that may be a tensor, list, or scalar."""
    value = getattr(graph, name, None)
    if value is None:
        return None
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'item'):
        return value.item()
    if hasattr(value, '__getitem__') and len(value) > 0:
        return int(value[0])
    return int(value)


def test_model(model, dataloader, device, config, epoch, dataset=None, output_prefix='test'):
    model.eval()

    loss_weights = _build_loss_weights(config, device)

    # Use GPU for triangle reconstruction if available
    use_gpu = device.type == 'cuda' if hasattr(device, 'type') else (device != 'cpu')
    mesh_device = device if use_gpu else 'cpu'

    # Cache reconstructed faces by sample_id (topology is constant across timesteps)
    faces_cache = {}

    use_amp = config.get('use_amp', True)
    amp_dtype = resolve_amp_dtype(device)

    # Cap test batches to avoid NCCL timeout in DDP (test runs only on rank 0;
    # other ranks wait at a barrier whose timeout is the process-group timeout).
    total_test = len(dataloader)
    max_test_batches = int(config.get('test_max_batches', 200))
    effective_total = min(max_test_batches, total_test)
    if effective_total < total_test:
        print(f"  Test: evaluating {effective_total}/{total_test} samples "
              f"(set test_max_batches in config to change)")

    # Get denormalization parameters from dataset
    delta_mean = None
    delta_std = None
    if dataset is not None:
        delta_mean = dataset.delta_mean
        delta_std = dataset.delta_std
        if delta_mean is not None and delta_std is not None:
            print(f"Using denormalization: delta_mean={delta_mean}, delta_std={delta_std}")

    with torch.no_grad():
        total_loss_sum = 0.0
        total_loss_count = 0

        # Collect plot data, then render sequentially at the end
        plot_data_queue = []

        pbar = tqdm.tqdm(dataloader, total=effective_total, disable=_progress_disabled())
        for batch_idx, graph in enumerate(pbar):
            if batch_idx >= max_test_batches:
                break

            graph = _move_graph_to_device(graph, device, config)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                predicted, target, _, _, _ = model(graph, use_posterior=True)
                errors = _recon_errors(predicted, target, config.get('recon_loss', 'huber'))
                loss, batch_loss_sum, batch_loss_count = _loss_from_errors(errors, loss_weights)

            pbar.set_postfix({'loss': f'{loss.item():.2e}', 'mem': _mem_str()})

            total_loss_sum += batch_loss_sum
            total_loss_count += batch_loss_count

            # Save results with GPU-accelerated mesh reconstruction
            if batch_idx in config.get('test_batch_idx', [0, 1, 2, 3]):
                gpu_ids = str(config.get('gpu_ids'))

                sample_id = _scalar_attr(graph, 'sample_id')
                time_idx = _scalar_attr(graph, 'time_idx')

                if sample_id is not None and time_idx is not None:
                    filename = f'sample{sample_id}_t{time_idx}'
                elif sample_id is not None:
                    filename = f'sample{sample_id}'
                else:
                    filename = f'batch{batch_idx}'

                # config['log_dir'] is set by init_log_file() from log_file_dir --
                # the same directory the log and checkpoint already live in.
                viz_base = config.get('log_dir') or '../../output/meshgraphnets-v'
                output_path = os.path.join(viz_base, output_prefix, gpu_ids,
                                           str(epoch), f'{filename}.h5')

                # Convert to numpy
                predicted_np = predicted.float().cpu().numpy() if hasattr(predicted, 'cpu') else predicted
                target_np = target.float().cpu().numpy() if hasattr(target, 'cpu') else target

                # DENORMALIZE: Convert normalized deltas to actual physical deltas
                if delta_mean is not None and delta_std is not None:
                    predicted_denorm = predicted_np * delta_std + delta_mean
                    target_denorm = target_np * delta_std + delta_mean
                else:
                    predicted_denorm = predicted_np
                    target_denorm = target_np

                # Look up or reconstruct faces for this sample
                cached_faces = faces_cache.get(sample_id)
                if cached_faces is None and sample_id is not None:
                    if use_gpu and torch.cuda.is_available():
                        edge_index_gpu = graph.edge_index.to(mesh_device)
                        cached_faces = edges_to_triangles_gpu(edge_index_gpu, device=mesh_device)
                    else:
                        ei_np = (graph.edge_index.cpu().numpy()
                                 if hasattr(graph.edge_index, 'cpu')
                                 else np.array(graph.edge_index))
                        cached_faces = edges_to_triangles_optimized(ei_np)
                    faces_cache[sample_id] = cached_faces

                # Save HDF5 and collect plot data
                display_testset = config.get('display_testset', True)
                plot_feature_idx = config.get('plot_feature_idx', -1)
                plot_data = save_inference_results_fast(
                    output_path, graph,
                    predicted_norm=predicted_np, target_norm=target_np,
                    predicted_denorm=predicted_denorm, target_denorm=target_denorm,
                    skip_visualization=not display_testset,
                    device=mesh_device,
                    feature_idx=plot_feature_idx,
                    precomputed_faces=cached_faces,
                )

                if plot_data:
                    plot_data_queue.append(plot_data)

        # Render all collected visualizations sequentially (PyVista is fast enough)
        if plot_data_queue:
            print(f"\nRendering {len(plot_data_queue)} visualizations...")
            failed = 0
            for pd in plot_data_queue:
                if not render_plot_data(pd):
                    failed += 1
            if failed:
                print(f"Visualization done with {failed}/{len(plot_data_queue)} failures.")
            else:
                print("All visualizations complete!")

    return total_loss_sum / total_loss_count if total_loss_count > 0 else 0.0
