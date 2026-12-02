import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import scatter

from general_modules.edge_features import EDGE_FEATURE_DIM
from model.blocks import AdaLNZero, split_linear
from model.checkpointing import checkpoint, run_graph_blocks, run_mlp
from model.coarsening import pool_features
from model.conditional_prior import build_conditional_prior
from model.encoder_decoder import Decoder, Encoder, GnBlock
from model.latent import (
    LATENT_REGS, LATENT_TYPES, LOCAL_INJECT_MODES, STOCHASTIC_MODES, Latent, broadcast_rows,
    coarsest_parent_maps, coarsest_view, kl_to_standard_normal,
)
from model.mlp import build_mlp, init_weights
from model.vae import GNNVariationalEncoder, gather_across_ranks

# z_l rows entering one MMD estimate. MMD is O(rows^2); a 16-graph batch of
# 256-cluster meshes is already 4096 rows, and more adds cost, not signal.
LOCAL_MMD_MAX_ROWS = 4096


class MeshGraphNets(nn.Module):
    def __init__(self, config, device: str):
        super().__init__()
        self.config = config
        self.device = device

        self.model = EncoderProcessorDecoder(config).to(device)
        self.model.apply(init_weights)
        # init_weights kaiming-fills every nn.Linear, including the AdaLN-Zero
        # modulation heads whose whole point is to start at the identity.
        # Restore them afterwards (no-op when z_conditioning is 'concat').
        self.model.reset_z_conditioning()

        # Scale decoder's last layer for better initial predictions.
        # T>1 (delta prediction): scale to ~0 ("predict no change" prior)
        num_timesteps = config.get('num_timesteps', None)
        if num_timesteps is None or num_timesteps > 1:
            with torch.no_grad():
                last_layer = self.model.decoder.decode_module[-1]
                last_layer.weight.mul_(0.01)

        # Joint-trained conditional prior (prior_type gnn_e2e).
        # Lives on the outer MeshGraphNets so DDP/EMA wrap both VAE and prior together.
        prior_type = str(config.get('prior_type', '')).lower().strip()
        self.use_vae = bool(config.get('use_vae', False))
        # stochastic_mode noise: z is plain N(0, I) noise, in training too; no
        # posterior encoder and no prior (see EncoderProcessorDecoder).
        self.noise_mode = self.use_vae and self.model.noise_mode
        self.has_gnn_prior = (self.use_vae and prior_type == 'gnn_e2e'
                              and not self.noise_mode)
        if self.has_gnn_prior:
            self.prior = build_conditional_prior(config).to(device)
            self.prior.use_checkpointing = bool(config.get('use_checkpointing', False))
            if getattr(self.prior, 'trunk', 'fine') == 'decoder':
                # prior_trunk decoder: the prior has no trunk of its own and
                # reads this model's descending arm. A bound method, not a
                # submodule, so the simulator's weights are not registered twice.
                self.prior.bind_geometry(self.model.geometry_features)
            print(f'MeshGraphNets: joint GNN conditional prior enabled '
                  f'(prior_type=gnn_e2e, family={self.prior.family})')
        else:
            self.prior = None

        print('MeshGraphNets model created successfully')

    def set_checkpointing(self, enabled: bool):
        self.model.set_checkpointing(enabled)
        if self.prior is not None:
            self.prior.use_checkpointing = enabled

    def forward(self, graph, add_noise=None, use_posterior=None, fixed_z=None,
                compute_prior_path=False):
        """
        Forward pass of the simulator.

        Expects pre-normalized inputs from the dataloader:
            - graph.x: normalized node features [N, input_var]
            - graph.edge_attr: normalized edge features [E, edge_var]
            - graph.y: normalized target [N, output_var] -- the step delta
              (y_t+1 - x_t) when num_timesteps > 1, the absolute field in the
              static (num_timesteps == 1) case

        compute_prior_path: when True and a GNN conditional prior exists, runs
            the prior network on the graph and returns what its density loss
            needs in the 5th tuple element — mixture parameters for the gmm
            family, the pooled conditioning vector for the fm family.

        Returns:
            predicted:     [N, output_var] posterior-path prediction
            target:        [N, output_var] graph.y (possibly noised)
            vae_losses:    dict from the posterior-path VAE encoder
            aux_loss:      scalar peak-to-valley loss on the decoded field
                           (0 if not training or use_vae is off)
            prior_outputs: None, or dict with exactly one of:
                'prior_params': {'logits', 'mu', 'log_std'[, 'cov_factor']}
                                (prior_family gmm)
                'pooled':       [B, hidden_dim] conditioning vector
                                (prior_family fm)
        """
        if add_noise is None:
            add_noise = self.training

        if add_noise:
            noise_std = self.config.get('std_noise', 0.0)
            if noise_std > 0:
                output_var = self.config['output_var']
                noise = torch.randn(graph.x.shape[0], output_var,
                                    device=graph.x.device, dtype=graph.x.dtype) * noise_std
                noise_padded = torch.zeros_like(graph.x)
                noise_padded[:, :output_var] = noise
                graph.x = graph.x + noise_padded
                noise_gamma = self.config.get('noise_gamma', 0.1)
                noise_std_ratio = self.config.get('noise_std_ratio', None)
                if noise_std_ratio is not None:
                    ratio = torch.tensor(noise_std_ratio, device=graph.x.device, dtype=graph.x.dtype)
                    graph.y = graph.y - noise_gamma * noise * ratio
                graph.edge_attr = graph.edge_attr + torch.randn_like(graph.edge_attr) * noise_std

        predicted, vae_losses, aux_loss = self.model(
            graph, use_posterior=use_posterior, fixed_z=fixed_z,
        )

        prior_outputs = None
        if compute_prior_path and self.prior is not None:
            # The prior reads the raw normalized graph.x / edge_attr through its
            # OWN node/edge encoders, NOT the simulator's encoded latents --
            # graph.x is unchanged across both forwards because the simulator's
            # encoder builds a fresh Data inside (does not mutate input).
            # (prior_trunk decoder is the exception: it reads the simulator's
            # descending arm at z = 0, see geometry_features.)
            if self.prior.family == 'fm':
                prior_outputs = {'pooled': self.prior.condition(graph)}
            else:
                prior_outputs = {'prior_params': self.prior(graph)}

        return predicted, graph.y, vae_losses, aux_loss, prior_outputs


class EncoderProcessorDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.message_passing_num = config['message_passing_num']
        self.edge_input_size = int(config['edge_var'])
        if self.edge_input_size != EDGE_FEATURE_DIM:
            raise ValueError(f"edge_var must be {EDGE_FEATURE_DIM}, got {self.edge_input_size}")
        self.latent_dim = config['latent_dim']
        self.use_checkpointing = config.get('use_checkpointing', False)
        self.use_world_edges = config.get('use_world_edges', False)
        self.use_multiscale = config.get('use_multiscale', False)
        self.use_coarse_world_edges = (
            bool(config.get('coarse_world_edges', False))
            and self.use_world_edges
            and self.use_multiscale
        )

        # graph.x layout: [state | conditions | positional | node-type one-hot]
        num_cond = int(config.get('cond_var', 0) or 0)
        num_pos_features = int(config.get('positional_features', 0))
        base_input_size = config['input_var'] + num_cond + num_pos_features
        use_node_types = config.get('use_node_types', False)
        num_node_types = config.get('num_node_types', 0)
        if use_node_types and num_node_types > 0:
            self.node_input_size = base_input_size + num_node_types
            print(f"  Model input: {config['input_var']} physical + {num_cond} conditions + {num_pos_features} positional + {num_node_types} node types = {self.node_input_size}")
        else:
            self.node_input_size = base_input_size
            if num_pos_features > 0 or num_cond > 0:
                print(f"  Model input: {config['input_var']} physical + {num_cond} conditions + {num_pos_features} positional = {self.node_input_size}")

        self.node_output_size = config['output_var']

        self.encoder = Encoder(
            self.edge_input_size, self.node_input_size, self.latent_dim,
            use_world_edges=self.use_world_edges
        )
        self.encoder.use_checkpointing = self.use_checkpointing

        if not self.use_multiscale:
            self.processer_list = nn.ModuleList([
                GnBlock(self.latent_dim, use_world_edges=self.use_world_edges)
                for _ in range(self.message_passing_num)
            ])
        else:
            self._build_multiscale_processor(config)

        self.decoder = Decoder(self.latent_dim, self.node_output_size)

        self.use_vae = config.get('use_vae', False)
        # How the draw is made (STOCHASTIC_MODES). 'vae' (default): a posterior
        # encoder q(z | y, g) in training, a learned prior at inference. 'noise':
        # z ~ N(0, I) in training AND inference, no encoder, no prior; the
        # trainer draws noise_draws predictions per graph and scores them with
        # the fair CRPS against the one observed field, which is what makes the
        # draws spread (engression / FGN). The conditioning modules, the
        # V-cycle and the latent layout are the same in both.
        self.stochastic_mode = str(config.get('stochastic_mode', 'vae')).lower().strip()
        if self.stochastic_mode not in STOCHASTIC_MODES:
            raise ValueError(f"stochastic_mode must be one of {STOCHASTIC_MODES}, "
                             f"got '{self.stochastic_mode}'")
        self.noise_mode = bool(self.use_vae) and self.stochastic_mode == 'noise'
        self.vae_encoder = None
        if self.use_vae:
            self._build_vae_components(config)

    def _build_multiscale_processor(self, config):
        L = int(config.get('multiscale_levels', 1))
        self.multiscale_levels = L

        mp_per_level = config.get('mp_per_level', None)
        if mp_per_level is None:
            raise ValueError(
                "use_multiscale=True requires mp_per_level "
                "(2 * multiscale_levels + 1 entries, e.g. '4, 8, 12, 8, 4' for 2 levels)"
            )
        if not isinstance(mp_per_level, list):
            mp_per_level = [int(mp_per_level)]
        else:
            mp_per_level = [int(x) for x in mp_per_level]
        self.mp_per_level = mp_per_level

        expected_len = 2 * L + 1
        if len(mp_per_level) != expected_len:
            raise ValueError(
                f"mp_per_level must have {expected_len} entries for {L} levels, "
                f"got {len(mp_per_level)}: {mp_per_level}"
            )

        parts = []
        for i in range(L):
            parts.append(f"pre[{i}]={mp_per_level[i]}")
        parts.append(f"coarsest={mp_per_level[L]}")
        for i in range(L - 1, -1, -1):
            parts.append(f"post[{i}]={mp_per_level[2 * L - i]}")
        print(f"  Multiscale V-cycle ({L} levels): {', '.join(parts)}")

        self.pre_blocks = nn.ModuleList()
        self.post_blocks = nn.ModuleList()
        self.coarse_eb_encoders = nn.ModuleList()
        self.skip_projs = nn.ModuleList()

        for i in range(L):
            pre_count = mp_per_level[i]
            post_count = mp_per_level[2 * L - i]
            # World edges only exist at the finest level unless coarse world
            # edges are enabled.
            use_we = self.use_world_edges if (i == 0 or self.use_coarse_world_edges) else False

            self.pre_blocks.append(nn.ModuleList([
                GnBlock(self.latent_dim, use_world_edges=use_we)
                for _ in range(pre_count)
            ]))
            self.post_blocks.append(nn.ModuleList([
                GnBlock(self.latent_dim, use_world_edges=use_we)
                for _ in range(post_count)
            ]))
            self.coarse_eb_encoders.append(
                build_mlp(self.edge_input_size, self.latent_dim, self.latent_dim)
            )
            self.skip_projs.append(nn.Linear(2 * self.latent_dim, self.latent_dim))

        # Learned bipartite unpool (coarse → fine message passing) per level.
        from model.blocks import UnpoolBlock
        self.unpool_blocks = nn.ModuleList([
            UnpoolBlock(self.latent_dim, build_mlp) for _ in range(L)
        ])

        coarsest_count = mp_per_level[L]
        self.coarsest_blocks = nn.ModuleList([
            GnBlock(self.latent_dim, use_world_edges=self.use_coarse_world_edges)
            for _ in range(coarsest_count)
        ])

    def _build_vae_components(self, config):
        self.vae_latent_dim = int(config.get('vae_latent_dim', 32))
        # MMD kernel bandwidth mode: 'fixed' (legacy constant sigmas, saturates at
        # high vae_latent_dim) or 'median' (dimension-adaptive median heuristic).
        self.mmd_bandwidth = str(config.get('mmd_bandwidth', 'fixed')).lower().strip()
        vae_encoder_mp_layers = int(config.get('vae_encoder_mp_layers', 5))
        self.vae_graph_aware = bool(config.get('vae_graph_aware', False))
        self.vae_posterior_min_std = float(config.get('posterior_min_std', 0))
        # How z reaches the processor. 'concat' is the legacy fuser
        # Linear([x, z]) (kept for checkpoint compatibility); 'adaln' is
        # AdaLN-Zero modulation, identity at init. See model/blocks.py.
        self.z_conditioning = str(config.get('z_conditioning', 'concat')).lower().strip()
        if self.z_conditioning not in ('concat', 'adaln'):
            raise ValueError(
                f"z_conditioning must be 'concat' or 'adaln', got '{self.z_conditioning}'")
        # MMD is a two-sample statistic whose effective sample count is the
        # number of z rows it sees -- without gathering, the PER-RANK batch.
        self.mmd_gather_ranks = bool(config.get('mmd_gather_ranks', True))
        # Per-level z: one z per V-cycle level (L coarse-arm + 1 coarsest) for multiscale,
        # else one global z. Allows level-specific stochastic modulation.
        if self.use_multiscale:
            self.num_z = int(config.get('num_z', self.multiscale_levels + 1))
        else:
            self.num_z = int(config.get('num_z', 1))
        # Where z lives (model/latent.py): one per graph (global, HI-MGN-V), C
        # channels per coarsest-level node (local, HI-MGNflow's placement), or
        # both (hybrid). Everything else -- the V-cycle, the conditioning
        # modules, the objective -- is shared, so latent_type is the only
        # difference between the three.
        self.latent_type = str(config.get('latent_type', 'global')).lower().strip()
        if self.latent_type not in LATENT_TYPES:
            raise ValueError(f"latent_type must be one of {LATENT_TYPES}, got '{self.latent_type}'")
        if self.latent_type != 'global' and not self.use_multiscale:
            raise ValueError(f"latent_type '{self.latent_type}' places z on the coarsest "
                             f"V-cycle level and needs use_multiscale True")
        self.latent_ch = int(config.get('latent_ch', 4))
        self.latent_reg = str(config.get('latent_reg', 'mmd')).lower().strip()
        if self.latent_reg not in LATENT_REGS:
            raise ValueError(f"latent_reg must be one of {LATENT_REGS}, got '{self.latent_reg}'")
        # Which V-cycle levels read z_l. 'all' (default): every level, a finer
        # node reading its coarsest ancestor's z_l. 'coarsest': only the
        # coarsest level; finer levels see zeros in the z_l columns, so (hybrid)
        # they are conditioned on z_g alone. The conditioning width and every
        # parameter shape are unchanged, so the key changes behaviour, not
        # the checkpoint layout.
        self.local_inject = str(config.get('local_inject', 'all')).lower().strip()
        if self.local_inject not in LOCAL_INJECT_MODES:
            raise ValueError(f"local_inject must be one of {LOCAL_INJECT_MODES}, "
                             f"got '{self.local_inject}'")
        # lambda_mmd_g weighs the z_g MMD (default: lambda_mmd, the old summed
        # objective). The trainer multiplies the returned 'mmd' term by
        # lambda_mmd, so _mmd scales its z_g part by lambda_mmd_g / lambda_mmd.
        # 0 drops the z_g MMD entirely (no gather, no kernel): z_g is then
        # shaped only by reconstruction and the prior. Hybrid only: with
        # global z_g is the whole latent and lambda_mmd already weighs it.
        self.mmd_g_scale = 1.0
        if self.latent_reg == 'mmd' and self.latent_type == 'hybrid':
            lam = float(config.get('lambda_mmd', 1.0))
            lam_g = float(config.get('lambda_mmd_g', lam))
            if lam_g < 0.0:
                raise ValueError(f'lambda_mmd_g must be >= 0, got {lam_g}')
            if lam_g != lam and lam == 0.0:
                raise ValueError('lambda_mmd_g != lambda_mmd needs lambda_mmd > 0 '
                                 '(the z_g weight is applied relative to it)')
            if lam_g != lam:
                self.mmd_g_scale = lam_g / lam
        # mmd_cond_width w > 0 (latent_reg mmd): the MMD compares the pairs
        # (condition, z) with (condition, N(0,I)) instead of z alone, through a
        # product kernel whose condition part is an RBF of width w times the
        # median distance (_mmd_cond_kernel). The plain MMD asks the AGGREGATE
        # q(z) over every geometry to be N(0,I), which allows each geometry's
        # draws to sit in their own corner; this one asks q(z | geometry) to be
        # N(0,I) for every geometry, so z keeps what the input does not tell.
        # Smaller w compares only near-identical inputs; large w tends to the
        # plain MMD. 0 (default) is the plain MMD. Training only.
        self.mmd_cond_width = float(config.get('mmd_cond_width', 0) or 0)
        if self.mmd_cond_width < 0:
            raise ValueError(f'mmd_cond_width must be >= 0, got {self.mmd_cond_width}')
        if self.mmd_cond_width > 0 and self.latent_reg != 'mmd':
            raise ValueError("mmd_cond_width needs latent_reg mmd")
        # local_dropout p: in training, each graph's z_l is withheld from the
        # processor (zeros at every level) with probability p, so that graph is
        # reconstructed from z_g alone. Without it nothing asks z_g to carry
        # anything: z_l already holds the whole draw, and the processor learns
        # to read only that. Only what the processor reads changes: the
        # regularizer and the posterior the prior is fitted to keep the full
        # z_l. Hybrid only (local has no z_g to fall back on); no parameters;
        # off in eval and whenever z comes from outside.
        p_drop = float(config.get('local_dropout', 0.0))
        if not 0.0 <= p_drop < 1.0:
            raise ValueError(f'local_dropout must be in [0, 1), got {p_drop}')
        self.local_dropout = p_drop if self.latent_type == 'hybrid' else 0.0
        # Set per epoch by the trainer during `local_warmup_epochs`: every
        # graph's z_l is withheld (local_dropout 1), so the processor first
        # learns to read z_g. Plain attribute, off in eval.
        self.local_withhold_all = False
        # posterior_max_std_g: cap on the z_g posterior std (0 = none), so z_g
        # cannot stay a channel whose noise swamps its mean.
        self.posterior_max_std_g = float(config.get('posterior_max_std_g', 0) or 0)
        if self.posterior_max_std_g < 0:
            raise ValueError(f'posterior_max_std_g must be >= 0, got {self.posterior_max_std_g}')
        if 0 < self.posterior_max_std_g < self.vae_posterior_min_std:
            raise ValueError(f'posterior_max_std_g ({self.posterior_max_std_g}) must be >= '
                             f'posterior_min_std ({self.vae_posterior_min_std})')
        if self.latent_type == 'local':
            self.posterior_max_std_g = 0.0
        # Width of the vector each conditioning module reads per node.
        self.z_cond_dim = {
            'global': self.vae_latent_dim,
            'local': self.latent_ch,
            'hybrid': self.latent_ch + self.vae_latent_dim,
        }[self.latent_type]
        if self.noise_mode:
            # Withholding z_l is a posterior-side device; plain noise has no
            # z_g that must learn to carry anything on its own.
            self.local_dropout = 0.0
            print(f"  Noise latent ({self.latent_type}): z ~ N(0, I)"
                  + ("" if self.latent_type == 'local' else f", z_g {self.num_z} slots x {self.vae_latent_dim}")
                  + ("" if self.latent_type == 'global' else f", z_l {self.latent_ch} ch per coarsest node")
                  + ("" if self.latent_type == 'global' or self.local_inject == 'all'
                     else f", z_l injected at the {self.local_inject} level only")
                  + "; no posterior encoder, no prior")
        else:
            self._build_posterior_encoder(config, vae_encoder_mp_layers)
        print(f"  VAE z conditioning: {self.z_conditioning}")

        if not self.use_multiscale:
            self.z_fusers = self._build_z_conditioners(self.message_passing_num)
        else:
            L = self.multiscale_levels
            self.ms_z_fusers_pre = nn.ModuleList()
            self.ms_z_fusers_post = nn.ModuleList()
            for i in range(L):
                self.ms_z_fusers_pre.append(
                    self._build_z_conditioners(self.mp_per_level[i]))
                self.ms_z_fusers_post.append(
                    self._build_z_conditioners(self.mp_per_level[2 * L - i]))
            self.ms_z_fusers_coarsest = self._build_z_conditioners(self.mp_per_level[L])

        # Which field row the peak-to-valley term scores. 2 = z_disp in the
        # (x_disp, y_disp, z_disp) state block, the row the warpage metric reads.
        self.pv_channel = int(self.config.get('pv_channel', 2))
        if not 0 <= self.pv_channel < self.node_output_size:
            raise ValueError(
                f'pv_channel {self.pv_channel} is outside the '
                f'{self.node_output_size} output rows.')
        print(f"  VAE: ENABLED (z_dim={self.vae_latent_dim}"
              + (", stochastic_mode noise)" if self.noise_mode
                 else f", vae_encoder_mp_layers={vae_encoder_mp_layers})"))

    def _build_posterior_encoder(self, config, vae_encoder_mp_layers):
        """q(z | y, g) of stochastic_mode vae."""
        self.vae_encoder = GNNVariationalEncoder(
            self.node_output_size, self.edge_input_size,
            self.latent_dim, self.vae_latent_dim, num_mp_layers=vae_encoder_mp_layers,
            node_input_size=self.node_input_size,
            graph_aware=self.vae_graph_aware,
            posterior_min_std=self.vae_posterior_min_std,
            num_z=self.num_z,
            latent_type=self.latent_type,
            latent_ch=self.latent_ch,
            local_mp_layers=int(config.get('vae_local_mp_layers', 2)),
            posterior_max_std_g=self.posterior_max_std_g,
        )
        self.vae_encoder.use_checkpointing = self.use_checkpointing
        print(f"  VAE latent: {self.latent_type}"
              + ("" if self.latent_type == 'local' else f" (z_g {self.num_z} slots x {self.vae_latent_dim})")
              + ("" if self.latent_type == 'global' else f" (z_l {self.latent_ch} ch per coarsest node)")
              + f", regularizer {self.latent_reg}"
              + ("" if self.latent_type != 'hybrid' or self.mmd_g_scale == 1.0
                 else f" (z_g MMD x{self.mmd_g_scale:g})")
              + ("" if self.latent_type == 'global' or self.local_inject == 'all'
                 else f", z_l injected at the {self.local_inject} level only")
              + ("" if self.local_dropout == 0.0
                 else f", z_l withheld from {self.local_dropout:g} of the training graphs")
              + ("" if self.mmd_cond_width == 0.0
                 else f", MMD conditioned on the input (width {self.mmd_cond_width:g})"))
        if self.vae_graph_aware:
            print(f"  VAE encoder: graph-aware (x [N,{self.node_input_size}] fused with y [N,{self.node_output_size}])")
        print(f"  VAE posterior σ floor: {self.vae_posterior_min_std}"
              + ("" if self.posterior_max_std_g == 0.0
                 else f", z_g σ cap: {self.posterior_max_std_g}"))

    # ── VAE helpers ──────────────────────────────────────────────────────────

    def _build_z_conditioners(self, count):
        """One z-conditioning module per processor block.

        Both kinds live under the same attribute names, so a checkpoint saved
        with the other kind fails with a clean missing/unexpected-key error
        rather than a silent shape mismatch (their parameter paths differ:
        `...0.weight` for concat vs `...0.net.1.weight` for adaln).
        """
        if self.z_conditioning == 'adaln':
            return nn.ModuleList([
                AdaLNZero(self.latent_dim, self.z_cond_dim) for _ in range(count)
            ])
        return nn.ModuleList([
            nn.Linear(self.latent_dim + self.z_cond_dim, self.latent_dim)
            for _ in range(count)
        ])

    def reset_z_conditioning(self):
        """Restore every AdaLN-Zero head to the identity. No-op for 'concat'."""
        for m in self.modules():
            if isinstance(m, AdaLNZero):
                m.reset_identity()

    def _fuse_z(self, x, z_per_node, fuse_layer):
        return fuse_layer(torch.cat([x, z_per_node], dim=-1))

    def _encode_vae(self, original_y, original_x, original_edge_index, original_edge_attr,
                    original_batch, N, device, dtype, use_posterior, fixed_z=None,
                    coarse=None):
        """Produce z: posterior sample, external z, or N(0,I).

        global: a plain [B, num_z, D] tensor. local/hybrid: a Latent(g, l)
        (model/latent.py), which needs `coarse` = coarsest_view(...).

        The losses dict always carries both 'mmd' and 'kl'; the one `latent_reg`
        does not select is a zero, so callers that only read 'mmd' keep working.
        """
        zero = torch.zeros((), device=device, dtype=torch.float32)
        empty_losses = {'mmd': zero, 'kl': zero, 'mu': None, 'logvar': None}
        if fixed_z is not None:
            if isinstance(fixed_z, Latent):
                return fixed_z.to(device=device, dtype=dtype), empty_losses
            z = fixed_z.to(device=device, dtype=dtype)
            # External callers (rollout with N(0,I)) may pass [B, D]; expand to
            # [B, num_z, D] by replicating the same z across all per-level slots.
            if z.dim() == 2:
                z = z.unsqueeze(1).expand(-1, self.num_z, -1).contiguous()
            return z, empty_losses
        if use_posterior and original_y is not None:
            batch = (original_batch if original_batch is not None
                     else torch.zeros(N, dtype=torch.long, device=device))
            z, mu, logvar = self.vae_encoder(
                original_y, original_edge_index, original_edge_attr, batch,
                x=(original_x if self.vae_graph_aware else None),
                coarse=coarse,
            )
            losses = {'mmd': zero, 'kl': zero, 'mu': mu, 'logvar': logvar}
            if self.latent_reg == 'kl':
                losses['kl'] = self._kl(mu, logvar)
            elif self.mmd_cond_width > 0:
                losses['mmd'] = self._mmd(
                    z, cond=self._mmd_condition(original_x, original_edge_index,
                                                original_edge_attr, batch, z),
                    row_batch=None if coarse is None else coarse['batch'])
            else:
                losses['mmd'] = self._mmd(z)
            return z, losses
        B = int(original_batch.max().item()) + 1 if original_batch is not None else 1
        return self._standard_normal_z(B, coarse, device, dtype), empty_losses

    def _standard_normal_z(self, B, coarse, device, dtype):
        """A draw from N(0, I) in this model's latent layout."""
        if self.latent_type == 'global':
            return torch.randn(B, self.num_z, self.vae_latent_dim, device=device, dtype=dtype)
        z_l = torch.randn(coarse['n_c'], self.latent_ch, device=device, dtype=dtype)
        z_g = (torch.randn(B, self.num_z, self.vae_latent_dim, device=device, dtype=dtype)
               if self.latent_type == 'hybrid' else None)
        return Latent(z_g, z_l)

    def _mmd_condition(self, x, edge_index, edge_attr, batch, z):
        """[B, F] per-graph summary of the input the prior conditions on.

        Mean and std over each graph's nodes of every node input feature, and
        over its edges of every edge feature (relative positions and lengths,
        so the size and proportions of the geometry). Fixed and detached: a
        learned summary could make every graph look alike and switch the
        conditioning off.
        """
        if isinstance(z, Latent):
            B = (z.g.shape[0] if z.g is not None
                 else int(batch.max().item()) + 1)
        else:
            B = z.shape[0]

        def stats(v, index):
            v = v.float()
            m = pool_features(v, index, B)
            # A column constant inside each graph (thickness, the imposed
            # displacement) must give sd 0: the batch standardization of
            # _mmd_cond_kernel would turn float32 round-off into a live
            # column. So the std is centred before squaring, and the mean of
            # ~1e5 fp32 values (off by ~1e-4) is corrected by the mean of
            # the residuals first.
            m = m + pool_features(v - m[index], index, B)
            sd = pool_features((v - m[index]).pow(2), index, B).sqrt()
            return [m, sd]

        parts = stats(x, batch) + stats(edge_attr, batch[edge_index[0]])
        return torch.cat(parts, dim=-1).detach()

    def _mmd_cond_kernel(self, cond):
        """[n, n] RBF kernel between per-graph conditions [n, F].

        Each feature is standardized over the n graphs; the squared width is
        mmd_cond_width times the median squared distance between two graphs.
        """
        n = cond.shape[0]
        if n < 2:
            return cond.new_ones(n, n)
        c = cond.float()
        c = (c - c.mean(dim=0)) / c.std(dim=0, unbiased=False).clamp(min=1e-3)
        d2 = torch.cdist(c, c).pow(2)
        off = ~torch.eye(n, dtype=torch.bool, device=c.device)
        med = d2[off].median().clamp(min=1e-6)
        return torch.exp(-d2 / (self.mmd_cond_width * med))

    def _mmd(self, z, cond=None, row_batch=None):
        """MMD(q(z), N(0,I)) per part, summed.

        cond [B, F] (mmd_cond_width > 0): per-graph conditions; each part then
        uses the conditional statistic of GNNVariationalEncoder.mmd_loss, the
        z_l rows reading their graph's condition through row_batch.

        z_g (one row per graph) is gathered across ranks as before. z_l has a
        row per coarsest node -- its own aggregate posterior over every cluster
        of the batch -- and is NOT gathered: the row count differs per rank, and
        a single batch already holds hundreds of rows. Above
        LOCAL_MMD_MAX_ROWS it is subsampled, since MMD costs rows^2.

        The z_g term is scaled by mmd_g_scale (lambda_mmd_g / lambda_mmd) and
        skipped at 0; every rank holds the same config, so the gather stays
        collective-consistent.
        """
        if not isinstance(z, Latent):
            z_mmd = z.float()
            if self.mmd_gather_ranks:
                z_mmd = gather_across_ranks(z_mmd)
                if cond is not None:
                    cond = gather_across_ranks(cond)
            if cond is None:
                return GNNVariationalEncoder.mmd_loss(z_mmd, bandwidth=self.mmd_bandwidth)
            return GNNVariationalEncoder.mmd_loss(
                z_mmd, bandwidth=self.mmd_bandwidth, cond_kernel=self._mmd_cond_kernel(cond))
        total = torch.zeros((), device=z.l.device, dtype=torch.float32)
        if z.g is not None and self.mmd_g_scale > 0.0:
            mmd_g = self._mmd(z.g, cond)
            total = total + (mmd_g if self.mmd_g_scale == 1.0 else self.mmd_g_scale * mmd_g)
        z_l = z.l.float()
        keep = None
        if z_l.shape[0] > LOCAL_MMD_MAX_ROWS:
            keep = torch.randperm(z_l.shape[0], device=z_l.device)[:LOCAL_MMD_MAX_ROWS]
            z_l = z_l[keep]
        if cond is None:
            return total + GNNVariationalEncoder.mmd_loss(z_l, bandwidth=self.mmd_bandwidth)
        rows = row_batch if keep is None else row_batch[keep]
        k_l = self._mmd_cond_kernel(cond)[rows][:, rows]
        return total + GNNVariationalEncoder.mmd_loss(z_l, bandwidth=self.mmd_bandwidth,
                                                      cond_kernel=k_l)

    @staticmethod
    def _kl(mu, logvar):
        """Per-sample KL(q(z|y) || N(0,I)), per-coordinate mean, summed over parts."""
        if not isinstance(mu, Latent):
            return kl_to_standard_normal(mu, logvar)
        return sum(kl_to_standard_normal(m, lv)
                   for m, lv in zip(mu, logvar) if m is not None)

    def posterior(self, graph):
        """q(z | y): (z, mu, logvar) for a raw (pre-encoder) normalized graph.

        What _encode_vae computes on the posterior path, without the rest of
        the forward -- used to fit / train the prior against the posterior.
        """
        if self.vae_encoder is None:
            raise RuntimeError('this model has no posterior encoder '
                               '(use_vae off, or stochastic_mode noise)')
        batch = getattr(graph, 'batch', None)
        if batch is None:
            batch = torch.zeros(graph.x.shape[0], dtype=torch.long, device=graph.x.device)
        coarse = (coarsest_view(graph, self.multiscale_levels)
                  if self.latent_type != 'global' else None)
        return self.vae_encoder(
            graph.y, graph.edge_index, graph.edge_attr, batch,
            x=(graph.x if self.vae_graph_aware else None), coarse=coarse,
        )

    def standard_normal_z(self, graph):
        """N(0, I) in this model's latent layout for a raw batched graph."""
        coarse = (coarsest_view(graph, self.multiscale_levels)
                  if self.latent_type != 'global' else None)
        B = int(getattr(graph, 'num_graphs', 1) or 1)
        return self._standard_normal_z(B, coarse, graph.x.device, graph.x.dtype)

    def _level_z(self, z, level, batch_level, maps):
        """z broadcast onto the nodes of V-cycle `level` (0 = fine).

        global: slot min(level, num_z-1) of z_g, per graph. local: z_l of each
        node's coarsest ancestor (the coarsest level reads z_l directly).
        hybrid: [z_l(ancestor) | z_g slot]. With local_inject 'coarsest' the
        z_l columns of every finer level are zero.
        """
        if not isinstance(z, Latent):
            return broadcast_rows(z[:, min(level, z.shape[1] - 1), :], batch_level)
        if level not in maps:
            z_l = z.l
        elif self.local_inject == 'coarsest':
            z_l = z.l.new_zeros(maps[level].shape[0], z.l.shape[1])
        else:
            z_l = broadcast_rows(z.l, maps[level])
        if z.g is None:
            return z_l
        z_g = broadcast_rows(z.g[:, min(level, z.g.shape[1] - 1), :], batch_level)
        return torch.cat([z_l, z_g], dim=-1)

    def _withhold_local(self, z, coarse):
        """local_dropout: zero the z_l of a random share of the batch's graphs.

        Whole graphs, not single coarse nodes: a graph that keeps part of its
        z_l can still read the draw from that part. Zeros rather than noise,
        so "no z_l" is a value the posterior (N(0, I)-shaped) almost never
        emits and the processor can tell the two cases apart.
        """
        keep = torch.rand(z.g.shape[0], device=z.l.device) >= self.local_dropout
        return Latent(z.g, z.l * keep[coarse['batch']].unsqueeze(-1).to(z.l.dtype))

    @staticmethod
    def _num_graphs(z, batch, num_graphs=None):
        """Graphs in the batch. A PyG Batch's `num_graphs` is a host int; the
        batch-vector fallback costs a GPU sync."""
        if not isinstance(z, Latent):
            return z.shape[0]
        if z.g is not None:
            return z.g.shape[0]
        if num_graphs is not None:
            return int(num_graphs)
        return int(batch.max().item()) + 1

    def _pv_loss(self, predicted, original_y, batch, B):
        """MSE on the per-graph PEAK-TO-VALLEY of the DECODED field.

        On SAOI the scored statistic is max(z_disp) - min(z_disp) over a part's
        nodes, and this puts gradient directly on it rather than hoping a
        node-wise MSE reaches the extremes on its own. Elsewhere it is only an
        auxiliary: it acts on the single `pv_channel`, so on ex3 (scored by the
        peak displacement magnitude max|u| over all components) it is not the
        scored statistic.

        It replaces a head that regressed per-graph [mean, std] FROM z. That
        head could not move the measured dispersion for three reasons, and this
        term fixes each: it reads the DECODER OUTPUT (nothing tied a z-readout
        to the field the rollout writes), it uses the extreme-value statistic
        that is actually scored (not a node-axis std), and because each
        posterior sample comes from a DIFFERENT realization of the part,
        tracking that realization's own peak-to-valley is what creates the
        z -> spread sensitivity that `sd_ratio` measures.

        `graph.y` is a channel-wise z-score of the field and the mean cancels in
        a difference, so max-min here is the true peak-to-valley divided by that
        channel's sigma -- a constant, absorbed into `beta_aux`. No
        denormalization needed, and no extra forward: `predicted` is already
        materialised for the reconstruction term.

        It equals the field's peak-to-valley only where the model predicts the
        ABSOLUTE field, i.e. the static (num_timesteps == 1) case where
        mesh_dataset sets `target_delta = y_raw.copy()`. For T > 1 `graph.y` is
        a step delta, so the term fits the INCREMENT's peak-to-valley; the
        training loop prints a warning for that combination but does not
        refuse it.
        """
        if original_y is None or not self.training:
            return 0.0
        # `batch` must index the FINE level, the same rows as `predicted`. On the
        # multiscale path the caller has a variable that gets coarsened per level,
        # and passing that one silently scores the wrong nodes whenever the sizes
        # happen to agree. Say so instead.
        if batch.shape[0] != predicted.shape[0]:
            raise RuntimeError(
                f"_pv_loss got a batch index of {batch.shape[0]} for "
                f"{predicted.shape[0]} predicted nodes. It needs the FINE-level "
                f"index (batch_bc from _prepare_z), not a coarsened one.")
        c = self.pv_channel
        pred_c = predicted[:, c].float()
        true_c = original_y[:, c].float()
        pv_pred = (scatter(pred_c, batch, dim=0, dim_size=B, reduce='max')
                   - scatter(pred_c, batch, dim=0, dim_size=B, reduce='min'))
        pv_true = (scatter(true_c, batch, dim=0, dim_size=B, reduce='max')
                   - scatter(true_c, batch, dim=0, dim_size=B, reduce='min'))
        return torch.nn.functional.mse_loss(pv_pred, pv_true)

    def _prepare_z(self, graph, original_y, original_x, original_edge_index,
                   original_edge_attr, original_batch, use_posterior, fixed_z,
                   coarse=None, maps=None):
        """Shared VAE step for both processor paths.

        Returns (z, z_per_node for the fine level, batch index, vae_losses
        dict). z is [B, num_z, D] for global, a Latent for local/hybrid. The
        peak-to-valley term needs the decoded field, so it is computed by the
        callers after `self.decoder(...)`, not here.
        """
        N = graph.x.shape[0]
        device = graph.x.device
        batch_bc = (original_batch if original_batch is not None
                    else torch.zeros(N, dtype=torch.long, device=device))
        z, vae_losses = self._encode_vae(
            original_y, original_x, original_edge_index, original_edge_attr,
            original_batch, N, device, graph.x.dtype, use_posterior, fixed_z=fixed_z,
            coarse=coarse,
        )
        # 'mu' is set only on the posterior path; the losses above already hold
        # the full posterior, so withholding z_l here reaches the processor alone.
        if self.training and vae_losses['mu'] is not None and isinstance(z, Latent) \
                and z.g is not None and z.l is not None:
            if self.local_withhold_all:
                z = Latent(z.g, torch.zeros_like(z.l))
            elif self.local_dropout > 0.0:
                z = self._withhold_local(z, coarse)
        if isinstance(z, Latent):
            z_per_node = self._level_z(z, 0, batch_bc, maps)
        else:
            z_per_node = broadcast_rows(z[:, 0, :] if z.dim() == 3 else z, batch_bc)
        return z, z_per_node, batch_bc, vae_losses

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, graph, use_posterior=None, fixed_z=None):
        if use_posterior is None:
            use_posterior = self.training and self.use_vae
        if self.noise_mode:
            # No posterior exists: z is N(0, I) in training and inference alike.
            use_posterior = False

        if not self.use_multiscale:
            return self._forward_flat(graph, use_posterior, fixed_z)
        return self._forward_multiscale(graph, use_posterior, fixed_z)

    def _forward_flat(self, graph, use_posterior, fixed_z):
        original_y = getattr(graph, 'y', None)
        original_x = graph.x
        original_batch = getattr(graph, 'batch', None)
        original_edge_attr = graph.edge_attr
        original_edge_index = graph.edge_index

        graph = self.encoder(graph)

        vae_losses = {'mmd': torch.zeros((), device=graph.x.device, dtype=torch.float32)}
        aux_loss = 0.0
        z_per_node = None
        z = None
        batch_bc = None
        if self.use_vae:
            z, z_per_node, batch_bc, vae_losses = self._prepare_z(
                graph, original_y, original_x, original_edge_index,
                original_edge_attr, original_batch, use_posterior, fixed_z,
            )

        graph = self._run_processor_blocks(
            self.processer_list, graph,
            self.z_fusers if self.use_vae else None, z_per_node,
        )

        predicted = self.decoder(graph)
        if self.use_vae:
            aux_loss = self._pv_loss(predicted, original_y, batch_bc, z.shape[0])
        return predicted, vae_losses, aux_loss

    def _forward_multiscale(self, graph, use_posterior, fixed_z):
        L = self.multiscale_levels
        num_graphs = getattr(graph, 'num_graphs', None) if hasattr(graph, 'batch') else None

        original_y = getattr(graph, 'y', None)
        original_x = graph.x
        original_batch = getattr(graph, 'batch', None)
        original_edge_attr = graph.edge_attr
        original_edge_index = graph.edge_index

        level_data = self._extract_level_data(graph, L)
        actual_levels = len(level_data)
        # local/hybrid: the coarsest level's topology (for the posterior's local
        # heads) and each level's map to its coarsest ancestor (for injection),
        # read before the encoder drops the custom attributes.
        coarse = maps = None
        if self.use_vae and self.latent_type != 'global':
            coarse = coarsest_view(graph, L)
            maps = coarsest_parent_maps(level_data)

        graph = self.encoder(graph)

        vae_losses = {'mmd': torch.zeros((), device=graph.x.device, dtype=torch.float32)}
        aux_loss = 0.0
        z = None
        current_z_per_node = None
        current_batch = None
        # Held separately because the descending arm COARSENS current_batch at
        # every level; the decoder output is fine-level, so anything scoring it
        # needs the index as it was before that loop ran.
        fine_batch = None
        if self.use_vae:
            z, current_z_per_node, current_batch, vae_losses = self._prepare_z(
                graph, original_y, original_x, original_edge_index,
                original_edge_attr, original_batch, use_posterior, fixed_z,
                coarse=coarse, maps=maps,
            )
            fine_batch = current_batch

        # Descending arm (fine → coarse)
        skip_states = []
        current_graph = graph

        for i in range(actual_levels):
            z_fusers_pre = self.ms_z_fusers_pre[i] if (self.use_vae and current_z_per_node is not None) else None
            current_graph = self._run_processor_blocks(
                self.pre_blocks[i], current_graph, z_fusers_pre, current_z_per_node, level=i
            )

            use_we_here = self.use_world_edges and (i == 0 or self.use_coarse_world_edges)
            skip_states.append({
                'x': current_graph.x,
                'edge_attr': current_graph.edge_attr,
                'edge_index': current_graph.edge_index,
                'w_attr': getattr(current_graph, 'world_edge_attr', None) if use_we_here else None,
                'w_idx': getattr(current_graph, 'world_edge_index', None) if use_we_here else None,
                'z_per_node': current_z_per_node,
            })

            ld = level_data[i]
            # The coarse edge encoder runs on level i+1's edges.
            current_graph = self._coarsen_level(
                current_graph, ld, i, self._ckpt_level(i + 1))

            if self.use_vae and z is not None:
                current_batch = scatter(current_batch, ld['ftc'], dim=0, dim_size=ld['n_c'], reduce='min')
                # Advance to the next z slot (level i+1, or the coarsest slot when
                # i == L-1); local/hybrid also re-index z_l onto level i+1.
                current_z_per_node = self._level_z(z, i + 1, current_batch, maps or {})

        # Coarsest level
        z_fusers_coarsest = self.ms_z_fusers_coarsest if (self.use_vae and current_z_per_node is not None) else None
        current_graph = self._run_processor_blocks(
            self.coarsest_blocks, current_graph, z_fusers_coarsest, current_z_per_node,
            level=actual_levels,
        )

        # Ascending arm (coarse → fine): learned bipartite unpool + skip merge
        for i in range(actual_levels - 1, -1, -1):
            ld = level_data[i]
            src, dst = ld['up_ei']
            rel_pos = ld['fine_pos'][dst] - ld['coarse_centroid'][src]
            skip = skip_states[i]
            args = (i, current_graph.x, skip['x'], ld['up_ei'], rel_pos)
            if self._ckpt_level(i):
                # Keeps only the inputs; the fine-level [E_up, 2D+3] messages
                # are rebuilt in backward.
                h_merged = checkpoint(self._unpool_merge, *args)
            else:
                h_merged = self._unpool_merge(*args)
            current_graph = Data(x=h_merged, edge_attr=skip['edge_attr'], edge_index=skip['edge_index'])
            use_we_here = self.use_world_edges and (i == 0 or self.use_coarse_world_edges)
            if use_we_here and skip['w_attr'] is not None:
                current_graph.world_edge_attr  = skip['w_attr']
                current_graph.world_edge_index = skip['w_idx']

            level_z_per_node = skip_states[i].get('z_per_node') if self.use_vae else None
            z_fusers_post = self.ms_z_fusers_post[i] if (self.use_vae and level_z_per_node is not None) else None
            current_graph = self._run_processor_blocks(
                self.post_blocks[i], current_graph, z_fusers_post, level_z_per_node, level=i
            )

        predicted = self.decoder(current_graph)
        if self.use_vae:
            aux_loss = self._pv_loss(predicted, original_y, fine_batch,
                                     self._num_graphs(z, fine_batch, num_graphs))
        return predicted, vae_losses, aux_loss

    def _coarsen_level(self, graph, ld, i, checkpointed):
        """Level i's graph pooled onto level i+1: node features, encoded coarse
        edges and (when enabled) the coarse world edges."""
        if 'seeds' in ld:
            # Inherit mode: coarse node IS the seed → pool is a gather.
            h_coarse = graph.x[ld['seeds']]
        else:
            h_coarse = pool_features(graph.x, ld['ftc'], ld['n_c'])
        e_coarse = run_mlp(self.coarse_eb_encoders[i], ld['c_ea'], checkpointed)
        coarse_graph = Data(x=h_coarse, edge_attr=e_coarse, edge_index=ld['c_ei'])
        if self.use_coarse_world_edges and ld['c_we_idx'] is not None and ld['c_we_idx'].shape[1] > 0:
            coarse_graph.world_edge_attr  = ld['c_we_attr']
            coarse_graph.world_edge_index = ld['c_we_idx']
        return coarse_graph

    @torch.no_grad()
    def geometry_features(self, graph):
        """What the V-cycle holds on its coarsest level before any latent is read.

        The descending arm only (encoder, every level's pre-blocks, the pools),
        run at z = 0 and without gradient: [n_c, latent_dim], one row per
        coarsest node, i.e. the input of the coarsest blocks. A function of the
        input graph alone, whatever the latent type or `local_inject`.

        `prior_trunk decoder` conditions the coarse prior on it. It is a second
        pass over the descending arm (forward only, nothing kept for backward);
        the weights are the simulator's, and the prior's loss does not reach
        them through this path.
        """
        if not self.use_multiscale:
            raise RuntimeError('geometry_features needs use_multiscale True')
        L = self.multiscale_levels
        level_data = self._extract_level_data(graph, L)
        batch = getattr(graph, 'batch', None)
        if batch is None:
            batch = torch.zeros(graph.x.shape[0], dtype=torch.long, device=graph.x.device)
        z = maps = None
        if self.use_vae:
            B = int(getattr(graph, 'num_graphs', 0) or (int(batch.max().item()) + 1))
            dev, dtype = graph.x.device, graph.x.dtype
            if self.latent_type == 'global':
                z = torch.zeros(B, self.num_z, self.vae_latent_dim, device=dev, dtype=dtype)
            else:
                maps = coarsest_parent_maps(level_data)
                n_c = level_data[len(level_data) - 1]['n_c']
                z = Latent(
                    torch.zeros(B, self.num_z, self.vae_latent_dim, device=dev, dtype=dtype)
                    if self.latent_type == 'hybrid' else None,
                    torch.zeros(n_c, self.latent_ch, device=dev, dtype=dtype))
        adaln = self.use_vae and self.z_conditioning == 'adaln'
        current = self.encoder(graph)
        z_per_node = None if z is None else self._level_z(z, 0, batch, maps)
        for i in range(len(level_data)):
            current = run_graph_blocks(
                self.pre_blocks[i], current,
                z_fusers=self.ms_z_fusers_pre[i] if z is not None else None,
                z_per_node=z_per_node, adaln=adaln, checkpointed=False)
            ld = level_data[i]
            current = self._coarsen_level(current, ld, i, False)
            if z is not None:
                batch = scatter(batch, ld['ftc'], dim=0, dim_size=ld['n_c'], reduce='min')
                z_per_node = self._level_z(z, i + 1, batch, maps or {})
        return current.x

    def _unpool_merge(self, i, h_coarse, h_skip, up_ei, rel_pos):
        """Level i's learned unpool, then the skip merge."""
        from model import compiled_block
        out = compiled_block.run_unpool(self.unpool_blocks[i], self.skip_projs[i],
                                        h_coarse, h_skip, up_ei, rel_pos)
        if out is not None:
            return out
        h_up = self.unpool_blocks[i](
            h_coarse=h_coarse,
            h_fine_skip=h_skip,
            unpool_edge_index=up_ei,
            rel_pos=rel_pos,
        )
        return split_linear(self.skip_projs[i], [(h_skip, None), (h_up, None)])

    def _extract_level_data(self, graph, L):
        """Extract per-level coarsening topology from graph before encoder drops custom attrs."""
        level_data = {}
        for i in range(L):
            ftc_key = f'fine_to_coarse_{i}'
            if not hasattr(graph, ftc_key):
                break
            centroid = graph[f'coarse_centroid_{i}']
            ld = {
                'ftc': graph[ftc_key],
                'c_ei': graph[f'coarse_edge_index_{i}'],
                'c_ea': graph[f'coarse_edge_attr_{i}'],
                # Read the coarse node count off a shape, not off the GPU:
                # int(num_coarse_{i}.sum()) forces a CPU<->GPU sync per level on
                # every forward. coarse_centroid_{i} has exactly num_coarse rows
                # (batching concatenates both), so this is the same number.
                'n_c': centroid.shape[0],
                'c_we_idx': getattr(graph, f'coarse_world_edge_index_{i}', None),
                'c_we_attr': getattr(graph, f'coarse_world_edge_attr_{i}', None),
                'up_ei': graph[f'unpool_edge_index_{i}'],
                'coarse_centroid': centroid,
                'fine_pos': graph.pos if i == 0 else graph[f'coarse_centroid_{i - 1}'],
            }
            seed_key = f'coarse_seed_idx_{i}'
            if hasattr(graph, seed_key) and graph[seed_key] is not None:
                ld['seeds'] = graph[seed_key]
            level_data[i] = ld
        return level_data

    def _ckpt_level(self, level):
        """Checkpoint V-cycle `level` (0 = fine)? Only the fine level is.

        Checkpointing pays one extra forward per region in backward to drop
        that region's activations. On a coarse level (ex3: 4096 and 256 nodes
        per graph against ~73k) the activations are a few percent of the fine
        level's, while the recompute costs as many kernel launches as on the
        fine level, and the step is launch-bound there. Values are the same
        either way.
        """
        return self.use_checkpointing and self.training and level == 0

    def _run_processor_blocks(self, blocks, graph, z_fusers, z_per_node, level=0):
        """A list of GnBlocks with optional per-block z injection, on tensors
        (one Data out), one checkpoint per block when training with
        `use_checkpointing` on the fine level (see _ckpt_level)."""
        return run_graph_blocks(
            blocks, graph, z_fusers=z_fusers, z_per_node=z_per_node,
            adaln=(self.use_vae and self.z_conditioning == 'adaln'),
            checkpointed=self._ckpt_level(level),
        )

    def set_checkpointing(self, enabled: bool):
        self.use_checkpointing = enabled
        self.encoder.use_checkpointing = enabled
        if getattr(self, 'vae_encoder', None) is not None:
            self.vae_encoder.use_checkpointing = enabled
