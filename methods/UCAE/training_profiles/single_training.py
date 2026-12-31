"""Stage 1 (design note 6): train encoder + decoder together by reconstructing table A and table B of every sample.

A sample: a dataset drawn with P ~ (its number of analyses)^dataset_sampling_power, then an analysis, then a time n
(time 0 = unloaded state / initial condition with probability time0_share, else one of the later stored times);
table A at n and table B of the step leading to n (Analysis.stage1_pair). Statistics come from the full tables;
optionally only max_nodes random nodes are kept: a block of the fixed random node order of the analysis, from a random
start (with use_data_cache only that block is read, with precomputed statistics). Training samples may be seen in
another frame (augment_rotation, augment_shift; general_modules/augment.py): an exact rotation / reflection of the
whole analysis and a shift of the origin, and with channel_subset only some channels of table A
(general_modules/channel_subset.py). Validation and train_fixed batches are never augmented.

One epoch = one pass over the training data: every training analysis once, in a new random order every epoch
(general_modules/epoch_order.py; the datasets are pooled, so dataset_sampling_power is not used in training), i.e.
ceil(analyses / (batch_size x grad_accum_steps)) optimizer steps. Batch number i is fixed by (seed, i), so a resumed run
sees the same batches. A step uses grad_accum_steps batches of batch_size samples (same gradient as one large batch, less memory).
Warmup (warmup_epochs) then cosine to 0, per step.

Every val_interval epochs and at the last epoch, per dataset: the stage-1 loss on val_batches fixed batches of its
<file>_infer.h5 (valid) and of its training file (train_fixed, same size, model in eval mode), so the gap between the
two shows memorization per dataset. Valid in the epoch log = mean over the datasets; the parts per dataset go to
loss_parts.log. The latest model is saved then.
"""
import math
import os
import time

import numpy as np
import torch

from general_modules import data, training_check
from general_modules.augment import augment_pair, group_moments
from general_modules.batch import make_batch
from general_modules.channel_subset import partial_a, subset_a
from general_modules.epoch_order import EpochOrder
from general_modules.names import NAMES
from general_modules.preprocess import normalize, statistics
from general_modules.resume_state import TrainingResume
from model.ucae import UCAE, stage1_loss
from training_profiles.setup import (CostLog, EpochProgress, delete_cache_at_end, device_of, init_log_file, kept_checkpoint,
                                     open_sets, set_matmul_precision, set_threads)


class Sampler:
    """Random stage-1 samples. Dataset d is drawn with probability ~ (number of its analyses)^power."""
    def __init__(self, sets, max_nodes=0, time0_share=0.0, power=0.0, rotate=False, shift=0.0, subset=False,
                 pair=False):
        self.keys = [k for k, a in sets.items() if a]
        self.sets = [sets[k] for k in self.keys]
        self.max_nodes, self.time0_share = max_nodes, time0_share
        self.rotate, self.shift, self.subset, self.pair = rotate, shift, subset, pair
        w = np.array([len(a) for a in self.sets], np.float64) ** power
        self.p = w / w.sum() if len(w) else w
        self.order = None                    # EpochOrder (training): which analysis each sample is; None = random
        self.pad = False                     # use_cudagraphs: batches of fixed shapes (general_modules/batch.py)

    def sample(self, rng, pick=None):
        table_a, table_b = self.full_sample(rng, pick)
        if self.pair:                                                    # full view + subset view of table A
            return table_a, table_b, partial_a(table_a, rng)
        if self.subset:                                                  # after the frame: groups are complete there
            table_a = subset_a(table_a, rng)
        return table_a, table_b

    def full_sample(self, rng, pick=None):
        """pick (dataset number, analysis number): that analysis; None: a random one."""
        if pick is None:
            analyses = self.sets[rng.choice(len(self.sets), p=self.p)]
            a = analyses[rng.integers(len(analyses))]
        else:
            a = self.sets[pick[0]][pick[1]]
        if rng.random() < self.time0_share:
            n = 0                                                        # unloaded state / initial condition
        else:
            n = int(rng.integers(1, a.times))                            # a later stored time
        nodes = None
        if self.max_nodes and a.n_nodes > self.max_nodes:                # statistics still from all nodes
            start = int(rng.integers(a.n_nodes))                         # a block of the fixed random node order
            if a.stats is not None:                                      # data cache: one short read
                table_a, table_b, stats_a, stats_b = a.stage1_pair_nodes(n, start, self.max_nodes)
                if self.rotate or self.shift:
                    (table_a, table_b), (stats_a, stats_b) = augment_pair(
                        (table_a, table_b), (stats_a, stats_b), a.pair_moments(n), rng, self.rotate, self.shift)
                return normalize(table_a, stats=stats_a), normalize(table_b, stats=stats_b)
            nodes = a.block_nodes(start, self.max_nodes)
        table_a, table_b = a.stage1_pair(n)
        if self.rotate or self.shift:
            tables = (table_a, table_b)
            stats = tuple(statistics(t.y, t.B, t.names) for t in tables)
            (table_a, table_b), (stats_a, stats_b) = augment_pair(tables, stats, group_moments(tables), rng,
                                                                  self.rotate, self.shift)
            return normalize(table_a, nodes, stats_a), normalize(table_b, nodes, stats_b)
        return normalize(table_a, nodes), normalize(table_b, nodes)

    def batch(self, seed, step, size):
        """Batch number `step` (a batch of the gradient accumulation counts as one): samples step x size + k."""
        rng = np.random.default_rng([seed, step])
        if self.order is not None:
            return make_batch([self.sample(rng, self.order.pick(step * size + k)) for k in range(size)], self.pad)
        return make_batch([self.sample(rng) for _ in range(size)], self.pad)


def fixed_batches(sets, config, seed):
    """{dataset: [val_batches fixed batches drawn from that dataset only]}."""
    out = {}
    for k, analyses in sets.items():
        if analyses:
            one = Sampler({k: analyses}, config['max_nodes'], config['time0_share'])
            one.pad = bool(config.get('use_cudagraphs'))
            out[k] = [one.batch(seed, i, config['batch_size']) for i in range(config['val_batches'])]
    return out


class Batches(torch.utils.data.Dataset):
    """Batch number i is fixed by (seed, start + i)."""
    def __init__(self, sampler, seed, start, stop, size):
        self.sampler, self.seed, self.start, self.stop, self.size = sampler, seed, start, stop, size

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, i):
        return self.sampler.batch(self.seed, self.start + i, self.size)


def make_loader(sampler, config, start, stop, pin=False):
    """Batches of the optimizer steps start ... stop - 1, grad_accum_steps batches per step."""
    workers, accum = config['num_workers'], config['grad_accum_steps']
    start, stop = start * accum, stop * accum
    return torch.utils.data.DataLoader(Batches(sampler, config['seed'], start, stop, config['batch_size']),
                                       batch_size=None, shuffle=False, num_workers=workers,
                                       persistent_workers=False, pin_memory=pin,
                                       prefetch_factor=config['prefetch_factor'] if workers else None)


def schedule(step, warmup, total):
    """Linear warmup, then cosine to 0 (per optimizer step)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def save_checkpoint(path, model, config, epoch, train_loss, valid_loss):
    tmp = path + '.tmp'
    torch.save(dict(model=model.state_dict(), settings=model.settings, names=NAMES, config=config, epoch=epoch,
                    train_loss=train_loss, valid_loss=valid_loss), tmp)
    os.replace(tmp, path)


def single_worker(config, config_filename):
    process_start = time.time()
    set_threads(config)
    device = device_of(config)
    tf32 = set_matmul_precision(config, device, default=False)     # TF32 on top of bf16 measured slower (README)
    torch.manual_seed(config['seed'])
    amp = bool(config['use_amp']) and device.type == 'cuda'
    # Attention kernel: the plain (math) kernel is the fastest for the few channels of a node, but since torch 2.5 it
    # turns bf16 into 32 bit; allowing bf16 there makes a step 27 % faster with use_amp + use_compile (3090,
    # 2026-12-28; the memory-efficient kernel gave 20 %)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, 'allow_fp16_bf16_reduction_math_sdp'):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(amp)
    print(f'Device: {device}  (bf16 autocast: {amp}, TF32 products: {tf32})')

    train_sets, val_sets = open_sets(config, 'train'), open_sets(config, 'infer', missing_ok=True)
    for k in train_sets:
        print(f'  {k:5s} {len(train_sets[k]):5d} training, {len(val_sets[k]):4d} validation analyses')

    model = UCAE.from_config(config).to(device)
    print(f'{sum(p.numel() for p in model.parameters()):,} weights, settings {model.settings}')
    loss_fn = stage1_loss
    graphs = bool(config.get('use_cudagraphs')) and config['use_compile'] and device.type == 'cuda'
    if graphs:          # fixed-shape batches (one graph per shape, the shape changes rarely) replayed as CUDA graphs
        import torch._inductor.config as inductor_config
        inductor_config.triton.cudagraph_skip_dynamic_graphs = False
        loss_fn = torch.compile(stage1_loss, dynamic=True, mode='reduce-overhead')
        print('torch.compile + CUDA graphs: stage-1 loss replayed as one graph per batch shape (fixed-shape batches)')
    elif config['use_compile'] and device.type == 'cuda':    # the whole loss, model included (also cuts the CPU time
        loss_fn = torch.compile(stage1_loss, dynamic=True)    # of its many small ops); model and checkpoints unchanged.
        print('torch.compile: stage-1 loss with encoder and decoder (the first steps are slow while it compiles)')
    opt = torch.optim.AdamW(model.parameters(), lr=float(config['learningr']),
                            weight_decay=float(config['weight_decay']),
                            fused=device.type == 'cuda')             # one kernel for all weights: same update, ~3 % faster
    total_epochs, accum = config['training_epochs'], config['grad_accum_steps']
    order = EpochOrder([a for a in train_sets.values() if a], config['seed'], config['batch_size'] * accum)
    per_epoch = order.per_epoch                              # one epoch = one pass over the training data
    print(f'one epoch = one pass over the {order.n} training analyses = {per_epoch} optimizer steps of '
          f"{config['batch_size'] * accum} samples")
    total, warm = total_epochs * per_epoch, config['warmup_epochs'] * per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, warm, total))
    lam = dict(lambda_vbar=float(config['lambda_vbar']), lambda_ell=float(config['lambda_ell']),
               kl_weight=float(config['kl_weight']))            # KL only in training; Valid is the plain stage-1 loss
    alpha, alpha_from = float(config['physical_weight']), int(config['physical_start_epoch'])
    if alpha > 0:                                                # Valid leaves it out too (logged as phys either way)
        print(f'physical-value loss: weight {alpha} from epoch {alpha_from}')
    extra = dict(consistency_weight=float(config['consistency_weight']),
                 presence_weight=float(config['presence_weight']))   # training only; Valid stays the plain loss
    if config['subset_pair'] or extra['presence_weight'] > 0:
        print(f"subset pair {config['subset_pair']} (consistency weight {extra['consistency_weight']}), "
              f"presence weight {extra['presence_weight']}")

    modelpath = config['modelpath']
    if os.path.dirname(modelpath):
        os.makedirs(os.path.dirname(modelpath), exist_ok=True)
    train_loss = valid_loss = float('nan')
    start_epoch, elapsed_before = 0, 0.0
    resume = TrainingResume(config, modelpath)
    state = resume.load()
    if state is not None:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        train_loss, valid_loss = state['train_loss'], state['valid_loss']
        start_epoch, elapsed_before = state['epoch'] + 1, state['elapsed']
        del state

    log_file = init_log_file(config, config_filename, resumed_at=start_epoch or None)
    parts_file = os.path.join(config['log_dir'], 'loss_parts.log') if log_file else None
    cost = CostLog(os.path.join(config['log_dir'], 'cost.log') if log_file else None, device, process_start,
                   start_epoch or None)

    rotate, shift = config['augment_rotation'], float(config['augment_shift'])
    if rotate or shift:
        data.ensure_moments([a for analyses in train_sets.values() for a in analyses])
    train_sampler = Sampler(train_sets, config['max_nodes'], config['time0_share'], config['dataset_sampling_power'],
                            rotate, shift, config['channel_subset'], config['subset_pair'])
    train_sampler.order = order
    train_sampler.pad = bool(config.get('use_cudagraphs'))
    print(f'augmentation: rotation {rotate}, origin shift up to {shift} coordinate scales, '
          f'channel subset of table A {config["channel_subset"]}, subset pair {config["subset_pair"]}')
    print('dataset shares: ' + ', '.join(f'{k} {p:.1%}' for k, p in zip(train_sampler.keys, train_sampler.p)))
    val_data = fixed_batches(val_sets, config, config['seed'] + 1)
    train_check = fixed_batches(train_sets, config, config['seed'] + 2) if val_data else {}
    has_val = bool(val_data) and config['val_batches'] > 0
    if not has_val:
        print('no validation analyses: Valid skipped, checkpoint = latest epoch')

    def one_loss(b):        # values read at once: a CUDA graph's next replay writes over its outputs
        if graphs:
            torch.compiler.cudagraph_mark_step_begin()
        v, p = loss_fn(model, b.to(device), **lam)
        return float(v), {k: float(x) for k, x in p.items()}

    def mean_loss(batches):
        out = [one_loss(b) for b in batches]
        return dict(loss=sum(v for v, _ in out) / len(out),
                    **{k: sum(p[k] for _, p in out) / len(out) for k in out[0][1]})

    def validate():
        """-> (mean over datasets of the validation loss, {dataset: parts}, {dataset: parts of train_fixed})."""
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            val = {k: mean_loss(b) for k, b in val_data.items()}
            fit = {k: mean_loss(b) for k, b in train_check.items()}
        model.train()
        return float(np.mean([v['loss'] for v in val.values()])), val, fit

    def write_parts(epoch, kind, parts):
        if parts_file:
            with open(parts_file, 'a') as f:
                f.write(f'Epoch {epoch} {kind} ' + ' '.join(f'{k} {v:.4e}' for k, v in parts.items()) + '\n')

    print('\n' + '=' * 60 + '\nStarting training loop...\n' + '=' * 60 + '\n')
    start_time = time.time() - elapsed_before
    val_interval = config['val_interval']
    progress = EpochProgress(config, per_epoch)
    model.train()
    batches = iter(make_loader(train_sampler, config, start_epoch * per_epoch, total, pin=device.type == 'cuda'))
    resume.restore_rng()
    cost.setup()
    epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, total_epochs):
            sums, count = None, 0
            current_lr = opt.param_groups[0]['lr']
            physical = alpha if epoch >= alpha_from else 0.0
            progress.start(epoch)
            epoch_start = time.time()
            for k in range(per_epoch):
                progress.step(k, sums, count)
                opt.zero_grad(set_to_none=True)
                for _ in range(accum):                                   # one step = accum x batch_size samples
                    batch = next(batches).to(device, non_blocking=True)
                    if graphs:
                        torch.compiler.cudagraph_mark_step_begin()     # the outputs of the last replay are used up
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        loss, parts = loss_fn(model, batch, **lam, physical_weight=physical, **extra)
                    (loss / accum).backward()
                    row = torch.stack([loss.detach()] + [p.detach() for p in parts.values()])
                    sums = row if sums is None else sums + row
                    count += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config['max_grad_norm']))
                opt.step()
                scheduler.step()
            means = (sums / count).tolist()                             # waits for the GPU: the epoch's end
            train_s = time.time() - epoch_start
            train_loss = means[0]
            write_parts(epoch, 'train', dict(zip(parts, means[1:])))

            last_epoch = epoch == total_epochs - 1
            do_val = has_val and (epoch % val_interval == 0 or last_epoch)
            valid_start = time.time()
            if do_val:
                valid_loss, val, fit = validate()
                for k in val:
                    write_parts(epoch, f'valid {k}', val[k])
                    if k in fit:
                        write_parts(epoch, f'train_fixed {k}', fit[k])
                print(f'Epoch {epoch}/{total_epochs} TrainOpt: {train_loss:.2e} Valid: {valid_loss:.2e} '
                      f'LR: {current_lr:.2e}')
                print('  valid / train_fixed per dataset: ' + '  '.join(
                    f"{k} {val[k]['loss']:.2e}/{fit[k]['loss']:.2e}" if k in fit else f"{k} {val[k]['loss']:.2e}"
                    for k in val))
            else:
                print(f'Epoch {epoch}/{total_epochs} TrainOpt: {train_loss:.2e} LR: {current_lr:.2e}')
            cost.epoch(epoch, train_s, time.time() - valid_start if do_val else 0.0)
            if log_file:
                with open(log_file, 'a') as f:
                    val_str = f'Valid {valid_loss:.4e}' if do_val else 'Valid skipped'
                    f.write(f'Elapsed: {time.time() - start_time:.2f}s Epoch {epoch} TrainOpt {train_loss:.4e} '
                            f'{val_str} LR: {current_lr:.4e}\n')
                if do_val and not last_epoch:
                    training_check.after_validation(log_file)       # loss_curve.png beside the log

            if epoch % val_interval == 0 and not last_epoch:
                save_checkpoint(modelpath, model, config, epoch, train_loss, valid_loss)
            kept = kept_checkpoint(config, modelpath, epoch + 1, last_epoch)
            if kept:
                save_checkpoint(kept, model, config, epoch, train_loss, valid_loss)
            if resume.due(epoch, total_epochs):
                resume.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                             'scheduler': scheduler.state_dict(), 'train_loss': train_loss,
                             'valid_loss': valid_loss, 'elapsed': time.time() - start_time})

        save_checkpoint(modelpath, model, config, epoch, train_loss, valid_loss)
        resume.finish()
        delete_cache_at_end(config, train_sets, val_sets)
        if log_file:
            training_check.at_end(log_file)                 # report on the console + training_check.txt
        print(f'\nTraining finished. Final model saved at epoch {epoch} ({modelpath})')
    except KeyboardInterrupt:
        print('\nTraining interrupted by user. No final checkpoint written.'
              + (f' Resume state: {resume.path}' if resume.enabled and os.path.exists(resume.path) else ''))
