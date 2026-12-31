"""Stage 2 (design note 6.2, model/stage2.py): train the processor; encoder and decoder of a stage-1 checkpoint
(`encoder_modelpath`) stay frozen.

encoder_train (a one-stage control, read with config.get, see config_validation.STAGE2_EXTRA):
  frozen    the above (default);
  finetune  encoder and decoder of encoder_modelpath train together with the processor, at learningr x
            encoder_lr_scale (default 0.1), same optimizer, schedule, clipping and weight average;
  scratch   encoder and decoder with the settings of encoder_modelpath but new random weights (seed + 17), all trained
            together at learningr: the processor's method trained end to end on our tables.
  Both keep the encoder in inference mode (the token is its mean, no variational noise, no KL term): the only loss
  is the stage-2 loss on the decoded table A at n+1. The checkpoint holds the trained encoder-decoder.
  encoder_grad_nodes (finetune / scratch): 0 = the encoder's weight gradient from every node row, exactly; m > 0 =
  from m random rows per table, scaled to all rows (model/stage2.encode_tokens).

A sample: a dataset drawn with P ~ (its number of analyses)^dataset_sampling_power, an analysis, a step n -> n+1
(uniform over the stored steps; a static analysis has the one step 0 -> 1, unloaded to loaded):
table A at n, table B of the step and table A at n+1, each normalized with the statistics of ALL its nodes.
  processor without mesh (ab_upt, transolver): `max_nodes` random nodes per training sample (0 = all), a block of
      the fixed random node order from a random start (with use_data_cache one short read per time);
  processor with mesh (himgn): always all nodes in mesh order, plus what its `prepare` builds from the mesh edges.
`loss_nodes` > 0: only that many random nodes of the sample enter the loss. Training samples may be seen in another
frame (augment_rotation, augment_shift), the three tables turned together (augment.augment_step).

One epoch = one pass over the training data (every training analysis once, in a new random order every epoch,
general_modules/epoch_order.py; datasets pooled, dataset_sampling_power not used in training); a step = batch_size x grad_accum_steps samples, batch_size analyses per
forward pass: one alone at batch_size 1, else all of them TOGETHER (model/stage2.StepBatch: tables merged, nodes one
after the other, the processor's forward_batch; the same loss and gradients as one at a time, up to the order of
floating-point sums), gradients of the grad_accum_steps passes added up. The gradient norm is read once per epoch,
so the CPU never waits for the GPU within an epoch. Sample number i is fixed by (seed, i), so a resumed run sees the same samples. Warmup then
cosine to 0, per step.

Precision: `use_amp` True (CUDA) runs the frozen encoder, the processor and the frozen decoder under bf16 autocast,
as stage 1 trains with it; the parts that stage 1 keeps in 32 bit stay there (the encoder's input layers, the decoder's
output layer, the slice attention of the transolver core, the cluster sums of the himgn core, positions and RoPE of
the ab_upt core), the processor's output token is 32-bit and the loss is computed in 32 / 64 bit. Under autocast the
attention of the ab_upt core gets bf16 inputs and so the flash kernel. No loss scaling (bf16). Weights, optimizer
state and the weight average stay 32-bit. `use_amp` False: 32-bit throughout (matrix products in TF32 unless
use_tf32 False, training_profiles/setup.set_matmul_precision). `use_compile` True (CUDA, frozen encoder only):
the encoder's forward pass is compiled (torch.compile, dynamic shapes; model/stage2.compile_encoder); the processor
and the decoder stay eager. AdamW runs fused on CUDA, Lion and the weight average as multi-tensor operations (the
same arithmetic as one weight at a time).

The recipe is the processor's own method's (configs/UCAE/stage2): `optimizer` adamw | lion (training_profiles/lion.py),
learningr, weight_decay, max_grad_norm, and `ema_decay` > 0 for an exponential moving average of the weights
(WeightAverage): validation, the checkpoint and so mode `predict` then use the averaged weights, the optimizer goes
on with the plain ones. Budget, schedule and precision are the same for every processor.

Before the first step the mean and std of the frozen encoder's tokens are measured on TOKEN_STAT_SAMPLES fixed
training samples and stored in the processor (model/processors: standardized token units).

Every val_interval epochs and at the last epoch, per dataset: the stage-2 loss on val_batches x batch_size fixed
samples of its <file>_infer.h5 (valid) and of its training file (train_fixed), with ALL nodes and the processor in
inference mode, never augmented. `phys` in loss_parts.log is the mean over the channels of log(1 + e^2), e = the
relative L2 of the predicted physics field with the decoded mean and scale. The latest processor is saved then; the
checkpoint also holds the frozen encoder-decoder, so mode `predict` needs this one file.

Was the training any good? loss_parts.log also gets, per epoch, `optim`: the mean gradient norm before clipping and
the share of the steps that were clipped. After every validation loss_curve.png is drawn beside the log, and the
run ends with the report of general_modules/training_check.py (also in training_check.txt): how far every loss term
fell, jumps, validation against its best epoch and against train_fixed.
"""
import copy
import os
import time

import numpy as np
import torch

from general_modules import data, training_check
from general_modules.augment import augment_step
from general_modules.batch import make_pack
from general_modules.names import COORDINATE_INDEX, NAMES
from general_modules.preprocess import normalize
from general_modules.resume_state import TrainingResume
from general_modules.config_validation import STAGE2_EXTRA
from general_modules.epoch_order import EpochOrder
from inference_profiles.reconstruction import load_model
from model.processors import Processor
from model.stage2 import StepSample, combine, compile_encoder, stage2_loss, stage2_loss_batch, token_statistics
from model.ucae import UCAE
from training_profiles.lion import Lion
from training_profiles.setup import (CostLog, EpochProgress, delete_cache_at_end, device_of, init_log_file, kept_checkpoint,
                                     open_sets, set_matmul_precision, set_threads)
from training_profiles.single_training import schedule

TOKEN_STAT_SAMPLES = 32


def positions(table_b):
    """(N, 3) float32 from a Normalized table B: (x - mu) / s of the three coordinate channels = sinh(v)."""
    cols = [int(np.flatnonzero(table_b.names == j)[0]) for j in COORDINATE_INDEX]
    return np.sinh(table_b.v[:, cols]).astype(np.float32)


class StepSampler:
    """Random stage-2 samples for one processor (`prepare` = its mesh preparation, or None without mesh)."""
    def __init__(self, sets, prepare=None, max_nodes=0, loss_nodes=0, power=0.0, rotate=False, shift=0.0):
        self.keys = [k for k, a in sets.items() if a]
        self.sets = [sets[k] for k in self.keys]
        self.prepare, self.max_nodes, self.loss_nodes = prepare, max_nodes, loss_nodes
        self.rotate, self.shift = rotate, shift
        w = np.array([len(a) for a in self.sets], np.float64) ** power
        self.p = w / w.sum() if len(w) else w
        self.order = None                    # EpochOrder (training): which analysis each sample is; None = random

    def sample(self, rng, pick=None):
        """pick (dataset number, analysis number): that analysis; None: a random one."""
        if pick is None:
            analyses = self.sets[rng.choice(len(self.sets), p=self.p)]
            a = analyses[rng.integers(len(analyses))]
        else:
            a = self.sets[pick[0]][pick[1]]
        return self.build(a, int(rng.integers(a.steps)), rng)

    def build(self, a, n, rng=None, with_target=False):
        """The step n -> n+1 of analysis a. rng given: a training sample (node subset, frame, loss nodes);
        rng None: all nodes in mesh order, original frame, every node in the loss (validation, inference).
        with_target: -> (sample, the Normalized table A at n+1 the loss rows come from, the same table as read)."""
        train = rng is not None
        count = self.max_nodes if train and self.prepare is None else 0
        start = int(rng.integers(a.n_nodes)) if 0 < count < a.n_nodes else 0
        tables, stats, nodes = a.stage2_step(n, start, count)
        original = tables[1], stats[1]                                   # table B in the frame of the file
        turned = train and (self.rotate or self.shift)
        if turned:
            tables, stats = augment_step(tables, stats, a.step_moments(n), rng, self.rotate, self.shift)
        now, step, nxt = (normalize(t, nodes, s) for t, s in zip(tables, stats))
        pos = positions(step)
        mesh = None
        if self.prepare is not None:
            # the coarse levels are found in the original frame (as for validation and inference) and, with a level
            # cache, once per analysis; the edge inputs come from pos, the frame of this sample
            level_pos = (lambda: positions(normalize(original[0], nodes, original[1]))) if turned else pos
            key = (os.path.splitext(os.path.basename(a.path))[0], a.group, a.n_nodes)
            mesh = self.prepare(pos, a.edges(), key=key, level_pos=level_pos)
        loss_rows = None
        if train and 0 < self.loss_nodes < nxt.N:
            loss_rows = np.sort(rng.choice(nxt.N, self.loss_nodes, replace=False))
            nxt = nxt.select(loss_rows)
            loss_rows = torch.from_numpy(loss_rows)
        sample = StepSample(make_pack([now]), make_pack([step]), make_pack([nxt]), torch.from_numpy(pos), loss_rows,
                            mesh)
        return (sample, nxt, tables[2]) if with_target else sample

    def fixed(self, seed, count):
        """{dataset: [count samples with all nodes]}: analysis and step fixed by (seed, dataset number, i)."""
        out = {}
        for d, (key, analyses) in enumerate(zip(self.keys, self.sets)):
            out[key] = []
            for i in range(count):
                rng = np.random.default_rng([seed, d, i])
                a = analyses[rng.integers(len(analyses))]
                out[key].append(self.build(a, int(rng.integers(a.steps))))
        return out


class Steps(torch.utils.data.Dataset):
    """Sample number j is fixed by (seed, j). group 1: item i = sample start + i; group g > 1: item i = the samples
    start + g i ... start + g i + g - 1 as one StepBatch (model/stage2.combine; join = the mesh join of the processor),
    the same samples in the same order as g items of group 1."""
    def __init__(self, sampler, seed, start, stop, group=1, join=None):
        self.sampler, self.seed, self.start, self.stop = sampler, seed, start, stop
        self.group, self.join = group, join

    def __len__(self):
        return (self.stop - self.start) // self.group

    def one(self, j):
        order = self.sampler.order
        return self.sampler.sample(np.random.default_rng([self.seed, j]), order.pick(j) if order is not None else None)

    def __getitem__(self, i):
        if self.group == 1:
            return self.one(self.start + i)
        first = self.start + i * self.group
        return combine([self.one(j) for j in range(first, first + self.group)], self.join)


def make_loader(sampler, config, start, stop, pin=False, group=1):
    """Samples start ... stop - 1 (sample numbers, not optimizer steps), `group` per item."""
    workers = config['num_workers']
    join = sampler.prepare.join if sampler.prepare is not None else None
    return torch.utils.data.DataLoader(Steps(sampler, config['seed'], start, stop, group, join), batch_size=None,
                                       shuffle=False, num_workers=workers, persistent_workers=False, pin_memory=pin,
                                       prefetch_factor=config['prefetch_factor'] if workers else None)


def load_frozen(path, device):
    """The stage-1 model of `path`, in inference mode and without gradients."""
    ucae = load_model(path, device).eval()
    ucae.requires_grad_(False)
    return ucae


def build_optimizer(config, params):
    """`optimizer adamw` or `optimizer lion` (the AB-UPT paper's; betas 0.9, 0.99) with learningr and weight_decay.
    params: parameters, or parameter groups (a group may carry its own lr). AdamW runs fused (one kernel for all
    weights, the same update to rounding, same state) when every weight is a 32-bit CUDA tensor."""
    lr, wd = float(config['learningr']), float(config['weight_decay'])
    params = list(params)
    if config['optimizer'] == 'lion':
        return Lion(params, lr=lr, weight_decay=wd)
    tensors = [p for g in params for p in (g['params'] if isinstance(g, dict) else [g])]
    fused = bool(tensors) and all(p.is_cuda and p.dtype == torch.float32 for p in tensors)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, fused=fused)


class WeightAverage:
    """Exponential moving average of the processor's weights. After optimizer step t:
    w_avg <- g w_avg + (1 - g) w,  g = min(ema_decay, (1 + t) / (10 + t)),
    so the average is not held at the random start during the first steps. `model` is a copy of the processor in
    inference mode: validation and the checkpoint use it."""
    def __init__(self, processor, decay):
        self.decay, self.updates = float(decay), 0
        self.model = copy.deepcopy(processor).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, processor):
        self.updates += 1
        g = min(self.decay, (1 + self.updates) / (10 + self.updates))
        # one multi-tensor lerp over all weights: the same w_avg + (1 - g) (w - w_avg) as one weight at a time
        torch._foreach_lerp_(list(self.model.parameters()), list(processor.parameters()), 1 - g)

    def state(self):
        return {'model': self.model.state_dict(), 'updates': self.updates}

    def load(self, state):
        self.model.load_state_dict(state['model'])
        self.updates = state['updates']


def save_checkpoint(path, processor, ucae, config, epoch, train_loss, valid_loss):
    tmp = path + '.tmp'
    torch.save(dict(stage='processor', processor=processor.state_dict(), settings=processor.settings,
                    ucae=dict(model=ucae.state_dict(), settings=ucae.settings), names=NAMES[:ucae.settings["n_name"]], config=config,
                    epoch=epoch, train_loss=train_loss, valid_loss=valid_loss), tmp)
    os.replace(tmp, path)


def processor_worker(config, config_filename):
    process_start = time.time()
    set_threads(config)
    device = device_of(config)
    set_matmul_precision(config, device)
    torch.manual_seed(config['seed'])
    amp = bool(config['use_amp']) and device.type == 'cuda'
    # the frozen encoder's channel attention runs on the plain (math) kernel (model/stage2._encode); since torch 2.5
    # that kernel turns bf16 into 32 bit unless allowed (as in stage 1). The other kernels stay enabled: under
    # autocast the ab_upt core's attention gets bf16 inputs and so the flash kernel, in 32 bit the memory-efficient one.
    if hasattr(torch.backends.cuda, 'allow_fp16_bf16_reduction_math_sdp'):
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(amp)
    print(f'Device: {device}  (bf16 autocast: {amp})')

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp)

    ucae = load_frozen(config['encoder_modelpath'], device)
    d = ucae.settings['d']
    encoder_train = config.get('encoder_train', STAGE2_EXTRA['encoder_train'])
    train_encoder = encoder_train != 'frozen'
    grad_nodes = int(config.get('encoder_grad_nodes', STAGE2_EXTRA['encoder_grad_nodes'])) if train_encoder else 0
    if encoder_train == 'scratch':
        torch.manual_seed(config['seed'] + 17)
        ucae = UCAE(**ucae.settings).to(device)
        torch.manual_seed(config['seed'])
    if train_encoder:
        ucae.eval().requires_grad_(True)       # inference mode: the token is the mean, as in validation
    elif config['use_compile'] and device.type == 'cuda':
        compile_encoder(ucae)
        print('torch.compile: frozen encoder (the first steps are slow while it compiles)')
    print(f"{ {'frozen': 'frozen', 'finetune': 'fine-tuned', 'scratch': 'new (random weights), trained'}[encoder_train]}"
          f" encoder-decoder: {config['encoder_modelpath']}, settings {ucae.settings}")
    n_name = ucae.settings['n_name']
    train_sets, val_sets = open_sets(config, 'train', n_name), open_sets(config, 'infer', n_name, missing_ok=True)
    for k in train_sets:
        print(f'  {k:5s} {len(train_sets[k]):5d} training, {len(val_sets[k]):4d} validation analyses')

    processor = Processor.from_config(config, d).to(device)
    print(f'processor {processor.name}: {sum(p.numel() for p in processor.parameters()):,} weights, '
          f'settings {processor.settings}')
    trained = torch.nn.ModuleDict({'processor': processor, 'ucae': ucae}) if train_encoder else processor
    if train_encoder:
        scale = 1.0 if encoder_train == 'scratch' else float(config.get('encoder_lr_scale',
                                                                         STAGE2_EXTRA['encoder_lr_scale']))
        groups = [{'params': list(processor.parameters())},
                  {'params': list(ucae.parameters()), 'lr': float(config['learningr']) * scale}]
        print(f'encoder-decoder trained too: {sum(p.numel() for p in ucae.parameters()):,} weights at learningr x {scale:g}')
        print('encoder weight gradient: ' + (f'from {grad_nodes} random node rows per table, scaled to all rows'
                                             if grad_nodes else 'from every node row (exact, checkpointed pieces)'))
        opt = build_optimizer(config, groups)
    else:
        opt = build_optimizer(config, processor.parameters())
    print(f"optimizer {config['optimizer']}: learningr {float(config['learningr']):g}, weight_decay "
          f"{float(config['weight_decay']):g}, max_grad_norm {float(config['max_grad_norm']):g}, weight average "
          + (f"{float(config['ema_decay']):g} (validation and checkpoint use it)" if float(config['ema_decay']) > 0
             else 'off'))
    total_epochs = config['training_epochs']
    per_step = config['batch_size'] * config['grad_accum_steps']          # analyses per optimizer step
    order = EpochOrder([a for a in train_sets.values() if a], config['seed'], per_step)
    per_epoch = order.per_epoch                                           # one epoch = one pass over the data
    print(f'one epoch = one pass over the {order.n} training analyses = {per_epoch} optimizer steps of '
          f'{per_step} analyses')
    total, warm = total_epochs * per_epoch, config['warmup_epochs'] * per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, warm, total))
    lam = dict(lambda_vbar=float(config['lambda_vbar']), lambda_ell=float(config['lambda_ell']),
               chunk=config['infer_chunk_size'])
    alpha, alpha_from = float(config['physical_weight']), int(config['physical_start_epoch'])
    if alpha > 0:
        print(f'physical-value loss: weight {alpha} from epoch {alpha_from}')

    modelpath = config['modelpath']
    if os.path.dirname(modelpath):
        os.makedirs(os.path.dirname(modelpath), exist_ok=True)
    train_loss = valid_loss = float('nan')
    start_epoch, elapsed_before = 0, 0.0
    resume = TrainingResume(config, modelpath, upstream=(config['encoder_modelpath'],))
    state = resume.load()
    average_state = None
    if state is not None:
        average_state = state.get('average')
        trained.load_state_dict(state['model'])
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
    prepare = processor.preparer(config.get('cache_dir') if config['use_data_cache'] else None)   # level cache
    max_nodes = 0 if processor.needs_mesh else config['max_nodes']
    train_sampler = StepSampler(train_sets, prepare, max_nodes, config['loss_nodes'],
                                config['dataset_sampling_power'], rotate, shift)
    train_sampler.order = order
    print(f"nodes per training sample: {max_nodes or 'all'} (loss on {config['loss_nodes'] or 'all of them'}); "
          f'augmentation: rotation {rotate}, origin shift up to {shift} coordinate scales')
    print('dataset shares: ' + ', '.join(f'{k} {p:.1%}' for k, p in zip(train_sampler.keys, train_sampler.p)))

    if not start_epoch:                                           # a resumed run has them in its state
        rng = np.random.default_rng([config['seed'] + 3, 0])
        with torch.no_grad(), autocast():                          # the tokens as training will see them
            stats = token_statistics(ucae, (train_sampler.sample(rng).to(device) for _ in range(TOKEN_STAT_SAMPLES)),
                                     config['infer_chunk_size'])
        processor.set_token_statistics(*stats)
        print(f'token statistics from {TOKEN_STAT_SAMPLES} training samples: std of token A '
              f'{float(stats[1].mean()):.3g}, of token B {float(stats[3].mean()):.3g} (mean over the {d} numbers)')

    # the average starts from the processor with its token statistics (a resumed run: from its state)
    average = WeightAverage(trained, config['ema_decay']) if float(config['ema_decay']) > 0 else None
    if average is not None and average_state is not None:
        average.load(average_state)
    del average_state
    final = average.model if average is not None else trained        # what is validated and saved
    final_processor, final_ucae = (final['processor'], final['ucae']) if train_encoder else (final, ucae)

    n_fixed = config['val_batches'] * config['batch_size']
    val_data = StepSampler(val_sets, prepare).fixed(config['seed'] + 1, n_fixed) if n_fixed else {}
    train_check = StepSampler(train_sets, prepare).fixed(config['seed'] + 2, n_fixed) if val_data else {}
    has_val = bool(val_data)
    if not has_val:
        print('no validation analyses: Valid skipped, checkpoint = latest epoch')

    def mean_loss(samples):
        out = [stage2_loss(final_ucae, final_processor, s.to(device), **lam) for s in samples]
        return dict(loss=sum(float(v) for v, _ in out) / len(out),
                    **{k: sum(float(p[k]) for _, p in out) / len(out) for k in out[0][1]})

    def validate():
        """-> (mean over datasets of the validation loss, {dataset: parts}, {dataset: parts of train_fixed})."""
        processor.eval()
        with torch.no_grad(), autocast():
            val = {k: mean_loss(s) for k, s in val_data.items()}
            fit = {k: mean_loss(s) for k, s in train_check.items()}
        processor.train()
        return float(np.mean([v['loss'] for v in val.values()])), val, fit

    def write_parts(epoch, kind, parts):
        if parts_file:
            with open(parts_file, 'a') as f:
                f.write(f'Epoch {epoch} {kind} ' + ' '.join(f'{k} {v:.4e}' for k, v in parts.items()) + '\n')

    print('\n' + '=' * 60 + '\nStarting training loop...\n' + '=' * 60 + '\n')
    start_time = time.time() - elapsed_before
    val_interval = config['val_interval']
    progress = EpochProgress(config, per_epoch)
    processor.train()
    # batch_size > 1: the batch_size analyses of a forward pass go through the encoder, the processor and the decoder
    # together (model/stage2.StepBatch: the same loss and gradients as one at a time, more work per GPU call)
    group = config['batch_size']
    forwards = per_step // group                                          # forward passes per optimizer step
    samples = iter(make_loader(train_sampler, config, start_epoch * per_epoch * per_step, total * per_step,
                               pin=device.type == 'cuda', group=group))
    step_loss = stage2_loss_batch if group > 1 else stage2_loss
    if group > 1:
        print(f'{group} analyses per forward pass, together')
    resume.restore_rng()
    cost.setup()
    epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, total_epochs):
            sums, count = None, 0
            grad_sum, clipped = 0.0, 0        # tensors after the first step: read at the epoch's end, no wait per step
            max_norm = float(config['max_grad_norm'])
            current_lr = opt.param_groups[0]['lr']
            physical = alpha if epoch >= alpha_from else 0.0
            progress.start(epoch)
            epoch_start = time.time()
            for k in range(per_epoch):
                progress.step(k, sums, count)
                opt.zero_grad(set_to_none=True)
                for _ in range(forwards):                    # batch_size analyses per forward pass (one, or together)
                    sample = next(samples).to(device, non_blocking=True)
                    with autocast():
                        loss, parts = step_loss(ucae, processor, sample, **lam, physical_weight=physical,
                                                grad_encoder=train_encoder, grad_nodes=grad_nodes)
                    (loss / forwards).backward()
                    row = torch.stack([loss.detach()] + [p.detach() for p in parts.values()])
                    sums = row if sums is None else sums + row
                    count += 1
                norm = torch.nn.utils.clip_grad_norm_(trained.parameters(), max_norm).detach()
                grad_sum, clipped = grad_sum + norm, clipped + (norm > max_norm).float()
                opt.step()
                scheduler.step()
                if average is not None:
                    average.update(trained)
            means = (sums / count).tolist()                             # waits for the GPU: the epoch's end
            train_s = time.time() - epoch_start
            train_loss = means[0]
            write_parts(epoch, 'train', dict(zip(parts, means[1:])))
            write_parts(epoch, 'optim', dict(grad=float(grad_sum) / per_epoch, clipped=float(clipped) / per_epoch))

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
                print('  valid / train_fixed per dataset (loss, phys): ' + '  '.join(
                    f"{k} {val[k]['loss']:.2e}, {val[k]['phys']:.2e} / {fit[k]['loss']:.2e}, {fit[k]['phys']:.2e}"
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
                    training_check.after_validation(log_file)

            if epoch % val_interval == 0 and not last_epoch:
                save_checkpoint(modelpath, final_processor, final_ucae, config, epoch, train_loss, valid_loss)
            kept = kept_checkpoint(config, modelpath, epoch + 1, last_epoch)
            if kept:
                save_checkpoint(kept, final_processor, final_ucae, config, epoch, train_loss, valid_loss)
            if resume.due(epoch, total_epochs):
                resume.save({'epoch': epoch, 'model': trained.state_dict(), 'optimizer': opt.state_dict(),
                             'scheduler': scheduler.state_dict(), 'train_loss': train_loss,
                             'valid_loss': valid_loss, 'elapsed': time.time() - start_time,
                             'average': average.state() if average is not None else None})

        save_checkpoint(modelpath, final_processor, final_ucae, config, epoch, train_loss, valid_loss)
        resume.finish()
        delete_cache_at_end(config, train_sets, val_sets)
        if log_file:
            training_check.at_end(log_file)
        print(f'\nTraining finished. Final processor saved at epoch {epoch} ({modelpath})')
    except KeyboardInterrupt:
        print('\nTraining interrupted by user. No final checkpoint written.'
              + (f' Resume state: {resume.path}' if resume.enabled and os.path.exists(resume.path) else ''))
