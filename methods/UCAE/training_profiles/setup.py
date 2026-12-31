"""Shared setup of training and inference: device, datasets, epoch log file."""
import os
import time

import numpy as np
import torch

from general_modules import data


def device_of(config):
    gpu = config['gpu_ids']
    gpu = gpu[0] if isinstance(gpu, list) else gpu
    if gpu == -1 or not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(f'cuda:{gpu}')


def set_matmul_precision(config, device, default=True):
    """`use_tf32` (default: `default`; stage 2 True, stage 1 False because there, with use_amp, TF32 on top of bf16
    measured slower on a 3090, README "Training speed"): 32-bit matrix products on the tensor cores in
    TF32 (10-bit mantissa inputs, 32-bit sums) instead of full 32 bit on the plain CUDA cores; several times faster on
    Ampere and later. The layers whose precision matters (model/ucae.exact_linear: the input layers MLP_v / MLP_c and
    the decoder's output layer, which carry the scale exponent ell) stay at about full 32 bit through a split
    product. bf16 products under autocast are not affected. -> whether TF32 is on."""
    on = bool(config.get('use_tf32', default)) and device.type == 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    from model.ucae import set_tf32_split
    set_tf32_split(on)
    return on


def set_threads(config):
    if config['num_threads']:
        torch.set_num_threads(config['num_threads'])


def open_sets(config, split, n_name=0, missing_ok=False):
    """{file stem: [Analysis, ...]} of every dataset in `datasets`; split 'train' = <file>.h5, 'infer' =
    <file>_infer.h5 in the folder dataset_dir. n_name > 0: leave out the channels a model with only the first n_name
    names (a checkpoint of before a name was appended) does not know. missing_ok (training's validation split): a
    dataset whose file is not there gets no analyses (its validation is skipped) instead of an error, so a training
    can start before the _infer files are copied (user 12-31); a run started later reads them."""
    sets = {}
    for n in config['datasets']:
        if missing_ok and not os.path.isfile(data.file_path(config['dataset_dir'], n, split)):
            print(f"  WARNING: {data.file_path(config['dataset_dir'], n, split)} is not there: dataset {n} is trained "
                  f"WITHOUT validation in this run (copy the file; runs started after that validate on it)")
            sets[n] = []
            continue
        sets[n] = data.open_dataset(n, config['dataset_dir'], split, config['max_analyses'], config.get('cache_dir'),
                                    config['use_data_cache'], config['channels'], n_name,
                                    bool(config.get('cache_compress', False)))
    share = float(config.get('train_subset', 1.0))
    if split == 'train' and share < 1.0:
        for n, analyses in sets.items():
            sets[n] = train_subset(analyses, share)
            print(f'  {n} (train): train_subset {share:g} -> {len(sets[n])} of {len(analyses)} analyses')
    return sets


def train_subset(analyses, share):
    """The analyses of `train_subset share`: the first round(share x n) of one fixed random order of the n analyses
    (it depends on n alone, so every run and every seed draws the same ones and a smaller share lies inside a larger
    one), kept in file order. At least one."""
    n = len(analyses)
    keep = np.random.default_rng(104729).permutation(n)[:max(1, int(round(share * n)))] if n else []
    return [analyses[i] for i in sorted(keep)]


def init_log_file(config, config_filename, resumed_at=None):
    """Create the epoch log file (config embedded) and return its path, or None.

    Records config['log_dir'] (the folder of log_file_dir). A resumed run (`resumed_at` = its first epoch) appends a
    resume line to the existing log instead of replacing it.
    """
    log_file_dir = config.get('log_file_dir')
    if not log_file_dir:
        return None
    log_file = os.path.normpath(log_file_dir)
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    config['log_dir'] = log_dir
    if resumed_at is not None and os.path.exists(log_file):
        from general_modules.resume_state import resume_log_line
        with open(log_file, 'a') as f:
            f.write(resume_log_line(resumed_at) + '\n')
        return log_file
    with open(log_file, 'w') as f:
        f.write("UCAE training epoch log file\n")
        f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Log file absolute path: {os.path.abspath(log_file)}\n")
        with open(config_filename, 'r', encoding='utf-8') as fc:
            f.write(fc.read())
        f.write('\n')
    return log_file


class EpochProgress:
    """A progress line inside an epoch, at most every `progress_minutes` (config.get, default 10; 0 = off): step,
    epoch-to-date mean loss, steps per second and the time left in the epoch. One epoch is one pass over the training
    data, which can take hours; without this line nothing is printed until it ends. Reads the loss (a GPU sync) only
    when it prints."""

    def __init__(self, config, per_epoch):
        from general_modules.config_validation import REPORT_EXTRA
        self.every = 60.0 * float(config.get('progress_minutes', REPORT_EXTRA['progress_minutes']))
        self.per_epoch = per_epoch

    def start(self, epoch):
        self.epoch, self.t0 = epoch, time.time()
        self.last = self.t0

    def step(self, k, sums, count):
        """k = optimizer steps done in this epoch; sums / count = running loss sum and number of forward passes."""
        if self.every <= 0 or sums is None:
            return
        now = time.time()
        if now - self.last < self.every or k >= self.per_epoch:
            return
        self.last = now
        rate = k / (now - self.t0)
        left = (self.per_epoch - k) / rate / 60
        print(f'  epoch {self.epoch} step {k}/{self.per_epoch} ({k / self.per_epoch:.0%}) '
              f'TrainOpt so far {float(sums[0]) / count:.3e}  {rate:.2f} step/s, {left:.0f} min left in the epoch',
              flush=True)


class CostLog:
    """cost.log beside train.log: where the time and the GPU memory of a training go.

      setup <s>s peak_alloc <GiB> peak_reserved <GiB>                 process start -> first training step (model,
                                                                      data, caches, token statistics)
      Epoch <k> train <s>s valid <s>s peak_alloc <GiB> peak_reserved <GiB>
                                                                      wall time of the epoch's training steps (the
                                                                      first epoch includes the torch.compile warm-up)
                                                                      and of its validation (0 when skipped); peak
                                                                      memory of the epoch
    peak_alloc = held by tensors (torch.cuda.max_memory_allocated), peak_reserved = held by PyTorch's allocator, what
    the card has to have free for this process (torch.cuda.max_memory_reserved); both of this process only, so they
    stay right with several processes on one card (MPS). A resumed run appends after its `==== Resume` line."""

    def __init__(self, path, device, process_start, resumed_at=None):
        self.path, self.device, self.t0 = path, device, process_start
        self.cuda = device.type == 'cuda'
        if path:                                       # a new run starts the file again, a resumed one appends
            with open(path, 'a' if resumed_at else 'w') as f:
                if resumed_at:
                    f.write(f'==== Resume at epoch {resumed_at} {time.strftime("%Y-%m-%d %H:%M:%S")}\n')

    def _peak(self):
        if not self.cuda:
            return 0.0, 0.0
        return (torch.cuda.max_memory_allocated(self.device) / 2 ** 30,
                torch.cuda.max_memory_reserved(self.device) / 2 ** 30)

    def _write(self, text):
        a, r = self._peak()
        if self.path:
            with open(self.path, 'a') as f:
                f.write(f'{text} peak_alloc {a:.2f}GiB peak_reserved {r:.2f}GiB\n')
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def setup(self):
        self._write(f'setup {time.time() - self.t0:.1f}s')

    def epoch(self, epoch, train_s, valid_s):
        self._write(f'Epoch {epoch} train {train_s:.1f}s valid {valid_s:.1f}s')


def run_cost(device, process_start):
    """{seconds, peak_alloc_gib, peak_reserved_gib} of a whole run (inference, predict) for its results.json: wall
    time since process_start and the peak GPU memory of this process (CostLog)."""
    cuda = device.type == 'cuda'
    return dict(seconds=round(time.time() - process_start, 1),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else 0.0,
                peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2) if cuda else 0.0)


def delete_cache_at_end(config, *set_groups):
    """delete_cache_at_end (config.get, default false): after the final checkpoint, delete the data caches this run
    read. Only for a run that does not share cache_dir with other runs still going (a runner of several runs deletes
    the shared cache itself when all are done)."""
    if not config.get('delete_cache_at_end') or not config.get('use_data_cache'):
        return
    analyses = [a for sets in set_groups for v in sets.values() for a in v]
    freed = data.delete_cache(analyses)
    print(f'data cache deleted ({freed / 1e9:.1f} GB freed)')


def kept_checkpoint(config, modelpath, epochs_done, last_epoch):
    """Path of the extra copy of the model to keep after `epochs_done` epochs (<name>_ep<N>.pth beside modelpath,
    every `keep_checkpoint_every` epochs, config.get, default 10; 0 = none), or None. The last epoch has none:
    modelpath is the final model."""
    from general_modules.config_validation import REPORT_EXTRA
    every = int(config.get('keep_checkpoint_every', REPORT_EXTRA['keep_checkpoint_every']))
    if every <= 0 or last_epoch or epochs_done % every:
        return None
    stem, ext = os.path.splitext(modelpath)
    return f'{stem}_ep{epochs_done:03d}{ext or ".pth"}'
