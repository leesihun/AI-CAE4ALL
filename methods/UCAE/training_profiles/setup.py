"""Shared setup of training and inference: device, datasets, epoch log file."""
import os
import time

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


def open_sets(config, split, n_name=0):
    """{file stem: [Analysis, ...]} of every dataset in `datasets`; split 'train' = <file>.h5, 'infer' =
    <file>_infer.h5 in the folder dataset_dir. n_name > 0: leave out the channels a model with only the first n_name
    names (a checkpoint of before a name was appended) does not know."""
    return {n: data.open_dataset(n, config['dataset_dir'], split, config['max_analyses'],
                                 config.get('cache_dir'), config['use_data_cache'], config['channels'], n_name,
                                 bool(config.get('cache_compress', False)))
            for n in config['datasets']}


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
