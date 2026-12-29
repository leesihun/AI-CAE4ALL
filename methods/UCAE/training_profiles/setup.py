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


def open_sets(config, split):
    """{file stem: [Analysis, ...]} of every dataset in `datasets`; split 'train' = <file>.h5, 'infer' =
    <file>_infer.h5 in the folder dataset_dir."""
    return {n: data.open_dataset(n, config['dataset_dir'], split, config['max_analyses'],
                                 config.get('cache_dir'), config['use_data_cache'], config['channels'])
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
