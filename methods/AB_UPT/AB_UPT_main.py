# AB-UPT
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import socket

import torch.multiprocessing as mp
from torch.multiprocessing.spawn import ProcessExitedException

from general_modules.load_config import load_config
from inference_profiles.rollout import run_inference
from training_profiles.distributed_training import train_worker
from training_profiles.single_training import single_worker


def main():
    parser = argparse.ArgumentParser(description='AB-UPT deterministic runtime')
    parser.add_argument('--config', type=str, default='config.txt',
                        help='Path to config file (default: config.txt)')
    args = parser.parse_args()

    print('\n' * 3)
    print("""
    AB-UPT (Anchored-Branched Universal Physics Transformer)
    Deterministic simulator runtime
    """)

    config = load_config(args.config)
    run_mode = config.get('mode')
    if run_mode not in ('train', 'inference'):
        raise ValueError(f"Unsupported mode '{run_mode}'. This checkout supports only 'train' and 'inference'.")

    print('\n' * 2)
    print(f'           Config file   : {args.config}')
    print(f'           Selected Model: {config.get("model")}')
    print(f'           Running in    : {run_mode} mode')
    print('\n' * 2)

    gpu_ids = config.get('gpu_ids')
    if not isinstance(gpu_ids, list):
        gpu_ids = [gpu_ids]
    world_size = len(gpu_ids)
    use_distributed = world_size > 1

    print("GPU Configuration:")
    print(f"  gpu_ids: {gpu_ids}")
    print(f"  world_size (auto-calculated): {world_size}")
    print(f"  use_distributed (auto-calculated): {use_distributed}")
    print('\n' * 2)
    print(f"Current absolute path: {os.path.abspath('.')}")

    if run_mode != 'inference' and use_distributed:
        from general_modules.resume_state import reject_multi_process
        reject_multi_process(config, f'DDP training on {world_size} GPU(s)')

    if run_mode == 'inference':
        run_inference(config, args.config)
    elif not use_distributed:
        single_worker(config, args.config)
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            config['_ddp_port'] = str(s.getsockname()[1])
        print(f"Starting data-parallel (DDP) training with {world_size} processes on "
              f"GPUs {gpu_ids} (port {config['_ddp_port']})...")
        try:
            mp.spawn(train_worker, args=(world_size, config, gpu_ids, args.config), nprocs=world_size, join=True)
            print("data-parallel (DDP) training completed.")
        except (KeyboardInterrupt, ProcessExitedException):
            print("\nTraining interrupted by user. All worker processes terminated.")
        except Exception as e:
            print(f"\nDistributed training failed: {e}")


if __name__ == "__main__":
    main()
