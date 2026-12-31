#!/usr/bin/env python3
"""Helpers of run.py that need UCAE's own Python (torch, h5py). run.py starts them with cwd methods/UCAE (a copy of b300_hp/tools.py).

    python tools.py count                  number of CUDA cards the driver lists (no card is started)
    python tools.py probe <card> ...       starts the visible cards (run.py makes exactly the named ones visible):
                                           their number, then one line per card with its free memory
    python tools.py validate <config> ...  UCAE's own config validator on each file (no file is opened)
    python tools.py prep <config> <split>  the data cache of one split (train | infer) of the config's datasets:
                                           kept-analyses list, uncompressed copy, statistics, and for train the
                                           rotation moments. Written once; a second call returns at once.
                                           UCAE_CACHE_WORKERS (run.py sets it) = processes that write it.
"""
import os
import sys

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
sys.path.insert(0, os.getcwd())


def count():
    import torch
    print(torch.cuda.device_count())


def probe(cards):
    """cards: the node's own numbers of the visible cards, in the order of CUDA_VISIBLE_DEVICES."""
    import torch
    n = torch.cuda.device_count()
    print(n)
    for i in range(n):
        free, total = torch.cuda.mem_get_info(i)
        name = cards[i] if i < len(cards) else f'?{i}'
        print(f'card {name} {torch.cuda.get_device_name(i)} free {free / 2**30:.0f} of {total / 2**30:.0f} GiB')


def validate(paths):
    from general_modules.config_validation import validate_config, with_defaults
    from general_modules.load_config import load_config
    bad = 0
    for p in paths:
        try:
            validate_config(with_defaults(load_config(p)), os.path.basename(os.path.dirname(p)))
            print(f'  ok  {p}')
        except Exception as e:   # noqa: BLE001 - reported, the caller stops
            bad += 1
            print(f'  FAILED  {p}: {e}')
    return bad


def prep(path, split):
    import time
    from general_modules import data
    from general_modules.config_validation import with_defaults
    from general_modules.load_config import load_config
    from training_profiles.setup import open_sets
    config = with_defaults(load_config(path))
    t0 = time.time()
    sets = open_sets(config, split, missing_ok=split == 'infer')   # an _infer file may come later
    if split == 'train' and (config['augment_rotation'] or config['augment_shift']):
        data.ensure_moments([a for analyses in sets.values() for a in analyses])
    print(f'{split}: ' + ', '.join(f'{k} {len(v)} analyses' for k, v in sets.items())
          + f' ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'count':
        count()
    elif cmd == 'probe':
        probe(sys.argv[2:])
    elif cmd == 'validate':
        sys.exit(1 if validate(sys.argv[2:]) else 0)
    elif cmd == 'prep':
        prep(sys.argv[2], sys.argv[3])
    else:
        sys.exit(f'unknown command {cmd}')
