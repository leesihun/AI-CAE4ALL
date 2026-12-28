"""Run with: cd methods/AB_UPT && python -m pytest -q tests/"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.dirname(HERE), HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

torch.set_num_threads(min(4, torch.get_num_threads()))
