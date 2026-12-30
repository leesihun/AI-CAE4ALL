"""Train + inference end to end on CPU with synthetic analyses (no data files): epoch log in the AI-CAE4ALL
format, checkpoint, resume state removed at the end, inference outputs."""
import json
import os
import re

import numpy as np
import pytest
import torch

import inference_profiles.reconstruction as reconstruction
import training_profiles.single_training as single_training
from general_modules.config_validation import with_defaults
from general_modules.data import Table
from general_modules.load_config import load_config
from general_modules.names import INDEX
from tests.test_model import random_table


class FakeAnalysis:
    """Time 0 and two later stored times; table A and table B change with the time."""
    times, n_nodes, stats = 3, 40, None

    def __init__(self, seed):
        self.seed = seed

    def stage1_pair(self, n):
        rng = np.random.default_rng([self.seed, n])
        return random_table(rng, 40, 'A'), random_table(rng, 40, 'B')


def fake_sets(config, split, n_name=0):
    return {'ex8': [FakeAnalysis(i + (100 if split == 'infer' else 0)) for i in range(3)]}


@pytest.mark.parametrize('extra', [
    '', 'input_layer linear\naugment_rotation True\naugment_shift 2.0\nkl_weight 0.000001\n',
    'physical_weight 0.5\nphysical_start_epoch 1\n', 'augment_rotation True\naugment_shift 2.0\nchannel_subset True\n',
    'subset_pair True\nconsistency_weight 1.0\npresence_weight 1.0\nkl_weight 0.000001\n',
    'channel_subset True\npresence_weight 1.0\n'])
def test_train_then_infer(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(single_training, 'open_sets', fake_sets)
    monkeypatch.setattr(reconstruction, 'open_sets', fake_sets)
    torch.set_num_threads(2)
    out = tmp_path.as_posix()
    train = tmp_path / 'config_train_ucae.txt'
    train.write_text(
        'model ucae\nmode train\ngpu_ids -1\ndataset_dir unused\ndatasets ex8\n'
        f'modelpath {out}/model.pth\nlog_file_dir {out}/train.log\n'
        'latent_dim 16\nencoder_blocks 1\ndecoder_blocks 1\ntraining_epochs 3\n'
        'warmup_epochs 1\nbatch_size 1\ngrad_accum_steps 2\nval_interval 2\nval_batches 1\n'
        'resume_training True\nresume_interval_minutes 0\n' + extra, encoding='utf-8')
    single_training.single_worker(with_defaults(load_config(str(train))), str(train))

    log = (tmp_path / 'train.log').read_text()
    epochs = re.findall(r'^Elapsed: [\d.]+s Epoch (\d+) TrainOpt (\S+) (Valid \S+|Valid skipped) LR: (\S+)$', log, re.M)
    assert [e[0] for e in epochs] == ['0', '1', '2']
    assert epochs[1][2] == 'Valid skipped' and epochs[2][2].startswith('Valid ')          # val_interval 2 + last
    assert all(np.isfinite(float(e[1])) for e in epochs)
    assert 'Epoch 0 train' in (tmp_path / 'loss_parts.log').read_text()
    ck = torch.load(tmp_path / 'model.pth', weights_only=False)
    assert ck['epoch'] == 2 and ck['settings']['d'] == 16
    assert not os.path.exists(f'{out}/model.pth.resume')                                 # finished: state removed

    infer = tmp_path / 'config_infer_ucae.txt'
    infer.write_text('model ucae\nmode inference\ngpu_ids -1\ndataset_dir unused\ndatasets ex8\n'
                     f'modelpath {out}/model.pth\ninference_output_dir {out}/infer\ninfer_max_times 2\n',
                     encoding='utf-8')
    reconstruction.run_inference(with_defaults(load_config(str(infer))), str(infer))
    res = json.loads((tmp_path / 'infer' / 'results.json').read_text())['results']
    assert len(res['ex8']['A']['relative']['von_mises_stress']) == 3
    assert all(len(res['ex8']['A'][m]['(table)']) == 3 for m in ('relative', 'true_scale', 'peak', 'top1'))
    assert (tmp_path / 'infer' / 'summary.txt').read_text().startswith('ex8')


def test_epoch_order_visits_every_analysis_once_per_epoch():
    from general_modules.epoch_order import EpochOrder
    order = EpochOrder([[0] * 5, [], [0] * 6], seed=3, per_step=4)       # 11 analyses: 3 steps of 4 per epoch
    assert (order.n, order.per_epoch, order.length) == (11, 3, 12)
    for epoch in range(3):
        picks = [order.pick(epoch * 12 + p) for p in range(12)]
        assert sorted(set(picks[:11])) == sorted(order.flat)               # all of them once, then one repeat
        assert picks[11] == picks[0]
    first = [order.pick(p) for p in range(11)]
    assert first != [order.pick(12 + p) for p in range(11)]                # a new order every epoch
    assert first == [EpochOrder([[0] * 5, [], [0] * 6], 3, 4).pick(p) for p in range(11)]   # fixed by the seed


def test_steps_per_epoch_is_refused():
    from general_modules.config_validation import validate_config
    with pytest.raises(ValueError, match='steps_per_epoch: removed 2026-12-29: one epoch is always one pass'):
        validate_config({'model': 'ucae', 'mode': 'train', 'datasets': 'x', 'modelpath': 'm', 'steps_per_epoch': 1000})


def test_epoch_is_one_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(single_training, 'open_sets', fake_sets)
    seen = []
    full_sample = single_training.Sampler.full_sample

    def spy(self, rng, pick=None):
        seen.append(pick)
        return full_sample(self, rng, pick)
    monkeypatch.setattr(single_training.Sampler, 'full_sample', spy)
    torch.set_num_threads(2)
    out = tmp_path.as_posix()
    train = tmp_path / 'config_train_ucae.txt'
    train.write_text(
        'model ucae\nmode train\ngpu_ids -1\ndataset_dir unused\ndatasets ex8\n'
        f'modelpath {out}/model.pth\nlog_file_dir {out}/train.log\nnum_workers 0\n'
        'latent_dim 16\nencoder_blocks 1\ndecoder_blocks 1\ntraining_epochs 2\n'
        'warmup_epochs 1\nbatch_size 1\ngrad_accum_steps 2\nval_interval 1\nval_batches 1\n', encoding='utf-8')
    single_training.single_worker(with_defaults(load_config(str(train))), str(train))
    assert 'one pass over the 3 training analyses = 2 optimizer steps of 2 samples' in capsys.readouterr().out
    picks = [p for p in seen if p is not None]                             # training samples (not validation)
    assert len(picks) == 2 * 4 and sorted(set(picks[:3])) == [(0, 0), (0, 1), (0, 2)]
    assert sorted(set(picks[4:7])) == [(0, 0), (0, 1), (0, 2)]


def test_diagnostics_separate_scale_from_shape(monkeypatch):
    """A reconstruction that is exact except for ell_hat = ell + 0.1: relative = peak = top1 = 10^0.1 - 1, true_scale = 0."""
    from types import SimpleNamespace

    class ScaleError:
        def reconstruct(self, pack, chunk=0):
            return SimpleNamespace(v_hat=pack.row_v, vbar_ch=pack.ch_vbar.double(), ell_ch=pack.ch_ell.double() + 0.1)

    rng = np.random.default_rng(0)
    y = rng.normal(3e8, 1e8, (2000, 1))
    table = Table(np.array([INDEX['von_mises_stress']]), y, np.ones_like(y, bool))
    out = reconstruction.table_errors(ScaleError(), table, 'cpu')
    for metric in ('relative', 'peak', 'top1'):
        assert abs(out[metric]['von_mises_stress'] - (10 ** 0.1 - 1)) < 1e-4
    assert out['true_scale']['von_mises_stress'] < 1e-5


def test_progress_line_and_kept_checkpoints(tmp_path, monkeypatch, capsys):
    """progress_minutes prints a line inside the epoch; keep_checkpoint_every keeps <name>_ep<N>.pth copies (none at
    the last epoch, whose model is model.pth)."""
    monkeypatch.setattr(single_training, 'open_sets', fake_sets)
    torch.set_num_threads(2)
    out = tmp_path.as_posix()
    train = tmp_path / 'config_train_ucae.txt'
    train.write_text(
        'model ucae\nmode train\ngpu_ids -1\ndataset_dir unused\ndatasets ex8\n'
        f'modelpath {out}/model.pth\nlog_file_dir {out}/train.log\nnum_workers 0\n'
        'latent_dim 16\nencoder_blocks 1\ndecoder_blocks 1\ntraining_epochs 3\n'
        'warmup_epochs 1\nbatch_size 1\ngrad_accum_steps 1\nval_interval 1\nval_batches 1\n'
        'progress_minutes 0.000001\nkeep_checkpoint_every 1\n', encoding='utf-8')
    single_training.single_worker(with_defaults(load_config(str(train))), str(train))
    assert 'epoch 0 step 1/3 (33%) TrainOpt so far' in capsys.readouterr().out
    kept = sorted(p.name for p in tmp_path.glob('model_ep*.pth'))
    assert kept == ['model_ep001.pth', 'model_ep002.pth'] and (tmp_path / 'model.pth').exists()
    assert torch.load(tmp_path / 'model_ep002.pth', weights_only=False)['epoch'] == 1


def test_train_subset_is_nested_and_only_cuts_the_training_split(monkeypatch, capsys):
    """train_subset keeps a fixed random share of the training analyses: a smaller share lies inside a larger one,
    the same analyses for every run, and the inference split is never cut. The validator refuses a share outside
    (0, 1]."""
    from general_modules.config_validation import validate_config
    from training_profiles import setup
    monkeypatch.setattr(setup.data, 'open_dataset', lambda name, folder, split, *a: list(range(1000)))
    base = with_defaults({'model': 'ucae', 'mode': 'train', 'datasets': 'ex8'})
    full = setup.open_sets(base, 'train')['ex8']
    half = setup.open_sets(dict(base, train_subset=0.5), 'train')['ex8']
    quarter = setup.open_sets(dict(base, train_subset=0.25), 'train')['ex8']
    assert len(full) == 1000 and len(half) == 500 and len(quarter) == 250
    assert set(quarter) < set(half) and half == sorted(half) and half != list(range(500))
    assert half == setup.open_sets(dict(base, train_subset=0.5, seed=3), 'train')['ex8']
    assert len(setup.open_sets(dict(base, train_subset=0.25), 'infer')['ex8']) == 1000
    assert 'train_subset 0.25 -> 250 of 1000 analyses' in capsys.readouterr().out
    ok = {'model': 'ucae', 'mode': 'train', 'gpu_ids': 0, 'dataset_dir': 'd', 'datasets': 'ex8', 'modelpath': 'm',
          'log_file_dir': 'l'}
    validate_config(dict(ok, train_subset=0.25))
    for bad in (0, 1.5, -0.1):
        with pytest.raises(ValueError, match='train_subset'):
            validate_config(dict(ok, train_subset=bad))
