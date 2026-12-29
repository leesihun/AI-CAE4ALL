"""Config parsing and validation (native AI-CAE4ALL format), the checked-in configs, and the sweep writer."""
import glob
import os

import pytest

from general_modules.config_validation import DEFAULTS, PROCESSORS, validate_config, with_defaults
from general_modules.load_config import load_config, parse_value
from misc.sweep import GRID, SEEDS, rewrite, runs

CONFIGS = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'configs', 'UCAE')


def write(tmp_path, text):
    path = tmp_path / 'config.txt'
    path.write_text(text, encoding='utf-8')
    return str(path)


def test_native_value_quirks():
    assert parse_value('ex1, ex2') == ['ex1', 'ex2']
    assert parse_value('ex10') == 'ex10'                       # a single value is a scalar
    assert parse_value('1e-4') == '1e-4'                       # stays a string, as in every native repo
    assert parse_value('0.0005') == 0.0005
    assert parse_value('True') is True
    assert parse_value('../../Out/X', preserve_case=True) == '../../Out/X'


def test_checked_in_configs_load():
    paths = glob.glob(os.path.join(CONFIGS, '*', 'config_*_ucae.txt'))
    assert len(paths) >= 4
    modes = set()
    for path in paths:
        cfg = with_defaults(load_config(path))
        modes.add(cfg['mode'])
        assert cfg['model'] == 'ucae' and cfg['mode'] in ('train', 'inference', 'train_processor', 'predict')
        assert isinstance(cfg['datasets'], list)
        for key in ('dataset_dir', 'modelpath') + (('encoder_modelpath',) if cfg['mode'] == 'train_processor' else ()):
            assert cfg[key].startswith('../../')               # run from methods/UCAE, like AI-CAE4ALL
        assert cfg['cache_dir'].startswith(('../../', 'D:/'))  # the large cache may lie on another drive
    assert modes == {'train', 'inference', 'train_processor', 'predict'}


def test_stage2_configs_differ_only_in_the_processor():
    """The three processors are compared on the same frozen tokens, data, loss and budget. Each has the size of its
    own method (not matched in weights), its own nodes per sample and the optimizer recipe of its own method."""
    recipe = ('optimizer', 'learningr', 'weight_decay', 'max_grad_norm', 'ema_decay', 'warmup_epochs')
    own = ('modelpath', 'log_file_dir', 'max_nodes', 'loss_nodes') + recipe
    cfgs = {}
    for name in PROCESSORS:
        cfg = with_defaults(load_config(os.path.join(CONFIGS, 'stage2', f'config_train_{name}_ucae.txt')))
        assert cfg['processor'] == name and cfg['mode'] == 'train_processor'
        cfgs[name] = {k: v for k, v in cfg.items() if k not in own and not k.startswith(
            ('processor', 'anchor_', 'geometry_', 'transolver_', 'himgn_'))}
        pred = with_defaults(load_config(os.path.join(CONFIGS, 'stage2', f'config_predict_{name}_ucae.txt')))
        assert pred['mode'] == 'predict' and pred['modelpath'] == cfg['modelpath']
    assert cfgs['ab_upt'] == cfgs['transolver'] == cfgs['himgn']
    shared = cfgs['ab_upt']                                         # 100 passes over the data, one analysis per step
    assert (shared['training_epochs'], shared['batch_size'], shared['grad_accum_steps']) == (100, 1, 1)
    assert 'steps_per_epoch' not in shared
    got = {name: tuple(with_defaults(load_config(os.path.join(CONFIGS, 'stage2', f'config_train_{name}_ucae.txt')))[k]
                       for k in recipe) for name in PROCESSORS}
    assert got == {'ab_upt': ('lion', 5e-5, 0.05, 1.0, 0.9999, 5),      # the AB-UPT paper
                   'transolver': ('adamw', 1e-3, 0.05, 1.0, 0, 5),      # the Transolver-3 paper (no EMA)
                   'himgn': ('adamw', 1e-4, 0.0, 3.0, 0.99, 3)}         # the HI-MGN paper
    ab = with_defaults(load_config(os.path.join(CONFIGS, 'stage2', 'config_train_ab_upt_ucae.txt')))
    # the reference AB-UPT: 192 wide, 3 heads, MLP ratio 4, geometry block + 11 blocks; trained on anchors only and
    # evaluated with the same number of anchors
    assert [ab[k] for k in ('processor_width', 'processor_heads', 'processor_mlp_ratio', 'processor_layers')] \
        == [192, 3, 4, 11]
    assert ab['max_nodes'] == ab['anchor_nodes'] == ab['anchor_infer_nodes'] and ab['geometry_supernodes'] > 0


def test_stage2_validation_rejects(tmp_path):
    good = ('model ucae\nmode train_processor\ngpu_ids -1\ndataset_dir ../d\ndatasets ex10\nmodelpath m.pth\n'
            'log_file_dir t.log\nencoder_modelpath ../Out/Stage1.pth\n')
    cfg = with_defaults(load_config(write(tmp_path, good)))
    assert cfg['processor'] == 'ab_upt' and cfg['encoder_modelpath'] == '../Out/Stage1.pth'   # a path keeps its case
    for drop, extra, word in (('encoder_modelpath', '', 'encoder_modelpath is required'),
                              ('', 'processor gnn', 'processor must be one of'),
                              ('', 'processor_width 100', 'multiple of processor_heads'),
                              ('', 'processor ab_upt\nprocessor_width 32', 'rotary'),
                              ('', 'loss_nodes -1', 'loss_nodes'), ('', 'transolver_slices 0', 'transolver_slices'),
                              ('', 'geometry_supernodes -1', 'geometry_supernodes'),
                              ('', 'geometry_neighbors 0', 'geometry_neighbors'),
                              ('', 'optimizer sgd', 'optimizer must be one of'),
                              ('', 'ema_decay 1.0', 'ema_decay must be in'),
                              ('', 'himgn_mp_per_level 4 6 8 6', 'himgn_mp_per_level must be 2 L'),
                              ('', 'himgn_clusters 0.1', 'himgn_clusters must be 2 numbers'),
                              ('', 'himgn_mp_per_level 4 8 4\nhimgn_clusters 0.1 100', 'himgn_clusters must be 1')):
        text = '\n'.join(line for line in good.splitlines() if line.split()[0] != drop) + '\n' + extra
        with pytest.raises(ValueError, match=word):
            load_config(write(tmp_path, text))
    one_level = with_defaults(load_config(write(tmp_path, good + 'himgn_mp_per_level 4 8 4\nhimgn_clusters 0.1\n')))
    assert one_level['himgn_mp_per_level'] == [4, 8, 4] and one_level['himgn_clusters'] == [0.1]   # always lists
    stage1 = good.replace('train_processor', 'train')               # the two keys are the processor trainer's
    for extra in ('optimizer lion', 'ema_decay 0.99'):
        with pytest.raises(ValueError, match='train_processor only'):
            load_config(write(tmp_path, stage1 + extra + '\n'))
    predict = 'model ucae\nmode predict\ngpu_ids -1\ndataset_dir ../d\ndatasets ex10\nmodelpath m.pth\n'
    with pytest.raises(ValueError, match='inference_output_dir is required'):
        load_config(write(tmp_path, predict))


def test_validation_rejects(tmp_path):
    good = 'model ucae\nmode train\ngpu_ids -1\ndataset_dir ../d\ndatasets ex10\nmodelpath m.pth\nlog_file_dir t.log\n'
    validate_config(with_defaults(load_config(write(tmp_path, good))))
    for extra, word in (('learningr 1e-4', 'learningr'), ('latent_dim 100', 'multiple of head_size'),
                        ('datasets 3', 'file stems'), ('spam 1', 'unknown keys'),
                        ('train_ratio 0.8', 'train_ratio'), ('gpu_ids 0, 1', 'one GPU'),
                        ('channels stress_xx, sigma', 'name table')):
        text = '\n'.join(line for line in good.splitlines() if line.split()[0] != extra.split()[0]) + '\n' + extra
        with pytest.raises(ValueError, match=word):
            load_config(write(tmp_path, text))


def test_defaults_cover_every_runtime_key():
    cfg = with_defaults({'datasets': 'ex8'})
    assert cfg['datasets'] == ['ex8'] and set(DEFAULTS) <= set(cfg)


def test_sweep_runs_and_rewrite():
    assert len(runs(2, {})) + len(runs(3, {'latent_dim': 64})) == 8                     # d line, then L line
    assert all(o['latent_dim'] % o.get('head_size', 16) == 0 for _, o in runs(2, {}))
    assert [n for n, _ in runs(4, {'latent_dim': 16})] == ['head8', 'head16']          # d = 16 has no 32-wide head
    assert len(runs(6, {})) == len(GRID[6]) == 4
    text = rewrite('% c\nlatent_dim   128     # d\nseed 0\n', {'latent_dim': 64, 'modelpath': 'x.pth'})
    assert 'latent_dim             64    # d' in text and text.rstrip().endswith('modelpath              x.pth')


def test_sweep_configs_validate(tmp_path):
    base = open(os.path.join(CONFIGS, 'structural', 'config_train_ucae.txt'), encoding='utf-8').read()
    for stage in range(1, SEEDS + 3):                      # + rounds 2 and 3
        for name, over in runs(stage, {'learningr': 0.0005, 'latent_dim': 64}, {'encoder_blocks': 4}):
            text = rewrite(base, dict(over, modelpath='x/model.pth', log_file_dir='x/train.log'))
            cfg = with_defaults(load_config(write(tmp_path, text)))
            assert all(cfg[k] == (float(v) if k == 'kl_weight' else v) for k, v in over.items()), name
            if stage == SEEDS + 2:
                assert cfg['kl_weight'] == (0.0 if name == 'no_kl' else 1e-6), name
