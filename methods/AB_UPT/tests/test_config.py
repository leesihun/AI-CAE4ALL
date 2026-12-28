"""Config grammar, validation, and the checked-in configs/AB_UPT tree (mirror of configs/Transolver)."""
import glob
import os

import pytest

from general_modules.config_validation import validate_config
from general_modules.load_config import PATH_KEYS, load_config, parse_config_file

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
CONFIGS = os.path.join(REPO, 'configs', 'AB_UPT')
TRANSOLVER_CONFIGS = os.path.join(REPO, 'configs', 'Transolver', 'deterministic')

# Keys a train/infer pair must agree on: data, split, time scheme and the whole model.
PAIR_KEYS = (
    'dataset_dir', 'infer_dataset', 'modelpath', 'inference_output_dir', 'input_var', 'output_var', 'cond_var',
    'use_node_types', 'positional_features', 'split_seed', 'split_group_attr', 'train_ratio', 'time_integration',
    'infer_timesteps', 'coordinate_normalization', 'coordinate_scale', 'latent_dim', 'num_layers', 'num_heads',
    'mlp_ratio', 'decoder_norm', 'anchor_nodes', 'query_nodes', 'anchor_infer_nodes', 'infer_chunk_size',
    'geometry_supernodes', 'geometry_neighbors', 'geometry_radius', 'geometry_blocks', 'surface_node_types',
    'cross_branch_blocks', 'branch_specific_blocks',
)
# Keys the AB-UPT file of a case copies from the Transolver file of that case.
MIRRORED_KEYS = (
    'gpu_ids', 'split_seed', 'split_group_attr', 'train_ratio', 'dataset_dir', 'infer_dataset', 'infer_timesteps',
    'input_var', 'output_var', 'cond_var', 'feature_loss_weights', 'use_node_types', 'positional_features',
    'time_integration', 'training_epochs', 'batch_size', 'learningr', 'weight_decay', 'warmup_epochs',
    'num_workers', 'prefetch_factor', 'grad_accum_steps', 'augment_geometry', 'std_noise', 'use_amp',
    'use_checkpointing', 'use_ema', 'ema_decay', 'use_parallel_stats', 'val_interval', 'test_interval',
    'test_batch_idx', 'plot_feature_idx', 'display_trainset', 'display_testset', 'write_preprocessing',
    'coordinate_normalization', 'infer_chunk_size', 'write_test_predictions', 'max_grad_norm',
)


def write(tmp_path, text, name='config.txt'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return str(path)


def checked_in():
    return sorted(glob.glob(os.path.join(CONFIGS, '**', 'config_*_ab_upt.txt'), recursive=True))


def test_checked_in_configs_load():
    paths = checked_in()
    assert len(paths) == 24                                  # 11 cases x (train, infer) + the CPU smoke pair
    pairs = {}
    for path in paths:
        cfg = parse_config_file(path)
        validate_config(cfg, path, check_paths=False)
        assert cfg['model'] == 'ab_upt' and cfg['mode'] in ('train', 'inference')
        for key in ('dataset_dir', 'infer_dataset'):
            assert cfg[key].startswith('../../dataset/')        # run from methods/AB_UPT, like AI-CAE4ALL
        for key in ('modelpath', 'log_file_dir', 'inference_output_dir'):
            assert cfg[key].startswith('../../output/ab_upt/')
        pairs.setdefault(os.path.dirname(path), {})[cfg['mode']] = cfg
    for folder, pair in pairs.items():
        assert set(pair) == {'train', 'inference'}, folder
        for key in PAIR_KEYS:
            assert pair['train'].get(key) == pair['inference'].get(key), (folder, key)
        assert set(pair['train']) == set(pair['inference']), folder


def test_configs_mirror_transolver():
    if not os.path.isdir(TRANSOLVER_CONFIGS):
        pytest.skip('configs/Transolver is not in this checkout')
    cases = sorted(os.listdir(TRANSOLVER_CONFIGS))
    assert len(cases) == 11
    for case in cases:
        for kind in ('train', 'infer'):
            trans = parse_config_file(os.path.join(TRANSOLVER_CONFIGS, case, 'baseline',
                                                   f'config_{kind}_transolver3.txt'))
            ours = parse_config_file(os.path.join(CONFIGS, 'deterministic', case, 'baseline',
                                                  f'config_{kind}_ab_upt.txt'))
            for key in MIRRORED_KEYS:
                assert ours.get(key) == trans.get(key), (case, kind, key)
            assert ours['modelpath'] == f'../../output/ab_upt/deterministic/{case}/baseline/model.pth'


def test_grammar_scalars_lists_strings_and_path_case(tmp_path):
    cfg = parse_config_file(write(tmp_path, (
        '% comment line\nmodel AB_UPT\nmode train   # inline comment\ntest_batch_idx 0\nanchor_nodes 0, 16384\n'
        'learningr 1e-4\ngeometry_radius 0.25\ndecoder_norm False\ndataset_dir ../../dataset/Mixed/Case.h5\n'
        'coordinate_normalization BBOX\n')))
    assert cfg['model'] == 'ab_upt' and cfg['mode'] == 'train'
    assert cfg['test_batch_idx'] == 0                        # a single value is a scalar
    assert cfg['anchor_nodes'] == [0, 16384]
    assert cfg['learningr'] == '1e-4'                        # stays a string; consumers call float()
    assert cfg['geometry_radius'] == 0.25 and cfg['decoder_norm'] is False
    assert cfg['dataset_dir'] == '../../dataset/Mixed/Case.h5'   # path keys keep their case
    assert cfg['coordinate_normalization'] == 'bbox'
    assert PATH_KEYS == {'dataset_dir', 'infer_dataset', 'modelpath', 'inference_output_dir', 'log_file_dir'}


GOOD = ('model ab_upt\nmode train\ngpu_ids -1\ninput_var 2\noutput_var 2\nlatent_dim 24\nnum_layers 4\n'
        'num_heads 2\n')


@pytest.mark.parametrize('extra, word', [
    ('slice_num 32', 'Transolver-only'),
    ('message_passing_num 15', 'MeshGraphNets'),
    ('model transolver', "model must be 'ab_upt'"),
    ('num_heads 5', 'divisible'),
    ('num_heads 4\nlatent_dim 20', 'rotary'),
    ('cross_branch_blocks 1', 'two branches'),
    ('surface_node_types 1', 'use_node_types'),
    ('use_node_types True\nsurface_node_types 1\ncross_branch_blocks 2\nbranch_specific_blocks 1', 'no room'),
    ('anchor_nodes 10, 20', 'one per branch'),
    ('anchor_nodes -1', 'integer >= 0'),
    ('query_nodes 8\ntime_integration ar_rt', 'ar_rt'),
    ('query_nodes 8\nanchor_nodes 0', 'anchor_nodes > 0'),
    ('optimizer sgd', 'optimizer must be'),
    ('coordinate_normalization minmax', 'coordinate_normalization'),
    ('coordinate_scale 0', 'coordinate_scale'),
    ('geometry_radius -1', 'geometry_radius'),
    ('geometry_neighbors 0', 'geometry_neighbors'),
    ('geometry_neighbor_selection random', 'geometry_neighbor_selection'),
    ('geometry_neighbor_selection index', 'needs geometry_radius'),
    ('train_ratio 0', 'train_ratio'),
    ('time_integration rk4', 'time_integration'),
    ('feature_loss_weights 1, 1, 1', 'feature_loss_weights'),
])
def test_validation_rejects(tmp_path, extra, word):
    lines = dict(line.split(' ', 1) for line in GOOD.strip().splitlines())
    for line in extra.splitlines():
        key, value = line.split(' ', 1)
        lines[key] = value
    text = ''.join(f'{k} {v}\n' for k, v in lines.items())
    with pytest.raises(ValueError, match=word):
        load_config(write(tmp_path, text))


def test_validation_accepts_both_branch_layouts(tmp_path):
    load_config(write(tmp_path, GOOD))
    load_config(write(tmp_path, GOOD + 'use_node_types True\nsurface_node_types 1, 3\ncross_branch_blocks 1\n'
                                       'branch_specific_blocks 2\nanchor_nodes 0, 512\nanchor_infer_nodes 64\n'
                                       'geometry_supernodes 16\ngeometry_radius 2.5e1\noptimizer lion\n'
                                       'geometry_neighbor_selection index\n'
                                       'min_learningr 1e-6\ncoordinate_normalization bbox\n'))


def test_training_needs_the_architecture(tmp_path):
    with pytest.raises(ValueError, match='latent_dim'):
        load_config(write(tmp_path, 'model ab_upt\nmode train\ngpu_ids -1\nnum_layers 2\nnum_heads 2\n'))
    # an inference config takes the architecture from the checkpoint
    validate_config({'model': 'ab_upt', 'mode': 'inference'}, check_paths=False)


def test_missing_paths_are_reported_unless_skipped(tmp_path):
    text = GOOD + 'dataset_dir does/not/exist.h5\n'
    with pytest.raises(FileNotFoundError):
        load_config(write(tmp_path, text))
    validate_config(parse_config_file(write(tmp_path, text)), check_paths=False)
