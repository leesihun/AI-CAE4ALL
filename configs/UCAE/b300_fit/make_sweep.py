#!/usr/bin/env python3
"""Writes the configs of the b300_fit round (standard library only). Run again after editing: the output is a pure
function of the base files below and the tables here.

    python configs/UCAE/b300_fit/make_sweep.py

Round (README.md), the first hyperparameter sweep of UCAE on B300 (user 2026-12-30: "기존것들은 레퍼런스만 몇개",
"첫 hyperparameter sweep이니깐 잘 짜줘"). Training data: deformed_abc_v2.h5 with node_area / node_volume (63,992
analyses after the merge of 2026-12-30); one epoch = one pass over them. Every model is scored on the
<name>_infer.h5 of every structural static dataset (SETS).

  Nodes (NODE_GROUPS, STAGE2; user 2026-12-30: 24 cards, two jobs per card, shortest first): 135 = base, ref, then B;
  136 = ep, size, then stage 2 on `d256` (does a better encoder give a better processor?); 137 = all (seven
  training files, also at width 256; user 12-31: "all은 일단 137로 몰아둬"), bat, then stage 2 on `all`.
  A  stage 1 (encoder + decoder): base = configs/UCAE/structural
     (the s17_best recipe: width 128, blocks 8/8, lr 0.001, bf16 + torch.compile, 512 random nodes per sample) at 100
     epochs of 16 samples per step; seeds, epochs, larger batches at the optimizer steps of base, model size, and
     seven arms of b300_hp as references (A_JOBS, groups A_GROUPS).
  B  stage 2 (processor between the frozen encoder and decoder of `base`), node 135: the nodes share no storage, so
     node 135 first trains `base` itself (the same config as on 136); then per processor its own method's recipe at
     batch 1 x 10 epochs and batch 8 / 32 at the same optimizer steps (80 / 320 epochs), ab_upt at widths 128 and 256,
     transolver also with 32 and 128 slices (b_arms).

Scoring of every job, per set: stage 1 mode inference, stage 2 mode predict. Stage-1 numbers are table A (results:
displacement, stress, strain) reconstructed; stage-2 numbers are table A at the loaded time predicted.
"""
import os
from pathlib import Path

# FIT_* environment overrides exist for the local smoke test (a small copy of the round); leave them unset on B300.
SMOKE = bool(os.environ.get('FIT_SMOKE'))
HERE = Path(os.environ.get('FIT_CONFIGS', Path(__file__).resolve().parent)).resolve()   # where the configs go
CONFIGS = Path(__file__).resolve().parent.parent       # configs/UCAE (the base configs)
OUT = os.environ.get('FIT_OUT', '../../output/ucae/b300_fit')               # paths relative to methods/UCAE
DATA = os.environ.get('FIT_DATA', '../../dataset/foundation_model/structural/static')
TRAIN = 'deformed_abc_v2'
ENCODER_B = f'{OUT}/base/model.pth'                    # B's frozen encoder: `base`, trained on node 135 too
# group `all` (node 137 = ALL_NODE; user 2026-12-30 "다른 모든 데이터셋에 대해 훈련하는 것도"): the training files of every
# finished structural static dataset together (one epoch = one pass over all their analyses). Not in it: bendfm_v2
# (user 12-31 "bendfm_v2.h5은 빼자"; its _infer.h5 is still a test set) and shell_v2 (not final when written).
TRAIN_ALL = ('deformed_abc_v2', 'static', 'openhw_v2', 'own158_v2', 'cadfs_v2', 'thingi10k_v2', 'deepjeb_3d')
ENCODER_ALL = f'{OUT}/all/model.pth'

# test sets: short name -> (file stem, extra keys, needed), in the order of the typed-back numbers. Only
# deformed_abc_v2 trains; its own inference split is read from the data cache, the others straight from their
# <stem>_infer.h5 (no cache). Shell files carry shell-only channels that no training file has: scored on the channels
# they share with the solid files. A set that is not needed (its file was not final when the round was written) is
# left out ('-') on a node without the file; copy the file later and the same run command scores it.
SHELL_CHANNELS = (
    'displacement_x displacement_y displacement_z stress_xx stress_yy stress_zz stress_xy stress_yz stress_zx '
    'strain_xx strain_yy strain_zz strain_xy strain_yz strain_zx equivalent_plastic_strain von_mises_stress '
    'prescribed_displacement_x prescribed_displacement_y prescribed_displacement_z traction_x traction_y traction_z '
    'body_acceleration_x body_acceleration_y body_acceleration_z temperature_change time_step youngs_modulus '
    'poisson_ratio thermal_expansion density rayleigh_alpha rayleigh_beta yield_strength hardening_modulus '
    'hyperelastic_c10 hyperelastic_d1 friction_coefficient node_area node_volume').split()
SETS = {
    'dabc': (TRAIN, {'use_data_cache': 'True', 'cache_compress': 'True'}, True),
    'st': ('static', {'use_data_cache': 'False'}, True),
    'hw': ('openhw_v2', {'use_data_cache': 'False'}, True),
    'own': ('own158_v2', {'use_data_cache': 'False'}, True),
    'cad': ('cadfs_v2', {'use_data_cache': 'False'}, True),
    'thi': ('thingi10k_v2', {'use_data_cache': 'False'}, True),
    'djb': ('deepjeb_3d', {'use_data_cache': 'False'}, True),        # tet4 volume, 240k-980k nodes
    'sh': ('shell_v2', {'use_data_cache': 'False', 'channels': ', '.join(SHELL_CHANNELS)}, False),
    'ben': ('bendfm_v2', {'use_data_cache': 'False'}, True),         # final 12-31 07:54
}
DATA_KEYS = dict(dataset_dir=DATA, datasets=TRAIN, cache_dir=f'{OUT}/cache', use_data_cache='True',
                 cache_compress='True', progress_minutes='10')
VAL_ANALYSES = 512                                     # stage 1: fixed analyses per validation (and as many training)


def _num(x):
    return f'{x:.10f}'.rstrip('0').rstrip('.')


# ---- A: stage 1 -------------------------------------------------------------------------------------------------
def recipe(epochs=100, batch=16, lr=0.001, **more):
    """Keys of one stage-1 training: the schedule keys follow the epochs (warm-up 1 %, physical-value loss from 10 %,
    20 validations, 10 kept model copies), the validation keeps VAL_ANALYSES analyses at every batch size."""
    d = dict(DATA_KEYS, training_epochs=str(epochs), warmup_epochs=str(max(1, epochs // 100)),
             physical_start_epoch=str(epochs // 10), val_interval=str(max(1, epochs // 20)),
             keep_checkpoint_every=str(max(1, epochs // 10)), batch_size=str(batch), grad_accum_steps='1',
             val_batches=str(max(1, VAL_ANALYSES // batch)), learningr=_num(lr),
             num_workers=str(8 if batch <= 16 else 12 if batch <= 64 else 16))
    d.update({k: str(v) for k, v in more.items()})
    if SMOKE:                                          # a few steps per job, no compile (smoke test only)
        d.update(training_epochs='2', warmup_epochs='1', physical_start_epoch='1', val_interval='1',
                 keep_checkpoint_every='1', use_compile='False', num_workers='2', val_batches='1',
                 batch_size=str(min(batch, 4)), max_nodes=str(min(int(d.get('max_nodes', 512)), 512)))
    return d


def lr_for(batch, base_lr=0.001, base_batch=16):
    """Learning rate raised with the batch: base_lr x sqrt(batch / base_batch)."""
    return round(base_lr * (batch / base_batch) ** 0.5, 6)


# arm: (group, cost in units of `base` (start order only, shortest first), what it changes, keys, also in b300_hp)
# Every arm that changes the batch also changes the epochs so that the number of optimizer steps stays that of base
# (user 2026-12-30: a larger batch at the same epochs would also mean 4x fewer steps).
A_JOBS = {
    # ---- ep: undertrained? (base 400k optimizer steps, 100 passes over the data) ----
    'base': ('ep', 1, 'structural recipe: 100 epochs, batch 16, lr 0.001, 512 nodes, width 128, blocks 8/8',
             recipe(), True),
    's1': ('ep', 1, 'seed 0 -> 1', recipe(seed=1), True),
    's2': ('ep', 1, 'seed 0 -> 2', recipe(seed=2), True),
    'e50': ('ep', 0.5, 'epochs 100 -> 50', recipe(50), True),
    'e200': ('ep', 2, 'epochs 100 -> 200', recipe(200), True),
    'e400': ('ep', 4, 'epochs 100 -> 400', recipe(400), False),
    # ---- bat: larger batch at the optimizer steps of base (lr x sqrt(batch / 16)) ----
    'b32': ('bat', 2, 'batch 32, epochs 200, lr 0.0014 (the steps of base)', recipe(200, 32, lr_for(32)), False),
    'b64': ('bat', 4, 'batch 64, epochs 400, lr 0.002 (the steps of base)', recipe(400, 64, lr_for(64)), False),
    'b64lr1': ('bat', 4, 'batch 64, epochs 400, lr 0.001 (not raised)', recipe(400, 64, 0.001), False),
    'b64lr4': ('bat', 4, 'batch 64, epochs 400, lr 0.004 (raised with the batch)', recipe(400, 64, 0.004), False),
    # ---- size: model too small? ----
    'd64': ('size', 0.6, 'width 128 -> 64', recipe(latent_dim=64), False),
    'd256': ('size', 2.2, 'width 128 -> 256, lr 0.0005', recipe(lr=0.0005, latent_dim=256), False),
    'L4': ('size', 0.5, 'blocks 8/8 -> 4/4', recipe(encoder_blocks=4, decoder_blocks=4), False),
    'L12': ('size', 1.5, 'blocks 8/8 -> 12/12', recipe(encoder_blocks=12, decoder_blocks=12), True),
    # ---- ref: arms of b300_hp kept as references (node 135, beside its base) ----
    'ell1': ('ref', 1, 'lambda_ell 10 -> 1', recipe(lambda_ell='1.0'), True),
    'ell100': ('ref', 1, 'lambda_ell 10 -> 100', recipe(lambda_ell='100.0'), True),
    'kl10': ('ref', 1, 'KL 1e-6 -> 1e-10', recipe(kl_weight='0.0000000001'), True),
    'kl4': ('ref', 1, 'KL 1e-6 -> 1e-4', recipe(kl_weight='0.0001'), True),
    'c.3': ('ref', 1, 'consistency 1 -> 0.3', recipe(consistency_weight='0.3'), True),
    'c3': ('ref', 1, 'consistency 1 -> 3', recipe(consistency_weight='3.0'), True),
    'n2k': ('ref', 4, 'nodes per sample 512 -> 2048', recipe(max_nodes=2048), True),
    # ---- all: every finished training file, not Deformed-ABC alone (node 137, with stage 2 on it: ALL_B) ----
    'all': ('all', 2.3, 'trained on seven training files (Deformed-ABC v2, static, openhw_v2, own158_v2, cadfs_v2, '
            'thingi10k_v2, deepjeb_3d)', recipe(datasets=', '.join(TRAIN_ALL)), False),
    'all_d256': ('all', 5, 'the seven training files of all, width 128 -> 256, lr 0.0005 (more data, larger model)',
                 recipe(lr=0.0005, latent_dim=256, datasets=', '.join(TRAIN_ALL)), False),
}
A_GROUPS = ('ep', 'bat', 'size', 'ref', 'all')

# ---- B: stage 2 -------------------------------------------------------------------------------------------------
# Per processor its own method's recipe at batch 1 for 10 epochs (640k optimizer steps), and batch 8 / 32 at the
# same number of steps (80 / 320 epochs, lr x sqrt(batch)); the analyses of a step go through the model TOGETHER
# (methods/UCAE model/stage2.StepBatch). Warm-up and the start of the physical-value loss at 10 % of the epochs, 10
# validations (16 fixed analyses, all nodes, at least one per batch), 10 kept copies; bf16 + compiled frozen encoder.
CORES = {'ab': 'ab_upt', 'tr': 'transolver', 'hm': 'himgn'}
B_BASE = dict(DATA_KEYS, infer_chunk_size='131072', num_workers='12',
              use_amp='True',        # bf16 autocast in stage 2 (FlashAttention for ab_upt); decoder output + loss 32/64-bit
              use_compile='True')    # torch.compile of the frozen encoder (the processors run eagerly)
B_CORE = {
    'ab': {},                                          # base config = reference AB-UPT layout, 16,384 random anchors
    'tr': {'max_nodes': '0'},                          # all nodes: no train / inference slice mismatch
    'hm': {'processor_checkpointing': 'False'},        # always the two coarse levels of the base config
}
B_LR = {'ab': 0.00005, 'tr': 0.001, 'hm': 0.0001}
B_BATCHES = (1, 8, 32)
AB_WIDTHS = {128: 2, 256: 4}                           # ab_upt width -> heads (64 numbers per head, as 192 / 3)


def b_recipe(core, batch):
    """Keys of a stage-2 training at `batch` analyses per step and the optimizer steps of batch 1 x 10 epochs."""
    e = 10 * batch
    d = dict(B_BASE, **B_CORE[core], batch_size=str(batch), grad_accum_steps='1', training_epochs=str(e),
             warmup_epochs=str(max(1, e // 10)), physical_start_epoch=str(max(1, e // 10)),
             val_interval=str(max(1, e // 10)), keep_checkpoint_every=str(max(1, e // 10)),
             val_batches=str(max(1, 16 // batch)), learningr=_num(B_LR[core] * batch ** 0.5))
    if core == 'hm' and batch > 1:                     # all nodes of up to 32 analyses at once: recompute, not keep
        d['processor_checkpointing'] = 'True'
    if SMOKE:                                          # a few steps per job, no compile (smoke test only)
        d.update(training_epochs='1', warmup_epochs='1', physical_start_epoch='0', val_interval='1',
                 keep_checkpoint_every='1', num_workers='2', use_compile='False', batch_size=str(min(batch, 2)))
        if core == 'ab':
            d.update(anchor_nodes='2048', geometry_supernodes='1024')          # an 8 GB card
    return d


def b_arms(core):
    """{arm: (keys, what it is, cost in units of a stage-1 base (start order only))}."""
    arms = {}
    if core == 'ab':                                   # user 2026-12-30: widths 128 and 256, not the paper's 192
        for w, heads in AB_WIDTHS.items():
            for b in B_BATCHES:
                arms[f'w{w}b{b}'] = (dict(b_recipe(core, b), processor_width=str(w), processor_heads=str(heads)),
                                     f'width {w} ({heads} heads), batch {b}, {10 * b} epochs',
                                     10 * b * (1.5 if w == 256 else 1) / (b ** 0.5))
        return arms
    for b in B_BATCHES:
        arms[f'b{b}'] = (b_recipe(core, b), f'batch {b}, {10 * b} epochs, lr x {b ** 0.5:.3g}', 10 * b / (b ** 0.5))
    if core == 'tr':                                   # one change from batch 1
        for m in (32, 128):
            arms[f'sl{m}'] = (dict(b_recipe(core, 1), transolver_slices=str(m)), f'batch 1, slices 64 -> {m}', 10)
    return arms


# Stage 2 on another encoder: every processor at its own recipe (batch 1, 10 epochs). On `all` (node 137) trained on
# the same seven files, HI-MGN recomputing its activations (DeepJEB 3D analyses have up to 980k nodes); on `d256`
# (node 136) on Deformed-ABC v2 like B.
ALL_B = (('ab', 'w128b1'), ('ab', 'w256b1'), ('tr', 'b1'), ('hm', 'b1'))

NODES = {'135': 'base, ref, then stage 2 on base', '136': 'ep, size, then stage 2 on d256',
         '137': 'all, all_d256, bat, then stage 2 on all'}
ALL_NODE = '137'                                       # the node with every training file (group all)
# stage-1 groups per node (`base` also on 135: the encoder of B; the nodes share no storage) and stage 2 per node:
# (encoder job, [(core, arm)]). Node 135 runs `ref` while its `base` trains (the B jobs wait for it anyway).
NODE_GROUPS = {'135': ('ref',), '136': ('ep', 'size'), '137': ('all', 'bat')}
STAGE2 = {'135': ('base', [(c, a) for c in CORES for a in b_arms(c)]), '136': ('d256', list(ALL_B)),
          '137': ('all', list(ALL_B))}


def b_name(core, arm):
    return f'{core}_{arm}'


def s2_name(enc, core, arm):
    """Job name of a stage-2 job on encoder `enc`: <core>_<arm> on base (B), <enc>_<core>_<arm> otherwise."""
    return b_name(core, arm) if enc == 'base' else f'{enc}_{core}_{arm}'


def all_name(core, arm):
    return s2_name('all', core, arm)


def jobs_of(node):
    """[(job, kind, after)] of a node in start order: kind s1 (stage 1) or s2 (stage 2), after = the stage-1 job whose
    frozen encoder a stage-2 job needs (None for stage 1). Shortest first (user 2026-12-30), the encoder of the node's
    stage-2 jobs before everything else; the runner starts the first job that is ready."""
    s1 = [(j, 's1', None, A_JOBS[j][1]) for j in A_JOBS
          if A_JOBS[j][0] in NODE_GROUPS[node] or (node == '135' and j == 'base')]
    enc, arms = STAGE2[node]
    s2 = [(s2_name(enc, c, a), 's2', enc, b_arms(c)[a][2]) for c, a in arms]
    order = sorted(enumerate(s1 + s2), key=lambda ix: (ix[1][0] != enc, ix[1][3], ix[0]))
    return [(j, kind, after) for _, (j, kind, after, _) in order]


# ---- writing ----------------------------------------------------------------------------------------------------
def rewrite(src, overrides, header):
    """Base config text with the values of `overrides` replaced in place (inline comment kept unless the value
    changed), keys missing from the base appended."""
    left, out = dict(overrides), [header]
    for line in Path(src).read_text(encoding='utf-8').splitlines():
        body = line.split('#')[0]
        key = body.split()[0] if body.strip() and not body.lstrip().startswith('%') else None
        if key in left:
            value = left.pop(key)
            old = body.split(None, 1)[1].strip() if len(body.split(None, 1)) > 1 else ''
            comment = line[len(body):] if old == value else ''
            line = f'{key:<22} {value}' + (f'    {comment.strip()}' if comment else '')
        out.append(line.rstrip())
    if left:
        out += ['', '% added by b300_fit/make_sweep.py'] + [f'{k:<22} {v}' for k, v in left.items()]
    return '\n'.join(out) + '\n'


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def score_keys(short, run, kind):
    stem, extra, _ = SETS[short]
    return dict(dataset_dir=DATA, datasets=stem, cache_dir=f'{OUT}/cache', modelpath=f'{run}/model.pth',
                inference_output_dir=f'{run}/{kind}_{short}', infer_chunk_size='131072', **extra)


def a_job(arm):
    """{config name: text} of stage-1 job <arm>."""
    run = f'{OUT}/{arm}'
    data = 'the seven training files' if A_JOBS[arm][0] == 'all' else 'Deformed-ABC v2'
    head = (f'% b300_fit {arm}: stage 1 on {data}, {A_JOBS[arm][2]} '
            f'(written by configs/UCAE/b300_fit/make_sweep.py; edit that, not this file)')
    base = CONFIGS / 'structural'
    out = {'config_train.txt': rewrite(base / 'config_train_ucae.txt',
                                       dict(A_JOBS[arm][3], modelpath=f'{run}/model.pth',
                                            log_file_dir=f'{run}/train.log'), head)}
    for short in SETS:
        out[f'score_{short}.txt'] = rewrite(base / 'config_infer_ucae.txt', score_keys(short, run, 'infer'),
                                           head + f' - scoring on {SETS[short][0]}_infer.h5')
    return out


def b_job(core, arm, encoder, run, title, **more):
    """{config name: text} of a stage-2 job: processor CORES[core], arm `arm` (b_arms), frozen encoder `encoder`,
    outputs in `run` (paths relative to methods/UCAE); `more` = further training keys (datasets of `all`)."""
    p = CORES[core]
    base = CONFIGS / 'stage2'
    head = f'% b300_fit {title} (written by configs/UCAE/b300_fit/make_sweep.py; edit that, not this file)'
    train = dict(b_arms(core)[arm][0], encoder_modelpath=encoder, modelpath=f'{run}/model.pth',
                 log_file_dir=f'{run}/train.log', **more)
    out = {'config_train.txt': rewrite(base / f'config_train_{p}_ucae.txt', train, head)}
    for short in SETS:
        out[f'score_{short}.txt'] = rewrite(base / f'config_predict_{p}_ucae.txt', score_keys(short, run, 'predict'),
                                           head + f' - scoring on {SETS[short][0]}_infer.h5')
    return out


def main():
    n = 0
    for arm in A_JOBS:
        for name, text in a_job(arm).items():
            write(HERE / 'jobs' / arm / name, text)
            n += 1
    for core in CORES:
        for arm, (_, what, _) in b_arms(core).items():
            job = b_name(core, arm)
            texts = b_job(core, arm, ENCODER_B, f'{OUT}/{job}',
                          f'{job}: stage 2, {CORES[core]} on the frozen base, {what}')
            for name, text in texts.items():
                write(HERE / 'jobs' / job / name, text)
                n += 1
    for enc, arms in (STAGE2['136'], STAGE2['137']):
        for core, arm in arms:
            job = s2_name(enc, core, arm)
            if enc == 'all':
                texts = b_job(core, arm, ENCODER_ALL, f'{OUT}/{job}',
                              f'{job}: stage 2 on the seven training files, {CORES[core]} on the frozen `all`, '
                              f'{b_arms(core)[arm][1]}', datasets=', '.join(TRAIN_ALL),
                              **({'processor_checkpointing': 'True'} if core == 'hm' else {}))
            else:
                texts = b_job(core, arm, f'{OUT}/{enc}/model.pth', f'{OUT}/{job}',
                              f'{job}: stage 2, {CORES[core]} on the frozen `{enc}`, {b_arms(core)[arm][1]}')
            for name, text in texts.items():
                write(HERE / 'jobs' / job / name, text)
                n += 1
    print(f'{n} configs written under {HERE}; jobs per node: '
          + ', '.join(f'{node} {len(jobs_of(node))}' for node in NODES))


if __name__ == '__main__':
    main()
