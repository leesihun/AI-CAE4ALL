#!/usr/bin/env python3
"""Writes the configs of the b300_hp round (standard library only). Run again after editing: the output is a pure
function of the base files below and the tables here.

    python configs/UCAE/b300_hp/make_sweep.py

Round (README.md): hyperparameters of UCAE on Deformed-ABC v2 (deformed_abc_v2.h5 trains), one change from a base
per arm, every model scored on four test sets (SETS). One epoch = one pass over the 43,068 training analyses.

  A  stage 1 (encoder + decoder), 23 jobs on node A: base = the recipe of sweep/s17_best (latent 128, lr 0.001, bf16 +
     torch.compile, 512 random nodes per sample) at 100 epochs of 16 samples per step; then one change per arm.
  B  stage 2 (processor between the frozen encoder and decoder of A/base), 29 jobs on node B (the node that ran
     b300_dabc2: its data cache is there). The nodes share no storage, so node B first trains A/base itself (the
     same config as on node A), then the B jobs on it: per processor a base (each processor with its own method's
     recipe, 10 epochs of one analysis per step) and one change per arm. B and C thus start from the same stage-1
     recipe (the user, 2026-12-29: "stage 1의 하나는 똑같이 하자 ... 공평하게").
  C  stage 2 of the three processors (B's base recipe) on the best encoder of A: 3 jobs on node A after A. Their
     configs are written by run.py once A is scored (c_configs below), since the encoder is not known before.

Scoring of every job, per set: stage 1 mode inference, stage 2 mode predict. Stage-1 numbers are table A (results:
displacement, stress, strain) reconstructed; stage-2 numbers are table A at the loaded time predicted.
"""
import os
from pathlib import Path

# HP_* environment overrides exist for the local smoke test (a small copy of the round); leave them unset on B300.
SMOKE = bool(os.environ.get('HP_SMOKE'))
HERE = Path(os.environ.get('HP_CONFIGS', Path(__file__).resolve().parent)).resolve()   # where the configs go
CONFIGS = Path(__file__).resolve().parent.parent       # configs/UCAE (the base configs)
OUT = os.environ.get('HP_OUT', '../../output/ucae/b300_hp')                 # paths relative to methods/UCAE
DATA = os.environ.get('HP_DATA', '../../dataset/foundation_model/structural')
INFERSET = f'{DATA}/inferset'
ENCODER_B = f'{OUT}/A/base/model.pth'                  # B's frozen encoder: A/base, trained on node B too
DABC2_CACHE = os.environ.get('HP_DABC2_CACHE', '../../output/ucae/b300_dabc2/cache')    # node B: reused, not rebuilt

# test sets: short name -> (file stem, folder, extra keys). deformed_abc_v2 is read from the data cache of the
# training file (its own inference split); the others straight from their h5 file in inferset/ (no cache). Shell
# files carry 6 shell-only channels that no training file has: scored on the 42 channels they share with the solid
# files (part_id is never a channel).
SHELL_CHANNELS = (
    'displacement_x displacement_y displacement_z stress_xx stress_yy stress_zz stress_xy stress_yz stress_zx '
    'strain_xx strain_yy strain_zz strain_xy strain_yz strain_zx equivalent_plastic_strain von_mises_stress '
    'prescribed_displacement_x prescribed_displacement_y prescribed_displacement_z traction_x traction_y traction_z '
    'body_acceleration_x body_acceleration_y body_acceleration_z temperature_change time_step youngs_modulus '
    'poisson_ratio thermal_expansion density rayleigh_alpha rayleigh_beta yield_strength hardening_modulus '
    'hyperelastic_c10 hyperelastic_d1 friction_coefficient').split()
SETS = {
    'dabc': ('deformed_abc_v2', DATA, {'use_data_cache': 'True'}),
    'st': ('static', INFERSET, {'use_data_cache': 'False'}),
    'hw': ('openhw_v2', INFERSET, {'use_data_cache': 'False'}),
    'sh': ('shell_v2', INFERSET, {'use_data_cache': 'False', 'channels': ', '.join(SHELL_CHANNELS)}),
}
COMMON = {'dataset_dir': DATA, 'datasets': 'deformed_abc_v2', 'cache_dir': f'{OUT}/cache'}
DROP = ('steps_per_epoch',)                            # gone since 2026-12-29: one epoch = one pass

# ---- A: stage 1 -------------------------------------------------------------------------------------------------
# 100 epochs x 2,692 steps x 16 samples = 269k steps (s17_best: 200 x 1,000 x 16). physical_start_epoch = 10 % of
# the epochs as in s17_best (20 of 200), warmup 1 epoch.
A_BASE = dict(COMMON, training_epochs='100', warmup_epochs='1', physical_start_epoch='10', batch_size='16',
              grad_accum_steps='1', num_workers='8', val_interval='5')
A_ARMS = {                                             # arm: overrides of A_BASE (one change each)
    'base': {},
    's1': {'seed': '1'}, 's2': {'seed': '2'},
    'e50': {'training_epochs': '50', 'physical_start_epoch': '5'},
    'e200': {'training_epochs': '200', 'physical_start_epoch': '20'},
    'lr4': {'learningr': '0.0001'},
    'B1': {'batch_size': '1'}, 'B8': {'batch_size': '8'}, 'B32': {'batch_size': '32'},
    'wd5': {'weight_decay': '0.05'},
    'L8M4': {'encoder_blocks': '8', 'decoder_blocks': '4'},
    'L4M8': {'encoder_blocks': '4', 'decoder_blocks': '8'},
    'L12': {'encoder_blocks': '12', 'decoder_blocks': '12'},
    'L16': {'encoder_blocks': '16', 'decoder_blocks': '16'},
    'h8': {'head_size': '8'}, 'h32': {'head_size': '32'},
    'ell1': {'lambda_ell': '1.0'}, 'ell100': {'lambda_ell': '100.0'},
    'kl10': {'kl_weight': '0.0000000001'}, 'kl4': {'kl_weight': '0.0001'},
    'c.3': {'consistency_weight': '0.3'}, 'c3': {'consistency_weight': '3.0'},
    'n2k': {'max_nodes': '2048'},
}
# what each arm changes (base value -> arm value), for the config titles and the README
A_WHAT = {
    'base': 's17_best recipe, 100 epochs, batch 16, 512 nodes', 's1': 'seed 0 -> 1', 's2': 'seed 0 -> 2',
    'e50': 'epochs 100 -> 50', 'e200': 'epochs 100 -> 200', 'lr4': 'lr 0.001 -> 0.0001',
    'B1': 'batch 16 -> 1', 'B8': 'batch 16 -> 8', 'B32': 'batch 16 -> 32', 'wd5': 'weight decay 0.01 -> 0.05',
    'L8M4': 'blocks 8/8 -> 8/4', 'L4M8': 'blocks 8/8 -> 4/8', 'L12': 'blocks 8/8 -> 12/12',
    'L16': 'blocks 8/8 -> 16/16', 'h8': 'head size 16 -> 8', 'h32': 'head size 16 -> 32',
    'ell1': 'lambda_ell 10 -> 1', 'ell100': 'lambda_ell 10 -> 100', 'kl10': 'KL 1e-6 -> 1e-10',
    'kl4': 'KL 1e-6 -> 1e-4', 'c.3': 'consistency 1 -> 0.3', 'c3': 'consistency 1 -> 3',
    'n2k': 'nodes per sample 512 -> 2048',
}

# ---- B: stage 2 -------------------------------------------------------------------------------------------------
# 10 epochs x 43,068 steps x 1 analysis = 431k steps (b300_dabc2: 100 x 2,000 = 200k). physical_start_epoch and the
# warmup 1 epoch; validation every epoch (16 fixed analyses, all nodes).
CORES = {'ab': 'ab_upt', 'tr': 'transolver', 'hm': 'himgn'}
B_BASE = dict(COMMON, training_epochs='10', warmup_epochs='1', physical_start_epoch='1', val_interval='1',
              infer_chunk_size='131072', num_workers='12',
              use_amp='True',        # bf16 autocast in stage 2 (FlashAttention for ab_upt); decoder output + loss 32/64-bit
              use_compile='True')    # torch.compile of the frozen encoder (the processors run eagerly)
B_CORE = {                                             # as in b300_dabc2 (memory is no limit on B300)
    'ab': {},                                          # base config = reference AB-UPT layout, 16,384 random anchors
    'tr': {'max_nodes': '0'},                          # all nodes: no train / inference slice mismatch
    'hm': {'processor_checkpointing': 'False'},        # always the two coarse levels of the base config
}
if SMOKE:                                              # a few steps per job, no compile (smoke test only)
    A_BASE.update(training_epochs='2', physical_start_epoch='1', val_interval='1', use_compile='False',
                  num_workers='2', batch_size='4')                     # an 8 GB card
    B_BASE.update(training_epochs='1', physical_start_epoch='0', num_workers='2', use_compile='False')
B_LR = {'ab': 0.00005, 'tr': 0.001, 'hm': 0.0001}
B_WIDTH = {'ab': 192, 'tr': 256, 'hm': 128}


def _num(x):
    return f'{x:.10f}'.rstrip('0').rstrip('.')


def b_arms(core):
    arms = {
        'base': {},
        'b4': {'batch_size': '4'}, 'b8': {'batch_size': '8'},
        'lr.5': {'learningr': _num(B_LR[core] / 2)}, 'lr2': {'learningr': _num(B_LR[core] * 2)},
        'e5': {'training_epochs': '5'}, 'e20': {'training_epochs': '20', 'physical_start_epoch': '2'},
        'w.5': {'processor_width': str(B_WIDTH[core] // 2)}, 'w2': {'processor_width': str(B_WIDTH[core] * 2)},
    }   # no one-stage arms (encoder_train finetune / scratch): the user dropped them 2026-12-29 (too slow: the
        # trained encoder sees every channel token of every node of an analysis, ~4x the encoder work per step)
    if core == 'tr':
        arms.update({'sl32': {'transolver_slices': '32'}, 'sl128': {'transolver_slices': '128'}})
    return arms


B_WHAT = {
    'base': 'own method recipe, 10 epochs, batch 1', 'b4': 'batch 1 -> 4', 'b8': 'batch 1 -> 8',
    'lr.5': 'lr x 0.5', 'lr2': 'lr x 2', 'e5': 'epochs 10 -> 5', 'e20': 'epochs 10 -> 20',
    'w.5': 'width x 0.5', 'w2': 'width x 2',
    'sl32': 'slices 64 -> 32',
    'sl128': 'slices 64 -> 128',
}


# ---- writing ----------------------------------------------------------------------------------------------------
def rewrite(src, overrides, header):
    """Base config text with the values of `overrides` replaced in place (inline comment kept unless the value
    changed), DROP keys removed, keys missing from the base appended."""
    left, out = dict(overrides), [header]
    for line in Path(src).read_text(encoding='utf-8').splitlines():
        if line.startswith('% sweep stage'):                       # the base run's own title line
            continue
        if 'steps_per_epoch' in line and line.lstrip().startswith('%'):
            line = '% training: one epoch = one pass over the training analyses'
        body = line.split('#')[0]
        key = body.split()[0] if body.strip() and not body.lstrip().startswith('%') else None
        if key in DROP:
            continue
        if key in left:
            value = left.pop(key)
            old = body.split(None, 1)[1].strip() if len(body.split(None, 1)) > 1 else ''
            comment = line[len(body):] if old == value else ''
            line = f'{key:<22} {value}' + (f'    {comment.strip()}' if comment else '')
        out.append(line.rstrip())
    if left:
        out += ['', '% added by b300_hp/make_sweep.py'] + [f'{k:<22} {v}' for k, v in left.items()]
    return '\n'.join(out) + '\n'


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def score_overrides(short, run_dir, kind):
    """Scoring keys for set `short` of a job whose outputs live in run_dir (kind 'infer' or 'predict')."""
    stem, folder, extra = SETS[short]
    return dict(dataset_dir=folder, datasets=stem, cache_dir=f'{OUT}/cache', modelpath=f'{run_dir}/model.pth',
                inference_output_dir=f'{run_dir}/{kind}_{short}', infer_chunk_size='131072', **extra)


def a_job(arm):
    """{config name: text} of stage-1 job A/<arm>."""
    run = f'{OUT}/A/{arm}'
    s17 = CONFIGS / 'sweep' / 's17_best'
    head = (f'% b300_hp A/{arm}: stage 1 on Deformed-ABC v2, {A_WHAT[arm]} '
            f'(written by configs/UCAE/b300_hp/make_sweep.py; edit that, not this file)')
    out = {'config_train.txt': rewrite(s17 / 'config_train_ucae.txt',
                                       dict(A_BASE, **A_ARMS[arm], modelpath=f'{run}/model.pth',
                                            log_file_dir=f'{run}/train.log'), head)}
    for short in SETS:
        out[f'score_{short}.txt'] = rewrite(s17 / 'config_infer_ucae.txt', score_overrides(short, run, 'infer'),
                                           head + f' - scoring on {SETS[short][0]}_infer.h5')
    return out


def b_job(core, arm, encoder, run, title):
    """{config name: text} of a stage-2 job: processor CORES[core], B arm `arm`, frozen encoder `encoder`, outputs in
    `run` (paths relative to methods/UCAE)."""
    p = CORES[core]
    base = CONFIGS / 'stage2'
    head = f'% b300_hp {title} (written by configs/UCAE/b300_hp/make_sweep.py; edit that, not this file)'
    train = dict(B_BASE, **B_CORE[core], **b_arms(core)[arm], encoder_modelpath=encoder,
                 modelpath=f'{run}/model.pth', log_file_dir=f'{run}/train.log')
    out = {'config_train.txt': rewrite(base / f'config_train_{p}_ucae.txt', train, head)}
    for short in SETS:
        out[f'score_{short}.txt'] = rewrite(base / f'config_predict_{p}_ucae.txt',
                                           score_overrides(short, run, 'predict'),
                                           head + f' - scoring on {SETS[short][0]}_infer.h5')
    return out


def c_configs(encoder_arm, folder):
    """Writes the three C jobs (B base recipe on A/<encoder_arm>) under `folder`/<core>/; called by run.py."""
    for core in CORES:
        texts = b_job(core, 'base', f'{OUT}/A/{encoder_arm}/model.pth', f'{OUT}/C/{core}',
                      f'C/{core}: stage 2, {CORES[core]} (B base recipe) on the frozen A/{encoder_arm}')
        for name, text in texts.items():
            write(Path(folder) / core / name, text)


def main():
    n = 0
    for arm in A_ARMS:
        for name, text in a_job(arm).items():
            write(HERE / 'A' / arm / name, text)
            n += 1
    for core in CORES:
        for arm in b_arms(core):
            job = f'{core}_{arm}'
            texts = b_job(core, arm, ENCODER_B, f'{OUT}/B/{job}',
                          f'B/{job}: stage 2, {CORES[core]} on the frozen A/base, {B_WHAT[arm]}')
            for name, text in texts.items():
                write(HERE / 'B' / job / name, text)
                n += 1
    print(f'{n} configs written under {HERE} (A {len(A_ARMS)} jobs, B {sum(len(b_arms(c)) for c in CORES)} jobs)')


if __name__ == '__main__':
    main()
