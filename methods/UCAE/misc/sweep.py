"""Hyperparameter sweep of stage 1: writes one train + one infer config per run; launches nothing.

  python misc/sweep.py --stage 1 [--best lr=0.0005 latent_dim=128 encoder_blocks=2 ...]

Run from methods/UCAE. Configs go to ../../configs/UCAE/sweep/s<stage>_<name>/, artifacts to
../../output/ucae/sweep/s<stage>_<name>/. Every run keeps all other values of the base train config
(configs/UCAE/structural/config_train_ucae.txt), including the training budget, so runs compare at equal steps.
Selection metric: median over analyses of the table-A relative L2 with the DECODED mean and scale (inference
summary.txt); a smaller model wins a tie (difference below the seed spread of stage 7).

Stages (each starts from the best values of the stages before it, passed with --best):
  1  learning rate            learningr in {0.0002, 0.0005, 0.001}            at the base network
  2  token size               latent_dim in {32, 64, 128, 256}            (encoder_blocks of the base)
  3  encoder depth            encoder_blocks in {1, 2, 4, 8}                  at the best latent_dim
  4  head size                head_size in {8, 16, 32} (heads = d / head_size)
  5  decoder depth            decoder_blocks in {1, 2, 4}
  6  scale-loss weight        lambda_ell in {1, 10, 100, 1000}
  7  seeds                    the best config and the runner-up of stages 2-3, seeds 1 and 2
  8  round 2 (2026-12-26)     all at once from ROUND2 (d 128, lr 0.001, 'linear' input layer, rotation + origin
                              shift): the base, each change left out once, encoder blocks 1 / 4, decoder blocks 1 / 4,
                              head size 32, 200 epochs. --best is not used. Trained with the 'linear' input layer
                              of that day, which multiplied the inputs by 1/4 (aarl code_r2); superseded by stage 9.
  9  round 3 (2026-12-26)     base = stage 8 base with the 'linear' input layer without the factor 1/4 and a
                              variational token (kl_weight 1e-6). Runs chosen with the user: base, base with seed 1,
                              each change left out once (no_aug, old_input, no_kl), encoder AND decoder blocks 4 and 8
                              (always equal), 200 epochs.
  10 round 4 (2026-12-26)     physical-value loss ablation: the stage-9 base (same seed) plus physical_weight
                              alpha in {0.1, 1, 10} from epoch 20, when the round-3 runs had a stable decoded scale
                              (valid loss below 0.1). The alpha = 0 run is s9_base.
  11 round 5 (2026-12-26)     channel subset of table A on / off, both with the new rotation frames (original 30 %,
                              axis map 20 %, any angle 50 %; general_modules/augment.py), else the stage-9 base.
                              Not comparable with stages 9-10, which turned every pair by any angle.
  12 round 6 (2026-12-27)     stage-11 settings (new rotation frames), compared with s11_subset:
                              pair    = subset_pair (full view + subset view of table A every sample), no consistency
                              pair_c1 = the same with consistency_weight 1 (pair vs pair_c1: same compute, ~1.5x a
                                        stage-11 step, so the consistency term alone is compared)
                              presence = s11_subset + presence head, presence_weight 1 (tables A and B)
  13 round 7 (2026-12-27)     what helped so far, together: 200 epochs (s9_ep200), physical_weight 1 from epoch 20
                              (s10_phys1.0) and the new rotation frames (stage 11). One run, ep200_phys1.
  15 round 8 (2026-12-27)     best = stages 9-13 together + subset pair, consistency 1, 8 + 8 blocks; d 256, d 32
  16 round 9 (2026-12-28)     the stage-15 runs with use_amp + use_compile (bf16 + torch.compile)
  17 round 10 (2026-12-28)    stage 16 again with the faster code (3.8x fp32 for best); d256 at batch 8 x 2
                              and lr 0.0005 (KL spikes at lr 0.001)
  18 round 11 (2026-12-29)    s17_best trained on Deformed-ABC v2 instead of static (datasets deformed_abc_v2, train
                              and infer config), to be scored on static_infer and deepjeb_v2_infer as well
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'structural', 'config_train_ucae.txt')
INFER = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'structural', 'config_infer_ucae.txt')

GRID = {
    1: [('lr', {'learningr': x}) for x in (0.0002, 0.0005, 0.001)],
    2: [(f'd{d}', {'latent_dim': d}) for d in (32, 64, 128, 256)],
    3: [(f'L{L}', {'encoder_blocks': L}) for L in (1, 2, 4, 8)],
    4: [(f'head{h}', {'head_size': h}) for h in (8, 16, 32)],
    5: [(f'M{m}', {'decoder_blocks': m}) for m in (1, 2, 4)],
    6: [(f'lambda_ell{x}', {'lambda_ell': float(x)}) for x in (1, 10, 100, 1000)],
}
SEEDS = 7
ROUND = 8
ROUND2 = {'latent_dim': 128, 'learningr': 0.001, 'input_layer': 'linear', 'augment_rotation': True,
          'augment_shift': 2.0}
ROUND2_RUNS = [('base', {}), ('no_aug', {'augment_rotation': False, 'augment_shift': 0.0}),
               ('old_input', {'input_layer': 'layernorm'}),
               ('L1', {'encoder_blocks': 1}), ('L4', {'encoder_blocks': 4}),
               ('M1', {'decoder_blocks': 1}), ('M4', {'decoder_blocks': 4}), ('head32', {'head_size': 32}),
               ('ep200', {'training_epochs': 200})]
ROUND3 = dict(ROUND2, kl_weight='0.000001')               # written as a decimal: the parser keeps 1e-06 a string
ROUND3_RUNS = [('base', {}), ('base_seed1', {'seed': 1}), ('no_aug', {'augment_rotation': False, 'augment_shift': 0.0}),
               ('old_input', {'input_layer': 'layernorm'}), ('no_kl', {'kl_weight': 0.0}),
               ('blocks4', {'encoder_blocks': 4, 'decoder_blocks': 4}),
               ('blocks8', {'encoder_blocks': 8, 'decoder_blocks': 8}), ('ep200', {'training_epochs': 200})]
ROUND4_RUNS = [(f'phys{a}', {'physical_weight': a, 'physical_start_epoch': 20}) for a in ('0.1', '1.0', '10.0')]
ROUND5_RUNS = [('base', {}), ('subset', {'channel_subset': True})]
ROUND6_RUNS = [('pair', {'subset_pair': True}), ('pair_c1', {'subset_pair': True, 'consistency_weight': 1.0}),
               ('presence', {'channel_subset': True, 'presence_weight': 1.0})]
ROUND7_RUNS = [('ep200_phys1', {'training_epochs': 200, 'physical_weight': '1.0', 'physical_start_epoch': 20})]
# round 8 (stage 15): what helped in rounds 3-7 together, gains within the seed spread included; KL kept
ROUND8_RUNS = [('best', dict(ROUND7_RUNS[0][1], subset_pair=True, consistency_weight=1.0,
                             encoder_blocks=8, decoder_blocks=8))]
ROUND8_RUNS += [('best_d256', dict(ROUND8_RUNS[0][1], latent_dim=256, batch_size=4, grad_accum_steps=4))]   # same 16 samples a step, half the memory (d128 used 15 GB)
ROUND8_RUNS += [('best_d32', dict(ROUND8_RUNS[0][1], latent_dim=32))]
# round 9 (stage 16, 2026-12-28): the three stage-15 runs again with bf16 autocast + torch.compile (2.6x faster on a
# 3090, measured on the s15_best batches); the user stopped the fp32 stage-15 runs for these
ROUND9_RUNS = [(name, dict(over, use_amp=True, use_compile=True)) for name, over in ROUND8_RUNS]
# round 10 (stage 17, 2026-12-28): the same three runs with the faster code of that day (whole loss compiled, bf16
# attention, gather backward, fused AdamW; same numbers); d256 now fits batch 8 x 2 (same 16 samples a step)
ROUND10_RUNS = [(name, over) for name, over in ROUND9_RUNS if name != 'best_d256']
# d256 at lr 0.001 had KL spikes up to 1e20 at every 2nd epoch (fp32 s15 and bf16 s16): the user chose lr 0.0005
# (stage 2 trained d256 well at 0.0005)
ROUND10_RUNS += [('best_d256_lr0.0005', dict(ROUND9_RUNS[1][1], batch_size=8, grad_accum_steps=2, learningr=0.0005))]
# round 11 (stage 18, 2026-12-29): s17_best (static only) reconstructs static_infer and DeepJEB well but fails on
# Deformed-ABC v2, whose materials and sizes lie outside static's; the user: train best 128 on Deformed-ABC v2 and score
# the encoder-decoder on the other sets
ROUND11_RUNS = [('dabc_best', dict(ROUND10_RUNS[0][1], datasets='deformed_abc_v2'))]
LAST_STAGE = 18


def runs(stage, best, runner_up=None):
    """-> list of (run name, overrides of the base config)."""
    if stage == ROUND:
        return [(name, dict(ROUND2, **over)) for name, over in ROUND2_RUNS]
    if stage == ROUND + 1:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND3_RUNS]
    if stage == ROUND + 2:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND4_RUNS]
    if stage == ROUND + 3:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND5_RUNS]
    if stage == ROUND + 4:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND6_RUNS]
    if stage == ROUND + 5:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND7_RUNS]
    if stage == ROUND + 6:
        raise SystemExit('stage 14 (ep200_phys1_subset) was removed on 2026-12-27')
    if stage == ROUND + 7:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND8_RUNS]
    if stage == ROUND + 8:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND9_RUNS]
    if stage == ROUND + 9:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND10_RUNS]
    if stage == ROUND + 10:
        return [(name, dict(ROUND3, **over)) for name, over in ROUND11_RUNS]
    if stage == SEEDS:
        out = [(f'best_seed{s}', dict(best, seed=s)) for s in (1, 2)]
        if runner_up:
            out += [(f'second_seed{s}', dict(best, **runner_up, seed=s)) for s in (1, 2)]
        return out
    out = []
    for name, over in GRID[stage]:
        if name == 'lr':
            name = f"lr{over['learningr']}"
        cfg = dict(best, **over)
        d, h = cfg.get('latent_dim', 128), cfg.get('head_size', 16)
        if d % h == 0 and d >= h:                                       # at least one head of size h
            out.append((name, cfg))
    return out


def rewrite(text, values):
    """Replace the value of every key in `values` in a flat config text (comments kept); append missing keys."""
    lines, done = [], set()
    for line in text.splitlines():
        parts = line.split()
        key = parts[0].lower() if parts and not line.lstrip().startswith('%') else None
        if key in values:
            comment = ('    #' + line.split('#', 1)[1]) if '#' in line else ''
            line = f'{key:22s} {values[key]}{comment}'
            done.add(key)
        lines.append(line)
    lines += [f'{k:22s} {v}' for k, v in values.items() if k not in done]
    return '\n'.join(lines) + '\n'


def parse_pairs(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split('=', 1)
        out[k if k != 'lr' else 'learningr'] = float(v) if '.' in v else int(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, required=True, choices=range(1, LAST_STAGE + 1))
    ap.add_argument('--best', nargs='*', help='key=value of the best runs so far, e.g. lr=0.0005 latent_dim=128')
    ap.add_argument('--runner-up', nargs='*', help='stage 7 only: key=value of the second-best config of stages 2-3')
    args = ap.parse_args(argv)
    base, infer = open(BASE, encoding='utf-8').read(), open(INFER, encoding='utf-8').read()
    for name, over in runs(args.stage, parse_pairs(args.best), parse_pairs(args.runner_up)):
        tag = f's{args.stage}_{name}'
        out = f'../../output/ucae/sweep/{tag}'
        folder = os.path.join(HERE, '..', '..', 'configs', 'UCAE', 'sweep', tag)
        os.makedirs(folder, exist_ok=True)
        head = f'% sweep stage {args.stage}, run {name}: {over} (written by methods/UCAE/misc/sweep.py)\n'
        train = rewrite(base, dict(over, modelpath=f'{out}/model.pth', log_file_dir=f'{out}/train.log'))
        test = rewrite(infer, dict({k: over[k] for k in ('datasets',) if k in over},
                                   modelpath=f'{out}/model.pth', inference_output_dir=f'{out}/infer'))
        for fname, text in (('config_train_ucae.txt', train), ('config_infer_ucae.txt', test)):
            with open(os.path.join(folder, fname), 'w', encoding='utf-8', newline='\n') as f:
                f.write(head + text)
        print(f'python UCAE_main.py --config ../../configs/UCAE/sweep/{tag}/config_train_ucae.txt')


if __name__ == '__main__':
    sys.exit(main())
