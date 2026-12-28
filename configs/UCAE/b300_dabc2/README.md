# b300_dabc2: the whole UCAE pipeline on Deformed-ABC v2 (B300, 7 of its 8 cards)

Stage 1 (encoder + decoder) at token size `latent_dim` 64 and 128, then stage 2 (processor between the
frozen encoder and decoder) with each of the three processors on each stage-1 model, so stage 2 is
3 x 2 = 6 jobs. Card 1 is faulty and is left out: the round runs on the other 7 cards. Every model is
scored on the inference set `deformed_abc_v2_infer.h5` (4,534 analyses that no training saw).

| job | what | card time |
| --- | --- | --- |
| `s1_d128`, `s1_d64` | stage 1, recipe of `sweep/s16_best` (200 epochs x 1000 steps x 16 samples, lr 0.001, bf16 + torch.compile), then `mode inference` | not measured on B300 yet |
| `s2_d<d>_ab_upt`, `_transolver`, `_himgn` | stage 2 on the frozen `s1_d<d>` (100 epochs x 2,000 steps x 1 analysis, 32-bit, each processor with the optimizer recipe of its own paper), then `mode predict` | not measured on B300 yet |

One job per card: `s1_d128` and `s1_d64` start at once; each stage-2 job starts on a free card as soon as
its stage-1 checkpoint is final, so five cards wait during stage 1 and six work during stage 2.

Cards: `run.py` uses every card but `BROKEN_GPUS` (card 1, faulty since 2026-12-28; the numbers are the
node's own, PCI bus order). If the node lists fewer than 8 cards the numbers may have moved, so it then
uses every listed card and says so. `--gpus 0,2,3` picks cards by hand.

## Before the first start

1. `git pull` on the node (this folder and `methods/UCAE` with stage 2).
2. Copy both data files into `dataset/foundation_model/structural/`. They are not in git.

| file | bytes | analyses |
| --- | --- | --- |
| `deformed_abc_v2.h5` | 86,506,918,975 | 43,068 (training) |
| `deformed_abc_v2_infer.h5` | 9,043,254,628 | 4,534 (inference set) |

3. Free disk: about 500 GB under `output/ucae/b300_dabc2/` for the data cache (an uncompressed copy, read
   by all eight jobs). If that disk is small, make `output/ucae/b300_dabc2/cache` a link to a larger one
   first.

## Run

```bash
bash configs/UCAE/b300_dabc2/run.sh --check   # checks only
bash configs/UCAE/b300_dabc2/run.sh           # checks, then everything in the background (you can log out)
python configs/UCAE/b300_dabc2/brief.py       # the block to type back, at any time
python configs/UCAE/b300_dabc2/brief.py --jobs   # every job: state, card, epoch, min/epoch, last error
```

The run command first builds the data cache (both splits at once; one to three hours the first time,
seconds afterwards), then the jobs. The same command again is always right: finished jobs are skipped, a
cut-off training continues from its resume state, failed jobs are tried again. `--stop` starts nothing
new, `--kill` ends everything this runner started, `--jobs s1_d64,s2_d64_himgn` runs a part, `--gpus`
picks cards. Logs: `output/ucae/b300_dabc2/_runner/` (`run.log`, `logs/<job>.<train|score>.log`).

## What to type back

```
UCAE dabc2 01-02 10:00 | done 8/8 run 0 F0 | cache done | left ~0h
S1 A|B: d64 1.23/3.45|2.10/5.00 d128 0.80/1.70|1.00/3.00
S2 A: d64 ab 2.10/5.00 tr 2.50/6.10 hm 1.90/4.40 fl 1.20 | d128 ab ... fl 0.80
fit: d64 s1 0.48>2.9e-05 g1.3 ab 0.88>0.02 g1.4 tr 0.9>0.03 g1.2 hm 0.9>0.02 g1.5!1 | d128 s1 ...
```

Relative L2 in %, decoded mean and scale, median/P95 over the 4,534 analyses (an analysis's value = mean
over the channels of the table). S1: table A (physics field) | table B (coordinates + conditions). S2:
table A at the loaded time predicted from the unloaded one; `fl` = the same table only encoded and decoded
by the frozen stage-1 model, the floor no processor can go below. Unfinished cells show their state
(`e37/200` epoch, `w` waits for stage 1, `s` scoring, `F:T` / `F:S` failed training / scoring); the
docstring of `brief.py` lists them all.

## Settings that differ from the base configs

`make_sweep.py` writes every config here from `configs/UCAE/sweep/s16_best/` (stage 1) and
`configs/UCAE/stage2/` (stage 2); edit it and run it again rather than editing a config. Besides the data
and output paths (`datasets deformed_abc_v2`, `cache_dir ../../output/ucae/b300_dabc2/cache`):

| setting | base | here | why |
| --- | --- | --- | --- |
| stage 1 `batch_size` x `grad_accum_steps` | 8 x 2 | 16 x 1 | same 16 samples per step, one pass (memory is no limit) |
| stage 1 `latent_dim` | 128 | 64, 128 | the comparison asked for |
| transolver `max_nodes` | 6,144 | 0 (all nodes) | no slice mismatch between training and inference |
| ab_upt | reference AB-UPT layout | the same | 192 wide, 3 heads, geometry block + 11 blocks; 16,384 anchors per sample (training on anchors only, the same number at inference), 4,096 supernodes; about 6.0M weights |
| himgn `processor_checkpointing` | True | False | faster; memory is no limit |
| `infer_chunk_size` | 16,384 | 131,072 | one encoder call per table (largest analysis 86,333 nodes) |
| `num_workers` | 4 | 8 (stage 1), 12 (stage 2) | himgn builds its coarse levels on the CPU |

The stage-2 budget is the untuned first choice of `configs/UCAE/stage2/` (about five passes over the
training analyses), the same 200,000 analyses for all three processors. The optimizer recipe is each
paper's (sources in `methods/UCAE/README.md`): `ab_upt` Lion 5e-5, weight decay 0.05, clipping at 1, EMA
0.9999, batch 1 (AB-UPT); `transolver` AdamW 1e-3, weight decay 0.05, clipping at 1, batch 1
(Transolver-3); `himgn` AdamW 1e-4, clipping at 3, EMA 0.99, 3 warmup epochs, batch 1 (HI-MGN).

Did a training go well? The type-back block ends with a `fit:` line (per job: first > last value of the
training loss term `v`, `g` = validation / fixed training analyses at the end, `!n` = n failed checks).
Each job folder also gets `loss_curve.png` and `training_check.txt`; `python -m
general_modules.training_check <job folder>` in `methods/UCAE` prints the full report at any time.
