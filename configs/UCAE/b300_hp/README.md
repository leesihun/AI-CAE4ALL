# b300_hp: UCAE hyperparameters on Deformed-ABC v2 (B300, both nodes)

Every model trains on `deformed_abc_v2.h5` (43,068 analyses) and is scored on four test sets that no training saw.
Each arm changes one setting of its base. One epoch is one pass over the 43,068 training analyses.

| part | node | jobs | base |
| --- | --- | --- | --- |
| A, stage 1 (encoder + decoder) | A | 23 | recipe of `sweep/s17_best` (latent 128, lr 0.001, bf16 + torch.compile), 512 random nodes per sample, batch 16, **100 epochs** (269k steps) |
| B, stage 2 (processor) | B | 1 + 29 | node B first trains `A/base` itself (same config as on node A); then the processor between its frozen encoder and decoder, each processor with its own method's recipe, batch 1, **10 epochs** (431k steps), bf16 autocast + compiled frozen encoder (2026-12-29 speed-up) |
| C, stage 2 on the best A | A, after A | 3 | B's base recipe of each processor on the A encoder with the lowest geometric mean of its four numbers |

Speed-ups of 2026-12-29 (unmeasured; all arms alike): TF32 products in both stages (`use_tf32`, default on; the
input layers and the decoder output layer stay ~32-bit through a split product), stage 2 in bf16 (`use_amp`) with the
frozen encoder compiled (`use_compile`), fused AdamW / foreach Lion and weight average, and the HI-MGN coarse levels
cached per analysis in `cache/himgn_levels/` (built once, not every sample).

No one-stage arm (encoder and decoder trained together with the processor): the trained encoder would see every
channel token of every node of an analysis, several times a stage-1 step, and make each such job take days longer.

B and C start from the same stage-1 recipe: B's encoder is `A/base`, and C's is the best of A. The nodes share no
storage, so node B trains its own `A/base` (same config and seed; comparing it with node A's `A/base` also shows how
much one recipe varies between two trainings). **Node B is the node that ran `b300_dabc2`**: its data cache is
there; start B only after that round is over. **Node A is the other node** and can start at once.

| node | role | script |
| --- | --- | --- |
| 135 | B (ran `b300_dabc2`) | `run_135.sh` |
| 136 | A | `run_136.sh` |

## Arms

A (stage 1), one change from the base each:

| arm | change | arm | change |
| --- | --- | --- | --- |
| `s1`, `s2` | seed 0 -> 1, 2 | `L8M4`, `L4M8` | encoder/decoder blocks 8/8 -> 8/4, 4/8 |
| `e50`, `e200` | epochs 100 -> 50, 200 | `L12`, `L16` | blocks 8/8 -> 12/12, 16/16 |
| `lr4` | lr 0.001 -> 0.0001 | `h8`, `h32` | head size 16 -> 8, 32 |
| `B1`, `B8`, `B32` | batch 16 -> 1, 8, 32 (same epochs: same data, fewer or more steps) | `ell1`, `ell100` | lambda_ell 10 -> 1, 100 |
| `wd5` | weight decay 0.01 -> 0.05 | `kl10`, `kl4` | KL weight 1e-6 -> 1e-10, 1e-4 |
| `n2k` | nodes per sample 512 -> 2048 (a new random set every sample and epoch) | `c.3`, `c3` | consistency weight 1 -> 0.3, 3 |

B (stage 2), per processor `ab` (ab_upt), `tr` (transolver), `hm` (himgn, always two coarse levels):

| arm | change |
| --- | --- |
| `b4`, `b8` | batch 1 -> 4, 8 analyses per step (same epochs) |
| `lr.5`, `lr2` | lr x 0.5, x 2 (ab 5e-5, tr 1e-3, hm 1e-4 at the base) |
| `e5`, `e20` | epochs 10 -> 5, 20 |
| `w.5`, `w2` | processor width x 0.5, x 2 (ab 192, tr 256, hm 128 at the base) |
| `sl32`, `sl128` | transolver only: slices per head 64 -> 32, 128 |

The schedule keys follow the epochs: warmup 1 epoch; the physical-value loss starts at 10 % of the epochs
(stage 1: epoch 10 of 100; stage 2: epoch 1 of 10). `make_sweep.py` writes every config from `sweep/s17_best/` and
`stage2/`; edit it and run it again rather than editing a config.

## Test sets: one number each

| short | file | analyses | read from |
| --- | --- | --- | --- |
| `dabc` | `deformed_abc_v2_infer.h5` | 4,534 | `dataset/foundation_model/structural/` (data cache) |
| `st` | `static_infer.h5` | 720 | `dataset/foundation_model/structural/inferset/` |
| `hw` | `openhw_v2_infer.h5` | 91 | `.../inferset/` |
| `sh` | `shell_v2_infer.h5` | 488 | `.../inferset/`, on the 42 channels shared with the solid files |

The number: relative L2 error of table A (displacement, stress, strain) in %, decoded and denormalized, mean over
the channels of an analysis, median over the analyses. Stage 1 = reconstruction, stage 2 = prediction of the
loaded state from the unloaded one.

## Before the first start

1. `git pull` on the node. On node B only after `b300_dabc2` has finished (`run.py` refuses while it runs).
2. Data (not in git):

| file | bytes | node A | node B |
| --- | --- | --- | --- |
| `structural/deformed_abc_v2.h5` | 86,506,918,975 | copy | there already |
| `structural/deformed_abc_v2_infer.h5` | 9,043,254,628 | copy | there already |
| `structural/inferset/static_infer.h5` | 1,119,386,998 | copy | copy |
| `structural/inferset/openhw_v2_infer.h5` | 175,546,575 | copy | copy |
| `structural/inferset/shell_v2_infer.h5` | 1,004,937,170 | copy | copy |

3. Disk: node A writes the data cache, about 350 GB under `output/ucae/b300_hp/cache` (make it a link to a larger
   disk first if needed). Node B links that folder to the cache of `b300_dabc2` and writes nothing new.
   When every job of the node is trained and scored, the runner deletes `output/ucae/b300_hp/cache` (node B removes
   only its link; the cache of `b300_dabc2` stays). `--keep-cache` keeps it. A runner started before 12-30 does not
   delete it: `rm -rf output/ucae/b300_hp/cache` by hand after the round.

**Filling the cards (`--mps`, 2026-12-30).** Without NVIDIA MPS the processes on one card take turns, so three small
jobs leave a 288 GB card mostly idle although it shows ~100 % "in use" (measured 12-30: SM occupancy 35 %, tensor
cores 5 %). `bash configs/UCAE/b300_hp/run_136.sh --mps` (same for 135) starts the MPS daemon of this user, proves
that a test process runs through it (or stops with the reason, nothing started), and then the jobs of a card run at
the same time. To switch a running round: `kill_all.sh`, then the run command with `--mps` (trainings resume, at
most ~15 min lost). Raise `--slots` only if the node has CPU cores to spare (each job has 8-12 data workers).
`kill_all.sh` and the end of the queue stop the daemon. A fatal GPU error in one job can end the others on the node;
the runner tries them again. Not tested on a real MPS node yet: the first `--mps --check` is the test.

## Run

```bash
bash configs/UCAE/b300_hp/run_136.sh --check   # node 136 (A): checks only
bash configs/UCAE/b300_hp/run_136.sh           # node 136 (A): checks, then everything in the background
bash configs/UCAE/b300_hp/run_135.sh           # node 135 (B), after b300_dabc2
bash configs/UCAE/b300_hp/kill_all.sh          # either node: ends everything of this round there
python3 configs/UCAE/b300_hp/brief.py          # the block to type back, at any time
python3 configs/UCAE/b300_hp/brief.py --jobs   # every job: state, card, epoch, min/epoch, last error
```

Up to 3 jobs per card on all 8 cards (card 1 is repaired; `BROKEN_GPUS` in `run.py` would leave a card out). A job starts on a card only while that card has
60 GiB free, and at most one starts per card every 3 minutes (`--slots`, `--gate` change this). Node A first builds
the data cache with half the CPU cores (an hour or two), then starts. The same command again is always right:
finished work is skipped, a cut-off training resumes, failed work is tried again. `--stop` starts nothing new,
`kill_all.sh` ends the runner, its jobs and any leftover process of this round (and removes data-cache locks;
the same run script then continues), `--jobs A/base,A/e50` runs a part. Logs:
`output/ucae/b300_hp/_runner/` (`run.log`, `logs/<job>.train.log`, `logs/<job>.score_<set>.log`).

Time: node B's `A/base` comes first (stage 1 on B300 has not been timed yet; about half a day expected), then the
B jobs. Stage 2 ran at about 0.4 s per step alone on a card in `b300_dabc2`, so a B base job (431k steps) takes
about two days alone, `e20` twice that. The first epochs give the real figure (`brief.py --jobs`).

## What to type back

Node 136 (A):

```
UCAE hp A 01-05 10:00 | done 26/26 run 0 F0 | cache done | left ~0h
A: base 1.2 .58 .91 3.1 | s1 1.2 .6 .9 3.0 | ... | n2k 1.1 .55 .88 2.9
C enc L16: ab 2.1 3.0 4.1 9.9 | tr ... | hm ...
```

Node 135 (B):

```
UCAE hp B 01-08 10:00 | done 30/30 run 0 F0 | cache done | left ~0h
A base 1.2 .58 .91 3.1
ab: base 2.1 3.0 4.1 9.9 | b4 ... | ... | scr ...
tr: base ... | ... | sl128 ...
hm: base ... | ... | scr ...
```

Four numbers per arm in the order `dabc st hw sh` (%, two significant digits, `.58` = 0.58). An unfinished arm
shows its state instead: `q` queued, `e3/10` epoch, `s<set>` scoring, `F:T` / `F:S<set>` training / scoring failed,
`-` a set not scored yet. `!n` after an arm name: n training checks failed (loss not finite, hardly fell, jumps,
validation rose after its best epoch); that number needs a look before it is believed.
