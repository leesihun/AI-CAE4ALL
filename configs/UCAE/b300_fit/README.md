# b300_fit: the first UCAE hyperparameter sweep (B300, nodes 135, 136, 137)

Stage 1 (encoder + decoder) and stage 2 (processor between the frozen encoder and decoder), trained on
`deformed_abc_v2.h5` alone (the file with `node_area` / `node_volume`, 63,992 analyses after the merge of
2026-12-30) and scored on the `_infer.h5` of every structural static dataset. One epoch is one pass over the
training analyses. Questions, in this order: is the run-to-run spread small enough to read anything, is the model
undertrained, can larger batches fill the cards without losing accuracy, is the model too small; a few arms of the
earlier round `b300_hp` are kept as references. Every job records its time and GPU memory. This round replaces
`b300_hp` (configs removed; copies in `output/ucae/archive/configs_b300_hp_20261229/` on the local PC).

Beside it, group `all`: the stage-1 `base` recipe trained on **seven finished training files**
(`deformed_abc_v2`, `static`, `openhw_v2`, `own158_v2`, `cadfs_v2`, `thingi10k_v2`, `deepjeb_3d`), also at width
256 (`all_d256`), then four stage-2 runs on the encoder of `all` (`all_ab_w128b1`, `all_ab_w256b1`, `all_tr_b1`,
`all_hm_b1`: each processor's own recipe, batch 1, 10 epochs, same files; HI-MGN recomputes its activations,
DeepJEB 3D analyses have 240k-980k nodes). Same test sets, so `all` against `base` says what the other files add,
`all_d256` against `all` whether more data wants a larger model. `bendfm_v2.h5` is left out (user 12-31; its `_infer.h5`
is still a test set), `shell_v2` too (not final on 2026-12-31). And the same four stage-2 runs on the encoder of `d256` (`d256_*`, Deformed-ABC v2): does a better
encoder give a better processor?

The goal is every job trained to its end; nothing is cut for time. 16 cards (135: all 8; 136 and 137: cards 0-3 only, user 12-31; `NODE_GPUS` in
`run.py`), **two jobs per card, shortest job
first** (the encoder of a node's stage-2 jobs before everything else). The nodes share no storage.

| node | jobs | training files |
| --- | --- | --- |
| 135 | 22: stage 1 `base` (the encoder of its stage 2) + 7 references (`ref`), then stage 2 on `base`: 14 | Deformed-ABC v2 |
| 136 | 14: stage 1 groups `ep` (6) and `size` (4), then stage 2 on `d256`: 4 | Deformed-ABC v2 |
| 137 | 10: stage 1 groups `all` (`all`, `all_d256`) and `bat` (4), then stage 2 on `all`: 4 | seven |

At most 2 jobs per card = 16 at the same time on 135, 8 on 136 and 137. Everything of `all` is on 137 (user 12-31), so only 137
needs every training file; `bat` went with it so that 136 and 137 have about the same work.

Node 135 has more jobs than its 16 slots, but its stage-2 jobs wait for `base` while `base` and `ref` train (8 jobs);
after that 14-15 run at once. Node 136 (8 slots): `d256` first, then its 9 other stage-1 jobs shortest first (7 at once, the
rest as slots free), the 4 `d256_*` jobs when `d256` is trained and a slot is free. Node 137 (8 slots): its 6 stage-1
jobs at once, then the 4 `all_*` jobs when `all` is trained and slots are free (two of them wait for a stage-1 job
of `bat` or `all_d256` to end).

## The bases

| | stage 1 `base` | stage 2 ab_upt | stage 2 transolver | stage 2 HI-MGN |
| --- | --- | --- | --- | --- |
| from | `configs/UCAE/structural` (`s17_best` of the local sweep) | the AB-UPT paper (`configs/UCAE/stage2`) | Transolver (`configs/UCAE/stage2`) | the HI-MGN paper (`configs/UCAE/stage2`) |
| model | width 128, blocks 8 + 8, head size 16 | 11 layers, 16,384 anchors, 4,096 supernodes; **width 128 (2 heads) and 256 (4 heads)**, not the paper's 192 | width 256, 8 layers, 8 heads, 64 slices, all nodes | width 128, 4 6 8 6 4 message passes over two coarse levels |
| one step | 16 analyses x 512 random nodes | 1 analysis | 1 analysis | 1 analysis, all nodes |
| optimizer | AdamW, lr 0.001, weight decay 0.01 | Lion, lr 5e-5, weight average 0.9999 | AdamW, lr 0.001 | AdamW, lr 1e-4, weight average 0.99 |
| epochs | 100 | 10 | 10 | 10 |
| optimizer steps | 400k | 640k | 640k | 640k |

Stage 2 freezes the encoder and decoder of node 135's `base` (`d256_*` on node 136: of `d256`; `all_*` on 137: of `all`). All runs: bf16 autocast, the frozen encoder compiled.

## Jobs: `b300_hp` and this round side by side

Stage 1 (each arm one change from `base`):

| question | `b300_hp` | `b300_fit` | steps | passes over the data |
| --- | --- | --- | --- | --- |
| base + seed spread | `base`, `s1`, `s2` | the same | 400k | 100 |
| undertrained? | `e50`, `e200` | `e50`, `e200`, `e400` | 200k / 800k / 1.6M | 50 / 200 / 400 |
| larger batch at the steps of base | `B1`, `B8`, `B32` (same epochs) | `b32` (batch 32, 200 epochs, lr 0.0014), `b64` (batch 64, 400 epochs, lr 0.002), `b64lr1` (lr 0.001), `b64lr4` (lr 0.004) | 400k | 200 / 400 |
| model size | `L12`, `L16`, `L8M4`, `L4M8`, `h8`, `h32` | `d64`, `d256` (lr 0.0005), `L4`, `L12` | 400k | 100 |
| seven training files | - | `all`, `all_d256` (width 256, lr 0.0005) | ~920k | 100 |
| references (`ref`, node 135) | `lr4`, `wd5`, `ell1`, `ell100`, `kl10`, `kl4`, `c.3`, `c3`, `n2k` | `ell1`, `ell100` (scale term 10 -> 1, 100), `kl10`, `kl4` (KL 1e-6 -> 1e-10, 1e-4), `c.3`, `c3` (consistency 1 -> 0.3, 3), `n2k` (nodes per sample 512 -> 2048) | 400k | 100 |
| total | 23 | 24 (`base` on 135 and 136) | | |

Stage 2 (per processor):

| | `b300_hp` | `b300_fit` | steps | passes |
| --- | --- | --- | --- | --- |
| own recipe | `base` (batch 1, 10 epochs) | `b1` (ab_upt: `w128b1`, `w256b1`) | 640k | 10 |
| larger batch at the same steps (lr x sqrt(batch)) | `b4`, `b8` (10 epochs) | `b8` (80 epochs), `b32` (320 epochs); ab_upt at both widths | 640k | 80 / 320 |
| undertrained? | `e5`, `e20` | read from `b8` / `b32` (their 10 kept copies) | | |
| lr, width | `lr.5`, `lr2`, `w.5`, `w2` | ab_upt widths 128 and 256 instead | | |
| transolver slices | `sl32`, `sl128` | `sl32`, `sl128` (batch 1) | 640k | 10 |
| C (on another stage-1 encoder) | 3 (on the best) | `b1` of each processor on `all` and on `d256` (`all_*`, `d256_*`) | 640k / ~1.5M on `all` | 10 |
| total | 29 + 3 | 14 + 4 + 4 |

A batch of several analyses goes through the encoder, the processor and the decoder **together** (one call each;
`methods/UCAE` `model/stage2.StepBatch`): the same loss and gradients as one analysis at a time, more work per GPU
call. HI-MGN recomputes its activations in the backward pass at batch 8 and 32 (all nodes of up to 32 analyses).
Schedules follow the epochs: warm-up and the start of the physical-value loss at 10 % (stage 1: warm-up 1 %), 10
validations in stage 2 and 20 in stage 1, 10 kept model copies (`model_ep<N>.pth`). `make_sweep.py` writes every
config from `configs/UCAE/structural/` and `configs/UCAE/stage2/`; edit it and run it again rather than editing a
config.

**Cost.** `b64*` and `e400` see the data 4 times as often as `base`; stage 2 `b32` 32 times as often as `b1`;
`all` and its stage 2 read ~2.3 times the data of `base` (by file size). How much of that the larger batches win
back is seen after the first epochs (`brief.py --jobs`: minutes per epoch). Every job runs to its end.

## How the result is read

| what is seen | meaning | next step |
| --- | --- | --- |
| two `base`, `s1`, `s2` differ by x | differences below x mean nothing | |
| `e200`, `e400` better than `base` by more than x | undertrained | more epochs |
| `b64` as good as `base` (equal steps, 4x passes) | large batches cost nothing per step | fill the cards with large batches |
| `b64` better than `e400`? | the steps matter more than the passes, or the other way | |
| `d256` / `L12` better than `base`, `g` near 1 | model too small | larger model |
| stage 2: `b8`, `b32` as good as `b1` | stage 2 can run with large batches | next round with them |
| stage 2: the kept copies still improving at the end | the processors are undertrained | more stage-2 steps |

`g` = error on new analyses / error on training analyses of Deformed-ABC at the last validation (fixed analyses of
each file, relative L2 of table A). A flat end of a loss curve says nothing: the learning rate goes to zero at the
end of every training, so the epoch arms decide.

## Time and GPU memory

Every training writes `cost.log` beside its `train.log`: the setup time (model, data, caches up to the first step),
then per epoch the training time, the validation time and the peak GPU memory (`peak_alloc` held by tensors,
`peak_reserved` held by PyTorch: what the card must have free for it; per process, so right under MPS). Scoring
writes its time and peak memory into `results.json` (`cost`). The typed block shows per job `<h>h <G>G` (training
hours, peak memory), a running job `e<k>/<E> <m>m <G>G` (minutes per epoch, peak so far); `brief.py --jobs` also
shows scoring time and memory.

## Test sets: one number each

Order of the numbers: `dabc st hw own cad thi djb sh ben`.

| short | file | needed | read |
| --- | --- | --- | --- |
| `dabc` | `deformed_abc_v2_infer.h5` | yes | data cache |
| `st` | `static_infer.h5` | yes | file |
| `hw` | `openhw_v2_infer.h5` | yes | file |
| `own` | `own158_v2_infer.h5` | yes | file |
| `cad` | `cadfs_v2_infer.h5` | yes | file |
| `thi` | `thingi10k_v2_infer.h5` | yes | file |
| `djb` | `deepjeb_3d_infer.h5` | yes | file (tet4 volume, 240k-980k nodes per analysis) |
| `sh` | `shell_v2_infer.h5` | when there | file, on the channels shared with the solid files |
| `ben` | `bendfm_v2_infer.h5` | yes | file |

The number: relative L2 error of table A (displacement, stress, strain) in %, decoded and denormalized, mean over
the channels of an analysis, median over the analyses. Stage 1 = reconstruction, stage 2 = prediction of the loaded
state from the unloaded one. A node without `sh` prints `-`; copy the file later and run the same command
again, and every finished job is scored on it.

## Before the first start

1. `bash configs/UCAE/b300_hp/kill_all.sh` on 135 and 136 **before** `git pull` (the pull removes that folder;
   afterwards `bash configs/UCAE/b300_fit/kill_all.sh` ends `b300_hp` leftovers too). Then `git pull`.
2. Data (not in git), all in `dataset/foundation_model/structural/static/` (the layout of `F:\CAE_datasets`). Every
   node needs `deformed_abc_v2.h5`; node 137 also six other training files (group `all`). Only `deformed_abc_v2.h5`
   is needed to start (user 12-31), on every node. On node 137 the six other training files may come later: until
   one is there (whole, size as below), the jobs that train on it (`all`, `all_d256` and the `all_*` stage-2 jobs)
   wait and the batch jobs (`bat`, Deformed-ABC only) run; when the files arrive the runner builds their data cache
   and starts those jobs by itself. The `_infer.h5` files can come later too. Until a validation file
   (`<training file>_infer.h5`) is there, a training started without it skips validation on that dataset (it keeps
   the latest checkpoint, as at `train_ratio 1.0`); a job trained before a test file is there waits (`w` in
   brief.py) and is scored once it is copied, without a restart. When a validation file arrives, the runner checks
   the data cache again before the next start (the kept-analyses lists; the training cache stays). Copy with
   `rsync` (it writes to a hidden name and renames at the end): a file copied in place under its own name could be
   opened half-written. `run.py` checks each size (`SIZES`):

| file | bytes | node |
| --- | --- | --- |
| `deformed_abc_v2.h5` | 148,656,633,311 | all |
| `deformed_abc_v2_infer.h5` | 15,630,777,153 | all |
| `static.h5` | 10,723,032,964 | 137 |
| `openhw_v2.h5` | 2,801,015,091 | 137 |
| `own158_v2.h5` | 33,619,871,996 | 137 |
| `cadfs_v2.h5` | 42,129,299,664 | 137 |
| `thingi10k_v2.h5` | 22,308,739,148 | 137 |
| `deepjeb_3d.h5` | 86,117,537,486 | 137 |
| `static_infer.h5` | 1,312,794,925 | all |
| `openhw_v2_infer.h5` | 204,304,563 | all |
| `own158_v2_infer.h5` | 3,661,845,443 | all |
| `cadfs_v2_infer.h5` | 4,741,275,601 | all |
| `thingi10k_v2_infer.h5` | 2,475,887,999 | all |
| `deepjeb_3d_infer.h5` | 22,229,730,758 | all |
| `bendfm_v2_infer.h5` | 12,469,328,703 | all |
| `shell_v2_infer.h5` | later, when final (~01-01) | all |

   The `deformed_abc_v2*.h5` of the earlier rounds (86.5 GB, without `node_area`) are a different file with the same
   name: the size check refuses them.
3. Disk: each node writes its own data cache, compressed, under `output/ucae/b300_fit/cache` (about 40 % of a plain
   cache; up to ~300 GB with room to spare on nodes 135 and 136, ~700 GB on node 137, which caches seven files). The caches of the earlier rounds are not used:
   `rm -rf output/ucae/b300_hp/cache output/ucae/b300_dabc2/cache` frees ~350 GB on a node. When every job of the
   node is trained and scored, the runner deletes `b300_fit/cache` (`--keep-cache` keeps it).

## Run

```bash
bash configs/UCAE/b300_fit/run_136.sh --check   # checks only, nothing started
bash configs/UCAE/b300_fit/run_135.sh           # node 135: checks, data cache, base + ref, then stage 2 on base
bash configs/UCAE/b300_fit/run_136.sh           # node 136: checks, data cache, ep + size, then d256_* stage 2
bash configs/UCAE/b300_fit/run_137.sh           # node 137: checks, data cache, all + all_d256 + bat, then all_* stage 2
bash configs/UCAE/b300_fit/kill_all.sh          # any node: ends everything of this round (and of b300_hp) there
python3 configs/UCAE/b300_fit/brief.py          # first a report for people (progress, what needs a look,
                                                # each training's epoch, loss and error trend, results with titles), then the numbers-only block to type back
python3 configs/UCAE/b300_fit/brief.py --jobs   # on the screen: state, card, epoch, min/epoch, hours, GiB, errors
```

**MPS: off by default** (user 12-31: under MPS a job hung for an hour at its first CUDA call, the MPS server at
70 MiB; `--mps` turns it on). What follows describes `--mps`. Without NVIDIA MPS the processes on one card take turns, so several small jobs leave a 288 GB card mostly
idle although it shows ~100 % "in use" (measured 12-30 in `b300_hp`: SM occupancy 35 %, tensor cores 5 %). The run
command starts the MPS daemon of this user and proves that a test process runs through it; then the jobs of a card
run at the same time. No computed value changes. When MPS cannot be started the command says `MPS OFF: <reason>` and
the round runs without it (`--no-mps` skips the attempt). The head line of the block says `mps on` or `mps off`.
A fatal GPU error in one job can end the other jobs of the node under MPS; the runner starts the daemon again and
tries the jobs again (they resume). Not tested on a real MPS node before this round: the first `--check` is the test.

Up to 2 jobs per card on the node's cards (135: 0-7; 136, 137: 0-3; the MPS daemon sees only those). The jobs start shortest first (the encoder of the node's stage-2 jobs before
everything else; a stage-2 job when its encoder is trained). A job starts on a card only while it has 60 GiB
free, at most one per card every 3 minutes (`--slots`, `--gate`). The same command again is always right: finished
work is skipped, a cut-off training resumes (at most ~15 min lost), failed work is tried again. `--stop` starts
nothing new; `--jobs base,e400` runs a part. Logs: `output/ucae/b300_fit/_runner/` (`run.log`,
`logs/<job>.train.log`, `logs/<job>.score_<set>.log`).

## What to type back

`brief.py` prints a report for people first (progress, what needs a look, each training's epoch, loss and error
trend, the result tables with titles), then the block to type back: numbers only, one line per job in start order.

```
==== TYPE THIS BACK ====
fit 136 01-03 10:00 d14/14 r0 f0 left0h mps off cache done
cols: job gap dabc st hw own cad thi djb sh ben floor h G
d256 1.1 .41 .45 .5 .9 1.1 .8 1.9 - 2.8 - 31.2 61
e50 1.2 .62 .6 .7 1.1 1.3 1.0 2.3 - 3.4 - 9.1 41
...
d256_tr_b1 1.0 40 41 44 50 52 47 60 - 70 .5 70.1 90
========================
```

Per job, in the `cols` order: `gap` (error on new / on training analyses at the last validation), one number per
test set (%, two significant digits, `.58` = 0.58), `floor` (stage 2: the encoder-decoder alone on Deformed-ABC),
training hours and peak GPU GiB. A job not trained yet shows its state instead: `q` queued, `e30/100 4m 41G` epoch,
minutes per epoch and peak memory so far, `F:T` training failed. In a set column: `s<set>` scoring, `F:S<set>`
scoring failed, `w` its test file is not copied yet, `-` not scored. A `nofile` line lists missing test files. `!n`
after a name: n training checks failed (loss not finite, hardly fell, jumps, validation rose after its best epoch);
that number needs a look before it is believed.
