# b300_fit: the first UCAE hyperparameter sweep (B300, both nodes)

Stage 1 (encoder + decoder) and stage 2 (processor between the frozen encoder and decoder), trained on
`deformed_abc_v2.h5` alone (the file with `node_area` / `node_volume`, 63,992 analyses after the merge of
2026-12-30) and scored on the `_infer.h5` of every structural static dataset. One epoch is one pass over the
training analyses. Questions, in this order: is the run-to-run spread small enough to read anything, is the model
undertrained, can larger batches fill the cards without losing accuracy, is the model too small; a few arms of the
earlier round `b300_hp` are kept as references. Every job records its time and GPU memory. This round replaces
`b300_hp` (configs removed; copies in `output/ucae/archive/configs_b300_hp_20261229/` on the local PC).

| node | jobs |
| --- | --- |
| 136 | stage 1: 14 (groups `ep`, `bat`, `size`) |
| 135 | stage 1 `base` (the encoder of stage 2; the nodes share no storage) + 7 references (`ref`), then stage 2: 14 |

## The bases

| | stage 1 `base` | stage 2 ab_upt | stage 2 transolver | stage 2 HI-MGN |
| --- | --- | --- | --- | --- |
| from | `configs/UCAE/structural` (`s17_best` of the local sweep) | the AB-UPT paper (`configs/UCAE/stage2`) | Transolver (`configs/UCAE/stage2`) | the HI-MGN paper (`configs/UCAE/stage2`) |
| model | width 128, blocks 8 + 8, head size 16 | 11 layers, 16,384 anchors, 4,096 supernodes; **width 128 (2 heads) and 256 (4 heads)**, not the paper's 192 | width 256, 8 layers, 8 heads, 64 slices, all nodes | width 128, 4 6 8 6 4 message passes over two coarse levels |
| one step | 16 analyses x 512 random nodes | 1 analysis | 1 analysis | 1 analysis, all nodes |
| optimizer | AdamW, lr 0.001, weight decay 0.01 | Lion, lr 5e-5, weight average 0.9999 | AdamW, lr 0.001 | AdamW, lr 1e-4, weight average 0.99 |
| epochs | 100 | 10 | 10 | 10 |
| optimizer steps | 400k | 640k | 640k | 640k |

Stage 2 freezes the encoder and decoder of node 135's `base`. All runs: bf16 autocast, the frozen encoder compiled.

## Jobs: `b300_hp` and this round side by side

Stage 1 (each arm one change from `base`):

| question | `b300_hp` | `b300_fit` | steps | passes over the data |
| --- | --- | --- | --- | --- |
| base + seed spread | `base`, `s1`, `s2` | the same | 400k | 100 |
| undertrained? | `e50`, `e200` | `e50`, `e200`, `e400` | 200k / 800k / 1.6M | 50 / 200 / 400 |
| larger batch at the steps of base | `B1`, `B8`, `B32` (same epochs) | `b32` (batch 32, 200 epochs, lr 0.0014), `b64` (batch 64, 400 epochs, lr 0.002), `b64lr1` (lr 0.001), `b64lr4` (lr 0.004) | 400k | 200 / 400 |
| model size | `L12`, `L16`, `L8M4`, `L4M8`, `h8`, `h32` | `d64`, `d256` (lr 0.0005), `L4`, `L12` | 400k | 100 |
| references (`ref`, node 135) | `lr4`, `wd5`, `ell1`, `ell100`, `kl10`, `kl4`, `c.3`, `c3`, `n2k` | `ell1`, `ell100` (scale term 10 -> 1, 100), `kl10`, `kl4` (KL 1e-6 -> 1e-10, 1e-4), `c.3`, `c3` (consistency 1 -> 0.3, 3), `n2k` (nodes per sample 512 -> 2048) | 400k | 100 |
| total | 23 | 21 (`base` on both nodes) | | |

Stage 2 (per processor):

| | `b300_hp` | `b300_fit` | steps | passes |
| --- | --- | --- | --- | --- |
| own recipe | `base` (batch 1, 10 epochs) | `b1` (ab_upt: `w128b1`, `w256b1`) | 640k | 10 |
| larger batch at the same steps (lr x sqrt(batch)) | `b4`, `b8` (10 epochs) | `b8` (80 epochs), `b32` (320 epochs); ab_upt at both widths | 640k | 80 / 320 |
| undertrained? | `e5`, `e20` | read from `b8` / `b32` (their 10 kept copies) | | |
| lr, width | `lr.5`, `lr2`, `w.5`, `w2` | ab_upt widths 128 and 256 instead | | |
| transolver slices | `sl32`, `sl128` | `sl32`, `sl128` (batch 1) | 640k | 10 |
| C (on the best stage-1 encoder) | 3 | none (next round, once stage 1 is read) | | |
| total | 29 + 3 | 14 (ab_upt 6, transolver 5, HI-MGN 3) | | |

A batch of several analyses goes through the encoder, the processor and the decoder **together** (one call each;
`methods/UCAE` `model/stage2.StepBatch`): the same loss and gradients as one analysis at a time, more work per GPU
call. HI-MGN recomputes its activations in the backward pass at batch 8 and 32 (all nodes of up to 32 analyses).
Schedules follow the epochs: warm-up and the start of the physical-value loss at 10 % (stage 1: warm-up 1 %), 10
validations in stage 2 and 20 in stage 1, 10 kept model copies (`model_ep<N>.pth`). `make_sweep.py` writes every
config from `configs/UCAE/structural/` and `configs/UCAE/stage2/`; edit it and run it again rather than editing a
config.

**Cost.** `b64*` and `e400` see the data 4 times as often as `base`; stage 2 `b32` 32 times as often as `b1`. How
much of that the larger batches win back is not known before the first epochs: `brief.py --jobs` shows minutes per
epoch then, and a job that is too long can be left out (`--jobs`).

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

Order of the numbers: `dabc st hw own cad thi sh ben`.

| short | file | needed | read |
| --- | --- | --- | --- |
| `dabc` | `deformed_abc_v2_infer.h5` | yes | data cache |
| `st` | `static_infer.h5` | yes | file |
| `hw` | `openhw_v2_infer.h5` | yes | file |
| `own` | `own158_v2_infer.h5` | yes | file |
| `cad` | `cadfs_v2_infer.h5` | yes | file |
| `thi` | `thingi10k_v2_infer.h5` | yes | file |
| `sh` | `shell_v2_infer.h5` | when there | file, on the channels shared with the solid files |
| `ben` | `bendfm_v2_infer.h5` | when there | file |

The number: relative L2 error of table A (displacement, stress, strain) in %, decoded and denormalized, mean over
the channels of an analysis, median over the analyses. Stage 1 = reconstruction, stage 2 = prediction of the loaded
state from the unloaded one. A node without `sh` / `ben` prints `-`; copy the file later and run the same command
again, and every finished job is scored on it.

## Before the first start

1. `bash configs/UCAE/b300_hp/kill_all.sh` on both nodes **before** `git pull` (the pull removes that folder;
   afterwards `bash configs/UCAE/b300_fit/kill_all.sh` ends `b300_hp` leftovers too). Then `git pull`.
2. Data (not in git), all in `dataset/foundation_model/structural/static/` (the layout of `F:\CAE_datasets`), on
   both nodes:

| file | bytes |
| --- | --- |
| `deformed_abc_v2.h5` | set in `run.py` `SIZES` when the data session freezes the file (~138 GB) |
| `deformed_abc_v2_infer.h5` | same (~14 GB) |
| `static_infer.h5` | 1,312,794,925 |
| `openhw_v2_infer.h5` | 204,304,563 |
| `own158_v2_infer.h5` | 3,661,845,443 |
| `cadfs_v2_infer.h5` | 4,741,275,601 |
| `thingi10k_v2_infer.h5` | 2,475,887,999 |
| `shell_v2_infer.h5`, `bendfm_v2_infer.h5` | later, when final |

   The `deformed_abc_v2*.h5` of the earlier rounds (86.5 GB, without `node_area`) are a different file with the same
   name: the size check refuses them.
3. Disk: each node writes its own data cache, compressed, under `output/ucae/b300_fit/cache` (about 40 % of a plain
   cache; up to ~300 GB with room to spare). The caches of the earlier rounds are not used:
   `rm -rf output/ucae/b300_hp/cache output/ucae/b300_dabc2/cache` frees ~350 GB on a node. When every job of the
   node is trained and scored, the runner deletes `b300_fit/cache` (`--keep-cache` keeps it).

## Run

```bash
bash configs/UCAE/b300_fit/run_136.sh --check   # checks only (also tries MPS), nothing started
bash configs/UCAE/b300_fit/run_136.sh           # node 136: checks, data cache, stage 1, in the background
bash configs/UCAE/b300_fit/run_135.sh           # node 135: checks, data cache, base + ref, then stage 2
bash configs/UCAE/b300_fit/kill_all.sh          # either node: ends everything of this round (and of b300_hp) there
python3 configs/UCAE/b300_fit/brief.py          # the block to type back, at any time
python3 configs/UCAE/b300_fit/brief.py --jobs   # on the screen: state, card, epoch, min/epoch, hours, GiB, errors
```

**MPS.** Without NVIDIA MPS the processes on one card take turns, so several small jobs leave a 288 GB card mostly
idle although it shows ~100 % "in use" (measured 12-30 in `b300_hp`: SM occupancy 35 %, tensor cores 5 %). The run
command starts the MPS daemon of this user and proves that a test process runs through it; then the jobs of a card
run at the same time. No computed value changes. When MPS cannot be started the command says `MPS OFF: <reason>` and
the round runs without it (`--no-mps` skips the attempt). The head line of the block says `mps on` or `mps off`.
A fatal GPU error in one job can end the other jobs of the node under MPS; the runner starts the daemon again and
tries the jobs again (they resume). Not tested on a real MPS node before this round: the first `--check` is the test.

Up to 3 jobs per card on all 8 cards. The jobs start longest first. A job starts on a card only while it has 60 GiB
free, at most one per card every 3 minutes (`--slots`, `--gate`). The same command again is always right: finished
work is skipped, a cut-off training resumes (at most ~15 min lost), failed work is tried again. `--stop` starts
nothing new; `--jobs base,e400` runs a part. Logs: `output/ucae/b300_fit/_runner/` (`run.log`,
`logs/<job>.train.log`, `logs/<job>.score_<set>.log`).

## What to type back

```
UCAE fit 136 01-02 10:00 | done 14/14 run 0 F0 | mps on | left ~0h | g dabc st hw own cad thi sh ben
ep: base g1.1 1.2 .58 .91 1.4 1.3 1.6 - - 9.1h 41G | s1 ... | s2 ... | e50 ... | e200 ... | e400 ...
bat: b32 ... | b64 ... | b64lr1 ... | b64lr4 ...
size: d64 ... | d256 ... | L4 ... | L12 ...
```

```
UCAE fit 135 01-08 10:00 | done 22/22 run 0 F0 | mps on | left ~0h | g dabc st hw own cad thi sh ben
base: base g1.1 ...
ref: ell1 ... | ell100 ... | kl10 ... | kl4 ... | c.3 ... | c3 ... | n2k ...
ab: w128b1 ... | w128b8 ... | w128b32 ... | w256b1 ... | w256b8 ... | w256b32 ...
tr: b1 ... | b8 ... | b32 ... | sl32 ... | sl128 ...
hm: b1 ... | b8 ... | b32 ...
```

Per job: `g`, one number per test set in the order of the head line (%, two significant digits, `.58` = 0.58), then
training hours and peak GPU memory. An unfinished job shows its state instead: `q` queued, `e30/100 4m 41G` epoch,
minutes per epoch and peak memory so far, `s<set>` scoring, `F:T` / `F:S<set>` training / scoring failed, `F:W` a
job whose encoder failed, `-` a set not scored. `!n` after a name: n training checks failed (loss not finite, hardly
fell, jumps, validation rose after its best epoch); that number needs a look before it is believed.
