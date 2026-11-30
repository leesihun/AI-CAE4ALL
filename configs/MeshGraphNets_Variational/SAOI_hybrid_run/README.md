# SAOI on the r15 base: 1 GPU per half vs 3 GPUs per half

The r15 base (HI-MGN-hybrid, `latent_type hybrid`) trained on the SAOI bottom
and top board halves, in two layouts at once on all 8 cards of B300 node 135.
It replaces the earlier single-layout SAOI_hybrid_run configs and the separate
`SAOI_gpu_compare` directory; both are gone, this is the one SAOI hybrid run.
The base-model SAOI recipe is in `../SAOI_run/`.

| arm | half | `gpu_ids` | layout |
|---|---|---|---|
| `bot_g1` | bot | 0 | 1 card |
| `top_g1` | top | 1 | 1 card |
| `bot_g3` | bot | 2, 3, 4 | DDP, 3 ranks |
| `top_g3` | top | 5, 6, 7 | DDP, 3 ranks |

```bash
mkdir -p output/meshgraphnets-v/saoi_hybrid_run
nohup bash configs/MeshGraphNets_Variational/SAOI_hybrid_run/run_all.sh \
    > output/meshgraphnets-v/saoi_hybrid_run/run.out 2>&1 &

python configs/MeshGraphNets_Variational/SAOI_hybrid_run/brief.py   # any time; the block to type back
```

Each arm is its own chain (train, then inference on the three evaluation sets
on the arm's first card) and never waits for another. Output:

```text
output/meshgraphnets-v/saoi_hybrid_run/
    <arm>.pth  <arm>.log  <arm>.stdout   checkpoint, epoch log, console
    infer/<arm>/<eval set>/              spread_metrics.json, spread_values.npz, histogram PNG
    mscache/                             hierarchy caches (kept; bot arms share one, top arms one)
    run_logs/                            per-stage launcher logs
```

## What is the same, what is not

Every model and schedule key is the r15 base's on SAOI (batch 16, `lr 1e-4`,
1000 epochs, `prior_freeze_epoch 700`, `best_by crps`, seeds, data contract).
The only differences between the 1- and 3-card arms are `gpu_ids` and the paths.
The four configs add `pin_memory False`, a shared `hierarchy_cache_dir` with
`hierarchy_cache_keep True` and `hierarchy_cache_build_workers 48`. None sets
`resume_training` (it is refused for multi-process runs).

**The comparison is not hardware-only.** `batch_size` is per rank, so a 3-card
arm trains at global batch 48 with the learning rate unscaled. At the same 1000
epochs it takes **one third of the optimizer steps** of a 1-card arm, each on
three times the samples. A difference in `crps` / w1 / sd between `_g1` and
`_g3` therefore mixes "more cards" with "fewer, larger steps". Wall time is the
other half of the answer: compare `s/epoch` and train hours in the block. If the
g3 arms come out worse at equal epochs, the fair follow-up is a g3 run at
`batch_size 5` or 6 (global batch ~16) or a rescaled lr, not a longer g1.

**Do not expect 3x.** The MGN-V step is launch-bound, not compute-bound
(an earlier DDP trial on this method already pointed that way), and DDP adds an
all-reduce per step, so a sub-3x speed-up (possibly none) is the likely
outcome; that is what this run measures. All 8 cards are used, so make sure
nothing else is on node 135 (`nvidia-smi`) before starting.

## Trainer changes this run depends on

DDP prior-only tails (`prior_freeze_epoch` with several `gpu_ids`) and the
validation schedule did not work under DDP before this run:

- **Validation deadlock (found by the CPU smoke).** Validation and the periodic
  test run on rank 0 only, but the posterior forward all-gathers `z` for the MMD
  (`mmd_gather_ranks`, default true since 2026-11-18). Rank 1+ never joined the
  collective, so every multi-GPU MMD run hung at its first validation.
  `distributed_training.py::_rank0_only_eval` now switches the gather off for
  those rank-0 calls (MMD is not a reported validation metric).
- **Prior tail under DDP.** `train_prior_epoch` averages the prior's gradients
  over the ranks (the tail steps the bare prior outside the DDP wrapper) and
  `freeze_for_prior_fit` fits the latent standardization on all ranks' shards
  pooled. The DDP loop also honours `val_interval`, `best_by crps`, the
  `<ckpt>.joint` bank, and the `Elapsed: Ns Epoch k` log line `brief.py` reads.
  Launcher preflight (`MGNV-PRIOR-FREEZE-003/004`) still refuses `model_split`
  and `prior_moment_calibration_epochs > 0` with several cards.
- Tests: `tests/test_prior_freeze_ddp.py` (2 gloo ranks).

Not exercised locally: NCCL and batch 16 on 4096/256 per card for SAOI-sized
meshes. If a 3-card arm dies on the first epochs, `brief.py` shows
`F:train.<arm> <first error line>`.

- **`use_checkpointing False` (2026-11-30).** The first 3-card launch died with
  `CheckpointError: Recomputed values ... different metadata` (saved `[128]`,
  recomputed `[19546, 8]`). A `use_compile` fallback fired between a region's
  forward and its backward recompute, so the recompute ran eager and saved
  different tensors. `model/compiled_block.py` now pins each checkpointed
  region's recompute to the paths its forward took. That fix makes
  checkpointing safe to turn back on, but the four train configs still run
  without it (faster). Peak memory at batch 16 without checkpointing has not
  been measured: on OOM, set it back to `True`. The `use_compile: ... OFF`
  line printed before the error in `<arm>.stdout` names the failure that set
  off the fallback.

## Reading the block

`brief.py` prints a legend and a block to type back (numbers x100): per arm the
seconds per epoch (joint phase / prior-only tail), train hours, `b` the epoch of
the checkpoint inference used (the last "Model saved", i.e. the best by CRPS
after the freeze), `c` its validation CRPS, then `m`, `s`, `l` = S26FE-MAIN,
S26FE-SEC, SM-L345U-MAIN as `w1/sd/dmean` of the peak-to-valley spread (targets
0 / 100 / 0). Each evaluation set is one part, so these are pooled spread scores.
