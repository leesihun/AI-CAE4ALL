# CLAUDE.md — MLP Surrogate

Guidance for Claude Code when working inside the `methods/MLP/` method repo. This file is
**authoritative** for the MLP method's data contract and architecture; the
root [CLAUDE.md](../../CLAUDE.md) covers the launcher and cross-cutting conventions.

## What this repo is

A deliberately simple **parametric surrogate**: a fully-connected MLP that maps a
vector of **N scalar design/simulation parameters → M scalar quantities of
interest** (e.g. `[E, thickness, load] → [max_stress, max_disp]`). It is the
tabular regression method in the suite — it has **no meshes, edges, or
timesteps**, so it does *not* use the mesh HDF5 contract the other methods share.

Registered as launcher model `mlp` (repository `methods/MLP`, entrypoint
`MLP_main.py`). Runs through the suite launcher (from the `AI-CAE4ALL` root) or
standalone (from `methods/MLP/`):

```bash
python AI_CAE4ALL_main.py --config <your-mlp-config>.txt --check
python AI_CAE4ALL_main.py --config <your-mlp-config>.txt
cd methods/MLP && python MLP_main.py --config <abs or cwd-relative config>   # standalone
```

No MLP config is checked in (`configs/MLP/deterministic/` is empty), so write
your own. `mode` lives inside the config: **`train`** or **`inference`**.
Relative paths in a config resolve from the working directory, which the
launcher sets to `methods/MLP/`; artifact paths therefore read
`../../output/...` (the default `inference_output_dir` is
`../../output/mlp/predictions`) and dataset paths `../../dataset/...`.

## Dataset contract (tabular X/Y HDF5)

The **only** dataset format. A single HDF5 file per split:

| Object | Shape | Meaning |
| --- | --- | --- |
| `X` | `[num_samples, N]` float | input parameters (must equal `input_var`) |
| `Y` | `[num_samples, M]` float | output quantities (must equal `output_var`) |
| `input_names` | `[N]` str | optional column labels |
| `output_names` | `[M]` str | optional column labels |

`Y` is optional for inference (present → per-output MAE/RMSE are reported). The
launcher preflight (`dataset_kind="table_hdf5"`) cross-checks `X`/`Y` widths
against `input_var`/`output_var` before launch. See
[docs/reference/DATASET_FORMAT.md](../../docs/reference/DATASET_FORMAT.md).

## Architecture facts

- `mlp/model.py` — `Linear → [Norm] → Activation → [Dropout]` blocks from
  `hidden_layers`, then a linear head + optional `output_activation`.
- `mlp/data.py` — `load_xy` (HDF5 → float32) and `Normalizer`
  (`standard|minmax|none`, fit on the **train split only**, guards constant columns).
- `mlp/train.py` — AdamW + linear-warmup→cosine LR, `mse|mae|huber` loss,
  deterministic `(train_ratio, (1-train_ratio)/2, (1-train_ratio)/2)` split by
  `split_seed` (`mlp/data.py::split_indices`), optional bf16 AMP and EMA.
  `train_ratio` defaults to **1.0**: every sample trains, val/test are empty,
  validation is skipped, and the checkpoint is saved every `val_interval` epochs
  and at the end (the latest model is kept; one printed line says so). Below 1.0
  val and test get `round((1-r)/2 * S)` rows each (at least one), the best-val
  checkpoint is kept as before, and fewer than 10 rows still fall back to
  all-train. `train_ratio 0.8` reproduces the former hard-coded 80/10/10 split
  row for row (`tests/test_train_ratio.py`).
- `mlp/infer.py` — loads the checkpoint (prefers EMA weights), inverse-normalizes,
  writes `predictions.h5` (`X`, `Y_pred`, and `Y_true` if provided).

**Normalization lives in the checkpoint, not the dataset** — source HDF5 stays
read-only. The checkpoint dict carries `model_state`, `selected_model="mlp"`,
`config` (architecture), `normalization` (input/output stats as plain lists so
the launcher's `checkpoint_probe` can read it with `weights_only=True`), and
`ema_state` when EMA is on.

## Config keys

Routing/optimizer/runtime keys are shared with the suite (`input_var`=N,
`output_var`=M, `training_epochs`, `batch_size`, `learningr`, …). MLP-specific:
`hidden_layers`, `activation`, `dropout`, `norm`, `input_normalization`,
`output_normalization`, `output_activation`, `loss`. The full catalog is the
launcher spec `ai_cae4all/specs/mlp.py` (the validation source of truth); the
grammar is in [docs/CONFIGURATION.md](../../docs/CONFIGURATION.md).

## Periodic visualization

`display_testset` (default True) writes a **parity plot of the held-out split**
every `test_interval` epochs, next to the log file
(`<log_file_dir dir>/parity_val_epoch#####.png`); with no val split
(`train_ratio 1.0`) it plots the training rows instead (`parity_train_epoch#####.png`). One panel per output column,
predicted against true in physical units, with R2 and RMSE and a shared span on
both axes; column labels come from the dataset's optional `output_names`.

This is the tabular analogue of the mesh methods' field render, and it is here
for one failure in particular: a surrogate that has learned the *output mean*
still posts a plausible val loss on a small table, and shows up immediately as a
horizontal band instead of a diagonal. `mlp/viz.py` imports matplotlib lazily,
so a missing install prints a note and training continues.

## Tests

```bash
cd methods/MLP && python -m pytest -q tests/
```

`tests/test_mlp_pipeline.py` builds a tiny synthetic X/Y HDF5, trains a few CPU
epochs, and asserts a checkpoint is written and inference produces a `[S, M]`
prediction array. `tests/test_config_validation.py` checks that the native
`mlp/config.py::validate` rejects unknown closed-choice values and accepts every
published default. `tests/test_train_ratio.py` checks the split (0.8 = legacy
rows, 1.0 = all train) and trains a few epochs at `train_ratio` 1.0 and 0.8.

## When you change something

- **New/renamed config key** → update `mlp/config.py` **and** the launcher spec
  `known_keys` in `ai_cae4all/specs/mlp.py`, or the launcher will reject a valid
  config or accept an invalid one.
- **New architecture option** → thread it through `mlp/config.py` (`Params` +
  `params_from_config`), `mlp/model.py`, and the checkpoint `config` block so
  inference can rebuild the model.
