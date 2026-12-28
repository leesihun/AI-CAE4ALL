# AB-UPT (route `ab_upt`)

AB-UPT (Anchored-Branched Universal Physics Transformer; Alkin et al. 2025,
[arXiv:2502.09692](https://arxiv.org/abs/2502.09692)) as a surrogate on the suite's mesh HDF5 contract. It does
the same job as `methods/Transolver`: it predicts the same targets (static fields, or next-step deltas rolled out
autoregressively) from the same files and configs, with a different model.

**This is an independent implementation written from the paper. No upstream code is in it.** The official code
(Emmi AI) is under a non-production licence. It was read and run only to verify this implementation, outside the
repo, with the released DrivAerML checkpoint loaded into this model (see [Verification](#verification-against-the-official-implementation)).
No code was copied from it. This implementation is not affiliated with or endorsed by Emmi AI or the paper's
authors. Where the paper leaves a detail open, the choice made here is listed under
[Deviations](#deviations-from-the-paper).

## Run

Through the launcher, from the repo root:

```bash
python AI_CAE4ALL_main.py --config configs/AB_UPT/smoke/config_train_ab_upt.txt --check
python AI_CAE4ALL_main.py --config configs/AB_UPT/smoke/config_train_ab_upt.txt
python AI_CAE4ALL_main.py --config configs/AB_UPT/smoke/config_infer_ab_upt.txt
```

Directly, from `methods/AB_UPT` (this is what the launcher runs):

```bash
python AB_UPT_main.py --config ../../configs/AB_UPT/deterministic/ex1/baseline/config_train_ab_upt.txt
```

Tests (synthetic data, CPU, about a minute):

```bash
cd methods/AB_UPT && python -m pytest -q tests/
```

## Configs

`configs/AB_UPT/` mirrors `configs/Transolver/`. There is one `baseline/` pair per case: `deterministic/{ex1, ex2,
ex3_full, ex3_mid, ex4 … ex10}/baseline/config_{train,infer}_ab_upt.txt`. Every key outside the model block is the
same as in the Transolver config of that case: dataset and infer paths, variables, node types, split, time
settings, budget, and test and visualization keys. Outputs go to `../../output/ab_upt/deterministic/<case>/baseline/`.

`configs/AB_UPT/smoke/` is a CPU smoke pair. It runs ex8 elasticity for 2 epochs × 20 batches, uses anchors,
queries and the geometry encoder, and takes about a minute.

All case configs use d = 192, 3 heads and MLP ratio 4, the paper's width. Depth is chosen to match the parameter
count of that case's Transolver:

| case | nodes / sample | Transolver | AB-UPT | params | anchors train / infer | supernodes |
| --- | --- | --- | --- | --- | --- | --- |
| ex1 | 25k–49k | 8 layers, 3.87M | geometry + 7 self | 4.23M | 8192 / 16384 | 4096 |
| ex2 | ~200k, T = 50 | 8 layers, 3.87M | geometry + 7 self | 4.23M | 8192 / 16384 | 4096 |
| ex3_full | 454k | 24 layers, 11.34M | geometry + 23 self | 11.35M | 16384 / 16384 | 16384 |
| ex3_mid | 123k | 24 layers, 11.34M | geometry + 23 self | 11.35M | 16384 / 16384 | 8192 |
| ex4, ex5, ex6 | 1.2k–2.1k | 8 layers | geometry + 7 self | 4.23M | 4096 (= all) / 0 | 512 |
| ex7 | ~180k, ~1k on the airfoil | 8 layers | 2 branches: geometry + (self, cross) × 2 + 2 self, the last one unshared | 4.31M | [all, 16384] / [all, 16384] | 2048 (every surface node) |
| ex8 | 972 | 8 layers | geometry + 7 self | 4.23M | 4096 (= all) / 0 | 256 |
| ex9 | 3131 | 8 layers | geometry + 7 self | 4.23M | 4096 (= all) / 0 | 1024 |
| ex10 | ~5k | 8 layers | geometry + 7 self | 4.23M | 8192 (= all) / 0 | 1024 |

Each case also keeps Transolver's optimizer budget for that case (AdamW, its `learningr`, epochs and batch size). This makes the
two routes comparable on the same case. Set the paper's recipe as shown in [Training recipe](#training-recipe-of-the-paper).

## Data contract

The data contract is the suite's mesh HDF5: [docs/reference/DATASET_FORMAT.md](../../docs/reference/DATASET_FORMAT.md).
`nodal_data` has shape `[features, T, N]`:

- rows 0:3 are the reference coordinates;
- `input_var` state rows come next;
- `cond_var` condition rows follow (input only, never predicted, carried unchanged through rollouts);
- the last row is the node type when `use_node_types` is True.

Node features are `[state | conditions | positional | node-type one-hot]`, as in Transolver. With T = 1 the state
block is zeroed and the model predicts the `output_var` fields. With T > 1 it predicts normalized deltas, and
`input_var == output_var` is required.

Split, resume and pictures follow the suite conventions:

- `train_ratio` defaults to 1.0. At 1.0 there is no validation and the latest checkpoint is kept. `split_seed` and
  `split_group_attr` control the split.
- `resume_training` writes and reads `<modelpath>.resume`. `general_modules/resume_state.py` is the byte-identical
  shared copy.
- Periodic pictures are written next to `log_file_dir`.

## Architecture

The code is in `model/`. Module names are given in brackets so that weights can be mapped one to one.

| step | what | module |
| --- | --- | --- |
| coordinates | c = normalized position × `coordinate_scale` (default 1000). `coordinate_normalization bbox` puts the training bounding box at [0, 1000]^3, the paper's scaling. `centered_isotropic` (default) centers each sample and divides by the RMS radius. | – |
| branches | `surface_node_types` (values of the node-type row) gives the SURFACE branch; every other node is VOLUME. Unset = one branch. | – |
| geometry encoder | Input is the surface-branch nodes, or every node with one branch. There are S = `geometry_supernodes` supernodes: random per forward in training, a fixed seeded draw at inference. Each supernode s pools at most k = `geometry_neighbors` points p (rules below). Each point sends the message MLP(sincos[s − p, ‖s − p‖]), and the messages are averaged. The supernode position is embedded (sincos), concatenated AFTER pooling and projected to d. Then `geometry_blocks` pre-norm self-attention blocks run with RoPE. | `geometry.message`, `geometry.project`, `geometry.blocks.j` |
| encoders | One per branch: MLP(cat[node features, sincos(c)]) → d. | `encoders.b` |
| block 1 | Cross-attention from every node to the geometry tokens (+ MLP), shared by the branches. Present only when the geometry encoder is on. | `geometry_block` |
| physics blocks | `num_layers` blocks: (self, cross-branch) × `cross_branch_blocks`, then self-only blocks. The last `branch_specific_blocks` of them have separate weights per branch; the rest are shared. | `blocks.i`, or `blocks.i.b` when unshared |
| decoders | One per branch: Linear → `output_var` (LayerNorm before it only if `decoder_norm`, default off). | `decoders.b` |

**Neighbourhood rules.** At most k points are pooled per supernode:

| `geometry_radius` | `geometry_neighbor_selection` | neighbourhood |
| --- | --- | --- |
| 0 | `nearest` | the k nearest points |
| r > 0 | `nearest` (default) | the k nearest points closer than r |
| r > 0 | `index` | the first k points closer than r, in point order: a radius search capped at k |

`index` keeps the same k points as torch_cluster's `radius` on CUDA. The official model uses that search, so its
DrivAerML weights see the neighbourhoods they were trained with. The radius is strict (a point at exactly r is
out). Distances are exact fp32 differences: there is no |x|² + |y|² − 2xy shortcut, which loses small distances at
coordinates of order 10³. They are computed in chunks, followed by `topk`, with no torch_cluster.

**Anchor attention** is used in every block:

- Each branch draws `anchor_nodes` anchors. In training the draw is uniform, per sample and per forward. At
  inference it is `anchor_infer_nodes`, where 0 = every node, using a fixed draw seeded by the node count.
- In a self block, anchors attend to the anchors of their own branch.
- In a cross-branch block, anchors attend to the anchors of the other branch, taken before this block updates them.
- Every other node is a query. A query reads the same keys and values as the anchors of its branch, and never
  influences anchors or other queries. So training on anchors plus `query_nodes` random queries is exact, and
  chunked inference (`infer_chunk_size`) equals whole inference. The tests check both.

**RoPE** is applied in every attention block. It uses 3D rotary embeddings with m = head_dim // 6 frequencies per
axis, w_k = 10000^(−k/m), with layout [x f0..f(m−1), y …, z …] rotating channel pairs (0,1), (2,3), … The remaining
head_dim − 6m channels are not rotated.

**Sincos encoding.** Each value gets a block of the sines of all frequencies followed by the cosines:
[sin w0 … sin w(half−1), cos w0 … cos w(half−1)]. Here w_k = 10000^(−k/half) and half = d // (2 × values). The
result is zero-padded to d.

Both encodings are computed in fp32. The frequencies are evaluated on the CPU as 1 / 10000^(2k / 2m), then moved to
the device, so they are bit-identical on every device. One ulp in w_0 shifts an angle by about 1e-4 rad at
coordinates of order 10³.

**LayerNorms** use eps = 1e-6 throughout. The UCAE stage-2 processor `ab_upt`
(`methods/UCAE/model/processors/ab_upt.py`) holds the attention blocks, positional functions and geometry encoder
of this method unchanged (`rope_table`, `rope_turn`, `AnchorBlock`, `CrossBlock`, `transformer_frequencies`,
`rope_frequencies`, `sincos_embed`, `nearest_within`, `GeometryEncoder`, `run_checkpointed`); tests on both sides
compare the source text, so an edit here goes there too.

**Mapping the paper's layouts.** The paper's 12 blocks per branch are block 1 (geometry) plus `num_layers 11`:

- ShapeNet-Car / AhmedML: `cross_branch_blocks 4`, `branch_specific_blocks 2`. With d = 192 and 3 heads this gives
  6.97M parameters (paper: 6.7M).
- DrivAerML: `cross_branch_blocks 2`, `branch_specific_blocks 6`. The official DrivAerML model has block order
  "pscscs" plus 6 surface and 6 volume blocks, and the same layout. It has 8,751,179 parameters, the count of this
  model after the mapping extras below are subtracted.

A coordinates-only checkpoint (such as the official one) loads exactly as follows:

- Put its first encoder weight in the last d input columns of `encoders.b.0.weight`, and zero the first
  `node_input_size` columns.
- If its attention has one fused qkv projection, split it: rows [0, d) go to `attn.q`, rows [d, 3d) to `attn.kv`.
- Give `norm_q` and `norm_kv` the same weights where the source has one norm. The official cross-branch blocks
  have one norm for every token.
- A branch with fewer outputs gets zero decoder rows (the official surface decoder has 4 outputs, the volume
  decoder 7).
- Use zero biases where the source has none.
- The official DrivAerML model expects positions (p + 40) / 120 × 1000 (a fixed box, not the training bounding box
  of `coordinate_normalization bbox`). The verification passed those positions to the model directly, with
  `coordinate_scale 1`, `geometry_radius 0.25` and `geometry_neighbor_selection index`.

## Verification against the official implementation

The released checkpoint was loaded into this model with the mapping above. Both models then ran on DrivAerML
run_11 (`ab-upt-drivaerml-tutorial.th`; CC BY-NC 4.0). Settings: fp32, eval mode, the same supernodes and the same
anchors in both, RTX 2080 SUPER. The scripts stayed outside the repo.

Differences are max |ours − official| / RMS(official).

| part | before the fixes | after |
| --- | --- | --- |
| sincos (3 coordinates / 4 pooling values) | 2.8 / 2.8 | 0 / 1.7e-7 |
| RoPE | 1.0e-6 | 4.8e-7 |
| supernode pooling | 7.3 | 2.0e-7 |
| geometry Transformer block | 1.2e-4 | 6.4e-6 |
| branch encoders | 8.1 / 11.6 | 0 / 0 |
| geometry cross-attention, 5 shared, 12 unshared blocks | 1.1e-5 … 2.6e-5 | 1.2e-6 … 9.2e-6 |
| decoders | 0 | 0 |
| full model, surface / volume | 24.3 / 8.8 | 2.5e-4 / 4.4e-4 |

The full-model run used 65,536 surface points (the geometry points), 16,384 supernodes and all 134,142 volume
points, with 16,384 anchors per branch.

The full-model maximum with the trained weights is fp32 rounding, not a modelling difference:

- The official model compared with itself, with its anchors in reversed order, differs by up to 4.2e-4 (surface)
  and 5.9e-4 (volume).
- The mean difference of ours against official is 8e-7 / 1.5e-6; at the 99.9th percentile it is 3.0e-5 / 6.3e-5.
- With freshly initialized weights (same mapping), the full model agrees to 3.8e-6 / 4.3e-6.

Errors on run_11 (relative L2 in physical units, %, on the query points), over 3 anchor and supernode draws:

| | surface pressure | wall shear | volume pressure | velocity | vorticity |
| --- | --- | --- | --- | --- | --- |
| this model | 4.53–4.67 | 8.87–9.31 | 7.44–7.56 | 7.26–7.35 | 30.2–30.7 |
| official model | 4.53–4.67 | 8.87–9.31 | 7.44–7.56 | 7.26–7.35 | 30.2–30.7 |
| official, its tutorial's own sampling | 4.50–4.80 | 9.15–9.29 | 7.30–7.72 | 7.13–7.47 | 30.1–32.1 |

- The two models' error tables agree to 1e-4 percentage points.
- The tutorial reports 4.6 % surface pressure on its own draw.
- The paper's DrivAerML test-set means are 3.82 / 7.29 / 6.08 / 5.93 / 35.1, for its full-size model and many
  runs; run_11 is one tutorial sample.

What the comparison changed:

- The sincos layout (per value, sines then cosines).
- The frequency rounding (CPU, reciprocal form).
- The relative position sign in pooling (s − p).
- LayerNorm eps 1e-6.
- Exact neighbour distances with a strict radius.
- The `index` neighbourhood rule.
- `decoder_norm` off by default.

The released checkpoint's supernode message MLP is inactive: every first-layer pre-activation on run_11 is below
−370, so GELU returns 0 and every message is the output bias. Neighbourhoods therefore do not change its output.
The neighbour rule was checked separately:

- `index` reproduces torch_cluster's CUDA neighbour sets: 300 of 300 centres, with the cap binding.
- With fresh, live weights, pooling agrees to 3.1e-7 (`nearest`: 3.4e-3).
- torch_cluster's CPU search keeps a different subset again (k-d tree order). The official pooling on the CPU
  differs from its own CUDA result by 6.0e-3. That order is not reproduced.

## Training recipe of the paper

The paper trains with:

- Lion, lr 5e-5, weight decay 0.05;
- 5 % linear warmup, then cosine decay to 1e-6;
- 500 epochs, batch 1, gradient clipping at 1;
- EMA 0.9999;
- loss on the anchors only.

The same recipe in this method's keys:

```text
optimizer        lion
learningr        5e-5
weight_decay     0.05
training_epochs  500
warmup_epochs    25
min_learningr    1e-6
batch_size       1
max_grad_norm    1
use_ema          True
ema_decay        0.9999
query_nodes      0
```

`training_profiles/lion.py` is written here from the Lion update rule, β = (0.9, 0.99):

c = β1·m + (1 − β1)·g;  p ← p·(1 − lr·wd) − lr·sign(c);  m ← β2·m + (1 − β2)·g.

## Config keys

Types follow the shared parser: `1e-4` stays a string and is converted where it is read. Path keys keep their case.
"req." = required.

**Run and data**

| key | type | default | allowed / meaning |
| --- | --- | --- | --- |
| `model` | str | req. | `ab_upt` |
| `mode` | str | req. | `train`, `inference` |
| `gpu_ids` | int or list | – | −1 = CPU; one id = single process; several = DDP training (`resume_training` rejected) |
| `dataset_dir` | path | req. (train) | training mesh HDF5 |
| `infer_dataset` | path | req. (inference) | held-out mesh HDF5 |
| `modelpath` | path | req. | checkpoint written (train) or read (inference) |
| `log_file_dir` | path | – | epoch log; pictures are written in its directory |
| `inference_output_dir` | path | `../../output/ab_upt/rollout` | rollout HDF5 files |
| `infer_timesteps` | int | file's T − 1 | rollout length (T > 1) |
| `input_var`, `output_var` | int | req. | state rows read / predicted (equal for T > 1) |
| `cond_var` | int ≥ 0 | 0 | condition rows after the state rows: input only |
| `feature_loss_weights` | float list | all 1 | one per output feature |
| `positional_features` | int ≥ 0 | 0 | extra positional channels in the node features (Transolver's) |
| `use_node_types` | bool | False | read the last row as node type (one-hot input; needed for branches) |
| `split_seed` | int | 42 | split and global seed |
| `train_ratio` | float in (0, 1] | 1.0 | train share; the rest goes half to validation, half to test |
| `split_group_attr` | str | unset | group samples by this HDF5 attribute when splitting |
| `time_integration` | str | `ar_ot` | `ar_ot` (one-step teacher forcing), `ar_rt` (rollout training; every node evaluated) |
| `std_noise`, `noise_gamma` | float | 0, 1 | input noise on the state and its target correction (as Transolver) |
| `augment_geometry` | bool | False | random rotation of training samples |

**Model**

| key | type | default | allowed / meaning |
| --- | --- | --- | --- |
| `coordinate_normalization` | str | `centered_isotropic` | `centered_isotropic` (per sample: center, divide by the RMS radius), `bbox` (training bounding-box corner to 0, longest extent to 1) |
| `coordinate_scale` | float > 0 | 1000 | model coordinate = normalized coordinate × this (paper: [0, 1000]) |
| `latent_dim` | int ≥ 1 | req. (train) | width d; divisible by `num_heads`, with d / heads ≥ 6 |
| `num_heads` | int ≥ 1 | req. (train) | attention heads |
| `num_layers` | int ≥ 1 | req. (train) | physics blocks after the geometry block |
| `mlp_ratio` | int ≥ 1 | 4 | MLP hidden = ratio × d |
| `decoder_norm` | bool | False | LayerNorm before each linear decoder (the paper's and the official decoder is linear only) |
| `small_output_init` | bool | True if T > 1 | scale decoder weights by 0.01 (delta targets start near zero) |
| `anchor_nodes` | int ≥ 0, or [surface, volume] | 4096 | training anchors per branch; 0 or ≥ N = every node |
| `query_nodes` | int ≥ 0, or [surface, volume] | 0 | extra training queries per branch (loss on anchors + queries); must be 0 under `ar_rt` and needs `anchor_nodes` > 0 |
| `anchor_infer_nodes` | int ≥ 0, or [surface, volume] | 0 | inference anchors per branch; 0 = every node |
| `infer_chunk_size` | int ≥ 0 | 0 (= 16384) | queries per chunk at inference |
| `geometry_supernodes` | int ≥ 0 | 0 | S supernodes; 0 = no geometry encoder and no geometry block |
| `geometry_neighbors` | int ≥ 1 | 32 | at most k points pooled per supernode |
| `geometry_radius` | float ≥ 0 | 0 | keep only points closer than this, in model coordinate units; 0 = the k nearest |
| `geometry_neighbor_selection` | str | `nearest` | which k points within `geometry_radius`: `nearest`, or `index` (the first k in point order, as torch_cluster's CUDA radius search; needs `geometry_radius` > 0) |
| `geometry_blocks` | int ≥ 1 | 1 | self-attention blocks over the supernodes |
| `surface_node_types` | int or list | unset | node-type values of the surface branch; unset = one branch; needs `use_node_types True` |
| `cross_branch_blocks` | int ≥ 0 | 0 | (self, cross-branch) pairs at the start; needs two branches |
| `branch_specific_blocks` | int ≥ 0 | 0 | last self blocks with separate weights per branch; needs two branches and at most `num_layers` − 2 × `cross_branch_blocks` |

**Optimization and runtime**

| key | type | default | allowed / meaning |
| --- | --- | --- | --- |
| `optimizer` | str | `adamw` | `adamw` (fused on CUDA), `lion` |
| `learningr` | float | req. (train) | peak learning rate |
| `min_learningr` | float ≥ 0 | 1e-8 | cosine floor (paper: 1e-6) |
| `weight_decay` | float | 1e-4 | decoupled weight decay |
| `warmup_epochs` | int | 3 | linear warmup from 0.01 × lr, then cosine (per epoch) |
| `training_epochs`, `batch_size` | int | req. (train) | – |
| `grad_accum_steps` | int | 1 | 0 = one step per epoch |
| `max_grad_norm` | float | 3.0 | gradient clipping |
| `use_amp` | bool | True | bf16 autocast on CUDA (positions, sincos and RoPE stay fp32) |
| `use_checkpointing` | bool | False | recompute blocks in the backward pass |
| `use_ema`, `ema_decay` | bool, float | False, 0.999 | EMA weights (used for evaluation and saved) |
| `use_compile` | bool | False | `torch.compile(dynamic=True)` |
| `num_workers`, `prefetch_factor` | int | 0, 4 | DataLoader |
| `use_parallel_stats` | bool | True | parallel normalization statistics |
| `write_preprocessing` | bool | False | store normalizers in the file; only for a `*_ab_upt_runtime.h5` copy |
| `max_train_batches`, `max_val_batches` | int ≥ 0 | 0 | cap batches per epoch (0 = all) |
| `val_interval` | int | 1 | validation cadence; with no validation split, latest-checkpoint cadence |
| `test_interval`, `test_max_batches` | int | 10, 200 | periodic test pass cadence and size |
| `test_batch_idx` | int list | 0, 1, 2, 3 | samples drawn in the picture |
| `plot_feature_idx` | int | −1 | output feature coloured in the picture |
| `display_testset`, `display_trainset` | bool | True, True | pictures of test samples / of training samples under `train/` |
| `write_test_predictions` | bool | False | lean HDF5 of denormalized predictions at each test pass |
| `resume_training`, `resume_interval_minutes` | bool, int | False, 15 | mid-training resume (suite contract) |

Transolver-only and MeshGraphNets-only keys are errors (native `ValueError`, launcher `ABUPT-FOREIGN-KEY`):

- Transolver: `slice_num`, `attention_kernel`, `chunk_size`, `amortized_*`, `infer_mode`, `temperature_*`,
  `parallel_mode`, `dropout`, `use_world_edges`, `use_multiscale`;
- MeshGraphNets: `edge_var`, `message_passing_num`, …

The launcher spec is `ai_cae4all/specs/ab_upt.py`. It mirrors `general_modules/config_validation.py`; keep the two in step.

## Files

```text
AB_UPT_main.py                  entrypoint: train (single process or DDP) / inference
model/ab_upt.py                 ABUPT: branches, anchors/queries, block layout, decoders
model/anchor_attention.py       rope_table, rope_turn, AnchorBlock, CrossBlock (the same code in the UCAE processor)
model/geometry.py               GeometryEncoder (supernode pooling + Transformer), nearest_within (nearest / index)
model/positional.py             sincos_embed, rope_frequencies (Transformer base 10000, fp32)
model/checkpointing.py          block recompute helper (from Transolver)
general_modules/                config loader + validation, dataset, stats, split, time integration, renderer,
                                resume_state.py (byte-identical shared copy)
training_profiles/              setup (model/optimizer/scheduler/checkpoint), training loop, AR rollout loss,
                                single and DDP workers, lion.py
inference_profiles/rollout.py   static prediction and temporal rollout writers
tests/                          config, model and pipeline tests (synthetic, CPU)
```

## Kept from Transolver, and dropped

The pipeline is Transolver's: the config grammar and loader, the dataset (z-score statistics, positional features,
node types, cond_var rows, augmentation, train_ratio and grouped split), the single-process and DDP training loops,
AR-OT and AR-RT, EMA, AMP, block recompute, resume, the periodic picture and prediction dump, and the rollout writers.

AB-UPT changes these parts:

- The model.
- A bounding-box coordinate normalization option.
- The Lion optimizer and a `min_learningr` floor.
- `gpu_ids -1` means CPU in training too.
- The checkpoint records `model: ab_upt` and the coordinate normalization.

These Transolver parts are dropped:

| file | what it was |
| --- | --- |
| `model/Transolver.py` | the Transolver model |
| `model/physics_attention.py` | physics (slice) attention |
| `model/blocks.py` | Transolver blocks |
| `model/amortized.py` | Transolver-3 amortized training |
| `model/paper_elasticity.py` | paper-specific variant |
| `inference_profiles/decoupled.py` | Transolver-3 decoupled (cached-slice) inference |
| `training_profiles/sharded_training.py` | Transolver-3 node-sharded training |
| `misc/` | official-comparison, kernel-benchmark and dataset-comparison scripts |

The keys of the dropped parts are dropped too: `slice_num`, `attention_kernel`, `chunk_size`, `amortized_*`,
`infer_mode`, `temperature_*`, `parallel_mode`, `dropout`.

## Deviations from the paper

1. **One node set.** The mesh file holds one node set. The surface and volume branches are the node-type split of
   that set, not two separately sampled point clouds. Both branches predict the same `output_var` fields; in the
   paper each branch has its own targets.
2. **Geometry points** are the surface-branch nodes (every node with one branch), not a separate geometry sample.
3. **Neighbourhoods.** The default is the k nearest points (within the radius if one is set). The official radius
   search is reproduced by `geometry_neighbor_selection index`, as it runs on CUDA; its CPU order is not
   reproduced. The radius is in model coordinate units (after normalization and scaling).
4. **Inputs.** The encoders read the suite's node features (state, conditions, node types) beside the sincos
   coordinates. The paper reads coordinates only. This can be mapped exactly with zero columns (see above).
5. **Precision.** Mixed precision is bf16 autocast (`use_amp`), not fp16.
6. **Schedule.** The scheduler steps per epoch and warms up from 0.01 × lr (Transolver's scheduler), not per step
   from 0.
7. **Budget.** Case configs keep Transolver's AdamW budget so that the routes compare. The paper's Lion/EMA recipe
   is selectable by the keys above.
8. **Inference anchors** are a fixed draw seeded by the node count, with `anchor_infer_nodes` 0 = full attention
   over every node.

Matched to the official implementation, so no longer deviations:

- encoder hidden width d;
- linear decoders;
- one norm in the cross-branch blocks (expressed as `norm_q` = `norm_kv`);
- cross-branch attention reads the other branch's anchors only;
- the sincos and RoPE layouts.
