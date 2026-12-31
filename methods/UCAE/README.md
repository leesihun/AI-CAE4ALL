# UCAE: universal CAE encoder-decoder (stage 1) and processor (stage 2)

Implements `paper/UCAE/methodology/encoder_decoder_design.md` (`paper/` is local-only). Stage 1 (sections 1-6.1): one
encoder and one decoder, used for table A (physics field) and table B (coordinates + conditions) of every node.
Stage 2 (section 6.2, [below](#stage-2-the-processor)): a processor between the frozen encoder and decoder that turns
the tokens of time n into the token of the physics field at n+1. Developed in the separate folder `Foundation_model`
and ported into AI-CAE4ALL on 2026-12-28 (route `model ucae`); its former contents are in `output/ucae/` (results,
reports, `archive/` with the earlier model and the old repository's `.git`). Stage 2 was written here on 2026-12-28.

## Run

From this folder (cwd = `methods/UCAE`, like every AI-CAE4ALL method; Python 3.10, torch, numpy, h5py, pytest):

```
python -m pytest -q tests/                                                    # no data or GPU needed
python UCAE_main.py --config ../../configs/UCAE/smoke/config_train_ucae.txt       # CPU, checks that training runs
python UCAE_main.py --config ../../configs/UCAE/structural/config_train_ucae.txt  # stage-1 training
python UCAE_main.py --config ../../configs/UCAE/structural/config_infer_ucae.txt  # relative L2, decoded scale
python UCAE_main.py --config ../../configs/UCAE/stage2/config_train_ab_upt_ucae.txt    # stage 2: train a processor
python UCAE_main.py --config ../../configs/UCAE/stage2/config_predict_ab_upt_ucae.txt  # stage 2: prediction error
python misc/check_data.py ../../dataset/foundation_model/structural/<name>.h5   # checks a new .h5 file (reads only)
python misc/sweep.py --stage 1                                                 # writes sweep configs, runs nothing
```

`mode` (train | inference | train_processor | predict) is inside the config. Paths are `../../dataset/...` and
`../../output/...` like every AI-CAE4ALL method (`dataset` links to `F:/CAE_datasets`, `output/ucae` to
`F:/AI-CAE4ALL_output/ucae`). Through the launcher:
`python AI_CAE4ALL_main.py --config configs/UCAE/smoke/config_train_ucae.txt --check` from the repo root.

## Files

| File | Content |
|---|---|
| `UCAE_main.py` | Entrypoint: `--config`, banner, dispatch on `mode` |
| `general_modules/load_config.py` | Native AI-CAE4ALL parser (verbatim, plus the path keys `cache_dir`, `encoder_modelpath`) |
| `general_modules/config_validation.py` | Defaults and checks (unknown keys, types, required keys per mode) |
| `general_modules/resume_state.py` | Byte-for-byte copy of AI-CAE4ALL's (md5 `92b7ca881266b048d8dbe0032370290f`); never edit here |
| `general_modules/names.py` | Closed name table (56 names: 3 coordinates, 25 physics field, 28 conditions; 6 for shells appended 2026-12-28, `node_area` and `node_volume` 2026-12-29; append only, checkpoints with the first 48 or 54 still load) |
| `general_modules/data.py` | Reads the structural `.h5` files (SI only, rows named by the name table); table A at time n, table B of the step n -> n+1; the three tables of a stage-2 step and the mesh edges; data cache |
| `general_modules/preprocess.py` | mu, s, v = asinh((y - mu)/s), vbar, ell and the inverse |
| `general_modules/batch.py` | Nodes as the batch dimension of the channel attention (padded channel axis + mask) |
| `general_modules/augment.py` | `augment_rotation` / `augment_shift`: the same analysis in another frame (vectors and tensors turned exactly); `augment_step` turns the three tables of a stage-2 step together |
| `general_modules/channel_subset.py` | `channel_subset` / `subset_pair`: training samples that keep only some channels of table A |
| `model/ucae.py` | Encoder, decoder, channel mean over I_k, stage-1 loss |
| `training_profiles/single_training.py` | Stage 1; one epoch = one pass over the training analyses (`general_modules/epoch_order.py`); fused AdamW, warmup + cosine; 32-bit or bf16 (`use_amp`), optionally compiled (`use_compile`); resume |
| `training_profiles/setup.py` | Device, datasets, epoch log file |
| `inference_profiles/reconstruction.py` | Relative L2 per channel with the DECODED mean and scale -> `results.json`, `summary.txt`; diagnostics per table: `true_scale` (relative L2 with the true scale), `peak` (99.9th percentile), `top1` (relative L2 at the 1 % of nodes with the largest values) |
| `model/stage2.py` | Stage 2: frozen encoder -> processor -> frozen decoder, and its loss on the decoded values |
| `model/processors/__init__.py` | `Processor` (token standardization + input and output layers around a core) and the table `CORES` of the exchangeable cores |
| `model/processors/ab_upt.py` | Core `ab_upt`: the anchor attention of AB-UPT (arXiv 2502.09692, written new from the paper) with 3D rotary position embedding; no geometry encoder and no branches (the standalone method `methods/AB_UPT` has the encoder) |
| `model/processors/transolver.py` | Core `transolver`: Transolver-3 slice attention (ported from `methods/Transolver`) |
| `model/processors/himgn.py`, `himgn_hierarchy.py` | Core `himgn`: hierarchical MeshGraphNets (ported from `methods/MeshGraphNets`, `use_multiscale`); the coarse levels are built per analysis on the CPU |
| `training_profiles/processor_training.py` | Stage 2 training: samples (one step of one analysis), token statistics, AdamW or Lion (`lion.py`), weight average, warmup + cosine, validation with all nodes, resume |
| `general_modules/training_check.py` | Did a training go well: report and `loss_curve.png` from the epoch log and `loss_parts.log` (both trainers call it; also a command) |
| `inference_profiles/prediction.py` | Stage 2 inference: relative L2 of the predicted table A (same metrics as above) beside the encoder-decoder floor |
| `misc/check_data.py` | Checks new `.h5` files against the storage rules below (reads only) |
| `misc/sweep.py` | Hyperparameter sweep configs (below) |
| `scripts/joint/` | Ariadne joint datasets: download, convert with Ariadne's own code (`dataset/foundation_model/_ariadne_repo`, read only) and export to `F:/CAE_datasets/foundation_model/<set>.h5` + `_infer.h5` (`joint_*.py`; `.sh` drivers name local and aarl paths). Formerly `experiments/ucae_v1/` |
| `tools/dataset_viewer/` | Viewer for `F:/CAE_datasets/foundation_model` (3D, variable tables, file tree); own README. The built `DatasetViewer.exe` lives in `output/ucae/tools/` |
| `tests/` | config + sweep, model, file format + data cache + channel selection + data check, training + inference end to end, stage 2 (step tables, each core, train -> train_processor -> predict for every processor); all synthetic, no data needed |

## Config keys

| Group | Keys |
|---|---|
| Common | `model ucae`, `mode`, `gpu_ids` (one id, -1 = CPU), `seed` |
| Data | `dataset_dir` (folder), `datasets` (file stems: `<name>.h5` + `<name>_infer.h5`), `channels` (only these + x, y, z; leave out = all), `cache_dir`, `use_data_cache`, `dataset_sampling_power`, `max_analyses`, `max_nodes`, `time0_share`, `augment_rotation`, `augment_shift`, `channel_subset`, `subset_pair` |
| Network | `latent_dim` (d), `encoder_blocks` (L), `decoder_blocks` (M), `head_size` (h = d / head_size), `input_layer` (`layernorm` \| `linear`) |
| Loss | `lambda_vbar`, `lambda_ell`, `kl_weight`, `physical_weight`, `physical_start_epoch`, `consistency_weight` (needs `subset_pair`), `presence_weight` |
| Training | `training_epochs` (passes over the training data; `steps_per_epoch` was removed 2026-12-29 and is refused), `warmup_epochs`, `batch_size`, `grad_accum_steps` (one step = `grad_accum_steps` × `batch_size` samples), `learningr`, `weight_decay`, `max_grad_norm`, `use_amp`, `use_compile`, `num_workers`, `prefetch_factor`, `num_threads`, `val_interval`, `val_batches`, `resume_training`, `resume_interval_minutes` |
| Inference | `inference_output_dir`, `infer_max_analyses`, `infer_max_times`, `infer_chunk_size` |
| Stage 2 | `encoder_modelpath` (frozen stage-1 checkpoint), `processor` (`ab_upt` \| `transolver` \| `himgn`), `processor_width`, `loss_nodes`; ab_upt and transolver: `processor_layers`, `processor_heads`, `processor_mlp_ratio`; ab_upt: `anchor_nodes`, `anchor_infer_nodes`, `geometry_supernodes`, `geometry_neighbors`; transolver: `transolver_slices`; himgn: `himgn_mp_per_level`, `himgn_clusters`, `processor_checkpointing`; optimizer recipe: `optimizer` (`adamw` \| `lion`), `ema_decay` (0 = no weight average); comparison controls (not part of the method): `encoder_train` (`frozen` default \| `finetune`: encoder and decoder trained too from the stage-1 weights at `learningr` x `encoder_lr_scale`, default 0.1 \| `scratch`: from random weights at `learningr`), `encoder_grad_nodes` (with finetune / scratch: 0 = the encoder's weight gradient from every node row, exactly, in 4,096-row pieces under activation checkpointing, about 3.4x the step time of a frozen encoder; m > 0 = from m random rows per table, scaled to all rows, unbiased, +13 % at m = 1,024 and +40 % at m = 4,096 on a 26k-node analysis). Stage 2 also reads the Common, Data, Training and Inference keys, `augment_rotation`, `augment_shift`, `lambda_vbar`, `lambda_ell`, `physical_weight`, `physical_start_epoch` |

Outputs: `modelpath` (latest model at every `val_interval` epoch and at the end), `log_file_dir` (AI-CAE4ALL epoch
log: `Elapsed: ...s Epoch k TrainOpt ... Valid ... LR: ...`), `loss_parts.log` beside it (loss terms per table),
`cost.log` beside it (setup time, then per epoch training and validation time and peak GPU memory, allocated and
reserved, of this process; `training_profiles/setup.CostLog`; inference and predict put theirs into `results.json`
as `cost`),
`loss_curve.png` (redrawn after every validation) and `training_check.txt` (at the end), see
[Was the training any good?](#was-the-training-any-good).
Write `0.0005`, not `5e-4`: the native parser keeps `5e-4` as text and the check rejects it.

## Data format

Every file in `dataset_dir` (AI-CAE4ALL mesh HDF5):

- root attribute `unit_system = "SI"` (other files are refused);
- `metadata/feature_names`: one name per row, from `names.py`, plus the label rows `node_type`, `part_id` (stored,
  not read); row order x, y, z -> physics field -> conditions -> labels;
- `data/{id}/nodal_data`: float32, rows x times x nodes; NaN = no value at that node, 0 is a value;
- time 0 is stored (static: unloaded, results 0; transient: initial condition), at least 2 times;
- every row holds the value AT time n: table A at n = physics field at n, table B of step n -> n+1 = coordinates
  (time 0) + condition rows at n+1.

Scope of the name table (2026-12-24): 3D solids, isotropic materials, static and transient, linear and nonlinear
(plasticity, Neo-Hookean rubber, large deformation, contact). Cauchy stress, logarithmic strain, tensor shear strain;
loads as traction (Pa) on the loaded surface only, never nodal forces; constraints as prescribed_displacement (fixed
nodes 0, others NaN); friction_coefficient only on contact surfaces; part_id required for assemblies.
Shells (appended 2026-12-28): mid-surface values plus `shell_thickness`, `shell_normal_x/y/z` (condition) and
`von_mises_stress_top/bottom` (physics field); the normal turns with the rotation augmentation as a vector.

## Data loading

1. Start: per dataset the list of analyses (no values read); training analyses identical to a validation analysis or
   an earlier training one are dropped (list cached in `cache_dir`).
2. Batch i is fixed by (seed, i). A sample: dataset d with P ~ (number of analyses)^`dataset_sampling_power`, an
   analysis, a time n (n = 0 with probability `time0_share`, else uniform over 1 ... times-1); table A at n and table B of the step leading to n; statistics over all nodes; then
   `max_nodes` random nodes: a block of a fixed random order of the nodes, from a random start.
3. `num_workers` processes build batches ahead (`prefetch_factor`), pinned memory on CUDA.
4. With `use_data_cache true` the h5 values are written once, uncompressed (float32, bit-identical), to `cache_dir`,
   together with mu, s of every (analysis, time). Layout: times x nodes x rows with the nodes in the fixed random
   order, so a sample is one contiguous read (512 nodes x 35 rows = 72 KB) and a hard disk is fast enough; rows
   without any value are left out. The cache holds every channel, so changing `channels` does not rebuild it.
5. Validation every `val_interval` epochs, per dataset: `val_batches` fixed batches of the `_infer.h5` file and the
   same number from the training file (`train_fixed`); per-dataset losses in `loss_parts.log`. A dataset whose
   `_infer.h5` is not there is trained without validation (both stages; a note at the start); with none there,
   validation is skipped and the checkpoint is the latest epoch. Modes `inference` and `predict` still need the file.

## Training speed

Measured 2026-12-28 on a 3090 with the s16_best batches (d 128, 8 + 8 blocks, 2 x 8 samples a step), ms per step:
32-bit 1018; `use_amp true` 816; `use_amp true` + `use_compile true` 268 (3.8x), d 32: 352 -> ~118. Data loading is
~30-60 ms per batch of 8 and never the limit. What the fast path does (tests/test_speedups.py checks the numbers):

- `use_compile` compiles the whole stage-1 loss with the model (`torch.compile(stage1_loss, dynamic=True)`): fuses
  the LayerNorm/GELU/residual chains and removes the CPU launch time of the many small loss ops (the main cost at
  d 32). Checkpoints are unchanged. The first steps, the first validation and epoch `physical_start_epoch` recompile.
- With `use_amp` the channel attention runs in bf16: the masked attention falls back to the math kernel, which since
  torch 2.5 turns bf16 into 32 bit unless `allow_fp16_bf16_reduction_math_sdp` is set (27 % of a step).
- Input layers, the decoder output layer and the channel means stay 32/64-bit on purpose: ell (log10 of the scale,
  -12 ... 11) rounded to bf16 moves the scale by up to 7 %.
- `pick_rows` (gather) instead of advanced indexing and the physical-value loss from per-channel node sums avoid
  the sorting / 64-bit index_put backward; fused AdamW. TF32 on top of bf16 was slower, so stage 1 leaves `use_tf32`
  off unless the config sets it (with it on, the input layers and the decoder output layer use `ucae.exact_linear`,
  a split product of three TF32 products that keeps them at ~32-bit precision).

## Stage 2: the processor

Encoder and decoder of a stage-1 checkpoint (`encoder_modelpath`) stay frozen; only the processor is trained. One
sample is one step n -> n+1 of one analysis (a static file has the one step 0 -> 1, unloaded to loaded; a transient
file every stored step, drawn uniformly). The files say whether a step is static or how long it is through the
`time_step` channel of table B.

```
a_i  = Enc(table A at n)_i            physics field of now                  frozen
b_i  = Enc(table B of the step)_i     coordinates + conditions of the step  frozen
a'_i = Processor(a, b, pos, mesh)_i   the trained part; the only place where a node sees other nodes
O_i  = Dec(a'_i)                      frozen weights, the gradient passes through to a'
loss = stage-1 table loss between O and table A at n+1
```

The loss is the stage-1 loss on what the decoder gives (`lambda_vbar`, `lambda_ell`, and `physical_weight` x
log(1 + relative L2^2) with the decoded mean and scale from epoch `physical_start_epoch`), never a loss on tokens.
`Processor` standardizes the tokens (mean and std per token number, measured on 32 fixed training samples before
the first step and saved with the weights), feeds token A and token B through separate linear layers into a core of
width `processor_width`, and maps the core's output back to a token. The three cores are exchangeable
(`processor`); a new one is a module with `needs_mesh`, `settings_from_config`, `prepare`, `forward` and one line in
`CORES` (`model/processors/__init__.py`).

Every core is its method WITHOUT that method's own encoder and decoder: the frozen UCAE encoder and decoder stand
in their place, joined to the core by the wrapper's linear layers. Each core has the size of its own method; the
three are not matched in weights.

| `processor` | Kept from the method | Replaced by the UCAE encoder / decoder | Left out |
|---|---|---|---|
| `ab_upt` | geometry encoder (supernode pooling + Transformer block), geometry cross-attention block, anchor attention blocks, RoPE on coordinates x 1000, no LayerNorm before the output layer | point encoder MLP(sincos(position)), linear decoders | surface / volume branches with their cross-branch and branch-specific blocks: an analysis is one node set without a surface label |
| `transolver` | the Physics-Attention block stack (Transolver-3, `slice_space` kernel) | embedding MLP (features and positions), placeholder, output head (its LayerNorm is the wrapper's) | nothing of its own reads positions: as in the original they reach the blocks only through the encoder, here token B. Also left out: the `naive` kernel, tiles, the two-stream forwards |
| `himgn` | edge encoders, GnBlocks on the mesh and the coarse levels, pool and learned unpool (the V-cycle) | node encoder, decoder head | world edges, the other pool / unpool variants; edge inputs are 4 numbers per edge (relative position, length) scaled per analysis instead of 8 with dataset statistics |

| `processor` | Core | Nodes of a training sample | Own keys |
|---|---|---|---|
| `ab_upt` | The body of AB-UPT with the code of `methods/AB_UPT` (compared there with the reference implementation). `anchor_nodes` anchors attend to each other; every other node of the sample only reads from the anchors, so its result does not depend on the other such nodes. The anchors are a new random draw in every training pass, whatever the order of the nodes. The geometry encoder pools `geometry_supernodes` supernodes from the anchors, and every node reads these geometry tokens once before the attention blocks | `max_nodes` random nodes (0 = all). The reference trains on anchors only: `max_nodes` = `anchor_nodes` | `processor_layers` (blocks after the geometry block), `processor_heads`, `processor_mlp_ratio`, `anchor_nodes`, `anchor_infer_nodes` (anchors at inference, 0 = every node; the reference uses the training number), `geometry_supernodes` (0 = no geometry encoder), `geometry_neighbors` |
| `transolver` | Transolver-3: nodes are softly assigned to `transolver_slices` slices per head, attention runs between the slices | `max_nodes` random nodes (0 = all) | `processor_layers`, `processor_heads`, `processor_mlp_ratio`, `transolver_slices` |
| `himgn` | Hierarchical MeshGraphNets: message passing along the mesh edges on the mesh and on coarse levels built per analysis (farthest point sampling from node 0, clusters by hops) | always all nodes in mesh order (`max_nodes` is not read) | `himgn_mp_per_level` (2 L + 1 block counts), `himgn_clusters` (nodes per coarse level: below 1 a share of the mesh nodes, else a count), `processor_checkpointing` |

- Node statistics (mu, s of every channel) are taken over ALL nodes of the analysis, also when a sample holds
  `max_nodes` of them. `loss_nodes` > 0 lets only that many random nodes of the sample enter the loss.
- `augment_rotation` / `augment_shift` turn the three tables of a step (A at n, B, A at n+1) with one rotation and
  one shift. Use the setting of the stage-1 run, since the frozen encoder saw exactly these frames.
- A step = `batch_size` x `grad_accum_steps` analyses. With `batch_size` > 1 the analyses of a forward pass go
  through the encoder, the processor and the decoder together (`model/stage2.StepBatch`: tables merged, nodes one
  after the other; transolver and ab_upt pad to the longest analysis and mask the padding, HI-MGN joins the meshes
  into one graph): the same loss and gradients as one analysis at a time, far fewer and larger GPU calls (added
  2026-12-30 so that large batches fill a B300; `tests/test_stage2_batch.py`). ab_upt goes one analysis at a time
  when an analysis has more nodes than `anchor_nodes` (queries) and at inference. The
  encoder runs `infer_chunk_size` node rows per call in training too; 16384 keeps an 8 GB card from running out of
  memory on 37,000-node analyses (65536 there took 5.4 s instead of 0.44 s).
- Validation (every `val_interval` epochs and at the end): the same loss on `val_batches` x `batch_size` fixed
  analyses of each `<name>_infer.h5` and of each training file, ALL nodes in mesh order, never augmented. `phys` in
  `loss_parts.log` is the mean over the channels of log(1 + e^2), e = relative L2 of the predicted field.
- Checkpoint (`modelpath`): `stage 'processor'`, the processor's weights and settings, and a copy of the frozen
  model (`ucae`: weights + settings), so `predict` needs this one file. `mode inference` refuses it.
- `mode predict` writes `results.json` and `summary.txt` like stage-1 inference, with two tables per dataset:
  `A` (table A at n+1 predicted from time n) and `A_floor` (the same table only encoded and decoded: the error the
  frozen encoder-decoder alone leaves, which no processor can go below).
- Configs: `configs/UCAE/stage2/config_{train,predict}_{ab_upt,transolver,himgn}_ucae.txt`. The three training
  configs differ only in the processor block, the nodes per sample, the optimizer recipe and the output paths (a
  test checks this), so the processors compare on the same frozen tokens and the same budget. The `ab_upt` block is
  the reference layout (192 wide, 3 heads, MLP ratio 4, geometry block + 11 blocks, 16,384 anchors in training and
  at inference).
- Optimizer recipe: each processor trains with the recipe of its own paper (read from the papers' appendices and
  official scripts on 2026-12-28; HI-MGN from its own paper and `configs/MeshGraphNets`). Shared by all three:
  100 epochs x 2,000 steps x 1 analysis = 200,000 updates, linear warmup then cosine per step, the loss. The three
  papers agree on one sample per step and warmup + cosine.

  | `processor` | `optimizer` | `learningr` | `weight_decay` | `max_grad_norm` | `ema_decay` | `warmup_epochs` | from |
  |---|---|---|---|---|---|---|---|
  | `ab_upt` | `lion` | 0.00005 | 0.05 | 1 | 0.9999 | 5 | AB-UPT (arXiv 2502.09692 v4, C.3 / C.5): batch 1 "because it obtains the best accuracy", warmup over 5 %, 500 epochs x 400 samples |
  | `transolver` | `adamw` | 0.001 | 0.05 | 1 | off | 5 | Transolver-3 (arXiv 2602.04940, A.4): batch 1, warmup over 5 %, 500 epochs x 400 samples; Transolver and Transolver++ use lr 0.001 and batch 1 on ShapeNet-Car / DrivAerNet++ too; no EMA in any of them |
  | `himgn` | `adamw` | 0.0001 | 0 | 3 | 0.99 | 3 | HI-MGN (training-settings table of its paper): AdamW, lr 1e-4 with linear warmup over 3 epochs and cosine annealing, clipping at 3, EMA 0.99, batch 1; weight decay 0 as in every `config_train_himgn` (the paper lists none) |

  Mixed precision: `use_amp true` (since 2026-12-29) runs encoder, processor and decoder blocks in bf16 autocast
  (AB-UPT float16, Transolver-3 float16 / bf16, HI-MGN bf16 in their papers); the input layers, the decoder output
  layer, Transolver's physics attention, the channel means and the loss stay 32/64-bit; under autocast ab_upt's
  attention gets bf16 inputs and so the FlashAttention kernel. 32-bit products use TF32 (`use_tf32`, default on in
  stage 2). `use_compile true` compiles the frozen encoder (the processors run eagerly). Not followed: the end
  learning rate 1e-6 of AB-UPT and Transolver-3 (here 0).
  `ema_decay` > 0 keeps an exponential moving average of the weights, updated after every optimizer step with
  g = min(`ema_decay`, (1 + t) / (10 + t)) so that the first steps are not held at the random start. Validation,
  the checkpoint and so `predict` use the averaged weights; a resume state holds both. Leave the key out for no
  average (the launcher rejects `ema_decay 0`). `training_profiles/lion.py` is the file of `methods/AB_UPT`,
  written from the published update rule.

Measured on 2026-12-28 with the frozen model `s13_ep200_phys1` (d = 128) on `static`, RTX 2080 SUPER, 32-bit, the
smallest and the largest validation analysis (15,727 and 36,870 nodes); the encoder adds 0.19 s / 0.44 s per analysis
with all nodes and 0.08 s for 6,144 nodes:

| | `transolver` (width 256) | `himgn` (width 128) |
|---|---|---|
| Weights | 3.96 M | 4.65 M |
| Training sample: processor + decoder + backward | 0.06 s, 0.7 GB (6,144 nodes) | 0.34 s, 1.1 GB / 0.44 s, 2.3 GB (all nodes) |
| Training sample: built on the CPU | 0.03 s | 0.26 s / 0.82 s (with the coarse levels) |
| Inference, all nodes | 0.04 s / 0.07 s | 0.07 s / 0.13 s |

`ab_upt` in the reference layout (width 192, 3 heads, geometry block + 11 blocks, 4,096 supernodes; 6.01 M weights),
processor alone on random tokens, same card: a training pass with backward on 16,384 nodes (all anchors) 2.9 s and
2.9 GB, on 12,681 nodes 1.7 s; inference with 16,384 anchors on 25,683 nodes 0.8 s, on 86,333 nodes 2.5 s (below
1 GB). The time grows with the square of the anchors.

Limits (2026-12-28):

- One step is predicted from the true state at n. Nothing feeds a prediction back in, so there is no rollout over
  several steps yet, and no training for it.
- `ab_upt`: the anchors are random nodes, so a condition given only on a few nodes (a load patch, a fixed face)
  reaches the other nodes only when some of those nodes are anchors. With the checked-in setting (16,384 anchors)
  every node of an analysis up to that size is an anchor; a larger analysis is seen through 16,384 of its nodes, in
  training (a new draw each pass) and at inference (one fixed draw). `anchor_infer_nodes 0` would use every node as an
  anchor, more than in training. There is one branch: the reference model's separate surface and volume branches need
  a surface label, which the files do not have. The geometry points are the anchors, not a separate denser sample as
  in the reference. Precision: 32-bit, or bf16 with `use_amp true` (the reference trains with mixed precision).
- `transolver`: the slices are built from the nodes of the call, so training on `max_nodes` nodes and inference on
  all nodes differ slightly.
- `himgn`: the coarse levels start from node 0, so they depend on the numbering of the nodes; a mesh in several parts
  gets one extra coarse node per part without a seed.
- The budget in the checked-in configs (100 epochs x 2,000 steps x 1 analysis, `physical_start_epoch 5`) is a first
  choice, and each recipe is its method's, not tuned for this task. No long run has been made.

### Was the training any good?

Every training (stage 1 and stage 2) leaves beside its log:

- `loss_curve.png`, redrawn after every validation: left the training terms per epoch and the validation /
  train_fixed loss, right the relative L2 of the physical values behind `phys`, in %;
- `training_check.txt`, written at the end (and printed): every loss term at five epochs with last / first, and
  the checks below. Stage 2 also logs `optim` per epoch: the mean gradient norm before clipping and the share of
  the steps that were clipped.

```bash
cd methods/UCAE
python -m general_modules.training_check ../../output/ucae/stage2/ab_upt     # any run folder or log file, at any time
```

| check | flagged (`[!!]`) when |
|---|---|
| finite | a loss is NaN or infinite |
| fell | a training `v` term ends above 0.5 of its first epoch |
| jumps | a training `v` or `phys` term rises above 1.5 x the epoch before (after the first 3 epochs) |
| valid | the last validation loss is more than 10 % above the best one |
| gap, end | reported only: valid / train_fixed at the end; change of `v` over the last tenth of the epochs |

The limits are rules of thumb. TrainOpt is not compared between epochs, because the physical-value loss joins it
at `physical_start_epoch`; the terms are. A training that passes has learned something; whether it is good is the
relative L2 of `mode predict` against its floor.

## Hyperparameter sweep

Stages 1-6 below were the first plan; `misc/sweep.py` has since grown to stage 17 (rotation frames, physical-value
loss, channel subsets, 200 epochs, token size of the best setting; stages 16-17 = stage 15 with bf16 + compile). The best (`s17_best`) is now `configs/UCAE/structural/`; the configs of
every run were removed from `configs/UCAE/sweep/` on 2026-12-30 (copies in `output/ucae/archive/configs_sweep_until_20261230/`,
and each run's `train.log` holds its config). Finished runs (model, logs, inference) are in `output/ucae/sweep/<run>/`, and the result table of every run up to 2026-12-28 in
`output/ucae/docs/handoff_20261228_ad7d85.md`.

Every run keeps the training budget of the base config, so runs compare at equal steps. Selection: median over
validation analyses of the table-A relative L2 with the decoded mean and scale; a smaller model wins when the
difference is below the seed spread of stage 7.

| Stage | What | Values | Runs |
|---|---|---|---|
| 1 | learning rate | `learningr` 0.0002, 0.0005, 0.001 | 3 |
| 2 | token size | `latent_dim` 32, 64, 128, 256 (L of the base) | 4 |
| 3 | encoder depth | `encoder_blocks` 1, 2, 4, 8 at the best d (one of them already run in stage 2) | 3 |
| 4 | head size | `head_size` 8, 16, 32 (only if d is a multiple) | <= 3 |
| 5 | decoder depth | `decoder_blocks` 1, 2, 4 | 3 |
| 6 | scale-loss weight | `lambda_ell` 1, 10, 100, 1000 | 4 |
| 7 | seeds | best and runner-up of stages 2-3, seeds 1 and 2 | 4 |

`python misc/sweep.py --stage 2 --best lr=0.0005` writes `configs/UCAE/sweep/s2_<run>/config_{train,infer}_ucae.txt`
with outputs in `output/ucae/sweep/s2_<run>/`.
