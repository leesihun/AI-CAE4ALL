# 14 — AB-UPT (anchored-branched universal physics transformer)

- **`model`**: `ab_upt`
- **Directory / entrypoint**: [methods/AB_UPT/](../../methods/AB_UPT/) → `AB_UPT_main.py`
- **Paper**: Alkin et al. 2025, AB-UPT (Anchored-Branched Universal Physics
  Transformers), [arXiv:2502.09692](https://arxiv.org/abs/2502.09692).
- **Full reference**: [methods/AB_UPT/README.md](../../methods/AB_UPT/README.md)
  (every key, the weight mapping, the verification tables)
- **Also read**: [00_shared_foundations.md](00_shared_foundations.md),
  [08_Transolver.md](08_Transolver.md)

AB-UPT predicts per-node fields from coordinates and node features with
attention between nodes. Full attention over every node would cost N², so each
block lets only a random subset of nodes, the **anchors**, attend to each other.
Every other node is a **query**: it reads the anchors' keys and values and is
never read back. A geometry encoder pools the surface into supernodes first, and
an optional second branch splits surface and volume nodes. Coordinates enter
through sincos features and 3D rotary embeddings (RoPE) in every attention.

It does the same job as Transolver on the same files and configs: static fields
for T = 1, normalized next-step deltas rolled out autoregressively for T > 1.
The data pipeline, trainers, resume, pictures and rollout writers are
Transolver's; only the model block differs.

**Licence.** The code is written here from the paper. The official Emmi AI code
is under a non-production licence (ENPL) and its checkpoint under CC BY-NC 4.0.
Both were run outside the repo only to compare outputs; nothing of them is in
the repo. This implementation is not affiliated with or endorsed by Emmi AI.

## Architecture

Source: [model/ab_upt.py](../../methods/AB_UPT/model/ab_upt.py) (`ABUPT`),
[model/anchor_attention.py](../../methods/AB_UPT/model/anchor_attention.py)
(`AnchorBlock`, `CrossBlock`, RoPE),
[model/geometry.py](../../methods/AB_UPT/model/geometry.py) (`GeometryEncoder`),
[model/positional.py](../../methods/AB_UPT/model/positional.py) (sincos, RoPE frequencies).

```mermaid
flowchart TD
    C["coordinates → normalize × coordinate_scale (1000)"] --> G["geometry encoder: S supernodes pool ≤ k neighbours<br/>(message MLP, mean) → project → geometry_blocks self-attention"]
    C --> E["per-branch encoder: MLP(node features ‖ sincos(c)) → d"]
    E --> B1["block 1: cross-attention to the geometry tokens"]
    G --> B1
    B1 --> P["num_layers blocks: (self, cross-branch) × cross_branch_blocks,<br/>then self; last branch_specific_blocks unshared"]
    P --> D["per-branch Linear decoder → output_var"]
```

- **Anchors and queries.** `anchor_nodes` anchors per branch in training (a new
  uniform draw each forward), `anchor_infer_nodes` at inference (0 = every node,
  otherwise a fixed draw seeded by the node count). `query_nodes` adds training
  queries to the loss. Because queries never influence anchors, training on
  anchors plus queries is exact, and chunked inference (`infer_chunk_size`)
  equals one whole pass. The tests check both.
- **Branches.** `surface_node_types` (values of the node-type row, needs
  `use_node_types True`) forms the surface branch; the rest is the volume
  branch. Unset = one branch. A cross-branch block lets each branch's anchors
  attend to the other branch's anchors as they were before the block.
- **Geometry encoder.** Input is the surface nodes (every node with one branch).
  Each supernode s pools at most `geometry_neighbors` points p, with messages
  MLP(sincos[s − p, ‖s − p‖]) averaged; the supernode's own sincos position is
  concatenated after pooling. `geometry_radius` > 0 keeps only points closer
  than r (strict); `geometry_neighbor_selection` picks the k `nearest`
  (default) or the first k in point order (`index`, the official CUDA radius
  search). `geometry_supernodes 0` turns the encoder and block 1 off.
- **Encodings.** Sincos per value is [all sines, all cosines], base 10000;
  RoPE uses m = head_dim // 6 frequencies per axis, so `latent_dim / num_heads`
  must be at least 6 (`ABUPT-HEADS-002`). Both run in fp32, also under AMP.
  LayerNorms use eps 1e-6.
- **Shared code with UCAE.** The UCAE stage-2 `ab_upt` processor
  ([methods/UCAE/model/processors/ab_upt.py](../../methods/UCAE/model/processors/ab_upt.py))
  holds this method's attention blocks, positional functions and geometry
  encoder unchanged: it is the AB-UPT body between the frozen UCAE encoder and
  decoder, with one branch. Tests on both sides fail if the two drift apart.

The paper's layouts map to keys: 12 blocks per branch = block 1 + `num_layers 11`;
ShapeNet-Car/AhmedML = `cross_branch_blocks 4`, `branch_specific_blocks 2`
(6.97M parameters at d 192, 3 heads); DrivAerML = `cross_branch_blocks 2`,
`branch_specific_blocks 6`.

## Data contract

The shared mesh HDF5, no conversion
([DATASET_FORMAT.md](../reference/DATASET_FORMAT.md)). Node features are
`[state | conditions (cond_var) | positional | node-type one-hot]`, as in
Transolver; `cond_var` rows are input only and carried unchanged through
rollout. T > 1 requires `input_var == output_var`. Two differences from the
paper: one node set (the two branches are its node-type split, and both predict
the same `output_var` fields), and the encoders read node features beside the
coordinates (the paper reads coordinates only).

## Modes and keys

`mode train` and `mode inference`, both set inside the config.

| Mode | Required keys |
| --- | --- |
| `train` | `dataset_dir`, `modelpath`, `input_var`, `output_var`, `training_epochs`, `batch_size`, `learningr`, `latent_dim`, `num_layers`, `num_heads` |
| `inference` | `modelpath`, `infer_dataset`, `input_var`, `output_var` |

Model keys (defaults): `coordinate_normalization` `centered_isotropic` (or
`bbox`), `coordinate_scale` 1000, `mlp_ratio` 4, `decoder_norm` False,
`anchor_nodes` 4096, `query_nodes` 0, `anchor_infer_nodes` 0,
`infer_chunk_size` 0 (= 16384), `geometry_supernodes` 0, `geometry_neighbors`
32, `geometry_radius` 0, `geometry_neighbor_selection` `nearest`,
`geometry_blocks` 1, `surface_node_types` unset, `cross_branch_blocks` 0,
`branch_specific_blocks` 0, `small_output_init` True for T > 1.

Optimization: `optimizer` `adamw` or `lion`
([training_profiles/lion.py](../../methods/AB_UPT/training_profiles/lion.py),
written from the update rule), `min_learningr` 1e-8 (cosine floor), plus
Transolver's shared keys (`weight_decay`, `warmup_epochs`, `max_grad_norm`,
`use_amp` (bf16), `use_ema`, `use_checkpointing`, `time_integration`
`ar_ot`/`ar_rt`, `resume_training`, the evaluation keys). `gpu_ids -1` = CPU.

Transolver-only keys (`slice_num`, `attention_kernel`, `chunk_size`,
`amortized_*`, `infer_mode`, `temperature_*`, `parallel_mode`, `dropout`,
`use_world_edges`, `use_multiscale`) and MeshGraphNets keys are errors
(`ABUPT-FOREIGN-KEY`). The launcher spec
[ai_cae4all/specs/ab_upt.py](../../ai_cae4all/specs/ab_upt.py) mirrors
[general_modules/config_validation.py](../../methods/AB_UPT/general_modules/config_validation.py).

### Checked-in profiles

`configs/AB_UPT/` mirrors `configs/Transolver/`:
`deterministic/{ex1,ex2,ex3_full,ex3_mid,ex4,...,ex10}/baseline/config_{train,infer}_ab_upt.txt`,
plus a CPU smoke pair in `configs/AB_UPT/smoke/` (ex8, 2 epochs × 20 batches).
Every key outside the model block equals the Transolver config of the same case,
including its AdamW budget, so the two routes compare. All cases use d 192,
3 heads, MLP ratio 4 (the paper's width), with depth set to match the case's
Transolver parameter count:

| case | AB-UPT layout | params |
| --- | --- | --- |
| ex1, ex2, ex4–ex6, ex8–ex10 | geometry + 7 self blocks | 4.23M |
| ex3_full, ex3_mid | geometry + 23 self blocks | 11.35M |
| ex7 | 2 branches (`surface_node_types 1`): geometry + (self, cross) × 2 + 2 self, last unshared | 4.31M |

The paper's recipe (Lion 5e-5, wd 0.05, 5 % warmup, cosine to 1e-6, 500
epochs, batch 1, clip 1, EMA 0.9999) is a key set in the README, not a
checked-in profile.

## Outputs

Checked-in configs write under `output/ab_upt/deterministic/<case>/baseline/`.

| Artifact | Path |
| --- | --- |
| checkpoint | `modelpath`; records `model: ab_upt`, the architecture and the coordinate normalization |
| resume state | `<modelpath>.resume` |
| epoch log | `log_file_dir` |
| periodic test (`display_testset`) | mesh HDF5 + 2×2 PNG in the log directory; `train/` with `display_trainset` |
| inference | `<inference_output_dir>/rollout_sample{id}_steps{N}.h5`; default dir `output/ab_upt/rollout` |

Inference is checkpoint-led: architecture and normalization come from the
checkpoint (`ABUPT-CKPT-001`); `anchor_infer_nodes` and `infer_chunk_size` are
read from the inference config.

## Verification against the official implementation

The released DrivAerML tutorial checkpoint was loaded into this model (every key
mapped; parameter count 8,751,179 in both after the mapping's zero padding is
removed) and both models ran on DrivAerML run_11 in fp32 with the same
supernodes and anchors. Difference = max |ours − official| / RMS(official).

| part | before the fixes | after |
| --- | --- | --- |
| sincos encoding | 2.8 | 0 |
| supernode pooling | 7.3 | 2.0e-7 |
| branch encoders | 8.1 / 11.6 | 0 / 0 |
| every attention block | 1.1e-5 … 1.2e-4 | 1.2e-6 … 9.2e-6 |
| full model, surface / volume | 24.3 / 8.8 | 2.5e-4 / 4.4e-4 |

The remaining full-model maximum is fp32 rounding: the official model against
itself with its anchor order reversed differs by 4.2e-4 / 5.9e-4, and with
freshly initialized weights the two agree to 3.8e-6 / 4.3e-6. Relative L2 errors
on run_11 (surface pressure 4.53–4.67 %, wall shear 8.87–9.31 %, volume pressure
7.44–7.56 %, velocity 7.26–7.35 %, vorticity 30.2–30.7 %, over 3 draws) are the
same for both models to 1e-4 percentage points.

The comparison changed: the sincos layout and frequency rounding, the pooling
sign (s − p), LayerNorm eps 1e-6, exact distances with a strict radius, the new
`index` neighbour rule, and `decoder_norm` off by default. The UCAE `ab_upt`
processor took the same eps fix. torch_cluster's CPU neighbour order is not
reproduced.

## Tests and validation

```bash
python AI_CAE4ALL_main.py --config configs/AB_UPT/smoke/config_train_ab_upt.txt --check
python AI_CAE4ALL_main.py --describe ab_upt
cd methods/AB_UPT && python -m pytest -q tests/
```

Tests (synthetic, CPU, about a minute): `test_config.py` (native validation and
every checked-in config), `test_model.py` (queries never change each other,
training on a subset is exact, chunked inference, RoPE and sincos layouts,
neighbour rules against brute force, the strict radius at coordinates of order
10³, pooling recomputed by hand, eps 1e-6, the weight-mapping module layout,
Lion, the verbatim UCAE copy), `test_pipeline.py` (conditions and node-type
rows, split, static train → inference, AR rollout, AR-RT, two branches,
bit-identical resume).

## Limitations

- The anchor draw is random in training and fixed at inference: with
  `anchor_infer_nodes` below the node count, predictions depend on that draw.
  0 (every node) is exact but costs N² attention per block.
- Mixed precision is bf16; on Turing GPUs (RTX 20xx) bf16 is emulated and
  slow, so run those in fp32 (`use_amp False`).
- The paper's separately sampled surface and volume point clouds, each with
  its own targets, have no counterpart in the one-node-set mesh contract.
- No case config has been trained to completion yet; the checked-in profiles
  carry Transolver's budgets, not tuned AB-UPT ones.
