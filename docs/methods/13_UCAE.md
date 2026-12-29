# 13 — UCAE (universal CAE encoder-decoder and processor)

## Summary

UCAE is a structural-analysis foundation model in two stages. Stage 1: **one
encoder and one decoder, with one set of weights**, for finite-element analyses
with different meshes, quantities and magnitudes. One analysis instant is a
table of N nodes × K named channels plus a presence mask (value given or not).
The channels are split into table A (the physics field at time n) and table B
(the coordinates and the conditions of the step n → n+1). The same encoder turns
each table into one token of `latent_dim` numbers per node; the decoder turns a
token back into the values of every requested channel. Stage 1 trains both by
reconstruction. Stage 2 freezes them and trains a **processor** that maps the
tokens of time n to the token of the physics field at n+1 (modes
`train_processor` / `predict`, since 2026-12-28).

| | |
| --- | --- |
| Route id | `ucae` |
| Directory | [`methods/UCAE/`](../../methods/UCAE/) |
| Entrypoint | [`UCAE_main.py`](../../methods/UCAE/UCAE_main.py) |
| Spec | [`ai_cae4all/specs/ucae.py`](../../ai_cae4all/specs/ucae.py) |
| Maintainer notes | [`methods/UCAE/README.md`](../../methods/UCAE/README.md) (authoritative) |
| Modes | `train`, `inference` (stage 1); `train_processor`, `predict` (stage 2) |
| Configs | [`configs/UCAE/`](../../configs/UCAE/): `smoke/` (tiny CPU run), `structural/`, `sweep/`, `stage2/` (one train + predict pair per processor) |

Developed in a separate folder (`Foundation_model`) and ported here on
2026-12-28. The method paper is local-only in `paper/UCAE/`; earlier models,
decks and audits are in `output/ucae/archive/`.

## Data

- `dataset_dir` is a **folder**; `datasets` lists file stems. Every stem needs
  `<name>.h5` (training) and `<name>_infer.h5` (validation and inference), so
  `train_ratio` must stay 1.0. Default folder:
  `../../dataset/foundation_model/structural`.
- The files are mesh HDF5 (rows × times × nodes) with `metadata/feature_names`
  naming every row from the closed name table
  ([`general_modules/names.py`](../../methods/UCAE/general_modules/names.py), 48
  names) and the root attribute `unit_system = "SI"`; other files are refused.
  NaN means "no value at this node".
- `channels` restricts training to some names; `cache_dir` holds an optional
  uncompressed copy (`use_data_cache true`) for fast reads.
- [`misc/check_data.py`](../../methods/UCAE/misc/check_data.py) checks a new
  file against these rules (reads only).

## Architecture and training

- [`model/ucae.py`](../../methods/UCAE/model/ucae.py), encoder: every given
  channel of one node becomes a vector (value MLP + scale MLP + name embedding);
  `encoder_blocks` pre-LN self-attention blocks run over the channels of that
  node only (nodes are the batch dimension), and attention pooling with one
  learned query gives the node token.
- Decoder: an MLP per node with the token as its only input (`decoder_blocks`
  residual blocks); it outputs, for every name of the table, the normalized
  value and the two scale terms, so a channel is read off by its name.
- Values are normalized per channel as `asinh((y - mu)/s)`; the loss weights the
  scale terms with `lambda_vbar` and `lambda_ell`, and the decoded value is
  rebuilt from the decoded scale.
- Optional training terms: rotation/shift augmentation, channel subsets
  (`channel_subset`, or `subset_pair` + `consistency_weight`), a physical-value
  loss (`physical_weight`), a variational token (`kl_weight`), a presence head
  (`presence_weight`).
- [`training_profiles/single_training.py`](../../methods/UCAE/training_profiles/single_training.py):
  one GPU, AdamW with warmup + cosine, one epoch = one pass over the training
  analyses (every one once, new random order per epoch; `steps_per_epoch` was
  removed 2026-12-29 and is refused), latest
  checkpoint every `val_interval` epochs, mid-training resume through the shared
  `resume_state.py`. `use_amp true` + `use_compile true` (bf16, the whole loss
  compiled) make a step 3.8x faster than 32 bit on a 3090; the scale-sensitive
  input/output layers stay 32-bit (README, "Training speed").
- [`inference_profiles/reconstruction.py`](../../methods/UCAE/inference_profiles/reconstruction.py):
  relative L2 per channel with the **decoded** mean and scale → `results.json`
  and `summary.txt`. There is no periodic picture.

## Stage 2: the processor

- One sample is one step n → n+1 of one analysis (a static file has the step
  0 → 1, unloaded to loaded). The frozen encoder gives token A (physics field at
  n) and token B (coordinates + conditions of the step) per node; the processor
  gives token A′; the frozen decoder turns it into the physics field at n+1.
  The loss is the stage-1 loss on these **decoded** values, never on tokens
  ([`model/stage2.py`](../../methods/UCAE/model/stage2.py)).
- `encoder_modelpath` is the frozen stage-1 checkpoint; `modelpath` the
  processor's, which carries a copy of the frozen model so `predict` needs one
  file.
- The processor is the only place where a node sees other nodes. Three
  exchangeable cores, picked with `processor`
  ([`model/processors/`](../../methods/UCAE/model/processors/)). Each core is
  its method without that method's own encoder and decoder (the frozen UCAE
  encoder and decoder stand in their place) and has the size of its own
  method; the three are not matched in weights:

  | `processor` | Core | Nodes of a training sample |
  | --- | --- | --- |
  | `ab_upt` | the body of AB-UPT with the code of `methods/AB_UPT`: geometry encoder, geometry cross-attention block, anchor attention blocks with 3D rotary embedding, in the reference size (192 wide, 3 heads, 12 blocks); one branch | `max_nodes` random nodes, `anchor_nodes` of them anchors (a new random draw in every pass); the reference trains on anchors only |
  | `transolver` | Transolver-3 slice attention, ported from `methods/Transolver`; the blocks only (positions reach them through token B, as through the embedding MLP in the original) | `max_nodes` random nodes |
  | `himgn` | hierarchical MeshGraphNets, ported from `methods/MeshGraphNets`; coarse levels built once per analysis (cached in `cache_dir/himgn_levels/` with `use_data_cache`); keeps its edge encoders | all nodes, with the mesh edges |

- [`training_profiles/processor_training.py`](../../methods/UCAE/training_profiles/processor_training.py):
  one GPU, 32-bit with TF32 products or bf16 (`use_amp`, frozen encoder
  compiled with `use_compile`), warmup + cosine, one analysis per forward pass,
  validation on fixed analyses with all nodes, mid-training resume. Each
  processor trains with the optimizer recipe of its own method (`optimizer`
  `adamw` | `lion`, `learningr`, `weight_decay`, `max_grad_norm`, `ema_decay`
  for a moving average of the weights), taken from the papers: `ab_upt` Lion
  5e-5 with EMA 0.9999 (AB-UPT), `transolver` AdamW 1e-3 with weight decay
  0.05 (Transolver-3), `himgn` AdamW 1e-4 with EMA 0.99 and clipping at 3
  (HI-MGN); the budget (200,000 updates of one analysis), the schedule shape
  and the precision are shared.
- [`general_modules/training_check.py`](../../methods/UCAE/general_modules/training_check.py):
  did a training go well. Both trainers draw `loss_curve.png` after every
  validation and write `training_check.txt` at the end (how far each loss
  term fell, jumps, validation against its best epoch and against the fixed
  training analyses); the same as a command for any run folder.
- [`inference_profiles/prediction.py`](../../methods/UCAE/inference_profiles/prediction.py)
  (`mode predict`): the stage-1 metrics for the predicted table A, beside the
  same table only encoded and decoded (the floor the frozen model leaves).
- Limits: one step from the true state at n (no rollout over several steps);
  the budget of the checked-in configs is a first choice and the recipes are
  the methods' own, not tuned for this task. Details
  and measured speeds: the method README.

## Tools beside the method

- [`scripts/joint/`](../../methods/UCAE/scripts/joint/): building the Ariadne
  joint datasets in `F:/CAE_datasets/foundation_model` with Ariadne's own
  converters (`dataset/foundation_model/_ariadne_repo`, read only).
- [`tools/dataset_viewer/`](../../methods/UCAE/tools/dataset_viewer/): a viewer
  for the foundation-model datasets; the built exe is
  `output/ucae/tools/DatasetViewer.exe`.

## Running

```bash
cd methods/UCAE && python -m pytest -q -p no:cacheprovider tests/ && cd ../..
python AI_CAE4ALL_main.py --config configs/UCAE/smoke/config_train_ucae.txt --check
python AI_CAE4ALL_main.py --config configs/UCAE/structural/config_train_ucae.txt
python AI_CAE4ALL_main.py --config configs/UCAE/stage2/config_train_ab_upt_ucae.txt     # stage 2
python AI_CAE4ALL_main.py --config configs/UCAE/stage2/config_predict_ab_upt_ucae.txt   # needs its checkpoint
```

The Studio has no curated UCAE template yet; it shows the route as a generic
live block.
