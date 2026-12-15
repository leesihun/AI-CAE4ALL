# Round 19 (B300 nodes 135 + 136): every table row trained from scratch, 3 seeds

Every model cell of the HI-MGN-V paper's tables, trained here from nothing on three
examples: HI-MGN-V hybrid, deterministic HI-MGN, SAR and LDGN, seeds 42-44. Nothing is
reused from rounds 16-18 (2026-12-11: all earlier trained results are discarded).

**Two nodes** (user 2026-12-11; one node was ~100 h+), split by example (`make_sweep.py` `NODES`):

| node | jobs | cards at the start | data in `dataset/probabilistic/` |
| --- | --- | --- | --- |
| 135 | Shell x 4 models x 3 seeds (12 trainings) and the Shell ablations but the 240/360-epoch rows (4 x 3 = 12 trainings, below), each `shell_*` followed in its slot by its inference rows (`fields_shell_*`; for `shell_hybrid_*` also `noprior_*`, `fields_noprior_*`, `post_*`), then the whole low-priority `hs_*` sweep (24 trainings, EllipseFlow and Wing; 135 only, user 2026-12-11) | 3 Shell jobs per card (all 24 dealt), 3 slots per card | ex3 + ex4 + ex5 (all six files) |
| 136 | the Shell 360- and 240-epoch rows x 3 seeds (6 trainings, each followed by its `fields_shell_*`; moved from 135 on 2026-12-12, they were its critical path), then EllipseFlow + Wing x 4 models x 3 seeds (24 trainings) | 3 per card (24 dealt, the 6 Wing hybrid / det start as slots free) | ex3 + ex4 + ex5 (all six files) |

Each node types back its own block: `python .../r19/brief.py 135` prints S, SA, XE, XW;
`brief.py 136` prints SA (e240, e360 only), E, W (the run log of each node ends with it).

| example | training file (all of it) | held-out file | draws per held-out simulation / geometry |
| --- | --- | --- | --- |
| Shell (ex3) | `ex3_shell_buckling.h5`, 210 geometries x 64 | `ex3_shell_buckling_infer.h5`, 16 x 256 | as r16/r17: hybrid 4 per scene (1024), det 1 per scene, SAR/LDGN 64; one field per scene for `fields_*` |
| EllipseFlow (ex4) | `ex4_ellipseflow.h5`, 5701 sims x 10 states | `ex4_ellipseflow_infer.h5`, 250 sims (InDist 0-49, LowRe 100-149, HighRe 200-249, Thin 300-349, Thick 400-449), all states | 200 (upstream `NUM_SAMPLES`) |
| Wing (ex5) | `ex5_wing.h5`, 1000 wings x 250 states | `ex5_wing_infer.h5`, 16 wings x 2500 states | 3000 (the published protocol) |

**100 % of the training data.** `train_ratio` (every method, default 1.0 since 2026-12-11)
leaves no validation or test split: every model trains on the whole training file and keeps
its last-epoch weights (MGN-V's `best_by` needs a validation split; SAR and LDGN keep the last
weights upstream too). `train_ratio 0.8` gives the old 80/10/10 split back.

**Recipes.**

- HI-MGN-V hybrid: r16 `hybrid_e120`, the Shell recipe (120 epochs, prior frozen at 80, 28
  message-passing steps, two Voronoi levels), on all three examples. On EllipseFlow and Wing
  only the data keys differ (`make_sweep.py` `DATA_KEYS`: batch size 32, `voronoi_clusters`
  192,24 / 512,64 for ~12-14 nodes per cluster, the row layout, no geometry augmentation or
  deformed edges), taken from the aarl validation configs; the generator asserts nothing else
  differs.
- HI-MGN (det): r17 `himgn_det` (the same recipe, `use_vae False`), the same way.
- SAR, LDGN on Shell: r17's configs (the upstream Wing recipe on ex3).
- SAR, LDGN on EllipseFlow and Wing: the upstream examples and papers, key by key (`BASELINES`
  in `make_sweep.py`), including the transforms this port now has keys for:
  fixed position scaling (`pos_center`, `pos_scale`; SAR EllipseFlow `ScaleAttr('pos', 0, 8.5)`),
  2D positions (`pos_dim 2`), directed kNN(6) graphs (`knn_edges 6`), fixed min/max scaling
  (`target_range_*`, `cond_range_*`: upstream `ScaleNs` / `ScaleAttr`), LDGN's Dirichlet mask on
  u, v at the inlet and the wall (`dirichlet_node_types 1, 2`, `dirichlet_channels 0, 1`) and
  its free-stream edge conditions on Wing (`edge_cond_free_stream`). SAR EllipseFlow is the
  3-scale model of the paper's Table 1 (steps 10+6+1; the notebook's `i3-4_4_4` checkpoint);
  SAR Wing has the paper's 4-layer VAE (the script says 2; the released `vae-Wing-4` checkpoint
  has 4). Epoch caps: SAR 1e6 (upstream trains until the LR threshold), LDGN the scripts'
  `epochs` (EllipseFlow 5000 / 5000, Wing 5000 / 50000); both also stop on the LR threshold.

**Inference and scores.** EllipseFlow and Wing: every model draws from each held-out
simulation's first state (`infer_one_scene_per_group True`: the held-out file holds every
reference state and is also the `eval_dataset`), and the draws are scored against all of that
simulation's states. Every row of every table is scored by the same scripts one level up:
R and W2 joint by `field_scores.py` (`field_scores.json`, with its `w2_floor`); W2 QoI by
`plots.py` (`spread_w2.json`, `noise.floor_groups`). QoI: Shell u_max (k = 64 for every model),
EllipseFlow C_D (`qoi_cd.py`), Wing max |p| (the native `spread_values.npz`). A deterministic
model's one field per geometry is repeated. Precision and coverage (Kynkaanniemi et al. 2019 /
Naeem et al. 2020) come from `field_scores.py` too: k = 3 nearest-neighbour balls around each
geometry's reference half, in the whole field space with every output channel divided by its FE
scatter s_c (decided 2026-12-11 with the controls of `junk/metric_check/`: this scores a
mean-field collapse low, e.g. EllipseFlow P 0.07 / C 0.003, and unlike the leading principal
components it also sees blurred, noisy or partly garbage fields; coverage catches a dropped mode
that W2 QoI barely moves). Coverage is computed and printed; whether the paper uses it is still
open. Since 2026-12-15 `brief.py` prints the three paper metrics of
`metric_pca/score_pca.py` instead (precision / coverage dropped 12-14): **FD** (Frechet distance in
the modes of a per-geometry PCA of the FE results), **res** (the part of the fields outside those
modes) and **W2 QoI**, over one ruler per dataset. The modes hold 95 % of the FE seed
variance. No training and no GPU; every `brief.py` call
starts it in the background (incremental, output `output/metric_pca/r19/`). It replaces the evaluation
autoencoder of `metric_ae/` (12-14; kept for reference: it resolved the seed spread on EllipseFlow
only). The native scores below stay in `field_scores.json` / `spread_w2.json`. Every job is scored as soon
as its own inference ends; a Shell job's whole-field inference (`fields_shell_*`) runs right
after it in the same slot.

**Shell ablations (node 135; the 240/360-epoch rows on 136 since 2026-12-12; user 2026-12-11).** The paper's ablation and epoch tables, on
Shell only, 3 seeds each, every one the hybrid recipe with one thing changed (`make_sweep.py`
`SHELL_VARIANTS`; the generator asserts that each recipe equals its r16 / r17 source config):
`shell_local_*` / `shell_global_*` (`latent_type`), `shell_kl_*` (`latent_reg kl`,
`kl_weight 10`, r13's kl10), `shell_hybrid_e60_*` / `e240` / `e360` (r16's epoch keys; the
hybrid itself is 120). Each gets a `fields_*` row like the main rows. On the three trained
hybrids also: `noprior_shell_hybrid_*` (+ `fields_noprior_*`): the same checkpoint sampled from
N(0, I) instead of the trained prior (`inference_sampler normal`), and `post_shell_hybrid_*`: the
posterior encoder's field for every held-out FE result (`misc/posterior_vs_prior_groups.py
--save-fields`, scored with `field_scores.py --paired`). `brief.py 135` prints them as line
`SA` (`brief.py 136` its e240 / e360 entries). There is no EllipseFlow placement ablation (the earlier flow-ablation table was dropped,
user 2026-12-11). The paper's figures and the training-cost measurements run on aarl (the aarl
scheduler session), not here.

**Rollouts are kept** (`KEEP_ROLLOUTS=1`, the default since 2026-12-11) so every field can be
scored again. They are large: a Wing job's rollouts are ~34 GB, and each node runs 12 Wing jobs
(136: `wing_*`, 135: `hs_wing_*`), ~400 GB per node before Shell and EllipseFlow. Check the free
space on `output/`; `KEEP_ROLLOUTS=0 bash run_13x.sh` deletes each job's files once scored.

**Low-priority HI-MGN-V recipe sweep (`hs_*`, user 2026-12-11).** On EllipseFlow and Wing
only, the hybrid recipe with one axis changed, 3 seeds each: `e240` (240 epochs, r15's epoch
keys), `b8` (batch 8), `vx2` / `vh` (twice / half the Voronoi clusters; latent_type stays
hybrid). 24 trainings, all on node 135, after its Shell rows in
`jobs.txt`; `run_node.sh` starts one only on a card that runs at most one job at that moment
(`card_busy`), never in the first deal, so they wait until the Shell rows thin out. `brief.py` prints them as lines `XE` / `XW`, scored
like E / W.

Run, one per node: `bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/run_135.sh`
on 135, `.../r19/run_136.sh` on 136 (8 cards each, 3 slots per card; a finished training is
skipped, a cut-off one resumes from `<checkpoint>.resume`). Each refuses to start while an r18
runner is alive on its node. Regenerate everything with `python make_sweep.py` (`--plan`
prints both nodes' card layouts and data).

Data file sizes: `ex3_shell_buckling.h5` (10.1 GB), `ex3_shell_buckling_infer.h5` (2.9 GB),
`ex4_ellipseflow.h5` (5.0 GB), `ex4_ellipseflow_infer.h5` (1.6 GB), `ex5_wing.h5` (48 GB),
`ex5_wing_infer.h5` (7.7 GB). Both nodes need all six (135: the `hs_*` sweep runs on EllipseFlow and
Wing; 136: the Shell 240/360-epoch rows). `run_node.sh` stage 2 checks exactly the files its
node's configs name.

## Jobs (generated by make_sweep.py; everything below is rewritten)

| node | # | job | method | card | train | note |
| --- | --- | --- | --- | --- | --- | --- |
| 135 | 0 | shell_sar_s42 | sar | 0 | yes |  |
| 135 | 1 | shell_sar_s43 | sar | 1 | yes |  |
| 135 | 2 | shell_sar_s44 | sar | 2 | yes |  |
| 135 | 3 | shell_ldgn_s42 | ldgn | 3 | yes |  |
| 135 | 4 | shell_ldgn_s43 | ldgn | 4 | yes |  |
| 135 | 5 | shell_ldgn_s44 | ldgn | 5 | yes |  |
| 135 | 6 | shell_hybrid_s42 | mgnv | 6 | yes |  |
| 135 | 7 | shell_hybrid_s43 | mgnv | 7 | yes |  |
| 135 | 8 | shell_hybrid_s44 | mgnv | 0 | yes |  |
| 135 | 9 | shell_himgn_det_s42 | mgnv | 1 | yes |  |
| 135 | 10 | shell_himgn_det_s43 | mgnv | 2 | yes |  |
| 135 | 11 | shell_himgn_det_s44 | mgnv | 3 | yes |  |
| 135 | 12 | shell_local_s42 | mgnv | 4 | yes | Shell HI-MGN-V, latent_type local (local latent only) |
| 135 | 13 | shell_local_s43 | mgnv | 5 | yes | Shell HI-MGN-V, latent_type local (local latent only) |
| 135 | 14 | shell_local_s44 | mgnv | 6 | yes | Shell HI-MGN-V, latent_type local (local latent only) |
| 135 | 15 | shell_global_s42 | mgnv | 7 | yes | Shell HI-MGN-V, latent_type global (one latent vector; no local-latent keys) |
| 135 | 16 | shell_global_s43 | mgnv | 0 | yes | Shell HI-MGN-V, latent_type global (one latent vector; no local-latent keys) |
| 135 | 17 | shell_global_s44 | mgnv | 1 | yes | Shell HI-MGN-V, latent_type global (one latent vector; no local-latent keys) |
| 135 | 18 | shell_kl_s42 | mgnv | 2 | yes | Shell HI-MGN-V, latent_reg kl, kl_weight 10 (per-sample KL instead of MMD, r13's kl10) |
| 135 | 19 | shell_kl_s43 | mgnv | 3 | yes | Shell HI-MGN-V, latent_reg kl, kl_weight 10 (per-sample KL instead of MMD, r13's kl10) |
| 135 | 20 | shell_kl_s44 | mgnv | 4 | yes | Shell HI-MGN-V, latent_reg kl, kl_weight 10 (per-sample KL instead of MMD, r13's kl10) |
| 135 | 21 | shell_hybrid_e60_s42 | mgnv | 5 | yes | Shell HI-MGN-V, 60 epochs (r16's e60 keys; prior frozen at 40) |
| 135 | 22 | shell_hybrid_e60_s43 | mgnv | 6 | yes | Shell HI-MGN-V, 60 epochs (r16's e60 keys; prior frozen at 40) |
| 135 | 23 | shell_hybrid_e60_s44 | mgnv | 7 | yes | Shell HI-MGN-V, 60 epochs (r16's e60 keys; prior frozen at 40) |
| 135 | 24 | hs_eflow_e240_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 25 | hs_eflow_e240_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 26 | hs_eflow_e240_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 27 | hs_eflow_b8_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 28 | hs_eflow_b8_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 29 | hs_eflow_b8_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 30 | hs_eflow_vx2_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 31 | hs_eflow_vx2_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 32 | hs_eflow_vx2_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 33 | hs_eflow_vh_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 34 | hs_eflow_vh_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 35 | hs_eflow_vh_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 36 | hs_wing_e240_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 37 | hs_wing_e240_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 38 | hs_wing_e240_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; 240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160) |
| 135 | 39 | hs_wing_b8_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 40 | hs_wing_b8_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 41 | hs_wing_b8_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; batch_size 8 (4x the optimizer steps per epoch) |
| 135 | 42 | hs_wing_vx2_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 43 | hs_wing_vx2_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 44 | hs_wing_vx2_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; twice the Voronoi clusters per level |
| 135 | 45 | hs_wing_vh_s42 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 46 | hs_wing_vh_s43 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 47 | hs_wing_vh_s44 | mgnv | - | yes | low priority: only on a card running <= 1 job; half the Voronoi clusters per level |
| 135 | 48 | fields_shell_sar_s42 | sar | - | - | runs right after shell_sar_s42 |
| 135 | 49 | fields_shell_sar_s43 | sar | - | - | runs right after shell_sar_s43 |
| 135 | 50 | fields_shell_sar_s44 | sar | - | - | runs right after shell_sar_s44 |
| 135 | 51 | fields_shell_ldgn_s42 | ldgn | - | - | runs right after shell_ldgn_s42 |
| 135 | 52 | fields_shell_ldgn_s43 | ldgn | - | - | runs right after shell_ldgn_s43 |
| 135 | 53 | fields_shell_ldgn_s44 | ldgn | - | - | runs right after shell_ldgn_s44 |
| 135 | 54 | fields_shell_hybrid_s42 | mgnv | - | - | runs right after shell_hybrid_s42 |
| 135 | 55 | fields_shell_hybrid_s43 | mgnv | - | - | runs right after shell_hybrid_s43 |
| 135 | 56 | fields_shell_hybrid_s44 | mgnv | - | - | runs right after shell_hybrid_s44 |
| 135 | 57 | fields_shell_himgn_det_s42 | mgnv | - | - | runs right after shell_himgn_det_s42 |
| 135 | 58 | fields_shell_himgn_det_s43 | mgnv | - | - | runs right after shell_himgn_det_s43 |
| 135 | 59 | fields_shell_himgn_det_s44 | mgnv | - | - | runs right after shell_himgn_det_s44 |
| 135 | 60 | fields_shell_local_s42 | mgnv | - | - | runs right after shell_local_s42 |
| 135 | 61 | fields_shell_local_s43 | mgnv | - | - | runs right after shell_local_s43 |
| 135 | 62 | fields_shell_local_s44 | mgnv | - | - | runs right after shell_local_s44 |
| 135 | 63 | fields_shell_global_s42 | mgnv | - | - | runs right after shell_global_s42 |
| 135 | 64 | fields_shell_global_s43 | mgnv | - | - | runs right after shell_global_s43 |
| 135 | 65 | fields_shell_global_s44 | mgnv | - | - | runs right after shell_global_s44 |
| 135 | 66 | fields_shell_kl_s42 | mgnv | - | - | runs right after shell_kl_s42 |
| 135 | 67 | fields_shell_kl_s43 | mgnv | - | - | runs right after shell_kl_s43 |
| 135 | 68 | fields_shell_kl_s44 | mgnv | - | - | runs right after shell_kl_s44 |
| 135 | 69 | fields_shell_hybrid_e60_s42 | mgnv | - | - | runs right after shell_hybrid_e60_s42 |
| 135 | 70 | fields_shell_hybrid_e60_s43 | mgnv | - | - | runs right after shell_hybrid_e60_s43 |
| 135 | 71 | fields_shell_hybrid_e60_s44 | mgnv | - | - | runs right after shell_hybrid_e60_s44 |
| 135 | 72 | noprior_shell_hybrid_s42 | mgnv | - | - | runs right after shell_hybrid_s42 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 73 | noprior_shell_hybrid_s43 | mgnv | - | - | runs right after shell_hybrid_s43 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 74 | noprior_shell_hybrid_s44 | mgnv | - | - | runs right after shell_hybrid_s44 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 75 | fields_noprior_shell_hybrid_s42 | mgnv | - | - | runs right after shell_hybrid_s42 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 76 | fields_noprior_shell_hybrid_s43 | mgnv | - | - | runs right after shell_hybrid_s43 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 77 | fields_noprior_shell_hybrid_s44 | mgnv | - | - | runs right after shell_hybrid_s44 (and its fields job); the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal) |
| 135 | 78 | post_shell_hybrid_s42 | mgnv | - | - | runs right after shell_hybrid_s42 (and its fields job); the posterior encoder's field for every held-out FE result (run_node.sh: misc/posterior_vs_prior_groups.py --save-fields, then field_scores.py --paired) |
| 135 | 79 | post_shell_hybrid_s43 | mgnv | - | - | runs right after shell_hybrid_s43 (and its fields job); the posterior encoder's field for every held-out FE result (run_node.sh: misc/posterior_vs_prior_groups.py --save-fields, then field_scores.py --paired) |
| 135 | 80 | post_shell_hybrid_s44 | mgnv | - | - | runs right after shell_hybrid_s44 (and its fields job); the posterior encoder's field for every held-out FE result (run_node.sh: misc/posterior_vs_prior_groups.py --save-fields, then field_scores.py --paired) |
| 136 | 0 | shell_hybrid_e360_s42 | mgnv | 0 | yes | Shell HI-MGN-V, 360 epochs (r16's e360 keys; prior frozen at 240) |
| 136 | 1 | shell_hybrid_e360_s43 | mgnv | 1 | yes | Shell HI-MGN-V, 360 epochs (r16's e360 keys; prior frozen at 240) |
| 136 | 2 | shell_hybrid_e360_s44 | mgnv | 2 | yes | Shell HI-MGN-V, 360 epochs (r16's e360 keys; prior frozen at 240) |
| 136 | 3 | shell_hybrid_e240_s42 | mgnv | 3 | yes | Shell HI-MGN-V, 240 epochs (r16's e240 keys; prior frozen at 160) |
| 136 | 4 | shell_hybrid_e240_s43 | mgnv | 4 | yes | Shell HI-MGN-V, 240 epochs (r16's e240 keys; prior frozen at 160) |
| 136 | 5 | shell_hybrid_e240_s44 | mgnv | 5 | yes | Shell HI-MGN-V, 240 epochs (r16's e240 keys; prior frozen at 160) |
| 136 | 6 | eflow_sar_s42 | sar | 6 | yes |  |
| 136 | 7 | eflow_sar_s43 | sar | 7 | yes |  |
| 136 | 8 | eflow_sar_s44 | sar | 0 | yes |  |
| 136 | 9 | eflow_ldgn_s42 | ldgn | 1 | yes |  |
| 136 | 10 | eflow_ldgn_s43 | ldgn | 2 | yes |  |
| 136 | 11 | eflow_ldgn_s44 | ldgn | 3 | yes |  |
| 136 | 12 | eflow_hybrid_s42 | mgnv | 4 | yes |  |
| 136 | 13 | eflow_hybrid_s43 | mgnv | 5 | yes |  |
| 136 | 14 | eflow_hybrid_s44 | mgnv | 6 | yes |  |
| 136 | 15 | eflow_himgn_det_s42 | mgnv | 7 | yes |  |
| 136 | 16 | eflow_himgn_det_s43 | mgnv | 0 | yes |  |
| 136 | 17 | eflow_himgn_det_s44 | mgnv | 1 | yes |  |
| 136 | 18 | wing_ldgn_s42 | ldgn | 2 | yes |  |
| 136 | 19 | wing_ldgn_s43 | ldgn | 3 | yes |  |
| 136 | 20 | wing_ldgn_s44 | ldgn | 4 | yes |  |
| 136 | 21 | wing_sar_s42 | sar | 5 | yes |  |
| 136 | 22 | wing_sar_s43 | sar | 6 | yes |  |
| 136 | 23 | wing_sar_s44 | sar | 7 | yes |  |
| 136 | 24 | wing_hybrid_s42 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 25 | wing_hybrid_s43 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 26 | wing_hybrid_s44 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 27 | wing_himgn_det_s42 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 28 | wing_himgn_det_s43 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 29 | wing_himgn_det_s44 | mgnv | - | yes | queued: starts in the first slot that frees |
| 136 | 30 | fields_shell_hybrid_e360_s42 | mgnv | - | - | runs right after shell_hybrid_e360_s42 |
| 136 | 31 | fields_shell_hybrid_e360_s43 | mgnv | - | - | runs right after shell_hybrid_e360_s43 |
| 136 | 32 | fields_shell_hybrid_e360_s44 | mgnv | - | - | runs right after shell_hybrid_e360_s44 |
| 136 | 33 | fields_shell_hybrid_e240_s42 | mgnv | - | - | runs right after shell_hybrid_e240_s42 |
| 136 | 34 | fields_shell_hybrid_e240_s43 | mgnv | - | - | runs right after shell_hybrid_e240_s43 |
| 136 | 35 | fields_shell_hybrid_e240_s44 | mgnv | - | - | runs right after shell_hybrid_e240_s44 |
