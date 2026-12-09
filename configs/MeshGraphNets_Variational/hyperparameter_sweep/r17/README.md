# B300 round 17: the prior ablation, the deterministic baseline, SDFFlow fullres tokens

Three questions on B300 node 135, seeds 42/43/44 each, plus lane b (item 4). Since 2026-12-04 the
paper's numbers that need no figure come from r16/r17 (seed means and spreads); aarl runs seed 42
of each model for the figures, and speed / VRAM stay on the 3090.

1. **`noprior`: does the learned prior matter?** Inference only on r16's `hybrid_e120`
   checkpoints with `inference_sampler normal` (z ~ N(0, I) instead of the flow-matching prior).
   Compare with r16's e120 (65/38/19).
2. **`himgn_det`: the deterministic baseline of Table 1.** r16's 120-epoch recipe with
   `use_vae False`, `best_by recon` and every VAE / prior key dropped (= `aarl_3090` himgn_det).
   `ensemble.py` pools the three seeds' predictions per geometry into one 3-member ensemble
   (`output/b300_r17/himgn_det_ens/spread_w2.json`), the usual deep-ensemble baseline for a
   probabilistic model.
3. **`sdf_t256` / `sdf_t1024`: SDFFlow tokens on the full-resolution DeepJEB.** Unconditional,
   256 vs 1024 latent tokens (= `configs/SDFFlow/geometry_generation/ex1/aarl_tokens/t256|t1024`
   with the seed and run directory changed). After training each run:
   - samples 424 shapes (`config_infer_*`);
   - scores them with `methods/SDFFlow/scripts/gen_metrics.py`: 1-NNA / COV / MMD against the
     424 held-out shapes (`ex1_deepjeb_fullres_infer.h5`) and against the 342 val+test shapes,
     near-copies of training shapes, watertight rate;
   - reconstructs the test split with the VAE (`config_evaluate_*`, `eval_test.json`).
4. **Lane b (`run_135_b.sh`, added 2026-12-04 beside the running lane a).** Every number the paper
   needs without a figure comes from r16/r17 (aarl runs seed 42 only, for the figures):
   - `sar_s4X`, `ldgn_s4X`: the SAR / LDGN baselines (= `configs/{SAR,LDGN}/aarl_3090`, run dir
     moved here), training then the 64-draw spread inference (W2, plots.py);
   - `fields_*`: one draw per inference-set scene with `save_rollouts True`, scored by
     `../field_scores.py` (realism ratio, field W2), then the rollout files are deleted. For r16's
     `hybrid/global/local_e120`, `noprior`, `himgn_det` (waits for lane a's training), SAR and
     LDGN (wait for lane b's).
   Cards 3-7 only, four slots each (they held ~10 GB at low use); 0-2 stay with r16's e360.
   Since 2026-12-04 `fields_sar` / `fields_ldgn` keep `make_histogram True`: their 256 draws per
   geometry (one per scene) also give the QoI W2 at k = 128 (line 2's `|a/b`); their spread
   inference has only 64.
5. **Lane c (`run_135_c.sh`, added 2026-12-04 beside lanes a and b).** `post_hybrid_e120_s4X`:
   the posterior encoder of r16's `hybrid_e120`, forward only, one job on each of GPUs 5, 6, 7.
   `methods/MeshGraphNets_Variational/misc/posterior_vs_prior_groups.py --save-fields` encodes and
   decodes every FE result of the inference set once (z ~ q(z | y, g)), scores the QoI (the A half
   encoded, against the B half), and writes one field per FE result (~1 MB each, ~4 GB per seed);
   `../field_scores.py --paired` scores them, then they are deleted. This is the upper bound on
   what any prior over that latent can reach.

## Before the first run

B300 needs two dataset files that are not there yet (copy them to the same paths):

```text
dataset/geometry_generation/ex1_deepjeb_fullres.h5         2.71 GB  (1713 shapes)
dataset/geometry_generation/ex1_deepjeb_fullres_infer.h5   0.67 GB  (424 shapes)
```

The checks stage refuses to start without them (it checks `num_shapes`). r16's `hybrid_e120`
checkpoints and the ex3 files are already on B300.

SDFFlow runs in its own environment. Set `SDFFLOW_PYTHON` (or `[python] sdfflow` in
`ai_cae4all.local.toml`) when the MGN-V Python lacks `trimesh` / `skimage`:

```bash
SDFFLOW_PYTHON=/path/to/sdfflow/venv/bin/python \
bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/run_135.sh      # start (checks, then background)
bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/run_135_b.sh    # lane b, beside it (git pull first)
bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/run_135_c.sh    # lane c, beside both (git pull first)
python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/brief.py      # the lines to type back (every lane)
touch output/b300_r17/stop_135                                                  # no new job starts
```

After lanes a and b, one command does the rest (`finish.sh`, after `git pull`; safe to repeat):
it prints the earlier field runs' wall times, rescores r16 and r17 on the CPU (`../plots.py
--no-loss`, `ensemble.py`: the k = 128 `|a/b`), starts lane b and lane c where a job is left and
the lane is not running already (lane b: only the six `fields_sar/ldgn_s4X`, whose configs
changed, `make_histogram True`; lane c needs only `output/b300_r16/hybrid_e120_s4X/model.pth`),
and prints the r16 and r17 briefs of what is done. While a lane runs, a background watcher
(`output/b300_r17/finish_watch.out`, shown with `tail -f`; Ctrl-C closes only the view) prints
each finished job with the r17 brief, starts a lane once more on any job still left (a
`fields_sar/ldgn` scored without `spread_values.npz` under a lane b started before `git pull`),
and ends with both briefs under `==== FINAL ====` once nothing runs any more: lane a
(`run_135.sh`) and r16's runner (e.g. e360) are waited for while their pid runs, never started;
their finished jobs are reported too. Running it again shows the watcher's log:

```bash
bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/finish.sh
```

`kill_all.sh` stops every round's runners on the node, r16's included.

## The block to type back

```text
R17 31h D30/42 F0 r6 q6
np 70/45/6/4|75/50 det 120/80/9/7|125/85 sar 90/70/8/6|95/72 ldgn 150/120/20/15|155/125 ens 95/60|98/62 fq 30/28 post 35/33
t256 55/57/48/3.1e-3/99/97/1/8.2e-3/4 t1024 52/54/50/2.8e-3/99/98/1/6.0e-3:2
f fe 140/138 hyb 104/110/150/160~5/6/9/8 glo 98/105/160/170 loc 106/112/155/165 np 120/130/170/180 det 60/70/190/200 ens 80/85/170/180 sar - ldgn - post 101/103/142/141
```

brief.py's docstring is the full legend; in short:

- **Line 1:** the round, its hours, jobs done / all, failures (`F:<job#>:<stage>` for the first),
  jobs running (`r`), not started (`q`), stopped when the runner died (`s`, run `run_135.sh`
  again), done without a score file (`p`).
- **Line 2 (×100):** `np`, `det`, `sar`, `ldgn`: W2 on 150-157 (seed mean) / on 200-207 / max − min of the
  per-seed 150-157 values / the same for 200-207. `ens`: the pooled det ensemble on 150-157 / 200-207.
  `|a/b` = the same model at the floor's sample size (k = 128 draws at random per split against the
  other n − k FE results; `sar`/`ldgn` from their `fields_*` jobs), next to `fq` = FE results alone
  (k FE results against the same n − k). `post` = the posterior encoder of r16's hybrid_e120 (lane c).
  det answers a geometry with one field (it does not see the imperfection draw), so it is scored as
  a mean-field model; `ens` picks its k at random from the 3 × 1024 pooled draws.
- **Line 3 (seed means):** 1-NNA vs the held-out shapes (×100, 50 is ideal) / 1-NNA vs val+test
  (×100) / COV vs held-out (×100) / MMD vs held-out (Chamfer) / valid samples % / watertight % /
  near-copies % / VAE test-split reconstruction Chamfer / max − min of the per-seed held-out 1-NNA.
- **Line 4 (×100, seed means of each geometry's median over splits):** field level
  (`../field_scores.py`), per setting: realism ratio on 150-157 / on 200-207 (100 = as close to an
  FE result as FE results are to each other) / field W2 on 150-157 / on 200-207, in units of each
  geometry's FE scatter. `fe` = FE results alone (the field W2 floor), once. `hyb`/`glo`/`loc` =
  r16 e120 checkpoints (`hyb` adds `~` and the max − min over seeds), `np` = hybrid_e120 with
  z ~ N(0, I), `det`, `ens` = det's 3 × 256 = 768 fields pooled (k = 128 picked at random per
  split), `sar`, `ldgn`, `post` = the posterior encoder, scored `--paired` (a perfect
  encode/decode gives 100 and the floor).
- `:n` = only n seeds done; `-` = none yet.

## Jobs (generated by make_sweep.py; everything below is rewritten)

12 jobs (4 settings x seeds 42/43/44) over 11 slots on GPUs 0, 1, 2, 3, 4, 5, 6, 7 (GPUS 0 1 2 3 4 5 3 4 5 6 7), the rest queued, MPS off. Estimated end: 103 h (GUESSED speeds and peaks, see SETTINGS; x1.5 while two share a card).

| # | job | what it is | GPU | est. peak GB | est. training end h | est. end h |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | noprior_s42 | prior ablation: r16 hybrid_e120 checkpoint, inference_sampler normal; seed 42 | 0 | 40 | - | 4 |
| 2 | noprior_s43 | prior ablation: r16 hybrid_e120 checkpoint, inference_sampler normal; seed 43 | 1 | 40 | - | 4 |
| 3 | noprior_s44 | prior ablation: r16 hybrid_e120 checkpoint, inference_sampler normal; seed 44 | 2 | 40 | - | 4 |
| 4 | sdf_t1024_s42 | SDFFlow fullres DeepJEB, unconditional, 1024 tokens; seed 42 | 3 | 70 | 101 | 103 |
| 5 | sdf_t1024_s43 | SDFFlow fullres DeepJEB, unconditional, 1024 tokens; seed 43 | 4 | 70 | 101 | 103 |
| 6 | sdf_t1024_s44 | SDFFlow fullres DeepJEB, unconditional, 1024 tokens; seed 44 | 5 | 70 | 101 | 103 |
| 7 | himgn_det_s42 | Table 1 baseline: HI-MGN deterministic (use_vae False, best_by recon), 120 epochs; seed 42 | 3 | 86 | 27 | 33 |
| 8 | himgn_det_s43 | Table 1 baseline: HI-MGN deterministic (use_vae False, best_by recon), 120 epochs; seed 43 | 4 | 86 | 27 | 33 |
| 9 | himgn_det_s44 | Table 1 baseline: HI-MGN deterministic (use_vae False, best_by recon), 120 epochs; seed 44 | 5 | 86 | 27 | 33 |
| 10 | sdf_t256_s42 | SDFFlow fullres DeepJEB, unconditional, 256 tokens; seed 42 | 6 | 30 | 36 | 37 |
| 11 | sdf_t256_s43 | SDFFlow fullres DeepJEB, unconditional, 256 tokens; seed 43 | 7 | 30 | 36 | 37 |
| 12 | sdf_t256_s44 | SDFFlow fullres DeepJEB, unconditional, 256 tokens; seed 44 | 0 (queued) | 30 | 40 | 41 |

Lane b (run_135_b.sh): 27 jobs over 20 slots, 4 on each of GPUs 3, 4, 5, 6, 7, the rest queued; 3 threads per job. SAR / LDGN train until their LR threshold (hours unknown).

| # | job | what it is | GPU |
| --- | --- | --- | --- |
| 13 | sar_s42 | SAR baseline: training + 64-draw spread inference; seed 42 | 3 |
| 14 | sar_s43 | SAR baseline: training + 64-draw spread inference; seed 43 | 4 |
| 15 | sar_s44 | SAR baseline: training + 64-draw spread inference; seed 44 | 5 |
| 16 | ldgn_s42 | LDGN baseline: training + 64-draw spread inference; seed 42 | 6 |
| 17 | ldgn_s43 | LDGN baseline: training + 64-draw spread inference; seed 43 | 7 |
| 18 | ldgn_s44 | LDGN baseline: training + 64-draw spread inference; seed 44 | 3 |
| 19 | fields_hybrid_e120_s42 | field scores: r16 hybrid_e120; seed 42 | 4 |
| 20 | fields_hybrid_e120_s43 | field scores: r16 hybrid_e120; seed 43 | 5 |
| 21 | fields_hybrid_e120_s44 | field scores: r16 hybrid_e120; seed 44 | 6 |
| 22 | fields_global_e120_s42 | field scores: r16 global_e120; seed 42 | 7 |
| 23 | fields_global_e120_s43 | field scores: r16 global_e120; seed 43 | 3 |
| 24 | fields_global_e120_s44 | field scores: r16 global_e120; seed 44 | 4 |
| 25 | fields_local_e120_s42 | field scores: r16 local_e120; seed 42 | 5 |
| 26 | fields_local_e120_s43 | field scores: r16 local_e120; seed 43 | 6 |
| 27 | fields_local_e120_s44 | field scores: r16 local_e120; seed 44 | 7 |
| 28 | fields_noprior_s42 | field scores: noprior; seed 42 | 3 |
| 29 | fields_noprior_s43 | field scores: noprior; seed 43 | 4 |
| 30 | fields_noprior_s44 | field scores: noprior; seed 44 | 5 |
| 31 | fields_himgn_det_s42 | field scores: himgn_det (waits for lane a's training); seed 42 | 6 |
| 32 | fields_himgn_det_s43 | field scores: himgn_det (waits for lane a's training); seed 43 | 7 |
| 33 | fields_himgn_det_s44 | field scores: himgn_det (waits for lane a's training); seed 44 | (queued) |
| 34 | fields_sar_s42 | field scores: SAR (waits for sar_s42) | (queued) |
| 35 | fields_sar_s43 | field scores: SAR (waits for sar_s43) | (queued) |
| 36 | fields_sar_s44 | field scores: SAR (waits for sar_s44) | (queued) |
| 37 | fields_ldgn_s42 | field scores: LDGN (waits for ldgn_s42) | (queued) |
| 38 | fields_ldgn_s43 | field scores: LDGN (waits for ldgn_s43) | (queued) |
| 39 | fields_ldgn_s44 | field scores: LDGN (waits for ldgn_s44) | (queued) |

Lane c (run_135_c.sh): 3 jobs, one on each of GPUs 5, 6, 7; forward passes only.

| # | job | what it is | GPU |
| --- | --- | --- | --- |
| 40 | post_hybrid_e120_s42 | posterior encoder: r16 hybrid_e120, each FE result encoded + decoded once; seed 42 | 5 |
| 41 | post_hybrid_e120_s43 | posterior encoder: r16 hybrid_e120, each FE result encoded + decoded once; seed 43 | 6 |
| 42 | post_hybrid_e120_s44 | posterior encoder: r16 hybrid_e120, each FE result encoded + decoded once; seed 44 | 7 |
