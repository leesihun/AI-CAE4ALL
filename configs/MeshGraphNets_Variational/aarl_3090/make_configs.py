"""Write the aarl (RTX 3090, 24 GB) configs for the HI-MGN-V paper runs.

From 2026-11-30 every number in the paper comes from aarl's 3090s. Paper DoE (user
2026-12-01), one question per table:
  Table 1  does the model reproduce the scatter?  HI-MGN deterministic (s42) and its
           3-seed ensemble (s42-44), LDGN, SAR, HI-MGN-V without the learned prior
           (inference_sampler normal on the hybrid checkpoints), HI-MGN-V (s42-44)
  Table 2  where should the latent sit?  hybrid / global / local, seeds 42-44
Dropped: training schemes S1-S4, noise samplers S5/S6, the KL-CVAE.

HI-MGN-V settings start from round 15 (configs/MeshGraphNets_Variational/
hyperparameter_sweep/r15/, B300) with two changes forced by 24 GB:

  batch_size 16  ->  batch_size 6, grad_accum_steps 1 (user's choice 2026-12-01;
      4 x 1 from 2026-11-30 until then, and the first hybrid/global runs at 4 were
      restarted): 6 samples and 1920 optimizer steps per epoch, the z_g MMD over
      each batch of 6; lr and clip unchanged from r15. 8 x 1 needs ~25 GiB;
  hierarchy_cache_build_workers 48   ->  16 (aarl has 80 cores, shared).
  S4 keeps activation checkpointing on (B300 ran it off; 24 GB needs it).
  use_parallel_stats False -> True: single-threaded stats recompute positional
      features per sample, ~1 sample/s on the shared CPU (~3 h per job); 8 workers.

Jobs, in run order (= jobs.txt order; run_queue.sh starts one when a card has room):
  placement   hybrid / global / local base (S0 recipe, two-phase)
  baselines   himgn_det (the same network with use_vae False, MSE only), ldgn, sar
  prior off   config_infer_hybrid_base*_noprior.txt: the same checkpoints with
              inference_sampler normal; not queue jobs, run after each hybrid trains

LDGN and SAR read configs/{LDGN,SAR}/probabilistic/ex3/ and write theirs to
configs/{LDGN,SAR}/aarl_3090/ (both directories are local-only). They split by
`split_group` (the 210-geometry file) but keep one geometry per system with
`system_attr shape_idx`.

  python configs/MeshGraphNets_Variational/aarl_3090/make_configs.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1]
R15 = HERE.parent / "hyperparameter_sweep" / "r15"
OUT = "aarl_3090"

# job -> (r15 source job, latent_type, display, role); None source = other method
MGNV = {
    "hybrid_base": ("hybrid_base", "hybrid", "HI-MGN-hybrid", "placement ablation, S0 recipe (two-phase)"),
    "global_base": ("hybrid_base", "global", "HI-MGN-V global", "placement ablation, S0 recipe (two-phase)"),
    "local_base": ("hybrid_base", "local", "HI-MGN-V local", "placement ablation, S0 recipe (two-phase)"),
    "himgn_det": ("hybrid_base", None, "HI-MGN (deterministic)",
                  "baseline: the same V-cycle and training settings, use_vae False, MSE only"),
}
OTHER = {"ldgn": "LDGN", "sar": "SAR"}
# Epoch-budget study (user 2026-12-01): hybrid at 120 epochs (hybrid_base) and at 240
# (hybrid_base_e240, every epoch key as in r15) run first, at batch 6, on GPUs 0 and 2;
# every other job is held (commented out in jobs.txt) until the epoch count is decided.
EPOCH_VARIANTS = {"hybrid_base_e240": ("hybrid_base", 1.0)}
MGNV["hybrid_base_e240"] = ("hybrid_base", "hybrid", "HI-MGN-hybrid, 240 epochs",
                            "epoch-budget study: hybrid_base with every epoch key as in r15")
# (base, seed) in run order; every job but ACTIVE is held until the epoch count is decided.
# 2026-12-02 13:10: the two epoch-study runs moved to B300 r16 (the user: aarl is the crowded box);
# stopped at a .resume, so they continue from there when put back in ACTIVE.
# 2026-12-02 13:40: LDGN and SAR at the upstream recipe started on the freed cards 0 and 2;
# needed whichever way the baselines' training budget is decided (main result or appendix line).
# SAR runs ahead of LDGN: LDGN's VAE OOMed at batch 1 with 20 GB (needs a whole 3090), SAR checkpoints.
# 2026-12-04: LDGN and SAR restarted at upstream Wing's epoch caps (OTHER_SET); seeds 43 and 44 of both
# queued behind them for whichever card has room (user: "the other seeds on the spare GPUs").
ACTIVE = (("ldgn", 42), ("sar", 42), ("sar", 43), ("ldgn", 43), ("sar", 44), ("ldgn", 44))
ORDER = [("hybrid_base", 42), ("hybrid_base_e240", 42), ("hybrid_base", 43), ("hybrid_base", 44),
                        ("himgn_det", 42), ("sar", 42), ("ldgn", 42),
                        ("sar", 43), ("ldgn", 43), ("sar", 44), ("ldgn", 44),
                        ("global_base", 42), ("local_base", 42),
                        ("himgn_det", 43), ("himgn_det", 44),
                        ("global_base", 43), ("local_base", 43),
                        ("global_base", 44), ("local_base", 44)]
HOLD = set(ORDER) - set(ACTIVE)
NOPRIOR = ("hybrid_base", "hybrid_base_e240")   # also get a z ~ N(0, I) inference config

DROP_FOR_GLOBAL = ("latent_ch", "vae_local_mp_layers")
DROP_FOR_DET = ("vae_latent_dim", "vae_encoder_mp_layers", "vae_graph_aware", "latent_type", "latent_ch",
                "vae_local_mp_layers", "latent_reg", "recon_loss", "alpha_recon", "lambda_mmd",
                "mmd_bandwidth", "posterior_min_std", "beta_aux", "z_conditioning", "use_conditional_prior",
                "prior_type", "prior_family", "prior_mp_layers", "prior_hidden_dim", "prior_nll_weight",
                "prior_grad_to_encoder", "prior_fm_steps", "prior_fm_solver", "prior_freeze_epoch")
SET_TRAIN = {"batch_size": "6", "grad_accum_steps": "1", "hierarchy_cache_build_workers": "16",
             "use_checkpointing": "True", "use_parallel_stats": "True"}
# Every epoch-denominated key x 1/2 (user's choice 2026-11-30: 240 epochs took ~10 days per job
# on one 3090). Batch 6 has 8/3x r15's optimizer steps per epoch, so half the epochs is still 4/3x
# r15's updates over half its data passes. The cosine LR (T_0 = training_epochs - warmup_epochs) and the
# prior freeze keep their place in the run; val/test intervals keep the number of evaluations.
EPOCH_SCALE = 0.5
EPOCH_KEYS = ("training_epochs", "warmup_epochs", "prior_freeze_epoch", "val_interval", "test_interval",
              "local_warmup_epochs", "prior_moment_calibration_epochs", "es_start_epoch")


def mgnv(src: Path, job: str, lt, display: str, role: str, train: bool, scale: float = EPOCH_SCALE) -> str:
    out = [f"% ex3 aarl 3090 run, job {job}: {display}" + (f" (latent_type {lt})" if lt else ""),
           f"% Role: {role}",
           f"% From r15/{src.name} (B300) with batch 16 -> 6 (grad_accum 1) for 24 GB",
           f"% and every epoch-denominated key x {scale} (training_epochs, warmup, prior freeze, intervals).",
           "% Generated by configs/MeshGraphNets_Variational/aarl_3090/make_configs.py; edit that file.",
           f"% Run paths: output/{OUT}/<job>/; one shared hierarchy cache; resume_training True.",
           "%"]
    body_started = False
    for line in src.read_text(encoding="utf-8").splitlines():
        if not body_started:
            if line.startswith("% Dataset"):
                body_started = True
            else:
                continue
        if line.startswith("%") or not line.strip():
            out.append(line)
            continue
        key, _, val = line.partition(" ")
        val = val.strip()
        if lt == "global" and key in DROP_FOR_GLOBAL:
            continue
        if lt is None and key in DROP_FOR_DET:
            continue
        if key == "latent_type":
            val = lt
        if lt is None and key == "use_vae":
            val = "False"
        if lt is None and key == "best_by":
            val = "recon"
        if train and key in SET_TRAIN:
            val = SET_TRAIN[key]
        if train and key in EPOCH_KEYS and int(val) > 0:
            val = str(max(1, round(int(val) * scale + 1e-9)))   # 5 -> 3 (round half up)
        val = val.replace("b300_r15", OUT)
        val = val.replace(src.stem.split("_", 2)[2], job)  # run directory name
        out.append(f"{key:<32} {val}")
    text = "\n".join(out) + "\n"
    assert "b300" not in text, job
    return text


# The ex3 VAE stage does not fit above batch 1 on 24 GB (LDGN: batch >= 4 OOMed in the first step on
# aarl, 2026-11-02; one ex3 sample is ~10 GB of VAE activations). The 3090 baseline diagnosis
# (ldgn_r5base / sar_r5base, 2026-10-31..11-11) trained both VAEs at batch 1 with these accumulations;
# the effective batch of the B300 configs (2 x 16, 2 x 32) is kept.
# Epoch caps: upstream's Wing schedule (user 2026-12-04: "the most extensive setting of each paper").
# The source configs cap the stages at 3000/5000 (LDGN) and 3000/2000 (SAR) for wall clock, and both
# VAEs hit 3000 with the LR never dropped (aarl, 12-03/04). Upstream: LDGN VGAE 5000, LDGN 50000;
# SAR max_epochs 1e6 for both stages. Every stage still stops on its LR threshold.
OTHER_SET = {"LDGN": {"vae_batch_size": "1", "vae_grad_accum": "32",
                      "vae_training_epochs": "5000", "ldgn_training_epochs": "50000"},
             "SAR": {"vae_batch_size": "1", "vae_grad_accum": "64",
                     "vae_training_epochs": "1000000", "sar_training_epochs": "1000000"}}
# Keys the source config lacks, appended to train configs. LDGN's full-size VAE OOMed at batch 1 even on
# an empty 3090 (2026-12-02: 23.3 GB; the 210-shape ex3 reaches 108.5k nodes, the October run's file
# 87.4k), so its message-passing blocks recompute in backward (same numbers, less memory, slower).
OTHER_ADD = {"LDGN": {"use_checkpointing": "True"}, "SAR": {}}


def other(src: Path, job: str, name: str, train: bool, seed: int) -> str:
    out = [f"% ex3 aarl 3090 run, job {job}: {name} baseline, seed {seed}",
           f"% From configs/{name}/probabilistic/ex3/{src.name}: hyperparameters unchanged except the",
           "% VAE batch (1, same effective batch via vae_grad_accum; batch 2 does not fit 24 GB) and the",
           "% epoch caps (upstream Wing's: LDGN 5000/50000, SAR 1e6; LR-threshold stop as upstream); split by",
           "% split_group (210-geometry file), one geometry per system (system_attr shape_idx).",
           "% Generated by configs/MeshGraphNets_Variational/aarl_3090/make_configs.py; edit that file.",
           "%"]
    seen = set()
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("%") or not line.strip():
            continue
        key, _, val = line.partition(" ")
        val = val.strip()
        seen.add(key)
        if key == "gpu_ids":
            val = "0"
        elif key == "split_group_attr":
            val = "split_group"
        elif key == "training_seed":
            val = str(seed)
        elif key in OTHER_SET[name]:
            val = OTHER_SET[name][key]
        val = val.replace(f"dataset_matrix/probabilistic/ex3/{name.lower()}", f"{OUT}/{job}")
        out.append(f"{key:<32} {val}")
        if key == "split_group_attr":
            out.append(f"{'system_attr':<32} shape_idx")
    assert "dataset_matrix" not in "\n".join(out), job
    if train:
        out += [f"{key:<32} {val}" for key, val in OTHER_ADD[name].items() if key not in seen]
        out.append(f"{'resume_training':<32} True")
    return "\n".join(out) + "\n"


def write(dst: Path, text: str) -> Path:
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(text, encoding="utf-8", newline="\n")
    return dst


def noprior(text: str, job: str) -> str:
    """The prior ablation: the same checkpoint, z ~ N(0, I) instead of the learned prior."""
    out = []
    for line in text.splitlines():
        key = line.split(" ", 1)[0]
        if key == "log_file_dir":
            line = line.replace("/infer.log", "/infer_noprior.log")
        elif key == "inference_output_dir":
            line = line.rstrip() + "_noprior"
        out.append(line)
        if line.startswith("% Role:"):
            out.append("% Prior ablation: inference_sampler normal draws z ~ N(0, I) from this checkpoint.")
    out.append(f"{'inference_sampler':<32} normal")
    text = "\n".join(out) + "\n"
    assert text.count("_noprior") == 2, job
    return text


# Field-level scores (paper (a) sample realism, (b) field W2; hyperparameter_sweep/field_scores.py)
# need whole fields: one independent draw per held-out scene = 256 per geometry for every model.
# MGN-V: inference_samples 1. LDGN/SAR: sample_scope scene + num_samples 1 (scope geometry would
# write the same 64 draws under every scene of the geometry).
FIELDS = "fields"   # subdirectory of each method's aarl_3090/ config dir
FIELD_SET = {"save_rollouts": "True", "make_histogram": "False",
             "inference_samples": "1", "num_samples": "1", "sample_scope": "scene"}


def fields(text: str, job: str) -> str:
    """The same inference, writing whole fields to <inference_output_dir>_fields for field_scores.py."""
    out_dir = next(line.split(None, 1)[1].strip() for line in text.splitlines()
                   if line.split(" ", 1)[0] == "inference_output_dir")
    out = []
    for line in text.splitlines():
        key = line.split(" ", 1)[0]
        if key == "inference_output_dir":
            line = f"{key:<32} {out_dir}_fields"
        elif key == "log_file_dir":
            line = f"{key:<32} {out_dir}_fields.log"
        elif key in FIELD_SET:
            line = f"{key:<32} {FIELD_SET[key]}"
        out.append(line)
        if line.startswith("% Role:") or (line.startswith("% Generated by") and "% Role:" not in text):
            out.append("% Field scores: one draw per scene, whole fields saved (field_scores.py).")
    have = {line.split(" ", 1)[0] for line in out}
    is_mgnv = "meshgraphnets-v" in text
    for key in (("save_rollouts", "inference_samples") if is_mgnv else ("save_rollouts", "num_samples", "sample_scope")):
        if key not in have:
            out.append(f"{key:<32} {FIELD_SET[key]}")
    text = "\n".join(out) + "\n"
    assert text.count("_fields") == 2, job
    return text


def main():
    written = set()
    lines = ["# aarl 3090 runs: job train_config infer_config. Generated by make_configs.py.",
             "# Run order = line order."]
    field_lines = ["# Field-level scoring (hyperparameter_sweep/field_scores.py aarl_3090/fields):",
                   "# node job method train_config fields_infer_config. Generated by make_configs.py.",
                   "# Not a queue: run_infer_fields.sh runs one job's inference after its training."]
    for base, seed in ORDER:
        job = f"{base}_s{seed}"
        paths = {}
        for kind, train in (("train", True), ("infer", False)):
            if base in OTHER:
                name = OTHER[base]
                src = CONFIGS / name / "probabilistic" / "ex3" / f"config_{kind}_{base}.txt"
                dst = CONFIGS / name / OUT / f"config_{kind}_{job}.txt"
                text = other(src, job, name, train, seed)
            else:
                srcjob, lt, display, role = MGNV[base]
                src = R15 / f"config_{kind}_{srcjob}_s{seed}.txt"
                dst = HERE / f"config_{kind}_{job}.txt"
                scale = EPOCH_VARIANTS.get(base, (None, EPOCH_SCALE))[1]
                text = mgnv(src, job, lt, display, role, train, scale)
                if not train and base in NOPRIOR:
                    np_text = noprior(text, job)
                    written.add(write(HERE / f"config_infer_{job}_noprior.txt", np_text))
                    fdst = write(HERE / FIELDS / f"config_infer_{job}_noprior.txt", fields(np_text, job))
                    written.add(fdst)
                    field_lines.append(f"aarl {job}_noprior mgnv {paths['train']} {fdst.relative_to(CONFIGS.parent).as_posix()}")
            written.add(write(dst, text))
            paths[kind] = dst.relative_to(CONFIGS.parent).as_posix()
            if not train:
                fdst = write(dst.parent / FIELDS / dst.name, fields(text, job))
                written.add(fdst)
                method = base if base in OTHER else "mgnv"
                field_lines.insert(len(field_lines) - (base in NOPRIOR),   # job before its noprior twin
                                   f"aarl {job} {method} {paths['train']} {fdst.relative_to(CONFIGS.parent).as_posix()}")
        lines.append(("# hold: " if (base, seed) in HOLD else "") + f"{job} {paths['train']} {paths['infer']}")
    for d in {p.parent for p in written}:      # drop configs of jobs no longer generated
        for p in d.glob("config_*.txt"):
            if p not in written:
                p.unlink()
                print("removed", p.name)
    (HERE / "jobs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (HERE / FIELDS / "jobs.txt").write_text("\n".join(field_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(ORDER)} jobs written; order:", ", ".join(f"{b}_s{k}" for b, k in ORDER))


main()
