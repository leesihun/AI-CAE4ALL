#!/usr/bin/env python3
"""Round 18 (B300 node 135): the HI-MGN-V paper's two benchmarks, 3 seeds each, one queue.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r18/make_sweep.py [--plan]

Writes the configs of this folder, jobs.txt, run_135.sh and the job block of README.md.

Jobs (the paper's rows: HI-MGN det, LDGN, SAR, HI-MGN-V hybrid; seeds 42, 43, 44):
  eflow_<m>_s<seed>   train + infer on the upstream LDGN/SAR EllipseFlow (dataset/probabilistic/
                      ellipseflow.h5; the 50 interpolation simulations, 200 draws each; det: one
                      field), scored like the Shell rows (../field_scores.py + ../plots.py;
                      QoI = C_D, the pressure drag coefficient, from ../qoi_cd.py): the
                      interpolation column.
  eflowx_<m>_s<seed>  inference only, eflow_<m>_s<seed>'s checkpoint on the 200 extrapolation
                      simulations (LowRe / HighRe / Thin / Thick, pooled), 200 draws each.
  Shell rows          the ex3 jobs of rounds 16 / 17 under their own configs and names
                      (hybrid_e120, himgn_det, sar, ldgn and their fields_* jobs). run_node.sh
                      skips every one whose checkpoint and scores are there already, and trains
                      / scores the rest.
  hybrid_e440_s<seed> Shell HI-MGN-V trained here at SAR's training time (2026-12-11; SHELL_EP
  fields_hybrid_e440_s<seed>  below): r16's hybrid_e120 recipe at 440 epochs, its QoI spread and
                      its whole fields; the Shell table's hybrid row (hybrid_e120 stays as h120).
Wing was dropped 2026-12-10: W2 does not punish too little scatter there (the mean field alone
scores like the reference states), and its training file is a stride-5 subset upstream does not use.
MGN-V configs: configs/MeshGraphNets_Variational/validation/ellipseflow/config_*_s42.txt
(the aarl s42 recipe) with the data under dataset/probabilistic/, the run under output/b300_r18/ and
training_seed = the seed (split_seed and hierarchy_seed stay 42: one split, one hierarchy).
SAR / LDGN configs: the r17 Shell recipe's structure with the upstream EllipseFlow
hyperparameters (BASELINES below).
"""
import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROUND = "r18"
NODE = "135"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REL = f"configs/MeshGraphNets_Variational/hyperparameter_sweep/{ROUND}"
VALID = REPO / "configs/MeshGraphNets_Variational/validation"
OUT = f"../../output/b300_{ROUND}"
DATA = "../../dataset/probabilistic"

SEEDS = (42, 43, 44)
CARDS = ("0", "1", "2", "3", "4", "5", "6", "7")
PER_CARD = 4
CPUS = 120
MODELS = ("hybrid", "himgn_det", "sar", "ldgn")
METHOD = {"hybrid": "mgnv", "himgn_det": "mgnv", "sar": "sar", "ldgn": "ldgn"}

# ds -> the validation folder, the files, the draws, the MGN-V names of the aarl s42 runs.
SETS = {
    "eflow": dict(src="ellipseflow", train="ellipseflow.h5", infer="ellipseflow_infer_t0.h5",
                  evals="ellipseflow_infer.h5", draws=200, output_var=3, cond_var=1, node_types="True",
                  channel="2", label="p", edge_r="0.0353", what="EllipseFlow (u, v, p around an ellipse)"),
}
EXTRAP = dict(infer="ellipseflow_extrap_infer_t0.h5", evals="ellipseflow_extrap_infer.h5")

# Upstream (tum-pbs dgn4cfd examples/EllipseFlow) recipes. The epoch caps are the
# upstream ones converted to this port's epoch (one state per training simulation); upstream stops
# on the plateau LR threshold, so the cap is only a bound.
BASELINES = {
    ("sar", "eflow"): dict(
        vae=dict(vae_num_layers=2, vae_d_model=128, vae_dropout=0.1, vae_kl_weight="1e-6", vae_noise_std=0.01,
                 vae_batch_size=64, vae_grad_accum=1, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=50, vae_lr_threshold="1e-6", vae_training_epochs=520),
        main=dict(sar_num_iters=4, sar_num_cond_layers=4, sar_num_ar_layers=4, sar_num_sampler_layers=4,
                  sar_d_model=128, sar_num_slices=64, sar_num_heads=8, sar_dropout=0.1, sar_noise_std=0.01,
                  sar_sampler_batch_size=4, sar_batch_size=8, sar_grad_accum=4, sar_learningr="1e-3",
                  sar_lr_factor=0.1, sar_lr_patience=20, sar_lr_threshold="1e-5", sar_training_epochs=294),
        sample=dict(sample_steps="10, 7, 4, 1")),   # upstream test_sar.ipynb: linspace(10, 1, 4)
    ("ldgn", "eflow"): dict(
        extra=dict(rel_pos_ratios="1, 2, 4, 8, 16"),
        vae=dict(vae_depths="2, 2, 1", vae_fnns_depth=2, vae_fnns_width=126, vae_latent_features=1,
                 vae_aggr="sum", vae_dropout=0.1, vae_norm_latents="True", vae_kl_reg="1e-6",
                 vae_batch_size=32, vae_grad_accum=1, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=50, vae_lr_threshold="1e-8", vae_training_epochs=1281),
        main=dict(ldgn_depths="1, 2, 2", ldgn_fnns_depth=2, ldgn_fnns_width=128, ldgn_aggr="sum",
                  ldgn_dropout=0.1, ldgn_diffusion_steps=1000, ldgn_schedule="linear",
                  ldgn_learnable_variance="True", ldgn_lambda_vlb="1e-3", ldgn_step_sampler="importance",
                  ldgn_batch_size=32, ldgn_grad_accum=1, ldgn_learningr="1e-4", ldgn_lr_factor=0.1,
                  ldgn_lr_patience=50, ldgn_lr_threshold="1e-8", ldgn_training_epochs=1201),
        sample=dict(sample_steps=50, sample_step_schedule="linear")),
}

# The Shell (ex3) rows: the r16 / r17 jobs, their configs and names unchanged.
SHELL = ([(16, f"hybrid_e120_s{s}") for s in SEEDS]
         + [(17, f"{m}_s{s}") for m in ("himgn_det", "sar", "ldgn") for s in SEEDS]
         + [(17, f"fields_{m}_s{s}") for m in ("hybrid_e120", "himgn_det", "sar", "ldgn") for s in SEEDS])

# Shell HI-MGN-V at SAR's training time (user 2026-12-11). Measured on the aarl RTX 3090 with the
# same recipes (both with use_checkpointing): SAR sar_s42 = VAE 95,303 s + SAR 427,768 s = 145.3 h;
# HI-MGN-V hybrid_base_s42 = 143,786 s for 120 epochs = 39.9 h. 120 x 145.3 / 39.9 = 437 -> 440.
# (EllipseFlow needs nothing: HI-MGN-V's 90 epochs took 17.6 h there, SAR about 2 h.)
# The r16 hybrid_e120 recipe with its epoch keys scaled as r16 scales them (r15's 240-epoch values
# x E / 240, half up; prior freeze at 2/3), trained and scored here: hybrid_e<E> (QoI spread) and
# fields_hybrid_e<E> (whole fields, from r17's fields_hybrid_e120 config). The r16 e120 rows stay as
# the 120-epoch reference (h120 in brief.py).
SHELL_EP = 440
SHELL_REF_EP, SHELL_EPOCH_KEYS = 240, {"warmup_epochs": 5, "val_interval": 10, "test_interval": 50}
SHELL_HYB = f"hybrid_e{SHELL_EP}"
CFG_DIR = REPO / "configs/MeshGraphNets_Variational/hyperparameter_sweep"

JOBS_MARK = "## Jobs (generated by make_sweep.py; everything below is rewritten)"


@dataclass
class Job:
    name: str
    method: str
    train: str   # repo-relative config path or '-'
    infer: str
    card: str = "-"
    note: str = ""


def write(path, text):
    data = text.encode("utf-8")
    if not (path.is_file() and path.read_bytes() == data):
        path.write_bytes(data)


def header(lines):
    return "".join(f"% {x}\n" if x else "%\n" for x in lines)


def body_text(kv):
    return "".join(f"{k:<33}{v}\n" for k, v in kv)


# ------------------------------------------------------------------ MGN-V (hybrid, himgn_det)
def mgnv_text(ds, m, seed, kind):
    """The aarl s42 config of validation/<src>/, moved to dataset/probabilistic and output/b300_r18."""
    s = SETS[ds]
    src = VALID / s["src"] / f"config_{kind}_{m}_s42.txt"
    text = src.read_text(encoding="utf-8")
    lines = text.splitlines()
    n_head = next(i for i, x in enumerate(lines) if x.strip() and not x.startswith("%"))
    old_head = [x for x in lines[:n_head] if x.startswith("%")]
    keep = []
    for x in old_head[2:]:   # the source's first two lines name the aarl job
        if "Generated by" in x:
            continue
        keep.append(x[2:] if x.startswith("% ") else x[1:])
    body = "\n".join(lines[n_head:]) + "\n"
    run = f"{OUT}/{ds}_{m}_s{seed}"
    body = body.replace("../../dataset/validation/", f"{DATA}/")
    body = body.replace("../../output/aarl_3090/mscache/", f"{OUT}/mscache/")
    body = body.replace(f"../../output/aarl_3090/{s['src']}_{m}_s42", run)
    assert "aarl_3090" not in body and "dataset/validation" not in body, (src, ds, m)
    body, n = re.subn(r"(?m)^(training_seed\s+)42\b", lambda mm: f"{mm.group(1)}{seed}", body)
    assert n == 1, (src, "training_seed")
    label = {"hybrid": "HI-MGN-hybrid (latent_type hybrid)", "himgn_det": "HI-MGN (deterministic, use_vae False)"}[m]
    head = [f"B300 round 18, job {ds}_{m}_s{seed}: {label} on the upstream LDGN/SAR {s['what']} benchmark,",
            f"seed {seed}. {'Training' if kind == 'train' else 'Inference (save_rollouts; run_node.sh packs and scores them)'}.",
            f"From {src.relative_to(REPO).as_posix()} (the aarl s42 run): data under",
            "dataset/probabilistic/, run under output/b300_r18/, training_seed = the seed.",
            f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    head += [x.replace("dataset/validation/", "dataset/probabilistic/") for x in keep]
    return header(head) + body


def extrap_text(infer_text, run_from, run_to):
    """An eflow inference config moved onto the extrapolation set (same checkpoint)."""
    t = infer_text.replace(f"{DATA}/{SETS['eflow']['infer']}", f"{DATA}/{EXTRAP['infer']}")
    t = t.replace(f"{DATA}/{SETS['eflow']['evals']}", f"{DATA}/{EXTRAP['evals']}")
    lines = []
    for line in t.splitlines():
        parts = line.split(None, 1)
        if parts and parts[0] in ("log_file_dir", "inference_output_dir"):
            line = line.replace(run_from, run_to)
        lines.append(line)
    t = "\n".join(lines) + "\n"
    assert f"{DATA}/{EXTRAP['infer']}" in t and f"{DATA}/{EXTRAP['evals']}" in t
    return t


def extrap_head(text, ds_job):
    note = header([f"eflowx: {ds_job}'s checkpoint on the EllipseFlow extrapolation set (uvpAroundEllipse LowRe /",
                   "HighRe / Thin / Thick, 50 simulations each, sim_idx = 100 j + i; t = 0 graphs in",
                   "ellipseflow_extrap_infer_t0.h5, states in ellipseflow_extrap_infer.h5), 200 draws each.",
                   ""])
    return note + text


# ------------------------------------------------------------------ Shell HI-MGN-V at SAR's time
def set_key(body, key, value):
    body, n = re.subn(rf"(?m)^({key}\s+)\S.*$", lambda mm: f"{mm.group(1)}{value}", body)
    assert n == 1, key
    return body


def shell_hybrid_text(seed, kind):
    """kind train / infer: r16's hybrid_e120 config at SHELL_EP epochs; fields: r17's fields_hybrid_e120."""
    ep = SHELL_EP
    if kind == "fields":
        src = CFG_DIR / f"r17/config_infer_fields_hybrid_e120_s{seed}.txt"
    else:
        src = CFG_DIR / f"r16/config_{kind}_hybrid_e120_s{seed}.txt"
    lines = src.read_text(encoding="utf-8").splitlines()
    n_head = next(i for i, x in enumerate(lines) if x.strip() and not x.startswith("%"))
    body = "\n".join(lines[n_head:]) + "\n"
    run = f"{OUT}/{SHELL_HYB}_s{seed}"
    body = body.replace(f"../../output/b300_r16/hybrid_e120_s{seed}/", f"{run}/")
    body = body.replace(f"../../output/b300_r17/fields_hybrid_e120_s{seed}/", f"{OUT}/fields_{SHELL_HYB}_s{seed}/")
    body = body.replace("../../output/b300_r16/mscache/", f"{OUT}/mscache/")
    assert "b300_r16" not in body and "b300_r17" not in body, (src, body)
    body = set_key(body, "training_epochs", ep)
    for k, v in SHELL_EPOCH_KEYS.items():
        body = set_key(body, k, max(1, int(v * ep / SHELL_REF_EP + 0.5)))
    body = set_key(body, "prior_freeze_epoch", ep * 2 // 3)
    if kind == "train":
        body = set_key(body, "use_checkpointing", "False")
    jid = f"fields_{SHELL_HYB}_s{seed}" if kind == "fields" else f"{SHELL_HYB}_s{seed}"
    what = {"train": "Training",
            "infer": "Inference: the QoI spread (u_max draws per geometry; plots.py --k 64)",
            "fields": "Inference: one whole field per scene (save_rollouts; field_scores.py, then deleted)"}[kind]
    head = [f"B300 round 18, job {jid}: HI-MGN-hybrid on the Shell buckling example (ex3) at {ep} epochs,",
            f"seed {seed}: HI-MGN-V given SAR's training time (aarl 3090: SAR 145.3 h; hybrid 39.9 h per 120",
            f"epochs, so 120 x 145.3 / 39.9 = 437 -> {ep}). {what}.",
            f"From {src.relative_to(REPO).as_posix()}: run under output/b300_r18/,",
            f"training_epochs {ep}, the epoch keys scaled as r16 scales them (prior freeze at 2/3)"
            + (", use_checkpointing False." if kind == "train" else "."),
            f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    old = lines[:n_head]   # the source's dataset description, from its '% Dataset' line on
    ds_at = next((i for i, x in enumerate(old) if x.startswith("% Dataset")), len(old))
    head += [x[2:] if x.startswith("% ") else x[1:] for x in old[ds_at:]]
    return header(head) + body


# ------------------------------------------------------------------ SAR / LDGN
def baseline_text(ds, m, seed, kind):
    s = SETS[ds]
    rec = BASELINES[(m, ds)]
    run = f"{OUT}/{ds}_{m}_s{seed}"
    kv = [("model", m), ("mode", "train" if kind == "train" else "inference"), ("gpu_ids", 0),
          ("split_seed", 42), ("split_group_attr", "sim_idx"),
          ("dataset_dir", f"{DATA}/{s['train']}"), ("infer_dataset", f"{DATA}/{s['infer']}")]
    if kind == "train" or m == "sar":
        kv.append(("vae_modelpath", f"{run}/vae.pth"))
    kv += [("modelpath", f"{run}/model.pth"),
           ("log_file_dir", f"{run}/train.log" if kind == "train" else f"{run}/infer.log"),
           ("inference_output_dir", f"{run}/infer"),
           ("output_var", s["output_var"]), ("cond_var", s["cond_var"]), ("use_node_types", s["node_types"])]
    if m == "sar":
        kv.append(("dense_attention", "True"))
    if kind == "train":
        kv += [("training_seed", seed), ("num_workers", 4), ("draws_per_epoch", 1), ("val_draws_per_geometry", 4),
               ("val_interval", 10), ("test_interval", 100), ("display_trainset", "False"),
               ("display_testset", "True"), ("viz_num_samples", 8), ("spread_channel", s["channel"]),
               ("spread_label", s["label"]), ("spread_stat", "mag_max"), ("use_checkpointing", "False"),
               ("edge_attr_r", s["edge_r"])]
        kv += list(rec.get("extra", {}).items())
        if m == "ldgn":
            kv.append(("grad_clip", "1.0"))
        kv += list(rec["vae"].items()) + list(rec["main"].items()) + list(rec["sample"].items())
        kv += [("sample_batch_size", 8), ("resume_training", "True")]
    else:
        kv += [("num_samples", s["draws"]), ("sample_scope", "geometry"), ("sample_seed", 0)]
        kv += list(rec["sample"].items())
        kv += [("sample_batch_size", 50), ("eval_dataset", f"{DATA}/{s['evals']}"),
               ("spread_channel", s["channel"]), ("spread_label", s["label"]), ("spread_stat", "mag_max"),
               ("make_histogram", "True"), ("show_histogram", "False"), ("histogram_bins", 30),
               ("save_rollouts", "True")]
    name = m.upper()
    head = [f"B300 round 18, job {ds}_{m}_s{seed}: {name} baseline on the upstream LDGN/SAR {s['what']}",
            f"benchmark, seed {seed}. {'Training' if kind == 'train' else 'Inference (save_rollouts; run_node.sh packs and scores them)'}.",
            "Upstream examples/EllipseFlow hyperparameters on the HI-MGN-V data and split",
            f"(dataset/probabilistic/{s['train']}, grouped by sim_idx, one random state per training",
            "simulation per epoch). Port deviations, as in the Shell runs: no Dirichlet mask (u, v at the",
            "inlet / wall are generated), the conditioner rows as node conditions, the grouped split, the",
            f"epoch cap. edge_attr_r {s['edge_r']} = upstream ScaleEdgeAttr in this port's normalized positions.",
            f"Inference: {s['draws']} draws per held-out simulation (one scene each, its t = 0 graph).",
            f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    return header(head) + body_text(kv)


# ------------------------------------------------------------------ jobs
def cfg_rel(name):
    return f"{REL}/{name}"


def build_jobs():
    written = {}
    trains = {}   # (ds, m, seed) -> Job
    for ds in SETS:
        for m in MODELS:
            for seed in SEEDS:
                jid = f"{ds}_{m}_s{seed}"
                tn, inn = f"config_train_{jid}.txt", f"config_infer_{jid}.txt"
                if METHOD[m] == "mgnv":
                    written[tn] = mgnv_text(ds, m, seed, "train")
                    written[inn] = mgnv_text(ds, m, seed, "infer")
                else:
                    written[tn] = baseline_text(ds, m, seed, "train")
                    written[inn] = baseline_text(ds, m, seed, "infer")
                trains[(ds, m, seed)] = Job(jid, METHOD[m], cfg_rel(tn), cfg_rel(inn))
                if ds == "eflow":
                    xid = f"eflowx_{m}_s{seed}"
                    xn = f"config_infer_{xid}.txt"
                    text = written[inn]
                    hl = [i for i, x in enumerate(text.splitlines()) if not x.startswith("%")][0]
                    lines = text.splitlines()
                    xt = "\n".join(lines[:hl]) + "\n" + extrap_text("\n".join(lines[hl:]) + "\n",
                                                                     f"{OUT}/{jid}", f"{OUT}/{xid}")
                    written[xn] = extrap_head(xt, jid)
    # Card of setting s (0-3) for seed index k: (s + 3 k) % 8, so the seeds of a setting sit on
    # different cards; then the next jobs fill every card to PER_CARD slots (the least-loaded card
    # first, never the card of another seed of the same job).
    settings = [(ds, m) for ds in SETS for m in MODELS]
    jobs = []
    for k, seed in enumerate(SEEDS):
        for si, (ds, m) in enumerate(settings):
            job = trains[(ds, m, seed)]
            job.card = CARDS[(si + 3 * k) % len(CARDS)]
            jobs.append(job)
    # The three Shell HI-MGN-V trainings at SAR's time are the long pole: first round, right after
    # the EllipseFlow trainings (the fill below puts them on the least-loaded cards).
    for seed in SEEDS:
        jid = f"{SHELL_HYB}_s{seed}"
        tn, inn = f"config_train_{jid}.txt", f"config_infer_{jid}.txt"
        written[tn] = shell_hybrid_text(seed, "train")
        written[inn] = shell_hybrid_text(seed, "infer")
        jobs.append(Job(jid, "mgnv", cfg_rel(tn), cfg_rel(inn), note=f"Shell, {SHELL_EP} epochs = SAR's training time"))
    for rnd, jid in SHELL:
        d = f"configs/MeshGraphNets_Variational/hyperparameter_sweep/r{rnd}"
        meth = "sar" if "sar_" in jid else "ldgn" if "ldgn_" in jid else "mgnv"
        tr = "-" if jid.startswith("fields_") else f"{d}/config_train_{jid}.txt"
        jobs.append(Job(jid, meth, tr, f"{d}/config_infer_{jid}.txt", note=f"Shell, r{rnd}'s config"))
    for m in MODELS:
        for seed in SEEDS:
            xid = f"eflowx_{m}_s{seed}"
            jobs.append(Job(xid, METHOD[m], "-", cfg_rel(f"config_infer_{xid}.txt"),
                            note=f"waits for eflow_{m}_s{seed}"))
    for seed in SEEDS:
        fid = f"fields_{SHELL_HYB}_s{seed}"
        written[f"config_infer_{fid}.txt"] = shell_hybrid_text(seed, "fields")
        jobs.append(Job(fid, "mgnv", "-", cfg_rel(f"config_infer_{fid}.txt"),
                        note=f"Shell fields, waits for {SHELL_HYB}_s{seed}"))
    n_slots = PER_CARD * len(CARDS)
    load = {c: sum(j.card == c for j in jobs) for c in CARDS}
    for job in jobs[len(trains):n_slots]:
        stem = job.name.rsplit("_s", 1)[0]
        taken = {j.card for j in jobs if j.card != "-" and j.name.rsplit("_s", 1)[0] == stem}
        c = min((c for c in CARDS if load[c] < PER_CARD and c not in taken), key=lambda c: (load[c], c))
        job.card = c
        load[c] += 1
    # Slot order = job order: GPUS in run_135.sh names the card of each first-round job.
    jobs = [j for j in jobs if j.card != "-"] + [j for j in jobs if j.card == "-"]
    return jobs, written


def threads_per_job(n_slots):
    return max(2, CPUS // n_slots - 4)


def write_jobs(jobs):
    lines = [f"# B300 round 18 ({ROUND}): node job method train_config infer_config. Generated by make_sweep.py.",
             "# Job k starts on slot k (run_135.sh's GPUS names its card); train config '-' = inference only on",
             "# the checkpoint the infer config names (it waits when a job of this table trains it).",
             "# Every row is scored as HI-MGN-V's Shell rows are: ../field_scores.py (field_scores.json) and",
             "# ../plots.py (spread_w2.json); the Shell rows keep the r16 / r17 names, configs and scoring.",
             "# A job whose checkpoint and score files exist already is skipped (run_node.sh need_train)."]
    lines += [f"{NODE} {j.name} {j.method} {j.train} {j.infer}" for j in jobs]
    write(HERE / "jobs.txt", "\n".join(lines) + "\n")


def write_run_135(jobs):
    slots = [j for j in jobs if j.card != "-"]
    per_card = "; ".join(f"{c}: {' + '.join(j.name for j in slots if j.card == c)}" for c in CARDS)
    text = f"""\
#!/usr/bin/env bash
# B300 round 18 (HI-MGN-V paper: EllipseFlow x {{HI-MGN det, LDGN, SAR, HI-MGN-V hybrid}} x 3 seeds,
# plus the Shell rows of rounds 16-17 where their results are missing), node 135: see run_node.sh
# (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: {len(jobs)} jobs over {len(slots)} slots ({PER_CARD} per card) on GPUs {', '.join(CARDS)}.
# Per card at the start: {per_card}.
# Then, in the first slots that free up: the rest of jobs.txt in order (skipped when already done).
# Each job gets {threads_per_job(len(slots))} torch threads. MPS is OFF.
# The result: python {REL}/brief.py (the lines to type back).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{threads_per_job(len(slots))}}}" \\
GPUS="${{GPUS:-{' '.join(j.card for j in slots)}}}" \\
    bash "$HERE/run_node.sh" 135 "$@"
"""
    write(HERE / "run_135.sh", text)


def write_readme(jobs):
    path = HERE / "README.md"
    old = path.read_text(encoding="utf-8") if path.is_file() else ""
    top = old.split(JOBS_MARK)[0].rstrip() + "\n\n" if JOBS_MARK in old else old
    rows = ["| # | job | method | card | train | note |", "| --- | --- | --- | --- | --- | --- |"]
    for i, j in enumerate(jobs):
        rows.append(f"| {i} | {j.name} | {j.method} | {j.card} | {'-' if j.train == '-' else 'yes'} | {j.note} |")
    write(path, top + JOBS_MARK + "\n\n" + "\n".join(rows) + "\n")


def plan(jobs):
    print(f"{len(jobs)} jobs, {sum(j.card != '-' for j in jobs)} first-round slots")
    for c in CARDS:
        print(f"  card {c}: " + ", ".join(j.name for j in jobs if j.card == c))
    print("  queue: " + ", ".join(j.name for j in jobs if j.card == "-"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="print the layout, write nothing")
    args = ap.parse_args()
    jobs, written = build_jobs()
    if args.plan:
        plan(jobs)
        return
    for name, text in written.items():
        write(HERE / name, text)
    stale = {p.name for p in HERE.glob("config_*.txt")} - set(written)
    for name in sorted(stale):
        (HERE / name).unlink()
        print(f"removed stale {name}")
    write_jobs(jobs)
    write_run_135(jobs)
    write_readme(jobs)
    plan(jobs)
    print(f"{len(written)} configs, jobs.txt, run_135.sh, README.md in {REL}")


if __name__ == "__main__":
    main()
