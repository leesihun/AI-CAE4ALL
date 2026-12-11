#!/usr/bin/env python3
"""Round 19 (B300 nodes 135 + 136): every row of the HI-MGN-V paper's tables trained from scratch, 3 seeds.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/make_sweep.py [--plan]

Writes the configs of this folder, jobs.txt, run_135.sh, run_136.sh and the job block of README.md.
Split by example (NODES): 135 = the Shell rows (the paper models, the HI-MGN-V ablation rows and
the 60-epoch row, their whole-field / prior-free / posterior inference) and the whole low-priority
hs_* sweep (user 2026-12-11: "저우선순위는 node 135에서만"); 136 = the two long Shell epoch rows
(240, 360 epochs, + their whole-field inference; moved from 135 on 2026-12-12), then EllipseFlow,
then Wing. Queue order on both: Shell, then EllipseFlow, then Wing (user 2026-12-11).

Jobs: 3 examples x {HI-MGN-V hybrid, deterministic HI-MGN, SAR, LDGN} x seeds 42, 43, 44, all
trained on 100 % of their training file (train_ratio left at its default 1.0: no validation or
test split, so every model keeps its last-epoch weights):
  shell_<m>_s<seed>         ex3 Shell buckling: train + the QoI inference (u_max draws per held-out
                            geometry; plots.py --k 64).
  fields_shell_<m>_s<seed>  inference only: one whole field per held-out scene (field_scores.py).
  shell_<v>_s<seed>         the Shell ablation and epoch rows of HI-MGN-V (SHELL_VARIANTS: local,
                            global, kl; hybrid_e60, hybrid_e240, hybrid_e360) = shell_hybrid with one
                            axis changed, as r16 / r13 had it; train + QoI inference, plus
                            fields_shell_<v>_s<seed>.
  noprior_shell_hybrid_s<seed>, fields_noprior_shell_hybrid_s<seed>
                            inference only on shell_hybrid's checkpoint with the latent drawn from
                            N(0, I) instead of the trained prior (inference_sampler normal): QoI and fields.
  post_shell_hybrid_s<seed> inference only: the posterior encoder's field for every held-out FE result
                            (misc/posterior_vs_prior_groups.py --save-fields; field_scores.py --paired).
                            run_node.sh runs every fields_ / noprior_ / post_ job right after the
                            shell_* training it reads, in the same slot.
  eflow_<m>_s<seed>         ex4 EllipseFlow: train + one inference over the 250 held-out simulations
                            (InDist 0-49 = interpolation; LowRe 100-149, HighRe 200-249, Thin 300-349,
                            Thick 400-449 = extrapolation), 200 draws each from the simulation's
                            first state (infer_one_scene_per_group), scored against all its states
                            (field_scores.py, qoi_cd.py C_D, plots.py).
  wing_<m>_s<seed>          ex5 Wing: train + 3000 draws per held-out wing (16), scored against its
                            2500 states (field_scores.py; plots.py on max |p|).
  Every generated field is kept (run_node.sh KEEP_ROLLOUTS=1) so it can be scored again.
  hs_<ds>_<v>_s<seed>       low-priority HI-MGN-V recipe sweep on EllipseFlow and Wing (user
                            2026-12-11): the hybrid job with ONE axis changed (HS_VARIANTS), scored
                            like it. run_node.sh starts one only on a card running <= 1 job.

Recipes:
  HI-MGN-V hybrid  r16 hybrid_e120 (the Shell recipe, 120 epochs) on every example. On EllipseFlow
                   and Wing only the data keys change (DATA_KEYS: the mesh size, the row layout,
                   the batch size, no geometry augmentation or deformed edges), taken from the
                   aarl validation configs (configs/MeshGraphNets_Variational/validation/).
  HI-MGN det       r17 himgn_det (= that recipe with use_vae False), the same way.
  SAR / LDGN       Shell: r17's configs. EllipseFlow / Wing: the upstream examples (dgn4cfd
                   examples/{EllipseFlow,Wing}/train_*.py, SAR examples/{EllipseFlow,Wing}/
                   training_*.py) and the papers (BASELINES below), on the same files.
"""
import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROUND = "r19"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REL = f"configs/MeshGraphNets_Variational/hyperparameter_sweep/{ROUND}"
SWEEP = REPO / "configs/MeshGraphNets_Variational/hyperparameter_sweep"
VALID = REPO / "configs/MeshGraphNets_Variational/validation"
OUT = f"../../output/b300_{ROUND}"
DATA = "../../dataset/probabilistic"

SEEDS = (42, 43, 44)
CARDS = ("0", "1", "2", "3", "4", "5", "6", "7")
CPUS = 120
MODELS = ("hybrid", "himgn_det", "sar", "ldgn")
METHOD = {"hybrid": "mgnv", "himgn_det": "mgnv", "sar": "sar", "ldgn": "ldgn"}

# Two B300 nodes (user 2026-12-11: one node was ~100 h+). Per node: the trained rows in queue
# order (user 2026-12-11: Shell, then EllipseFlow, then Wing; within an example the longest
# first), the hs_* examples it runs (only 135, user 2026-12-11), and its slots per card. The
# first len(CARDS) x per_card rows are dealt to the cards at the start, the rest start in the
# first slot that frees; the inference-only rows run right after their training, in its slot.
# run_node.sh starts an hs_* job only on a card running <= 1 job, so on 135 the sweep waits
# until the Shell rows thin out. 3 per card is the most for Shell MGN-V (~60 GB each, r8's OOM
# at ~260 GB of a B300).
NODES = {
    "135": dict(order=[("shell", "sar"), ("shell", "ldgn"), ("shell", "hybrid"), ("shell", "himgn_det"),
                       ("shell", "local"), ("shell", "global"), ("shell", "kl"), ("shell", "hybrid_e60")],
                hs=("eflow", "wing"), per_card=3),
    # The two longest Shell epoch rows (240 / 360 epochs) moved here (user 2026-12-12): on 135
    # they were the critical path, behind the paper rows; on 136 they start first.
    "136": dict(order=[("shell", "hybrid_e360"), ("shell", "hybrid_e240"),
                       ("eflow", "sar"), ("eflow", "ldgn"), ("eflow", "hybrid"), ("eflow", "himgn_det"),
                       ("wing", "ldgn"), ("wing", "sar"), ("wing", "hybrid"), ("wing", "himgn_det")],
                hs=(), per_card=3),
}

SETS = {
    "shell": dict(train="ex3_shell_buckling.h5", infer="ex3_shell_buckling_infer.h5",
                  what="Shell buckling (ex3; u_x, u_y, u_z of a cylindrical shell)"),
    "eflow": dict(train="ex4_ellipseflow.h5", infer="ex4_ellipseflow_infer.h5", src="ellipseflow",
                  draws=200, output_var=3, cond_var=1, node_types="True", channel="2", label="p",
                  what="EllipseFlow (ex4; u, v, p around an ellipse, Lino et al.)"),
    "wing": dict(train="ex5_wing.h5", infer="ex5_wing_infer.h5", src="wing",
                 draws=3000, output_var=1, cond_var=3, node_types="False", channel="0", label="p",
                 what="Wing (ex5; surface pressure on a 3D wing, Lino et al.)"),
}
CACHE = {"shell": "mgnv_shell_v4096_256", "eflow": "mgnv_eflow_v192_24", "wing": "mgnv_wing_v512_64"}

# ------------------------------------------------------------------ MGN-V
# Keys an example decides (mesh size, row layout, what the outputs are); every other key of
# the Shell recipe is copied as is. Paths are rewritten separately.
DATA_KEYS = {"split_group_attr", "eval_group_attr", "input_var", "output_var", "cond_var",
             "feature_loss_weights", "use_node_types", "plot_feature_idx", "pv_channel",
             "batch_size", "augment_geometry", "use_deformed_edge", "displacement_indices",
             "voronoi_clusters", "hierarchy_cache_keep"}
PATH_KEYS = {"dataset_dir", "infer_dataset", "eval_dataset", "modelpath", "log_file_dir",
             "inference_output_dir", "hierarchy_cache_dir"}
# Inference-side keys of the validation infer configs that stay (the draws, the scoring).
INFER_KEYS = {"inference_samples", "inference_batch_size", "spread_channel", "spread_label",
              "spread_stat", "make_histogram", "show_histogram", "histogram_bins", "save_rollouts"}

KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\s+)(.*)$")


def parse(text):
    """-> (header comment lines, [(key, value) or (None, comment line)] of the body)."""
    lines = text.splitlines()
    n_head = next(i for i, x in enumerate(lines) if x.strip() and not x.startswith("%"))
    body = []
    for x in lines[n_head:]:
        m = KEY_RE.match(x)
        if m:
            body.append((m.group(1), m.group(3).strip()))
        elif x.strip():
            body.append((None, x))
    return lines[:n_head], body


def render(body):
    return "".join(f"{x}\n" if k is None else f"{k:<33}{x}\n" for k, x in body)


def get(body, key):
    vals = [v for k, v in body if k == key]
    return vals[0] if vals else None


def put(body, key, value, after=None):
    """Set key (append after `after`, else at the end, when missing)."""
    for i, (k, _) in enumerate(body):
        if k == key:
            body[i] = (key, str(value))
            return
    at = len(body)
    if after is not None:
        at = next((i + 1 for i, (k, _) in enumerate(body) if k == after), at)
    body.insert(at, (key, str(value)))


def drop(body, key):
    body[:] = [(k, v) for k, v in body if k != key]


def header(lines):
    return "".join(f"% {x}\n" if x else "%\n" for x in lines)


def run_dir(jid):
    return f"{OUT}/{jid}"


def shell_mgnv_src(m, seed, kind):
    if m == "hybrid":
        name = {"train": "r16/config_train_hybrid_e120", "infer": "r16/config_infer_hybrid_e120",
                "fields": "r17/config_infer_fields_hybrid_e120"}[kind]
    else:
        name = {"train": "r17/config_train_himgn_det", "infer": "r17/config_infer_himgn_det",
                "fields": "r17/config_infer_fields_himgn_det"}[kind]
    return SWEEP / f"{name}_s{seed}.txt"


def mgnv_shell(m, seed, kind):
    """r16 / r17's Shell config, run under output/b300_r19/ (every recipe key unchanged)."""
    src = shell_mgnv_src(m, seed, kind)
    head, body = parse(src.read_text(encoding="utf-8"))
    jid = f"shell_{m}_s{seed}"
    run = run_dir(f"fields_{jid}" if kind == "fields" else jid)
    for i, (k, v) in enumerate(body):
        if k == "modelpath":
            body[i] = (k, f"{run_dir(jid)}/model.pth")
        elif k in ("log_file_dir", "inference_output_dir"):
            body[i] = (k, f"{run}/{v.rsplit('/', 1)[1]}")
        elif k == "hierarchy_cache_dir":
            body[i] = (k, f"{OUT}/mscache/{CACHE['shell']}")
    text = render(body)
    assert "b300_r16" not in text and "b300_r17" not in text, (src, text)
    old = [x[2:] if x.startswith("% ") else x[1:] for x in head]
    ds_at = next((i for i, x in enumerate(old) if x.startswith("Dataset")), len(old))
    what = KIND_WHAT[kind]
    label = {"hybrid": "HI-MGN-V hybrid (latent_type hybrid)", "himgn_det": "HI-MGN (deterministic, use_vae False)"}[m]
    h = [f"B300 round 19, job {('fields_' if kind == 'fields' else '') + jid}: {label} on {SETS['shell']['what']},",
         f"seed {seed}. {what}.",
         f"From {src.relative_to(REPO).as_posix()}, every recipe key unchanged; run under",
         "output/b300_r19/; trained on all 210 training geometries (train_ratio default 1.0: no",
         "validation split, so the checkpoint is the last epoch's).",
         f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    old = old[ds_at:]
    at = [i for i, x in enumerate(old) if x == STALE_SPLIT]
    assert len(at) == 1, (src, old)
    old[at[0]] = NEW_SPLIT
    return header(h + old) + text


# The r16 / r17 headers count r16's 180-geometry training split; r19 trains on all 210.
STALE_SPLIT = "split_group: 180 training geometries, 11,520 samples = 1920 steps per epoch at batch 6."
NEW_SPLIT = ("split_group: all 210 train here (train_ratio 1.0), 13,440 samples = 2240 steps per epoch "
             "at batch 6.")
KIND_WHAT = {"train": "Training",
             "infer": "Inference: the QoI spread (u_max draws per geometry; plots.py --k 64)",
             "fields": "Inference: one whole field per scene (save_rollouts; field_scores.py; the rollouts are kept)"}


# ------------------------------------------------------------------ Shell HI-MGN-V ablation / epochs
EPOCH_KEYS = ("training_epochs", "warmup_epochs", "val_interval", "test_interval", "prior_freeze_epoch")


def epochs(*vals):
    return dict(zip(EPOCH_KEYS, vals))


# The Shell rows of HI-MGN-V besides hybrid (user 2026-12-11): the latent-placement and
# regularizer ablation and the epoch table, each = shell_hybrid with one axis changed as r16 /
# r13 had it. shell_variant() checks each against its r16 / r17 config where one exists.
SHELL_VARIANTS = {
    "local": dict(set={"latent_type": "local"}, what="latent_type local (local latent only)"),
    "global": dict(set={"latent_type": "global"}, drop=("latent_ch", "vae_local_mp_layers"),
                   what="latent_type global (one latent vector; no local-latent keys)"),
    "kl": dict(set={"latent_reg": "kl"}, add=(("kl_weight", 10, "latent_reg"),),
               drop=("lambda_mmd", "mmd_bandwidth"),
               what="latent_reg kl, kl_weight 10 (per-sample KL instead of MMD, r13's kl10)"),
    "hybrid_e60": dict(set=epochs(60, 1, 3, 13, 40), what="60 epochs (r16's e60 keys; prior frozen at 40)"),
    "hybrid_e240": dict(set=epochs(240, 5, 10, 50, 160), what="240 epochs (r16's e240 keys; prior frozen at 160)"),
    "hybrid_e360": dict(set=epochs(360, 8, 15, 75, 240), what="360 epochs (r16's e360 keys; prior frozen at 240)"),
}
# Inference only, on shell_hybrid's checkpoint (r17's lanes b / c).
SHELL_INFER = {
    "noprior": dict(kinds=("infer", "fields"), set={"inference_sampler": "normal"},
                    what="the latent drawn from N(0, I) instead of the trained prior (inference_sampler normal)"),
    "post": dict(kinds=("fields",),
                 what="the posterior encoder's field for every held-out FE result (run_node.sh: "
                      "misc/posterior_vs_prior_groups.py --save-fields, then field_scores.py --paired)"),
}


def shell_check_src(v, kind):
    """The r16 / r17 config (no _s<seed>.txt) shell_variant(v, ., kind) must equal but for paths."""
    if v in ("local", "global"):
        return f"r17/config_infer_fields_{v}_e120" if kind == "fields" else f"r16/config_{kind}_{v}_e120"
    if v.startswith("hybrid_e") and kind != "fields":
        return f"r16/config_{kind}_{v}"
    return {("noprior", "infer"): "r17/config_infer_noprior", ("noprior", "fields"): "r17/config_infer_fields_noprior",
            ("post", "fields"): "r17/config_infer_post_hybrid_e120"}.get((v, kind))


# use_checkpointing changes memory and time, no number (r16 set it per job to pack the cards).
def recipe(body):
    return [(k, None if k in PATH_KEYS or k == "use_checkpointing" else x) for k, x in body]


def shell_variant_name(v, seed, kind):
    if v in SHELL_VARIANTS:
        return ("fields_" if kind == "fields" else "") + f"shell_{v}_s{seed}"
    return ("fields_" if v == "noprior" and kind == "fields" else "") + f"{v}_shell_hybrid_s{seed}"


def shell_variant(v, seed, kind):
    """shell_hybrid_s<seed>'s config (train / infer / fields) with one SHELL_VARIANTS axis changed,
    or an inference-only SHELL_INFER row on its checkpoint."""
    base = mgnv_shell("hybrid", seed, kind)
    head, body = parse(base)
    spec = SHELL_VARIANTS.get(v) or SHELL_INFER[v]
    assert v in SHELL_VARIANTS or kind in spec["kinds"], (v, kind)
    for k, val in spec.get("set", {}).items():
        assert v in SHELL_INFER or get(body, k) is not None, (v, kind, k)
        put(body, k, val)
    for k, val, after in spec.get("add", ()):
        assert get(body, after) is not None, (v, kind, after)
        put(body, k, val, after=after)
    for k in spec.get("drop", ()):
        assert get(body, k) is not None, (v, kind, k)
        drop(body, k)
    name = shell_variant_name(v, seed, kind)
    for i, (k, x) in enumerate(body):
        if k == "modelpath" and v in SHELL_VARIANTS:
            body[i] = (k, f"{run_dir(f'shell_{v}_s{seed}')}/model.pth")
        elif k in ("log_file_dir", "inference_output_dir"):
            body[i] = (k, f"{run_dir(name)}/{x.rsplit('/', 1)[1]}")
    text = render(body)
    rest = text.replace(f"{run_dir(f'shell_hybrid_s{seed}')}/model.pth", "") if v in SHELL_INFER else text
    assert f"{OUT}/shell_hybrid_s{seed}/" not in rest and f"{OUT}/fields_shell_hybrid_s{seed}/" not in rest, (v, kind, text)
    src = shell_check_src(v, kind)
    if src:
        src = f"{src}_s{seed}.txt"
        _, ref = parse((SWEEP / src).read_text(encoding="utf-8"))
        assert recipe(body) == recipe(ref), (v, kind, src)
    old = [x[2:] if x.startswith("% ") else x[1:] for x in head]
    base_name = ("fields_" if kind == "fields" else "") + f"shell_hybrid_s{seed}"
    h = [f"B300 round 19, job {name}: HI-MGN-V hybrid on {SETS['shell']['what']},",
         f"seed {seed}, with {spec['what']}.",
         f"{KIND_WHAT[kind]}." if v in SHELL_VARIANTS else
         f"Inference only, on shell_hybrid_s{seed}'s checkpoint (it waits while that trains).",
         f"Everything else = {base_name}, whose header follows"
         + (f"; the same keys as {SWEEP.relative_to(REPO).as_posix()}/{src} but the paths." if src else "."),
         ""]
    return header(h + old[2:]) + text


def mgnv_data(ds, m, seed, kind):
    """The Shell recipe (r16 hybrid_e120 / r17 himgn_det, seed 42's file) with the data keys of
    the aarl validation config of this example."""
    s = SETS[ds]
    recipe_src = shell_mgnv_src(m, 42, kind)   # the Shell train / infer config of the same kind
    _, recipe = parse(recipe_src.read_text(encoding="utf-8"))
    val_src = VALID / s["src"] / f"config_{kind}_{m}_s42.txt"
    vhead, body = parse(val_src.read_text(encoding="utf-8"))
    rkeys = [k for k, _ in recipe if k]
    # Recipe keys: the Shell value, whatever the validation config said.
    for k in rkeys:
        if k in DATA_KEYS or k in PATH_KEYS:
            continue
        if kind == "infer" and k in INFER_KEYS:
            continue
        put(body, k, get(recipe, k))
    if get(body, "use_deformed_edge") == "False":
        drop(body, "displacement_indices")
    # Nothing outside the recipe, the data keys and the inference keys may remain.
    extra = {k for k, _ in body if k} - set(rkeys) - DATA_KEYS - PATH_KEYS - INFER_KEYS
    if kind == "infer":   # build-time keys the Shell inference config does not carry
        for k in extra:
            drop(body, k)
    else:
        assert not extra, (val_src, extra)
    jid = f"{ds}_{m}_s{seed}"
    run = run_dir(jid)
    put(body, "training_seed", seed)
    put(body, "dataset_dir", f"{DATA}/{s['train']}")
    put(body, "infer_dataset", f"{DATA}/{s['infer']}")
    put(body, "modelpath", f"{run}/model.pth")
    put(body, "log_file_dir", f"{run}/{'train' if kind == 'train' else 'infer'}.log")
    put(body, "inference_output_dir", f"{run}/infer")
    if kind == "train" or get(body, "hierarchy_cache_dir") is not None:
        put(body, "hierarchy_cache_dir", f"{OUT}/mscache/{CACHE[ds]}")
    put(body, "hierarchy_cache_keep", "True")
    if kind == "infer":
        put(body, "eval_dataset", f"{DATA}/{s['infer']}")
        put(body, "eval_group_attr", "sim_idx", after="split_group_attr")
        put(body, "inference_samples", s["draws"] if m == "hybrid" else 1)   # det: one field (use_vae False)
        put(body, "save_rollouts", "True")
        put(body, "infer_one_scene_per_group", "True", after="infer_dataset")
    text = render(body)
    assert "aarl_3090" not in text and "dataset/validation" not in text, (val_src, text)
    label = {"hybrid": "HI-MGN-V hybrid (latent_type hybrid)", "himgn_det": "HI-MGN (deterministic, use_vae False)"}[m]
    old = [x[2:] if x.startswith("% ") else x[1:] for x in vhead]
    f_at = next((i for i, x in enumerate(old) if x.startswith("Fields:")), len(old))
    h_at = next((i for i, x in enumerate(old) if x.startswith("Held-out:")), len(old))
    keep = old[f_at:h_at]   # the validation header's row layout and edge notes
    h = [f"B300 round 19, job {jid}: {label} on {s['what']},",
         f"seed {seed}. {'Training' if kind == 'train' else 'Inference (save_rollouts; run_node.sh scores them and keeps them)'}.",
         f"Recipe = {recipe_src.relative_to(REPO).as_posix()} (the Shell recipe: 120 epochs,",
         "prior frozen at 80, test_interval 25, no gradient checkpointing); only the data keys come from",
         f"{val_src.relative_to(REPO).as_posix()} (batch size, voronoi_clusters ~ 12-14",
         "nodes per cluster, row layout, no geometry augmentation or deformed edges).",
         f"Data: dataset/probabilistic/{s['train']}, all of it (train_ratio default 1.0: no validation",
         "split, the checkpoint is the last epoch's); grouped by sim_idx.",
         f"Held-out: dataset/probabilistic/{s['infer']} (every state of every held-out simulation);",
         f"{s['draws']} draws per simulation from its first state (infer_one_scene_per_group), scored against all its states.",
         f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    return header(h + keep) + text


# ------------------------------------------------------------------ HI-MGN-V recipe sweep
# One axis at a time from the hybrid recipe (user 2026-12-11: EllipseFlow and Wing only, behind
# the paper rows; latent_type stays hybrid). e240: r15's 240-epoch epoch keys (prior freeze at
# 2/3). b8: batch 32 -> 8. vx2 / vh: twice / half the Voronoi
# clusters (about 6 / 25 fine nodes per cluster instead of 12-14).
HS_VARIANTS = {
    "e240": dict(set={"training_epochs": 240, "warmup_epochs": 5, "val_interval": 10,
                      "test_interval": 50, "prior_freeze_epoch": 160},
                 what="240 epochs (epoch keys as r15's 240-epoch recipe; prior frozen at 160)"),
    "b8": dict(set={"batch_size": 8}, what="batch_size 8 (4x the optimizer steps per epoch)"),
    "vx2": dict(clusters=2.0, what="twice the Voronoi clusters per level"),
    "vh": dict(clusters=0.5, what="half the Voronoi clusters per level"),
}


def hs_text(ds, var, seed, kind):
    """The {ds}_hybrid_s{seed} config with one axis changed."""
    base = mgnv_data(ds, "hybrid", seed, kind)
    head, body = parse(base)
    v = HS_VARIANTS[var]
    for k, val in v.get("set", {}).items():
        if kind == "infer" and k == "batch_size":
            continue   # the inference batch of the base config
        assert get(body, k) is not None, (var, k)
        put(body, k, val)
    for k in v.get("drop", ()):
        drop(body, k)
    if "clusters" in v:
        cl = [max(2, int(round(int(x) * v["clusters"]))) for x in get(body, "voronoi_clusters").split(",")]
        put(body, "voronoi_clusters", ", ".join(map(str, cl)))
        if get(body, "hierarchy_cache_dir") is not None:
            put(body, "hierarchy_cache_dir", f"{OUT}/mscache/mgnv_{ds}_v{'_'.join(map(str, cl))}")
    old_run, new_run = f"{ds}_hybrid_s{seed}", f"hs_{ds}_{var}_s{seed}"
    text = render(body).replace(f"{OUT}/{old_run}/", f"{OUT}/{new_run}/")
    assert old_run not in text, (var, text)
    old = [x[2:] if x.startswith("% ") else x[1:] for x in head]
    h = [f"B300 round 19, job {new_run}: HI-MGN-V recipe sweep (low priority), {v['what']};",
         f"everything else = {old_run}, whose header follows.", ""]
    return header(h + old[1:]) + text


# ------------------------------------------------------------------ SAR / LDGN
def shell_baseline(m, seed, kind):
    """r17's Shell config (upstream Wing recipe on ex3), run under output/b300_r19/."""
    name = {"train": "config_train", "infer": "config_infer", "fields": "config_infer_fields"}[kind]
    src = SWEEP / f"r17/{name}_{m}_s{seed}.txt"
    head, body = parse(src.read_text(encoding="utf-8"))
    jid = f"shell_{m}_s{seed}"
    for i, (k, v) in enumerate(body):
        if k in ("vae_modelpath", "modelpath", "log_file_dir", "inference_output_dir"):
            body[i] = (k, f"{run_dir(jid)}/{v.rsplit('/', 1)[1]}")
    text = render(body)
    assert "b300_r17" not in text, (src, text)
    what = {"train": "Training", "infer": "Inference: the QoI spread (u_max draws per geometry; plots.py --k 64)",
            "fields": KIND_WHAT["fields"]}[kind]
    h = [f"B300 round 19, job {('fields_' if kind == 'fields' else '') + jid}: {m.upper()} baseline on "
         f"{SETS['shell']['what']}, seed {seed}.",
         f"{what}. From {src.relative_to(REPO).as_posix()} (the upstream Wing recipe on ex3),",
         "every recipe key unchanged; run under output/b300_r19/; trained on all 210 training geometries",
         "(train_ratio default 1.0: no validation split; upstream keeps the last weights too).",
         f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    return header(h) + text


# Upstream recipes. Epoch caps: SAR trains until the LR threshold (max_epochs 1e6 upstream);
# LDGN's scripts cap at their `epochs` (and stop on the LR threshold `stopping` too). One epoch
# here = one random state per training simulation, as upstream (draws_per_epoch 1).
BASELINES = {
    ("sar", "eflow"): dict(   # SAR examples/EllipseFlow/training_{vae,sar}.py; test_sar.ipynb
        graph=dict(pos_dim=2, knn_edges=6, pos_center="4.25, 4.25, 0", pos_scale=4.25,
                   edge_attr_r="0.0352941",   # ScaleEdgeAttr(0.15) in ScaleAttr('pos', 0, 8.5) units
                   target_range_min="-1.8, -1.8, -3", target_range_max="1.8, 1.8, 3",
                   cond_range_min=500, cond_range_max=1000),
        vae=dict(vae_num_layers=2, vae_d_model=128, vae_dropout=0.1, vae_kl_weight="1e-6", vae_noise_std=0.01,
                 vae_batch_size=64, vae_grad_accum=1, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=50, vae_lr_threshold="1e-6", vae_training_epochs=1000000),
        main=dict(sar_num_iters=3, sar_num_cond_layers=4, sar_num_ar_layers=4, sar_num_sampler_layers=4,
                  sar_d_model=128, sar_num_slices=64, sar_num_heads=8, sar_dropout=0.1, sar_noise_std=0.01,
                  sar_sampler_batch_size=4, sar_batch_size=8, sar_grad_accum=4, sar_learningr="1e-3",
                  sar_lr_factor=0.1, sar_lr_patience=20, sar_lr_threshold="1e-5", sar_training_epochs=1000000),
        sample=dict(sample_steps="10, 6, 1")),   # paper Table 1 "10+6+1" (i3-4_4_4, the notebook's checkpoint)
    ("sar", "wing"): dict(   # SAR examples/Wing/training_{vae,sar}.py; paper: a 4-layer VAE for WING
        graph=dict(pos_dim=3, knn_edges=0, pos_center="0, 0, 0", pos_scale=1, edge_attr_r="0.015",
                   target_range_min=-1850, target_range_max=400,
                   cond_range_min="-1, -1, -1", cond_range_max="1, 1, 1"),
        vae=dict(vae_num_layers=4, vae_d_model=128, vae_dropout=0.1, vae_kl_weight="1e-6", vae_noise_std=0.01,
                 vae_batch_size=32, vae_grad_accum=2, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=250, vae_lr_threshold="1e-6", vae_training_epochs=1000000),
        main=dict(sar_num_iters=3, sar_num_cond_layers=8, sar_num_ar_layers=8, sar_num_sampler_layers=8,
                  sar_d_model=128, sar_num_slices=64, sar_num_heads=8, sar_dropout=0.1, sar_noise_std=0.01,
                  sar_sampler_batch_size=4, sar_batch_size=8, sar_grad_accum=4, sar_learningr="1e-3",
                  sar_lr_factor=0.1, sar_lr_patience=100, sar_lr_threshold="1e-5", sar_training_epochs=1000000),
        sample=dict(sample_steps="20, 11, 2")),
    ("ldgn", "eflow"): dict(   # dgn4cfd examples/EllipseFlow/train_{ae,ldgn}.py
        graph=dict(pos_dim=2, knn_edges=6, pos_center="0, 0, 0", pos_scale=1, edge_attr_r="0.15",
                   rel_pos_ratios="1, 2, 4, 8, 16",   # MeshCoarsening rel_pos_scaling 0.15 ... 2.4
                   target_range_min="-1.8, -1.8, -3", target_range_max="1.8, 1.8, 3",
                   cond_range_min=500, cond_range_max=1000,
                   dirichlet_node_types="1, 2", dirichlet_channels="0, 1"),   # AddDirichletMask(3, [0, 1], [2, 4])
        vae=dict(vae_depths="2, 2, 1", vae_fnns_depth=2, vae_fnns_width=126, vae_latent_features=1,
                 vae_aggr="sum", vae_dropout=0.1, vae_norm_latents="False", vae_kl_reg="1e-6",
                 vae_batch_size=32, vae_grad_accum=1, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=50, vae_lr_threshold="1e-8", vae_training_epochs=5000),
        main=dict(ldgn_depths="1, 2, 2", ldgn_fnns_depth=2, ldgn_fnns_width=128, ldgn_aggr="sum",
                  ldgn_dropout=0.1, ldgn_diffusion_steps=1000, ldgn_schedule="linear",
                  ldgn_learnable_variance="True", ldgn_lambda_vlb="1e-3", ldgn_step_sampler="importance",
                  ldgn_batch_size=32, ldgn_grad_accum=1, ldgn_learningr="1e-4", ldgn_lr_factor=0.1,
                  ldgn_lr_patience=50, ldgn_lr_threshold="1e-8", ldgn_training_epochs=5000),
        sample=dict(sample_steps=50, sample_step_schedule="linear")),
    ("ldgn", "wing"): dict(   # dgn4cfd examples/Wing/train_{ae,ldgn}.py
        graph=dict(pos_dim=3, knn_edges=0, pos_center="0, 0, 0", pos_scale=1, edge_attr_r="0.015",
                   rel_pos_ratios="1, 2, 4, 8, 13.3333333, 26.6666667",   # 0.015 ... 0.4
                   target_range_min=-1850, target_range_max=400,
                   cond_range_min="-1, -1, -1", cond_range_max="1, 1, 1",
                   edge_cond_free_stream="True"),   # EdgeCondFreeStream(normals='loc')
        vae=dict(vae_depths="2, 2, 1", vae_fnns_depth=2, vae_fnns_width=126, vae_latent_features=1,
                 vae_aggr="sum", vae_dropout=0.1, vae_norm_latents="True", vae_kl_reg="1e-6",
                 vae_batch_size=32, vae_grad_accum=1, vae_learningr="1e-4", vae_lr_factor=0.1,
                 vae_lr_patience=250, vae_lr_threshold="1e-8", vae_training_epochs=5000),
        main=dict(ldgn_depths="1, 2, 2, 2", ldgn_fnns_depth=2, ldgn_fnns_width=128, ldgn_aggr="sum",
                  ldgn_dropout=0.1, ldgn_diffusion_steps=1000, ldgn_schedule="linear",
                  ldgn_learnable_variance="True", ldgn_lambda_vlb="1e-3", ldgn_step_sampler="importance",
                  ldgn_batch_size=32, ldgn_grad_accum=1, ldgn_learningr="1e-4", ldgn_lr_factor=0.1,
                  ldgn_lr_patience=250, ldgn_lr_threshold="1e-8", ldgn_training_epochs=50000),
        sample=dict(sample_steps=50, sample_step_schedule="linear")),
}
UPSTREAM = {("sar", "eflow"): "SAR examples/EllipseFlow/training_vae.py + training_sar.py (i3-4_4_4)",
            ("sar", "wing"): "SAR examples/Wing/training_vae.py + training_sar.py (i3-8_8_8; VAE 4 layers)",
            ("ldgn", "eflow"): "dgn4cfd examples/EllipseFlow/train_ae.py + train_ldgn.py",
            ("ldgn", "wing"): "dgn4cfd examples/Wing/train_ae.py + train_ldgn.py"}


def baseline_data(ds, m, seed, kind):
    s = SETS[ds]
    rec = BASELINES[(m, ds)]
    jid = f"{ds}_{m}_s{seed}"
    run = run_dir(jid)
    kv = [("model", m), ("mode", "train" if kind == "train" else "inference"), ("gpu_ids", 0),
          ("split_seed", 42), ("split_group_attr", "sim_idx"), ("system_attr", "sim_idx"),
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
        kv += [("training_seed", seed), ("num_workers", 4), ("draws_per_epoch", 1),
               ("val_interval", 10), ("test_interval", 100), ("display_trainset", "True"),
               ("display_testset", "False"), ("viz_num_samples", 8), ("spread_channel", s["channel"]),
               ("spread_label", s["label"]), ("spread_stat", "mag_max"), ("use_checkpointing", "False")]
        kv += list(rec["graph"].items())
        if m == "ldgn":
            kv.append(("grad_clip", "1.0"))   # grad_clip {"epoch": 0, "limit": 1}
        kv += list(rec["vae"].items()) + list(rec["main"].items()) + list(rec["sample"].items())
        kv += [("sample_batch_size", 8), ("resume_training", "True")]
    else:
        kv += [("infer_one_scene_per_group", "True"), ("num_samples", s["draws"]),
               ("sample_scope", "geometry"), ("sample_seed", 0)]
        kv += list(rec["sample"].items())
        kv += [("sample_batch_size", 50), ("eval_dataset", f"{DATA}/{s['infer']}"),
               ("spread_channel", s["channel"]), ("spread_label", s["label"]), ("spread_stat", "mag_max"),
               ("make_histogram", "True"), ("show_histogram", "False"), ("histogram_bins", 30),
               ("save_rollouts", "True")]
    h = [f"B300 round 19, job {jid}: {m.upper()} baseline on {s['what']}, seed {seed}.",
         f"{'Training' if kind == 'train' else 'Inference (save_rollouts; run_node.sh scores them and keeps them)'}.",
         f"Recipe = upstream {UPSTREAM[(m, ds)]}: every hyperparameter,",
         "the transforms (positions, kNN, edge scaling, fixed min/max scaling"
         + (", Dirichlet mask" if "dirichlet_node_types" in rec["graph"] else "")
         + (", EdgeCondFreeStream" if "edge_cond_free_stream" in rec["graph"] else "") + "), the LR plateau stop.",
         f"Data: dataset/probabilistic/{s['train']}, all of it (train_ratio default 1.0; upstream trains on",
         "the whole training file too), one random state per simulation per epoch, as upstream.",
         f"Held-out: dataset/probabilistic/{s['infer']}; {s['draws']} draws per simulation from its first",
         "state (infer_one_scene_per_group; its conditions are the simulation's), scored against all its states.",
         f"Generated by {REL}/make_sweep.py; edit that file, not this one.", ""]
    return header(h) + "".join(f"{k:<33}{v}\n" for k, v in kv)


# ------------------------------------------------------------------ jobs
@dataclass
class Job:
    name: str
    method: str
    train: str   # repo-relative config path or '-'
    infer: str
    setting: str
    card: str = "-"
    note: str = ""
    node: str = "135"


def write(path, text):
    data = text.encode("utf-8")
    if not (path.is_file() and path.read_bytes() == data):
        path.write_bytes(data)


def cfg_rel(name):
    return f"{REL}/{name}"


def config_text(ds, m, seed, kind):
    if m in SHELL_VARIANTS:
        assert ds == "shell", (ds, m)
        return shell_variant(m, seed, kind)
    if ds == "shell":
        return (mgnv_shell if METHOD[m] == "mgnv" else shell_baseline)(m, seed, kind)
    return (mgnv_data if METHOD[m] == "mgnv" else baseline_data)(ds, m, seed, kind)


def build_jobs():
    """Per node, in queue order: its trained rows (the first len(CARDS) x per_card dealt to the
    cards), its hs_* jobs, then the inference-only Shell rows (fields_shell_*, noprior_*,
    fields_noprior_*, post_*; run_node.sh chains each right after the shell_* training it reads)."""
    written = {}
    jobs = []
    for node, spec in NODES.items():
        mine = []
        for ds, m in spec["order"]:
            for seed in SEEDS:
                jid = f"{ds}_{m}_s{seed}"
                tn, inn = f"config_train_{jid}.txt", f"config_infer_{jid}.txt"
                written[tn] = config_text(ds, m, seed, "train")
                written[inn] = config_text(ds, m, seed, "infer")
                note = f"Shell HI-MGN-V, {SHELL_VARIANTS[m]['what']}" if m in SHELL_VARIANTS else ""
                mine.append(Job(jid, METHOD.get(m, "mgnv"), cfg_rel(tn), cfg_rel(inn), f"{ds}_{m}",
                                node=node, note=note))
        # The low-priority recipe sweep: after the paper rows, EllipseFlow (short) before Wing.
        for ds in spec["hs"]:
            for var in HS_VARIANTS:
                for seed in SEEDS:
                    jid = f"hs_{ds}_{var}_s{seed}"
                    tn, inn = f"config_train_{jid}.txt", f"config_infer_{jid}.txt"
                    written[tn] = hs_text(ds, var, seed, "train")
                    written[inn] = hs_text(ds, var, seed, "infer")
                    mine.append(Job(jid, "mgnv", cfg_rel(tn), cfg_rel(inn), f"hs_{ds}_{var}", node=node,
                                    note=f"low priority: only on a card running <= 1 job; {HS_VARIANTS[var]['what']}"))
        for m in [m for ds, m in spec["order"] if ds == "shell"]:
            for seed in SEEDS:
                fid = f"fields_shell_{m}_s{seed}"
                fn = f"config_infer_{fid}.txt"
                written[fn] = config_text("shell", m, seed, "fields")
                mine.append(Job(fid, METHOD.get(m, "mgnv"), "-", cfg_rel(fn), f"fields_shell_{m}", node=node,
                                note=f"runs right after shell_{m}_s{seed}"))
        if ("shell", "hybrid") in spec["order"]:
            for v, sv in SHELL_INFER.items():
                for kind in sv["kinds"]:
                    for seed in SEEDS:
                        name = shell_variant_name(v, seed, kind)
                        fn = f"config_infer_{name}.txt"
                        written[fn] = shell_variant(v, seed, kind)
                        mine.append(Job(name, "mgnv", "-", cfg_rel(fn), name.rsplit("_s", 1)[0], node=node,
                                        note=f"runs right after shell_hybrid_s{seed} (and its fields job); {sv['what']}"))
        # The first len(CARDS) x per_card rows take a card at the start: the least-loaded card that
        # holds no other seed of its setting (a card fault must not take two seeds of one row).
        # The rest of the trained rows start in the first slot that frees.
        load = {c: 0 for c in CARDS}
        rows = mine[:min(len(spec["order"]) * len(SEEDS), len(CARDS) * spec["per_card"])]
        for job in mine[len(rows):len(spec["order"]) * len(SEEDS)]:
            job.note = "; ".join(x for x in ("queued: starts in the first slot that frees", job.note) if x)
        for job in rows:
            taken = {j.card for j in rows if j.card != "-" and j.setting == job.setting}
            c = min((c for c in CARDS if load[c] < spec["per_card"] and c not in taken),
                    key=lambda c: (load[c], c))
            job.card = c
            load[c] += 1
        jobs += mine
    WRITTEN.update(written)
    return jobs, written


def node_slots(jobs, node):
    """GPUS of run_<node>.sh: slot k = the card of the node's job k for the dealt rows, then the
    remaining slots of every card (per_card each), which start in the queue."""
    dealt = [j.card for j in jobs if j.node == node and j.card != "-"]
    extra = [c for k in range(NODES[node]["per_card"]) for c in CARDS if dealt.count(c) <= k]
    return dealt + extra


def threads_per_job(n_slots):
    return max(2, CPUS // n_slots - 4)


def write_jobs(jobs):
    lines = [f"# B300 round 19 ({ROUND}): node job method train_config infer_config. Generated by make_sweep.py.",
             "# Each node runs its own rows (run_135.sh / run_136.sh). Job k of a node starts on slot k",
             "# (its run script's GPUS names the card); train config '-' = inference only on the",
             "# checkpoint the infer config names (it waits while a job of this table trains it).",
             "# fields_*, noprior_* and post_* run right after the shell_* training they read, in its slot.",
             "# Scoring: shell_*, noprior_* spread_metrics.json + ../plots.py --k 64; fields_*, eflow_*, wing_*, hs_*",
             "# ../field_scores.py (post_*: --paired, after misc/posterior_vs_prior_groups.py --save-fields);",
             "# eflow_* also ../qoi_cd.py; all but post_* ../plots.py. A finished job is skipped; rollouts are kept.",
             "# hs_* = the low-priority HI-MGN-V recipe sweep (135 only): a slot starts one only when its card runs <= 1 job."]
    lines += [f"{j.node} {j.name} {j.method} {j.train} {j.infer}" for j in jobs]
    write(HERE / "jobs.txt", "\n".join(lines) + "\n")


WRITTEN = {}   # build_jobs: config name -> text (--plan writes nothing)


def node_data(jobs, node):
    used = set()
    for j in jobs:
        if j.node != node:
            continue
        for cfg in (j.train, j.infer):
            if cfg != "-":
                text = WRITTEN.get(Path(cfg).name) or (REPO / cfg).read_text(encoding="utf-8")
                used |= set(re.findall(r"(ex\d_[a-z_]+\.h5)", text))
    return sorted(used)


def write_run(jobs, node):
    mine = [j for j in jobs if j.node == node]
    dealt = [j for j in mine if j.card != "-"]
    gpus = node_slots(jobs, node)
    per_card = "; ".join(f"{c}: {' + '.join(j.name for j in dealt if j.card == c)}" for c in CARDS)
    what = {"135": "Shell (ex3) x {HI-MGN-V hybrid, HI-MGN det, SAR, LDGN} x 3 seeds, the Shell HI-MGN-V\n"
                   "# ablation (local, global, kl) and 60-epoch rows x 3 seeds, their whole-field /\n"
                   "# prior-free (noprior) / posterior (post) inference + the low-priority HI-MGN-V\n"
                   "# recipe sweep (hs_*, EllipseFlow and Wing)",
            "136": "the Shell (ex3) HI-MGN-V 360- and 240-epoch rows x 3 seeds (+ their whole-field\n"
                   "# inference), then EllipseFlow (ex4), then Wing (ex5) x {HI-MGN-V hybrid, HI-MGN det,\n"
                   "# SAR, LDGN} x 3 seeds"}[node]
    text = f"""\
#!/usr/bin/env bash
# B300 round 19, node {node}: {what}.
# All trained on 100 % of the training files; the other node runs the rest (jobs.txt column 1).
# See run_node.sh (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: {len(mine)} jobs over {len(gpus)} slots ({NODES[node]['per_card']} per card) on GPUs {', '.join(CARDS)}.
# Per card at the start: {per_card}.
# Then, in the slots that free up: the rest of this node's jobs.txt rows in order (skipped when done;
# an inference-only Shell row runs right after its training, in that slot).
# Every generated field is kept (KEEP_ROLLOUTS=1; KEEP_ROLLOUTS=0 deletes them once scored).
# Data on this node (dataset/probabilistic/): {', '.join(node_data(jobs, node))}.
# Each job gets {threads_per_job(len(gpus))} torch threads. MPS is OFF.
# The result: python {REL}/brief.py {node} (the lines to type back).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{threads_per_job(len(gpus))}}}" \\
GPUS="${{GPUS:-{' '.join(gpus)}}}" \\
    bash "$HERE/run_node.sh" {node} "$@"
"""
    write(HERE / f"run_{node}.sh", text)


JOBS_MARK = "## Jobs (generated by make_sweep.py; everything below is rewritten)"


def write_readme(jobs):
    path = HERE / "README.md"
    old = path.read_text(encoding="utf-8") if path.is_file() else ""
    top = old.split(JOBS_MARK)[0].rstrip() + "\n\n" if JOBS_MARK in old else old
    rows = ["| node | # | job | method | card | train | note |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for node in NODES:
        for i, j in enumerate(j for j in jobs if j.node == node):
            rows.append(f"| {node} | {i} | {j.name} | {j.method} | {j.card} | "
                        f"{'-' if j.train == '-' else 'yes'} | {j.note} |")
    write(path, top + JOBS_MARK + "\n\n" + "\n".join(rows) + "\n")


def plan(jobs):
    for node in NODES:
        mine = [j for j in jobs if j.node == node]
        print(f"node {node}: {len(mine)} jobs, {sum(j.card != '-' for j in mine)} dealt, "
              f"{len(node_slots(jobs, node))} slots; data {', '.join(node_data(jobs, node))}")
        for c in CARDS:
            print(f"  card {c}: " + ", ".join(j.name for j in mine if j.card == c))
        print("  queue: " + ", ".join(j.name for j in mine if j.card == "-"))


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
    for node in NODES:
        write_run(jobs, node)
    write_readme(jobs)
    plan(jobs)
    print(f"{len(written)} configs, jobs.txt, {', '.join(f'run_{n}.sh' for n in NODES)}, README.md in {REL}")


if __name__ == "__main__":
    main()
