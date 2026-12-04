#!/usr/bin/env python3
"""Generate B300 round 17 (the user, 2026-12-04: "전부 다 r17로 묶어줘"). Three parts (since 2026-12-04
the paper's numbers that need no figure come from r16/r17; aarl runs seed 42 for the figures):

  1. noprior   the prior ablation on r16's hybrid_e120 s42/43/44 checkpoints: inference only,
               inference_sampler normal (z ~ N(0, I) instead of the learned prior). Compare with
               r16's e120 numbers (65/38/19).
  2. himgn_det the deterministic baseline of Table 1: r16's 120-epoch recipe with use_vae False,
               best_by recon and every VAE / prior key dropped (= aarl_3090 himgn_det), seeds
               42/43/44, plus their ensemble (ensemble.py pools the three seeds' draws per geometry).
  3. sdf_t256 / sdf_t1024
               SDFFlow on the full-resolution DeepJEB (ex1_deepjeb_fullres.h5), unconditional,
               256 vs 1024 latent tokens, seeds 42/43/44 (= configs/SDFFlow/geometry_generation/ex1/
               aarl_tokens/t256|t1024 with the seed and run directory changed). After training:
               424 samples, scored by methods/SDFFlow/scripts/gen_metrics.py (1-NNA / COV / MMD
               against the 424 held-out shapes and the 342 val+test shapes, memorization,
               watertight), and the VAE's held-out reconstruction (config_evaluate_*).

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r17/make_sweep.py           # writes the configs here
    python .../r17/make_sweep.py --plan         # jobs, cards and estimated hours; writes nothing

Lane b (added 2026-12-04 while lane a ran: "r17 16 둘다 돌렸으니 둘다 brief를 돌리면 원하는 값들이
나오게"): the field-level scores (field_scores.py: realism ratio, field W2) of r16's hybrid / global /
local e120 and of r17's noprior / himgn_det, and the SAR / LDGN baselines (training, the 64-draw
spread inference, field scores), seeds 42/43/44 each. Its rows carry a 6th jobs.txt column 'b';
run_135_b.sh starts them beside lane a (LANE=b). A fields_* job runs one draw per scene with
save_rollouts True, scores the fields and deletes the rollout files. fields_sar / fields_ldgn also
keep make_histogram on (since 2026-12-04): their 256 draws per geometry (one per scene) give the
QoI W2 at k = 128 against n - k, the size MGN-V is compared at (their spread inference has 64).

Lane c (added 2026-12-04, beside a and b; 6th jobs.txt column 'c', run_135_c.sh): post_hybrid_e120
s42/43/44, the posterior encoder's fields of r16's hybrid_e120 checkpoints, forward only. Each FE
result of the inference set is encoded and decoded once (methods/MeshGraphNets_Variational/misc/
posterior_vs_prior_groups.py --save-fields: also its QoI split score, the A half encoded against
the B half), then field_scores.py --paired scores the fields and the files are deleted.

Standard library only, any Python 3.8+.

Cards. r16's three 360-epoch runs may still hold cards 0-2 (~86 GB each), so those cards take the
three inference-only noprior jobs. Cards 3-5 run one 1024-token SDFFlow run beside one det seed
each, cards 6 and 7 a 256-token run each; sdf_t256_s44 waits for the first free slot. No card runs
two seeds of one setting at the same time. Edit ORDER and regenerate (--force) to change it.
"""
import argparse
import dataclasses
import re
import sys
from pathlib import Path

ROUND = "r17"
NODE = "135"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REL = f"configs/MeshGraphNets_Variational/hyperparameter_sweep/{ROUND}"
R16 = HERE.parent / "r16"
SDF_TEMPLATES = REPO / "configs/SDFFlow/geometry_generation/ex1/aarl_tokens"
SDF_TEMPLATE_RUN = "../../output/dataset_matrix/geometry_generation/ex1/sdfflow_fullres_t{t}_uncond"

SEEDS = (42, 43, 44)
# setting -> (method, what it is, hours alone on a card: (train, infer), peak GB guess)
# Hours and memory are GUESSES, only for the plan. det: r16's 0.152 h per batch-6 epoch x 120.
# SDFFlow: aarl's t256 ran ~230 s per VAE epoch on a shared 3090; B300 taken ~4x faster, 1500 VAE
# + 250 FM epochs (8 draws each); 1024 tokens taken ~2.5x the 256 cost.
SETTINGS = {
    "noprior": ("mgnv", "prior ablation: r16 hybrid_e120 checkpoint, inference_sampler normal",
                (0.0, 4.0), 40),
    "himgn_det": ("mgnv", "Table 1 baseline: HI-MGN deterministic (use_vae False, best_by recon), 120 epochs",
                  (0.152 * 120, 4.0), 86),
    "sdf_t256": ("sdfflow", "SDFFlow fullres DeepJEB, unconditional, 256 tokens", (36.0, 1.0), 30),
    "sdf_t1024": ("sdfflow", "SDFFlow fullres DeepJEB, unconditional, 1024 tokens", (90.0, 1.5), 70),
}
# (setting, seed, card) in run order = jobs.txt order; card "-" waits for the first free slot.
ORDER = [("noprior", 42, "0"), ("noprior", 43, "1"), ("noprior", 44, "2"),
         ("sdf_t1024", 42, "3"), ("sdf_t1024", 43, "4"), ("sdf_t1024", 44, "5"),
         ("himgn_det", 42, "3"), ("himgn_det", 43, "4"), ("himgn_det", 44, "5"),
         ("sdf_t256", 42, "6"), ("sdf_t256", 43, "7"),
         ("sdf_t256", 44, "-")]
CARDS = ("0", "1", "2", "3", "4", "5", "6", "7")
CPUS = 120
MAX_PER_CARD = 2
CARD_GB = 260 - 86    # r16's e360 may still hold ~86 GB on cards 0-2; planned as if on every card
SHARE = {1: 1.0, 2: 1.5}

# ================================================================ MGN-V bodies
R16_TRAIN = R16 / "config_train_hybrid_e120_s{seed}.txt"
R16_INFER = R16 / "config_infer_hybrid_e120_s{seed}.txt"
DROP_FOR_DET = ("vae_latent_dim", "vae_encoder_mp_layers", "vae_graph_aware", "latent_type", "latent_ch",
                "vae_local_mp_layers", "latent_reg", "recon_loss", "alpha_recon", "lambda_mmd",
                "mmd_bandwidth", "posterior_min_std", "beta_aux", "z_conditioning", "use_conditional_prior",
                "prior_type", "prior_family", "prior_mp_layers", "prior_hidden_dim", "prior_nll_weight",
                "prior_grad_to_encoder", "prior_fm_steps", "prior_fm_solver", "prior_freeze_epoch")
JOBS_MARK = "## Jobs (generated by make_sweep.py; everything below is rewritten)"

# ============================================================ lane b
# The cards r16's 360-epoch runs hold (0-2) take none; 3-7 hold ~10 GB each with low GPU use
# (the user, 2026-12-04), so lane b packs four slots on each.
LANE_B_CARDS = ("3", "4", "5", "6", "7")
LANE_B_PER_CARD = 4
LANE_B_THREADS = 3
AARL_RUN = "../../output/aarl_3090/{job}"
# Field twin of an inference: one draw per scene, whole fields saved, no histogram (SAR / LDGN keep
# theirs on, see baseline_config).
FIELD_SET = {"save_rollouts": "True", "make_histogram": "False",
             "inference_samples": "1", "num_samples": "1", "sample_scope": "scene"}
FIELD_LINE = ("% Field scores: one draw per scene, whole fields saved; field_scores.py scores them, "
              "then they are deleted.")
POST_LINE = ("% Posterior-encoder fields: run_node.sh runs methods/MeshGraphNets_Variational/misc/"
             "posterior_vs_prior_groups.py --save-fields on this config\n% (modelpath, eval_dataset, "
             "split_group_attr; not AI_CAE4ALL_main.py), then field_scores.py --paired; the files are then deleted.")
LANE_C_CARDS = ("5", "6", "7")   # one post_* job each; lane b's cards, forward passes only


def split_text(text):
    head, kv = [], []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        if line.startswith("%"):
            if not kv:
                head.append(line)
            continue
        k, v = line.split(None, 1)
        kv.append([k, v.strip()])
    return head, kv


def field_kv(kv, mgnv, out_dir):
    """kv of an inference -> its field twin writing to out_dir."""
    kv = [list(p) for p in kv]
    have = {k for k, _v in kv}
    for k in FIELD_SET:
        if k in have:
            kv_set(kv, k, FIELD_SET[k])
    for k in (("save_rollouts", "inference_samples") if mgnv else ("save_rollouts", "num_samples", "sample_scope")):
        if k not in have:
            kv_set(kv, k, FIELD_SET[k])
    kv_set(kv, "inference_output_dir", out_dir)
    kv_set(kv, "log_file_dir", f"{out_dir}.log")
    return kv


def mgnv_fields(jid, src_text, src_name, what, sampler=None, line=FIELD_LINE):
    head, kv = split_text(src_text)
    kv = field_kv(kv, True, f"{run_dir(jid)}/infer")
    if sampler:
        kv_set(kv, "inference_sampler", sampler)
    i = next(k for k, line in enumerate(head) if line.startswith("% Dataset:"))
    top = [f"% ex3 B300 round 17 ({ROUND}) lane {'c' if jid.startswith('post_') else 'b'}, job {jid}: {what}",
           line,
           f"% = {src_name} with the run paths moved to output/b300_{ROUND}/{jid}/; the checkpoint is its modelpath.",
           f"% Generated by {REL}/make_sweep.py; edit that file, not this one.", "%"]
    return "\n".join(top + head[i:]) + "\n" + body_text(kv)


def baseline_config(method, seed, kind, fields=False):
    """configs/<SAR|LDGN>/aarl_3090[/fields]/config_<kind>_<m>_s<seed>.txt moved to output/b300_r17/<m>_s<seed>/."""
    name = {"sar": "SAR", "ldgn": "LDGN"}[method]
    sub_dir = REPO / "configs" / name / "aarl_3090"
    src = (sub_dir / "fields" if fields else sub_dir) / f"config_{kind}_{method}_s{seed}.txt"
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    old = AARL_RUN.format(job=f"{method}_s{seed}")
    assert text.count(old) >= 2, src
    text = text.replace(old, run_dir(f"{method}_s{seed}"))
    head, kv = split_text(text)
    if fields:   # 256 draws per geometry: the QoI W2 at k = 128 too (plots.py), beside the field scores
        kv_set(kv, "make_histogram", "True")
    what = (f"{name} baseline, seed {seed}" + (": field scores, make_histogram on" if fields else
            (": training" if kind == "train" else ": 64 draws per inference-set geometry (W2)")))
    top = [f"% ex3 B300 round 17 ({ROUND}) lane b, job {'fields_' if fields else ''}{method}_s{seed}: {what}",
           f"% = configs/{name}/aarl_3090/{'fields/' if fields else ''}{src.name} with the run directory "
           f"output/b300_{ROUND}/{method}_s{seed}/" + (" and make_histogram True." if fields else "."),
           f"% Generated by {REL}/make_sweep.py; edit that file, not this one.",
           "% The source's own header follows (its aarl wording describes the source run)."]
    head = [line for line in head if not line.startswith("% Generated by")]
    return "\n".join(top + head) + "\n" + body_text(kv)


def lane_b_jobs(det_infer_text):
    """[(jid, method, {config name: text}, train name or None, infer name, what)] in run order."""
    out = []
    for m in ("sar", "ldgn"):
        for seed in SEEDS:
            jid = f"{m}_s{seed}"
            t, i = f"config_train_{jid}.txt", f"config_infer_{jid}.txt"
            out.append((jid, m, {t: baseline_config(m, seed, "train"), i: baseline_config(m, seed, "infer")},
                        t, i, f"{m.upper()} baseline: training + 64-draw spread inference; seed {seed}"))
    for setting in ("hybrid_e120", "global_e120", "local_e120", "noprior"):
        for seed in SEEDS:
            jid = f"fields_{setting}_s{seed}"
            src = R16 / f"config_infer_{'hybrid_e120' if setting == 'noprior' else setting}_s{seed}.txt"
            text = mgnv_fields(jid, src.read_text(encoding="utf-8"), f"r16/{src.name}"
                               + (" with inference_sampler normal" if setting == "noprior" else ""),
                               f"field scores of {setting}", "normal" if setting == "noprior" else None)
            out.append((jid, "mgnv", {f"config_infer_{jid}.txt": text}, None, f"config_infer_{jid}.txt",
                        f"field scores: {'r16 ' if setting != 'noprior' else ''}{setting}; seed {seed}"))
    for seed in SEEDS:   # waits for lane a's det training
        jid = f"fields_himgn_det_s{seed}"
        text = mgnv_fields(jid, det_infer_text[seed], f"config_infer_himgn_det_s{seed}.txt",
                           "field scores of himgn_det")
        out.append((jid, "mgnv", {f"config_infer_{jid}.txt": text}, None, f"config_infer_{jid}.txt",
                    f"field scores: himgn_det (waits for lane a's training); seed {seed}"))
    for m in ("sar", "ldgn"):   # wait for lane b's own training
        for seed in SEEDS:
            jid = f"fields_{m}_s{seed}"
            out.append((jid, m, {f"config_infer_{jid}.txt": baseline_config(m, seed, "infer", fields=True)},
                        None, f"config_infer_{jid}.txt", f"field scores: {m.upper()} (waits for {m}_s{seed})"))
    return out


def lane_c_jobs():
    """post_hybrid_e120_s<seed>: the posterior encoder's fields (see the module docstring)."""
    out = []
    for seed in SEEDS:
        jid = f"post_hybrid_e120_s{seed}"
        src = R16 / f"config_infer_hybrid_e120_s{seed}.txt"
        text = mgnv_fields(jid, src.read_text(encoding="utf-8"), f"r16/{src.name}",
                           "posterior encoder fields of hybrid_e120", line=POST_LINE)
        out.append((jid, "mgnv", {f"config_infer_{jid}.txt": text}, None, f"config_infer_{jid}.txt",
                    f"posterior encoder: r16 hybrid_e120, each FE result encoded + decoded once; seed {seed}"))
    return out


def write_run_135_c(jobs_c):
    text = f"""\
#!/usr/bin/env bash
# B300 round 17, lane c (the posterior encoder's fields of r16 hybrid_e120 x3, forward only), node 135,
# beside lanes a and b: see run_node.sh and README.md.
# WRITTEN BY make_sweep.py: {len(jobs_c)} jobs on GPUs {', '.join(LANE_C_CARDS)}, one each. MPS is OFF.
# The result: python {REL}/brief.py (every lane together).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
LANE=c \\
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{LANE_B_THREADS}}}" \\
GPUS="${{GPUS:-{' '.join(LANE_C_CARDS)}}}" \\
    bash "$HERE/run_node.sh" 135 "$@"
"""
    write(HERE / "run_135_c.sh", text)


def lane_b_slots():
    return [c for _k in range(LANE_B_PER_CARD) for c in LANE_B_CARDS]


def write_run_135_b(jobs_b):
    slots = lane_b_slots()
    text = f"""\
#!/usr/bin/env bash
# B300 round 17, lane b (field scores of r16 e120 / noprior / himgn_det, SAR and LDGN x3 with their
# field scores), node 135, beside lane a (run_135.sh): see run_node.sh and README.md.
# WRITTEN BY make_sweep.py: {len(jobs_b)} jobs over {len(slots)} slots on GPUs {', '.join(LANE_B_CARDS)} ({LANE_B_PER_CARD} each),
# the rest queued. fields_himgn_det_* waits for lane a's det training, fields_sar/ldgn_* for lane b's.
# Each job gets {LANE_B_THREADS} torch threads. MPS is OFF.
# The result: python {REL}/brief.py (lane a and b together).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
LANE=b \\
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{LANE_B_THREADS}}}" \\
GPUS="${{GPUS:-{' '.join(slots)}}}" \\
    bash "$HERE/run_node.sh" 135 "$@"
"""
    write(HERE / "run_135_b.sh", text)


def split_config(path):
    """(comment header, [[key, value], ...]) of a flat config."""
    head, kv = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.rstrip()
        if not line.strip():
            continue
        if line.startswith("%"):
            if not kv:
                head.append(line)
            continue
        k, v = line.split(None, 1)
        kv.append([k, v.strip()])
    return head, kv


def body_text(kv):
    return "".join(f"{k:<33}{v}\n" for k, v in kv)


def kv_set(kv, key, value):
    for pair in kv:
        if pair[0] == key:
            pair[1] = str(value)
            return kv
    kv.append([key, str(value)])
    return kv


def run_dir(job):
    return f"../../output/b300_{ROUND}/{job}"


def r16_data_block(path):
    """r16's dataset comment block (the lines from '% Dataset:' on)."""
    head, _ = split_config(path)
    i = next(k for k, line in enumerate(head) if line.startswith("% Dataset:"))
    return "\n".join(head[i:]) + "\n"


def noprior_configs(job):
    src = Path(str(R16_INFER).format(seed=job.seed))
    _, kv = split_config(src)
    kv_set(kv, "log_file_dir", f"{run_dir(job.name)}/infer.log")
    kv_set(kv, "inference_output_dir", f"{run_dir(job.name)}/infer")
    kv_set(kv, "inference_sampler", "normal")
    modelpath = dict(kv)["modelpath"]
    assert "b300_r16/hybrid_e120_s" in modelpath, modelpath
    head = [f"% ex3 B300 round 17 ({ROUND}), job {job.name}: {job.change}",
            "% Prior ablation: inference_sampler normal draws z ~ N(0, I) from this checkpoint.",
            f"% Inference only: r16/{src.name} with the run paths moved to output/b300_{ROUND}/{job.name}/;",
            "% the checkpoint is r16's (modelpath).",
            f"% Generated by {REL}/make_sweep.py; edit that file, not this one.", "%"]
    return None, "\n".join(head) + "\n" + r16_data_block(src) + body_text(kv)


def det_configs(job):
    out = []
    for kind, src in (("train", R16_TRAIN), ("infer", R16_INFER)):
        src = Path(str(src).format(seed=job.seed))
        _, kv = split_config(src)
        kv = [p for p in kv if p[0] not in DROP_FOR_DET]
        run = run_dir(job.name)
        kv_set(kv, "modelpath", f"{run}/model.pth")
        kv_set(kv, "log_file_dir", f"{run}/{kind}.log")
        kv_set(kv, "inference_output_dir", f"{run}/infer")
        kv_set(kv, "best_by", "recon")
        kv_set(kv, "use_vae", "False")
        if kind == "train":
            kv_set(kv, "hierarchy_cache_dir", f"../../output/b300_{ROUND}/mscache/mgnv_v4096_256")
        text = body_text(kv)
        assert "b300_r16" not in text and "prior" not in text and "latent_type" not in text, (job.name, kind)
        head = [f"% ex3 B300 round 17 ({ROUND}), job {job.name}: HI-MGN (deterministic)",
                f"% Role: {job.change}",
                f"% Recipe: r16/{src.name} (the aarl batch-6 recipe at 120 epochs) with use_vae False, best_by recon",
                "% and every VAE / prior key dropped (= aarl_3090 himgn_det).",
                f"% Generated by {REL}/make_sweep.py; edit that file, not this one.",
                f"% Run paths: output/b300_{ROUND}/<job>/; resume_training True." if kind == "train" else
                "% 4 draws per held-out scene, as every MGN-V job; ensemble.py pools the three seeds.", "%"]
        out.append("\n".join(head) + "\n" + r16_data_block(src) + text)
    return tuple(out)


# =============================================================== SDFFlow bodies
def sdf_config(job, kind):
    t = job.setting.split("_t")[1]
    src = SDF_TEMPLATES / f"t{t}" / f"config_{kind}_sdfflow.txt"
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
    old = SDF_TEMPLATE_RUN.format(t=t)
    assert text.count(old) >= 2 if kind != "evaluate" else text.count(old) == 2, (src, kind)
    text = text.replace(old, run_dir(job.name))
    if kind in ("train", "infer"):
        text, n = re.subn(r"(?m)^seed( +)42$", rf"seed\g<1>{job.seed}", text)
        assert n == 1, (src, "seed")
    if kind == "infer":
        text, n = re.subn(r"(?m)^num_samples( +)\d+$", r"num_samples\g<1>424", text)
        assert n == 1, (src, "num_samples")
    head = [f"% B300 round 17 ({ROUND}), job {job.name}: {job.change}.",
            f"% = configs/SDFFlow/geometry_generation/ex1/aarl_tokens/t{t}/{src.name} with "
            + (f"seed {job.seed}, " if kind != "evaluate" else ""),
            f"% the run directory output/b300_{ROUND}/{job.name}/"
            + (" and num_samples 424 (the held-out file's shape count, for scripts/gen_metrics.py)."
               if kind == "infer" else "."),
            f"% Generated by {REL}/make_sweep.py; edit that file, not this one.",
            "% The template's own header follows (its aarl wording describes the template run).", "%"]
    return "\n".join(head) + "\n" + text


# ======================================================================= jobs
@dataclasses.dataclass
class Job:
    name: str
    setting: str
    method: str
    seed: int
    change: str
    card: str
    hours: tuple
    gb: float


def build_jobs():
    listed = sorted((s, seed) for s, seed, _c in ORDER)
    if listed != sorted((s, seed) for s in SETTINGS for seed in SEEDS):
        raise SystemExit("ORDER must list every seed of every setting exactly once")
    jobs = []
    for setting, seed, card in ORDER:
        if card != "-" and card not in CARDS:
            raise SystemExit(f"ORDER: {setting} seed {seed} names card {card}")
        method, what, hours, gb = SETTINGS[setting]
        jobs.append(Job(f"{setting}_s{seed}", setting, method, seed, f"{what}; seed {seed}", card, hours, gb))
    slots = [j for j in jobs if j.card != "-"]
    if jobs[:len(slots)] != slots:
        raise SystemExit("ORDER: queued jobs (card '-') must come after every job that names a card")
    for card in CARDS:
        here = [j for j in slots if j.card == card]
        if not 1 <= len(here) <= MAX_PER_CARD:
            raise SystemExit(f"card {card} holds {len(here)} jobs; ORDER must give every card 1..{MAX_PER_CARD}")
    return jobs


def plan(jobs):
    left = {j.name: list(j.hours) for j in jobs if j.card != "-"}
    by_name = {j.name: j for j in jobs}
    card_of = {j.name: j.card for j in jobs if j.card != "-"}
    start = {k: 0.0 for k in left}
    queue = [j for j in jobs if j.card == "-"]
    out, t = {}, 0.0
    for k, w in left.items():
        if w[0] <= 1e-9:
            out[k] = [0.0, None]
    while left:
        n = {c: sum(card_of[k] == c for k in left) for c in CARDS}
        for c in CARDS:
            gb = sum(by_name[k].gb for k in left if card_of[k] == c)
            if gb > CARD_GB:
                raise SystemExit(f"as planned, card {c} would need ~{gb:.0f} GB at hour {t:.0f}: change ORDER")
        dt = min(next(w for w in work if w > 1e-9) * SHARE[n[card_of[k]]] for k, work in left.items())
        t += dt
        for k in sorted(left):
            work = left[k]
            stage = 0 if work[0] > 1e-9 else 1
            work[stage] -= dt / SHARE[n[card_of[k]]]
            if stage == 0 and work[0] <= 1e-9:
                out[k] = [t, None]
        for k in [k for k, w in left.items() if w[0] <= 1e-9 and w[1] <= 1e-9]:
            out[k][1] = t
            c = card_of[k]
            del left[k]
            if queue:
                q = queue.pop(0)
                left[q.name] = list(q.hours)
                card_of[q.name] = c
                start[q.name] = t
    return out, card_of, start


def check_cards(jobs, card_of, start, ends):
    for a in jobs:
        for b in jobs:
            if (a.name < b.name and a.setting == b.setting and card_of[a.name] == card_of[b.name]
                    and start[a.name] < ends[b.name][1] - 1e-6 and start[b.name] < ends[a.name][1] - 1e-6):
                raise SystemExit(f"as planned, card {card_of[a.name]} would run {a.name} and {b.name} "
                                 "at the same time: change ORDER")


def threads_per_job(n_slots):
    return max(2, CPUS // n_slots - 4)


def write(path, text):
    data = text.encode("utf-8")
    if not (path.is_file() and path.read_bytes() == data):
        path.write_bytes(data)


def write_run_135(jobs):
    slots = [j for j in jobs if j.card != "-"]
    queued = [j.name for j in jobs if j.card == "-"]
    per_card = "; ".join(f"{c}: {' + '.join(j.name for j in slots if j.card == c)}" for c in CARDS)
    text = f"""\
#!/usr/bin/env bash
# B300 round 17 (r16 hybrid_e120 prior ablation, HI-MGN deterministic x3 + ensemble, SDFFlow fullres
# 256 vs 1024 tokens x3), node 135: see run_node.sh (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: {len(jobs)} jobs over {len(slots)} slots on GPUs {', '.join(CARDS)}, the card of job k at position k of GPUS.
# Per card at the start: {per_card}.
# {('Then, in the first slots that free up: ' + ', '.join(queued)) if queued else 'No queue.'}
# Each job gets {threads_per_job(len(slots))} torch threads. MPS is OFF.
# The result: python {REL}/brief.py (two lines to type back).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{threads_per_job(len(slots))}}}" \\
GPUS="${{GPUS:-{' '.join(j.card for j in slots)}}}" \\
    bash "$HERE/run_node.sh" 135 "$@"
"""
    write(HERE / "run_135.sh", text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="print the jobs and estimated hours; write nothing")
    ap.add_argument("--force", action="store_true",
                    help=f"regenerate even though output/b300_{ROUND} exists and a job's config changes")
    args = ap.parse_args()

    jobs = build_jobs()
    ends, card_of, start = plan(jobs)
    check_cards(jobs, card_of, start, ends)
    makespan = max(e for _t, e in ends.values())
    table = ["| # | job | what it is | GPU | est. peak GB | est. training end h | est. end h |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, j in enumerate(jobs, 1):
        t, e = ends[j.name]
        card = card_of[j.name] + (" (queued)" if j.card == "-" else "")
        table.append(f"| {k} | {j.name} | {j.change} | {card} | {j.gb:.0f} | "
                     f"{'-' if j.hours[0] == 0 else f'{t:.0f}'} | {e:.0f} |")
    n_slots = sum(j.card != "-" for j in jobs)
    summary = (f"{len(jobs)} jobs ({len(SETTINGS)} settings x seeds {'/'.join(map(str, SEEDS))}) over {n_slots} "
               f"slots on GPUs {', '.join(CARDS)} (GPUS {' '.join(j.card for j in jobs if j.card != '-')}), the rest "
               f"queued, MPS off. Estimated end: {makespan:.0f} h (GUESSED speeds and peaks, see SETTINGS; "
               f"x{SHARE[2]} while two share a card).")
    if args.plan:
        print(summary)
        print("\n".join(table))
        return 0

    configs, lines, det_infer = {}, [], {}
    for j in jobs:
        tcfg, icfg = f"config_train_{j.name}.txt", f"config_infer_{j.name}.txt"
        if j.setting == "noprior":
            _, configs[HERE / icfg] = noprior_configs(j)
            tcfg = None
        elif j.setting == "himgn_det":
            configs[HERE / tcfg], configs[HERE / icfg] = det_configs(j)
            det_infer[j.seed] = configs[HERE / icfg]
        else:
            configs[HERE / tcfg] = sdf_config(j, "train")
            configs[HERE / icfg] = sdf_config(j, "infer")
            configs[HERE / f"config_evaluate_{j.name}.txt"] = sdf_config(j, "evaluate")
        lines.append(f"{NODE} {j.name} {j.method} {f'{REL}/{tcfg}' if tcfg else '-'} {REL}/{icfg}")
    jobs_b = lane_b_jobs(det_infer)
    for jid, m, texts, tcfg, icfg, _what in jobs_b:
        for name, text in texts.items():
            configs[HERE / name] = text
        lines.append(f"{NODE} {jid} {m} {f'{REL}/{tcfg}' if tcfg else '-'} {REL}/{icfg} b")
    jobs_c = lane_c_jobs()
    for jid, m, texts, tcfg, icfg, _what in jobs_c:
        for name, text in texts.items():
            configs[HERE / name] = text
        lines.append(f"{NODE} {jid} {m} - {REL}/{icfg} c")
    stale = [p for p in HERE.glob("config_*.txt") if p not in configs]
    changed = [p for p, text in configs.items() if p.is_file() and p.read_bytes() != text.encode("utf-8")]
    if (stale or changed) and (REPO / "output" / f"b300_{ROUND}").exists() and not args.force:
        raise SystemExit(f"output/b300_{ROUND} exists (the sweep may be running) and this would "
                         + ", ".join(f"{'remove' if p in stale else 'change'} {p.name}" for p in stale + changed)
                         + "; --force to regenerate anyway")
    for p in stale:
        p.unlink()
    for p, text in configs.items():
        write(p, text)
    write(HERE / "jobs.txt",
          f"# B300 round 17 ({ROUND}): node job method train_config infer_config. Generated by make_sweep.py.\n"
          "# Job k starts on slot k (run_135.sh's GPUS names its card); train config '-' = inference only on\n"
          "# the checkpoint the infer config names. sdfflow jobs also run config_evaluate_<job>.txt and\n"
          "# methods/SDFFlow/scripts/gen_metrics.py after sampling. A 6th column names the lane (b:\n"
          "# run_135_b.sh, LANE=b; c: run_135_c.sh, LANE=c); a fields_* job scores whole fields (field_scores.py),\n"
          "# then deletes them; a post_* job writes the posterior encoder's fields with\n"
          "# misc/posterior_vs_prior_groups.py --save-fields and scores them with field_scores.py --paired.\n"
          + "\n".join(lines) + "\n")
    write_run_135(jobs)
    write_run_135_b(jobs_b)
    write_run_135_c(jobs_c)
    readme = HERE / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    if JOBS_MARK in text:
        text = text[:text.index(JOBS_MARK)]
    slots_b = lane_b_slots()
    table_b = ["| # | job | what it is | GPU |", "| --- | --- | --- | --- |"]
    for k, (jid, _m, _t, _tc, _ic, what) in enumerate(jobs_b, len(jobs) + 1):
        pos = k - len(jobs) - 1
        table_b.append(f"| {k} | {jid} | {what} | {slots_b[pos] if pos < len(slots_b) else '(queued)'} |")
    summary_b = (f"Lane b (run_135_b.sh): {len(jobs_b)} jobs over {len(slots_b)} slots, {LANE_B_PER_CARD} on each of "
                 f"GPUs {', '.join(LANE_B_CARDS)}, the rest queued; {LANE_B_THREADS} threads per job. "
                 "SAR / LDGN train until their LR threshold (hours unknown).")
    table_c = ["| # | job | what it is | GPU |", "| --- | --- | --- | --- |"]
    for k, (jid, _m, _t, _tc, _ic, what) in enumerate(jobs_c):
        table_c.append(f"| {len(jobs) + len(jobs_b) + k + 1} | {jid} | {what} | {LANE_C_CARDS[k]} |")
    summary_c = (f"Lane c (run_135_c.sh): {len(jobs_c)} jobs, one on each of GPUs {', '.join(LANE_C_CARDS)}; "
                 "forward passes only.")
    write(readme, text + JOBS_MARK + "\n\n" + summary + "\n\n" + "\n".join(table) + "\n\n"
          + summary_b + "\n\n" + "\n".join(table_b) + "\n\n" + summary_c + "\n\n" + "\n".join(table_c) + "\n")
    print(summary)
    print(f"wrote {HERE} ({len(jobs)} + {len(jobs_b)} lane-b + {len(jobs_c)} lane-c jobs, run_135.sh, "
          f"run_135_b.sh, run_135_c.sh; "
          f"{len(changed)} config(s) changed, {len(stale)} removed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
