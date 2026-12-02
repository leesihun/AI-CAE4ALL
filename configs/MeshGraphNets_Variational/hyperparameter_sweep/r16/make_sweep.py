#!/usr/bin/env python3
"""Generate B300 round 16: the aarl 3090 paper recipe (batch 6) on B300, to decide two things for
the paper runs on aarl before aarl spends its weeks on them (the user, 2026-12-02):

  1. the epoch budget: hybrid at 60 / 120 / 240 / 360 epochs, seeds 42/43/44. aarl runs 120
     (configs/MeshGraphNets_Variational/aarl_3090/, hybrid_base); 240 is its e240 variant.
  2. a preview of the paper's Table 2 (where the latent sits): hybrid / global / local at 120
     epochs, seeds 42/43/44. hybrid_e120 is shared with 1.

All 18 run here, seed 42 of 120 and 240 included: aarl's hybrid_base_s42 / hybrid_base_e240_s42
were taken off aarl (the user, 2026-12-02: aarl is the crowded one).

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/r16/make_sweep.py           # writes the configs here
    python .../r16/make_sweep.py --plan         # jobs, cards and estimated hours; writes nothing

Standard library only, any Python 3.8+.

The recipe is aarl_3090/config_train_hybrid_base_s42.txt key for key (r15's base with batch 16 ->
6, use_parallel_stats True, every epoch-denominated key scaled with training_epochs) except two
keys that change no number: use_checkpointing False (B300 has the memory; the 3090 needs it on)
and hierarchy_cache_build_workers 48 (aarl: 16). Batch 6 = 1920 optimizer steps per epoch of the
11,520 training samples, so 120 epochs = 230,400 updates (r15's base: 240 x 720 = 172,800).

Epoch keys per budget E (r15's 240-epoch values x E/240, half up, at least 1; prior freeze at 2/3):
  E    warmup  val_interval  test_interval  prior_freeze_epoch
  60      1         3             13               40
  120     3         5             25               80      (= aarl hybrid_base)
  240     5        10             50              160      (= aarl hybrid_base_e240, r15)
  360     8        15             75              240

Cards. All 18 jobs start at once, no queue, MPS off; no card holds two seeds of one setting.
Cards 0-5 run two jobs each without gradient checkpointing (2 x ~86 GB guessed < 260): the
240-epoch runs beside the 60-epoch runs (alone from ~14 h on; the user, 12-02: give e240 the
least-shared cards), the 360-epoch runs beside one 120-epoch run each. Cards 6 and 7 run three 120-epoch jobs each (hybrid/global/local), with
checkpointing. Edit ORDER and regenerate (--force) to change it.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

ROUND = "r16"
NODE = "135"

# ================================================================== the sweep
EPOCHS = (60, 120, 240, 360)
REF_EP = 240   # the epoch keys below are r15's values at 240 epochs
EPOCH_KEYS = {"warmup_epochs": 5, "val_interval": 10, "test_interval": 50}
SEEDS = (42, 43, 44)
TABLE2_EP = 120
# setting -> (latent_type, epochs, what it is). brief.py prints them in this order.
SETTINGS = {f"hybrid_e{e}": ("hybrid", e, f"epoch budget: hybrid at {e} epochs"
                             + (" (= aarl hybrid_base; also Table 2's hybrid)" if e == TABLE2_EP else
                                " (= aarl hybrid_base_e240)" if e == 240 else ""))
            for e in EPOCHS}
SETTINGS[f"global_e{TABLE2_EP}"] = ("global", TABLE2_EP, f"Table 2 preview: global latent at {TABLE2_EP} epochs "
                                                         "(= aarl global_base)")
SETTINGS[f"local_e{TABLE2_EP}"] = ("local", TABLE2_EP, f"Table 2 preview: local latent at {TABLE2_EP} epochs "
                                                       "(= aarl local_base)")
# (setting, seed, card) in run order = jobs.txt order. The first len(SLOTS) jobs start at once,
# job k on the card named here; a job with card "-" waits for the first slot that frees up.
ORDER = [("hybrid_e360", 42, "0"), ("hybrid_e360", 43, "1"), ("hybrid_e360", 44, "2"),
         ("hybrid_e240", 42, "3"), ("hybrid_e240", 43, "4"), ("hybrid_e240", 44, "5"),
         ("hybrid_e120", 43, "6"), ("hybrid_e120", 44, "7"),
         ("hybrid_e60", 43, "3"), ("hybrid_e60", 44, "4"), ("hybrid_e60", 42, "5"),
         ("hybrid_e120", 42, "0"), ("global_e120", 42, "1"), ("local_e120", 42, "2"),
         ("global_e120", 43, "6"), ("global_e120", 44, "7"),
         ("local_e120", 43, "6"), ("local_e120", 44, "7")]
EXCLUDE = set()   # (setting, seed) pairs left out of this round
CARDS = ("0", "1", "2", "3", "4", "5", "6", "7")
CPUS = 120                 # of 128: torch threads + 4 DataLoader workers per job
MAX_PER_CARD = 3

DISPLAY = {"hybrid": "HI-MGN-hybrid (latent_type hybrid)", "local": "HI-MGNflow (latent_type local)",
           "global": "HI-MGN-V (latent_type global)"}
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REL = f"configs/MeshGraphNets_Variational/hyperparameter_sweep/{ROUND}"

# Memory, a GUESS: r15's model (17.1 GB per 100k nodes without checkpointing, 1.15M nodes in the worst
# batch of 16) scaled to the worst batch of 6, taken as 500k nodes (a few large geometries together):
# ~87 GB per job, two per card ~175 of 288. A card that starts with three jobs runs all three with
# gradient checkpointing (CKPT_MEM of the peak, r15's guess); it changes no number, only memory and time.
WORST_NODES_B6 = 500e3
GB_PER_100K = 17.1
CKPT_MEM = 0.3
CARD_GB = 260

# Hours, ONLY for the plan (GUESSES). r15's 0.117 h per batch-16 epoch alone, x1.3 for 1920 steps
# of 6 instead of 720 of 16 (the same samples in smaller kernels); two jobs on a card each x1.5.
EP_H = 0.117 * 1.3
SHARE = {1: 1.0, 2: 1.5, 3: 2.1}   # r14's
CKPT_SLOWDOWN = 1.52
INFER_H = 4.0              # 4096 scenes x 4 draws, alone on a card (r15)


def epoch_keys(ep):
    out = {k: max(1, int(v * ep / REF_EP + 0.5)) for k, v in EPOCH_KEYS.items()}
    out["prior_freeze_epoch"] = ep * 2 // 3
    return out


def peak_gb(ckpt=False):
    gb = GB_PER_100K * WORST_NODES_B6 / 1e5 + 1.0
    return gb * CKPT_MEM + 1.0 if ckpt else gb


# =========================================================== config bodies
# aarl_3090/config_train_hybrid_base_s42.txt, key for key (its epoch keys are set per job).
BASE_TEXT = """\
model                            meshgraphnets-v
mode                             train
gpu_ids                          0
parallel_mode                    ddp
split_seed                       42
split_group_attr                 split_group
dataset_dir                      ../../dataset/probabilistic/ex3_shell_buckling.h5
infer_dataset                    ../../dataset/probabilistic/ex3_shell_buckling_infer.h5
modelpath                        -
log_file_dir                     -
inference_output_dir             -
infer_timesteps                  1
input_var                        3
output_var                       3
cond_var                         2
feature_loss_weights             1, 1, 1
use_node_types                   True
positional_features              4
time_integration                 ar_ot
training_epochs                  120
batch_size                       6
learningr                        0.0001
weight_decay                     0.0001
warmup_epochs                    3
num_workers                      4
prefetch_factor                  2
grad_accum_steps                 1
augment_geometry                 True
std_noise                        0.0
use_amp                          True
use_checkpointing                False
use_compile                      True
use_ema                          True
ema_decay                        0.99
use_parallel_stats               True
val_interval                     5
test_interval                    25
test_batch_idx                   0, 1
plot_feature_idx                 2
display_trainset                 True
display_testset                  True
write_preprocessing              False
use_world_edges                  False
use_multiscale                   True
edge_var                         8
latent_dim                       128
message_passing_num              28
use_deformed_edge                True
displacement_indices             0, 1, 2
coarsening_type                  voronoi_seedmean
multiscale_levels                2
voronoi_clusters                 4096, 256
mp_per_level                     4, 6, 8, 6, 4
hierarchy_variants               2
hierarchy_seed                   42
hierarchy_cache_keep             False
hierarchy_cache_dir              -
hierarchy_cache_build_workers    48
training_seed                    42
best_by                          crps
inference_samples                16
inference_batch_size             16
use_vae                          True
vae_latent_dim                   32
vae_encoder_mp_layers            3
vae_graph_aware                  True
latent_type                      hybrid
latent_ch                        4
vae_local_mp_layers              2
latent_reg                       mmd
recon_loss                       mse
alpha_recon                      1000
lambda_mmd                       1
mmd_bandwidth                    median
posterior_min_std                0.05
beta_aux                         10
z_conditioning                   adaln
use_conditional_prior            True
prior_type                       gnn_e2e
prior_family                     fm
prior_mp_layers                  3
prior_hidden_dim                 128
prior_nll_weight                 1
prior_grad_to_encoder            0.0
prior_fm_steps                   30
prior_fm_solver                  heun
prior_freeze_epoch               80
"""
EVAL_GROUP = "shape_idx"
EVAL = [
    ("eval_dataset", "../../dataset/probabilistic/ex3_shell_buckling_infer.h5"),
    ("spread_channel", "0, 1, 2"),
    ("spread_label", "u"),
    ("spread_stat", "mag_max"),
    ("make_histogram", "True"),
    ("show_histogram", "False"),
    ("histogram_bins", "30"),
    ("save_rollouts", "False"),
]
SAMPLES, INFER_BATCH = 4, 4  # draws per held-out scene; 256 scenes per geometry -> 1024 draws (r15)
JOBS_MARK = "## Jobs (generated by make_sweep.py; everything below is rewritten)"


class Body:
    """An ordered flat `key value` config body."""

    def __init__(self, pairs):
        self.kv = [[k, v] for k, v in pairs]

    def keys(self):
        return [k for k, _ in self.kv]

    def set(self, key, value, after=None):
        for pair in self.kv:
            if pair[0] == key:
                pair[1] = str(value)
                return self
        if after is None:
            self.kv.append([key, str(value)])
        else:
            self.kv.insert(self.keys().index(after) + 1, [key, str(value)])
        return self

    def drop(self, *keys):
        self.kv = [p for p in self.kv if p[0] not in keys]
        return self

    def text(self):
        return "".join(f"{k:<33}{v}\n" for k, v in self.kv)


BASE = [tuple(line.split(None, 1)) for line in BASE_TEXT.splitlines()]


def run_dir(job):
    return f"../../output/b300_{ROUND}/{job}"


@dataclasses.dataclass
class Job:
    name: str
    setting: str
    lt: str
    ep: int
    seed: int
    change: str
    card: str      # "-" = the first slot that frees up
    ckpt: bool = False


def train_body(job):
    b, run = Body(BASE), run_dir(job.name)
    b.set("modelpath", f"{run}/model.pth").set("log_file_dir", f"{run}/train.log")
    b.set("inference_output_dir", f"{run}/infer")
    b.set("hierarchy_cache_dir", f"../../output/b300_{ROUND}/mscache/mgnv_v4096_256")
    b.set("training_epochs", job.ep)
    for k, v in epoch_keys(job.ep).items():
        b.set(k, v)
    b.set("training_seed", job.seed).set("latent_type", job.lt)
    b.set("use_checkpointing", job.ckpt)
    if job.lt == "global":   # no coarse-level latent: these two keys would be ignored
        b.drop("latent_ch", "vae_local_mp_layers")
    b.set("resume_training", "True")
    return b


def infer_body(job):
    b = train_body(job)
    b.set("mode", "inference").set("log_file_dir", f"{run_dir(job.name)}/infer.log").set("batch_size", 8)
    b.drop("hierarchy_cache_dir", "hierarchy_cache_build_workers", "resume_training")
    b.set("eval_group_attr", EVAL_GROUP, after="split_group_attr")
    b.set("inference_samples", SAMPLES).set("inference_batch_size", INFER_BATCH)
    for k, v in EVAL:
        b.set(k, v)
    return b


# ======================================================================= jobs
def build_jobs():
    listed = sorted((s, seed) for s, seed, _card in ORDER)
    if listed != sorted({(s, seed) for s in SETTINGS for seed in SEEDS} - EXCLUDE):
        raise SystemExit("ORDER must list every seed of every setting, minus EXCLUDE, exactly once")
    jobs = []
    for setting, seed, card in ORDER:
        if card != "-" and card not in CARDS:
            raise SystemExit(f"ORDER: {setting} seed {seed} names card {card}, not one of {', '.join(CARDS)}")
        lt, ep, what = SETTINGS[setting]
        jobs.append(Job(f"{setting}_s{seed}", setting, lt, ep, seed, f"{what}; seed {seed}", card))
    slots = [j for j in jobs if j.card != "-"]
    if jobs[:len(slots)] != slots:
        raise SystemExit("ORDER: the queued jobs (card '-') must come after every job that names a card")
    for card in CARDS:
        here = [j for j in slots if j.card == card]
        if not 1 <= len(here) <= MAX_PER_CARD:
            raise SystemExit(f"card {card} holds {len(here)} jobs; ORDER must give every card 1..{MAX_PER_CARD}")
        for j in here:
            j.ckpt = len(here) >= 3 or peak_gb() * len(here) > CARD_GB   # 3 x 86 = 258: too close to call
    return jobs


def train_hours(job):
    return EP_H * job.ep * (CKPT_SLOWDOWN if job.ckpt else 1.0)


def plan(jobs):
    """Simulate the queue: every slot job starts at 0; with n jobs on a card each runs SHARE[n]
    times slower; a freed slot takes the next queued job. Returns ({job: (train end, infer end)},
    {job: card it ran on}, {job: start})."""
    left = {j.name: [train_hours(j), INFER_H] for j in jobs if j.card != "-"}
    by_name = {j.name: j for j in jobs}
    card_of = {j.name: j.card for j in jobs if j.card != "-"}
    start = {k: 0.0 for k in left}
    queue = [j for j in jobs if j.card == "-"]
    out, t = {}, 0.0
    while left:
        n = {c: sum(card_of[k] == c for k in left) for c in CARDS}
        for c in CARDS:
            gb = sum(peak_gb(by_name[k].ckpt) for k in left if card_of[k] == c)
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
                left[q.name] = [train_hours(q), INFER_H]
                card_of[q.name] = c
                start[q.name] = t
    return out, card_of, start


def check_queued_cards(jobs, card_of, start, ends):
    """No card runs two seeds of one setting AT THE SAME TIME (one card fault would take both,
    round 13). One after the other on a card is allowed: a queued job lands where a slot frees up."""
    for a in jobs:
        for b in jobs:
            if (a.name < b.name and a.setting == b.setting and card_of[a.name] == card_of[b.name]
                    and start[a.name] < ends[b.name][1] - 1e-6 and start[b.name] < ends[a.name][1] - 1e-6):
                raise SystemExit(f"as planned, card {card_of[a.name]} would run {a.name} and {b.name} "
                                 "at the same time: change ORDER")


def threads_per_job(n_slots):
    return max(2, CPUS // n_slots - 4)


def write(path, text):
    """LF, no BOM; an unchanged file keeps its mtime (run_node.sh compares them)."""
    data = text.encode("utf-8")
    if not (path.is_file() and path.read_bytes() == data):
        path.write_bytes(data)


def write_run_135(jobs):
    slots = [j for j in jobs if j.card != "-"]
    queued = [j.name for j in jobs if j.card == "-"]
    per_card = "; ".join(f"{c}: {' + '.join(j.name for j in slots if j.card == c)}" for c in CARDS)
    text = f"""\
#!/usr/bin/env bash
# B300 round 16 (the aarl 3090 recipe, batch 6: the epoch budget 60/120/240/360 for hybrid and a
# Table 2 preview, hybrid/global/local at 120 epochs; three seeds each), node 135: see run_node.sh
# (order of work, overrides) and README.md (the jobs).
# WRITTEN BY make_sweep.py: {len(jobs)} jobs over {len(slots)} slots on GPUs {', '.join(CARDS)}, the card of job k at position k of GPUS.
# Per card at the start: {per_card}.
# {('Then, in the first slots that free up: ' + ', '.join(queued)) if queued else 'No queue: every job starts at once.'}
# Each job gets {threads_per_job(len(slots))} torch threads + 4 DataLoader workers. MPS is OFF (MPS=0 is not an override).
# The result: python {REL}/brief.py (two lines to type back).
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
MPS=0 \\
THREADS_PER_JOB="${{THREADS_PER_JOB:-{threads_per_job(len(slots))}}}" \\
GPUS="${{GPUS:-{' '.join(j.card for j in slots)}}}" \\
    bash "$HERE/run_node.sh" 135 "$@"
"""
    write(HERE / "run_135.sh", text)


DATA = """\
% Dataset: shell buckling, 210 geometries x 64 imperfection draws (ex3_shell_buckling.h5); split_group_attr
% split_group: 180 training geometries, 11,520 samples = 1920 steps per epoch at batch 6.
% Held-out file ex3_shell_buckling_infer.h5 = 16 unseen geometries x 256 draws (shape_idx 150-157 and
% 200-207); scored per geometry (eval_group_attr shape_idx).
% Fields: input [0:3] x,y,z | output [3:6] ux,uy,uz | conditioner [6:8] thickness, delta | [8] node type.
"""


def header(job, kind):
    lines = [f"% ex3 B300 round 16 ({ROUND}), job {job.name}: {DISPLAY[job.lt]}",
             f"% Role: {job.change}",
             "% Recipe: aarl_3090/config_train_hybrid_base_s42.txt (batch 6) with use_checkpointing False and",
             f"% hierarchy_cache_build_workers 48; epoch keys scaled to {job.ep} epochs.",
             f"% Generated by {REL}/make_sweep.py; edit that file, not this one.",
             f"% Run paths: output/b300_{ROUND}/<job>/; one shared hierarchy cache; resume_training True."
             if kind == "train" else
             "% 4 draws per held-out scene = 1024 per geometry against its 256 FE results (spread_metrics.json)."]
    return "\n".join(lines) + "\n%\n" + DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="print the jobs and estimated hours; write nothing")
    ap.add_argument("--force", action="store_true",
                    help=f"regenerate even though output/b300_{ROUND} exists and a job's config changes")
    args = ap.parse_args()

    jobs = build_jobs()
    ends, card_of, start = plan(jobs)
    check_queued_cards(jobs, card_of, start, ends)
    makespan = max(e for _t, e in ends.values())
    table = ["| # | job | what it is | GPU | epochs | checkpointing | est. peak GB | est. training end h | est. end h |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, j in enumerate(jobs, 1):
        t, e = ends[j.name]
        card = card_of[j.name] + (" (queued)" if j.card == "-" else "")
        table.append(f"| {k} | {j.name} | {j.change} | {card} | {j.ep} | {'on' if j.ckpt else 'off'} | "
                     f"{peak_gb(j.ckpt):.0f} | {t:.0f} | {e:.0f} |")
    n_slots = sum(j.card != "-" for j in jobs)
    ckpt = "gradient checkpointing on " + ", ".join(j.name for j in jobs if j.ckpt) if any(
        j.ckpt for j in jobs) else "no gradient checkpointing"
    left_out = (", minus " + ", ".join(f"{s}_s{seed}" for s, seed in sorted(EXCLUDE))) if EXCLUDE else ""
    summary = (f"{len(jobs)} trainings ({len(SETTINGS)} settings x seeds {'/'.join(map(str, SEEDS))}{left_out}) over "
               f"{n_slots} slots on GPUs {', '.join(CARDS)} (GPUS {' '.join(j.card for j in jobs if j.card != '-')}), "
               f"{'all at once' if n_slots == len(jobs) else 'the rest queued'}, MPS off, {ckpt}. "
               f"Estimated end of the last inference: {makespan:.0f} h (GUESSED speeds: {EP_H:.3f} h per "
               f"batch-6 epoch alone on a card, x{CKPT_SLOWDOWN} with checkpointing, x{SHARE[2]} / x{SHARE[3]} "
               f"while two / three share it, {INFER_H:.0f} h of inference per job; peaks guessed at "
               f"{peak_gb():.0f} GB per job, {peak_gb(True):.0f} with checkpointing).")
    if args.plan:
        print(summary)
        print("\n".join(table))
        return 0

    out = HERE
    configs, lines = {}, []
    for j in jobs:
        configs[out / f"config_train_{j.name}.txt"] = header(j, "train") + train_body(j).text()
        configs[out / f"config_infer_{j.name}.txt"] = header(j, "infer") + infer_body(j).text()
        lines.append(f"{NODE} {j.name} mgnv {REL}/config_train_{j.name}.txt {REL}/config_infer_{j.name}.txt")
    stale = [p for p in out.glob("config_*.txt") if p not in configs]
    changed = [p for p, text in configs.items() if p.is_file() and p.read_bytes() != text.encode("utf-8")]
    if (stale or changed) and (REPO / "output" / f"b300_{ROUND}").exists() and not args.force:
        raise SystemExit(f"output/b300_{ROUND} exists (the sweep may be running) and this would "
                         + ", ".join(f"{'remove' if p in stale else 'change'} {p.name}" for p in stale + changed)
                         + "; --force to regenerate anyway")
    for p in stale:
        p.unlink()
    for p, text in configs.items():
        write(p, text)
    write(out / "jobs.txt",
          f"# B300 round 16 ({ROUND}): node job method train_config infer_config. Generated by make_sweep.py.\n"
          "# Job k starts on slot k (run_135.sh's GPUS names its card); every job has a slot, so all start\n"
          "# at once.\n"
          + "\n".join(lines) + "\n")
    write_run_135(jobs)
    readme = out / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
    if JOBS_MARK in text:
        text = text[:text.index(JOBS_MARK)]
    write(readme, text + JOBS_MARK + "\n\n" + summary + "\n\n" + "\n".join(table) + "\n")
    print(summary)
    print(f"wrote {out} ({len(jobs)} jobs, run_135.sh; {len(changed)} config(s) changed, {len(stale)} removed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
