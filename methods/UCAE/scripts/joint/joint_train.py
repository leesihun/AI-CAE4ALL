"""Reconstruction training of the encoder-decoder on the training data of Ariadne (see joint_data.py).

Every step holds the same number of samples of every data type (grid2d, grid3d, mesh2d, surface3d, volume3d), so the five
types have equal weight as in Ariadne. Encoder-decoder only (no processor), nearest-token read.

  python joint_train.py --root <folder or pack> --out runs/joint_a --steps 300000

Writes args.json, env.json and code/ (what was run on what), log.txt, ckpt.pt every 2,000 steps (a second start resumes),
model_<step>.pt every --keep_every steps, model.pt (last; the average of the weights if --ema), val_<step>.json and
val_<step>_off50.json (half of the nodes hidden).
"""
import argparse
import json
import copy
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

import joint_data as J
import joint_store
import recipe
from joint_eval import device, evaluate, make_model, save
from joint_model import CODE_B, CODE_N


def coarse_inputs(b, p, lo=2e-3, hi=0.5):
    """Input values as a storage codec returns them; the targets stay exact. With probability p a sample gets a step (units of s, log-uniform
    in [lo, hi]). Half of these samples: values on the lattice step * round(y / step); the other half: independent uniform error."""
    B, dev = len(b["log_s"]), b["log_s"].device
    u = torch.rand(3, B, device=dev)
    st = torch.where(u[0] < p, torch.exp(math.log(lo) + u[1] * math.log(hi / lo)), torch.zeros_like(u[0]))[:, None] * (1 - b["zeta"])     # (B, K)
    w, y = (st * 10.0 ** b["log_s"])[:, None], b["vals"]                        # the step in data units, (B, 1, K)
    lattice = torch.where(w > 0, torch.round(y / w.clamp(min=1e-30)) * w, y)
    return dict(b, step=st, vals=torch.where((u[2] < 0.5)[:, None, None], lattice, y + (torch.rand_like(y) - 0.5) * w))


def draw_rate(b):
    """Numbers per node and bits per number of every sample of the batch (--code)."""
    B, dev = len(b["log_s"]), b["log_s"].device
    pick = lambda t: torch.tensor(t, device=dev)[torch.randint(len(t), (B,), device=dev)]
    return dict(b, n_num=pick(CODE_N), n_bit=pick(CODE_B))


def loss_fn(model, b, lam_s, w_rel):
    """Per (sample, channel): mean squared error in v and relative L1 error in data space (first order, |dy| = s cosh(v) |dv|);
    averaged over the channels of a sample, then over the samples."""
    b["_knn"] = (b["nb"], b["nbd"])
    h = model.encode(b)
    v, ls = model.decode(h, b, b["node_valid"])
    B, K = b["log_s"].shape
    qv, w = b["qv"], b["qvalid"].float()
    e = v.float() - qv
    per = lambda q: torch.zeros(B, K, device=q.device).scatter_add_(1, b["qk"], q * w)
    n = per(torch.ones_like(w))
    ok = (n > 0).float()
    mean = lambda z: ((z * ok).sum(1) / ok.sum(1).clamp(min=1))                 # (B,)
    lv = mean(per(e * e) / n.clamp(min=1))
    c = torch.cosh(qv.clamp(-12, 12))
    rel = mean(per(c * e.abs()) / per(c).clamp(min=1e-12))
    sm = b["enc_tag"].float() * (1 - b["zeta"])                                 # scale target: every channel that is not zero everywhere
    lsc = (((ls.float() - b["log_s"]) ** 2) * sm).sum() / sm.sum().clamp(min=1)
    return lv.mean() + w_rel * rel.mean() + lam_s * lsc, lv.detach(), rel.detach(), lsc.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=None, help="default: all training sets of the registry that are on disk")
    ap.add_argument("--require", type=int, default=0, help="stop unless exactly so many training sets are on disk")
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--stop", type=int, default=0, help="stop at this step without changing the schedule")
    ap.add_argument("--per_type", type=int, default=2, help="samples per data type and step")
    ap.add_argument("--queries", type=int, default=2048, help="(node, channel) queries per sample")
    ap.add_argument("--cluster", type=int, default=8)
    ap.add_argument("--q_off", type=float, default=0.25)
    ap.add_argument("--p_name", type=float, default=0.1)
    ap.add_argument("--p_anon", type=float, default=0.1, help="share of channels without a name on both sides (<unk>), half of it as whole samples")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--w_rel", type=float, default=1.0)
    ap.add_argument("--lam_s", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--dec_layers", type=int, default=2)
    ap.add_argument("--bottleneck", type=int, default=0)
    ap.add_argument("--spath", action="store_true")
    # options of the improvement runs; the defaults are the plain model
    ap.add_argument("--own", action="store_true", help="a query at an encoded node reads the token of this node only")
    ap.add_argument("--fit", type=int, default=0, help="polynomial through the decoded values of so many nearest nodes + learned correction")
    ap.add_argument("--msg", type=int, default=0, help="message layers between the nearest tokens of a query")
    ap.add_argument("--rel_n", type=int, default=8, help="frequencies of the relative position in the decoder")
    ap.add_argument("--dbias", action="store_true", help="learned distance bias in the attention of the decoder")
    ap.add_argument("--wide", action="store_true", help="harder hiding in training: up to 90 %% of the neighbours of a hidden query, or all in a ball around it")
    ap.add_argument("--content", action="store_true", help="absolute position and size enter neither the token nor the decoder, which keeps the relative positions")
    ap.add_argument("--nologs", action="store_true", help="the scale does not enter the token")
    ap.add_argument("--sdetach", action="store_true", help="the scale head does not train the encoder")
    ap.add_argument("--phi_n", type=int, default=8, help="frequencies of the value tokenizer")
    ap.add_argument("--center", action="store_true", help="subtract the mean of a channel where that shrinks its scale")
    ap.add_argument("--p_syn", type=float, default=0.0, help="share of the samples with synthetic unnamed channels")
    ap.add_argument("--p_sub", type=float, default=0.0, help="share of the samples with a random part of their channels")
    ap.add_argument("--p_paste", type=float, default=0.0, help="share of the samples with channels of another item")
    ap.add_argument("--p_peak", type=float, default=0.0, help="share of the queries around nodes drawn in proportion to |y|")
    ap.add_argument("--p_part", type=float, default=0.0, help="share of the samples with tokens on 1/4, 1/16 or 1/64 of the nodes")
    ap.add_argument("--p_step", type=float, default=0.0, help="share of the samples with rounded input values")
    ap.add_argument("--code", action="store_true", help="rounded node code of varying size, needs --bottleneck 16")
    ap.add_argument("--tag", choices=["normal", "code", "needed"], default="normal", help="random tag: normal numbers, rows of a fixed orthogonal matrix, only where needed")
    ap.add_argument("--opt", choices=["adamw", "muon", "soap"], default="adamw")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=20000)
    ap.add_argument("--eval_items", type=int, default=16, help="validation items per set during training")
    ap.add_argument("--keep_every", type=int, default=50000)
    ap.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    ap.add_argument("--ema", type=float, default=0.0, help="decay of the average of the weights, e.g. 0.999; model.pt is then the average")
    ap.add_argument("--mem_frac", type=float, default=0.0)
    ap.add_argument("--time_test", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = device()
    cuda = dev.type == "cuda"
    if a.mem_frac and cuda:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    train = J.build(a.root, "train", a.sets, log=say, center=a.center)
    size = {s.name: s.n for v in train.values() for s in v[0]}
    n_sets = len(size)
    reg = json.load(open(J.REG, encoding="utf-8"))["datasets"]
    if any(reg[n]["role"] != "train" for n in size):
        raise SystemExit("a held-out set is among the training sets")
    if a.require and n_sets != a.require:
        raise SystemExit(f"{n_sets} training sets on disk, {a.require} required")
    if a.sets and set(a.sets) != set(size):
        raise SystemExit(f"missing training sets: {sorted(set(a.sets) - set(size))}")
    for v in train.values():
        for s in v[0]:
            if s.name == "olbc_sqh_rubber" and s.n_excluded != 99:
                raise SystemExit(f"rubber: {s.n_excluded} training items excluded, Ariadne excludes 99")
    val = [s for v in J.build(a.root, "val", a.sets, log=None, center=a.center).values() for s in v[0]]
    a.known = sorted({int(n) for v in train.values() for s in v[0] for n in s.names if n >= 0})        # names with a trained embedding
    model = make_model(vars(a)).to(dev)
    say(f"{n_sets} training sets in {len(train)} data types; {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01) if a.opt == "adamw" else \
        dict(muon=recipe.MuonAdamW, soap=recipe.SOAP)[a.opt](model, a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and a.amp == "fp16")
    ema = copy.deepcopy(model).requires_grad_(False) if a.ema else None
    start, again, ck = 1, 0, os.path.join(a.out, "ckpt.pt")
    free = ("root", "stop", "workers", "eval_every", "eval_items", "keep_every", "mem_frac", "time_test", "require", "sets", "out")
    fixed = {k: v for k, v in vars(a).items() if k not in free}                 # may not change when a run is resumed
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False, map_location=dev)
        if st["sets"] != size or st["fixed"] != fixed:
            raise SystemExit(f"{ck} belongs to another run: {st['sets']} {st['fixed']}")
        if ema is not None:
            ema.load_state_dict(st["ema"])
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start = st["step"] + 1
        with open(os.path.join(a.out, "log.txt")) as f:
            again = 1 + sum(ln.startswith("resumed from step") for ln in f)     # other random numbers in every try: a batch that
        torch.manual_seed(a.seed * 1000003 + 1009 * start + again)              # stopped the run must not come back for ever
        say(f"resumed from step {st['step']}")
    elif not a.time_test:
        json.dump(dict(vars(a), train={t: {s.name: s.n for s in v[0]} for t, v in train.items()}, vocab=J.VOCAB),
                  open(os.path.join(a.out, "args.json"), "w"), indent=1)
        here, code = os.path.dirname(os.path.abspath(__file__)), os.path.join(a.out, "code")
        os.makedirs(code, exist_ok=True)
        for f in os.listdir(here):
            if f.endswith((".py", ".sh")) or f == "joint_registry.json":
                shutil.copy(os.path.join(here, f), code)
        json.dump(dict(argv=sys.argv, python=sys.version, torch=torch.__version__, numpy=np.__version__,
                       gpu=torch.cuda.get_device_name() if cuda else None, root=a.root,
                       manifest_md5={n: joint_store.manifest_md5(n, a.root) for n in size}),
                  open(os.path.join(a.out, "env.json"), "w"), indent=1)

    def validate(step):
        m = ema if ema is not None else model
        for off in (0.0, 0.5):
            say(f"validation, step {step}" + (", half of the nodes hidden" if off else ""))
            try:
                save(evaluate(m, val, max_items=a.eval_items, offnode=off, workers=2, log=say, max_q=16384),
                     os.path.join(a.out, f"val_{step:06d}" + ("_off50" if off else "") + ".json"))
            except Exception as e:                                              # a failed validation does not end the training
                say(f"validation failed: {type(e).__name__}: {e}")
        if cuda:
            torch.cuda.empty_cache()

    def store(obj, path):
        with open(path + ".tmp", "wb") as f:                    # on the disk before the old file goes: a power cut leaves one of the two
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)

    kw = dict(Q=a.queries, k=max(a.knn, a.fit), q_off=a.q_off, cluster=a.cluster, p_name=a.p_name, p_anon=a.p_anon, own=a.own or a.fit > 0,
              wide=a.wide, p_part=a.p_part, p_peak=a.p_peak, p_syn=a.p_syn, p_sub=a.p_sub, p_paste=a.p_paste, tag=a.tag)
    stream = J.Stream(train, a.per_type, [a.seed, start] + [again] * (again > 0), len(J.VOCAB), **kw)
    loader = iter(torch.utils.data.DataLoader(stream, batch_size=None, num_workers=a.workers, pin_memory=cuda,
                                              prefetch_factor=4 if a.workers else None, timeout=1800 if a.workers else 0))
    dtype = dict(fp16=torch.float16, bf16=torch.bfloat16, none=torch.float32)[a.amp]
    types = list(train)
    run, wait, t0, bad = [], 0.0, time.time(), 0
    for step in range(start, a.steps + 1):
        t1 = time.time()
        b = {k: v.to(dev, non_blocking=True) for k, v in next(loader).items()}
        wait += time.time() - t1
        if a.p_step:
            b = coarse_inputs(b, a.p_step)
        if a.code and step > 0.05 * a.steps:                                    # the code is not rounded in the first 5 % of the steps
            b = draw_rate(b)
        with torch.autocast(dev.type, dtype=dtype, enabled=(cuda or a.amp == "bf16") and a.amp != "none"):
            loss, lv, rel, lsc = loss_fn(model, b, a.lam_s, a.w_rel)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled() or torch.isfinite(gn):                           # the scaler skips such a step itself
            scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(a.ema, (step + 1) / (step + 10)))
        run.append(torch.cat([lv.view(len(types), -1).mean(1), rel.view(len(types), -1).mean(1), lsc.view(1)]))
        if a.time_test and step - start + 1 == a.time_test:
            dt = (time.time() - t0) / a.time_test
            say(f"{dt:.3f} s/step ({wait / a.time_test:.3f} waiting for data), peak {torch.cuda.max_memory_allocated() / 1e9 if cuda else 0:.2f} GB, "
                f"nodes {tuple(b['x'].shape)}, queries {tuple(b['qk'].shape)}, loss {loss.item():.4f}")
            return
        if step % 200 == 0:
            r = torch.stack(run).float().cpu().numpy()
            ok = np.isfinite(r).all(1)                                          # single steps that overflow are skipped by the scaler
            r = r[ok].mean(0) if ok.any() else r[0]
            run = []
            T = len(types)
            bad = bad + 1 if ok.mean() < 0.5 else 0
            if bad >= 3:
                raise SystemExit(f"step {step}: the loss was not finite in most steps of the last {bad} reports")
            say(f"step {step} rel " + " ".join(f"{t}:{100 * r[T + i]:.2f}" for i, t in enumerate(types)) +
                f" | mse {r[:T].mean():.5f} logs {r[-1]:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s (data {wait:.0f}s)" +
                ("" if ok.all() else f" | {int((~ok).sum())} steps not finite"))
        last = step in (a.stop, a.steps)
        if step % a.keep_every == 0 or step % a.eval_every == 0 or last:
            w = (ema if ema is not None else model).state_dict()
            store(w, os.path.join(a.out, "model.pt"))
            if step % a.keep_every == 0:
                store(w, os.path.join(a.out, f"model_{step:06d}.pt"))
        if step % 2000 == 0 or last:
            store(dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None, opt=opt.state_dict(),
                       sched=sched.state_dict(), scaler=scaler.state_dict(), step=step, sets=size, fixed=fixed), ck)
        if step % a.eval_every == 0 or last:
            validate(step)
        if step == a.stop:
            break
    say("done")


if __name__ == "__main__":
    main()
