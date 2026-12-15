"""Train the evaluation autoencoder of one dataset on its training-set FE results only.

    python train_ae.py --dataset {eflow,shell,wing} [--epochs N] [--states K] [--node-budget 60000]

Reads <repo>/dataset/probabilistic/<train h5>; writes <repo>/output/metric_ae/<dataset>_ae.pt
(model, field normalization, static normalization, training-latent mean/sd) and <dataset>_train.log.
Every training state of every geometry by default (--states K: K per geometry, drawn once with --seed);
each epoch visits all of them.
The checkpoint is rewritten after every epoch, so a stopped run still leaves a usable model.
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, HERE)
from ae_lib import SPECS, FieldAE, n_static, edge_in, norm_stats, statics, group_ids, collate, node_batches  # noqa


def load_train(spec, path, states, rng, max_groups=None, max_nodes=None, k=0, residual=False):
    t0 = time.time()
    raw = []
    with h5py.File(path, "r") as f:
        gid = group_ids(f, spec["per_train"])
        keys = sorted(gid)
        if max_nodes:
            keys = [g for g in keys if f[f"data/{gid[g][0]}/nodal_data"].shape[-1] <= max_nodes]
        keys = keys[:max_groups] if max_groups else keys
        for n, g in enumerate(keys):
            ids = gid[g]
            pick = sorted(rng.choice(ids, min(states, len(ids)), replace=False).tolist())
            nod0 = f[f"data/{pick[0]}/nodal_data"][:, 0, :]
            fields = [nod0[spec["field"]].T] + [f[f"data/{i}/nodal_data"][:, 0, :][spec["field"]].T for i in pick[1:]]
            raw.append(dict(group=g, nodal=nod0, edge=f[f"data/{pick[0]}/mesh_edge"][...],
                            fields=np.stack(fields).astype(np.float32)))
            if residual:   # the geometry's FE mean over ALL its training states
                acc = np.zeros_like(raw[-1]["fields"][0], dtype=np.float64)
                for i in ids:
                    acc += f[f"data/{i}/nodal_data"][:, 0, :][spec["field"]].T
                raw[-1]["gmean"] = (acc / len(ids)).astype(np.float32)
            if n % max(1, len(keys) // 10) == 0:
                print(f"  read {n + 1}/{len(keys)} geometries [{time.time() - t0:.0f}s]", flush=True)
    st = norm_stats(raw, spec)
    groups = []
    for r in raw:
        s, e, ef, rg = statics(r["nodal"], r["edge"], spec, st, k)
        groups.append(dict(group=r["group"], static=s, edges=e, efeat=ef, reg=rg, fields=r["fields"],
                           gmean=r.get("gmean")))
    print(f"{len(groups)} geometries, {sum(len(g['fields']) for g in groups)} fields [{time.time() - t0:.0f}s]", flush=True)
    return groups, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPECS))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--states", type=int, help="FE states per training geometry (default: all of them; the 12-14 rulers used 8, eflow 5)")
    ap.add_argument("--latent", type=int, default=8, help="latent size (per region with --regions)")
    ap.add_argument("--regions", type=int, default=0,
                    help="regional latent: K anchor regions, z = K x latent (0 = one global z)")
    ap.add_argument("--layers", type=int, default=8, help="message-passing layers in the encoder and in the decoder")
    ap.add_argument("--node-budget", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=0, help="graphs per batch (fixed); 0 = fill up to --node-budget nodes")
    ap.add_argument("--micro-nodes", type=int, default=0,
                    help="gradient accumulation: run each batch in chunks of at most this many nodes (a larger graph goes "
                         "alone), weighted by node count, so the gradient is that of the whole batch. 0 = off")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--pair-weight", type=float, default=0,
                    help="pair loss: each batch holds pairs of states of one geometry and adds this weight x the mse "
                         "of their difference (rec_a - rec_b vs x_a - x_b). Without it the AE sits on the shape-mean "
                         "field for ~1000 steps per shape before z carries the state (Shell, 12-14). 0 = off")
    ap.add_argument("--residual", action="store_true",
                    help="reconstruct field minus the geometry's FE mean (over all its training states); "
                         "normalized by the full-field sd, so the mse is in the same units as without it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=0,
                    help="time budget: warm-up + cosine learning rate over wall time, stop when it is spent "
                         "(epochs then ignored; for shared GPUs whose speed is unknown). 0 = epoch schedule")
    ap.add_argument("--max-groups", type=int, help="smoke test: first N training geometries only")
    ap.add_argument("--max-nodes", type=int, help="test: only geometries with at most this many nodes")
    ap.add_argument("--mem-gib", type=float, default=0,
                    help="cap this process's CUDA memory in GiB (shared GPU; also the Windows spill guard). 0 = no cap")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing per message-passing layer (less memory, ~30 %% slower)")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "dataset", "probabilistic"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "metric_ae"))
    args = ap.parse_args()
    if args.micro_nodes and args.pair_weight:
        ap.error("--micro-nodes would split the pairs of --pair-weight")
    spec = SPECS[args.dataset]
    epochs = args.epochs or spec["epochs"]
    states = args.states or 10 ** 9   # default: every training state of every geometry
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    torch.set_num_threads(8)
    groups, st = load_train(spec, os.path.join(args.data_dir, spec["train"]), states, rng, args.max_groups, args.max_nodes,
                            args.regions, args.residual)
    allf = np.concatenate([g["fields"][:8].reshape(-1, g["fields"].shape[-1])   # stats from <= 8 states per geometry
                           for g in groups[::max(1, len(groups) // 200)]])
    mean, std = allf.mean(0), allf.std(0)
    if args.residual:   # inputs/targets = field - geometry mean, scaled by the FULL-field sd (std above)
        mean = np.zeros_like(mean)
        for g in groups:
            g["fields"] = g["fields"] - g["gmean"]
    print(f"field mean {mean}, sd {std}", flush=True)
    items = [(gi, t) for gi, g in enumerate(groups) for t in range(len(g["fields"]))]
    n_nodes = np.array([len(groups[gi]["static"]) for gi, _ in items])
    dev = args.device
    if args.mem_gib:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gib / total))
    amp = torch.bfloat16 if dev == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    cfg = dict(latent=args.latent, enc_layers=args.layers, dec_layers=args.layers, h=128, regions=args.regions)
    model = FieldAE(len(spec["field"]), n_static(spec), edge_in(spec), **cfg).to(dev)
    model.state.ckpt = model.dec.ckpt = args.ckpt
    print(f"{args.dataset}: {len(items)} fields, params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, amp {amp}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    def batches(order):
        if args.pair_weight:   # pairs of states of one geometry; --batch counts graphs (2 per pair)
            by = {}
            for k in order:
                by.setdefault(items[k][0], []).append(k)
            pairs = [v[i:i + 2] for v in by.values() for i in range(0, len(v) - 1, 2)]
            pairs = [pairs[i] for i in rng.permutation(len(pairs))]
            per = max(1, (args.batch or 2) // 2)
            return [sum(pairs[i:i + per], []) for i in range(0, len(pairs), per)]
        if args.batch:
            return [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        return node_batches(order, n_nodes, args.node_budget)

    per_epoch = len(batches(np.arange(len(items))))
    steps = epochs * (per_epoch + 50)
    if args.hours:
        epochs = 10 ** 6
        print(f"{'batch ' + str(args.batch) + ' graphs' if args.batch else 'node budget ' + str(args.node_budget)}: ~{per_epoch} steps per epoch, {args.hours} h budget", flush=True)
        budget = args.hours * 3600

        def set_lr(frac):
            w = frac / 0.05 if frac < 0.05 else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - 0.05) / 0.95)))
            for g in opt.param_groups:
                g["lr"] = args.lr * max(w, 1e-3)
    else:
        print(f"{'batch ' + str(args.batch) + ' graphs' if args.batch else 'node budget ' + str(args.node_budget)}: ~{per_epoch} steps per epoch, {epochs} epochs", flush=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    tag = args.dataset
    log = open(os.path.join(args.out, f"{tag}_train.log"), "w")
    ck_path = os.path.join(args.out, f"{tag}_ae.pt")
    base = dict(dataset=tag, mean=mean, std=std, static_norm=st, latent=args.latent, cfg=cfg,
                states=states, seed=args.seed, batch=args.batch, pair_weight=args.pair_weight,
                residual=args.residual)

    def batch_of(idx):
        out = []
        for k in idx:
            gi, t = items[k]
            g = groups[gi]
            out.append(((g["fields"][t] - mean) / std, g["static"], g["edges"], g["efeat"], g["reg"]))
        return collate(out, dev)

    def pair_halves(rec, f, idx):
        """node rows of the first and second state of every pair in the batch (pairs share the mesh)."""
        a, b, off = [], [], 0
        for j in range(0, len(idx), 2):
            nn = int(n_nodes[idx[j]])
            a.append(torch.arange(off, off + nn, device=f.device)); b.append(a[-1] + nn)
            off += 2 * nn
        a, b = torch.cat(a), torch.cat(b)
        return rec[a], rec[b], f[a], f[b]

    t0 = time.time()
    done = False
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for idx in batches(rng.permutation(len(items))):
            if args.hours:
                frac = (time.time() - t0) / budget
                if frac >= 1:
                    done = True
                    break
                set_lr(frac)
            opt.zero_grad(set_to_none=True)
            chunks = node_batches(idx, n_nodes, args.micro_nodes) if args.micro_nodes else [idx]
            total, bmse = sum(int(n_nodes[k]) for k in idx), 0.0
            for ch in chunks:
                f, s, ef, src, dst, bt, n, reg = batch_of(ch)
                with torch.autocast(dev.split(":")[0], dtype=amp):
                    rec, _ = model(f, s, ef, src, dst, bt, n, reg)
                mse = ((rec.float() - f) ** 2).mean()   # logged: the reconstruction mse alone
                loss = mse
                if args.pair_weight:
                    ra, rb, xa, xb = pair_halves(rec.float(), f, ch)
                    loss = mse + args.pair_weight * (((ra - rb) - (xa - xb)) ** 2).mean()
                w = len(f) / total   # 1 without --micro-nodes
                scaler.scale(loss * w).backward()
                bmse += float(mse.detach()) * w
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if not args.hours:
                sched.step()
            tot += bmse; nb += 1
            if nb % 200 == 0:
                print(f"  ep {ep + 1} step {nb}/{per_epoch} mse {tot / nb:.5f} peak "
                      f"{(torch.cuda.max_memory_allocated() / 2**30 if dev != 'cpu' else 0):.1f} GiB [{time.time() - t0:.0f}s]", flush=True)
        if nb == 0:
            break
        msg = f"epoch {ep + 1}/{epochs if not args.hours else '-'} train mse {tot / nb:.5f} lr {opt.param_groups[0]['lr']:.2e} peak {(torch.cuda.max_memory_allocated() / 2**30 if dev != 'cpu' else 0):.1f} GiB [{time.time() - t0:.0f}s]"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        torch.save(dict(base, model=model.state_dict(), epoch=ep + 1), ck_path)
        if done:
            print(f"time budget spent in epoch {ep + 1}", flush=True)
            break

    # training-latent statistics (the Frechet distances are reported in units of this sd)
    model.eval()
    zs, errs = [], []
    with torch.no_grad():
        sub = rng.permutation(len(items))[:4000]
        for idx in node_batches(sub, n_nodes, args.node_budget):
            f, s, ef, src, dst, bt, n, reg = batch_of(idx)
            with torch.autocast(dev.split(":")[0], dtype=amp):
                rec, z = model(f, s, ef, src, dst, bt, n, reg)
            zs.append(z.float().cpu().numpy())
            e = ((rec.float() - f) ** 2).mean(1)
            errs.append(torch.zeros(n, device=dev).index_add_(0, bt, e).div_(
                torch.bincount(bt, minlength=n).float()).cpu().numpy())
    z = np.concatenate(zs)
    err = np.concatenate(errs)
    msg = (f"final: train recon mse per field median {np.median(err):.5f} mean {err.mean():.5f}; "
           f"z sd {np.round(z.std(0), 3).tolist()}")
    print(msg, flush=True); log.write(msg + "\n"); log.close()
    torch.save(dict(base, model=model.state_dict(), epoch=ep + 1, z_mean=z.mean(0), z_sd=z.std(0),
                    train_recon_median=float(np.median(err))), ck_path)
    print(f"saved {ck_path}", flush=True)


if __name__ == "__main__":
    main()
