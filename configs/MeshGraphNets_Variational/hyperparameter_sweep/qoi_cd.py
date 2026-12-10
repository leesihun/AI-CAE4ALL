"""EllipseFlow QoI: the pressure drag coefficient C_D of every reference state and every generated field.

    python configs/MeshGraphNets_Variational/hyperparameter_sweep/qoi_cd.py r18 [job ...]

plots.py scores one scalar per field, read from the job's spread_values.npz,
which the native inference fills with spread_stat (a per-node statistic: it
cannot integrate over the body). This script replaces those scalars with C_D,
computed the same way on both sides from the rollout_sample*.h5 files the
inference saved (`save_rollouts True`) and the eval HDF5, so plots.py then
gives the QoI W2 and its noise floor with no change. Run it after the
inference and before the rollout files are deleted; run plots.py after it.

  C_D = F_x / (1/2 rho U^2 D),   F_x = -sum over wall segments of p_mid * dy

  wall     the nodes of node type 2 (EllipseFlow: the ellipse only; the top and
           bottom of the channel are periodic), ordered counter-clockwise by
           their angle about the wall centroid, so the closed polygon's
           outward normal times length is (dy, -dx).
  U        mean u over the inlet nodes (node type 1) of the sim's first state
           (the inflow, the same for every state of a sim; about 1).
  D        the frontal height of the ellipse, max - min of y over the wall.
  rho = 1  (the dataset is incompressible and non-dimensional).

Pressure drag only: the models predict u, v, p on the nodes, and the viscous
shear on a 18-25 node contour would be a gradient estimate, not a model
output. A constant offset of p integrates to zero over a closed contour.

The native file is kept as spread_values_native.npz (written once), and
qoi_cd.json records the per-sim U, D and the reference C_D mean / sd.
spread_metrics.json gets label "C_D", which plots.py prints on its axes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plots          # noqa: E402  (the sweep's config, job and path helpers)
import field_scores   # noqa: E402  (rollout_files)

WALL, INLET = 2, 1
P_CHANNEL = 2         # output channel of p in [u, v, p]


def sim_geometry(nodal):
    """(wall node order, U, D) from one state's nodal_data [features, T, N]."""
    x, y = np.asarray(nodal[0, 0, :], np.float64), np.asarray(nodal[1, 0, :], np.float64)
    node_type = np.rint(np.asarray(nodal[-1, 0, :])).astype(int)
    wall = np.flatnonzero(node_type == WALL)
    inlet = np.flatnonzero(node_type == INLET)
    if wall.size < 3 or inlet.size < 1:
        raise ValueError(f"{wall.size} wall and {inlet.size} inlet nodes")
    cx, cy = x[wall].mean(), y[wall].mean()
    wall = wall[np.argsort(np.arctan2(y[wall] - cy, x[wall] - cx))]   # counter-clockwise
    u_inlet = float(np.asarray(nodal[3, 0, :], np.float64)[inlet].mean())
    height = float(y[wall].max() - y[wall].min())
    return wall, y[wall], u_inlet, height


def drag(p_wall, y_wall, u_inlet, height):
    """C_D of [m, n_wall] wall pressures (counter-clockwise order)."""
    p = np.atleast_2d(np.asarray(p_wall, np.float64))
    dy = np.roll(y_wall, -1) - y_wall
    p_mid = 0.5 * (p + np.roll(p, -1, axis=1))
    return -(p_mid * dy).sum(axis=1) / (0.5 * u_inlet ** 2 * height)


def job_cd(job, spread):
    import h5py
    cfg = plots.cfg_values(job["infer"])
    attr = cfg.get("eval_group_attr") or cfg.get("system_attr") or cfg.get("split_group_attr")
    eval_h5 = cfg.get("eval_dataset") or cfg.get("infer_dataset")
    out_dir = cfg.get("inference_output_dir")
    if not (attr and eval_h5 and out_dir):
        raise ValueError("config needs split_group_attr, eval_dataset (or infer_dataset) and inference_output_dir")
    out_dir = plots.method_path(job["method"], out_dir)
    eval_h5 = plots.method_path(job["method"], eval_h5)
    files = field_scores.rollout_files(out_dir)
    if not files:
        raise ValueError(f"no rollout_sample*.h5 in {out_dir}; run the inference with `save_rollouts True`")
    groups = spread._eval_dataset_groups(str(eval_h5), attr)
    if not groups:
        raise ValueError(f"no `{attr}` attribute in {eval_h5}")
    p_row = 3 + P_CHANNEL

    geo, n_nodes, gt, gt_scene, per_sim = {}, {}, [], [], {}
    with h5py.File(eval_h5, "r") as f:
        by_sim = {}
        for sid, value in groups.items():
            by_sim.setdefault(value, []).append(sid)
        for value, sids in by_sim.items():
            sids = sorted(sids, key=lambda s: int(s) if s.isdigit() else s)
            first = f[f"data/{sids[0]}/nodal_data"]
            geo[value] = sim_geometry(first)
            n_nodes[value] = first.shape[-1]
            wall, y_wall, u_in, height = geo[value]
            p = np.stack([np.asarray(f[f"data/{s}/nodal_data"][p_row, -1, :])[wall] for s in sids])
            cd = drag(p, y_wall, u_in, height)
            gt.extend(cd.tolist()); gt_scene.extend(sids)
            per_sim[value] = {"n_states": len(sids), "U": u_in, "D": height, "n_wall": int(wall.size),
                              "cd_mean": float(cd.mean()), "cd_sd": float(cd.std())}

    gen, gen_scene, skipped = [], [], 0
    for path in files:
        with h5py.File(path, "r") as f:
            sid = str(next(iter(f["data"])))
            value = groups.get(sid)
            if value is None:
                skipped += 1
                continue
            wall, y_wall, u_in, height = geo[value]
            nodal = f[f"data/{sid}/nodal_data"]
            if nodal.shape[-1] != n_nodes[value]:
                raise ValueError(f"{path.name}: {nodal.shape[-1]} nodes, the eval mesh has {n_nodes[value]}")
            p = np.asarray(nodal[p_row, -1, :])[wall]
            gen.append(float(drag(p, y_wall, u_in, height)[0])); gen_scene.append(sid)
    if not gen:
        raise ValueError("no rollout file belongs to a scene of the eval file")

    npz, native = out_dir / "spread_values.npz", out_dir / "spread_values_native.npz"
    if npz.is_file() and not native.is_file():
        npz.replace(native)
    np.savez(npz, gt=np.asarray(gt), gt_scene=np.asarray(gt_scene, dtype=object).astype(str),
             gen=np.asarray(gen), gen_scene=np.asarray(gen_scene, dtype=object).astype(str))
    metrics = out_dir / "spread_metrics.json"
    m = json.loads(metrics.read_text(encoding="utf-8")) if metrics.is_file() else {}
    m.update({"label": "C_D", "qoi": "C_D", "native_label": m.get("native_label", m.get("label"))})
    metrics.write_text(json.dumps(m, indent=2), encoding="utf-8")
    result = {"qoi": "C_D", "definition": "pressure drag, -sum p_mid dy / (0.5 U^2 D), rho 1, D frontal height",
              "eval": str(eval_h5), "n_gt": len(gt), "n_gen": len(gen), "n_files": len(files),
              "skipped_files": skipped, "sims": per_sim}
    (out_dir / "qoi_cd.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("round", help="round folder beside this script (r18 ...) or its path")
    ap.add_argument("jobs", nargs="*", help="only these jobs")
    args = ap.parse_args()
    sweep_dir = Path(args.round)
    if not sweep_dir.is_dir():
        sweep_dir = plots.SWEEP_ROOT / args.round
    spread = plots.load_spread_module()
    rc = 0
    for job in plots.read_jobs(sweep_dir):
        if args.jobs and job["job"] not in args.jobs:
            continue
        try:
            res = job_cd(job, spread)
        except Exception as exc:
            print(f"  {job['job']:<20} C_D failed: {exc}")
            rc = 1
            continue
        cds = [s["cd_mean"] for s in res["sims"].values()]
        print(f"  {job['job']:<20} C_D of {res['n_gt']} reference states / {res['n_gen']} generated fields, "
              f"{len(cds)} sims (reference mean C_D {min(cds):.3f}-{max(cds):.3f})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
