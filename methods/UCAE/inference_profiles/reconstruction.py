"""Inference (design note 5.3, 6.1): relative L2 error of y_hat computed with the DECODED channel mean and scale.

For every analysis of the <file>_infer.h5 files (at most infer_max_analyses per dataset, 0 = all) and up to
infer_max_times evenly spaced stored times n, table A at n and table B of the step leading to n are encoded and decoded
with all their nodes (infer_chunk_size node rows per encoder call). Per channel:
  relative L2 = ||y_hat_k - y_k|| / ||y_k|| over I_k,
except channels whose values are all |y| <= 1e-12 (e.g. prescribed displacement 0): their RMS error is reported
separately as absolute error. Three diagnostics accompany the relative L2 (same channels):
  true_scale = relative L2 with the true scale and the decoded mean input: separates the shape from the scale,
  peak       = |P99.9(|y_hat_k|) / P99.9(|y_k|) - 1| over I_k,
  top1       = relative L2 at the 1 % of the nodes of I_k with the largest |y_k|.
Models with a presence head (presence_weight > 0) also get, per name of the table's kind (A or B), from the logit > 0
at every node row of the table:
  presence_recall = share of the nodes WITH a value of that name that are predicted present,
  presence_fpr    = share of the nodes WITHOUT a value that are predicted present,
both only for names given at some nodes and not at others (supports, loads), and
  presence_absent = share of the nodes predicted present for a name the analysis does not have at all.
Per analysis the errors are averaged over the evaluated times. Summary per dataset:
median and mean over the analyses, per channel and per table (the table value of an analysis = mean over its channels).
Written to inference_output_dir: results.json (every analysis) and summary.txt (diagnostics per table only).
"""
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from general_modules.batch import make_pack
from general_modules.names import NAMES, check_checkpoint_names
from general_modules.preprocess import normalize
from model.ucae import A_NAME_MASK, B_NAME_MASK, UCAE, decoded_values
from training_profiles.setup import device_of, open_sets, run_cost, set_threads

ZERO = 1e-12
PRESENCE = ("presence_recall", "presence_fpr", "presence_absent")
METRICS = ("relative", "absolute", "true_scale", "peak", "top1") + PRESENCE
DIAGNOSTICS = METRICS[2:5]


def relative_l2(y_hat, y):
    return float(np.linalg.norm(y_hat - y) / np.linalg.norm(y))


def presence_errors(p_logit, pack, kind):
    """(R, n_name) presence logits of one table of kind 'A' or 'B' -> {metric of PRESENCE: {name: share}}."""
    hit = p_logit.float().cpu().numpy() > 0                                            # (R, n_name)
    names = (A_NAME_MASK if kind == "A" else B_NAME_MASK).numpy()[:hit.shape[1]]   # a model of fewer names: its own
    mask = pack.row_mask.cpu().numpy()
    given = np.zeros_like(hit)
    channel_name = pack.ch_name.cpu().numpy()[pack.row_ch.cpu().numpy()]               # (R, Kmax)
    rows = np.nonzero(mask)
    given[rows[0], channel_name[rows]] = True
    out = {metric: {} for metric in PRESENCE}
    present = set(channel_name[rows].tolist())
    for j in np.flatnonzero(names):
        g, h = given[:, j], hit[:, j]
        if j not in present:
            out["presence_absent"][NAMES[j]] = float(h.mean())
        elif not g.all():
            out["presence_recall"][NAMES[j]] = float(h[g].mean())
            out["presence_fpr"][NAMES[j]] = float(h[~g].mean())
    return out


def table_errors(model, table, device, chunk=0, kind=None):
    """One table -> {metric: {name: error}} with the decoded mean and scale (true_scale: with the true scale).
    kind ('A' or 'B') adds the presence metrics for a model with a presence head."""
    nt = normalize(table)
    pack = make_pack([nt]).to(device)
    with torch.no_grad():
        rec = model.reconstruct(pack, chunk)
    return errors_of(rec, pack, nt, kind)


def errors_of(rec, pack, nt, kind=None):
    """The metrics of one decoded table: rec = Reconstruction of the node rows of `pack`, nt = the Normalized table
    the pack was made of (true values). Also used for a table decoded from predicted tokens (stage 2)."""
    y_hat = decoded_values(rec, pack).cpu().numpy()
    mask = pack.row_mask.cpu().numpy()
    y = nt.y[pack.row_node.cpu().numpy()]
    to_true = 10.0 ** (pack.ch_ell.double() - rec.ell_ch.double()).cpu().numpy()       # 10^(ell_k - ell_hat_k)
    out = {metric: {} for metric in METRICS}
    for k, j in enumerate(nt.names):
        m, name = mask[:, k], NAMES[j]
        yk, hk = y[m, k], y_hat[m, k]
        size = np.abs(yk)
        if size.max() <= ZERO:
            out["absolute"][name] = float(np.sqrt(np.mean((hk - yk) ** 2)))
            continue
        out["relative"][name] = relative_l2(hk, yk)
        out["true_scale"][name] = relative_l2(hk * to_true[k], yk)
        p_true, p_hat = np.percentile(size, 99.9), np.percentile(np.abs(hk), 99.9)
        if p_true > ZERO:
            out["peak"][name] = float(abs(p_hat / p_true - 1))
        n_top = max(1, int(np.ceil(0.01 * len(yk))))
        top = np.argpartition(size, len(size) - n_top)[len(size) - n_top:]
        out["top1"][name] = relative_l2(hk[top], yk[top])
    if kind is not None and rec.p_logit is not None:
        out.update(presence_errors(rec.p_logit, pack, kind))
    return out


def eval_times(a, max_times):
    """Evenly spaced stored times after time 0 (time 0, the unloaded state, is not evaluated)."""
    if max_times <= 0 or a.times - 1 <= max_times:
        return list(range(1, a.times))
    return sorted(set(np.linspace(1, a.times - 1, max_times).round().astype(int).tolist()))


def evaluate(model, sets, max_analyses=0, max_times=10, chunk=0, device="cpu"):
    """-> results[dataset][table 'A'/'B'][metric of METRICS][channel or '(table)'] = list over analyses."""
    model.eval()
    results = {}
    for key, analyses in sets.items():
        res = {t: {m: defaultdict(list) for m in METRICS} for t in "AB"}
        for a in analyses[:max_analyses or None]:
            acc = {t: {m: defaultdict(list) for m in METRICS} for t in "AB"}
            for n in eval_times(a, max_times):
                for kind, table in zip("AB", a.stage1_pair(n)):
                    for metric, errors in table_errors(model, table, device, chunk, kind).items():
                        for name, e in errors.items():
                            acc[kind][metric][name].append(e)
            for kind in "AB":
                for metric in METRICS:
                    means = {name: float(np.mean(es)) for name, es in acc[kind][metric].items()}
                    for name, e in means.items():
                        res[kind][metric][name].append(e)
                    if means and metric != "absolute":
                        res[kind][metric]["(table)"].append(float(np.mean(list(means.values()))))
        results[key] = {t: {m: dict(v) for m, v in r.items()} for t, r in res.items()}
    return results


def report(results, write=print):
    for key, res in results.items():
        for kind in "AB":
            write(f"{key:5s} table {kind}")
            for metric in METRICS:
                for name, es in res[kind][metric].items():
                    if metric in DIAGNOSTICS and name != "(table)":
                        continue
                    write(f"    {metric:10s} {name:28s} median {np.median(es):.4g}  mean {np.mean(es):.4g}  "
                          f"({len(es)} analyses)")


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("stage") == "processor":
        raise SystemExit(f"{path} is a stage-2 checkpoint (processor); use mode predict, or give the stage-1 model")
    check_checkpoint_names(ck["names"], path)
    model = UCAE(**ck["settings"]).to(device)
    model.load_state_dict(ck["model"])
    return model


def run_inference(config, config_filename):
    process_start = time.time()
    set_threads(config)
    device = device_of(config)
    model = load_model(config['modelpath'], device)
    results = evaluate(model, open_sets(config, 'infer', model.settings['n_name']), config['infer_max_analyses'],
                       config['infer_max_times'],
                       config['infer_chunk_size'], device)
    out = config['inference_output_dir']
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(config=config_filename, modelpath=config['modelpath'], cost=run_cost(device, process_start),
                       results=results), f, indent=1)
    lines = []
    report(results, lines.append)
    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Written to {os.path.abspath(out)}')
