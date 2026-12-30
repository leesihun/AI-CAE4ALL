"""Stage-2 inference (mode predict): how well does encoder -> processor -> decoder predict the physics field?

For every analysis of the <file>_infer.h5 files (at most infer_max_analyses per dataset, 0 = all) and up to
infer_max_times evenly spaced steps n -> n+1 (a static analysis has the one step 0 -> 1): table A at n and table B of
the step are encoded with all their nodes, the processor gives token A', the decoder table A at n+1. One step from
the TRUE state at n every time (no rollout of the model's own predictions).

Two tables per dataset, with the metrics of inference_profiles/reconstruction.py (relative L2 with the DECODED mean
and scale per channel, absolute error of all-zero channels, true_scale, peak, top1):
  A        predicted table A at n+1 against the solver's values;
  A_floor  the same table only encoded and decoded (no processor): the error of the frozen encoder-decoder alone.
           The prediction cannot be better than this; the difference is the processor's share.
Per analysis the errors are averaged over the evaluated steps. Written to inference_output_dir: results.json (every
analysis) and summary.txt.
"""
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from general_modules.names import NAMES, check_checkpoint_names
from inference_profiles.reconstruction import DIAGNOSTICS, METRICS, errors_of, eval_times, table_errors
from model.processors import Processor
from model.stage2 import predict
from model.ucae import UCAE
from training_profiles.processor_training import StepSampler
from training_profiles.setup import device_of, open_sets, run_cost, set_threads

TABLES = ("A", "A_floor")
VALUE_METRICS = METRICS[:5]                       # no presence metrics: a predicted table has no input mask


def load_stage2(path, device):
    """-> (frozen encoder-decoder, processor) of a stage-2 checkpoint, both in inference mode."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("stage") != "processor":
        raise SystemExit(f"{path} is not a stage-2 checkpoint (mode train_processor writes one)")
    check_checkpoint_names(ck["names"], path)
    ucae = UCAE(**ck["ucae"]["settings"]).to(device)
    ucae.load_state_dict(ck["ucae"]["model"])
    s = ck["settings"]
    processor = Processor(s["name"], s["d"], s["width"], s["core_settings"]).to(device)
    processor.load_state_dict(ck["processor"])
    ucae.requires_grad_(False)
    return ucae.eval(), processor.eval()


def step_errors(ucae, processor, sampler, a, n, device, chunk=0):
    """One step of one analysis -> {table of TABLES: {metric: {name: error}}}."""
    sample, target, table = sampler.build(a, n, with_target=True)
    sample = sample.to(device)
    with torch.no_grad():
        rec = predict(ucae, processor, sample, chunk)
    return {"A": errors_of(rec, sample.pack_y, target), "A_floor": table_errors(ucae, table, device, chunk)}


def evaluate(ucae, processor, sets, max_analyses=0, max_times=10, chunk=0, device="cpu"):
    """-> results[dataset][table of TABLES][metric][channel or '(table)'] = list over analyses."""
    sampler = StepSampler(sets, processor.preparer())
    results = {}
    for key, analyses in sets.items():
        res = {t: {m: defaultdict(list) for m in VALUE_METRICS} for t in TABLES}
        for a in analyses[:max_analyses or None]:
            acc = {t: {m: defaultdict(list) for m in VALUE_METRICS} for t in TABLES}
            for n1 in eval_times(a, max_times):
                for t, errors in step_errors(ucae, processor, sampler, a, n1 - 1, device, chunk).items():
                    for metric in VALUE_METRICS:
                        for name, e in errors[metric].items():
                            acc[t][metric][name].append(e)
            for t in TABLES:
                for metric in VALUE_METRICS:
                    means = {name: float(np.mean(es)) for name, es in acc[t][metric].items()}
                    for name, e in means.items():
                        res[t][metric][name].append(e)
                    if means and metric != "absolute":
                        res[t][metric]["(table)"].append(float(np.mean(list(means.values()))))
        results[key] = {t: {m: dict(v) for m, v in r.items()} for t, r in res.items()}
    return results


def report(results, write=print):
    titles = {"A": "table A predicted", "A_floor": "table A encoded + decoded only (floor)"}
    for key, res in results.items():
        for t in TABLES:
            write(f"{key:5s} {titles[t]}")
            for metric in VALUE_METRICS:
                for name, es in res[t][metric].items():
                    if metric in DIAGNOSTICS and name != "(table)":
                        continue
                    write(f"    {metric:10s} {name:28s} median {np.median(es):.4g}  mean {np.mean(es):.4g}  "
                          f"P95 {np.percentile(es, 95):.4g}  ({len(es)} analyses)")


def run_prediction(config, config_filename):
    process_start = time.time()
    set_threads(config)
    device = device_of(config)
    ucae, processor = load_stage2(config['modelpath'], device)
    results = evaluate(ucae, processor, open_sets(config, 'infer', ucae.settings['n_name']), config['infer_max_analyses'],
                       config['infer_max_times'], config['infer_chunk_size'], device)
    out = config['inference_output_dir']
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(config=config_filename, modelpath=config['modelpath'], processor=processor.settings,
                       cost=run_cost(device, process_start), results=results), f, indent=1)
    lines = []
    report(results, lines.append)
    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Written to {os.path.abspath(out)}')
