#!/usr/bin/env python3
"""Writes the training configs and jobs.json of the gdo_vol sweep (standard library only).

    python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/make_sweep.py

gdo_vol (12-30) = the gdo sweep on VOLUME graphs, two lanes:
  bracket: each surface graph of the study filled with tetrahedra (interior nodes, node type 3),
           scripts/c1/c1_vol_graphs.py of the GDO paper;
  wheel:   DeepWheel tet4 volume graphs (~33,000 nodes, 40 % interior, node type 4), scripts/c2w/wheel_vol_graphs.py.
Vehicle lane dropped. Four surrogates per lane (Orig, Remesh-seed, Remesh-nodes, Remesh-both) x 3 seeds.

Everything the sweep varies is in this file: the data file (which re-meshes the training set holds),
hierarchy or flat MGN, and training_seed. Every run takes about 218,400 gradient steps (bracket Remesh-both
219,765 and wheel Remesh-seed/-nodes 217,140, since epochs are integers), whatever the size of its data file, so a gain never comes from longer training.
run.py and brief.py read jobs.json; the inference configs are derived from the training configs by run.py.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
D = '../../dataset/deterministic/'
O = '../../output/b300_gdo_vol/'

# file (in dataset/deterministic/) -> bytes
FILES = {   # bytes: filled in by make_sweep.py --sizes once the files exist
    'ex10_deepjeb_vol.h5': 1196332128,
    'ex10_deepjeb_vol_fxcl.h5': 4075130454,
    'ex10_deepjeb_vol_fxmx.h5': 4131734335,
    'ex10_deepjeb_vol_infer.h5': 302767812,
    'ex10_deepjeb_vol_infer_fxcl.h5': 5122581353,
    'ex10_deepjeb_vol_infer_fxmx.h5': 5209965569,
    'ex10_deepjeb_vol_fxboth.h5': 7010709676,
    'ex11_deepwheel_vol.h5': 2479657883,
    'ex11_deepwheel_vol_fxcl.h5': 9918335269,
    'ex11_deepwheel_vol_fxmx.h5': 9998853065,
    'ex11_deepwheel_vol_fxboth.h5': 17437503074,
    'ex11_deepwheel_vol_infer.h5': 623239182,
    'ex11_deepwheel_vol_infer_fxcl.h5': 10594787062,
    'ex11_deepwheel_vol_infer_fxmx.h5': 10756411588,
}
J1 = O + 'data/ex10_deepjeb_vol_fxcl1.h5'   # built on the node by run.py from _fxcl

# setting -> (what it is, data file, epochs, warmup, val_interval, hierarchy)
BRACKET = {
    'orig': ('Orig: the original meshes only', 'ex10_deepjeb_vol.h5', 160, 4, 4, True),
    'seed': ('Remesh-seed: + 3 re-meshes of the unchanged surface, 5000 nodes', 'ex10_deepjeb_vol_fxcl.h5', 40, 1, 1, True),
    'nodes': ('Remesh-nodes: + 3 re-meshes of the unchanged surface, 3500-7000 nodes', 'ex10_deepjeb_vol_fxmx.h5', 40, 1, 1, True),
    'both': ('Remesh-both: + the 3 seed and the 3 node-count re-meshes (6 per sample)', 'ex10_deepjeb_vol_fxboth.h5', 23, 1, 1, True),
    'seed1': ('Remesh-seed with 1 re-mesh per sample instead of 3', J1, 80, 2, 2, True),
    'flat_orig': ('MGN without hierarchy, 15 message-passing steps: Orig', 'ex10_deepjeb_vol.h5', 160, 4, 4, False),
    'flat_seed': ('MGN without hierarchy, 15 message-passing steps: Remesh-seed', 'ex10_deepjeb_vol_fxcl.h5', 40, 1, 1, False),
}
WHEEL = {
    'w_orig': ('Orig: the base volume mesh of each wheel only', 'ex11_deepwheel_vol.h5', 378, 4, 4, True),
    'w_seed': ('Remesh-seed: + 3 re-meshes (turned, new gmsh seed)', 'ex11_deepwheel_vol_fxcl.h5', 94, 4, 1, True),
    'w_nodes': ('Remesh-nodes: + 3 re-meshes (turned, sizes x0.874-1.153)', 'ex11_deepwheel_vol_fxmx.h5', 94, 4, 1, True),
    'w_both': ('Remesh-both: + the 3 seed and the 3 size re-meshes (6 per wheel)', 'ex11_deepwheel_vol_fxboth.h5', 54, 4, 1, True),
}
# lane -> settings, slots per card, free disk (GB) wanted, scoring sets (name, file, samples per part, keep remesh 0)
LANES = {
    'bracket': dict(settings=BRACKET, slots=3, disk_gb=60, sets=[
        ('base', 'ex10_deepjeb_vol_infer.h5', 500, True),
        ('cl', 'ex10_deepjeb_vol_infer_fxcl.h5', 900, True),
        ('mx', 'ex10_deepjeb_vol_infer_fxmx.h5', 900, True)]),
    'wheel': dict(settings=WHEEL, slots=3, disk_gb=250, sets=[
        ('base', 'ex11_deepwheel_vol_infer.h5', 100, True),
        ('cl', 'ex11_deepwheel_vol_infer_fxcl.h5', 300, True),
        ('mx', 'ex11_deepwheel_vol_infer_fxmx.h5', 300, True)]),
}


def config(lane, job, what, data, epochs, warmup, val, hier, seed):
    veh, wh = lane == 'vehicle', lane == 'wheel'
    path = data if data.startswith('../') else D + data
    stem = path.rsplit('/', 1)[1][:-3]
    L = [f'% gdo sweep, {lane} lane, job {job}: {what}. Seed {seed}. Training.',
         ('% Same recipe as the aarl runs (gdo_Wvol_orig/fxcl/fxmx/fxboth) except training_seed and no pictures.' if wh else
          '% Same recipe as the aarl runs (gdo_V0/V4/V5/V6) except training_seed, the shared hierarchy cache and no pictures.'),
         ('% Volume graphs (~33,000 nodes, 40 % interior); Voronoi clusters 3072, 384 (~11 nodes per cluster).' if wh else
          '% Volume graphs (~7,800 nodes, 36 % interior); Voronoi clusters 640, 80 (~11 nodes per cluster, as 512, 64 at 5,000 surface nodes).'),
         '% split_seed 42 for all seeds: the seeds are repeats on one split.',
         '% Generated by configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/make_sweep.py; edit that file, not this one.', '']
    kv = [('model', 'meshgraphnets'), ('mode', 'train'), ('gpu_ids', 0), ('parallel_mode', 'ddp'),
          ('split_seed', 42), ('training_seed', seed), ('train_ratio', 0.8)]
    if job.rsplit('_s', 1)[0] != 'v_orig':   # that file has one mesh per vehicle and no parent attribute
        kv.append(('split_group_attr', 'parent'))
    kv += [('dataset_dir', path),
           ('infer_dataset', D + LANES[lane]['sets'][0][1]),
           ('modelpath', f'{O}{job}/model.pth'), ('log_file_dir', f'{O}{job}/train.log'),
           ('inference_output_dir', f'{O}{job}/infer'), ('infer_timesteps', 1),
           ('input_var', 8 if wh else 4), ('output_var', 8 if wh else 4), ('cond_var', 3 if veh else 0),
           ('feature_loss_weights', ', '.join(['1'] * (8 if wh else 4))), ('use_node_types', True), ('positional_features', 4),
           ('time_integration', 'ar_ot'), ('training_epochs', epochs), ('batch_size', 1), ('learningr', '0.0001'),
           ('weight_decay', '0.0'), ('warmup_epochs', warmup), ('num_workers', 4 if veh else 2), ('prefetch_factor', 2),
           ('grad_accum_steps', 1), ('augment_geometry', False), ('std_noise', '0.0'), ('use_amp', True),
           ('use_checkpointing', False), ('use_ema', True), ('ema_decay', 0.99), ('use_parallel_stats', veh),
           ('val_interval', val), ('test_interval', 5 * val), ('test_batch_idx', '0, 1'),
           ('plot_feature_idx', 0 if veh else 1 if wh else 2), ('display_trainset', False), ('display_testset', False),
           ('write_preprocessing', False), ('use_world_edges', False), ('use_multiscale', hier),
           ('edge_var', 8), ('latent_dim', 128), ('message_passing_num', 28 if hier else 15),
           ('use_deformed_edge', False)]
    if hier:
        kv += [('coarsening_type', 'voronoi_seedmean'), ('multiscale_levels', 2),
               ('voronoi_clusters', '4096, 256' if veh else '3072, 384' if wh else '640, 80'), ('mp_per_level', '4, 6, 8, 6, 4'),
               ('pool_type', 'mean'), ('unpool_type', 'sum'), ('learned_interpolation', True),
               ('voronoi_branches', '1, 1'), ('coarse_world_edges', False),
               ('hierarchy_cache_dir', f'{O}mscache/{stem}'), ('hierarchy_cache_keep', True),
               ('hierarchy_cache_build_workers', 48 if veh else 16)]
    kv += [('resume_training', True), ('resume_interval_minutes', 30)]
    return '\n'.join(L + [f'{k:<32} {v}' for k, v in kv]) + '\n'


def sizes():
    import sys
    root = HERE.parents[3] / 'dataset' / 'deterministic'
    txt = (HERE / 'make_sweep.py').read_text(encoding='utf-8')
    for f in FILES:
        n = (root / f).stat().st_size
        txt = re.sub(rf"'{re.escape(f)}': \d+,", f"'{f}': {n},", txt)
    (HERE / 'make_sweep.py').write_text(txt, encoding='utf-8', newline='\n')
    print('sizes written; run make_sweep.py again'); sys.exit(0)


def main():
    for old in HERE.glob('config_train_*.txt'):
        old.unlink()
    out = {'files': FILES, 'j1': {'src': 'ex10_deepjeb_vol_fxcl.h5', 'dst': J1, 'attr': 'mesh_variant', 'value': 'fixed_cl1'},
           'lanes': {}}
    for lane, L in LANES.items():
        jobs = []
        for name, (what, data, ep, wu, val, hier) in L['settings'].items():
            for s in SEEDS:
                job = f'{name}_s{s}'
                (HERE / f'config_train_{job}.txt').write_text(config(lane, job, what, data, ep, wu, val, hier, s),
                                                              encoding='utf-8', newline='\n')
                jobs.append(dict(job=job, setting=name, seed=s, data=data, epochs=ep))
        out['lanes'][lane] = dict(slots=L['slots'], disk_gb=L['disk_gb'], jobs=jobs,
                                  sets=[dict(name=n, file=f, part=p, keep0=k) for n, f, p, k in L['sets']])
    (HERE / 'jobs.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8', newline='\n')
    print({k: len(v['jobs']) for k, v in out['lanes'].items()}, 'jobs written to', HERE)


if __name__ == '__main__':
    sizes() if '--sizes' in sys.argv else main()
