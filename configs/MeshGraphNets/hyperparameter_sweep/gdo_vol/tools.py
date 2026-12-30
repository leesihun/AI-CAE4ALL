#!/usr/bin/env python3
"""HDF5 helpers of the gdo sweep; run.py calls them with the MeshGraphNets interpreter (numpy, h5py).

    tools.py count
        Number of GPUs (no CUDA context is made).
    tools.py probe
        The one card run.py makes visible (CUDA_VISIBLE_DEVICES): "ok NAME free F of T GiB", or "unusable WHY"
        when no CUDA context can be made on it (memory taken by another process, exclusive compute mode).
    tools.py subset SRC.h5 DST.h5 ATTR VALUE
        Training file with one re-mesh per sample: the originals of SRC (no ATTR in data/<id>/metadata) plus
        the re-meshes with ATTR == VALUE, renumbered 1..n in the source order.
    tools.py parts SRC.h5 OUTDIR N KEEP0
        Splits an inference file into parts of N samples that hold only links to SRC (no data is copied), so
        several inference processes can share the work. KEEP0 = 0 leaves out the samples with remesh == 0.
    tools.py rows bracket|wheel|vehicle PART.h5 ROLLOUT_DIR OUT.csv
        One line per sample: the quantity of interest from the FEA/CFD label and from the predicted fields.
        wheel: for q in dR (radial deflection), cC (cornering compliance), sR, sC (volume-weighted von Mises
        p99.9 per load case): f_q = FEA label, g_q = the true fields on this graph, p_q = the prediction
        (wheelq.py, the measures of the GDO paper's wheel scripts).
"""
import csv
import json
import os
import sys
from pathlib import Path


def text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def count():
    import torch
    print(torch.cuda.device_count())


def probe():
    # One card per process (run.py sets CUDA_VISIBLE_DEVICES): a failed context on one card cannot spoil the
    # check of the others, and the card is seen exactly as a training on it will see it.
    import torch
    try:
        free, total = torch.cuda.mem_get_info(0)
        print(f'ok {torch.cuda.get_device_name(0)} free {free / 2**30:.0f} of {total / 2**30:.0f} GiB')
    except Exception as e:   # noqa: BLE001 - any CUDA failure means: do not use this card
        why = (str(e).strip().splitlines() or [''])[0][:200]
        print(f'unusable {type(e).__name__}: {why}')


def subset(src, dst, attr, value):
    import h5py
    tmp = f'{dst}.part'
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src, 'r') as f, h5py.File(tmp, 'w') as g:
        for k in f:
            if k != 'data':
                f.copy(k, g)
        for a, v in f.attrs.items():
            g.attrs[a] = v
        d = g.create_group('data')
        for a, v in f['data'].attrs.items():
            d.attrs[a] = v
        n = n0 = 0
        for k in sorted(f['data'], key=int):
            r = f['data'][k]['metadata'].attrs.get(attr)
            if r is not None and text(r) != value:
                continue
            n += 1
            n0 += r is None
            f.copy(f['data'][k], d, name=str(n))
    os.replace(tmp, dst)
    print(f'{dst}: {n} samples ({n0} originals, {n - n0} with {attr} {value})')


def parts(src, outdir, size, keep0):
    import h5py
    src, out = Path(src).resolve(), Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    stamp = dict(src=str(src), bytes=st.st_size, mtime=int(st.st_mtime), size=size, keep0=keep0)
    done = out / 'parts.json'
    if done.exists():
        old = json.loads(done.read_text())
        if old['stamp'] == stamp and all((out / p).exists() for p in old['parts']):
            return
        done.unlink()
    with h5py.File(src, 'r') as f:
        ids = sorted(f['data'], key=int)
        if not keep0:
            ids = [k for k in ids if int(f['data'][k]['metadata'].attrs['remesh']) != 0]
        names = []
        for i in range(0, len(ids), size):
            name = f'part_{i // size:03d}.h5'
            with h5py.File(out / name, 'w') as g:
                for k in f:
                    if k != 'data':
                        f.copy(k, g)
                for a, v in f.attrs.items():
                    g.attrs[a] = v
                d = g.create_group('data')
                for k in ids[i:i + size]:
                    d[k] = h5py.ExternalLink(str(src), f'/data/{k}')
            names.append(name)
    done.write_text(json.dumps(dict(stamp=stamp, parts=names, samples=len(ids))))
    print(f'{out}: {len(ids)} samples in {len(names)} parts')


def drag(V, F, cp, cfx):
    """C_D times the frontal area over outward triangles, the integral the dataset was built with."""
    import numpy as np
    nA = 0.5 * np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return float(-(cp[F].mean(1) * nA[:, 0]).sum() - (cfx[F].mean(1) * np.linalg.norm(nA, axis=1)).sum())


def rows(lane, part, rollouts, out):
    import h5py
    import numpy as np
    WQ = (('dR', 'dR_mm', 'fea_vol_dR_mm', 'graph_dR_mm'), ('cC', 'compC_J', 'fea_vol_compC_J', 'graph_compC_J'),
          ('sR', 'vm999R', 'fea_vol_vm999R', 'graph_vm999R'), ('sC', 'vm999C', 'fea_vol_vm999C', 'graph_vm999C'))
    head = {'bracket': ['id', 'mesh', 'ref', 'pred'],
            'wheel': ['id', 'mesh'] + [f'{a}_{q}' for q, *_ in WQ for a in 'fgp'],
            'vehicle': ['id', 'mesh', 'ref', 'pred', 'fields', 'l2_cp', 'l2_cfx']}[lane]
    tmp = f'{out}.part'
    with h5py.File(part, 'r') as f, open(tmp, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(head)
        for sid in sorted(f['data'], key=int):
            g = f['data'][sid]
            m = g['metadata'].attrs
            nf = 8 if lane == 'wheel' else 4
            with h5py.File(Path(rollouts) / f'rollout_sample{sid}_steps1.h5', 'r') as r:
                p = r['data'][sid]['nodal_data'][3:3 + nf, -1].astype(np.float64)
            if not np.isfinite(p).all():
                raise SystemExit(f'sample {sid}: prediction is not finite')
            name = text(m['filename_id'])
            if lane == 'wheel':
                import wheelq
                v = text(m['mesh_variant'])
                k = 0 if v == 'base' else int(v[2:])
                q = wheelq.metrics(g['nodal_data'][0:3, 0].T, g['tets'][()], p)
                w.writerow([name, k] + [repr(float(x)) for _, key, fk, gk in WQ for x in (m[fk], m[gk], q[key])])
            elif lane == 'bracket':
                v = text(m['mesh_variant']) if 'mesh_variant' in m else 'fixed_base'
                k = 0 if v in ('base', 'fixed_base') else int(v.replace('fixed_cl', '').replace('fixed_mx', ''))   # volume files: 'base'
                w.writerow([name, k, repr(float(m['abs_max_uz_mm'])), repr(float(np.abs(p[2]).max()))])
            else:
                k = int(m['remesh']) if 'remesh' in m else 0
                V = g['nodal_data'][0:3, 0].T.astype(np.float64)
                t = g['nodal_data'][3:7, 0].astype(np.float64)
                F = g['mesh_face'][()].T.astype(np.int64)
                af = float(m['frontal_area'])
                l2 = [float(np.linalg.norm(p[i] - t[i]) / np.linalg.norm(t[i])) for i in (0, 1)]
                w.writerow([name, k, repr(float(m['cd_label'])), repr(drag(V, F, p[0], p[1]) / af),
                            repr(drag(V, F, t[0], t[1]) / af), *map(repr, l2)])
    os.replace(tmp, out)


if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    if c == 'count':
        count()
    elif c == 'probe':
        probe()
    elif c == 'subset':
        subset(*a)
    elif c == 'parts':
        parts(a[0], a[1], int(a[2]), int(a[3]))
    elif c == 'rows':
        rows(*a)
    else:
        raise SystemExit(__doc__)
