"""Extract the FE samples drawn in the HI-MGN-V framework / architecture figures.

Reads dataset/probabilistic/ex3_shell_buckling{,_infer}.h5 and writes compact
.npz files next to this script (data/). Only plotting needs these files.

  geometry g9   (R 118.7, t 1.09, L 261.4, Delta 1.24 mm, lambda 0.85, P_b ~0.47)
  geometry g137 (R 111.2, t 1.94, L 260.7, Delta 2.25 mm, lambda 0.82, P_b ~0.41)
  geometry g25  (R 165.9, t 1.96, L 182.6, Delta 1.12 mm, lambda 0.86, P_b ~0.25)
  out-of-range shape 150 (R = 80 mm): nominal mesh, and FE draws 0-31
  (the FE draws stand in for generated fields until HI-MGN-V outputs are exported)
"""
import os, sys, h5py, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
DS = os.path.join(ROOT, 'dataset', 'probabilistic')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(OUT, exist_ok=True)


def dump_geometry(g, fname):
    f = h5py.File(os.path.join(DS, 'ex3_shell_buckling.h5'), 'r')
    sids = [g * 64 + k for k in range(64) if str(g * 64 + k) in f['data']]
    s0 = f['data'][str(sids[0])]
    nd = s0['nodal_data'][:, 0, :]
    coords = nd[0:3].T.astype(np.float32)
    thick, delta, ntype = nd[6], nd[7], nd[8].astype(np.int8)
    edges = s0['mesh_edge'][...].astype(np.int32)
    U, A, C, SIG, NAMES = [], [], [], [], []
    for sid in sids:
        U.append(f['data'][str(sid)]['nodal_data'][3:6, 0, :].T.astype(np.float16))
        lat = f['latent'][str(sid)]
        A.append(np.asarray(lat['amps_physical'][...], dtype=np.float32).ravel()[0])
        C.append(np.asarray(lat['centers'][...], dtype=np.float32).reshape(-1, 2)[0])
        SIG.append(float(lat.attrs['sigma']))
        NAMES.append(str(lat.attrs['name']))
    U = np.stack(U)                       # (K, N, 3)
    peak = np.sqrt((U.astype(np.float32) ** 2).sum(-1)).max(-1)
    np.savez_compressed(os.path.join(OUT, fname), coords=coords, edges=edges,
                        thickness=thick[0], delta=delta[0], node_type=ntype,
                        u=U, peak=peak, amp=np.array(A), center=np.array(C),
                        sigma=np.array(SIG), names=np.array(NAMES), sample_ids=np.array(sids))
    print(fname, 'N', coords.shape[0], 'E', edges.shape[1], 'K', len(sids),
          'Pb %.2f' % (peak > 5.17).mean(), flush=True)


def dump_infer_draws(shape, fname, draws=range(64)):
    """Nominal mesh + FE draws of one out-of-range shape (256 draws per shape)."""
    f = h5py.File(os.path.join(DS, 'ex3_shell_buckling_infer.h5'), 'r')
    s0 = f['data'][str(shape * 256)]
    nd = s0['nodal_data'][:, 0, :]
    U, P, A, C, NAMES = [], [], [], [], []
    for k in draws:
        sid = str(shape * 256 + k)
        u = f['data'][sid]['nodal_data'][3:6, 0, :].T
        U.append(u.astype(np.float16)); P.append(np.sqrt((u ** 2).sum(-1)).max())
        lat = f['latent'][sid]
        A.append(np.asarray(lat['amps_physical'][...], dtype=np.float32).ravel()[0])
        C.append(np.asarray(lat['centers'][...], dtype=np.float32).reshape(-1, 2)[0])
        NAMES.append(str(lat.attrs['name']))
    np.savez_compressed(os.path.join(OUT, fname), coords=nd[0:3].T.astype(np.float32),
                        edges=s0['mesh_edge'][...].astype(np.int32),
                        thickness=nd[6][0], delta=nd[7][0], node_type=nd[8].astype(np.int8),
                        u=np.stack(U), peak=np.array(P), amp=np.array(A), center=np.array(C),
                        names=np.array(NAMES))
    print(fname, 'N', nd.shape[1], 'K', len(U), 'Pb %.2f' % (np.array(P) > 5.17).mean(), flush=True)


def dump_nominal_infer(shape, fname):
    f = h5py.File(os.path.join(DS, 'ex3_shell_buckling_infer.h5'), 'r')
    s0 = f['data'][str(shape * 256)]
    nd = s0['nodal_data'][:, 0, :]
    np.savez_compressed(os.path.join(OUT, fname), coords=nd[0:3].T.astype(np.float32),
                        edges=s0['mesh_edge'][...].astype(np.int32),
                        thickness=nd[6][0], delta=nd[7][0], node_type=nd[8].astype(np.int8),
                        name=str(f['latent'][str(shape * 256)].attrs['name']))
    print(fname, 'N', nd.shape[1], flush=True)


if __name__ == '__main__':
    which = sys.argv[1:] or ['g9', 'g137', 'ood150']
    if 'g9' in which:
        dump_geometry(9, 'g9.npz')
    if 'g137' in which:
        dump_geometry(137, 'g137.npz')
    if 'ood150' in which:
        dump_nominal_infer(150, 'ood150.npz')
    if 'g25' in which:
        dump_geometry(25, 'g25.npz')
    if 'ood150draws' in which:
        dump_infer_draws(150, 'ood150_draws.npz', draws=range(32))
