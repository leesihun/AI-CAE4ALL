"""LE/TE vs y of the uCRM-9 wing from the full-aircraft IGES (Parasolid, NURBS surfaces, entity 128).
Axes as in the BDF: x aft, y span, z up. Prints (y, x_LE, z_LE, x_TE, z_TE, chord)."""
import sys
from pathlib import Path
import numpy as np

IGS = Path(__file__).parent / "ucrm_raw/x/uCRM9/Geometry/uCRM_9_wbt.igs"


def read_surfaces(path):
    D, P = [], {}
    for ln in Path(path).read_text().splitlines():
        sec = ln[72:73]
        if sec == "D":
            D.append(ln)
        elif sec == "P":
            P.setdefault(int(ln[64:72]), []).append(ln[:64])
    surfs = []
    for k in range(0, len(D), 2):
        if int(D[k][:8]) != 128:
            continue
        de = k + 1
        v = "".join(P[de]).replace(";", ",").split(",")
        v = [s.strip() for s in v if s.strip()]
        K1, K2, M1, M2 = (int(v[i]) for i in range(1, 5))
        n1, n2 = K1 + 1, K2 + 1
        i = 10
        S = np.array(v[i:i + n1 + M1 + 1], float); i += n1 + M1 + 1
        T = np.array(v[i:i + n2 + M2 + 1], float); i += n2 + M2 + 1
        W = np.array(v[i:i + n1 * n2], float).reshape(n2, n1); i += n1 * n2
        C = np.array(v[i:i + 3 * n1 * n2], float).reshape(n2, n1, 3)
        surfs.append((M1, M2, S, T, W, C))
    return surfs


def _basis(n, p, U, u):
    """B-spline basis values N[len(u), n] (Cox-de Boor)."""
    N = np.zeros((len(u), len(U) - 1))
    for i in range(len(U) - 1):
        N[:, i] = ((U[i] <= u) & (u < U[i + 1])).astype(float)
    N[u >= U[-1], np.nonzero(U < U[-1])[0][-1]] = 1.0
    for d in range(1, p + 1):
        M = np.zeros((len(u), len(U) - 1 - d))
        for i in range(len(U) - 1 - d):
            a = U[i + d] - U[i]; b = U[i + d + 1] - U[i + 1]
            if a > 0: M[:, i] += (u - U[i]) / a * N[:, i]
            if b > 0: M[:, i] += (U[i + d + 1] - u) / b * N[:, i + 1]
        N = M
    return N[:, :n]


def evaluate(s, nu=120, nv=120):
    M1, M2, S, T, W, C = s
    n2, n1 = W.shape
    u = np.linspace(S[M1], S[-M1 - 1], nu); v = np.linspace(T[M2], T[-M2 - 1], nv)
    Bu = _basis(n1, M1, S, u); Bv = _basis(n2, M2, T, v)
    WC = C * W[..., None]
    num = np.einsum("vj,ui,jik->vuk", Bv, Bu, WC)
    den = np.einsum("vj,ui,ji->vu", Bv, Bu, W)
    return (num / den[..., None]).reshape(-1, 3)


if __name__ == "__main__":
    surfs = read_surfaces(IGS)
    print(len(surfs), "surfaces", file=sys.stderr)
    pts = np.vstack([evaluate(s) for s in surfs])
    print("bbox", pts.min(0), pts.max(0), file=sys.stderr)
    np.save(Path(__file__).parent / "ucrm_raw/wbt_points.npy", pts)
