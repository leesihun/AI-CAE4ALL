"""Shared loaders for the original uCRM-9 coarse FE model (structure, SPC, CONM2/RBE masses) and the IGES OML."""
import re
from pathlib import Path
import numpy as np


class Model:
    def __init__(self, P):
        import sys
        sys.path.insert(0, str(P))
        from ucrm_bdf import read_wingbox, _fnum
        self._fnum = _fnum
        self.P = Path(P)
        self.F = self.P / "ucrm_raw/x/uCRM9/Mesh/Coarse/FEM"
        bdf = self.F / "uCRM-9_wingbox_coarse.bdf"
        txt = bdf.read_text()
        fams = re.findall(r"family\s+(\S+)", txt)
        grids, quads, pshell, mat2, spc = read_wingbox(bdf)
        pids = sorted(pshell); fam = {pid: fams[i] for i, pid in enumerate(pids)}
        self.gid = np.array(sorted(grids)); self.gix = {g: i for i, g in enumerate(self.gid)}
        self.XYZ = np.array([grids[g] for g in self.gid], float)
        gix = self.gix
        self.Q = np.array([[gix[a], gix[b], gix[c], gix[d]] for e, pid, a, b, c, d in quads])
        self.QK = np.array([self.kind(fam[q[1]]) for q in quads])
        self.QR = np.array([int(re.search(r"RIB\.(\d+)", fam[q[1]]).group(1)) if "RIB." in fam[q[1]] else -1 for q in quads])
        V = self.XYZ[self.Q]
        self.QA = 0.5 * np.linalg.norm(np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1]), axis=1)
        self.QRHO = np.array([mat2[pshell[q[1]]["mid1"]]["rho"] * pshell[q[1]]["t"] + pshell[q[1]]["nsm"] for q in quads])
        self.QT = np.array([pshell[q[1]]["t"] for q in quads])
        self.QC = V.mean(1)
        # SPC by DOF set
        self.spc = {}
        for ln in txt.splitlines():
            if ln.startswith("SPC "):
                self.spc.setdefault(ln[24:32].strip(), []).append(gix[int(ln[16:24])])
        self.spc = {k: np.array(v) for k, v in self.spc.items()}
        # tables
        tab = np.loadtxt(self.P / "ucrm_planform_table.txt")
        self.ty, self.txle, self.txte = tab[:, 0], tab[:, 1], tab[:, 3]

    @staticmethod
    def kind(f):
        if "U_SKIN" in f: return "us"
        if "L_SKIN" in f: return "ls"
        if "LE_SPAR" in f: return "fs"
        if "TE_SPAR" in f: return "rs"
        if "RIB." in f: return "rib"
        return "mnt"

    def nodes_of(self, mask):
        return np.unique(self.Q[mask].ravel())

    def xle(self, y): return np.interp(y, self.ty, self.txle)
    def xte(self, y): return np.interp(y, self.ty, self.txte)
    def chord(self, y): return self.xte(y) - self.xle(y)

    def spar(self, k):
        """front ('fs') / rear ('rs') spar web: unique span stations y, x there, mesh web height there."""
        A = self.XYZ[self.nodes_of(self.QK == k)]
        yy = np.round(A[:, 1], 2); u = np.unique(yy)
        return (u, np.array([A[yy == v, 0].mean() for v in u]),
                np.array([A[yy == v, 2].max() - A[yy == v, 2].min() for v in u]))

    def rib_ends(self):
        out = {}
        for r in range(49):
            A = self.XYZ[self.nodes_of(self.QR == r)]
            out[r] = (A[A[:, 0].argmin(), :2], A[A[:, 0].argmax(), :2])
        return out

    # ------------------------------------------------------------ mass files
    @staticmethod
    def _cards(path):
        cur = None
        for ln in Path(path).read_text().splitlines():
            if not ln.strip() or ln[0] == "$": continue
            if ln[0] in "*+ " and cur is not None:
                cur[1].append(ln); continue
            if cur: yield cur
            cur = (ln[:8].strip(), [ln])
        if cur: yield cur

    @staticmethod
    def _fields(lines):
        large = lines[0][:8].strip().endswith("*"); w = 16 if large else 8; out = []
        for ln in lines:
            body = ln[8:72]; out += [body[i:i + w].strip() for i in range(0, len(body), w)]
        return out

    def masses(self, fn):
        """-> dict(grid xyz of the file's own grids, conm2 list of (node, m), rbe3 list of (ref, [wing nodes]), rbe2 list of (gn, [gm]))"""
        g, conm2, rbe3, rbe2 = {}, [], [], []
        for name, lines in self._cards(self.F / fn):
            f = self._fields(lines)
            if name.startswith("GRID"):
                g[int(f[0])] = np.array([self._fnum(f[2]), self._fnum(f[3]), self._fnum(f[4])])
            elif name == "CONM2":
                conm2.append((int(f[1]), self._fnum(f[3])))
            elif name == "RBE3":
                v = [s for s in f if s != ""]
                rbe3.append((int(v[1]), [int(s) for s in v[5:] if s.isdigit() and int(s) in self.gix]))
            elif name == "RBE2":
                v = [s for s in f if s != ""]
                rbe2.append((int(v[1]), [int(s) for s in v[3:] if s.isdigit()]))
        return dict(g=g, conm2=conm2, rbe3=rbe3, rbe2=rbe2)

    def xyz(self, node, extra=None):
        if node in self.gix: return self.XYZ[self.gix[node]]
        return extra[node]


def oml(P, n=240):
    """Upper / lower wing OML z(x, y) from the IGES NURBS (surfaces 25/10/15 upper, 4/11/17 lower: centre, inboard, outboard)."""
    import sys
    sys.path.insert(0, str(P))
    from ucrm_planform import read_surfaces, evaluate
    from scipy.interpolate import LinearNDInterpolator
    srf = read_surfaces(Path(P) / "ucrm_raw/x/uCRM9/Geometry/uCRM_9_wbt.igs")
    U = np.vstack([evaluate(srf[k], n, n) for k in (25, 10, 15)])
    L = np.vstack([evaluate(srf[k], n, n) for k in (4, 11, 17)])
    return LinearNDInterpolator(U[:, :2], U[:, 2]), LinearNDInterpolator(L[:, :2], L[:, 2])
