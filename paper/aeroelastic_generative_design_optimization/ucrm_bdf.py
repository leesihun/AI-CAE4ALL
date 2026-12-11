"""Minimal reader for the Brooks et al. (2018) uCRM-9 wingbox BDF (GRID*, CQUADR, PSHELL*, MAT2*, SPC).
Returns numpy arrays; no analysis. Units SI."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np


def _fnum(s: str) -> float:
    s = s.strip().replace("D", "E")
    if not s:
        return 0.0
    m = re.fullmatch(r"([-+]?\d*\.?\d*)([-+]\d+)", s)           # Nastran short form 1.0-3
    return float(m.group(1) + "E" + m.group(2)) if m and not re.search("[eE]", s) and m.group(1) not in ("", "+", "-") else float(s)


def _cards(path):
    cur = None
    for ln in Path(path).read_text().splitlines():
        if not ln or ln[0] == "$":
            continue
        if ln[0] in "*+ " and cur is not None and (ln[0] in "*+" or ln.startswith("    ")):
            cur[1].append(ln)
            continue
        if cur:
            yield cur
        cur = (ln[:8].strip(), [ln])
    if cur:
        yield cur


def _fields(lines):
    out = []
    for k, ln in enumerate(lines):
        if lines[0][:8].strip().endswith("*"):                      # large field
            body = ln[8:] if k == 0 else ln[8:]
            out += [body[i:i + 16] for i in range(0, min(len(body), 64), 16)]
        else:
            body = ln[8:72]
            out += [body[i:i + 8] for i in range(0, len(body), 8)]
    return out


def read_wingbox(path):
    grids, quads, pshell, mat2, spc = {}, [], {}, {}, set()
    for name, lines in _cards(path):
        f = _fields(lines)
        if name == "GRID*":
            grids[int(f[0])] = (_fnum(f[2]), _fnum(f[3]), _fnum(f[4] if len(f) > 4 else "0"))
            # large field: GRID* id cp x y | * z cd ps seid -> x,y in first line, z in the second
            x, y = _fnum(f[2]), _fnum(f[3])
            z = _fnum(lines[1][8:24])
            grids[int(f[0])] = (x, y, z)
        elif name == "CQUADR":
            q = [int(v) for v in lines[0][8:].split()]
            quads.append(q[:6])                                     # eid pid g1..g4 (mcid last)
        elif name == "PSHELL*":
            f = _fields(lines)
            pshell[int(f[0])] = dict(mid1=int(f[1]), t=_fnum(f[2]), mid2=int(f[3]), i12=_fnum(f[4]),
                                     mid3=int(f[5]), ts=_fnum(f[6]), nsm=_fnum(f[7]), mid4=int(f[8]) if len(f) > 8 and f[8].strip() else 0)
        elif name == "MAT2*":
            f = _fields(lines)
            mat2[int(f[0])] = dict(G=[_fnum(v) for v in f[1:7]], rho=_fnum(f[7]))
        elif name == "SPC":
            spc.add(int(lines[0].split()[2]))
    ids = sorted(grids)
    return grids, np.array(quads), pshell, mat2, spc


if __name__ == "__main__":
    import sys
    p = sys.argv[1]
    grids, quads, pshell, mat2, spc = read_wingbox(p)
    print(len(grids), "grids", len(quads), "quads", len(pshell), "pshell", len(mat2), "mat2", len(spc), "spc")
    X = {k: np.array(v) for k, v in grids.items()}
    m = 0.0
    for e, pid, a, b, c, d in quads:
        A = 0.5 * np.linalg.norm(np.cross(X[c] - X[a], X[d] - X[b]))
        P = pshell[pid]
        m += A * (mat2[P["mid1"]]["rho"] * P["t"] + P["nsm"])
    print(f"wingbox shell mass (half wing) {m:.0f} kg  -> x2 = {2*m:.0f}   x1.5 = {3*m:.0f}  (paper: 34482 both wings incl. 1.5)")
