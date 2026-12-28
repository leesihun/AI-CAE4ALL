"""Comparison with Ariadne's published test errors (rel-L1 %, paper/tables/full_results.tex -> joint_published.json).

  python joint_table.py parse <full_results.tex>          write joint_published.json
  python joint_table.py show runs/joint_a [--ckpt model] [--tex out.tex]       reads the files joint_eval.py wrote for that checkpoint

Columns of ours: every node is an input ('at nodes', scale stored with the token / scale decoded from the tokens) and
half of the nodes hidden, error on the hidden ones ('held-out nodes'). Storage: ours keeps d numbers per node, Ariadne
23 bits per patch, so only the bits per value printed next to each other make the errors comparable.
"""
import argparse
import json
import re
from pathlib import Path

EXCLUDE = {("olbc_sqh_rubber", "test"): [34, 77, 138, 223, 231]}     # as in joint_eval.py (not imported: it needs torch)
HERE = Path(__file__).resolve().parent
PUB = HERE / "joint_published.json"
IDS = ["riemann2d", "ieu2d_gauss", "awa2d_layer", "pdebench_cns2d", "alc2d_sin",
       "shear3d", "gencfd_tg3d", "gencfd_cloudshock3d", "well_tgc64", "well_mhd64",
       "awa2d_csin", "gaot_naca2412", "olbc_sqh_linear", "olbc_sqh_rubber", "airfrans", "hea2d_lsin",
       "nasa_crm", "drivaernet", "superwing", "emmi_wing_surf", "hiliftaeroml_surf", "shift_crash", "shift_pump", "drivaerml_surf",
       "emmi_wing_vol", "hiliftaeroml_vol", "superwing_vol", "drivaerml_vol"]


def parse(path):
    rows = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        c = [x.strip() for x in line.replace(r"\\", "").split("&")]
        if len(c) == 5 and re.fullmatch(r"[\d.]+", c[1]):
            rows.append(c)
    assert len(rows) == len(IDS), len(rows)
    out = {i: dict(label=c[0].replace("$^{*}$", ""), heldout="*" in c[0], bits=float(c[1]), ariadne=float(c[2]),
                   continuous=float(c[3]), fields_only=float(c[4])) for i, c in zip(IDS, rows)}
    PUB.write_text(json.dumps(out, indent=1), encoding="utf8")
    for i, v in out.items():
        print(f"{i:20s} {v}")


def load(run, ckpt, off):
    """{set: result} from <run>/<ckpt>/test[_off50][_sN][_nN]__<set>.json; of several files of a set the one with the most items.
    Other passes (_off90, _unk, _part16, _step.., _q..) have other names and never enter the table."""
    out = {}
    for p in sorted((Path(run) / ckpt).glob("test*__*.json")):
        m = re.fullmatch(r"test(_off50)?(_s\d+)?(_n\d+)?", p.stem.split("__")[0])
        if m and bool(m[1]) == off:
            for n, r in json.loads(p.read_text()).items():
                if n not in out or r["n_items"] > out[n]["n_items"]:
                    out[n] = r
    return out


def show(run, ckpt, tex):
    pub, at, off = json.loads(PUB.read_text(encoding="utf8")), load(run, ckpt, False), load(run, ckpt, True)
    assert at or off, f"no test files in {run}/{ckpt}"
    f = lambda v: "--" if v is None else f"{v:#.3g}"
    head = ("dataset", "bits", "Ariadne", "contin.", "ours, at nodes", "decoded scale", "held-out nodes", "items")
    print(("{:24s}" + "{:>16s}" * 7).format(*head))
    lines, typ = [], None
    names = {"grid2d": "2D grids", "grid3d": "3D grids", "mesh2d": "2D meshes and point clouds", "surface3d": "3D surfaces",
             "volume3d": "3D volume point clouds"}
    for i in IDS:
        if i not in at and i not in off:
            continue
        p, a, o = pub[i], at.get(i), off.get(i)
        v = [a and a["input"]["mean_relL1"], a and a["decoded"]["mean_relL1"], o and o["input"]["mean_relL1"]]
        r = a or o
        n_all = r["n_items_split"] - len(EXCLUDE.get((i, "test"), []))
        full = "" if min(q["n_items"] for q in (a, o) if q) == n_all else " (subset)"
        lab = p["label"] + ("*" if p["heldout"] else "")
        print(("{:24s}" + "{:>16s}" * 7).format(lab, f(p["bits"]), f(p["ariadne"]), f(p["continuous"]), *map(f, v),
                                                f"{r['n_items']}/{n_all}"))
        if r["type"] != typ:
            typ = r["type"]
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{names[typ]}}}}} \\")
        lines.append(" & ".join([p["label"].strip() + ("$^{*}$" if p["heldout"] else "") + full, f(p["bits"]), f(p["ariadne"]), f(p["continuous"]),
                                 *map(f, v)]) + r" \\")
    if tex:
        Path(tex).write_text("\n".join(lines) + "\n", encoding="utf8")
        print("wrote", tex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "show"])
    ap.add_argument("path")
    ap.add_argument("--ckpt", default="model")
    ap.add_argument("--tex", default=None)
    a = ap.parse_args()
    parse(a.path) if a.cmd == "parse" else show(a.path, a.ckpt, a.tex)
