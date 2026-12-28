"""Ariadne's released normalisation records: write the JSON for `finalize --norm-from`, or compare them with ours.

  python joint_norm.py write out.json
  python joint_norm.py compare G:/CAE_datasets/ariadne_joint [names]
      zmax = largest |x - center| / scale over the training items (Ariadne's center and scale), so an equal zmax to many
      digits means that the same training items were converted. Center and scale: exact for the norm 'standard' (mean and
      standard deviation of all points); for 'robust' / 'clipped' they come from a random subset of the points that depends
      on the number of converter processes and on the order of the points, so they are only close.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ["ARIADNE_REPO"] if "ARIADNE_REPO" in os.environ else Path(__file__).resolve().parents[4] / "dataset/foundation_model/_ariadne_repo")
CFG = REPO / "weights/config.json"


def main():
    cfg = json.loads(CFG.read_text())
    if sys.argv[1] == "write":
        out = {n: dict(fields=r["fields"], source="released weights/config.json") for n, r in cfg["transforms"].items()}
        Path(sys.argv[2]).write_text(json.dumps(dict(datasets=out), indent=1))
        return
    root = Path(sys.argv[2])
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else [n for n in cfg["transforms"] if (root / n / "_COMPLETE").exists()]
    for n in names:
        m = json.loads((root / n / "manifest.json").read_text())
        for f, r in cfg["transforms"][n]["fields"].items():
            st = m["stats"][f]                           # over all points of the training items
            z = max(abs(st["min"] - r["center"]), abs(st["max"] - r["center"])) / r["scale"] if "min" in st else float("nan")
            c, sc = ((m.get("norm_restored") or {}).get("computed_from_converted_splits") or m["norm"])[f]
            same = abs(z / r["zmax"] - 1) < 1e-6
            exact = abs(c - r["center"]) <= 1e-6 * r["scale"] and abs(sc / r["scale"] - 1) < 1e-6
            print(f"{n:22s} {f:12s} zmax {z:.9g} / {r['zmax']:.9g}  {'SAME' if same else 'DIFFERENT'}   "
                  f"center off by {abs(c - r['center']) / r['scale']:.1e} scales, scale ratio {sc / r['scale']:.9f}{'  (exact)' if exact else ''}")


main()
