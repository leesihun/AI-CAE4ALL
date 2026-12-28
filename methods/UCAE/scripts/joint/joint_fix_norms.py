"""Ariadne's released centre and scale in the manifest of a converted set, for the sets whose own values differ in the
third digit because another number of converter processes drew another random subset of the points (robust norm).

  python -I -X utf8 joint_fix_norms.py <root> <out> olbc_sqh_rubber well_tgc64 emmi_wing_vol
      reads <root>/<set>/manifest.json, writes <out>/<set>/manifest.json and _COMPLETE (new files, <root> is not changed)
Same record as Ariadne's own `finalize --norm-from` (format.py): norm, norm_source, norm_restored. No value of the data
changes: the shards do not depend on centre and scale.
"""
import hashlib
import json
import sys
from pathlib import Path

CFG = Path(__file__).resolve().parents[4] / "dataset/foundation_model/_ariadne_repo/weights/config.json"

root, out = Path(sys.argv[1]), Path(sys.argv[2])
rel = json.loads(CFG.read_text())["transforms"]
for n in sys.argv[3:]:
    if (out / n / "manifest.json").exists():
        raise SystemExit(f"{out / n} exists")
    m = json.loads((root / n / "manifest.json").read_text())
    done = json.loads((root / n / "_COMPLETE").read_text())
    r = rel[n]["fields"]
    names = m["fields"] + (m["static_fields"] or [])
    assert set(r) == set(names) and not m.get("norm_restored"), n
    own = {f: list(m["norm"][f]) for f in names}
    for f in names:
        st, (c, s) = m["stats"][f], (float(r[f]["center"]), float(r[f]["scale"]))
        z = max(abs(st["min"] - c), abs(st["max"] - c)) / s
        assert abs(z / r[f]["zmax"] - 1) < 1e-9, (n, f, z, r[f]["zmax"])            # only for the same training data
        m["norm"][f] = [c, s]
        print(f"{n:16s} {f:12s} centre {own[f][0]:.9g} -> {c:.9g} ({(own[f][0] - c) / s:+.1e} scales)  scale {own[f][1]:.9g} -> {s:.9g} ({own[f][1] / s - 1:+.1e})")
    m["norm_source"] = {f: f"restored ({m['norm_source'][f]})" for f in names}
    m["norm_restored"] = dict(source="released weights/config.json", fields={f: dict(r[f]) for f in names},
                              computed_from_converted_splits=own)
    (out / n).mkdir(parents=True)
    p = out / n / "manifest.json"
    p.write_text(json.dumps(m, indent=1))
    if "manifest_md5" in done:
        done["manifest_md5"] = hashlib.md5(p.read_bytes()).hexdigest()
    (out / n / "_COMPLETE").write_text(json.dumps(done))
