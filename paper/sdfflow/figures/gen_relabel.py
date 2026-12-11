"""English relabel of shape figures whose 3D tiles can no longer be re-rendered bit-for-bit.

The labels are drawn by gen_shapes.compose with the same geometry (so every label lands where the original
Korean one was), the tiles are left white, and then every tile rectangle is copied pixel-for-pixel from the
original Korean PNG (kept in junk/sdfflow_figs_ko_1205/). Nothing inside a tile changes.

  fig_csweep.png    input volumes (junk/sdfflow_followup/.../vols) are gone; labels come from
                    data/shape_panels.json ("fig_csweep.png": body and hole counts measured when it was drawn)
  fig_data_ex3.png  gen_shapes.py fig_data_ex3 picks the same shapes and counts, but today's raw-mesh repair
                    renders castle nuts 0/1 and locknut 195 differently, so the original tiles are kept
  fig_default_native.png  no generator; the three row titles are overpainted (panels unchanged)

Run from any directory:  python paper/sdfflow/figures/gen_relabel.py [fig_csweep] [fig_data_ex3]
"""
import json
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_shapes as G  # noqa: E402

KO = HERE.parents[2] / "junk/sdfflow_figs_ko_1205"
DPI = 250


def tile_rects(nr, nc, W=7.1, lw=0.95, lab_h=0.24, head_h=0.2, **_):
    cw = (W - lw) / nc
    rh = cw + lab_h
    for r in range(nr):
        top = head_h + r * rh + lab_h
        for c in range(nc):
            left = lw + c * cw
            yield int(round(left * DPI)), int(round(top * DPI)), int((left + cw) * DPI), int((top + cw) * DPI)


def relabel(out, row_labels, cell_labels, red, col_labels, **kw):
    nr, nc = len(cell_labels), len(cell_labels[0])
    white = np.ones((8, 8, 3))
    tmp = pathlib.Path(tempfile.mkdtemp())
    here0, G.HERE = G.HERE, tmp
    try:
        G.compose([[white] * nc for _ in range(nr)], out, row_labels, cell_labels, red, col_labels, **kw)
    finally:
        G.HERE = here0
    new = np.asarray(Image.open(tmp / out).convert("RGB")).copy()
    old = np.asarray(Image.open(KO / out).convert("RGB"))
    assert new.shape == old.shape, (new.shape, old.shape)
    for x0, y0, x1, y1 in tile_rects(nr, nc, **kw):
        new[y0:y1, x0:x1] = old[y0:y1, x0:x1]
    Image.fromarray(new).save(HERE / out)
    (tmp / out).unlink()
    tmp.rmdir()


def fig_csweep():
    log = json.loads((HERE / "data/shape_panels.json").read_text(encoding="utf-8"))["fig_csweep.png"]
    cells, red = [], []
    for row in log:
        cells.append([]), red.append([])
        for s in row:
            if s in ("empty", "비어 있음"):
                cells[-1].append("empty"), red[-1].append(True)
                continue
            n, g = s.split()[1], s.split()[3]  # "<bodies-word> N <genus-word> G"
            cells[-1].append(f"bodies {n}\ngenus {g}"), red[-1].append(n != "1")
    rows = [f"{G.ARM_LAB[a]}\nguidance {cfg}" for a in ("kl1e-6", "kl1e-8", "kl1e-10") for cfg in (1, 2)]
    cols = [f"α {a:g}" for a in np.linspace(0, 1, 9)]
    relabel("fig_csweep.png", rows, cells, red, cols, lw=1.0, row_fs=6.4)


def fig_data_ex3():
    picks = json.loads((HERE / "data/shape_panels.json").read_text(encoding="utf-8"))["fig_data_ex3.picks"]
    name = {"z": "hole axis z (upright)", "x": "hole axis x (lying)", "y": "hole axis y (lying)", "obl": "oblique"}
    labs = [[name[a] for _, a, _ in picks[0::2]], [name[a] for _, a, _ in picks[1::2]]]
    count = {"Hexagonal nuts": 824, "Locknuts": 196, "Castle nuts": 181, "Slotted nuts": 59, "Square nuts": 45}
    cols = [f"{G.KCLS[c]} ({count[c]})" for c, _, _ in picks[0::2]]
    relabel("fig_data_ex3.png", ["common\norientation", "other\norientation"], labs, None, cols,
            W=6.3, lw=0.75, lab_h=0.16, cell_fs=6.5)


def fig_default_native():
    """Native-sampler renders (no generator script survives): only the three Korean row titles are replaced.

    Each title sits on plain white between the frames, so its band is painted white and the English title is
    drawn centred at the same height in DejaVu Sans (matplotlib's font); the panels are untouched.
    """
    from matplotlib import font_manager
    from PIL import ImageDraw, ImageFont
    im = Image.open(KO / "fig_default_native.png").convert("RGBA")
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 21)
    draw = ImageDraw.Draw(im)
    titles = [(45, 68, "DeepJEB bracket: bodies (sample 0, midpoint, sample 1) = [1, 1, 1]"),
              (354, 375, "DrivAerML car: bodies (sample 0, midpoint, sample 1) = [7, 6, 5]"),
              (632, 653, "MCB nut: bodies (sample 0, midpoint, sample 1) = [1, 2, 1]")]
    for y0, y1, text in titles:
        draw.rectangle([0, y0 - 4, im.width - 1, y1 + 3], fill=(255, 255, 255, 255))
        draw.text((im.width / 2, (y0 + y1) / 2), text, font=font, fill=(0, 0, 0, 255), anchor="mm")
    im.save(HERE / "fig_default_native.png")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig_csweep", "fig_data_ex3", "fig_default_native"]:
        globals()[name]()
