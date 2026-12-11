# HI-MGN-V figure sources

Two figures, drawn in TikZ around renders of the real shell-buckling FE data.

| File | Content |
| --- | --- |
| `../fig_framework.pdf` | Framework: training row (q_phi -> z -> HI-MGN D -> y_hat vs y; p_theta fitted to z) and inference row (noise -> p_theta -> z^(k) -> the same D -> generated fields); shared networks aligned and linked |
| `../fig_architecture.pdf` | Architecture: (a) graph network D with the 4-6-8-6-4 V-cycle and latent modulation, (b) gated FiLM, (c) latent placements, (d) posterior encoder, (e) hybrid flow-matching prior |

Widths: 15 cm (framework), 16 cm (architecture); include them at `\textwidth`.
Captions: `figure_snippets.tex`. PNG (600 dpi) and SVG exports sit next to the PDFs.

## Placeholder to replace before submission

The four fields y_hat^(1..4) in the inference row of `fig_framework.pdf` are **FE draws 4, 0, 8
and 1 of out-of-range shape 150 (R = 80 mm)**, not HI-MGN-V output. To use real samples, save

```
data/online_generated.npz
  coords  (N, 3)       nominal coordinates of the new design
  edges   (2, E)       its mesh edges (the hierarchy drawn in the inference row is rebuilt from them)
  u       (K>=4, N, 3) generated displacement fields (mm)
```

and rebuild (below). `scripts/render_assets.py` then renders those fields, the new design and its
hierarchy instead, and prints which source it used.

## Data shown

| Where | Data |
| --- | --- |
| Training: c, FE result y | geometry g137 (R 111.2, t 1.94, L 260.7, Delta 2.25 mm; 37 unbuckled / 27 buckled draws), draw 30 |
| Inference: new design c* | out-of-range shape 150 (R = 80 mm) |
| HI-MGN boxes | FPS-Voronoi hierarchy, seed 42, recursive (4096 then 256 clusters), on the g137 mesh (training) and the shape-150 mesh (inference) |
| Architecture figure | g137 mesh and hierarchy, g137 draw 30; `stack*` renders (g137, g25) are kept for the earlier layout |

Field renders: true FE displacement magnified x4, coloured by |u| on one shared 0-14.5 mm scale.

## Rebuild

```
python extract_fig_data.py                       # needs h5py; reads dataset/probabilistic/*.h5 -> data/*.npz
python extract_fig_data.py g25 ood150draws
python scripts/render_assets.py                  # numpy, scipy, matplotlib -> assets/*.png
python scripts/render_arch_assets.py
pdflatex fig_framework.tex
pdflatex fig_architecture.tex                    # txfonts + helvet (Times text/math, Helvetica titles)
```
