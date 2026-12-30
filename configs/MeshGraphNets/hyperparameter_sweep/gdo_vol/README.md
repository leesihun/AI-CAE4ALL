# gdo_vol sweep (B300): volume-graph surrogates of the design-optimization paper, 3 seeds each

Deterministic HI-MGN surrogates that map a **volume** mesh (surface nodes + interior tetrahedron
nodes) to the solved field, trained with and without re-meshed copies of the training cases, and
scored on geometries that no training saw. Every number of the paper's surrogate-accuracy tables
comes from this folder. The design loops (generation, screening, FEA) are not here: they use the
seed-42 runs on aarl. Replaces `../gdo/` (surface graphs, 12-23).

| command (from the repo root) | jobs | per card | data to copy | disk while running |
| --- | --- | --- | --- | --- |
| `bash configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/run_bracket.sh` | 7 settings x 3 seeds = 21 | 3 | 27 GB, 7 files | 60 GB |
| `bash configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/run_wheel.sh` | 4 settings x 3 seeds = 12 | 3 | 62 GB, 7 files | 250 GB |

The two commands are independent: one node or two, any order, also at the same time on
different cards (`--gpus`).

## Before the first start

1. `git pull` on the node.
2. Copy the data files into `dataset/deterministic/`. They are not in git.

| file | bytes | md5 | used by |
| --- | --- | --- | --- |
| `ex10_deepjeb_vol.h5` | 1,196,332,128 | `092e6bbb0da404eea4ce937bccfa4c65` | bracket training |
| `ex10_deepjeb_vol_fxcl.h5` | 4,075,130,454 | `c409fa78b409f2bd3a1e4e300291c987` | bracket training |
| `ex10_deepjeb_vol_fxmx.h5` | 4,131,734,335 | `05b5aa2f00b38c1492b9c29b63e5b20f` | bracket training |
| `ex10_deepjeb_vol_infer.h5` | 302,767,812 | `8f412dedef2471834ed7cb726ef6c64f` | bracket scoring |
| `ex10_deepjeb_vol_infer_fxcl.h5` | 5,122,581,353 | `adfd20fd9096c67828575fb62f44e610` | bracket scoring |
| `ex10_deepjeb_vol_infer_fxmx.h5` | 5,209,965,569 | `190da712e4cb68716c7d65040480978a` | bracket scoring |
| `ex10_deepjeb_vol_fxboth.h5` | 7,010,709,676 | `f686f65502c95b4555bcd11badad3c46` | bracket training |
| `ex11_deepwheel_vol.h5` | 2,479,657,883 | `113833feeeccb64dc038c7d7be98b724` | wheel training |
| `ex11_deepwheel_vol_fxcl.h5` | 9,918,335,269 | `dcb694f5c766d4ef6cd855fdbe3c91e2` | wheel training |
| `ex11_deepwheel_vol_fxmx.h5` | 9,998,853,065 | `48e69ed6ab6113321ec78cb78f185c63` | wheel training |
| `ex11_deepwheel_vol_fxboth.h5` | 17,437,503,074 | `e815c021b30605fbf756fe662add67a8` | wheel training |
| `ex11_deepwheel_vol_infer.h5` | 623,239,182 | `2e8422ad5c9304927688114c938f022b` | wheel scoring |
| `ex11_deepwheel_vol_infer_fxcl.h5` | 10,594,787,062 | `e1afd041d9fd7dde586ff5a2c8a3e17e` | wheel scoring |
| `ex11_deepwheel_vol_infer_fxmx.h5` | 10,756,411,588 | `430f8306961c9579b4e7c2f17b560c5c` | wheel scoring |

The run command checks presence and size of every file, free disk, the cards and the launcher's
`--check` of every setting before it starts anything; `--check` does only that. Then it leaves
the terminal (you can log out). Cards that other programs use are shared; `--slots 1` runs one
job per card, `--gpus` picks the cards.

## While it runs, and what to type back

```bash
python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py          # the block to type back
python configs/MeshGraphNets/hyperparameter_sweep/gdo_vol/brief.py --jobs   # every job: state, card, epoch, min/epoch
```

`brief.py` works at any time; the run log (`output/b300_gdo_vol/run_<lane>.log`) ends with the
same block. Its docstring explains every field.

The same run command again is always right: finished jobs are skipped, a cut-off training goes on
from its last resume state (at most about 30 min lost), failed jobs are tried again, and scoring
files that arrive later are scored then. `--stop` starts nothing new, `--kill` ends this lane
only, `--jobs seed_s42,seed_s43` runs a part, `--slots N` changes the number per card.

## Settings

"Re-mesh" = a new mesh of a training case that is already solved, the geometry unchanged; the
solved field is interpolated onto it, no new FEA. Bracket: 1365 training cases, wheel: about 578 (80 % of the 722 wheels in the training file).

| setting | paper name | training data | epochs |
| --- | --- | --- | --- |
| `orig` | Orig | bracket, the base volume meshes (surface decimated to about 5000 nodes, filled with tetrahedra) | 160 |
| `seed` | Remesh-seed | + 3 re-meshes, new decimation seed, 5000 surface nodes | 40 |
| `nodes` | Remesh-nodes | + 3 re-meshes, 3500-7000 surface nodes | 40 |
| `both` | Remesh-both | + the 3 of `seed` and the 3 of `nodes` (6 per case) | 23 |
| `seed1` | Remesh-seed, 1 re-mesh | + 1 instead of 3 | 80 |
| `flat_orig`, `flat_seed` | flat MGN | as `orig`, `seed`, without the coarse levels | 160, 40 |
| `w_orig` | Orig | wheel, the base tet4 mesh (about 33,000 nodes) | 378 |
| `w_seed` | Remesh-seed | + 3 re-meshes, turned, new gmsh seed | 94 |
| `w_nodes` | Remesh-nodes | + 3 re-meshes, turned, element size x0.874-1.153 | 94 |
| `w_both` | Remesh-both | + the 3 of `w_seed` and the 3 of `w_nodes` (6 per wheel) | 54 |

Every setting of one lane makes about the same number of optimizer updates (bracket 218,400,
`both` 219,765; wheel 218,400, `w_seed`/`w_nodes` 217,140) with the same recipe; only the data
differ. `split_seed` 42 for all: the seeds (`training_seed` 42-44) are repeats on one split.
A re-mesh always stays in the split part of its parent case (`split_group_attr parent`); bracket
validation and test parts hold base meshes only, wheel ones also the re-meshes of their wheels.

Scoring sets: the 423 held-out bracket geometries and the 182 held-out wheels, each on its base
mesh and on 16 fresh re-meshes of each kind (`_infer_fxcl`, `_infer_fxmx`; these files also
hold the base mesh). Bracket quantity: largest vertical displacement. Wheel: radial deflection,
cornering compliance, volume-weighted von Mises p99.9 per load case, against our FEA.

## Files

- `make_sweep.py` writes every config and `jobs.json`; change settings there (`--sizes` reads the
  file sizes from `dataset/deterministic/`). `jobs.json` also holds the expected file sizes.
- `run.py` is the queue runner (`run_bracket.sh`, `run_wheel.sh` call it), `tools.py` its HDF5
  helpers, `wheelq.py` the wheel quantities (same formulas as the paper's FEA scripts), `brief.py`
  the numbers.
- `pilot_ids.txt`: the 60 held-out geometries on which the number of re-meshes was chosen; the
  brief also gives the error without them.
- Output: `output/b300_gdo_vol/` (checkpoints in `<job>/model.pth`, scores in `rows/<job>/<set>/`).
