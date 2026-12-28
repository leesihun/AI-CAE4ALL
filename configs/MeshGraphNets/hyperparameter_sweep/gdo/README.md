# gdo sweep (B300): surrogates of the design-optimization paper, 3 seeds each

Deterministic HI-MGN surrogates that map a surface mesh to the solved field, trained with and
without re-meshed copies of the training cases, and scored on geometries that no training saw.
Every number of the paper's surrogate-accuracy tables comes from this folder. The design loops
(search, FEA, CFD) are not here: they use the seed-42 runs on aarl.

| command (from the repo root) | jobs | per card | data to copy | disk while running |
| --- | --- | --- | --- | --- |
| `bash configs/MeshGraphNets/hyperparameter_sweep/gdo/run_bracket.sh` | 6 settings x 3 seeds = 18 | 3 | 5.4 GB, 6 files | 60 GB |
| `bash configs/MeshGraphNets/hyperparameter_sweep/gdo/run_vehicle.sh` | 3 settings x 3 seeds = 9 | 1 | about 118 GB, 6 files | 420 GB |

The two commands are independent: one node or two, any order, also at the same time on
different cards (`--gpus`).

## Before the first start

1. `git pull` on the node (this folder and the `training_seed` key of MeshGraphNets; the run
   command stops with a message if the code is older).
2. Copy the data files into `dataset/deterministic/`. They are not in git.

| file | bytes | md5 | used by |
| --- | --- | --- | --- |
| `ex10_deepjeb_ver.h5` | 357,694,659 | `214e2118066d0ed5c44142abc8c7da93` | bracket training |
| `ex10_deepjeb_ver_fxcl.h5` | 1,116,658,637 | `8f1a5bb5283a7c84815ca11523c35b79` | bracket training |
| `ex10_deepjeb_ver_fxmx.h5` | 1,121,340,400 | `560f5eef679a078ff3292c30affd47ef` | bracket training |
| `ex10_deepjeb_ver_infer.h5` | 88,811,044 | `afc00c526b8bd5f49750bec786b6e685` | bracket scoring |
| `ex10_deepjeb_ver_infer_fxcl.h5` | 1,335,416,165 | `420278dad89507e3d5c8021c0243b0a0` | bracket scoring |
| `ex10_deepjeb_ver_infer_fxmx.h5` | 1,344,459,393 | `c57a2fe86add6f2c0b576766ee11967f` | bracket scoring |
| `ex11_drivaernetpp.h5` | 12,201,061,970 | `51fc62ca78148b73748ce8ca7990ae15` | vehicle training |
| `ex11_drivaernetpp_fx.h5` | 41,656,949,536 | `8623917f4980526fbd56c32b70a261e4` | vehicle training |
| `ex11_drivaernetpp_fxmx.h5` | 41,868,141,036 | `a7bba30edd32a1b2ff2cdb8a1d0fe5ed` | vehicle training |
| `ex11_drivaernetpp_infer.h5` | 2,167,557,335 | `baab34a03e9975dbab417275feb64a5c` | vehicle scoring |
| `ex11_drivaernetpp_infer_fx.h5` | 10,890,849,722 | `3afd25e95827bcd832b7cddd4c72b1f9` | vehicle scoring |
| `ex11_drivaernetpp_infer_fxmx.h5` | 10,984,361,311 | `b72ec1e46bc5c0bf590c8b2c5d9fe5b5` | vehicle scoring |

The run command checks presence and size of every file, free disk, the cards and the launcher's
`--check` of every setting before it starts anything; `--check` does only that. Then it leaves
the terminal (you can log out).

Cards that other programs use are shared. The check lists each card's free memory and leaves out
only a card on which CUDA cannot start at all (memory full, exclusive compute mode). If a card has
little free memory, `--slots 1` runs one job per card, or `--gpus` picks the cards.

## While it runs, and what to type back

```bash
python configs/MeshGraphNets/hyperparameter_sweep/gdo/brief.py          # the block to type back
python configs/MeshGraphNets/hyperparameter_sweep/gdo/brief.py --jobs   # every job: state, card, epoch, min/epoch
```

`brief.py` works at any time; the run log (`output/b300_gdo/run_<lane>.log`) ends with the same
block. Its docstring explains every field. The first line has the hours left once two epochs of a
job are done; the training time on B300 is not measured yet.

The same run command again is always right: finished jobs are skipped, a cut-off training goes on
from its last resume state (at most about 30 min lost), failed jobs are tried again, and scoring
files that arrive later are scored then. `--stop` starts nothing new, `--kill` ends this lane
only, `--jobs seed_s42,seed_s43` runs a part, `--slots N` changes the number per card.

## Settings

"Re-mesh" = a new surface mesh of a training case that is already solved; the solved field is
interpolated onto it, no new FEA / CFD. Bracket: 1365 training cases, vehicle: 3624.

| setting | paper name | training data | epochs |
| --- | --- | --- | --- |
| `orig` | Orig | the original meshes | 160 |
| `seed` | Remesh-seed | + 3 re-meshes of the unchanged surface, 5000 nodes | 40 |
| `nodes` | Remesh-nodes | + 3 re-meshes of the unchanged surface, 3500-7000 nodes | 40 |
| `seed1` | Remesh-seed, 1 re-mesh | + 1 instead of 3 | 80 |
| `flat_orig`, `flat_seed` | flat MGN | as `orig`, `seed`, without the coarse levels | 160, 40 |
| `v_orig` | Orig | vehicle, the original 50,000-node meshes | 60 |
| `v_seed` | Remesh-seed | + 3 re-meshes of the unchanged surface, 50,000 nodes | 15 |
| `v_nodes` | Remesh-nodes | + 3 re-meshes, 35,000-70,000 nodes | 15 |

Every setting of one lane makes the same number of optimizer updates (bracket 218,400, vehicle
217,440) with the same recipe; only the data differ. `split_seed` 42 for all: the seeds
(`training_seed` 42-44) are repeats on one split. Validation and test parts hold original meshes
only, and a re-mesh always stays in the split part of its parent case.

Scoring sets: the 423 bracket geometries (805 vehicles) of the separate `_infer` files, on the mesh
the label was made for, and on fresh re-meshes of the unchanged surface: `_fxcl` / `_fx` with the
training node count, `_fxmx` with varied node counts. 16 re-meshes per bracket, 4 per vehicle.

## Files

- `make_sweep.py` writes every config and `jobs.json`; change settings there. `jobs.json` also
  holds the expected file sizes.
- `run.py` is the queue runner (`run_bracket.sh`, `run_vehicle.sh` call it), `tools.py` its HDF5
  helpers, `brief.py` the numbers.
- `pilot_ids.txt`: the 60 held-out geometries on which the number of re-meshes was chosen; the
  brief also gives the error without them.
- Output: `output/b300_gdo/` (checkpoints in `<job>/model.pth`, scores in `rows/<job>/<set>/`).
