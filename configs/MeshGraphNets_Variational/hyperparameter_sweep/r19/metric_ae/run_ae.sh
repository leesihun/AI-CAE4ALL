#!/usr/bin/env bash
# Train the three evaluation autoencoders (eflow, shell, wing), one GPU each, in parallel.
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r19/metric_ae/run_ae.sh
#   GPUS="0 2 4" HOURS=2 bash .../run_ae.sh        (defaults shown)
#
# Needs dataset/probabilistic/{ex4_ellipseflow,ex3_shell_buckling,ex5_wing}.h5 (the r19 training files).
# Writes output/metric_ae/{eflow,shell,wing}_ae.pt + _train.log + _stdout.log.
# Ends with one line per dataset to TYPE BACK.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../../.." && pwd)"
cd "$ROOT"
GPUS=(${GPUS:-0 2 4})
HOURS="${HOURS:-2}"
DS=(eflow shell wing)
OUT="$ROOT/output/metric_ae"
mkdir -p "$OUT"
PY="${MGNV_PYTHON:-}"
[ -n "$PY" ] || PY="$(${PYTHON:-python} -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
print(LocalSettings.load(Path('.')).resolve_python('meshgraphnets-v', 'meshgraphnets_variational'))
")" || { echo "set MGNV_PYTHON (torch + h5py)"; exit 2; }
echo "python $PY, GPUs ${GPUS[*]}, ${HOURS} h each, out $OUT"
for f in ex4_ellipseflow.h5 ex3_shell_buckling.h5 ex5_wing.h5; do
    [ -e "dataset/probabilistic/$f" ] || { echo "MISSING dataset/probabilistic/$f"; exit 2; }
done
pids=()
for i in 0 1 2; do
    d="${DS[$i]}"; g="${GPUS[$i]}"
    CUDA_VISIBLE_DEVICES="$g" nohup "$PY" -B "$HERE/train_ae.py" --dataset "$d" --hours "$HOURS" --ckpt \
        > "$OUT/${d}_stdout.log" 2>&1 &
    pids+=($!)
    echo "  $d on GPU $g  pid $!  log $OUT/${d}_stdout.log"
done
echo "follow: tail -f $OUT/*_stdout.log"
for p in "${pids[@]}"; do wait "$p"; done
echo
echo "================ TYPE THIS BACK ================"
for d in "${DS[@]}"; do
    "$PY" - "$OUT" "$d" <<'PY'
import sys, os, re
out, d = sys.argv[1], sys.argv[2]
log = open(os.path.join(out, f"{d}_stdout.log")).read()
ep = re.findall(r"epoch (\d+)/(\S+) train mse ([\d.e-]+) .*\[(\d+)s\]", log)
fin = re.search(r"train recon mse per field median ([\d.e-]+)", log)
zsd = re.search(r"z sd \[([^\]]*)\]", log)
if not ep:
    err = [l for l in log.splitlines() if "Error" in l or "error" in l][-1:]
    print(f"ae {d} FAIL {err[0][:80] if err else 'no epoch'}")
else:
    e, n, m, s = ep[-1]
    zmin = min(float(v) for v in zsd.group(1).split(",")) if zsd else float("nan")
    print(f"ae {d} ep {e}/{n} mse {float(m):.4f} rec {float(fin.group(1)) if fin else float('nan'):.4f} "
          f"zmin {zmin:.2f} {int(s)/3600:.1f}h")
PY
done
echo "================================================"
