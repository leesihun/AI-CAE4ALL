#!/usr/bin/env bash
# B300 round 20, node 136: 16 Shell evaluation-AE arms (arms.txt), two per card, the same wall-time
# budget each. Why: the r19 Shell AE (latent 8, 20 epochs) ignores z and reconstructs only the
# shape-mean field (train mse stuck at ~0.60). This round asks which of latent size, batch, seeds per
# shape, a residual target, depth or luck lets a long run leave that plateau.
# Training code: ../r19/metric_ae/train_ae.py.
#
#   bash configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/run_136.sh
#   HOURS=12 bash .../run_136.sh                   # shorter budget (default 24 h per arm)
#   ARMS="a1 a9" GPUS="0 1" bash .../run_136.sh    # a subset
#   python configs/MeshGraphNets_Variational/hyperparameter_sweep/r20/brief.py    # mse per arm, any time
#
# Checks first (python, torch on GPU, the dataset); a failure stops before any training. Cards already in
# use are listed (who is on them) and shared, not refused.
# Then every arm trains in the background and the terminal can close.
#   progress:  tail -f output/metric_ae/r20/<arm>/stdout.log
# Each arm writes output/metric_ae/r20/<arm>/shell_ae.pt (saved every epoch) and shell_train.log.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
cd "$ROOT"
TRAIN="$HERE/../r19/metric_ae/train_ae.py"
OUT="$ROOT/output/metric_ae/r20"
HOURS="${HOURS:-24}"

declare -A SPEC=()
ALL=()
while read -r arm rest; do
    SPEC[$arm]="$rest"; ALL+=("$arm")
done < <(sed 's/%.*//' "$HERE/arms.txt" | awk 'NF')
ARMS=(${ARMS:-${ALL[*]}})
# slot k -> card: the batch-32 arms (a5, a6) share a card with the batch-1 arms (a1, a2)
GPUS=(${GPUS:-0 1 2 3 0 1 4 5 6 7 2 3 4 5 6 7})

fail() { echo "CHECK FAILED: $*"; exit 2; }
PY="${MGNV_PYTHON:-}"
[ -n "$PY" ] || PY="$(${PYTHON:-python} -c "
from pathlib import Path
from ai_cae4all.settings import LocalSettings
print(LocalSettings.load(Path('.')).resolve_python('meshgraphnets-v', 'meshgraphnets_variational'))
" 2>/dev/null)" || PY=""
[ -n "$PY" ] || fail "no MGN-V python (set MGNV_PYTHON)"
[ "${#ARMS[@]}" -le "${#GPUS[@]}" ] || fail "${#ARMS[@]} arms but ${#GPUS[@]} GPU slots"
for arm in "${ARMS[@]}"; do [ -n "${SPEC[$arm]:-}" ] || fail "unknown arm $arm"; done
grep -q residual "$TRAIN" || fail "$TRAIN has no --residual (pull the latest checkout)"
[ -e dataset/probabilistic/ex3_shell_buckling.h5 ] || fail "missing dataset/probabilistic/ex3_shell_buckling.h5"
"$PY" -c "import torch, h5py; assert torch.cuda.is_available(); x = torch.ones(64, 64, device='cuda', dtype=torch.bfloat16); (x @ x).sum().item()" \
    || fail "torch/h5py/GPU check"
for g in $(printf '%s\n' "${GPUS[@]:0:${#ARMS[@]}}" | sort -un); do
    used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    if [ "${used:-0}" -ge 4000 ]; then   # shared card: say who is on it, start anyway
        uuid="$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader | tr -d ' ')"
        echo "note: GPU $g already has ${used} MiB in use (the arms share it):"
        nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep "$uuid" \
            | while IFS=, read -r _ pid mem; do echo "   pid$pid ($mem ) $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-150)"; done
    fi
done

mkdir -p "$OUT"
echo "python $PY, ${#ARMS[@]} arms, ${HOURS} h each, out $OUT"
for i in "${!ARMS[@]}"; do
    arm="${ARMS[$i]}"; g="${GPUS[$i]}"
    read -r lat bat lr st ck lay seed res <<< "${SPEC[$arm]}"
    d="$OUT/$arm"; mkdir -p "$d"
    extra=""
    [ "$ck" = 1 ] && extra="$extra --ckpt"
    [ "$res" = 1 ] && extra="$extra --residual"
    CUDA_VISIBLE_DEVICES="$g" OMP_NUM_THREADS=4 nohup "$PY" -B "$TRAIN" --dataset shell --hours "$HOURS" \
        --latent "$lat" --batch "$bat" --lr "$lr" --states "$st" --layers "$lay" --seed "$seed" $extra --out "$d" \
        > "$d/stdout.log" 2>&1 < /dev/null &
    echo "  $arm (latent $lat, batch $bat, lr $lr, seeds $st, layers $lay, seed $seed, residual $res) on GPU $g  pid $!"
done
echo "running in the background. progress: tail -f $OUT/<arm>/stdout.log"
echo "mse per arm: python $HERE/brief.py"
