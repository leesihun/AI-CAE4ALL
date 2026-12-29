#!/usr/bin/env bash
# b300_hp: UCAE hyperparameter round on Deformed-ABC v2. bash run.sh A (stage 1 + C) | bash run.sh B (stage 2).
# Options and behaviour: run.py. Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" "$@"
