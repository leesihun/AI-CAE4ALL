#!/usr/bin/env bash
# b300_hp on node 135 = role B: the node of b300_dabc2 (its data cache is reused). Start only after that round:
# trains its own A/base (the encoder of B), then the 29 stage-2 arms. Options: run.py. Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" B "$@"
