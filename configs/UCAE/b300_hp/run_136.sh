#!/usr/bin/env bash
# b300_hp on node 136 = role A: the 23 stage-1 arms (builds its own data cache first), then C = the three
# processors on the best of them. Options: run.py. Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" A "$@"
