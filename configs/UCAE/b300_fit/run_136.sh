#!/usr/bin/env bash
# b300_fit on node 136: writes its data cache, then the stage-1 jobs (groups ep, bat, size; README.md).
# Options: run.py (--check first). Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" 136 "$@"
