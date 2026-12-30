#!/usr/bin/env bash
# b300_fit on node 135: writes its data cache, trains its own `base` (the frozen encoder of stage 2) and the
# stage-1 references (ref), then the stage-2 jobs (README.md). Options: run.py (--check first). Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" 135 "$@"
