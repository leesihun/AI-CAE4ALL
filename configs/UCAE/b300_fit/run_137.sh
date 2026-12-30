#!/usr/bin/env bash
# b300_fit on node 137: writes its data cache (seven training files), the stage-1 jobs (groups all: all,
# all_d256; bat), then stage 2 on the encoder of `all` (README.md).
# Options: run.py (--check first). Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" 137 "$@"
