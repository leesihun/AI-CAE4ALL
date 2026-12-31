#!/usr/bin/env bash
# b300_fit on node 137: writes its data cache, the stage-1 jobs (groups all: all, all_d256; bat), then stage 2 on the
# encoder of `all` (README.md). Starts with deformed_abc_v2.h5 alone: the jobs of `all` wait for the six other
# training files and start by themselves when they are copied (rsync).
# Options: run.py (--check first). Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" 137 "$@"
