#!/usr/bin/env bash
# b300_dabc2: UCAE stage 1 (d64, d128) + stage 2 (ab_upt, transolver, himgn) on Deformed-ABC v2.
# Options and behaviour: run.py. Same command again = continue.
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" "$@"
