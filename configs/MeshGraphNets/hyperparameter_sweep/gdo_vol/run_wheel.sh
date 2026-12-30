#!/bin/bash
# gdo_vol sweep (wheel, volume graphs); options and behaviour: run.py. Same command again = continue.
exec "${PYTHON:-python}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" wheel "$@"
