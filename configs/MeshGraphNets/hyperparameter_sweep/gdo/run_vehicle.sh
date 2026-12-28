#!/usr/bin/env bash
# gdo sweep, vehicle lane; options and behaviour: run.py. Same command again = continue.
exec "${PYTHON:-python}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" vehicle "$@"
