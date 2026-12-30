#!/usr/bin/env bash
# Ends everything of the b300_fit round on this node (the runner, its trainings and scorings, leftovers of an earlier
# runner, the MPS daemon) and also whatever still runs of round b300_hp, which this round replaces. Removes the
# data-cache locks a kill leaves. Run the same run_135.sh / run_136.sh / run_137.sh again to continue (trainings resume).
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" --kill "$@"
