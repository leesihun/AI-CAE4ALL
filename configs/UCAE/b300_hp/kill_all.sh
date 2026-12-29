#!/usr/bin/env bash
# Ends everything of the b300_hp round on this node: the runner, its trainings and scorings, and any b300_hp
# process left over from an earlier runner; removes the data-cache locks a kill leaves. Run the same
# run_135.sh / run_136.sh again to continue (trainings resume from their last resume state).
exec "${PYTHON:-python3}" -B "$(dirname "${BASH_SOURCE[0]}")/run.py" --kill "$@"
