#!/bin/bash
set -eu
# Run from an empty working directory with the absolute path to the mounted Boreas_AutoRun folder.
src=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1
python "$src/stage.py" "$1"
python "$src/P36_control.py" --archive data.zip --pairs pairs
python "$src/analysis36.py"
python "$src/bootstrap36.py"
python "$src/transfer.py"
python "$src/check.py"
