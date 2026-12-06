#!/usr/bin/env bash
# Reproduce experiments in a fresh workspace without overwriting archived results.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
MODE="${1:-all}"
PYTHON="${PYTHON:-python}"
if [[ $# -gt 1 ]]; then echo 'Usage: bash run.sh [all|final|pilot|legacy|audit]' >&2; exit 2; fi
case "$MODE" in
  all|final|pilot|legacy|audit) ;;
  -h|--help|help) echo 'Usage: bash run.sh [all|final|pilot|legacy|audit]'; exit 0 ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
command -v "$PYTHON" >/dev/null || { echo 'Activate the Python environment first.' >&2; exit 1; }
# Use the actual interpreter path, so changing directory cannot change environments.
PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)' )"
# On Git Bash, convert Windows paths to paths usable by the shell.
if command -v cygpath >/dev/null 2>&1; then PYTHON="$(cygpath -u "$PYTHON")"; fi
"$PYTHON" -c 'import numpy, scipy, pandas, matplotlib, PIL, pytest, tabulate'
if [[ "$MODE" == audit ]]; then
  "$PYTHON" -m pytest -q tests
  "$PYTHON" run_extended_study.py --audit-only
  exit 0
fi
if [[ "$MODE" != legacy ]]; then
  for dataset in bun_zipper.ply dragon_vrip.ply; do
    [[ -s "data/3d/$dataset" ]] || { echo "Missing data/3d/$dataset; see README.md." >&2; exit 1; }
  done
fi
# Each new invocation uses fresh output directories even if results are tracked in Git.
mkdir -p reproduction_runs
WORK_DIR="$(mktemp -d "$PROJECT_DIR/reproduction_runs/${MODE}_XXXXXXXX")"
printf 'Reproduction workspace: %s\n' "$WORK_DIR"
cp -- ./*.py requirements.txt "$WORK_DIR/"
cp -R -- code data tests "$WORK_DIR/"
if [[ -d MPEG7_CE-Shape-1_Part_B ]]; then cp -R -- MPEG7_CE-Shape-1_Part_B "$WORK_DIR/"; fi
cd "$WORK_DIR"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results
"$PYTHON" -m pip freeze > results/environment.txt
"$PYTHON" --version > results/python_version.txt
"$PYTHON" -m pytest -q tests
if [[ "$MODE" != legacy ]]; then "$PYTHON" run_extended_study.py --audit-only; fi
if [[ "$MODE" == legacy || "$MODE" == all ]]; then
  "$PYTHON" run_all.py
fi
if [[ "$MODE" == all ]]; then
  "$PYTHON" run_picp_3d.py --bunny-only --points 350 --trials 3 --iterations 35 --outliers 0.1,0.3 --overlap 1.0 --noise 0.005 --output results/validation_bunny
  # Reproduce the original separate noise sweep and its aggregate plots.
  for noise in 0.0 0.005 0.010 0.020 0.050; do
    if [[ "$noise" == 0.0 ]]; then label=000; else label="${noise/./}"; fi
    "$PYTHON" run_picp_3d.py --bunny-only --points 350 --trials 10 --iterations 35 --outliers 0.1 --overlap 1.0 --seed 42 --noise "$noise" --output "results/noise_sensitivity/noise_$label"
  done
  "$PYTHON" analyze_noise_sensitivity.py
  "$PYTHON" run_extended_study.py --trials 10 --seed 42
  for dataset in bun_zipper.ply dragon_vrip.ply; do
    "$PYTHON" run_final_validation.py --dataset "$dataset" --trials 10 --seed 142
    "$PYTHON" run_adaptive_ess.py --dataset "$dataset" --trials 10 --seed 242
  done
  "$PYTHON" run_rotation_diagnostics.py --trials 10 --seed 242
  "$PYTHON" run_picp_parameter_search.py --trials 10 --screen-trials 5 --seed 242 --validation-seed 342
fi
if [[ "$MODE" == pilot ]]; then
  "$PYTHON" run_final_comparison.py --pilot --seed 442
elif [[ "$MODE" == final || "$MODE" == all ]]; then
  # Frozen final configurations; no re-selection based on seed 442.
  "$PYTHON" run_final_comparison.py --trials 10 --seed 442
fi
printf '\nFinished %s. New outputs: %s/results\n' "$MODE" "$WORK_DIR"
