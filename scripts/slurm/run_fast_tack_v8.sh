#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH -J tack-fast-tack-v8
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#
# Executes notebooks/fast_tack_v8.ipynb end-to-end on CPU only (berzelius-cpu), in place -- the
# notebook file itself is overwritten with its own filled-in cell outputs/plots.
# v6 (frozen RetroTAC fingerprints, censored Gaussian neural regression, censor-aware pseudo-Huber
# XGBoost, same five CV folds) plus two extra binary tasks: Dmax >= 80 % and DC50 <= 100 nM,
# trained like `activity` (neural BCE, XGBoost logistic).
#
# The v6/v8 unit tests run first; a failing test aborts the job before any training.
#
# Usage:
#   sbatch scripts/slurm/run_fast_tack_v8.sh
#   sbatch scripts/slurm/run_fast_tack_v8.sh --evaluate-only
# The latter recovers a completed training run without retraining any model.
#
# Watch:    squeue -u $USER
# Logs:     tail -f outputs/slurm/tack-fast-tack-v8_<jobid>.out
# Result:   notebooks/fast_tack_v8.ipynb; artifacts under outputs/fast_tack_v8/; plots under notebooks/plots/

set -euo pipefail

case "${1:-}" in
    "") ;;
    --evaluate-only) export FAST_TACK_V8_EVALUATE_ONLY=1 ;;
    *) echo "Usage: $0 [--evaluate-only]" >&2; exit 2 ;;
esac

# SLURM runs a spooled COPY of this script, so ${BASH_SOURCE[0]} does not point back to the
# repo -- use SLURM_SUBMIT_DIR, which is wherever `sbatch` was invoked from.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"
mkdir -p outputs/slurm

TRAINING_SIF=/proj/berzelius-2026-62/users/x_steri/RetroTAC/apptainer/training.sif
NOTEBOOK=notebooks/fast_tack_v8.ipynb

apptainer exec "$TRAINING_SIF" python -m unittest test.test_fast_tack_v6 test.test_fast_tack_v8

apptainer exec "$TRAINING_SIF" \
    jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    "$NOTEBOOK"
