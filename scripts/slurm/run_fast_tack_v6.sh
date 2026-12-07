#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --partition=berzelius
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH -J tack-fast-tack-v6
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#
# Executes notebooks/fast_tack_v6.ipynb end-to-end on one GPU, in place -- the
# notebook file itself is overwritten with its own filled-in cell outputs/plots.
# Frozen RetroTAC fingerprints, merged assay families, censored Gaussian neural
# regression, and censor-aware pseudo-Huber XGBoost on the same five CV folds.
# Fixed neural widths. Exact-label R2/RMSE and separate censoring diagnostics.
#
# Usage:
#   sbatch scripts/slurm/run_fast_tack_v6.sh
#   sbatch scripts/slurm/run_fast_tack_v6.sh --evaluate-only
# The latter recovers a completed training run without retraining any model.
#
# Watch:    squeue -u $USER
# Logs:     tail -f outputs/slurm/tack-fast-tack-v6_<jobid>.out
# Result:   open notebooks/fast_tack_v6.ipynb (outputs/plots saved under notebooks/plots/ too)

set -euo pipefail

case "${1:-}" in
    "") ;;
    --evaluate-only) export FAST_TACK_V6_EVALUATE_ONLY=1 ;;
    *) echo "Usage: $0 [--evaluate-only]" >&2; exit 2 ;;
esac

# SLURM runs a spooled COPY of this script, so ${BASH_SOURCE[0]} does not point
# back to the repo (see scripts/slurm/dataset_comparison_array.sh for the same
# note) -- use SLURM_SUBMIT_DIR, which is wherever `sbatch` was invoked from.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"
mkdir -p outputs/slurm

TRAINING_SIF=/proj/berzelius-2026-62/users/x_steri/RetroTAC/apptainer/training.sif
NOTEBOOK=notebooks/fast_tack_v6.ipynb

apptainer exec --nv "$TRAINING_SIF" \
    jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    "$NOTEBOOK"
