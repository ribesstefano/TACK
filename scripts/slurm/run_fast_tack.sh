#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --partition=berzelius
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH -J tack-fast-tack
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#
# Executes notebooks/fast_tack.ipynb end-to-end (5-fold scaffold-grouped CV
# training + evaluation of the context-aware CheMeleon evidential regressor)
# on one GPU, in place -- the notebook file itself is overwritten with its
# own filled-in cell outputs/plots, same as running "Run All" in an IDE.
#
# Usage:
#   sbatch scripts/slurm/run_fast_tack.sh
#
# Watch:    squeue -u $USER
# Logs:     tail -f outputs/slurm/tack-fast-tack_<jobid>.out
# Result:   open notebooks/fast_tack.ipynb (outputs/plots saved under notebooks/plots/ too)

set -euo pipefail

# SLURM runs a spooled COPY of this script, so ${BASH_SOURCE[0]} does not point
# back to the repo (see scripts/slurm/dataset_comparison_array.sh for the same
# note) -- use SLURM_SUBMIT_DIR, which is wherever `sbatch` was invoked from.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"
mkdir -p outputs/slurm

TRAINING_SIF=/proj/berzelius-2026-62/users/x_steri/RetroTAC/apptainer/training.sif
NOTEBOOK=notebooks/fast_tack.ipynb

apptainer exec --nv "$TRAINING_SIF" \
    jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    "$NOTEBOOK"
