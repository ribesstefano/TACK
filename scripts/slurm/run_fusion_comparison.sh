#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH -J tack-fusion-comparison
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#
# Executes notebooks/fusion_comparison.ipynb end-to-end on CPU: six (plus an optional seventh) fusion methods x
# {dmax, pdc50, activity} x 5x5 scaffold-grouped CV, then the repeated-measures statistics. The notebook is overwritten in
# place with its own outputs and plots.
#
# Usage:
#   sbatch scripts/slurm/run_fusion_comparison.sh
#   sbatch scripts/slurm/run_fusion_comparison.sh --fast     # 1 repeat x 3 folds, separate results directory
# The run is resumable: re-submitting continues from outputs/fusion_comparison/<full|fast>/results.csv, so a job that hit
# the time limit just needs to be submitted again.
#
# Watch:   squeue -u $USER ;  tail -f outputs/slurm/tack-fusion-comparison_<jobid>.out
# Result:  notebooks/fusion_comparison.ipynb; tables, figures and per-fold predictions under outputs/fusion_comparison/

set -euo pipefail

case "${1:-}" in
    "") ;;
    --fast) export FUSION_FAST_MODE=1 ;;
    *) echo "Usage: $0 [--fast]" >&2; exit 2 ;;
esac

# SLURM runs a spooled COPY of this script, so use SLURM_SUBMIT_DIR (where sbatch was invoked) to find the repo.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"
mkdir -p outputs/slurm

TRAINING_SIF=/proj/berzelius-2026-62/users/x_steri/RetroTAC/apptainer/training.sif
NOTEBOOK=notebooks/fusion_comparison.ipynb

# Compute nodes have no internet: the ESM / sentence-transformer weights come from the local Hugging Face cache.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

apptainer exec "$TRAINING_SIF" \
    jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    "$NOTEBOOK"
