#!/bin/bash
#SBATCH --account=Berzelius-2026-62
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH -J tack-fast-tack-v7
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#
# Executes notebooks/fast_tack_v7.ipynb end-to-end on CPU only (berzelius-cpu), in place -- the notebook file
# itself is overwritten with its own filled-in cell outputs/plots. XGBRanker learning-to-rank
# surrogate on the v6 features and folds, scored against v6's classifiers/regressors, random
# and descriptor baselines by within-group pairwise concordance. Config: configs/ranking/fast_tack_v7.yaml.
#
# The ranking unit tests run first; a failing test aborts the job before any training.
#
# Usage:
#   sbatch scripts/slurm/run_fast_tack_v7.sh
#   sbatch scripts/slurm/run_fast_tack_v7.sh --smoke            # 2 folds, tiny budgets, copy of the notebook
#   sbatch scripts/slurm/run_fast_tack_v7.sh --evaluate-only    # reload saved per-group results, redo tables/plots
#
# Watch:    squeue -u $USER
# Logs:     tail -f outputs/slurm/tack-fast-tack-v7_<jobid>.out
# Result:   notebooks/fast_tack_v7.ipynb; tables, JSONL and report.md under outputs/fast_tack_v7/;
#           figure at notebooks/plots/v7_concordance.{png,pdf}

set -euo pipefail

NOTEBOOK=notebooks/fast_tack_v7.ipynb
INPLACE=(--inplace)
case "${1:-}" in
    "") ;;
    --evaluate-only) export FAST_TACK_V7_EVALUATE_ONLY=1 ;;
    --smoke) export FAST_TACK_V7_SMOKE=1 ;;
    *) echo "Usage: $0 [--smoke | --evaluate-only]" >&2; exit 2 ;;
esac

# SLURM runs a spooled COPY of this script, so ${BASH_SOURCE[0]} does not point back to the
# repo -- use SLURM_SUBMIT_DIR, which is wherever `sbatch` was invoked from.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"
mkdir -p outputs/slurm

TRAINING_SIF=/proj/berzelius-2026-62/users/x_steri/RetroTAC/apptainer/training.sif

apptainer exec "$TRAINING_SIF" python -m unittest \
    test.test_ranking_grades test.test_ranking_groups test.test_ranking_metrics \
    test.test_ranking_model test.test_ranking_stats test.test_ranking_sensitivity test.test_ranking_data

if [[ -n "${FAST_TACK_V7_SMOKE:-}" ]]; then
    # Never overwrite the real notebook with smoke outputs.
    mkdir -p outputs/fast_tack_v7_smoke
    cp "$NOTEBOOK" outputs/fast_tack_v7_smoke/fast_tack_v7_smoke.ipynb
    NOTEBOOK=outputs/fast_tack_v7_smoke/fast_tack_v7_smoke.ipynb
fi

apptainer exec "$TRAINING_SIF" \
    jupyter nbconvert --to notebook --execute "${INPLACE[@]}" \
    --ExecutePreprocessor.timeout=-1 \
    "$NOTEBOOK"
