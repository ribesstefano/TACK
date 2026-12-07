#!/bin/bash
# ---------------------------------------------------------------------------
# Submit the dataset-comparison experiment as two dependent SLURM stages:
#
#   1. warm-up (single job)  -- featurizes all 5 named training sets x 3 tasks
#      (15 combinations; the 6th array arm, DEV-PMC-LLM-downsampled, reuses
#      DEV-PMC-LLM's datamodule and needs no separate warming) serially,
#      populating the shared embedding cache under TACKAI_CACHE.
#   2. array 0-17            -- one (task, dataset) cell each, 18 total, run in
#      parallel, starting only if stage 1 succeeded (--dependency=afterok).
#
# The two stages exist because the embedding caches are written with a
# non-atomic np.savez. Warming them in one process first means the parallel
# array elements only ever read.
#
# Usage:
#   scripts/slurm/submit_dataset_comparison.sh          # 25 seeds
#   scripts/slurm/submit_dataset_comparison.sh 50       # 50 seeds
# ---------------------------------------------------------------------------
set -euo pipefail

N_SEEDS="${1:-25}"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${BASE_DIR}"
mkdir -p outputs/slurm outputs/dataset_comparison

WARM_ID=$(sbatch --parsable \
    -A berzelius-2026-62 -J tack-dscmp-warm -p berzelius-cpu \
    -N 1 --ntasks 1 --cpus-per-task 16 --mem 64G -t 01:00:00 \
    --output=outputs/slurm/%x_%j.out --error=outputs/slurm/%x_%j.err \
    --wrap "module load Mambaforge/23.3.1-1-hpc1-bdist && mamba activate env-tack && \
            source ${BASE_DIR}/.venv/bin/activate && \
            export TACKAI_CACHE=${BASE_DIR}/cache/tack && \
            export OMP_NUM_THREADS=16 && \
            python ${BASE_DIR}/scripts/train_dataset_comparison.py --warmup-only")
echo "warm-up job : ${WARM_ID}"

ARRAY_ID=$(sbatch --parsable --dependency=afterok:"${WARM_ID}" \
    scripts/slurm/dataset_comparison_array.sh "${N_SEEDS}")
echo "array job   : ${ARRAY_ID}  (0-17, starts after ${WARM_ID} succeeds)"

echo
echo "Watch:    squeue -u \$USER"
echo "Logs:     tail -f outputs/slurm/tack-dscmp_${ARRAY_ID}_*.out"
echo "Results:  outputs/dataset_comparison/preds_<task>_<dataset>.parquet"
echo "Analysis: run notebooks/dataset_comparison_five_sets.ipynb (it loads the parquets)"
