#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job array: five-training-set PROTAC dataset comparison (+ one
# size-matched downsampled arm) -- v2.
#
# v2 of dataset_comparison_array.sh, calling train_dataset_comparison_v2.py (a
# paper-grouped --tune validation split + coarse Assay-family remapping; see
# that script's docstring) and writing to outputs/dataset_comparison_v2/ so the
# v1 run/array script/notebook stay untouched as a reference.
#
# Each array element trains ONE (task, dataset) cell -- N_SEEDS independently
# seeded XGBoost models, scored on the shared PROTAC-test.csv -- and writes one
# parquet of per-row predictions. Runs with --tune: each seed carves off a
# DOI-grouped 20% validation split (the pick depends on that seed) and tunes
# hyperparameters with Optuna against it, instead of training on 100% of the
# pool with fixed hyperparameters. --overwrite means a resubmit replaces any
# existing parquet (per-seed checkpoints under out-dir/.seed_cache/ are reused
# regardless -- see train_dataset_comparison_v2.py's docstring).
#
#   index : 0..5                              (task=Dmax)
#           6..11                             (task=DC50)
#           12..17                            (task=bin)
#   data (within each task, in this order):
#     DEV-NO-PMC, AutoTPD+, PROTAC-DB, DEV-PMC-LLM, DEV-PMC, DEV-PMC-LLM-downsampled
#   -- see DATASETS / DOWNSAMPLE_ARMS in scripts/train_dataset_comparison_v2.py.
#
# Do NOT submit this directly unless the embedding cache is already warm: the
# caches under TACKAI_CACHE are written with a non-atomic np.savez, so concurrent
# elements computing a missing embedding can corrupt them. Use the wrapper, which
# runs a warm-up job first and makes the array depend on it:
#
#   scripts/slurm/submit_dataset_comparison_v2.sh          # 25 seeds (default)
#   scripts/slurm/submit_dataset_comparison_v2.sh 50       # 50 seeds
#
# Analysis afterwards: a new notebook reading outputs/dataset_comparison_v2/.
# ---------------------------------------------------------------------------
#SBATCH -A berzelius-2026-62
#SBATCH -J tack-dscmp-v2
# CPU partition: XGBoost tree_method=hist trains on CPU, so no GPU is requested.
# This also avoids the GPU low-power-efficiency killer that terminates GPU jobs
# pulling < 90 W, which this workload would.
#SBATCH -p berzelius-cpu
#SBATCH -N 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 64G
#SBATCH -t 16:00:00
#SBATCH --array=0-17
#SBATCH --output=outputs/slurm/%x_%A_%a.out
#SBATCH --error=outputs/slurm/%x_%A_%a.err

# NOT 'set -u': the NSC Mambaforge wrapper (nsc_mambawrap.sh) dereferences
# CONDA_DEFAULT_ENV without setting it, which aborts the job under nounset.
# scripts/slurm/train_array.sh uses plain 'set -e' for the same reason.
set -eo pipefail

N_SEEDS="${1:-25}"
# Optional 2nd arg: alternate output dir, used to smoke-test the array path
# without writing into the real results directory.
OUT_DIR="${2:-outputs/dataset_comparison_v2}"

TASKS=(Dmax DC50 bin)
DATASETS=("DEV-NO-PMC" "AutoTPD+" "PROTAC-DB" "DEV-PMC-LLM" "DEV-PMC" "DEV-PMC-LLM-downsampled")

N_DATA=${#DATASETS[@]}
N_COMBOS=$(( ${#TASKS[@]} * N_DATA ))
IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "${IDX}" -ge "${N_COMBOS}" ]; then
    echo "Array index ${IDX} >= ${N_COMBOS} combinations; nothing to do."
    exit 0
fi
TASK=${TASKS[$(( IDX / N_DATA ))]}
DATASET=${DATASETS[$(( IDX % N_DATA ))]}

# SLURM runs a spooled COPY of this script, so ${BASH_SOURCE[0]} does not point
# into the project. Resolve the project root from the submit dir instead.
BASE_DIR="${SLURM_SUBMIT_DIR:-/proj/berzelius-2026-62/users/x_steri/TACK}"
cd "${BASE_DIR}"

module load Mambaforge/23.3.1-1-hpc1-bdist
mamba activate env-tack
source "${BASE_DIR}/.venv/bin/activate"

export UV_CACHE_DIR="/proj/berzelius-2026-62/users/x_steri/.cache"

# --- private writable cache per array element ------------------------------
# EmbeddingMixin.save() rewrites its .npz unconditionally after featurizing --
# even when the cache was already warm -- using a non-atomic np.savez. Six
# elements sharing one directory would therefore write the same files
# concurrently and can corrupt them. So each element gets its own cache:
#   *.npz  -> copied  (small, and the only files ever written)
#   others -> symlinked (cellosaurus.txt and cell2*.json are ~370 MB, read-only)
# Note what the warm-up does and does not buy: save() writes only the embeddings
# the instance happens to hold, so each run OVERWRITES the .npz with its own
# subset rather than accumulating a union (observed: a single-cell run shrank the
# shared Morgan cache from 2.5 MB to 1.6 MB). Warming therefore cannot make the
# cache complete. What it does do is prove data prep works before six elements
# launch, and resolve every cell line against Cellosaurus so no element needs the
# network. Each element recomputes its own fingerprints (~40 s) into its private
# copy, which is harmless -- and, with these copies, no longer destructive.
SHARED_CACHE="${BASE_DIR}/cache/tack"
TACKAI_CACHE="${BASE_DIR}/outputs/dataset_comparison_v2/.cache/element_${IDX}"
mkdir -p "${TACKAI_CACHE}"
for f in "${SHARED_CACHE}"/*; do
    base=$(basename "${f}")
    case "${base}" in
        *.npz) cp -f "${f}" "${TACKAI_CACHE}/${base}" ;;
        *)     ln -sfn "${f}" "${TACKAI_CACHE}/${base}" ;;
    esac
done
export TACKAI_CACHE
echo "private cache: ${TACKAI_CACHE}"
# Keep threading inside the allocation so concurrent elements do not oversubscribe.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

echo "=================================================================="
echo "Array ${SLURM_ARRAY_JOB_ID:-?}[${IDX}]  host=$(hostname)"
echo "task=${TASK}  dataset=${DATASET}  n_seeds=${N_SEEDS}  out=${OUT_DIR}"
echo "TACKAI_CACHE=${TACKAI_CACHE}"
echo "=================================================================="

srun python scripts/train_dataset_comparison_v2.py \
    --task "${TASK}" \
    --dataset "${DATASET}" \
    --n-seeds "${N_SEEDS}" \
    --n-jobs "${SLURM_CPUS_PER_TASK:-16}" \
    --out-dir "${BASE_DIR}/${OUT_DIR}" \
    --tune \
    --overwrite
