#!/bin/bash
# Fast-surrogate model selection: one array element per task, all five concurrent.
#
# Submit from the repository root:
#   mkdir -p logs/fast
#   sbatch scripts/fast/train.slurm                       # all five tasks
#   sbatch --array=0,2 scripts/fast/train.slurm           # dmax and activity only
#   OUTPUT_DIR=outputs/other sbatch scripts/fast/train.slurm
#
# Every estimator here is CPU-bound -- scikit-learn's random forest and exact
# Gaussian process have no GPU path, and XGBoost runs `tree_method=hist` on a few
# thousand rows -- so this targets `berzelius-cpu`. Asking for a GPU would idle a
# card and trip the efficiency watchdog.
#
# Publishing is deliberately NOT done here: compute nodes have no reliable
# outbound network. After the array finishes, from a login node:
#   bash scripts/fast/train.slurm --push
#
#SBATCH --account=berzelius-2026-299
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH -J tack_fast
#SBATCH --output=logs/fast/%x_%A_%a.out
#SBATCH --error=logs/fast/%x_%A_%a.err

set -euo pipefail

# Slurm copies the batch script to /var/lib/slurm/slurmd/job<N>/slurm_script, so
# BASH_SOURCE points outside the repository and deriving the root from it lands in
# Slurm's spool directory -- where `.env` does not exist and every cache path then
# falls back to a full $HOME. Try the submit directory first and verify each
# candidate actually looks like this repository.
find_repo_root() {
    local candidate
    for candidate in "${SLURM_SUBMIT_DIR:-}" \
                     "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd || true)" \
                     "$PWD"; do
        if [[ -n "$candidate" && -d "$candidate/tackai/fusion" \
              && -f "$candidate/apptainer/bind_live_repo.sh" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

if ! REPO_ROOT="$(find_repo_root)"; then
    echo "Cannot locate the TACK checkout. Submit from the repository root:" >&2
    echo "  cd <repo> && sbatch scripts/fast/train.slurm" >&2
    exit 1
fi
cd "$REPO_ROOT"
echo "Repo root: ${REPO_ROOT}"

TASKS=(dmax pdc50 activity dmax_bin pdc50_bin)
OUTPUT_DIR="${OUTPUT_DIR:-outputs/fast_selection}"
IMAGE="${IMAGE:-apptainer/training.sif}"

# TACKAI_CACHE / HF_HOME / HF_TOKEN live in the gitignored .env. Sourcing is what
# keeps the embedding cache off a full $HOME, where huggingface_hub downgrades the
# write failure to a warning and half-loads in silence.
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
else
    # Not fatal on its own -- the variables may be exported already -- but say so,
    # because the alternative is a silent fallback to a cache nobody populated.
    echo "warning: no .env in ${REPO_ROOT}; using the inherited environment" >&2
fi
: "${TACKAI_CACHE:?set TACKAI_CACHE in .env or export it before sbatch}"
: "${HF_HOME:?set HF_HOME in .env or export it before sbatch}"
[[ -d "${TACKAI_CACHE}" ]] || { echo "TACKAI_CACHE does not exist: ${TACKAI_CACHE}" >&2; exit 1; }

# --- login-node publishing path -------------------------------------------
if [[ "${1:-}" == "--push" ]]; then
    shift
    echo "Publishing bundles from ${OUTPUT_DIR} (login node, needs network)."
    exec env -u PYTHONPATH apptainer exec \
        $(bash apptainer/bind_live_repo.sh) --pwd /opt/repo \
        --bind "${TACKAI_CACHE}:/cache" --bind "${HF_HOME}:/hf" \
        --env TACKAI_CACHE=/cache --env HF_HOME=/hf \
        --env HF_TOKEN="${HF_TOKEN:-}" --env OMP_NUM_THREADS=1 \
        "${IMAGE}" python scripts/fast/train.py \
            --push-only --output-dir "${OUTPUT_DIR}" "$@"
fi

# --- training path ---------------------------------------------------------
# A host PYTHONPATH (an EasyBuild module's site-packages) would shadow /opt/venv,
# so purge the module environment and drop the variable for the exec below.
module purge 2>/dev/null || true
unset PYTHONPATH || true

INDEX="${SLURM_ARRAY_TASK_ID:-0}"
TASK="${TASKS[$INDEX]}"
THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p logs/fast "${OUTPUT_DIR}"

# Word-split EXTRA_ARGS into an array: quoting it would pass one empty argument
# when unset, and argparse rejects that as an unknown positional.
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"

echo "Task:      ${TASK}  (array index ${INDEX})"
echo "Node:      $(hostname) ($(uname -m))"
echo "Threads:   ${THREADS}"
echo "Output:    ${OUTPUT_DIR}"
echo "Image:     ${IMAGE}"
echo "Started:   $(date -Is)"

# OMP_NUM_THREADS must be set before numpy/xgboost import: they bundle separate
# libomp copies and segfault when both initialise in one process.
env -u PYTHONPATH apptainer exec \
    $(bash apptainer/bind_live_repo.sh) --pwd /opt/repo \
    --bind "${TACKAI_CACHE}:/cache" --bind "${HF_HOME}:/hf" \
    --env TACKAI_CACHE=/cache --env HF_HOME=/hf \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
    --env OMP_NUM_THREADS="${THREADS}" \
    --env MPLCONFIGDIR=/tmp/mpl-"${SLURM_JOB_ID:-local}" \
    "${IMAGE}" python scripts/fast/train.py \
        --task "${TASK}" \
        --output-dir "${OUTPUT_DIR}" \
        --n-folds 5 --n-repeats 5 \
        --n-jobs "${THREADS}" \
        --gp-kernel tuned_subsample \
        ${EXTRA[@]+"${EXTRA[@]}"}

echo "Finished:  $(date -Is)"
