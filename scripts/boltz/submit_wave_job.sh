#!/bin/bash
# Run submit_boltz_embeddings.py's wave submitter *inside Slurm*, on a CPU node.
#
# Why this exists: the submitter has to drip-feed, because the full plan
# (~12.5k array tasks) is three times the account's AssocGrpSubmitJobsLimit
# (~4000 tasks), so it submits a shard, waits for tasks to drain, and submits
# the next. That takes days. Running it with nohup on a login node does NOT
# survive: Berzelius login sessions have Linger=no, so the process is killed
# when the session ends -- measured, a login-node submitter died mid-wait after
# ~1h45 with two thirds of the plan unqueued, and left no trace in squeue.
#
# This wrapper is session-independent and self-continuing: if the submitter has
# not finished when the wall clock runs low, the job resubmits itself and picks
# up where it stopped. Only one of these may run per --out-dir at a time, since
# two submitters write the same _jobs/<system>/*.sh paths; the lock below
# enforces that.
#
# Usage (from the TACKOS-top workspace root):
#     sbatch TACK/scripts/boltz/submit_wave_job.sh
#
# Machine-dependent values are the four variables below.
#
#SBATCH --account=berzelius-2026-299
#SBATCH --partition=berzelius-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=2-23:00:00
#SBATCH --job-name=boltz-wave-submitter
#SBATCH --output=/proj/berzelius-2026-62/users/x_steri/boltz-runs-msa/_jobs/wave-submitter_%j.out
set -uo pipefail

ROOT=/proj/berzelius-2026-62/users/x_steri/TACKOS-top
OUT=/proj/berzelius-2026-62/users/x_steri/boltz-runs-msa
PY="$ROOT/TACKOS/.venv-hpc-gpu/bin/python"
LOCK="$OUT/_jobs/.wave-submitter.lock"

cd "$ROOT" || exit 1

# One submitter per --out-dir. flock releases automatically when the job ends,
# including on scancel or a node failure, so a dead job never wedges the lock.
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "another wave submitter holds $LOCK -- exiting"
    exit 0
fi

echo "=== wave submitter job $SLURM_JOB_ID on $(hostname) at $(date -Is) ==="

# Leave a margin so the self-resubmit happens before Slurm kills the job.
MARGIN_SECONDS=1800
"$PY" "$ROOT/TACK/scripts/boltz/submit_boltz_embeddings.py" \
    --system e3_recruiter warhead_target ternary \
    --boltz-dir "$ROOT/TACK/data/boltz" \
    --msa-dir "$ROOT/TACK/data/boltz/msa_cache" \
    -o "$OUT" \
    --max-tokens 2100 \
    --submit &
SUBMITTER=$!

# Poll so the wrapper can react to the wall clock, which `wait` alone cannot.
while kill -0 "$SUBMITTER" 2>/dev/null; do
    LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o "%L" 2>/dev/null)
    case "$LEFT" in
        *-*|*:*:*) ;;                       # days or h:mm:ss -- plenty left
        *:*)                                 # mm:ss -- getting close
            MM=${LEFT%%:*}
            if [ "${MM:-99}" -lt $((MARGIN_SECONDS / 60)) ]; then
                echo "wall clock nearly spent ($LEFT); resubmitting"
                kill "$SUBMITTER" 2>/dev/null
                sbatch "$ROOT/TACK/scripts/boltz/submit_wave_job.sh"
                exit 0
            fi
            ;;
    esac
    sleep 60
done

wait "$SUBMITTER"
STATUS=$?
echo "=== submitter exited $STATUS at $(date -Is) ==="
exit "$STATUS"
