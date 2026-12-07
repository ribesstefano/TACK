#!/usr/bin/env python3
"""
Submit sharded SLURM array jobs that run Boltz-2 and pool its embeddings.

Why this exists instead of ``boltz/submit-boltz.py --per-file``
---------------------------------------------------------------
The shared wrapper emits a single ``--array=0-<n-1>``, which cannot cover these
sets: Berzelius has ``MaxArraySize = 1001``, while the warhead-target set has
3171 systems. This script additionally needs two things the wrapper does not
offer:

* **GPU routing by size.** Target sequences run from 108 to 7096 residues. The
  attention cost is quadratic, so anything long is sent to an A100-80GB (``fat``)
  node with a longer wall clock, and the rest to an A100-40GB (``thin``) node.
  The GPU *type* is requested explicitly rather than via ``-C fat`` because one
  fat node (node094) is MIG-partitioned into 10 GB slices.
* **In-job pooling.** ``--write_embeddings`` would produce ~1.2 TB of raw ``z``
  tensors for the warhead-target set alone, so each task pools and deletes its
  own raw output before the next task starts (see ``pool_boltz_embeddings.py``).

Tasks are idempotent: a system whose ``pooled_*.npz`` already exists is skipped,
so a partly-failed array can simply be resubmitted. To re-run a set under a new
configuration, point ``--out-dir`` at a fresh tree rather than deleting results.

Sampling configuration
----------------------
Defaults follow Rossetti et al., *Digital Discovery* 2025, **4**, 3782-3809
(section 2.5): 10 recycling steps, 25 diffusion samples, seeds 24 / 37 / 42,
SMILES ligand input. Two caveats specific to running it for *embeddings* rather
than for a structure benchmark:

* **``--diffusion_samples`` does not feed back into the pooled embeddings.**
  ``s`` and ``z`` come out of the trunk, which runs once; the diffusion module
  is the structure decoder downstream of it. 25 samples buys better-ranked
  structures and better-calibrated confidence scores. Measured at 627 tokens:
  1 sample 2:26, 5 samples 3:07, 25 samples 6:29 -- so ~2:16 is fixed cost and
  each extra sample ~10 s, making 25 samples **2.7x** one sample, not 25x.
  They do *not* drive the out-of-memory failures either: see
  ``--max-parallel-samples`` below.
* **All three seeds run, sequentially within one array task**, each into its
  own ``seed<N>/`` subdirectory. Seeds share a task rather than becoming three
  arrays so the submitted-job count stays inside the account's cap. Confidence
  scores are kept per seed; ``collect_boltz_embeddings.py`` averages the pooled
  embeddings across seeds and keeps every structure.
* **The seed does change the embeddings**, because ``--subsample_msa`` defaults
  to True with 1024 rows: each run sees a different subsample of the MSA. Boltz
  is otherwise bit-deterministic given the seed, so averaging across seeds is
  an MSA-subsample ensemble and every result is reproducible from its recorded
  seed. Measured in the "Sampling configuration" section of ``README.md``.

``--recycling_steps`` is the one paper parameter that *does* reshape the
embeddings, since recycling feeds the trunk's own output back into it.

Example
-------
    PY=.../TACKOS/.venv-hpc-gpu/bin/python
    # Inspect the plan without touching the queue:
    $PY TACK/scripts/boltz/submit_boltz_embeddings.py \
        --system warhead_target e3_recruiter \
        --boltz-dir TACK/data/boltz \
        --out-dir /proj/berzelius-2026-62/users/x_steri/boltz-runs \
        --dry-run

    # Then submit for real:
    $PY TACK/scripts/boltz/submit_boltz_embeddings.py ... --submit
"""
from __future__ import annotations

import argparse
import getpass
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from boltz_common import read_manifest  # noqa: E402

SIF_DEFAULT = Path("/proj/berzelius-2026-62/users/x_ribec/software/boltz/boltz.sif")
# Pre-populated shared weight cache (boltz2_conf.ckpt, boltz2_aff.ckpt, mols/).
# Preferred over the usual ~/.boltz default: these weights are ~6 GB and this
# account's home directory is already over its 20 GiB quota.
CACHE_DEFAULT = Path("/proj/berzelius-2026-62/users/x_ribec/software/boltz/cache")
POOL_SCRIPT = Path(__file__).resolve().parent / "pool_boltz_embeddings.py"

# Berzelius: `scontrol show config | grep MaxArraySize` -> 1001, so the largest
# legal array is 0-1000. Staying at 1000 tasks leaves headroom.
MAX_ARRAY_TASKS = 1000

# Berzelius caps how many jobs one user may have submitted at once
# (AssocGrpSubmitJobsLimit); exceeding it makes sbatch refuse outright with
# "Job violates accounting/QOS policy". Measured at 4000 array tasks, so the
# default leaves a little headroom for other work in the same account.
DEFAULT_MAX_IN_FLIGHT = 3900

# Boltz flags shared by every task. --write_embeddings is the point of the run;
# --override keeps a resubmitted task from tripping over a half-written result
# (whole-system skipping is handled in bash, before boltz is invoked).
BOLTZ_FLAGS = [
    "--accelerator", "gpu",
    "--devices", "1",
    "--output_format", "mmcif",
    "--write_embeddings",
    "--no_kernels",
    "--override",
]

# Sampling defaults follow Rossetti et al., "Predicting PROTAC-mediated ternary
# complexes with AlphaFold3 and Boltz-1", Digital Discovery 2025, 4, 3782-3809,
# section 2.5: 10 recycling steps and 25 diffusion samples (mirroring AF3's
# defaults), with seeds 24 / 37 / 42. All three seeds run sequentially within
# one array task, each into its own seed<N>/ directory; --seeds overrides the
# list. See the module docstring for why the seed *does* change the embeddings.
PAPER_RECYCLING_STEPS = 10
PAPER_DIFFUSION_SAMPLES = 25
PAPER_SEEDS = (24, 37, 42)


@dataclass(frozen=True)
class SizeClass:
    """A group of systems sharing GPU type and wall-clock budget."""

    name: str
    gpu_type: str
    time_limit: str

    def gpus_flag(self) -> str:
        return f"{self.gpu_type}:1"

    def with_time(self, time_limit: str) -> "SizeClass":
        """Return a copy with a different wall clock."""
        return SizeClass(self.name, self.gpu_type, time_limit)


# Wall clocks are per array *task*, which covers every seed of one system
# sequentially, and are overridable with --time-short / --time-long.
#
# Measured over 3860 completed tasks (3 seeds, 25 diffusion samples, 10
# recycling steps): e3_recruiter mean 8-13 min / max 30; warhead_target mean
# 19-41 / max 108; ternary mean ~90 / max 98. The defaults below leave ~2.5x
# headroom over the worst observed task.
#
# Keep them tight. An oversized limit is not free: Berzelius schedules
# maintenance reservations across every node, and a job whose limit would run
# into one cannot start at all -- it sits as
# "ReqNodeNotAvail, Reserved for maintenance" until the reservation ends, even
# when it would in fact have finished hours beforehand. Tasks are also
# idempotent per seed, so a wall-clock overrun costs at most one seed's work
# and a resubmission picks up where it stopped.
SHORT = SizeClass("short", "A100-SXM4-40GB", "04:00:00")
LONG = SizeClass("long", "A100-SXM4-80GB", "06:00:00")


def classify(manifest_rows: list[dict[str, str]], threshold: int,
             max_tokens: int,
             min_tokens: int = 0) -> tuple[dict[SizeClass, list[str]], list[str]]:
    """Split manifest rows into size classes by total protein length.

    Args:
        manifest_rows: Rows from a ``*_manifest.csv``.
        threshold: Total protein tokens at or above which a system is "long".
        max_tokens: Systems longer than this are excluded entirely.
        min_tokens: Systems shorter than this are excluded too. Combined with
            ``max_tokens`` this submits one size band at a time, which is how
            a newly proven band is added without resubmitting -- and thereby
            duplicating -- the arrays already in the queue.

    Returns:
        A ``(by_class, excluded)`` pair of YAML filenames.
    """
    by_class: dict[SizeClass, list[str]] = {SHORT: [], LONG: []}
    excluded: list[str] = []

    for row in manifest_rows:
        tokens = int(row["total_protein_length"])
        name = row["yaml_file"]
        if tokens > max_tokens or tokens < min_tokens:
            excluded.append(name)
        elif tokens >= threshold:
            by_class[LONG].append(name)
        else:
            by_class[SHORT].append(name)

    return by_class, excluded


def shard(names: list[str], size: int) -> list[list[str]]:
    """Chop ``names`` into consecutive chunks of at most ``size``."""
    return [names[i:i + size] for i in range(0, len(names), size)]


def build_script(*, system: str, size_class: SizeClass, shard_idx: int,
                 filelist: Path, n_tasks: int, yaml_dir: Path, out_dir: Path,
                 log_dir: Path, cache: Path, sif: Path, account: str,
                 partition: str, email: str | None,
                 max_concurrent: int | None,
                 boltz_flags: list[str], extra_binds: list[Path],
                 seeds: list[int], keep_conf_matrices: bool = False) -> str:
    """Render the sbatch script for one shard.

    Args:
        boltz_flags: The flag list passed to ``boltz predict``, without
            ``--seed`` -- the task adds that per seed.
        seeds: RNG seeds to run per system, each into its own ``seed<N>/``
            subdirectory of the system's output directory.
        keep_conf_matrices: Keep the per-model ``pae``/``pde``/``plddt`` npz
            files. They are ~87% of a run's bytes and ~60% of its files and
            nothing in this pipeline reads them, so they are deleted by
            default.
        extra_binds: Directories to bind read-only inside the container, beyond
            the YAML/output/cache paths -- the MSA cache, when YAMLs reference
            precomputed MSAs by absolute path.

    Returns:
        The full text of a SLURM batch script.
    """
    job_name = f"boltz-{system}-{size_class.name}{shard_idx:02d}"
    mail = (f"#SBATCH --mail-user={email}\n#SBATCH --mail-type=END,FAIL\n"
            if email else "")

    # Bind read-only where possible; the output tree is the only writable path.
    binds = " ".join([
        f"--bind {shlex.quote(f'{yaml_dir}:{yaml_dir}:ro')}",
        f"--bind {shlex.quote(f'{POOL_SCRIPT.parent}:{POOL_SCRIPT.parent}:ro')}",
        f"--bind {shlex.quote(f'{out_dir}:{out_dir}')}",
        f"--bind {shlex.quote(f'{cache}:{cache}')}",
        *(f"--bind {shlex.quote(f'{d}:{d}:ro')}" for d in extra_binds),
    ])
    flags = " ".join(shlex.quote(f) for f in boltz_flags)
    seeds_literal = " ".join(str(s) for s in seeds)
    keep_conf_matrices = 1 if keep_conf_matrices else 0
    # `%N` caps simultaneously running tasks: these arrays are thousands of
    # tasks on a shared cluster, and nothing here benefits from running them
    # all at once.
    throttle = f"%{max_concurrent}" if max_concurrent else ""

    return f"""#!/bin/bash
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --gpus={size_class.gpus_flag()}
#SBATCH --time={size_class.time_limit}
#SBATCH --job-name={job_name}
#SBATCH --output={log_dir}/{job_name}_%A_%a.out
#SBATCH --array=0-{n_tasks - 1}{throttle}
{mail}
set -uo pipefail

FILELIST={shlex.quote(str(filelist))}
YAML_DIR={shlex.quote(str(yaml_dir))}
OUT_ROOT={shlex.quote(str(out_dir))}
SIF={shlex.quote(str(sif))}
CACHE={shlex.quote(str(cache))}
POOL={shlex.quote(str(POOL_SCRIPT))}

SEEDS=({seeds_literal})
KEEP_CONF_MATRICES={keep_conf_matrices}

STEM=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$FILELIST")
STEM="${{STEM%.yaml}}"
INPUT="$YAML_DIR/$STEM.yaml"
TASK_OUT="$OUT_ROOT/$STEM"

echo "=== $(date -Is) array=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID ==="
echo "node:   $SLURMD_NODENAME"
echo "gpu:    $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "input:  $INPUT"
echo "output: $TASK_OUT"
echo "seeds:  ${{SEEDS[*]}}"

if [ ! -f "$INPUT" ]; then
    echo "ERROR: missing input $INPUT" >&2
    exit 1
fi

# One prediction per seed, each in its own subdirectory. Seeds share this one
# task rather than becoming separate arrays: it keeps the submitted-job count
# inside the account's cap and reuses the already-loaded container.
FAILED=0
for SEED in "${{SEEDS[@]}}"; do
    SEED_OUT="$TASK_OUT/seed$SEED"

    # Idempotent per seed, so a resubmission only fills the gaps.
    if compgen -G "$SEED_OUT/boltz_results_*/predictions/*/pooled_*.npz" > /dev/null; then
        echo "--- seed $SEED: SKIP, already pooled"
        continue
    fi

    echo "--- seed $SEED: start $(date -Is)"
    mkdir -p "$SEED_OUT"

    apptainer run --nv {binds} \\
        "$SIF" predict "$INPUT" \\
        {flags} \\
        --seed "$SEED" \\
        --out_dir "$SEED_OUT" \\
        --cache "$CACHE"
    BOLTZ_RC=$?

    if [ "$BOLTZ_RC" -ne 0 ]; then
        echo "ERROR: seed $SEED: boltz predict exited $BOLTZ_RC" >&2
        FAILED=1
        continue
    fi

    # Mean-pool s and z, then delete the raw tensors: the full z for this set
    # would otherwise run into the terabytes, and three seeds triple it.
    apptainer exec {binds} "$SIF" python "$POOL" --pred-dir "$SEED_OUT"
    POOL_RC=$?

    if [ "$POOL_RC" -ne 0 ]; then
        echo "ERROR: seed $SEED: pooling exited $POOL_RC" >&2
        FAILED=1
        continue
    fi

    # Boltz catches a CUDA OOM internally ("ran out of memory, skipping
    # batch" / "Number of failed examples: 1"), writes nothing and still exits
    # 0, and the pooler treats "no embeddings" as not-an-error so that a
    # genuine upstream failure surfaces as boltz's own exit code. Without this
    # check the task would report COMPLETED having produced nothing at all --
    # which is exactly what happened to 182 of 199 ternary systems.
    if ! compgen -G "$SEED_OUT/boltz_results_*/predictions/*/pooled_*.npz" > /dev/null; then
        echo "ERROR: seed $SEED: boltz exited 0 but produced no pooled" \
             "embeddings (usually a caught CUDA OOM -- check for" \
             "'ran out of memory' above)" >&2
        FAILED=1
        continue
    fi

    # Drop bulky intermediates; the pooled npz, the structure and the
    # confidence JSONs are what downstream analysis reads.
    rm -rf "$SEED_OUT"/boltz_results_*/processed \\
           "$SEED_OUT"/boltz_results_*/msa \\
           "$SEED_OUT"/boltz_results_*/lightning_logs

    # Drop the per-model pae/pde/plddt matrices. This Boltz build writes them
    # unconditionally -- the writer gates on "pae" in prediction, not on
    # --write_full_pae -- and they are by far the largest thing here: 225 files
    # and ~210 MB per system against ~31 MB of structures. Nothing in this
    # pipeline reads them (the pooler and collector take the *scalar* summaries
    # from confidence_*.json, including complex_plddt and complex_pde), and
    # keeping them makes the run physically impossible: the full set would be
    # ~2.6 TB and ~2.8M files against ~1.1 TB and ~2M inodes free. Pass
    # --keep-conf-matrices to the submitter if a later analysis needs them, and
    # budget the space first.
    if [ "$KEEP_CONF_MATRICES" -eq 0 ]; then
        find "$SEED_OUT" -type f \\( -name 'pae_*.npz' -o -name 'pde_*.npz' \\
             -o -name 'plddt_*.npz' \\) -delete 2>/dev/null
    fi

    echo "--- seed $SEED: done $(date -Is)"
done

# Pack this system's structures into one zip. Boltz writes 25 .cif per seed, so
# 75 per system and ~940k across a full run -- on a filesystem with a hard
# inode ceiling that is already two thirds consumed. Packing here, in the task
# that produced them, keeps the file count flat as the run grows instead of
# needing a sweep afterwards. The zip is integrity-tested and its member count
# checked before any original is removed; on any doubt the .cif files stay and
# the task still reports its real status.
if compgen -G "$TASK_OUT"/seed*/boltz_results_*/predictions/*/*.cif > /dev/null; then
    mapfile -t CIFS < <(cd "$TASK_OUT" && find . -name '*.cif' -type f -printf '%P\\n')
    # `zip` adds to an existing archive and replaces same-named members, so a
    # resumed task that packs one more seed extends the zip correctly. Delete
    # the originals only once the archive passes its integrity test and holds at
    # least the members just added.
    if (cd "$TASK_OUT" && printf '%s\\n' "${{CIFS[@]}}" | zip -q -6 -@ structures.zip) \\
       && unzip -tqq "$TASK_OUT/structures.zip" > /dev/null 2>&1 \\
       && [ "$(unzip -Z1 "$TASK_OUT/structures.zip" | grep -c '[.]cif$')" \\
            -ge "${{#CIFS[@]}}" ]; then
        (cd "$TASK_OUT" && rm -f -- "${{CIFS[@]}}")
        echo "--- packed ${{#CIFS[@]}} structures into structures.zip"
    else
        echo "WARNING: could not pack structures; leaving .cif files in place" >&2
    fi
fi

echo "=== $(date -Is) task done (failed=$FAILED) ==="
exit "$FAILED"
"""


def count_in_flight() -> int | None:
    """Return how many array tasks this user currently has submitted.

    Counts individual array tasks (``squeue -r``), which is the unit the
    ``AssocGrpSubmitJobsLimit`` applies to.

    Returns:
        The task count, or ``None`` if squeue could not be queried -- the
        caller must not treat that as "plenty of room".
    """
    user = getpass.getuser()
    result = subprocess.run(["squeue", "-u", user, "-h", "-r"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    WARNING: squeue failed: {result.stderr.strip()}",
              file=sys.stderr)
        return None
    return sum(1 for line in result.stdout.splitlines() if line.strip())


def wait_for_capacity(n_tasks: int, limit: int, poll_seconds: int = 120) -> None:
    """Block until ``n_tasks`` more tasks fit under ``limit``.

    Args:
        n_tasks: Size of the array about to be submitted.
        limit: Maximum tasks allowed in flight.
        poll_seconds: Delay between checks.
    """
    while True:
        in_flight = count_in_flight()
        if in_flight is None:
            # Unknown occupancy: wait rather than submit blind, since sbatch
            # rejects the whole array once the limit is reached.
            print(f"    squeue unavailable; re-checking in {poll_seconds}s",
                  flush=True)
        elif in_flight + n_tasks <= limit:
            return
        else:
            print(f"    waiting: {in_flight} in flight, need room for "
                  f"{n_tasks} (limit {limit}); re-checking in {poll_seconds}s",
                  flush=True)
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit sharded Boltz-2 embedding array jobs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--system", nargs="+", required=True,
                        choices=["warhead_target", "e3_recruiter", "ternary"],
                        help="Which generated system set(s) to run.")
    parser.add_argument("--boltz-dir", type=Path, default=Path("TACK/data/boltz"),
                        help="Directory holding the YAML sets and manifests.")
    parser.add_argument("-o", "--out-dir", type=Path, required=True,
                        help="Root directory for predictions and logs.")
    parser.add_argument("--cache", type=Path, default=CACHE_DEFAULT,
                        help="Boltz model-weight cache. Defaults to the shared "
                             "pre-populated cache rather than ~/.boltz, which "
                             "would need a ~6 GB download.")
    parser.add_argument("--sif", type=Path, default=SIF_DEFAULT,
                        help="Boltz Apptainer image.")
    # NB: the compute allocation (berzelius-2026-299) is not the same as the
    # storage project (berzelius-2026-62) that holds these files.
    parser.add_argument("--account", default="berzelius-2026-299")
    parser.add_argument("--partition", default="berzelius")
    parser.add_argument("--email", default=None,
                        help="Address for END/FAIL notifications.")
    parser.add_argument("--recycling-steps", type=int,
                        default=PAPER_RECYCLING_STEPS,
                        help="Boltz trunk recycling iterations. This DOES "
                             "change the pooled s/z embeddings.")
    parser.add_argument("--diffusion-samples", type=int,
                        default=PAPER_DIFFUSION_SAMPLES,
                        help="Structures sampled per system. Affects the saved "
                             "structure and confidence scores only, not the "
                             "trunk embeddings, and dominates runtime.")
    parser.add_argument("--sampling-steps", type=int, default=None,
                        help="Diffusion steps per sample. Boltz default if unset.")
    parser.add_argument("--max-parallel-samples", type=int, default=None,
                        help="How many diffusion samples to denoise at once. "
                             "Boltz's own default (None) denoises all of them "
                             "together, which does raise peak memory -- but it "
                             "is NOT what causes the large-system OOMs, so "
                             "leave it unset. Measured: a 1343-token system on "
                             "a 40GB A100 died identically at 31:13 with "
                             "--max_parallel_samples 1 and with 5, while "
                             "1500-token systems ran on 80GB with the flag "
                             "absent. The peak is in the trunk, which is "
                             "quadratic in tokens and runs before any "
                             "sampling; route by GPU size instead "
                             "(--long-threshold).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(PAPER_SEEDS),
                        help="RNG seeds to run per system, each into its own "
                             "seed<N>/ subdirectory. Defaults to the paper's "
                             "three. Confidence scores are kept per seed; the "
                             "collector averages the embeddings across them.")
    parser.add_argument("--msa-dir", type=Path, default=None,
                        help="Precomputed MSA directory to bind read-only into "
                             "the container. Required when the YAMLs were "
                             "generated with --msa-dir, since they reference "
                             "the CSVs by absolute path.")
    parser.add_argument("--time-short", default=SHORT.time_limit,
                        help="Wall clock per task for the 40GB class. Keep it "
                             "close to the measured task time: a limit that "
                             "would overlap a maintenance reservation blocks "
                             "the job from starting at all.")
    parser.add_argument("--time-long", default=LONG.time_limit,
                        help="Wall clock per task for the 80GB class.")
    # Measured with MSAs enabled and 25 diffusion samples: a 40GB A100 succeeded
    # on 17/17 systems up to 1014 tokens and failed 182/182 at >=1343 (boundary
    # band 1000-1250 is mixed, 27/147), regardless of --max_parallel_samples.
    # An 80GB A100 ran 6/7 systems in the 1500-1749 band (37:47 per seed at
    # ~1500 tokens), the one failure being the largest at 1749. The pre-MSA
    # single-sequence runs reached 2563 tokens on 40GB, so this ceiling came in
    # with the MSAs: depth multiplies the trunk's pair activations.
    parser.add_argument("--long-threshold", type=int, default=1000,
                        help="Total protein tokens at/above which to use an "
                             "80GB GPU. Measured 40GB ceiling with MSAs is "
                             "~1000 tokens.")
    # Measured 80GB ceiling with the paper configuration: 1803 and 2050 tokens
    # succeed, 2884 and 3488 OOM within ~2 min of start (and still OOM at
    # --num_subsampled_msa 512, so MSA depth is not the lever either -- the
    # N x N pair representation is, with the triangle-attention kernels absent
    # from the image). The boundary is not a clean function of protein length:
    # one 1749-token system failed while 2050 passed, because ligand atoms and
    # per-protein MSA depth also count. Expect scattered failures near the top
    # of the band; the task script reports them rather than hiding them.
    parser.add_argument("--max-tokens", type=int, default=2100,
                        help="Skip systems longer than this; they OOM even on "
                             "an 80GB A100.")
    parser.add_argument("--keep-conf-matrices", action="store_true",
                        help="Keep each model's pae/pde/plddt npz files. This "
                             "Boltz build writes them whatever "
                             "--write_full_pae says, and they are ~210 MB and "
                             "225 files per system against ~31 MB of "
                             "structures -- ~87%% of a run's bytes and ~60%% of "
                             "its files. Nothing in this pipeline reads them "
                             "(the scalar summaries come from "
                             "confidence_*.json), and keeping them puts the "
                             "full run at ~2.6 TB / ~2.8M files, well past the "
                             "space and inodes available. Budget the space "
                             "before passing this.")
    parser.add_argument("--min-tokens", type=int, default=0,
                        help="Skip systems shorter than this. Use with "
                             "--max-tokens to submit one size band at a time, "
                             "so a newly proven band can be added without "
                             "resubmitting the arrays already queued.")
    parser.add_argument("--shard-size", type=int, default=MAX_ARRAY_TASKS,
                        help=f"Array tasks per job (cluster max {MAX_ARRAY_TASKS}).")
    parser.add_argument("--max-concurrent", type=int, default=40,
                        help="Cap simultaneously running tasks per array "
                             "(SLURM '%%N'). 0 disables the cap.")
    parser.add_argument("--max-in-flight", type=int, default=DEFAULT_MAX_IN_FLIGHT,
                        help="Wait for capacity rather than letting sbatch "
                             "refuse once the account's submit limit is hit. "
                             "0 disables waiting.")
    parser.add_argument("--only", nargs="+", metavar="SHARD",
                        help="Submit only these shards by name (e.g. short_04 "
                             "long_00). Useful to resume a partly-submitted "
                             "plan without re-queueing finished arrays.")
    parser.add_argument("--submit", action="store_true",
                        help="Actually run sbatch. Without it, scripts are "
                             "written and the plan printed, but nothing queued.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Alias for omitting --submit.")
    args = parser.parse_args()

    if args.shard_size > MAX_ARRAY_TASKS:
        parser.error(f"--shard-size cannot exceed {MAX_ARRAY_TASKS} "
                     "(SLURM MaxArraySize on Berzelius is 1001)")
    if not args.sif.is_file():
        parser.error(f"Boltz image not found: {args.sif}")

    out_dir = args.out_dir.resolve()
    cache = args.cache.resolve()
    jobs_root = out_dir / "_jobs"

    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"--seeds has duplicates: {args.seeds}")

    # --seed is appended per seed by the task script, not here.
    boltz_flags = [
        *BOLTZ_FLAGS,
        "--recycling_steps", str(args.recycling_steps),
        "--diffusion_samples", str(args.diffusion_samples),
    ]
    if args.sampling_steps is not None:
        boltz_flags += ["--sampling_steps", str(args.sampling_steps)]
    if args.max_parallel_samples is not None:
        boltz_flags += ["--max_parallel_samples", str(args.max_parallel_samples)]

    extra_binds: list[Path] = []
    if args.msa_dir is not None:
        msa_dir = args.msa_dir.resolve()
        if not msa_dir.is_dir():
            parser.error(f"--msa-dir does not exist: {msa_dir}")
        extra_binds.append(msa_dir)

    short = SHORT.with_time(args.time_short)
    long_ = LONG.with_time(args.time_long)

    print("boltz predict " + " ".join(boltz_flags))
    print(f"seeds per system: {args.seeds}")
    print(f"wall clock: short={short.time_limit} long={long_.time_limit}\n")

    planned: list[tuple[str, Path, int]] = []
    grand_total = 0

    for system in args.system:
        manifest = args.boltz_dir / f"{system}_manifest.csv"
        yaml_dir = (args.boltz_dir / system).resolve()
        if not manifest.is_file():
            sys.exit(f"ERROR: manifest not found: {manifest}\n"
                     "       Run generate_boltz_yamls.py first.")

        rows = read_manifest(manifest)
        by_class, excluded = classify(rows, args.long_threshold,
                                      args.max_tokens, args.min_tokens)

        print(f"[{system}] {len(rows)} systems from {manifest.name}")
        if excluded:
            print(f"  excluded (outside {args.min_tokens}-{args.max_tokens} "
                  f"tokens): {len(excluded)}")

        system_out = out_dir / system
        log_dir = system_out / "logs"
        jobs_dir = jobs_root / system
        for d in (system_out, log_dir, jobs_dir):
            d.mkdir(parents=True, exist_ok=True)

        if excluded:
            (jobs_dir / "excluded.txt").write_text("\n".join(excluded) + "\n")

        for size_class in (SHORT, LONG):
            names = sorted(by_class[size_class])
            if not names:
                continue
            # classify() keys on the module-level classes; submit with the
            # wall clock chosen for this run.
            size_class = short if size_class is SHORT else long_
            chunks = shard(names, args.shard_size)
            print(f"  {size_class.name:5s} ({size_class.gpu_type}, "
                  f"{size_class.time_limit}): {len(names)} systems "
                  f"-> {len(chunks)} array job(s)")

            for idx, chunk in enumerate(chunks):
                filelist = jobs_dir / f"{size_class.name}_{idx:02d}.txt"
                filelist.write_text("\n".join(chunk) + "\n")

                script = build_script(
                    system=system, size_class=size_class, shard_idx=idx,
                    filelist=filelist, n_tasks=len(chunk), yaml_dir=yaml_dir,
                    out_dir=system_out, log_dir=log_dir, cache=cache,
                    sif=args.sif.resolve(), account=args.account,
                    partition=args.partition, email=args.email,
                    max_concurrent=args.max_concurrent,
                    boltz_flags=boltz_flags, extra_binds=extra_binds,
                    seeds=args.seeds,
                    keep_conf_matrices=args.keep_conf_matrices,
                )
                script_path = jobs_dir / f"{size_class.name}_{idx:02d}.sh"
                script_path.write_text(script)
                script_path.chmod(0o755)

                planned.append((system, script_path, len(chunk)))
                grand_total += len(chunk)

    print(f"\n{len(planned)} array job(s), {grand_total} tasks total")
    print(f"scripts: {jobs_root}")

    if not args.submit or args.dry_run:
        print("\nDry run: nothing submitted. Re-run with --submit to queue these.")
        return

    if args.only:
        available = sorted(p[1].stem for p in planned)
        wanted = set(args.only)
        planned = [p for p in planned if p[1].stem in wanted]
        if not planned:
            sys.exit(f"ERROR: --only matched no shards. Available: {available}")
        print(f"--only: submitting {len(planned)} of {len(available)} shards")

    print()
    for system, script_path, n_tasks in planned:
        if args.max_in_flight:
            wait_for_capacity(n_tasks, args.max_in_flight)
        result = subprocess.run(["sbatch", str(script_path)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ERROR submitting {script_path.name}: {result.stderr.strip()}",
                  file=sys.stderr)
            sys.exit(result.returncode)
        print(f"  {system}/{script_path.name}: {result.stdout.strip()} "
              f"({n_tasks} tasks)")

    print("\nMonitor with:  squeue -u $USER")


if __name__ == "__main__":
    main()
