# Boltz-2 structure prediction and embeddings for the TACK dataset

Builds Boltz-2 input YAMLs from `TACK/data/TACK-Dataset.csv`, runs them on
Berzelius, and reduces the output to pooled embeddings plus a scores table.

Three system types are derived from each dataset row:

| Set | Chains | Built from |
|---|---|---|
| `ternary` | target (A) + recruiter/E3 (B) + PROTAC (C) | `Degradation_Target_Sequence`, `Recruiter_Sequence`, `SMILES` |
| `warhead_target` | target (A) + warhead (B) | `Degradation_Target_Sequence`, `SMILES_Warhead` |
| `e3_recruiter` | recruiter/E3 (A) + E3 ligand (B) | `Recruiter_Sequence`, `SMILES_Recruiter` |

The warhead and E3-ligand columns are *fragments*: they carry a dummy atom
(`[*:1]` / `[*:2]`) where the linker was attached. Each is capped with an
explicit hydrogen and re-canonicalised with RDKit before being written as a
ligand, since Boltz-2 needs a chemically complete molecule.

## Identity and hashing

Every system is identified by a **16-hex-character blake2b digest** of its raw
identity fields — for `warhead_target`, the `(SMILES_Warhead,
Degradation_Target_Sequence)` pair exactly as it appears in the CSV.

Hashing the *raw* CSV fields rather than the RDKit-canonicalised output keeps
the identifier reproducible for anyone holding only the CSV and the Python
standard library, independent of the installed RDKit version. Filenames are
`<GENE>__<digest>.yaml` (`<TARGET>__<E3>__<digest>.yaml` for ternary),
following the convention of this project's earlier runs in
`TACK/backups/boltz.zip`.

Re-running the generator on an updated CSV therefore reproduces identical
filenames for unchanged systems and only adds files for new ones.

## Scripts

| Script | Role |
|---|---|
| `boltz_common.py` | Shared hashing, SMILES capping, YAML emission, manifest I/O |
| `generate_boltz_yamls.py` | CSV → YAML sets + manifests |
| `precompute_msas.py` | Fetch MSAs once per unique protein (pair), for reuse |
| `submit_boltz_embeddings.py` | Sharded SLURM array jobs (predict + pool) |
| `pool_boltz_embeddings.py` | In-job mean-pooling; deletes the raw tensors |
| `collect_boltz_embeddings.py` | Aggregate pooled vectors + scores across a run |

## Environment

The generator and collector need `pandas`, `numpy` and RDKit. On Berzelius:

```bash
PY=/proj/berzelius-2026-62/users/x_steri/TACKOS-top/TACKOS/.venv-hpc-gpu/bin/python
```

`pool_boltz_embeddings.py` deliberately depends on **numpy only**, so it runs
inside the Boltz container on the compute node with no host environment.

## 1. Generate the YAMLs

```bash
cd /proj/berzelius-2026-62/users/x_steri/TACKOS-top
$PY TACK/scripts/boltz/generate_boltz_yamls.py \
    --csv TACK/data/TACK-Dataset.csv \
    --out-dir TACK/data/boltz
```

Writes `TACK/data/boltz/{ternary,warhead_target,e3_recruiter}/` plus a
`<system>_manifest.csv` beside each, recording the digest, filename, protein
lengths, ligand SMILES, how many dataset rows collapsed into the system, and
the gene/UniProt metadata needed to join back to the dataset.

MSA handling is chosen here, at generation time, via three mutually exclusive
modes:

| Flag | YAML written | Use |
|---|---|---|
| *(none)* | `msa: empty` | Single-sequence mode — no MSA at all |
| `--msa-dir DIR` | `msa: DIR/<hash>_<chain>.csv` | **Default for real runs.** Precomputed MSAs, see step 1b |
| `--use-msa-server` | key omitted | Boltz fetches per task. Needs compute-node internet; slow and rate-limited at this scale |

With `--msa-dir`, systems whose MSAs are not yet cached are **skipped** and
counted as `MSA not cached`, so a set generated against a partly-filled cache
stays internally consistent — regenerate once the cache is complete.

### Current counts

| Set | Unique systems | Protein tokens (min / median / max) |
|---|---|---|
| `ternary` | 8883 | 275 / 1133 / 7538 |
| `warhead_target` | 3171 | 108 / 758 / 7096 |
| `e3_recruiter` | 1540 | 125 / 442 / 1749 |

Rows are skipped when an identity field is blank (no split available, or no
sequence), when a sequence contains non-canonical residues (21 rows carry
selenocysteine `U`, which the Boltz tokeniser rejects), or when RDKit cannot
parse the SMILES (1 PROTAC). Counts per reason are printed per run.

## 1b. Precompute the MSAs

Run from a node with internet (the login node works) and inside the Boltz
container, which provides `boltz` itself:

```bash
SIF=/proj/berzelius-2026-62/users/x_ribec/software/boltz/boltz.sif
# The container's default `python` is NOT the Boltz environment and cannot
# import boltz -- name the conda interpreter explicitly.
apptainer exec --bind /proj:/proj "$SIF" /opt/conda/envs/boltz/bin/python \
    TACK/scripts/boltz/precompute_msas.py \
    --boltz-dir TACK/data/boltz --system ternary \
    --msa-dir TACK/data/boltz/msa_cache --workers 4
```

Repeat per `--system`. Resumable: a protein (pair) whose CSVs already exist is
skipped, so the sweep can be interrupted freely.

**Why precompute rather than `--use_msa_server`.** The MSA is a property of the
protein, not of the ligand, and the same proteins recur across hundreds of
systems:

| Set | Systems | Unique proteins / pairs | Reuse |
|---|---|---|---|
| `ternary` | 8883 | 401 pairs | 22.2× |
| `warhead_target` | 3171 | 288 | 11.0× |
| `e3_recruiter` | 1540 | 26 | 59.2× |

Fetching per task would issue ~13 600 queries to a shared free service instead
of 715, and would leave each GPU idle for minutes during a CPU-only download —
long enough to attract the cluster's efficiency watchdog.

**The caching unit for a two-protein system is the *pair*, not the sequence.**
`boltz.main.compute_msa` runs mmseqs2 twice — once with `use_pairing=True` over
both chains, once unpaired — and writes one CSV per chain whose `key` column
carries the pairing index (`-1` for unpaired rows); Boltz pairs rows by matching
keys at featurisation. The paired half therefore depends on *both* sequences,
and caching per sequence would silently discard the inter-chain co-evolutionary
signal that protein–protein interface prediction depends on. For single-chain
systems `compute_msa` skips the pairing pass, so only `<hash>_A.csv` is written.

A sequence appearing both alone and in a pair is fetched twice, under different
hashes — deliberately, since its paired half differs.

## 2. Submit the prediction jobs

```bash
$PY TACK/scripts/boltz/submit_boltz_embeddings.py \
    --system warhead_target e3_recruiter \
    --boltz-dir TACK/data/boltz \
    --msa-dir TACK/data/boltz/msa_cache \
    --out-dir /proj/berzelius-2026-62/users/x_steri/boltz-runs-msa \
    --dry-run          # writes the scripts and prints the plan, queues nothing
```

`--msa-dir` is required whenever the YAMLs were generated with precomputed
MSAs: they reference the CSVs by absolute path, so that directory has to be
bound read-only into the container.

Swap `--dry-run` for `--submit` to queue. Scripts and per-shard file lists are
written under `<out-dir>/_jobs/<system>/` whether or not you submit, so they can
be inspected or `sbatch`-ed by hand.

### Sampling configuration

Defaults follow Rossetti *et al.*, "Predicting PROTAC-mediated ternary
complexes with AlphaFold3 and Boltz-1", *Digital Discovery* **2025**, 4,
3782–3809 (§2.5), which configured Boltz with **10 recycling steps and 25
diffusion samples**, mirroring AF3's defaults, and ran **three seeds (24, 37,
42)** per complex with MSAs enabled.

| Parameter | Here | Paper |
|---|---|---|
| `--recycling-steps` | 10 | 10 |
| `--diffusion-samples` | 25 | 25 |
| `--seeds` | 24 37 42 | 24, 37, 42 |
| MSA | precomputed ColabFold | yes |
| Ligand input | SMILES | SMILES *and* CCD |

Ligand input is SMILES-only by necessity: CCD codes exist only for ligands
already deposited in the PDB, and these are dataset PROTACs. Worth knowing that
the paper measured CCD input as the more accurate of the two (mean RMSD 4.32 Å
vs 4.88 Å for Boltz-1), so SMILES is the weaker of the two representations.

Measured cost: **~6.7 min per seed** for a 627-token system on a 40 GB A100,
so ~20 min per system for three seeds, scaling up steeply with length. Over
3860 completed tasks (3 seeds each): `e3_recruiter` mean 8–13 min / max 30,
`warhead_target` mean 19–41 / max 108, `ternary` mean ~90 / max 98.

The extra diffusion samples cost less time than one might assume — one system,
627 tokens, same seed: **1 sample 2:26, 5 samples 3:07, 25 samples 6:29**. So
~2:16 is fixed cost (weights, MSA, trunk) and each extra sample adds ~10 s;
25 samples is **2.7×** one sample, not 25×, because the trunk dominates.

#### GPU memory: route by GPU size, not by sample parallelism

With MSAs enabled, **GPU memory — not time — is what limits system size**, and
the limit is set by the trunk, which is quadratic in tokens and runs before any
diffusion sampling. Measured with the full paper configuration:

| Tokens | GPU | Result |
|---|---|---|
| ≤1014 | 40 GB | 17/17 succeeded |
| 1000–1250 | 40 GB | mixed, 27/147 |
| ≥1343 | 40 GB | **0/182** |
| 1500–1749 | 80 GB | 6/7 succeeded, 37:47 per seed at ~1500 |

`--max_parallel_samples` is **not** the lever, despite caching all diffusion
samples concurrently by default. A 1343-token system on a 40 GB card died
*identically at 31:13* with the flag set to 1 and to 5, while the 80 GB
successes ran with the flag absent — so the submitter leaves it unset. The tell
was the identical wall time across two values of the knob: that places the
fault upstream of it.

The pre-MSA, single-sequence runs reached 2563 tokens on the same 40 GB cards,
so the ceiling arrived with the MSAs: depth multiplies the trunk's pair
activations.

Two things make this failure mode nasty, and both are now guarded:

* **Boltz catches the OOM and exits 0.** The log says `WARNING: ran out of
  memory, skipping batch` and `Number of failed examples: 1`, nothing is
  written, and the process returns success — after burning the full runtime
  (~31 min per seed). The task script now treats "no pooled embeddings" as a
  failure so SLURM state reflects reality.
* **The optimised kernels are absent from the image** (`cuequivariance_torch`,
  `trifast` all missing), so `--no_kernels` is *mandatory* here and is not
  available as a memory lever.

`--long-threshold` defaults to **1000** tokens accordingly (was 1500), routing
anything larger to an 80 GB GPU. Berzelius has 33 × 8 = 264 A100-80GB against
59 × 8 = 472 A100-40GB, so that routing is affordable.

The 80 GB ceiling was then measured directly, one seed per size with
`--diffusion_samples 1` (the trunk is the peak, so one sample probes memory at
a fraction of the cost):

| Tokens | 80 GB, paper config | At `--num_subsampled_msa 512` |
|---|---|---|
| 1,803 | OK (32:38) | — |
| 2,050 | OK (45:26) | — |
| 2,884 | OOM after 3:35 | OOM |
| 3,488 | OOM after 4:03 | OOM |

Hence `--max-tokens` defaults to **2100**. Halving the MSA depth rescues
nothing, so the binding term is the N × N pair representation and the absent
triangle-attention kernels; the only real fix above the ceiling is an image
built with `trifast` / `cuequivariance`.

**The boundary is not a clean function of protein length.** One 1,749-token
system failed while 2,050 passed, because ligand atoms are one token each and
per-protein MSA depth varies. Expect scattered failures near the top of the
band — the task script reports them rather than hiding them.

`--min-tokens` exists for exactly this situation: pairing it with
`--max-tokens` submits one size band at a time, so a newly proven band is added
without resubmitting (and so duplicating) arrays already in the queue. Two
submitters must not run concurrently against the same `--out-dir`, since they
write the same `_jobs/<system>/*.sh` paths.

#### Pausing the run to free GPUs for other work

This run occupies thousands of queued tasks for days. To get out of the way of
something else without losing progress:

```bash
scancel <wave-submitter-jobid>                 # stop it queueing more arrays
scontrol hold <array-jobid> [<array-jobid> ...]   # park what is queued
# later:
scontrol release <array-jobid> [<array-jobid> ...]
sbatch TACK/scripts/boltz/submit_wave_job.sh   # only if arrays remain unqueued
```

`scontrol hold` keeps each array queued with its original submit time, so
nothing re-runs and no queue position is thrown away; the reason shows as
`JobHeldUser`. Cancel the submitter rather than holding it — `hold` does nothing
to a job that is already running, and `scontrol suspend` is root-only, so a user
cannot actually suspend a running job. The submitter is safe to cancel because
it takes an `flock` and skips finished systems, so resubmitting continues where
it stopped.

For tasks that are **already running** the only choices are to let them finish or
`scancel` them. A cancel is cheap here: the per-seed skip means at most the one
seed in flight is lost, not the system.

Do not lower a held array's `TimeLimit` to dodge a reservation and then forget
it — see the reservation note in the GPU-routing section above.

#### Run the wave submitter as a Slurm job, never with `nohup`

The full plan is ~12.5k array tasks against an account cap
(`AssocGrpSubmitJobsLimit`) of ~4000, so the submitter must drip-feed: submit a
shard, wait for tasks to drain, submit the next. That takes days, and a
login-node background process does not last that long — Berzelius login
sessions run with `Linger=no`, so user processes are killed when the session
ends. Measured: a `nohup`-ed submitter died mid-wait after ~1h45 with two
thirds of the plan never queued, leaving nothing in `squeue` and no error
anywhere except a log that simply stopped growing.

Submit the wrapper instead, which runs the same submitter from a CPU node:

```bash
sbatch TACK/scripts/boltz/submit_wave_job.sh
```

It holds an `flock` on `_jobs/.wave-submitter.lock` so only one submitter can
ever run per `--out-dir`, and it resubmits itself when its wall clock runs low,
continuing where it stopped. Two concurrent submitters are the failure to avoid:
they write the same shard scripts and can queue the same system twice, which
puts two tasks in one output directory.

To check that it is alive, watch the log *grow* — `_jobs/wave-submitter_<jobid>.out`
gets a line every 120 s while it waits. A stale mtime is the only symptom of a
dead submitter.

#### How the three seeds are run and reduced

All three seeds run **sequentially inside one array task**, each into
`<stem>/seed<N>/`. They are not three separate arrays, because the account's
submitted-job cap (~4000) is the binding constraint, and because a single task
pays the container and weight-loading cost once.

The seed reaches the trunk as well as the diffusion sampler, so the three runs
are three genuinely different samples of one system (see the measurement
below). The collector therefore:

* **averages** `s_mean` and `z_mean` across the seeds (in float64) and stores
  one embedding per system;
* **keeps every seed's confidence scores** in `<system>_per_seed_scores.csv`,
  and summarises them as `<metric>_mean` / `<metric>_std` per system, since
  each score describes a *different* predicted structure;
* **keeps every seed's structure**, as `<hash>_seed<N>.cif`.

#### Measured seed sensitivity

One `warhead_target` system (627 tokens) was predicted under the full
configuration above, twice at **different** seeds and twice at the **same**
seed:

| | different seeds (24 vs 42) | same seed (42 twice) |
|---|---|---|
| `s_mean` bit-identical | no | **yes** |
| `s_mean` max abs / max rel diff | 1.70e-01 / 1.82e-04 | 0 / 0 |
| `z_mean` max abs / max rel diff | 9.52e-02 / 5.79e-04 | 0 / 0 |
| `confidence_score` | 0.5695 / 0.5622 | identical |

Both halves matter. Boltz-2 is **bit-deterministic given the seed** on this
GPU, so the embeddings are exactly reproducible from the recorded seed — this
is not float32 kernel noise. And the seed genuinely reaches the trunk, because
`--subsample_msa` defaults to **True** with `--num_subsampled_msa 1024`: each
run draws a different 1024-row subsample of the MSA, so each seed feeds the
trunk a different input.

So averaging `s`/`z` across the three seeds is a real **MSA-subsample
ensemble**, not three copies of one number — and it only became meaningful once
MSAs were enabled, since a single-sequence run has nothing to subsample.

Ligand input is SMILES-only by necessity: CCD codes exist only for ligands
already deposited in the PDB, and these are dataset PROTACs. Worth knowing that
the paper measured CCD input as the more accurate of the two (mean RMSD 4.32 Å
vs 4.88 Å for Boltz-1), so SMILES is the weaker of the two representations.

Override any of these per submission:

```bash
--recycling-steps 3 --diffusion-samples 1 --seeds 42   # the cheap configuration
```

### Why not `boltz/submit-boltz.py --per-file`

The shared wrapper emits a single `--array=0-<n-1>`. Berzelius has
`MaxArraySize = 1001`, so it cannot express the 3171-task warhead-target set.
This submitter also adds two things the wrapper has no option for:

* **GPU routing by size.** Attention cost is quadratic in sequence length, and
  target sequences run from 108 to 7096 residues. Systems at or above
  `--long-threshold` (default **1000** tokens, the measured 40 GB ceiling with
  MSAs) go to an A100-80GB with a 6 h limit; the rest to an A100-40GB with 4 h.
  Keep wall clocks close to the measured task time: Berzelius schedules
  **maintenance reservations across every node**, and a job whose limit would
  run into one cannot start at all — it sits as `ReqNodeNotAvail, Reserved for
  maintenance` until the reservation ends, even if it would have finished hours
  earlier. `scontrol update jobid=<id> TimeLimit=<hh:mm:ss>` lowers the limit on
  an already-queued job in place, which beats cancelling and resubmitting.
  The GPU *type* is requested explicitly
  (`--gpus=A100-SXM4-80GB:1`) rather than through `-C fat`, because one fat node
  (node094) is MIG-partitioned into 10 GB slices that would be selected by the
  constraint but cannot hold these systems.
* **In-job pooling** (see below).

Systems above `--max-tokens` (default 4000) are excluded and listed in
`_jobs/<system>/excluded.txt`; at present that is one 7096-residue target.

### Disk: why pooling happens inside the job

`--write_embeddings` saves the trunk representations as `s` [N, 384] and
`z` [N, N, 128]. `z` is **quadratic** in sequence length: a single 7000-token
system is ~24 GB, and retaining raw `z` for the warhead-target set alone would
be ~1.2 TB against ~2.3 TiB free on the project.

Each task therefore runs `pool_boltz_embeddings.py` immediately after its
prediction, which computes all seven pools (in float64, to avoid precision loss
when summing tens of millions of float32s), writes a ~4 kB `pooled_<id>.npz`,
and deletes the raw file. The bulky `processed/`, `msa/` and `lightning_logs/`
intermediates are removed afterwards — in that order, since the pooler reads
`processed/` for its token layout.

Pooled totals are a few GB rather than a terabyte. **Raw `z` is not recoverable
without re-running** — this is the tradeoff that was chosen deliberately.

Three seeds triple what is kept, but what is kept is small: the earlier
single-seed binary run was 21 GB of run tree and 2.0 GB of structures for 4708
systems, so ~0.4 MB of structure per prediction.

### Resumability

Tasks are idempotent **per seed**: a `seed<N>/` whose `pooled_*.npz` already
exists is skipped, so a task that died after two of three seeds resumes at the
third. A partly-failed array can simply be resubmitted with the same script.

To re-run a set under a different configuration, point `--out-dir` at a fresh
tree instead of deleting results — the MSA re-run lives in
`boltz-runs-msa/`, keeping the earlier single-sequence run in `boltz-runs/`
intact as a comparison baseline.

### Model-weight cache

`--cache` defaults to the shared, pre-populated
`/proj/berzelius-2026-62/users/x_ribec/software/boltz/cache` rather than the
usual `~/.boltz`. The weights are ~6 GB and this account's home directory is
already over its 20 GiB quota; the shared cache works read-only.

### SLURM account

`--account` defaults to **`berzelius-2026-299`**, this user's compute
allocation. Note that it differs from the storage project
(`berzelius-2026-62`) that holds these files, and from the
`Berzelius-2026-62` default in `boltz/README.md`, which fails here with
"Invalid account or account/partition combination".

#### Disk footprint: both space and inodes are binding

Boltz writes a lot per system. Measured, one system at three seeds:

| Artifact | Files | Size | Read by this pipeline? |
|---|---|---|---|
| `pae`/`pde`/`plddt_*.npz` | 225 | ~210 MB | **no** |
| `<id>_model_<k>.cif` | 75 | ~31 MB | yes (structures) |
| `confidence_*.json` | 75 | ~50 kB | yes (scalar scores) |
| `pooled_*.npz` | 3 | ~12 kB | yes (embeddings) |

378 files and ~243 MB per system, so a full ~12.5k-system run would be ~3 TB in
~4.7M files. The filesystem has **4.9 TB and a hard ceiling of 5.8M inodes**,
shared with everything else in the project — so the run does not fit unless the
footprint is cut. Two measures, both in the task script:

* **The confidence matrices are deleted after pooling.** Nothing here reads
  them: the pooler and collector take the *scalar* summaries from
  `confidence_*.json`, `complex_plddt` and `complex_pde` included. They are 87%
  of the bytes and 60% of the files. This Boltz build writes them whatever
  `--write_full_pae` says, because the writer gates on `"pae" in prediction`
  rather than on the flag, so deleting afterwards is the only lever.
  `--keep-conf-matrices` keeps them; budget the space first.
* **Structures are packed into one `structures.zip` per system**, holding every
  seed's `.cif` at ~3.5x compression (31 MB -> 8.9 MB, 75 files -> 1). The
  archive is integrity-tested and its member count checked before any original
  is deleted.

For a tree produced before this existed, sweep it with:

```bash
TACK/scripts/boltz/archive_structures.sh --all          # add --dry-run first
TACK/scripts/boltz/archive_structures.sh --all --drop-conf-matrices
```

It is idempotent and interruptible: a system that already has an archive is
skipped, so a run killed with the login session resumes on the next invocation.
Applied to the first 3.7k completed systems this recovered ~700 GB and ~900k
inodes, taking the filesystem from 78% full / 66% of inodes to 65% / 50%.

`collect_boltz_embeddings.py` reads **either** layout — loose `.cif` or a
`structures.zip` member — so collection is unaffected by whether a tree has
been packed.

## 3. Collect the results

```bash
$PY TACK/scripts/boltz/collect_boltz_embeddings.py \
    --run-dir /proj/berzelius-2026-62/users/x_steri/boltz-runs \
    --boltz-dir TACK/data/boltz \
    --system warhead_target e3_recruiter \
    --out-dir TACK/data/boltz/embeddings
```

Per set — and again as `all_systems_*` combining every set in one run — writes:

| File | Contents |
|---|---|
| `<prefix>_<pool>.npz` | **keyed**: one vector per digest, averaged over seeds — one file per pool (see below) |
| `<prefix>_stacked.npz` | **stacked**: every pool as [n, dim] + `system_hash` [n], one shared row order |
| `<prefix>_scores.csv` | one row per system: `<metric>_mean` / `<metric>_std` over its seeds, `n_seeds`, `seeds`, + manifest metadata |
| `<prefix>_per_seed_scores.csv` | one row per system **and seed**: that seed's own scores and structure path |
| `<prefix>_missing.csv` | systems with no pooled output, plus `partial --` rows for systems missing *some* seeds |
| `structures/<system>/<hash>_seed<N>.cif` | every seed's predicted structure |

### The seven pools

`pool_boltz_embeddings.py` reduces each prediction to seven vectors, not one:

| Pool | Dim | Tokens averaged |
|---|---|---|
| `s_mean` | 384 | every token — the whole complex |
| `s_protein` | 384 | protein tokens only |
| `s_ligand` | 384 | ligand tokens only |
| `s_pocket5` | 384 | protein tokens within **5 Å** of any ligand atom |
| `z_mean` | 128 | every token pair |
| `z_interface` | 128 | protein × ligand pairs, symmetrised |
| `z_protein_protein` | 128 | chain A × chain B pairs — for ternary, **target × E3** |

**Why not just `s_mean`.** Boltz tokenises one token per residue and one per
ligand heavy atom, so the ligand is a small minority of what a global mean
averages over:

| Set | protein tokens (median) | ligand tokens | ligand share of `s_mean` | protein–ligand share of `z_mean` |
|---|---|---|---|---|
| `warhead_target` | 758 | 30 | 3.9 % | 7.6 % |
| `e3_recruiter` | 442 | 28 | 6.4 % | 11.9 % |
| `ternary` | 1133 | 63 | 5.3 % | 10.0 % |

With 285 unique targets across 8883 ternary systems, the ~95 % protein majority
is near-constant within a target, so `s_mean` largely encodes *target identity*
rather than binding. The masked pools isolate the part that varies with the
ligand. (`z_mean` is less affected in ternary, where the target–E3 cross block
is already ~40 % of all pairs.)

**Where the masks come from.** `processed/structures/<id>.npz` records the chain
and residue layout, which is how `tokenize_structure` assigns tokens, so the map
is read rather than guessed; the pocket needs predicted coordinates, parsed from
`<id>_model_0.cif`. Both exist only until the task script deletes `processed/`,
which is why pooling runs first in each task — **anything not pooled here needs
the prediction re-run.**

Pools are emitted only when their inputs are available: a layout that disagrees
with the tensor's token count emits the whole-complex pools alone rather than
mislabelled masks, and `z_protein_protein` requires exactly two protein chains.
Each system's `pools` column in the scores CSV lists what it actually got, and a
pool missing for any system is left out of the *stacked* file (so its rows stay
aligned with `system_hash`) while remaining in the keyed file.

Validated on a real BRD9 + warhead prediction: all pools match analytically
known values on a synthetic tensor, and the 5 Å mask selects 14 residues
including Asn216 (2.76 Å) and Tyr173 — the conserved bromodomain
acetyl-lysine anchors — plus the ZA-loop hydrophobic cluster and gatekeeper
Tyr222.

### npz layouts

Both npz layouts are written because they serve different consumers. The
**keyed** layout matches the project's existing
`TACK/boltz_embeddings_s_mean.npz`, so a consumer can do
`np.load(path)[system_hash]` without unpacking everything. The **stacked**
layout is a ready-made design matrix: every pool and the `system_hash` label
array share one row order, so no Python-level loop is needed to build features,
and pools can be concatenated column-wise as they are.

The score metrics are `confidence_score`, `ptm`, `iptm`, `ligand_iptm`,
`protein_iptm`, `complex_plddt`, `complex_iplddt`, `complex_pde`,
`complex_ipde` and `n_tokens`. The per-system CSV carries each as a
`_mean`/`_std` pair over its seeds and joins to the manifest metadata (genes,
UniProt accessions, ligand SMILES, `AutoTPD_ID`, `n_dataset_rows`) — this is
the table to run statistics over, and the join key back to `TACK-Dataset.csv`.
The per-seed CSV carries the raw metrics for anyone who needs the individual
runs; the `_std` column is the cheapest signal that a system's three structures
disagree.

Note `n_tokens` exceeds `total_protein_length` by the ligand's heavy-atom
count (Boltz tokenises ligand atoms alongside residues).

### 3D structures

The per-task cleanup never touches the predicted coordinates — only
`processed/`, `msa/` and `lightning_logs/` are removed — so every successful
system keeps its best-ranked `<id>_model_0.cif` (plus the `pae`/`pde`/`plddt`
npz files) in the run tree.

`--structures` controls how the collector gathers them into one addressable
place, and the resolved path is written to each row's `structure_file` column
either way:

* `link` (default) — symlink into `structures/<system>/<hash>.cif`. Costs
  nothing, but the links break if the run tree is deleted.
* `copy` — independent copies (~2 GB for 4708 systems). Use this before
  cleaning up `boltz-runs/`.
* `none` — leave them in place; `structure_file` points into the run tree.

Re-running with `link` replaces existing links rather than failing, so a moved
run tree heals on the next collect.

## Monitoring

```bash
squeue -u $USER
sacct -j <array_job_id> --format=JobID,State,Elapsed,ExitCode
```

Per-task logs: `<out-dir>/<system>/logs/boltz-<system>-<class><NN>_<jobid>_<task>.out`.
