#!/usr/bin/env python3
"""
Precompute Boltz-2 MSAs once per unique protein pair, for reuse across systems.

Why precompute instead of ``--use_msa_server``
----------------------------------------------
Letting each GPU task fetch its own MSA is wasteful and antisocial here. The
8883 ternary systems contain only **401 unique (target, recruiter) sequence
pairs** -- a 22x reuse factor -- so the naive route issues ~8900 queries to the
public ColabFold server instead of 401, and leaves a GPU idle for minutes per
task during a CPU-only download (long enough to attract the cluster watchdog;
see the warning in ``boltz/README.md``).

Pairing is per-pair, not per-sequence
-------------------------------------
Boltz does not consume pre-paired MSAs. ``boltz.main.compute_msa`` runs mmseqs2
twice -- once with ``use_pairing=True`` over *both* chains, once unpaired -- and
writes one CSV per chain whose ``key`` column carries the pairing index (``-1``
for unpaired rows). Boltz then pairs rows by matching keys at featurisation
time. Because the paired half depends on *both* sequences, the unit of caching
is the protein **pair**, not the individual sequence. That inter-chain
co-evolutionary signal is exactly what protein-protein interface prediction
needs, which is the motivation for using MSAs at all.

Output
------
For each pair, two files in ``--msa-dir``, named by a 16-hex digest of the
ordered sequence pair:

    <pair_hash>_A.csv   target / first chain
    <pair_hash>_B.csv   recruiter / second chain

plus ``pair_index_<system>.csv`` mapping each pair hash to its sequence lengths
and the number of systems that will use it. ``generate_boltz_yamls.py
--msa-dir`` reads these back and writes ``msa: <path>`` into each chain.

Single-chain systems (``warhead_target``, ``e3_recruiter``) use the same
mechanism: ``compute_msa`` skips the pairing pass when given one sequence, so
the "pair" is a 1-tuple and only ``<hash>_A.csv`` is written. The cache is
shared across system sets, so a sequence that appears both alone and in a pair
is fetched twice -- deliberately, since the paired half of its MSA differs.

Must run with network access (the login node works; compute nodes may not) and
inside the Boltz container, which provides ``boltz`` itself:

    SIF=/proj/berzelius-2026-62/users/x_ribec/software/boltz/boltz.sif
    # NB: the container's default `python` is NOT the boltz environment --
    # it cannot import boltz. Use the conda env interpreter explicitly.
    apptainer exec --bind /proj:/proj "$SIF" \
        /opt/conda/envs/boltz/bin/python TACK/scripts/boltz/precompute_msas.py \
        --boltz-dir TACK/data/boltz --system ternary \
        --msa-dir TACK/data/boltz/msa_cache

Resumable: a pair whose two CSVs already exist is skipped, so the script can be
interrupted and restarted freely. A retry also clears cached downloads that are
not real archives, which is what makes a failed pair recoverable at all -- see
``clear_corrupt_downloads``.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Matches the `sequence: XXXX` lines of a generated Boltz YAML. Parsing with a
# regex rather than PyYAML keeps this runnable inside the Boltz container, whose
# environment is not guaranteed to carry pyyaml.
SEQUENCE_RE = re.compile(r"^\s+sequence:\s*(\S+)\s*$", re.MULTILINE)

CHAIN_SUFFIXES = ("A", "B", "C", "D", "E", "F", "G", "H")


def pair_hash(sequences: list[str]) -> str:
    """Return the 16-hex digest identifying an ordered tuple of sequences."""
    import hashlib

    joined = "\x1f".join(sequences).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=8).hexdigest()


def collect_pairs(boltz_dir: Path, system: str) -> dict[str, list[str]]:
    """Find every distinct ordered protein-sequence tuple in a system set.

    Args:
        boltz_dir: Directory holding ``<system>/`` and ``<system>_manifest.csv``.
        system: System set name, e.g. ``ternary``.

    Returns:
        Mapping from pair hash to its list of sequences, plus a parallel count
        of how many systems use it (attached as the ``_counts`` attribute of the
        returned dict is avoided; see ``collect_pairs_with_counts``).
    """
    pairs, _ = collect_pairs_with_counts(boltz_dir, system)
    return pairs


def collect_pairs_with_counts(
    boltz_dir: Path, system: str
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Find distinct protein-sequence tuples and how often each is used.

    Args:
        boltz_dir: Directory holding ``<system>/`` and ``<system>_manifest.csv``.
        system: System set name, e.g. ``ternary``.

    Returns:
        ``(pairs, counts)`` keyed by pair hash.
    """
    manifest = boltz_dir / f"{system}_manifest.csv"
    if not manifest.is_file():
        sys.exit(f"ERROR: manifest not found: {manifest}\n"
                 "       Run generate_boltz_yamls.py first.")

    yaml_dir = boltz_dir / system
    pairs: dict[str, list[str]] = {}
    counts: dict[str, int] = {}

    with open(manifest, newline="") as handle:
        for row in csv.DictReader(handle):
            path = yaml_dir / row["yaml_file"]
            sequences = SEQUENCE_RE.findall(path.read_text())
            if not sequences:
                sys.exit(f"ERROR: no protein sequence found in {path}")
            digest = pair_hash(sequences)
            pairs.setdefault(digest, sequences)
            counts[digest] = counts.get(digest, 0) + 1

    return pairs, counts


def expected_paths(msa_dir: Path, digest: str, n_chains: int) -> list[Path]:
    """Return the CSV paths a completed pair should have produced."""
    return [msa_dir / f"{digest}_{CHAIN_SUFFIXES[i]}.csv" for i in range(n_chains)]


GZIP_MAGIC = b"\x1f\x8b"


def clear_corrupt_downloads(msa_dir: Path, digest: str) -> list[str]:
    """Delete cached MSA downloads for ``digest`` that are not real archives.

    ColabFold's ``run_mmseqs2`` writes its download to ``<tmp>/out.tar.gz`` and
    **reuses that file if it already exists**. When the server answers with an
    error body instead of an archive -- a 404 JSON when a result has expired,
    for instance -- the bad payload is cached under that name and every later
    retry fails identically with ``ReadError``, so the failure looks permanent
    when it is not. Removing the non-archive makes a retry actually retry.

    Args:
        msa_dir: The MSA cache directory.
        digest: Pair hash whose temporary directories should be checked.

    Returns:
        Descriptions of the files removed, for logging.
    """
    removed: list[str] = []
    for path in msa_dir.glob(f"{digest}_*tmp*/out.tar.gz"):
        try:
            with path.open("rb") as handle:
                is_archive = handle.read(2) == GZIP_MAGIC
        except OSError:
            is_archive = False
        if not is_archive:
            size = path.stat().st_size if path.exists() else 0
            try:
                path.unlink()
            except OSError:
                continue
            removed.append(f"{path.parent.name}/out.tar.gz ({size} B)")
    return removed


def fetch_one(digest: str, sequences: list[str], msa_dir: Path,
              server_url: str, pairing_strategy: str) -> tuple[str, str]:
    """Fetch and write the MSAs for one protein pair.

    Args:
        digest: Pair hash, used for the output filenames.
        sequences: The pair's protein sequences, in chain order.
        msa_dir: Destination directory.
        server_url: ColabFold-compatible MSA server URL.
        pairing_strategy: ``greedy`` or ``complete``.

    Returns:
        ``(digest, status)`` where status is ``"done"``, ``"skipped"`` or an
        ``"error: ..."`` string. Errors are returned rather than raised so one
        bad pair cannot abort the whole sweep.
    """
    targets = expected_paths(msa_dir, digest, len(sequences))
    if all(p.is_file() and p.stat().st_size > 0 for p in targets):
        return digest, "skipped"

    try:
        from boltz.main import compute_msa
    except ImportError:
        return digest, ("error: cannot import boltz; run this inside the "
                        "Boltz container (apptainer exec <sif> python ...)")

    for stale in clear_corrupt_downloads(msa_dir, digest):
        print(f"  {digest}: discarded stale download {stale}", flush=True)

    data = {
        f"{digest}_{CHAIN_SUFFIXES[i]}": seq
        for i, seq in enumerate(sequences)
    }

    try:
        compute_msa(
            data=data,
            target_id=digest,
            msa_dir=msa_dir,
            msa_server_url=server_url,
            msa_pairing_strategy=pairing_strategy,
        )
    except Exception as exc:  # noqa: BLE001 - one pair must not kill the sweep
        return digest, f"error: {type(exc).__name__}: {exc}"

    missing = [p.name for p in targets if not p.is_file()]
    if missing:
        return digest, f"error: server returned no MSA for {missing}"

    return digest, "done"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute Boltz-2 MSAs once per unique protein pair.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--boltz-dir", type=Path, default=Path("TACK/data/boltz"))
    parser.add_argument("--system", default="ternary",
                        help="Which system set's protein pairs to cover.")
    parser.add_argument("--msa-dir", type=Path,
                        default=Path("TACK/data/boltz/msa_cache"),
                        help="Where to write the per-chain MSA CSVs.")
    parser.add_argument("--server-url", default="https://api.colabfold.com",
                        help="ColabFold-compatible MSA server.")
    parser.add_argument("--pairing-strategy", default="greedy",
                        choices=["greedy", "complete"])
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent MSA requests. Keep this low: the "
                             "public ColabFold server is a shared free "
                             "service and will throttle or block abuse.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process this many outstanding pairs. Use a "
                             "small value first to measure per-pair latency.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be fetched and exit.")
    args = parser.parse_args()

    pairs, counts = collect_pairs_with_counts(args.boltz_dir, args.system)
    args.msa_dir.mkdir(parents=True, exist_ok=True)

    done = [d for d, s in pairs.items()
            if all(p.is_file() and p.stat().st_size > 0
                   for p in expected_paths(args.msa_dir, d, len(s)))]
    todo = [d for d in pairs if d not in set(done)]

    total_systems = sum(counts.values())
    print(f"[{args.system}] {total_systems} systems -> {len(pairs)} unique "
          f"protein pairs ({total_systems / max(len(pairs), 1):.1f}x reuse)")
    print(f"  already cached : {len(done)}")
    print(f"  to fetch       : {len(todo)}")

    # Write the index up front so YAML generation can proceed against a
    # partially-filled cache if needed.
    # Per-system filename: the cache is shared by all three system sets, so a
    # single pair_index.csv would be overwritten by whichever set ran last.
    index_path = args.msa_dir / f"pair_index_{args.system}.csv"
    with open(index_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_hash", "n_chains", "chain_lengths", "n_systems"])
        for digest, sequences in sorted(pairs.items()):
            writer.writerow([digest, len(sequences),
                             ";".join(str(len(s)) for s in sequences),
                             counts[digest]])
    print(f"  index          -> {index_path}")

    if args.limit is not None:
        todo = todo[: args.limit]
        print(f"  limited to     : {len(todo)} this run")

    if args.dry_run or not todo:
        print("\nNothing fetched." if not todo else "\nDry run: nothing fetched.")
        return

    print(f"\nFetching with {args.workers} worker(s) against {args.server_url}")
    tally: dict[str, int] = {}
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_one, d, pairs[d], args.msa_dir,
                        args.server_url, args.pairing_strategy): d
            for d in todo
        }
        for n, future in enumerate(as_completed(futures), start=1):
            digest = futures[future]
            try:
                _, status = future.result()
            except Exception:  # noqa: BLE001
                status = "error: " + traceback.format_exc(limit=1).strip()
            kind = status.split(":")[0]
            tally[kind] = tally.get(kind, 0) + 1
            if kind == "error":
                failures.append((digest, status))
            print(f"  [{n}/{len(todo)}] {digest} {status}", flush=True)

    print("\nSummary")
    for kind, count in sorted(tally.items()):
        print(f"  {kind}: {count}")
    if failures:
        # Per-system, for the same reason as pair_index: the cache directory is
        # shared, and a shared filename loses the previous set's failures.
        fail_path = args.msa_dir / f"failures_{args.system}.csv"
        with open(fail_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["pair_hash", "status"])
            writer.writerows(failures)
        print(f"  failures listed -> {fail_path}")
        print("  Re-run to retry them; cached pairs are skipped.")


if __name__ == "__main__":
    main()
