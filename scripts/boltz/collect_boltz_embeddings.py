#!/usr/bin/env python3
"""
Aggregate pooled Boltz-2 embeddings and confidence scores across a run.

Walks the per-system output tree produced by ``submit_boltz_embeddings.py``,
reads each ``pooled_<id>.npz`` written by ``pool_boltz_embeddings.py``, and
writes, per system set:

  <system>_s_mean.npz           s_mean [384] per system hash, averaged
                                over seeds
  <system>_z_mean.npz           z_mean [128] per system hash, averaged
                                over seeds
  <system>_scores.csv           one row per system: <metric>_mean /
                                <metric>_std over its seeds + manifest
                                metadata (genes, UniProt ids, SMILES, ...)
  <system>_per_seed_scores.csv  one row per system *and seed*: that seed's
                                own scores and structure path

Each system is predicted once per seed (``submit_boltz_embeddings.py --seeds``).
Seeds differ in both the MSA subsample the trunk sees and the diffusion
sampling, so they are three samples of one system: the **embeddings are
averaged** across them (an MSA-subsample ensemble), while the **confidence
scores are kept per seed**, since each describes a different predicted
structure. Every seed's structure is kept.

The ``.npz`` layout matches this project's existing embedding caches
(``TACK/boltz_embeddings_s_mean.npz``): one array per key, so a consumer can
``np.load(...)[system_hash]`` without unpacking everything. The scores CSV is
the join key back to ``TACK-Dataset.csv`` and is what downstream statistics
read.

Systems that never produced a pooled file are listed in
``<system>_missing.csv`` with the reason, so a resubmission can target them.

Example
-------
    PY=.../TACKOS/.venv-hpc-gpu/bin/python
    $PY TACK/scripts/boltz/collect_boltz_embeddings.py \
        --run-dir /proj/berzelius-2026-62/users/x_steri/boltz-runs \
        --boltz-dir TACK/data/boltz \
        --system warhead_target e3_recruiter \
        --out-dir TACK/data/boltz/embeddings
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from boltz_common import MANIFEST_METADATA_COLUMNS, read_manifest  # noqa: E402
from pool_boltz_embeddings import CONFIDENCE_KEYS  # noqa: E402

# Written by the task script (and by archive_structures.sh for runs that
# predate it): one zip of .cif per system, relative to the system directory.
ARCHIVE_NAME = "structures.zip"

SCORE_COLUMNS = ("n_tokens", "n_protein_tokens", "n_ligand_tokens",
                 "n_pocket_tokens", "n_confidence_models", *CONFIDENCE_KEYS)

# Pooled vectors written by pool_boltz_embeddings.py, in reporting order.
# s_* are [384], z_* are [128]. Only s_mean and z_mean are guaranteed: the rest
# need the token layout, and s_pocket5 additionally needs the structure.
POOL_KEYS = ("s_mean", "s_protein", "s_ligand", "s_pocket5",
             "z_mean", "z_interface", "z_protein_protein")


def find_seed_runs(system_out: Path, stem: str) -> list[tuple[str, Path | None,
                                                              Path | None]]:
    """Locate every seed's pooled npz and structure for one system.

    Handles both layouts: the current one, where each seed writes to a
    ``seed<N>/`` subdirectory, and the single-run layout of earlier runs, where
    ``boltz_results_*`` sits directly under the system directory.

    Args:
        system_out: The ``<run-dir>/<system>/`` directory.
        stem: The YAML stem, which is also the task's output subdirectory name.

    Returns:
        One ``(seed, pooled, structure)`` triple per run directory found,
        ordered by seed. ``seed`` is the numeric label, or ``""`` for the
        legacy single-run layout. Either path may be ``None``.
    """
    task_dir = system_out / stem

    def one(run_dir: Path) -> tuple[Path | None, StructureRef | None]:
        pooled = sorted(run_dir.glob(
            "boltz_results_*/predictions/*/pooled_*.npz"))
        # Boltz writes <id>_model_<k>.cif ranked best-first, so model 0 is the
        # one to keep.
        structure = sorted(run_dir.glob(
            "boltz_results_*/predictions/*/*_model_0.cif"))
        if structure:
            return (pooled[0] if pooled else None, StructureRef(path=structure[0]))
        # No loose .cif: the run tree packs each system's structures into one
        # <task>/structures.zip to stay under the filesystem's inode ceiling.
        return (pooled[0] if pooled else None, find_in_archive(run_dir))

    seed_dirs = sorted(d for d in task_dir.glob("seed*") if d.is_dir())
    if seed_dirs:
        runs = [(d.name.removeprefix("seed"), *one(d)) for d in seed_dirs]
        return sorted(runs, key=lambda r: _seed_sort_key(r[0]))

    pooled, structure = one(task_dir)
    return [("", pooled, structure)] if (pooled or structure) else []


def _seed_sort_key(seed: str) -> tuple[int, object]:
    """Sort numeric seeds numerically, anything else lexically after them."""
    return (0, int(seed)) if seed.isdigit() else (1, seed)


@dataclass
class StructureRef:
    """One predicted structure, either loose on disk or inside a zip.

    Boltz writes 25 ``.cif`` per seed, so the run tree packs each system's
    structures into a single ``<task>/structures.zip`` -- the filesystem has a
    hard inode ceiling that a full run would otherwise exhaust. The collector
    therefore has to read both layouts.

    Attributes:
        path: The file, when it is loose on disk.
        archive: The zip holding it, when it is packed.
        member: Its name inside ``archive``.
    """

    path: Path | None = None
    archive: Path | None = None
    member: str | None = None

    @property
    def zipped(self) -> bool:
        """Whether this structure has to be extracted to be read."""
        return self.archive is not None


def find_in_archive(run_dir: Path) -> StructureRef | None:
    """Locate a seed's best-ranked structure inside the system's zip.

    The archive sits one level above a ``seed<N>/`` directory and stores paths
    relative to the system directory, so a seed's members are prefixed with
    that seed's name.

    Args:
        run_dir: A ``seed<N>/`` directory, or the system directory itself in
            the legacy single-run layout.

    Returns:
        A reference to the ``model_0`` structure, or ``None`` if there is no
        archive or it holds nothing for this seed.
    """
    for archive, prefix in ((run_dir / ARCHIVE_NAME, ""),
                            (run_dir.parent / ARCHIVE_NAME, f"{run_dir.name}/")):
        if not archive.is_file():
            continue
        try:
            with zipfile.ZipFile(archive) as handle:
                members = sorted(
                    name for name in handle.namelist()
                    if name.startswith(prefix) and name.endswith("_model_0.cif"))
        except (OSError, zipfile.BadZipFile) as exc:
            print(f"    WARNING: unreadable archive {archive}: {exc}",
                  file=sys.stderr)
            continue
        if members:
            return StructureRef(archive=archive, member=members[0])
    return None


def gather_structure(src: StructureRef, dest_dir: Path, digest: str, mode: str,
                     seed: str = "") -> Path:
    """Place one structure under ``dest_dir`` named by its system digest.

    Args:
        src: The structure in the run tree, loose or inside a zip.
        dest_dir: Directory to gather into.
        digest: System hash, used as the filename.
        mode: ``"link"`` for a symlink (cheap, but breaks if the run tree is
            deleted) or ``"copy"`` for an independent copy. A packed structure
            is always extracted, since there is nothing to symlink to.
        seed: Seed label, appended to the filename so every seed's structure is
            kept side by side.

    Returns:
        The gathered path.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{seed}" if seed else ""
    dest = dest_dir / f"{digest}{suffix}.cif"

    if src.zipped:
        with zipfile.ZipFile(src.archive) as handle:
            info = handle.getinfo(src.member)
            if not dest.exists() or dest.stat().st_size != info.file_size:
                with handle.open(src.member) as member, dest.open("wb") as out:
                    shutil.copyfileobj(member, out)
        return dest

    src_path = src.path
    assert src_path is not None  # not zipped, so a path is present

    if mode == "copy":
        if not dest.exists() or dest.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dest)
    else:
        # Replace rather than fail, so re-running after a moved run tree heals
        # stale links instead of leaving them dangling.
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.symlink_to(src_path)

    return dest


def load_pooled(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Read one pooled npz into its pooled vectors plus scalar scores.

    Returns:
        ``(pools, scores)``, where ``pools`` holds whichever of ``POOL_KEYS``
        the file carries -- a system whose structure was unavailable has no
        ``s_pocket5``, for instance.

    Raises:
        KeyError: If ``s_mean`` or ``z_mean`` is absent, which means the file
            is not a pooled embedding at all.
    """
    with np.load(path) as handle:
        keys = set(handle.files)
        pools = {key: np.asarray(handle[key], dtype=np.float32)
                 for key in POOL_KEYS if key in keys}
        for required in ("s_mean", "z_mean"):
            if required not in pools:
                raise KeyError(required)
        scores = {
            key: float(np.asarray(handle[key]).reshape(-1)[0])
            for key in SCORE_COLUMNS
            if key in keys
        }
    return pools, scores


def write_keyed_and_stacked(out_dir: Path, prefix: str,
                            pools: dict[str, dict[str, np.ndarray]]) -> list[str]:
    """Write both npz layouts for one group of systems.

    Two layouts are written because they serve different consumers:

    * **keyed** (``<prefix>_<pool>.npz``) -- one array per system hash, matching
      this project's existing ``TACK/boltz_embeddings_s_mean.npz`` caches, so a
      consumer can ``np.load(path)[system_hash]`` without unpacking everything.
      One file per pool, each holding whichever systems have that pool.
    * **stacked** (``<prefix>_stacked.npz``) -- every pool as an [n, dim] matrix
      plus a parallel ``system_hash`` [n] array of row labels, ready to use as a
      design matrix without a Python-level loop.

    A pool missing for even one system is left out of the *stacked* file rather
    than padded, so its rows always align with ``system_hash``; the keyed file
    still carries it for the systems that have it.

    Args:
        out_dir: Destination directory.
        prefix: Filename prefix, e.g. ``warhead_target`` or ``all_systems``.
        pools: ``{pool_name: {system_hash: vector}}``.

    Returns:
        The pool names included in the stacked file.
    """
    if not pools.get("s_mean"):
        return []

    for pool, by_hash in pools.items():
        if by_hash:
            np.savez_compressed(out_dir / f"{prefix}_{pool}.npz", **by_hash)

    # Fix a single row order shared by every matrix and the label array.
    order = sorted(pools["s_mean"])
    stacked = {pool: np.stack([by_hash[h] for h in order])
               for pool, by_hash in pools.items()
               if by_hash and all(h in by_hash for h in order)}
    np.savez_compressed(
        out_dir / f"{prefix}_stacked.npz",
        system_hash=np.asarray(order, dtype="U16"),
        **stacked,
    )
    return [p for p in POOL_KEYS if p in stacked]


def write_scores(out_dir: Path, prefix: str, rows: list[dict[str, object]]) -> None:
    """Write one aggregated scores CSV, or nothing if there are no rows."""
    if not rows:
        return
    # Union of keys in first-seen order: a seed whose prediction failed carries
    # no score columns, so the first row is not necessarily the widest.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(out_dir / f"{prefix}_scores.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def summarise_scores(per_seed: list[dict[str, float]]) -> dict[str, object]:
    """Reduce several seeds' confidence scores to mean/std per metric.

    Args:
        per_seed: One score dict per seed, as returned by ``load_pooled``.

    Returns:
        ``<metric>_mean`` and ``<metric>_std`` for every metric present, plus
        ``n_seeds``. ``std`` is the population standard deviation over the
        seeds actually available, and is 0.0 for a single seed.
    """
    summary: dict[str, object] = {"n_seeds": len(per_seed)}
    for key in SCORE_COLUMNS:
        values = [s[key] for s in per_seed if key in s]
        if not values:
            summary[f"{key}_mean"] = ""
            summary[f"{key}_std"] = ""
            continue
        array = np.asarray(values, dtype=np.float64)
        summary[f"{key}_mean"] = float(array.mean())
        summary[f"{key}_std"] = float(array.std())
    return summary


def collect_system(system: str, run_dir: Path, boltz_dir: Path,
                   out_dir: Path, structures: str) -> tuple[dict[str, np.ndarray],
                                           dict[str, np.ndarray],
                                           list[dict[str, object]],
                                           list[dict[str, object]], int]:
    """Aggregate one system set across every seed.

    Embeddings are averaged over the seeds that produced output; confidence
    scores are kept per seed as well as summarised, since they describe
    different predicted structures rather than noisy copies of one.

    Args:
        system: Set name, e.g. ``warhead_target``.
        run_dir: Root passed as ``--out-dir`` to the submitter.
        boltz_dir: Directory holding ``<system>_manifest.csv``.
        out_dir: Where to write the aggregated outputs.
        structures: ``"none"``, ``"link"`` or ``"copy"`` -- how to gather the
            predicted ``.cif`` files alongside the embeddings.

    Returns:
        ``(pools, score_rows, per_seed_rows, n_missing)`` so the caller can
        combine sets without re-reading what was just written, where ``pools``
        is ``{pool_name: {system_hash: seed-averaged vector}}``.
    """
    manifest_path = boltz_dir / f"{system}_manifest.csv"
    if not manifest_path.is_file():
        sys.exit(f"ERROR: manifest not found: {manifest_path}")

    rows = read_manifest(manifest_path)
    system_out = run_dir / system
    if not system_out.is_dir():
        sys.exit(f"ERROR: no run output for '{system}' at {system_out}")

    pools: dict[str, dict[str, np.ndarray]] = {key: {} for key in POOL_KEYS}
    score_rows: list[dict[str, object]] = []
    per_seed_rows: list[dict[str, object]] = []
    missing: list[dict[str, str]] = []
    partial: list[dict[str, str]] = []
    n_structures = 0

    for row in rows:
        digest = row["system_hash"]
        stem = Path(row["yaml_file"]).stem
        runs = find_seed_runs(system_out, stem)

        identity = {"system_hash": digest, "yaml_file": row["yaml_file"],
                    "total_protein_length": row["total_protein_length"]}

        if not runs:
            reason = ("no output directory" if not (system_out / stem).is_dir()
                      else "prediction incomplete")
            missing.append({**identity, "reason": reason})
            continue

        by_pool: dict[str, list[np.ndarray]] = {key: [] for key in POOL_KEYS}
        seed_scores: list[dict[str, float]] = []
        failures: list[str] = []

        for seed, pooled, structure in runs:
            seed_record: dict[str, object] = {
                "system": system, "system_hash": digest, "seed": seed,
            }

            if pooled is None:
                failures.append(f"seed {seed or '-'}: not pooled")
            else:
                try:
                    seed_pools, scores = load_pooled(pooled)
                except (OSError, ValueError, KeyError) as exc:
                    failures.append(f"seed {seed or '-'}: unreadable npz: {exc}")
                else:
                    for key, vector in seed_pools.items():
                        by_pool[key].append(vector)
                    seed_scores.append(scores)
                    seed_record.update({c: scores.get(c, "")
                                        for c in SCORE_COLUMNS})

            if structure is None:
                seed_record["structure_file"] = ""
            elif structures == "none":
                seed_record["structure_file"] = str(structure)
            else:
                seed_record["structure_file"] = str(
                    gather_structure(structure, out_dir / "structures" / system,
                                     digest, structures, seed)
                )
            n_structures += structure is not None
            per_seed_rows.append(seed_record)

        if not by_pool["s_mean"]:
            missing.append({**identity,
                            "reason": "; ".join(failures) or "no pooled output"})
            continue

        # Average each pool across seeds in float64: each seed saw a different
        # MSA subsample, so the mean is an ensemble over subsamples (README).
        for key, vectors in by_pool.items():
            if vectors:
                pools[key][digest] = np.stack(vectors).mean(
                    axis=0, dtype=np.float64).astype(np.float32)

        record: dict[str, object] = {
            "system": system,
            "system_hash": digest,
            "yaml_file": row["yaml_file"],
            "n_dataset_rows": row["n_dataset_rows"],
            "total_protein_length": row["total_protein_length"],
            "max_protein_length": row["max_protein_length"],
            "ligand_smiles": row["ligand_smiles"],
            "seeds": ";".join(seed for seed, _, _ in runs if seed),
            "pools": ";".join(k for k in POOL_KEYS if by_pool[k]),
        }
        record.update({c: row.get(c, "") for c in MANIFEST_METADATA_COLUMNS})
        record.update(summarise_scores(seed_scores))
        score_rows.append(record)

        if failures:
            # Partial: the embedding is usable, but record which seeds are
            # behind it so a resubmission can fill them in. Counted apart from
            # the systems that produced nothing at all.
            partial.append({**identity,
                            "reason": "partial -- " + "; ".join(failures)})

    out_dir.mkdir(parents=True, exist_ok=True)
    stacked_pools = write_keyed_and_stacked(out_dir, system, pools)
    write_scores(out_dir, system, score_rows)
    write_scores(out_dir, f"{system}_per_seed", per_seed_rows)

    if missing or partial:
        with open(out_dir / f"{system}_missing.csv", "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["system_hash", "yaml_file", "total_protein_length", "reason"],
            )
            writer.writeheader()
            writer.writerows(missing + partial)

    n = len(pools["s_mean"])
    print(f"[{system}] {n}/{len(rows)} systems collected "
          f"from {len(per_seed_rows)} seed runs")
    if n:
        for pool in POOL_KEYS:
            have = len(pools[pool])
            if not have:
                print(f"  {pool:17s} absent")
                continue
            dim = next(iter(pools[pool].values())).shape[0]
            flag = "" if pool in stacked_pools else "  (keyed only: incomplete)"
            print(f"  {pool:17s} [{have}, {dim}]{flag}")
        print(f"  keyed    -> {system}_<pool>.npz (averaged across seeds)")
        print(f"  stacked  -> {system}_stacked.npz "
              f"({len(stacked_pools)} pools + system_hash [{n}])")
        print(f"  scores   -> {system}_scores.csv (per system, mean/std over seeds)")
        print(f"  per seed -> {system}_per_seed_scores.csv")
        if structures == "none":
            print(f"  structures: {n_structures} .cif left in place, "
                  "paths in the per-seed CSV")
        else:
            print(f"  structures: {n_structures} .cif {structures}ed -> "
                  f"structures/{system}/<hash>_seed<N>.cif")
    if partial:
        print(f"  partial (some seeds absent): {len(partial)}")
    if missing:
        from collections import Counter
        for reason, count in Counter(m["reason"] for m in missing).most_common():
            print(f"  missing ({reason}): {count}")
    if missing or partial:
        print(f"  gaps    -> {system}_missing.csv")

    return pools, score_rows, per_seed_rows, len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate pooled Boltz-2 embeddings and scores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Root used as --out-dir when submitting.")
    parser.add_argument("--boltz-dir", type=Path, default=Path("TACK/data/boltz"),
                        help="Directory holding the manifests.")
    parser.add_argument("--system", nargs="+",
                        default=["warhead_target", "e3_recruiter"],
                        choices=["warhead_target", "e3_recruiter", "ternary"])
    parser.add_argument("--structures", choices=["link", "copy", "none"],
                        default="link",
                        help="Gather predicted .cif files into "
                             "<out-dir>/structures/<system>/<hash>.cif. "
                             "'link' symlinks them (cheap; breaks if the run "
                             "tree is deleted), 'copy' makes them independent "
                             "(~2 GB), 'none' leaves them in place and only "
                             "records their paths in the scores CSV.")
    parser.add_argument("-o", "--out-dir", type=Path,
                        default=Path("TACK/data/boltz/embeddings"),
                        help="Where to write aggregated npz/CSV files.")
    args = parser.parse_args()

    all_pools: dict[str, dict[str, np.ndarray]] = {key: {} for key in POOL_KEYS}
    all_scores: list[dict[str, object]] = []
    all_per_seed: list[dict[str, object]] = []
    total_missing = 0

    for system in args.system:
        pools, score_rows, per_seed_rows, n_missing = collect_system(
            system, args.run_dir.resolve(), args.boltz_dir, args.out_dir,
            args.structures,
        )
        # Digests of different system types hash different field tuples, so
        # they share a namespace without colliding; assert rather than assume.
        overlap = all_pools["s_mean"].keys() & pools["s_mean"].keys()
        if overlap:
            sys.exit(f"ERROR: digest collision across system sets: {sorted(overlap)[:3]}")
        for key, by_hash in pools.items():
            all_pools[key].update(by_hash)
        all_scores.extend(score_rows)
        all_per_seed.extend(per_seed_rows)
        total_missing += n_missing
        print()

    if len(args.system) > 1 and all_pools["s_mean"]:
        stacked_pools = write_keyed_and_stacked(args.out_dir, "all_systems",
                                                all_pools)
        write_scores(args.out_dir, "all_systems", all_scores)
        write_scores(args.out_dir, "all_systems_per_seed", all_per_seed)
        n = len(all_pools["s_mean"])
        print(f"[all_systems] {n} systems across {len(args.system)} sets")
        print(f"  keyed   -> all_systems_<pool>.npz")
        print(f"  stacked -> all_systems_stacked.npz "
              f"({len(stacked_pools)} pools: {', '.join(stacked_pools)})")
        print(f"  scores  -> all_systems_scores.csv")
        # z_protein_protein exists only for two-protein systems, so a mixed
        # collection drops it from the stacked file by design.
        incomplete = [p for p in POOL_KEYS
                      if all_pools[p] and p not in stacked_pools]
        if incomplete:
            print(f"  keyed only (not in every system): {', '.join(incomplete)}")
        print()

    print(f"Total: {len(all_pools['s_mean'])} collected, {total_missing} missing")
    print(f"Output: {args.out_dir}")
    if total_missing:
        print("Resubmit the same shard scripts to fill gaps: finished systems "
              "are skipped automatically.")


if __name__ == "__main__":
    main()
