#!/usr/bin/env python3
"""
Generate Boltz-2 input YAMLs from the TACK dataset CSV.

Builds up to three sets of systems, each in its own output subdirectory with a
sibling manifest CSV:

  <out-dir>/ternary/         + ternary_manifest.csv
  <out-dir>/warhead_target/  + warhead_target_manifest.csv
  <out-dir>/e3_recruiter/    + e3_recruiter_manifest.csv

Each system is deduplicated on, and named by, a 16-hex-char blake2b digest of
its raw identity fields (see ``boltz_common.SYSTEM_SPECS``), so re-running on an
updated CSV reproduces the same filenames for unchanged systems and only adds
files for new ones.

Example
-------
    PY=/proj/berzelius-2026-62/users/x_steri/TACKOS-top/TACKOS/.venv-hpc-gpu/bin/python
    $PY TACK/scripts/boltz/generate_boltz_yamls.py \
        --csv  TACK/data/TACK-Dataset.csv \
        --out-dir TACK/data/boltz

Requires RDKit (to cap linker attachment points on the warhead / E3-ligand
fragments) and pandas.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from precompute_msas import CHAIN_SUFFIXES, pair_hash  # noqa: E402
from boltz_common import (  # noqa: E402
    MANIFEST_METADATA_COLUMNS,
    SYSTEM_SPECS,
    BuiltSystem,
    SystemSpec,
    canonical_ligand_smiles,
    render_yaml,
    sequence_problem,
    system_hash,
    write_manifest,
)

DEFAULT_CSV = Path("TACK/data/TACK-Dataset.csv")
DEFAULT_OUT = Path("TACK/data/boltz")


def _text(row: dict[str, object], column: str) -> str:
    """Return ``row[column]`` as a stripped string, or ``""`` if absent/NaN.

    Several dataset columns are numeric, so pandas yields ``float('nan')``
    rather than ``None`` for their blanks; this normalises every field to text.
    """
    value = row.get(column)
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    return str(value).strip()


def build_systems(rows: list[dict[str, str]], spec: SystemSpec,
                  use_msa_server: bool, quiet: bool,
                  msa_dir: Path | None = None) -> tuple[list[BuiltSystem], Counter]:
    """Deduplicate ``rows`` into unique systems for ``spec``.

    Rows missing any identity field are skipped, as are rows whose protein
    sequence contains non-canonical residues or whose ligand SMILES RDKit
    cannot parse. Duplicate systems increment ``n_dataset_rows`` on the first
    occurrence rather than producing another YAML.

    Args:
        rows: Dataset records as dicts keyed by CSV column name.
        spec: The system type to build.
        use_msa_server: If False, write ``msa: empty`` for single-sequence mode.
        quiet: Suppress the per-row skip reasons.
        msa_dir: If given, point each protein chain at its precomputed MSA in
            this directory (see ``precompute_msas.py``). Systems whose MSAs are
            not yet cached are skipped, so the set stays internally consistent.

    Returns:
        A ``(systems, skip_counts)`` pair, where ``systems`` is in first-seen
        order and ``skip_counts`` tallies why rows were dropped.
    """
    by_hash: dict[str, BuiltSystem] = {}
    skipped: Counter = Counter()
    # Cache RDKit work: the same fragment recurs across hundreds of rows.
    smiles_cache: dict[str, str | None] = {}

    for row in rows:
        identity = [_text(row, col) for col in spec.hash_columns]
        if not all(identity):
            skipped["missing identity field"] += 1
            continue

        digest = system_hash(*identity)
        if digest in by_hash:
            by_hash[digest].n_rows += 1
            continue

        sequences = [_text(row, col) for col in spec.protein_columns]
        problem = next((p for s in sequences if (p := sequence_problem(s))), None)
        if problem:
            skipped[f"protein sequence {problem}"] += 1
            if not quiet:
                print(f"  skip {spec.name} {digest}: protein {problem}", file=sys.stderr)
            continue

        ligands: list[str] = []
        for col in spec.ligand_columns:
            # Capping is a no-op for whole molecules (a full PROTAC carries no
            # dummy atoms), so the same call handles fragments and whole
            # molecules alike.
            raw = _text(row, col)
            if raw not in smiles_cache:
                smiles_cache[raw] = canonical_ligand_smiles(raw)
            if smiles_cache[raw] is None:
                break
            ligands.append(smiles_cache[raw])

        if len(ligands) != len(spec.ligand_columns):
            skipped["unparseable SMILES"] += 1
            if not quiet:
                print(f"  skip {spec.name} {digest}: unparseable SMILES", file=sys.stderr)
            continue

        chain_ids = spec.chain_ids
        n_prot = len(sequences)

        msa_paths = None
        if msa_dir is not None:
            digest_pair = pair_hash(sequences)
            candidates = [
                msa_dir / f"{digest_pair}_{CHAIN_SUFFIXES[i]}.csv"
                for i in range(n_prot)
            ]
            if not all(c.is_file() and c.stat().st_size > 0 for c in candidates):
                skipped["MSA not cached"] += 1
                if not quiet:
                    print(f"  skip {spec.name} {digest}: MSA missing for pair "
                          f"{digest_pair}", file=sys.stderr)
                continue
            msa_paths = [str(c.resolve()) for c in candidates]

        yaml_text = render_yaml(
            proteins=list(zip(chain_ids[:n_prot], sequences)),
            ligands=list(zip(chain_ids[n_prot:], ligands)),
            use_msa_server=use_msa_server,
            msa_paths=msa_paths,
        )

        built = BuiltSystem(
            system=spec.name,
            system_hash=digest,
            filename="",  # set below, needs the row for its label prefix
            yaml_text=yaml_text,
            protein_lengths=[len(s) for s in sequences],
            ligand_smiles=ligands,
            metadata={c: _text(row, c) for c in MANIFEST_METADATA_COLUMNS},
        )
        built.filename = spec.filename(row, digest)
        by_hash[digest] = built

    return list(by_hash.values()), skipped


def write_set(out_dir: Path, spec: SystemSpec, systems: list[BuiltSystem]) -> int:
    """Write each system's YAML plus the set manifest.

    Returns:
        The number of YAML files newly written (unchanged files are rewritten
        only if their content differs, keeping mtimes stable for re-runs).
    """
    set_dir = out_dir / spec.name
    set_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for built in systems:
        path = set_dir / built.filename
        if path.exists() and path.read_text() == built.yaml_text:
            continue
        path.write_text(built.yaml_text)
        written += 1

    write_manifest(out_dir / f"{spec.name}_manifest.csv", systems)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Boltz-2 input YAMLs from the TACK dataset CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="Path to TACK-Dataset.csv.")
    parser.add_argument("-o", "--out-dir", type=Path, default=DEFAULT_OUT,
                        help="Root directory for the generated YAML sets.")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEM_SPECS),
                        choices=list(SYSTEM_SPECS),
                        help="Which system sets to generate.")
    parser.add_argument("--use-msa-server", action="store_true",
                        help="Omit 'msa: empty' so Boltz queries the ColabFold "
                             "MSA server. Off by default (single-sequence mode).")
    parser.add_argument("--msa-dir", type=Path, default=None,
                        help="Directory of precomputed MSAs from "
                             "precompute_msas.py. When given, each protein "
                             "chain points at its cached MSA instead of "
                             "running in single-sequence mode. Systems whose "
                             "MSAs are not cached yet are skipped.")
    parser.add_argument("--quiet", action="store_true",
                        help="Do not print a line per skipped row.")
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        sys.exit("ERROR: pandas is required. Use the project environment's python.")

    if not args.csv.is_file():
        sys.exit(f"ERROR: dataset CSV not found: {args.csv}")

    needed = sorted({
        col
        for spec in SYSTEM_SPECS.values()
        for col in (*spec.hash_columns, *spec.protein_columns,
                    *spec.ligand_columns, *spec.label_columns)
    } | set(MANIFEST_METADATA_COLUMNS))

    print(f"Reading {args.csv} ...")
    frame = pd.read_csv(args.csv, usecols=needed, low_memory=False)
    rows = frame.to_dict("records")
    print(f"  {len(rows)} dataset rows\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in args.systems:
        spec = SYSTEM_SPECS[name]
        print(f"[{name}] {spec.description}")
        systems, skipped = build_systems(rows, spec, args.use_msa_server,
                                         args.quiet, args.msa_dir)
        written = write_set(args.out_dir, spec, systems)

        lengths = [s.total_protein_length for s in systems]
        print(f"  unique systems : {len(systems)}")
        print(f"  YAMLs written  : {written} (unchanged: {len(systems) - written})")
        if lengths:
            lengths_sorted = sorted(lengths)
            median = lengths_sorted[len(lengths_sorted) // 2]
            print(f"  protein tokens : min={min(lengths)} median={median} "
                  f"max={max(lengths)}")
        for reason, count in skipped.most_common():
            print(f"  skipped ({reason}): {count} rows")
        print(f"  -> {args.out_dir / name}/")
        print(f"  -> {args.out_dir / f'{name}_manifest.csv'}\n")
        summary.append((name, len(systems)))

    print("Summary")
    for name, count in summary:
        print(f"  {name:16s} {count:6d} unique systems")


if __name__ == "__main__":
    main()
