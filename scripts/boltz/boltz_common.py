#!/usr/bin/env python3
"""
Shared helpers for building Boltz-2 input YAMLs from the TACK dataset.

Three system types are derived from one row of ``TACK-Dataset.csv``:

==================  ==========================================================
``ternary``         PROTAC + Degradation Target + Recruiter (E3) -- 3 chains
``warhead_target``  capped warhead fragment + Degradation Target -- 2 chains
``e3_recruiter``    capped E3-ligand fragment + Recruiter       -- 2 chains
==================  ==========================================================

Identity and hashing
--------------------
Every system is identified by a 16-hex-character ``blake2b`` digest of its
*raw* identity fields, exactly as they appear in the CSV (see ``SYSTEM_SPECS``).
Hashing the raw fields -- rather than the RDKit-canonicalised SMILES that get
written into the YAML -- keeps the identifier reproducible for anyone with only
the CSV and the Python standard library, independent of the installed RDKit
version. The digest is stable across runs and machines.

Filenames follow the convention already used by this project's earlier Boltz
runs (``TACK/backups/boltz.zip``): a human-readable gene prefix followed by the
digest, e.g. ``RIPK2__BIRC2__3f1a9c0e7b2d4a68.yaml``.
"""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Boltz-2 only accepts the 20 canonical one-letter amino-acid codes in a
# `protein.sequence` field; anything else (X, U, B, Z, lowercase, whitespace)
# makes the tokeniser fail at preprocessing time rather than at submission.
CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")

# PROTAC-Splitter marks the bond that joined a fragment to the linker with a
# dummy atom, written either `[*:1]`/`[*:2]` (mapped) or `[*]` (unmapped).
ATTACHMENT_POINT = re.compile(r"\[\*(?::\d+)?\]")

HASH_FIELD_SEP = "\x1f"  # ASCII unit separator: cannot occur in a CSV cell
HASH_HEX_LEN = 16

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


# --------------------------------------------------------------------------- #
# hashing and naming
# --------------------------------------------------------------------------- #
def system_hash(*fields: str) -> str:
    """Return a stable 16-hex-char digest of ``fields``.

    Uses ``blake2b`` with an 8-byte digest, so no truncation of a longer hash is
    involved. Fields are joined with an ASCII unit separator that cannot appear
    in a CSV cell, so ``("AB", "C")`` and ``("A", "BC")`` never collide.
    """
    joined = HASH_FIELD_SEP.join(fields).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=HASH_HEX_LEN // 2).hexdigest()


def safe_name(value: object, fallback: str = "NA") -> str:
    """Collapse ``value`` into something usable inside a filename.

    Accepts any object (pandas hands back ``float('nan')`` for blank cells in
    numeric columns) and falls back to ``fallback`` when nothing usable is left.
    """
    if value is None or (isinstance(value, float) and value != value):  # NaN
        return fallback
    cleaned = _UNSAFE_FILENAME_CHARS.sub("-", str(value).strip()).strip("-._")
    return cleaned or fallback


# --------------------------------------------------------------------------- #
# chemistry
# --------------------------------------------------------------------------- #
def cap_attachment_points(smiles: str) -> str:
    """Replace linker attachment dummy atoms with explicit hydrogens.

    A warhead or E3-ligand fragment as stored in the dataset carries a dummy
    atom where the linker used to be, e.g. ``...cc(O[*:1])c...``. Boltz-2 needs
    a chemically complete ligand, so the dummy is replaced by ``[H]``, which
    RDKit then folds into the implicit hydrogen count.
    """
    return ATTACHMENT_POINT.sub("[H]", smiles)


def canonical_ligand_smiles(smiles: str) -> str | None:
    """Cap attachment points and canonicalise, or return ``None`` if invalid.

    RDKit is imported lazily so that the pure-stdlib parts of this module (and
    the in-job pooling script) stay usable in environments without it.
    """
    try:
        from rdkit import Chem, RDLogger
    except ImportError:  # pragma: no cover - depends on environment
        sys.exit(
            "ERROR: RDKit is required to build ligand SMILES.\n"
            "       On Berzelius use the project environment, e.g.\n"
            "       /proj/berzelius-2026-62/users/x_steri/TACKOS-top/"
            "TACKOS/.venv-hpc-gpu/bin/python"
        )
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(cap_attachment_points(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def sequence_problem(sequence: str) -> str | None:
    """Return a reason string if ``sequence`` is unusable, else ``None``."""
    if not sequence:
        return "empty"
    bad = sorted(set(sequence) - CANONICAL_AA)
    if bad:
        return "non-canonical residues: " + ",".join(bad)
    return None


# --------------------------------------------------------------------------- #
# YAML emission
# --------------------------------------------------------------------------- #
def _squote(value: str) -> str:
    """Render ``value`` as a YAML single-quoted scalar.

    SMILES routinely contain ``\\`` and ``/`` stereo bonds and ``#`` triple
    bonds. Inside a YAML *double*-quoted scalar ``\\`` is an escape character,
    which would silently corrupt ``C/C=C\\C``; inside a single-quoted scalar the
    only special character is ``'`` itself, escaped by doubling.
    """
    return "'" + value.replace("'", "''") + "'"


def render_yaml(proteins: list[tuple[str, str]], ligands: list[tuple[str, str]],
                use_msa_server: bool = False,
                msa_paths: list[str] | None = None) -> str:
    """Build a Boltz-2 input YAML from ``(chain_id, sequence/smiles)`` pairs.

    The ``msa`` key on each protein chain selects one of three modes:

    * ``msa_paths`` given -- each chain points at a precomputed MSA file
      (``.csv`` or ``.a3m``). Boltz reads the pairing index from the CSV's
      ``key`` column, so inter-chain co-evolutionary signal is preserved.
    * ``use_msa_server`` -- the key is omitted, so Boltz queries the ColabFold
      server itself at prediction time.
    * neither -- ``msa: empty``, i.e. single-sequence mode.

    Boltz rejects an input that mixes custom and auto-generated MSAs, so
    ``msa_paths`` must cover every protein chain or none.

    Args:
        proteins: ``(chain_id, sequence)`` per protein chain, in order.
        ligands: ``(chain_id, smiles)`` per ligand chain, in order.
        use_msa_server: Leave MSA retrieval to Boltz at prediction time.
        msa_paths: One MSA file path per protein chain, same order as
            ``proteins``.

    Returns:
        The YAML document text.

    Raises:
        ValueError: If ``msa_paths`` is given but does not match the number of
            protein chains, or is combined with ``use_msa_server``.
    """
    if msa_paths is not None:
        if use_msa_server:
            raise ValueError("msa_paths and use_msa_server are mutually exclusive")
        if len(msa_paths) != len(proteins):
            raise ValueError(
                f"msa_paths has {len(msa_paths)} entries for "
                f"{len(proteins)} protein chains; Boltz requires every chain "
                "to use a custom MSA or none of them"
            )

    lines = ["version: 1", "sequences:"]
    for index, (chain_id, sequence) in enumerate(proteins):
        lines += [f"  - protein:", f"      id: {chain_id}", f"      sequence: {sequence}"]
        if msa_paths is not None:
            lines.append(f"      msa: {msa_paths[index]}")
        elif not use_msa_server:
            lines.append("      msa: empty")
    for chain_id, smiles in ligands:
        lines += [f"  - ligand:", f"      id: {chain_id}", f"      smiles: {_squote(smiles)}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# system specifications
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SystemSpec:
    """Declarative description of one of the three system types."""

    name: str
    # CSV columns that must be non-empty, and that together define identity.
    hash_columns: tuple[str, ...]
    # CSV columns holding protein sequences, in chain order.
    protein_columns: tuple[str, ...]
    # CSV columns holding ligand SMILES; these are fragment-capped unless the
    # column is listed in `whole_molecule_columns`.
    ligand_columns: tuple[str, ...]
    # Ligand columns that are already complete molecules (no dummy atoms).
    whole_molecule_columns: tuple[str, ...] = ()
    # CSV columns used to build the human-readable filename prefix.
    label_columns: tuple[str, ...] = ()
    description: str = ""

    @property
    def chain_ids(self) -> list[str]:
        n = len(self.protein_columns) + len(self.ligand_columns)
        return [chr(ord("A") + i) for i in range(n)]

    def filename(self, row: dict[str, str], digest: str) -> str:
        prefix = "__".join(safe_name(row.get(c, "")) for c in self.label_columns)
        return f"{prefix}__{digest}.yaml" if prefix else f"{digest}.yaml"


SYSTEM_SPECS: dict[str, SystemSpec] = {
    "ternary": SystemSpec(
        name="ternary",
        hash_columns=("SMILES", "Degradation_Target_Sequence", "Recruiter_Sequence"),
        protein_columns=("Degradation_Target_Sequence", "Recruiter_Sequence"),
        ligand_columns=("SMILES",),
        whole_molecule_columns=("SMILES",),
        label_columns=("Degradation_Target_Gene", "Recruiter_Gene"),
        description="PROTAC ternary complex: target (A) + recruiter/E3 (B) + PROTAC (C)",
    ),
    "warhead_target": SystemSpec(
        name="warhead_target",
        hash_columns=("SMILES_Warhead", "Degradation_Target_Sequence"),
        protein_columns=("Degradation_Target_Sequence",),
        ligand_columns=("SMILES_Warhead",),
        label_columns=("Degradation_Target_Gene",),
        description="Binary complex: degradation target (A) + capped warhead (B)",
    ),
    "e3_recruiter": SystemSpec(
        name="e3_recruiter",
        hash_columns=("SMILES_Recruiter", "Recruiter_Sequence"),
        protein_columns=("Recruiter_Sequence",),
        ligand_columns=("SMILES_Recruiter",),
        label_columns=("Recruiter_Gene",),
        description="Binary complex: recruiter/E3 ligase (A) + capped E3 ligand (B)",
    ),
}

# Columns carried into every manifest, for joining back to the dataset later.
MANIFEST_METADATA_COLUMNS = (
    "AutoTPD_ID",
    "Degradation_Target_Gene",
    "Degradation_Target_Uniprot",
    "Recruiter",
    "Recruiter_Gene",
    "Recruiter_Uniprot",
    "Dataset_Source",
)


@dataclass
class BuiltSystem:
    """One unique system, ready to be written to disk and recorded."""

    system: str
    system_hash: str
    filename: str
    yaml_text: str
    protein_lengths: list[int]
    ligand_smiles: list[str]
    n_rows: int = 1
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def max_protein_length(self) -> int:
        return max(self.protein_lengths) if self.protein_lengths else 0

    @property
    def total_protein_length(self) -> int:
        return sum(self.protein_lengths)


MANIFEST_FIELDNAMES = (
    "system",
    "system_hash",
    "yaml_file",
    "n_dataset_rows",
    "n_protein_chains",
    "total_protein_length",
    "max_protein_length",
    "protein_lengths",
    "ligand_smiles",
    *MANIFEST_METADATA_COLUMNS,
)


def manifest_row(built: BuiltSystem) -> dict[str, str]:
    row = {
        "system": built.system,
        "system_hash": built.system_hash,
        "yaml_file": built.filename,
        "n_dataset_rows": built.n_rows,
        "n_protein_chains": len(built.protein_lengths),
        "total_protein_length": built.total_protein_length,
        "max_protein_length": built.max_protein_length,
        "protein_lengths": ";".join(str(n) for n in built.protein_lengths),
        "ligand_smiles": ";".join(built.ligand_smiles),
    }
    row.update({c: built.metadata.get(c, "") for c in MANIFEST_METADATA_COLUMNS})
    return row


def write_manifest(path: Path, systems: list[BuiltSystem]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDNAMES))
        writer.writeheader()
        for built in systems:
            writer.writerow(manifest_row(built))


def read_manifest(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))
