#!/usr/bin/env python3
"""
Reduce one Boltz-2 prediction directory to a small pooled-embedding file.

Boltz-2's ``--write_embeddings`` saves the trunk representations as
``embeddings_<id>.npz`` holding

    s : [N, 384]      per-token (per-residue / per-ligand-atom) representation
    z : [N, N, 128]   per-token-pair representation

The ``z`` tensor is quadratic in sequence length -- a 7000-token system is
~24 GB on its own, and the full warhead-target set would be ~1.2 TB -- so this
script mean-pools both tensors, records the prediction's confidence scores, and
then deletes the raw file. Pooling is done in float64 to avoid the precision
loss of summing tens of millions of float32 values.

Run with numpy only (no RDKit/pandas), so it can execute inside the Boltz
container on the compute node:

    apptainer exec boltz.sif python pool_boltz_embeddings.py --pred-dir <dir>

Writes ``pooled_<id>.npz`` (a few kB) next to the raw file, then deletes the
raw tensors. Pools, all float32:

    s_mean            [384]  every token -- the whole complex
    s_protein         [384]  protein tokens only
    s_ligand          [384]  ligand tokens only
    s_pocket5         [384]  protein tokens within 5 A of any ligand atom
    z_mean            [128]  every token pair
    z_interface       [128]  protein x ligand pairs, symmetrised
    z_protein_protein [128]  chain A x chain B pairs (ternary: target x E3)

plus ``n_tokens``, ``n_protein_tokens``, ``n_ligand_tokens``,
``n_pocket_tokens``, ``pocket_cutoff_a``, ``protein_chain_pair`` and the
confidence scores.

The masked pools exist because the whole-complex means are dominated by the
protein: the ligand is only 4-6% of tokens in a median system here, and the
same target recurs across hundreds of systems, so ``s_mean`` largely encodes
target identity rather than binding. The masks come from
``processed/structures/<id>.npz`` (chain and residue layout) and the predicted
``<id>_model_0.cif`` (coordinates, for the pocket), both of which exist only
until the task script deletes ``processed/`` -- hence pooling runs first, and
anything not pooled here needs the prediction re-run.

Safe to re-run: if the raw file is already gone and a pooled file exists, the
directory is reported as done and left untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Boltz chain_type_ids. Only these two occur in this project's inputs.
MOL_TYPE_PROTEIN = 0
MOL_TYPE_NONPOLYMER = 3

# Protein tokens this far (Angstrom) from any ligand atom count as the pocket.
POCKET_CUTOFF_A = 5.0

# Confidence fields written by Boltz-2 into confidence_<id>_model_<k>.json.
CONFIDENCE_KEYS = (
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
)


def _squeeze_leading(array: np.ndarray, want_ndim: int) -> np.ndarray:
    """Drop leading singleton axes until ``array`` has ``want_ndim`` dims.

    Boltz may emit ``s`` as ``[1, N, 384]`` or ``[N, 384]`` depending on how the
    prediction batch was assembled; the same holds for ``z``.

    Args:
        array: Tensor to reshape.
        want_ndim: Target number of dimensions.

    Returns:
        A view of ``array`` with leading singleton axes removed.

    Raises:
        ValueError: If the extra leading axes are not all of size 1.
    """
    while array.ndim > want_ndim:
        if array.shape[0] != 1:
            raise ValueError(
                f"cannot reduce array of shape {array.shape} to {want_ndim} dims"
            )
        array = array[0]
    return array


@dataclass
class TokenLayout:
    """Which tokens of ``s``/``z`` belong to which chain.

    Attributes:
        protein: Token indices of every protein chain.
        ligand: Token indices of every non-polymer (ligand) chain.
        protein_chains: Per protein chain, ``(name, token_indices)``. Protein
            chains are tokenised one token per residue, so these indices are
            also residue ordinals within the chain.
        ligand_chains: Per ligand chain, ``(name, token_indices)``.
        n_tokens: Total token count, for cross-checking against ``s``.
    """

    protein: np.ndarray
    ligand: np.ndarray
    protein_chains: list[tuple[str, np.ndarray]]
    ligand_chains: list[tuple[str, np.ndarray]]
    n_tokens: int


def read_token_layout(results_dir: Path, record_id: str) -> TokenLayout | None:
    """Reconstruct the token-to-chain map from Boltz's processed structure.

    Boltz tokenises one token per *standard* residue and one token per atom of
    anything else (``tokenize_structure`` in ``boltz.data.tokenize.boltz2``),
    walking chains in input order. ``processed/structures/<id>.npz`` records
    that layout exactly, so the map is read rather than guessed -- but it only
    exists before the task script deletes ``processed/``, which is why pooling
    runs first.

    Args:
        results_dir: The ``boltz_results_*`` directory of one prediction.
        record_id: The record id Boltz used in its filenames.

    Returns:
        The layout, or ``None`` if the processed structure is unavailable or
        unreadable.
    """
    path = results_dir / "processed" / "structures" / f"{record_id}.npz"
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=True) as handle:
            chains = handle["chains"]
            residues = handle["residues"]
            mask = handle["mask"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"  WARNING: unreadable processed structure {path.name}: {exc}",
              file=sys.stderr)
        return None

    # tokenize_structure filters to struct.chains[struct.mask].
    chains = chains[np.asarray(mask, dtype=bool)]

    protein_chains: list[tuple[str, np.ndarray]] = []
    ligand_chains: list[tuple[str, np.ndarray]] = []
    token_idx = 0

    for chain in chains:
        start = int(chain["res_idx"])
        tokens: list[int] = []
        for res in residues[start:start + int(chain["res_num"])]:
            # One token per standard residue, else one token per atom.
            n = 1 if res["is_standard"] else int(res["atom_num"])
            tokens.extend(range(token_idx, token_idx + n))
            token_idx += n

        name = str(chain["name"])
        indices = np.asarray(tokens, dtype=np.int64)
        if int(chain["mol_type"]) == MOL_TYPE_PROTEIN:
            protein_chains.append((name, indices))
        elif int(chain["mol_type"]) == MOL_TYPE_NONPOLYMER:
            ligand_chains.append((name, indices))

    concat = (lambda groups: np.concatenate([i for _, i in groups])
              if groups else np.empty(0, dtype=np.int64))

    return TokenLayout(
        protein=concat(protein_chains),
        ligand=concat(ligand_chains),
        protein_chains=protein_chains,
        ligand_chains=ligand_chains,
        n_tokens=token_idx,
    )


def read_cif_atoms(path: Path) -> dict[tuple[str, int], np.ndarray] | None:
    """Read per-residue atom coordinates from a predicted mmCIF.

    Parses the ``_atom_site`` loop directly: this script is deliberately
    numpy-only so it can run inside the Boltz container, which carries no
    mmCIF parser this code can rely on.

    Args:
        path: A ``<id>_model_<k>.cif`` written by Boltz.

    Returns:
        ``{(chain, residue_ordinal): coords [n_atoms, 3]}`` where the ordinal
        counts residues in file order within each chain, starting at 0 -- the
        same order ``read_token_layout`` walks. ``None`` if the loop is absent
        or malformed.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        print(f"  WARNING: unreadable {path.name}: {exc}", file=sys.stderr)
        return None

    columns: dict[str, int] = {}
    in_loop = False
    seen: dict[str, dict[str, int]] = {}
    coords: dict[tuple[str, int], list[list[float]]] = {}

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("_atom_site."):
            if not in_loop:
                in_loop, columns = True, {}
            columns[stripped.split(".", 1)[1]] = len(columns)
            continue
        if not in_loop:
            continue
        if not stripped or stripped.startswith(("#", "loop_", "_")):
            if columns:
                break
            continue

        fields = stripped.split()
        try:
            chain = fields[columns["label_asym_id"]]
            key = fields[columns["label_seq_id"]]
            xyz = [float(fields[columns[c]])
                   for c in ("Cartn_x", "Cartn_y", "Cartn_z")]
        except (KeyError, IndexError, ValueError):
            continue

        # Residue ordinal by first appearance: robust to '.' sequence ids on
        # non-polymer chains and to any renumbering.
        per_chain = seen.setdefault(chain, {})
        if key not in per_chain:
            per_chain[key] = len(per_chain)
        coords.setdefault((chain, per_chain[key]), []).append(xyz)

    if not coords:
        return None
    return {k: np.asarray(v, dtype=np.float64) for k, v in coords.items()}


def pocket_tokens(layout: TokenLayout, atoms: dict[tuple[str, int], np.ndarray],
                  cutoff: float = POCKET_CUTOFF_A) -> np.ndarray | None:
    """Protein tokens with any atom within ``cutoff`` of any ligand atom.

    Args:
        layout: The token-to-chain map.
        atoms: Per-residue coordinates from ``read_cif_atoms``.
        cutoff: Distance threshold in Angstrom.

    Returns:
        Sorted token indices, or ``None`` if the structure and the token layout
        disagree -- in which case no pocket pool is emitted rather than a wrong
        one.
    """
    ligand_names = {name for name, _ in layout.ligand_chains}
    ligand_xyz = [xyz for (name, _), xyz in atoms.items()
                  if name in ligand_names]
    if not ligand_xyz:
        return None
    ligand_coords = np.concatenate(ligand_xyz)

    selected: list[int] = []
    for name, indices in layout.protein_chains:
        n_residues = len(atoms_in_chain(atoms, name))
        if n_residues != len(indices):
            print(f"  WARNING: chain {name} has {n_residues} residues in the "
                  f"structure but {len(indices)} tokens; skipping pocket pool",
                  file=sys.stderr)
            return None
        for ordinal, token in enumerate(indices):
            residue = atoms.get((name, ordinal))
            if residue is None:
                continue
            # Min distance from any atom of this residue to any ligand atom.
            deltas = residue[:, None, :] - ligand_coords[None, :, :]
            if np.sqrt((deltas ** 2).sum(-1)).min() <= cutoff:
                selected.append(int(token))

    return np.asarray(sorted(selected), dtype=np.int64)


def atoms_in_chain(atoms: dict[tuple[str, int], np.ndarray],
                   chain: str) -> list[int]:
    """Residue ordinals present for one chain."""
    return [ordinal for name, ordinal in atoms if name == chain]


def _mean_rows(s: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Mean of ``s`` over the given token rows, accumulated in float64."""
    return s[rows].mean(axis=0, dtype=np.float64).astype(np.float32)


def _mean_block(z: np.ndarray, rows: np.ndarray,
                cols: np.ndarray) -> np.ndarray:
    """Mean of ``z`` over a token-pair block, symmetrised over both orders.

    ``z`` is not guaranteed symmetric, so both the ``rows x cols`` and
    ``cols x rows`` blocks are averaged -- the interface is one object, not a
    direction.
    """
    forward = z[np.ix_(rows, cols)].mean(axis=(0, 1), dtype=np.float64)
    reverse = z[np.ix_(cols, rows)].mean(axis=(0, 1), dtype=np.float64)
    return ((forward + reverse) / 2.0).astype(np.float32)


def pool_embeddings(path: Path,
                    layout: TokenLayout | None = None,
                    pocket: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Mean-pool the ``s`` and ``z`` tensors of one raw embeddings file.

    Always emits the whole-complex pools (``s_mean``, ``z_mean``). Given a
    token layout, it also emits pools restricted to the parts that describe
    *binding* rather than protein identity -- in a typical system here the
    ligand is only 4-6% of the tokens, so the whole-complex mean is dominated
    by the protein (see ``README.md``).

    Args:
        path: Path to ``embeddings_<id>.npz``.
        layout: Token-to-chain map, enabling the masked pools.
        pocket: Protein token indices within the pocket cutoff of the ligand,
            enabling ``s_pocket5``.

    Returns:
        Mapping of pooled vectors and token counts. Keys beyond ``s_mean`` /
        ``z_mean`` / ``n_tokens`` are present only when the inputs they need
        are available, so a consumer must check rather than assume.
    """
    with np.load(path) as handle:
        s = _squeeze_leading(np.asarray(handle["s"]), 2)
        z = _squeeze_leading(np.asarray(handle["z"]), 3)

    pooled: dict[str, np.ndarray] = {
        "s_mean": s.mean(axis=0, dtype=np.float64).astype(np.float32),
        # Mean over both token axes: the average pairwise representation.
        "z_mean": z.mean(axis=(0, 1), dtype=np.float64).astype(np.float32),
        "n_tokens": np.asarray(s.shape[0], dtype=np.int32),
    }

    if layout is None:
        return pooled

    if layout.n_tokens != s.shape[0]:
        # A layout that disagrees with the tensor would silently mislabel every
        # masked pool, so emit none of them.
        print(f"  WARNING: token layout says {layout.n_tokens} tokens but s has "
              f"{s.shape[0]}; emitting whole-complex pools only", file=sys.stderr)
        return pooled

    if layout.protein.size:
        pooled["s_protein"] = _mean_rows(s, layout.protein)
    if layout.ligand.size:
        pooled["s_ligand"] = _mean_rows(s, layout.ligand)
    if layout.protein.size and layout.ligand.size:
        pooled["z_interface"] = _mean_block(z, layout.protein, layout.ligand)

    # Protein-protein interface: for a ternary complex this is the target-E3
    # block, the interface the degrader is supposed to induce.
    if len(layout.protein_chains) == 2:
        (name_a, tokens_a), (name_b, tokens_b) = layout.protein_chains
        pooled["z_protein_protein"] = _mean_block(z, tokens_a, tokens_b)
        pooled["protein_chain_pair"] = np.asarray(f"{name_a}:{name_b}")
    elif len(layout.protein_chains) > 2:
        print(f"  WARNING: {len(layout.protein_chains)} protein chains; "
              "z_protein_protein is defined for two", file=sys.stderr)

    if pocket is not None and pocket.size:
        pooled["s_pocket5"] = _mean_rows(s, pocket)

    pooled.update({
        "n_protein_tokens": np.asarray(layout.protein.size, dtype=np.int32),
        "n_ligand_tokens": np.asarray(layout.ligand.size, dtype=np.int32),
        "n_pocket_tokens": np.asarray(0 if pocket is None else pocket.size,
                                      dtype=np.int32),
        "pocket_cutoff_a": np.asarray(POCKET_CUTOFF_A, dtype=np.float32),
    })
    return pooled


def read_confidence(pred_dir: Path, record_id: str) -> dict[str, float]:
    """Collect confidence scores for the best-ranked model of a prediction.

    Boltz writes one ``confidence_<id>_model_<k>.json`` per diffusion sample,
    ranked best-first, so model 0 is the one worth recording.

    Args:
        pred_dir: Directory holding the prediction's output files.
        record_id: The record id Boltz used in its filenames.

    Returns:
        The confidence fields found, plus ``n_confidence_models``. Empty if no
        confidence JSON is present.
    """
    files = sorted(pred_dir.glob(f"confidence_{record_id}_model_*.json"))
    if not files:
        return {}

    best = next((f for f in files if f.name.endswith("_model_0.json")), files[0])
    try:
        payload = json.loads(best.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  WARNING: unreadable {best.name}: {exc}", file=sys.stderr)
        return {}

    scores = {k: float(payload[k]) for k in CONFIDENCE_KEYS if k in payload}
    scores["n_confidence_models"] = float(len(files))
    return scores


def find_results_root(pred_dir: Path) -> Path | None:
    """Walk up from a ``predictions/<id>/`` dir to its ``boltz_results_*`` root.

    That root holds ``processed/``, which carries the token layout.
    """
    for parent in pred_dir.parents:
        if parent.name.startswith("boltz_results_"):
            return parent
    return None


def process(pred_dir: Path, keep_raw: bool = False) -> str:
    """Pool every raw embeddings file in ``pred_dir`` and drop the originals.

    Args:
        pred_dir: A Boltz ``predictions/<id>/`` directory.
        keep_raw: Do not delete the raw ``embeddings_*.npz`` after pooling.

    Returns:
        A one-word status: ``pooled``, ``already-pooled``, or ``no-embeddings``.
    """
    raw_files = sorted(pred_dir.glob("embeddings_*.npz"))
    if not raw_files:
        if list(pred_dir.glob("pooled_*.npz")):
            return "already-pooled"
        return "no-embeddings"

    results_root = find_results_root(pred_dir)

    for raw in raw_files:
        record_id = raw.stem[len("embeddings_"):]

        layout = (read_token_layout(results_root, record_id)
                  if results_root is not None else None)
        pocket = None
        if layout is not None and layout.ligand.size and layout.protein.size:
            structures = sorted(pred_dir.glob(f"{record_id}_model_*.cif"))
            best = next((p for p in structures
                         if p.name.endswith("_model_0.cif")), None)
            if best is None:
                print("  WARNING: no model_0 structure; skipping pocket pool",
                      file=sys.stderr)
            else:
                atoms = read_cif_atoms(best)
                pocket = (pocket_tokens(layout, atoms)
                          if atoms is not None else None)

        pooled = pool_embeddings(raw, layout=layout, pocket=pocket)
        scores = read_confidence(pred_dir, record_id)

        out_path = pred_dir / f"pooled_{record_id}.npz"
        np.savez_compressed(
            out_path,
            **pooled,
            **{k: np.asarray(v, dtype=np.float32) for k, v in scores.items()},
        )

        raw_mb = raw.stat().st_size / 1024**2
        out_kb = out_path.stat().st_size / 1024
        extra = [k for k in ("s_protein", "s_ligand", "s_pocket5",
                             "z_interface", "z_protein_protein") if k in pooled]
        print(f"  {record_id}: {pooled['n_tokens']} tokens "
              f"({pooled.get('n_ligand_tokens', '?')} ligand, "
              f"{pooled.get('n_pocket_tokens', '?')} pocket), "
              f"{raw_mb:.1f} MB raw -> {out_kb:.1f} kB pooled")
        print(f"    pools: s_mean, z_mean" + (", " + ", ".join(extra) if extra else ""))

        if not keep_raw:
            raw.unlink()

    return "pooled"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mean-pool Boltz-2 embeddings and delete the raw tensors.",
    )
    parser.add_argument("--pred-dir", type=Path, required=True,
                        help="A Boltz output root, or a predictions/<id>/ dir. "
                             "Searched recursively for predictions directories.")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Keep the raw embeddings_*.npz files after pooling.")
    args = parser.parse_args()

    if not args.pred_dir.is_dir():
        sys.exit(f"ERROR: not a directory: {args.pred_dir}")

    # Accept either a single predictions/<id>/ dir or any ancestor of one.
    if list(args.pred_dir.glob("embeddings_*.npz")) or list(args.pred_dir.glob("pooled_*.npz")):
        targets = [args.pred_dir]
    else:
        targets = sorted({p.parent for p in args.pred_dir.rglob("embeddings_*.npz")})
        if not targets:
            targets = sorted({p.parent for p in args.pred_dir.rglob("pooled_*.npz")})

    if not targets:
        print(f"No embeddings found under {args.pred_dir}", file=sys.stderr)
        # Not an error: the prediction may have failed upstream, and the SLURM
        # task should surface the boltz exit code rather than this script's.
        return

    for target in targets:
        print(f"{target}:")
        print(f"  status: {process(target, keep_raw=args.keep_raw)}")


if __name__ == "__main__":
    main()
