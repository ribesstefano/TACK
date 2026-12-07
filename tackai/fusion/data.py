"""One data handler for training and inference.

:class:`FusionData` owns the block layout: it turns the curated CSVs into a design matrix
with scaffold-grouped cross-validation splits for training, and turns inference records into
rows of the same matrix. Context blocks come from the cached embedding tables and are cached
again per table-content hash; molecular features are always computed on the fly, so a
screening loop can score molecules that did not exist when the models were fitted.
"""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold

from tackai.data.utils import get_cache_dir
from tackai.fusion.context import (CONTEXT_BLOCKS, DEFAULT_CONTEXT_REPO, SEQUENCE_BLOCKS,
                                   ContextEncoder, assay_time_or_default,
                                   read_context_manifest, resolve_context_files,
                                   stage_context_tables, upload_context_tables)
from tackai.fusion.mol_encoder import DESCRIPTOR_NAMES, MOL_BLOCKS, MolEncoder

RDLogger.DisableLog("rdApp.*")

DMAX_THR = 0.80          # Dmax fraction above which a degrader counts as active
PDC50_THR = 7.0          # pDC50 above which a degrader counts as active (DC50 < 100 nM)
TASKS = ("dmax", "pdc50", "activity")
TASK_TYPES = {"dmax": "regression", "pdc50": "regression", "activity": "binary"}
TASK_LABELS = {"dmax": "Dmax (fraction)", "pdc50": "pDC50", "activity": "P(active)"}
#: Range each target can physically take; ``None`` means unbounded.
TASK_SUPPORT = {"dmax": (0.0, 1.0), "pdc50": None, "activity": (0.0, 1.0)}

N_STRAT_BINS = 5
REPEAT_SEEDS = [1000 + r for r in range(5)]   # the first five of repeat_seeds(n)
CACHE_VERSION = "v2"   # v2: a missing assay_time is stored as ASSAY_TIME_DEFAULT, not NaN

#: Every block of the design matrix, in column order: molecular first, then the context.
BLOCK_ORDER = [*MOL_BLOCKS, *CONTEXT_BLOCKS]

#: Fields a :meth:`FusionData.transform`/:meth:`FusionData.transform_context` record may set.
RECORD_FIELDS = ("smiles", "poi_seq", "e3_seq", "cell_id", "assay", "assay_time")
#: Record field -> context block with a fixed, inspectable vocabulary. "smiles" is
#: featurised on the fly and "assay_time" is a free-form duration, so neither has one.
FIELD_BLOCKS = {"poi_seq": "poi", "e3_seq": "e3", "cell_id": "cell", "assay": "assay"}


def block_index(dims: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Column indices of every block, laid out contiguously in :data:`BLOCK_ORDER`.

    Args:
        dims: Mapping of block name to its width.

    Returns:
        Mapping of block name to an integer array of column indices.
    """
    out, start = {}, 0
    for b in BLOCK_ORDER:
        out[b] = np.arange(start, start + dims[b])
        start += dims[b]
    return out


def make_targets(dmax_pct, dc50_nM) -> Dict[str, np.ndarray]:
    """Build the three task targets from raw Dmax [%] and DC50 [nM].

    Args:
        dmax_pct: Dmax in percent (NaN if unknown).
        dc50_nM: DC50 in nM (NaN if unknown).

    Returns:
        Dict with float arrays ``dmax`` (on a [0, 1] scale), ``pdc50`` and ``activity``
        (in {0, 1}); NaN marks an undefined target. Active needs both measurements strictly
        above their thresholds, so a single known measurement at or below its threshold
        already decides *inactive* (the boundary value included), but never *active*.
    """
    dmax_pct = np.asarray(dmax_pct, dtype=float)
    dc50_nM = np.asarray(dc50_nM, dtype=float)
    dmax = dmax_pct / 100.0
    pdc50 = np.full_like(dc50_nM, np.nan)
    ok = dc50_nM > 0                                  # NaN compares False
    pdc50[ok] = 9.0 - np.log10(dc50_nM[ok])           # == -log10(DC50[nM] * 1e-9)

    d_known, p_known = ~np.isnan(dmax), ~np.isnan(pdc50)
    activity = np.full(len(dmax), np.nan)
    both = d_known & p_known
    activity[both] = ((dmax[both] > DMAX_THR) & (pdc50[both] > PDC50_THR)).astype(float)
    only_d, only_p = d_known & ~p_known, p_known & ~d_known
    activity[only_d & (dmax <= DMAX_THR)] = 0.0
    activity[only_p & (pdc50 <= PDC50_THR)] = 0.0
    return {"dmax": dmax, "pdc50": pdc50, "activity": activity}


def scaffold_groups(smiles: Sequence[str], verbose: bool = False) -> Tuple[np.ndarray, dict]:
    """Integer group id per row from generic Murcko scaffolds.

    Args:
        smiles: SMILES strings.
        verbose: Print how many molecules fell back to a group of their own.

    Returns:
        ``(groups, info)``: group ids ``0..G-1`` and a dict with the scaffold strings and
        failure counts. A molecule with no ring system (or one RDKit cannot sanitise) gets a
        unique group, so it can never leak between train and test.
    """
    smiles = list(smiles)
    scaf: Dict[str, str] = {}
    for s in dict.fromkeys(smiles):
        try:
            core = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(s))
            scaf[s] = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
        except Exception:                      # sanitisation error / unparseable molecule
            scaf[s] = ""
        if scaf[s] == "":
            scaf[s] = f"__failed__{s}"
    ids = {k: i for i, k in enumerate(dict.fromkeys(scaf[s] for s in smiles))}
    groups = np.array([ids[scaf[s]] for s in smiles], dtype=int)
    info = {"scaffold": scaf,
            "n_failed_molecules": sum(v.startswith("__failed__") for v in scaf.values()),
            "n_failed_rows": int(sum(scaf[s].startswith("__failed__") for s in smiles))}
    if verbose:
        print(f"scaffold failures: {info['n_failed_molecules']} distinct molecules, "
              f"{info['n_failed_rows']} rows -> each got its own group")
    return groups, info


def repeat_seeds(n_repeats: int) -> List[int]:
    """Default seed of each of ``n_repeats`` CV repeats: ``1000, 1001, ...``.

    Extends :data:`REPEAT_SEEDS` rather than being capped by it, so asking for more repeats
    than the five the experiments use gives that many distinct splits.
    """
    return [1000 + r for r in range(n_repeats)]


def _strat_labels(y, n_bins: int = N_STRAT_BINS) -> np.ndarray:
    """Stratification variable: quantile bins of a continuous target, labels if few values."""
    y = np.asarray(y)
    if len(np.unique(y)) <= n_bins:
        return np.unique(y, return_inverse=True)[1]
    return pd.qcut(pd.Series(y).rank(method="first"), n_bins, labels=False).to_numpy()


def make_splits(y, groups, n_repeats: int = 5, n_folds: int = 5,
                seeds: Optional[Sequence[int]] = None) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
    """``n_repeats`` x ``n_folds`` ``(train_idx, test_idx)`` pairs that never split a group.

    Args:
        y: Target values, used only for stratification.
        groups: Scaffold group id per row.
        n_repeats: Number of repeats (each with its own seed).
        n_folds: Folds per repeat.
        seeds: Seeds per repeat (default: :func:`repeat_seeds`, which starts with
            :data:`REPEAT_SEEDS` and continues for as many repeats as requested). Extra
            seeds beyond ``n_repeats`` are ignored.

    Returns:
        ``splits[repeat][fold] = (train_idx, test_idx)``.

    Raises:
        ValueError: If ``seeds`` holds fewer than ``n_repeats`` entries, which would
            silently run fewer repeats than requested.
    """
    seeds = repeat_seeds(n_repeats) if seeds is None else list(seeds)
    if len(seeds) < n_repeats:
        raise ValueError(f"n_repeats={n_repeats} needs {n_repeats} seeds, got {len(seeds)}")
    seeds = seeds[:n_repeats]
    strat = _strat_labels(y)
    out = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        out.append([(tr, te) for tr, te in cv.split(np.zeros(len(y)), strat, groups)])
    return out


def _first_valid(*series: pd.Series) -> pd.Series:
    """First non-blank value per row across several columns."""
    out = series[0].copy()
    for s in series[1:]:
        out = out.where(out.notna() & (out.astype(str).str.strip() != ""), s)
    return out


def _file_sha256(path: Path) -> str:
    """Streamed sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_measurements(raw: pd.DataFrame, policy: str = "exact") -> pd.DataFrame:
    """Prepare source endpoints for point-target training without inventing measurements.

    ``exact`` masks inequalities, approximate values, nondegenerate ranges and
    physically invalid values. Endpoints measured at different recorded times
    become separate rows, so activity cannot combine them into a false positive.
    If just one endpoint has a time, the other gets a separate unknown-time row.
    Two missing times retain the encoder's documented default-time convention.
    ``legacy`` preserves the source for reproducing historical point-label runs.

    Input rows and metadata are copied. ``attrs['measurement_quality']`` records
    counts before SMILES/context filtering. No deduplication or label imputation
    is performed; an unspecified operator is treated as a point measurement.
    """
    if policy not in ("exact", "legacy"):
        raise ValueError(f"Unknown measurement policy {policy!r}")
    out = raw.copy()
    if policy == "legacy":
        return out
    quality = {"policy": policy, "input_rows": len(raw)}
    for endpoint in ("DC50", "Dmax"):
        value = pd.to_numeric(out[endpoint], errors="coerce")
        exact = np.isfinite(value)
        if endpoint + "_operator" in out:
            operator = out[endpoint + "_operator"].fillna("").astype(str).str.strip()
            exact &= operator.isin(("", "=", "=="))
        for suffix in ("_Range_Min", "_Range_Max"):
            if endpoint + suffix in out:
                bound = pd.to_numeric(out[endpoint + suffix], errors="coerce")
                exact &= bound.isna() | bound.eq(value)
        exact &= value.gt(0) if endpoint == "DC50" else value.between(0, 100)
        quality[endpoint + "_masked"] = int((value.notna() & ~exact).sum())
        out[endpoint] = value.where(exact)
        out[endpoint + "_h"] = pd.to_numeric(out[endpoint + "_h"], errors="coerce").where(exact)
    paired = out.DC50.notna() & out.Dmax.notna()
    both_unknown = out.DC50_h.isna() & out.Dmax_h.isna()
    split = paired & ~both_unknown & ~out.DC50_h.eq(out.Dmax_h)
    potency, degradation = out.loc[split].copy(), out.loc[split].copy()
    potency[["Dmax", "Dmax_h"]] = np.nan
    degradation[["DC50", "DC50_h"]] = np.nan
    out = pd.concat([out.loc[~split], potency, degradation], ignore_index=True)
    out = out.loc[out.DC50.notna() | out.Dmax.notna()].reset_index(drop=True)
    quality.update(split_time_rows=int(split.sum()), output_rows=len(out))
    out.attrs = {**raw.attrs, "measurement_quality": quality}
    return out


def _harmonise_source(raw: pd.DataFrame, label: str) -> pd.DataFrame:
    """Harmonise one curated table into the row-per-measurement columns of `build_table`.

    Args:
        raw: One curated table, in either the AutoTPD+ or the TACKv2 layout.
        label: Name of the source, reported in errors and kept as the ``source`` column.

    Returns:
        Frame with `build_table`'s columns, before SMILES filtering and POI-sequence filling.

    Raises:
        ValueError: If a row carrying both a SMILES and a DC50 reports a unit other than nM.
    """
    # Checked only on the rows whose DC50 is actually read: one without a SMILES is
    # dropped later, so rejecting the source over its units would refuse data on the
    # strength of rows that never reach a model. A foreign unit on a usable row is still
    # an error -- silently reading µg/mL as nM is exactly what this guard is for.
    has_smiles = raw["SMILES"].notna() & (raw["SMILES"].astype(str).str.strip() != "")
    units = set(raw.loc[has_smiles & raw["DC50"].notna(), "DC50_units"].dropna().unique())
    if not units <= {"nM"}:
        raise ValueError(f"{label}: unexpected DC50 units {units}")
    if "Cell_Line_STD_Accession" in raw:                       # AutoTPD+ layout
        cell_key = _first_valid(raw["Cell_Line_STD_Accession"], raw["Cell_Line_STD"],
                                raw["Cell_Line"])
    else:                                                      # TACKv2 layout
        cell_key = _first_valid(raw["Cell_Line_ID"], raw["Cell_Line"])
    e3_raw = (_first_valid(raw["Recruiter"], raw["Recruiter_Gene"])
              if "Recruiter_Gene" in raw else raw["Recruiter"])
    hours = raw[["DC50_h", "Dmax_h"]].astype(float)
    table = pd.DataFrame({
        "source": label, "smiles": raw["SMILES"], "e3_raw": e3_raw,
        "e3_seq": raw["Recruiter_Sequence"],
        "poi_uniprot": raw["Degradation_Target_Uniprot"],
        "poi_seq": raw["Degradation_Target_Sequence"],
        "cell_key": cell_key, "assay_raw": raw["Assay"],
        "assay_time": hours.mean(axis=1, skipna=True),   # DC50_h and Dmax_h agree in ~98% of rows
        "dmax_pct": raw["Dmax"].astype(float).clip(0, 100),
        "dc50_nM": raw["DC50"].astype(float)})
    if "benchmark_row_id" in raw:
        table["benchmark_row_id"] = raw["benchmark_row_id"]
    return table


def build_table(sources: Sequence[Union[str, Path, pd.DataFrame]]) -> pd.DataFrame:
    """Harmonise the curated tables into one row-per-measurement table.

    Handles both layouts in AutoTPD+ and TACKv2, drops rows without a
    SMILES, and fills a missing POI sequence from the most frequent sequence recorded for the
    same UniProt entry. No de-duplication: repeated measurements are repeated rows.

    Args:
        sources: CSV paths, or already-loaded DataFrames — a dataset pulled straight from the
            Hub needs no CSV on disk. A frame's ``source`` label comes from its
            ``attrs["name"]`` when set, else its position. A path's is the file stem.

    Returns:
        Frame with columns ``source``, ``smiles``, ``e3_raw``, ``e3_seq``, ``poi_uniprot``,
        ``poi_seq``, ``cell_key``, ``assay_raw``, ``assay_time``, ``dmax_pct``, ``dc50_nM``.
    """
    parts = []
    for i, src in enumerate(sources):
        if isinstance(src, pd.DataFrame):
            parts.append(_harmonise_source(src, str(src.attrs.get("name", f"frame{i}"))))
        else:
            f = Path(src)
            parts.append(_harmonise_source(pd.read_csv(f, low_memory=False), f.stem))

    tab = pd.concat(parts, ignore_index=True)
    tab = tab[tab["smiles"].notna() & (tab["smiles"].astype(str).str.strip() != "")]
    tab = tab.reset_index(drop=True)
    have = tab.dropna(subset=["poi_uniprot", "poi_seq"])
    if len(have):
        uni2seq = have.groupby("poi_uniprot")["poi_seq"].agg(lambda s: s.value_counts().index[0])
        miss = tab["poi_seq"].isna() & tab["poi_uniprot"].isin(uni2seq.index)
        tab.loc[miss, "poi_seq"] = tab.loc[miss, "poi_uniprot"].map(uni2seq)
    return tab


class FusionData:
    """Design matrix, targets and splits for training; a row encoder for inference.

    Args:
        table: Harmonised measurement table (see :func:`build_table`); may be ``None`` for an
            encoder-only instance used purely for inference.
        encoder: Context embedding lookup (default: a fresh :class:`ContextEncoder`).
        featurizer: Molecular featuriser (default: a fresh :class:`MolEncoder`).
        descriptors: Names of the RDKit descriptors to use (default: all of
            :data:`DESCRIPTOR_NAMES`), or ``None`` for Morgan fingerprints only. Only applies
            to the default featuriser; combining it with ``featurizer`` is an error.
    """

    def __init__(self, table: Optional[pd.DataFrame] = None,
                 encoder: Optional[ContextEncoder] = None,
                 featurizer: Optional[MolEncoder] = None,
                 descriptors: Optional[Sequence[str]] = DESCRIPTOR_NAMES):
        if featurizer is not None and descriptors is not DESCRIPTOR_NAMES:
            raise ValueError("pass either featurizer or descriptors, not both: a supplied "
                             "featurizer already fixes its own descriptors")
        self.table = table
        self.encoder = encoder or ContextEncoder()
        self.featurizer = featurizer or MolEncoder(descriptors=descriptors)
        # Nothing about the layout is assumed: the featuriser reports the molecular widths and
        # the encoder discovers the context widths from the cached tables.
        self.dims = {**self.featurizer.dims, **self.encoder.dims}
        self.index = block_index(self.dims)
        self.dropped: Dict[str, int] = {"poi": 0, "e3": 0, "cell": 0, "smiles": 0, "total": 0,
                                        "read": 0 if table is None else len(table)}
        #: Rows removed by ``from_csv(exclude_smiles=...)``, before any encodability drop.
        self.excluded: int = 0
        self._X: Optional[np.ndarray] = None
        self._groups: Optional[np.ndarray] = None
        self._targets: Optional[Dict[str, np.ndarray]] = None
        self._splits: Dict[tuple, list] = {}

    # ---------------------------------------------------------------- introspection

    def help(self, block: Optional[str] = None, task: Optional[str] = None,
             return_keys: bool = False) -> Dict[str, object]:
        """Describe what a record may contain: its fields, cached context vocabularies and tasks.

        A way to inspect what :meth:`transform`/:meth:`transform_context` accept and what the
        cached tables actually know, without reading ``tackai/fusion/context.py`` directly —
        useful both for building an inference record and for checking what a trained model
        supports.

        Args:
            block: Inspect one record field's cached vocabulary instead of the overview —
                one of ``"poi_seq"``, ``"e3_seq"``, ``"cell_id"`` or ``"assay"``.
                ``"smiles"`` and ``"assay_time"`` accept any value and have no fixed
                vocabulary to inspect.
            task: Describe one task (``"dmax"``, ``"pdc50"`` or ``"activity"``) instead of
                the overview. Ignored when `block` is given.
            return_keys: For a `block` query, return the cached keys themselves rather than
                just how many there are — the POI and E3 tables can hold thousands of
                sequences, so this defaults to False.

        Returns:
            With `block`: a dict with ``"block"``, ``"n_keys"`` and, if `return_keys`,
            ``"keys"`` (sorted). With `task`: a dict with ``"task"``, ``"type"``,
            ``"label"`` and ``"support"``. With neither: a dict with ``"record_fields"``
            (the fields a record may set) and ``"tasks"`` (every task name mapped to its
            own type/label/support).

        Raises:
            ValueError: If `block` or `task` is not a recognised name.

        Examples:
            >>> dt = FusionData.from_pretrained(...) ; dt.help()
            {'record_fields': ['smiles', 'poi_seq', 'e3_seq', 'cell_id', 'assay', 'assay_time'],
             'tasks': {'dmax': {'type': 'regression', 'label': 'Dmax (fraction)', 'support': (0.0, 1.0)},
                       'pdc50': {'type': 'regression', 'label': 'pDC50', 'support': None},
                       'activity': {'type': 'binary', 'label': 'P(active)', 'support': (0.0, 1.0)}}}

            >>> dt = FusionData.from_pretrained(...) ; dt.help(block="assay")
            {'block': 'assay', 'n_keys': 20}

            >>> dt = FusionData.from_pretrained(...) ; dt.help(block="assay", return_keys=True)
            {'block': 'assay', 'n_keys': 20,
             'keys': ['capillary immunoassay', 'dot blot', ..., 'western blot']}

            >>> dt = FusionData.from_pretrained(...) ; dt.help(task="dmax")
            {'task': 'dmax', 'type': 'regression', 'label': 'Dmax (fraction)', 'support': (0.0, 1.0)}
        """
        if block is not None:
            if block not in FIELD_BLOCKS:
                raise ValueError(
                    f"block must be one of {sorted(FIELD_BLOCKS)}, got {block!r} "
                    "('smiles' and 'assay_time' accept any value, with no fixed vocabulary)"
                )
            keys = sorted(self.encoder.table(FIELD_BLOCKS[block]))
            out = {"block": block, "n_keys": len(keys)}
            if return_keys:
                out["keys"] = keys
            return out

        if task is not None:
            if task not in TASKS:
                raise ValueError(f"task must be one of {TASKS}, got {task!r}")
            return {"task": task, "type": TASK_TYPES[task], "label": TASK_LABELS[task],
                    "support": TASK_SUPPORT[task]}

        return {"record_fields": list(RECORD_FIELDS),
                "tasks": {t: {"type": TASK_TYPES[t], "label": TASK_LABELS[t],
                              "support": TASK_SUPPORT[t]} for t in TASKS}}

    # ---------------------------------------------------------------- construction

    @classmethod
    def from_csv(cls, files: Sequence[Union[str, Path, pd.DataFrame]], *,
                 encoder: Optional[ContextEncoder] = None,
                 featurizer: Optional[MolEncoder] = None,
                 descriptors: Optional[Sequence[str]] = DESCRIPTOR_NAMES,
                 cache: bool = True, on_missing: str = "drop",
                 exclude_smiles: Optional[Iterable[str]] = None,
                 verbose: bool = False) -> "FusionData":
        """Build the design matrix from curated CSVs.

        Some measurements cannot be encoded: a POI sequence the cached table does not hold, a
        cell line outside Cellosaurus, a row with no ligase sequence at all. On the two
        development CSVs that is about 4.6% of rows. Dropping them with a report is the
        default, because a training table that refuses to build is worse than one that is
        4.6% smaller; inference (:meth:`transform`) still raises, so a typo in a screening
        request is never silently replaced.

        Args:
            files: CSV paths or already-loaded DataFrames (see :func:`build_table`).
            encoder: Context embedding lookup.
            featurizer: Molecular featuriser.
            descriptors: RDKit descriptor names for the default featuriser, or ``None`` for
                fingerprints only (see :class:`FusionData`).
            cache: Reuse (and write) the per-block npy cache under
                ``TACKAI_CACHE/fusion_blocks/<hash>/``.
            on_missing: ``"drop"`` to discard rows whose context is not in the cache (and
                record them in :attr:`dropped`), or ``"raise"`` to fail on the first one.
            exclude_smiles: SMILES whose rows to drop before anything else, counted in
                :attr:`excluded`. Matched on the stripped string, so the caller decides what
                counts as the same molecule — canonical SMILES, a connectivity key, an
                InChIKey — and passes the raw strings that identity selected. The use case is
                keeping a held-out test set's molecules out of a development table; doing it
                here rather than by pre-filtering the CSVs keeps the published inputs as the
                only source of truth.
            verbose: Print how many rows were read, dropped and kept.

        Returns:
            A populated :class:`FusionData`.
        """
        if on_missing not in {"drop", "raise"}:
            raise ValueError(f"on_missing must be 'drop' or 'raise', got {on_missing!r}")
        table = build_table(files)
        excluded = 0
        if exclude_smiles is not None:
            drop = {str(s).strip() for s in exclude_smiles}
            keep = ~table["smiles"].astype(str).str.strip().isin(drop)
            excluded = int((~keep).sum())
            table = table[keep].reset_index(drop=True)
            if verbose:
                print(f"table: {excluded} rows excluded as {len(drop)} given molecule(s)")
        data = cls(table, encoder=encoder, featurizer=featurizer,
                   descriptors=descriptors)
        data.excluded = excluded
        if on_missing == "drop":
            data._drop_unparseable_smiles(verbose=verbose)
            data._drop_unencodable(verbose=verbose)
        data._build_matrix(cache=cache)
        return data

    @classmethod
    def from_pretrained(cls, repo_id: Union[str, Path] = DEFAULT_CONTEXT_REPO, *,
                        revision: Optional[str] = None,
                        token: Optional[str] = None,
                        cache_dir: Optional[Union[str, Path]] = None,
                        force_download: bool = False,
                        protein_space: Optional[str] = None,
                        featurizer: Optional[MolEncoder] = None,
                        descriptors: Optional[Sequence[str]] = DESCRIPTOR_NAMES) -> "FusionData":
        """Build an encoder-only FusionData from the published context embedding tables.

        Downloads (or reuses a local directory of) the context tables named in the source's
        ``manifest.json``, installs them into the local cache, and
        returns a :class:`FusionData` with no table — ready for :meth:`transform`,
        :meth:`transform_context` and :meth:`assemble`, but not for :attr:`X`, :attr:`groups` or
        :meth:`target` (use :meth:`from_csv` for a training table).

        Args:
            repo_id: A Hugging Face Hub dataset repo id, or a local directory written by
                ``scripts/publish_fusion_context.py``'s ``stage`` phase (default:
                :data:`~tackai.fusion.context.DEFAULT_CONTEXT_REPO`).
            revision: Hub revision, for a repo id.
            token: Hub token, for a private repo.
            cache_dir: Directory to install the tables into (default: ``TACKAI_CACHE`` via
                :func:`get_cache_dir`). Created if it does not exist.
            force_download: Overwrite a cached file whose content differs from the published
                one, instead of raising. A mismatch almost always means the cache already
                holds tables from a different, locally refitted PCA.
            protein_space: Passed to :class:`ContextEncoder`. ``None`` (the default) reads the
                space the manifest's publisher recorded (:meth:`push_to_hub` always records
                its own encoder's), falling back to ``"per_block"`` for a manifest staged
                without one (e.g. by the maintainer CLI over a whole cache). Passing an
                explicit value that contradicts a manifest which *does* record one raises —
                that combination almost always means a context vector of the wrong width is
                about to be handed to a model trained in the other space.
            featurizer: Molecular featuriser (default: a fresh :class:`MolEncoder`).
            descriptors: RDKit descriptor names for the default featuriser, or ``None`` for
                fingerprints only.

        Returns:
            A :class:`FusionData` with ``table=None``.

        Raises:
            FileNotFoundError: If the resolved source holds no ``manifest.json``, or is
                missing a file its own manifest lists.
            ValueError: If the manifest does not list every file this ``tackai`` version
                expects (a version mismatch between the published repo and this library), if
                a source file's content does not match its own manifest (a corrupt download
                or staged copy), if a cached file's content differs from the manifest's
                record of it (and ``force_download`` is false), if an explicit
                ``protein_space`` contradicts the one the manifest records, or if the
                installed tables' widths disagree with the manifest's ``block_dims``.
        """
        source = Path(repo_id)
        if not source.exists():
            try:
                from huggingface_hub import snapshot_download
            except ImportError as e:
                raise ImportError(
                    "huggingface_hub is required to download from the Hub; install it, or "
                    "pass a local directory to from_pretrained() instead."
                ) from e
            source = Path(snapshot_download(repo_id=str(repo_id), repo_type="dataset",
                                            revision=revision, token=token,
                                            force_download=force_download))

        manifest_path = source / "manifest.json"
        manifest = read_context_manifest(source)

        # Which files to install comes from the manifest's own 'block' and 'role' fields, not
        # from a list of names kept in this package. The published filenames encode each
        # block's PCA width, so regenerating the tables renames every one of them: a hardcoded
        # list would reject the new generation until someone edited this file, and a width
        # stated here could only ever be a stale second opinion on what the tables already say.
        #
        # The protection that list used to provide — a manifest key is untrusted input (it
        # names the download, not this code) and must never be joined onto a path — is now an
        # explicit check instead of a side effect: resolve_context_files() requires every name
        # to be a bare .npz basename, so a crafted or corrupted entry can neither escape
        # cache_dir via a traversal path nor get installed as some other file. A block the
        # manifest does not cover, or covers twice, still refuses to load.
        resolved = resolve_context_files(manifest, where=str(manifest_path))
        required = {name for files in resolved.values() for name in files.values()}

        # The manifest records which protein_space the publishing encoder actually used
        # (None for a manifest staged over a whole cache rather than one encoder's, e.g. by
        # scripts/publish_fusion_context.py) — both spaces' tables are staged either way, so
        # they are otherwise indistinguishable from the files alone. An explicit argument
        # must agree with a manifest that commits to one; the fallback for no manifest
        # opinion and no explicit argument is "per_block", matching ContextEncoder's own
        # default.
        manifest_protein_space = manifest.get("protein_space")
        if protein_space is None:
            protein_space = manifest_protein_space or "per_block"
        elif manifest_protein_space is not None and protein_space != manifest_protein_space:
            raise ValueError(
                f"protein_space={protein_space!r} was requested, but {source} was published "
                f"with protein_space={manifest_protein_space!r}. Loading the wrong space "
                "would hand downstream models a context vector of the wrong width — pass "
                f"protein_space={manifest_protein_space!r} (or omit it) instead."
            )

        target = Path(cache_dir) if cache_dir is not None else Path(get_cache_dir())
        target.mkdir(parents=True, exist_ok=True)

        # Two passes: validate everything first, copy nothing until every file has been
        # checked. A single-pass copy-as-you-go loop would leave a half-installed cache on the
        # first conflict it hits — a Hub table sitting next to a stale local PCA side file,
        # silently mixing two PCA fits instead of refusing to.
        to_copy, conflicts = [], []
        for filename in sorted(required):
            entry = manifest["files"][filename]
            src = source / filename
            if not src.exists():
                raise FileNotFoundError(f"{filename} is listed in {manifest_path} but is "
                                        f"missing from {source}")
            src_hash = _file_sha256(src)
            if src_hash != entry["sha256"]:
                raise ValueError(
                    f"{filename} in {source} does not match its own manifest (file sha256 "
                    f"{src_hash[:12]}…, manifest sha256 {entry['sha256'][:12]}…) "
                    "— the download or staged copy is corrupt."
                )
            dest = target / filename
            if dest.exists():
                dest_hash = _file_sha256(dest)
                if dest_hash == entry["sha256"]:
                    continue                                 # already installed, nothing to do
                if not force_download:
                    conflicts.append(filename)
                    continue
            to_copy.append(filename)

        if conflicts:
            raise ValueError(
                f"{len(conflicts)} file(s) already exist in {target} with different content "
                f"than published: {conflicts}. This usually means the cache holds tables "
                "from a different, locally refitted PCA. Pass force_download=True to "
                "overwrite, or point cache_dir elsewhere."
            )
        for filename in to_copy:
            shutil.copy2(source / filename, target / filename)

        # The manifest travels with the tables. It is what names them, so a cache holding only
        # npz files cannot be read back at all — `tack serve --local-context` and any bare
        # ContextEncoder over TACKAI_CACHE resolve their filenames from exactly this copy. It
        # also records which generation the cache now serves, which matters because a cache
        # can accumulate several: their filenames differ, so nothing above conflicts.
        installed_manifest = target / "manifest.json"
        if (not installed_manifest.exists()
                or installed_manifest.read_bytes() != manifest_path.read_bytes()):
            shutil.copy2(manifest_path, installed_manifest)

        encoder = ContextEncoder(cache_dir=target, protein_space=protein_space, files=resolved)
        data = cls(table=None, encoder=encoder, featurizer=featurizer, descriptors=descriptors)

        expected = dict(manifest.get("block_dims", {}))
        combined_dim = manifest.get("combined_dim")
        if protein_space == "combined" and combined_dim is not None:
            # poi/e3 now read the shared combined table instead of their own per-block one
            # (ContextEncoder.files), so the per-block widths staged into block_dims are the
            # wrong thing to check them against.
            for seq_block in SEQUENCE_BLOCKS:
                expected[seq_block] = combined_dim
        bad = {b: (expected[b], data.dims[b]) for b in expected
              if b in data.dims and expected[b] != data.dims[b]}
        if bad:
            detail = ", ".join(f"{b}: published with {e}, the cache now has {a}"
                               for b, (e, a) in sorted(bad.items()))
            raise ValueError(
                f"block layout mismatch after installing the published context tables "
                f"({detail}). The cache already held tables for one or more blocks from a "
                "different PCA fit; clear them from the cache or point cache_dir elsewhere."
            )
        return data

    def push_to_hub(self, repo_id: str = DEFAULT_CONTEXT_REPO, *,
                    private: bool = False,
                    commit_message: str = "Update fusion context embeddings",
                    staging_dir: Optional[Union[str, Path]] = None,
                    dry_run: bool = False) -> Optional[str]:
        """Publish this instance's context tables to the Hub, the inverse of :meth:`from_pretrained`.

        Stages the tables :attr:`encoder` resolved from its cache's ``manifest.json`` and
        uploads them, so the published repo always
        matches what this instance actually encodes with — never :attr:`table`, :attr:`X`,
        the targets or the splits (see the module-level rationale in
        ``tackai/fusion/context.py`` for why those stay out of this artifact). The manifest
        also records :attr:`encoder`'s own ``protein_space``, so :meth:`from_pretrained`
        reproduces it by default instead of guessing.

        Args:
            repo_id: Hugging Face Hub dataset repo id to create (if needed) and upload to.
            private: Create the repo as private if it does not exist yet.
            commit_message: Commit message for the upload.
            staging_dir: Directory to stage the files into; refused if it already exists, so
                a previous staging attempt is never silently mixed with a fresh one. Left on
                disk afterwards for inspection. Default: a temporary directory removed once
                the upload finishes.
            dry_run: Stage the files and return without uploading. Requires ``staging_dir``,
                since there would otherwise be nothing left to inspect afterwards.

        Returns:
            The commit sha ``upload_folder`` reports, or ``None`` if ``dry_run``.

        Raises:
            ValueError: If ``dry_run`` is set without ``staging_dir``.
            SystemExit: If ``staging_dir`` already exists, or the encoder's cache is missing
                one of the required context files.
        """
        if dry_run and staging_dir is None:
            raise ValueError("dry_run requires staging_dir, otherwise the staged files would "
                             "be thrown away unseen")
        if staging_dir is not None:
            stage_context_tables(self.encoder.cache_dir, staging_dir,
                                 files=self.encoder.context_files, repo_id=repo_id,
                                 protein_space=self.encoder.protein_space)
            if dry_run:
                return None
            return upload_context_tables(staging_dir, repo_id, private, commit_message)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "fusion_context"
            stage_context_tables(self.encoder.cache_dir, staged,
                                 files=self.encoder.context_files, repo_id=repo_id,
                                 protein_space=self.encoder.protein_space)
            return upload_context_tables(staged, repo_id, private, commit_message)

    def _drop_unparseable_smiles(self, verbose: bool = False) -> None:
        """Remove rows whose SMILES RDKit cannot parse, counted in :attr:`dropped`.

        ``build_table`` already drops a row with no SMILES at all; a string RDKit rejects is
        the same kind of defect found one step later, and :meth:`_compute_blocks` refuses the
        whole table over it. Dropping it on the ``on_missing="drop"`` path keeps one bad row
        in a 12,000-row curation from making the table unbuildable, while
        :meth:`_compute_blocks` still raises for :meth:`transform`, where a molecule the
        caller asked about must never be silently discarded.
        """
        ok = np.array([Chem.MolFromSmiles(str(s)) is not None for s in self.table["smiles"]],
                      dtype=bool)
        n = int((~ok).sum())
        self.dropped["smiles"] = n
        if n:
            if verbose:
                print(f"table: {n} row(s) dropped for a SMILES RDKit cannot parse")
            self.table = self.table[ok].reset_index(drop=True)

    def _drop_unencodable(self, verbose: bool = False) -> None:
        """Remove rows whose context the cached tables cannot encode, counting them by block."""
        keep = np.ones(len(self.table), dtype=bool)
        counts = {}
        for block, column in (("poi", "poi_seq"), ("e3", "e3_seq"), ("cell", "cell_key")):
            ok = self.encoder.encodable(block, self.table[column])
            counts[block] = int((~ok).sum())
            keep &= ok
        # Merged, not replaced: _drop_unparseable_smiles has already recorded its own count
        # here, and "read" is the number of rows that reached this stage.
        self.dropped = {**self.dropped, **counts,
                        "total": int((~keep).sum()), "read": len(self.table)}
        if verbose:
            print(f"table: {self.dropped['read']} rows read, {self.dropped['total']} dropped "
                  f"(context not in the cache: " +
                  ", ".join(f"{b} {counts[b]}" for b in counts) +
                  f") -> {int(keep.sum())} kept")
        self.table = self.table[keep].reset_index(drop=True)

    def _cache_dir(self) -> Path:
        """Directory holding this table's cached blocks, keyed by content (never a label).

        The encoder's :meth:`~tackai.fusion.context.ContextEncoder.fingerprint` is part of the
        key because the block widths and the table rows do not pin the context vectors down: a
        PCA refitted over a larger vocabulary keeps every name and width and still changes
        every vector, so without it a table whose rows happen to be unchanged would be served
        context blocks from the previous embedding space.
        """
        cols = ["smiles", "e3_seq", "poi_seq", "cell_key", "assay_raw", "assay_time"]
        h = hashlib.sha1(json.dumps([CACHE_VERSION, self.encoder.protein_space,
                                     self.encoder.fingerprint(),
                                     self.featurizer.radius, self.featurizer.fp_size,
                                     self.featurizer.share_ipc, self.featurizer.descriptors,
                                     sorted(self.dims.items())]).encode())
        h.update(self.table[cols].astype(str).to_csv(index=False).encode())
        return Path(get_cache_dir()) / "fusion_blocks" / h.hexdigest()[:12]

    def _build_matrix(self, cache: bool = True) -> None:
        """Fill ``X``, the scaffold groups and the targets, using the block cache if allowed."""
        directory = self._cache_dir()
        if cache and all((directory / f"{b}.npy").exists() for b in BLOCK_ORDER):
            blocks = {b: np.load(directory / f"{b}.npy") for b in BLOCK_ORDER}
        else:
            blocks = self._compute_blocks()
            if cache:
                directory.mkdir(parents=True, exist_ok=True)
                for b, arr in blocks.items():
                    np.save(directory / f"{b}.npy", arr)
                (directory / "manifest.json").write_text(json.dumps({
                    "n_rows": len(self.table), "dims": self.dims,
                    "protein_space": self.encoder.protein_space,
                    "fingerprint": [self.featurizer.radius, self.featurizer.fp_size],
                    "share_ipc": self.featurizer.share_ipc,
                    "descriptors": self.featurizer.descriptors,
                    "version": CACHE_VERSION}, indent=1))
        self._X = np.concatenate([blocks[b] for b in BLOCK_ORDER], axis=1).astype(np.float32)
        self._groups, self.scaffold_info = scaffold_groups(self.table["smiles"])
        self._targets = make_targets(self.table["dmax_pct"], self.table["dc50_nM"])

    def _compute_blocks(self) -> Dict[str, np.ndarray]:
        """Featurise the molecules and look up every context block for the whole table."""
        fp, desc, ok = self.featurizer.featurize(self.table["smiles"].tolist())
        if not ok.all():
            raise ValueError(f"{(~ok).sum()} row(s) have a SMILES RDKit cannot parse; "
                             "clean the table before building the design matrix")
        blocks = {"fingerprint": fp, "descriptors": desc}
        blocks["e3"] = self.encoder.encode("e3", self.table["e3_seq"])
        blocks["cell"] = self.encoder.encode("cell", self.table["cell_key"])
        blocks["poi"] = self.encoder.encode("poi", self.table["poi_seq"])
        blocks["assay"] = self.encoder.encode("assay", self.table["assay_raw"])
        blocks["assay_time"] = np.array([[assay_time_or_default(t)] for t in self.table["assay_time"]],
                                        dtype=np.float32)
        return blocks

    # ---------------------------------------------------------------- training views

    @property
    def X(self) -> np.ndarray:
        """The design matrix of the whole table."""
        if self._X is None:
            raise ValueError("this FusionData has no table; use from_csv() for training data")
        return self._X

    @property
    def groups(self) -> np.ndarray:
        """Scaffold group id per row."""
        if self._groups is None:
            raise ValueError("this FusionData has no table; use from_csv() for training data")
        return self._groups

    @property
    def smiles(self) -> np.ndarray:
        """SMILES per row."""
        return self.table["smiles"].to_numpy(object)

    @property
    def blocks_indexes(self) -> Dict[str, np.ndarray]:
        """Column indices of every block, as the ``blocks`` argument of an estimator.

        Built from the featuriser's and the encoder's own widths, so it follows this data's
        layout whatever it is. Pass it explicitly: ``GPInteraction(blocks=data.blocks_indexes)``.

        Returns:
            A fresh mapping; changing it does not change this data's layout.
        """
        return {b: idx.copy() for b, idx in self.index.items()}

    @property
    def n_columns(self) -> int:
        """Width of the design matrix."""
        return sum(self.dims.values())

    @property
    def feature_names(self) -> List[str]:
        """Stable column identities for comparing models with different feature layouts."""
        names = [f"morgan:r{self.featurizer.radius}:n{self.featurizer.fp_size}:stereo:{i}"
                 for i in range(self.dims["fingerprint"])]
        names.extend(f"rdkit:{name}" for name in self.featurizer.descriptors)
        context_id = f"{self.encoder.fingerprint()}:{self.encoder.protein_space}"
        for block in BLOCK_ORDER:
            if block not in MOL_BLOCKS:
                names.extend(f"context:{context_id}:{block}:{i}" for i in range(self.dims[block]))
        return names

    @property
    def context_columns(self) -> np.ndarray:
        """Columns holding the biological context blocks."""
        return np.concatenate([self.index[b] for b in BLOCK_ORDER if b in CONTEXT_BLOCKS])

    @property
    def mol_columns(self) -> np.ndarray:
        """Columns holding the molecular blocks."""
        return np.concatenate([self.index[b] for b in MOL_BLOCKS])

    def target(self, task: str) -> np.ndarray:
        """Target values of a task for every row (NaN where undefined)."""
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if self._targets is None:
            raise ValueError("this FusionData has no table; use from_csv() for training data")
        return self._targets[task]

    def task_rows(self, task: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Rows with a defined target for a task.

        Args:
            task: ``"dmax"``, ``"pdc50"`` or ``"activity"``.

        Returns:
            ``(row_indices, X, y, groups)`` restricted to finite targets.
        """
        y_all = self.target(task)
        idx = np.flatnonzero(np.isfinite(y_all))
        return idx, self.X[idx], y_all[idx], self.groups[idx]

    def splits(self, task: str, n_repeats: int = 5, n_folds: int = 5,
               seeds: Optional[Sequence[int]] = None) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
        """Scaffold-grouped CV splits of a task's rows, generated once and kept.

        Args:
            task: Task name.
            n_repeats: Number of repeats.
            n_folds: Folds per repeat.
            seeds: Seeds per repeat (default: :func:`repeat_seeds`); at least ``n_repeats``
                of them.

        Returns:
            ``splits[repeat][fold] = (train_idx, test_idx)``, indexing the task's own rows.

        Raises:
            ValueError: If ``seeds`` holds fewer than ``n_repeats`` entries.
        """
        key = (task, n_repeats, n_folds, tuple(seeds) if seeds is not None else None)
        if key not in self._splits:
            _, _, y, g = self.task_rows(task)
            self._splits[key] = make_splits(y, g, n_repeats, n_folds, seeds)
        return self._splits[key]

    # ---------------------------------------------------------------- inference

    def transform(self, records: Union[Sequence[dict], pd.DataFrame], return_ok: bool = False):
        """Encode inference records into rows of the design matrix.

        Molecular features are computed on the fly; context blocks are looked up in the
        cached tables.

        Args:
            records: Dicts (or a DataFrame) with ``smiles``, ``poi_seq``, ``e3_seq``,
                ``cell_id``, ``assay`` and optionally ``assay_time`` (default 24 h).
            return_ok: Also return which rows' SMILES RDKit could parse, so a caller that
                needs it does not featurise a second time to find out.

        Returns:
            Array of shape ``(len(records), n_columns)``, ``float32``; with ``return_ok``,
            ``(array, ok)``.
        """
        if isinstance(records, pd.DataFrame):
            records = records.to_dict("records")
        records = list(records)
        if not records:
            empty = np.empty((0, self.n_columns), dtype=np.float32)
            return (empty, np.empty(0, dtype=bool)) if return_ok else empty

        fp, desc, ok = self.featurizer.featurize([r.get("smiles") for r in records])
        blocks = {"fingerprint": fp, "descriptors": desc}
        blocks["e3"] = self.encoder.encode("e3", [r.get("e3_seq") for r in records])
        blocks["cell"] = self.encoder.encode(
            "cell", [r.get("cell_id", r.get("cell_key")) for r in records])
        blocks["poi"] = self.encoder.encode("poi", [r.get("poi_seq") for r in records])
        blocks["assay"] = self.encoder.encode("assay", [r.get("assay") for r in records])
        blocks["assay_time"] = np.array([[assay_time_or_default(r.get("assay_time"))]
                                         for r in records], dtype=np.float32)
        X = np.concatenate([blocks[b] for b in BLOCK_ORDER], axis=1).astype(np.float32)
        return (X, ok) if return_ok else X

    def transform_context(self, record: dict) -> np.ndarray:
        """Encode one experimental context, for reuse across many molecules.

        Args:
            record: Mapping with ``poi_seq``, ``e3_seq``, ``cell_id``, ``assay`` and
                optionally ``assay_time``.

        Returns:
            Array of shape ``(1, len(context_columns))`` in block order.
        """
        blocks = self.encoder.encode_context(record)
        return np.concatenate([blocks[b] for b in BLOCK_ORDER if b in CONTEXT_BLOCKS],
                              axis=1).astype(np.float32)

    def assemble(self, smiles: Sequence[str], context: np.ndarray) -> np.ndarray:
        """Combine one encoded context with freshly featurised molecules.

        Args:
            smiles: SMILES strings to featurise on the fly.
            context: Output of :meth:`transform_context`.

        Returns:
            Array of shape ``(len(smiles), n_columns)``, ``float32``.
        """
        smiles = list(smiles)
        if not smiles:
            return np.empty((0, self.n_columns), dtype=np.float32)
        fp, desc, _ = self.featurizer.featurize(smiles)
        return self.assemble_features(context, fp, desc)

    def assemble_features(self, context: np.ndarray, fp: np.ndarray,
                          desc: np.ndarray) -> np.ndarray:
        """Combine one encoded context with molecular features that are already computed.

        Args:
            context: Output of :meth:`transform_context`.
            fp: Fingerprints, shape ``(n, fp_size)``.
            desc: Descriptors, shape ``(n, n_descriptors)``.

        Returns:
            Array of shape ``(n, n_columns)``, ``float32``.
        """
        X = np.empty((len(fp), self.n_columns), dtype=np.float32)
        X[:, self.index["fingerprint"]] = fp
        X[:, self.index["descriptors"]] = desc
        X[:, self.context_columns] = np.asarray(context, dtype=np.float32)
        return X
