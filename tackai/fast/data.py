"""Dataset loading and label derivation for the fast model-selection pipeline.

Two sources feed the comparison. PROTACs come from ``ailab-bio/TACK-Dataset``,
which is the only curation carrying ``SMILES_Warhead`` and therefore the only one
that can be split by warhead scaffold. Molecular glues come from the
``autotpdplus-mg`` config of ``ailab-bio/AutoTPDplus``.

A glue has no warhead, so its grouping column holds the canonical whole molecule.
That is the right unit for a single small molecule and keeps one code path for
both sources.

Notes:
    Labels follow the thresholds pinned in :mod:`tackai.fusion.data`: a degrader is
    active when DC50 < 100 nM (pDC50 > 7) *and* Dmax > 80%. ``activity`` keeps the
    asymmetry of the curated definition -- one endpoint alone can prove inactivity
    but never activity -- so a row with only a weak Dmax is a negative while a row
    with only a strong Dmax is unlabelled.
    Rows are never de-duplicated: one row is one assay measurement, and the same
    molecule legitimately appears in several biological contexts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tackai.fusion.data import DMAX_THR, PDC50_THR

# Task name -> estimator family. The two ``*_bin`` tasks threshold a regression
# endpoint, so they share its row count but are scored as classifiers.
TASK_TYPES: dict[str, str] = {
    'dmax': 'regression',
    'pdc50': 'regression',
    'activity': 'classification',
    'dmax_bin': 'classification',
    'pdc50_bin': 'classification',
}
TASKS: tuple[str, ...] = tuple(TASK_TYPES)

# Regression tasks also get classification metrics by thresholding both the
# observations and the predictions here, which is what makes a parity plot and a
# confusion matrix comparable for the same model.
TASK_THRESHOLDS: dict[str, float] = {'dmax': DMAX_THR, 'pdc50': PDC50_THR}

PROTAC_REPO = 'ailab-bio/TACK-Dataset'
PROTAC_CONFIG: str | None = None
GLUES_REPO = 'ailab-bio/AutoTPDplus'
GLUES_CONFIG = 'autotpdplus-mg'

# Hours assumed when neither endpoint records a treatment duration. Matches
# ``FusionData``'s own default so the two pipelines agree on the same row.
DEFAULT_ASSAY_TIME = 24.0

# Columns the predictor consumes, plus the grouping column. ``warhead`` is never a
# feature; it only forms cross-validation groups.
FEATURE_COLUMNS = ('smiles', 'e3', 'poi', 'cell', 'assay', 'time')
GROUP_COLUMN = 'warhead'

# Recruiter symbols are NOT case-folded, and must not be. The curation holds both
# 'CRBN' (2324 rows) and 'Crbn' (130), and 'VHL' alongside 'Vhl', which looks like a
# spelling inconsistency worth merging. It is not: nomenclature capitalises human
# symbols (HGNC) and title-cases rodent ones (MGI), so 'Crbn' is the mouse
# orthologue assayed in a mouse cell line. Folding the case would train one one-hot
# column across two species' ligases.

_SOURCE_COLUMNS = {
    'smiles': 'SMILES',
    'e3': 'Recruiter_Gene',
    'poi': 'Degradation_Target_Sequence',
    'cell': 'Cell_Line_STD_Accession',
    'assay': 'Assay',
}


def canonical_smiles(values: Sequence[Any]) -> list[str | None]:
    """Canonicalise SMILES, returning None for anything RDKit cannot parse.

    Canonicalising before grouping matters: two spellings of one molecule would
    otherwise form two scaffold groups and leak across folds.

    Args:
        values: Raw SMILES strings, possibly missing or malformed.

    Returns:
        One canonical SMILES per input, or None where parsing failed.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    out: list[str | None] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(value)
        out.append(Chem.MolToSmiles(mol) if mol is not None else None)
    return out


def exact_measurement_mask(raw: pd.DataFrame, endpoint: str) -> pd.Series:
    """Flag rows whose endpoint is a usable point measurement.

    Mirrors ``tackai.fusion.data.prepare_measurements`` under its ``'exact'``
    policy. A censored value is the trap here: ``DC50 > 10 nM`` read as a point
    measurement becomes pDC50 = 8.0 and so a *confident active*, when the
    experiment only established a lower bound. Roughly a fifth of the curated
    DC50 values carry such an operator, so ignoring them would corrupt
    ``pdc50``, ``pdc50_bin`` and ``activity`` alike.

    Args:
        raw: Curated measurement rows.
        endpoint: ``'DC50'`` or ``'Dmax'``.

    Returns:
        Boolean mask, True where the endpoint is finite, uncensored, not a
        nondegenerate range, and physically possible.
    """
    value = pd.to_numeric(raw[endpoint], errors='coerce')
    exact = np.isfinite(value)
    operator_column = f'{endpoint}_operator'
    if operator_column in raw.columns:
        operator = raw[operator_column].fillna('').astype(str).str.strip()
        exact &= operator.isin(('', '=', '=='))
    # Both spellings occur across curations: TACK-Dataset writes `_range_max`,
    # the legacy loader `_Range_Max`.
    for suffix in ('_Range_Min', '_Range_Max', '_range_min', '_range_max'):
        column = endpoint + suffix
        if column in raw.columns:
            bound = pd.to_numeric(raw[column], errors='coerce')
            exact &= bound.isna() | bound.eq(value)
    # DC50 needs a logarithm, so it must be strictly positive. A degradation
    # percentage outside 0-100 is unphysical; clipping it would manufacture a
    # confident `dmax = 1.0` out of a curation error.
    exact &= value.gt(0) if endpoint == 'DC50' else value.between(0, 100)
    return exact.fillna(False)


def derive_labels(raw: pd.DataFrame, policy: str = 'exact') -> pd.DataFrame:
    """Compute all five task labels from DC50 and Dmax columns.

    Args:
        raw: Frame with ``DC50`` in nM and ``Dmax`` in percent.
        policy: ``'exact'`` keeps only uncensored point measurements, matching
            ``tackai.fusion.data.prepare_measurements``. ``'legacy'`` reads every
            value as a point measurement, reproducing the notebook's behaviour;
            use it only to reproduce historical runs.

    Returns:
        A frame indexed like ``raw`` with columns ``dmax``, ``pdc50``,
        ``activity``, ``dmax_bin`` and ``pdc50_bin``. Unlabelled entries are NaN.

    Raises:
        KeyError: If ``DC50`` or ``Dmax`` is absent.
        ValueError: If ``policy`` is unknown.
    """
    if policy not in ('exact', 'legacy'):
        raise ValueError(f'Unknown measurement policy {policy!r}.')
    for column in ('DC50', 'Dmax'):
        if column not in raw.columns:
            raise KeyError(f'{column} is required to derive labels.')

    dc50 = pd.to_numeric(raw['DC50'], errors='coerce')
    dmax_pct = pd.to_numeric(raw['Dmax'], errors='coerce')
    if policy == 'exact':
        dc50 = dc50.where(exact_measurement_mask(raw, 'DC50'))
        dmax_pct = dmax_pct.where(exact_measurement_mask(raw, 'Dmax'))
    # Only strictly positive concentrations have a logarithm; zero and negative
    # entries are curation errors and become unlabelled rather than +/-inf.
    pdc50 = (9.0 - np.log10(dc50.where(dc50 > 0))).replace([np.inf, -np.inf], np.nan)
    dmax = (dmax_pct / 100.0).clip(lower=0.0, upper=1.0)

    has_p, has_d = pdc50.notna().to_numpy(), dmax.notna().to_numpy()
    p, d = pdc50.to_numpy(dtype=float), dmax.to_numpy(dtype=float)

    activity = np.full(len(raw), np.nan)
    both = has_p & has_d
    activity[both] = ((p[both] > PDC50_THR) & (d[both] > DMAX_THR)).astype(float)
    # A single endpoint below its threshold already rules the molecule inactive.
    # Above its threshold it proves nothing, because the other endpoint may fail.
    only_d = has_d & ~has_p
    activity[only_d] = np.where(d[only_d] <= DMAX_THR, 0.0, np.nan)
    only_p = has_p & ~has_d
    activity[only_p] = np.where(p[only_p] <= PDC50_THR, 0.0, np.nan)

    return pd.DataFrame({
        'dmax': dmax,
        'pdc50': pdc50,
        'activity': activity,
        'dmax_bin': np.where(has_d, (d > DMAX_THR).astype(float), np.nan),
        'pdc50_bin': np.where(has_p, (p > PDC50_THR).astype(float), np.nan),
    }, index=raw.index)


def assay_time(raw: pd.DataFrame, task: str) -> pd.Series:
    """Resolve treatment duration in hours for one task.

    Each task prefers the duration recorded beside its own endpoint and falls back
    to the other. ``activity`` depends on both endpoints, so it takes the longer
    of the two.

    Args:
        raw: Frame with ``Dmax_h`` and ``DC50_h``.
        task: One of :data:`TASKS`.

    Returns:
        Finite hours, with :data:`DEFAULT_ASSAY_TIME` where nothing was recorded.
    """
    # raw.get() on a missing column returns None, and pd.to_numeric(None) yields a
    # scalar with no .combine_first -- so build an all-NaN Series explicitly and let
    # the documented 24 h fallback actually apply.
    def hours(column: str) -> pd.Series:
        if column not in raw.columns:
            return pd.Series(np.nan, index=raw.index, dtype=float)
        return pd.to_numeric(raw[column], errors='coerce')

    dmax_h, dc50_h = hours('Dmax_h'), hours('DC50_h')
    if task == 'activity':
        times = pd.Series(np.fmax(dmax_h.to_numpy(dtype=float), dc50_h.to_numpy(dtype=float)),
                          index=raw.index)
    elif task in ('dmax', 'dmax_bin'):
        times = dmax_h.combine_first(dc50_h)
    else:
        times = dc50_h.combine_first(dmax_h)
    return times.replace([np.inf, -np.inf], np.nan).fillna(DEFAULT_ASSAY_TIME)


def build_frame(
    raw: pd.DataFrame,
    task: str,
    *,
    source: Literal['protac', 'glues'],
    policy: str = 'exact',
) -> pd.DataFrame:
    """Map a curated frame onto the predictor's input contract for one task.

    Args:
        raw: Curated measurement rows.
        task: One of :data:`TASKS`; selects the label and the duration column.
        source: ``'protac'`` requires ``SMILES_Warhead``; ``'glues'`` groups on the
            whole molecule, because a molecular glue has no warhead.
        policy: Measurement policy passed to :func:`derive_labels`.

    Returns:
        A frame carrying :data:`FEATURE_COLUMNS`, :data:`GROUP_COLUMN`, every task
        label for reporting, and ``row_index`` recording the source position.
        Rows lacking a parseable SMILES or this task's label are dropped.

    Raises:
        ValueError: If ``task`` is unknown, if a PROTAC frame has no
            ``SMILES_Warhead`` column, or if no row survives filtering.
    """
    if task not in TASK_TYPES:
        raise ValueError(f'Unknown task {task!r}; expected one of {TASKS}.')
    if source not in ('protac', 'glues'):
        raise ValueError("source must be 'protac' or 'glues'.")

    missing = [c for c in _SOURCE_COLUMNS.values() if c not in raw.columns]
    if missing:
        raise ValueError(f'Source frame is missing columns: {sorted(missing)}.')

    frame = pd.DataFrame(index=raw.index)
    frame['smiles'] = canonical_smiles(raw[_SOURCE_COLUMNS['smiles']].tolist())
    for key in ('e3', 'poi', 'cell', 'assay'):
        frame[key] = raw[_SOURCE_COLUMNS[key]].astype('object').where(
            raw[_SOURCE_COLUMNS[key]].notna(), '')
    frame['time'] = assay_time(raw, task).astype(float)

    if source == 'protac':
        # Refusing here is deliberate. The notebook read
        # ``df.get('SMILES_Warhead', df['SMILES'])``, which silently grouped whole
        # PROTACs: 87% of molecules became their own group and the "scaffold" split
        # was effectively random.
        if 'SMILES_Warhead' not in raw.columns:
            raise ValueError(
                'SMILES_Warhead is required to group PROTACs by warhead scaffold. '
                f'Load {PROTAC_REPO}, which carries it, rather than a curation that '
                'does not; never fall back to the whole molecule.')
        frame[GROUP_COLUMN] = canonical_smiles(raw['SMILES_Warhead'].tolist())
        # A handful of rows carry a SMILES but no parseable warhead. Group them by
        # their own molecule instead of discarding the measurement.
        frame[GROUP_COLUMN] = frame[GROUP_COLUMN].fillna(frame['smiles'])
    else:
        frame[GROUP_COLUMN] = frame['smiles']

    labels = derive_labels(raw, policy=policy)
    for name in TASKS:
        frame[name] = labels[name]

    frame['row_index'] = np.arange(len(raw))
    frame = frame.dropna(subset=['smiles', GROUP_COLUMN, task]).reset_index(drop=True)
    if frame.empty:
        raise ValueError(f'No {source} row carries both a valid SMILES and a {task} label.')
    return frame


def load_raw(
    repo_id: str,
    config: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    revision: str | None = None,
) -> pd.DataFrame:
    """Load one curated split from the Hub cache as a pandas frame.

    Args:
        repo_id: Dataset repository id.
        config: Dataset configuration name, or None for the default.
        cache_dir: Datasets cache; defaults to ``TACKAI_CACHE``.
        token: Hub token. ``ailab-bio/TACK-Dataset`` is private and needs one.
        revision: Optional dataset revision to pin.

    Returns:
        The ``train`` split as a frame.
    """
    from datasets import load_dataset

    args = (repo_id,) if config is None else (repo_id, config)
    dataset = load_dataset(*args, cache_dir=None if cache_dir is None else str(cache_dir),
                           token=token, revision=revision)
    return dataset['train'].to_pandas()


def load_frames(
    task: str,
    *,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    protac_revision: str | None = None,
    glues_revision: str | None = None,
    policy: str = 'exact',
) -> dict[str, pd.DataFrame]:
    """Load and prepare both sources for one task.

    Args:
        task: One of :data:`TASKS`.
        cache_dir: Datasets cache; defaults to ``TACKAI_CACHE``.
        token: Hub token for the private PROTAC curation.
        protac_revision: Optional revision pin for ``ailab-bio/TACK-Dataset``.
        glues_revision: Optional revision pin for ``ailab-bio/AutoTPDplus``.
        policy: Measurement policy; ``'exact'`` drops censored measurements.

    Returns:
        ``{'protac': frame, 'glues': frame}``, each ready for
        :meth:`tackai.fast.model.TACKPredictor.fit`.
    """
    import os

    cache_dir = cache_dir if cache_dir is not None else os.environ.get('TACKAI_CACHE')
    protac = build_frame(
        load_raw(PROTAC_REPO, PROTAC_CONFIG, cache_dir=cache_dir, token=token,
                 revision=protac_revision), task, source='protac', policy=policy)
    glues = build_frame(
        load_raw(GLUES_REPO, GLUES_CONFIG, cache_dir=cache_dir, token=token,
                 revision=glues_revision), task, source='glues', policy=policy)
    return {'protac': protac, 'glues': glues}


def describe_frames(frames: Mapping[str, pd.DataFrame], task: str) -> pd.DataFrame:
    """Summarise row counts and label balance for a report header.

    Args:
        frames: Mapping of source name to prepared frame.
        task: The task whose label to summarise.

    Returns:
        One row per source with counts, label statistics and group counts.
    """
    rows = []
    for name, frame in frames.items():
        y = frame[task].to_numpy(dtype=float)
        row: dict[str, Any] = {
            'source': name,
            'n_rows': len(frame),
            'n_molecules': frame['smiles'].nunique(),
            'n_groups': frame[GROUP_COLUMN].nunique(),
        }
        if TASK_TYPES[task] == 'classification':
            row['positive_rate'] = float(np.mean(y))
        else:
            row['label_mean'] = float(np.mean(y))
            row['label_std'] = float(np.std(y))
        rows.append(row)
    return pd.DataFrame(rows)
