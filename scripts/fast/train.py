#!/usr/bin/env python
"""Compare three estimator families per task, then publish the winner's ensemble.

One invocation handles one task, so a Slurm array element is the unit of work.
The run does four things:

1. Build one set of 5x5 warhead-scaffold folds and reuse it everywhere, which is
   what makes the PROTAC-only and PROTAC+GLUES populations comparable fold by
   fold. Generated splits depend on the row set, so adding glue rows would
   otherwise move every PROTAC to a different fold.
2. Cross-validate random forest, XGBoost and a Gaussian process on PROTAC, on
   GLUES, and on both combined, then rank them with ``autorank``.
3. Fit the winner's Caruana ensemble on warhead-disjoint train/selection/
   calibration splits and evaluate it on an untouched test split.
4. Verify the saved bundle predicts identically under an empty cache, then
   optionally push it.

Output folders, all under ``--output-dir``:

===========================  ====================================================
``<task>/``                  the three PROTAC-trained models on PROTAC folds
``<task>_glues/``            the three GLUES-trained models on GLUES folds
``<task>_protac_mg/``        combined vs PROTAC-only on PROTAC folds, and the
                             combined models against each other on both
``<task>_ensemble/``         the winner's saved Caruana + calibrated bundle
``<task>_ensemble_eval/``    that bundle's metrics on the held-out test split
===========================  ====================================================

Example:
    python scripts/fast/train.py --task dmax --output-dir outputs/fast_selection

Notes:
    ``OMP_NUM_THREADS`` must be set before this module imports numpy or xgboost,
    which the Slurm wrapper does. Pushing needs outbound network, so a compute
    node runs without ``--push-to-hub`` and the login node runs ``--push-only``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

# Must precede numpy/xgboost so their bundled libomp copies cannot both spin up.
os.environ.setdefault('OMP_NUM_THREADS', os.environ.get('SLURM_CPUS_PER_TASK', '1'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tackai.fast import evaluate as ev  # noqa: E402
from tackai.fast.data import (  # noqa: E402
    GROUP_COLUMN, TASK_TYPES, TASKS, describe_frames, load_frames,
)
from tackai.fast.estimators import (  # noqa: E402
    ESTIMATOR_LABELS, ESTIMATOR_NAMES, build_estimator, describe_estimators,
)
from tackai.fast.model import TACKPredictor  # noqa: E402

# Above float64 accumulation noise (~1e-13 over a few thousand terms) and far
# below any cache-dependent discrepancy, which changes a whole context block.
STANDALONE_TOLERANCE = 1e-9
DEFAULT_HUB_REPO = 'ailab-bio/TACK-Fast-Ensemble'


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

def scaffold_group_ids(smiles: Sequence[str]) -> np.ndarray:
    """Return one integer group id per row from generic Murcko scaffolds.

    Args:
        smiles: Grouping SMILES -- warheads for PROTACs, whole molecules for glues.

    Returns:
        Integer group ids aligned with the input.
    """
    from tackai.fusion.data import scaffold_groups

    labels, _ = scaffold_groups(list(smiles))
    if len(labels) != len(smiles):
        raise ValueError('Scaffold labels are misaligned with the rows.')
    ids, _ = pd.factorize(np.asarray(
        [v if pd.notna(v) else '__missing_scaffold__' for v in labels], dtype=object))
    return np.asarray(ids)


def build_folds(
    frame: pd.DataFrame,
    task: str,
    *,
    n_folds: int,
    n_repeats: int,
    seed: int,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Build repeated grouped folds, stratified on the label where possible.

    Uses ``StratifiedGroupKFold`` so each validation fold keeps a comparable label
    balance while no scaffold group spans the split. A continuous label is binned
    into quintiles first, purely to stratify.

    Args:
        frame: Prepared frame carrying the task label and the grouping column.
        task: Task name.
        n_folds: Folds per repeat.
        n_repeats: Independent shuffled repeats.
        seed: Base seed; repeat *r* uses ``seed + r``.

    Returns:
        ``(repeat, train_positions, validation_positions)`` over the frame's
        positional index, ready for :meth:`TACKPredictor.fit`.

    Raises:
        ValueError: If a scaffold group ends up in both sides of a split.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    groups = scaffold_group_ids(frame[GROUP_COLUMN])
    y = frame[task].to_numpy(dtype=float)
    if TASK_TYPES[task] == 'classification':
        strata = y.astype(int)
    else:
        # Quintiles give StratifiedGroupKFold something to balance without
        # imposing a threshold the task does not have.
        strata = pd.qcut(y, q=5, labels=False, duplicates='drop')
        strata = np.nan_to_num(np.asarray(strata, dtype=float), nan=-1).astype(int)

    folds: list[tuple[int, np.ndarray, np.ndarray]] = []
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                        random_state=seed + repeat)
        for train, valid in splitter.split(np.zeros(len(frame)), strata, groups):
            if np.intersect1d(groups[train], groups[valid]).size:
                raise ValueError(f'Scaffold leakage in repeat {repeat}.')
            folds.append((repeat, np.asarray(train), np.asarray(valid)))
    return folds


def disjoint_split(
    frame: pd.DataFrame,
    fractions: Mapping[str, float],
    *,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Partition a frame into scaffold-disjoint parts of roughly the given sizes.

    Whole scaffold groups are dealt to the parts in turn, largest group first, so
    no molecule family spans two parts and the parts stay close to their target
    sizes despite very unequal group sizes.

    Args:
        frame: Prepared frame carrying the grouping column.
        fractions: Part name to target share; must sum to about 1.
        seed: Shuffling seed.

    Returns:
        Part name to frame, each reindexed from zero.

    Raises:
        ValueError: If the fractions do not sum to one or a part comes out empty.
    """
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f'Fractions must sum to 1, got {sum(fractions.values())}.')
    groups = scaffold_group_ids(frame[GROUP_COLUMN])
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(groups, return_counts=True)
    # Shuffle first, then sort by descending size with a stable sort: equal-sized
    # groups keep the shuffled order, so the tie-break is random but reproducible.
    shuffled = rng.permutation(len(unique))
    unique, counts = unique[shuffled], counts[shuffled]
    largest_first = np.argsort(-counts, kind='stable')

    names = list(fractions)
    targets = {name: fractions[name] * len(frame) for name in names}
    assigned: dict[str, list[int]] = {name: [] for name in names}
    filled = {name: 0.0 for name in names}
    for index in largest_first:
        # Give the next group to whichever part is furthest below its target,
        # measured as a share of that target so small parts are not starved.
        name = min(names, key=lambda n: filled[n] / max(targets[n], 1e-9))
        assigned[name].append(unique[index])
        filled[name] += counts[index]
    parts = {}
    for name in names:
        part = frame[np.isin(groups, assigned[name])].reset_index(drop=True)
        if part.empty:
            raise ValueError(f'Split part {name!r} is empty; ask for fewer parts.')
        parts[name] = part
    return parts


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def _predictor(task: str, estimator: str, args: argparse.Namespace) -> TACKPredictor:
    """Build a predictor wrapping one estimator family for one task."""
    model = build_estimator(estimator, TASK_TYPES[task], n_jobs=args.n_jobs,
                            seed=args.seed, gp_kernel_mode=args.gp_kernel,
                            gp_max_kernel_rows=args.gp_kernel_rows)
    return TACKPredictor(
        fp_size=args.fp_size, radius=args.fp_radius, estimator=model,
        task_types={task: TASK_TYPES[task]}, n_jobs=args.n_jobs,
        cell_encoding=args.cell_encoding,
    )


def cross_validate(
    task: str,
    estimator: str,
    train_frame: pd.DataFrame,
    folds: Sequence[tuple[int, np.ndarray, np.ndarray]],
    *,
    args: argparse.Namespace,
    evaluation_frames: Mapping[str, pd.DataFrame] | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Fit one estimator over the supplied folds and score every evaluation set.

    Args:
        task: Task name.
        estimator: One of :data:`ESTIMATOR_NAMES`.
        train_frame: Rows the folds index into.
        folds: Explicit partitions from :func:`build_folds`.
        args: Parsed command-line options.
        evaluation_frames: Extra frames scored by each fold model in full, used
            for the PROTAC-to-GLUES transfer columns. Keyed by a label.
        log: Progress callback.

    Returns:
        ``fold_metrics`` (one row per fold and evaluation set), ``pooled``
        out-of-fold observations and predictions, and the fitted predictor.
    """
    started = perf_counter()
    model = _predictor(task, estimator, args)
    with warnings.catch_warnings():
        # The transductive-context warning is expected and reported in writing;
        # it would otherwise fire once per estimator per task.
        warnings.filterwarnings('ignore', category=UserWarning)
        model.fit(train_frame, task, folds=list(folds), random_seed=args.seed,
                  refit_transformers_per_fold=args.refit_transformers_per_fold,
                  verbose=0)
    log(f'    fitted {len(model.models_[task])} members in '
        f'{perf_counter() - started:.0f}s')

    y_all = train_frame[task].to_numpy(dtype=float)
    # fit() already predicted every validation fold and stored the result, so
    # reading oof_predictions avoids re-featurising the whole frame -- the
    # dominant cost here, since MolEncoder recomputes 216 descriptors per call.
    oof = model.training_results_['oof_predictions'][task]
    extra = {name: (model.transform(frame, context=False),
                    frame[task].to_numpy(dtype=float))
             for name, frame in (evaluation_frames or {}).items()}

    rows, pooled_true, pooled_pred = [], [], []
    for member, split in zip(model.models_[task], model.training_results_['splits']):
        repeat, fold = split['repeat'], split['fold']
        va = split['validation_indices']
        pred = oof[va, repeat]
        pooled_true.append(y_all[va])
        pooled_pred.append(pred)
        rows.append(dict(model=ESTIMATOR_LABELS[estimator], estimator=estimator,
                         repeat=repeat, fold=fold, evaluated_on='validation',
                         n_train=len(split['train_indices']), n_valid=len(va),
                         **ev.score(y_all[va], pred, task)))
        for name, (other_matrix, other_y) in extra.items():
            other_pred = model._model_predict(member, other_matrix, task)
            rows.append(dict(model=ESTIMATOR_LABELS[estimator], estimator=estimator,
                             repeat=repeat, fold=fold, evaluated_on=name,
                             n_train=len(split['train_indices']), n_valid=len(other_y),
                             **ev.score(other_y, other_pred, task)))
    return {
        'fold_metrics': pd.DataFrame(rows),
        'pooled': (np.concatenate(pooled_true), np.concatenate(pooled_pred)),
        'oof': oof,
        'model': model,
        'seconds': perf_counter() - started,
    }


def compare_estimators(
    task: str,
    train_frame: pd.DataFrame,
    folds: Sequence[tuple[int, np.ndarray, np.ndarray]],
    *,
    args: argparse.Namespace,
    evaluation_frames: Mapping[str, pd.DataFrame] | None = None,
    label: str = 'protac',
    log: Any = print,
) -> dict[str, Any]:
    """Cross-validate every estimator family over one training set.

    Args:
        task: Task name.
        train_frame: Training rows.
        folds: Shared explicit partitions.
        args: Parsed command-line options.
        evaluation_frames: Extra frames scored in full by every fold model.
        label: Name recorded in the ``training_set`` column.
        log: Progress callback.

    Returns:
        ``fold_metrics`` for every estimator, ``pooled`` predictions per
        estimator, and the fitted ``models``.
    """
    frames, pooled, models, oof = [], {}, {}, {}
    for estimator in args.estimators:
        log(f'  {label}/{estimator}: {len(train_frame):,} rows, '
            f'{len(folds)} folds')
        out = cross_validate(task, estimator, train_frame, folds, args=args,
                             evaluation_frames=evaluation_frames, log=log)
        metrics = out['fold_metrics']
        metrics['training_set'] = label
        frames.append(metrics)
        pooled[ESTIMATOR_LABELS[estimator]] = out['pooled']
        models[estimator] = out['model']
        oof[estimator] = out['oof']
    return {'fold_metrics': pd.concat(frames, ignore_index=True),
            'pooled': pooled, 'models': models, 'oof': oof}


def _validation_only(metrics: pd.DataFrame, evaluated_on: str = 'validation') -> pd.DataFrame:
    """Keep the rows scored on one evaluation set, dropping transfer rows."""
    return metrics[metrics['evaluated_on'] == evaluated_on].reset_index(drop=True)


def report_comparison(
    directory: Path,
    *,
    task: str,
    title: str,
    fold_metrics: pd.DataFrame,
    pooled: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    context: Mapping[str, Any],
    notes: Sequence[str],
    model_column: str = 'model',
    log: Any = print,
) -> str | None:
    """Rank, plot and write one comparison folder.

    Args:
        directory: Output folder.
        task: Task name.
        title: Report heading.
        fold_metrics: Long frame, one row per model and fold.
        pooled: Pooled out-of-fold predictions per model, for the plots.
        context: Provenance recorded as JSON.
        notes: Caveats appended to the report.
        model_column: Column naming the populations being ranked.
        log: Progress callback.

    Returns:
        The winning population's name, or None if ranking was impossible.
    """
    directory.mkdir(parents=True, exist_ok=True)
    ranking, best = None, None
    try:
        ranking = ev.rank_models(fold_metrics, task, model_column=model_column)
        best = ev.select_best(ranking)
        log(f'    {directory.name}: {ranking["decision"]} route, best = {best}')
        ev.plot_ranking(ranking, directory / 'ranking')
        ev.plot_fold_metric(fold_metrics, ranking['metric'], directory / 'fold_metric',
                            model_column=model_column)
    except ValueError as exc:
        log(f'    {directory.name}: ranking skipped -- {exc}')
    if pooled:
        if TASK_TYPES[task] == 'regression':
            ev.plot_parity(pooled, task, directory / 'parity',
                           metrics={k: ev.regression_metrics(*v) for k, v in pooled.items()})
        ev.plot_confusion(pooled, task, directory / 'confusion_matrix')
    ev.write_report(directory, task=task, title=title, fold_metrics=fold_metrics,
                    ranking=ranking, best=best, context=context, notes=notes)
    return best


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

def verify_standalone(bundle: Path, probe: pd.DataFrame, task: str) -> dict[str, Any]:
    """Check the bundle predicts identically with no cache and no network.

    A published bundle must carry its own cell vectors. The check runs in a
    subprocess with ``TACKAI_CACHE`` and ``HF_HOME`` pointed at empty directories
    and ``HF_HUB_OFFLINE=1``, because the failure mode is a module-level read of
    the real cache that an in-process environment patch would not catch.

    Args:
        bundle: Saved bundle directory.
        probe: Rows to predict.
        task: Task name.

    Returns:
        ``ok``, the ``max_abs_diff`` against the in-process prediction, and the
        subprocess ``stderr`` when it failed.
    """
    reference = TACKPredictor.from_pretrained(bundle).predict(
        probe, context=False)[task]
    with tempfile.TemporaryDirectory() as workspace:
        workspace = Path(workspace)
        probe_file = workspace / 'probe.parquet'
        probe.to_parquet(probe_file)
        out_file = workspace / 'out.npy'
        for name in ('cache', 'hf'):
            (workspace / name).mkdir()
        script = textwrap.dedent(f"""
            import numpy as np, pandas as pd
            from tackai.fast.model import TACKPredictor
            model = TACKPredictor.from_pretrained({str(bundle)!r})
            frame = pd.read_parquet({str(probe_file)!r})
            np.save({str(out_file)!r}, model.predict(frame, context=False)[{task!r}])
        """)
        environment = dict(os.environ,
                           TACKAI_CACHE=str(workspace / 'cache'),
                           HF_HOME=str(workspace / 'hf'),
                           HF_HUB_OFFLINE='1',
                           HF_DATASETS_OFFLINE='1',
                           OMP_NUM_THREADS='1')
        environment.pop('HF_TOKEN', None)
        done = subprocess.run([sys.executable, '-c', script], env=environment,
                              capture_output=True, text=True)
        if done.returncode != 0 or not out_file.exists():
            return {'ok': False, 'max_abs_diff': float('nan'),
                    'stderr': done.stderr[-2000:]}
        restored = np.load(out_file)
    difference = float(np.max(np.abs(np.asarray(reference) - restored)))
    # Not `== 0`. The subprocess runs single-threaded while the parent may use
    # every allocated core, and a Gaussian process predicts through a BLAS
    # matrix-vector product whose reduction order depends on the thread count, so
    # the last bits legitimately differ. The failure this guards against is a
    # context block silently re-read from the real TACKAI_CACHE instead of the
    # bundle, which moves a prediction by O(0.1), not by 1e-13.
    return {'ok': difference <= STANDALONE_TOLERANCE,
            'max_abs_diff': difference, 'stderr': ''}


def fit_ensemble(
    task: str,
    estimator: str,
    parts: Mapping[str, pd.DataFrame],
    *,
    args: argparse.Namespace,
    log: Any = print,
) -> dict[str, Any]:
    """Fit, select and calibrate the winning estimator's ensemble.

    Order is fit, then Caruana selection, then calibration: calling ``caruana``
    after ``calibrate`` would clear the calibration, because the weights it
    changes are what the calibration was fitted against.

    Args:
        task: Task name.
        estimator: Winning estimator name.
        parts: ``train``, ``selection``, ``calibration`` and ``test`` frames.
        args: Parsed command-line options.
        log: Progress callback.

    Returns:
        The fitted ``model``, the ``selection`` and ``calibration`` reports.
    """
    model = _predictor(task, estimator, args)
    folds = build_folds(parts['train'], task, n_folds=args.n_folds,
                        n_repeats=args.n_repeats, seed=args.seed)
    log(f'  ensemble fit: {len(parts["train"]):,} rows, {len(folds)} members')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning)
        model.fit(parts['train'], task, folds=folds, random_seed=args.seed, verbose=0)
        selection = model.caruana(parts['selection'], n_iterations=args.caruana_iterations)
        calibration = model.calibrate(parts['calibration'], strategy='auto')
    log(f'  caruana kept {int(selection["n_selected"].iloc[0])}/'
        f'{int(selection["n_models"].iloc[0])} members; '
        f'calibration = {calibration["strategy"].iloc[0]}')
    return {'model': model, 'selection': selection, 'calibration': calibration}


def evaluate_ensemble(
    model: TACKPredictor,
    task: str,
    test_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Score every ensemble output on the untouched test split.

    Args:
        model: Fitted, selected and calibrated predictor.
        task: Task name.
        test_frame: Held-out rows.

    Returns:
        ``metrics`` per output key and a ``predictions`` frame carrying them all.
    """
    outputs = model.predict(test_frame, context=False, return_members=True)[task]
    y = test_frame[task].to_numpy(dtype=float)
    rows = [dict(output=key, n_rows=int(np.isfinite(y).sum()), **ev.score(y, value, task))
            for key, value in outputs.items() if key not in ('std', 'weighted_std')]
    predictions = pd.DataFrame({'observed': y, **{k: np.asarray(v) for k, v in outputs.items()}})
    return {'metrics': pd.DataFrame(rows), 'predictions': predictions,
            'outputs': outputs}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_task(args: argparse.Namespace) -> dict[str, Any]:
    """Run the whole comparison and ensemble pipeline for one task."""
    task = args.task
    started = perf_counter()

    def log(message: str) -> None:
        print(f'[{task}] {message}', flush=True)

    output = Path(args.output_dir).expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)

    log('loading datasets')
    frames = load_frames(task, cache_dir=args.cache_dir, token=args.token or None,
                         protac_revision=args.protac_revision,
                         glues_revision=args.glues_revision,
                         policy=args.measurement_policy)
    protac, glues = frames['protac'], frames['glues']
    description = describe_frames(frames, task)
    log('\n' + description.to_string(index=False))

    provenance = dict(
        task=task, task_type=TASK_TYPES[task], estimators=list(args.estimators),
        n_folds=args.n_folds, n_repeats=args.n_repeats, seed=args.seed,
        fp_size=args.fp_size, fp_radius=args.fp_radius,
        gp_kernel=args.gp_kernel, gp_kernel_rows=args.gp_kernel_rows,
        cell_encoding=args.cell_encoding,
        measurement_policy=args.measurement_policy,
        refit_transformers_per_fold=args.refit_transformers_per_fold,
        rows={k: len(v) for k, v in frames.items()},
        hyperparameters=describe_estimators(TASK_TYPES[task], gp_kernel_mode=args.gp_kernel),
        dataset_description=description.to_dict(orient='records'),
    )
    shared_notes = [
        'Context transformers (POI TF-IDF, E3/assay one-hot, cell embedding) are '
        'fitted on the whole training frame before cross-validation, so context '
        'features are transductive; only the estimator is fold-local. This matches '
        'what the published bundle carries.',
        'PROTAC folds group by warhead Murcko scaffold; GLUES folds group by whole-'
        'molecule Murcko scaffold, because a molecular glue has no warhead.',
        f'Measurement policy {args.measurement_policy!r}. Under \'exact\' a censored '
        'endpoint (operator <, >, ~, or a nondegenerate reported range) and a '
        'physically impossible percentage are left unlabelled rather than read as '
        'point values, which removes roughly a quarter to a third of the rows but '
        'stops a lower bound such as "DC50 > 10 nM" becoming a confident active.',
        f'The Gaussian process kernel strategy is {args.gp_kernel!r}: with '
        "'tuned_subsample' its hyperparameters are fitted by marginal-likelihood "
        f'maximisation on at most {args.gp_kernel_rows} rows of each training fold '
        'and then frozen for the exact solve, so no validation row informs them.',
    ]

    log('building shared folds')
    protac_folds = build_folds(protac, task, n_folds=args.n_folds,
                               n_repeats=args.n_repeats, seed=args.seed)
    glues_folds = build_folds(glues, task, n_folds=args.n_folds,
                              n_repeats=args.n_repeats, seed=args.seed)

    results: dict[str, Any] = {}

    # --- 1. PROTAC-only, with GLUES transfer columns -----------------------
    log('comparing estimators on PROTAC')
    protac_run = compare_estimators(task, protac, protac_folds, args=args,
                                    evaluation_frames={'glues_transfer': glues},
                                    label='protac', log=log)
    best = report_comparison(
        output / task, task=task,
        title=f'{task}: estimator comparison on PROTAC (warhead-scaffold 5x5 CV)',
        fold_metrics=_validation_only(protac_run['fold_metrics']),
        pooled=protac_run['pooled'], context=provenance,
        notes=[*shared_notes,
               'metrics_folds.csv also carries evaluated_on="glues_transfer" rows: '
               'each PROTAC fold model scored on every GLUES row. Those are a '
               'transfer check, not part of the ranking.'],
        log=log)
    # Keep the transfer rows in the folder, outside the ranked table.
    protac_run['fold_metrics'].to_csv(output / task / 'metrics_folds_all.csv', index=False)
    results['protac'] = {'best': best, 'fold_metrics': protac_run['fold_metrics']}

    # --- 2. GLUES-only ----------------------------------------------------
    log('comparing estimators on GLUES')
    glues_run = compare_estimators(task, glues, glues_folds, args=args,
                                   label='glues', log=log)
    glues_best = report_comparison(
        output / f'{task}_glues', task=task,
        title=f'{task}: estimator comparison on GLUES (scaffold 5x5 CV)',
        fold_metrics=_validation_only(glues_run['fold_metrics']),
        pooled=glues_run['pooled'], context=provenance,
        notes=[*shared_notes,
               f'GLUES carries {len(glues):,} labelled rows, an order of magnitude '
               'fewer than PROTAC, so fold metrics are correspondingly noisier.'],
        log=log)
    results['glues'] = {'best': glues_best}

    # --- 3. PROTAC + GLUES ------------------------------------------------
    log('comparing estimators on PROTAC + GLUES')
    combined = pd.concat([protac.assign(source='protac'), glues.assign(source='glues')],
                         ignore_index=True)
    offset = len(protac)
    # Fold k of the combined run is fold k of PROTAC plus fold k of GLUES, so the
    # PROTAC validation rows are exactly those of the PROTAC-only run.
    if len(protac_folds) != len(glues_folds):
        raise ValueError('PROTAC and GLUES fold lists must align to pair the folds.')
    combined_folds = []
    for (repeat, p_train, p_valid), (g_repeat, g_train, g_valid) in zip(protac_folds,
                                                                       glues_folds):
        # Both lists are built repeat-major by build_folds, so position k holds the
        # same (repeat, fold) in each. Assert it: if that ever drifts, the PROTAC
        # validation rows would stop matching the PROTAC-only run and the paired
        # comparison in 3a would silently compare different folds.
        if repeat != g_repeat:
            raise ValueError('Fold lists are misaligned; the paired comparison would '
                             'compare different folds.')
        combined_folds.append((repeat,
                               np.concatenate([p_train, offset + g_train]),
                               np.concatenate([p_valid, offset + g_valid])))
    is_protac = (combined['source'] == 'protac').to_numpy()
    combined_run = compare_estimators(task, combined, combined_folds, args=args,
                                      label='protac_mg', log=log)

    # Re-score each combined fold model separately on its PROTAC and GLUES halves.
    # The stored out-of-fold predictions already cover both, so no refeaturisation.
    mg_rows = []
    y_all = combined[task].to_numpy(dtype=float)
    for estimator, model in combined_run['models'].items():
        oof = combined_run['oof'][estimator]
        for split in model.training_results_['splits']:
            va = split['validation_indices']
            pred = oof[va, split['repeat']]
            for part, mask in (('protac', is_protac[va]), ('glues', ~is_protac[va])):
                if mask.sum() < 2:
                    continue
                mg_rows.append(dict(
                    model=f'{ESTIMATOR_LABELS[estimator]} (PROTAC+GLUES)',
                    estimator=estimator, training_set='protac_mg',
                    repeat=split['repeat'], fold=split['fold'], evaluated_on=part,
                    n_train=len(split['train_indices']), n_valid=int(mask.sum()),
                    **ev.score(y_all[va][mask], pred[mask], task)))
    mg_metrics = pd.DataFrame(mg_rows)

    mg_directory = output / f'{task}_protac_mg'
    mg_directory.mkdir(parents=True, exist_ok=True)
    mg_metrics.to_csv(mg_directory / 'metrics_folds_all.csv', index=False)

    # 3a. combined vs PROTAC-only, both scored on the same PROTAC folds.
    protac_only = _validation_only(protac_run['fold_metrics']).copy()
    protac_only['model'] = protac_only['model'] + ' (PROTAC)'
    head_to_head = pd.concat([protac_only, _validation_only(mg_metrics, 'protac')],
                             ignore_index=True)
    report_comparison(
        mg_directory, task=task,
        title=f'{task}: PROTAC+GLUES training vs PROTAC-only, scored on PROTAC folds',
        fold_metrics=head_to_head, pooled=None, context=provenance,
        notes=[*shared_notes,
               'Both populations are scored on identical PROTAC validation folds: '
               'fold k of the combined run is fold k of PROTAC plus fold k of GLUES, '
               'so the 25 measurements are paired and autorank\'s repeated-measures '
               'assumption holds.',
               'metrics_folds_all.csv additionally holds every combined model scored '
               'on its GLUES validation half.'],
        log=log)

    # 3b. the combined models against each other, on each half.
    for part in ('protac', 'glues'):
        subset = _validation_only(mg_metrics, part)
        if subset.empty:
            continue
        report_comparison(
            mg_directory / f'combined_on_{part}', task=task,
            title=f'{task}: PROTAC+GLUES estimators compared on the {part.upper()} folds',
            fold_metrics=subset, pooled=None, context=provenance,
            notes=shared_notes, log=log)

    # --- 4. the winner's ensemble ----------------------------------------
    def write_summary(ensemble_estimator=None, standalone_ok=None):
        """Record provenance for the run, whether or not an ensemble was built.

        Always written: without it a run that failed late leaves no record of which
        revisions, hyperparameters and row counts produced the comparison folders.
        """
        (output / f'{task}_summary.json').write_text(json.dumps({
            'task': task, 'best_protac': best, 'best_glues': glues_best,
            'ensemble_estimator': ensemble_estimator,
            'standalone_ok': standalone_ok,
            'seconds': perf_counter() - started,
            'provenance': provenance,
        }, indent=2, default=str) + '\n')

    chosen = args.ensemble_estimator or best
    if chosen is None:
        log('no estimator selected; skipping the ensemble')
        write_summary()
        return results
    chosen_name = next((k for k, v in ESTIMATOR_LABELS.items() if v == chosen), chosen)
    log(f'building the ensemble for {chosen_name}')
    parts = disjoint_split(
        protac,
        {'train': args.train_frac, 'selection': args.selection_frac,
         'calibration': args.calibration_frac, 'test': args.test_frac},
        seed=args.seed)
    log('  split sizes: ' + ', '.join(f'{k}={len(v):,}' for k, v in parts.items()))
    ensemble = fit_ensemble(task, chosen_name, parts, args=args, log=log)
    model = ensemble['model']

    bundle = output / f'{task}_ensemble'
    model.save_pretrained(bundle)
    log(f'  saved bundle to {bundle}')

    probe = parts['test'].head(32)
    standalone = verify_standalone(bundle, probe, task)
    if standalone['ok']:
        log('  standalone check passed: identical predictions with an empty cache')
    else:
        log(f'  STANDALONE CHECK FAILED (max |diff| = {standalone["max_abs_diff"]})')
        if standalone['stderr']:
            log('  ' + standalone['stderr'].replace('\n', '\n  '))

    scored = evaluate_ensemble(model, task, parts['test'])
    eval_directory = output / f'{task}_ensemble_eval'
    eval_directory.mkdir(parents=True, exist_ok=True)
    # Keep the probe rows: --push-only re-runs the standalone check before
    # overwriting a Hub subfolder the reward servers load.
    probe.to_parquet(eval_directory / 'standalone_probe.parquet')
    scored['metrics'].to_csv(eval_directory / 'metrics_outputs.csv', index=False)
    scored['predictions'].to_csv(eval_directory / 'predictions.csv', index=False)
    ensemble['selection'].drop(columns=['loss_history'], errors='ignore').to_csv(
        eval_directory / 'caruana_selection.csv', index=False)
    ensemble['calibration'].to_csv(eval_directory / 'calibration.csv', index=False)

    pooled = {key: (parts['test'][task].to_numpy(dtype=float), np.asarray(value))
              for key, value in scored['outputs'].items()
              if key in ('raw', 'calibrated', 'median')}
    if TASK_TYPES[task] == 'regression':
        ev.plot_parity(pooled, task, eval_directory / 'parity',
                       metrics={k: ev.regression_metrics(*v) for k, v in pooled.items()})
    ev.plot_confusion(pooled, task, eval_directory / 'confusion_matrix')

    (eval_directory / 'report.md').write_text('\n'.join([
        f'# {task}: held-out evaluation of the {chosen} Caruana ensemble', '',
        f'Selected by the PROTAC comparison in `{task}/`. Splits are warhead-scaffold '
        'disjoint: ' + ', '.join(f'{k} = {len(v):,}' for k, v in parts.items()) + '.', '',
        f'Caruana kept {int(ensemble["selection"]["n_selected"].iloc[0])} of '
        f'{int(ensemble["selection"]["n_models"].iloc[0])} members. Calibration '
        f'strategy: `{ensemble["calibration"]["strategy"].iloc[0]}`.', '',
        'Standalone bundle check (empty TACKAI_CACHE, empty HF_HOME, offline): '
        + ('**passed**, predictions identical.' if standalone['ok']
           else f'**FAILED**, max abs diff {standalone["max_abs_diff"]}.'), '',
        '## Metrics per ensemble output', '',
        scored['metrics'].round(4).to_markdown(index=False), '',
        '`raw` is the Caruana-weighted pooled prediction, `calibrated` applies the '
        'fitted map, `mean`/`median` are unweighted across all members and '
        '`weighted_mean`/`weighted_median` use the selection weights. '
        '`weighted_mean` equals `raw` by construction.', '',
    ]))
    log(f'  wrote {eval_directory}')

    results['ensemble'] = {
        'estimator': chosen_name, 'bundle': str(bundle),
        'standalone': standalone, 'metrics': scored['metrics'],
    }
    write_summary(ensemble_estimator=chosen_name, standalone_ok=bool(standalone['ok']))
    log(f'done in {(perf_counter() - started) / 60:.1f} min')
    return results


def push_bundles(args: argparse.Namespace) -> None:
    """Upload each task's saved ensemble to its Hub subfolder.

    Runs on a login node: compute nodes have no reliable outbound network.
    Every bundle is re-verified standalone before it is uploaded.

    Args:
        args: Parsed command-line options; uses ``output_dir``, ``tasks``,
            ``push_to_hub`` and ``private``.
    """
    from huggingface_hub import HfApi

    output = Path(args.output_dir).expanduser().absolute()
    api = HfApi(token=args.token or None)
    api.create_repo(repo_id=args.push_to_hub, repo_type='model',
                    private=args.private, exist_ok=True)
    published, refused = [], []
    for task in args.tasks:
        bundle = output / f'{task}_ensemble'
        if not (bundle / 'state.pkl').is_file():
            print(f'[push] {task}: no bundle at {bundle}, skipping', flush=True)
            continue
        model = TACKPredictor.from_pretrained(bundle)

        # Re-verify here, not just at training time: this overwrites the subfolder
        # the reward servers load, so a bundle that secretly depends on this
        # machine's TACKAI_CACHE must not leave it. Probe rows come from the
        # bundle's own held-out predictions when available.
        probe = _push_probe(task, output / f'{task}_ensemble_eval'
                            / 'standalone_probe.parquet')
        check = verify_standalone(bundle, probe, task)
        if not check['ok']:
            refused.append(task)
            print(f'[push] {task}: REFUSED -- the saved bundle does not reproduce its '
                  f'predictions with an empty cache (max |diff| = {check["max_abs_diff"]}). '
                  'Publishing it would break every offline consumer.', flush=True)
            if check['stderr']:
                print('[push]   ' + check['stderr'].replace('\n', '\n[push]   '), flush=True)
            continue

        print(f'[push] {task}: {len(model.models_[task])} members -> '
              f'{args.push_to_hub}/{task}', flush=True)
        api.upload_folder(repo_id=args.push_to_hub, repo_type='model',
                          folder_path=str(bundle), path_in_repo=task,
                          commit_message=f'Upload fast {task} TACKPredictor ensemble')
        published.append(task)
    print(f'[push] published {published or "nothing"}', flush=True)
    if refused:
        raise SystemExit(f'Refused to publish {refused}: standalone verification failed.')


def _push_probe(task: str, probe_file: Path) -> pd.DataFrame:
    """Build rows for the pre-publish standalone check.

    Args:
        task: Task name.
        probe_file: ``standalone_probe.parquet``, written beside the bundle during
            training.

    Returns:
        Real held-out feature rows when the probe file survives, else a synthetic
        single row. The synthetic row still exercises the cache-free load path but
        covers fewer cell and assay keys, so the real rows are preferred.
    """
    if probe_file.is_file():
        return pd.read_parquet(probe_file)
    print(f'[push] {task}: no standalone_probe.parquet; falling back to a synthetic '
          'row, which covers fewer context keys', flush=True)
    return pd.DataFrame({'smiles': ['CCO'], 'cell': [''], 'poi': [''], 'e3': [''],
                         'assay': [''], 'time': [24.0], task: [np.nan]})


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=list(TASKS),
                        help='Task to run. Required unless --push-only.')
    parser.add_argument('--tasks', nargs='+', default=list(TASKS), choices=list(TASKS),
                        help='Tasks to publish with --push-only.')
    parser.add_argument('--output-dir', required=True,
                        help='Root for every output folder.')
    parser.add_argument('--estimators', nargs='+', default=list(ESTIMATOR_NAMES),
                        choices=list(ESTIMATOR_NAMES),
                        help='Estimator families to compare.')
    parser.add_argument('--n-folds', type=int, default=5, help='Folds per repeat.')
    parser.add_argument('--n-repeats', type=int, default=5, help='Independent CV repeats.')
    parser.add_argument('--seed', type=int, default=42, help='Base random seed.')
    parser.add_argument('--n-jobs', type=int,
                        default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')),
                        help='Worker threads for the tree models.')
    parser.add_argument('--fp-size', type=int, default=512, help='Morgan bits.')
    parser.add_argument('--fp-radius', type=int, default=2, help='Morgan radius.')
    parser.add_argument('--cell-encoding', default='auto',
                        choices=['auto', 'embedding', 'onehot'],
                        help="'auto' uses the cached cell embedding when present.")
    parser.add_argument('--gp-kernel', default='tuned_subsample',
                        choices=['tuned_subsample', 'tuned_full', 'fixed'],
                        help='Gaussian process kernel strategy; see tackai.fast.estimators.')
    parser.add_argument('--gp-kernel-rows', type=int, default=1500,
                        help='Rows used to tune the GP kernel per fold.')
    parser.add_argument('--refit-transformers-per-fold',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Additionally score every fold with fold-local context '
                             'transformers, to measure the transductive gap.')
    parser.add_argument('--caruana-iterations', type=int, default=100,
                        help='Greedy selection iterations.')
    parser.add_argument('--ensemble-estimator', default=None, choices=list(ESTIMATOR_NAMES),
                        help='Override the estimator chosen for the ensemble.')
    parser.add_argument('--train-frac', type=float, default=0.70)
    parser.add_argument('--selection-frac', type=float, default=0.10)
    parser.add_argument('--calibration-frac', type=float, default=0.10)
    parser.add_argument('--test-frac', type=float, default=0.10)
    parser.add_argument('--cache-dir', default=os.environ.get('TACKAI_CACHE'),
                        help='Datasets cache; defaults to TACKAI_CACHE.')
    parser.add_argument('--protac-revision', default=None,
                        help='Pin ailab-bio/TACK-Dataset to a revision.')
    parser.add_argument('--glues-revision', default=None,
                        help='Pin ailab-bio/AutoTPDplus to a revision.')
    parser.add_argument('--measurement-policy', choices=['exact', 'legacy'], default='exact',
                        help="'exact' (default, and what train_fast_models.py uses) keeps "
                             'only uncensored point measurements: a row recorded as '
                             '"DC50 > 10 nM" is a lower bound, and reading it as a point '
                             'value would make it a confident active. This drops 25-35%% of '
                             "rows. 'legacy' reads every value as a point measurement, "
                             'reproducing the notebook.')
    parser.add_argument('--push-to-hub', nargs='?', const=DEFAULT_HUB_REPO, default=None,
                        metavar='REPO_ID',
                        help=f'Publish the ensembles; defaults to {DEFAULT_HUB_REPO}.')
    parser.add_argument('--push-only', action='store_true',
                        help='Skip training and publish bundles already written.')
    parser.add_argument('--private', action=argparse.BooleanOptionalAction, default=True,
                        help='Create the Hub repository private.')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, load credentials and run."""
    args = build_parser().parse_args(argv)
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / '.env')
    except ImportError:
        pass
    args.token = os.environ.get('HF_TOKEN', '')

    if args.push_only:
        if not args.push_to_hub:
            args.push_to_hub = DEFAULT_HUB_REPO
        push_bundles(args)
        return 0
    if not args.task:
        build_parser().error('--task is required unless --push-only is given.')
    run_task(args)
    if args.push_to_hub:
        args.tasks = [args.task]
        push_bundles(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
