"""Metrics, statistical ranking, plots and reports for the fast model comparison.

Three groups of functions, deliberately kept apart so each is testable on its
own: :func:`score` turns predictions into metrics, :func:`rank_models` turns 25
fold measurements per model into a statistical verdict, and the ``plot_*`` and
``write_*`` functions turn both into files.

Notes:
    Regression tasks are scored twice. Once as regression, and once as
    classification after thresholding both observations and predictions at the
    task's activity cut -- 0.80 for Dmax, 7.0 for pDC50. The thresholded view is
    what makes a parity plot and a confusion matrix describe the same model, and
    it is the view a downstream triage decision actually uses.
    Ranking defers to ``autorank``, which tests normality with Shapiro-Wilk and
    homoscedasticity with Levene before choosing between repeated-measures ANOVA
    with Tukey HSD and Friedman with Nemenyi. Reimplementing that choice here
    would only risk disagreeing with the published protocol.
"""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss,
    matthews_corrcoef, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)

from tackai.fast.data import TASK_THRESHOLDS, TASK_TYPES
from tackai.fast.estimators import ESTIMATOR_LABELS

# The metric each task is ranked on. Higher is better for both, so autorank runs
# with order='descending' throughout and no metric needs sign flipping.
RANKING_METRIC: dict[str, str] = {'regression': 'r2', 'classification': 'roc_auc'}

#: Metrics reported but never used to select a model.
REGRESSION_METRICS = ('rmse', 'mae', 'r2', 'spearman')
CLASSIFICATION_METRICS = ('roc_auc', 'average_precision', 'log_loss', 'brier',
                          'accuracy', 'balanced_accuracy', 'mcc', 'precision',
                          'recall', 'f1')


def _finite_pair(y: Any, pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Align two arrays and drop positions where either is not finite."""
    y = np.asarray(y, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if y.shape != pred.shape:
        raise ValueError(f'Shape mismatch: labels {y.shape} vs predictions {pred.shape}.')
    keep = np.isfinite(y) & np.isfinite(pred)
    return y[keep], pred[keep]


def regression_metrics(y: Any, pred: Any) -> dict[str, float]:
    """Score a continuous prediction.

    Args:
        y: Observed values.
        pred: Predicted values.

    Returns:
        RMSE, MAE, R^2 and Spearman rho. R^2 and rho are NaN when the
        observations or the predictions are constant, where they are undefined
        rather than zero.
    """
    y, pred = _finite_pair(y, pred)
    if not len(y):
        return {k: np.nan for k in REGRESSION_METRICS}
    varies = len(y) > 1 and np.ptp(y) > 0
    return {
        'rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'mae': float(mean_absolute_error(y, pred)),
        'r2': float(r2_score(y, pred)) if varies else np.nan,
        'spearman': (float(spearmanr(y, pred).statistic)
                     if varies and np.ptp(pred) > 0 else np.nan),
    }


def classification_metrics(y: Any, prob: Any, *, threshold: float = 0.5) -> dict[str, float]:
    """Score a probability against binary labels.

    Args:
        y: Binary observations, 0 or 1.
        prob: Predicted probability of class 1.
        threshold: Decision threshold for the hard-label metrics.

    Returns:
        Ranking and calibration metrics. Threshold-free metrics are NaN when only
        one class is present, where they are undefined.
    """
    y, prob = _finite_pair(y, prob)
    if not len(y):
        return {k: np.nan for k in CLASSIFICATION_METRICS}
    y = y.astype(int)
    hard = (prob >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    clipped = np.clip(prob, 1e-12, 1 - 1e-12)
    return {
        'roc_auc': float(roc_auc_score(y, prob)) if both else np.nan,
        'average_precision': float(average_precision_score(y, prob)) if both else np.nan,
        'log_loss': float(log_loss(y, clipped, labels=[0, 1])),
        'brier': float(brier_score_loss(y, prob)),
        'accuracy': float(accuracy_score(y, hard)),
        'balanced_accuracy': float(balanced_accuracy_score(y, hard)) if both else np.nan,
        'mcc': float(matthews_corrcoef(y, hard)) if both else np.nan,
        'precision': float(precision_score(y, hard, zero_division=0)),
        'recall': float(recall_score(y, hard, zero_division=0)),
        'f1': float(f1_score(y, hard, zero_division=0)),
    }


def score(y: Any, pred: Any, task: str) -> dict[str, float]:
    """Score one task's predictions, adding the thresholded view for regression.

    Args:
        y: Observed labels.
        pred: Predictions -- continuous for regression, probability for
            classification.
        task: One of :data:`tackai.fast.data.TASKS`.

    Returns:
        Every metric for the task's own family. A regression task additionally
        carries the classification metrics of its thresholded predictions, each
        prefixed ``thr_``, so a single row describes both views.
    """
    if task not in TASK_TYPES:
        raise ValueError(f'Unknown task {task!r}.')
    if TASK_TYPES[task] == 'classification':
        return classification_metrics(y, pred)
    out = regression_metrics(y, pred)
    cut = TASK_THRESHOLDS[task]
    y_arr, pred_arr = _finite_pair(y, pred)
    # Thresholding the prediction gives a hard label, not a probability, so the
    # ranking metrics below are computed on a degenerate score. They are reported
    # for triage interpretation, never used for selection.
    thresholded = classification_metrics((y_arr > cut).astype(int),
                                         (pred_arr > cut).astype(float))
    out.update({f'thr_{k}': v for k, v in thresholded.items()})
    out['threshold'] = float(cut)
    return out


def rank_models(
    fold_metrics: pd.DataFrame,
    task: str,
    *,
    metric: str | None = None,
    model_column: str = 'model',
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Rank models over their shared folds with autorank.

    Args:
        fold_metrics: Long frame with one row per model and fold, carrying
            ``repeat``, ``fold``, ``model_column`` and the metric column.
        task: Task name, used to pick the default ranking metric.
        metric: Metric to rank on; defaults to R^2 or ROC-AUC by task family.
        model_column: Column naming the model.
        alpha: Family-wise significance level.

    Returns:
        ``metric``, the pivoted ``measurements`` frame, autorank's ``result``
        object, its printed ``report``, a tidy ``ranks`` frame, and ``best``.

    Raises:
        ValueError: If fewer than two models or two folds are present, or if any
            model is missing a fold the others have -- autorank needs complete,
            paired populations.
    """
    from autorank import autorank, create_report

    metric = metric or RANKING_METRIC[TASK_TYPES[task]]
    if metric not in fold_metrics.columns:
        raise ValueError(f'{metric!r} is not a column of the fold metrics.')
    wide = fold_metrics.pivot_table(index=['repeat', 'fold'], columns=model_column,
                                    values=metric, aggfunc='mean')
    if wide.shape[1] < 2:
        raise ValueError('Ranking needs at least two models.')
    if wide.shape[0] < 2:
        raise ValueError('Ranking needs at least two folds.')
    if wide.isna().to_numpy().any():
        missing = wide.columns[wide.isna().any()].tolist()
        raise ValueError(f'Models {missing} are missing folds the others have; autorank '
                         'requires paired measurements across identical folds.')

    # autorank prints its rank table from inside autorank() even with
    # verbose=False, and create_report() writes the prose to stdout as well.
    # Capture both: this runs 15 times per Slurm job and the log has to stay
    # readable. The text is written to autorank_report.txt instead.
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = autorank(wide, alpha=alpha, verbose=False, order='descending')
        create_report(result)
    ranks = (result.rankdf.reset_index().rename(columns={'index': model_column})
             if hasattr(result, 'rankdf') else pd.DataFrame())
    # autorank's rankdf is ordered worst-first under order='descending', so
    # rankdf.index[0] is the *worst* model. Never read the winner off position 0.
    pvalue = getattr(result, 'pvalue', None)
    return {
        'metric': metric,
        'measurements': wide,
        'result': result,
        'report': buffer.getvalue(),
        'ranks': ranks,
        'best': _best_by_mean_rank(ranks, wide, model_column),
        'omnibus': str(getattr(result, 'omnibus', '')),
        # `or np.nan` would turn an exact 0.0 -- the most significant result
        # possible -- into a printed "nan".
        'pvalue': float('nan') if pvalue is None else float(pvalue),
        'decision': ('parametric' if str(getattr(result, 'omnibus', '')) == 'anova'
                     else 'non-parametric'),
    }


def _best_by_mean_rank(
    ranks: pd.DataFrame,
    measurements: pd.DataFrame,
    model_column: str,
) -> str:
    """Return the lowest-mean-rank model, breaking ties on the mean metric.

    Both ranking metrics are higher-is-better, so the tie-break sorts descending.

    Args:
        ranks: autorank's rank table, reset to a column.
        measurements: Folds-by-models metric matrix.
        model_column: Column naming the model.

    Returns:
        The winning model's name.
    """
    if ranks is None or ranks.empty or 'meanrank' not in ranks.columns:
        return str(measurements.mean().idxmax())
    frame = ranks.copy()
    frame['_mean_metric'] = frame[model_column].map(measurements.mean())
    frame = frame.sort_values(['meanrank', '_mean_metric'], ascending=[True, False])
    return str(frame.iloc[0][model_column])


# When the statistics cannot separate two models they are interchangeable on
# accuracy, so the choice falls to cost. XGBoost trains and scores fastest of the
# three families, which matters because this model is called once per RL step.
PREFERRED_MODEL = ESTIMATOR_LABELS['xgboost']


def _equivalence_scale(ranking: Mapping[str, Any]) -> tuple[pd.Series, float]:
    """autorank's own yardstick for "indistinguishable": (statistic, tolerance).

    Mirrors ``autorank._util.get_sorted_rank_groups``, which is what produces the
    "no significant differences within the following groups" sentence in the
    report. On the non-parametric route that is the mean rank against the
    critical difference; on the parametric route it is the *mean metric* against
    half the width of Tukey's simultaneous confidence interval -- not a plain
    ``pairwise_tukeyhsd``, which ignores the fold pairing the repeated-measures
    design depends on and so finds far fewer differences than autorank reports.

    Args:
        ranking: The mapping returned by :func:`rank_models`.

    Returns:
        The per-model statistic and the tolerance within which two models are
        considered the same.

    Raises:
        ValueError: If the rank table carries neither yardstick.
    """
    ranks = ranking['ranks']
    column = ranks.columns[0]
    cd = getattr(ranking.get('result'), 'cd', None)
    if cd is not None and np.isfinite(float(cd)):
        return ranks.set_index(column)['meanrank'].astype(float), float(cd)
    if {'ci_lower', 'ci_upper', 'mean'}.issubset(ranks.columns):
        halfwidth = (float(ranks['ci_upper'].iloc[0])
                     - float(ranks['ci_lower'].iloc[0])) / 2
        return ranks.set_index(column)['mean'].astype(float), halfwidth
    raise ValueError('The rank table carries neither a critical difference nor '
                     'confidence intervals, so equivalence cannot be decided.')


def equivalent_models(ranking: Mapping[str, Any], model: str) -> set[str]:
    """The models this comparison cannot statistically separate from `model`.

    Follows autorank's own decision path: the omnibus test first, then the same
    yardstick its report quotes, so the selection and the prose in
    ``autorank_report.txt`` can never disagree.

    Args:
        ranking: The mapping returned by :func:`rank_models`.
        model: The model to compare the rest against.

    Returns:
        Names indistinguishable from `model`, including `model` itself; every
        name when the omnibus test does not reject.
    """
    measurements = ranking['measurements']
    names = {str(c) for c in measurements.columns}
    if model not in names:
        return set()
    alpha = float(getattr(ranking.get('result'), 'alpha', 0.05) or 0.05)
    pvalue = ranking.get('pvalue', float('nan'))
    # The omnibus test did not reject: no pair is separable, so all are equivalent.
    if not np.isfinite(pvalue) or pvalue >= alpha:
        return names
    ranks = ranking.get('ranks')
    if ranks is None or ranks.empty:
        return {model}
    try:
        statistic, tolerance = _equivalence_scale(ranking)
    except ValueError:
        return {model}
    if model not in statistic.index:
        return {model}
    reference = float(statistic[model])
    # `<=`, matching autorank, so a model exactly one tolerance away is grouped.
    return {str(name) for name, value in statistic.items()
            if abs(float(value) - reference) <= tolerance}


def select_best(ranking: Mapping[str, Any], prefer: str | None = PREFERRED_MODEL) -> str:
    """Pick the winner, preferring the cheaper model when none is separable.

    Lowest mean rank wins outright, except that a `prefer` population the
    statistics cannot distinguish from it is taken instead: two models with
    indistinguishable accuracy are not equally good to serve.

    Args:
        ranking: The mapping returned by :func:`rank_models`.
        prefer: Model name, or the prefix of one, chosen whenever it ties with
            the top. None restores pure mean-rank selection.

    Returns:
        The winning model's name.
    """
    ranks = ranking['ranks']
    name_column = ranks.columns[0] if ranks is not None and not ranks.empty else 'model'
    top = _best_by_mean_rank(ranks, ranking['measurements'], name_column)
    if not prefer or top.startswith(prefer):
        return top
    tied = equivalent_models(ranking, top)
    # A head-to-head comparison runs each family twice ("XGBoost (PROTAC)" and
    # "XGBoost (PROTAC+GLUES)"), so match on prefix and rank among the matches
    # rather than taking whichever column happens to come first.
    candidates = sorted(name for name in tied if str(name).startswith(prefer))
    if not candidates:
        return top
    if ranks is None or ranks.empty:
        return candidates[0]
    among = ranks[ranks[name_column].isin(candidates)]
    if among.empty:
        return candidates[0]
    return _best_by_mean_rank(among, ranking['measurements'][candidates], name_column)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _style():
    """Apply the shared publication style and return the module."""
    from tackai import pubstyle

    pubstyle.apply_style()
    return pubstyle


def _sequential_blue(ps):
    """Build a white-to-blue sequential map from the palette's data blue.

    The palette ships one diverging map, which is reserved for effect sizes. A
    confusion matrix encodes a share in [0, 1], so it needs a sequential ramp
    built from a data color.

    Args:
        ps: The ``pubstyle`` module.

    Returns:
        A matplotlib colormap.
    """
    import matplotlib.colors as mcolors

    return mcolors.LinearSegmentedColormap.from_list(
        'tack_blue', ['#FFFFFF', ps.PALETTE['blue']])


def plot_parity(
    predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    task: str,
    path: str | Path,
    *,
    metrics: Mapping[str, Mapping[str, float]] | None = None,
) -> list[Path]:
    """Write one parity panel per model: measured on x, predicted on y.

    Deliberately *not* styled with :mod:`tackai.pubstyle`. That style sizes a
    figure to a paper's text width while keeping paper font sizes, so at three
    panels across each axes ends up a few centimetres wide with its title running
    into the neighbouring panel's y-axis label and only two tick marks per axis.
    These plots are read on screen while choosing a model, so they are sized for
    that instead.

    Args:
        predictions: Model name to ``(observed, predicted)`` pooled over folds.
        task: Regression task name; its activity threshold is drawn as a rule.
        path: Output path without extension.
        metrics: Optional per-model metrics printed in each panel.

    Returns:
        The paths written, one per format.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    names = list(predictions)
    cut = TASK_THRESHOLDS.get(task)
    # Start from matplotlib's defaults rather than whatever a previous
    # pubstyle.apply_style() left in the global rcParams: the styles are global,
    # so panel sizing would otherwise depend on which plot ran first. `backend`
    # is dropped because resetting it mid-process can tear down the canvas.
    defaults = {k: v for k, v in mpl.rcParamsDefault.items() if k != 'backend'}
    with mpl.rc_context(defaults):
        fig, axes = plt.subplots(
            1, len(names), figsize=(4.0 * len(names) + 0.6, 4.3),
            layout='constrained', squeeze=False)
        for index, (ax, name) in enumerate(zip(axes[0], names)):
            y, pred = _finite_pair(*predictions[name])
            ax.scatter(y, pred, s=10, alpha=0.35, color='#4B9ECE',
                       linewidths=0, rasterized=True)
            if len(y):
                low = float(min(y.min(), pred.min()))
                high = float(max(y.max(), pred.max()))
                pad = 0.03 * ((high - low) or 1.0)
                lim = (low - pad, high + pad)
                ax.plot(lim, lim, '--', lw=1.2, color='0.3', zorder=3)
                ax.set_xlim(lim)
                ax.set_ylim(lim)
            if cut is not None:
                ax.axhline(cut, color='0.55', ls=':', lw=1.1, zorder=2)
                ax.axvline(cut, color='0.55', ls=':', lw=1.1, zorder=2)
            if metrics and name in metrics:
                m = metrics[name]
                ax.text(0.04, 0.96,
                        f"$R^2$ = {m.get('r2', float('nan')):.3f}\n"
                        f"RMSE = {m.get('rmse', float('nan')):.3f}\n"
                        f"MAE = {m.get('mae', float('nan')):.3f}",
                        transform=ax.transAxes, va='top', ha='left', fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                                  alpha=0.85, edgecolor='0.7', linewidth=0.8))
            ax.set_title(name, fontsize=12)
            ax.set_xlabel(f'Measured {task}', fontsize=11)
            # One y label for the row: repeating it is what collided with the
            # neighbouring panel's title.
            if index == 0:
                ax.set_ylabel(f'Predicted {task}', fontsize=11)
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_box_aspect(1)
        stem = Path(path).with_suffix('')
        written = []
        for suffix in ('.png', '.pdf'):
            target = stem.with_suffix(suffix)
            # bbox_inches='tight': constrained layout reserves room between axes
            # but still lets the top title sit on the canvas edge, where it is
            # clipped in the saved file even though it looks fine on screen.
            fig.savefig(target, dpi=200, bbox_inches='tight')
            written.append(target)
        plt.close(fig)
    return written


def plot_confusion(
    predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    task: str,
    path: str | Path,
    *,
    threshold: float | None = None,
) -> list[Path]:
    """Write a row of row-normalised confusion matrices, one per model.

    Args:
        predictions: Model name to ``(observed, predicted)`` pooled over folds.
            For a regression task both sides are thresholded first.
        task: Task name.
        path: Output path without extension.
        threshold: Decision threshold; defaults to the task's activity cut for
            regression and 0.5 for classification.

    Returns:
        The paths written, one per vector/raster format.
    """
    import matplotlib.pyplot as plt

    ps = _style()
    cut = threshold if threshold is not None else TASK_THRESHOLDS.get(task, 0.5)
    names = list(predictions)
    fig, axes = plt.subplots(1, len(names), figsize=ps.set_size(subplots=(1, len(names))),
                             layout='constrained', squeeze=False)
    for ax, name in zip(axes[0], names):
        y, pred = _finite_pair(*predictions[name])
        if TASK_TYPES[task] == 'classification':
            true_label, pred_label = y.astype(int), (pred >= cut).astype(int)
        else:
            true_label, pred_label = (y > cut).astype(int), (pred > cut).astype(int)
        matrix = confusion_matrix(true_label, pred_label, labels=[0, 1])
        totals = matrix.sum(axis=1, keepdims=True)
        shares = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float),
                           where=totals > 0)
        # A true sequential white-to-blue ramp. The reserved diverging map would
        # paint a perfect 1.00 cell in STATS['worse'] purple, and the reserved
        # colors must never encode data.
        ax.imshow(shares, cmap=_sequential_blue(ps), vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                # White text on the dark end of the ramp, dark text on the light end.
                ax.text(j, i, f'{shares[i, j]:.2f}\n({matrix[i, j]:,})',
                        ha='center', va='center', fontsize=8,
                        color='white' if shares[i, j] > 0.6 else 'black')
        ax.set_xticks([0, 1], ['inactive', 'active'])
        ax.set_yticks([0, 1], ['inactive', 'active'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Measured')
        ax.set_title(name)
        ax.grid(False)
        ax.set_box_aspect(1)
    return ps.save_figure(fig, str(Path(path).with_suffix('')))


def plot_fold_metric(
    fold_metrics: pd.DataFrame,
    metric: str,
    path: str | Path,
    *,
    model_column: str = 'model',
    higher_is_better: bool | None = None,
) -> list[Path]:
    """Write grouped boxes of one metric across folds, one box per model.

    Args:
        fold_metrics: Long frame with ``model_column`` and ``metric`` columns.
        metric: Metric to plot.
        path: Output path without extension.
        model_column: Column naming the model.
        higher_is_better: Direction of the metric. None infers it from the name,
            so ``rmse``/``mae``/``log_loss``/``brier`` are treated as
            lower-is-better. Getting this wrong paints the worst model green.

    Returns:
        The paths written, one per vector/raster format.
    """
    import matplotlib.pyplot as plt

    ps = _style()
    if higher_is_better is None:
        higher_is_better = not any(
            metric.endswith(suffix) or metric == suffix
            for suffix in ('rmse', 'mae', 'log_loss', 'brier'))
    fig, ax = plt.subplots(figsize=ps.set_size(fraction=0.6), layout='constrained')
    # Sort so the winner is last, which is where the green box goes.
    order = (fold_metrics.groupby(model_column)[metric].mean()
             .sort_values(ascending=higher_is_better).index.tolist())
    data = [fold_metrics.loc[fold_metrics[model_column] == name, metric].dropna().to_numpy()
            for name in order]
    boxes = ax.boxplot(data, tick_labels=order, patch_artist=True,
                       flierprops={'marker': '.', 'markersize': 3, 'alpha': 0.3},
                       medianprops={'color': 'black'})
    # Best mean last in `order`, so green lands on the winner.
    colors = [ps.STATS['nonsignificant']] * (len(order) - 1) + [ps.STATS['better']]
    for patch, color in zip(boxes['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('white')
    ax.set_ylabel(metric)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=20)
    return ps.save_figure(fig, str(Path(path).with_suffix('')))


def plot_ranking(ranking: Mapping[str, Any], path: str | Path) -> list[Path] | None:
    """Write autorank's critical-difference or confidence-interval diagram.

    Args:
        ranking: The mapping returned by :func:`rank_models`.
        path: Output path without extension.

    Returns:
        The paths written, or None when autorank cannot draw this result -- a
        two-model comparison has no diagram, which is not an error.
    """
    import matplotlib.pyplot as plt
    from autorank import plot_stats

    ps = _style()
    fig, ax = plt.subplots(figsize=ps.set_size(fraction=0.7), layout='constrained')
    try:
        plot_stats(ranking['result'], allow_insignificant=True, ax=ax)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        plt.close(fig)
        print(f'[evaluate] autorank produced no diagram: {exc}', flush=True)
        return None
    return ps.save_figure(fig, str(Path(path).with_suffix('')))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def summarise(
    fold_metrics: pd.DataFrame,
    *,
    model_column: str = 'model',
) -> pd.DataFrame:
    """Aggregate fold metrics to mean, standard deviation and count per model.

    Args:
        fold_metrics: Long frame with one row per model and fold.
        model_column: Column naming the model.

    Returns:
        A frame indexed by model with a column per metric and statistic.
    """
    ignore = {model_column, 'repeat', 'fold', 'n_train', 'n_valid', 'task',
              'training_set', 'evaluated_on', 'threshold'}
    metrics = [c for c in fold_metrics.columns
               if c not in ignore and pd.api.types.is_numeric_dtype(fold_metrics[c])]
    return fold_metrics.groupby(model_column)[metrics].agg(['mean', 'std', 'count'])


def format_summary(
    fold_metrics: pd.DataFrame,
    *,
    model_column: str = 'model',
    highlight: str | None = None,
) -> pd.DataFrame:
    """Render the fold aggregate as a readable metric-by-model table.

    :func:`summarise` returns the MultiIndex frame that `metrics_summary.csv`
    wants, but it is unreadable as Markdown: 14 metrics x 3 statistics is 42
    columns rendered as ``('rmse', 'mean')`` tuples on a single line. One row per
    metric and one column per model, with the spread folded into the cell, fits
    the page and is the comparison a reader actually makes.

    Args:
        fold_metrics: Long frame with one row per model and fold.
        model_column: Column naming the model.
        highlight: Metric the ranking used, emboldened if present.

    Returns:
        A frame with a ``metric`` column and one column per model, each cell
        ``mean ± std`` (or ``mean`` alone when a single fold gives no spread).
    """
    summary = summarise(fold_metrics, model_column=model_column)
    rows = []
    for metric in summary.columns.get_level_values(0).unique():
        row = {'metric': f'**{metric}**' if metric == highlight else metric}
        for model in summary.index:
            mean = summary.loc[model, (metric, 'mean')]
            std = summary.loc[model, (metric, 'std')]
            row[str(model)] = (
                'n/a' if not np.isfinite(mean)
                else f'{mean:.3f} ± {std:.3f}' if np.isfinite(std)
                else f'{mean:.3f}')
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    directory: str | Path,
    *,
    task: str,
    title: str,
    fold_metrics: pd.DataFrame,
    ranking: Mapping[str, Any] | None,
    best: str | None,
    context: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
) -> Path:
    """Write the metrics tables, the autorank report and a Markdown summary.

    Args:
        directory: Output folder; created if absent.
        task: Task name.
        title: Human-readable heading.
        fold_metrics: Long frame with one row per model and fold.
        ranking: The mapping returned by :func:`rank_models`, or None.
        best: Winning model name, or None.
        context: Extra provenance recorded verbatim as JSON.
        notes: Caveats appended to the report, one bullet each.

    Returns:
        The written ``report.md`` path.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(out / 'metrics_folds.csv', index=False)
    summary = summarise(fold_metrics)
    summary.to_csv(out / 'metrics_summary.csv')
    if context is not None:
        (out / 'context.json').write_text(json.dumps(dict(context), indent=2, default=str) + '\n')

    lines = [f'# {title}', '',
             f'Task: `{task}` ({TASK_TYPES[task]})', '']
    if ranking is not None:
        (out / 'autorank_report.txt').write_text(ranking['report'])
        ranking['measurements'].to_csv(out / 'autorank_measurements.csv')
        if not ranking['ranks'].empty:
            ranking['ranks'].to_csv(out / 'autorank_ranks.csv', index=False)
        lines += [
            '## Statistical comparison', '',
            f"Ranked on `{ranking['metric']}` over "
            f"{len(ranking['measurements'])} paired folds, higher is better.",
            f"autorank chose the **{ranking['decision']}** route "
            f"(omnibus `{ranking['omnibus']}`, p = {ranking['pvalue']:.3g}) after testing "
            'normality with Shapiro-Wilk and homoscedasticity with Levene.', '',
            '```', ranking['report'].strip(), '```', '',
        ]
        if not ranking['ranks'].empty:
            lines += ['### Mean ranks', '',
                      ranking['ranks'].to_markdown(index=False), '']
    if best is not None:
        lines += [f'**Selected model: {best}**', '']
    folds = int(fold_metrics.groupby('model').size().max()) if len(fold_metrics) else 0
    highlight = ranking['metric'] if ranking is not None else None
    lines += ['## Fold metric summary', '',
              f'Mean ± standard deviation over {folds} folds. '
              + (f'`{highlight}` is the metric the ranking used.' if highlight
                 else 'No ranking was run, so no metric is marked.'), '',
              format_summary(fold_metrics, highlight=highlight).to_markdown(index=False),
              '',
              'Every metric, per fold, is in `metrics_folds.csv`; the full '
              'mean/std/count table is in `metrics_summary.csv`.', '']
    if notes:
        lines += ['## Notes', ''] + [f'- {note}' for note in notes] + ['']
    report = out / 'report.md'
    report.write_text('\n'.join(lines))
    return report
