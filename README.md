<h1 align="center">TACK</h1>

<h4 align="center"><i>A statistical evaluation of degradation activity on a novel TArgeting Chimeras Knowledge dataset</i></h4>

<p align="center">
  <img src="misc/tack.drawio.png" alt="Overview of the TACK dataset and training pipeline" width="80%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.19579"><img src="https://img.shields.io/badge/Paper-KDD%202026-blue" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/ailab-bio/TACK"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow" alt="Dataset"></a>
  <a href="https://huggingface.co/ailab-bio/TACK-Fast-Ensemble"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Models-red" alt="Models"></a>
  <a href="https://zenodo.org/records/15691822"><img src="https://img.shields.io/badge/Extras-Zenodo-green" alt="Extras"></a>
  <a href="https://ribesstefano.github.io/publication/2026-05-19-TACK"><img src="https://img.shields.io/badge/Docs-mkdocs-informational" alt="Docs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow" alt="License"></a>
  <!-- Add Colab banner -->
  <a href="https://colab.research.google.com/github/ribesstefano/TACK/blob/main/notebooks/fast_TACK_models_tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

TACK predicts PROTAC-induced protein degradation — Dmax, DC50 and binary activity — from a
molecule plus its experimental context: target protein, E3 ligase, cell line, assay and
treatment time. The repository ships the curated dataset, its curation pipeline, and two sets
of pre-trained models.

## Quick start

The **fast surrogates** are the default way to run TACK: one `TACKPredictor` bundle per
task, pooling an ensemble of cross-validation fold models over a molecular + context design
matrix. CPU only, no `torch`, milliseconds per molecule, and molecules are featurised on the
fly so unseen compounds can be scored.

A bundle is self-contained — it carries its own fitted context transformers *and* its own
cell-line embedding table — so scoring needs no `TACKAI_CACHE`, no separate context
repository and no Hugging Face token.

```bash
git clone https://github.com/ribesstefano/TACK.git && cd TACK
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

```python
from tackai.fast.model import TACKPredictor

model = TACKPredictor.from_pretrained("ailab-bio/TACK-Fast-Ensemble", subfolder="dmax")

model.predict(
    ["N#Cc1cccc(-c2ccc(=O)n(Cc3cccc(-c4ncc(OCC5CCN(CCCCC(=O)Nc6cccc7c6C(=O)N(C6CCC(=O)NC6=O)C7=O)CC5)cn4)c3)n2)c1"],
    context={
        "poi": "MSAESGPGTRLRNLPVMGDGLETSQMSTTQAQAQ...",  # target, FULL sequence
        "e3": "CRBN",        # recruiter GENE SYMBOL, not a sequence; case-sensitive
        "cell": "CVCL_0030",  # Cellosaurus accession; must be in model.cell_embeddings
        "assay": "western blot",
        "time": 24.0,         # hours
    },
    return_members=True,
)
# {'dmax': {'raw': ..., 'calibrated': ..., 'mean': ..., 'median': ..., 'std': ...,
#           'weighted_mean': ..., 'weighted_median': ..., 'weighted_std': ...}}
```

| Task | `subfolder` | Type | Meaning |
|---|---|---|---|
| Max degradation | `dmax` | regression | Dmax as a fraction ∈ [0, 1] |
| Potency | `pdc50` | regression | −log₁₀(DC50 / M); 9.0 = 1 nM |
| Activity | `activity` | classification | P(Dmax > 80% **and** DC50 < 100 nM) |
| Degradation reached | `dmax_bin` | classification | P(Dmax > 80%) |
| Potency reached | `pdc50_bin` | classification | P(DC50 < 100 nM) |

**Every task returns the same eight keys**, so no key has to be special-cased per task:
`calibrated` is the recommended point prediction, `raw` the pooled prediction before
calibration, `mean`/`median`/`std` are unweighted over every stored member, and the
`weighted_*` trio uses the selection weights (`raw` and `weighted_mean` coincide by
construction). Drop `return_members=True` to get just the calibrated array per task.

Each molecule is scored by one request, not one per molecule: pass the whole population and
a shared `context`, and the context blocks are encoded once and reused.

**Tutorial:** [`notebooks/fast_TACK_models_tutorial.ipynb`](notebooks/fast_TACK_models_tutorial.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ribesstefano/TACK/blob/main/notebooks/fast_TACK_models_tutorial.ipynb)

### Scoring from another environment

`tack serve` hosts the bundles over HTTP, so a client that pins its own `torch`/`rdkit` —
REINVENT4, for instance — can score molecules without co-installing `tackai`:

```bash
tack serve --repo-id ailab-bio/TACK-Fast-Ensemble \
    --context reinvent/example_context.json --port 8777   # all five tasks
```

`/health`, `/info`, `/predict`, `/predict/records` and `/docs`. One process, one model,
requests serialised — **scale with batch size, not concurrency**. An unparseable SMILES
comes back as `null` in place, so a response stays aligned with the population that produced
it. The bind stays on `127.0.0.1` because there is no authentication. See
[`reinvent/README.md`](reinvent/README.md) for the worked scoring component.

### Install options

| Command | Adds |
|---|---|
| `uv pip install -e .` | the fast surrogates — `TACKPredictor`, no `torch` |
| `uv pip install -e ".[serve]"` | `tack serve`, the HTTP inference server |
| `uv pip install -e ".[training]"` | the legacy paper pipeline and the dataset curation scripts |
| `uv pip install -e ".[dev]"` | plotting, notebooks, `pytest` |

Scoring a published bundle needs no cache. `TACKAI_CACHE` is still where the context
embedding tables live for *training* a new surrogate and for the legacy pipeline (copy
`.env.example` to `.env` to set it; default `~/.cache/tackai/`).

Export `OMP_NUM_THREADS=1` before importing anywhere `torch` and `xgboost` land in one
process — they bundle separate `libomp` copies and segfault together. `tack serve` and the
scripts already do this.

`scikit-learn` is capped below 1.8: members pickled by an earlier version load on 1.8+ and
then fail at *scoring* time, so a mismatch surfaces as a broken prediction rather than a
broken import.

## Limitations of the fast surrogates

Please be aware of the following caveats when using the fast surrogates:

- **Nothing raises on an out-of-domain context.** This is the most important caveat. The
  `e3` and `cell` vocabularies are closed, and a value outside them encodes as an
  **all-zero block** rather than an error; an unrecognised assay falls back to a catch-all
  category; an unseen POI sequence is simply TF-IDF encoded like any other. Every one of
  those still returns a confident-looking number. Read the vocabularies off the bundle
  (`model.transformers_["e3"].categories_[0]`, `model.cell_embeddings`) and check your
  context against them — the model will not do it for you.
- **`e3` is a gene symbol, not a sequence**, and it is case-sensitive: `CRBN` and `Crbn` are
  cereblon in two *different species*, because nomenclature capitalises human symbols and
  title-cases rodent ones. Passing an amino-acid sequence here encodes as all-zeros.
- **Predicting outside the training domain is risky.** The training set covers a limited
  range of POIs, E3 ligases, cell lines and assays, and is heavily biased towards AR, BRD4,
  VHL and CRBN. Predictions for other targets or contexts may be unreliable.
- **No check that the molecule is a PROTAC.** Any parseable SMILES is scored. The training
  set is mostly bivalent molecules with a linker, but the model will happily return a number
  for an unrelated small molecule, and that number is meaningless.
- **Thresholds are fixed.** `activity` means Dmax > 80% *and* pDC50 > 7 (DC50 < 100 nM),
  as `DMAX_THR`/`PDC50_THR`, importable from `tackai.fast.data`. Models trained against the
  earlier 1 µM threshold must be retrained.
- **The five tasks are not independent.** `activity` is a thresholded function of `dmax` and
  `pdc50`, and `dmax_bin`/`pdc50_bin` are its two halves. Scoring several of them and adding
  the results multiply-counts one signal — which is why the shipped REINVENT configuration
  carries the three classification tasks at weight 0: recorded, not steering.
- **One timepoint, no kinetics.** `time` is the mean of the reported DC50/Dmax hours and
  defaults to 24 h when absent.
- **Accuracy ceiling.** Over 5×5 **warhead-scaffold-grouped** cross-validation the published
  members reach:

  | Task | Metric | Mean ± SD over 25 folds |
  |---|---|---|
  | `dmax` | R² | 0.284 ± 0.119 |
  | `pdc50` | R² | 0.327 ± 0.090 |
  | `activity` | ROC-AUC | 0.785 ± 0.049 |
  | `dmax_bin` | ROC-AUC | 0.746 ± 0.054 |
  | `pdc50_bin` | ROC-AUC | 0.797 ± 0.044 |

  These are **lower than earlier reported figures, and more honest**: grouping folds by
  warhead scaffold stops a series from straddling the split, and censored measurements are
  now dropped rather than read at face value. Both make the task harder and the estimate
  less optimistic. This is enough to rank PROTACs within a series; it does not replace a
  dose–response curve.
- **Uncertainty is a hint, not a gate.** `std` is the spread across ensemble members, and it
  widens away from the training domain — but members can agree on a wrong answer, and
  nothing checks the applicability domain for you. It is a diagnostic, not a calibrated
  error bar.
- **These are not the paper's models.** They are trained on an extended curation that is not
  yet published and not peer-reviewed. The results in the paper come from the legacy
  pipeline below.
- **Censored measurements are dropped, not reinterpreted.** The default `exact` measurement
  policy discards inequalities, approximations and nondegenerate ranges instead of reading
  `DC50 > 10 µM` as 10 µM; endpoints recorded at different times become separate rows, so
  `activity` cannot combine two timepoints into a false positive. Repeated measurements are
  still not de-duplicated. `--measurement-policy legacy` restores the old face-value
  behaviour, for reproducing historical runs only.

## Dataset

The curated dataset is on the Hub at
[`ailab-bio/TACK`](https://huggingface.co/datasets/ailab-bio/TACK):

```python
from datasets import load_dataset

dmax = load_dataset("ailab-bio/TACK", "Dmax", split="train")
dc50 = load_dataset("ailab-bio/TACK", "DC50", split="train")
multi = load_dataset("ailab-bio/TACK", "multitask", split="train")
```

It integrates TPDdb, PROTAC-DB and PROTACpedia with deduplication, POI/E3 normalisation and
scaffold clustering, and ships `SMILES_Held_Out`, `SMILES_Scaffold_Cluster` and
`SMILES_Butina_Cluster` columns so the held-out scaffolds never leak into training. To
re-run the curation, see [`tack_dataset/README.md`](tack_dataset/README.md).

## Reproducing the paper

The legacy pipeline is kept for reproducibility: Lightning/XGBoost models trained with
repeated 5×5 cross-validation and combined by Caruana's greedy forward selection.

```bash
uv pip install -e ".[dev,training]"
```

**Inference with the published ensembles.** Checkpoints and the shared embedding cache are on
Zenodo ([doi:10.5281/zenodo.15691822](https://doi.org/10.5281/zenodo.15691822)) as
`ensembles.zip` (per-task checkpoints, `_hparams.yaml`/`_state.pt` data-processing state and
`ensemble_weights_*.json`) and `cache.zip` (ESM protein, cell-line and molecular embeddings,
which must match the versions used during training). Unzip `cache.zip` and point
`TACKAI_CACHE` at it, or let the Hub do both:

```python
from tackai.ensemble_predictor import EnsemblePredictor

predictor = EnsemblePredictor.from_pretrained("ailab-bio/TACK-ensembles", subfolder="dmax_caruana")
result = predictor.predict({"SMILES": "CCO", "POI_Name": "BRD4", ...})
```

`from_pretrained` also takes a local directory, for compute nodes without outbound internet.
See [`notebooks/ensemble_predictor_tutorial.ipynb`](notebooks/ensemble_predictor_tutorial.ipynb).

**Training and evaluation.** Runs are composed with [Hydra](https://hydra.cc) from
`configs/train.yaml` by picking a feature set (`data=`, a file stem under `configs/data/`) and
a model (`model=`, a file stem under `configs/model/`); any leaf can be overridden inline.

```bash
tack train model=xgboost data=fp task=dmax group=scaffold    # one 5×5 CV experiment
tack collect --predictions-dir ./predictions                 # merge per-fold prediction CSVs
tack evaluate --predictions-dir ./predictions --output-dir ./evaluation
python scripts/ensembles/ensemble_comparison.py --task dmax --prediction_dir ./predictions --output_dir ./ensemble_results
```

`tack evaluate` ranks methods per task with [`autorank`](https://github.com/sherbold/autorank)
and writes `report.md`, `ranking.csv`, `metrics.csv` and critical-difference diagrams. There
is no sweep subcommand — loop over configurations from the shell:

```bash
for enc in minmax onehot embedding; do
    tack train model=xgboost data=fp task=dmax data.categorical_encoding=$enc
done
```

Run identity is encoded in prediction filenames
(`preds-model=…-task=…-group=…-fold=…-split=….csv`) and in per-row `method`/`task`/`group`/
`fold`/`split` columns. Batch inference over a CSV of PROTACs:

```bash
tack predict --checkpoints-dir ensembles/dmax \
    --weights ensemble_weights_dmax_caruana_ensemble.json \
    --input-csv compounds.csv --output-csv predictions.csv
```

For the PROTAC-STAN baseline, see [`protac_stan/README.md`](protac_stan/README.md).

## Repository layout

```
TACK/
├── tackai/
│   ├── fast/            # the default surrogates: TACKPredictor, data, estimators, evaluation
│   ├── serve/           # `tack serve` — the HTTP inference server
│   ├── data/            # legacy datamodule, tasks, embeddings
│   ├── models/          # MLP / BERT / multi-embedding backbones
│   ├── training/        # cross-validation, splitting, persistence
│   ├── evaluation/      # discovery, ranking, reports
│   └── cli.py           # tack serve / train / predict / collect / evaluate
├── tack_dataset/        # dataset curation (scraping, dedup, clustering)
├── configs/             # Hydra configs for the legacy pipeline
├── reinvent/            # REINVENT4 scoring component and client for `tack serve`
├── notebooks/           # tutorials and the experiment record
├── protac_stan/         # PROTAC-STAN baseline
├── scripts/             # fast/ (model selection), ensembles/, embeddings/, legacy helpers
└── test/                # pytest suite
```

**Training a new surrogate.** `scripts/fast/train.py` compares a random forest, XGBoost and
a Gaussian process per task over warhead-scaffold 5×5 cross-validation, ranks them with
[`autorank`](https://github.com/sherbold/autorank), then fits, calibrates and publishes the
winner's Caruana ensemble. Where the estimators are statistically indistinguishable it
prefers XGBoost, as the cheapest to score.

```bash
python scripts/fast/train.py --task dmax --output-dir outputs/fast_selection
sbatch scripts/fast/train.slurm              # all five tasks as one array
bash scripts/fast/train.slurm --push         # publish, from a node with network
```

To run the full test suite, install the dev dependencies and run:

```bash
OMP_NUM_THREADS=1 pytest    # the full suite needs ".[dev,gp,training]"
```

## License

MIT — see [`LICENSE`](LICENSE).

## Citation

```bibtex
@inproceedings{ribes_tack_2026,
	address = {New York, NY, USA},
	series = {{KDD} '26},
	title = {{TACK}: {A} {Statistical} {Evaluation} of {Degradation} {Activity} on a {Novel} {TArgeting} {Chimeras} {Knowledge} {Dataset}},
	isbn = {979-8-4007-2259-2},
	shorttitle = {{TACK}},
	url = {https://dl.acm.org/doi/10.1145/3770855.3819052},
	doi = {10.1145/3770855.3819052},
	urldate = {2026-10-12},
	booktitle = {Proceedings of the 32nd {ACM} {SIGKDD} {Conference} on {Knowledge} {Discovery} and {Data} {Mining} {V}.2},
	publisher = {Association for Computing Machinery},
	author = {Ribes, Stefano and Dunlop, Nils and Mercado, Rocío},
	month = aug,
	year = {2026},
	pages = {11912--11923},
	file = {Full Text PDF:/Users/ribes/Zotero/storage/QN359RNF/Ribes et al. - 2026 - TACK A Statistical Evaluation of Degradation Activity on a Novel TArgeting Chimeras Knowledge Datas.pdf:application/pdf},
}
```

## Acknowledgements

The authors acknowledge funding provided by the Chalmers Gender Initiative for Excellence
(Genie), and by the Wallenberg AI, Autonomous Systems, and Software Program (WASP), supported
by the Knut and Alice Wallenberg Foundation. The authors thank Yossra Gharbi, Alexander
Persson, and Felix Erngård for helpful discussions. The computations and data storage were
enabled by resources provided by Chalmers e-Commons and by the National Academic
Infrastructure for Supercomputing in Sweden (NAISS), partially funded by the Swedish Research
Council through grant agreement no. 2022-06725.
