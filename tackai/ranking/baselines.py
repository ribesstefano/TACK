"""Baseline scorers evaluated on exactly the same groups as the ranker."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tackai.ranking.metrics import pair_concordance, summarize_concordance


def member_scores(frame: pd.DataFrame, score_by_row_id: pd.Series) -> np.ndarray:
    """Score per frame row = mean of the scores of the raw rows it collapsed.

    Raises ``KeyError`` when any member row has no score: silently averaging over fewer
    replicates would hide a misalignment between the model and the ranking frame.
    """
    return np.array([score_by_row_id.loc[members].mean() for members in frame["members"]], float)


def random_scores(n: int, seed: int) -> np.ndarray:
    """I.i.d. uniform scores: the chance-level ranker (expected concordance 0.5)."""
    return np.random.default_rng(seed).random(n)


def mol_descriptors(smiles) -> pd.DataFrame:
    """RDKit molecular weight and Crippen logP for each SMILES (ValueError on unparsable input)."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"RDKit cannot parse SMILES {s!r}")
        rows.append({"mol_weight": Descriptors.MolWt(mol), "logp": Crippen.MolLogP(mol)})
    return pd.DataFrame(rows)


def descriptor_sign(values, grade, qid) -> int:
    """+1 if a larger descriptor ranks more active compounds higher on the TRAINING groups, else -1.

    The direction is a fitted parameter of the baseline, so it is chosen on training
    groups only; the evaluation groups never influence it.
    """
    table = pair_concordance(np.asarray(values, float), grade, qid)
    return 1 if summarize_concordance(table)["pooled"] >= 0.5 else -1
