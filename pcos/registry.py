"""Champion / challenger, evaluated correctly.

The champion (trained on the published dataset) is scored on verified local cases exactly as it
is, with no refitting. The challenger is scored with cross-validation on those same cases. The
challenger is only recommended when its AUC beats the champion's on enough cases, and the decision
shows both confidence intervals. (The original app called cross_val_score on the champion, which
silently retrained it on the local cases, so the comparison never tested the champion.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import PARAMS, RiskModel

MIN_CASES = 60


@dataclass
class Comparison:
    n: int
    champion_auc: float | None
    challenger_auc: float | None
    champion_ci: tuple[float, float] | None
    challenger_ci: tuple[float, float] | None
    recommend_challenger: bool
    note: str


def _ci(y, p, rng):
    b = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            b.append(roc_auc_score(y[i], p[i]))
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def compare(champion: RiskModel, local: pd.DataFrame, outcome: pd.Series, seed: int = 0) -> Comparison:
    y = outcome.to_numpy().astype(int)
    if len(y) < MIN_CASES or len(set(y)) < 2 or min(y.sum(), len(y) - y.sum()) < 10:
        return Comparison(len(y), None, None, None, None, False,
                          f"Needs at least {MIN_CASES} verified cases with 10 or more of each outcome.")
    rng = np.random.default_rng(seed)
    X = local.reindex(columns=list(champion.features)).astype(float)
    champ_p = np.array([champion.predict(r)["risk"] for r in X.to_dict("records")])  # no refitting
    chall_p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(X.iloc[tr], y[tr])
        chall_p[te] = m.predict_proba(X.iloc[te])[:, 1]
    ca, cha = roc_auc_score(y, champ_p), roc_auc_score(y, chall_p)
    cci, chci = _ci(y, champ_p, rng), _ci(y, chall_p, rng)
    better = chci[0] > cci[1]  # only when the intervals do not overlap
    note = ("The challenger is clearly better on local cases." if better else
            "No clear winner yet: the intervals overlap, so the champion stays.")
    return Comparison(len(y), float(ca), float(cha), cci, chci, better, note)
