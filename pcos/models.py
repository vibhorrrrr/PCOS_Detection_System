"""Calibrated XGBoost risk models with honest evaluation and uncertainty.

For each set of answers a person actually gave, a model is trained on only those features:
  * out-of-fold predictions (stratified 5-fold CV) give the reported accuracy, so the numbers
    describe patients the model has not seen;
  * a logistic (Platt) calibrator is fitted on those out-of-fold scores, so "40%" means about
    40 in 100 similar patients in the training data had PCOS;
  * a bootstrap ensemble (models refitted on resampled data) gives the uncertainty range: how
    much the estimate moves when the training sample changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
              min_child_weight=2, reg_lambda=1.0, eval_metric="logloss", verbosity=0, n_jobs=1)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class Metrics:
    n: int
    positives: int
    auc: float
    auc_lo: float
    auc_hi: float
    sensitivity: float
    specificity: float
    brier: float
    calibration: list[tuple[float, float, int]] = field(default_factory=list)  # (predicted, observed, count)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class RiskModel:
    features: tuple[str, ...]
    full: xgb.XGBClassifier
    members: list[xgb.XGBClassifier]
    calibrator: LogisticRegression
    metrics: Metrics

    def _cal(self, raw: np.ndarray) -> np.ndarray:
        return self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]

    def predict(self, row: dict) -> dict:
        x = pd.DataFrame([[row.get(f, np.nan) for f in self.features]], columns=list(self.features), dtype=float)
        point = float(self._cal(self.full.predict_proba(x)[:, 1])[0])
        spread = self._cal(np.array([m.predict_proba(x)[0, 1] for m in self.members]))
        lo, hi = np.percentile(spread, [5, 95])
        return {"risk": point, "lo": float(min(lo, point)), "hi": float(max(hi, point))}

    def contributions(self, row: dict) -> list[tuple[str, float]]:
        """Per-feature push on the log-odds (XGBoost's exact TreeSHAP values), largest first."""
        x = pd.DataFrame([[row.get(f, np.nan) for f in self.features]], columns=list(self.features), dtype=float)
        contrib = self.full.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]
        return sorted(zip(self.features, map(float, contrib)), key=lambda t: -abs(t[1]))


def _metrics(y: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> Metrics:
    auc = roc_auc_score(y, p)
    boots = []
    for _ in range(300):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], p[i]))
    pred = p >= 0.5
    sens = float((pred & (y == 1)).sum() / max(1, (y == 1).sum()))
    spec = float((~pred & (y == 0)).sum() / max(1, (y == 0).sum()))
    bins = np.clip((p * 5).astype(int), 0, 4)
    cal = [(float(p[bins == b].mean()), float(y[bins == b].mean()), int((bins == b).sum()))
           for b in range(5) if (bins == b).sum() >= 5]
    return Metrics(len(y), int(y.sum()), float(auc), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)),
                   sens, spec, float(brier_score_loss(y, p)), cal)


def fit(X: pd.DataFrame, y: pd.Series, features: tuple[str, ...], n_boot: int = 25, seed: int = 0) -> RiskModel:
    if not features:
        raise ValueError("need at least one feature")
    rng = np.random.default_rng(seed)
    Xs, yv = X[list(features)].astype(float), y.to_numpy()
    oof = np.zeros(len(yv))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs, yv):
        m = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(Xs.iloc[tr], yv[tr])
        oof[te] = m.predict_proba(Xs.iloc[te])[:, 1]
    calibrator = LogisticRegression().fit(_logit(oof).reshape(-1, 1), yv)
    calibrated_oof = calibrator.predict_proba(_logit(oof).reshape(-1, 1))[:, 1]
    metrics = _metrics(yv, calibrated_oof, rng)
    full = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(Xs, yv)
    members = []
    for b in range(n_boot):
        i = rng.integers(0, len(yv), len(yv))
        members.append(xgb.XGBClassifier(**PARAMS, random_state=seed + b + 1).fit(Xs.iloc[i], yv[i]))
    return RiskModel(tuple(features), full, members, calibrator, metrics)


def band(risk: float) -> tuple[str, str]:
    """Plain-language band. Wording describes similar patients, never a diagnosis."""
    if risk < 0.15:
        return "low", "Few patients with answers like these had PCOS."
    if risk < 0.40:
        return "some", "Some patients with answers like these had PCOS."
    if risk < 0.70:
        return "raised", "Many patients with answers like these had PCOS."
    return "high", "Most patients with answers like these had PCOS."
