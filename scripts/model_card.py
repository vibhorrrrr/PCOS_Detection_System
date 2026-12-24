"""Write reports/model_card.json with the cross-validated metrics shown in the README."""

import json
from pathlib import Path

from pcos import data, models

ROOT = Path(__file__).resolve().parents[1]
X, y = data.load()
card = {"dataset": {"patients": len(y), "pcos": int(y.sum()), "source": "Kerala, India (Kaggle: PCOS without infertility)"}}
for name, feats in (("questionnaire", data.SELF_FEATURES), ("questionnaire_plus_clinic", data.SELF_FEATURES + data.CLINIC_FEATURES)):
    m = models.fit(X, y, tuple(feats))
    card[name] = {"features": list(feats), **{k: v for k, v in m.metrics.as_dict().items()}}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "model_card.json").write_text(json.dumps(card, indent=2))
for k in ("questionnaire", "questionnaire_plus_clinic"):
    c = card[k]
    print(f"{k}: AUC {c['auc']:.3f} ({c['auc_lo']:.3f}-{c['auc_hi']:.3f}), sensitivity {c['sensitivity']:.2f}, "
          f"specificity {c['specificity']:.2f}, Brier {c['brier']:.3f}")
