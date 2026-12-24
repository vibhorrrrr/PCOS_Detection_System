"""Load and clean the Kerala PCOS dataset (541 patients) into named features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "csv" / "PCOS_data_without_infertility.csv"
TARGET = "PCOS"


@dataclass(frozen=True)
class Feature:
    name: str
    column: str
    label: str
    kind: str  # "number" | "yesno" | "cycle"
    group: str  # "self" (anyone can answer) | "clinic" (needs a lab test or scan)
    unit: str = ""
    lo: float | None = None
    hi: float | None = None


FEATURES: list[Feature] = [
    Feature("Age", " Age (yrs)", "Age", "number", "self", "years", 12, 60),
    Feature("BMI", "BMI", "BMI", "number", "self", "kg/m²", 12, 60),
    Feature("Cycle_Length", "Cycle length(days)", "Usual cycle length", "number", "self", "days", 1, 120),
    Feature("Cycle_Irregular", "Cycle(R/I)", "Cycles irregular", "cycle", "self"),
    Feature("Weight_Gain", "Weight gain(Y/N)", "Recent weight gain", "yesno", "self"),
    Feature("Hirsutism", "hair growth(Y/N)", "Excess facial or body hair", "yesno", "self"),
    Feature("Hair_Loss", "Hair loss(Y/N)", "Scalp hair thinning", "yesno", "self"),
    Feature("Acne", "Pimples(Y/N)", "Acne", "yesno", "self"),
    Feature("Skin_Darkening", "Skin darkening (Y/N)", "Dark skin patches (neck, armpits)", "yesno", "self"),
    Feature("Fast_Food", "Fast food (Y/N)", "Frequent fast food", "yesno", "self"),
    Feature("Exercise", "Reg.Exercise(Y/N)", "Regular exercise", "yesno", "self"),
    Feature("Waist_Hip", "Waist:Hip Ratio", "Waist-to-hip ratio", "number", "clinic", "", 0.5, 1.5),
    Feature("LH_FSH", "FSH/LH", "LH/FSH ratio", "number", "clinic", "", 0, 20),
    Feature("AMH", "AMH(ng/mL)", "AMH", "number", "clinic", "ng/mL", 0, 50),
    Feature("TSH", "TSH (mIU/L)", "TSH", "number", "clinic", "mIU/L", 0, 50),
    Feature("PRL", "PRL(ng/mL)", "Prolactin", "number", "clinic", "ng/mL", 0, 200),
    Feature("Follicles_L", "Follicle No. (L)", "Follicles, left ovary", "number", "clinic", "", 0, 40),
    Feature("Follicles_R", "Follicle No. (R)", "Follicles, right ovary", "number", "clinic", "", 0, 40),
]
BY_NAME = {f.name: f for f in FEATURES}
SELF_FEATURES = [f.name for f in FEATURES if f.group == "self"]
CLINIC_FEATURES = [f.name for f in FEATURES if f.group == "clinic"]


def load(path: Path | str = CSV_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return (features, target). Missing values stay NaN: the models handle them natively."""
    raw = pd.read_csv(path)
    num = lambda col: pd.to_numeric(raw[col], errors="coerce")  # noqa: E731
    df = pd.DataFrame({f.name: num(f.column) for f in FEATURES})
    # The dataset codes cycles as 2 = regular, 4 = irregular (one row has 5: treated as irregular).
    df["Cycle_Irregular"] = df["Cycle_Irregular"].map(lambda v: np.nan if pd.isna(v) else float(v >= 4))
    # BMI, waist:hip and FSH/LH were exported from Excel as broken formulas ("#NAME?") for most rows.
    # Recompute them from the raw measurements, which are complete.
    with np.errstate(divide="ignore", invalid="ignore"):
        df["BMI"] = num("Weight (Kg)") / (num("Height(Cm) ") / 100) ** 2
        df["Waist_Hip"] = num("Waist(inch)") / num("Hip(inch)")
        lh, fsh = num("LH(mIU/mL)"), num("FSH(mIU/mL)")
        df["LH_FSH"] = np.where((fsh > 0) & (lh >= 0), lh / fsh, np.nan)
    for f in FEATURES:
        if f.lo is not None:
            df.loc[(df[f.name] < f.lo) | (df[f.name] > f.hi), f.name] = np.nan  # obvious entry errors
    y = pd.to_numeric(raw["PCOS (Y/N)"], errors="coerce").astype(int).rename(TARGET)
    return df, y
