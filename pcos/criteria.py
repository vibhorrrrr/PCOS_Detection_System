"""Assess the 2023 International Evidence-based Guideline diagnostic criteria for PCOS.

In adults, PCOS needs two of: (1) ovulatory dysfunction, (2) clinical or biochemical
hyperandrogenism, (3) polycystic ovarian morphology on ultrasound or elevated AMH, after other
causes are excluded (thyroid disease, hyperprolactinaemia, non-classic CAH). Page numbers refer
to the 2023 guideline summary in data/pcos_medical_book.pdf.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Status = Literal["met", "not_met", "unknown"]


@dataclass
class Criterion:
    key: str
    title: str
    status: Status
    reasons: list[str] = field(default_factory=list)
    next_step: str = ""
    page: int = 0


@dataclass
class Assessment:
    criteria: list[Criterion]
    met: int
    unknown: int
    verdict: str
    detail: str
    exclusions: list[str]
    adolescent: bool


def _ovulatory(p: dict) -> Criterion:
    c = Criterion("ovulatory", "Ovulatory dysfunction (irregular cycles)", "unknown", page=7)
    years = p.get("years_since_menarche")
    length, longest, per_year = p.get("Cycle_Length"), p.get("longest_cycle"), p.get("cycles_per_year")
    if years is not None and years <= 1:
        c.status = "not_met"
        c.reasons = ["Irregular cycles are normal in the first year after the first period (p.7)."]
        return c
    early = years is not None and years <= 3
    upper = 45 if early else 35
    flags = []
    if length is not None:
        if length < 21:
            flags.append(f"a usual cycle of {length:g} days is shorter than 21 days")
        elif length > upper:
            flags.append(f"a usual cycle of {length:g} days is longer than {upper} days")
    if longest is not None and longest > 90:
        flags.append("at least one cycle was longer than 90 days")
    if per_year is not None and per_year < 8 and not early:
        flags.append(f"{per_year:g} cycles a year is fewer than 8")
    if flags:
        c.status, c.reasons = "met", [f[0].upper() + f[1:] + "." for f in flags]
    elif p.get("Cycle_Irregular") == 1:
        c.status = "met"
        c.reasons = ["Cycles reported as irregular."]
        c.next_step = "Track cycle lengths for a few months to confirm against the guideline thresholds (p.7)."
    elif length is not None or p.get("Cycle_Irregular") == 0:
        c.status = "not_met"
        c.reasons = ["Cycle length is within the guideline range."]
        c.next_step = "Ovulation can still fail with regular cycles; a progesterone blood test can check (p.7)."
    else:
        c.next_step = ("Record your cycle lengths: under 21 or over 35 days counts (over 45 in the first 3 years "
                       "after the first period) (p.7).")
    return c


def _androgen(p: dict) -> Criterion:
    c = Criterion("androgen", "Hyperandrogenism (signs of excess androgens)", "unknown", page=9)
    strong = []
    if p.get("Hirsutism") == 1:
        strong.append("excess facial or body hair (hirsutism)")
    if p.get("mFG") is not None and p["mFG"] >= 4:
        strong.append(f"a modified Ferriman-Gallwey score of {p['mFG']:g}")
    if p.get("high_androgen_test"):
        strong.append("raised testosterone on a blood test")
    weak = [label for key, label in (("Acne", "acne"), ("Hair_Loss", "scalp hair thinning")) if p.get(key) == 1]
    test = "A blood test for total and free testosterone assesses biochemical hyperandrogenism (p.8)."
    if strong:
        c.status = "met"
        c.reasons = ["Present: " + ", ".join(strong + weak) + ". Hirsutism alone predicts hyperandrogenism in adults (p.9)."]
        if p.get("Hirsutism") == 1 and p.get("mFG") is None:
            c.next_step = "A clinician can confirm hirsutism with a modified Ferriman-Gallwey score of 4-6 or more (p.10)."
    elif weak:
        c.reasons = [f"Reported: {', '.join(weak)}. Without hirsutism these are relatively weak signs (p.9)."]
        c.next_step = test
    elif any(p.get(k) == 0 for k in ("Hirsutism", "Acne", "Hair_Loss")):
        c.status = "not_met"
        c.reasons = ["No clinical signs reported."]
        c.next_step = test + " It matters most when there are few or no clinical signs (p.8)."
    else:
        c.next_step = "Answer the hair growth, acne and hair loss questions. " + test
    return c


def _ovaries(p: dict, adolescent: bool) -> Criterion:
    c = Criterion("ovaries", "Polycystic ovaries on ultrasound, or raised AMH", "unknown", page=10)
    if adolescent:
        c.status = "not_met"
        c.reasons = ["Ultrasound and AMH are not used within 8 years of the first period (p.4, p.11-12)."]
        return c
    counts = [v for v in (p.get("Follicles_L"), p.get("Follicles_R")) if v is not None]
    if counts:
        top = max(counts)
        c.status = "met" if top >= 20 else "not_met"
        c.reasons = [f"{top:g} follicles in one ovary (threshold: 20 or more in at least one ovary)."]
        return c
    amh, cutoff = p.get("AMH"), p.get("amh_cutoff")
    if amh is not None and cutoff:
        c.status = "met" if amh >= cutoff else "not_met"
        c.reasons = [f"AMH {amh:g} ng/mL against the lab's cut-off of {cutoff:g} ng/mL."]
        c.page = 11
        return c
    if amh is not None:
        c.reasons = [f"AMH {amh:g} ng/mL was entered, but AMH can only be judged against the lab's own cut-off (p.12)."]
        c.page = 12
    c.next_step = ("Not needed if both other criteria are met (p.11). Otherwise a transvaginal ultrasound "
                   "counting follicles per ovary, or an AMH test, can check (p.10-11).")
    return c


def assess(p: dict) -> Assessment:
    """`p` holds the answers given; a missing key means unknown. Yes/no answers are 1 or 0."""
    years = p.get("years_since_menarche")
    adolescent = years is not None and years < 8
    crits = [_ovulatory(p), _androgen(p), _ovaries(p, adolescent)]
    met = sum(c.status == "met" for c in crits)
    unknown = sum(c.status == "unknown" for c in crits)
    exclusions = [
        "Thyroid function (TSH): " + ("entered." if p.get("TSH") is not None else "not tested yet."),
        "Prolactin: " + ("entered." if p.get("PRL") is not None else "not tested yet."),
        "17-hydroxyprogesterone, for non-classic congenital adrenal hyperplasia: ask your clinician.",
    ]
    if adolescent and met >= 2:
        verdict = "Features of PCOS in an adolescent"
        detail = ("The guideline advises noting an 'increased risk' and reassessing at or before 8 years after "
                  "the first period, rather than diagnosing now (p.7).")
    elif met >= 2:
        verdict = "Meets two or more PCOS criteria"
        detail = ("The answers fit the guideline's diagnostic criteria. A diagnosis still needs a clinician to "
                  "rule out other causes first (p.4).")
    elif met + unknown >= 2:
        verdict = "Not enough information yet"
        detail = "Some criteria can't be judged from what was entered. The next steps below would settle them."
    else:
        verdict = "Does not meet the criteria from what was entered"
        detail = "Fewer than two criteria are met. If symptoms persist or change, see a clinician."
    return Assessment(crits, met, unknown, verdict, detail, exclusions, adolescent)
