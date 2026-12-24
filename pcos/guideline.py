"""Search the 2023 International PCOS Guideline summary and return quoted passages with page numbers.

Retrieval is TF-IDF over recommendation-sized chunks: no model download, no pickled index, and
results are deterministic. An optional LLM summary (Gemini, if GOOGLE_API_KEY is set) may only
paraphrase the retrieved passages and must cite their pages.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "pcos_medical_book.pdf"
SOURCE = "International evidence-based guideline for the assessment and management of PCOS 2023 (summary)"


@dataclass(frozen=True)
class Passage:
    page: int
    text: str
    score: float = 0.0

    @property
    def readable(self) -> str:
        """Re-flow PDF line wraps into sentences; keep bullets and recommendation numbers on new lines."""
        lines = [ln.strip() for ln in self.text.split("\n") if ln.strip() and not re.fullmatch(r"\d{1,2}", ln.strip())]
        out: list[str] = []
        for ln in lines:
            starts_new = (ln.startswith("•") or re.fullmatch(r"\d+\.\d+(\.\d+)?", ln) or ln in ("EBR", "CR", "PP")
                          or not out)
            if starts_new:
                out.append(ln)
            elif re.fullmatch(r"\d+\.\d+(\.\d+)?", out[-1]) or out[-1] in ("EBR", "CR", "PP"):
                out[-1] += " " + ln
            else:
                out[-1] += " " + ln
        text = "\n".join(out)
        text = re.sub(r"\n(EBR|CR|PP)\b", r" (\1)", text)          # "1.4.4\nCR\n..." -> "1.4.4 (CR) ..."
        text = re.sub(r"(\d+\.\d+\.\d+) \((EBR|CR|PP)\) ", r"\1 (\2): ", text)
        return text.replace("• ", "• ").strip()


def _clean(t: str) -> str:
    t = t.replace("\u25cf", "•").replace("\t", " ")
    t = re.sub(r"International evidence-based guideline for the assessment and management of polycystic ovary syndrome 2023 - Summary", "", t)
    t = re.sub(r"No\.\s*Living#\s*Type\s*Recommendation\s*Grade/\s*Quality", "", t)
    t = re.sub(r"[ \u00a0]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


@lru_cache(maxsize=1)
def passages(pdf: Path = PDF) -> tuple[Passage, ...]:
    import fitz  # PyMuPDF

    out = []
    with fitz.open(pdf) as doc:
        for i, page in enumerate(doc, start=1):
            text = _clean(page.get_text())
            # Split on recommendation numbers like "1.4.4" so each chunk is one recommendation.
            parts = re.split(r"\n(?=\d+\.\d+\.\d+\n)", text)
            buf = ""
            for part in parts:
                if len(buf) + len(part) < 900:
                    buf = (buf + "\n" + part).strip()
                else:
                    if len(buf) > 80:
                        out.append(Passage(i, buf))
                    buf = part
            if len(buf) > 80:
                out.append(Passage(i, buf))
    return tuple(out)


@lru_cache(maxsize=1)
def _index():
    ps = passages()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    return ps, vec, vec.fit_transform([p.text for p in ps])


def search(query: str, k: int = 3) -> list[Passage]:
    ps, vec, mat = _index()
    scores = linear_kernel(vec.transform([query]), mat)[0]
    order = scores.argsort()[::-1][:k]
    return [Passage(ps[i].page, ps[i].text, float(scores[i])) for i in order if scores[i] > 0]


def topics_for(answers: dict, met_keys: set[str]) -> list[tuple[str, str]]:
    """Guideline topics relevant to this person, as (heading, search query)."""
    t = [("How PCOS is diagnosed", "recommend that this requires two of clinical biochemical hyperandrogenism ovulatory dysfunction polycystic ovaries exclusion thyroid prolactin")]
    if "ovulatory" in met_keys or answers.get("Cycle_Irregular") == 1:
        t.append(("Irregular cycles", "irregular menstrual cycles combined oral contraceptive pill treatment"))
    if "androgen" in met_keys or answers.get("Hirsutism") == 1:
        t.append(("Excess hair growth and acne", "hirsutism treatment cosmetic therapy combined oral contraceptive"))
    if (answers.get("BMI") or 0) >= 25 or answers.get("Weight_Gain") == 1:
        t.append(("Weight and lifestyle", "lifestyle healthy diet physical activity weight management stigma"))
    t.append(("Metabolic health checks", "glycaemic status oral glucose tolerance test cardiovascular risk"))
    t.append(("Emotional wellbeing", "depression anxiety screening psychological wellbeing quality of life"))
    return t


def ai_summary(question: str, found: list[Passage]) -> str | None:
    """Optional: a short plain-language summary grounded only in `found`. Needs GOOGLE_API_KEY."""
    key = os.getenv("GOOGLE_API_KEY")
    if not key or not found:
        return None
    try:
        from google import genai
    except ImportError:
        return None
    context = "\n\n".join(f"[p.{p.page}] {p.text}" for p in found)
    prompt = (
        "You explain an international medical guideline to a patient in plain English.\n"
        "Use ONLY the passages below. After every sentence, cite its page like [p.7]. If the passages do not "
        "answer the question, say so. Do not diagnose, do not give drug names with doses, and do not tell the "
        "person what they personally should take; say what the guideline recommends and suggest discussing it "
        "with a clinician. At most 5 sentences.\n\n"
        f"PASSAGES:\n{context}\n\nQUESTION: {question}"
    )
    try:
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        text = (resp.text or "").strip()
    except Exception:
        return None
    # Reject answers that cite pages we did not give it.
    allowed = {p.page for p in found}
    cited = {int(n) for n in re.findall(r"\[p\.(\d+)\]", text)}
    if not cited or not cited <= allowed:
        return None
    return text
