"""PCOS screening companion: guideline criteria, a calibrated risk estimate and cited guidance.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pcos import __version__, criteria, data, guideline, models, registry, store, ui

st.set_page_config(page_title="PCOS screening companion", page_icon="🌸", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Source+Sans+3:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: "Source Sans 3", system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1240px; }
h1 { font-family: Fraunces, Georgia, serif; font-weight: 600; letter-spacing: -0.02em; font-size: 2.5rem !important; }
h2, h3 { letter-spacing: -0.01em; }
.lede { font-size: 1.08rem; color: #4a4250; max-width: 62ch; margin-bottom: .4rem; }
.card { background: #fff; border: 1px solid #ebe3d9; border-radius: 20px; padding: 1.1rem 1.2rem 1rem; margin-bottom: 1rem;
        box-shadow: 0 1px 0 rgba(255,255,255,.8) inset, 0 12px 30px -24px rgba(60,40,30,.35); }
.step { display: inline-flex; align-items: center; gap: .5rem; font-weight: 700; font-size: 1.02rem; margin-bottom: .2rem; }
.step i { font-style: normal; width: 26px; height: 26px; border-radius: 50%; background: #b8457f; color: #fff; display: grid; place-items: center; font-size: .85rem; }
.hint { color: #6b6370; font-size: .88rem; margin: 0 0 .5rem; }
.verdict { border-radius: 16px; padding: .9rem 1.1rem; margin: .2rem 0 .8rem; }
.verdict b { font-size: 1.15rem; display: block; margin-bottom: .15rem; }
.crit { border-left: 4px solid #ddd4c9; padding: .35rem 0 .35rem .8rem; margin: .45rem 0; }
.crit.met { border-color: #b8457f; } .crit.not_met { border-color: #5b8f74; } .crit.unknown { border-color: #c9b99f; }
.crit b { display: block; } .crit p { margin: .1rem 0; font-size: .92rem; } .crit .nx { color: #6b6370; font-size: .85rem; }
.pg { font-size: .76rem; color: #8a3a6c; font-weight: 700; background: #f6e3ee; border-radius: 6px; padding: .05rem .4rem; }
.big { font-family: Fraunces, Georgia, serif; font-size: 3.1rem; line-height: 1; font-weight: 600; color: #8a2d5c; }
.range { color: #6b6370; font-size: .95rem; }
.quote { border-left: 3px solid #d7b3e2; padding: .2rem 0 .2rem .9rem; margin: .4rem 0 .6rem; color: #3a3340; font-size: .93rem; white-space: pre-line; }
.fine { font-size: .82rem; color: #6b6370; }
.whatif { display: flex; justify-content: space-between; align-items: center; padding: .45rem .1rem; border-bottom: 1px dashed #e6ddd2; font-size: .93rem; }
.whatif b { font-variant-numeric: tabular-nums; } .up { color: #b8457f; } .down { color: #4f8a6b; }
div[data-testid="stColumn"]:nth-of-type(2) > div { position: sticky; top: 1rem; }
div[data-testid="stPills"] button, div[data-testid="stSegmentedControl"] button { min-height: 40px; }
</style>
""", unsafe_allow_html=True)

YN = ["Yes", "No", "Not sure"]
MODIFIABLE = {"Exercise": ("Regular exercise", "Yes"), "Fast_Food": ("Fast food most weeks", "No"),
              "Weight_Gain": ("Recent weight gain", "No")}


@st.cache_data(show_spinner=False)
def dataset():
    return data.load()


@st.cache_resource(show_spinner="Learning from 541 patients with the answers you gave…")
def model_for(features: tuple[str, ...]) -> models.RiskModel:
    X, y = dataset()
    return models.fit(X, y, features, n_boot=15)


@st.cache_data(show_spinner=False)
def model_card() -> dict:
    """Cross-validated metrics written by `python -m scripts.model_card` (recomputed here if missing)."""
    import json
    from pathlib import Path

    path = Path(__file__).parent / "reports" / "model_card.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {}
    for key, feats in (("questionnaire", data.SELF_FEATURES), ("questionnaire_plus_clinic", data.SELF_FEATURES + data.CLINIC_FEATURES)):
        out[key] = model_for(tuple(feats)).metrics.as_dict()
    return out


@st.cache_resource(show_spinner=False)
def image_model():
    from pcos import imaging
    return imaging.load()


def chip(label: str, key: str, help: str | None = None) -> float | None:
    v = st.segmented_control(label, YN, default="Not sure", key=key, help=help)
    return None if v in (None, "Not sure") else (1.0 if v == "Yes" else 0.0)


def pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def step(n: int, title: str, hint: str = "") -> None:
    st.markdown(f"<div class='step'><i>{n}</i>{title}</div>" + (f"<p class='hint'>{hint}</p>" if hint else ""),
                unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.title("PCOS screening companion")
st.markdown("<p class='lede'>Answer what you know. As you go, you'll see how your answers line up with the "
            "<b>2023 International PCOS Guideline</b>, how often people with similar answers had PCOS, and what the "
            "guideline recommends. <span class='fine'>Information to discuss with a clinician, not a diagnosis.</span></p>",
            unsafe_allow_html=True)

tab_check, tab_models, tab_guide, tab_cases = st.tabs(["Check", "How reliable is this?", "Ask the guideline", "Saved cases"])

# ── Check (live: every answer updates the results) ───────────────────────────
with tab_check:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.container(border=True):
            step(1, "Your cycles", "Ovulatory dysfunction is the first guideline criterion.")
            know_len = st.toggle("I know my usual cycle length", value=False)
            cyc_len = st.slider("Usual cycle length (first day of one period to the first day of the next)", 15, 90, 30,
                                format="%d days", disabled=not know_len)
            cyc_len = cyc_len if know_len else None
            menarche = st.select_slider("Years since your first period",
                                        options=["Not sure", "under 1", "1-3", "3-8", "8+"], value="Not sure")
            years = {"Not sure": None, "under 1": 0.5, "1-3": 2.0, "3-8": 5.0, "8+": 10.0}[menarche]
            irregular = chip("Do your cycles feel irregular?", "irr")
            long_gap = chip("Any gap of more than 90 days between periods?", "gap")
            st.markdown(ui.cycle_strip(cyc_len, years), unsafe_allow_html=True)

        with st.container(border=True):
            step(2, "Signs on your body", "Androgen signs are the second criterion. Hirsutism counts most (guideline p.9).")
            hirs = chip("Excess hair on face, chest or belly", "hirs")
            acne = chip("Persistent acne", "acne")
            hair_loss = chip("Thinning scalp hair", "hl")
            skin = chip("Dark, velvety skin on the neck or armpits", "skin")

        with st.container(border=True):
            step(3, "About you", "Used by the estimate, not by the guideline criteria.")
            a1, a2 = st.columns(2)
            age = a1.slider("Age", 12, 55, 26, format="%d years")
            h = a2.slider("Height", 140, 190, 162, format="%d cm")
            w = a1.slider("Weight", 35, 130, 62, format="%d kg")
            a2.metric("BMI", f"{w / (h / 100) ** 2:.1f}")
            gain = chip("Recent weight gain", "gain")
            fast = chip("Fast food most weeks", "fast")
            ex = chip("Regular exercise", "ex")

        lab: dict[str, float | None] = {}
        upload = None
        with st.expander("Clinician: add lab results, ultrasound and examination findings"):
            d1, d2 = st.columns(2)
            lab["Follicles_L"] = d1.number_input("Follicles, left ovary (2-9 mm)", 0, 60, value=None)
            lab["Follicles_R"] = d2.number_input("Follicles, right ovary (2-9 mm)", 0, 60, value=None)
            lab["AMH"] = d1.number_input("AMH (ng/mL)", 0.0, 60.0, value=None)
            lab["amh_cutoff"] = d2.number_input("Lab's AMH cut-off for PCOM (ng/mL)", 0.0, 20.0, value=None)
            lh = d1.number_input("LH (mIU/mL)", 0.0, 200.0, value=None)
            fsh = d2.number_input("FSH (mIU/mL)", 0.0, 200.0, value=None)
            lab["LH_FSH"] = lh / fsh if lh is not None and fsh else None
            lab["TSH"] = d1.number_input("TSH (mIU/L)", 0.0, 50.0, value=None)
            lab["PRL"] = d2.number_input("Prolactin (ng/mL)", 0.0, 300.0, value=None)
            lab["mFG"] = d1.number_input("Modified Ferriman-Gallwey score", 0, 36, value=None)
            waist = d2.number_input("Waist (inches)", 15.0, 80.0, value=None)
            hip = d1.number_input("Hip (inches)", 15.0, 80.0, value=None)
            lab["Waist_Hip"] = waist / hip if waist and hip else None
            lab["high_androgen_test"] = 1.0 if st.checkbox("Testosterone or free androgen index above the lab's range") else None
            upload = st.file_uploader("Ultrasound frame (experimental, shown separately)", type=["png", "jpg", "jpeg"])

    answers = {
        "Age": float(age), "BMI": w / (h / 100) ** 2, "Cycle_Length": cyc_len, "Cycle_Irregular": irregular,
        "Weight_Gain": gain, "Hirsutism": hirs, "Hair_Loss": hair_loss, "Acne": acne, "Skin_Darkening": skin,
        "Fast_Food": fast, "Exercise": ex, "years_since_menarche": years,
        "longest_cycle": 91.0 if long_gap == 1.0 else None, **lab,
    }
    answers = {k: v for k, v in answers.items() if v is not None}
    result = criteria.assess(answers)
    feats = tuple(f.name for f in data.FEATURES if f.name in answers)
    answered = sum(1 for f in feats if f not in ("Age", "BMI"))

    with right:
        with st.container(border=True):
            st.markdown("#### Guideline criteria")
            st.markdown(ui.venn(result), unsafe_allow_html=True)
            colour = {"Meets two or more PCOS criteria": "#f6e3ee", "Features of PCOS in an adolescent": "#f6e3ee",
                      "Not enough information yet": "#f3ede3"}.get(result.verdict, "#e6f1ea")
            st.markdown(f"<div class='verdict' style='background:{colour}'><b>{result.verdict}</b>{result.detail}</div>",
                        unsafe_allow_html=True)
            for c in result.criteria:
                nxt = f"<p class='nx'>Next: {c.next_step}</p>" if c.next_step else ""
                st.markdown(f"<div class='crit {c.status}'><b>{c.title}</b><p>{' '.join(c.reasons) or 'Not answered yet.'}</p>"
                            f"{nxt}<span class='pg'>p.{c.page}</span></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### How often people with similar answers had PCOS")
            if answered < 2:
                st.markdown("<p class='hint'>Answer at least two questions about your cycles or body to see an estimate.</p>",
                            unsafe_allow_html=True)
                st.markdown(ui.people(0, 0, 0), unsafe_allow_html=True)
            else:
                model = model_for(feats)
                est = model.predict(answers)
                _, words = models.band(est["risk"])
                p1, p2 = st.columns([1, 1.3])
                p1.markdown(f"<div class='big'>{pct(est['risk'])}</div><div class='range'>likely {pct(est['lo'])}–{pct(est['hi'])}</div>",
                            unsafe_allow_html=True)
                p2.markdown(ui.people(est["risk"], est["lo"], est["hi"]), unsafe_allow_html=True)
                st.markdown(f"{words} Of 100 patients in the training data with answers like yours, about "
                            f"**{int(round(est['risk'] * 100))}** had PCOS; the light dots show the uncertainty.")
                contrib = pd.DataFrame(model.contributions(answers)[:6], columns=["feature", "push"])
                contrib["label"] = contrib["feature"].map(lambda f: data.BY_NAME[f].label)
                contrib["direction"] = np.where(contrib["push"] > 0, "raised it", "lowered it")
                st.altair_chart(alt.Chart(contrib).mark_bar(cornerRadius=5, height=18).encode(
                    x=alt.X("push:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                    y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["raised it", "lowered it"], range=["#b8457f", "#5b8f74"]),
                                    legend=alt.Legend(orient="top", title="What moved the estimate")),
                ).properties(height=36 * len(contrib) + 10), use_container_width=True)

                # What if: how the estimate responds to one changed answer (association, not cause)
                swaps = [(k, lbl, good) for k, (lbl, good) in MODIFIABLE.items() if k in feats]
                if swaps:
                    rows = []
                    for k, lbl, good in swaps:
                        flipped = dict(answers)
                        flipped[k] = 1.0 - answers[k]
                        new = model.predict(flipped)["risk"]
                        diff = new - est["risk"]
                        now = "Yes" if answers[k] == 1 else "No"
                        rows.append(f"<div class='whatif'><span>{lbl}: <b>{now}</b> → {'No' if now == 'Yes' else 'Yes'}</span>"
                                    f"<b class='{'up' if diff > 0 else 'down'}'>{pct(new)} ({'+' if diff >= 0 else ''}{diff * 100:.0f})</b></div>")
                    with st.expander("What if one answer were different?"):
                        st.markdown("".join(rows), unsafe_allow_html=True)
                        st.caption("Shows how the model's estimate responds, not what would happen to you: the model "
                                   "learned associations, and PCOS is not caused by these answers.")
                mt = model.metrics
                st.caption(f"Model trained on your {len(feats)} answers, 541 patients from one hospital in Kerala, India. "
                           f"On unseen patients it found {pct(mt.sensitivity)} of PCOS cases and cleared "
                           f"{pct(mt.specificity)} of others (AUC {mt.auc:.2f}).")
                if st.button("Save this case anonymously", help="Stores a random code and your answers, never a name."):
                    with store.connect() as con:
                        code = store.save(con, answers, est["risk"], result.met)
                    st.success(f"Saved. Case code **{code}**: give it to your clinician to record the outcome.")

    # Guideline passages and the experimental ultrasound, full width
    try:
        import torch  # noqa: F401

        from pcos import imaging
    except ImportError:
        imaging = None
    if upload is not None:
        with st.container(border=True):
            st.markdown("#### Ultrasound frame (experimental)")
            img = Image.open(upload)
            if imaging is None:
                st.info("The experimental ultrasound model needs PyTorch: pip install -r requirements-imaging.txt")
            elif not imaging.looks_like_ultrasound(img):
                st.warning("This doesn't look like an ultrasound frame (it's in colour), so it wasn't analysed.")
            else:
                out = imaging.predict(image_model(), img)
                u1, u2, u3 = st.columns([1, 1, 1.2])
                u1.image(img, caption="Uploaded frame", use_container_width=True)
                u2.image(out["overlay"], caption="Where the network looked (Grad-CAM)", use_container_width=True)
                u3.info(f"Scored {pct(out['prob'])} PCOS-like. Unverified: it scores pure noise as 66% PCOS-like, so it is "
                        "kept out of the estimate. The guideline's criterion is a follicle count of 20 or more (p.10).")

    st.markdown("### What the guideline says for you")
    met_keys = {c.key for c in result.criteria if c.status == "met"}
    topics = guideline.topics_for(answers, met_keys)
    picked = st.pills("Topics", [t[0] for t in topics], default=topics[0][0], label_visibility="collapsed")
    for heading, query in topics:
        if heading == picked:
            for p in guideline.search(query, k=2):
                st.markdown(f"<div class='quote'>{p.readable[:900]}</div><span class='pg'>p.{p.page}</span>",
                            unsafe_allow_html=True)
    st.caption(f"Quoted from: {guideline.SOURCE}. Monash University, 2023.")

# ── Models ────────────────────────────────────────────────────────────────────
with tab_models:
    st.subheader("How reliable is the estimate?")
    st.markdown("Every number here comes from **cross-validation**: each patient is scored by a model that never saw them.")
    rows, cal = [], []
    card = model_card()
    for name, key in (("Questionnaire only", "questionnaire"), ("Questionnaire + clinic results", "questionnaire_plus_clinic")):
        mt = card[key]
        rows.append({"Model": name, "Patients": mt["n"], "AUC (95% CI)": f"{mt['auc']:.2f} ({mt['auc_lo']:.2f}–{mt['auc_hi']:.2f})",
                     "Finds PCOS cases": pct(mt["sensitivity"]), "Clears non-PCOS": pct(mt["specificity"]),
                     "Brier score": f"{mt['brier']:.3f}"})
        cal += [{"model": name, "predicted": p, "observed": o, "patients": n} for p, o, n in mt["calibration"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("**Calibration: when the model says 40%, do about 40% have PCOS?**")
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(x="x", y="y")
    pts = alt.Chart(pd.DataFrame(cal)).mark_line(point=True).encode(
        x=alt.X("predicted:Q", title="Predicted chance of PCOS", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Share who actually had PCOS", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(range=["#b8457f", "#5b8f74"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["model", alt.Tooltip("predicted:Q", format=".0%"), alt.Tooltip("observed:Q", format=".0%"), "patients"])
    st.altair_chart((diag + pts).properties(height=340), use_container_width=True)
    st.markdown("""
**Limits you should know**
- One hospital in Kerala, India, 541 patients (177 with PCOS). Results may not carry over to other populations.
- Labels are the hospital's diagnoses. The dataset has no testosterone measurements.
- Questionnaire answers in the dataset were recorded by clinicians, not typed by patients.
- The ultrasound network is experimental and kept out of the estimate.
""")
    st.caption(f"Version {__version__}")

# ── Guideline search ─────────────────────────────────────────────────────────
with tab_guide:
    st.subheader("Ask the guideline")
    examples = ["Is metformin recommended?", "Can the pill help with acne?", "Should I be screened for diabetes?",
                "What about mental health?"]
    preset = st.pills("Try", examples, label_visibility="collapsed")
    q = st.text_input("Search the 2023 guideline summary", value=preset or "", placeholder="Ask anything about PCOS care")
    if q:
        found = guideline.search(q, k=4)
        if not found:
            st.info("Nothing in the guideline summary matches that. Try different words.")
        summary = guideline.ai_summary(q, found)
        if summary:
            st.markdown("**Plain-language summary** (AI, grounded only in the passages below)")
            st.markdown(summary)
        for p in found:
            st.markdown(f"<div class='quote'>{p.readable[:1200]}</div><span class='pg'>p.{p.page}</span>", unsafe_allow_html=True)
        if not os.getenv("GOOGLE_API_KEY"):
            st.caption("Set GOOGLE_API_KEY to add an AI summary that may only paraphrase these passages and must cite their pages.")

# ── Saved cases ───────────────────────────────────────────────────────────────
with tab_cases:
    st.subheader("Saved cases and model monitoring")
    pin = os.getenv("ADMIN_PASSCODE")
    if not pin:
        st.info("Set the ADMIN_PASSCODE environment variable to enable this clinician area.")
    elif st.text_input("Passcode", type="password") != pin:
        st.caption("Enter the passcode to continue.")
    else:
        with store.connect() as con:
            k1, k2 = st.columns(2)
            with k1:
                st.markdown("**Record a confirmed outcome**")
                code = st.text_input("Case code", placeholder="ABCD-EFGH")
                outcome = st.segmented_control("Outcome after full clinical assessment", ["PCOS", "No PCOS"], default="PCOS")
                if st.button("Save outcome") and code:
                    if store.record_outcome(con, code, outcome):
                        st.success("Saved.")
                    else:
                        st.error("No case with that code.")
            all_cases = store.cases(con)
            with k2:
                st.metric("Saved cases", len(all_cases))
                st.metric("With confirmed outcome", sum(c["outcome"] is not None for c in all_cases))
            if all_cases:
                st.dataframe(pd.DataFrame([{"Code": c["code"], "Saved": c["created"][:16].replace("T", " "),
                                            "Estimate": pct(c["risk"]), "Criteria met": c["criteria_met"],
                                            "Outcome": c["outcome"] or "—"} for c in all_cases]),
                             hide_index=True, use_container_width=True)
            verified = store.cases(con, with_outcome=True)
            st.markdown("**Is a locally retrained model better?**")
            if verified:
                local = pd.DataFrame([c["answers"] for c in verified])
                outc = pd.Series([1 if c["outcome"] == "PCOS" else 0 for c in verified])
                champ = model_for(tuple(f for f in data.SELF_FEATURES if f in local.columns))
                cmp = registry.compare(champ, local, outc)
                st.write(cmp.note)
                if cmp.champion_auc is not None:
                    st.write(f"Champion AUC {cmp.champion_auc:.2f} ({cmp.champion_ci[0]:.2f}–{cmp.champion_ci[1]:.2f}) · "
                             f"Challenger AUC {cmp.challenger_auc:.2f} ({cmp.challenger_ci[0]:.2f}–{cmp.challenger_ci[1]:.2f}) "
                             f"on {cmp.n} cases")
            else:
                st.caption(f"Needs at least {registry.MIN_CASES} cases with confirmed outcomes.")

st.divider()
st.markdown("<p class='fine'>This tool gives information, not medical advice or a diagnosis. PCOS is diagnosed by a "
            "clinician after ruling out other conditions. If you are worried about your health, see a doctor.</p>",
            unsafe_allow_html=True)
