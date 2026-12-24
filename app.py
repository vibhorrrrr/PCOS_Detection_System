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

from pcos import __version__, criteria, data, guideline, models, registry, store

st.set_page_config(page_title="PCOS screening companion", page_icon="🌸", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.verdict { border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: .8rem; }
.verdict b { font-size: 1.25rem; display: block; margin-bottom: .2rem; }
.crit { border: 1px solid #e6dfd6; border-radius: 14px; padding: .9rem 1rem; background: #fff; height: 100%; }
.crit .st { font-weight: 600; font-size: .85rem; letter-spacing: .02em; }
.met { color: #8a2d5c; } .not_met { color: #2f6b4f; } .unknown { color: #7a6a52; }
.quote { border-left: 3px solid #c9a4dc; padding: .2rem 0 .2rem .9rem; margin: .4rem 0 .8rem; color: #3a3340; font-size: .93rem; white-space: pre-line; }
.pg { font-size: .78rem; color: #7a3e9d; font-weight: 600; }
.dots { display: grid; grid-template-columns: repeat(20, 14px); gap: 4px; margin: .4rem 0 .6rem; }
.dots i { width: 14px; height: 14px; border-radius: 50%; background: #e7dfd6; display: block; }
.dots i.on { background: #8a2d5c; }
.fine { font-size: .82rem; color: #6b6370; }
</style>
""", unsafe_allow_html=True)

YN = ["Not sure", "Yes", "No"]


@st.cache_data(show_spinner=False)
def dataset():
    return data.load()


@st.cache_resource(show_spinner="Training a model on the answers you gave…")
def model_for(features: tuple[str, ...]) -> models.RiskModel:
    X, y = dataset()
    return models.fit(X, y, features)


@st.cache_resource(show_spinner=False)
def image_model():
    from pcos import imaging
    return imaging.load()


def yn(v: str) -> float | None:
    return None if v == "Not sure" else (1.0 if v == "Yes" else 0.0)


def pct(p: float) -> str:
    return f"{p * 100:.0f}%"


# ── Header ────────────────────────────────────────────────────────────────────
st.title("PCOS screening companion")
st.markdown(
    "Checks your answers against the **2023 International PCOS Guideline** criteria, estimates how often people "
    "with similar answers had PCOS, and quotes what the guideline recommends. "
    "<span class='fine'>Information to discuss with a clinician, not a diagnosis.</span>",
    unsafe_allow_html=True,
)

tab_check, tab_models, tab_guide, tab_cases = st.tabs(["Check", "How reliable is this?", "Ask the guideline", "Saved cases"])

# ── Check ─────────────────────────────────────────────────────────────────────
with tab_check:
    clinician = st.toggle("Clinician mode: add lab results, ultrasound and examination findings", value=False)
    with st.form("answers"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**About you**")
            age = st.number_input("Age (years)", 12, 60, 26)
            menarche = st.number_input("Years since your first period (optional)", 0, 50, value=None,
                                       help="Used for the guideline's age-specific rules. Leave empty if unsure.")
            h = st.number_input("Height (cm)", 120.0, 210.0, value=None)
            w = st.number_input("Weight (kg)", 25.0, 250.0, value=None)
        with c2:
            st.markdown("**Your cycles**")
            cyc_len = st.number_input("Usual cycle length (days, optional)", 10, 120, value=None,
                                      help="From the first day of one period to the first day of the next.")
            irregular = st.selectbox("Are your cycles irregular?", YN)
            per_year = st.number_input("Periods in the last 12 months (optional)", 0, 20, value=None)
            long_gap = st.selectbox("Any gap of more than 90 days between periods?", YN)
        with c3:
            st.markdown("**Signs and lifestyle**")
            hirs = st.selectbox("Excess hair on face, chest or belly", YN)
            acne = st.selectbox("Persistent acne", YN)
            hair_loss = st.selectbox("Thinning scalp hair", YN)
            skin = st.selectbox("Dark, velvety skin (neck, armpits)", YN)
            gain = st.selectbox("Recent weight gain", YN)
            fast = st.selectbox("Fast food most weeks", YN)
            ex = st.selectbox("Regular exercise", YN)

        lab: dict[str, float | None] = {}
        upload = None
        if clinician:
            st.markdown("**Clinic findings** (leave empty if not done)")
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                lab["Follicles_L"] = st.number_input("Follicles, left ovary (2-9 mm)", 0, 60, value=None)
                lab["Follicles_R"] = st.number_input("Follicles, right ovary (2-9 mm)", 0, 60, value=None)
            with d2:
                lab["AMH"] = st.number_input("AMH (ng/mL)", 0.0, 60.0, value=None)
                lab["amh_cutoff"] = st.number_input("Lab's AMH cut-off for PCOM (ng/mL)", 0.0, 20.0, value=None)
            with d3:
                lh = st.number_input("LH (mIU/mL)", 0.0, 200.0, value=None)
                fsh = st.number_input("FSH (mIU/mL)", 0.0, 200.0, value=None)
                lab["LH_FSH"] = lh / fsh if lh is not None and fsh else None
                lab["mFG"] = st.number_input("Modified Ferriman-Gallwey score", 0, 36, value=None)
            with d4:
                lab["TSH"] = st.number_input("TSH (mIU/L)", 0.0, 50.0, value=None)
                lab["PRL"] = st.number_input("Prolactin (ng/mL)", 0.0, 300.0, value=None)
                waist = st.number_input("Waist (inches)", 15.0, 80.0, value=None)
                hip = st.number_input("Hip (inches)", 15.0, 80.0, value=None)
                lab["Waist_Hip"] = waist / hip if waist and hip else None
            andro = st.selectbox("Testosterone or free androgen index above the lab's range?", YN)
            lab["high_androgen_test"] = 1.0 if andro == "Yes" else None
            upload = st.file_uploader("Ultrasound frame (experimental, shown separately)", type=["png", "jpg", "jpeg"])
        save = st.checkbox("Save this case anonymously (a random code, no name) so a clinician can add the outcome later")
        go = st.form_submit_button("Check", type="primary", use_container_width=True)

    if go:
        bmi = w / (h / 100) ** 2 if h and w else None
        answers = {
            "Age": float(age), "BMI": bmi, "Cycle_Length": cyc_len, "Cycle_Irregular": yn(irregular),
            "Weight_Gain": yn(gain), "Hirsutism": yn(hirs), "Hair_Loss": yn(hair_loss), "Acne": yn(acne),
            "Skin_Darkening": yn(skin), "Fast_Food": yn(fast), "Exercise": yn(ex),
            "years_since_menarche": menarche, "cycles_per_year": per_year,
            "longest_cycle": 91.0 if long_gap == "Yes" else None, **lab,
        }
        answers = {k: v for k, v in answers.items() if v is not None}
        result = criteria.assess(answers)

        # 1. Guideline criteria
        colour = {"Meets two or more PCOS criteria": "#f6e3ee", "Features of PCOS in an adolescent": "#f6e3ee",
                  "Not enough information yet": "#f3ede3"}.get(result.verdict, "#e6f1ea")
        st.markdown(f"<div class='verdict' style='background:{colour}'><b>{result.verdict}</b>{result.detail}</div>",
                    unsafe_allow_html=True)
        cols = st.columns(3)
        label = {"met": "MET", "not_met": "NOT MET", "unknown": "NOT SETTLED"}
        for col, c in zip(cols, result.criteria):
            nxt = f"<p class='fine'><b>Next step:</b> {c.next_step}</p>" if c.next_step else ""
            col.markdown(f"<div class='crit'><div class='st {c.status}'>{label[c.status]}</div><b>{c.title}</b>"
                         f"<p>{' '.join(c.reasons) or 'Nothing entered for this yet.'}</p>{nxt}"
                         f"<span class='pg'>Guideline p.{c.page}</span></div>", unsafe_allow_html=True)
        with st.expander("Other causes a clinician rules out first (guideline p.4)"):
            for e in result.exclusions:
                st.markdown(f"- {e}")

        # 2. Model estimate
        st.subheader("How often people with similar answers had PCOS")
        feats = tuple(f for f in [x.name for x in data.FEATURES] if f in answers)
        model = model_for(feats)
        est = model.predict(answers)
        band, words = models.band(est["risk"])
        n_on = int(round(est["risk"] * 100))
        m1, m2 = st.columns([1.1, 1])
        with m1:
            st.markdown(f"### {pct(est['risk'])} <span class='fine'>(likely range {pct(est['lo'])}–{pct(est['hi'])})</span>",
                        unsafe_allow_html=True)
            st.markdown(f"{words} Out of 100 patients in the training data with answers like yours, about "
                        f"**{n_on}** had PCOS.")
            st.markdown("<div class='dots'>" + "".join(f"<i class='{'on' if i < n_on else ''}'></i>" for i in range(100))
                        + "</div>", unsafe_allow_html=True)
            mt = model.metrics
            st.markdown(
                f"<p class='fine'>Model trained on the {len(feats)} answers you gave, from {mt.n} patients at one hospital in "
                f"Kerala, India. On patients it had not seen it found {pct(mt.sensitivity)} of PCOS cases and correctly "
                f"cleared {pct(mt.specificity)} of others (AUC {mt.auc:.2f}, 95% CI {mt.auc_lo:.2f}–{mt.auc_hi:.2f}). "
                f"The range shows how much the estimate moves when the model is retrained on resampled data.</p>",
                unsafe_allow_html=True)
        with m2:
            contrib = pd.DataFrame(model.contributions(answers)[:8], columns=["feature", "push"])
            contrib["label"] = contrib["feature"].map(lambda f: data.BY_NAME[f].label)
            contrib["direction"] = np.where(contrib["push"] > 0, "raised the estimate", "lowered the estimate")
            chart = alt.Chart(contrib).mark_bar(cornerRadius=4).encode(
                x=alt.X("push:Q", title="Effect on the estimate (log-odds)"),
                y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["raised the estimate", "lowered the estimate"],
                                                               range=["#8a2d5c", "#5b8f74"]), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["label", alt.Tooltip("push:Q", format=".2f")],
            ).properties(height=34 * len(contrib) + 20, title="What moved the estimate")
            st.altair_chart(chart, use_container_width=True)

        # 3. Experimental ultrasound
        try:
            import torch  # noqa: F401

            from pcos import imaging
        except ImportError:
            imaging = None
        if upload is not None and imaging is None:
            st.info("The experimental ultrasound model needs PyTorch: pip install -r requirements-imaging.txt")
        if upload is not None and imaging is not None:
            st.subheader("Ultrasound frame (experimental)")
            img = Image.open(upload)
            if not imaging.looks_like_ultrasound(img):
                st.warning("This doesn't look like an ultrasound frame (it's in colour), so it wasn't analysed.")
            else:
                out = imaging.predict(image_model(), img)
                u1, u2 = st.columns(2)
                u1.image(img, caption="Uploaded frame", use_container_width=True)
                u2.image(out["overlay"], caption="Where the network looked (Grad-CAM)", use_container_width=True)
                st.info(f"The image network scores this frame {pct(out['prob'])} PCOS-like. Its accuracy is unverified: "
                        "it was trained on a public image set that could not be checked for duplicate frames, and it "
                        "scores pure noise as 66% PCOS-like. It is not part of the estimate above. Follicle counting "
                        "by a sonographer is what the guideline uses (p.10-11).")

        # 4. Guideline
        st.subheader("What the guideline says for you")
        met_keys = {c.key for c in result.criteria if c.status == "met"}
        for heading, query in guideline.topics_for(answers, met_keys):
            found = guideline.search(query, k=2)
            with st.expander(heading, expanded=heading == "How PCOS is diagnosed"):
                for p in found:
                    st.markdown(f"<div class='quote'>{p.readable[:900]}</div><span class='pg'>p.{p.page}</span>",
                                unsafe_allow_html=True)
        st.caption(f"Quoted from: {guideline.SOURCE}. Monash University, 2023.")

        if save:
            with store.connect() as con:
                code = store.save(con, answers, est["risk"], result.met)
            st.success(f"Saved anonymously. Case code: **{code}**. Give this code to your clinician if you want "
                       "them to record the outcome.")

# ── Models ────────────────────────────────────────────────────────────────────
with tab_models:
    st.subheader("How reliable is the estimate?")
    st.markdown("Every number here comes from **cross-validation**: each patient is scored by a model that never saw them.")
    X, y = dataset()
    rows = []
    for name, feats in (("Questionnaire only", tuple(data.SELF_FEATURES)),
                        ("Questionnaire + clinic results", tuple(data.SELF_FEATURES + data.CLINIC_FEATURES))):
        mt = model_for(feats).metrics
        rows.append({"Model": name, "Patients": mt.n, "AUC (95% CI)": f"{mt.auc:.2f} ({mt.auc_lo:.2f}–{mt.auc_hi:.2f})",
                     "Finds PCOS cases": pct(mt.sensitivity), "Clears non-PCOS": pct(mt.specificity),
                     "Brier score": f"{mt.brier:.3f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    cal = []
    for name, feats in (("Questionnaire only", tuple(data.SELF_FEATURES)),
                        ("With clinic results", tuple(data.SELF_FEATURES + data.CLINIC_FEATURES))):
        cal += [{"model": name, "predicted": p, "observed": o, "patients": n} for p, o, n in model_for(feats).metrics.calibration]
    cal_df = pd.DataFrame(cal)
    line = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#999").encode(x="x", y="y")
    pts = alt.Chart(cal_df).mark_line(point=True).encode(
        x=alt.X("predicted:Q", title="Predicted chance of PCOS", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Share who actually had PCOS", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", scale=alt.Scale(range=["#8a2d5c", "#5b8f74"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["model", alt.Tooltip("predicted:Q", format=".0%"), alt.Tooltip("observed:Q", format=".0%"), "patients"])
    st.markdown("**Calibration: when the model says 40%, do about 40% have PCOS?**")
    st.altair_chart((line + pts).properties(height=320), use_container_width=True)
    st.markdown("""
**Limits you should know**
- One hospital in Kerala, India, 541 patients (177 with PCOS). Results may not carry over to other populations.
- Labels are the hospital's diagnoses. The dataset has no testosterone measurements.
- Questionnaire answers in the dataset were recorded by clinicians, not typed by patients.
- The ultrasound network is experimental and kept out of the estimate (see the Check tab).

**What changed from v1** — the image model no longer overrides everything (it got 99.99% of the weight because
ResNet18 has no dropout); the "95% confidence interval" is now a real bootstrap range instead of input jitter;
reported accuracy is out-of-sample (v1 scored patients it trained on); BMI is computed from height and weight
(v1 filled 299 of 541 BMIs with the median because the CSV held broken Excel formulas); champion vs challenger
no longer retrains the champion while "testing" it; no names are stored.
""")
    st.caption(f"Version {__version__}")

# ── Guideline search ─────────────────────────────────────────────────────────
with tab_guide:
    st.subheader("Ask the guideline")
    q = st.text_input("Search the 2023 guideline summary", placeholder="e.g. Is metformin recommended? Can I use the pill for acne?")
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
            k1, k2 = st.columns([1, 1])
            with k1:
                st.markdown("**Record a confirmed outcome**")
                code = st.text_input("Case code", placeholder="ABCD-EFGH")
                outcome = st.radio("Outcome after full clinical assessment", ["PCOS", "No PCOS"], horizontal=True)
                if st.button("Save outcome") and code:
                    st.success("Saved.") if store.record_outcome(con, code, outcome) else st.error("No case with that code.")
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
