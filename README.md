# PCOS screening companion (v2)

Checks a person's answers against the **2023 International Evidence-based Guideline** criteria for PCOS,
estimates how often people with similar answers had PCOS (with an honest uncertainty range), and quotes what the
guideline recommends, with page numbers.

**Try it live: https://pcos-companion.streamlit.app**

> Information to discuss with a clinician, not a diagnosis. PCOS is diagnosed by a clinician after ruling out
> other conditions.

![Guideline criteria for an example: two met, ultrasound not needed, each with its page](docs/result.png)

![The calibrated estimate with its range, a 100-person picture, and what moved it](docs/estimate.png)

## What it does

Everything updates live as you answer: tap chips instead of filling a form, watch three overlapping circles (one
per guideline criterion) fill in, see your cycle drawn against the guideline's normal 21-35 day window, and see
the estimate as 100 people with the uncertainty shaded in. A "what if" panel shows how the estimate responds to
one changed answer (an association, not a cause).


1. **Guideline criteria.** In adults, PCOS needs two of: ovulatory dysfunction, hyperandrogenism, and polycystic
   ovaries on ultrasound or a raised AMH (guideline p.4). Each criterion is shown as met, not met or not settled,
   with the reason, the next test that would settle it, and the page it comes from. The guideline's age rules are
   applied: irregular cycles are normal in the first year after the first period; ultrasound and AMH are not used
   within 8 years of it (p.4, p.7, p.11). Acne or hair loss without hirsutism are treated as weak signs, as the
   guideline says (p.9).
2. **A calibrated estimate.** An XGBoost model is trained on exactly the answers given. The percentage is
   calibrated ("40%" means about 40 in 100 similar patients had PCOS), the range comes from a bootstrap ensemble,
   and the chart shows which answers moved it (exact TreeSHAP contributions).
3. **What the guideline says.** Relevant passages from the guideline are quoted with page numbers. An optional
   AI summary (Gemini, with `GOOGLE_API_KEY`) may only paraphrase those passages, must cite their pages, and is
   discarded if it cites a page it was not given.
4. **Clinician mode.** Adds follicle counts, AMH with the lab's own cut-off, LH/FSH, TSH, prolactin, waist-to-hip
   ratio, the modified Ferriman-Gallwey score, and an experimental ultrasound view.
5. **Saved cases.** Optional, anonymous (a random code, no name). Behind `ADMIN_PASSCODE`, a clinician records the
   confirmed outcome, and a correctly evaluated champion/challenger check shows whether a locally retrained model
   is actually better.

## How good is it?

Cross-validated: every patient is scored by a model that never saw them. 541 patients, 177 with PCOS.

| Model | AUC (95% CI) | Finds PCOS cases | Clears non-PCOS | Brier |
|---|---|---|---|---|
| Questionnaire only | 0.89 (0.86–0.91) | 69% | 90% | 0.123 |
| Questionnaire + clinic results | 0.96 (0.94–0.97) | 82% | 94% | 0.075 |

Regenerate with `python -m scripts.model_card` (writes `reports/model_card.json`). The app's "How reliable is
this?" tab shows the same numbers and a calibration chart.

## What changed from v1, and why

Each of these was measured before fixing it:

| v1 behaviour | Effect | v2 |
|---|---|---|
| Fusion weighted each model by 1/uncertainty, using MC-dropout for the CNN, but ResNet18 has **no dropout layers** | The CNN's uncertainty was exactly 0, so an uploaded image got **99.99%** of the weight and overrode every answer | The image model is shown separately and never mixed into the estimate |
| "95% confidence interval" made by adding N(0, 0.02) noise to the inputs | Says nothing about model reliability (yes/no answers barely move) | Bootstrap ensemble range, plus out-of-sample AUC with its CI |
| Model scored on the patients it was trained on | AUC 0.96 shown; on unseen patients it is 0.89 | All reported metrics are cross-validated |
| BMI, waist:hip and FSH/LH read from CSV columns that are **broken Excel formulas** (`#NAME?`) | 299 of 541 BMIs silently replaced by the median | Recomputed from weight, height, waist, hip, LH and FSH |
| Champion/challenger called `cross_val_score` on the champion | That **retrains** the champion on local data, so the champion was never tested | Champion scored as-is; challenger by CV; promotion only when the AUC intervals do not overlap |
| "Clinical Diagnostic Report", "AI physician", tiers up to "Severe risk", LLM free to suggest drugs | Reads as a diagnosis and prescription | Guideline criteria and quoted recommendations; plain-language bands; no diagnosis |
| Patient names stored in plain text; admin panel open to anyone | Privacy risk | Anonymous codes only, saved by opt-in; admin behind a passcode |
| FAISS index loaded with `allow_dangerous_deserialization=True` | Loading a pickle can run arbitrary code | TF-IDF search over the guideline PDF, no pickles |
| Training script set the validation transform on the shared dataset | Augmentation was switched off for training too | Fixed, with near-duplicate frames grouped before the split |
| App stopped at start-up without a Google API key | Unusable without a key | Works fully offline; the key only adds the optional summary |
| 118 pinned packages | Slow, fragile installs | 8 direct dependencies; PyTorch optional |

## The ultrasound model

`models/resnet18_pcos.pth` is kept as an **experimental** view with Grad-CAM. Its accuracy is unverified here: the
training images are not in the repository, and public PCOS ultrasound sets are known to contain near-duplicate
frames, which inflates validation accuracy. As a sanity check, it scores an image of pure random noise as 66%
PCOS-like. Colour photos are rejected before analysis. `scripts/train_cnn.py` retrains it with near-duplicates
kept on one side of the split. The guideline's own ultrasound criterion is a follicle count of 20 or more per
ovary (p.10), which clinician mode accepts directly.

## Run it

```bash
pip install -r requirements.txt             # add -r requirements-imaging.txt for the ultrasound view
streamlit run app.py
```

Optional environment variables: `GOOGLE_API_KEY` (AI summary of guideline passages), `ADMIN_PASSCODE` (saved
cases area).

```bash
pip install -r requirements-dev.txt
pytest -q                                   # criteria rules, data fixes, models, store, guideline search
```

## Layout

```
app.py                 Streamlit interface
pcos/criteria.py       2023 guideline criteria, with page references
pcos/data.py           dataset loading, including the recomputed columns
pcos/models.py         calibrated XGBoost, bootstrap range, cross-validated metrics, TreeSHAP
pcos/guideline.py      passage search over the guideline PDF, optional grounded summary
pcos/imaging.py        experimental ResNet18 + Grad-CAM
pcos/registry.py       champion/challenger, evaluated without retraining the champion
pcos/store.py          anonymous case store (SQLite)
scripts/               model card, CNN training
legacy/                v1 scripts, kept for reference
```

## Limits

- One hospital in Kerala, India; 541 patients. Results may not transfer to other populations.
- Labels are that hospital's diagnoses; the dataset has no testosterone measurements, and its questionnaire answers
  were recorded by clinicians.
- The estimate describes patients in the training data with similar answers. It is not a diagnosis and should not
  delay seeing a clinician.

## Credits

Original project by [SNOW2160](https://github.com/SNOW2160/PCOS_Detection_System). Dataset: "PCOS without
infertility" (Kaggle, Kerala, India). Guideline: *International evidence-based guideline for the assessment and
management of polycystic ovary syndrome 2023* (summary), Monash University; quoted with page references.
