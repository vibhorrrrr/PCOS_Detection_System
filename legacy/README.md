# Legacy (v1) scripts

Kept for reference; the v2 app does not use them.

- `train_lifestyle.py`, `build_rag.py`: v1 training and FAISS index builder. v2 trains inside `pcos/models.py` and
  searches the guideline with TF-IDF (`pcos/guideline.py`), so no pickled index is loaded
  (v1 used `allow_dangerous_deserialization=True`).
- `research_experiments.py`, `rag_safety_eval.py`: v1 research experiments. Note that they read BMI and the
  ratio columns directly from the CSV, where most values are broken Excel formulas (`#NAME?`); see
  `pcos/data.py` for the corrected loading.
