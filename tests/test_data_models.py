
from pcos import data, models, registry


def test_broken_excel_columns_are_recomputed():
    X, y = data.load()
    assert len(X) == 541 and int(y.sum()) == 177
    assert X["BMI"].notna().all() and X["Waist_Hip"].notna().all()   # v1 had 299 / 532 missing
    assert X["BMI"].between(12, 45).all()
    assert set(X["Cycle_Irregular"].dropna().unique()) <= {0.0, 1.0}


def test_model_reports_out_of_sample_metrics_and_a_range():
    X, y = data.load()
    m = models.fit(X, y, ("Age", "BMI", "Cycle_Irregular", "Hirsutism"), n_boot=8)
    assert 0.7 < m.metrics.auc < 0.95 and m.metrics.auc_lo < m.metrics.auc < m.metrics.auc_hi
    est = m.predict({"Age": 25, "BMI": 30, "Cycle_Irregular": 1, "Hirsutism": 1})
    assert est["lo"] <= est["risk"] <= est["hi"] and est["hi"] - est["lo"] > 0
    low = m.predict({"Age": 25, "BMI": 21, "Cycle_Irregular": 0, "Hirsutism": 0})
    assert low["risk"] < est["risk"]
    names = [f for f, _ in m.contributions({"Age": 25, "BMI": 30, "Cycle_Irregular": 1, "Hirsutism": 1})]
    assert sorted(names) == sorted(m.features)


def test_missing_answers_are_allowed():
    X, y = data.load()
    m = models.fit(X, y, ("Age", "Hirsutism"), n_boot=4)
    assert 0 <= m.predict({"Age": 30})["risk"] <= 1


def test_champion_is_scored_without_retraining():
    X, y = data.load()
    champ = models.fit(X, y, ("Age", "Cycle_Irregular", "Hirsutism"), n_boot=4)
    before = champ.full.get_booster().get_dump()
    local, outcome = X.iloc[:120][list(champ.features)], y.iloc[:120]
    cmp = registry.compare(champ, local, outcome)
    assert champ.full.get_booster().get_dump() == before
    assert cmp.champion_auc is not None and 0.5 < cmp.champion_auc <= 1


def test_comparison_needs_enough_cases():
    X, y = data.load()
    champ = models.fit(X, y, ("Age", "Hirsutism"), n_boot=2)
    cmp = registry.compare(champ, X.iloc[:20][["Age", "Hirsutism"]], y.iloc[:20])
    assert cmp.champion_auc is None and not cmp.recommend_challenger
