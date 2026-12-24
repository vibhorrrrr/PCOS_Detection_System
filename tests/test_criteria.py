from pcos.criteria import assess


def status(p, key):
    return {c.key: c.status for c in assess(p).criteria}[key]


def test_cycle_thresholds_follow_the_guideline():
    assert status({"Cycle_Length": 36}, "ovulatory") == "met"          # > 35 days
    assert status({"Cycle_Length": 35}, "ovulatory") == "not_met"
    assert status({"Cycle_Length": 20}, "ovulatory") == "met"          # < 21 days
    assert status({"Cycle_Length": 40, "years_since_menarche": 2}, "ovulatory") == "not_met"  # 1-3 years: > 45
    assert status({"Cycle_Length": 46, "years_since_menarche": 2}, "ovulatory") == "met"
    assert status({"Cycle_Length": 60, "years_since_menarche": 0.5}, "ovulatory") == "not_met"  # first year is normal
    assert status({"cycles_per_year": 7}, "ovulatory") == "met"
    assert status({"longest_cycle": 91}, "ovulatory") == "met"
    assert status({}, "ovulatory") == "unknown"


def test_acne_or_hair_loss_alone_does_not_settle_hyperandrogenism():
    assert status({"Hirsutism": 1}, "androgen") == "met"
    assert status({"Acne": 1}, "androgen") == "unknown"
    assert status({"Acne": 1, "Hair_Loss": 1}, "androgen") == "unknown"
    assert status({"Acne": 1, "high_androgen_test": 1}, "androgen") == "met"
    assert status({"Hirsutism": 0, "Acne": 0}, "androgen") == "not_met"
    assert status({"mFG": 6}, "androgen") == "met"


def test_ovaries_use_follicle_threshold_and_lab_specific_amh():
    assert status({"Follicles_L": 20}, "ovaries") == "met"
    assert status({"Follicles_L": 12, "Follicles_R": 19}, "ovaries") == "not_met"
    assert status({"AMH": 6.0}, "ovaries") == "unknown"                 # no cut-off: can't judge
    assert status({"AMH": 6.0, "amh_cutoff": 4.5}, "ovaries") == "met"
    assert status({"Follicles_L": 30, "years_since_menarche": 5}, "ovaries") == "not_met"  # adolescents: not used


def test_verdicts():
    a = assess({"Cycle_Length": 45, "Hirsutism": 1})
    assert a.met == 2 and a.verdict == "Meets two or more PCOS criteria"
    teen = assess({"Cycle_Length": 45, "Hirsutism": 1, "years_since_menarche": 4})
    assert teen.adolescent and teen.verdict == "Features of PCOS in an adolescent"
    assert assess({"Hirsutism": 1}).verdict == "Not enough information yet"
    assert assess({"Cycle_Length": 28, "Hirsutism": 0, "Follicles_L": 5}).verdict.startswith("Does not meet")


def test_every_criterion_cites_a_page():
    for c in assess({"Cycle_Length": 45, "Hirsutism": 1, "AMH": 3}).criteria:
        assert c.page > 0
