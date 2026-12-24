from pcos import criteria, ui


def test_venn_reflects_each_criterion():
    svg = ui.venn(criteria.assess({"Cycle_Length": 45, "Hirsutism": 1}))
    assert svg.count("MET</text>") == 2 and "2 of 3 met" in svg and "NOT SETTLED" in svg
    assert "0 of 3" in ui.venn(criteria.assess({}))


def test_cycle_strip_marks_out_of_range_cycles():
    assert "outside the normal range" in ui.cycle_strip(45)
    assert "within range" in ui.cycle_strip(28)
    assert "within range" in ui.cycle_strip(40, years_since_menarche=2)   # 45-day limit early on
    assert "to see it drawn" in ui.cycle_strip(None)


def test_people_counts_estimate_and_range():
    html = ui.people(0.3, 0.2, 0.45)
    assert html.count('class="on"') == 30 and html.count('class="maybe"') == 15
