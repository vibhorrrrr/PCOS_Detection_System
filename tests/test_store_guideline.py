import json
import sqlite3

from pcos import guideline, store


def test_store_keeps_no_names(tmp_path):
    con = store.connect(tmp_path / "c.db")
    code = store.save(con, {"Age": 30.0, "Hirsutism": 1.0, "name": "Ana Lima"}, 0.42, 2)
    row = sqlite3.connect(tmp_path / "c.db").execute("SELECT * FROM cases").fetchone()
    assert "Ana" not in json.dumps(row)
    assert store.record_outcome(con, code.lower(), "PCOS")
    assert store.cases(con, with_outcome=True)[0]["outcome"] == "PCOS"
    assert not store.record_outcome(con, "NOPE-NOPE", "PCOS")


def test_guideline_search_returns_pages():
    hits = guideline.search("follicle number per ovary threshold", k=2)
    assert hits and hits[0].page == 10 and "20" in hits[0].text
    assert any(h.page == 7 for h in guideline.search("irregular menstrual cycles defined 35 days", k=3))


def test_ai_summary_is_off_without_a_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert guideline.ai_summary("q", guideline.search("metformin", 2)) is None
