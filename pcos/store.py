"""Local case store. Saves nothing that identifies a person: a random case code, the answers and
the estimates. Cases are only saved when the user ticks "save this case"."""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "cases.db"

SCHEMA = """CREATE TABLE IF NOT EXISTS cases (
    code TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    answers TEXT NOT NULL,
    risk REAL NOT NULL,
    criteria_met INTEGER NOT NULL,
    outcome TEXT CHECK (outcome IN ('PCOS', 'No PCOS')),
    outcome_at TEXT
)"""


def connect(path: Path | str = DB) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def new_code() -> str:
    """Short, unguessable, readable aloud (no 0/O or 1/I)."""
    alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    return "-".join("".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(2))


def save(con: sqlite3.Connection, answers: dict, risk: float, criteria_met: int) -> str:
    code = new_code()
    clean = {k: v for k, v in answers.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    con.execute("INSERT INTO cases (code, created, answers, risk, criteria_met) VALUES (?, ?, ?, ?, ?)",
                (code, datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(clean), risk, criteria_met))
    con.commit()
    return code


def record_outcome(con: sqlite3.Connection, code: str, outcome: str) -> bool:
    cur = con.execute("UPDATE cases SET outcome = ?, outcome_at = ? WHERE code = ?",
                      (outcome, datetime.now(timezone.utc).isoformat(timespec="seconds"), code.strip().upper()))
    con.commit()
    return cur.rowcount == 1


def cases(con: sqlite3.Connection, with_outcome: bool | None = None) -> list[dict]:
    q = "SELECT code, created, answers, risk, criteria_met, outcome FROM cases"
    if with_outcome is True:
        q += " WHERE outcome IS NOT NULL"
    elif with_outcome is False:
        q += " WHERE outcome IS NULL"
    rows = con.execute(q + " ORDER BY created DESC").fetchall()
    return [{"code": r[0], "created": r[1], "answers": json.loads(r[2]), "risk": r[3], "criteria_met": r[4], "outcome": r[5]}
            for r in rows]
