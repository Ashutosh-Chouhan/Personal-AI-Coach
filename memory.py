"""Everything the coach remembers between sessions, in one SQLite file.

A fresh connection is opened per operation rather than caching one on the
object. Streamlit runs script reruns on different threads, and a shared
sqlite3 connection across threads is exactly the kind of bug that only shows
up once you have real data in the file.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence

from config import ensure_dirs, settings

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mode        TEXT    NOT NULL,
    kind        TEXT,
    language    TEXT,
    started_at  TEXT    NOT NULL,
    ended_at    TEXT
);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL,
    technical   REAL,
    communication REAL,
    structure   REAL,
    feedback    TEXT,
    topics      TEXT,
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind          TEXT,
    technical     REAL,
    communication REAL,
    structure     REAL,
    overall       REAL,
    strengths     TEXT,
    weaknesses    TEXT,
    recommended   TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weak_topics (
    topic      TEXT PRIMARY KEY,
    hits       INTEGER NOT NULL DEFAULT 0,
    last_seen  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS speaking (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    wpm         REAL,
    fillers     INTEGER,
    filler_rate REAL,
    duration    REAL,
    pauses      INTEGER,
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at);
"""


@dataclass
class Report:
    kind: str = ""
    technical: float = 0.0
    communication: float = 0.0
    structure: float = 0.0
    overall: float = 0.0
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    recommended: list[str] = field(default_factory=list)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Memory:
    def __init__(self, path: Path | None = None) -> None:
        ensure_dirs()
        self.path = path or settings.db_path
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- sessions ----------------------------------------------------------

    def start_session(self, mode: str, kind: str = "", language: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (mode, kind, language, started_at) "
                "VALUES (?,?,?,?)",
                (mode, kind, language, _now()),
            )
            return int(cur.lastrowid)

    def end_session(self, session_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at=? WHERE id=?", (_now(), session_id)
            )

    # -- turns -------------------------------------------------------------

    def add_turn(
        self,
        session_id: int,
        question: str,
        answer: str,
        technical: float | None = None,
        communication: float | None = None,
        structure: float | None = None,
        feedback: str = "",
        topics: Sequence[str] = (),
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO turns (session_id, question, answer, technical, "
                "communication, structure, feedback, topics, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (session_id, question, answer, technical, communication,
                 structure, feedback, json.dumps(list(topics)), _now()),
            )

    def turns(self, session_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id=? ORDER BY id", (session_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- reports -----------------------------------------------------------

    def save_report(self, session_id: int, report: Report) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO reports (session_id, kind, technical, communication, "
                "structure, overall, strengths, weaknesses, recommended, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (session_id, report.kind, report.technical, report.communication,
                 report.structure, report.overall,
                 json.dumps(report.strengths), json.dumps(report.weaknesses),
                 json.dumps(report.recommended), _now()),
            )

    def reports(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            for key in ("strengths", "weaknesses", "recommended"):
                item[key] = json.loads(item[key] or "[]")
            out.append(item)
        return out

    # -- weak topics -------------------------------------------------------

    def bump_weak(self, topics: Sequence[str]) -> None:
        cleaned = [t.strip().lower() for t in topics if t and t.strip()]
        if not cleaned:
            return
        with self._connect() as conn:
            for topic in cleaned:
                conn.execute(
                    "INSERT INTO weak_topics (topic, hits, last_seen) VALUES (?,1,?) "
                    "ON CONFLICT(topic) DO UPDATE SET hits=hits+1, last_seen=excluded.last_seen",
                    (topic[:80], _now()),
                )

    def weak_topics(self, limit: int = 15) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM weak_topics ORDER BY hits DESC, last_seen DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- speaking ----------------------------------------------------------

    def add_speaking(self, session_id: int | None, metrics) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO speaking (session_id, wpm, fillers, filler_rate, "
                "duration, pauses, created_at) VALUES (?,?,?,?,?,?,?)",
                (session_id, metrics.wpm, metrics.filler_count,
                 metrics.filler_rate, metrics.duration, metrics.long_pauses, _now()),
            )

    def speaking_history(self, limit: int = 30) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM speaking ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- summary + maintenance --------------------------------------------

    def summary(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n, AVG(overall) AS avg_overall, "
                "AVG(technical) AS avg_tech, AVG(communication) AS avg_comm "
                "FROM reports"
            ).fetchone()
            speak = conn.execute(
                "SELECT AVG(wpm) AS avg_wpm, AVG(filler_rate) AS avg_filler "
                "FROM speaking"
            ).fetchone()
        return {
            "interviews": row["n"] or 0,
            "avg_overall": row["avg_overall"],
            "avg_technical": row["avg_tech"],
            "avg_communication": row["avg_comm"],
            "avg_wpm": speak["avg_wpm"],
            "avg_filler_rate": speak["avg_filler"],
        }

    def clear_all(self) -> None:
        with self._connect() as conn:
            for table in ("speaking", "reports", "turns", "weak_topics", "sessions"):
                conn.execute(f"DELETE FROM {table}")
