"""Store question history in SQLite, separate from DuckLake."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .ask import Answer


def history_path(root: Path) -> Path:
    return root.parent / "history.sqlite3"


def save_question(
    root: Path,
    question: str,
    answer: Answer,
    snapshot: int | None = None,
    commit: str | None = None,
) -> None:
    path = history_path(root)

    with sqlite3.connect(path) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                asked_at TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations TEXT NOT NULL,
                snapshot INTEGER,
                commit_hash TEXT
            )
        """)

        citations = [
            {
                "object": claim.object,
                "evidence": claim.evidence,
            }
            for claim in answer.claims
        ]

        con.execute(
            """
            INSERT INTO questions (
                asked_at, question, answer,
                citations, snapshot, commit_hash
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """,
            (
                datetime.now(timezone.utc).isoformat(),
                question,
                answer.model_dump_json(),
                json.dumps(citations),
                snapshot,
                commit,
            ),
        )


def list_history(root: Path) -> list[dict]:
    path = history_path(root)

    if not path.exists():
        return []

    with sqlite3.connect(path) as con:
        con.row_factory = sqlite3.Row

        rows = con.execute("""
            SELECT id, asked_at, question, answer,
                   citations, snapshot, commit_hash
            FROM questions
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]
