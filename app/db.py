import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "assessments.db"


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            region_type TEXT NOT NULL,
            risk_tier TEXT NOT NULL,
            vulnerability_index REAL NOT NULL,
            input_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def log_assessment(features: dict, risk_tier: str, vulnerability_index: float) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO assessments (created_at, region_type, risk_tier, vulnerability_index, input_json) VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                features["region_type"],
                risk_tier,
                vulnerability_index,
                json.dumps(features),
            ),
        )
        return int(cur.lastrowid)


def list_assessments(limit: int = 50) -> list:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, created_at, region_type, risk_tier, vulnerability_index, input_json FROM assessments ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "region_type": r["region_type"],
            "risk_tier": r["risk_tier"],
            "vulnerability_index": r["vulnerability_index"],
            "input": json.loads(r["input_json"]),
        }
        for r in rows
    ]


def delete_assessment(assessment_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM assessments WHERE id = ?", (assessment_id,))
        return cur.rowcount > 0
