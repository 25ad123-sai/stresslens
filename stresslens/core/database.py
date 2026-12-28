"""
SQLite storage layer for StressLens.

Privacy principles:
- Only an anonymous random ID (e.g., SL-8A4F2C) is stored — no name, email, or phone.
- Foreign keys with ON DELETE CASCADE guarantee that deleting a user removes
  ALL their questionnaires, check-ins, and future action logs.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from core.config import DB_PATH


@contextmanager
def _connect(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open SQLite connection with FK checks, commit/rollback, and guaranteed close."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                anon_id TEXT PRIMARY KEY,
                consented_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pss10_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                responses_json TEXT NOT NULL,
                scored_items_json TEXT NOT NULL,
                total_score INTEGER NOT NULL,
                severity_band TEXT NOT NULL,
                FOREIGN KEY (anon_id) REFERENCES users (anon_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS weekly_checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                week_label TEXT NOT NULL,
                responses_json TEXT NOT NULL,
                area_scores_json TEXT NOT NULL,
                top_areas_json TEXT NOT NULL,
                overall_total INTEGER NOT NULL,
                low_mood_score INTEGER NOT NULL,
                loneliness_score INTEGER NOT NULL,
                safety_level TEXT NOT NULL,
                safety_reasons_json TEXT NOT NULL,
                FOREIGN KEY (anon_id) REFERENCES users (anon_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS action_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id TEXT NOT NULL,
                checkin_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                area TEXT NOT NULL,
                action_id TEXT NOT NULL,
                action_title TEXT NOT NULL,
                action_step TEXT NOT NULL,
                why TEXT NOT NULL,
                selection_reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                adherence TEXT,
                followup_checkin_id INTEGER,
                previous_area_score INTEGER,
                followup_area_score INTEGER,
                area_delta INTEGER,
                previous_overall_total INTEGER,
                followup_overall_total INTEGER,
                overall_delta INTEGER,
                decision TEXT,
                decision_reason TEXT,
                reviewed_at TEXT,
                FOREIGN KEY (anon_id) REFERENCES users (anon_id) ON DELETE CASCADE,
                FOREIGN KEY (checkin_id) REFERENCES weekly_checkins (id) ON DELETE CASCADE
            );
            """
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def generate_anon_id(db_path: Path = DB_PATH) -> str:
    """Generate a unique short anonymous ID like SL-A3F91C."""
    for _ in range(20):
        candidate = f"SL-{secrets.token_hex(3).upper()}"
        if not user_exists(candidate, db_path=db_path):
            return candidate
    raise RuntimeError("Could not generate a unique anonymous ID.")


def create_user(anon_id: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Register a consented anonymous user."""
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO users (anon_id, consented_at, created_at) VALUES (?, ?, ?)",
            (anon_id.strip().upper(), now, now),
        )
    return {"anon_id": anon_id.strip().upper(), "consented_at": now, "created_at": now}


def user_exists(anon_id: str, db_path: Path = DB_PATH) -> bool:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM users WHERE anon_id = ?",
            (anon_id.strip().upper(),),
        ).fetchone()
    return row is not None


def delete_user_data(anon_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete the user and ALL associated records (via ON DELETE CASCADE)."""
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM users WHERE anon_id = ?",
            (anon_id.strip().upper(),),
        )
        return cur.rowcount > 0


def save_pss10_submission(
    anon_id: str,
    responses: dict[int, int],
    result: dict[str, Any],
    submitted_at: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    ts = submitted_at or _utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO pss10_submissions
                (anon_id, submitted_at, responses_json, scored_items_json, total_score, severity_band)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                anon_id.strip().upper(),
                ts,
                json.dumps({str(k): int(v) for k, v in responses.items()}),
                json.dumps(result["scored_items"]),
                int(result["total_score"]),
                str(result["severity_band"]),
            ),
        )
        return int(cur.lastrowid)


def get_pss10_history(anon_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return all PSS-10 submissions for a user, newest first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM pss10_submissions
            WHERE anon_id = ?
            ORDER BY submitted_at DESC, id DESC
            """,
            (anon_id.strip().upper(),),
        ).fetchall()

    out = []
    for r in rows:
        out.append(
            {
                "id": int(r["id"]),
                "anon_id": r["anon_id"],
                "submitted_at": r["submitted_at"],
                "responses": json.loads(r["responses_json"]),
                "scored_items": json.loads(r["scored_items_json"]),
                "total_score": int(r["total_score"]),
                "severity_band": r["severity_band"],
            }
        )
    return out


def save_weekly_checkin(
    anon_id: str,
    responses: dict[str, int],
    scoring_result: dict[str, Any],
    safety_result: dict[str, Any],
    week_label: str | None = None,
    submitted_at: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    ts = submitted_at or _utc_now_iso()
    dt = datetime.fromisoformat(ts)
    label = week_label or f"{dt.isocalendar().year}-W{dt.isocalendar().week:02d}"

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO weekly_checkins
                (anon_id, submitted_at, week_label, responses_json, area_scores_json,
                 top_areas_json, overall_total, low_mood_score, loneliness_score,
                 safety_level, safety_reasons_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                anon_id.strip().upper(),
                ts,
                label,
                json.dumps({k: int(v) for k, v in responses.items()}),
                json.dumps(scoring_result["area_scores"]),
                json.dumps(scoring_result["top_areas"]),
                int(scoring_result["overall_total"]),
                int(scoring_result["low_mood_score"]),
                int(scoring_result["loneliness_score"]),
                str(safety_result["level"]),
                json.dumps(safety_result["reasons"]),
            ),
        )
        return int(cur.lastrowid)


def get_weekly_checkins(anon_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return all weekly check-ins for a user, newest first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM weekly_checkins
            WHERE anon_id = ?
            ORDER BY submitted_at DESC, id DESC
            """,
            (anon_id.strip().upper(),),
        ).fetchall()

    out = []
    for r in rows:
        out.append(
            {
                "id": int(r["id"]),
                "anon_id": r["anon_id"],
                "submitted_at": r["submitted_at"],
                "week_label": r["week_label"],
                "responses": json.loads(r["responses_json"]),
                "area_scores": json.loads(r["area_scores_json"]),
                "top_areas": json.loads(r["top_areas_json"]),
                "overall_total": int(r["overall_total"]),
                "low_mood_score": int(r["low_mood_score"]),
                "loneliness_score": int(r["loneliness_score"]),
                "safety_level": r["safety_level"],
                "safety_reasons": json.loads(r["safety_reasons_json"]),
            }
        )
    return out


def save_action_plan(
    anon_id: str,
    checkin_id: int,
    action: dict[str, Any],
    created_at: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Save a new active weekly action plan linked to a check-in."""
    ts = created_at or _utc_now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO action_plans
                (anon_id, checkin_id, created_at, area, action_id, action_title,
                 action_step, why, selection_reason, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')
            """,
            (
                anon_id.strip().upper(),
                int(checkin_id),
                ts,
                str(action["area"]),
                str(action["action_id"]),
                str(action["action_title"]),
                str(action["action_step"]),
                str(action.get("why", "")),
                str(action["selection_reason"]),
            ),
        )
        return int(cur.lastrowid)


def get_active_action_plan(
    anon_id: str, db_path: Path = DB_PATH
) -> dict[str, Any] | None:
    """Return the user's most recent active action plan, or None."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM action_plans
            WHERE anon_id = ? AND status = 'active'
            ORDER BY id DESC
            LIMIT 1
            """,
            (anon_id.strip().upper(),),
        ).fetchone()
    return dict(row) if row else None


def review_action_plan(
    plan_id: int,
    followup_checkin_id: int,
    followup_result: dict[str, Any],
    reviewed_at: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Record the follow-up review (did you do it, score change, keep/change)."""
    ts = reviewed_at or _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE action_plans
            SET status = 'reviewed',
                adherence = ?,
                followup_checkin_id = ?,
                previous_area_score = ?,
                followup_area_score = ?,
                area_delta = ?,
                previous_overall_total = ?,
                followup_overall_total = ?,
                overall_delta = ?,
                decision = ?,
                decision_reason = ?,
                reviewed_at = ?
            WHERE id = ?
            """,
            (
                str(followup_result["adherence"]),
                int(followup_checkin_id),
                int(followup_result["previous_area_score"]),
                int(followup_result["followup_area_score"]),
                int(followup_result["area_delta"]),
                int(followup_result["previous_overall_total"]),
                int(followup_result["current_overall_total"]),
                int(followup_result["overall_delta"]),
                str(followup_result["decision"]),
                str(followup_result["decision_reason"]),
                ts,
                int(plan_id),
            ),
        )


def get_action_history(
    anon_id: str, db_path: Path = DB_PATH
) -> list[dict[str, Any]]:
    """Return all action plans (active and reviewed), newest first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM action_plans
            WHERE anon_id = ?
            ORDER BY id DESC
            """,
            (anon_id.strip().upper(),),
        ).fetchall()
    return [dict(r) for r in rows]
