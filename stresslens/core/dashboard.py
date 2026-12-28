"""
Pure data-shaping helpers for the StressLens Phase 4 Dashboard.

Keeping chart/summary preparation separate from Streamlit UI code makes it
easy to read, explain, and unit-test in Phase 5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import PROJECT_ROOT
from core.questionnaires import AREAS

PHASE1_REPORT_PATH = PROJECT_ROOT / "outputs" / "phase1_report.json"


def build_weekly_trends_df(checkins: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert weekly check-ins (newest first from SQLite) into a chronological
    (oldest -> newest) DataFrame suitable for line charts and tables.
    """
    if not checkins:
        return pd.DataFrame()

    ordered = list(reversed(checkins))
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(ordered, start=1):
        row: dict[str, Any] = {
            "Entry": f"#{idx} ({c['week_label']})",
            "Week": c["week_label"],
            "Submitted": c["submitted_at"][:10],
            "Overall (10-50)": int(c["overall_total"]),
            "Low Mood (1-5)": int(c["low_mood_score"]),
            "Loneliness (1-5)": int(c["loneliness_score"]),
            "Top Area(s)": ", ".join(c["top_areas"]),
            "Safety Flag": c["safety_level"],
        }
        for area in AREAS:
            row[area] = int(c["area_scores"][area]["score"])
        rows.append(row)

    return pd.DataFrame(rows)


def build_pss10_history_df(history: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert PSS-10 submissions (newest first from SQLite) into a chronological
    (oldest -> newest) DataFrame.
    """
    if not history:
        return pd.DataFrame()

    ordered = list(reversed(history))
    rows = [
        {
            "Entry": f"#{idx} ({h['submitted_at'][:10]})",
            "Date": h["submitted_at"][:10],
            "Total Score (0-40)": int(h["total_score"]),
            "Band": h["severity_band"],
        }
        for idx, h in enumerate(ordered, start=1)
    ]
    return pd.DataFrame(rows)


def build_action_summary(action_history: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute simple, factual counts from action_plans rows.
    Never invents averages when there are no reviewed plans.
    """
    reviewed = [p for p in action_history if p["status"] == "reviewed"]
    active = [p for p in action_history if p["status"] == "active"]

    adherence_counts = {"Yes": 0, "Partly": 0, "No": 0}
    decision_counts = {"keep": 0, "change": 0}
    deltas_done: list[int] = []
    deltas_skipped: list[int] = []

    for p in reviewed:
        adh = p.get("adherence")
        if adh in adherence_counts:
            adherence_counts[adh] += 1
        dec = p.get("decision")
        if dec in decision_counts:
            decision_counts[dec] += 1
        delta = p.get("area_delta")
        if delta is not None:
            if adh in ("Yes", "Partly"):
                deltas_done.append(int(delta))
            elif adh == "No":
                deltas_skipped.append(int(delta))

    return {
        "total_plans": len(action_history),
        "active_count": len(active),
        "reviewed_count": len(reviewed),
        "adherence_counts": adherence_counts,
        "decision_counts": decision_counts,
        "avg_area_delta_when_done": (
            round(sum(deltas_done) / len(deltas_done), 2) if deltas_done else None
        ),
        "avg_area_delta_when_skipped": (
            round(sum(deltas_skipped) / len(deltas_skipped), 2)
            if deltas_skipped
            else None
        ),
    }


def load_phase1_report(path: Path = PHASE1_REPORT_PATH) -> dict[str, Any] | None:
    """Load the saved Phase 1 JSON report without hardcoding any metric."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
