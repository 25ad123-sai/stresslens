"""
Transparent rule-based scoring for StressLens.

NO machine-learning model is used here. Every score, highest-area result,
monthly due date, and safety alert comes from simple, inspectable rules.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from core.config import (
    PSS10_BANDS,
    PSS10_REPEAT_DAYS,
    SAFETY_PERSISTENT_MIN,
    SAFETY_SINGLE_HIGH,
)
from core.questionnaires import (
    AREAS,
    PSS10_ITEMS,
    PSS10_LABEL_BY_VAL,
    PSS10_REVERSE_ITEMS,
    WEEKLY_ITEMS,
    WEEKLY_LABEL_BY_VAL,
)


def score_pss10(responses: dict[int, int]) -> dict[str, Any]:
    """
    Score the official PSS-10 questionnaire (range 0-40).

    - Expected keys: integers 1..10.
    - Expected values: integers 0..4.
    - Reverse-scored items: 4, 5, 7, 8 -> scored = 4 - raw.
    - Direct items: 1, 2, 3, 6, 9, 10 -> scored = raw.
    """
    scored_items: list[dict[str, Any]] = []
    total = 0

    for item in PSS10_ITEMS:
        num = item["number"]
        if num not in responses:
            raise ValueError(f"Missing response for PSS-10 item {num}.")
        raw = int(responses[num])
        if raw < 0 or raw > 4:
            raise ValueError(f"PSS-10 item {num} must be between 0 and 4, got {raw}.")

        is_rev = num in PSS10_REVERSE_ITEMS
        scored = (4 - raw) if is_rev else raw
        total += scored

        scored_items.append(
            {
                "number": num,
                "text": item["text"],
                "raw": raw,
                "raw_label": PSS10_LABEL_BY_VAL[raw],
                "reverse_scored": is_rev,
                "scored": scored,
            }
        )

    band = "Unknown"
    for low, high, label in PSS10_BANDS:
        if low <= total <= high:
            band = label
            break

    return {
        "total_score": total,
        "max_score": 40,
        "severity_band": band,
        "scored_items": scored_items,
    }


def check_pss10_due(last_submitted_at_iso: str | None) -> dict[str, Any]:
    """
    Check whether a monthly PSS-10 baseline is due (repeat every 30 days).
    """
    if not last_submitted_at_iso:
        return {
            "is_due": True,
            "days_since_last": None,
            "days_until_next": 0,
            "next_due_date": None,
            "status_text": "No PSS-10 baseline completed yet. Please take it now.",
        }

    last_dt = datetime.fromisoformat(last_submitted_at_iso)
    if last_dt.tzinfo is None:
        last_dt = last_dt.replace(tzinfo=timezone.utc)

    now_dt = datetime.now(timezone.utc)
    days_since = (now_dt - last_dt).days
    next_due_dt = last_dt + timedelta(days=PSS10_REPEAT_DAYS)
    days_until = max(0, PSS10_REPEAT_DAYS - days_since)
    is_due = days_since >= PSS10_REPEAT_DAYS

    if is_due:
        status_text = (
            f"Monthly PSS-10 repeat is due now (last taken {days_since} days ago)."
        )
    else:
        status_text = (
            f"Baseline up to date (taken {days_since} day(s) ago; "
            f"next monthly check due on {next_due_dt.strftime('%Y-%m-%d')}, "
            f"in {days_until} day(s))."
        )

    return {
        "is_due": is_due,
        "days_since_last": days_since,
        "days_until_next": days_until,
        "next_due_date": next_due_dt.strftime("%Y-%m-%d"),
        "status_text": status_text,
    }


def score_weekly_checkin(responses: dict[str, int]) -> dict[str, Any]:
    """
    Score the 10-question weekly check-in across the 5 stressor areas.

    Each area has 2 questions rated 1..5:
    - area_sum: 2..10
    - area_mean: 1.0..5.0
    - area_pct: percentage of max (10)
    Handles ties transparently by returning ALL areas tied for highest score.
    """
    area_items: dict[str, list[dict[str, Any]]] = {area: [] for area in AREAS}
    low_mood_score = 0
    loneliness_score = 0

    for item in WEEKLY_ITEMS:
        item_id = item["id"]
        if item_id not in responses:
            raise ValueError(f"Missing response for weekly item '{item_id}'.")
        val = int(responses[item_id])
        if val < 1 or val > 5:
            raise ValueError(
                f"Weekly item '{item_id}' must be between 1 and 5, got {val}."
            )

        entry = {
            "id": item_id,
            "area": item["area"],
            "text": item["text"],
            "value": val,
            "label": WEEKLY_LABEL_BY_VAL[val],
            "safety_tag": item["safety_tag"],
        }
        area_items[item["area"]].append(entry)

        if item["safety_tag"] == "low_mood":
            low_mood_score = val
        elif item["safety_tag"] == "loneliness":
            loneliness_score = val

    area_scores: dict[str, dict[str, Any]] = {}
    for area in AREAS:
        entries = area_items[area]
        total = sum(e["value"] for e in entries)
        max_possible = len(entries) * 5
        mean_val = round(total / len(entries), 2)
        pct = round((total / max_possible) * 100, 1)
        area_scores[area] = {
            "area": area,
            "score": total,
            "max_score": max_possible,
            "mean": mean_val,
            "percent": pct,
            "items": entries,
        }

    # Find highest area score (keep ties!)
    highest_score = max(info["score"] for info in area_scores.values())
    top_areas = [
        area for area in AREAS if area_scores[area]["score"] == highest_score
    ]

    overall_total = sum(info["score"] for info in area_scores.values())
    overall_max = sum(info["max_score"] for info in area_scores.values())

    return {
        "area_scores": area_scores,
        "top_areas": top_areas,
        "highest_area_score": highest_score,
        "overall_total": overall_total,
        "overall_max": overall_max,
        "low_mood_score": low_mood_score,
        "loneliness_score": loneliness_score,
    }


def evaluate_safety_flag(
    current_low_mood: int,
    current_loneliness: int,
    previous_low_mood: int | None = None,
    previous_loneliness: int | None = None,
) -> dict[str, Any]:
    """
    Transparent safety rule for low mood and loneliness.

    Levels:
    - "persistent": low_mood >= 4 in BOTH current and previous check-in,
                    OR loneliness >= 4 in BOTH current and previous check-in.
    - "high_single": current low_mood == 5 OR current loneliness == 5.
    - "none": otherwise.
    """
    reasons: list[str] = []
    persistent = False

    if (
        previous_low_mood is not None
        and current_low_mood >= SAFETY_PERSISTENT_MIN
        and previous_low_mood >= SAFETY_PERSISTENT_MIN
    ):
        persistent = True
        reasons.append(
            f"Persistent low mood: {previous_low_mood}/5 previously and {current_low_mood}/5 this check-in."
        )

    if (
        previous_loneliness is not None
        and current_loneliness >= SAFETY_PERSISTENT_MIN
        and previous_loneliness >= SAFETY_PERSISTENT_MIN
    ):
        persistent = True
        reasons.append(
            f"Persistent loneliness: {previous_loneliness}/5 previously and {current_loneliness}/5 this check-in."
        )

    if persistent:
        return {"level": "persistent", "show_banner": True, "reasons": reasons}

    if current_low_mood >= SAFETY_SINGLE_HIGH:
        reasons.append(
            f"Very high low mood score reported this week ({current_low_mood}/5)."
        )
    if current_loneliness >= SAFETY_SINGLE_HIGH:
        reasons.append(
            f"Very high loneliness score reported this week ({current_loneliness}/5)."
        )

    if reasons:
        return {"level": "high_single", "show_banner": True, "reasons": reasons}

    return {"level": "none", "show_banner": False, "reasons": []}
