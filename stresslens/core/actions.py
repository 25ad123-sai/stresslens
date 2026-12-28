"""
Transparent rule-based action catalog and weekly follow-up logic for StressLens.

NO machine-learning model is used here. Every suggested step and every
keep/change decision follows simple, inspectable Python rules.
"""

from __future__ import annotations

from typing import Any

from core.questionnaires import AREAS

ADHERENCE_OPTIONS: list[str] = ["Yes", "Partly", "No"]

# 3 small, practical, concrete steps per area (15 total)
ACTION_CATALOG: dict[str, list[dict[str, str]]] = {
    "Academics": [
        {
            "id": "acad_1",
            "area": "Academics",
            "title": "Pick one 25-minute priority block",
            "step": (
                "Write down your top 3 academic tasks for tomorrow, pick ONLY the single "
                "most urgent one, and work on it for 25 minutes with your phone in another room."
            ),
            "why": "Starting one concrete block lowers workload overwhelm more than staring at the whole list.",
            "item_hint": "acad_1",
        },
        {
            "id": "acad_2",
            "area": "Academics",
            "title": "Single-task study timer",
            "step": (
                "During one study session a day, keep only 1 tab or notebook open, "
                "set a 20-minute timer, then take a 5-minute stretch away from screens."
            ),
            "why": "Reducing tab/app switching directly helps rebuild concentration on academic tasks.",
            "item_hint": "acad_2",
        },
        {
            "id": "acad_3",
            "area": "Academics",
            "title": "Break one assignment into 3 micro-steps",
            "step": (
                "Take one pending assignment and split it into three tiny steps that take "
                "under 15 minutes each (e.g., open doc + outline, write section 1, check notes)."
            ),
            "why": "Small steps reduce starting resistance when academic tasks feel too big.",
            "item_hint": "acad_1",
        },
    ],
    "Sleep & Health": [
        {
            "id": "health_1",
            "area": "Sleep & Health",
            "title": "30-minute screen-free wind-down",
            "step": (
                "Put your phone on charge away from your bed 30 minutes before sleep for "
                "4 nights this week, and read, stretch, or listen to calm audio instead."
            ),
            "why": "A predictable wind-down helps your brain shift out of alert mode before bed.",
            "item_hint": "health_1",
        },
        {
            "id": "health_2",
            "area": "Sleep & Health",
            "title": "10-minute daylight walk & check-in",
            "step": (
                "Step outside for a 10-minute walk in daylight (no rushing) 3 times this week, "
                "and jot down one line about how your mood feels afterward."
            ),
            "why": "Light movement and daylight can gently lift low mood and steady sleep rhythm.",
            "item_hint": "health_2",
        },
        {
            "id": "health_3",
            "area": "Sleep & Health",
            "title": "Fixed wake-up anchor",
            "step": (
                "Keep your wake-up time within a 30-minute window on at least 5 days this week, "
                "and drink one glass of water soon after waking."
            ),
            "why": "A steady wake-up time often improves falling asleep more reliably than forcing an early bedtime.",
            "item_hint": "health_1",
        },
    ],
    "Social Life": [
        {
            "id": "social_1",
            "area": "Social Life",
            "title": "Send one low-pressure message",
            "step": (
                "Text or call one friend, classmate, or family member this week just to share "
                "a quick hello, meme, or ask how their week is going — no big talk required."
            ),
            "why": "A single low-pressure check-in interrupts feelings of isolation without draining energy.",
            "item_hint": "social_1",
        },
        {
            "id": "social_2",
            "area": "Social Life",
            "title": "One shared campus moment",
            "step": (
                "Sit with someone for tea/lunch, study side-by-side in the library, or join "
                "one small club/group activity once this week."
            ),
            "why": "Brief in-person contact builds a sense of belonging when things feel lonely.",
            "item_hint": "social_1",
        },
        {
            "id": "social_3",
            "area": "Social Life",
            "title": "Pause peer-comparison triggers",
            "step": (
                "Mute or step away from one group chat or social feed that spikes comparison "
                "for 3 days this week, and write down one thing you completed at your own pace."
            ),
            "why": "Reducing constant comparison lowers relationship and peer-competition stress.",
            "item_hint": "social_2",
        },
    ],
    "Environment": [
        {
            "id": "env_1",
            "area": "Environment",
            "title": "5-minute desk & corner reset",
            "step": (
                "Spend 5 minutes clearing just your study desk or bed corner and keep only "
                "what you need for the next session within reach."
            ),
            "why": "A small, tidy anchor spot makes a stressful hostel, home, or room feel calmer.",
            "item_hint": "env_1",
        },
        {
            "id": "env_2",
            "area": "Environment",
            "title": "Block one 20-minute guilt-free break",
            "step": (
                "Put one 20-minute leisure break on your daily calendar (music, hobby, chai, "
                "walk) and treat it as a real appointment — no studying during it."
            ),
            "why": "Scheduling small breaks directly tackles feeling like there is never time to relax.",
            "item_hint": "env_2",
        },
        {
            "id": "env_3",
            "area": "Environment",
            "title": "Change study spot or block noise once",
            "step": (
                "Use earphones/white noise OR move to a quieter library/common spot for "
                "just one 45-minute study session this week."
            ),
            "why": "Even a temporary change of setting reduces sensory strain from a noisy environment.",
            "item_hint": "env_1",
        },
    ],
    "Confidence": [
        {
            "id": "conf_1",
            "area": "Confidence",
            "title": "Keep a 3-line 'done' log",
            "step": (
                "Each evening for 4 days, write 3 small academic things you actually finished "
                "or understood (even solving one problem or attending one lecture counts)."
            ),
            "why": "Concrete evidence counters harsh self-doubt about your academic performance.",
            "item_hint": "conf_1",
        },
        {
            "id": "conf_2",
            "area": "Confidence",
            "title": "Ask one clarifying question",
            "step": (
                "Write down one concept that feels shaky and ask a classmate, TA, or instructor "
                "about just that one point this week."
            ),
            "why": "Turning a vague 'I am bad at this' feeling into one specific question builds control.",
            "item_hint": "conf_1",
        },
        {
            "id": "conf_3",
            "area": "Confidence",
            "title": "List 2 'why I picked this' & 1 option",
            "step": (
                "Spend 10 minutes writing down 1–2 parts of your subject you still find interesting "
                "and 1 elective, project, or skill path you could explore next semester."
            ),
            "why": "Exploring small choices reduces feeling trapped when doubting your subject choice.",
            "item_hint": "conf_2",
        },
    ],
}

ACTION_BY_ID: dict[str, dict[str, str]] = {
    act["id"]: act
    for acts in ACTION_CATALOG.values()
    for act in acts
}


def pick_primary_area(
    top_areas: list[str],
    previous_top_areas: list[str] | None = None,
) -> tuple[str, str]:
    """
    Pick ONE focus area from the highest-scoring area(s).

    If tied, prefer an area that was also highest in the previous check-in;
    otherwise follow the fixed AREAS order (transparent tie-break).
    """
    if not top_areas:
        raise ValueError("top_areas must contain at least one area.")

    if len(top_areas) == 1:
        area = top_areas[0]
        return area, f"{area} had the highest score this week."

    if previous_top_areas:
        repeated = [a for a in top_areas if a in previous_top_areas]
        if repeated:
            chosen = repeated[0]
            return (
                chosen,
                f"Tie between {', '.join(top_areas)}; chose {chosen} because it was also "
                "a highest-scoring area last check-in.",
            )

    # Fixed order tie-break
    chosen = next(a for a in AREAS if a in top_areas)
    return (
        chosen,
        f"Tie between {', '.join(top_areas)}; chose {chosen} using fixed area order.",
    )


def choose_action(
    area_scores: dict[str, dict[str, Any]],
    top_areas: list[str],
    previous_top_areas: list[str] | None = None,
    exclude_action_ids: list[str] | None = None,
    forced_area: str | None = None,
) -> dict[str, Any]:
    """
    Choose ONE small, practical action using transparent rules:
    1. Focus area = forced_area (when keeping an action) or pick_primary_area(...).
    2. Prefer actions matching the higher-rated question inside that area.
    3. Skip exclude_action_ids when switching to a fresh suggestion.
    """
    if forced_area:
        focus_area = forced_area
        area_reason = f"Keeping focus on {focus_area}."
    else:
        focus_area, area_reason = pick_primary_area(top_areas, previous_top_areas)

    candidates = ACTION_CATALOG[focus_area]
    excluded = set(exclude_action_ids or [])
    available = [a for a in candidates if a["id"] not in excluded]
    if not available:
        # All actions for this area have already been tried — cycle cleanly.
        available = list(candidates)

    # Find which specific question in this area had the higher score
    area_items = area_scores[focus_area]["items"]
    sorted_items = sorted(area_items, key=lambda x: x["value"], reverse=True)
    top_item = sorted_items[0]
    hint_reason = ""

    matched = [a for a in available if a.get("item_hint") == top_item["id"]]
    if matched and (len(sorted_items) < 2 or sorted_items[0]["value"] > sorted_items[1]["value"]):
        chosen = matched[0]
        hint_reason = (
            f" Matched your higher-rated question in {focus_area} "
            f"({top_item['value']}/5)."
        )
    else:
        chosen = available[0]
        hint_reason = f" Selected the next available step for {focus_area}."

    return {
        "area": focus_area,
        "action_id": chosen["id"],
        "action_title": chosen["title"],
        "action_step": chosen["step"],
        "why": chosen["why"],
        "selection_reason": area_reason + hint_reason,
    }


def decide_keep_or_change(
    previous_action: dict[str, Any],
    adherence: str,
    previous_area_scores: dict[str, dict[str, Any]],
    current_area_scores: dict[str, dict[str, Any]],
    current_top_areas: list[str],
    previous_overall_total: int,
    current_overall_total: int,
) -> dict[str, Any]:
    """
    Transparent follow-up rule comparing last week's action against this week's scores.

    Rules:
    - delta = current_area_score - previous_area_score (negative means improvement).
    - If adherence is 'Yes' or 'Partly' AND area improved (delta <= -1):
        - If same area is still highest -> 'keep'
        - If a different area is now highest -> 'change' (shift to new highest area)
    - If adherence is 'Yes' or 'Partly' AND area did NOT improve (delta >= 0):
        - -> 'change' (try a different step for the current highest area)
    - If adherence is 'No':
        - -> 'change' (suggest a different step that may be easier to start)
    """
    if adherence not in ADHERENCE_OPTIONS:
        raise ValueError(f"Adherence must be one of {ADHERENCE_OPTIONS}, got {adherence!r}.")

    prev_area = previous_action["area"]
    prev_area_score = int(previous_area_scores[prev_area]["score"])
    curr_area_score = int(current_area_scores[prev_area]["score"])
    area_delta = curr_area_score - prev_area_score
    overall_delta = int(current_overall_total) - int(previous_overall_total)

    if adherence in ("Yes", "Partly") and area_delta <= -1:
        if prev_area in current_top_areas:
            decision = "keep"
            reason = (
                f"You answered '{adherence}' and {prev_area} improved "
                f"({prev_area_score} -> {curr_area_score}, change {area_delta:+d}), "
                f"though it is still tied/highest. Rule: KEEP this step for another week."
            )
            next_action = {
                "area": prev_area,
                "action_id": previous_action["action_id"],
                "action_title": previous_action["action_title"],
                "action_step": previous_action["action_step"],
                "why": ACTION_BY_ID.get(previous_action["action_id"], {}).get("why", ""),
                "selection_reason": (
                    f"Kept from last week because you did it ({adherence}) and "
                    f"{prev_area} improved by {abs(area_delta)} point(s)."
                ),
            }
        else:
            decision = "change"
            next_action = choose_action(
                area_scores=current_area_scores,
                top_areas=current_top_areas,
                exclude_action_ids=[previous_action["action_id"]],
            )
            reason = (
                f"You answered '{adherence}' and {prev_area} improved "
                f"({prev_area_score} -> {curr_area_score}, change {area_delta:+d})! "
                f"Since {next_action['area']} is now your highest area, "
                f"Rule: CHANGE focus to {next_action['area']}."
            )
    elif adherence in ("Yes", "Partly") and area_delta >= 0:
        decision = "change"
        next_action = choose_action(
            area_scores=current_area_scores,
            top_areas=current_top_areas,
            exclude_action_ids=[previous_action["action_id"]],
        )
        reason = (
            f"You answered '{adherence}', but {prev_area} did not drop "
            f"({prev_area_score} -> {curr_area_score}, change {area_delta:+d}). "
            f"Rule: CHANGE to a different step ('{next_action['action_title']}')."
        )
    else:
        decision = "change"
        next_action = choose_action(
            area_scores=current_area_scores,
            top_areas=current_top_areas,
            exclude_action_ids=[previous_action["action_id"]],
        )
        reason = (
            f"You answered 'No' to last week's step for {prev_area} "
            f"(score {prev_area_score} -> {curr_area_score}, change {area_delta:+d}). "
            f"Rule: CHANGE to a different step that may be easier to start "
            f"('{next_action['action_title']}')."
        )

    return {
        "decision": decision,
        "decision_reason": reason,
        "previous_area": prev_area,
        "previous_area_score": prev_area_score,
        "followup_area_score": curr_area_score,
        "area_delta": area_delta,
        "previous_overall_total": int(previous_overall_total),
        "current_overall_total": int(current_overall_total),
        "overall_delta": overall_delta,
        "adherence": adherence,
        "next_action": next_action,
    }
