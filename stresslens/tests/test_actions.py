"""Unit tests for rule-based action selection and weekly follow-up decisions."""

from __future__ import annotations

import unittest

from core.actions import (
    ACTION_CATALOG,
    choose_action,
    decide_keep_or_change,
    pick_primary_area,
)
from core.questionnaires import AREAS, WEEKLY_ITEMS
from core.scoring import score_weekly_checkin


def _weekly(default: int = 2, **overrides: int) -> dict:
    resp = {item["id"]: default for item in WEEKLY_ITEMS}
    resp.update(overrides)
    return score_weekly_checkin(resp)


class TestActionsAndFollowup(unittest.TestCase):
    def test_catalog_covers_all_five_areas(self) -> None:
        self.assertEqual(set(ACTION_CATALOG.keys()), set(AREAS))
        for area, actions in ACTION_CATALOG.items():
            self.assertEqual(len(actions), 3, f"{area} should have 3 actions")

    def test_pick_primary_area_tie_breaks(self) -> None:
        area, _ = pick_primary_area(["Social Life"])
        self.assertEqual(area, "Social Life")

        # Tie broken by previous week's top area
        area2, reason2 = pick_primary_area(["Academics", "Environment"], ["Environment"])
        self.assertEqual(area2, "Environment")
        self.assertIn("last check-in", reason2)

        # Tie broken by fixed AREAS order when no previous match
        area3, _ = pick_primary_area(["Confidence", "Social Life"], ["Academics"])
        self.assertEqual(area3, "Social Life")

    def test_choose_action_hint_and_rotation(self) -> None:
        w = _weekly(default=2, acad_1=3, acad_2=5)
        a1 = choose_action(w["area_scores"], w["top_areas"])
        self.assertEqual(a1["area"], "Academics")
        self.assertEqual(a1["action_id"], "acad_2")

        a2 = choose_action(
            w["area_scores"], w["top_areas"], exclude_action_ids=["acad_2"]
        )
        self.assertNotEqual(a2["action_id"], "acad_2")

        # All excluded -> safely wraps around rather than crashing
        all_acad = [a["id"] for a in ACTION_CATALOG["Academics"]]
        a_wrap = choose_action(
            w["area_scores"], w["top_areas"], exclude_action_ids=all_acad
        )
        self.assertIn(a_wrap["action_id"], all_acad)

    def test_followup_keep_when_done_improved_and_still_top(self) -> None:
        w1 = _weekly(default=2, acad_1=4, acad_2=4)  # Academics=8
        a1 = choose_action(w1["area_scores"], w1["top_areas"])
        w2 = _weekly(default=2, acad_1=3, acad_2=3)  # Academics=6 (improved, still highest)

        res = decide_keep_or_change(
            a1, "Yes", w1["area_scores"], w2["area_scores"],
            w2["top_areas"], w1["overall_total"], w2["overall_total"],
        )
        self.assertEqual(res["decision"], "keep")
        self.assertEqual(res["area_delta"], -2)
        self.assertEqual(res["next_action"]["action_id"], a1["action_id"])

    def test_followup_change_area_when_previous_improved_and_new_area_top(self) -> None:
        w1 = _weekly(default=2, acad_1=4, acad_2=4)  # Academics=8
        a1 = choose_action(w1["area_scores"], w1["top_areas"])
        w2 = _weekly(default=2, acad_1=1, acad_2=2, conf_1=4, conf_2=4)  # Confidence=8

        res = decide_keep_or_change(
            a1, "Partly", w1["area_scores"], w2["area_scores"],
            w2["top_areas"], w1["overall_total"], w2["overall_total"],
        )
        self.assertEqual(res["decision"], "change")
        self.assertEqual(res["next_action"]["area"], "Confidence")

    def test_followup_change_when_done_but_no_improvement(self) -> None:
        w1 = _weekly(default=2, acad_1=4, acad_2=4)
        a1 = choose_action(w1["area_scores"], w1["top_areas"])
        w2 = _weekly(default=2, acad_1=4, acad_2=5)  # worse

        res = decide_keep_or_change(
            a1, "Yes", w1["area_scores"], w2["area_scores"],
            w2["top_areas"], w1["overall_total"], w2["overall_total"],
        )
        self.assertEqual(res["decision"], "change")
        self.assertEqual(res["area_delta"], 1)
        self.assertNotEqual(res["next_action"]["action_id"], a1["action_id"])

    def test_followup_change_when_not_done(self) -> None:
        w1 = _weekly(default=2, env_1=4, env_2=4)
        a1 = choose_action(w1["area_scores"], w1["top_areas"])

        res = decide_keep_or_change(
            a1, "No", w1["area_scores"], w1["area_scores"],
            w1["top_areas"], w1["overall_total"], w1["overall_total"],
        )
        self.assertEqual(res["decision"], "change")
        self.assertNotEqual(res["next_action"]["action_id"], a1["action_id"])

    def test_followup_invalid_adherence_raises(self) -> None:
        w1 = _weekly(default=2, acad_1=4, acad_2=4)
        a1 = choose_action(w1["area_scores"], w1["top_areas"])
        with self.assertRaises(ValueError):
            decide_keep_or_change(
                a1, "Maybe", w1["area_scores"], w1["area_scores"],
                w1["top_areas"], w1["overall_total"], w1["overall_total"],
            )


if __name__ == "__main__":
    unittest.main()
