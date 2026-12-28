"""Unit tests for official PSS-10 scoring, weekly check-in scoring, and safety rules."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from core.questionnaires import AREAS, PSS10_ITEMS, PSS10_REVERSE_ITEMS, WEEKLY_ITEMS
from core.scoring import (
    check_pss10_due,
    evaluate_safety_flag,
    score_pss10,
    score_weekly_checkin,
)


def _make_weekly(default: int = 2, **overrides: int) -> dict[str, int]:
    resp = {item["id"]: default for item in WEEKLY_ITEMS}
    resp.update(overrides)
    return resp


class TestPSS10Scoring(unittest.TestCase):
    def test_official_item_count_and_reverse_items(self) -> None:
        self.assertEqual(len(PSS10_ITEMS), 10)
        self.assertEqual(PSS10_REVERSE_ITEMS, {4, 5, 7, 8})
        flagged = {item["number"] for item in PSS10_ITEMS if item["reverse"]}
        self.assertEqual(flagged, {4, 5, 7, 8})

    def test_extreme_scores_and_uniform_answers(self) -> None:
        lowest = score_pss10({i: (4 if i in {4, 5, 7, 8} else 0) for i in range(1, 11)})
        self.assertEqual(lowest["total_score"], 0)
        self.assertEqual(lowest["severity_band"], "Low perceived stress")

        highest = score_pss10({i: (0 if i in {4, 5, 7, 8} else 4) for i in range(1, 11)})
        self.assertEqual(highest["total_score"], 40)
        self.assertEqual(highest["severity_band"], "High perceived stress")

        # All 0s: 6 direct*0 + 4 reversed*4 = 16
        all_zero = score_pss10({i: 0 for i in range(1, 11)})
        self.assertEqual(all_zero["total_score"], 16)
        self.assertEqual(all_zero["severity_band"], "Moderate perceived stress")

        # All 4s: 6 direct*4 + 4 reversed*0 = 24
        all_four = score_pss10({i: 4 for i in range(1, 11)})
        self.assertEqual(all_four["total_score"], 24)
        self.assertEqual(all_four["severity_band"], "Moderate perceived stress")

    def test_band_boundaries(self) -> None:
        # Reverse items set to 4 contribute 0 each; direct items carry the exact sum.
        def build(direct_vals: list[int]) -> dict[int, int]:
            direct_nums = [1, 2, 3, 6, 9, 10]
            resp = {n: 4 for n in PSS10_REVERSE_ITEMS}
            for n, v in zip(direct_nums, direct_vals):
                resp[n] = v
            return resp

        self.assertEqual(score_pss10(build([4, 4, 4, 1, 0, 0]))["severity_band"], "Low perceived stress")       # 13
        self.assertEqual(score_pss10(build([4, 4, 4, 2, 0, 0]))["severity_band"], "Moderate perceived stress")  # 14
        self.assertEqual(score_pss10(build([4, 4, 4, 4, 4, 4]))["total_score"], 24)
        # 27: all direct = 4 (24) + one reverse = 1 (contributes 3) -> 27
        resp_27 = build([4, 4, 4, 4, 4, 4])
        resp_27[4] = 1
        self.assertEqual(score_pss10(resp_27)["total_score"], 27)
        self.assertEqual(score_pss10(resp_27)["severity_band"], "High perceived stress")
        resp_26 = {**resp_27, 4: 2}
        self.assertEqual(score_pss10(resp_26)["total_score"], 26)
        self.assertEqual(score_pss10(resp_26)["severity_band"], "Moderate perceived stress")

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            score_pss10({i: 2 for i in range(1, 10)})  # missing item 10
        with self.assertRaises(ValueError):
            score_pss10({**{i: 2 for i in range(1, 11)}, 3: 5})  # out of range

    def test_monthly_repeat_due_logic(self) -> None:
        self.assertTrue(check_pss10_due(None)["is_due"])

        ten_days_ago = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        res_recent = check_pss10_due(ten_days_ago)
        self.assertFalse(res_recent["is_due"])
        self.assertEqual(res_recent["days_until_next"], 20)

        thirty_days_ago = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        self.assertTrue(check_pss10_due(thirty_days_ago)["is_due"])


class TestWeeklyScoringAndSafety(unittest.TestCase):
    def test_weekly_item_count_and_area_balance(self) -> None:
        self.assertGreaterEqual(len(WEEKLY_ITEMS), 6)
        self.assertLessEqual(len(WEEKLY_ITEMS), 10)
        for area in AREAS:
            items = [i for i in WEEKLY_ITEMS if i["area"] == area]
            self.assertEqual(len(items), 2)

    def test_area_scoring_and_ties(self) -> None:
        resp = _make_weekly(
            default=1,
            acad_1=4,
            acad_2=4,   # Academics = 8
            env_1=5,
            env_2=3,    # Environment = 8 (tie!)
            health_2=4, # low mood = 4
            social_1=3, # loneliness = 3
        )
        res = score_weekly_checkin(resp)
        self.assertEqual(res["top_areas"], ["Academics", "Environment"])
        self.assertEqual(res["highest_area_score"], 8)
        self.assertEqual(res["low_mood_score"], 4)
        self.assertEqual(res["loneliness_score"], 3)
        self.assertEqual(res["overall_max"], 50)
        self.assertEqual(res["overall_total"], 8 + 5 + 4 + 8 + 2)

    def test_weekly_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            score_weekly_checkin({"acad_1": 3})  # missing items
        with self.assertRaises(ValueError):
            score_weekly_checkin(_make_weekly(acad_1=0))  # below 1
        with self.assertRaises(ValueError):
            score_weekly_checkin(_make_weekly(conf_2=6))  # above 5

    def test_safety_rules(self) -> None:
        self.assertEqual(evaluate_safety_flag(2, 2)["level"], "none")
        # Single 4 is NOT persistent when previous was low
        self.assertEqual(evaluate_safety_flag(4, 4, 2, 2)["level"], "none")
        # Single 5 triggers immediate reminder
        self.assertEqual(evaluate_safety_flag(5, 1, 1, 1)["level"], "high_single")
        self.assertEqual(evaluate_safety_flag(1, 5, 1, 1)["level"], "high_single")
        # Consecutive >=4 triggers persistent alert
        self.assertEqual(evaluate_safety_flag(4, 1, 4, 1)["level"], "persistent")
        self.assertEqual(evaluate_safety_flag(1, 4, 1, 5)["level"], "persistent")


if __name__ == "__main__":
    unittest.main()
