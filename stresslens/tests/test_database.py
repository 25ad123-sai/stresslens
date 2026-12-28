"""Integration tests for SQLite persistence, anonymous IDs, and cascade delete."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from core.actions import choose_action, decide_keep_or_change
from core.database import (
    create_user,
    delete_user_data,
    generate_anon_id,
    get_action_history,
    get_active_action_plan,
    get_pss10_history,
    get_weekly_checkins,
    init_db,
    review_action_plan,
    save_action_plan,
    save_pss10_submission,
    save_weekly_checkin,
    user_exists,
)
from core.questionnaires import WEEKLY_ITEMS
from core.scoring import evaluate_safety_flag, score_pss10, score_weekly_checkin


class TestDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_stresslens.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_anon_id_format_and_user_lifecycle(self) -> None:
        uid = generate_anon_id(self.db_path)
        self.assertRegex(uid, r"^SL-[0-9A-F]{6}$")
        self.assertFalse(user_exists(uid, self.db_path))

        create_user(uid, self.db_path)
        self.assertTrue(user_exists(uid, self.db_path))
        self.assertTrue(user_exists(uid.lower(), self.db_path))

    def test_full_flow_persistence_and_cascade_delete(self) -> None:
        uid = generate_anon_id(self.db_path)
        create_user(uid, self.db_path)

        # Save 2 PSS-10 submissions
        p_resp1 = {i: 2 for i in range(1, 11)}
        p_resp2 = {i: 1 for i in range(1, 11)}
        save_pss10_submission(
            uid, p_resp1, score_pss10(p_resp1),
            submitted_at="2026-11-01T10:00:00+00:00", db_path=self.db_path,
        )
        save_pss10_submission(
            uid, p_resp2, score_pss10(p_resp2),
            submitted_at="2026-12-02T10:00:00+00:00", db_path=self.db_path,
        )
        pss_hist = get_pss10_history(uid, self.db_path)
        self.assertEqual(len(pss_hist), 2)
        self.assertEqual(pss_hist[0]["submitted_at"], "2026-12-02T10:00:00+00:00")

        # Save Week 1 check-in + active action plan
        w1_resp = {item["id"]: 2 for item in WEEKLY_ITEMS}
        w1_resp.update({"acad_1": 4, "acad_2": 4, "health_2": 4})
        w1 = score_weekly_checkin(w1_resp)
        s1 = evaluate_safety_flag(w1["low_mood_score"], w1["loneliness_score"])
        c1 = save_weekly_checkin(
            uid, w1_resp, w1, s1, week_label="2026-W50",
            submitted_at="2026-12-14T10:00:00+00:00", db_path=self.db_path,
        )
        a1 = choose_action(w1["area_scores"], w1["top_areas"])
        plan1 = save_action_plan(uid, c1, a1, db_path=self.db_path)
        self.assertEqual(get_active_action_plan(uid, self.db_path)["id"], plan1)

        # Save Week 2 check-in (persistent low mood!) + follow-up review
        w2_resp = dict(w1_resp, acad_1=3, acad_2=3)
        w2 = score_weekly_checkin(w2_resp)
        s2 = evaluate_safety_flag(
            w2["low_mood_score"], w2["loneliness_score"],
            previous_low_mood=w1["low_mood_score"],
            previous_loneliness=w1["loneliness_score"],
        )
        self.assertEqual(s2["level"], "persistent")
        c2 = save_weekly_checkin(
            uid, w2_resp, w2, s2, week_label="2026-W51",
            submitted_at="2026-12-21T10:00:00+00:00", db_path=self.db_path,
        )
        followup = decide_keep_or_change(
            a1, "Yes", w1["area_scores"], w2["area_scores"],
            w2["top_areas"], w1["overall_total"], w2["overall_total"],
        )
        review_action_plan(plan1, c2, followup, db_path=self.db_path)
        save_action_plan(uid, c2, followup["next_action"], db_path=self.db_path)

        self.assertEqual(len(get_weekly_checkins(uid, self.db_path)), 2)
        self.assertEqual(len(get_action_history(uid, self.db_path)), 2)

        # Delete user -> everything must be wiped
        self.assertTrue(delete_user_data(uid, self.db_path))
        self.assertFalse(user_exists(uid, self.db_path))
        self.assertEqual(get_pss10_history(uid, self.db_path), [])
        self.assertEqual(get_weekly_checkins(uid, self.db_path), [])
        self.assertEqual(get_action_history(uid, self.db_path), [])
        self.assertIsNone(get_active_action_plan(uid, self.db_path))


if __name__ == "__main__":
    unittest.main()
