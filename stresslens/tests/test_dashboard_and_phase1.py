"""Tests for Phase 4 dashboard helpers and Phase 1 report integrity."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from core.dashboard import (
    build_action_summary,
    build_pss10_history_df,
    build_weekly_trends_df,
    load_phase1_report,
)
from core.questionnaires import WEEKLY_ITEMS
from core.scoring import score_weekly_checkin

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDashboardAndPhase1Integrity(unittest.TestCase):
    def test_empty_dashboard_helpers_do_not_invent_values(self) -> None:
        self.assertTrue(build_weekly_trends_df([]).empty)
        self.assertTrue(build_pss10_history_df([]).empty)
        summary = build_action_summary([])
        self.assertEqual(summary["reviewed_count"], 0)
        self.assertIsNone(summary["avg_area_delta_when_done"])
        self.assertIsNone(summary["avg_area_delta_when_skipped"])

    def test_weekly_trends_and_action_summary(self) -> None:
        w1 = score_weekly_checkin({i["id"]: 4 for i in WEEKLY_ITEMS})
        w2 = score_weekly_checkin({i["id"]: 2 for i in WEEKLY_ITEMS})
        newest_first = [
            {
                "week_label": "2026-W52",
                "submitted_at": "2026-12-28T09:00:00+00:00",
                "overall_total": w2["overall_total"],
                "low_mood_score": 2,
                "loneliness_score": 2,
                "top_areas": w2["top_areas"],
                "safety_level": "none",
                "area_scores": w2["area_scores"],
            },
            {
                "week_label": "2026-W51",
                "submitted_at": "2026-12-21T09:00:00+00:00",
                "overall_total": w1["overall_total"],
                "low_mood_score": 4,
                "loneliness_score": 4,
                "top_areas": w1["top_areas"],
                "safety_level": "none",
                "area_scores": w1["area_scores"],
            },
        ]
        df = build_weekly_trends_df(newest_first)
        self.assertEqual(list(df["Week"]), ["2026-W51", "2026-W52"])
        self.assertEqual(list(df["Overall (10-50)"]), [40, 20])

        actions = [
            {"status": "reviewed", "adherence": "Yes", "decision": "keep", "area_delta": -2},
            {"status": "reviewed", "adherence": "Partly", "decision": "change", "area_delta": 0},
            {"status": "reviewed", "adherence": "No", "decision": "change", "area_delta": 1},
            {"status": "active", "adherence": None, "decision": None, "area_delta": None},
        ]
        summary = build_action_summary(actions)
        self.assertEqual(summary["reviewed_count"], 3)
        self.assertEqual(summary["active_count"], 1)
        self.assertEqual(summary["adherence_counts"], {"Yes": 1, "Partly": 1, "No": 1})
        self.assertEqual(summary["decision_counts"], {"keep": 1, "change": 2})
        self.assertEqual(summary["avg_area_delta_when_done"], -1.0)
        self.assertEqual(summary["avg_area_delta_when_skipped"], 1.0)

    def test_phase1_report_and_cleaned_csvs_match(self) -> None:
        report = load_phase1_report()
        self.assertIsNotNone(report)
        self.assertEqual(
            set(report["datasets"].keys()),
            {"Stress_Dataset.csv", "StressLevelDataset.csv"},
        )

        # Verify cleaned CSV row counts match report exactly (never merged)
        for name in ("Stress_Dataset", "StressLevelDataset"):
            cleaned_csv = PROJECT_ROOT / "outputs" / f"{name}_cleaned.csv"
            self.assertTrue(cleaned_csv.exists())
            df = pd.read_csv(cleaned_csv)
            expected = report["datasets"][f"{name}.csv"]["cleaned_shape"]
            self.assertEqual([len(df), len(df.columns)], expected)

        # Verify all 3 models exist with balanced accuracy, per-class P/R, and confusion matrix
        for key, models_key in [
            ("Stress_Dataset.csv", "models_balanced_weights_lr_rf"),
            ("StressLevelDataset.csv", "models_unweighted_near_balanced_classes"),
        ]:
            models = report["datasets"][key][models_key]
            self.assertEqual(
                set(models.keys()),
                {"Logistic Regression", "Random Forest", "Gradient Boosting"},
            )
            for m in models.values():
                self.assertIn("oof_balanced_accuracy", m)
                self.assertIn("per_class", m)
                self.assertIn("confusion_matrix", m)


if __name__ == "__main__":
    unittest.main()
