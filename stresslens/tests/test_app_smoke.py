"""Streamlit UI smoke test using AppTest against an isolated temporary DB."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from core import database

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_onboarding_and_session_tabs_render_without_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp_db = Path(tmp) / "smoke.db"
            # Redirect all DB calls inside app.py to our isolated temp database
            orig_connect = database._connect

            def temp_connect(db_path=temp_db):
                return orig_connect(temp_db)

            with mock.patch("core.database._connect", side_effect=temp_connect):
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception, f"Onboarding exception: {at.exception}")

                # Check onboarding screening notice is visible
                warnings = " ".join(w.value for w in at.warning)
                self.assertIn("NOT a medical diagnosis", warnings)

                # Consent + generate anonymous ID
                at.checkbox(key="consent_checkbox").check().run()
                at.button[0].click().run()
                self.assertFalse(at.exception, f"Post-onboarding exception: {at.exception}")

                # Confirm all 6 main tabs rendered and anonymous ID exists
                self.assertIn("anon_id", at.session_state)
                self.assertEqual(len(at.tabs), 6)

                # Confirm Tele-MANAS (14416) is visible in sidebar
                sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
                self.assertIn("14416", sidebar_md)


if __name__ == "__main__":
    unittest.main()
