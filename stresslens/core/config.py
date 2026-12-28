"""
Central configuration for StressLens.

Edit the counsellor placeholder details below to match your college or campus.
No personal user data is configured or collected here.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = PROJECT_ROOT / "storage"
DB_PATH = STORAGE_DIR / "stresslens.db"

# PSS-10 monthly repeat interval (days)
PSS10_REPEAT_DAYS = 30

# Standard PSS-10 screening bands (0-40 scale)
PSS10_BANDS = [
    (0, 13, "Low perceived stress"),
    (14, 26, "Moderate perceived stress"),
    (27, 40, "High perceived stress"),
]

# Safety threshold settings (weekly check-in uses a 1-5 scale)
SAFETY_SINGLE_HIGH = 5        # Immediate supportive reminder on a single "Always" (5)
SAFETY_PERSISTENT_MIN = 4     # "Often" (4) or "Always" (5) in 2 consecutive check-ins

# Official India national tele-mental health helpline + editable campus placeholder
SUPPORT_RESOURCES = {
    "helpline_name": "Tele-MANAS (Government of India, 24×7 Toll-Free)",
    "helpline_number": "14416",
    "helpline_alt_number": "1-800-891-4416",
    "counsellor_title": "Campus Student Counsellor (placeholder — update in core/config.py)",
    "counsellor_name": "[Add your campus counsellor's name]",
    "counsellor_email": "[Add campus counsellor email]",
    "counsellor_phone": "[Add campus counsellor phone]",
    "counsellor_hours": "[Add office location & hours]",
}

SCREENING_NOTICE = (
    "StressLens is a self-reflection and screening tool, NOT a medical diagnosis "
    "or clinical service. It cannot replace advice from a qualified doctor, "
    "psychologist, or campus counsellor."
)
