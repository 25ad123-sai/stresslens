"""
Official PSS-10 questionnaire and StressLens 10-question weekly check-in.

Sources:
- PSS-10: Cohen, S., Kamarck, T., & Mermelstein, R. (1983) / Cohen, S., & Williamson, G. (1988).
  Items 4, 5, 7, and 8 are positively worded and therefore reverse-scored (4 - raw).
- Weekly check-in: 10 short questions (2 per area) covering the 5 required stressor areas,
  informed by the themes in Stress_Dataset.csv.
"""

from __future__ import annotations

PSS10_INSTRUCTIONS = (
    "The questions in this scale ask you about your feelings and thoughts during "
    "the last month. In each case, please indicate how often you felt or thought "
    "a certain way."
)

PSS10_OPTIONS: list[tuple[int, str]] = [
    (0, "Never"),
    (1, "Almost Never"),
    (2, "Sometimes"),
    (3, "Fairly Often"),
    (4, "Very Often"),
]

PSS10_REVERSE_ITEMS: set[int] = {4, 5, 7, 8}

PSS10_ITEMS: list[dict] = [
    {
        "number": 1,
        "text": "In the last month, how often have you been upset because of something that happened unexpectedly?",
        "reverse": False,
    },
    {
        "number": 2,
        "text": "In the last month, how often have you felt that you were unable to control the important things in your life?",
        "reverse": False,
    },
    {
        "number": 3,
        "text": "In the last month, how often have you felt nervous and “stressed”?",
        "reverse": False,
    },
    {
        "number": 4,
        "text": "In the last month, how often have you felt confident about your ability to handle your personal problems?",
        "reverse": True,
    },
    {
        "number": 5,
        "text": "In the last month, how often have you felt that things were going your way?",
        "reverse": True,
    },
    {
        "number": 6,
        "text": "In the last month, how often have you found that you could not cope with all the things that you had to do?",
        "reverse": False,
    },
    {
        "number": 7,
        "text": "In the last month, how often have you been able to control irritations in your life?",
        "reverse": True,
    },
    {
        "number": 8,
        "text": "In the last month, how often have you felt that you were on top of things?",
        "reverse": True,
    },
    {
        "number": 9,
        "text": "In the last month, how often have you been angered because of things that were outside of your control?",
        "reverse": False,
    },
    {
        "number": 10,
        "text": "In the last month, how often have you felt that difficulties were piling up so high that you could not overcome them?",
        "reverse": False,
    },
]

# Weekly check-in scale (higher = more strain / difficulty in that area)
WEEKLY_OPTIONS: list[tuple[int, str]] = [
    (1, "Never / Not at all"),
    (2, "Rarely / Slightly"),
    (3, "Sometimes / Moderately"),
    (4, "Often / Very much"),
    (5, "Always / Extremely"),
]

# 5 required stressor areas (2 questions each = score range 2..10 per area)
AREAS: list[str] = [
    "Academics",
    "Sleep & Health",
    "Social Life",
    "Environment",
    "Confidence",
]

WEEKLY_ITEMS: list[dict] = [
    # Academics
    {
        "id": "acad_1",
        "area": "Academics",
        "text": "This past week, how often did you feel overwhelmed by your academic workload?",
        "safety_tag": None,
    },
    {
        "id": "acad_2",
        "area": "Academics",
        "text": "This past week, how often did you have trouble concentrating on your academic tasks?",
        "safety_tag": None,
    },
    # Sleep & Health (includes low mood for safety screening)
    {
        "id": "health_1",
        "area": "Sleep & Health",
        "text": "This past week, how often did you face sleep problems or difficulty falling asleep?",
        "safety_tag": None,
    },
    {
        "id": "health_2",
        "area": "Sleep & Health",
        "text": "This past week, how often did you feel sadness or low mood?",
        "safety_tag": "low_mood",
    },
    # Social Life (includes loneliness for safety screening)
    {
        "id": "social_1",
        "area": "Social Life",
        "text": "This past week, how often did you feel lonely or isolated?",
        "safety_tag": "loneliness",
    },
    {
        "id": "social_2",
        "area": "Social Life",
        "text": "This past week, how often did relationships or peer competition cause you stress?",
        "safety_tag": None,
    },
    # Environment
    {
        "id": "env_1",
        "area": "Environment",
        "text": "This past week, how often did your hostel, home, or study environment feel stressful or unpleasant?",
        "safety_tag": None,
    },
    {
        "id": "env_2",
        "area": "Environment",
        "text": "This past week, how often did you struggle to find time for relaxation and leisure?",
        "safety_tag": None,
    },
    # Confidence
    {
        "id": "conf_1",
        "area": "Confidence",
        "text": "This past week, how often did you lack confidence in your academic performance?",
        "safety_tag": None,
    },
    {
        "id": "conf_2",
        "area": "Confidence",
        "text": "This past week, how often did you lack confidence in your choice of academic subjects?",
        "safety_tag": None,
    },
]

WEEKLY_ITEM_BY_ID: dict[str, dict] = {item["id"]: item for item in WEEKLY_ITEMS}
WEEKLY_LABEL_BY_VAL: dict[int, str] = {val: label for val, label in WEEKLY_OPTIONS}
PSS10_LABEL_BY_VAL: dict[int, str] = {val: label for val, label in PSS10_OPTIONS}
