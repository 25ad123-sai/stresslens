# StressLens — Student Stress Analyzer

> **Important Notice:** StressLens is a self-reflection and **screening tool, NOT a medical diagnosis** or clinical service. If you experience persistent low mood, loneliness, or distress, please contact your campus counsellor or call **Tele-MANAS (`14416` / `1-800-891-4416`, 24×7 toll-free)**.

## All 5 Build Phases Complete
1. **Phase 1: Data Analysis** — Inspects and cleans `Stress_Dataset.csv` and `StressLevelDataset.csv` separately (never merged), reports every change, checks label derivation and synthetic patterns, and compares Logistic Regression, Random Forest, and Gradient Boosting with stratified 5-fold CV (balanced accuracy, per-class precision/recall, confusion matrices).
2. **Phase 2: Questionnaire & Scoring** — Onboarding consent screen, anonymous ID (`SL-XXXXXX`), official PSS-10 (`0–40`, items `4, 5, 7, 8` reverse-scored, 30-day repeat tracking), 10-question weekly check-in across 5 areas, transparent cause profile with tie handling, safety banner, SQLite storage, and permanent **Delete All My Data**.
3. **Phase 3: Actions & Follow-up** — Transparent catalog of 15 small practical steps (3 per area), rule-based selection matching the highest-rated question, next-week follow-up (`Yes` / `Partly` / `No`), before/after score comparison, and `KEEP` / `CHANGE` rules.
4. **Phase 4: Dashboard** — Longitudinal trend charts for overall score, low mood & loneliness, all 5 areas, monthly PSS-10 history, action follow-up summary, and a read-only **Dataset Analysis** tab reading directly from `outputs/phase1_report.json`.
5. **Phase 5: Testing** — Automated `unittest` suite covering scoring rules, safety alerts, action/follow-up branches, SQLite CRUD & cascade deletion, dashboard helpers, Phase 1 report integrity, and a Streamlit `AppTest` smoke test.

## Project Structure
```text
stresslens/
├── data/
│   ├── Stress_Dataset.csv           # Raw survey dataset (untouched, never merged)
│   └── StressLevelDataset.csv       # Raw stress-level dataset (untouched, never merged)
├── analysis/
│   └── phase1_data_analysis.py      # Phase 1 analysis script
├── outputs/
│   ├── Stress_Dataset_cleaned.csv
│   ├── StressLevelDataset_cleaned.csv
│   └── phase1_report.json
├── core/
│   ├── config.py                    # Tele-MANAS (14416), counsellor placeholders, bands
│   ├── questionnaires.py            # Official PSS-10 + 10-question weekly check-in
│   ├── scoring.py                   # Pure rule-based scoring + safety rules
│   ├── actions.py                   # 15 practical actions + keep/change follow-up rules
│   ├── database.py                  # SQLite layer (anonymous ID + ON DELETE CASCADE)
│   └── dashboard.py                 # Chart/summary helpers + Phase 1 JSON loader
├── tests/
│   ├── test_scoring.py
│   ├── test_actions.py
│   ├── test_database.py
│   ├── test_dashboard_and_phase1.py
│   └── test_app_smoke.py
├── app.py                           # Streamlit web app (6 tabs)
├── requirements.txt
└── README.md
```

## How to Run (Windows PowerShell)

```powershell
cd C:\Users\user\.gemini\antigravity\scratch\stresslens

# 1. Run Phase 1 data analysis (analysis only)
.\.venv\Scripts\python.exe analysis\phase1_data_analysis.py

# 2. Launch the StressLens web app
.\.venv\Scripts\streamlit.exe run app.py

# 3. Run the automated test suite (Phase 5)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Customizing Campus Counsellor Details
Edit `SUPPORT_RESOURCES` inside `core/config.py` to replace the placeholder campus counsellor name, email, phone, and office hours with your college's real details.
