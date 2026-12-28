"""
StressLens — Phase 4 Streamlit App
(Onboarding, PSS-10, Weekly Check-in, Cause Profile, Actions & Follow-up,
 Longitudinal Dashboard & Phase 1 Dataset Analysis)

Run with:
    streamlit run app.py

Note:
- All user scores, action suggestions, and keep/change decisions come from
  transparent rules in core/scoring.py and core/actions.py (no ML predictions).
- Full automated testing will be added in Phase 5 after Phase 4 approval.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.actions import ADHERENCE_OPTIONS, choose_action, decide_keep_or_change
from core.config import SCREENING_NOTICE, SUPPORT_RESOURCES
from core.dashboard import (
    build_action_summary,
    build_pss10_history_df,
    build_weekly_trends_df,
    load_phase1_report,
)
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
from core.questionnaires import (
    AREAS,
    PSS10_INSTRUCTIONS,
    PSS10_ITEMS,
    PSS10_OPTIONS,
    WEEKLY_ITEMS,
    WEEKLY_OPTIONS,
)
from core.scoring import (
    check_pss10_due,
    evaluate_safety_flag,
    score_pss10,
    score_weekly_checkin,
)

st.set_page_config(
    page_title="StressLens — Student Stress Screening",
    page_icon="🌿",
    layout="wide",
)

# Ensure SQLite tables exist on startup
init_db()


def render_safety_banner(level: str, reasons: list[str]) -> None:
    """Display prominent helpline & counsellor details when safety rule triggers."""
    if level == "none":
        return

    heading = (
        "Support Alert: Persistent Low Mood or Loneliness Detected"
        if level == "persistent"
        else "Support Reminder: You Reported High Low Mood or Loneliness"
    )
    reason_lines = "\n".join(f"- {r}" for r in reasons)

    st.error(
        f"### {heading}\n\n"
        f"{reason_lines}\n\n"
        "You do not have to carry this alone. Consider talking to someone you trust "
        "or reaching out to free, confidential support:\n\n"
        f"- **{SUPPORT_RESOURCES['helpline_name']}:** Call **`{SUPPORT_RESOURCES['helpline_number']}`** "
        f"(or `{SUPPORT_RESOURCES['helpline_alt_number']}`)\n"
        f"- **{SUPPORT_RESOURCES['counsellor_title']}:** "
        f"{SUPPORT_RESOURCES['counsellor_name']} | "
        f"{SUPPORT_RESOURCES['counsellor_email']} | "
        f"{SUPPORT_RESOURCES['counsellor_phone']} | "
        f"{SUPPORT_RESOURCES['counsellor_hours']}\n\n"
        "*Reminder: StressLens is a screening tool, not a diagnosis or emergency service. "
        "If you feel in immediate danger, please contact local emergency services right away.*"
    )


def render_onboarding() -> None:
    """Consent screen, screening notice, and anonymous ID setup."""
    st.title("StressLens")
    st.caption("Phase 4 — Screening, Cause Profile, Actions, Follow-up & Dashboard")

    st.warning(f"**Important notice:** {SCREENING_NOTICE}")

    with st.container(border=True):
        st.subheader("Privacy Summary")
        st.markdown(
            "- **Minimum data:** We do **not** ask for your name, email, phone number, "
            "or college ID.\n"
            "- **Anonymous ID:** Your responses are saved locally in SQLite under a random ID "
            "(for example, `SL-4A9F2C`).\n"
            "- **Transparent rules:** Scores come from official PSS-10 rules and simple "
            "check-in sums — **not** from machine-learning predictions.\n"
            "- **Full control:** You can permanently delete all your stored data anytime "
            "from the sidebar."
        )

    st.divider()

    tab_new, tab_returning = st.tabs(["I am new", "I have an anonymous ID"])

    with tab_new:
        consent = st.checkbox(
            "I understand StressLens is a screening tool (not a diagnosis), "
            "and I consent to saving my answers locally under an anonymous ID.",
            key="consent_checkbox",
        )
        if st.button("Generate Anonymous ID & Continue", type="primary", disabled=not consent):
            new_id = generate_anon_id()
            create_user(new_id)
            st.session_state["anon_id"] = new_id
            st.session_state["just_created"] = True
            st.rerun()

    with tab_returning:
        entered_id = st.text_input(
            "Enter your saved anonymous ID (example: SL-4A9F2C)",
            placeholder="SL-XXXXXX",
        ).strip().upper()
        if st.button("Continue with ID"):
            if not entered_id:
                st.error("Please enter an anonymous ID.")
            elif not user_exists(entered_id):
                st.error("That anonymous ID was not found in the local database.")
            else:
                st.session_state["anon_id"] = entered_id
                st.session_state["just_created"] = False
                st.rerun()


def render_sidebar(anon_id: str) -> None:
    """Sidebar showing anonymous ID, switch option, and delete-my-data control."""
    with st.sidebar:
        st.subheader("Your Anonymous Session")
        st.code(anon_id)
        st.caption("Save this ID somewhere private if you want to return next week.")

        if st.button("Sign out / Switch ID", width="stretch"):
            st.session_state.pop("anon_id", None)
            st.session_state.pop("just_created", None)
            st.rerun()

        st.divider()
        st.subheader("Support (24×7)")
        st.markdown(
            f"**Tele-MANAS:** `{SUPPORT_RESOURCES['helpline_number']}`  \n"
            f"Alt: `{SUPPORT_RESOURCES['helpline_alt_number']}`  \n"
            "*{0}*".format(SUPPORT_RESOURCES["counsellor_name"])
        )

        st.divider()
        st.subheader("Privacy: Delete Data")
        confirm_del = st.checkbox(
            "Yes, permanently delete all my records.",
            key="confirm_delete_checkbox",
        )
        if st.button(
            "Delete All My Data",
            type="secondary",
            disabled=not confirm_del,
            width="stretch",
        ):
            delete_user_data(anon_id)
            st.session_state.pop("anon_id", None)
            st.session_state.pop("just_created", None)
            st.success("All your data has been permanently deleted.")
            st.rerun()


def render_pss10_tab(anon_id: str) -> None:
    """Official PSS-10 baseline questionnaire with monthly repeat status."""
    st.subheader("Baseline: Perceived Stress Scale (PSS-10)")
    st.info(f"**Screening, not diagnosis.** {PSS10_INSTRUCTIONS}")

    history = get_pss10_history(anon_id)
    last_ts = history[0]["submitted_at"] if history else None
    due_info = check_pss10_due(last_ts)

    if due_info["is_due"]:
        st.warning(f"Monthly status: {due_info['status_text']}")
    else:
        st.success(f"Monthly status: {due_info['status_text']}")

    option_labels = {val: f"{val} — {label}" for val, label in PSS10_OPTIONS}

    with st.form("pss10_form"):
        responses: dict[int, int] = {}
        for item in PSS10_ITEMS:
            num = item["number"]
            badge = " *(reverse-scored)*" if item["reverse"] else ""
            responses[num] = st.radio(
                f"**{num}.** {item['text']}{badge}",
                options=[val for val, _ in PSS10_OPTIONS],
                index=2,
                format_func=lambda v: option_labels[v],
                horizontal=True,
                key=f"pss10_q{num}",
            )
        submitted = st.form_submit_button("Calculate & Save PSS-10 Score", type="primary")

    if submitted:
        result = score_pss10(responses)
        save_pss10_submission(anon_id, responses, result)
        st.success(
            f"Saved! PSS-10 score: **{result['total_score']} / 40** — **{result['severity_band']}**"
        )
        history = get_pss10_history(anon_id)

    if history:
        latest = history[0]
        st.divider()
        st.markdown("### Latest PSS-10 Breakdown")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Score", f"{latest['total_score']} / 40")
        c2.metric("Band (screening)", latest["severity_band"].replace(" perceived stress", ""))
        c3.metric("Submissions", len(history))

        st.caption(
            "Items **4, 5, 7, and 8** are reverse-scored using `4 - raw` "
            "because they are positively worded."
        )
        rows = [
            {
                "Item": it["number"],
                "Raw (0–4)": it["raw"],
                "Answer": it["raw_label"],
                "Reverse?": "Yes (4 − raw)" if it["reverse_scored"] else "No",
                "Scored": it["scored"],
            }
            for it in latest["scored_items"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_weekly_tab(anon_id: str) -> None:
    """10-question weekly check-in with integrated follow-up on last week's action."""
    st.subheader("Weekly Check-in (10 Questions)")
    st.caption(
        "Reflect on the **past 7 days**. Higher numbers mean more strain/difficulty "
        "(1 = Never / Not at all, 5 = Always / Extremely)."
    )

    option_labels = {val: f"{val} — {label}" for val, label in WEEKLY_OPTIONS}
    checkins = get_weekly_checkins(anon_id)
    prev_checkin = checkins[0] if checkins else None
    active_plan = get_active_action_plan(anon_id)

    with st.form("weekly_form"):
        adherence = None
        if active_plan and prev_checkin:
            st.markdown("### Follow-up on Last Week's Step")
            with st.container(border=True):
                st.markdown(
                    f"**Area:** {active_plan['area']}  \n"
                    f"**Step:** {active_plan['action_title']}  \n"
                    f"{active_plan['action_step']}"
                )
                adherence = st.radio(
                    "Did you do this suggested step since your last check-in?",
                    options=ADHERENCE_OPTIONS,
                    index=0,
                    horizontal=True,
                    key="followup_adherence",
                )
            st.divider()

        responses: dict[str, int] = {}
        for area in AREAS:
            st.markdown(f"**{area}**")
            for item in WEEKLY_ITEMS:
                if item["area"] != area:
                    continue
                responses[item["id"]] = st.radio(
                    item["text"],
                    options=[val for val, _ in WEEKLY_OPTIONS],
                    index=1,
                    format_func=lambda v: option_labels[v],
                    horizontal=True,
                    key=f"weekly_{item['id']}",
                )
            st.markdown("")

        submitted = st.form_submit_button("Save Weekly Check-in", type="primary")

    if submitted:
        scoring_result = score_weekly_checkin(responses)
        safety_result = evaluate_safety_flag(
            current_low_mood=scoring_result["low_mood_score"],
            current_loneliness=scoring_result["loneliness_score"],
            previous_low_mood=(
                prev_checkin["low_mood_score"] if prev_checkin else None
            ),
            previous_loneliness=(
                prev_checkin["loneliness_score"] if prev_checkin else None
            ),
        )
        new_checkin_id = save_weekly_checkin(
            anon_id, responses, scoring_result, safety_result
        )

        # Follow-up comparison + keep/change decision, OR first-time action selection
        if active_plan and prev_checkin and adherence is not None:
            followup = decide_keep_or_change(
                previous_action=active_plan,
                adherence=adherence,
                previous_area_scores=prev_checkin["area_scores"],
                current_area_scores=scoring_result["area_scores"],
                current_top_areas=scoring_result["top_areas"],
                previous_overall_total=prev_checkin["overall_total"],
                current_overall_total=scoring_result["overall_total"],
            )
            review_action_plan(active_plan["id"], new_checkin_id, followup)
            save_action_plan(anon_id, new_checkin_id, followup["next_action"])

            st.success("Check-in & follow-up saved! See your updated step in **4. Action & Follow-up**.")
            c1, c2, c3 = st.columns(3)
            c1.metric(
                f"{followup['previous_area']} Score",
                f"{followup['followup_area_score']} / 10",
                delta=f"{followup['area_delta']:+d}",
                delta_color="inverse",
            )
            c2.metric(
                "Overall Sum",
                f"{followup['current_overall_total']} / 50",
                delta=f"{followup['overall_delta']:+d}",
                delta_color="inverse",
            )
            c3.metric("Rule Decision", followup["decision"].upper())
            st.info(followup["decision_reason"])
        else:
            prev_top = prev_checkin["top_areas"] if prev_checkin else None
            new_action = choose_action(
                area_scores=scoring_result["area_scores"],
                top_areas=scoring_result["top_areas"],
                previous_top_areas=prev_top,
            )
            save_action_plan(anon_id, new_checkin_id, new_action)
            st.success(
                f"Check-in saved! (Overall sum: **{scoring_result['overall_total']} / "
                f"{scoring_result['overall_max']}**). View your suggested step in "
                "**4. Action & Follow-up**."
            )

        if safety_result["show_banner"]:
            render_safety_banner(safety_result["level"], safety_result["reasons"])


def render_cause_profile_tab(anon_id: str) -> None:
    """Display scores per area, highest area(s), exact triggering answers, and safety banner."""
    st.subheader("Cause Profile (Latest Weekly Check-in)")
    checkins = get_weekly_checkins(anon_id)
    if not checkins:
        st.info("No weekly check-in yet. Complete the **Weekly Check-in** tab first.")
        return

    latest = checkins[0]
    if latest["safety_level"] != "none":
        render_safety_banner(latest["safety_level"], latest["safety_reasons"])

    area_scores = latest["area_scores"]
    top_areas = latest["top_areas"]
    top_score = area_scores[top_areas[0]]["score"]

    st.caption(f"Week: `{latest['week_label']}` | Submitted: `{latest['submitted_at']}`")

    if len(top_areas) == 1:
        st.markdown(f"### Highest Stressor Area: **{top_areas[0]}** ({top_score} / 10)")
    else:
        joined = " & ".join(top_areas)
        st.markdown(f"### Tied Highest Stressor Areas: **{joined}** ({top_score} / 10 each)")

    # Transparent explanation of the exact answers leading to the highest area(s)
    with st.container(border=True):
        st.markdown("**Answers that led to this result:**")
        for area in top_areas:
            st.markdown(f"*{area}*")
            for entry in area_scores[area]["items"]:
                st.markdown(
                    f"- {entry['text']} → **{entry['value']}/5 ({entry['label']})**"
                )

    st.markdown("### All 5 Areas")
    chart_df = pd.DataFrame(
        [
            {
                "Area": area,
                "Score (2–10)": area_scores[area]["score"],
            }
            for area in AREAS
        ]
    ).set_index("Area")
    st.bar_chart(chart_df)

    table_rows = [
        {
            "Area": area,
            "Score": f"{area_scores[area]['score']} / {area_scores[area]['max_score']}",
            "Average (1–5)": area_scores[area]["mean"],
            "% of Max": f"{area_scores[area]['percent']}%",
            "Highest?": "Yes" if area in top_areas else "",
        }
        for area in AREAS
    ]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")


def render_action_tab(anon_id: str) -> None:
    """Show the one active practical step + past follow-up comparisons."""
    st.subheader("This Week's Small, Practical Action")
    checkins = get_weekly_checkins(anon_id)
    if not checkins:
        st.info("Complete a **Weekly Check-in** first to get a tailored action step.")
        return

    active_plan = get_active_action_plan(anon_id)
    if not active_plan:
        # Handles check-ins saved earlier in Phase 2 before action_plans existed
        st.info("Your latest check-in does not have an action plan yet.")
        if st.button("Generate One Action for Latest Check-in", type="primary"):
            latest = checkins[0]
            prev_top = checkins[1]["top_areas"] if len(checkins) > 1 else None
            new_action = choose_action(
                area_scores=latest["area_scores"],
                top_areas=latest["top_areas"],
                previous_top_areas=prev_top,
            )
            save_action_plan(anon_id, latest["id"], new_action)
            st.rerun()
        return

    with st.container(border=True):
        st.caption(f"Focus area: **{active_plan['area']}**")
        st.markdown(f"### {active_plan['action_title']}")
        st.write(active_plan["action_step"])
        if active_plan.get("why"):
            st.markdown(f"*Why this helps:* {active_plan['why']}")
        st.caption(f"How this was chosen: {active_plan['selection_reason']}")

    st.caption(
        "Next time you submit a **Weekly Check-in**, StressLens will ask whether you "
        "did this step, compare your scores, and either **keep** or **change** the suggestion."
    )

    history = [p for p in get_action_history(anon_id) if p["status"] == "reviewed"]
    if history:
        st.divider()
        st.markdown("### Past Follow-up Reviews")
        rows = [
            {
                "Area": p["area"],
                "Step": p["action_title"],
                "Did it?": p["adherence"],
                "Area Before → After": (
                    f"{p['previous_area_score']} → {p['followup_area_score']} "
                    f"({p['area_delta']:+d})"
                ),
                "Overall Before → After": (
                    f"{p['previous_overall_total']} → {p['followup_overall_total']} "
                    f"({p['overall_delta']:+d})"
                ),
                "Decision": p["decision"].upper(),
            }
            for p in history
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        with st.expander("See rule explanations for past reviews"):
            for p in history:
                st.markdown(f"- **{p['action_title']}** ({p['decision'].upper()}): {p['decision_reason']}")

    st.caption("Next: explore your trends over time in **5. Dashboard**.")


def render_dashboard_tab(anon_id: str) -> None:
    """Longitudinal progress dashboard (strictly from the user's SQLite rows)."""
    st.subheader("My Progress Dashboard")
    checkins = get_weekly_checkins(anon_id)
    pss_history = get_pss10_history(anon_id)
    action_history = get_action_history(anon_id)
    active_plan = get_active_action_plan(anon_id)

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    if pss_history:
        pss_delta = (
            pss_history[0]["total_score"] - pss_history[1]["total_score"]
            if len(pss_history) >= 2
            else None
        )
        c1.metric(
            "Latest PSS-10",
            f"{pss_history[0]['total_score']} / 40",
            delta=f"{pss_delta:+d}" if pss_delta is not None else None,
            delta_color="inverse",
        )
    else:
        c1.metric("Latest PSS-10", "Not taken")

    if checkins:
        wk_delta = (
            checkins[0]["overall_total"] - checkins[1]["overall_total"]
            if len(checkins) >= 2
            else None
        )
        c2.metric(
            "Latest Weekly Sum",
            f"{checkins[0]['overall_total']} / 50",
            delta=f"{wk_delta:+d}" if wk_delta is not None else None,
            delta_color="inverse",
        )
    else:
        c2.metric("Latest Weekly Sum", "None yet")

    c3.metric("Weekly Check-ins", len(checkins))
    c4.metric("Active Focus Area", active_plan["area"] if active_plan else "—")

    if not checkins and not pss_history:
        st.info(
            "No records saved yet. Complete **1. Baseline (PSS-10)** and "
            "**2. Weekly Check-in** to populate your dashboard."
        )
        return

    # Weekly trends
    if checkins:
        st.divider()
        trends_df = build_weekly_trends_df(checkins)
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("### Overall Weekly Score (10–50)")
            st.caption("Lower values indicate less reported strain.")
            st.line_chart(trends_df.set_index("Entry")[["Overall (10-50)"]])

        with col_right:
            st.markdown("### Low Mood & Loneliness (1–5)")
            st.caption(
                "Safety rule: ≥4 in 2 consecutive check-ins triggers the "
                "support alert with Tele-MANAS (14416)."
            )
            st.line_chart(
                trends_df.set_index("Entry")[["Low Mood (1-5)", "Loneliness (1-5)"]]
            )

        st.markdown("### Stressor Areas Over Time (2–10 each)")
        selected_areas = st.multiselect(
            "Choose area(s) to compare",
            options=AREAS,
            default=AREAS,
            key="dashboard_area_select",
        )
        if selected_areas:
            st.line_chart(trends_df.set_index("Entry")[selected_areas])
        else:
            st.info("Select at least one area above to view its trend line.")

        with st.expander("Full weekly check-in table"):
            st.dataframe(
                trends_df[
                    ["Week", "Submitted", "Overall (10-50)", "Top Area(s)", "Safety Flag"]
                    + AREAS
                ],
                hide_index=True,
                width="stretch",
            )

    # PSS-10 monthly history
    if pss_history:
        st.divider()
        st.markdown("### Monthly PSS-10 Baseline History (0–40)")
        pss_df = build_pss10_history_df(pss_history)
        if len(pss_df) >= 2:
            st.line_chart(pss_df.set_index("Entry")[["Total Score (0-40)"]])
        else:
            st.caption("One baseline completed so far. Add another next month to see the trend.")
        st.dataframe(
            pss_df[["Date", "Total Score (0-40)", "Band"]],
            hide_index=True,
            width="stretch",
        )

    # Action follow-up summary
    if action_history:
        st.divider()
        st.markdown("### Action & Follow-up Summary")
        summary = build_action_summary(action_history)
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Reviewed", summary["reviewed_count"])
        a2.metric("Yes / Partly / No", f"{summary['adherence_counts']['Yes']} / {summary['adherence_counts']['Partly']} / {summary['adherence_counts']['No']}")
        a3.metric("Keep / Change", f"{summary['decision_counts']['keep']} / {summary['decision_counts']['change']}")
        a4.metric(
            "Avg Δ (Done)",
            f"{summary['avg_area_delta_when_done']:+.2f}"
            if summary["avg_area_delta_when_done"] is not None
            else "—",
        )
        a5.metric(
            "Avg Δ (Skipped)",
            f"{summary['avg_area_delta_when_skipped']:+.2f}"
            if summary["avg_area_delta_when_skipped"] is not None
            else "—",
        )
        st.caption(
            "Avg Δ shows mean change in the focus area score (negative = improvement). "
            "With small numbers of check-ins, treat this as personal tracking only, not proof of causation."
        )


def render_dataset_analysis_tab() -> None:
    """Read-only view of Phase 1 results loaded straight from phase1_report.json."""
    st.subheader("Dataset Analysis (Phase 1 — Analysis Only)")
    st.info(
        "The two provided CSVs are analyzed **separately** and **never merged**. "
        "All ML metrics below are loaded directly from `outputs/phase1_report.json` "
        "to inspect dataset quality. **User scores and suggestions come strictly from "
        "transparent rules, NOT from these ML models.**"
    )

    report = load_phase1_report()
    if not report:
        st.warning(
            "Could not find `outputs/phase1_report.json`. Run Phase 1 first:\n\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe analysis\\phase1_data_analysis.py\n"
            "```"
        )
        return

    choice = st.radio(
        "Select dataset to inspect",
        options=["Stress_Dataset.csv", "StressLevelDataset.csv"],
        horizontal=True,
        key="dataset_analysis_choice",
    )
    ds = report["datasets"][choice]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", ds["raw_shape"][0])
    m2.metric("Cleaned Rows", ds["cleaned_shape"][0])
    m3.metric("Columns", ds["cleaned_shape"][1])
    m4.metric("Missing Cells (raw)", ds["raw_missing_cells"])

    st.markdown("### Cleaning Log (Every Change)")
    for i, line in enumerate(ds["cleaning_changes"], start=1):
        st.markdown(f"{i}. {line}")

    st.markdown("### Class Distribution (Cleaned)")
    cls_rows = [
        {"Class": k, "Count": v, "Percent": f"{ds['cleaned_class_pct'][k]}%"}
        for k, v in ds["cleaned_class_counts"].items()
    ]
    cls_df = pd.DataFrame(cls_rows)
    col_t, col_c = st.columns([1, 2])
    with col_t:
        st.dataframe(cls_df, hide_index=True, width="stretch")
    with col_c:
        st.bar_chart(cls_df.set_index("Class")[["Count"]])

    # Dataset-specific data-quality check
    if choice == "Stress_Dataset.csv":
        st.markdown("### Label-Derivation Check (Total of 23 Survey Items)")
        ldc = ds["label_derivation_check"]
        score_rows = [
            {
                "Class": cls,
                "n": st_row["count"],
                "Min": st_row["min"],
                "Median": st_row["median"],
                "Mean": st_row["mean"],
                "Max": st_row["max"],
            }
            for cls, st_row in ldc["total_score_by_class"].items()
        ]
        st.dataframe(pd.DataFrame(score_rows), hide_index=True, width="stretch")
        tcv = ldc["total_score_only_cv_balanced_acc"]
        st.caption(
            "Total score alone (5-fold CV balanced accuracy): "
            f"Decision Tree (depth=3) = **{tcv['DecisionTree_depth3_mean']:.4f} "
            f"± {tcv['DecisionTree_depth3_std']:.4f}**, "
            f"Logistic Regression (balanced) = **{tcv['LogisticRegression_balanced_mean']:.4f} "
            f"± {tcv['LogisticRegression_balanced_std']:.4f}**."
        )
        models_dict = ds["models_balanced_weights_lr_rf"]
    else:
        st.markdown("### Synthetic-Pattern Check (`blood_pressure` & Single Features)")
        spc = ds["synthetic_pattern_checks"]
        bp_df = pd.DataFrame.from_dict(
            spc["blood_pressure_vs_stress_level"], orient="index"
        )
        bp_df.index.name = "blood_pressure"
        st.dataframe(bp_df, width="stretch")
        st.caption(
            f"`blood_pressure` alone matches **{spc['blood_pressure_alone_correct_rows']} / "
            f"{ds['cleaned_shape'][0]}** rows (**{spc['blood_pressure_alone_accuracy']*100:.2f}%**)."
        )
        sf_df = pd.DataFrame(spc["single_feature_balanced_acc_all"][:10])
        sf_df.columns = ["Feature", "Single-Feature Bal. Acc", "Std"]
        st.dataframe(sf_df, hide_index=True, width="stretch")
        models_dict = ds["models_unweighted_near_balanced_classes"]

    st.markdown("### Stratified 5-Fold CV Model Comparison")
    comp_rows = []
    for name, m in models_dict.items():
        comp_rows.append(
            {
                "Model": name,
                "Mean Fold Bal. Acc": f"{m['mean_fold_balanced_accuracy']:.4f} ± {m['std_fold_balanced_accuracy']:.4f}",
                "OOF Bal. Acc": f"{m['oof_balanced_accuracy']:.4f}",
                "OOF Accuracy (contrast)": f"{m['oof_accuracy']:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

    st.markdown("### Per-Class Precision, Recall & Confusion Matrices")
    for name, m in models_dict.items():
        with st.expander(f"{name} — per-class metrics & confusion matrix"):
            pc_rows = [
                {
                    "Class": cls,
                    "Precision": stats["precision"],
                    "Recall": stats["recall"],
                    "F1": stats["f1_score"],
                    "Support": stats["support"],
                }
                for cls, stats in m["per_class"].items()
            ]
            st.dataframe(pd.DataFrame(pc_rows), hide_index=True, width="stretch")
            labels = m["confusion_matrix_labels"]
            cm_df = pd.DataFrame(
                m["confusion_matrix"],
                index=[f"True: {l}" for l in labels],
                columns=[f"Pred: {l}" for l in labels],
            )
            st.dataframe(cm_df, width="stretch")


def main() -> None:
    anon_id = st.session_state.get("anon_id")
    if not anon_id:
        render_onboarding()
        return

    render_sidebar(anon_id)

    st.title("StressLens")
    st.caption(SCREENING_NOTICE)

    if st.session_state.pop("just_created", False):
        st.success(
            f"Your anonymous ID is **`{anon_id}`**. Write it down if you want to "
            "track progress across future weeks."
        )

    # Always surface persistent/high safety banner at the top if latest check-in flagged it
    checkins = get_weekly_checkins(anon_id)
    if checkins and checkins[0]["safety_level"] != "none":
        render_safety_banner(
            checkins[0]["safety_level"],
            checkins[0]["safety_reasons"],
        )

    tab_pss, tab_weekly, tab_profile, tab_action, tab_dash, tab_data = st.tabs(
        [
            "1. Baseline (PSS-10)",
            "2. Weekly Check-in",
            "3. Cause Profile",
            "4. Action & Follow-up",
            "5. Dashboard",
            "6. Dataset Analysis",
        ]
    )
    with tab_pss:
        render_pss10_tab(anon_id)
    with tab_weekly:
        render_weekly_tab(anon_id)
    with tab_profile:
        render_cause_profile_tab(anon_id)
    with tab_action:
        render_action_tab(anon_id)
    with tab_dash:
        render_dashboard_tab(anon_id)
    with tab_data:
        render_dataset_analysis_tab()


if __name__ == "__main__":
    main()
