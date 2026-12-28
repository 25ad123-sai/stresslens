"""
StressLens — Phase 1: Data Analysis (Exploratory Analysis & Cleaning)

IMPORTANT:
- The two CSV datasets are analyzed SEPARATELY and NEVER merged.
- The ML models here are for ANALYSIS ONLY (to inspect dataset quality,
  class imbalance, possible label derivation, and possible synthetic patterns).
- Actual user scores and suggestions in the app come from transparent rules
  (PSS-10 + weekly check-in rules), NOT from these ML models.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Paths relative to the project root (stresslens/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
N_SPLITS = 5


def shorten_stress_type(raw_label: str) -> str:
    """Map the long survey target strings to short, readable class names."""
    text = str(raw_label).strip()
    if text.startswith("Eustress"):
        return "Eustress"
    if text.startswith("Distress"):
        return "Distress"
    if text.startswith("No Stress"):
        return "No Stress"
    return text


def build_models(use_balanced_weights: bool = True) -> dict[str, Any]:
    """
    Create the three models we compare.

    Why StandardScaler for Logistic Regression?
    - Features like Age or depression (0-27) have larger numeric scales than
      0-1 or 1-5 items. Scaling keeps Logistic Regression fair and stable.
    - Tree models (Random Forest, Gradient Boosting) do not need scaling.

    Note on class weights:
    - Scikit-learn's GradientBoostingClassifier has no class_weight parameter,
      so only Logistic Regression and Random Forest use class_weight='balanced'
      when classes are heavily imbalanced.
    """
    cw = "balanced" if use_balanced_weights else None
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight=cw,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight=cw,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_single_features(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    """
    Fit a tiny Decision Tree (max_depth=3) using ONLY ONE feature at a time.
    If one feature alone gets very high balanced accuracy, the target may be
    rule-derived or synthetic.
    """
    results = []
    for col in X.columns:
        clf = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
        scores = cross_val_score(
            clf,
            X[[col]],
            y,
            cv=cv,
            scoring="balanced_accuracy",
        )
        results.append(
            {
                "feature": col,
                "mean_balanced_accuracy": round(float(scores.mean()), 4),
                "std_balanced_accuracy": round(float(scores.std()), 4),
            }
        )
    results.sort(key=lambda r: r["mean_balanced_accuracy"], reverse=True)
    return results


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    class_names: list[str],
    use_balanced_weights: bool = True,
) -> dict[str, Any]:
    """
    Compare Logistic Regression, Random Forest, and Gradient Boosting using
    stratified 5-fold cross-validation.

    Why stratified 5-fold CV?
    - Every fold keeps roughly the same class proportions (crucial when
      Distress is only ~3.8% of Stress_Dataset.csv).
    """
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(use_balanced_weights=use_balanced_weights)
    out: dict[str, Any] = {}

    for name, model in models.items():
        fold_bal_acc = cross_val_score(
            model, X, y, cv=cv, scoring="balanced_accuracy"
        )
        y_pred = cross_val_predict(model, X, y, cv=cv)

        bal_acc_oof = balanced_accuracy_score(y, y_pred)
        acc_oof = accuracy_score(y, y_pred)
        report_dict = classification_report(
            y,
            y_pred,
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y, y_pred, labels=class_names)

        per_class = {}
        for cls in class_names:
            cls_stats = report_dict[str(cls)]
            per_class[str(cls)] = {
                "precision": round(float(cls_stats["precision"]), 4),
                "recall": round(float(cls_stats["recall"]), 4),
                "f1_score": round(float(cls_stats["f1-score"]), 4),
                "support": int(cls_stats["support"]),
            }

        out[name] = {
            "fold_balanced_accuracy": [round(float(s), 4) for s in fold_bal_acc],
            "mean_fold_balanced_accuracy": round(float(fold_bal_acc.mean()), 4),
            "std_fold_balanced_accuracy": round(float(fold_bal_acc.std()), 4),
            "oof_balanced_accuracy": round(float(bal_acc_oof), 4),
            "oof_accuracy": round(float(acc_oof), 4),
            "per_class": per_class,
            "confusion_matrix_labels": [str(c) for c in class_names],
            "confusion_matrix": cm.astype(int).tolist(),
        }

    return out


def get_top_feature_importances(
    X: pd.DataFrame, y: pd.Series, top_n: int = 10, use_balanced_weights: bool = True
) -> list[dict[str, Any]]:
    """Exploratory Random Forest feature importances (fit on cleaned data only)."""
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced" if use_balanced_weights else None,
        random_state=RANDOM_STATE,
    )
    rf.fit(X, y)
    pairs = sorted(
        zip(X.columns, rf.feature_importances_),
        key=lambda p: p[1],
        reverse=True,
    )
    return [
        {"feature": col, "importance": round(float(imp), 4)}
        for col, imp in pairs[:top_n]
    ]


def analyze_stress_survey_dataset() -> dict[str, Any]:
    """Load, inspect, clean, and analyze Stress_Dataset.csv (kept separate)."""
    raw_path = DATA_DIR / "Stress_Dataset.csv"
    df_raw = pd.read_csv(raw_path)

    changes: list[str] = []
    target_col = "Which type of stress do you primarily experience?"

    raw_shape = [int(df_raw.shape[0]), int(df_raw.shape[1])]
    raw_missing = int(df_raw.isna().sum().sum())
    raw_exact_dups = int(df_raw.duplicated().sum())

    # 1. Copy and strip whitespace in column names & target text
    df = df_raw.copy()
    orig_cols = list(df.columns)
    df.columns = [c.strip() for c in df.columns]
    if list(df.columns) != orig_cols:
        changes.append("Stripped leading/trailing whitespace from column names.")
    else:
        changes.append("Checked column names: no extra whitespace found.")

    raw_label_counts = {
        str(k): int(v) for k, v in df[target_col].value_counts().items()
    }
    label_mapping = {
        raw: shorten_stress_type(raw) for raw in sorted(df[target_col].unique())
    }
    df[target_col] = df[target_col].map(shorten_stress_type)
    changes.append(
        "Shortened target labels for readability (Eustress / Distress / No Stress)."
    )

    # 2. Check missing values
    if raw_missing > 0:
        df = df.dropna()
        changes.append(f"Dropped {raw_missing} missing cell(s) / affected rows.")
    else:
        changes.append("Checked missing values: 0 missing cells found.")

    # 3. Check duplicate question header (.1 column)
    dup_q_a = "Have you been dealing with anxiety or tension recently?"
    dup_q_b = "Have you been dealing with anxiety or tension recently?.1"
    dup_q_match_count = int((df[dup_q_a] == df[dup_q_b]).sum())
    dup_q_diff_count = int((df[dup_q_a] != df[dup_q_b]).sum())
    dup_q_corr = round(float(df[dup_q_a].corr(df[dup_q_b])), 4)
    renamed_dup_col = (
        "Have you been dealing with anxiety or tension recently? [COL_2_DUPLICATE_HEADER]"
    )
    df = df.rename(columns={dup_q_b: renamed_dup_col})
    changes.append(
        f"Flagged duplicate question header ('{dup_q_b}'): identical to '{dup_q_a}' "
        f"in {dup_q_match_count}/{len(df)} rows and different in {dup_q_diff_count} rows "
        f"(Pearson r={dup_q_corr}). Kept as separate column for analysis with clear suffix."
    )

    # 4. Drop exact duplicate rows (keep first occurrence)
    before_dups = len(df)
    dup_class_counts = {
        str(k): int(v)
        for k, v in df[df.duplicated(keep="first")][target_col].value_counts().items()
    }
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    dropped_dups = before_dups - len(df)
    changes.append(
        f"Removed {dropped_dups} exact duplicate rows (kept first occurrence); "
        f"removed by class: {dup_class_counts}. Rows: {before_dups} -> {len(df)}."
    )

    # 5. Report implausible ages (keep ages 14..45; drop Age > 80 like Age=100)
    age_counts_before = {
        int(k): int(v) for k, v in sorted(df["Age"].value_counts().items())
    }
    implausible_mask = (df["Age"] < 14) | (df["Age"] > 80)
    implausible_rows_info = [
        {
            "age": int(row["Age"]),
            "gender": int(row["Gender"]),
            "target": str(row[target_col]),
        }
        for _, row in df[implausible_mask].iterrows()
    ]
    before_age = len(df)
    df = df[~implausible_mask].reset_index(drop=True)
    dropped_age = before_age - len(df)
    changes.append(
        f"Removed {dropped_age} row(s) with implausible age (<14 or >80): "
        f"{[r['age'] for r in implausible_rows_info]}. Rows: {before_age} -> {len(df)}."
    )

    # Note older adult ages (24-41) kept for transparency
    older_ages = {
        int(k): int(v)
        for k, v in sorted(df[df["Age"] >= 24]["Age"].value_counts().items())
    }
    changes.append(
        f"Kept {int((df['Age'] >= 24).sum())} row(s) with age 24-41 "
        f"(possible mature/postgraduate students): {older_ages}."
    )

    # 6. Check answer-only duplicate rows (ignoring Gender & Age) — report only
    survey_cols = [c for c in df.columns if c not in ("Gender", "Age", target_col)]
    answer_only_dups = int(df.duplicated(subset=survey_cols, keep="first").sum())
    changes.append(
        f"Checked duplicate survey answers ignoring Gender/Age: {answer_only_dups} "
        "row(s) found (kept because two different students can share the same answers)."
    )

    # 7. Verify numeric ranges
    range_issues = {}
    for col in survey_cols:
        col_min, col_max = int(df[col].min()), int(df[col].max())
        if col_min < 1 or col_max > 5:
            range_issues[col] = [col_min, col_max]
    if range_issues:
        changes.append(f"Found survey items outside 1-5: {range_issues}.")
    else:
        changes.append(
            f"Verified all {len(survey_cols)} survey item columns are within range 1-5."
        )

    # Save cleaned CSV
    cleaned_path = OUTPUT_DIR / "Stress_Dataset_cleaned.csv"
    df.to_csv(cleaned_path, index=False)

    # Class distribution after cleaning
    clean_class_counts = {
        str(k): int(v) for k, v in df[target_col].value_counts().items()
    }
    clean_class_pct = {
        k: round(v / len(df) * 100, 2) for k, v in clean_class_counts.items()
    }

    # Check if the target label may be derived from the sum/mean of answers
    total_score = df[survey_cols].sum(axis=1)
    # Also check excluding "Do you attend classes regularly?" (potentially reverse-oriented)
    attend_col = "Do you attend classes regularly?"
    survey_cols_no_attend = [c for c in survey_cols if c != attend_col]
    total_no_attend = df[survey_cols_no_attend].sum(axis=1)

    class_names = ["No Stress", "Eustress", "Distress"]
    score_by_class: dict[str, dict[str, Any]] = {}
    score_no_attend_by_class: dict[str, dict[str, Any]] = {}
    for cls in class_names:
        s = total_score[df[target_col] == cls]
        s2 = total_no_attend[df[target_col] == cls]
        score_by_class[cls] = {
            "count": int(len(s)),
            "min": int(s.min()),
            "q25": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "mean": round(float(s.mean()), 2),
            "q75": round(float(s.quantile(0.75)), 2),
            "max": int(s.max()),
        }
        score_no_attend_by_class[cls] = {
            "min": int(s2.min()),
            "median": round(float(s2.median()), 2),
            "mean": round(float(s2.mean()), 2),
            "max": int(s2.max()),
        }

    # Check how well total_score ALONE predicts the target via 5-fold stratified CV
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    total_score_df = pd.DataFrame({"total_survey_score": total_score})
    total_score_dt = cross_val_score(
        DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        total_score_df,
        df[target_col],
        cv=cv,
        scoring="balanced_accuracy",
    )
    total_score_lr = cross_val_score(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        total_score_df,
        df[target_col],
        cv=cv,
        scoring="balanced_accuracy",
    )

    # Check correlation of each item with encoded ordinal target (No Stress=0, Eustress=1, Distress=2)
    ord_map = {"No Stress": 0, "Eustress": 1, "Distress": 2}
    y_ord = df[target_col].map(ord_map)
    item_corrs = sorted(
        [
            {"feature": col, "pearson_r_with_ordinal_target": round(float(df[col].corr(y_ord)), 4)}
            for col in ["Gender", "Age"] + survey_cols
        ],
        key=lambda d: abs(d["pearson_r_with_ordinal_target"]),
        reverse=True,
    )

    # Also test total_no_attend score alone (Logistic Regression & Decision Tree)
    total_na_df = pd.DataFrame({"total_without_attendance": total_no_attend})
    total_na_lr = cross_val_score(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        total_na_df,
        df[target_col],
        cv=cv,
        scoring="balanced_accuracy",
    )

    # Run ML comparison on ALL cleaned features (Gender, Age, 23 survey items)
    feature_cols = ["Gender", "Age"] + survey_cols
    X = df[feature_cols]
    y = df[target_col]
    model_results = evaluate_models_cv(X, y, class_names, use_balanced_weights=True)
    single_feature_results = evaluate_single_features(X, y, cv)
    top_importances = get_top_feature_importances(
        X, y, top_n=10, use_balanced_weights=True
    )

    # Sensitivity check: without the [COL_2_DUPLICATE_HEADER] column
    feature_cols_no_dup = [c for c in feature_cols if c != renamed_dup_col]
    model_results_no_dup = evaluate_models_cv(
        df[feature_cols_no_dup], y, class_names, use_balanced_weights=True
    )

    # Also check unweighted Logistic Regression & Random Forest? No, just log the note.
    return {
        "dataset": "Stress_Dataset.csv",
        "raw_shape": raw_shape,
        "cleaned_shape": [int(df.shape[0]), int(df.shape[1])],
        "raw_missing_cells": raw_missing,
        "raw_exact_duplicates": raw_exact_dups,
        "answer_only_duplicates_kept": answer_only_dups,
        "duplicate_header_check": {
            "column_a": dup_q_a,
            "column_b_raw": dup_q_b,
            "identical_rows_raw": dup_q_match_count,
            "different_rows_raw": dup_q_diff_count,
            "pearson_r_raw": dup_q_corr,
        },
        "age_counts_after_dedup": age_counts_before,
        "implausible_ages_removed": implausible_rows_info,
        "label_mapping": label_mapping,
        "raw_class_counts": raw_label_counts,
        "cleaned_class_counts": clean_class_counts,
        "cleaned_class_pct": clean_class_pct,
        "cleaning_changes": changes,
        "cleaned_file": str(cleaned_path),
        "label_derivation_check": {
            "num_survey_items": len(survey_cols),
            "total_score_by_class": score_by_class,
            "total_score_without_attendance_by_class": score_no_attend_by_class,
            "total_score_only_cv_balanced_acc": {
                "DecisionTree_depth3_mean": round(float(total_score_dt.mean()), 4),
                "DecisionTree_depth3_std": round(float(total_score_dt.std()), 4),
                "LogisticRegression_balanced_mean": round(float(total_score_lr.mean()), 4),
                "LogisticRegression_balanced_std": round(float(total_score_lr.std()), 4),
                "LogisticRegression_no_attendance_mean": round(float(total_na_lr.mean()), 4),
                "LogisticRegression_no_attendance_std": round(float(total_na_lr.std()), 4),
            },
            "top_item_correlations_with_ordinal_target": item_corrs[:10],
            "bottom_item_correlations_with_ordinal_target": item_corrs[-5:],
        },
        "single_feature_top10_balanced_acc": single_feature_results[:10],
        "models_balanced_weights_lr_rf": model_results,
        "sensitivity_without_duplicate_header_col": {
            name: {
                "oof_balanced_accuracy": res["oof_balanced_accuracy"],
                "oof_accuracy": res["oof_accuracy"],
            }
            for name, res in model_results_no_dup.items()
        },
        "top10_rf_importances_analysis_only": top_importances,
    }


def analyze_stress_level_dataset() -> dict[str, Any]:
    """Load, inspect, clean, and analyze StressLevelDataset.csv (kept separate)."""
    raw_path = DATA_DIR / "StressLevelDataset.csv"
    df_raw = pd.read_csv(raw_path)

    changes: list[str] = []
    target_col = "stress_level"
    raw_shape = [int(df_raw.shape[0]), int(df_raw.shape[1])]
    raw_missing = int(df_raw.isna().sum().sum())
    raw_exact_dups = int(df_raw.duplicated().sum())

    df = df_raw.copy()
    orig_cols = list(df.columns)
    df.columns = [c.strip() for c in df.columns]
    if list(df.columns) != orig_cols:
        changes.append("Stripped leading/trailing whitespace from column names.")
    else:
        changes.append("Checked column names: no extra whitespace found.")

    if raw_missing > 0:
        df = df.dropna().reset_index(drop=True)
        changes.append(f"Dropped rows with missing values ({raw_missing} cells).")
    else:
        changes.append("Checked missing values: 0 missing cells found.")

    if raw_exact_dups > 0:
        before = len(df)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        changes.append(f"Removed {before - len(df)} exact duplicate rows.")
    else:
        changes.append("Checked exact duplicate rows: 0 found.")

    feature_cols = [c for c in df.columns if c != target_col]
    feature_only_dups = int(df.duplicated(subset=feature_cols, keep="first").sum())
    changes.append(
        f"Checked duplicate feature rows (ignoring target): {feature_only_dups} found."
    )

    # Document numeric ranges and dtypes
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        changes.append(f"Found non-numeric columns: {non_numeric}.")
    else:
        changes.append("Verified all 21 columns are numeric integers (no rows dropped).")

    # Save cleaned CSV
    cleaned_path = OUTPUT_DIR / "StressLevelDataset_cleaned.csv"
    df.to_csv(cleaned_path, index=False)

    # Feature summary (min, max, unique count)
    feature_summary = {
        col: {
            "min": int(df[col].min()),
            "max": int(df[col].max()),
            "nunique": int(df[col].nunique()),
        }
        for col in feature_cols
    }

    # Class distribution
    class_vals = [0, 1, 2]
    class_names = [str(c) for c in class_vals]
    clean_class_counts = {
        str(k): int(v) for k, v in sorted(df[target_col].value_counts().items())
    }
    clean_class_pct = {
        k: round(v / len(df) * 100, 2) for k, v in clean_class_counts.items()
    }

    # Check suspicious / synthetic patterns
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    X = df[feature_cols]
    y = df[target_col].astype(str)

    single_feature_results = evaluate_single_features(X, y, cv)

    # Cross-tab blood_pressure vs stress_level
    bp_ct = pd.crosstab(df["blood_pressure"], df[target_col])
    bp_crosstab = {
        str(bp): {str(cls): int(bp_ct.loc[bp, cls]) for cls in bp_ct.columns}
        for bp in bp_ct.index
    }

    # Check min/max per class for top 6 single features
    class_ranges_top: dict[str, dict[str, Any]] = {}
    for entry in single_feature_results[:6]:
        col = entry["feature"]
        per_cls = {}
        for c in class_vals:
            s = df.loc[df[target_col] == c, col]
            per_cls[str(c)] = {
                "min": int(s.min()),
                "q25": round(float(s.quantile(0.25)), 2),
                "median": round(float(s.median()), 2),
                "q75": round(float(s.quantile(0.75)), 2),
                "max": int(s.max()),
            }
        class_ranges_top[col] = per_cls

    # Check how many rows match the "clean" blood_pressure -> stress_level mapping
    # (Determine dominant class per blood_pressure value directly from the data)
    bp_dominant = bp_ct.idxmax(axis=1).to_dict()
    bp_matches = int((df[target_col] == df["blood_pressure"].map(bp_dominant)).sum())

    # Compare models (classes are nearly equal: ~33.9%, 32.5%, 33.5%)
    model_results = evaluate_models_cv(X, y, class_names, use_balanced_weights=False)
    top_importances = get_top_feature_importances(
        X, y, top_n=10, use_balanced_weights=False
    )

    # Also check how well models do WITHOUT blood_pressure (sensitivity check)
    cols_no_bp = [c for c in feature_cols if c != "blood_pressure"]
    model_results_no_bp = evaluate_models_cv(
        df[cols_no_bp], y, class_names, use_balanced_weights=False
    )

    return {
        "dataset": "StressLevelDataset.csv",
        "raw_shape": raw_shape,
        "cleaned_shape": [int(df.shape[0]), int(df.shape[1])],
        "raw_missing_cells": raw_missing,
        "raw_exact_duplicates": raw_exact_dups,
        "feature_only_duplicates": feature_only_dups,
        "cleaned_class_counts": clean_class_counts,
        "cleaned_class_pct": clean_class_pct,
        "cleaning_changes": changes,
        "cleaned_file": str(cleaned_path),
        "feature_summary": feature_summary,
        "synthetic_pattern_checks": {
            "blood_pressure_vs_stress_level": bp_crosstab,
            "blood_pressure_dominant_class_map": {
                str(k): int(v) for k, v in bp_dominant.items()
            },
            "blood_pressure_alone_correct_rows": bp_matches,
            "blood_pressure_alone_accuracy": round(bp_matches / len(df), 4),
            "single_feature_balanced_acc_all": single_feature_results,
            "top6_feature_ranges_by_class": class_ranges_top,
        },
        "models_unweighted_near_balanced_classes": model_results,
        "sensitivity_without_blood_pressure": {
            name: {
                "oof_balanced_accuracy": res["oof_balanced_accuracy"],
                "oof_accuracy": res["oof_accuracy"],
            }
            for name, res in model_results_no_bp.items()
        },
        "top10_rf_importances_analysis_only": top_importances,
    }


def print_confusion_matrix(labels: list[str], cm: list[list[int]]) -> None:
    """Pretty-print a labeled confusion matrix (rows=True, cols=Predicted)."""
    header = "True \\ Pred".ljust(13) + "".join(lbl.rjust(11) for lbl in labels)
    print("    " + header)
    for row_label, row in zip(labels, cm):
        vals = "".join(str(v).rjust(11) for v in row)
        print("    " + row_label.ljust(13) + vals)


def print_dataset_summary(res: dict[str, Any], models_key: str) -> None:
    print("\n" + "=" * 72)
    print(f"DATASET: {res['dataset']}  (kept SEPARATE, never merged)")
    print("=" * 72)
    print(f"Raw shape     : {res['raw_shape'][0]} rows x {res['raw_shape'][1]} cols")
    print(f"Cleaned shape : {res['cleaned_shape'][0]} rows x {res['cleaned_shape'][1]} cols")
    print("\nCleaning log (every change reported):")
    for i, ch in enumerate(res["cleaning_changes"], 1):
        print(f"  {i}. {ch}")

    print("\nClass distribution (cleaned):")
    for cls, cnt in res["cleaned_class_counts"].items():
        pct = res["cleaned_class_pct"][cls]
        print(f"  - {cls}: {cnt} ({pct}%)")

    if "label_derivation_check" in res:
        ldc = res["label_derivation_check"]
        print("\nLabel-derivation check (total score across all 23 survey items):")
        for cls, st in ldc["total_score_by_class"].items():
            print(
                f"  - {cls:10s}: min={st['min']:3d}, q25={st['q25']:5.1f}, "
                f"median={st['median']:5.1f}, mean={st['mean']:5.2f}, "
                f"q75={st['q75']:5.1f}, max={st['max']:3d} (n={st['count']})"
            )
        tcv = ldc["total_score_only_cv_balanced_acc"]
        print(
            "  Total score ALONE (5-fold CV balanced acc): "
            f"DT(depth=3)={tcv['DecisionTree_depth3_mean']:.4f} +/- {tcv['DecisionTree_depth3_std']:.4f}, "
            f"LR(balanced)={tcv['LogisticRegression_balanced_mean']:.4f} +/- {tcv['LogisticRegression_balanced_std']:.4f}"
        )
        print(
            "  Total score WITHOUT attendance col (LR balanced): "
            f"{tcv['LogisticRegression_no_attendance_mean']:.4f} +/- {tcv['LogisticRegression_no_attendance_std']:.4f}"
        )
        print("\nTop 5 single-feature balanced accuracy (DecisionTree depth=3, 5-fold CV):")
        for r in res["single_feature_top10_balanced_acc"][:5]:
            print(
                f"  - {r['mean_balanced_accuracy']:.4f} (+/- {r['std_balanced_accuracy']:.4f}) : {r['feature']}"
            )
    else:
        spc = res["synthetic_pattern_checks"]
        print("\nSynthetic-pattern check (blood_pressure vs stress_level):")
        for bp, counts in spc["blood_pressure_vs_stress_level"].items():
            print(f"  blood_pressure={bp}: {counts}")
        print(
            f"  -> blood_pressure ALONE matches {spc['blood_pressure_alone_correct_rows']}/"
            f"{res['cleaned_shape'][0]} rows ({spc['blood_pressure_alone_accuracy']*100:.2f}%)"
        )
        print("\nTop 10 single-feature balanced accuracy (DecisionTree depth=3, 5-fold CV):")
        for r in spc["single_feature_balanced_acc_all"][:10]:
            print(
                f"  - {r['mean_balanced_accuracy']:.4f} (+/- {r['std_balanced_accuracy']:.4f}) : {r['feature']}"
            )

    print("\nModel comparison (Stratified 5-Fold Cross-Validation):")
    for name, m in res[models_key].items():
        print(f"\n  [{name}]")
        print(
            f"    Mean fold balanced acc : {m['mean_fold_balanced_accuracy']:.4f} "
            f"(+/- {m['std_fold_balanced_accuracy']:.4f})"
        )
        print(f"    Out-of-fold bal. acc   : {m['oof_balanced_accuracy']:.4f}")
        print(f"    Out-of-fold accuracy   : {m['oof_accuracy']:.4f}  (for comparison only)")
        print("    Per-class metrics (precision / recall / F1 / support):")
        for cls, stats in m["per_class"].items():
            print(
                f"      {cls:10s}: P={stats['precision']:.4f}  "
                f"R={stats['recall']:.4f}  F1={stats['f1_score']:.4f}  "
                f"(n={stats['support']})"
            )
        print("    Confusion matrix (rows=True, cols=Predicted):")
        print_confusion_matrix(m["confusion_matrix_labels"], m["confusion_matrix"])

    if "sensitivity_without_duplicate_header_col" in res:
        print("\nSensitivity check — dropping the duplicate-header (.1) column:")
        for name, s in res["sensitivity_without_duplicate_header_col"].items():
            print(
                f"  - {name:20s}: bal_acc={s['oof_balanced_accuracy']:.4f}, "
                f"acc={s['oof_accuracy']:.4f}"
            )
    if "sensitivity_without_blood_pressure" in res:
        print("\nSensitivity check — dropping blood_pressure:")
        for name, s in res["sensitivity_without_blood_pressure"].items():
            print(
                f"  - {name:20s}: bal_acc={s['oof_balanced_accuracy']:.4f}, "
                f"acc={s['oof_accuracy']:.4f}"
            )

    print("\nTop 8 Random Forest feature importances (analysis only):")
    for item in res["top10_rf_importances_analysis_only"][:8]:
        print(f"  - {item['importance']:.4f} : {item['feature']}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    survey_report = analyze_stress_survey_dataset()
    level_report = analyze_stress_level_dataset()

    full_report = {
        "note": (
            "Analysis only. Datasets are never merged. "
            "User-facing scores and suggestions use transparent rules."
        ),
        "cv_settings": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "datasets": {
            "Stress_Dataset.csv": survey_report,
            "StressLevelDataset.csv": level_report,
        },
    }

    report_path = OUTPUT_DIR / "phase1_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print_dataset_summary(survey_report, "models_balanced_weights_lr_rf")
    print_dataset_summary(level_report, "models_unweighted_near_balanced_classes")

    print("\n" + "=" * 72)
    print(f"Saved cleaned datasets and report to: {OUTPUT_DIR}")
    print("  - Stress_Dataset_cleaned.csv")
    print("  - StressLevelDataset_cleaned.csv")
    print("  - phase1_report.json")
    print(
        "REMINDER: ML models are for dataset analysis ONLY. "
        "StressLens user scores and suggestions will come from transparent rules."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
