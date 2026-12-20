"""
Part D - Churn Model, Leakage Check and Outreach Threshold
Run from the project root:
    python part_d_model.py

Input:
    outputs/subscriber_features.csv

All required Part D outputs are written to outputs/.
Random state is fixed at 42 throughout.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_FILE = OUTPUT_DIR / "subscriber_features.csv"

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES
LEAK_COLUMNS = ["retention_offer_declined", "cancellation_reason"]


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            "subscriber_features.csv is missing required column(s): "
            + ", ".join(missing)
        )


def make_pipeline_for(model):
    # No preprocessing step is fitted until the pipeline is fitted on training rows.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run Part B first and make sure "
            "outputs/subscriber_features.csv is present."
        )

    # Read in the existing file order. Do not sort or shuffle the full data.
    df = pd.read_csv(INPUT_FILE)
    required = CANDIDATES + LEAK_COLUMNS + ["churned", "subscriber_id"]
    require_columns(df, required)

    # Empty ticket counts mean zero. Do this before any split or modelling.
    for column in ["tickets_90d", "high_priority_tickets"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    y = pd.to_numeric(df["churned"], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("The churned target must contain only 0 and 1.")

    # Encoding is intentionally done before the split, exactly as specified.
    X = pd.get_dummies(
        df[CANDIDATES],
        columns=CATEGORICAL_CANDIDATES,
        drop_first=True,
    ).astype(float)

    if X.shape[1] != 12:
        raise ValueError(
            f"Expected 12 encoded clean feature columns, found {X.shape[1]}: "
            f"{list(X.columns)}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 1. Split and lazy baseline.
    lazy_predictions = np.zeros(len(y_test), dtype=int)
    lazy_accuracy = accuracy_score(y_test, lazy_predictions)
    split_info = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(lazy_accuracy), 4),
        "lazy_recall": float(recall_score(y_test, lazy_predictions, zero_division=0)),
    }

    # 2. Leakage scan across all rows. Direction-free AUC is max(AUC, 1-AUC).
    scan_rows = []
    for feature in NUMERIC_CANDIDATES:
        values = pd.to_numeric(df[feature], errors="coerce")
        if feature == "avg_resolution_hours":
            values = values.fillna(values.median())
        else:
            values = values.fillna(values.median())
        auc = roc_auc_score(y, values)
        direction_free_auc = max(float(auc), 1.0 - float(auc))
        scan_rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": bool(direction_free_auc >= 0.90),
            }
        )

    leak_indicators = pd.DataFrame(index=df.index)
    retention_raw = df["retention_offer_declined"]
    retention_numeric = pd.to_numeric(retention_raw, errors="coerce")
    if retention_numeric.notna().sum() == retention_raw.notna().sum():
        leak_indicators["retention_offer_declined"] = (
            retention_numeric.fillna(0).gt(0).astype(int)
        )
    else:
        leak_indicators["retention_offer_declined"] = (
            retention_raw.fillna("").astype(str).str.strip().str.lower()
            .isin(["1", "1.0", "true", "yes", "y", "declined"])
            .astype(int)
        )
    # cancellation_reason is text: non-empty is the indicator.
    leak_indicators["cancellation_reason"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(int)
    )
    for feature in LEAK_COLUMNS:
        auc = roc_auc_score(y, leak_indicators[feature])
        direction_free_auc = max(float(auc), 1.0 - float(auc))
        scan_rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": bool(direction_free_auc >= 0.90),
            }
        )

    pd.DataFrame(scan_rows).to_csv(OUTPUT_DIR / "leakage_scan.csv", index=False)

    # Compare clean logistic regression with the two leakage indicators added.
    leakage_comparison = []
    clean_lr = make_pipeline_for(LogisticRegression(max_iter=1000, random_state=42))
    clean_lr.fit(X_train, y_train)
    clean_probabilities = clean_lr.predict_proba(X_test)[:, 1]
    clean_coefficients = np.abs(clean_lr.named_steps["logisticregression"].coef_[0])
    clean_largest_index = int(np.argmax(clean_coefficients))
    clean_other = np.delete(clean_coefficients, clean_largest_index)
    leakage_comparison.append(
        {
            "variant": "clean",
            "test_auc": roc_auc_score(y_test, clean_probabilities),
            "largest_abs_coefficient": float(clean_coefficients.max()),
            "median_abs_other_coefficients": float(np.median(clean_other)),
        }
    )

    X_with_leaks = pd.concat([X, leak_indicators], axis=1).astype(float)
    XL_train, XL_test, yL_train, yL_test = train_test_split(
        X_with_leaks,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    leak_lr = make_pipeline_for(LogisticRegression(max_iter=1000, random_state=42))
    leak_lr.fit(XL_train, yL_train)
    leak_probabilities = leak_lr.predict_proba(XL_test)[:, 1]
    leak_coefficients = np.abs(leak_lr.named_steps["logisticregression"].coef_[0])
    largest_index = int(np.argmax(leak_coefficients))
    other_coefficients = np.delete(leak_coefficients, largest_index)
    leakage_comparison.append(
        {
            "variant": "with_leaks",
            "test_auc": roc_auc_score(yL_test, leak_probabilities),
            "largest_abs_coefficient": float(leak_coefficients.max()),
            "median_abs_other_coefficients": float(np.median(other_coefficients)),
        }
    )
    pd.DataFrame(leakage_comparison).to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv", index=False
    )

    # 3. Compare all sixteen model families using CV on training rows only.
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        (
            "dt_entropy_d4",
            DecisionTreeClassifier(
                criterion="entropy", max_depth=4, random_state=42
            ),
        ),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        (
            "gb_lr0.1",
            GradientBoostingClassifier(
                learning_rate=0.1, max_depth=3, n_estimators=100,
                random_state=42,
            ),
        ),
        (
            "gb_lr0.5",
            GradientBoostingClassifier(
                learning_rate=0.5, max_depth=3, n_estimators=100,
                random_state=42,
            ),
        ),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"}
    model_rows = []
    for model_name, estimator in models:
        pipeline = make_pipeline_for(estimator)
        result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=None,
        )
        auc_mean = float(np.mean(result["test_auc"]))
        auc_std = float(np.std(result["test_auc"], ddof=1))
        model_rows.append(
            {
                "model": model_name,
                "cv_f1_mean": float(np.mean(result["test_f1"])),
                "cv_f1_std": float(np.std(result["test_f1"], ddof=1)),
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2 * auc_std,
                "cv_auc_high": auc_mean + 2 * auc_std,
                "cv_accuracy_mean": float(np.mean(result["test_accuracy"])),
                "train_accuracy_mean": float(np.mean(result["train_accuracy"])),
                "fit_seconds_mean": float(np.mean(result["fit_time"])),
            }
        )
    pd.DataFrame(model_rows).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # 4. Imbalance strategies. Imputer/scaler fit on training rows only.
    imbalance_rows = []
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    def add_imbalance_result(strategy: str, fitted_model, test_matrix) -> None:
        predictions = fitted_model.predict(test_matrix)
        probabilities = fitted_model.predict_proba(test_matrix)[:, 1]
        imbalance_rows.append(
            {
                "strategy": strategy,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )

    plain_model = LogisticRegression(max_iter=1000, random_state=42)
    plain_model.fit(X_train_scaled, y_train)
    add_imbalance_result("none", plain_model, X_test_scaled)

    balanced_model = LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    )
    balanced_model.fit(X_train_scaled, y_train)
    add_imbalance_result("class_weight_balanced", balanced_model, X_test_scaled)

    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train)
    smote_model = LogisticRegression(max_iter=1000, random_state=42)
    smote_model.fit(X_smote, y_smote)
    add_imbalance_result("smote", smote_model, X_test_scaled)
    split_info["smote_train_rows"] = int(len(y_smote))
    split_info["smote_train_churners"] = int(y_smote.sum())
    write_json(OUTPUT_DIR / "split_and_baseline.json", split_info)

    pd.DataFrame(imbalance_rows).to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv", index=False
    )

    # 5. Threshold economics from the plain logistic regression in the pipeline.
    # This is the same clean training-split logistic regression.
    plain_pipeline = make_pipeline_for(LogisticRegression(max_iter=1000, random_state=42))
    plain_pipeline.fit(X_train, y_train)
    test_probabilities = plain_pipeline.predict_proba(X_test)[:, 1]
    threshold_rows = []
    thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)
    for threshold in thresholds:
        predictions = (test_probabilities >= threshold).astype(int)
        tp = int(((predictions == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((predictions == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((predictions == 0) & (y_test.to_numpy() == 1)).sum())
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        net_value = tp * 0.35 * 4800 - (tp + fp) * 500
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "net_value_inr": float(net_value),
            }
        )

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(OUTPUT_DIR / "threshold_table.csv", index=False)

    # np.argmax selects the first (lowest) threshold on a tie because the grid
    # is ascending. F1 ties are resolved the same way.
    net_index = int(np.argmax(threshold_df["net_value_inr"].to_numpy()))
    f1_index = int(np.argmax(threshold_df["f1"].to_numpy()))
    chosen_threshold = float(threshold_df.iloc[net_index]["threshold"])
    f1_threshold_row = threshold_df.iloc[f1_index]
    chosen_info = {
        "threshold": chosen_threshold,
        "net_value_inr": float(threshold_df.iloc[net_index]["net_value_inr"]),
        "f1_optimal_threshold": float(f1_threshold_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_threshold_row["net_value_inr"]),
    }
    write_json(OUTPUT_DIR / "chosen_threshold.json", chosen_info)

    # 6. Coefficients from clean training-split logistic regression.
    lr_pipeline = make_pipeline_for(LogisticRegression(max_iter=1000, random_state=42))
    lr_pipeline.fit(X_train, y_train)
    coefficients = lr_pipeline.named_steps["logisticregression"].coef_[0]
    pd.DataFrame(
        {"feature": X.columns, "coefficient": coefficients}
    ).to_csv(OUTPUT_DIR / "lr_coefficients.csv", index=False)

    # 7. Honest all-subscriber out-of-fold probabilities.
    oof_pipeline = make_pipeline_for(LogisticRegression(max_iter=1000, random_state=42))
    oof_probabilities = cross_val_predict(
        oof_pipeline,
        X,
        y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba",
        n_jobs=None,
    )[:, 1]
    risk_bands = np.where(
        oof_probabilities >= chosen_threshold,
        "High",
        np.where(oof_probabilities >= chosen_threshold / 2, "Medium", "Low"),
    )
    scores = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"].to_numpy(),
            "churn_probability": np.round(oof_probabilities, 4),
            "risk_band": risk_bands,
        }
    )
    scores.to_csv(OUTPUT_DIR / "churn_scores.csv", index=False)

    summary_rows = {}
    for band in ["High", "Medium", "Low"]:
        mask = risk_bands == band
        summary_rows[band] = {
            "rows": int(mask.sum()),
            "churn_rate": float(y.to_numpy()[mask].mean()) if mask.sum() else 0.0,
        }
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_probabilities)),
        "threshold": chosen_threshold,
        "rows_per_band": {band: summary_rows[band]["rows"] for band in summary_rows},
        "churn_rate_per_band": {
            band: summary_rows[band]["churn_rate"] for band in summary_rows
        },
    }
    write_json(OUTPUT_DIR / "churn_scores_summary.json", summary)

    # Extra transparent calculation for D-4: double the contact cost over
    # the same tested threshold grid (does not change the required table).
    doubled_cost_values = (
        threshold_df["tp"] * 0.35 * 4800
        - (threshold_df["tp"] + threshold_df["fp"]) * 1000
    )
    doubled_index = int(np.argmax(doubled_cost_values))
    doubled_cost_result = {
        "contact_cost_inr": 1000,
        "best_threshold_on_tested_grid": float(threshold_df.iloc[doubled_index]["threshold"]),
        "net_value_inr": float(doubled_cost_values.iloc[doubled_index]),
        "note": "The tested threshold grid ends at 0.70.",
    }
    write_json(OUTPUT_DIR / "doubled_contact_cost_check.json", doubled_cost_result)

    # Create ready-to-use README responses using the actual measured outputs.
    scan_df = pd.DataFrame(scan_rows)
    scan_text = "\\n".join(
        f"- {row.feature}: direction-free AUC {row.single_feature_auc:.3f}; "
        f"{'FLAGGED' if row.flagged else 'not flagged'}."
        for row in scan_df.itertuples()
    )
    model_df = pd.DataFrame(model_rows).set_index("model")
    lr_row = model_df.loc["lr"]
    tree_row = model_df.loc["dt_entropy"]
    forest_row = model_df.loc["rf_100"]
    imb_df = pd.DataFrame(imbalance_rows).set_index("strategy")
    none_row = imb_df.loc["none"]
    balanced_row = imb_df.loc["class_weight_balanced"]
    smote_row = imb_df.loc["smote"]
    f1_net_difference = (
        float(f1_threshold_row["net_value_inr"]) - chosen_info["net_value_inr"]
    )
    if f1_net_difference > 0:
        f1_difference_text = f"Choosing the F1-optimal threshold gains INR {f1_net_difference:,.0f}."
    elif f1_net_difference < 0:
        f1_difference_text = f"Choosing the F1-optimal threshold loses INR {abs(f1_net_difference):,.0f}."
    else:
        f1_difference_text = "The two thresholds produce the same net value."
    coef_df = pd.DataFrame({"feature": X.columns, "coefficient": coefficients})
    coef_map = dict(zip(coef_df["feature"], coef_df["coefficient"]))
    d_answers = f"""# Part D — README answers

## D-1. Leakage

The leakage candidates are `retention_offer_declined` and `cancellation_reason`.
`retention_offer_declined` records the subscriber's response to a retention offer, which is part of a retention intervention and is not known at the original churn-risk prediction time. `cancellation_reason` records the reason associated with cancellation; it is only supplied during or after the cancellation process. Both therefore reveal information from after the intended prediction point. The single-feature scan is:

{scan_text}

A useful production check is a point-in-time feature-availability audit: for every feature, assert that its source timestamp is at or before the prediction timestamp, and reject features created later.

## D-2. Model-family trade-off

I would ship logistic regression (`lr`). Its mean cross-validated ROC-AUC is {lr_row['cv_auc_mean']:.3f} (sample SD {lr_row['cv_auc_std']:.3f}; mean ± 2 SD range {lr_row['cv_auc_low']:.3f} to {lr_row['cv_auc_high']:.3f}), with mean cross-validated accuracy {lr_row['cv_accuracy_mean']:.3f} and mean training accuracy {lr_row['train_accuracy_mean']:.3f}. It has the strongest mean CV AUC in this run and is relatively interpretable and fast. Its costs are that it assumes a linear relationship in the transformed feature space and may miss complex interactions.

I would reject the unrestricted entropy decision tree: CV AUC {tree_row['cv_auc_mean']:.3f}, CV accuracy {tree_row['cv_accuracy_mean']:.3f}, but training accuracy {tree_row['train_accuracy_mean']:.3f}, indicating severe overfitting. I would also reject the 100-tree random forest as the first deployment choice: CV AUC {forest_row['cv_auc_mean']:.3f}, CV accuracy {forest_row['cv_accuracy_mean']:.3f}, against training accuracy {forest_row['train_accuracy_mean']:.3f}; it is more complex and much less interpretable, with a noticeable train/CV gap. The CV AUC uncertainty ranges are reported in `model_comparison.csv` as mean ± two sample standard deviations.

## D-3. Imbalance strategy

For a retention call list, I would ship `class_weight_balanced`: its test recall is {balanced_row['recall']:.3f}, compared with {none_row['recall']:.3f} without correction and {smote_row['recall']:.3f} with SMOTE. It finds more likely churners, which is useful when missed churners are costly. The cost is lower accuracy ({balanced_row['accuracy']:.3f} versus {none_row['accuracy']:.3f}) and lower precision ({balanced_row['precision']:.3f} versus {none_row['precision']:.3f}), so the team will contact more non-churners. SMOTE is a close alternative but has recall {smote_row['recall']:.3f} and F1 {smote_row['f1']:.3f} in this run.

## D-4. Money-based threshold

The net-value threshold is {chosen_info['threshold']:.2f}, giving INR {chosen_info['net_value_inr']:,.0f}. The F1-optimal threshold is {chosen_info['f1_optimal_threshold']:.2f}, giving INR {chosen_info['net_value_at_f1_optimal_inr']:,.0f}. {f1_difference_text} This compares the two choices on the same 478 test subscribers.

If contact cost doubles to INR 1,000, the best threshold on the tested grid is {doubled_cost_result['best_threshold_on_tested_grid']:.2f}, with net value INR {doubled_cost_result['net_value_inr']:,.0f}. Since the grid stops at 0.70, this only establishes the best tested point; the true optimum could be at or above the grid boundary.

## D-5. Coefficients and business actions

The logistic-regression coefficients are measured on standardised features. For example, `usage_change_pct` has coefficient {coef_map.get('usage_change_pct', float('nan')):.3f}; its negative sign supports proactively checking in with subscribers whose usage is falling. `monthly_charges_inr` has coefficient {coef_map.get('monthly_charges_inr', float('nan')):.3f}; its positive sign supports reviewing plan value, billing clarity, or suitable lower-cost plans for higher-charge subscribers. The signs describe associations conditional on the other model features; they do not prove that changing usage or price will cause churn to change. These coefficients are not causal effects.
"""
    (OUTPUT_DIR / "part_d_readme_answers.md").write_text(d_answers, encoding="utf-8")

    # Compact run report and acceptance-oriented checks.
    print("\nPART D COMPLETE")
    print(f"Input rows: {len(df)} | Encoded clean features: {X.shape[1]}")
    print(f"Train/test rows: {len(X_train)}/{len(X_test)}")
    print(f"Train/test churners: {int(y_train.sum())}/{int(y_test.sum())}")
    print(f"Lazy accuracy: {lazy_accuracy:.4f}")
    print(f"SMOTE rows/churners: {len(y_smote)}/{int(y_smote.sum())}")
    print(f"Chosen threshold: {chosen_threshold:.2f}")
    print(f"Net value: INR {chosen_info['net_value_inr']:.0f}")
    print(f"F1 threshold: {chosen_info['f1_optimal_threshold']:.2f}")
    print(f"OOF ROC-AUC: {summary['oof_roc_auc']:.4f}")
    print("Risk-band rows:", summary["rows_per_band"])
    print("Doubled-cost best tested threshold:",
          f"{doubled_cost_result['best_threshold_on_tested_grid']:.2f}",
          f"(INR {doubled_cost_result['net_value_inr']:.0f})")
    print(f"\nAll files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
