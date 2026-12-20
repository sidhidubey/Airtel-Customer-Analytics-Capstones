
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
OUTPUTS = ROOT / "outputs"


def require_columns(df, columns, filename):
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )


def main():
    OUTPUTS.mkdir(exist_ok=True)

    # 1. Load the four required datasets.
    extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
    tickets = pd.read_csv(CLEAN / "tickets.csv")
    PART_BCD_OUTPUTS = ROOT.parent / "part_b_c_d" / "outputs"
    scores = pd.read_csv(PART_BCD_OUTPUTS / "churn_scores.csv")
    features = pd.read_csv(PART_BCD_OUTPUTS / "subscriber_features.csv")


    # 2. Check required columns.
    require_columns(
        extractions,
        ["ticket_id", "status", "issue_type", "urgency"],
        "extraction_results.csv"
    )

    require_columns(
        tickets,
        ["ticket_id", "subscriber_id", "created_at"],
        "data/clean/tickets.csv"
    )

    require_columns(
        scores,
        ["subscriber_id", "risk_band", "churn_probability"],
        "churn_scores.csv"
    )

    require_columns(
        features,
        ["subscriber_id", "churned"],
        "subscriber_features.csv"
    )

    # 3. Keep only accepted extractions.
    accepted = extractions[
        extractions["status"].astype(str).str.lower() == "accepted"
    ].copy()

    # 4. Attach ticket dates and subscriber IDs.
    ticket_info = tickets[
        ["ticket_id", "subscriber_id", "created_at"]
    ].copy()

    data = accepted.merge(
        ticket_info,
        on="ticket_id",
        how="left",
        validate="one_to_one"
    )

    # 5. Attach churn-risk scores.
    data = data.merge(
        scores[
            ["subscriber_id", "risk_band", "churn_probability"]
        ],
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    # 6. Check for missing joined data.
    required_joined = [
        "subscriber_id",
        "created_at",
        "risk_band",
        "churn_probability"
    ]

    if data[required_joined].isna().any().any():
        raise ValueError(
            "Some tickets are missing subscriber, date, or churn-risk data. "
            "Check the input CSV files."
        )

    # Convert dates for chronological sorting.
    data["created_at"] = pd.to_datetime(
        data["created_at"],
        errors="raise"
    )

    # 7. Define priority order.
    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    data["urgency_rank"] = (
        data["urgency"].str.lower().map(urgency_order)
    )

    data["risk_rank"] = data["risk_band"].map(risk_order)

    if data["urgency_rank"].isna().any():
        raise ValueError("Unexpected urgency value found.")

    if data["risk_rank"].isna().any():
        raise ValueError("Unexpected risk_band value found.")

    # 8. Build urgency-only queue.
    urgency_queue = data.sort_values(
        ["urgency_rank", "created_at", "ticket_id"],
        ascending=[True, True, True],
        kind="stable"
    ).head(25).copy()

    # 9. Build risk-aware queue.
    risk_queue = data.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
        ascending=[True, True, True, True],
        kind="stable"
    ).head(25).copy()

    # 10. Save the risk-aware priority queue.
    priority_output = risk_queue[
        [
            "ticket_id",
            "subscriber_id",
            "urgency",
            "issue_type",
            "risk_band",
            "churn_probability"
        ]
    ].copy()

    priority_output.to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False
    )

    # 11. Calculate actual churn rate using distinct subscribers.
    subscriber_features = features[
        ["subscriber_id", "churned"]
    ].drop_duplicates("subscriber_id").copy()

    subscriber_features["churned"] = pd.to_numeric(
        subscriber_features["churned"],
        errors="raise"
    )

    if not set(subscriber_features["churned"].unique()).issubset({0, 1}):
        raise ValueError("The churned column must contain only 0 and 1.")

    base_churn_rate = subscriber_features["churned"].mean()

    def queue_metrics(queue):
        distinct_ids = queue["subscriber_id"].drop_duplicates()

        queue_subscribers = subscriber_features[
            subscriber_features["subscriber_id"].isin(distinct_ids)
        ]

        return (
            len(queue_subscribers),
            queue_subscribers["churned"].mean()
        )

    urgency_count, urgency_churn_rate = queue_metrics(urgency_queue)

    risk_count, risk_churn_rate = queue_metrics(risk_queue)

    # 12. Count Low-risk tickets in the urgency-only queue.
    urgency_low_count = int(
        (urgency_queue["risk_band"] == "Low").sum()
    )

    # 13. Calculate lift.
    risk_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate > 0
        else 0
    )

    evaluation = {
        "base_churn_rate": round(float(base_churn_rate), 4),
        "urgency_only_distinct_subscribers": int(urgency_count),
        "urgency_only_churn_rate": round(float(urgency_churn_rate), 4),
        "risk_aware_distinct_subscribers": int(risk_count),
        "risk_aware_churn_rate": round(float(risk_churn_rate), 4),
        "risk_aware_lift": round(float(risk_lift), 2),
        "urgency_only_low_band_tickets": urgency_low_count
    }

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(evaluation, f, indent=4)

    # 14. Display results.
    print("\nPriority queue created successfully!")
    print("\nRisk-aware priority queue:")
    print(priority_output.to_string(index=False))

    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))

    print("\nCreated files:")
    print(OUTPUTS / "priority_queue.csv")
    print(OUTPUTS / "queue_evaluation.json")


if __name__ == "__main__":
    main()
