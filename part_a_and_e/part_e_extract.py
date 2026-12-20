
import csv
import json
from pathlib import Path

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
TICKETS_FILE = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError:
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                "the response was not a valid JSON object."
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation"
            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "total_prompt_chars": total_prompt_chars,
            "result": result
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "total_prompt_chars": total_prompt_chars,
        "result": None
    }


def main():
    with open(TICKETS_FILE, "r", encoding="utf-8") as file:
        tickets = list(csv.DictReader(file))

    tickets.sort(key=lambda row: row["ticket_id"])
    sample = tickets[:300]

    if len(sample) != 300:
        raise ValueError("Expected at least 300 clean tickets.")

    original_chars = 0
    cleaned_chars = 0
    cleaned_texts = []

    for ticket in sample:
        original = ticket["text"]
        cleaned = clean_for_prompt(original)

        original_chars += len(original)
        cleaned_chars += len(cleaned)
        cleaned_texts.append(cleaned)

    tradeoff_rows = []
    results_by_attempt = {}

    for max_attempts in (1, 2, 3):
        results = [
            extract(ticket["ticket_id"], cleaned_texts[i], max_attempts)
            for i, ticket in enumerate(sample)
        ]

        accepted = sum(r["status"] == "accepted" for r in results)
        rejected = len(results) - accepted
        total_calls = sum(r["attempts"] for r in results)
        prompt_chars = sum(r["total_prompt_chars"] for r in results)

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": f"{total_calls / 300:.4f}",
            "prompt_chars": prompt_chars
        })

        results_by_attempt[max_attempts] = results

    with open(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "max_attempts", "accepted", "rejected",
                "mean_attempts", "prompt_chars"
            ]
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    final_results = results_by_attempt[2]

    with open(
        OUTPUT_DIR / "extraction_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        fields = [
            "ticket_id", "status", "attempts",
            "failure_reason", "issue_type", "urgency"
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in final_results:
            writer.writerow({
                key: result[key] for key in fields
            })

    cleaning = {
        "chars_before": original_chars,
        "chars_after": cleaned_chars,
        "reduction_pct": round(
            (original_chars - cleaned_chars) / original_chars * 100,
            2
        )
    }

    with open(
        OUTPUT_DIR / "prompt_cleaning.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(cleaning, file, indent=4)

    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    accepted_results = [
        r for r in final_results if r["status"] == "accepted"
    ]

    agreements = 0

    for ticket, result in zip(sample, final_results):
        if result["status"] != "accepted":
            continue

        category = ticket["category"].lower()
        expected = category_map.get(category, "other")

        if result["issue_type"] == expected:
            agreements += 1

    quality = {
        "accepted": len(accepted_results),
        "issue_type_agreement": round(
            agreements / len(accepted_results), 4
        ) if accepted_results else 0
    }

    with open(
        OUTPUT_DIR / "extraction_quality.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(quality, file, indent=4)

    print("Part E1 extraction completed.")
    print("Trade-off:", tradeoff_rows)
    print("Cleaning:", cleaning)
    print("Quality:", quality)


if __name__ == "__main__":
    main()
