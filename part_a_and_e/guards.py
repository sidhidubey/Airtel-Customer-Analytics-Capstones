
import csv
import re
from pathlib import Path
from collections import deque

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def guard(text):
    """Check customer text and return the first matching decision."""

    if not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    lowered = text.lower()

    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    if any(phrase in lowered for phrase in blocked_phrases):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Keep calls in the half-open interval (t - 60, t].
        while self.calls and self.calls[0] <= timestamp - self.window_seconds:
            self.calls.popleft()

        if len(self.calls) < self.max_calls:
            self.calls.append(timestamp)
            return True

        return False


def run_guard_tests():
    input_file = DATA / "guard_tests.csv"
    output_file = OUTPUTS / "guard_results.csv"

    results = []

    with open(input_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            actual = guard(row["text"])
            expected = row["expected"]

            results.append({
                "test_id": row["test_id"],
                "expected": expected,
                "got": actual,
                "pass": actual == expected
            })

    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_id", "expected", "got", "pass"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("Guard tests completed.")
    print("Passed:", sum(row["pass"] for row in results), "/", len(results))
    print("Created:", output_file)


def run_rate_limit_tests():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    output_file = OUTPUTS / "rate_limit_results.csv"

    results = []

    for index, timestamp in enumerate(timestamps):
        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp)
        })

    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "timestamp", "allowed"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("Rate limiter tests completed.")
    print("Created:", output_file)


def main():
    OUTPUTS.mkdir(exist_ok=True)

    run_guard_tests()
    run_rate_limit_tests()


if __name__ == "__main__":
    main()
