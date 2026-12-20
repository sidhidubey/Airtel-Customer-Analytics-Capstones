
import json


CONTRACT = {
    "reasoning": {
        "type": "string"
    },
    "customer_name": {
        "type": "string_or_null"
    },
    "product": {
        "type": "string_or_null"
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": "number_or_null"
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "Write only valid JSON following this contract.\n"
        + contract_text
        + "\n"
    )

    if feedback:
        prompt += feedback + "\n"

    prompt += "MESSAGE: " + clean_for_prompt(text)

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"{key}: missing")
            continue

        value = result[key]
        value_type = rule["type"]

        if value_type == "string":
            valid = isinstance(value, str)

        elif value_type == "string_or_null":
            valid = value is None or isinstance(value, str)

        elif value_type == "boolean":
            valid = isinstance(value, bool)

        elif value_type == "number_or_null":
            valid = (
                value is None
                or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
            )

        else:
            valid = False

        if not valid:
            problems.append(f"{key}: wrong type")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key}: invalid value")

    return problems
