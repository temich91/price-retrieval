"""Create and validate Stepik ``answer.csv`` files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

HEADER = ["chat_id", "target_price"]
NONE = "NONE"


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _buyer_text(payload: str) -> str:
    messages = json.loads(payload)
    return "\n".join(str(message.get("text", "")) for message in messages if message.get("side") is False)


def validate_answer(
    answer_csv: str | Path,
    test_csv: str | Path,
    *,
    check_buyer_substring: bool = False,
) -> dict[str, int]:
    """Check schema, IDs, non-empty predictions, and optionally buyer text spans."""
    answer_path = Path(answer_csv)
    test_rows = _read_csv(test_csv)
    expected: dict[str, dict[str, str]] = {}
    for row in test_rows:
        chat_id = row["chat_id"]
        if chat_id in expected:
            raise ValueError(f"Duplicate chat_id in test data: {chat_id}")
        expected[chat_id] = row

    with answer_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise ValueError(f"Expected CSV header {','.join(HEADER)}; got {reader.fieldnames}")
        rows = list(reader)

    actual: dict[str, str] = {}
    for line_no, row in enumerate(rows, start=2):
        chat_id, value = row.get("chat_id"), row.get("target_price")
        if chat_id is None or chat_id == "":
            raise ValueError(f"Empty chat_id at CSV line {line_no}")
        if chat_id in actual:
            raise ValueError(f"Duplicate chat_id in answer.csv: {chat_id}")
        if value is None or value == "":
            raise ValueError(f"Empty target_price at CSV line {line_no}")
        if chat_id not in expected:
            raise ValueError(f"Unexpected chat_id in answer.csv: {chat_id}")
        if check_buyer_substring and value != NONE and value not in _buyer_text(expected[chat_id]["payload"]):
            raise ValueError(f"Prediction is not a buyer-message substring for chat_id {chat_id}")
        actual[chat_id] = value

    missing = set(expected) - set(actual)
    if missing:
        raise ValueError(f"answer.csv is missing {len(missing)} test chat_id values; e.g. {sorted(missing)[:5]}")
    return {"rows": len(actual), "prices": sum(value != NONE for value in actual.values()), "none": sum(value == NONE for value in actual.values())}


def write_answer(
    test_csv: str | Path,
    predictions: Mapping[str, str] | Sequence[Mapping[str, Any]],
    output_csv: str | Path = "answer.csv",
    *,
    check_buyer_substring: bool = False,
) -> dict[str, int]:
    """Write one prediction per test ID in UTF-8 CSV and validate the result."""
    test_rows = _read_csv(test_csv)
    expected_ids = [row["chat_id"] for row in test_rows]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("test.csv contains duplicate chat_id values")
    if isinstance(predictions, Mapping):
        prediction_map = dict(predictions)
    else:
        prediction_map = {}
        for row in predictions:
            chat_id = str(row["chat_id"])
            if chat_id in prediction_map:
                raise ValueError(f"Duplicate prediction chat_id: {chat_id}")
            prediction_map[chat_id] = row["target_price"]
    missing, extra = set(expected_ids) - set(prediction_map), set(prediction_map) - set(expected_ids)
    if missing or extra:
        raise ValueError(f"Prediction IDs do not match test.csv (missing={len(missing)}, extra={len(extra)})")
    for chat_id, value in prediction_map.items():
        if not isinstance(value, str) or value == "":
            raise ValueError(f"Prediction for chat_id {chat_id} must be a non-empty string")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows((chat_id, prediction_map[chat_id]) for chat_id in expected_ids)
    return validate_answer(output_path, test_csv, check_buyer_substring=check_buyer_substring)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Stepik answer.csv")
    parser.add_argument("answer_csv", nargs="?", default="answer.csv")
    parser.add_argument("--test-csv", default="data/test.csv")
    parser.add_argument("--check-buyer-substring", action="store_true")
    args = parser.parse_args()
    stats = validate_answer(args.answer_csv, args.test_csv, check_buyer_substring=args.check_buyer_substring)
    print(f"Valid: {stats['rows']} rows, {stats['prices']} prices, {stats['none']} NONE")


if __name__ == "__main__":
    main()
