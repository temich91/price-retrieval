"""Exact Stepik metric for price-retrieval predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def score_predictions(
    gold_rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, str],
    *,
    verticals: Sequence[str] = VERTICALS,
) -> dict[str, Any]:
    """Score ``chat_id -> prediction`` using exact text matches.

    The returned ``per_vertical`` entries include P (predicted prices), T
    (gold prices), C (exact matches), F1, and FP/FN/mismatch error counts.
    Predictions and targets are compared byte-for-byte as Python strings;
    no whitespace or Unicode normalization is applied.
    """
    names = tuple(verticals)
    counts: dict[str, dict[str, int]] = {
        name: {key: 0 for key in ("P", "T", "C", "FP", "FN", "mismatch")}
        for name in names
    }
    seen: set[str] = set()

    for row in gold_rows:
        chat_id = str(row["chat_id"])
        if chat_id in seen:
            raise ValueError(f"Duplicate chat_id in gold rows: {chat_id}")
        seen.add(chat_id)
        vertical = str(row["vertical"])
        if vertical not in counts:
            raise ValueError(f"Unknown vertical for chat_id {chat_id}: {vertical}")
        if chat_id not in predictions:
            raise ValueError(f"Missing prediction for chat_id {chat_id}")

        target = str(row["target"])
        pred = predictions[chat_id]
        if not isinstance(pred, str) or not pred:
            raise ValueError(f"Prediction for chat_id {chat_id} must be a non-empty string")
        c = counts[vertical]
        has_target, has_pred = target != NONE, pred != NONE
        c["T"] += int(has_target)
        c["P"] += int(has_pred)
        if has_target and has_pred:
            if target == pred:
                c["C"] += 1
            else:
                c["mismatch"] += 1
        elif has_pred:
            c["FP"] += 1
        elif has_target:
            c["FN"] += 1

    extra = set(predictions) - seen
    if extra:
        raise ValueError(f"Predictions contain unknown chat_id values: {sorted(extra)[:5]}")

    per_vertical: dict[str, dict[str, int | float]] = {}
    for name in names:
        c = counts[name]
        denom = c["P"] + c["T"]
        per_vertical[name] = {**c, "f1": (2 * c["C"] / denom if denom else 0.0)}
    macro_f1 = sum(float(per_vertical[name]["f1"]) for name in names) / len(names)
    return {"macro_f1": macro_f1, "per_vertical": per_vertical}


def score_rows(
    gold_rows: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
    *,
    prediction_column: str = "target_price",
    verticals: Sequence[str] = VERTICALS,
) -> dict[str, Any]:
    """Convenience wrapper for rows containing ``chat_id`` and predictions."""
    predictions: dict[str, str] = {}
    for row in prediction_rows:
        chat_id = str(row["chat_id"])
        if chat_id in predictions:
            raise ValueError(f"Duplicate prediction chat_id: {chat_id}")
        predictions[chat_id] = row[prediction_column]
    return score_predictions(gold_rows, predictions, verticals=verticals)
