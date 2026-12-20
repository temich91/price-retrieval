"""TF-IDF + logistic-regression candidate ranker and validation runner."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.candidates import Candidate, candidates_from_payload, evaluate_candidate_recall
from src.metrics import NONE, score_predictions
from src.submit import write_answer


def _numeric_value(text: str) -> float:
    """Approximate numeric magnitude for ranking features, not output text."""
    value = text.casefold().replace("’", "").replace("'", "")
    grouped = re.search(r"\d{1,4}(?:[ \u00a0\u202f.,:’']+\s*\d{3})+(?!\d)", value)
    decimal = re.search(r"\d+(?:[.,]\d+)?", value)
    if not grouped and not decimal:
        word_values = {
            "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "одну": 1,
            "две": 2, "два": 2, "три": 3, "четыре": 4, "пять": 5,
            "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
            "десять": 10, "сотку": 100, "сотка": 100, "полтинник": 50,
            "косарь": 1000,
        }
        return float(word_values.get(value.strip(" .,!?:;"), 0))

    if grouped:
        token = grouped.group()
        number = float(re.sub(r"[\s\u00a0\u202f.,:’']", "", token))
    else:
        token = decimal.group()
        number = float(token.replace(",", "."))
    if re.search(r"(?:млн|миллион|мильон|милион|лям|лимон|м\.л|\bл\b)", value):
        number *= 1_000_000
    elif re.search(r"(?:тыс|тыщ|тысяч|тыр|(?<=\d)т\b|(?<=\d)к\b|(?<=\d)м\b)", value):
        number *= 1_000
    return number


def _features_for_dialogue(row: Any) -> list[dict[str, Any]]:
    messages = json.loads(str(row.payload))
    candidates = candidates_from_payload(str(row.payload))
    buyer_indexes = [i for i, message in enumerate(messages) if message.get("side") is False]
    buyer_position = {message_index: rank for rank, message_index in enumerate(buyer_indexes)}
    parsed = []
    values = [_numeric_value(candidate.text) for candidate in candidates]
    max_value = max(values, default=0.0)
    sorted_values = sorted(set(values))

    for candidate, numeric_value in zip(candidates, values):
        message = messages[candidate.message_index]
        message_text = str(message["text"])
        source_text = candidate.source_text or message_text[candidate.start:candidate.end]
        left = message_text[max(0, candidate.start - 100):candidate.start]
        right = message_text[candidate.end:candidate.end + 100]
        previous_seller = ""
        for prior in reversed(messages[:candidate.message_index]):
            if prior.get("side") is True:
                previous_seller = str(prior.get("text", ""))
                break
        rank = sorted_values.index(numeric_value) if numeric_value in sorted_values else 0
        denominator = max(len(buyer_indexes) - 1, 1)
        buyer_rank = buyer_position.get(candidate.message_index, 0)
        text = (
            f"vertical {row.vertical} kind {candidate.kind} output {candidate.text} "
            f"source {source_text} left {left} candidate {source_text} right {right} "
            f"previous_seller {previous_seller[-240:]}"
        )
        structured = {
            "vertical": str(row.vertical),
            "candidate_kind": candidate.kind,
            "log_value": math.log1p(max(numeric_value, 0.0)),
            "value_rank": rank / max(len(sorted_values) - 1, 1),
            "is_largest_value": float(numeric_value == max_value),
            "candidate_position": candidate.start / max(len(message_text), 1),
            "buyer_turn_position": buyer_rank / denominator,
            "is_last_buyer_turn": float(buyer_rank == len(buyer_indexes) - 1),
            "message_index_fraction": candidate.message_index / max(len(messages) - 1, 1),
            "buyer_message_count": len(buyer_indexes),
            "message_length": len(message_text),
            "candidate_length": len(candidate.text),
            "has_digit": float(bool(re.search(r"\d", candidate.text))),
            "has_currency": float(bool(re.search(r"₽|руб|р\.?|доллар|евро|\$|€", candidate.text, re.I))),
            "source_equals_output": float(source_text == candidate.text),
        }
        parsed.append({"text": text, "features": structured, "candidate": candidate})
    return parsed


def _prepare(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], np.ndarray]:
    examples = []
    labels = []
    for row in frame.itertuples(index=False):
        target = str(getattr(row, "target", NONE))
        for item in _features_for_dialogue(row):
            examples.append({
                **item,
                "chat_id": str(row.chat_id),
                "vertical": str(row.vertical),
                "target": target,
            })
            labels.append(int(item["candidate"].text == target))
    return examples, np.asarray(labels, dtype=np.int8)


def _matrix(examples: list[dict[str, Any]], text_vectorizer: Any, dict_vectorizer: Any, *, fit: bool):
    texts = [example["text"] for example in examples]
    dictionaries = [example["features"] for example in examples]
    if fit:
        text_matrix = text_vectorizer.fit_transform(texts)
        dict_matrix = dict_vectorizer.fit_transform(dictionaries)
    else:
        text_matrix = text_vectorizer.transform(texts)
        dict_matrix = dict_vectorizer.transform(dictionaries)
    return hstack((text_matrix, dict_matrix), format="csr")


def _best_candidate_rows(examples: list[dict[str, Any]], probabilities: np.ndarray) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for example, probability in zip(examples, probabilities):
        chat_id = example["chat_id"]
        candidate = example["candidate"]
        item = {
            "chat_id": chat_id,
            "vertical": example["vertical"],
            "target": example["target"],
            "candidate": candidate.text,
            "probability": float(probability),
            "candidate_value": _numeric_value(candidate.text),
        }
        previous = best.get(chat_id)
        if previous is None or (item["probability"], item["candidate_value"]) > (
            previous["probability"], previous["candidate_value"]
        ):
            best[chat_id] = item
    return list(best.values())


def _best_threshold(rows: list[dict[str, Any]]) -> tuple[float, float]:
    if not rows:
        return 1.0, 0.0
    target_positive = sum(row["target"] != NONE for row in rows)
    if target_positive == 0:
        return 1.0, 0.0
    probabilities = sorted({row["probability"] for row in rows})
    # Include a threshold above all scores to allow the all-NONE prediction.
    thresholds = probabilities + [1.000001]
    best_f1, best_threshold = -1.0, 1.000001
    for threshold in thresholds:
        selected = [
            row for row in rows
            if row["candidate"] != NONE and row["probability"] >= threshold
        ]
        predicted_positive = len(selected)
        exact = sum(row["candidate"] == row["target"] for row in selected)
        denom = predicted_positive + target_positive
        f1 = 2 * exact / denom if denom else 0.0
        if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
            best_f1, best_threshold = f1, threshold
    return best_threshold, best_f1


def run_baseline(
    train_csv: str | Path = "data/train.csv",
    val_csv: str | Path = "data/val.csv",
    output_dir: str | Path = "artifacts/baseline",
) -> dict[str, Any]:
    """Fit a candidate classifier, calibrate vertical thresholds, and save outputs."""
    train_full = pd.read_csv(train_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)

    conflict_ids = (
        train_full.groupby("chat_id")["target"].nunique().loc[lambda series: series > 1].index
    )
    conflicting_rows = int(train_full["chat_id"].isin(conflict_ids).sum())
    train = train_full.loc[~train_full["chat_id"].isin(conflict_ids)].copy()
    train = train.drop_duplicates("chat_id", keep="first")

    train_examples, y_train = _prepare(train)
    val_examples, _ = _prepare(val)
    if not train_examples:
        raise ValueError("No candidate training rows were generated")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Candidate labels contain only one class")

    text_vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=100_000, sublinear_tf=True)),
    ])
    dict_vectorizer = DictVectorizer(sparse=True)
    x_train = _matrix(train_examples, text_vectorizer, dict_vectorizer, fit=True)
    x_val = _matrix(val_examples, text_vectorizer, dict_vectorizer, fit=False)

    classifier = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=250,
        solver="liblinear",
        random_state=42,
    )
    classifier.fit(x_train, y_train)
    val_probabilities = classifier.predict_proba(x_val)[:, 1]
    best_candidate_rows = _best_candidate_rows(val_examples, val_probabilities)
    best_by_id = {row["chat_id"]: row for row in best_candidate_rows}
    best_rows = [
        {
            "chat_id": str(row.chat_id),
            "vertical": str(row.vertical),
            "target": str(row.target),
            "candidate": best_by_id.get(str(row.chat_id), {}).get("candidate", NONE),
            "probability": best_by_id.get(str(row.chat_id), {}).get("probability", 0.0),
        }
        for row in val.itertuples(index=False)
    ]

    thresholds: dict[str, float] = {}
    threshold_f1: dict[str, float] = {}
    for vertical in sorted(val["vertical"].unique()):
        threshold, f1 = _best_threshold([row for row in best_rows if row["vertical"] == vertical])
        thresholds[vertical] = threshold
        threshold_f1[vertical] = f1

    predictions: dict[str, str] = {}
    prediction_rows = []
    for row in val.itertuples(index=False):
        best = best_by_id.get(str(row.chat_id))
        predicted = (
            best["candidate"]
            if best is not None and best["probability"] >= thresholds[str(row.vertical)]
            else NONE
        )
        predictions[str(row.chat_id)] = predicted
        prediction_rows.append({
            "chat_id": str(row.chat_id),
            "vertical": str(row.vertical),
            "target": str(row.target),
            "target_price": predicted,
            "best_candidate": best["candidate"] if best else NONE,
            "best_probability": best["probability"] if best else 0.0,
        })

    metric = score_predictions(val.to_dict(orient="records"), predictions)
    train_recall = evaluate_candidate_recall(train_full.to_dict(orient="records"))
    val_recall = evaluate_candidate_recall(val.to_dict(orient="records"))
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(output_path / "val_predictions.csv", index=False, encoding="utf-8")
    joblib.dump({
        "text_vectorizer": text_vectorizer,
        "dict_vectorizer": dict_vectorizer,
        "classifier": classifier,
        "thresholds": thresholds,
    }, output_path / "model.joblib", compress=3)

    report = {
        "train_dialogues_after_dedup": len(train),
        "excluded_conflicting_rows": conflicting_rows,
        "train_candidate_rows": len(train_examples),
        "train_positive_candidate_rows": int(y_train.sum()),
        "val_candidate_rows": len(val_examples),
        "thresholds": thresholds,
        "threshold_f1_by_vertical": threshold_f1,
        "val_macro_f1": metric["macro_f1"],
        "val_per_vertical": metric["per_vertical"],
        "train_candidate_recall": train_recall["recall"],
        "val_candidate_recall": val_recall["recall"],
        "mean_candidates_train": train_recall["mean_candidates_per_dialogue"],
        "mean_candidates_val": val_recall["mean_candidates_per_dialogue"],
    }
    (output_path / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def predict_test(
    model_path: str | Path = "artifacts/baseline/model.joblib",
    test_csv: str | Path = "data/test.csv",
    answer_csv: str | Path = "answer.csv",
    details_csv: str | Path = "artifacts/baseline/test_predictions.csv",
) -> dict[str, Any]:
    """Predict test rows with the fitted baseline and write a validated answer."""
    test = pd.read_csv(test_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    model = joblib.load(model_path)
    examples, _ = _prepare(test)
    probabilities = (
        model["classifier"].predict_proba(
            _matrix(examples, model["text_vectorizer"], model["dict_vectorizer"], fit=False)
        )[:, 1]
        if examples
        else np.asarray([], dtype=float)
    )
    best_rows = _best_candidate_rows(examples, probabilities)
    best_by_id = {row["chat_id"]: row for row in best_rows}
    predictions: dict[str, str] = {}
    detail_rows = []
    for row in test.itertuples(index=False):
        chat_id, vertical = str(row.chat_id), str(row.vertical)
        best = best_by_id.get(chat_id)
        threshold = float(model["thresholds"].get(vertical, 1.000001))
        predicted = (
            best["candidate"]
            if best is not None and best["probability"] >= threshold
            else NONE
        )
        predictions[chat_id] = predicted
        detail_rows.append({
            "chat_id": chat_id,
            "vertical": vertical,
            "target_price": predicted,
            "best_candidate": best["candidate"] if best else NONE,
            "best_probability": best["probability"] if best else 0.0,
            "threshold": threshold,
        })

    validation = write_answer(test_csv, predictions, answer_csv)
    details_path = Path(details_csv)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(detail_rows).to_csv(details_path, index=False, encoding="utf-8")
    detail_frame = pd.DataFrame(detail_rows).assign(is_price=lambda frame: frame["target_price"].ne(NONE))
    vertical_summary = detail_frame.groupby("vertical").agg(
        rows=("chat_id", "size"), prices=("is_price", "sum")
    )
    validation["by_vertical"] = vertical_summary.to_dict(orient="index")
    validation["answer_csv"] = str(answer_csv)
    validation["details_csv"] = str(details_csv)
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate the candidate baseline")
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--val", default="data/val.csv")
    parser.add_argument("--output-dir", default="artifacts/baseline")
    parser.add_argument("--predict-test", action="store_true", help="Use the saved model to create answer.csv")
    parser.add_argument("--model", default="artifacts/baseline/model.joblib")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--answer", default="answer.csv")
    parser.add_argument("--details", default="artifacts/baseline/test_predictions.csv")
    args = parser.parse_args()
    if args.predict_test:
        report = predict_test(args.model, args.test, args.answer, args.details)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    report = run_baseline(args.train, args.val, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
