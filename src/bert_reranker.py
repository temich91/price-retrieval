"""Fine-tune a RuBERT cross-encoder to rerank extracted price candidates."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import _best_candidate_rows, _best_threshold, _numeric_value
from src.candidates import candidates_from_payload, evaluate_candidate_recall
from src.metrics import NONE, score_predictions
from src.submit import write_answer

MODEL_NAME = "DeepPavlov/rubert-base-cased"
MARKERS = ["<CAND>", "</CAND>"]


def build_pairs(frame: pd.DataFrame, *, max_neighbors: int = 2) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Build candidate/dialogue text pairs and exact-text labels."""
    pairs: list[dict[str, Any]] = []
    labels: list[int] = []
    for row in frame.itertuples(index=False):
        messages = json.loads(str(row.payload))
        target = str(getattr(row, "target", NONE))
        candidates = candidates_from_payload(str(row.payload))
        for candidate in candidates:
            message = messages[candidate.message_index]
            source = candidate.source_text or str(message["text"])[candidate.start:candidate.end]
            text = str(message["text"])
            marked_current = f"{text[:candidate.start]} <CAND> {source} </CAND> {text[candidate.end:]}"

            neighbor_indexes = [
                index for index in range(
                    max(0, candidate.message_index - max_neighbors),
                    min(len(messages), candidate.message_index + max_neighbors + 1),
                )
                if index != candidate.message_index
            ]
            neighbor_indexes.sort(key=lambda index: (abs(index - candidate.message_index), index > candidate.message_index))
            context_parts = [f"CURRENT BUYER MESSAGE: {marked_current}"]
            for index in neighbor_indexes:
                neighbor = messages[index]
                role = "BUYER" if neighbor.get("side") is False else "SELLER"
                relation = "PREVIOUS" if index < candidate.message_index else "FOLLOWING"
                context_parts.append(f"{relation} {role}: {neighbor.get('text', '')}")
            pairs.append({
                "chat_id": str(row.chat_id),
                "vertical": str(row.vertical),
                "target": target,
                "candidate": candidate,
                "text_a": f"Vertical: {row.vertical}. Candidate output: {candidate.text}. Candidate source: {source}.",
                "text_b": "\n".join(context_parts),
            })
            labels.append(int(candidate.text == target))
    return pairs, np.asarray(labels, dtype=np.int64)


def _tokenize_pairs(tokenizer: Any, pairs: list[dict[str, Any]], max_length: int) -> dict[str, list[list[int]]]:
    return tokenizer(
        [pair["text_a"] for pair in pairs],
        [pair["text_b"] for pair in pairs],
        truncation="only_second",
        max_length=max_length,
        padding=False,
    )


class _CandidateDataset:
    def __init__(self, encoded: dict[str, list[list[int]]], labels: np.ndarray):
        self.encoded = encoded
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: values[index] for key, values in self.encoded.items()}
        item["labels"] = int(self.labels[index])
        return item


def _probabilities(
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    labels: np.ndarray,
    *,
    max_length: int,
    batch_size: int,
    device: Any,
) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    if not pairs:
        return np.asarray([], dtype=float)
    encoded = _tokenize_pairs(tokenizer, pairs, max_length)
    dataset = _CandidateDataset(encoded, labels)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels", None)
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            outputs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return np.asarray(outputs, dtype=float)


def _candidate_probs_df(
    pairs: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build a DataFrame with per-candidate probabilities and coordinates."""
    rows = []
    for pair, prob in zip(pairs, probabilities):
        cand = pair["candidate"]
        item: dict[str, Any] = {
            "chat_id": pair["chat_id"],
            "vertical": pair["vertical"],
        }
        if include_target:
            item["target"] = pair["target"]
        item.update({
            "candidate": cand.text,
            "message_index": cand.message_index,
            "start": cand.start,
            "end": cand.end,
            "kind": cand.kind,
            "numeric_value": _numeric_value(cand.text),
            "probability": float(prob),
        })
        rows.append(item)
    return pd.DataFrame(rows)


def _select_max_price_rows(
    pairs: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    select_margin: float = 0.0,
) -> list[dict[str, Any]]:
    """For each chat_id, pick the highest-value candidate within `select_margin` of max probability."""
    by_id: dict[str, list[dict[str, Any]]] = {}
    for pair, probability in zip(pairs, probabilities):
        chat_id = pair["chat_id"]
        cand = pair["candidate"]
        by_id.setdefault(chat_id, []).append({
            "chat_id": chat_id,
            "vertical": pair["vertical"],
            "target": pair["target"],
            "candidate": cand.text,
            "probability": float(probability),
            "candidate_value": _numeric_value(cand.text),
        })
    selected = []
    for chat_id, items in by_id.items():
        max_prob = max(item["probability"] for item in items)
        cutoff = max_prob - select_margin
        pool = [item for item in items if item["probability"] >= cutoff]
        best = max(pool, key=lambda item: (item["candidate_value"], item["probability"]))
        # Keep max_prob as the gating score for NONE thresholding.
        selected.append({
            **best,
            "gate_probability": max_prob,
        })
    return selected


def _select_thresholds(
    val: pd.DataFrame,
    pairs: list[dict[str, Any]],
    probabilities: np.ndarray,
    *,
    select_margin: float = 0.0,
) -> tuple[dict[str, float], dict[str, float], dict[str, str], list[dict[str, Any]]]:
    best_candidate_rows = (
        _select_max_price_rows(pairs, probabilities, select_margin=select_margin)
        if select_margin > 0.0
        else _best_candidate_rows(pairs, probabilities)
    )
    best_by_id = {row["chat_id"]: row for row in best_candidate_rows}
    calibration_rows = [
        {
            "chat_id": str(row.chat_id),
            "vertical": str(row.vertical),
            "target": str(row.target),
            "candidate": best_by_id.get(str(row.chat_id), {}).get("candidate", NONE),
            "probability": best_by_id.get(str(row.chat_id), {}).get(
                "gate_probability", best_by_id.get(str(row.chat_id), {}).get("probability", 0.0)
            ),
        }
        for row in val.itertuples(index=False)
    ]
    thresholds, vertical_f1 = {}, {}
    for vertical in sorted(val["vertical"].unique()):
        threshold, f1 = _best_threshold([row for row in calibration_rows if row["vertical"] == vertical])
        thresholds[vertical] = threshold
        vertical_f1[vertical] = f1
    predictions = {}
    for row in val.itertuples(index=False):
        best = best_by_id.get(str(row.chat_id))
        gate_prob = best.get("gate_probability", best["probability"]) if best is not None else 0.0
        predictions[str(row.chat_id)] = (
            best["candidate"]
            if best is not None and gate_prob >= thresholds[str(row.vertical)]
            else NONE
        )
    return thresholds, vertical_f1, predictions, best_candidate_rows


def train_reranker(
    train_csv: str | Path = "data/train.csv",
    val_csv: str | Path = "data/val.csv",
    *,
    model_name: str = MODEL_NAME,
    output_dir: str | Path = "artifacts/bert_reranker",
    epochs: int = 2,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    max_length: int = 384,
    learning_rate: float = 2e-5,
    max_neighbors: int = 2,
    use_class_weights: bool = True,
    select_margin: float = 0.0,
) -> dict[str, Any]:
    """Fine-tune a binary cross-encoder and save calibrated val artifacts."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_full = pd.read_csv(train_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    conflict_ids = train_full.groupby("chat_id")["target"].nunique().loc[lambda series: series > 1].index
    conflicting_rows = int(train_full["chat_id"].isin(conflict_ids).sum())
    train = train_full.loc[~train_full["chat_id"].isin(conflict_ids)].drop_duplicates("chat_id", keep="first")

    train_pairs, train_labels = build_pairs(train, max_neighbors=max_neighbors)
    val_pairs, val_labels = build_pairs(val, max_neighbors=max_neighbors)
    if len(np.unique(train_labels)) < 2:
        raise ValueError("Training candidate labels contain only one class")
    class_weights = (
        torch.tensor(
            [len(train_labels) / (2 * max(int((train_labels == label).sum()), 1)) for label in (0, 1)],
            dtype=torch.float32,
            device=device,
        )
        if use_class_weights
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    added_tokens = tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if added_tokens:
        model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    train_encoded = _tokenize_pairs(tokenizer, train_pairs, max_length)
    dataset = _CandidateDataset(train_encoded, train_labels)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    updates_per_epoch = math.ceil(len(loader) / gradient_accumulation_steps)
    total_updates = updates_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(int(total_updates * 0.06), 1), num_training_steps=total_updates
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weights)
                loss = loss / gradient_accumulation_steps
            scaler.scale(loss).backward()
            running_loss += float(loss.detach())
            if (step + 1) % gradient_accumulation_steps == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"epoch {epoch + 1}/{epochs}: mean_loss={running_loss / max(len(loader), 1):.4f}")

    val_probabilities = _probabilities(
        model, tokenizer, val_pairs, val_labels, max_length=max_length, batch_size=batch_size, device=device
    )
    thresholds, vertical_f1, predictions, best_rows = _select_thresholds(
        val, val_pairs, val_probabilities, select_margin=select_margin
    )
    metrics = score_predictions(val.to_dict(orient="records"), predictions)
    train_recall = evaluate_candidate_recall(train_full.to_dict(orient="records"))
    val_recall = evaluate_candidate_recall(val.to_dict(orient="records"))

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path / "model")
    tokenizer.save_pretrained(output_path / "model")
    _candidate_probs_df(val_pairs, val_probabilities, include_target=True).to_csv(
        output_path / "val_candidate_probs.csv", index=False, encoding="utf-8"
    )
    best_by_id = {row["chat_id"]: row for row in best_rows}
    prediction_rows = []
    for row in val.itertuples(index=False):
        best = best_by_id.get(str(row.chat_id))
        prediction_rows.append({
            "chat_id": str(row.chat_id),
            "vertical": str(row.vertical),
            "target": str(row.target),
            "target_price": predictions[str(row.chat_id)],
            "best_candidate": best["candidate"] if best else NONE,
            "best_probability": best["probability"] if best else 0.0,
        })
    pd.DataFrame(prediction_rows).to_csv(output_path / "val_predictions.csv", index=False, encoding="utf-8")
    report = {
        "model_name": model_name,
        "device": str(device),
        "epochs": epochs,
        "max_length": max_length,
        "batch_size": batch_size,
        "train_dialogues_after_dedup": len(train),
        "excluded_conflicting_rows": conflicting_rows,
        "train_candidate_rows": len(train_pairs),
        "val_candidate_rows": len(val_pairs),
        "thresholds": thresholds,
        "threshold_f1_by_vertical": vertical_f1,
        "val_macro_f1": metrics["macro_f1"],
        "val_per_vertical": metrics["per_vertical"],
        "train_candidate_recall": train_recall["recall"],
        "val_candidate_recall": val_recall["recall"],
    }
    (output_path / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_path / "thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def score_saved_val(
    model_dir: str | Path = "artifacts/bert_reranker/model",
    val_csv: str | Path = "data/val.csv",
    output_dir: str | Path = "artifacts/bert_reranker",
    *,
    batch_size: int = 32,
    max_length: int = 384,
    max_neighbors: int = 2,
    select_margin: float = 0.0,
) -> dict[str, Any]:
    """Score val.csv with an already saved reranker and export per-candidate probabilities."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    val = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val_pairs, val_labels = build_pairs(val, max_neighbors=max_neighbors)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    val_probabilities = _probabilities(
        model, tokenizer, val_pairs, val_labels, max_length=max_length, batch_size=batch_size, device=device
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    probs_path = output_path / "val_candidate_probs.csv"
    _candidate_probs_df(val_pairs, val_probabilities, include_target=True).to_csv(
        probs_path, index=False, encoding="utf-8"
    )
    thresholds, vertical_f1, predictions, _ = _select_thresholds(
        val, val_pairs, val_probabilities, select_margin=select_margin
    )
    metrics = score_predictions(val.to_dict(orient="records"), predictions)
    return {
        "val_candidate_probs_csv": str(probs_path),
        "val_candidate_rows": len(val_pairs),
        "select_margin": select_margin,
        "thresholds": thresholds,
        "threshold_f1_by_vertical": vertical_f1,
        "val_macro_f1": metrics["macro_f1"],
        "val_per_vertical": metrics["per_vertical"],
    }


def predict_test(
    model_dir: str | Path = "artifacts/bert_reranker/model",
    thresholds_path: str | Path = "artifacts/bert_reranker/thresholds.json",
    test_csv: str | Path = "data/test.csv",
    answer_csv: str | Path = "artifacts/bert_reranker/answer.csv",
    details_csv: str | Path = "artifacts/bert_reranker/test_predictions.csv",
    *,
    batch_size: int = 8,
    max_length: int = 384,
    max_neighbors: int = 2,
    select_margin: float = 0.0,
) -> dict[str, Any]:
    """Apply a saved reranker and write a validated test answer file."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    test = pd.read_csv(test_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    pairs, labels = build_pairs(test, max_neighbors=max_neighbors)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    probabilities = _probabilities(
        model, tokenizer, pairs, labels, max_length=max_length, batch_size=batch_size, device=device
    )
    details_path = Path(details_csv)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    _candidate_probs_df(pairs, probabilities, include_target=False).to_csv(
        details_path.parent / "test_candidate_probs.csv", index=False, encoding="utf-8"
    )
    best_rows = (
        _select_max_price_rows(pairs, probabilities, select_margin=select_margin)
        if select_margin > 0.0
        else _best_candidate_rows(pairs, probabilities)
    )
    best_by_id = {row["chat_id"]: row for row in best_rows}
    thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    predictions, details = {}, []
    for row in test.itertuples(index=False):
        chat_id, vertical = str(row.chat_id), str(row.vertical)
        best = best_by_id.get(chat_id)
        threshold = float(thresholds.get(vertical, 1.000001))
        gate_prob = best.get("gate_probability", best["probability"]) if best else 0.0
        prediction = best["candidate"] if best and gate_prob >= threshold else NONE
        predictions[chat_id] = prediction
        details.append({
            "chat_id": chat_id,
            "vertical": vertical,
            "target_price": prediction,
            "best_candidate": best["candidate"] if best else NONE,
            "best_probability": best["probability"] if best else 0.0,
            "threshold": threshold,
        })
    validation = write_answer(test_csv, predictions, answer_csv)
    details_path = Path(details_csv)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(details).to_csv(details_path, index=False, encoding="utf-8")
    validation.update({"answer_csv": str(answer_csv), "details_csv": str(details_csv)})
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run the RuBERT candidate reranker")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--score-saved-val", action="store_true")
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--val", default="data/val.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output-dir", default="artifacts/bert_reranker")
    parser.add_argument("--answer", default="artifacts/bert_reranker/answer.csv")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-neighbors", type=int, default=2)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--select-margin", type=float, default=0.0)
    args = parser.parse_args()
    if args.score_saved_val:
        report = score_saved_val(
            Path(args.output_dir) / "model",
            args.val,
            args.output_dir,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_neighbors=args.max_neighbors,
            select_margin=args.select_margin,
        )
    elif args.predict_test:
        report = predict_test(
            Path(args.output_dir) / "model",
            Path(args.output_dir) / "thresholds.json",
            args.test,
            args.answer,
            Path(args.output_dir) / "test_predictions.csv",
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_neighbors=args.max_neighbors,
            select_margin=args.select_margin,
        )
    else:
        report = train_reranker(
            args.train,
            args.val,
            model_name=args.model_name,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            learning_rate=args.learning_rate,
            max_neighbors=args.max_neighbors,
            use_class_weights=not args.no_class_weights,
            select_margin=args.select_margin,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
