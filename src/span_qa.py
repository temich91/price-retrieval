"""Fast dialogue-level Span QA (1 pass per dialogue) using AutoModelForQuestionAnswering."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import _best_threshold
from src.candidates import candidates_from_payload
from src.metrics import NONE, score_predictions
from src.submit import write_answer

DEFAULT_MODEL = "ai-forever/ruRoberta-large"


def _build_dialogue_example(
    row: Any,
    *,
    max_chars: int = 1800,
    is_train: bool = False,
) -> dict[str, Any]:
    """Render dialogue into one string and track buyer message character spans."""
    chat_id = str(row.chat_id)
    vertical = str(row.vertical)
    target = str(getattr(row, "target", NONE))
    messages = json.loads(str(row.payload))

    header = f"Вертикаль: {vertical}\n"
    rendered_msgs: list[tuple[int, bool, str, str]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not isinstance(msg.get("text"), str):
            continue
        is_buyer = msg.get("side") is False
        prefix = "Покупатель: " if is_buyer else "Продавец: "
        rendered_msgs.append((idx, is_buyer, prefix, msg["text"]))

    # Keep the tail of long dialogues so the final negotiation turns stay inside max_length.
    selected_msgs: list[tuple[int, bool, str, str]] = []
    total_len = len(header)
    for item in reversed(rendered_msgs):
        line_len = len(item[2]) + len(item[3]) + 1
        if selected_msgs and total_len + line_len > max_chars:
            break
        selected_msgs.append(item)
        total_len += line_len
    selected_msgs.reverse()

    parts = [header]
    cursor = len(header)
    buyer_spans: list[tuple[int, int, int]] = []  # (msg_idx, text_start, text_end)
    for msg_idx, is_buyer, prefix, text in selected_msgs:
        parts.append(prefix)
        cursor += len(prefix)
        text_start = cursor
        parts.append(text)
        cursor += len(text)
        text_end = cursor
        if is_buyer:
            buyer_spans.append((msg_idx, text_start, text_end))
        parts.append("\n")
        cursor += 1

    full_text = "".join(parts)

    # Locate exact target span in buyer messages (prefer last occurrence).
    char_start, char_end = -1, -1
    if is_train and target != NONE:
        for _, b_start, b_end in reversed(buyer_spans):
            pos = full_text.rfind(target, b_start, b_end)
            if pos != -1:
                char_start, char_end = pos, pos + len(target)
                break

    return {
        "chat_id": chat_id,
        "vertical": vertical,
        "target": target,
        "payload": str(row.payload),
        "text": full_text,
        "buyer_spans": buyer_spans,
        "char_start": char_start,
        "char_end": char_end,
    }


def _tokenize_examples(tokenizer: Any, examples: list[dict[str, Any]], max_length: int) -> list[dict[str, Any]]:
    """Tokenize dialogues, mask buyer-only tokens, and map character targets to token indices."""
    encoded_list = []
    texts = [ex["text"] for ex in examples]
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        padding=False,
    )
    for idx, ex in enumerate(examples):
        input_ids = enc["input_ids"][idx]
        attention_mask = enc["attention_mask"][idx]
        offsets = enc["offset_mapping"][idx]

        # Build mask of tokens belonging to buyer message texts.
        buyer_token_mask = [False] * len(offsets)
        b_spans = ex["buyer_spans"]
        for tok_i, (o_s, o_e) in enumerate(offsets):
            if o_e <= o_s:
                continue
            for _, bs, be in b_spans:
                if o_s >= bs and o_e <= be:
                    buyer_token_mask[tok_i] = True
                    break

        start_pos, end_pos = 0, 0
        if ex["char_start"] >= 0:
            cs, ce = ex["char_start"], ex["char_end"]
            tok_s, tok_e = None, None
            for tok_i, (o_s, o_e) in enumerate(offsets):
                if o_e <= o_s:
                    continue
                if tok_s is None and o_e > cs and o_s < ce:
                    tok_s = tok_i
                if o_s < ce and o_e > cs:
                    tok_e = tok_i
            if tok_s is not None and tok_e is not None:
                start_pos, end_pos = tok_s, tok_e

        encoded_list.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "offsets": offsets,
            "buyer_token_mask": buyer_token_mask,
            "start_positions": start_pos,
            "end_positions": end_pos,
        })
    return encoded_list


class _QADataset:
    def __init__(self, encoded: list[dict[str, Any]], *, for_train: bool = True):
        self.encoded = encoded
        self.for_train = for_train

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.encoded[idx]
        out = {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
        }
        if self.for_train:
            out["start_positions"] = item["start_positions"]
            out["end_positions"] = item["end_positions"]
        return out


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _predict_spans_and_candidates(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    max_length: int,
    batch_size: int,
    device: Any,
    max_span_tokens: int = 16,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Decode best buyer span per dialogue and score all regex candidates for stacking."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding

    encoded = _tokenize_examples(tokenizer, examples, max_length=max_length)
    dataset = _QADataset(encoded, for_train=False)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    model.eval()
    all_start_logits: list[np.ndarray] = []
    all_end_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            s_log = out.start_logits.float().cpu().numpy()
            e_log = out.end_logits.float().cpu().numpy()
            for i in range(len(s_log)):
                all_start_logits.append(s_log[i])
                all_end_logits.append(e_log[i])

    best_rows: list[dict[str, Any]] = []
    cand_prob_rows: list[dict[str, Any]] = []

    for ex, enc_item, s_log, e_log in zip(examples, encoded, all_start_logits, all_end_logits):
        seq_len = len(enc_item["input_ids"])
        s_log = s_log[:seq_len]
        e_log = e_log[:seq_len]
        null_score = float(s_log[0] + e_log[0])
        b_mask = enc_item["buyer_token_mask"]
        offsets = enc_item["offsets"]
        text = ex["text"]

        best_score = -1e9
        best_span = NONE
        for i in range(1, seq_len):
            if not b_mask[i]:
                continue
            for j in range(i, min(seq_len, i + max_span_tokens)):
                if not b_mask[j]:
                    break
                sc = float(s_log[i] + e_log[j]) - null_score
                if sc > best_score:
                    cs, ce = offsets[i][0], offsets[j][1]
                    extracted = text[cs:ce].strip(" \t\n\r?.,!;:")
                    if extracted:
                        best_score = sc
                        best_span = extracted

        best_prob = _sigmoid(best_score) if best_span != NONE else 0.0
        best_rows.append({
            "chat_id": ex["chat_id"],
            "vertical": ex["vertical"],
            "target": ex["target"],
            "candidate": best_span,
            "probability": best_prob,
        })

        # Also score every candidate from candidates.py for seamless GBDT stacking!
        cands = candidates_from_payload(ex["payload"])
        b_spans_by_msg = {m_idx: (bs, be) for m_idx, bs, be in ex["buyer_spans"]}
        for cand in cands:
            c_prob = 0.0
            if cand.message_index in b_spans_by_msg:
                bs, _ = b_spans_by_msg[cand.message_index]
                cs, ce = bs + cand.start, bs + cand.end
                tok_s, tok_e = None, None
                for tok_i, (o_s, o_e) in enumerate(offsets):
                    if o_e <= o_s:
                        continue
                    if tok_s is None and o_e > cs and o_s < ce:
                        tok_s = tok_i
                    if o_s < ce and o_e > cs:
                        tok_e = tok_i
                if tok_s is not None and tok_e is not None:
                    c_prob = _sigmoid(float(s_log[tok_s] + e_log[tok_e]) - null_score)
            cand_prob_rows.append({
                "chat_id": ex["chat_id"],
                "vertical": ex["vertical"],
                "target": ex["target"],
                "candidate": cand.text,
                "message_index": cand.message_index,
                "start": cand.start,
                "end": cand.end,
                "kind": cand.kind,
                "probability": float(c_prob),
            })

    return best_rows, pd.DataFrame(cand_prob_rows)


def train_span_qa(
    train_csv: str | Path = "data/train.csv",
    val_csv: str | Path = "data/val.csv",
    *,
    model_name: str = DEFAULT_MODEL,
    output_dir: str | Path = "artifacts/span_qa",
    epochs: int = 3,
    batch_size: int = 16,
    gradient_accumulation_steps: int = 1,
    max_length: int = 384,
    learning_rate: float = 2e-5,
) -> dict[str, Any]:
    """Train dialogue-level Span QA model and save calibrated predictions."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForQuestionAnswering,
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
    val_df = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    conflict_ids = train_full.groupby("chat_id")["target"].nunique().loc[lambda s: s > 1].index
    train_df = train_full.loc[~train_full["chat_id"].isin(conflict_ids)].drop_duplicates("chat_id", keep="first")

    train_examples = [_build_dialogue_example(r, is_train=True) for r in train_df.itertuples(index=False)]
    val_examples = [_build_dialogue_example(r, is_train=False) for r in val_df.itertuples(index=False)]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(device)

    train_encoded = _tokenize_examples(tokenizer, train_examples, max_length=max_length)
    train_ds = _QADataset(train_encoded, for_train=True)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator, pin_memory=device.type == "cuda")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_updates = math.ceil(len(loader) / gradient_accumulation_steps) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(int(total_updates * 0.06), 1), num_training_steps=total_updates
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = model(**batch).loss / gradient_accumulation_steps
            scaler.scale(loss).backward()
            running_loss += float(loss.detach())
            if (step + 1) % gradient_accumulation_steps == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"epoch {epoch + 1}/{epochs}: mean_loss={running_loss / max(len(loader), 1):.4f}", flush=True)

    best_rows, val_cand_probs = _predict_spans_and_candidates(
        model, tokenizer, val_examples, max_length=max_length, batch_size=batch_size * 2, device=device
    )

    thresholds, vertical_f1 = {}, {}
    for vertical in sorted(val_df["vertical"].unique()):
        thr, f1 = _best_threshold([r for r in best_rows if r["vertical"] == vertical])
        thresholds[vertical] = float(thr)
        vertical_f1[vertical] = float(f1)

    predictions = {
        r["chat_id"]: (r["candidate"] if r["probability"] >= thresholds[r["vertical"]] else NONE)
        for r in best_rows
    }
    metrics = score_predictions(val_df.to_dict(orient="records"), predictions)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path / "model")
    tokenizer.save_pretrained(out_path / "model")
    val_cand_probs.to_csv(out_path / "val_candidate_probs.csv", index=False, encoding="utf-8")

    pd.DataFrame([
        {
            "chat_id": r["chat_id"],
            "vertical": r["vertical"],
            "target": r["target"],
            "target_price": predictions[r["chat_id"]],
            "best_candidate": r["candidate"],
            "best_probability": r["probability"],
        }
        for r in best_rows
    ]).to_csv(out_path / "val_predictions.csv", index=False, encoding="utf-8")

    report = {
        "model_name": model_name,
        "device": str(device),
        "epochs": epochs,
        "max_length": max_length,
        "batch_size": batch_size,
        "thresholds": thresholds,
        "threshold_f1_by_vertical": vertical_f1,
        "val_macro_f1": metrics["macro_f1"],
        "val_per_vertical": metrics["per_vertical"],
    }
    (out_path / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_path / "thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def predict_test_span_qa(
    model_dir: str | Path = "artifacts/span_qa/model",
    thresholds_path: str | Path = "artifacts/span_qa/thresholds.json",
    test_csv: str | Path = "data/test.csv",
    output_dir: str | Path = "artifacts/span_qa",
    *,
    batch_size: int = 32,
    max_length: int = 384,
) -> dict[str, Any]:
    """Run saved Span QA model on test.csv and export answer.csv + candidate probs."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    test_df = pd.read_csv(test_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    test_examples = [_build_dialogue_example(r, is_train=False) for r in test_df.itertuples(index=False)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir).to(device)
    best_rows, test_cand_probs = _predict_spans_and_candidates(
        model, tokenizer, test_examples, max_length=max_length, batch_size=batch_size, device=device
    )

    thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    predictions = {
        r["chat_id"]: (r["candidate"] if r["probability"] >= float(thresholds.get(r["vertical"], 1.000001)) else NONE)
        for r in best_rows
    }
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    test_cand_probs.drop(columns=["target"], errors="ignore").to_csv(
        out_path / "test_candidate_probs.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame([
        {
            "chat_id": r["chat_id"],
            "vertical": r["vertical"],
            "target_price": predictions[r["chat_id"]],
            "best_candidate": r["candidate"],
            "best_probability": r["probability"],
        }
        for r in best_rows
    ]).to_csv(out_path / "test_predictions.csv", index=False, encoding="utf-8")

    validation = write_answer(test_csv, predictions, out_path / "answer.csv")
    return {"answer_csv": str(out_path / "answer.csv"), **validation}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run dialogue-level Span QA")
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--val", default="data/val.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="artifacts/span_qa")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()

    if args.predict_test:
        report = predict_test_span_qa(
            Path(args.output_dir) / "model",
            Path(args.output_dir) / "thresholds.json",
            args.test,
            args.output_dir,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
    else:
        report = train_span_qa(
            args.train,
            args.val,
            model_name=args.model_name,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            learning_rate=args.learning_rate,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
