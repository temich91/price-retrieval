"""Local HuggingFace LLM arbiter (e.g., Qwen2.5-7B-Instruct 4-bit) for Colab T4."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.llm_arbiter import SYSTEM_PROMPT, _format_dialogue_prompt, _select_target_ids
from src.metrics import NONE, score_predictions
from src.submit import write_answer

DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _extract_json_choice(raw_text: str, unique_cands: list[str], buyer_texts: list[str]) -> str:
    """Parse model output JSON (tolerating code fences) and guarantee exact substring."""
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        return NONE
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return NONE

    choice = parsed.get("choice")
    if isinstance(choice, int) and 0 <= choice < len(unique_cands):
        return unique_cands[choice]
    raw_price = parsed.get("raw_price")
    if isinstance(raw_price, str) and raw_price.strip() and raw_price.strip().upper() != NONE:
        cand = raw_price.strip()
        if any(cand in txt for txt in buyer_texts):
            return cand
    return NONE


def _load_model_and_tokenizer(model_name: str, load_in_4bit: bool) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"device_map": "auto"}
    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


def run_local_arbiter(
    data_csv: str | Path,
    *,
    split: str = "val",
    mode: str = "services",
    model_name: str = DEFAULT_LOCAL_MODEL,
    base_preds_csv: str | Path | None = "artifacts/bert_reranker/val_predictions.csv",
    output_dir: str | Path = "artifacts/local_llm_arbiter",
    low_prob: float = 0.05,
    high_prob: float = 0.90,
    batch_size: int = 8,
    load_in_4bit: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run a local HF Instruct LLM in batches on selected dialogues and merge predictions."""
    df = pd.read_csv(data_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    base_df = (
        pd.read_csv(base_preds_csv, dtype={"chat_id": "string"}, keep_default_na=False)
        if base_preds_csv and Path(base_preds_csv).exists()
        else None
    )
    if mode != "all" and base_df is None:
        raise FileNotFoundError(
            f"Для mode={mode!r} нужен файл базовых предсказаний --base-preds ({base_preds_csv}), "
            "иначе остальные вертикали заполнятся NONE."
        )

    target_ids = _select_target_ids(df, base_df, mode=mode, low_prob=low_prob, high_prob=high_prob)
    subset = df[df["chat_id"].astype(str).isin(target_ids)].copy()
    if limit is not None and limit > 0:
        subset = subset.head(limit)
        target_ids = set(subset["chat_id"].astype(str))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_model = model_name.replace("/", "_")
    cache_path = out_path / f"cache_{split}_{safe_model}.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                cached[str(item["chat_id"])] = item

    pending = [row for row in subset.itertuples(index=False) if str(row.chat_id) not in cached]
    # Sort by payload length so batches have minimal padding and predictable VRAM usage.
    pending.sort(key=lambda r: len(str(r.payload)))
    print(f"Split={split} | mode={mode} | target_dialogues={len(subset)} | cached={len(subset)-len(pending)} | to_infer={len(pending)}", flush=True)

    if pending:
        import torch

        model, tokenizer = _load_model_and_tokenizer(model_name, load_in_4bit=load_in_4bit)
        idx = 0
        cur_batch_size = batch_size
        while idx < len(pending):
            batch_rows = pending[idx : idx + cur_batch_size]
            prompts: list[str] = []
            meta: list[tuple[str, str, list[str], list[str]]] = []
            for row in batch_rows:
                user_prompt, unique_cands, buyer_texts = _format_dialogue_prompt(str(row.vertical), str(row.payload))
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append(rendered)
                meta.append((str(row.chat_id), str(row.vertical), unique_cands, buyer_texts))

            try:
                inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(model.device)
                prompt_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=32,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                gen_tokens = generated[:, prompt_len:]
                decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
                del inputs, generated, gen_tokens
            except torch.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_batch_size > 1:
                    cur_batch_size = max(1, cur_batch_size // 2)
                    print(f"  CUDA OOM at idx={idx}, reducing batch_size to {cur_batch_size}", flush=True)
                    continue
                raise

            with cache_path.open("a", encoding="utf-8") as fh:
                for (cid, vert, unique_cands, buyer_texts), raw_out in zip(meta, decoded):
                    pred = _extract_json_choice(raw_out, unique_cands, buyer_texts)
                    rec = {"chat_id": cid, "vertical": vert, "prediction": pred, "raw_output": raw_out}
                    cached[cid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            idx += len(batch_rows)
            if idx % max(cur_batch_size * 5, 10) == 0 or idx == len(pending):
                print(f"  done {idx}/{len(pending)}", flush=True)

    merged_preds: dict[str, str] = {}
    if base_df is not None:
        for row in base_df.itertuples(index=False):
            merged_preds[str(row.chat_id)] = str(row.target_price)
    for row in df.itertuples(index=False):
        cid = str(row.chat_id)
        if cid in target_ids and cid in cached:
            merged_preds[cid] = str(cached[cid]["prediction"])
        else:
            merged_preds.setdefault(cid, NONE)

    report: dict[str, Any] = {
        "split": split,
        "mode": mode,
        "model_name": model_name,
        "inferred_now": len(pending),
        "total_arbiter_rows": len(subset),
    }

    if split == "val" and "target" in df.columns:
        eval_df = subset if mode == "services" and base_df is None else df
        eval_records = eval_df.to_dict(orient="records")
        after_score = score_predictions(eval_records, merged_preds)
        report["after_macro_f1"] = after_score["macro_f1"]
        report["after_per_vertical"] = after_score["per_vertical"]
        if base_df is not None:
            base_map = dict(zip(base_df["chat_id"].astype(str), base_df["target_price"].astype(str)))
            before_score = score_predictions(eval_records, base_map)
            report["before_macro_f1"] = before_score["macro_f1"]
            report["before_per_vertical"] = before_score["per_vertical"]
            report["delta_macro_f1"] = after_score["macro_f1"] - before_score["macro_f1"]
        val_out = df[["chat_id", "vertical", "target"]].copy()
        val_out["target_price"] = [merged_preds[str(c)] for c in val_out["chat_id"]]
        val_out.to_csv(out_path / f"val_predictions_{mode}.csv", index=False, encoding="utf-8")
    elif split == "test":
        answer_path = out_path / f"answer_{mode}.csv"
        validation = write_answer(data_csv, merged_preds, answer_path)
        report["test_validation"] = validation
        report["answer_csv"] = str(answer_path)

    (out_path / f"metrics_{split}_{mode}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HF Instruct LLM arbiter for Colab T4")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data", default=None)
    parser.add_argument("--mode", choices=["services", "uncertain", "all"], default="services")
    parser.add_argument("--model-name", default=DEFAULT_LOCAL_MODEL)
    parser.add_argument("--base-preds", default=None)
    parser.add_argument("--output-dir", default="artifacts/local_llm_arbiter")
    parser.add_argument("--low-prob", type=float, default=0.05)
    parser.add_argument("--high-prob", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    data_csv = args.data or ("data/val.csv" if args.split == "val" else "data/test.csv")
    base_preds = args.base_preds
    if base_preds is None:
        base_preds = (
            "artifacts/bert_reranker/val_predictions.csv"
            if args.split == "val"
            else "artifacts/bert_reranker/test_predictions.csv"
        )

    report = run_local_arbiter(
        data_csv,
        split=args.split,
        mode=args.mode,
        model_name=args.model_name,
        base_preds_csv=base_preds,
        output_dir=args.output_dir,
        low_prob=args.low_prob,
        high_prob=args.high_prob,
        batch_size=args.batch_size,
        load_in_4bit=not args.no_4bit,
        limit=args.limit,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
