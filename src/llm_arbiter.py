"""OpenAI API arbiter for ambiguous dialogues, Services, and cascade refinement."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from src.candidates import candidates_from_payload
from src.metrics import NONE, score_predictions
from src.submit import write_answer

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

SYSTEM_PROMPT = """Ты эксперт по разметке диалогов Авито. Задача — найти максимальную цену, которую ПОКУПАТЕЛЬ сам предложил, назвал как свой бюджет или явно обозначил как приемлемую.

Правила:
1. Учитывай ТОЛЬКО цену от ПОКУПАТЕЛЯ. Если цену назвал только продавец, а покупатель отказался, спросил «торг?», «крайняя цена?» или промолчал — верни null.
2. Если покупатель назвал несколько приемлемых сумм, выбери МАКСИМАЛЬНУЮ. Для диапазона («от 10 до 12к») бери верхнюю границу («12к»).
3. Предложение покупателя считается даже если продавец отказался или не ответил.
4. НЕ считаются ценой покупки (возвращай null):
   - стоимость доставки, сумма скидки («скиньте 500»), доплата при обмене;
   - год выпуска, пробег, объём двигателя, площадь, этаж, срок аренды, количество штук, номера/артикулы;
   - пересказ или уточнение цены продавца («то есть всего 12 тысяч, правильно?» -> null);
   - прошлые траты («вчера брал за 5000» -> null).
5. В категории Services будь особенно строг: вопросы о стоимости/прайсе или уточнение расчёта мастера — это null, пока покупатель сам не назовёт свой бюджет или приемлемую сумму.
6. Если подходящая цена есть среди пронумерованных кандидатов, верни её индекс `choice` (целое число). Если ни один кандидат не подходит (или цены покупателя нет), верни `choice: null`.
7. Редкий случай: если покупатель явно назвал цену словами/опечаткой, но её нет в списке кандидатов, верни `choice: null` и `raw_price` как ТОЧНУЮ подстроку из реплики покупателя (без слов «за», «до», «максимум» и без «?»). Иначе `raw_price: null`.

Примеры:
- Вертикаль Goods | Покупатель: «За доставку 500? За сам стол дам 3к» | Продавец: «Нет, 4к» -> выбор кандидата «3к».
- Вертикаль Services | Продавец: «Выйдет 12 тысяч за работу» | Покупатель: «Общая сумма 12 тысяч, правильно понял?» -> choice: null (пересказ цены продавца).
- Вертикаль Transport | Покупатель: «Пробег 150к? Заберу за 450» | Покупатель: «Ладно, максимум 470 тысяч» -> выбор кандидата «470 тысяч».
- Вертикаль Realty | Покупатель: «Бюджет 45-50к в месяц» -> выбор кандидата «50к» (верхняя граница).

Отвечай строго в JSON: {"choice": <int | null>, "raw_price": <string | null>}."""


def _load_api_key() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"].strip()
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("OPENAI_API_KEY не найден ни в переменных окружения, ни в .env")


def _format_dialogue_prompt(vertical: str, payload: str) -> tuple[str, list[str], list[str]]:
    messages = json.loads(payload)
    dialogue_lines = []
    buyer_texts: list[str] = []
    for idx, msg in enumerate(messages):
        side = msg.get("side")
        role = "Покупатель" if side is False else "Продавец"
        text = str(msg.get("text", "")).strip()
        if side is False:
            buyer_texts.append(text)
        dialogue_lines.append(f"[{idx}] {role}: {text}")

    raw_cands = candidates_from_payload(payload)
    unique_cands: list[str] = []
    cand_lines: list[str] = []
    seen: set[str] = set()
    for c in raw_cands:
        if c.text in seen:
            continue
        seen.add(c.text)
        cand_idx = len(unique_cands)
        unique_cands.append(c.text)
        cand_lines.append(f"[{cand_idx}] {c.text!r} (из реплики [{c.message_index}])")

    cand_block = "\n".join(cand_lines) if cand_lines else "(кандидаты не найдены)"
    user_prompt = (
        f"Вертикаль: {vertical}\n\n"
        f"Диалог:\n" + "\n".join(dialogue_lines) + "\n\n"
        f"Кандидаты из реплик покупателя:\n{cand_block}"
    )
    return user_prompt, unique_cands, buyer_texts


def _call_openai(
    api_key: str,
    model: str,
    user_prompt: str,
    *,
    timeout: float = 20.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if not model.startswith(("o1", "o3", "o4", "gpt-5")):
        body["temperature"] = 0.0

    data = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(OPENAI_CHAT_URL, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body[:300]}")
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(2.0 ** attempt, 12.0))
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 ** attempt, 8.0))
    raise RuntimeError(f"OpenAI request failed after {max_retries} retries: {last_err}")


def _resolve_prediction(
    response_json: dict[str, Any],
    unique_cands: list[str],
    buyer_texts: list[str],
) -> str:
    content = response_json["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    choice = parsed.get("choice")
    if isinstance(choice, int) and 0 <= choice < len(unique_cands):
        return unique_cands[choice]
    raw_price = parsed.get("raw_price")
    if isinstance(raw_price, str) and raw_price.strip() and raw_price.strip().upper() != NONE:
        candidate = raw_price.strip()
        if any(candidate in txt for txt in buyer_texts):
            return candidate
    return NONE


def _select_target_ids(
    df: pd.DataFrame,
    base_preds_df: pd.DataFrame | None,
    *,
    mode: str,
    low_prob: float,
    high_prob: float,
) -> set[str]:
    if mode == "all":
        return set(df["chat_id"].astype(str))
    if mode == "services":
        return set(df.loc[df["vertical"] == "Services", "chat_id"].astype(str))
    if mode == "uncertain":
        if base_preds_df is None:
            raise ValueError("--mode uncertain требует --base-preds (например, val_predictions.csv)")
        merged = base_preds_df.copy()
        merged["chat_id"] = merged["chat_id"].astype(str)
        merged["best_probability"] = pd.to_numeric(merged["best_probability"], errors="coerce").fillna(0.0)
        is_services = merged["vertical"] == "Services"
        in_gray_zone = (merged["best_probability"] >= low_prob) & (merged["best_probability"] <= high_prob)
        return set(merged.loc[is_services | in_gray_zone, "chat_id"])
    raise ValueError(f"Неизвестный mode: {mode}")


def run_arbiter(
    data_csv: str | Path,
    *,
    split: str = "val",
    mode: str = "services",
    model: str = "gpt-4.1-mini",
    base_preds_csv: str | Path | None = "artifacts/bert_reranker/val_predictions.csv",
    output_dir: str | Path = "artifacts/llm_arbiter",
    low_prob: float = 0.05,
    high_prob: float = 0.90,
    max_workers: int = 8,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run OpenAI arbiter on selected dialogues, cache responses, and evaluate/export."""
    api_key = _load_api_key()
    df = pd.read_csv(data_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    base_df = (
        pd.read_csv(base_preds_csv, dtype={"chat_id": "string"}, keep_default_na=False)
        if base_preds_csv and Path(base_preds_csv).exists()
        else None
    )

    target_ids = _select_target_ids(df, base_df, mode=mode, low_prob=low_prob, high_prob=high_prob)
    subset = df[df["chat_id"].astype(str).isin(target_ids)].copy()
    if limit is not None and limit > 0:
        subset = subset.head(limit)
        target_ids = set(subset["chat_id"].astype(str))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_path = out_path / f"cache_{split}_{model.replace('/', '_')}.jsonl"
    lock = threading.Lock()

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cached[str(item["chat_id"])] = item

    pending = [row for row in subset.itertuples(index=False) if str(row.chat_id) not in cached]
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    print(f"Split={split} | mode={mode} | target_dialogues={len(subset)} | cached={len(subset)-len(pending)} | to_query={len(pending)}")

    def _process(row: Any) -> dict[str, Any]:
        cid = str(row.chat_id)
        user_prompt, unique_cands, buyer_texts = _format_dialogue_prompt(str(row.vertical), str(row.payload))
        resp = _call_openai(api_key, model, user_prompt)
        pred = _resolve_prediction(resp, unique_cands, buyer_texts)
        usage = resp.get("usage", {})
        cached_tok = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        record = {
            "chat_id": cid,
            "vertical": str(row.vertical),
            "prediction": pred,
            "raw_content": resp["choices"][0]["message"]["content"],
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "cached_tokens": int(cached_tok),
        }
        with lock:
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_process, row) for row in pending]
            for i, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                cached[rec["chat_id"]] = rec
                usage_totals["prompt_tokens"] += rec["prompt_tokens"]
                usage_totals["completion_tokens"] += rec["completion_tokens"]
                usage_totals["cached_tokens"] += rec["cached_tokens"]
                if i % 10 == 0 or i == len(pending):
                    print(f"  done {i}/{len(pending)} | tokens={usage_totals}", flush=True)

    # Merge predictions: start from base_preds_csv if available, override target_ids with LLM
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
        "model": model,
        "queried_now": len(pending),
        "total_arbiter_rows": len(subset),
        "usage_now": usage_totals,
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
        # Save detailed val predictions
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
    parser = argparse.ArgumentParser(description="OpenAI API arbiter over price candidates")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data", default=None)
    parser.add_argument("--mode", choices=["services", "uncertain", "all"], default="services")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--base-preds", default=None)
    parser.add_argument("--output-dir", default="artifacts/llm_arbiter")
    parser.add_argument("--low-prob", type=float, default=0.05)
    parser.add_argument("--high-prob", type=float, default=0.90)
    parser.add_argument("--max-workers", type=int, default=8)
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

    report = run_arbiter(
        data_csv,
        split=args.split,
        mode=args.mode,
        model=args.model,
        base_preds_csv=base_preds,
        output_dir=args.output_dir,
        low_prob=args.low_prob,
        high_prob=args.high_prob,
        max_workers=args.max_workers,
        limit=args.limit,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
