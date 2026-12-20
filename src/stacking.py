"""Max-price post-processing and GBDT stacking over BERT reranker + baseline probabilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from src.baseline import _best_threshold, _features_for_dialogue, _matrix
from src.metrics import NONE, score_predictions
from src.submit import write_answer

VERTICAL_TO_ID = {"Goods": 0, "Realty": 1, "Services": 2, "Transport": 3}
KIND_TO_ID = {"numeric": 0, "words": 1, "normalized_word": 2}


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _baseline_candidate_probs(
    frame: pd.DataFrame,
    baseline_model_path: str | Path = "artifacts/baseline/model.joblib",
) -> dict[tuple[str, int, int, int, str], float]:
    """Compute baseline probabilities for every extracted candidate in `frame`."""
    model = joblib.load(baseline_model_path)
    examples = []
    for row in frame.itertuples(index=False):
        for item in _features_for_dialogue(row):
            examples.append({**item, "chat_id": str(row.chat_id)})
    if not examples:
        return {}
    x = _matrix(examples, model["text_vectorizer"], model["dict_vectorizer"], fit=False)
    probs = model["classifier"].predict_proba(x)[:, 1]
    lookup: dict[tuple[str, int, int, int, str], float] = {}
    for ex, p in zip(examples, probs):
        c = ex["candidate"]
        lookup[(ex["chat_id"], c.message_index, c.start, c.end, c.text)] = float(p)
    return lookup


def _structured_feature_lookup(frame: pd.DataFrame) -> dict[tuple[str, int, int, int, str], dict[str, Any]]:
    lookup: dict[tuple[str, int, int, int, str], dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        chat_id = str(row.chat_id)
        for item in _features_for_dialogue(row):
            c = item["candidate"]
            lookup[(chat_id, c.message_index, c.start, c.end, c.text)] = item["features"]
    return lookup


def build_stacking_features(
    cand_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    baseline_model_path: str | Path = "artifacts/baseline/model.joblib",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Merge BERT candidate probs with baseline probs and dialogue-level max-price features."""
    df = cand_df.copy()
    df["chat_id"] = df["chat_id"].astype(str)
    base_probs = _baseline_candidate_probs(raw_df, baseline_model_path)
    struct_map = _structured_feature_lookup(raw_df)

    b_probs = []
    struct_rows = []
    for row in df.itertuples(index=False):
        key = (str(row.chat_id), int(row.message_index), int(row.start), int(row.end), str(row.candidate))
        b_probs.append(base_probs.get(key, 0.0))
        struct_rows.append(struct_map.get(key, {}))

    df["baseline_prob"] = np.asarray(b_probs, dtype=float)
    struct_df = pd.DataFrame(struct_rows)

    # Dialogue-level aggregates from BERT & Baseline
    df["bert_logit"] = _logit(df["probability"].to_numpy(dtype=float))
    df["baseline_logit"] = _logit(df["baseline_prob"].to_numpy(dtype=float))
    df["prob_mean"] = 0.5 * (df["probability"] + df["baseline_prob"])
    df["prob_diff"] = df["probability"] - df["baseline_prob"]

    grp = df.groupby("chat_id", sort=False)
    df["bert_max_in_chat"] = grp["probability"].transform("max")
    df["bert_gap_from_max"] = df["bert_max_in_chat"] - df["probability"]
    df["base_max_in_chat"] = grp["baseline_prob"].transform("max")
    df["base_gap_from_max"] = df["base_max_in_chat"] - df["baseline_prob"]
    df["num_cands"] = grp["candidate"].transform("count")

    # Max-price features among high-confidence BERT candidates
    for thr_name, thr in [("05", 0.5), ("08", 0.8), ("09", 0.9)]:
        masked_val = np.where(df["probability"] >= thr, df["numeric_value"], -1.0)
        df[f"_mv_{thr_name}"] = masked_val
        max_mv = df.groupby("chat_id", sort=False)[f"_mv_{thr_name}"].transform("max")
        df[f"is_max_val_bert_{thr_name}"] = ((df["probability"] >= thr) & (df["numeric_value"] == max_mv) & (max_mv >= 0)).astype(float)
        df[f"val_ratio_bert_{thr_name}"] = np.where(max_mv > 0, df["numeric_value"] / max_mv, 0.0)
        df[f"cnt_bert_{thr_name}"] = df.groupby("chat_id", sort=False)["probability"].transform(lambda s: (s >= thr).sum())
        df.drop(columns=[f"_mv_{thr_name}"], inplace=True)

    feature_cols = [
        "probability",
        "baseline_prob",
        "bert_logit",
        "baseline_logit",
        "prob_mean",
        "prob_diff",
        "bert_max_in_chat",
        "bert_gap_from_max",
        "base_max_in_chat",
        "base_gap_from_max",
        "num_cands",
        "numeric_value",
        "is_max_val_bert_05",
        "is_max_val_bert_08",
        "is_max_val_bert_09",
        "val_ratio_bert_05",
        "val_ratio_bert_08",
        "val_ratio_bert_09",
        "cnt_bert_05",
        "cnt_bert_08",
        "cnt_bert_09",
    ]
    df["vertical_id"] = df["vertical"].map(VERTICAL_TO_ID).fillna(-1).astype(float)
    df["kind_id"] = df["kind"].map(KIND_TO_ID).fillna(-1).astype(float)
    feature_cols.extend(["vertical_id", "kind_id"])

    for col in [
        "log_value",
        "value_rank",
        "is_largest_value",
        "candidate_position",
        "buyer_turn_position",
        "is_last_buyer_turn",
        "message_index_fraction",
        "buyer_message_count",
        "message_length",
        "candidate_length",
        "has_digit",
        "has_currency",
        "source_equals_output",
    ]:
        if col in struct_df.columns:
            df[col] = pd.to_numeric(struct_df[col], errors="coerce").fillna(0.0).to_numpy()
            feature_cols.append(col)

    return df, df[feature_cols].to_numpy(dtype=np.float32)


def _select_by_prob_and_margin(
    cand_df: pd.DataFrame,
    probs: np.ndarray,
    raw_df: pd.DataFrame,
    thresholds: dict[str, float],
    select_margin: float = 0.0,
) -> dict[str, str]:
    tmp = cand_df[["chat_id", "vertical", "candidate", "numeric_value"]].copy()
    tmp["chat_id"] = tmp["chat_id"].astype(str)
    tmp["prob"] = probs
    by_id: dict[str, list[tuple[float, float, str]]] = {}
    for row in tmp.itertuples(index=False):
        by_id.setdefault(row.chat_id, []).append((float(row.prob), float(row.numeric_value), str(row.candidate)))

    preds: dict[str, str] = {}
    for row in raw_df.itertuples(index=False):
        cid = str(row.chat_id)
        vert = str(row.vertical)
        items = by_id.get(cid)
        if not items:
            preds[cid] = NONE
            continue
        max_p = max(it[0] for it in items)
        if max_p < thresholds.get(vert, 1.000001):
            preds[cid] = NONE
            continue
        cutoff = max_p - select_margin
        pool = [it for it in items if it[0] >= cutoff]
        best = max(pool, key=lambda it: (it[1], it[0]))
        preds[cid] = best[2]
    return preds


def _fit_thresholds(
    cand_df: pd.DataFrame,
    probs: np.ndarray,
    raw_df: pd.DataFrame,
    select_margin: float = 0.0,
) -> dict[str, float]:
    tmp = cand_df[["chat_id", "vertical", "candidate", "numeric_value"]].copy()
    tmp["chat_id"] = tmp["chat_id"].astype(str)
    tmp["prob"] = probs
    by_id: dict[str, list[tuple[float, float, str]]] = {}
    for row in tmp.itertuples(index=False):
        by_id.setdefault(row.chat_id, []).append((float(row.prob), float(row.numeric_value), str(row.candidate)))

    cal_rows = []
    for row in raw_df.itertuples(index=False):
        cid = str(row.chat_id)
        items = by_id.get(cid)
        if not items:
            cal_rows.append({"chat_id": cid, "vertical": str(row.vertical), "target": str(row.target), "candidate": NONE, "probability": 0.0})
            continue
        max_p = max(it[0] for it in items)
        cutoff = max_p - select_margin
        pool = [it for it in items if it[0] >= cutoff]
        best = max(pool, key=lambda it: (it[1], it[0]))
        cal_rows.append({"chat_id": cid, "vertical": str(row.vertical), "target": str(row.target), "candidate": best[2], "probability": max_p})

    thresholds = {}
    for vertical in sorted(raw_df["vertical"].unique()):
        thr, _ = _best_threshold([r for r in cal_rows if r["vertical"] == vertical])
        thresholds[vertical] = float(thr)
    return thresholds


def run_stacking(
    val_csv: str | Path = "data/val.csv",
    val_probs_csv: str | Path = "artifacts/bert_reranker/val_candidate_probs.csv",
    baseline_model_path: str | Path = "artifacts/baseline/model.joblib",
    output_dir: str | Path = "artifacts/stacking",
    test_csv: str | Path = "data/test.csv",
    test_probs_csv: str | Path = "artifacts/bert_reranker/test_candidate_probs.csv",
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate max-price post-processing and 5-fold OOF GBDT stacking."""
    val_raw = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val_cands = pd.read_csv(val_probs_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val_df, x_val = build_stacking_features(val_cands, val_raw, baseline_model_path)
    y_val = (val_df["candidate"].astype(str) == val_df["target"].astype(str)).to_numpy(dtype=np.int32)
    groups = val_df["chat_id"].astype(str).to_numpy()

    # 1. Pure max-price margin sweep on BERT probabilities (5-fold OOF thresholds)
    gkf = GroupKFold(n_splits=n_splits)
    bert_probs = val_df["probability"].to_numpy(dtype=float)
    val_records = val_raw.to_dict(orient="records")

    margin_results = {}
    best_margin, best_margin_f1 = 0.0, -1.0
    for margin in [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40]:
        oof_preds: dict[str, str] = {}
        for tr_idx, va_idx in gkf.split(x_val, y_val, groups):
            tr_cids = set(groups[tr_idx])
            va_cids = set(groups[va_idx])
            tr_raw = val_raw[val_raw["chat_id"].astype(str).isin(tr_cids)]
            va_raw = val_raw[val_raw["chat_id"].astype(str).isin(va_cids)]
            thrs = _fit_thresholds(val_df.iloc[tr_idx], bert_probs[tr_idx], tr_raw, select_margin=margin)
            oof_preds.update(_select_by_prob_and_margin(val_df.iloc[va_idx], bert_probs[va_idx], va_raw, thrs, select_margin=margin))
        # Fill dialogues with zero candidates
        for row in val_raw.itertuples(index=False):
            oof_preds.setdefault(str(row.chat_id), NONE)
        sc = score_predictions(val_records, oof_preds)
        margin_results[str(margin)] = sc["macro_f1"]
        if sc["macro_f1"] > best_margin_f1:
            best_margin, best_margin_f1 = margin, sc["macro_f1"]

    # 2. 5-fold OOF HistGradientBoostingClassifier stacking
    oof_stack_probs = np.zeros(len(val_df), dtype=float)
    fold_models = []
    for tr_idx, va_idx in gkf.split(x_val, y_val, groups):
        clf = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        clf.fit(x_val[tr_idx], y_val[tr_idx])
        oof_stack_probs[va_idx] = clf.predict_proba(x_val[va_idx])[:, 1]
        fold_models.append(clf)

    oof_stack_preds: dict[str, str] = {}
    fold_thresholds = []
    for tr_idx, va_idx in gkf.split(x_val, y_val, groups):
        tr_cids = set(groups[tr_idx])
        va_cids = set(groups[va_idx])
        tr_raw = val_raw[val_raw["chat_id"].astype(str).isin(tr_cids)]
        va_raw = val_raw[val_raw["chat_id"].astype(str).isin(va_cids)]
        thrs = _fit_thresholds(val_df.iloc[tr_idx], oof_stack_probs[tr_idx], tr_raw, select_margin=0.0)
        fold_thresholds.append(thrs)
        oof_stack_preds.update(_select_by_prob_and_margin(val_df.iloc[va_idx], oof_stack_probs[va_idx], va_raw, thrs, select_margin=0.0))
    for row in val_raw.itertuples(index=False):
        oof_stack_preds.setdefault(str(row.chat_id), NONE)
    stack_oof_score = score_predictions(val_records, oof_stack_preds)

    # Full-val thresholds for test inference
    full_thresholds = _fit_thresholds(val_df, oof_stack_probs, val_raw, select_margin=0.0)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": fold_models, "thresholds": full_thresholds}, out / "model.joblib", compress=3)

    report: dict[str, Any] = {
        "bert_oof_macro_f1_by_margin": margin_results,
        "best_bert_margin": best_margin,
        "best_bert_oof_macro_f1": best_margin_f1,
        "stacking_oof_macro_f1": stack_oof_score["macro_f1"],
        "stacking_oof_per_vertical": stack_oof_score["per_vertical"],
        "stacking_full_thresholds": full_thresholds,
    }

    if Path(test_probs_csv).exists():
        test_raw = pd.read_csv(test_csv, dtype={"chat_id": "string"}, keep_default_na=False)
        test_cands = pd.read_csv(test_probs_csv, dtype={"chat_id": "string"}, keep_default_na=False)
        _, x_test = build_stacking_features(test_cands, test_raw, baseline_model_path)
        test_probs = np.mean([m.predict_proba(x_test)[:, 1] for m in fold_models], axis=0)
        test_preds = _select_by_prob_and_margin(test_cands, test_probs, test_raw, full_thresholds, select_margin=0.0)
        for row in test_raw.itertuples(index=False):
            test_preds.setdefault(str(row.chat_id), NONE)
        validation = write_answer(test_csv, test_preds, out / "answer.csv")
        report["test_validation"] = validation

    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Max-price post-processing and GBDT stacking")
    parser.add_argument("--val", default="data/val.csv")
    parser.add_argument("--val-probs", default="artifacts/bert_reranker/val_candidate_probs.csv")
    parser.add_argument("--baseline-model", default="artifacts/baseline/model.joblib")
    parser.add_argument("--output-dir", default="artifacts/stacking")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--test-probs", default="artifacts/bert_reranker/test_candidate_probs.csv")
    args = parser.parse_args()
    report = run_stacking(
        val_csv=args.val,
        val_probs_csv=args.val_probs,
        baseline_model_path=args.baseline_model,
        output_dir=args.output_dir,
        test_csv=args.test,
        test_probs_csv=args.test_probs,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
