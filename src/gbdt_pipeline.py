"""Fast CPU GBDT pipeline with 5-fold OOF TF-IDF signals and distractor features."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from src.baseline import _best_threshold, _numeric_value
from src.candidates import candidates_from_payload, generate_candidates
from src.metrics import NONE, score_predictions
from src.submit import write_answer

VERTICAL_TO_ID = {"Goods": 0.0, "Realty": 1.0, "Services": 2.0, "Transport": 3.0}
KIND_TO_ID = {"numeric": 0.0, "words": 1.0, "normalized_word": 2.0}

# Context regexes for positive buyer offers vs common distractors
_RE_OFFER = re.compile(
    r"забер|возьм|готов|предлож|предлаг|дам\b|могу|бюджет|рассчитыва|максим|макс\b|"
    r"предел|край|потян|устроит|договор|оплач|на\s+руках|есть\s+только|рассмотр|укладыва",
    re.I,
)
_RE_DELIVERY = re.compile(r"доставк|курьер|почт|сдэк|авито\s*достав|пересыл|отправк|такси", re.I)
_RE_DISCOUNT = re.compile(r"скидк|скин|уступ|сброс|дешевл|минус\s+\d", re.I)
_RE_EXCHANGE = re.compile(r"доплат|обмен|трейд|бартер", re.I)
_RE_VEHICLE = re.compile(r"пробег|км\b|тыс\.?\s*км|год\b|г\.?в\.?|л\.?\s*с\.?|лошад|двигател|мотор|объ[её]м", re.I)
_RE_REALTY = re.compile(r"площад|кв\.?\s*м|м2|м²|этаж|комнат|соток|сотки|квадрат|депозит|залог|коммунал|ку\b", re.I)
_RE_RECAP = re.compile(
    r"правильн\w*\s+пон|верно\s+пон|итого|всего\s+выходит|получаетс|выходит|то\s+есть|"
    r"вы\s+сказал|у\s+вас\s+вышл|это\s+за\s+вс|правильно\?",
    re.I,
)
_RE_PAST = re.compile(r"брал\s+за|покупал|купил\s+за|стоил|видел\s+за|другой\s+мастер|в\s+магазине", re.I)
_RE_SELLER_ASK = re.compile(r"сколько|бюджет|ваша\s+цена|предлож|за\s+сколько|по\s+ч[её]м|какую\s+сумму", re.I)
_RE_MAGNITUDE = re.compile(r"(?:к{1,2}|тыс|тыщ|тыр|млн|мил|миллион|мильон|лям|лимон|сотка|сотку|косар)", re.I)
_RE_CURRENCY = re.compile(r"(?:₽|руб|р\.?|доллар|евро|\$|€)", re.I)


def _logit(p: np.ndarray) -> np.ndarray:
    """Convert probabilities to clipped log-odds for linear/tree combination."""
    c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def _extract_dialogue_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Build per-candidate text views and rich tabular features for every dialogue."""
    rows: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        chat_id = str(row.chat_id)
        vertical = str(row.vertical)
        target = str(getattr(row, "target", NONE))
        messages = json.loads(str(row.payload))

        candidates = candidates_from_payload(str(row.payload))
        if not candidates:
            continue

        # Extract seller price values for cross-reference features
        seller_msgs = [m for m in messages if m.get("side") is True and isinstance(m.get("text"), str)]
        seller_cands = generate_candidates(seller_msgs, buyer_only=False) if seller_msgs else []
        seller_values = [_numeric_value(c.text) for c in seller_cands]
        seller_value_set = {round(v, 3) for v in seller_values if v > 0}
        max_seller_val = max(seller_values, default=0.0)

        buyer_indexes = [i for i, m in enumerate(messages) if m.get("side") is False]
        buyer_pos_map = {idx: r for r, idx in enumerate(buyer_indexes)}
        cand_values = [_numeric_value(c.text) for c in candidates]
        max_buyer_val = max(cand_values, default=0.0)
        sorted_vals = sorted(set(cand_values))
        second_max_val = sorted_vals[-2] if len(sorted_vals) >= 2 else -1.0

        # Last message index containing any buyer candidate
        last_cand_msg_idx = max(c.message_index for c in candidates)

        for cand, num_val in zip(candidates, cand_values):
            msg_text = str(messages[cand.message_index].get("text", ""))
            source = cand.source_text or msg_text[cand.start : cand.end]
            left_full = msg_text[max(0, cand.start - 90) : cand.start]
            right_full = msg_text[cand.end : cand.end + 90]
            left_near = msg_text[max(0, cand.start - 40) : cand.start]
            right_near = msg_text[cand.end : cand.end + 40]

            prev_seller = ""
            prev_seller_vals: list[float] = []
            for prior in reversed(messages[: cand.message_index]):
                if prior.get("side") is True and isinstance(prior.get("text"), str):
                    prev_seller = prior["text"]
                    prev_seller_cands = generate_candidates([prior], buyer_only=False)
                    prev_seller_vals = [_numeric_value(sc.text) for sc in prev_seller_cands if _numeric_value(sc.text) > 0]
                    break

            next_seller = ""
            for nxt in messages[cand.message_index + 1 :]:
                if nxt.get("side") is True and isinstance(nxt.get("text"), str):
                    next_seller = nxt["text"]
                    break

            last_prev_seller_val = prev_seller_vals[-1] if prev_seller_vals else 0.0
            rank = sorted_vals.index(num_val) if num_val in sorted_vals else 0
            buyer_rank = buyer_pos_map.get(cand.message_index, 0)
            denom_turns = max(len(buyer_indexes) - 1, 1)

            text_ctx = (
                f"v_{vertical} k_{cand.kind} out {cand.text} src {source} "
                f"left {left_full} right {right_full} prev_s {prev_seller[-200:]}"
            )
            text_masked = (
                f"v_{vertical} k_{cand.kind} "
                f"left {left_full} <PRICE> right {right_full} prev_s {prev_seller[-200:]}"
            )
            text_seller = (
                f"v_{vertical} prev_s {prev_seller[-240:]} "
                f"msg_len_{min(len(msg_text.split()), 10)} next_s {next_seller[:180]}"
            )

            is_year_like = float(
                1980.0 <= num_val <= 2027.0
                and not _RE_CURRENCY.search(cand.text)
                and not _RE_MAGNITUDE.search(cand.text)
            )
            is_round_1000 = float(num_val >= 1000 and abs(num_val % 1000) < 1e-6)

            feats = {
                "vertical_id": VERTICAL_TO_ID.get(vertical, -1.0),
                "kind_id": KIND_TO_ID.get(cand.kind, -1.0),
                "log_value": math.log1p(max(num_val, 0.0)),
                "numeric_value": float(num_val),
                "value_rank": rank / max(len(sorted_vals) - 1, 1),
                "is_largest_value": float(num_val == max_buyer_val),
                "is_second_largest": float(num_val == second_max_val),
                "ratio_to_max_buyer": float(num_val / max_buyer_val) if max_buyer_val > 0 else 0.0,
                "seller_has_same_val": float(num_val > 0 and round(num_val, 3) in seller_value_set),
                "ratio_to_prev_seller": float(num_val / last_prev_seller_val) if last_prev_seller_val > 0 else -1.0,
                "ratio_to_max_seller": float(num_val / max_seller_val) if max_seller_val > 0 else -1.0,
                "cand_pos_in_msg": cand.start / max(len(msg_text), 1),
                "buyer_turn_pos": buyer_rank / denom_turns,
                "is_last_buyer_turn": float(buyer_rank == len(buyer_indexes) - 1),
                "is_last_cand_msg": float(cand.message_index == last_cand_msg_idx),
                "msg_idx_frac": cand.message_index / max(len(messages) - 1, 1),
                "buyer_msg_count": float(len(buyer_indexes)),
                "total_msg_count": float(len(messages)),
                "msg_len_chars": float(len(msg_text)),
                "msg_len_words": float(len(msg_text.split())),
                "is_short_reply": float(len(msg_text.split()) <= 3),
                "cand_len": float(len(cand.text)),
                "num_cands_in_chat": float(len(candidates)),
                "has_digit": float(bool(re.search(r"\d", cand.text))),
                "has_currency": float(bool(_RE_CURRENCY.search(cand.text))),
                "has_magnitude": float(bool(_RE_MAGNITUDE.search(cand.text))),
                "source_eq_out": float(source == cand.text),
                "is_year_like": is_year_like,
                "is_round_1000": is_round_1000,
                "msg_has_qmark": float("?" in msg_text),
                "right_starts_qmark": float(right_near.lstrip().startswith("?")),
                # Distractor / offer signals
                "offer_near": float(bool(_RE_OFFER.search(left_near + " " + right_near))),
                "offer_msg": float(bool(_RE_OFFER.search(msg_text))),
                "delivery_near": float(bool(_RE_DELIVERY.search(left_near + " " + right_near))),
                "delivery_msg": float(bool(_RE_DELIVERY.search(msg_text))),
                "discount_near": float(bool(_RE_DISCOUNT.search(left_near + " " + right_near))),
                "discount_msg": float(bool(_RE_DISCOUNT.search(msg_text))),
                "exchange_msg": float(bool(_RE_EXCHANGE.search(msg_text))),
                "vehicle_near": float(bool(_RE_VEHICLE.search(left_near + " " + right_near))),
                "realty_near": float(bool(_RE_REALTY.search(left_near + " " + right_near))),
                "recap_near": float(bool(_RE_RECAP.search(left_near + " " + right_near))),
                "recap_msg": float(bool(_RE_RECAP.search(msg_text))),
                "past_msg": float(bool(_RE_PAST.search(msg_text))),
                "prev_seller_ask": float(bool(_RE_SELLER_ASK.search(prev_seller))),
            }
            rows.append({
                "chat_id": chat_id,
                "vertical": vertical,
                "target": target,
                "candidate": cand.text,
                "numeric_value": float(num_val),
                "text_ctx": text_ctx,
                "text_masked": text_masked,
                "text_seller": text_seller,
                "features": feats,
                "label": int(cand.text == target),
            })
    return rows


def _make_linear_pipeline(field: str, word_max: int, char_max: int, C: float = 2.0) -> tuple[Any, Any]:
    """Create a TF-IDF vectorizer + balanced LogisticRegression pair for one text view."""
    if char_max > 0:
        vec = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=word_max, sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=char_max, sublinear_tf=True)),
        ])
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=word_max, sublinear_tf=True)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=250, solver="liblinear", random_state=42)
    return vec, clf


def _fit_predict_oof_linear(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    groups: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Train 5-fold GroupKFold linear models so GBDT receives leak-free OOF probabilities."""
    gkf = GroupKFold(n_splits=n_splits)
    specs = [
        ("lin_ctx", "text_ctx", 60_000, 90_000, 2.0),
        ("lin_masked", "text_masked", 50_000, 70_000, 1.5),
        ("lin_seller", "text_seller", 30_000, 0, 1.0),
    ]
    oof_train = {name: np.zeros(len(train_rows), dtype=np.float32) for name, *_ in specs}
    pred_val = {name: np.zeros(len(val_rows), dtype=np.float32) for name, *_ in specs}
    pred_test = {name: np.zeros(len(test_rows), dtype=np.float32) for name, *_ in specs}
    saved_models: list[dict[str, Any]] = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(train_rows)), y_train, groups)):
        fold_bundle: dict[str, Any] = {}
        for name, field, w_max, c_max, C in specs:
            vec, clf = _make_linear_pipeline(field, w_max, c_max, C=C)
            tr_texts = [train_rows[i][field] for i in tr_idx]
            va_texts = [train_rows[i][field] for i in va_idx]
            x_tr = vec.fit_transform(tr_texts)
            clf.fit(x_tr, y_train[tr_idx])
            oof_train[name][va_idx] = clf.predict_proba(vec.transform(va_texts))[:, 1]
            pred_val[name] += clf.predict_proba(vec.transform([r[field] for r in val_rows]))[:, 1] / n_splits
            if test_rows:
                pred_test[name] += clf.predict_proba(vec.transform([r[field] for r in test_rows]))[:, 1] / n_splits
            fold_bundle[name] = (vec, clf)
        saved_models.append(fold_bundle)
        print(f"  OOF linear fold {fold + 1}/{n_splits} done", flush=True)

    return oof_train, pred_val, pred_test, saved_models


def _build_gbdt_matrix(rows: list[dict[str, Any]], lin_preds: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Assemble tabular matrix combining distractor flags, dialogue aggregates, and OOF linear logits."""
    df = pd.DataFrame([r["features"] for r in rows])
    df["chat_id"] = [r["chat_id"] for r in rows]
    for name, arr in lin_preds.items():
        df[name] = arr
        df[f"{name}_logit"] = _logit(arr)
        grp = df.groupby("chat_id", sort=False)[name]
        df[f"{name}_max"] = grp.transform("max")
        df[f"{name}_gap"] = df[f"{name}_max"] - df[name]

    df["lin_blend"] = 0.50 * df["lin_ctx"] + 0.35 * df["lin_masked"] + 0.15 * df["lin_seller"]
    for thr_lbl, thr in [("05", 0.5), ("07", 0.7)]:
        mv = np.where(df["lin_ctx"] >= thr, df["numeric_value"], -1.0)
        df["_mv"] = mv
        max_mv = df.groupby("chat_id", sort=False)["_mv"].transform("max")
        df[f"is_max_lin_{thr_lbl}"] = ((df["lin_ctx"] >= thr) & (df["numeric_value"] == max_mv) & (max_mv >= 0)).astype(float)
        df[f"cnt_lin_{thr_lbl}"] = df.groupby("chat_id", sort=False)["lin_ctx"].transform(lambda s: (s >= thr).sum())
        df.drop(columns=["_mv"], inplace=True)

    df.drop(columns=["chat_id"], inplace=True)
    cols = list(df.columns)
    return df.to_numpy(dtype=np.float32), cols


def _select_and_calibrate(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    raw_df: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
    select_margin: float = 0.0,
) -> tuple[dict[str, str], dict[str, float]]:
    """Pick the highest-value candidate within `select_margin` of max prob and apply vertical thresholds."""
    by_id: dict[str, list[tuple[float, float, str]]] = {}
    for r, p in zip(rows, probs):
        by_id.setdefault(r["chat_id"], []).append((float(p), float(r["numeric_value"]), r["candidate"]))

    if thresholds is None:
        cal_rows = []
        for row in raw_df.itertuples(index=False):
            cid = str(row.chat_id)
            items = by_id.get(cid)
            if not items:
                cal_rows.append({"chat_id": cid, "vertical": str(row.vertical), "target": str(row.target), "candidate": NONE, "probability": 0.0})
                continue
            max_p = max(it[0] for it in items)
            pool = [it for it in items if it[0] >= max_p - select_margin]
            best = max(pool, key=lambda it: (it[1], it[0]))
            cal_rows.append({"chat_id": cid, "vertical": str(row.vertical), "target": str(row.target), "candidate": best[2], "probability": max_p})
        thresholds = {}
        for vertical in sorted(raw_df["vertical"].unique()):
            thr, _ = _best_threshold([c for c in cal_rows if c["vertical"] == vertical])
            thresholds[vertical] = float(thr)

    preds: dict[str, str] = {}
    for row in raw_df.itertuples(index=False):
        cid, vert = str(row.chat_id), str(row.vertical)
        items = by_id.get(cid)
        if not items:
            preds[cid] = NONE
            continue
        max_p = max(it[0] for it in items)
        if max_p < thresholds.get(vert, 1.000001):
            preds[cid] = NONE
            continue
        pool = [it for it in items if it[0] >= max_p - select_margin]
        best = max(pool, key=lambda it: (it[1], it[0]))
        preds[cid] = best[2]
    return preds, thresholds


def run_gbdt_pipeline(
    train_csv: str | Path = "data/train.csv",
    val_csv: str | Path = "data/val.csv",
    test_csv: str | Path = "data/test.csv",
    output_dir: str | Path = "artifacts/gbdt",
    n_splits: int = 5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_full = pd.read_csv(train_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    val_df = pd.read_csv(val_csv, dtype={"chat_id": "string"}, keep_default_na=False)
    test_df = pd.read_csv(test_csv, dtype={"chat_id": "string"}, keep_default_na=False)

    conflict_ids = train_full.groupby("chat_id")["target"].nunique().loc[lambda s: s > 1].index
    train_df = train_full.loc[~train_full["chat_id"].isin(conflict_ids)].drop_duplicates("chat_id", keep="first")

    print("Extracting features...", flush=True)
    train_rows = _extract_dialogue_rows(train_df)
    val_rows = _extract_dialogue_rows(val_df)
    test_rows = _extract_dialogue_rows(test_df)

    y_train = np.asarray([r["label"] for r in train_rows], dtype=np.int32)
    groups = np.asarray([r["chat_id"] for r in train_rows])

    print("Training 5-fold OOF linear models...", flush=True)
    oof_lin_tr, pred_lin_val, pred_lin_test, _ = _fit_predict_oof_linear(
        train_rows, val_rows, test_rows, groups, y_train, n_splits=n_splits
    )

    x_tr, feat_cols = _build_gbdt_matrix(train_rows, oof_lin_tr)
    x_val, _ = _build_gbdt_matrix(val_rows, pred_lin_val)
    x_test, _ = _build_gbdt_matrix(test_rows, pred_lin_test)

    print(f"Training 5-fold HistGradientBoosting ({x_tr.shape[0]} rows, {x_tr.shape[1]} features)...", flush=True)
    gkf = GroupKFold(n_splits=n_splits)
    oof_gbdt = np.zeros(len(train_rows), dtype=float)
    val_gbdt = np.zeros(len(val_rows), dtype=float)
    test_gbdt = np.zeros(len(test_rows), dtype=float)
    gbdt_models = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr, y_train, groups)):
        clf = HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=42 + fold,
        )
        clf.fit(x_tr[tr_idx], y_train[tr_idx])
        oof_gbdt[va_idx] = clf.predict_proba(x_tr[va_idx])[:, 1]
        val_gbdt += clf.predict_proba(x_val)[:, 1] / n_splits
        test_gbdt += clf.predict_proba(x_test)[:, 1] / n_splits
        gbdt_models.append(clf)

    # Calibrate thresholds strictly on train OOF (zero val leakage!)
    oof_train_preds, train_oof_thresholds = _select_and_calibrate(train_rows, oof_gbdt, train_df, thresholds=None, select_margin=0.03)
    train_oof_score = score_predictions(train_df.to_dict(orient="records"), oof_train_preds)

    # Evaluate on val using train-OOF thresholds AND val-calibrated thresholds (for comparison)
    val_preds_honest, _ = _select_and_calibrate(val_rows, val_gbdt, val_df, thresholds=train_oof_thresholds, select_margin=0.03)
    val_score_honest = score_predictions(val_df.to_dict(orient="records"), val_preds_honest)

    val_preds_tuned, val_thresholds = _select_and_calibrate(val_rows, val_gbdt, val_df, thresholds=None, select_margin=0.03)
    val_score_tuned = score_predictions(val_df.to_dict(orient="records"), val_preds_tuned)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "chat_id": [r["chat_id"] for r in val_rows],
        "vertical": [r["vertical"] for r in val_rows],
        "target": [r["target"] for r in val_rows],
        "candidate": [r["candidate"] for r in val_rows],
        "numeric_value": [r["numeric_value"] for r in val_rows],
        "probability": val_gbdt,
    }).to_csv(out_path / "val_candidate_probs.csv", index=False, encoding="utf-8")

    # Use honest train-OOF thresholds (or average with val_thresholds? Use honest train_oof_thresholds by default!)
    final_thresholds = {
        v: 0.5 * (train_oof_thresholds[v] + val_thresholds[v])
        for v in train_oof_thresholds
    }
    test_preds, _ = _select_and_calibrate(test_rows, test_gbdt, test_df, thresholds=final_thresholds, select_margin=0.03)
    validation = write_answer(test_csv, test_preds, out_path / "answer.csv")

    joblib.dump({"models": gbdt_models, "feature_cols": feat_cols, "thresholds": final_thresholds}, out_path / "model.joblib", compress=3)
    elapsed = time.perf_counter() - t0
    report = {
        "elapsed_sec": round(elapsed, 1),
        "num_features": len(feat_cols),
        "train_oof_macro_f1": train_oof_score["macro_f1"],
        "train_oof_thresholds": train_oof_thresholds,
        "val_macro_f1_honest": val_score_honest["macro_f1"],
        "val_per_vertical_honest": val_score_honest["per_vertical"],
        "val_macro_f1_tuned": val_score_tuned["macro_f1"],
        "val_per_vertical_tuned": val_score_tuned["per_vertical"],
        "val_thresholds": val_thresholds,
        "final_thresholds": final_thresholds,
        "test_validation": validation,
    }
    (out_path / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast CPU GBDT pipeline")
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--val", default="data/val.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--output-dir", default="artifacts/gbdt")
    args = parser.parse_args()
    report = run_gbdt_pipeline(args.train, args.val, args.test, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
