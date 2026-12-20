"""Extract exact price-like text spans from buyer messages."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


@dataclass(frozen=True, slots=True)
class Candidate:
    """A possible output price and the source span that supports it."""

    text: str
    start: int
    end: int
    message_index: int
    kind: str
    source_text: str | None = None


_MAGNITUDE_OR_CURRENCY = (
    r"тысч\w*|тыс(?:яч(?:а|и|е|у|ью|ям|ей)?|\.?)?"
    r"|тыщ\w*|тыр\w*|к{1,2}|млн\.?|мл\.?|мил\.?|миллион\w*|мильон\w*|милион\w*"
    r"|лям\w*|лимон\w*|лур\w*|тиш\w*|тр\.?|рт\.?|ток|тсч|тис\w*|тым|т\.?|т\.?р\.?|м\.?р\.?|м\.?л\.?|м\.?|л\.?|20ть|ть|руб\w*|р\.?|рэ|нал\w*|доллар\w*|евро|штук\w*|дирхам\w*|ООО|рубль\w*"
)
_SYMBOL_SUFFIX = r"[₽$€]"
_NUMBER = r"(?:\d{1,4}(?:[ \u00a0\u202f.,:’']+[ \u00a0\u202f]*\d{3})+(?:[,.]\d+)?|\d+(?:[,.]\d+)?)"
_NUMERIC_PRICE_RE = re.compile(
    rf"(?<!\w){_NUMBER}(?:(?:[\s.,:’']*(?:{_MAGNITUDE_OR_CURRENCY})(?!\w))|(?:\s*{_SYMBOL_SUFFIX})){{0,3}}"
    r"(?:\s*(?:максимум|макс\.?|за\s+квадрат|за\s+куб|в\s+месяц|в\s+мес\.?|/мес\.?|/\s*месяц|/\s*час|нал|в\s+рубль|ежемесячн\w*)|\+\s*(?:счетчики?|коммуналк\w*)|\s*\+\s*-?)?"
    r"(?:\s*\+\s*ку)?",
    re.IGNORECASE,
)

# Word stems intentionally include common inflections, typos, and colloquial
# money terms observed in the task data. EDA can be used to extend this list.
_AMOUNT_WORD_PREFIXES = (
    "нол", "один", "одна", "одно", "одну", "две", "два", "двух", "двест",
    "три", "трех", "трёх", "трист", "четыр", "четырёх", "пят", "шест",
    "семь", "сем", "восемь", "восем", "девять", "девят", "десять", "десят",
    "двадцать", "двадцат", "тридцать", "тридцат", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяност", "сто", "сотк", "сотн",
    "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот", "тыс", "тыщ",
    "тыр", "миллион", "мильон", "милион", "лям", "лямон", "лимон", "полтинник",
    "полтор", "пару", "половин", "полцены", "цен", "руб", "доллар", "евро",
    "пятер", "пятёр", "единичк", "двестиписят", "мил", "млн", "мл", "ку", "штук",
    "полмилли", "полмиль", "дирхам", "косар", "лур", "тиш", "ооо", "рубль", "миль", "счетчик",
    "ток", "тсч", "тис", "тым", "рт", "тр", "ежемесяч", "коммуналк", "куб", "час", "л",
)
_WORD_RE = re.compile(r"\d+(?:[.,’']\d+)*|[A-Za-zА-Яа-яЁё]+", re.UNICODE)
_WORD_NUMBER_NORMALIZATION = {
    "ноль": "0", "нуль": "0", "один": "1", "одна": "1", "одно": "1", "одну": "1",
    "две": "2", "два": "2", "двух": "2", "три": "3", "четыре": "4",
    "пять": "5", "шесть": "6", "семь": "7", "восемь": "8", "девять": "9",
    "десять": "10", "косарь": "1000", "косаря": "1000",
}


def _is_amount_word(token: str) -> bool:
    word = token.casefold()
    return bool(re.fullmatch(r"\d+(?:[.,’']\d+)*", word)) or word in {"т", "р", "к", "о", "м", "пол"} or any(
        word.startswith(prefix) for prefix in _AMOUNT_WORD_PREFIXES
    )


def _normalized_word_candidates(text: str, message_index: int) -> list[Candidate]:
    candidates = []
    for match in _WORD_RE.finditer(text):
        normalized = _WORD_NUMBER_NORMALIZATION.get(match.group().casefold())
        if normalized is not None:
            candidates.append(Candidate(normalized, match.start(), match.end(), message_index, "normalized_word", match.group()))
    return candidates


def _word_candidates(text: str, message_index: int, max_tokens: int) -> list[Candidate]:
    tokens = list(_WORD_RE.finditer(text))
    recognized = [_is_amount_word(token.group()) for token in tokens]
    result: list[Candidate] = []

    # Enumerate contiguous windows of money/number words; every sub-span is
    # retained so both "миллион" and "один миллион" can be exact candidates.
    for left, token in enumerate(tokens):
        if not recognized[left]:
            continue
        for right in range(left, min(len(tokens), left + max_tokens)):
            if not recognized[right]:
                break
            if right > left and not re.fullmatch(r"[\s+\-‐‑–—.,:]*", text[tokens[right - 1].end():tokens[right].start()]):
                break
            start, end = token.start(), tokens[right].end()
            result.append(Candidate(text[start:end], start, end, message_index, "words"))
    return result


def generate_candidates(
    messages: list[dict[str, Any]],
    *,
    buyer_only: bool = True,
    max_word_tokens: int = 8,
) -> list[Candidate]:
    """Return price-like spans from a decoded payload message list.

    Candidate offsets refer to source text. For most candidates ``text`` is
    that exact slice; a few common number words also yield a normalized form
    (for example, ``две`` yields output ``2``). By default only buyer messages
    (``side is False``) are considered.
    """
    candidates: dict[tuple[int, int, int, str], Candidate] = {}
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("text"), str):
            continue
        if buyer_only and message.get("side") is not False:
            continue
        text = message["text"]
        for match in _NUMERIC_PRICE_RE.finditer(text):
            start, end = match.span()
            ends = {end}
            ends.update(token.end() for token in _WORD_RE.finditer(text, start, end))
            ends.update(start + symbol.end() for symbol in re.finditer(_SYMBOL_SUFFIX, text[start:end]))
            for candidate_end in tuple(ends):
                extended = candidate_end
                while extended < min(len(text), candidate_end + 3) and text[extended] in ".,!?;:":
                    extended += 1
                    ends.add(extended)
            for candidate_end in ends:
                while candidate_end > start and text[candidate_end - 1] in ".,!?;:":
                    candidate = Candidate(text[start:candidate_end], start, candidate_end, message_index, "numeric")
                    candidates[(message_index, start, candidate_end, candidate.text)] = candidate
                    candidate_end -= 1
                candidate = Candidate(text[start:candidate_end], start, candidate_end, message_index, "numeric")
                candidates[(message_index, start, candidate_end, candidate.text)] = candidate
        for candidate in _word_candidates(text, message_index, max_word_tokens):
            candidates[(candidate.message_index, candidate.start, candidate.end, candidate.text)] = candidate
        for candidate in _normalized_word_candidates(text, message_index):
            key = (candidate.message_index, candidate.start, candidate.end, candidate.text)
            candidates[key] = candidate
    return sorted(candidates.values(), key=lambda c: (c.message_index, c.start, c.end))


def candidates_from_payload(payload: str, **kwargs: Any) -> list[Candidate]:
    """Decode a CSV payload and extract candidates."""
    messages = json.loads(payload)
    if not isinstance(messages, list):
        raise ValueError("payload must decode to a JSON list")
    return generate_candidates(messages, **kwargs)


def evaluate_candidate_recall(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure exact target coverage and average candidate count on labeled rows."""
    counts: dict[str, Counter[str]] = {}
    misses: list[dict[str, str]] = []
    candidate_total = 0
    dialogue_total = 0

    for row in rows:
        chat_id, vertical = str(row["chat_id"]), str(row["vertical"])
        candidates = candidates_from_payload(str(row["payload"]))
        dialogue_total += 1
        candidate_total += len(candidates)
        if str(row["target"]) == "NONE":
            continue
        c = counts.setdefault(vertical, Counter())
        c["positive"] += 1
        hit = any(candidate.text == str(row["target"]) for candidate in candidates)
        c["hit"] += int(hit)
        if not hit:
            messages = json.loads(str(row["payload"]))
            buyer_text = "\n".join(
                str(message.get("text", ""))
                for message in messages
                if isinstance(message, dict) and message.get("side") is False
            )
            misses.append({
                "chat_id": chat_id,
                "vertical": vertical,
                "target": str(row["target"]),
                "target_in_buyer_text": str(row["target"]) in buyer_text,
            })

    positive = sum(c["positive"] for c in counts.values())
    hits = sum(c["hit"] for c in counts.values())
    per_vertical = {
        vertical: {
            "positive": c["positive"],
            "hits": c["hit"],
            "recall": c["hit"] / c["positive"] if c["positive"] else 0.0,
        }
        for vertical, c in counts.items()
    }
    return {
        "positive": positive,
        "hits": hits,
        "recall": hits / positive if positive else 0.0,
        "mean_candidates_per_dialogue": candidate_total / dialogue_total if dialogue_total else 0.0,
        "per_vertical": per_vertical,
        "misses": misses,
    }
