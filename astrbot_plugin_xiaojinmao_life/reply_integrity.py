"""Small, source-scoped dialogue and response coverage contracts."""

from __future__ import annotations

import re
from datetime import datetime


_TIMESTAMP_MARKER = (
    r"\[(?:\d{4}-)?\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?\]"
)
_SHORT_TIMESTAMP_PREFIX = r"\[(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d{1,6})?)?\]"
_DELIVERY_TIMESTAMP = re.compile(
    rf"^[ \t]*(?:(?:{_TIMESTAMP_MARKER}|{_SHORT_TIMESTAMP_PREFIX})[ \t]*)+|{_TIMESTAMP_MARKER}",
    re.MULTILINE,
)


def strip_delivery_timestamps(text: str) -> str:
    """Remove dated log markers and short clock markers at the start of a line."""
    return _DELIVERY_TIMESTAMP.sub("", str(text or ""))


_INCOMPLETE_ENDING = re.compile(
    r"(?:你(?:们)?(?:有没有想过|有没有发现|知不知道|猜猜看)"
    r"|(?:我|小狗)想说的是|(?:原因|问题)是|之所以)[，、：:。… ]*$"
)
_TODAY_AFTERNOON_PAST = re.compile(
    r"(?:^|[，。！？!?\n])\s*(?:我|小狗|狗)?(?:今天)?(?:下午|傍晚|晚上)"
    r"\s*(?:刚才|刚刚|才|就)?(?:刷到|看到|看见|收到|遇到|发现|听到)"
)
_MORNING_DINNER_CHECK = re.compile(r"^(?:姐姐|老大)?[，, ]*吃晚饭了[吗嘛][？? ]*$")


def incomplete_reply_reason(text: str, response=None) -> str:
    """Use native provider stop information and strong incomplete-clause cues."""
    raw = getattr(response, "raw_completion", None)
    choices = getattr(raw, "choices", None)
    finish = getattr(choices[0], "finish_reason", None) if choices else None
    if finish in {"length", "max_tokens"} or getattr(raw, "stop_reason", None) == "max_tokens":
        return "provider_output_limit"
    if _INCOMPLETE_ENDING.search(text.strip()):
        return "unfinished_sentence"
    return ""


def proactive_time_reason(text: str, now: datetime) -> str:
    """Reject completed same-day claims about a time period that has yet to start."""
    if now.hour < 12 and (
        _TODAY_AFTERNOON_PAST.search(text) or
        any(_MORNING_DINNER_CHECK.fullmatch(line.strip()) for line in text.splitlines())
    ):
        return "future_period_reported_as_current"
    return ""


def input_key(timestamp: float) -> str:
    return "input:" + repr(float(timestamp))


def recent_dialogue(
    timeline,
    *,
    now,
    exclude_ids=(),
    max_turns=30,
    max_chars=9000,
    include_source_ids=False,
):
    excluded = set(map(str, exclude_ids))
    selected = []
    budget = max_chars
    ordered = sorted(
        timeline or [], key=lambda x: float(x.get("original_time", 0) or 0)
    )
    for item in reversed(ordered):
        at = float(item.get("original_time", 0) or 0)
        if not 0 <= now - at <= 6 * 3600 or str(item.get("message_id", "")) in excluded:
            continue
        role = {"counterpart": "user", "dog": "assistant"}.get(item.get("role"))
        text = str(item.get("text", "") or "").strip()
        if role == "assistant":
            text = strip_delivery_timestamps(text).strip()
        if not role or not text:
            continue
        text = f"[{datetime.fromtimestamp(at):%m-%d %H:%M:%S}] " + text[:650]
        if len(text) > budget:
            break
        entry = {"role": role, "content": text}
        if include_source_ids:
            entry["source_message_id"] = str(item.get("message_id", ""))
        selected.append(entry)
        budget -= len(text)
        if len(selected) >= max_turns:
            break
    return list(reversed(selected))


def coverage_inputs(records, *, message_ids=(), timestamp=0):
    ids = set(map(str, message_ids))
    selected = []
    for item in records or []:
        if item.get("reply_state") == "answered":
            continue
        source_ids = set(map(str, item.get("source_message_ids", [])))
        if not (source_ids & ids or float(item.get("ts", 0)) == float(timestamp)):
            continue
        selected.append(
            {
                "input_id": input_key(item["ts"]),
                "ts": float(item["ts"]),
                "text": str(item.get("text", ""))[:600],
                "message_ids": sorted(source_ids),
            }
        )
    return selected[-12:]
