"""Schedule and evidence validation for a shared dog's Douyin leisure."""

import hashlib
import json
import math
import random
from datetime import datetime
from typing import NamedTuple

from .life_engine import UNPLANNED_LEISURE_ACTIVITIES


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")
    ).hexdigest()


class BrowseSession(NamedTuple):
    session_id: str
    deadline: float
    soft_limit: int
    hard_limit: int


def _is_unplanned(slot: dict) -> bool:
    return (
        slot.get("kind") == "idle"
        and slot.get("activity") in UNPLANNED_LEISURE_ACTIVITIES
        and not any(slot.get(key) for key in ("role", "activity_id", "event_id", "appointment_id"))
    )


def plan_browse_windows(schedule: dict, rng: random.Random) -> dict:
    slots = [(s["start"] * 60, s["end"] * 60) for s in schedule["slots"] if _is_unplanned(s)]
    windows = []
    for start, end in sorted(rng.sample(slots, min(3, len(slots)))):
        duration = min(7200, round((end - start) * rng.uniform(0.30, 0.40)))
        offset = rng.randrange((end - start - duration) // 60 + 1) * 60
        start += offset
        soft_target = rng.choice((6, 7))
        windows.append({
            "start": start,
            "end": start + duration,
            "soft_limit": max(1, (duration * soft_target + 3600) // 7200),
            "hard_limit": max(1, (duration * 10 + 3600) // 7200),
        })
    return {"date": schedule["date"], "windows": windows}


def scheduled_browse_window(schedule: dict, plan: dict, now: datetime) -> dict | None:
    if schedule["date"] != now.date().isoformat() or plan["date"] != schedule["date"]:
        return None
    seconds = now.hour * 3600 + now.minute * 60 + now.second
    for window in plan["windows"]:
        if window["start"] <= seconds < window["end"] and any(
            _is_unplanned(slot)
            and slot["start"] * 60 <= window["start"] < window["end"] <= slot["end"] * 60
            for slot in schedule["slots"]
        ):
            return window
    return None


def next_review(value, now: float) -> float | None:
    """Convert a model-chosen revisit to a wall clock value."""
    if value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("A revisit must be a positive number of minutes or null")
    at = now + value * 60
    if not math.isfinite(at):
        raise ValueError("Revisit timestamp is not finite")
    return at


def pending_shares(context: dict, prior: dict) -> list[dict]:
    sent_nudges = set(prior.get("nudged_share_ids", ()))
    semantic_ack = prior.get("acknowledged", {})
    responses = {item["id"]: item for item in context["responses"]}
    pending = []
    for share in context["shares"]:
        source_id = share["id"]
        if source_id in sent_nudges or source_id in semantic_ack:
            continue
        if any(
            response["platform"] == "douyin"
            and response.get("reply_to") in share["remote_ids"]
            and response["sent_at"] >= share["sent_at"]
            for response in responses.values()
        ):
            continue
        pending.append(share)
    return pending


def validate_nudge(decision: dict, shares: list[dict], responses: list[dict], now: float):
    if not isinstance(decision, dict) or set(decision) != {
        "acknowledged", "nudge_share_ids", "revisit_minutes"
    }:
        raise ValueError("Invalid Douyin nudge decision")
    works = {item["id"]: item for item in shares}
    replies = {item["id"]: item for item in responses}
    acknowledgements = {}
    if not isinstance(decision["acknowledged"], list):
        raise ValueError("Acknowledgements must be a list")
    for item in decision["acknowledged"]:
        if not isinstance(item, dict) or set(item) != {"share_id", "response_id", "excerpt"}:
            raise ValueError("Invalid Douyin response attribution")
        sid, rid, excerpt = item["share_id"], item["response_id"], item["excerpt"]
        if (
            sid not in works or rid not in replies or sid in acknowledgements
            or not isinstance(excerpt, str) or not excerpt.strip()
            or excerpt not in replies[rid]["text"] or replies[rid]["sent_at"] < works[sid]["sent_at"]
        ):
            raise ValueError("Acknowledgement lacks a matching source and time")
        acknowledgements[sid] = rid
    targets = decision["nudge_share_ids"]
    if (
        not isinstance(targets, list)
        or any(not isinstance(sid, str) or sid not in works or sid in acknowledgements for sid in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Nudge targets must be distinct unanswered shares")
    return acknowledgements, targets, next_review(decision["revisit_minutes"], now)


def held_decision(state: dict, signature: str, now: float) -> bool:
    if state.get("signature") != signature:
        return False
    at = state.get("revisit_at")
    return at is None or now < at
