"""Optional AstrBot core helpers for the relay plugin.

On the author's AstrBot these helpers live in ``astrbot.core.utils``
(custom core modules). On stock AstrBot they do not exist, so this module
falls back to local implementations and the plugin still loads.

Fallback behaviour (stock AstrBot):
- Attention: identical logic (pure math); nothing degrades.
- Turn coordinator: input items are read from the event extras when present,
  otherwise rebuilt from the message itself; sequence stays 0, so staleness
  checks never fire and no input is ever claimed by another subsystem.
  Replies are no longer deduplicated across subsystems.
- Reliable delivery: receipts are never recorded, so ``get`` always returns
  ``None``. Photo actions that require an exact delivery receipt are refused
  (fail-closed); planning deadlines are recorded nowhere.
"""

from __future__ import annotations

import asyncio
import math
import random

from astrbot.api import logger

try:
    from astrbot.core.utils.xiaojinmao_attention import (
        attention_decision,
        evolve_attention,
        received_time,
        wake_attention,
    )
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] xiaojinmao_attention not found; using built-in fallback")

    def wake_attention(now, *, rng=random):
        # Log sampling allows both a sleepy minute and a genuinely restless half hour.
        duration = math.exp(rng.uniform(math.log(60), math.log(1800)))
        return {
            "awake_since": now,
            "awake_until": now + duration,
            "awake_limit": now + rng.uniform(1800, 2700),
            "attention": "neutral",
        }

    def attention_decision(value):
        if value is None or value == {}:
            return {}
        if not isinstance(value, dict):
            raise ValueError("attention must be an object")
        disposition = value.get("disposition")
        confidence = value.get("confidence")
        if disposition not in {"engaged", "settling", "neutral"}:
            raise ValueError("invalid attention disposition")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("attention confidence must be numeric")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("attention confidence is out of range")
        return dict(value) if confidence >= 0.8 else {}

    def received_time(envelope, now):
        times = []
        for item in envelope.get("items", []):
            value = item.get("received_at")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value) and 0 < value <= now:
                    times.append(value)
        return min(times, default=now)

    def evolve_attention(episode, decision, now, *, rng=random):
        """Adjust an admitted interaction, never wake a sleeping dog from old input."""
        if not decision:
            return
        disposition = decision["disposition"]
        episode["attention"] = disposition
        until = float(episode["awake_until"])
        limit = float(episode["awake_limit"])
        if disposition == "engaged":
            episode["awake_until"] = min(limit, max(until, now + rng.uniform(120, 480)))
        elif disposition == "settling":
            episode["awake_until"] = min(until, now + rng.uniform(30, 120))


try:
    from astrbot.core.utils.turn_coordinator import (
        TURN_INPUT_ITEMS_EXTRA,
        TURN_REPLAYED_ITEMS_EXTRA,
        TURN_SEQUENCE_EXTRA,
        TURN_SEQUENCE_START_EXTRA,
        acknowledge_through,
        begin_reply_work,
        claim_input_items,
        current_input_items,
        current_sequence,
        end_reply_work,
        has_active_reply,
        is_stale,
        source_message_id,
    )
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] turn_coordinator not found; using built-in fallback")

    TURN_COORDINATOR_VERSION = 2
    TURN_SEQUENCE_EXTRA = "_astrbot_turn_sequence"
    TURN_SEQUENCE_START_EXTRA = "_astrbot_turn_sequence_start"
    TURN_INPUT_ITEMS_EXTRA = "_astrbot_turn_input_items"
    TURN_REPLAYED_ITEMS_EXTRA = "_astrbot_turn_replayed_items"

    _REPLY_WORK = {}

    def current_sequence(umo):
        return 0

    def current_input_items(event):
        """Return only newly arrived input, never the rendered replay prefix."""
        items = event.get_extra(TURN_INPUT_ITEMS_EXTRA, None)
        if isinstance(items, list):
            return [dict(item) for item in items if isinstance(item, dict)]
        message = getattr(event, "message_obj", None)
        return [{
            "message_id": str(getattr(message, "message_id", "") or ""),
            "text": str(getattr(event, "message_str", "") or ""),
            "sequence": event.get_extra(TURN_SEQUENCE_EXTRA, 0),
        }]

    def source_message_id(event):
        """The latest original input owns an action, not the first merged message."""
        for item in reversed(current_input_items(event)):
            if item.get("message_id"):
                return str(item["message_id"])
        return ""

    def claim_input_items(umo, message_ids, *, owner):
        if not owner:
            raise ValueError("input custody requires an owner")
        return 0

    def acknowledge_through(umo, sequence):
        return None

    def is_stale(umo, sequence):
        """Whether newer user input arrived after the supplied event sequence."""
        return current_sequence(umo) > int(sequence or 0)

    def begin_reply_work(umo):
        task = asyncio.current_task()
        if task is not None:
            _REPLY_WORK[str(umo)] = task

    def end_reply_work(umo):
        if _REPLY_WORK.get(str(umo)) is asyncio.current_task():
            _REPLY_WORK.pop(str(umo), None)

    def has_active_reply(umo):
        task = _REPLY_WORK.get(str(umo))
        return task is not None and not task.done()


class _InMemoryDeliveryStore:
    """Delivery receipts kept only in memory; nothing is ever recorded."""

    def register_private_peer(self, peer_id, *, initialized=False):
        if not str(peer_id or "").strip():
            raise ValueError("private peer_id cannot be empty")

    def update_private_processing(self, peer_id, message_ids, phase, *, expected_at=None, detail=None):
        if phase not in {"received", "batched", "preparing", "queued_busy", "generating",
                         "generated", "waiting_send", "sent", "ignored", "cancelled", "failed"}:
            raise ValueError(f"unknown private processing phase: {phase}")
        return 0

    def overdue_private_processing(self, peer_ids, *, now=None):
        return []

    def private_recovery_cutover(self):
        return 0.0

    def get(self, delivery_id):
        return None

    def confirm_delivery_history(self, *, delivery_id, platform, target_id, payload_hash, remote_message_id, evidence=None):
        return None


try:
    from astrbot.core.utils.reliable_delivery import get_reliable_delivery_store
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] reliable_delivery not found; using in-memory fallback")
    _fallback_store = _InMemoryDeliveryStore()

    def get_reliable_delivery_store():
        return _fallback_store
