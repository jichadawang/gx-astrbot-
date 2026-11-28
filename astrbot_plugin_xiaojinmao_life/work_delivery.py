"""Receipt-only recovery for a Life work mention sent through OneBot."""

from __future__ import annotations

import asyncio
import json
import time

ACTION_PREFIX = "memory-work:"


async def qq_work_history(platform, peer_id: str, self_id: str) -> list[dict]:
    """Read one authenticated private window without sending or replaying anything."""
    account = await asyncio.wait_for(platform.bot.call_action("get_login_info"), timeout=6)
    if not isinstance(account, dict):
        raise ValueError("OneBot login identity is missing")
    data = account.get("data", account)
    if not isinstance(data, dict) or str(data.get("user_id")) != self_id:
        raise PermissionError("OneBot account differs from the bound dog identity")
    response = await asyncio.wait_for(
        platform.bot.call_action(
            "get_friend_msg_history", user_id=int(peer_id),
            message_seq=0, count=60, reverseOrder=True,
        ),
        timeout=8,
    )
    return platform._history_messages(response)


def match_work_receipt(row: dict, history: list[dict], baseline: dict) -> dict | None:
    """Accept a unique new self-sent payload in the exact OneBot conversation."""
    expected = json.loads(row["payload_json"])
    known = set(baseline["ids"])
    candidates = {}
    for item in history:
        remote = str(item.get("message_id") or "")
        sender = item.get("sender")
        sender_id = sender.get("user_id") if isinstance(sender, dict) else None
        target_id = item.get("target_id")
        sent_at = float(item.get("time") or 0)
        if (
            not remote or remote in known
            or str(sender_id or item.get("user_id") or "") != baseline["self_id"]
            or item.get("message_type", "private") != "private"
            or (target_id is not None and str(target_id) != row["target_id"])
            or not int(row["created_at"]) <= sent_at <= time.time() + 5
            or item.get("message") != expected
        ):
            continue
        candidates[remote] = sent_at
    if len(candidates) != 1:
        return None
    remote_message_id, sent_at = next(iter(candidates.items()))
    return {
        "remote_message_id": remote_message_id,
        "sent_at": sent_at,
        "platform": "aiocqhttp",
        "target_id": row["target_id"],
        "account_id": baseline["self_id"],
        "evidence": "unique_new_authenticated_private_history_match",
    }
