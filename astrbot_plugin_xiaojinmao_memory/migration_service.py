from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .memory_models import MemoryEvent, ProfileFact, ShareCandidate
from .memory_store import UnifiedMemoryStore


class LegacyMigrationService:
    """幂等迁移三个旧插件的数据，不改变旧文件。"""

    def __init__(
        self,
        store: UnifiedMemoryStore,
        tracked_users: dict[str, str],
        raw_retention_seconds: float,
    ):
        self.store = store
        self.tracked_users = tracked_users
        self.name_to_id = {name: uid for uid, name in tracked_users.items()}
        self.raw_retention_seconds = raw_retention_seconds

    @staticmethod
    def _timestamp(value: Any, fallback: float | None = None) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and value.strip():
            try:
                return datetime.fromisoformat(value).timestamp()
            except ValueError:
                pass
        return fallback if fallback is not None else time.time()

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"JSON 根节点必须是对象: {path}")
        return data

    def migrate_owner_profile(
        self, profile_path: Path, buffers_path: Path | None = None
    ) -> dict[str, int]:
        result = {"facts": 0, "buffers": 0}
        if profile_path.exists():
            payload = self._load_json(profile_path)
            facts = payload.get("facts") or []
            if not isinstance(facts, list):
                raise ValueError("Owner Profile facts 格式错误")
            for raw in facts:
                if not isinstance(raw, dict):
                    continue
                legacy_id = str(raw.get("id") or "").strip()
                text = str(raw.get("text") or "").strip()
                if not legacy_id or not text:
                    continue
                if self.store.migration_status("owner_profile", legacy_id):
                    continue
                owner_name = str(raw.get("owner") or "通用")
                owner_id = self.name_to_id.get(owner_name, "shared")
                created = self._timestamp(raw.get("created_at"))
                updated = self._timestamp(
                    raw.get("last_reinforced_at"), fallback=created
                )
                fact = ProfileFact(
                    fact_id=legacy_id,
                    owner_id=owner_id,
                    kind=str(raw.get("kind") or "fact"),
                    text=text,
                    importance=max(1, min(5, int(raw.get("importance") or 3))),
                    pinned=bool(raw.get("pinned", False)),
                    status=str(raw.get("status") or "active"),
                    source=str(raw.get("source") or "legacy_owner_profile"),
                    created_at=created,
                    updated_at=updated,
                    visibility="shared",
                    confidence=1.0 if raw.get("pinned") else 0.85,
                    supersedes=(
                        str(raw.get("supersedes"))
                        if raw.get("supersedes")
                        else None
                    ),
                )
                self.store.upsert_profile_fact(fact, legacy_payload=raw)
                self.store.record_migration(
                    source="owner_profile",
                    legacy_id=legacy_id,
                    target_id=fact.fact_id,
                    status="completed",
                    details={"legacy_status": fact.status},
                )
                result["facts"] += 1

        if buffers_path and buffers_path.exists():
            payload = self._load_json(buffers_path)
            now = time.time()
            for speaker_id, exchanges in payload.items():
                if speaker_id not in self.tracked_users or not isinstance(exchanges, list):
                    continue
                for index, exchange in enumerate(exchanges):
                    if not isinstance(exchange, dict):
                        continue
                    text = str(exchange.get("user") or "").strip()
                    if not text:
                        continue
                    digest = hashlib.sha256(
                        f"{speaker_id}\0{index}\0{text}".encode("utf-8")
                    ).hexdigest()[:20]
                    legacy_id = f"{speaker_id}:{digest}"
                    if self.store.migration_status("owner_profile_buffer", legacy_id):
                        continue
                    turn_id = f"legacy_profile_buffer:{legacy_id}"
                    self.store.record_raw_turn(
                        turn_id=turn_id,
                        session_id=f"legacy:FriendMessage:{speaker_id}",
                        speaker_id=speaker_id,
                        recipient_id="xiaojinmao",
                        role="user",
                        text=text,
                        visibility="shared",
                        created_at=now,
                        expires_at=now + self.raw_retention_seconds,
                        metadata={"source": "owner_profile_buffer"},
                    )
                    self.store.record_migration(
                        source="owner_profile_buffer",
                        legacy_id=legacy_id,
                        target_id=turn_id,
                        status="completed",
                    )
                    result["buffers"] += 1
        return result

    def migrate_shared_pet(self, state_path: Path) -> dict[str, int]:
        result = {"events": 0, "candidates": 0}
        if not state_path.exists():
            return result
        payload = self._load_json(state_path)
        states = payload.get("states") or {}
        delivered = payload.get("delivered") or {}
        if not isinstance(states, dict) or not isinstance(delivered, dict):
            raise ValueError("Shared Pet 状态格式错误")
        now = time.time()
        user_ids = list(self.tracked_users)
        for subject_id, state in states.items():
            if subject_id not in self.tracked_users or not isinstance(state, dict):
                continue
            target_ids = [uid for uid in user_ids if uid != subject_id]
            for field, kind, ttl in (
                ("activity", "activity", 2.5 * 3600),
                ("condition", "mood", 24 * 3600),
            ):
                item = state.get(field) or {}
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                version = max(1, int(item.get("version") or 1))
                legacy_id = f"{subject_id}:{field}:{version}"
                if self.store.migration_status("shared_pet", legacy_id):
                    continue
                observed = self._timestamp(item.get("updated_at"), fallback=now)
                valid_until = observed + ttl
                event_id = f"shared_pet:{legacy_id}"
                event = MemoryEvent(
                    event_id=event_id,
                    subject_id=subject_id,
                    speaker_id=subject_id,
                    recipient_id="xiaojinmao",
                    kind=kind,
                    canonical_fact=text,
                    raw_text=text,
                    visibility="shared",
                    event_time=observed,
                    observed_at=observed,
                    valid_until=valid_until,
                    confidence=0.9,
                    source_turn_id="",
                    version=version,
                    status="active",
                    metadata={"source": "shared_pet", "legacy_field": field},
                )
                self.store.upsert_event(event)
                result["events"] += 1
                for target_id in target_ids:
                    candidate_id = f"share:{event_id}:{target_id}:{version}"
                    candidate = ShareCandidate(
                        candidate_id=candidate_id,
                        event_id=event_id,
                        subject_id=subject_id,
                        target_id=target_id,
                        topic=text,
                        priority=0.82 if kind == "mood" else 0.72,
                        created_at=observed,
                        not_before=observed,
                        expires_at=valid_until,
                        version=version,
                    )
                    if self.store.queue_share_candidate(candidate):
                        result["candidates"] += 1
                    old_version = (
                        delivered.get(target_id, {})
                        .get(subject_id, {})
                        .get(field, 0)
                    )
                    if int(old_version or 0) >= version:
                        self.store.mark_candidate_disclosed(
                            candidate_id, disclosed_at=observed
                        )
                self.store.record_migration(
                    source="shared_pet",
                    legacy_id=legacy_id,
                    target_id=event_id,
                    status="completed",
                    details={"valid_until": valid_until},
                )
        return result

    def register_livingmemory_documents(self, db_path: Path) -> int:
        if not db_path.exists():
            return 0
        count = 0
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT id, doc_id, text, metadata, created_at, updated_at FROM documents"
            ).fetchall()
            for memory_id, doc_id, text, metadata, created_at, updated_at in rows:
                legacy_id = str(memory_id)
                if self.store.migration_status("livingmemory", legacy_id):
                    continue
                details: dict[str, Any] = {"doc_id": doc_id}
                parsed: dict[str, Any] = {}
                try:
                    loaded = json.loads(metadata or "{}")
                    if isinstance(loaded, dict):
                        parsed = loaded
                except (TypeError, ValueError):
                    details["metadata_invalid"] = True
                canonical = self._canonicalize_livingmemory(text or "", parsed)
                if not canonical:
                    canonical = f"旧情景记忆 {legacy_id} 需要人工查看原文"
                created = self._timestamp(
                    parsed.get("create_time"),
                    fallback=self._timestamp(created_at),
                )
                updated = self._timestamp(updated_at, fallback=created)
                episode_id = f"livingmemory:{legacy_id}"
                selected_metadata = {
                    "doc_id": doc_id,
                    "session_id": parsed.get("session_id"),
                    "topics": parsed.get("topics") or [],
                    "key_facts": parsed.get("key_facts") or [],
                    "sentiment": parsed.get("sentiment"),
                    "vector_source": "legacy_livingmemory",
                }
                self.store.upsert_episodic_memory(
                    memory_id=episode_id,
                    text=canonical,
                    importance=float(parsed.get("importance") or 0.5),
                    status="active",
                    source="livingmemory",
                    legacy_id=legacy_id,
                    created_at=created,
                    updated_at=updated,
                    metadata=selected_metadata,
                )
                self.store.record_migration(
                    source="livingmemory",
                    legacy_id=legacy_id,
                    target_id=episode_id,
                    status="completed",
                    details=details,
                )
                count += 1
        finally:
            conn.close()
        return count

    @staticmethod
    def _canonicalize_livingmemory(text: str, metadata: dict[str, Any]) -> str:
        facts = metadata.get("key_facts") or []
        if not isinstance(facts, list):
            facts = []
        if not facts and "|" in text:
            facts = [part.strip() for part in text.rsplit("|", 1)[-1].split("；")]
        cleaned: list[str] = []
        for raw in facts:
            fact = str(raw or "").strip()
            if not fact:
                continue
            replacements = (
                ("观戏老大", "老大"),
                ("观戏", "老大"),
                ("Ustinian姐姐", "姐姐"),
                ("Ustinian", "姐姐"),
                ("让我", "让小金毛"),
                ("我卡壳", "小金毛曾出现卡壳"),
                ("我取消", "小金毛取消"),
                ("我分享", "小金毛分享"),
                ("我去", "小金毛去"),
                ("我", "小金毛"),
            )
            for old, new in replacements:
                fact = fact.replace(old, new)
            fact = fact.replace("汪", "").replace("嘿嘿", "").replace("嘻嘻", "")
            fact = " ".join(fact.split()).strip("；;，,。 ")
            if fact and fact not in cleaned:
                cleaned.append(fact)
        return "；".join(cleaned)
