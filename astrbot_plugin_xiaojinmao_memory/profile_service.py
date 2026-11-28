from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime
from typing import Any

from .memory_models import ProfileFact
from .memory_store import UnifiedMemoryStore


class ProfileService:
    BASE_STABILITY = {1: 2.0, 2: 4.0, 3: 8.0, 4: 18.0, 5: 40.0}
    REINFORCE_FACTOR = 1.8
    MAX_STABILITY_DAYS = 3650.0
    FORGET_THRESHOLD = 0.12
    MAX_ACTIVE_PER_OWNER = 60
    PENDING_MAX_DAYS = 7.0

    def __init__(self, store: UnifiedMemoryStore):
        self.store = store
        self._last_maintenance = 0.0

    @staticmethod
    def _payload(row: dict[str, Any]) -> dict[str, Any]:
        raw = row.get("legacy_payload")
        if isinstance(raw, dict):
            return dict(raw)
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except (TypeError, ValueError):
                return {}
        return {}

    @staticmethod
    def _bigrams(text: str) -> set[str]:
        clean = "".join(str(text or "").split())
        if len(clean) < 2:
            return {clean} if clean else set()
        return {clean[index : index + 2] for index in range(len(clean) - 1)}

    @classmethod
    def _similarity(cls, left: str, right: str) -> float:
        a, b = cls._bigrams(left), cls._bigrams(right)
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _timestamp(value: Any, fallback: float) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and value:
            try:
                return datetime.fromisoformat(value).timestamp()
            except ValueError:
                pass
        return fallback

    @classmethod
    def is_durable(cls, row: dict[str, Any]) -> bool:
        """Separate accepted personal facts from decaying recall activation."""
        if str(row.get("kind")) not in {"preference", "habit", "fact"}:
            return False
        payload = cls._payload(row)
        evidence = payload.get("evidence_sources") or {}
        return bool(
            row.get("pinned")
            or row.get("source") in {"manual", "explicit_user"}
            or (payload.get("profile_basis") == "explicit_stable" and evidence)
            or (isinstance(evidence, dict) and len(evidence) >= 3)
        )

    @classmethod
    def _retrievability(cls, row: dict[str, Any], now: float) -> float:
        if bool(row.get("pinned")) or str(row.get("kind")) == "directive":
            return 1.0
        payload = cls._payload(row)
        importance = max(1, min(5, int(row.get("importance") or 3)))
        stability = float(
            payload.get("stability_days")
            or payload.get("stability")
            or cls.BASE_STABILITY[importance]
        )
        reinforced_at = cls._timestamp(
            payload.get("last_reinforced_at"),
            float(row.get("updated_at") or now),
        )
        elapsed_days = max(0.0, (now - reinforced_at) / 86400.0)
        return math.exp(-elapsed_days / max(0.1, stability))

    def _best_match(
        self,
        *,
        owner_id: str,
        kind: str,
        topic_key: str,
        text: str,
        visibility: str,
        match_id: str = "",
    ) -> tuple[dict[str, Any] | None, float]:
        rows = self.store.profile_facts(
            owner_ids=[owner_id],
            statuses=("active", "pending"),
            limit=200,
        )
        for row in rows:
            if row.get("visibility", "shared") != visibility:
                continue
            if match_id:
                if str(row["fact_id"]) == match_id:
                    return row, 1.0
                continue
            if str(row.get("kind")) != kind:
                continue
            payload = self._payload(row)
            if topic_key and payload.get("topic_key") == topic_key:
                return row, 1.0
        if match_id:
            raise ValueError("语义档案关联引用了未知、失效或不可见的档案编号")
        return None, 0.0

    def ingest_candidate(
        self,
        *,
        speaker_id: str,
        topic_key: str,
        item: dict[str, Any],
        now: float,
        visibility: str,
    ) -> str | None:
        text = str(item.get("fact") or "").strip()
        kind = str(item.get("profile_kind") or "fact").strip().lower()
        if not text or kind not in {"directive", "preference", "habit", "fact"}:
            return None
        basis = str(item.get("profile_basis") or "none")
        evidence = {
            str(row["turn_id"]): dict(row)
            for row in item.get("_profile_evidence", [])
            if isinstance(row, dict) and row.get("turn_id") and row.get("quote")
        }
        if basis not in {"explicit_stable", "observation"} or not evidence:
            return None
        importance = max(1, min(5, int(item.get("profile_importance") or 3)))
        correction = bool(item.get("is_correction", False))
        existing, similarity = self._best_match(
            owner_id=speaker_id,
            kind=kind,
            topic_key=topic_key,
            text=text,
            visibility=visibility,
            match_id=str(item.get("profile_match_id") or ""),
        )
        if correction and existing is None:
            raise ValueError("长期背景更正没有可核验的被更正档案，拒绝建立相反背景")

        if existing and (similarity >= 0.48 or correction):
            payload = self._payload(existing)
            previous_evidence = dict(payload.get("evidence_sources") or {})
            new_ids = set(evidence) - set(previous_evidence)
            if not new_ids:
                return str(existing["fact_id"])
            if correction and text != str(existing["text"]):
                history = list(payload.get("history") or [])
                history.append({
                    "text": str(existing["text"]), "kind": str(existing["kind"]),
                    "updated_at": float(existing.get("updated_at") or 0),
                    "evidence_sources": previous_evidence,
                    "superseded_at": now,
                })
                payload["history"] = history
                previous_evidence = {key: evidence[key] for key in new_ids}
            else:
                previous_evidence.update(evidence)
            # Legacy extraction counts were not source-linked; do not use
            # them as extra independent observations during migration.
            evidence_count = len(previous_evidence)
            old_stability = float(
                payload.get("stability_days")
                or self.BASE_STABILITY[
                    max(1, min(5, int(existing.get("importance") or importance)))
                ]
            )
            payload.update(
                {
                    "evidence_count": evidence_count,
                    "topic_key": topic_key,
                    "stability_days": min(
                        self.MAX_STABILITY_DAYS,
                        old_stability * self.REINFORCE_FACTOR,
                    ),
                    "last_reinforced_at": now,
                    "last_similarity": similarity,
                    "last_was_correction": correction,
                    "evidence_sources": previous_evidence,
                    "profile_basis": basis,
                }
            )
            new_text = text if correction or similarity >= 0.72 else str(existing["text"])
            status = str(existing.get("status") or "pending")
            if correction:
                status = "active" if basis == "explicit_stable" and kind != "directive" else "pending"
            elif (basis == "explicit_stable" or evidence_count >= 3) and kind != "directive":
                status = "active"
            self.store.upsert_profile_fact(
                ProfileFact(
                    fact_id=str(existing["fact_id"]),
                    owner_id=speaker_id,
                    kind=kind,
                    text=new_text,
                    importance=max(importance, int(existing.get("importance") or 1)),
                    pinned=bool(existing.get("pinned")),
                    status=status,
                    source=str(existing.get("source") or "auto_unified_memory"),
                    created_at=float(existing.get("created_at") or now),
                    updated_at=now,
                    visibility=visibility,
                    confidence=max(0.85 if basis == "explicit_stable" else 0.0,
                                   min(0.98, 0.58 + evidence_count * 0.1)),
                    supersedes=existing.get("supersedes"),
                ),
                legacy_payload=payload,
            )
            self.maintenance(now)
            return str(existing["fact_id"])

        sensitive = kind == "directive" or any(
            word in text for word in ("隐私", "密码", "生病", "吵架", "父母", "恋爱")
        )
        fact_id = "auto:" + hashlib.sha256(
            f"{speaker_id}\0{kind}\0{topic_key}".encode("utf-8")
        ).hexdigest()[:16]
        payload = {
            "evidence_count": len(evidence),
            "topic_key": topic_key,
            "stability_days": self.BASE_STABILITY[importance],
            "last_reinforced_at": now,
            "sensitive": sensitive,
            "evidence_sources": evidence,
            "profile_basis": basis,
        }
        self.store.upsert_profile_fact(
            ProfileFact(
                fact_id=fact_id,
                owner_id=speaker_id,
                kind=kind,
                text=text,
                importance=importance,
                pinned=False,
                status=("active" if kind != "directive" and
                        (basis == "explicit_stable" or len(evidence) >= 3) else "pending"),
                source="auto_unified_memory",
                created_at=now,
                updated_at=now,
                visibility=visibility,
                confidence=0.85 if basis == "explicit_stable" else 0.67,
            ),
            legacy_payload=payload,
        )
        self.maintenance(now)
        return fact_id

    def maintenance(self, now: float | None = None, force: bool = False) -> dict[str, int]:
        current = now or time.time()
        if not force and current - self._last_maintenance < 6 * 3600:
            return {"archived": 0, "rejected": 0, "capped": 0}
        self._last_maintenance = current
        rows = self.store.profile_facts(
            statuses=("active", "pending"),
            limit=2000,
        )
        result = {"archived": 0, "rejected": 0, "capped": 0}
        for row in rows:
            status = str(row.get("status") or "")
            if status == "pending":
                age_days = (current - float(row.get("created_at") or current)) / 86400.0
                if age_days >= self.PENDING_MAX_DAYS:
                    if self.store.set_admin_record_status(str(row["fact_id"]), "rejected"):
                        result["rejected"] += 1
                continue
            if not self.is_durable(row) and self._retrievability(row, current) < self.FORGET_THRESHOLD:
                if self.store.set_admin_record_status(str(row["fact_id"]), "archived"):
                    result["archived"] += 1

        active = self.store.profile_facts(statuses=("active",), limit=2000)
        owners = {str(row.get("owner_id")) for row in active}
        for owner_id in owners:
            owned = [row for row in active if str(row.get("owner_id")) == owner_id]
            overflow = len(owned) - self.MAX_ACTIVE_PER_OWNER
            if overflow <= 0:
                continue
            removable = [
                row
                for row in owned
                if not self.is_durable(row)
                and not bool(row.get("pinned")) and str(row.get("kind")) != "directive"
            ]
            removable.sort(
                key=lambda row: (
                    self._retrievability(row, current)
                    * max(1, int(row.get("importance") or 1)),
                    float(row.get("updated_at") or 0),
                )
            )
            for row in removable[:overflow]:
                if self.store.set_admin_record_status(str(row["fact_id"]), "archived"):
                    result["capped"] += 1
        return result
