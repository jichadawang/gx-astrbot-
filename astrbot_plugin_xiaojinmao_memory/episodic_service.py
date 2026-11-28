from __future__ import annotations

import json
import re
import time
from typing import Any

from .memory_store import UnifiedMemoryStore


class EpisodicMemoryService:
    """复用 LivingMemory 的成熟检索，只向对话暴露净化后的情景事实。"""

    _INCIDENT_WORDS = (
        "卡壳",
        "重复",
        "刷屏",
        "报错",
        "故障",
        "听错",
        "误会",
        "取消",
    )
    _INCOMPLETE_END = re.compile(r"(?:只要|还有|说|要|是|为|：|:|，|,|、)\s*\d{1,3}$")

    def __init__(self, store: UnifiedMemoryStore, memory_engine: Any | None = None):
        self.store = store
        self.memory_engine = memory_engine

    def bind_engine(self, memory_engine: Any | None) -> None:
        self.memory_engine = memory_engine

    @staticmethod
    def _metadata(row: dict[str, Any]) -> dict[str, Any]:
        raw = row.get("metadata")
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except (TypeError, ValueError):
                return {}
        return {}

    @classmethod
    def _is_complete(cls, text: str) -> bool:
        clean = text.strip()
        if len(clean) < 6:
            return False
        if "需要人工查看原文" in clean:
            return False
        return cls._INCOMPLETE_END.search(clean) is None

    @classmethod
    def _incident_relevant(cls, query: str, text: str) -> bool:
        incident_words = [word for word in cls._INCIDENT_WORDS if word in text]
        if not incident_words:
            return True
        return any(word in query for word in incident_words)


    @classmethod
    def _eligible_for_automatic_recall(cls, row: dict[str, Any]) -> bool:
        """Keep archived or explicitly temporary facts out of normal recall."""
        scope = str(cls._metadata(row).get("memory_scope") or "durable").strip().lower()
        return scope in {"", "durable"}


    async def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        clean_query = query.strip()
        if not clean_query or limit <= 0 or self.memory_engine is None:
            return []

        fetch_limit = max(8, min(24, limit * 5))
        results = await self.memory_engine.search_memories(
            clean_query,
            k=fetch_limit,
            session_id=None,
            persona_id=None,
        )
        legacy_ids = [str(result.doc_id) for result in results]
        canonical = self.store.episodic_by_legacy_ids("livingmemory", legacy_ids)
        canonical.update(
            self.store.episodic_by_legacy_ids("xiaojinmao", legacy_ids)
        )

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for result in results:
            row = canonical.get(str(result.doc_id))
            if not row:
                continue
            if not self._eligible_for_automatic_recall(row):
                continue
            text = str(row.get("text") or "").strip()
            if text in seen or not self._is_complete(text):
                continue
            if not self._incident_relevant(clean_query, text):
                continue
            selected.append(
                {
                    "memory_id": str(row.get("memory_id") or ""),
                    "text": text,
                    "importance": float(row.get("importance") or 0.5),
                    "created_at": float(row.get("created_at") or 0.0),
                    "retrieval_score": float(result.final_score),
                    "metadata": self._metadata(row),
                }
            )
            seen.add(text)
            if len(selected) >= limit:
                break
        return selected

    async def add_canonical_memory(
        self,
        *,
        text: str,
        importance: float,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        clean = text.strip()
        if not clean:
            raise ValueError("情景记忆正文不能为空")
        if self.memory_engine is None:
            raise RuntimeError("情景记忆引擎尚未初始化")

        now = time.time()
        payload = dict(metadata or {})
        memory_scope = str(payload.get("memory_scope") or "durable").strip().lower()
        if memory_scope not in {"durable", "temporary"}:
            raise ValueError(f"\u65e0\u6548\u7684\u60c5\u666f\u8bb0\u5fc6\u8303\u56f4: {memory_scope or '<empty>'}")
        payload["memory_scope"] = memory_scope
        payload.update(
            {
                "memory_schema": "xiaojinmao_v1",
                "canonical": True,
            }
        )
        legacy_id = str(
            await self.memory_engine.add_memory(
                content=clean,
                session_id=None,
                persona_id="xiaojinmao_shared",
                importance=max(0.0, min(1.0, importance)),
                metadata=payload,
            )
        )
        memory_id = f"xiaojinmao:{legacy_id}"
        self.store.upsert_episodic_memory(
            memory_id=memory_id,
            text=clean,
            importance=max(0.0, min(1.0, importance)),
            status="active",
            source="xiaojinmao",
            legacy_id=legacy_id,
            created_at=now,
            updated_at=now,
            metadata=payload,
        )
        return memory_id
