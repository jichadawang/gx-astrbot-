from __future__ import annotations

import asyncio
import importlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable

from astrbot.api import logger
from astrbot.core.utils import xiaojinmao_context_sanitizer as _context_sanitizer

from .memory_store import UnifiedMemoryStore
from .profile_service import ProfileService
from .settings import MemorySettings

if getattr(_context_sanitizer, "MODEL_VIEW_SANITIZER_VERSION", 0) < 18:
    _context_sanitizer = importlib.reload(_context_sanitizer)

_sanitize_memory_text = _context_sanitizer.sanitize_memory_text

RELAY_LIVE_FACT_TTL_SECONDS = 30 * 60
PET_SUBJECT_ID = "xiaojinmao"
RELATIONSHIP_BACKGROUND_CUES = {
    "warm_familiarity": "彼此熟悉、交流自然",
    "playful_teasing": "可以自然理解为打趣或撒娇，不必过度当真",
    "care_support": "可以保留关心和安慰的语气",
    "shared_routine": "彼此有持续的共同日常，不必反复追问已知背景",
}


@dataclass(slots=True)
class MemoryPacket:
    text: str = ""
    event_ids: list[str] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    background_cues: list[str] = field(default_factory=list)
    recall_trace: list[dict[str, Any]] = field(default_factory=list)


class MemoryOrchestrator:
    def __init__(
        self,
        *,
        store: UnifiedMemoryStore,
        settings: MemorySettings,
        episodic_searcher: Callable[[str, int], Awaitable[list[dict[str, Any]]]]
        | None = None,
        causal_recall_arbiter: Callable[
            [str, str, list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]
        ]
        | None = None,
    ):
        self.store = store
        self.settings = settings
        self.episodic_searcher = episodic_searcher
        self.causal_recall_arbiter = causal_recall_arbiter
        self.id_to_name = settings.tracked_users

    @staticmethod
    def _terms(text: str) -> set[str]:
        compact = re.sub(r"\s+", "", text or "")
        chars = [char for char in compact if not re.match(r"[，。！？!?、：:；;（）()]", char)]
        terms = set(chars)
        terms.update("".join(chars[i : i + 2]) for i in range(len(chars) - 1))
        for chunk in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", compact):
            if len(chunk) >= 2:
                terms.add(chunk.lower())
        return {term for term in terms if term}

    def _relevance(self, query: str, text: str) -> float:
        query_compact = re.sub(r"\s+", "", query or "")
        text_compact = re.sub(r"\s+", "", text or "")
        if query_compact and query_compact in text_compact:
            return 1.0
        query_terms = self._terms(query)
        if not query_terms:
            return 0.0
        text_terms = self._terms(text)
        if not text_terms:
            return 0.0
        return len(query_terms & text_terms) / max(1, len(query_terms))

    @staticmethod
    def _is_media_placeholder(text: str) -> bool:
        compact = re.sub(r"\s+", "", str(text or "")).lower()
        if not compact:
            return False
        return compact in {
            "<attachment>",
            "<image>",
            "<video>",
            "<audio>",
            "<file>",
            "[componenttype.image]",
            "[componenttype.video]",
            "[componenttype.audio]",
            "[componenttype.file]",
        } or bool(re.fullmatch(r"<(?:attachment|image|video|audio|file)>", compact))

    def _counterpart_is_relevant(self, viewer_id: str, query: str) -> bool:
        for uid, name in self.settings.tracked_users.items():
            if uid == viewer_id:
                continue
            aliases = self.settings.nicknames.get(uid, []) + [name]
            if any(alias and alias in query for alias in aliases):
                return True
        return any(word in query for word in ("他呢", "她呢", "对方", "那边"))

    async def _filter_causal_recall(
        self,
        *,
        viewer_id: str,
        query: str,
        candidates: list[dict[str, Any]],
    ) -> tuple[set[str], list[str], list[dict[str, Any]]]:
        """Plan how a recalled past item may participate in a live QQ turn.

        ``foreground`` can be named because the current message explicitly
        continues it. ``background`` is reduced to one non-identifying
        relationship cue that may shape interpretation but cannot become a new
        topic. ``latent`` is withheld. This preserves familiar conversation
        without allowing a semantically similar completed event to impersonate
        the present.
        """
        normalized = [item for item in candidates if isinstance(item, dict)]
        if not normalized:
            return set(), [], []
        trace: list[dict[str, Any]] = []
        if self.causal_recall_arbiter is None:
            logger.error("[统一记忆] 记忆参与裁判未配置，跳过%d条长期候选", len(normalized))
            for item in normalized:
                trace.append(
                    {
                        "recall_key": str(item.get("recall_key") or ""),
                        "source_kind": str(item.get("source_kind") or ""),
                        "verdict": "rejected",
                        "mode": "latent",
                        "reason": "arbiter_unavailable",
                    }
                )
            return set(), [], trace
        try:
            judgments = await self.causal_recall_arbiter(viewer_id, query, normalized)
        except Exception as exc:
            logger.error(
                "[统一记忆] 记忆参与裁判失败，跳过%d条长期候选: %s: %s",
                len(normalized), type(exc).__name__, exc,
            )
            # Transport failure is not a semantic decision to leave memory
            # latent. Keep that distinction in the persisted participation audit.
            return set(), [], [
                {
                    "recall_key": str(item.get("recall_key") or ""),
                    "source_kind": str(item.get("source_kind") or ""),
                    "verdict": "rejected",
                    "mode": "latent",
                    "reason": "arbiter_failed",
                    "error_type": type(exc).__name__,
                }
                for item in normalized
            ]
        decision_by_key = {
            str(item.get("recall_key") or ""): item
            for item in judgments
            if isinstance(item, dict) and str(item.get("recall_key") or "")
        }
        foreground: set[str] = set()
        background_cues: list[str] = []
        for item in normalized:
            recall_key = str(item.get("recall_key") or "")
            judgment = decision_by_key.get(recall_key, {})
            mode = str(judgment.get("mode") or "latent").lower()
            anchors = [
                str(anchor).strip()
                for anchor in (judgment.get("anchors") or [])
                if str(anchor).strip()
            ]
            reason = str(judgment.get("reason") or "missing_or_invalid_decision")[:160]
            relationship_cue = str(judgment.get("relationship_cue") or "").strip()
            # Full event detail requires a current-message citation. A
            # relationship cue is lower-bandwidth: it preserves social
            # continuity, but never exposes the recalled event itself.
            if mode == "foreground" and "current" in anchors:
                foreground.add(recall_key)
                normalized_mode = "foreground"
            elif (
                mode == "background"
                and "relationship" in anchors
                and relationship_cue in RELATIONSHIP_BACKGROUND_CUES
            ):
                if relationship_cue not in background_cues:
                    background_cues.append(relationship_cue)
                normalized_mode = "background"
            else:
                normalized_mode = "latent"
                if mode == "foreground" and "current" not in anchors:
                    reason = "foreground_without_current_anchor"
                elif mode == "background" and "relationship" not in anchors:
                    reason = "background_without_relationship_anchor"
            trace.append(
                {
                    "recall_key": recall_key,
                    "source_kind": str(item.get("source_kind") or ""),
                    "memory_id": str(item.get("memory_id") or ""),
                    "event_id": str(item.get("event_id") or ""),
                    "verdict": "allowed" if normalized_mode != "latent" else "rejected",
                    "mode": normalized_mode,
                    "reason": reason,
                    "anchors": anchors[:4],
                    "relationship_cue": relationship_cue if normalized_mode == "background" else "",
                }
            )
        return foreground, background_cues, trace

    @staticmethod
    def _group_is_relevant(query: str) -> bool:
        group_cues = ("群聊", "群里", "这个群", "群消息", "在群", "群上")
        return any(cue in query for cue in group_cues)

    @staticmethod
    def _metadata(event: dict[str, Any]) -> dict[str, Any]:
        raw = event.get("metadata")
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                value = json.loads(raw)
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    @staticmethod
    def _stable_profile_payload(fact: dict[str, Any]) -> tuple[bool, dict]:
        """Only accepted, source-backed profiles are ambient background.

        Episode similarity is deliberately not consulted here. A profile is
        context for reasoning, never proof of the owner's current activity.
        """
        raw = fact.get("legacy_payload") or {}
        payload = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(payload, dict):
            raise ValueError("长期档案来源数据必须是对象")
        if fact.get("status") != "active" or fact.get("kind") == "directive":
            return False, payload
        return ProfileService.is_durable(fact), payload

    def _searchable_item_text(self, item: dict[str, Any]) -> str:
        metadata = self._metadata(item)
        return " ".join(
            str(value or "").strip()
            for value in (
                item.get("canonical_fact"),
                item.get("raw_text"),
                metadata.get("topic_key"),
            )
            if str(value or "").strip()
        )

    def _render_event_fact(
        self, event: dict[str, Any], *, name: str, own_event: bool
    ) -> str:
        """Render remembered facts without erasing whether they actually happened."""
        fact = str(event.get("canonical_fact") or "").strip()
        if not fact:
            return ""
        metadata = self._metadata(event)
        temporal_state = str(
            metadata.get("temporal_state")
            or ("planned" if str(event.get("kind") or "") == "plan" else "unknown")
        ).strip().lower()
        if temporal_state == "cancelled":
            return ""
        if temporal_state == "planned":
            label = "前面提到的待确认计划" if own_event else "近期提到的待确认计划"
        elif temporal_state in {"ongoing", "completed"}:
            label = "前面确认发生的近况" if own_event else "近期确认发生的近况"
        else:
            label = "前面明确说" if own_event else "近期"
        return f"- {name}{label}：{fact}"

    def _fact_record(
        self,
        item: dict[str, Any],
        *,
        viewer_id: str,
        source_kind: str,
        text: str,
        subject_id: str = "",
        speaker_id: str = "",
        recipient_id: str = "",
        quote_only: bool = False,
    ) -> dict[str, Any]:
        metadata = self._metadata(item)
        subject = str(subject_id or item.get("subject_id") or "").strip()
        speaker = str(speaker_id or item.get("speaker_id") or "").strip()
        recipient = str(recipient_id or item.get("recipient_id") or "").strip()
        temporal_state = str(
            metadata.get("temporal_state")
            or ("planned" if str(item.get("kind") or "") == "plan" else "unknown")
        ).strip().lower()
        return {
            "fact_id": str(
                item.get("event_id")
                or item.get("turn_id")
                or item.get("fact_id")
                or ""
            ),
            "source_kind": str(source_kind or "memory"),
            "viewer_id": str(viewer_id or ""),
            "speaker_id": speaker,
            "actor_id": subject or speaker,
            "subject_id": subject or speaker,
            "recipient_id": recipient,
            "target_id": recipient,
            "kind": str(item.get("kind") or ""),
            "temporal_state": temporal_state,
            "text": str(text or "").strip(),
            "quote_only": bool(quote_only),
            "visibility": str(item.get("visibility") or "shared"),
            "source_turn_id": str(item.get("source_turn_id") or ""),
            "event_time": float(item.get("event_time") or item.get("created_at") or 0),
            "observed_at": float(item.get("observed_at") or item.get("created_at") or 0),
            "confidence": float(item.get("confidence") or 0),
            "metadata": {
                key: metadata[key]
                for key in (
                    "topic_key",
                    "temporal_state",
                    "participants",
                    "has_quoted_pet_message",
                    "independent_current_fact",
                )
                if key in metadata
            },
        }

    def _pet_qzone_event_for_query(
        self, viewer_id: str, query: str
    ) -> dict[str, Any] | None:
        """Return one relevant pet-authored QZone event without polluting normal chat."""
        compact = re.sub(r"\s+", "", query or "")
        if not compact:
            return None
        qzone_cues = (
            "空间",
            "动态",
            "说说",
            "发过",
            "发的",
            "刚发",
            "刷到",
            "那首歌",
            "哪首歌",
        )
        if not any(cue in compact for cue in qzone_cues):
            return None
        events = self.store.recent_events(
            viewer_id=viewer_id,
            subject_id=PET_SUBJECT_ID,
            since=None,
            limit=80,
        )
        candidates = [
            event
            for event in events
            if str(event.get("kind") or "") == "pet_qzone_publish"
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda event: (
                self._relevance(query, str(event.get("canonical_fact") or "")),
                float(event.get("observed_at") or 0),
            ),
            reverse=True,
        )
        return candidates[0]

    def _work_recall_notes(
        self, viewer_id: str, query: str, now: float
    ) -> tuple[str, ...]:
        """Recall a work and each original private share with its own provenance."""
        if not query.strip():
            return ()
        query_key = unicodedata.normalize("NFKC", query).casefold()
        reference = re.sub(
            r"^(?:你(?:还)?记得|你说的|还记得|记得|(?:老大|姐姐|你|我)?(?:之前|以前|上次)发(?:给[你我]的?|的)|(?:这|那)[个条]|\s)+",
            "",
            query_key,
        )
        reference = re.sub(
            r"(?:(?:是|叫)?哪[个条]|(?:这|那)[个条]|视频|作品|抖音|[吗嘛呀啊呢？?。！!\s])+$",
            "",
            reference,
        )
        ranked = []
        for work in self.store.remembered_works(
            since=now - 30 * 86400, until=now, query=query_key, limit=40,
            explicit_reference=reference if len(reference) >= 6 else "",
        ):
            title = work["title"]
            observation = (work["observation"] or {}).get("content", {})
            full_summary = str(observation.get("overall") or "")
            summary = full_summary[:240]
            quote = next(
                (item for item in work["quotes"] if item["person_id"] == viewer_id),
                None,
            )
            quote_text = quote["text"] if quote else ""
            title_match = (
                len(title) > 1
                and unicodedata.normalize("NFKC", title).casefold() in query_key
            )
            # Search an observed beak under the common descriptive term as well.
            searchable = " ".join((title, summary.replace("喙", "鸟喙"), quote_text))
            score = max(
                self._relevance(query_key, searchable.casefold()),
                self._relevance(reference, searchable.casefold())
                if len(reference) >= 2
                else 0,
            )
            exact_reference = (
                work["work_id"] in query_key
                or (len(reference) >= 6 and reference in full_summary.casefold())
            )
            if not (title_match or exact_reference) and score < 0.48:
                continue
            source = min(work["shares"], key=lambda row: row["person_id"] != viewer_id)
            other_direction = next((
                row for row in work["shares"]
                if row["person_id"] == source["person_id"] == viewer_id
                and row.get("direction", "inbound") != source.get("direction", "inbound")
            ), None)
            note = self._work_share_line(work, source, quote=quote)
            extra = self._work_share_line(work, other_direction, include_summary=False) if other_direction else ""
            ranked.append((int(title_match or exact_reference), score, note, extra))
        selected = sorted(ranked, reverse=True)[:3]
        return tuple([*(note for _, _, note, _ in selected), *(extra for _, _, _, extra in selected if extra)])

    def _work_share_line(
        self, work: dict, source: dict, *, quote: dict | None = None, include_summary=True,
    ) -> str:
        person = self.id_to_name.get(source["person_id"], source["person_id"])
        outbound = source.get("direction") == "outbound"
        author, recipient = ("小金毛", person) if outbound else (person, "小金毛")
        sent = datetime.fromtimestamp(source["sent_at"]).strftime("%m-%d %H:%M")
        summary = (work["observation"] or {}).get("content", {}).get("overall", "")

        def excerpt(value, limit):
            value = " ".join(str(value or "").split())
            return (value[:limit] + ("…" if len(value) > limit else "")).replace(
                "<", r"\u003c"
            ).replace(">", r"\u003e")

        title = excerpt(work["title"] or work["work_id"], 50)
        note = f"- 抖音作品记忆 {sent} {author}发给{recipient}《{title}》"
        note += f"（来源 {source['source_event_id']}）"
        if include_summary and summary:
            note += f"。作品观察：{excerpt(summary, 65)}"
        if quote and quote.get("quoted_source_id") == source["source_event_id"]:
            note += f"。已送达引用：{excerpt(quote['text'], 32)}"
        return note

    def recent_work_share_notes(self, viewer_id: str, now: float) -> tuple[str, ...]:
        since = now - 36 * 3600
        seen = set()
        notes = []
        for work in self.store.remembered_works(since=since, until=now, person_id=viewer_id):
            for source in work["shares"]:
                source_id = source["source_event_id"]
                if source["person_id"] != viewer_id or source["sent_at"] < since or source_id in seen:
                    continue
                seen.add(source_id)
                notes.append((source["sent_at"], self._work_share_line(work, source)))
        return tuple(line for _, line in sorted(notes, reverse=True)[:2])

    async def build_packet(
        self,
        viewer_id: str,
        query: str,
        *,
        include_episodic: bool = True,
        include_raw_turns: bool = True,
        include_causal_recall: bool = True,
        visual_hints: str = "",
        exclude_message_ids=(),
        exclude_turn_ids=(),
        max_card_chars: int | None = None,
        cross_channel_notes: tuple[str, ...] = (),
        include_work_recall: bool = False,
        include_recent_work_shares: bool = False,
    ) -> MemoryPacket:
        if self._is_media_placeholder(query) and not visual_hints:
            return MemoryPacket()
        now = time.time()
        work_notes = ()
        if include_work_recall:
            work_notes = self._work_recall_notes(viewer_id, query, now)
        elif include_recent_work_shares:
            work_notes = self.recent_work_share_notes(viewer_id, now)
        lines: list[str] = []
        event_ids: list[str] = []
        facts: list[dict[str, Any]] = []
        recall_trace: list[dict[str, Any]] = []
        excluded_messages = {str(value) for value in exclude_message_ids if value}
        excluded_turns = {str(value) for value in exclude_turn_ids if value}
        excluded_turns.update(f"qq:{value}" for value in excluded_messages)
        covered_turn_ids: set[str] = set(excluded_turns)

        def in_model_history(item):
            metadata = self._metadata(item)
            profile_payload = item.get("legacy_payload") or {}
            if isinstance(profile_payload, str):
                profile_payload = json.loads(profile_payload)
            if not isinstance(profile_payload, dict):
                raise ValueError("Profile provenance must be an object")
            sources = (item, metadata, profile_payload)
            turn_ids = {
                str(value)
                for source in sources
                for key in ("turn_id", "source_turn_id")
                if (value := source.get(key))
            }
            message_ids = {str(source.get("message_id") or "") for source in sources}
            for source in sources:
                turn_ids.update(map(str, source.get("source_turn_ids") or []))
                turn_ids.update(map(str, source.get("evidence_sources") or {}))
                message_ids.update(map(str, source.get("message_ids") or []))
            return bool(turn_ids & excluded_turns or message_ids & excluded_messages)
        seen: set[str] = set()
        counterpart_relevant = self._counterpart_is_relevant(viewer_id, query)
        group_relevant = self._group_is_relevant(query)

        # Relay cards are delivered outside AstrBot's ordinary conversation
        # history. Keep their completed result visible for one short window so
        # the next natural turn cannot replace it with an older anecdote.
        relay_events = self.store.recent_completed_relay_events(
            initiator_id=viewer_id,
            since=now - RELAY_LIVE_FACT_TTL_SECONDS,
            limit=1,
        )
        for relay_event in relay_events:
            if in_model_history(relay_event):
                continue
            text = str(relay_event.get("text") or "").strip()
            if not text:
                continue
            target_id = str(relay_event.get("target_id") or "")
            target_name = self.id_to_name.get(target_id, "对方")
            elapsed = max(0, int(now - float(relay_event.get("created_at") or now)))
            timing = "刚刚" if elapsed < 5 * 60 else "不久前"
            lines.append(f"- {timing}转告的最新结果（{target_name}）：{text}")
            seen.add(text)
            facts.append(
                self._fact_record(
                    relay_event,
                    viewer_id=viewer_id,
                    source_kind="relay",
                    text=text,
                    subject_id=str(relay_event.get("initiator_id") or ""),
                    speaker_id=str(relay_event.get("initiator_id") or ""),
                    recipient_id=target_id,
                )
            )

        pet_qzone_event = self._pet_qzone_event_for_query(viewer_id, query)
        if pet_qzone_event and not in_model_history(pet_qzone_event):
            fact = str(pet_qzone_event.get("canonical_fact") or "").strip()
            if fact:
                lines.append(f"- 小金毛自己发过的空间动态：{fact}")
                seen.add(fact)
                event_ids.append(str(pet_qzone_event.get("event_id") or ""))
                facts.append(
                    self._fact_record(
                        pet_qzone_event,
                        viewer_id=viewer_id,
                        source_kind="event",
                        text=fact,
                    )
                )

        event_fetch_limit = max(
            int(self.settings.recent_event_limit or 0),
            int(self.settings.recent_raw_limit or 0) * 4,
            12,
        )
        own_events = self.store.recent_events(
            viewer_id=viewer_id,
            subject_id=viewer_id,
            since=now - self.settings.raw_retention_hours * 3600,
            limit=event_fetch_limit,
        )
        counterpart_events: list[dict[str, Any]] = []
        # Another owner's recent life is not ambient context for every turn.
        # Fetch it only when the current message actually refers to that owner.
        if counterpart_relevant:
            for subject_id in self.settings.tracked_users:
                if subject_id == viewer_id:
                    continue
                counterpart_events.extend(
                    self.store.recent_events(
                        viewer_id=viewer_id,
                        subject_id=subject_id,
                        since=now - self.settings.raw_retention_hours * 3600,
                        limit=event_fetch_limit,
                    )
                )
        counterpart_events.sort(
            key=lambda event: float(event.get("observed_at") or 0), reverse=True
        )
        group_events: list[dict[str, Any]] = []
        if group_relevant:
            group_events = self.store.recent_group_events(
                viewer_id=viewer_id,
                since=now - self.settings.group_raw_retention_hours * 3600,
                limit=self.settings.recent_event_limit,
            )
        group_events = [event for event in group_events if not in_model_history(event)]
        events = sorted(
            [event for event in own_events + counterpart_events if not in_model_history(event)],
            key=lambda event: (
                self._relevance(query, self._searchable_item_text(event)),
                float(event.get("observed_at") or 0),
            ),
            reverse=True,
        )
        episodic_limit = 0
        memories: list[dict[str, Any]] = []
        if include_episodic and self.episodic_searcher and query.strip():
            try:
                episodic_limit = max(1, int(self.settings.episodic_limit or 1))
                memories = await asyncio.wait_for(
                    self.episodic_searcher(query, max(episodic_limit, 4)),
                    timeout=max(0.2, self.settings.episodic_timeout_seconds),
                )
            except TimeoutError:
                logger.warning("[统一记忆] 情景检索超时，本轮仅使用即时与档案记忆")
                memories = []
            memories = sorted(
                [memory for memory in memories if not in_model_history(memory)],
                key=lambda memory: (
                    self._relevance(query, str(memory.get("text") or "")),
                    float(memory.get("retrieval_score") or 0),
                    float(memory.get("created_at") or 0),
                ),
                reverse=True,
            )
        event_candidates: list[dict[str, Any]] = []
        for event in events:
            event_id = str(event.get("event_id") or "").strip()
            fact = str(event.get("canonical_fact") or "").strip()
            if not event_id or not fact:
                continue
            event_candidates.append(
                {
                    "recall_key": f"event:{event_id}",
                    "source_kind": "event",
                    "event_id": event_id,
                    "memory_id": "",
                    "text": fact[:420],
                    "observed_at": float(event.get("observed_at") or 0),
                    "subject_id": str(event.get("subject_id") or ""),
                    "metadata": self._metadata(event),
                }
            )
            # At most two own and four counterpart facts could be rendered by
            # the existing packet limits, so judging more candidates only adds
            # latency without increasing useful recall coverage.
            if len(event_candidates) >= 6:
                break
        episodic_candidates = [
            {
                "recall_key": f"episodic:{str(memory.get('memory_id') or '')}",
                "source_kind": "episodic",
                "memory_id": str(memory.get("memory_id") or ""),
                "event_id": "",
                "text": str(memory.get("text") or "")[:420],
                "observed_at": float(memory.get("created_at") or 0),
                "metadata": memory.get("metadata") or {},
            }
            for memory in memories[:episodic_limit]
            if str(memory.get("memory_id") or "") and str(memory.get("text") or "").strip()
        ]
        if include_causal_recall:
            foreground_recall_keys, background_cues, causal_trace = await self._filter_causal_recall(
                viewer_id=viewer_id,
                query=query,
                candidates=[*event_candidates, *episodic_candidates],
            )
        else:
            # The proactive caller has a sub-second budget. Keep stable profiles
            # and explicit recent relay facts; historical events require the
            # slower causal judge and must not masquerade as current state here.
            foreground_recall_keys, background_cues, causal_trace = set(), [], []
        recall_trace.extend(causal_trace)
        if background_cues:
            cue_text = "；".join(
                RELATIONSHIP_BACKGROUND_CUES[cue]
                for cue in background_cues
                if cue in RELATIONSHIP_BACKGROUND_CUES
            )
            if cue_text:
                lines.append(
                    "互动关系背景（仅用于理解语气、指代和默认常识；不得主动讲出或改写任何具体旧事）："
                    + cue_text
                )
        selected_event_counts = {"own": 0, "counterpart": 0}
        for event in events:
            event_id = str(event.get("event_id") or "").strip()
            if f"event:{event_id}" not in foreground_recall_keys:
                continue
            subject_id = str(event.get("subject_id") or "")
            bucket = "own" if subject_id == viewer_id else "counterpart"
            bucket_limit = 2 if bucket == "own" else self.settings.recent_event_limit
            if selected_event_counts[bucket] >= bucket_limit:
                continue
            source_turn_id = str(event.get("source_turn_id") or "")
            source_turn = (
                self.store.get_raw_turn(source_turn_id) if source_turn_id else None
            )
            if source_turn:
                source_text = str(source_turn.get("text") or "").strip()
                if source_text and (
                    source_text == query.strip() or source_text in query
                ):
                    continue
            fact = str(event.get("canonical_fact") or "").strip()
            if not fact or fact in seen:
                continue
            name = self.id_to_name.get(subject_id, "另一位主人")
            rendered = self._render_event_fact(
                event,
                name=name,
                own_event=subject_id == viewer_id,
            )
            if not rendered:
                continue
            lines.append(rendered)
            seen.add(fact)
            selected_event_counts[bucket] += 1
            event_ids.append(event_id)
            facts.append(
                self._fact_record(
                    event,
                    viewer_id=viewer_id,
                    source_kind="event",
                    text=fact,
                )
            )
            if source_turn_id:
                covered_turn_ids.add(source_turn_id)

        for event in group_events:
            fact = str(event.get("canonical_fact") or "").strip()
            if not fact or fact in seen:
                continue
            metadata = self._metadata(event)
            participants = [
                str(value).strip()
                for value in (metadata.get("participants") or [])
                if str(value).strip()
            ]
            participant_label = "、".join(participants[:3])
            suffix = f"（涉及：{participant_label}）" if participant_label else ""
            rendered = self._render_event_fact(
                event,
                name=f"群聊里最近记住的事{suffix}",
                own_event=False,
            )
            if not rendered:
                continue
            lines.append(rendered)
            seen.add(fact)
            event_ids.append(str(event.get("event_id")))
            facts.append(
                self._fact_record(
                    event,
                    viewer_id=viewer_id,
                    source_kind="group_event",
                    text=fact,
                    quote_only=True,
                )
            )
            source_turn_id = str(event.get("source_turn_id") or "")
            if source_turn_id:
                covered_turn_ids.add(source_turn_id)

        raw_turns: list[dict[str, Any]] = []
        if include_raw_turns and counterpart_relevant:
            raw_turns = self.store.latest_shared_turns(
                exclude_speaker_id=viewer_id,
                since=now - self.settings.raw_retention_hours * 3600,
                # A conversational exchange has a user row and a dog row.
                # Keep roughly the same number of exchanges after retaining
                # both roles instead of showing only one side of the chat.
                limit=max(1, self.settings.recent_raw_limit * 2),
            )
        raw_turns = sorted(
            raw_turns,
            key=lambda item: float(item.get("created_at") or 0),
        )

        def display_name(identifier: str) -> str:
            value = str(identifier or "").strip()
            if value == PET_SUBJECT_ID:
                return "小金毛"
            return self.id_to_name.get(value, "另一位主人")

        if raw_turns:
            lines.append(
                "共享聊天记录（另一段聊天的最近原话，按时间；只作历史，不自动改成当前话题）："
            )
        for turn in raw_turns:
            if in_model_history(turn):
                continue
            if str(turn.get("turn_id") or "") in covered_turn_ids:
                continue
            raw = str(turn.get("text") or "").strip()
            # Keep the persisted raw turn untouched, but do not feed standalone
            # assistant stage directions back as a style example.
            if (
                str(turn.get("role") or "").lower() == "assistant"
                or str(turn.get("speaker_id") or "") == PET_SUBJECT_ID
            ):
                raw = _sanitize_memory_text(raw)
            if not raw or raw in seen:
                continue
            if len(raw) > 180:
                raw = raw[:177].rstrip() + "..."
            created_at = float(turn.get("created_at") or 0)
            stamp = (
                time.strftime("%m-%d %H:%M", time.localtime(created_at))
                if created_at
                else "时间未知"
            )
            speaker = display_name(str(turn.get("speaker_id") or ""))
            recipient = display_name(str(turn.get("recipient_id") or ""))
            lines.append(f"- [{stamp}] {speaker}→{recipient} 原话：{raw}")
            seen.add(raw)
            facts.append(
                self._fact_record(
                    turn,
                    viewer_id=viewer_id,
                    source_kind="raw_turn",
                    text=raw,
                    quote_only=True,
                )
            )

        group_turns: list[dict[str, Any]] = []
        if include_raw_turns and group_relevant:
            group_turns = self.store.latest_group_turns(
                group_id=None,
                since=now - self.settings.group_raw_retention_hours * 3600,
                limit=1,
            )
        for turn in group_turns:
            if in_model_history(turn):
                continue
            if str(turn.get("turn_id") or "") in covered_turn_ids:
                continue
            raw = str(turn.get("text") or "").strip()
            if not raw or raw in seen:
                continue
            metadata = self._metadata(turn)
            speaker_name = str(metadata.get("speaker_name") or "群友").strip()
            if len(raw) > 180:
                raw = raw[:177].rstrip() + "..."
            lines.append(f"- 群聊里{speaker_name}最近说：{raw}")
            seen.add(raw)

        own_turns = (
            self.store.latest_own_turns(
                speaker_id=viewer_id,
                since=now - min(self.settings.raw_retention_hours * 3600, 2 * 3600),
                limit=max(1, int(self.settings.recent_raw_limit or 1)),
            )
            if include_raw_turns
            else []
        )
        raw_recall_limit = max(1, int(self.settings.recent_raw_limit or 1))
        ranked_own_turns = sorted(
            own_turns,
            key=lambda turn: (
                self._relevance(query, str(turn.get("text") or "")),
                float(turn.get("created_at") or 0),
            ),
            reverse=True,
        )
        selected_raw_turns = 0
        for turn in ranked_own_turns:
            if in_model_history(turn):
                continue
            if str(turn.get("turn_id") or "") in covered_turn_ids:
                continue
            raw = str(turn.get("text") or "").strip()
            if self._is_media_placeholder(raw):
                continue
            if (
                not raw
                or raw == query.strip()
                or raw in query
                or raw in seen
                or self._relevance(query, raw) < 0.12
            ):
                continue
            if len(raw) > 180:
                raw = raw[:177].rstrip() + "..."
            name = self.id_to_name.get(viewer_id, "当前主人")
            lines.append(f"- {name}前面刚说：{raw}")
            seen.add(raw)
            facts.append(
                self._fact_record(
                    turn,
                    viewer_id=viewer_id,
                    source_kind="raw_turn",
                    text=raw,
                    quote_only=True,
                )
            )
            selected_raw_turns += 1
            if selected_raw_turns >= raw_recall_limit:
                break

        profile_owner_ids = [viewer_id, "shared"]
        if counterpart_relevant:
            profile_owner_ids = [*self.settings.tracked_users, "shared"]
        profiles = self.store.profile_facts(
            owner_ids=profile_owner_ids, statuses=("active",), limit=2000
        )
        # Visual observations help find personal facts, but are never user claims
        # and must not change causal-event retrieval or cross-window access.
        profile_query = query + ("\n" + visual_hints[:2400] if visual_hints else "")
        scored_profiles: list[tuple[float, dict[str, Any]]] = []
        profile_lines: list[str] = []
        for fact in profiles:
            if in_model_history(fact):
                continue
            visibility = str(fact.get("visibility") or "shared")
            if visibility != "shared" and visibility != f"private:{viewer_id}":
                continue
            # Behaviour directives are historical control text, not facts about
            # people or shared events. Never let them re-enter the prompt while
            # old records are being physically removed from the store.
            if str(fact.get("kind") or "").strip().lower() == "directive":
                continue
            text = str(fact.get("text") or "").strip()
            if not text:
                continue
            score = self._relevance(profile_query, text)
            kind = str(fact.get("kind"))
            stable_background, _ = self._stable_profile_payload(fact)
            if score == 0 and not stable_background:
                continue
            if stable_background:
                score += 0.2
            if bool(fact.get("pinned")):
                score += 0.1
            if kind == "directive":
                score += 0.3
            score += min(0.15, int(fact.get("importance") or 1) * 0.03)
            scored_profiles.append((score, fact))
        scored_profiles.sort(key=lambda item: item[0], reverse=True)
        for score, fact in scored_profiles[: self.settings.profile_limit]:
            if score < 0.12 and lines:
                continue
            text = str(fact.get("text") or "").strip()
            if text in seen:
                continue
            label = {
                "directive": "要求",
                "preference": "喜好",
                "habit": "习惯",
                "fact": "档案",
            }.get(str(fact.get("kind")), "档案")
            owner_id = str(fact.get("owner_id") or "")
            if owner_id not in {viewer_id, "shared"}:
                owner_name = self.id_to_name.get(owner_id, "另一位主人")
                label = f"{owner_name}{label}"
            stable_background, payload = self._stable_profile_payload(fact)
            if stable_background:
                profile_lines.append(f"- {label}（稳定背景，不证明此刻正在发生）：{text}")
            else:
                profile_lines.append(f"- {label}：{text}")
            seen.add(text)
            facts.append(
                {**self._fact_record(
                    fact,
                    viewer_id=viewer_id,
                    source_kind="profile",
                    text=text,
                    subject_id=owner_id,
                    speaker_id=owner_id,
                    quote_only=True,
                ), "background_eligible": stable_background,
                 "profile_revision": float(fact.get("updated_at") or 0),
                 "evidence_sources": payload.get("evidence_sources") or {}}
            )

        for memory in memories[:episodic_limit]:
            memory_id = str(memory.get("memory_id") or "")
            if f"episodic:{memory_id}" not in foreground_recall_keys:
                continue
            text = str(memory.get("text") or "").strip()
            if not text or text in seen:
                continue
            lines.append(f"- 过去共同经历：{text}")
            seen.add(text)
            facts.append(
                self._fact_record(
                    memory,
                    viewer_id=viewer_id,
                    source_kind="episodic",
                    text=text,
                    quote_only=True,
                )
            )

        if not lines and not profile_lines and not cross_channel_notes and not work_notes:
            return MemoryPacket(recall_trace=recall_trace)
        header = (
            "<小金毛统一记忆>\n"
            "这是同一只小狗已经知道的事实。当前消息和最近明确说过的内容优先；"
            "时间、数字、人物和否定必须连续理解。只在相关时自然使用，不要逐条复述，"
            "不要因为记忆改变原本的小狗语气。若已有仍有效的当前活动，就沿着它接话，"
            "不要又问对方在干嘛。跨会话原话只描述它原本的对象和事件；除非当前消息明确指向同一对象、"
            "同一作品或同一事件，不得把它改写成对当前消息的评价或经历。若出现“刚刚转告的最新结果”，"
            "它只在本次短窗口内代表当前事实，不得用更早聊天记录替换或反驳它。标为“待确认计划”的内容"
            "不是已发生事实，不能据此补造地点、照片、结果或反馈；只有“确认发生的近况”才可这样使用。\n"
        )
        # Place compact work evidence before the longer profile and history lines.
        body = "\n".join([*work_notes, *profile_lines, *cross_channel_notes, *lines])
        footer = "\n</小金毛统一记忆>"
        max_chars = max(0, int(self.settings.memory_card_max_chars))
        if max_card_chars is not None:
            max_chars = min(max_chars, max(0, int(max_card_chars)))
        text = _context_sanitizer.fit_memory_card(header + body + footer, max_chars)
        return MemoryPacket(
            text=text,
            event_ids=event_ids,
            facts=facts,
            background_cues=background_cues,
            recall_trace=recall_trace,
        )
