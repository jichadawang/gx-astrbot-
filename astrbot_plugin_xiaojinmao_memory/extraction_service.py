from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from collections.abc import Callable
from typing import Any

from astrbot.api import logger
from astrbot.core.utils.xiaojinmao_llm_ledger import tracked_text_chat

from .memory_models import MemoryEvent, ShareCandidate
from .memory_store import UnifiedMemoryStore
from .profile_service import ProfileService
from .settings import MemorySettings


EXTRACTION_PROMPT = """你在为同一只小金毛整理两位主人的共享记忆。
下面全部是同一位主人刚刚亲口说的话。只提炼关于这位主人的真实新情况，不要分析小金毛的回复风格。

说话人：{speaker_name}
提炼提醒：{quote_notice}
近期原话：
{conversation}

输出 JSON 数组。每项字段：
- topic_key：稳定、简短的主题键，例如“回学校计划”“当前心情”“正在吃饭”
- kind：activity|mood|condition|plan|location|relationship|other
- fact：客观第三人称事实，必须保留明确时间、数字、人物和否定，不写“汪”等口癖
- temporal_state：planned|ongoing|completed|cancelled|unknown。计划、承诺或尚未发生的安排为 planned；正在发生的活动为 ongoing；已明确完成或得到结果的事为 completed；明确不再进行的安排为 cancelled。
- resolves_plan_topic：若这条事实明确表明某个较早计划已经开始、完成或取消，填写那个计划的 topic_key；否则留空。不能只因时间过去就猜测计划已经发生。
- participants：这项事实涉及的人物名称数组；relationship 必须列全双方，使用“老大”“姐姐”“小金毛”这类不含歧义的名称，不能只写“老大”
- valid_hours：事实有效小时数；活动1-3，心情4-12，身体状况24-72，计划直到发生可填24-720
- share_worthy：是否像小狗知道后会忍不住马上告诉另一位主人
- priority：0到1，心情、重要计划和共同关心的事较高，普通琐事较低
- profile_candidate：是否可能是长期稳定习惯、喜好、要求或事实
- profile_kind：directive|preference|habit|fact
- profile_importance：1到5
- profile_basis：explicit_stable|observation|none。explicit_stable 仅用于说话人明确陈述自己的稳定身份、当前持续生活阶段、喜好或通常规律；不能从一次活动、你的推测、计划或他人话语升级得出。observation 是可积累但尚未确认的规律观察。
- profile_evidence_quotes：支撑长期候选的说话人原话连续摘录数组；不要引用消息、系统说明或改写文字。没有可核验原话时 profile_candidate=false。
- profile_match_id：若候选延续或更正下方已有的同一项长期背景，填写那个fact_id，否则留空。按语义和人物关联，不要求措辞相同；生活阶段改变或否定旧规律时 is_correction=true。一次例外不是规律改变。
- is_correction：主人是否在明确纠正过去说法，例如“不是A，是B”
- independent_current_fact：这项事实是否直接来自说话人本人的非引用表达；若只是对小金毛旧话的笑、附和、评价或回答，必须为 false

规则：
1. 只输出对以后有帮助的新事实；“嗯、好的、哈哈”等不要输出。
2. 问句、对小狗的称呼、单纯评价小狗，不算主人的近况。
3. 多句话说同一件事要合并，不要逐句输出。
4. 一次性状态不能误标为长期档案。
5. 不猜测，没有可提炼内容就输出 []。
6. share_worthy 只能用于刚刚出现、对另一位主人可能尚未知晓且短时间内有情绪或行动价值的新变化。
   长期背景、旧计划、稳定喜好/习惯、普通“在学习/在家”、以及只是在复述早已知道的事实，固定为 false。
7. 引用的小金毛原话只是当前对话的背景，不是说话人亲口陈述的事实。对引用内容的笑、附和、打趣、评价或回答，不是可跨主人分享的新近况。
8. 计划、承诺、猜测和将来动作不是已发生事实；除非主人后来明确确认、给出实际结果或提供对应内容，不能写成 ongoing 或 completed。
只输出 JSON，不要解释。"""

GROUP_EXTRACTION_PROMPT = """你在为同一只小金毛整理一个 QQ 群的共同记忆。
下面是同一个群在短时间内的连续消息。请只提炼以后确实有帮助的群聊事实、未完话题、共同玩笑和关系变化。
不要把普通寒暄、单次口嗨或模型口癖当成长期事实，也不要臆测群成员的真实意图。

群聊消息：
{conversation}

输出 JSON 数组。每项字段：
- topic_key：稳定、简短的主题键
- kind：activity|mood|condition|plan|location|relationship|other
- fact：客观第三人称事实，明确写出相关人物
- temporal_state：planned|ongoing|completed|cancelled|unknown。未发生安排为 planned；明确正在发生为 ongoing；明确已经完成或得到结果为 completed；明确取消为 cancelled。
- resolves_plan_topic：若这条事实明确开始、完成或取消了较早计划，填写那个计划的 topic_key；否则留空。
- participants：参与这段事实的人物名称数组
- valid_hours：事实有效小时数；普通话题1-24，计划和关系变化可填24-720
- share_worthy：固定为 false；群聊已经属于共同记忆，不要再次生成跨主人分享任务
- priority：0到1
- profile_candidate：固定为 false；群聊内容不直接写入个人长期档案
- profile_kind：other
- profile_importance：1
- is_correction：是否明确纠正了之前的说法

规则：
1. 多条消息说同一件事只合并成一项。
2. 保留真实参与者和未完结话题，不要输出“大家聊了聊天”这种空泛总结。
3. 没有可提炼内容就输出 []。
4. 计划、承诺或猜测不等于已经发生；没有明确后续证据时不得写成 ongoing 或 completed。
只输出 JSON，不要解释。"""


class ExtractionService:
    @staticmethod
    def _strip_qq_reference_context(raw: str) -> tuple[str, bool]:
        """Parse QQ's rendered reference envelope, not conversational keywords.

        References may contain a nickname, multiple lines and nested brackets.
        Preserve the stored raw record; only the extraction view removes them.
        """
        parts: list[str] = []
        cursor = 0
        had_reference = False
        while True:
            start = raw.find("[引用消息", cursor)
            if start < 0:
                parts.append(raw[cursor:])
                break
            opening = start + len("[引用消息")
            if raw[opening:opening + 1] not in {"(", "]"}:
                parts.append(raw[cursor:opening])
                cursor = opening
                continue
            depth = 1
            end = opening
            while end < len(raw):
                if raw[end] == "[":
                    depth += 1
                elif raw[end] == "]":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            if depth or (raw[opening] == "(" and raw[end - 1] != ")"):
                raise ValueError("QQ引用消息边界不完整，禁止作为主人原话提炼")
            parts.append(raw[cursor:start])
            cursor = end + 1
            had_reference = True
        text = "".join(parts)
        if had_reference:
            notice = "[系统提示：以上引用的消息是你(助手)之前发送的内容，不是用户说的话]"
            text = text.replace(notice, "")
        return text.strip(), had_reference

    def __init__(
        self,
        *,
        store: UnifiedMemoryStore,
        settings: MemorySettings,
        provider_getter: Callable[[], Any],
        profile_service: ProfileService,
    ):
        self.store = store
        self.settings = settings
        self.provider_getter = provider_getter
        self.profile_service = profile_service
        self._tasks: dict[tuple[str, str], asyncio.Task] = {}
        self._pending_batches: dict[tuple[str, str], dict[str, float | int]] = {}

    def schedule(self, speaker_id: str, visibility: str) -> None:
        task_key = (speaker_id, visibility)
        now = time.monotonic()
        pending = self._pending_batches.setdefault(
            task_key,
            {"count": 0, "first_at": now, "last_at": now},
        )
        if int(pending.get("count", 0) or 0) <= 0:
            pending["first_at"] = now
        pending["count"] = int(pending.get("count", 0) or 0) + 1
        pending["last_at"] = now

        previous = self._tasks.get(task_key)
        if previous and not previous.done():
            return
        task = asyncio.create_task(self._batch_extract_worker(speaker_id, visibility))
        self._tasks[task_key] = task
        task.add_done_callback(
            lambda done, key=task_key: self._consume_task(key, done)
        )

    def _consume_task(
        self, task_key: tuple[str, str], task: asyncio.Task
    ) -> None:
        if self._tasks.get(task_key) is task:
            self._tasks.pop(task_key, None)
            self._pending_batches.pop(task_key, None)
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error:
            logger.error(
                f"[统一记忆] 后台提炼任务失败({task_key[0]}/{task_key[1]}): {error}"
            )

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        self._tasks.clear()
        self._pending_batches.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _batch_extract_worker(self, speaker_id: str, visibility: str) -> None:
        task_key = (speaker_id, visibility)
        while True:
            pending = self._pending_batches.get(task_key)
            if not pending:
                return
            count = max(0, int(pending.get("count", 0) or 0))
            if count <= 0:
                return

            now = time.monotonic()
            min_turns = max(1, int(self.settings.extraction_min_turns))
            quiet_delay = max(1.0, float(self.settings.extraction_debounce_seconds))
            max_wait = max(
                quiet_delay,
                float(self.settings.extraction_max_wait_seconds),
            )
            if count >= min_turns:
                due_at = float(pending.get("last_at", now) or now) + quiet_delay
            else:
                due_at = float(pending.get("first_at", now) or now) + max_wait
            if due_at > now:
                await asyncio.sleep(due_at - now)
                continue

            batch_count = count
            pending["count"] = 0
            pending["first_at"] = 0.0
            pending["last_at"] = 0.0
            logger.info(
                f"[统一记忆] 批量提炼触发({speaker_id}/{visibility}): "
                f"合并 {batch_count} 个对话轮次"
            )
            await self._extract_recent(speaker_id, visibility)

    @classmethod
    def _private_extraction_texts(cls, turns: list[dict[str, Any]]) -> tuple[list[str], bool]:
        """Keep referenced messages outside extraction, never as owner speech."""
        texts: list[str] = []
        has_quoted_pet_message = False
        for row in turns:
            raw = str(row.get("text") or "").strip()
            text, had_reference = cls._strip_qq_reference_context(raw)
            has_quoted_pet_message = has_quoted_pet_message or had_reference
            text = text.strip()
            if text:
                texts.append(text)
        return texts, has_quoted_pet_message

    async def _extract_recent(self, speaker_id: str, visibility: str) -> None:
        since = time.time() - 10 * 60
        is_group = speaker_id.startswith("group:")
        if is_group:
            turns = self.store.recent_raw_turns_for_session(
                session_id=speaker_id,
                visibility=visibility,
                since=since,
                limit=24,
            )
        else:
            turns = self.store.recent_raw_turns_for_speaker(
                speaker_id=speaker_id,
                visibility=visibility,
                since=since,
                limit=12,
            )
        if not turns:
            return
        if is_group:
            texts = []
            for row in turns:
                metadata = self._parse_metadata(row.get("metadata"))
                speaker = str(metadata.get("speaker_name") or row.get("speaker_id") or "群友")
                role = "小金毛" if row.get("role") == "assistant" else speaker
                text = str(row.get("text") or "").strip()
                if text:
                    texts.append(f"{role}：{text}")
        else:
            texts, has_quoted_pet_message = self._private_extraction_texts(turns)
        if is_group:
            has_quoted_pet_message = False
        texts = [text for text in texts if text]
        trivial_texts = texts
        if is_group:
            # Group lines carry a display label for the LLM, but triviality is
            # about the message body rather than the label itself.
            trivial_texts = [text.split("：", 1)[-1].strip() for text in texts]
        if not texts or all(self._looks_trivial(text) for text in trivial_texts):
            return
        provider = self.provider_getter()
        if provider is None:
            logger.warning("[统一记忆] 无可用 LLM，保留原话并等待后续提炼")
            return
        speaker_name = self.settings.tracked_users.get(speaker_id, speaker_id)
        if is_group:
            prompt = GROUP_EXTRACTION_PROMPT.format(
                conversation="\n".join(f"- {text}" for text in texts),
            )
        else:
            quote_notice = (
                "本批消息中出现过引用的历史消息；引用已经从下方说话人原话中剥离。"
                "只把说话人自己的新事实当作候选，单纯回应引用时必须 independent_current_fact=false。"
                if has_quoted_pet_message
                else "本批没有引用的历史消息。"
            )
            prompt = EXTRACTION_PROMPT.format(
                speaker_name=speaker_name,
                conversation="\n".join(f"- {text}" for text in texts),
                quote_notice=quote_notice,
            )
            catalog = [
                {"fact_id": row["fact_id"], "kind": row["kind"], "text": row["text"]}
                for row in self.store.profile_facts(
                    owner_ids=[speaker_id], statuses=("active", "pending"), limit=100,
                )
                if row.get("visibility", "shared") == visibility
            ]
            prompt += "\n同一说话人已有长期背景（只用于关联和核对，不是新事实）：\n" + json.dumps(
                catalog, ensure_ascii=False,
            )
        response = await tracked_text_chat(
            provider,
            module="memory",
            operation="shared_fact_extraction",
            target=speaker_id,
            route="memory_extraction",
            trigger="episodic_fact_batch",
            prompt=prompt, contexts=[], func_tool=None
        )
        raw = (getattr(response, "completion_text", "") or "").strip()
        items = self._parse_json_array(raw)
        if items is None:
            raise ValueError("memory extraction json missing")
        source_turn_id = str(turns[-1]["turn_id"])
        for item in items[:6]:
            item = dict(item)
            if not is_group and item.get("profile_candidate") is True:
                item["_profile_evidence"] = self._profile_evidence_for_item(turns, item)
            self._save_extracted_item(
                speaker_id=speaker_id,
                visibility=visibility,
                source_turn_id=source_turn_id,
                raw_text="\n".join(texts),
                item=item,
                allow_owner_sharing=not is_group,
                has_quoted_pet_message=has_quoted_pet_message,
            )

    @classmethod
    def _profile_evidence_for_item(cls, turns: list[dict[str, Any]], item: dict[str, Any]) -> list[dict]:
        """Bind model-selected profile quotes to actual owner turns, not batch IDs."""
        quotes = item.get("profile_evidence_quotes")
        if not isinstance(quotes, list):
            return []
        quotes = [quote.strip() for quote in quotes if isinstance(quote, str) and quote.strip()]
        evidence = []
        for row in turns:
            if row.get("role", "user") != "user" or not row.get("turn_id"):
                continue
            text, _ = cls._strip_qq_reference_context(str(row.get("text") or ""))
            matching = [quote for quote in quotes if quote in text]
            if matching:
                evidence.append({
                    "turn_id": str(row["turn_id"]),
                    "quote": max(matching, key=len),
                    "observed_at": float(row.get("created_at") or 0),
                })
        return evidence

    @staticmethod
    def _parse_metadata(raw: Any) -> dict[str, Any]:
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
    def _looks_trivial(text: str) -> bool:
        compact = re.sub(r"[\s，。！？!?~～]+", "", text)
        return compact in {
            "嗯",
            "嗯呢",
            "好",
            "好的",
            "好呀",
            "行",
            "可以",
            "哈哈",
            "哈哈哈",
            "嘿嘿",
            "晚安",
            "早安",
        }

    @staticmethod
    def _parse_json_array(raw: str) -> list[dict[str, Any]] | None:
        if not raw:
            return None
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(data, list):
            return None
        return [item for item in data if isinstance(item, dict)]

    @staticmethod
    def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
        try:
            return max(low, min(high, float(value)))
        except (TypeError, ValueError):
            return fallback

    def _save_extracted_item(
        self,
        *,
        speaker_id: str,
        visibility: str,
        source_turn_id: str,
        raw_text: str,
        item: dict[str, Any],
        allow_owner_sharing: bool = True,
        has_quoted_pet_message: bool = False,
    ) -> None:
        fact = str(item.get("fact") or "").strip()
        topic_key = str(item.get("topic_key") or fact[:30]).strip()
        kind = str(item.get("kind") or "other").strip().lower()
        if not fact or not topic_key:
            return
        if kind not in {
            "activity",
            "mood",
            "condition",
            "plan",
            "location",
            "relationship",
            "other",
        }:
            kind = "other"
        temporal_state = str(item.get("temporal_state") or "").strip().lower()
        if temporal_state not in {
            "planned", "ongoing", "completed", "cancelled", "unknown"
        }:
            temporal_state = "planned" if kind == "plan" else "unknown"
        resolves_plan_topic = str(item.get("resolves_plan_topic") or "").strip()[:80]
        independent_current_fact = item.get("independent_current_fact") is True or str(
            item.get("independent_current_fact") or ""
        ).strip().lower() == "true"
        if has_quoted_pet_message and not independent_current_fact:
            logger.info(
                "[统一记忆] 跳过引用后的非独立反应，不生成事实或跨主人分享: "
                f"speaker={speaker_id} topic={topic_key[:30]}"
            )
            return
        participants = [
            str(value)[:80]
            for value in (item.get("participants") or [])
            if str(value).strip()
        ][:8]
        if kind == "relationship" and (
            len(participants) < 2 or any(value.strip() == "老大" for value in participants)
        ):
            logger.info(
                "[统一记忆] 关系事实缺少无歧义的人物绑定，不写入事件: "
                f"speaker={speaker_id} topic={topic_key[:30]}"
            )
            return
        now = time.time()
        # Event deduplication must not short-circuit independent profile
        # learning. ProfileService deduplicates by the actual quoted turn IDs.
        if allow_owner_sharing and item.get("profile_candidate") is True:
            if item.get("_profile_evidence"):
                self.profile_service.ingest_candidate(
                    speaker_id=speaker_id, topic_key=topic_key, item=item,
                    now=now, visibility=visibility,
                )
            else:
                logger.warning(
                    "[统一记忆] 长期候选缺少可核验原话来源，保留事件但不更新档案: speaker=%s topic=%s",
                    speaker_id, topic_key[:30],
                )
        valid_hours = self._clamp(
            item.get("valid_hours"), 0.5, 720.0, self.settings.share_default_expiry_hours
        )
        event_key = hashlib.sha256(
            f"{speaker_id}\0{kind}\0{topic_key}".encode("utf-8")
        ).hexdigest()[:20]
        event_id = f"event:{event_key}"
        previous = self.store.get_event(event_id)
        if previous and str(previous.get("canonical_fact") or "").strip() == fact:
            previous_metadata = previous.get("metadata") or {}
            if isinstance(previous_metadata, str):
                try:
                    previous_metadata = json.loads(previous_metadata)
                except json.JSONDecodeError:
                    previous_metadata = {}
            previous_state = str(
                previous_metadata.get("temporal_state") or "unknown"
            ).strip().lower() if isinstance(previous_metadata, dict) else "unknown"
            previous_resolution = str(
                previous_metadata.get("resolves_plan_topic") or ""
            ).strip() if isinstance(previous_metadata, dict) else ""
            if (
                str(previous.get("status") or "") == "active"
                and previous_state == temporal_state
                and previous_resolution == resolves_plan_topic
            ):
                return
        version = int(previous.get("version") or 0) + 1 if previous else 1
        event = MemoryEvent(
            event_id=event_id,
            subject_id=speaker_id,
            speaker_id=speaker_id,
            recipient_id="xiaojinmao",
            kind=kind,
            canonical_fact=fact,
            raw_text=raw_text,
            visibility=visibility,
            event_time=now,
            observed_at=now,
            valid_until=now + valid_hours * 3600,
            confidence=0.82,
            source_turn_id=source_turn_id,
            version=version,
            status="superseded" if temporal_state == "cancelled" else "active",
            supersedes=event_id if previous else None,
            metadata={
                "topic_key": topic_key,
                "temporal_state": temporal_state,
                "resolves_plan_topic": resolves_plan_topic,
                "source": "shared_extraction",
                "has_quoted_pet_message": has_quoted_pet_message,
                "independent_current_fact": independent_current_fact,
                "participants": participants,
            },
        )
        self.store.upsert_event(event)
        if resolves_plan_topic and temporal_state in {
            "ongoing", "completed", "cancelled"
        }:
            self.store.supersede_active_plan(
                subject_id=speaker_id,
                topic_key=resolves_plan_topic,
                resolved_by_event_id=event_id,
                exclude_event_id=event_id,
            )

        share_validity_limit = max(
            0.5, float(self.settings.share_candidate_max_fact_valid_hours)
        )
        is_fresh_share = (
            allow_owner_sharing
            and visibility == "shared"
            and bool(item.get("share_worthy", False))
            and valid_hours <= share_validity_limit
        )
        if is_fresh_share:
            priority = self._clamp(item.get("priority"), 0.0, 1.0, 0.72)
            share_expires_at = min(
                event.valid_until or now + self.settings.share_candidate_max_age_seconds,
                now + self.settings.share_candidate_max_age_seconds,
            )
            for target_id in self.settings.tracked_users:
                if target_id == speaker_id:
                    continue
                delay = random.uniform(
                    self.settings.share_not_before_min_seconds,
                    self.settings.share_not_before_max_seconds,
                )
                candidate = ShareCandidate(
                    candidate_id=f"share:{event_id}:{target_id}:{version}",
                    event_id=event_id,
                    subject_id=speaker_id,
                    target_id=target_id,
                    topic=fact,
                    priority=max(0.65, priority),
                    created_at=now,
                    not_before=now + delay,
                    expires_at=share_expires_at,
                    version=version,
                )
                self.store.queue_share_candidate(candidate)

