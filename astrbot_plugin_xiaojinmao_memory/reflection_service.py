from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import datetime
from typing import Any, Callable

from astrbot.api import logger
from astrbot.core.utils.xiaojinmao_context_sanitizer import (
    sanitize_assistant_history_text,
    sanitize_memory_text,
)
from astrbot.core.utils.xiaojinmao_llm_ledger import tracked_text_chat

from .episodic_service import EpisodicMemoryService
from .memory_store import UnifiedMemoryStore
from .settings import MemorySettings


REFLECTION_PROMPT = """你在为同一只小金毛整理两位主人共同生活的长期情景记忆。
当前日期：{current_date}
下面按时间排列的是近期对话。主人原话是事实来源；小金毛回复只能帮助理解上下文，不能把小金毛的猜测、口癖、道歉、动作旁白或错误当成主人事实。

{conversation}

只输出一个 JSON 对象：
- should_store：是否形成一条以后确实有帮助的共同经历
- memory：客观第三人称摘要，保留明确时间、数字、人物和否定，不写“汪”等口癖
- key_facts：事实数组
- topics：主题数组
- participants：人物数组
- importance：0到1
- memory_scope：durable / temporary / none
- emotion_evidence：数组，最多8项；每项为 subject_id、source_turn_id、quote（逐字原话）、mode（explicit/inferred/unknown）、emotions（允许未知或混合情绪的数组）。
- unfinished_items：数组，最多8项；每项为 subject_id、source_turn_id、quote（逐字原话）、item、status（open/resolved/withdrawn/unknown）。

规则：
1. 短暂寒暄、重复内容、模型故障和小金毛自己说错的话不形成长期记忆。
2. 计划与已发生事实必须区分；过期计划不得描述成当前状态。
3. 不猜测，不评价谁笨，不模仿任何人的说话语气，也不把括号动作或舞台说明写进 memory。
4. 没有值得保存的共同经历时，should_store=false，memory 留空。
5. memory_scope=durable 只能用于跨时间仍有价值的事实：稳定偏好、长期关系、明确的长期计划或其结果、反复出现的变化。
6. 当天的身体不适、治疗/恢复、吃饭、外出、睡眠、当前状态或普通且已结束的日常事件属于 temporary；它们可用于当天对话，但不进入长期情景记忆。
7. 只有 memory_scope=durable 时 should_store 才能为 true；其他情况应为 false。
8. 无论是否存长期记忆，都返回两个证据数组；没有证据就空数组，不编造情绪。明确表达与推测必须区分，引用他人的情绪不属于说话人；不知道对应谁就subject_id=unknown。
9. 未完结事项按同一个人的最新完整意思更新；后文纠正、撤回或自然收尾优先。不把小狗的提议当成用户任务，不串用另一位主人的状态或私聊。情绪证据只是可撤回的当时观察，不是永久人物结论。
只输出 JSON，不要解释。"""


class ReflectionService:
    def __init__(
        self,
        *,
        store: UnifiedMemoryStore,
        settings: MemorySettings,
        provider_getter: Callable[[], Any],
        episodic_service: EpisodicMemoryService,
    ):
        self.store = store
        self.settings = settings
        self.provider_getter = provider_getter
        self.episodic_service = episodic_service
        self._task: asyncio.Task | None = None

    def schedule(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = asyncio.create_task(self._debounced_reflect())
        self._task.add_done_callback(self._consume_task)

    def _consume_task(self, task: asyncio.Task) -> None:
        if self._task is task:
            self._task = None
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error:
            logger.error(f"[统一记忆] 长期反思任务失败: {error}")

    async def close(self) -> None:
        task = self._task
        self._task = None
        if task and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _debounced_reflect(self) -> None:
        await asyncio.sleep(max(5.0, self.settings.reflection_debounce_seconds))
        await self.reflect_if_due()

    @staticmethod
    def _metadata(row: dict[str, Any]) -> dict[str, Any]:
        raw = row.get("metadata")
        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str) or not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any] | None:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def _reflection_analysis(self, parsed, turns, end_at):
        """Validate source ownership before saving temporary reflection evidence."""
        fields = ("emotion_evidence", "unfinished_items")
        if any(key not in parsed for key in fields):
            logger.error("[MemoryReflection] Attention evidence fields missing")
            return {"status": "missing_fields", "as_of": end_at}
        sources = {
            str(row["turn_id"]): row for row in turns if row.get("role") == "user"
        }
        result = {
            "status": "valid",
            "as_of": end_at,
            "expires_at": end_at + self.settings.raw_retention_hours * 3600,
        }
        for key in fields:
            rows = parsed[key]
            if not isinstance(rows, list) or len(rows) > 8:
                raise ValueError(f"invalid reflection {key} array")
            accepted = []
            for item in rows:
                if not isinstance(item, dict):
                    raise ValueError(f"invalid reflection {key} item")
                source_id = str(item.get("source_turn_id") or "")
                source = sources.get(source_id)
                quote = item.get("quote")
                subject = str(item.get("subject_id") or "")
                if (
                    source is None
                    or not isinstance(quote, str)
                    or not quote
                    or len(quote) > 200
                    or quote not in str(source.get("text") or "")
                    or subject not in {*self.settings.tracked_users, "unknown"}
                ):
                    raise ValueError(f"unattributed reflection {key} evidence")
                speaker = str(source.get("speaker_id") or "")
                source_expires = source.get("expires_at")
                if source_expires is not None:
                    result["expires_at"] = min(result["expires_at"], float(source_expires))
                row = {
                    "subject_id": subject,
                    "source_turn_id": source_id,
                    "quote": quote,
                    "source_speaker_id": speaker,
                    "visibility": source.get("visibility"),
                }
                if key == "emotion_evidence":
                    mode, emotions = item.get("mode"), item.get("emotions")
                    if (
                        mode not in {"explicit", "inferred", "unknown"}
                        or (mode == "explicit" and subject != speaker)
                        or not isinstance(emotions, list)
                        or not 1 <= len(emotions) <= 4
                        or any(
                            not isinstance(value, str) or not value or len(value) > 30
                            for value in emotions
                        )
                    ):
                        raise ValueError("invalid reflection emotion attribution")
                    row.update(mode=mode, emotions=emotions)
                else:
                    status, description = item.get("status"), item.get("item")
                    if (
                        status not in {"open", "resolved", "withdrawn", "unknown"}
                        or subject not in {speaker, "unknown"}
                        or not isinstance(description, str)
                        or not description
                        or len(description) > 180
                    ):
                        raise ValueError("invalid reflection unfinished item")
                    row.update(status=status, item=description)
                accepted.append(row)
            result[key] = accepted
        return result

    def _eligible_turns(self) -> list[dict[str, Any]]:
        since = self.store.latest_reflection_end()
        turns = self.store.conversation_turns_since(
            since,
            limit=max(20, self.settings.reflection_max_turns),
        )
        eligible: list[dict[str, Any]] = []
        for row in turns:
            source = str(self._metadata(row).get("source") or "")
            if source.startswith("owner_profile_buffer") or source.startswith(
                "legacy"
            ):
                continue
            eligible.append(row)
        return eligible

    async def reflect_if_due(self, force: bool = False) -> str | None:
        turns = self._eligible_turns()
        user_turns = [row for row in turns if row.get("role") == "user"]
        if not turns or (
            not force
            and len(user_turns) < max(3, self.settings.reflection_min_user_turns)
        ):
            return None

        start_at = float(turns[0]["created_at"])
        end_at = float(turns[-1]["created_at"])
        batch_seed = "\0".join(str(row["turn_id"]) for row in turns)
        batch_id = "reflection:" + hashlib.sha256(
            batch_seed.encode("utf-8")
        ).hexdigest()[:20]

        provider = self.provider_getter()
        if provider is None:
            error = "没有可用的反思 LLM Provider"
            self.store.record_reflection_run(
                batch_id=batch_id,
                start_at=start_at,
                end_at=end_at,
                turn_count=len(turns),
                status="failed",
                error=error,
            )
            raise RuntimeError(error)

        labels = {**self.settings.tracked_users, "xiaojinmao": "小金毛"}
        conversation_lines: list[str] = []
        for row in turns:
            speaker_id = str(row.get("speaker_id") or "")
            role = str(row.get("role") or "")
            metadata = self._metadata(row)
            label = str(metadata.get("speaker_name") or "").strip()
            if not label:
                label = labels.get(
                    speaker_id, "小金毛" if role == "assistant" else speaker_id
                )
            body = str(row.get("text") or "").strip()
            if role == "assistant":
                body = sanitize_assistant_history_text(body)
            if body:
                conversation_lines.append(
                    f"[{label} speaker_id={speaker_id} turn_id={row['turn_id']} role={role}] {body[:500]}"
                )
        prompt = REFLECTION_PROMPT.format(
            current_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            conversation="\n".join(conversation_lines),
        )

        analysis = None
        try:
            response = await tracked_text_chat(
                provider,
                module="memory",
                operation="long_term_reflection",
                route="memory_reflection",
                trigger="periodic_reflection",
                prompt=prompt,
                contexts=[],
                func_tool=None,
            )
            parsed = self._parse_json_object(
                str(getattr(response, "completion_text", "") or "")
            )
            if parsed is None:
                raise ValueError("reflection json missing")
            analysis = self._reflection_analysis(parsed, turns, end_at)
            raw_should_store = parsed.get("should_store")
            if not isinstance(raw_should_store, bool):
                raise ValueError("reflection should_store must be a JSON boolean")
            should_store = raw_should_store
            raw_memory_scope = parsed.get("memory_scope")
            if not isinstance(raw_memory_scope, str) or not raw_memory_scope.strip():
                raise ValueError("reflection memory_scope missing")
            memory_scope = raw_memory_scope.strip().lower()
            if memory_scope not in {"durable", "temporary", "none"}:
                raise ValueError(f"invalid reflection memory_scope: {memory_scope}")
            memory = sanitize_memory_text(str(parsed.get("memory") or ""))
            if not should_store or not memory:
                self.store.record_reflection_run(
                    batch_id=batch_id,
                    start_at=start_at,
                    end_at=end_at,
                    turn_count=len(turns),
                    status="skipped",
                    analysis=analysis,
                )
                return None
            if memory_scope != "durable":
                self.store.record_reflection_run(
                    batch_id=batch_id,
                    start_at=start_at,
                    end_at=end_at,
                    turn_count=len(turns),
                    status="skipped",
                    error=f"non_durable_scope:{memory_scope}",
                    analysis=analysis,
                )
                logger.info(
                    "[统一记忆] 本轮情景记忆为临时事件，不写入长期记忆: scope=%s",
                    memory_scope,
                )
                return None
            importance = max(0.0, min(1.0, float(parsed.get("importance") or 0.5)))
            memory_id = await self.episodic_service.add_canonical_memory(
                text=memory,
                importance=importance,
                metadata={
                    "key_facts": parsed.get("key_facts") or [],
                    "topics": parsed.get("topics") or [],
                    "participants": parsed.get("participants") or [],
                    "reflection_batch_id": batch_id,
                    "memory_scope": "durable",
                    "source_turn_ids": [str(row["turn_id"]) for row in turns],
                },
            )
            self.store.record_reflection_run(
                batch_id=batch_id,
                start_at=start_at,
                end_at=end_at,
                turn_count=len(turns),
                status="completed",
                memory_id=memory_id,
                analysis=analysis,
            )
            return memory_id
        except Exception as exc:
            self.store.record_reflection_run(
                batch_id=batch_id,
                start_at=start_at,
                end_at=end_at,
                turn_count=len(turns),
                status="failed",
                error=str(exc),
                analysis=analysis,
            )
            raise
