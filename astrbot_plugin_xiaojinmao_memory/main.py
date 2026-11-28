from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import re
import time
from datetime import datetime
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register
from astrbot.core.utils.xiaojinmao_llm_ledger import tracked_text_chat

try:
    from astrbot.core.agent.message import TextPart
except ImportError:
    TextPart = None

from .admin_service import MemoryAdminService
from .core.base.config_manager import ConfigManager
from .core.command_handler import CommandHandler
from .core.managers.backup_manager import BackupManager
from .core.plugin_initializer import PluginInitializer
from .episodic_service import EpisodicMemoryService
from .extraction_service import ExtractionService
from .legacy_snapshot import LegacySnapshotService
from .memory_models import MemoryEvent, ProfileFact
from .memory_orchestrator import MemoryOrchestrator
from .memory_store import UnifiedMemoryStore
from .migration_service import LegacyMigrationService
from .privacy_service import PrivacyService
from .profile_service import ProfileService
from .reflection_service import ReflectionService
from .settings import MemorySettings


DATA_DIR = Path("E:/AstrBot/data/plugin_data/astrbot_plugin_xiaojinmao_memory")
OLD_DATA_ROOT = Path("E:/AstrBot/data/plugin_data")
LEGACY_LIVINGMEMORY_CONFIG = Path(
    "E:/AstrBot/data/config/astrbot_plugin_livingmemory_config.json"
)
PET_SUBJECT_ID = "xiaojinmao"
CAUSAL_RECALL_AUDIT_PATH = DATA_DIR / "causal_recall_audit.jsonl"


@register(
    "astrbot_plugin_xiaojinmao_memory",
    "gongxian",
    "小金毛统一记忆：跨主人即时共享、长期档案与情景记忆",
    "0.1.0",
)
class XiaojinmaoMemoryPlugin(Star):
    def __init__(self, context: Context):
        super().__init__(context)
        self.context = context
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.settings = MemorySettings.load(
            DATA_DIR / "config.json",
            legacy_livingmemory_config=LEGACY_LIVINGMEMORY_CONFIG,
        )
        self.store = UnifiedMemoryStore(DATA_DIR / "xiaojinmao_memory.db")
        self.privacy = PrivacyService(
            self.settings.tracked_users,
            self.settings.nicknames,
        )
        self.profiles = ProfileService(self.store)
        self.episodic = EpisodicMemoryService(self.store)
        self.orchestrator = MemoryOrchestrator(
            store=self.store,
            settings=self.settings,
            episodic_searcher=self.episodic.search,
            causal_recall_arbiter=self._arbitrate_causal_recall,
        )
        self.extraction = ExtractionService(
            store=self.store,
            settings=self.settings,
            provider_getter=self._get_provider,
            profile_service=self.profiles,
        )
        self.reflection = ReflectionService(
            store=self.store,
            settings=self.settings,
            provider_getter=self._get_provider,
            episodic_service=self.episodic,
        )
        self.admin = MemoryAdminService(self.store, self.settings)

        self.initializer: PluginInitializer | None = None
        self._init_task: asyncio.Task | None = None
        self._engine_watch_task: asyncio.Task | None = None
        self._maintenance_task: asyncio.Task | None = None
        self._initialized = False
        self._terminating = False
        self._migration_summary: dict[str, Any] = {}
        self._pending_turns: dict[str, deque[dict[str, Any]]] = defaultdict(deque)

        self._start_initialization_if_possible()
        logger.info(
            "[统一记忆] 插件已加载 "
            f"(shadow={self.settings.shadow_mode}, "
            f"legacy_engine={self.settings.legacy_engine_enabled})"
        )

    def _start_initialization_if_possible(self) -> None:
        if self._initialized or self._terminating:
            return
        if self._init_task and not self._init_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("[统一记忆] 当前无运行事件循环，将在首条消息时初始化")
            return
        self._init_task = loop.create_task(self._initialize())
        self._init_task.add_done_callback(self._consume_init_task)

    def _consume_init_task(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error:
            logger.error(f"[统一记忆] 初始化失败: {error}")

    async def _initialize(self) -> None:
        migration = LegacyMigrationService(
            self.store,
            self.settings.tracked_users,
            self.settings.raw_retention_hours * 3600,
        )
        owner_dir = OLD_DATA_ROOT / "astrbot_plugin_owner_profile"
        shared_dir = OLD_DATA_ROOT / "astrbot_plugin_shared_pet"
        living_dir = OLD_DATA_ROOT / "astrbot_plugin_livingmemory"
        self._migration_summary = {
            "owner": migration.migrate_owner_profile(
                owner_dir / "profile.json",
                owner_dir / "buffers.json",
            ),
            "shared": migration.migrate_shared_pet(shared_dir / "shared_state.json"),
            "livingmemory": migration.register_livingmemory_documents(
                living_dir / "livingmemory.db"
            ),
        }
        logger.info(f"[统一记忆] 旧数据幂等迁移完成: {self._migration_summary}")
        self._start_maintenance_if_needed()

        if not self.settings.legacy_engine_enabled:
            self._initialized = True
            return
        snapshot = LegacySnapshotService(living_dir, DATA_DIR)
        await asyncio.to_thread(snapshot.prepare_once)
        await BackupManager(str(DATA_DIR)).backup_if_needed_async()
        config_manager = ConfigManager(self.settings.livingmemory_config)
        self.initializer = PluginInitializer(
            self.context,
            config_manager,
            str(DATA_DIR),
        )
        success = await self.initializer.initialize()
        if success:
            self._bind_engine_if_ready()
        else:
            self._engine_watch_task = asyncio.create_task(
                self._watch_engine_initialization()
            )
        self._initialized = True

    def _start_maintenance_if_needed(self) -> None:
        if self._terminating:
            return
        if self._maintenance_task and not self._maintenance_task.done():
            return
        self._maintenance_task = asyncio.create_task(self._maintenance_loop())
        self._maintenance_task.add_done_callback(self._consume_maintenance_task)

    def _consume_maintenance_task(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error:
            logger.error(f"[统一记忆] 后台维护任务异常退出: {error}")

    async def _wait_for_provider_ready(self, timeout_seconds: float = 60.0) -> bool:
        """等待 AstrBot 完成 Provider 注册，不发起任何模型调用。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        logged_waiting = False
        while not self._terminating:
            try:
                if self.context.get_all_providers():
                    if logged_waiting:
                        logger.info("[统一记忆] LLM Provider 已就绪，继续后台维护")
                    return True
            except Exception as exc:
                logger.warning(f"[统一记忆] 检查 LLM Provider 就绪状态失败: {exc}")
            if not logged_waiting:
                logger.info("[统一记忆] 等待 AstrBot 完成 LLM Provider 初始化")
                logged_waiting = True
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.error("[统一记忆] LLM Provider 在 60 秒内仍未就绪")
                return False
            await asyncio.sleep(min(1.0, remaining))
        return False

    async def _maintenance_loop(self) -> None:
        while not self._terminating:
            if not await self._wait_for_provider_ready():
                if not self._terminating:
                    await asyncio.sleep(60)
                continue
            try:
                reflection_id = await self.reflection.reflect_if_due()
                compacted = self.store.compact_reflected_shared_turns(
                    cutoff=time.time() - self.settings.group_raw_retention_hours * 3600,
                    limit=500,
                )
                removed = self.store.cleanup_expired_raw_turns()
                profile_result = self.profiles.maintenance(force=True)
                if (
                    reflection_id
                    or compacted
                    or removed
                    or any(profile_result.values())
                ):
                    logger.info(
                        "[统一记忆] 后台维护完成: "
                        f"长期反思={reflection_id or '无'}, "
                        f"已合并旧共享原话={compacted}, 过期原话={removed}, "
                        f"档案={profile_result}"
                    )
            except Exception as exc:
                logger.exception(f"[统一记忆] 本轮后台维护失败，六小时后重试: {exc}")
            await asyncio.sleep(6 * 3600)

    async def _watch_engine_initialization(self) -> None:
        for _ in range(120):
            if self._terminating or self.initializer is None:
                return
            if self._bind_engine_if_ready():
                return
            await asyncio.sleep(5)
        logger.error("[统一记忆] 情景记忆引擎在十分钟内未完成初始化")

    def _bind_engine_if_ready(self) -> bool:
        engine = self.initializer.memory_engine if self.initializer else None
        if engine is None:
            return False
        self.episodic.bind_engine(engine)
        logger.info("[统一记忆] LivingMemory 混合检索与图记忆引擎已接入")
        return True

    def _get_provider(self):
        provider_id = str(
            self.settings.livingmemory_config.get("provider_settings", {}).get(
                "llm_provider_id", ""
            )
            or ""
        )
        if provider_id:
            try:
                provider = self.context.get_provider_by_id(provider_id)
                if provider:
                    return provider
            except Exception as exc:
                logger.warning(
                    f"[统一记忆] 指定 LLM Provider 不可用({provider_id}): {exc}"
                )
        try:
            return self.context.get_using_provider()
        except Exception as exc:
            logger.error(f"[统一记忆] 无法取得当前 LLM Provider: {exc}")
            return None

    async def _arbitrate_causal_recall(
        self,
        viewer_id: str,
        current_text: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Decide how a recalled past item may participate in this QQ turn.

        This is a structured context-planning decision, not a reply generator.
        It distinguishes a current continuation, a de-identified relationship
        cue, and a latent association, so a completed event cannot become an
        ambient hypothetical later.
        """
        provider = self._get_provider()
        if provider is None:
            raise RuntimeError("因果召回裁判没有可用LLM Provider")
        compact_candidates = [
            {
                "recall_key": str(item.get("recall_key") or ""),
                "source_kind": str(item.get("source_kind") or ""),
                "subject_id": str(item.get("subject_id") or ""),
                "observed_at": float(item.get("observed_at") or 0),
                "text": str(item.get("text") or "")[:420],
                "metadata": item.get("metadata")
                if isinstance(item.get("metadata"), dict)
                else {},
            }
            for item in candidates
            if isinstance(item, dict) and str(item.get("recall_key") or "")
        ]
        if not compact_candidates:
            return []
        timeout_seconds = float(self.settings.causal_recall_timeout_seconds)
        if not 0 < timeout_seconds <= 60:
            raise ValueError("记忆参与裁判超时预算必须在0到60秒之间")
        prompt = (
            "你是QQ私聊的历史记忆参与裁判，不是聊天者，绝不能生成回复、改写候选消息或补充事实。\n"
            "任务：为每条过去记录选择一种参与级别。foreground：当前消息明确延续、引用、追问、回答同一事件，"
            "或明确要求回忆；它可作为当前话题背景，anchors 必须含 current。background：当前消息没有重提旧事，"
            "但该记录只反映稳定的人际互动方式，可把它去细节化为一种关系线索；不得保留事件、人名、日期、地点、"
            "活动、物品或任何能让聊天者复述旧事的细节，anchors 必须含 relationship。latent：其余情况，一律不参与。\n"
            "人物相同、词语相似、生活上看似合理、或把已完成的事拿来假设，都只能是 latent，绝不能是 foreground。\n"
            "background 的 relationship_cue 只能从 warm_familiarity、playful_teasing、care_support、shared_routine、none 选择；"
            "没有稳定关系线索时用 none 和 latent。\n"
            f"当前QQ消息：{str(current_text or '')[:900]}\n"
            "候选历史JSON：\n"
            + json.dumps(compact_candidates, ensure_ascii=False, separators=(",", ":"))
            + "\n只返回JSON数组："
            '[{"recall_key":"...","mode":"foreground|background|latent","anchors":["current|relationship"],"relationship_cue":"warm_familiarity|playful_teasing|care_support|shared_routine|none","reason":"简短理由"}]'
        )
        response = await asyncio.wait_for(
            tracked_text_chat(
                provider,
                module="memory",
                operation="recall_participation_planning",
                target=viewer_id,
                route="memory_recall_participation",
                trigger="normal_reply",
                prompt=prompt,
                contexts=[],
                system_prompt="你是严格的结构化QQ记忆参与规划器，只输出JSON数组。",
                request_overrides={"temperature": 0.0, "max_tokens": 500},
            ),
            timeout=timeout_seconds,
        )
        raw = str(getattr(response, "completion_text", "") or "").strip()
        match = re.search(r"\[.*\]", raw, re.S)
        if not match:
            raise ValueError("因果召回裁判未返回JSON数组")
        payload = json.loads(match.group(0))
        if not isinstance(payload, list):
            raise ValueError("因果召回裁判JSON不是数组")
        allowed_keys = {item["recall_key"] for item in compact_candidates}
        decisions: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            recall_key = str(item.get("recall_key") or "")
            mode = str(item.get("mode") or "").strip().lower()
            anchors = (
                item.get("anchors") if isinstance(item.get("anchors"), list) else []
            )
            relationship_cue = (
                str(item.get("relationship_cue") or "none").strip().lower()
            )
            if recall_key not in allowed_keys or mode not in {
                "foreground",
                "background",
                "latent",
            }:
                continue
            decisions.append(
                {
                    "recall_key": recall_key,
                    "mode": mode,
                    "anchors": [str(value)[:40] for value in anchors[:4]],
                    "relationship_cue": relationship_cue[:40],
                    "reason": str(item.get("reason") or "")[:160],
                }
            )
        return decisions

    def _append_causal_recall_audit(
        self, *, session_id: str, current_text: str, trace: list[dict[str, Any]]
    ) -> None:
        """Persist source-level recall decisions without copying QQ text again."""
        if not trace:
            return
        record = {
            "version": 1,
            "recorded_at": time.time(),
            "session_id": str(session_id),
            "query_sha256": hashlib.sha256(
                str(current_text or "").encode("utf-8")
            ).hexdigest()[:16],
            "trace": trace,
        }
        try:
            with CAUSAL_RECALL_AUDIT_PATH.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                handle.flush()
        except OSError as exc:
            logger.error("[统一记忆] 因果召回审计落盘失败: %s", exc)

    @staticmethod
    def _session_key(event: AstrMessageEvent) -> str:
        return str(getattr(event, "unified_msg_origin", "") or "")

    @staticmethod
    def _is_media_only_prompt(prompt: str) -> bool:
        """Return whether the provider request contains only a media marker."""
        compact = re.sub(r"\s+", "", str(prompt or "")).lower()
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

    @staticmethod
    def _message_id(event: AstrMessageEvent) -> str:
        message_obj = getattr(event, "message_obj", None)
        message_id = getattr(message_obj, "message_id", None)
        if message_id:
            return str(message_id)
        raw = getattr(message_obj, "raw_message", None)
        if isinstance(raw, dict) and raw.get("message_id"):
            return str(raw["message_id"])
        return ""

    def _turn_id(self, event: AstrMessageEvent, text: str) -> str:
        message_id = self._message_id(event)
        if message_id:
            return f"qq:{message_id}"
        seed = f"{self._session_key(event)}\0{text}\0{time.time_ns()}"
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
        return f"generated:{digest}"

    @staticmethod
    def _canonical_qq_input(
        event: AstrMessageEvent, provider_prompt: str
    ) -> tuple[str, dict[str, Any]]:
        """Return the actual QQ payload rather than a reconstructed model prompt.

        The debounce plugin keeps the original message items on the event.  Its
        visible prompt may additionally contain recovery labels, image captions,
        or transport instructions, none of which were written by the QQ friend
        and none of which may enter durable user memory.
        """
        try:
            raw_items = event.get_extra("_astrbot_turn_input_items") or []
        except Exception:
            raw_items = []
        if isinstance(raw_items, (list, tuple)):
            items = [item for item in raw_items if isinstance(item, dict)]
            if items:
                spoken = [
                    str(item.get("text", "") or "").strip()
                    for item in items
                    if str(item.get("text", "") or "").strip()
                ]
                images = sum(len(item.get("images", []) or []) for item in items)
                videos = sum(len(item.get("videos", []) or []) for item in items)
                message_ids = [
                    str(item.get("message_id", "") or "").strip()
                    for item in items
                    if str(item.get("message_id", "") or "").strip()
                ]
                if spoken:
                    return "\n".join(spoken), {
                        "input_source": "typed_qq_items",
                        "item_count": len(items),
                        "message_ids": message_ids[:16],
                        "image_count": images,
                        "video_count": videos,
                    }
                if images or videos:
                    return ("<image>" if images else "<video>"), {
                        "input_source": "typed_qq_media_only",
                        "item_count": len(items),
                        "message_ids": message_ids[:16],
                        "image_count": images,
                        "video_count": videos,
                    }

        visible_text = str(getattr(event, "message_str", "") or "").strip()
        if visible_text:
            return visible_text, {"input_source": "event_message_str"}
        return str(provider_prompt or "").strip(), {
            "input_source": "provider_prompt_fallback"
        }

    @staticmethod
    def _visual_retrieval_hints(event: AstrMessageEvent) -> str:
        """Use same-turn observations for lookup only, never durable user speech."""
        payload = event.get_extra("_xiaojinmao_visual_observations", {})
        if not isinstance(payload, dict) or payload.get("source") != "qq_incoming":
            return ""
        if payload.get("window") != str(getattr(event, "unified_msg_origin", "") or ""):
            return ""
        return "\n".join(
            str(item.get("description", ""))[:1600]
            for item in payload.get("observations", [])
            if isinstance(item, dict) and item.get("status") == "observed"
        )[:2400]

    @staticmethod
    def _explicit_memory_text(text: str) -> str:
        match = re.search(
            r"(?:帮(?:小狗|你)?记住|你要记住|记住)[：:，,\s]+(.{2,})$",
            text.strip(),
        )
        return match.group(1).strip() if match else ""

    def _save_explicit_profile(
        self,
        *,
        speaker_id: str,
        turn_id: str,
        text: str,
        visibility: str,
        created_at: float,
    ) -> None:
        remembered = self._explicit_memory_text(text)
        if not remembered:
            return
        fact_id = (
            "explicit:"
            + hashlib.sha256(f"{speaker_id}\0{turn_id}".encode("utf-8")).hexdigest()[
                :18
            ]
        )
        self.store.upsert_profile_fact(
            ProfileFact(
                fact_id=fact_id,
                owner_id=speaker_id,
                kind="fact",
                text=remembered,
                importance=5,
                pinned=True,
                status="active",
                source="explicit_user",
                created_at=created_at,
                updated_at=created_at,
                visibility=visibility,
                confidence=1.0,
            ),
            legacy_payload={"source_turn_id": turn_id},
        )

    def record_external_user_turn(
        self,
        *,
        speaker_id: str,
        session_id: str,
        text: str,
        source: str,
        message_id: str = "",
        created_at: float | None = None,
    ) -> bool:
        """记录被其他插件截断、不会继续进入普通 LLM 钩子的用户消息。"""
        speaker = str(speaker_id or "")
        if speaker not in self.settings.tracked_users:
            return False
        clean = self.privacy.clean_user_text(str(text or "")).strip()
        if not clean or clean.startswith("/memory"):
            return False

        created = float(created_at or time.time())
        stable_message_id = str(message_id or "").strip()
        if stable_message_id:
            turn_id = f"qq:{stable_message_id}"
        else:
            seed = f"{session_id}\0{speaker}\0{clean}\0{int(created * 1000)}\0{source}"
            turn_id = (
                "external:" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
            )

        visibility = self.privacy.visibility_for(speaker, clean)
        inserted = self.store.record_raw_turn(
            turn_id=turn_id,
            session_id=str(session_id or ""),
            speaker_id=speaker,
            recipient_id="xiaojinmao",
            role="user",
            text=clean,
            visibility=visibility,
            created_at=created,
            expires_at=created + self.settings.raw_retention_hours * 3600,
            metadata={
                "source": str(source or "external_plugin"),
                "message_id": stable_message_id,
            },
        )
        if not inserted:
            return False
        self._save_explicit_profile(
            speaker_id=speaker,
            turn_id=turn_id,
            text=clean,
            visibility=visibility,
            created_at=created,
        )
        self.extraction.schedule(speaker, visibility)
        return True

    def dog_world_snapshot(self, *, at=None, context_id=None) -> dict:
        """Read dog-owned attributes, never counterpart inference or private dialogue."""
        return self.store.dog_world.snapshot(at=at, context_id=context_id)

    def apply_dog_world_event(self, **event) -> dict:
        """Storage bridge used by Life; deliberately not registered as an LLM tool."""
        return self.store.dog_world.apply(**event)

    def record_shared_experience(self, experience: dict) -> None:
        """Persist a confirmed share in the existing event store, without inventing speech."""
        recipient = str(experience.get("recipient_id") or "")
        if recipient not in self.settings.tracked_users:
            raise PermissionError("Share recipient is outside tracked private contacts")
        share_id = str(experience.get("share_id") or "")
        message_id = str(experience.get("message_id") or "")
        occurred_at = float(experience.get("sent_at") or 0)
        if (
            not share_id
            or not message_id
            or not math.isfinite(occurred_at)
            or occurred_at <= 0
            or experience.get("delivery_status") != "confirmed"
        ):
            raise ValueError("Sharing memory requires a confirmed QQ receipt")
        event_id = "share:" + share_id + ":" + message_id
        existing = self.store.get_event(event_id)
        if existing and (
            existing["recipient_id"] != recipient
            or existing["event_time"] != occurred_at
        ):
            raise ValueError(
                "Sharing memory identity conflicts with its original receipt"
            )
        if existing:
            original = json.loads(existing["metadata"]).get("share_experience", {})
            if original.get("initial_motive", "") != experience.get(
                "initial_motive", ""
            ):
                raise ValueError(
                    "A later reaction cannot rewrite the original sharing motive"
                )
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(occurred_at))
        understanding = experience.get("understanding") or {}
        fact = f"小金毛在 {timestamp} 给 {recipient} 分享了《{experience.get('title', '')}》（{experience.get('source', '')}）。"
        self.store.upsert_event(
            MemoryEvent(
                event_id=event_id,
                subject_id=PET_SUBJECT_ID,
                speaker_id=PET_SUBJECT_ID,
                recipient_id=recipient,
                kind="pet_share",
                canonical_fact=fact,
                raw_text="",
                visibility="private",
                event_time=occurred_at,
                observed_at=time.time(),
                valid_until=None,
                confidence=1.0,
                source_turn_id=message_id,
                metadata={
                    "source": "qq_share_receipt",
                    "temporal_state": "completed",
                    "share_experience": experience,
                    "content_summary": understanding.get("summary", ""),
                },
            )
        )

    def shared_experience_records(
        self, recipient_id: str, *, limit: int = 8, message_ids=()
    ) -> list[dict]:
        if str(recipient_id) not in self.settings.tracked_users:
            raise PermissionError("Sharing memory is private to its recipient")
        records = []
        for row in self.store.recent_share_experiences(
            str(recipient_id), limit=limit, message_ids=message_ids
        ):
            metadata = json.loads(row["metadata"])
            experience = metadata.get("share_experience")
            if not isinstance(experience, dict) or experience.get(
                "recipient_id"
            ) != str(recipient_id):
                raise ValueError("Stored share experience has invalid ownership")
            records.append(experience)
        return records

    def record_pet_qzone_publish(
        self,
        *,
        post_id: str,
        content: str,
        source: str,
        published_at: float | None = None,
    ) -> bool:
        """Persist one successful QZone post as a shared event about the dog itself."""
        clean_content = re.sub(r"\s+", " ", str(content or "")).strip()
        stable_post_id = str(post_id or "").strip()
        if not clean_content or not stable_post_id:
            return False

        occurred_at = float(published_at or time.time())
        event_id = f"qzone:{stable_post_id}"
        timestamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(occurred_at))
        self.store.upsert_event(
            MemoryEvent(
                event_id=event_id,
                subject_id=PET_SUBJECT_ID,
                speaker_id=PET_SUBJECT_ID,
                recipient_id="shared",
                kind="pet_qzone_publish",
                canonical_fact=(
                    f"小金毛在 {timestamp} 发了一条 QQ 空间动态：{clean_content[:500]}"
                ),
                raw_text=clean_content[:1000],
                visibility="shared",
                event_time=occurred_at,
                observed_at=occurred_at,
                valid_until=None,
                confidence=1.0,
                source_turn_id="",
                metadata={
                    "source": "life_qzone",
                    "publish_source": str(source or "unknown")[:80],
                    "post_id": stable_post_id,
                },
            )
        )
        logger.info("[统一记忆] 已记录小金毛空间动态事件: %s", event_id)
        return True

    def record_group_turn(
        self,
        *,
        group_id: str,
        speaker_id: str,
        speaker_name: str,
        text: str,
        role: str = "user",
        message_id: str = "",
        created_at: float | None = None,
        source: str = "group_chat",
    ) -> bool:
        """Capture one group turn into the shared, group-scoped memory stream."""
        group = str(group_id or "").strip()
        content = self.privacy.clean_user_text(str(text or "")).strip()
        if not group or not content:
            return False
        created = float(created_at or time.time())
        session_id = f"group:{group}"
        stable_message_id = str(message_id or "").strip()
        if stable_message_id:
            turn_id = f"group:{group}:{stable_message_id}"
        else:
            seed = (
                f"{session_id}\0{speaker_id}\0{role}\0{content}\0{int(created * 1000)}"
            )
            turn_id = (
                "group-generated:"
                + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
            )
        inserted = self.store.record_raw_turn(
            turn_id=turn_id,
            session_id=session_id,
            speaker_id=session_id,
            recipient_id="xiaojinmao",
            role=str(role or "user"),
            text=content,
            visibility="shared",
            created_at=created,
            expires_at=created + self.settings.group_raw_retention_hours * 3600,
            metadata={
                "source": str(source or "group_chat"),
                "group_id": group,
                "speaker_id": str(speaker_id or ""),
                "speaker_name": str(speaker_name or speaker_id or "群友")[:80],
                "message_id": stable_message_id,
            },
        )
        if inserted:
            self.extraction.schedule(session_id, "shared")
        return inserted

    @filter.on_llm_request()
    async def record_and_inject(
        self, event: AstrMessageEvent, req=None, *args, **kwargs
    ):
        sender_id = str(event.get_sender_id())
        if sender_id not in self.settings.tracked_users or req is None:
            return
        self._start_initialization_if_possible()
        raw_prompt = str(getattr(req, "prompt", "") or "").strip()
        canonical_input, input_metadata = self._canonical_qq_input(event, raw_prompt)
        media_only = self._is_media_only_prompt(canonical_input)
        text = self.privacy.clean_user_text(canonical_input)
        if not text or text.startswith("/memory"):
            return

        qq_identity = None
        if event.get_platform_name() == "aiocqhttp" and event.is_private_chat():
            qq_identity = await self._shared_qq_identity(event, sender_id)
            _, address = qq_identity
            input_metadata = {
                **input_metadata,
                "platform": address.platform,
                "person_id": address.person_id,
                "account_scope": address.account_scope,
            }
        now = time.time()
        visibility = self.privacy.visibility_for(sender_id, text)
        turn_id = self._turn_id(event, text)
        session_id = self._session_key(event)
        self.store.record_raw_turn(
            turn_id=turn_id,
            session_id=session_id,
            speaker_id=sender_id,
            recipient_id="xiaojinmao",
            role="user",
            text=text,
            visibility=visibility,
            created_at=now,
            expires_at=now + self.settings.raw_retention_hours * 3600,
            metadata={
                "source": "unified_memory",
                "message_id": self._message_id(event),
                "media_only": media_only,
                **input_metadata,
            },
        )
        pending_queue = self._pending_turns[session_id]
        while (
            pending_queue
            and now - float(pending_queue[0].get("created_at", now) or now) > 10 * 60
        ):
            expired = pending_queue.popleft()
            logger.warning(
                f"[统一记忆] 清理未匹配的旧回复上下文: {expired.get('turn_id', '')}"
            )
        pending_queue.append(
            {
                "turn_id": turn_id,
                "sender_id": sender_id,
                "visibility": visibility,
                "created_at": now,
            }
        )
        self._save_explicit_profile(
            speaker_id=sender_id,
            turn_id=turn_id,
            text=text,
            visibility=visibility,
            created_at=now,
        )
        if not media_only:
            self.extraction.schedule(sender_id, visibility)

        visual_hints = self._visual_retrieval_hints(event)
        if self.settings.shadow_mode or TextPart is None or (media_only and not visual_hints):
            if media_only:
                logger.info("[统一记忆] 媒体占位符不作为文字查询召回记忆")
            return
        shared_private = qq_identity is not None and not media_only
        cross_channel_notes = self._shared_qq_context(*qq_identity) if shared_private else ()
        packet = await self.orchestrator.build_packet(
            sender_id,
            text,
            include_raw_turns=False,
            exclude_message_ids=event.get_extra("_xiaojinmao_model_history_message_ids", []),
            visual_hints=visual_hints,
            include_episodic=not media_only,
            include_causal_recall=not media_only,
            cross_channel_notes=cross_channel_notes,
            include_work_recall=shared_private,
        )
        self._append_causal_recall_audit(
            session_id=session_id,
            current_text=text,
            trace=packet.recall_trace,
        )
        if packet.text and hasattr(req, "extra_user_content_parts"):
            req.extra_user_content_parts.append(
                TextPart(text=packet.text).mark_as_temp()
            )

    @staticmethod
    async def _shared_qq_identity(event: AstrMessageEvent, person_id: str):
        from astrbot.core.utils.astrbot_path import get_astrbot_plugin_data_path
        from tools.douyin_bridge.conversation import load_shared_identity
        from tools.douyin_bridge.inbox_errors import EvidenceError

        config_path = Path(get_astrbot_plugin_data_path()) / "xiaojinmao_douyin" / "bridge.json"
        registry = await asyncio.to_thread(load_shared_identity, config_path)
        address = registry.resolve_qq_event(event)
        if address.person_id != person_id:
            raise EvidenceError("QQ native sender differs from the configured Memory person")
        return registry, address

    def _shared_qq_context(self, registry, address) -> tuple[str, ...]:
        from tools.douyin_bridge.conversation import ConversationContextService

        now = time.time()
        packet = ConversationContextService(registry, self.store).build(
            address, now=now, since=now - 36 * 3600, limit=8,
            source_platform="douyin", include_works=False,
        )
        notes = []
        for turn in packet["turns"]:
            speaker = "好友" if turn["role"] == "user" else "小狗已送达"
            text = json.dumps(turn["text"][:220], ensure_ascii=False)
            text = text.replace("<", r"\u003c").replace(">", r"\u003e")
            sent = datetime.fromtimestamp(turn["sent_at"]).strftime("%m-%d %H:%M")
            notes.append(f"- 抖音对话背景（{sent}，{speaker}）{text}")
        return tuple(notes)

    @filter.on_llm_request(priority=-10001)
    async def finalize_memory_budget(
        self, event: AstrMessageEvent, req=None, *args, **kwargs
    ):
        """Fit the private model view after Life has attributed request context."""
        if req is None or str(event.get_sender_id()) not in self.settings.tracked_users:
            return
        from astrbot.core.utils.xiaojinmao_context_sanitizer import budget_private_request

        parts = list(getattr(req, "extra_user_content_parts", []) or [])
        texts = [
            str(
                part.get("text", "")
                if isinstance(part, dict)
                else getattr(part, "text", "")
            )
            for part in parts
        ]
        fitted, history, audit = budget_private_request(
            texts,
            contexts=getattr(req, "contexts", []) or [],
            system_prompt=getattr(req, "system_prompt", "") or "",
            prompt=getattr(req, "prompt", "") or "",
        )
        req.contexts = history
        # Keep non-text parts and positional identity intact.
        output = []
        for part, text, fitted_text in zip(parts, texts, fitted):
            if not text:
                output.append(part)
                continue
            if not fitted_text:
                continue
            item = copy.copy(part)
            if isinstance(item, dict):
                item["text"] = fitted_text
            else:
                item.text = fitted_text
            output.append(item)
        req.extra_user_content_parts = output
        event.set_extra("_xiaojinmao_context_budget", audit)
        log_budget = logger.error if audit["required_overflow"] else logger.info
        log_budget("[MemoryBudget] %s", audit)

    @filter.on_llm_response()
    async def record_response(
        self, event: AstrMessageEvent, resp=None, *args, **kwargs
    ):
        sender_id = str(event.get_sender_id())
        if sender_id not in self.settings.tracked_users:
            return
        session_id = self._session_key(event)
        queue = self._pending_turns.get(session_id)
        if not queue:
            return
        expected_turn_id = ""
        message_id = self._message_id(event)
        if message_id:
            expected_turn_id = f"qq:{message_id}"
        pending = next(
            (
                item
                for item in queue
                if expected_turn_id and item.get("turn_id") == expected_turn_id
            ),
            None,
        )
        if pending is not None:
            queue.remove(pending)
        else:
            # A FIFO guess can attach a reply to the wrong user turn when
            # debounce, delayed replies, or reconstructed events overlap.
            # Keep the old single-flight compatibility path, but never guess
            # across multiple pending turns or an old queue entry.
            oldest = queue[0] if queue else None
            age = time.time() - float((oldest or {}).get("created_at", 0) or 0)
            if len(queue) != 1 or age > 90:
                logger.warning(
                    "[统一记忆] 回复缺少可验证的用户消息关联，跳过本次 assistant 记忆写入 "
                    "(pending=%s, age=%.1fs)",
                    len(queue),
                    age,
                )
                return
            pending = queue.popleft()
        if not queue:
            self._pending_turns.pop(session_id, None)
        reply = str(getattr(resp, "completion_text", "") or "").strip()
        if not reply:
            return
        now = time.time()
        self.store.record_raw_turn(
            turn_id=f"assistant:{pending['turn_id']}",
            session_id=session_id,
            speaker_id="xiaojinmao",
            recipient_id=sender_id,
            role="assistant",
            text=reply[:2000],
            visibility=str(pending["visibility"]),
            created_at=now,
            expires_at=now + self.settings.raw_retention_hours * 3600,
            metadata={
                "source": "unified_memory",
                "reply_to_turn_id": pending["turn_id"],
            },
        )
        self.reflection.schedule()

    def proactive_card(self, qq) -> str:
        """兼容旧调用；共享主动话题只允许通过显式 claim 接口获取。"""
        return ""

    async def runtime_memory_card(self, target_id: str, query: str, *, exclude_message_ids=()) -> str:
        if (
            self.settings.shadow_mode
            or str(target_id) not in self.settings.tracked_users
        ):
            return ""
        packet = await self.orchestrator.build_packet(
            str(target_id),
            str(query or ""),
            include_episodic=False,
            include_raw_turns=False,
            include_work_recall=True,
            exclude_message_ids=exclude_message_ids,
        )
        return packet.text

    async def runtime_memory_card_fast(
        self, target_id: str, query: str, *, exclude_message_ids=(),
        include_recent_work_shares: bool = False,
    ) -> str:
        """Sub-second proactive view: stable facts, without an LLM recall decision."""
        if (
            self.settings.shadow_mode
            or str(target_id) not in self.settings.tracked_users
        ):
            return ""
        packet = await self.orchestrator.build_packet(
            str(target_id),
            str(query or ""),
            include_episodic=False,
            include_raw_turns=False,
            include_causal_recall=False,
            include_recent_work_shares=include_recent_work_shares,
            exclude_message_ids=exclude_message_ids,
        )
        return packet.text

    def recent_douyin_share_context(self, target_id: str) -> str:
        target_id = str(target_id)
        if self.settings.shadow_mode or target_id not in self.settings.tracked_users:
            return ""
        return "\n".join(self.orchestrator.recent_work_share_notes(target_id, time.time()))

    def record_douyin_browse(self, source_id: str, title: str, completed_at: float) -> None:
        title = " ".join(title.split())[:160]
        self.store.upsert_event(
            MemoryEvent(
                event_id=source_id,
                subject_id=PET_SUBJECT_ID,
                speaker_id=PET_SUBJECT_ID,
                recipient_id=PET_SUBJECT_ID,
                kind="pet_douyin_browse",
                canonical_fact=f"小金毛刷抖音时看过《{title}》。",
                raw_text="",
                visibility="private",
                event_time=completed_at,
                observed_at=completed_at,
                valid_until=None,
                confidence=1.0,
                source_turn_id=source_id,
                metadata={"source": "douyin_feed", "temporal_state": "completed"},
            )
        )

    async def runtime_memory_facts(
        self, target_id: str, query: str
    ) -> list[dict[str, Any]]:
        """Return memory facts with their speaker and subject ownership intact."""
        if (
            self.settings.shadow_mode
            or str(target_id) not in self.settings.tracked_users
        ):
            return []
        packet = await self.orchestrator.build_packet(
            str(target_id),
            str(query or ""),
            include_episodic=False,
            include_raw_turns=False,
        )
        return [dict(fact) for fact in packet.facts if isinstance(fact, dict)]

    async def runtime_memory_facts_fast(
        self, target_id: str, query: str
    ) -> list[dict[str, Any]]:
        """Keep owner-aware stable facts available to proactive evaluations."""
        if (
            self.settings.shadow_mode
            or str(target_id) not in self.settings.tracked_users
        ):
            return []
        packet = await self.orchestrator.build_packet(
            str(target_id),
            str(query or ""),
            include_episodic=False,
            include_raw_turns=False,
            include_causal_recall=False,
        )
        return [dict(fact) for fact in packet.facts if isinstance(fact, dict)]

    def runtime_background_revisions(self, target_id: str) -> dict[str, float]:
        """Cheap dependency check for state inferred from an older profile view."""
        viewer = str(target_id)
        if self.settings.shadow_mode or viewer not in self.settings.tracked_users:
            return {}
        return {
            str(row["fact_id"]): float(row["updated_at"])
            for row in self.store.profile_facts(
                owner_ids=[viewer, "shared"],
                statuses=("active",),
                limit=100,
            )
            if row.get("visibility", "shared") in {"shared", f"private:{viewer}"}
            and self.orchestrator._stable_profile_payload(row)[0]
        }

    def claim_shared_impulse(self, target_id: str) -> dict[str, Any] | None:
        if self.settings.shadow_mode:
            return None
        return self.store.pending_share_candidate(
            str(target_id), max_age_seconds=self.settings.share_candidate_max_age_seconds
        )

    def mark_shared_impulse_delivered(self, candidate_id: str, target_id: str) -> bool:
        return self.store.mark_candidate_disclosed_for_target(
            candidate_id=str(candidate_id),
            target_id=str(target_id),
        )

    def record_relay_dispatch(
        self,
        *,
        relay_id: str,
        sender_id: str,
        target_id: str,
        text: str,
    ) -> None:
        self.record_relay_event(
            relay_id=relay_id,
            stage="dispatched",
            sender_id=sender_id,
            target_id=target_id,
            text=text,
        )

    def record_relay_event(
        self,
        *,
        relay_id: str,
        stage: str,
        sender_id: str,
        target_id: str,
        text: str,
    ) -> None:
        event_seed = (
            f"{relay_id}\0{stage}\0{sender_id}\0{target_id}\0{text}\0{time.time_ns()}"
        )
        relay_event_id = (
            "relay:" + hashlib.sha256(event_seed.encode("utf-8")).hexdigest()[:24]
        )
        self.store.record_relay_event(
            relay_event_id=relay_event_id,
            relay_id=str(relay_id),
            stage=str(stage),
            initiator_id=str(sender_id),
            target_id=str(target_id),
            text=str(text),
        )

    def _living_command_handler(self) -> CommandHandler | None:
        if self.initializer is None or self.initializer.memory_engine is None:
            return None
        return CommandHandler(
            self.context,
            self.initializer.config_manager,
            self.initializer.memory_engine,
            self.initializer.conversation_manager,
            self.initializer.index_validator,
            self.initializer.memory_processor,
        )

    @filter.command("memory")
    async def memory_command(self, event: AstrMessageEvent):
        sender_id = str(event.get_sender_id())
        if not self.admin.is_admin(sender_id):
            return
        message = event.get_message_str().strip()
        parts = message.split(maxsplit=3)
        sub = parts[1].lower() if len(parts) > 1 else "help"
        if sub == "status":
            yield event.plain_result(
                self.admin.status_text(
                    engine_ready=self.episodic.memory_engine is not None,
                    shadow_mode=self.settings.shadow_mode,
                )
            )
        elif sub in {"search", "list"}:
            query = parts[2] if len(parts) > 2 else ""
            yield event.plain_result(self.admin.search_text(query))
        elif sub == "detail" and len(parts) > 2:
            yield event.plain_result(self.admin.detail_text(parts[2]))
        elif sub == "remember" and len(parts) > 3:
            yield event.plain_result(self.admin.remember(parts[2], parts[3]))
        elif sub == "edit" and len(parts) > 3:
            yield event.plain_result(self.admin.edit(parts[2], parts[3]))
        elif sub in {"approve", "reject", "archive"} and len(parts) > 2:
            status = {
                "approve": "active",
                "reject": "rejected",
                "archive": "archived",
            }[sub]
            yield event.plain_result(self.admin.set_status(parts[2], status))
        elif sub == "reflect":
            memory_id = await self.reflection.reflect_if_due(force=True)
            yield event.plain_result(
                f"已生成情景记忆：{memory_id}"
                if memory_id
                else "本批对话没有需要新增的情景记忆。"
            )
        elif sub in {"forget", "delete"} and len(parts) > 2:
            memory_engine = (
                self.initializer.memory_engine if self.initializer is not None else None
            )
            if memory_engine is None:
                yield event.plain_result("情景记忆引擎尚未就绪，不能删除记忆。")
                return
            try:
                memory_id = int(parts[2])
            except ValueError:
                yield event.plain_result("情景记忆 ID 必须是数字。")
                return
            try:
                existing = await memory_engine.get_memory(memory_id)
                if existing is None:
                    yield event.plain_result(f"没有找到情景记忆：{memory_id}")
                    return
                deleted = await memory_engine.delete_memory(memory_id)
            except Exception as exc:
                logger.error(
                    f"[统一记忆] 删除情景记忆失败(memory_id={memory_id}): {exc}",
                    exc_info=True,
                )
                yield event.plain_result(f"删除情景记忆失败：{memory_id}")
                return
            yield event.plain_result(
                f"已删除情景记忆：{memory_id}"
                if deleted
                else f"没有找到情景记忆：{memory_id}"
            )
        elif sub in {"rebuild-index", "rebuild-graph"}:
            handler = self._living_command_handler()
            if handler is None:
                yield event.plain_result("情景记忆引擎尚未就绪，不能重建索引。")
                return
            method = (
                handler.handle_rebuild_index
                if sub == "rebuild-index"
                else handler.handle_rebuild_graph
            )
            async for result in method(event):
                yield result
        else:
            yield event.plain_result(self.admin.help_text())

    async def terminate(self):
        self._terminating = True
        tasks = [
            self._init_task,
            self._engine_watch_task,
            self._maintenance_task,
        ]
        for task in tasks:
            if task and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in tasks if task),
            return_exceptions=True,
        )
        await self.extraction.close()
        await self.reflection.close()
        if self.initializer:
            await self.initializer.stop_background_tasks()
            await self.initializer.stop_scheduler()
            if self.initializer.conversation_manager:
                store = self.initializer.conversation_manager.store
                if store:
                    await store.close()
            if self.initializer.memory_engine:
                await self.initializer.memory_engine.close()
            if self.initializer.db:
                await self.initializer.db.close()
        self.store.close()
        logger.info("[统一记忆] 插件已安全停止")
