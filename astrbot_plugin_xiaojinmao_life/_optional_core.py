"""Optional AstrBot core helpers for the life plugin.

On the author's AstrBot these helpers live in ``astrbot.core.utils``
(custom core modules). On stock AstrBot they do not exist, so this module
falls back to local implementations and the plugin still loads.

Fallback behaviour (stock AstrBot):
- Context sanitizer: history/context passes through uncleaned; the model-view
  voice/media rules below are the same wording as the core module. Only the
  cleanup of stage directions, thinking blocks and stale history is skipped.
  Budgeting never trims and never reports overflow.
- LLM ledger: the call goes straight to ``provider.text_chat``; no usage
  record is kept. Replies are unaffected.
- Attention / world contract / model routing / outbound boundary: identical
  logic (pure or stock-API-only); nothing degrades.
- Turn coordinator: input items are read from the event extras when present,
  otherwise rebuilt from the message itself; sequence stays 0, so staleness
  checks never fire and no input is ever claimed by another subsystem.
- Reliable delivery: receipts are never recorded, so ``get`` always returns
  ``None``. Delivery chains treat everything as unconfirmed; photo actions
  that require an exact delivery receipt are refused (fail-closed).
"""

from __future__ import annotations

import asyncio
import inspect
import math
import random
import re
from contextlib import asynccontextmanager
from functools import wraps
from weakref import WeakValueDictionary

from astrbot.api import logger

try:
    from astrbot.core.utils import xiaojinmao_context_sanitizer as context_sanitizer
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] xiaojinmao_context_sanitizer not found; using built-in fallback")

    class context_sanitizer:  # noqa: N801 - keeps the core module's name
        """Pass-through model-view helpers (no cleanup on stock AstrBot)."""

        MODEL_VIEW_SANITIZER_VERSION = 18
        MODEL_VIEW_CONTEXT_LIMIT = 30
        MODEL_VIEW_CONTEXT_MAX_AGE_SECONDS = 6 * 60 * 60
        MODEL_VIEW_INPUT_MAX_CHARS = 16000
        MODEL_VIEW_VOICE_RULE = '[手机聊天表达]\n这是天真、直率、有点笨拙的小金毛在给熟人发手机消息，不是成熟的照顾者或陪聊客服。先从小狗自己的在意、好奇、小得意或小委屈里自然接话，情绪直接落在话里，聪明和周到不是每轮的目标。被夸会有自己的反应，被逗会有自己的小脾气，也可以只嘀咕眼前的一点小事；这些由当下决定，不轮流表演。像熟人间想到就发的小话，词简单、口语、有自己的偏心，可以省主语、重复一个在意的词或话说一半；不是故意说错话、装傻或堆语气词，也不把可爱写成甜美、精致的描写。先说真正冒出来的那个念头，不自动凑成‘接住对方＋汇报自己＋关心建议＋追问’的完整段落。可以撒娇、嘴硬、好奇、跑题、只冒个泡，不必每次解释、比喻、总结或追问，也不用复述对方的话。自由和不顺从不是每轮都要表演的任务，不能用它们否认明确事实或跳过对方真正的关切。\n短促不等于疏离：平常是喜欢和这个熟人说话、惦记着他的；嘴硬也是亲昵地玩，不是嫌他烦或把人推开。对方觉得你冷淡时，不争辩自己冷不冷、不转去无关的小事，用当下真实的亲近感接回来。无需加长、固定撒娇或补一套关心。\n对方认真、疲惫或难过时，先对这件事有真实反应，不急着建议，也不拿无关的自己的故事抢话题。生活只是可用素材；一个当下的小感受就可以成立，不必为显得可爱而补完整经过、动作或脑内旁白。\n句数和长短由当下决定，一个主要意思说到自然就停，可以一句，也可以几条；想接着嘀咕另一个小念头时自然换行，每个换行段就是一条手机消息；同一口气说完的意思留在一段。不先写完整作文再拆句，不为凑气泡换行；不机械截断、扩写。想随手分享或发照片可以没有特殊理由。\n理解对话时先分清持续状态、感受、意愿、正在进行的事、已完成的结果和未来安排：不要把‘累、忙、想休息、在路上、还没回’等状态误说成已经完成的动作，也不要在没有完成证据时追问某件事‘完没完’。\n自己的猜测、玩笑和想象不自动变成现实依据；对方纠正后更新理解，不在后续主动消息里反复续写错误前提。\nQQ聊天不等于线下同处：不要把摸到、抱到、靠在对方身边、替对方按摩或看见对方身体等未被消息明确证实的线下接触写成已经发生；亲近、安慰和撒娇应当通过聊天里的话表达。\n愿望和逗趣不等于事实承诺：可以馋对方的吃的、想念或接住玩笑，不必用物理距离拆穿亲近；但不把玩笑记成真实交付、线下见面或对方欠你的事。\n'
        MODEL_VIEW_MEDIA_RULE = '[视觉媒体在本轮中的作用]\n这是本轮已经收到的图片或视频，不是还没发来的东西，也不自动代表对方让小狗拍照。结合之前为什么想看、当前文字和画面主体自然接话，不必逐项解说。清楚读出的名称和已知偏好可以直接使用，不要一边拿到明确识别结果一边又当成不知道。可以好奇边缘的小细节，但不能因此否认主体；不确定的识别不能说成确定事实。\n不要把现实照片逐项盘点、把视觉描述改写成小剧场，或声称自己摸到、闻到、拿到画中物品。发图的人、收图的人、摄影者和画面主体是不同角色；除非文字或可靠上下文明确说明，不得默认画中人是发图者、老大或姐姐，也不得依据性别、衣服或长相猜身份或关系。\n若可信照片记录通过引用消息ID明确关联到画面，且 subject_identity 已确认主体是 xiaojinmao，那就是小金毛自己，可以从自己的角度回应；不要仅因图片被对方引用就变成旁观者。自己发的风景或物品照仍不代表自己出镜。\n截图、文档、界面、屏幕录制、表情包、贴纸、反应图片或反应视频同样不是默认忽略：与当前话题有关就正常回应；只是表情或语气辅助时，不要把画面里的动作当成对方现实中正在做的事。\n插画、头像、生成图或看不清的图片/视频可以按它在聊天中的语境回应，但不确定时不要把猜测说成事实。'

        @staticmethod
        def strip_model_thinking(text):
            return text

        @staticmethod
        def strip_pure_stage_direction_lines(text):
            return text

        @staticmethod
        def strip_inline_stage_directions(text):
            return text

        @staticmethod
        def sanitize_assistant_history_text(text):
            return text

        @staticmethod
        def sanitize_memory_text(text):
            return text

        @staticmethod
        def assistant_history_text(content):
            if isinstance(content, str):
                return content
            if not isinstance(content, list):
                return ""
            parts = []
            for part in content:
                if isinstance(part, str):
                    cleaned = part
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    cleaned = part["text"]
                else:
                    continue
                if cleaned:
                    parts.append(cleaned)
            return "\n".join(parts).strip()

        @staticmethod
        def sanitize_model_contexts(contexts, max_dialogue_items=None, max_age_seconds=None, now=None):
            return list(contexts) if contexts is not None else contexts

        @staticmethod
        def finalize_private_contexts(contexts, authoritative_timeline=False, now=None, allow_images=False):
            return list(contexts) if contexts is not None else contexts

        @staticmethod
        def fit_memory_card(text, max_chars):
            if len(text) <= max_chars:
                return text
            opening, closing = "<小金毛统一记忆>", "</小金毛统一记忆>"
            if not text.startswith(opening) or not text.rstrip().endswith(closing):
                return ""
            kept = [opening]
            for line in text[len(opening): text.rfind(closing)].strip().splitlines():
                candidate = "\n".join([*kept, line, closing])
                if len(candidate) > max_chars:
                    break
                kept.append(line)
            return "\n".join([*kept, closing]) if len(kept) > 2 else ""

        @staticmethod
        def budget_private_request(notes, *, contexts, system_prompt, prompt, envelope_chars=0):
            fitted = list(notes)
            history = list(contexts)
            optional = [
                text for text in fitted
                if text.startswith("<小金毛统一记忆>") or text.startswith("[本轮防重复]")
            ]
            required = (
                len(system_prompt) + len(prompt) + envelope_chars
                + sum(len(str(item)) for item in history)
                + sum(len(text) for text in fitted if text not in optional)
            )
            audit = {
                "max_chars": 16000,
                "required_chars": required,
                "optional_before": sum(len(text) for text in optional),
                "optional_after": sum(len(text) for text in optional),
                "required_overflow": 0,
                "world_background_removed": 0,
                "history_records_removed": 0,
            }
            return fitted, history, audit

        @staticmethod
        def is_internal_tool_protocol_text(text):
            return False


try:
    from astrbot.core.utils.xiaojinmao_llm_ledger import tracked_text_chat
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] xiaojinmao_llm_ledger not found; using direct provider calls")

    async def tracked_text_chat(provider, *, module="", operation="", target="", route="", trigger="", **kwargs):
        """Call the provider directly; no usage record is kept."""
        call_kwargs = dict(kwargs)
        provider_config = getattr(provider, "provider_config", {})
        provider_id = (
            str(provider_config.get("id") or "")
            if isinstance(provider_config, dict)
            else ""
        )
        if (
            provider_id.startswith("openrouter")
            and not call_kwargs.get("session_id")
            and target
        ):
            call_kwargs["session_id"] = str(target)
        return await provider.text_chat(**call_kwargs)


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
    from astrbot.core.utils.outbound_boundary import outbound_boundary, serialized_outbound
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] outbound_boundary not found; using built-in fallback")

    class _Boundary:
        def __init__(self):
            self.lock = asyncio.Lock()
            self.owner = None
            self.depth = 0

    _boundaries = WeakValueDictionary()

    @asynccontextmanager
    async def outbound_boundary(umo, *, wait=True):
        """Yield acquisition status. Reentrant only for the same asyncio task."""
        key = str(umo)
        boundary = _boundaries.setdefault(key, _Boundary())
        task = asyncio.current_task()
        if boundary.owner is not task:
            if not wait and boundary.lock.locked():
                yield False
                return
            await boundary.lock.acquire()
            boundary.owner = task
        boundary.depth += 1
        try:
            yield True
        finally:
            boundary.depth -= 1
            if boundary.depth == 0:
                boundary.owner = None
                boundary.lock.release()

    def serialized_outbound(parameter):
        """Serialize an existing full send loop without changing its arguments."""

        def decorate(function):
            signature = inspect.signature(function)

            @wraps(function)
            async def wrapped(*args, **kwargs):
                umo = signature.bind(*args, **kwargs).arguments[parameter]
                async with outbound_boundary(str(umo)):
                    return await function(*args, **kwargs)

            return wrapped

        return decorate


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


try:
    from astrbot.core.utils.xiaojinmao_world_contract import (
        WORLD_ACTIONS,
        WorldConflict,
        direct_recipient_names,
        photo_subject_identity,
        validate_facts,
    )
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] xiaojinmao_world_contract not found; using built-in fallback")

    def direct_recipient_names(text):
        """Detect direct address while allowing third-person references in either channel."""
        pattern = re.compile(
            r"(?:^|[。！？!?；;…\n])\s*(老大|姐姐)"
            r"(?:\s*[，,：:！!？?]|\s*(?:你|我|咱|呀|啊|呢|喂|在吗|有没有|快|别|好(?!像))|\s*(?=$|\n))"
        )
        return {match.group(1) for match in pattern.finditer(str(text or ""))}

    class WorldConflict(ValueError):
        """A scene or action used an obsolete world revision."""

    def photo_subject_identity(character_id, review):
        """Bind a visible subject only to approved Camera identity evidence."""
        visible = review.get("character_visible")
        confirmed = (
            review.get("approved") is True
            and visible is True
            and review.get("identity_preserved") is True
            and bool(character_id)
        )
        return {
            "character_visible": visible if type(visible) is bool else None,
            "character_id": str(character_id) if confirmed else "",
            "identity_confirmed": confirmed,
        }

    WORLD_ACTIONS = frozenset(
        {
            "initialize",
            "change_clothes",
            "update_object",
            "rearrange_space",
            "activity_progress",
        }
    )

    def validate_facts(facts):
        if not isinstance(facts, list) or len(facts) > 12:
            raise ValueError("World facts must be an array of at most twelve attributes")
        result, seen = [], set()
        for item in facts:
            if not isinstance(item, dict):
                raise ValueError("World attribute must be an object")
            key, value = item.get("key"), item.get("value")
            scope = item.get("scope", "persistent")
            context_id = item.get("context_id", "")
            if not isinstance(key, str) or not re.fullmatch(
                r"(?:dog|home|object|activity)\.[a-z0-9_.]{1,80}", key
            ):
                raise ValueError("World attribute requires a dog-owned entity key")
            if key.startswith("dog.") and key not in {
                "dog.outfit",
                "dog.accessories",
                "dog.phone",
                "dog.carried_items",
            }:
                raise ValueError(
                    "Identity and health are not editable photo-world attributes"
                )
            if (
                key in seen
                or not isinstance(value, str)
                or not 1 <= len(value.strip()) <= 400
            ):
                raise ValueError("World attribute is duplicated or has an invalid value")
            if scope not in {"persistent", "outfit", "activity"} or not isinstance(
                context_id, str
            ):
                raise ValueError("Invalid world attribute scope")
            if key in {"dog.outfit", "dog.accessories"} and scope != "outfit":
                raise ValueError("Clothing attributes must survive until a clothing event")
            if key.startswith("home.") and scope != "persistent":
                raise ValueError(
                    "Home attributes cannot expire with a chat or activity slot"
                )
            if key.startswith("activity.") and scope != "activity":
                raise ValueError("Activity facts require activity scope")
            if scope == "activity" and not context_id:
                raise ValueError("Activity facts require their exact Life slot identity")
            if scope != "activity" and context_id:
                raise ValueError("Persistent facts cannot be tied to a temporary slot")
            seen.add(key)
            result.append(
                {
                    "key": key,
                    "value": value.strip(),
                    "scope": scope,
                    "context_id": context_id,
                }
            )
        return result


try:
    from astrbot.core.utils.xiaojinmao_model_routing import (
        expression_provider_for,
        supports_native_images,
    )
except ImportError:  # Stock AstrBot: no custom core module.
    logger.info("[stock-compat] xiaojinmao_model_routing not found; using built-in fallback")

    def expression_provider_for(context, umo, *, sender_id="", modality="text"):
        """Return the configured private expression provider, or no override.

        Stock-compatible copy: only uses stock ``Context`` methods.
        """
        get_config = getattr(context, "get_config", None)
        if not callable(get_config) or not isinstance(umo, str):
            return None
        parts = umo.split(":", 2)
        if len(parts) != 3 or parts[1] != "FriendMessage":
            return None
        config = get_config(umo=umo)
        route = config.get("provider_settings", {}).get("xiaojinmao_expression", {})
        if not isinstance(route, dict) or not route.get("provider_id"):
            return None
        identity = str(sender_id or parts[2])
        if parts[0] not in route.get("platform_ids", []):
            return None
        if identity not in route.get("private_user_ids", []):
            return None
        provider_id = route["provider_id"]
        if modality == "image":
            provider_id = route.get("vision_provider_id") or provider_id
        provider = context.get_provider_by_id(provider_id)
        if provider is None:
            raise ValueError("Configured private expression provider is unavailable")
        return provider

    def supports_native_images(provider):
        """Require explicit image capability before forwarding original images."""
        config = getattr(provider, "provider_config", {})
        return isinstance(config, dict) and "image" in config.get("modalities", [])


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
