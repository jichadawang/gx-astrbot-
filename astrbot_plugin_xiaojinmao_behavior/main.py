"""
astrbot_plugin_xiaojinmao_behavior - 小金毛核心行为引擎

第一阶段：说话习惯学习。
  统计预筛 → LLM 挖掘（Haiku 省钱）→ 按人注入。
  只在你和姐姐说了独特表达时才注入，不盲注不浪费。

后续阶段：
  第二阶段：风格示例库（40+ 场景 × 每组 5-10 组短对话）。
  第三阶段：场景匹配 + 知识库检索。
  目标：全面替代 astrbot_plugin_self_learning。
"""
import asyncio, importlib, json, os, re, time, random, urllib.error, urllib.request
from datetime import datetime

from astrbot.api import logger, AstrBotConfig
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
from ._optional_core import context_sanitizer as _context_sanitizer

# Plugin hot reload does not normally reload AstrBot core modules.  This pure,
# stateless utility can be refreshed safely when the on-disk implementation is
# newer, so a plugin reload is enough to activate model-view cleanup fixes.
if getattr(_context_sanitizer, "MODEL_VIEW_SANITIZER_VERSION", 0) < 17:
    _context_sanitizer = importlib.reload(_context_sanitizer)

_assistant_history_text = _context_sanitizer.assistant_history_text
_sanitize_assistant_history_text = _context_sanitizer.sanitize_assistant_history_text
_sanitize_model_contexts = _context_sanitizer.sanitize_model_contexts
_MODEL_VIEW_VOICE_RULE = _context_sanitizer.MODEL_VIEW_VOICE_RULE
_MODEL_VIEW_MEDIA_RULE = _context_sanitizer.MODEL_VIEW_MEDIA_RULE


def _request_has_visual_input(req) -> bool:
    """Return whether the current request carries image/video content.

    Conversation history is intentionally ignored: the media rule belongs only
    to the current media-bearing turn, not to ordinary text turns that happen
    to have an old image or video somewhere in their history.
    """
    for attr_name in ("image_urls", "video_urls"):
        media_urls = getattr(req, attr_name, None)
        if isinstance(media_urls, str):
            media_urls = (media_urls,)
        if isinstance(media_urls, (list, tuple)) and any(
            str(url or "").strip() for url in media_urls
        ):
            return True

    visual_part_types = {"image", "image_url", "video", "video_url", "video_attachment"}
    media_text_markers = (
        "<image_caption",
        "[引用视频内容转述]",
        "[当前引用视频内容转述]",
        "[刚刚直发的视频内容转述]",
        "[历史引用视频内容转述]",
        "[视频观察]",
    )

    if any(marker in str(getattr(req, "prompt", "") or "") for marker in media_text_markers):
        return True

    for part in getattr(req, "extra_user_content_parts", None) or []:
        if isinstance(part, dict):
            if part.get("type") in visual_part_types:
                return True
            text = part.get("text", "")
        else:
            if getattr(part, "type", None) in visual_part_types:
                return True
            text = getattr(part, "text", "")
        if any(marker in str(text or "") for marker in media_text_markers):
            return True
    return False

try:
    from astrbot.core.agent.message import TextPart
except ImportError:
    TextPart = None
try:
    from astrbot.api.message_components import Plain
except ImportError:
    from astrbot.core.message.components import Plain

# ── 常量 ──
GONGXIAN_QQ = "1000000001"
JINGYI_QQ = "1000000002"
PLUGIN_DATA_DIR = os.path.join("data", "plugin_data", "astrbot_plugin_xiaojinmao_behavior")
DATA_FILE = os.path.join(PLUGIN_DATA_DIR, "data.json")

# 行为归纳走已验证的 AWS 模型；与日常聊天模型分离，避免后台任务
# 重新触发余额不足的直连账户。
MINING_MODEL = "bedrock-mantle/xai.grok-4.3"

# 时控。
MINING_INTERVAL = 6 * 3600          # 每 6 小时挖一次
EVAL_INTERVAL = 7 * 24 * 3600       # 每 7 天自评一次
BG_TICK = 180                        # bg_loop 检查间隔（秒）
BARK_KEY = os.getenv("XIAOJINMAO_BARK_KEY", "")  # 在环境变量里配自己的 Bark 设备 key，勿硬编码
BARK_API_BASE = f"https://api.day.app/{BARK_KEY}"
BARK_PROXY_URL = os.getenv("XIAOJINMAO_BARK_PROXY", "http://127.0.0.1:7897")
BARK_TIMEOUT = 12

# 词候选的门槛：同一个词出现在 N 条不同消息里才进候选池。
CANDIDATE_THRESHOLD = 3
SHORT_PHRASE_THRESHOLD = 6
MIN_AUTO_PHRASE_CHARS = 4

# These words describe the pet/persona itself or ordinary emotional texture.
# They remain available in the user's actual message and in the learned data,
# but do not need a per-turn explanatory prompt that primes the same style.
_NON_INJECTABLE_HABIT_PHRASES = frozenset(
    {
        "小狗",
        "小金毛",
        "笨蛋",
        "笨笨的",
        "嘿嘿",
        "嗯呢",
        "嗯呐",
        "略略略",
        "哼",
    }
)

# 旧版自动挖掘曾把普通寒暄、称呼和字面可直接理解的短句误收成“黑话”。
# 这份集合只用于迁移已知的旧脏数据；未来候选由下方的语义偏移闸门统一判断。
_LEGACY_LOW_INFORMATION_PHRASES = frozenset(
    {
        "hi小狗",
        "嗯呢",
        "好喔",
        "小狗",
        "嗯呐",
        "小狗我跟你说",
        "嘿嘿",
        "谢谢你小狗",
        "有点困困",
        "好喔小狗",
        "去吧",
    }
)


def _is_obviously_literal_candidate(phrase: str) -> bool:
    """Reject ordinary compositional chat before spending an LLM call on it."""
    compact = re.sub(r"[\s，。！？、；：,.!?~～]+", "", str(phrase or "")).lower()
    if not compact:
        return True
    if compact in _LEGACY_LOW_INFORMATION_PHRASES:
        return True
    if re.fullmatch(r"(?:hi|hello|你好|早|晚安)(?:呀|啊|哦|喔|啦|小狗|姐姐|老大)*", compact):
        return True
    if re.fullmatch(r"(?:嗯|好|哦|喔|噢|嘿|哈|嘻){2,}", compact):
        return True
    return False


MODEL_VIEW_HISTORY_RULE = (
    _MODEL_VIEW_VOICE_RULE
    + "\n\n[对话历史用法]\n"
    "历史中的旧回复只用于理解发生过什么，不是本轮要照抄的句式、动作、口头禅或长短示范。"
    "当前消息优先；旧历史不能替当前用户发言，也不能替小狗制造现在的状态。"
    "旧回复中的躲闪、猜测和建议不是必须维护的立场；对方追问、纠正或说已经做了别的事时，更新理解，不替旧话找借口。"
    "直接问词义或具体问题时，知道就自然回答，不确定就坦白不懂或只问必要的澄清，不把未回答归咎于对方没给答案。"
    "引用保留原说话人身份：引用小狗的话不是用户的新主张；用户明确追问自己引用的旧问题时，那个问题仍是本轮待答，不因放在引用里而忽略。"
    "当前的难受、委屈或表情是本轮交流的一部分，先对此有真实反应；不只复述现状，也不把小狗先前的提议当成对方现在的打算。"
    "聊天正文不要仿写历史记录的方括号日期时间前缀。"
    "历史里已经回应过的临时状况，只有当前消息明确追问、引用或继续时才能再提；不能因为它仍留在历史里就自动重新解释、追加建议或当成新的事情。"
)

# 陌生表达确认是旁路状态：不阻塞正常聊天，也不允许跨很久的对话继续生效。
# ── 停用词：这些就算出现 1000 次也不可能是习惯 ──
_STOP = frozenset({
    "的","了","是","在","我","有","和","就","不","人","都","一","个",
    "上","也","很","到","说","要","去","你","会","着","没","看",
    "自","这","那","他","她","它","们","对","把","让","被","给","从",
    "还","比","得","过","可","能","为","以","而","但","或","如","与",
    "等","及","其","之","来","中","下","大","小","多","少","更","最",
    "才","已","经","正",
    "吗","吧","呢","啊","哦","嗯","呀","哈","啦","噢","嘛","哇",
    "呵","嘿","唉","哎","哟","喔",
    "这个","那个","什么","怎么","哪里","这里","那里","哪个",
    "这些","那些","我们","你们","他们","大家","自己","别人",
    "知道","觉得","感觉","可以","应该","需要","已经","开始","然后",
    "因为","所以","虽然","如果","但是","而且","还是","只是","只有",
    "没有","不是","不会","不能","不要","不用","不行","不敢",
    "出来","出去","进来","起来","下去","回来","过来",
    "看到","听到","想到","说的","做的",
    "今天","昨天","明天","现在","刚刚","刚才","以后","以前","时候",
    "真的","确实","其实","当然","特别","非常","一直","比较","最后",
    "首先","接着","终于","竟然",
    "朋友","老师","同学","家里","公司","学校","手机","电脑","东西",
    "哈哈","呵呵","嘻嘻","嗯嗯","啊啊",
    "谢谢","感谢","抱歉","没事","好的","好吧","对了","完了",
    "图片","表情","语音","视频","文件","链接",
})


def _extract_phrases(text: str) -> list[str]:
    """从用户消息里切出候选短语，跳过停用词。"""
    if not text:
        return []
    # 按中文标点/空格/换行切分
    segs = re.split(r"[，。！？、；：“”‘’（）【】《》\s\n]+", text)
    out = []
    for s in segs:
        s = s.strip()
        if len(re.sub(r"\s+", "", s)) < MIN_AUTO_PHRASE_CHARS:
            continue
        if s in _STOP:
            continue
        if _is_obviously_literal_candidate(s):
            continue
        if "[" in s or "]" in s or "（" in s or "）" in s or "系统" in s or "引用" in s:
            continue
        out.append(s)
    return out


def _load_data() -> dict:
    os.makedirs(PLUGIN_DATA_DIR, exist_ok=True)
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"phrases": [], "usage_log": [], "last_mine": 0, "last_eval": 0}


def _save_data(data: dict):
    os.makedirs(PLUGIN_DATA_DIR, exist_ok=True)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _migrate_legacy_phrase_quality(data: dict) -> int:
    """Deactivate known legacy false positives without deleting audit history."""
    changed = 0
    for entry in data.get("phrases", []):
        phrase = str(entry.get("phrase", "") or "").strip()
        source = str(entry.get("source", "") or "")
        if source == "confirmed_daily_expression":
            continue
        if phrase not in _LEGACY_LOW_INFORMATION_PHRASES:
            continue
        if entry.get("active", True):
            entry["active"] = False
            changed += 1
        if not source:
            entry["source"] = "legacy_auto_mined"
        entry["disabled_reason"] = "普通字面表达，不具备需要额外解释的稳定特殊含义"
    return changed


def _user_name(qq: str) -> str:
    return {GONGXIAN_QQ: "老大", JINGYI_QQ: "姐姐"}.get(qq, qq)


# ── 数据模型便利方法 ──
def _get_phrase(data: dict, phrase: str, user_qq: str) -> dict | None:
    for p in data.get("phrases", []):
        if p.get("phrase") == phrase and p.get("user_qq") == user_qq:
            return p
    return None


def _upsert_phrase(data: dict, phrase: str, user_qq: str, **kw):
    existing = _get_phrase(data, phrase, user_qq)
    if existing:
        existing.update(kw)
    else:
        entry = {"phrase": phrase, "user_qq": user_qq, "user_name": _user_name(user_qq),
                 "discovered_at": time.time(), "active": True, "meaning": "", "examples": []}
        entry.update(kw)
        data.setdefault("phrases", []).append(entry)


def _spoken_input_text(event) -> str | None:
    """Learn from typed QQ inputs, never from the model-facing prompt.

    Returns None when the input provenance is explicitly malformed; callers
    skip that round of learning/injection instead of learning render or
    replay metadata as a habit.
    """
    items = event.get_extra("_astrbot_turn_input_items", None)
    if items is not None:
        if not isinstance(items, (list, tuple)):
            logger.error(
                "[小金毛行为] QQ 输入来源元数据畸形，跳过本轮行为学习: %r",
                type(items).__name__,
            )
            return None
        return "\n".join(str(item.get("text", "") or "") for item in items
                         if isinstance(item, dict)).strip()
    return str(event.message_str or "").strip()


def _quarantine_control_only_habits(data: dict) -> int:
    """Retain but deactivate legacy habits sourced solely from renderer metadata."""
    headers = (
        "【同一位QQ好友在一小段时间内连续发来的消息。",
        "【之前未完成的消息；",
        "【刚刚收到的消息；",
    )
    def genuine_example(example):
        return "\n".join(line for line in str(example).splitlines()
                         if not line.startswith(headers))
    count = 0
    for entry in data.get("phrases", []):
        phrase = str(entry.get("phrase", "") or "")
        examples = entry.get("examples", [])
        if (phrase and examples and any(phrase in str(e) for e in examples)
                and not any(phrase in genuine_example(e) for e in examples)):
            if entry.get("active", True):
                entry["active"] = False
                entry["quarantine_reason"] = "renderer_metadata_not_user_speech"
                count += 1
    for phrases in data.get("_counts", {}).values():
        for phrase, info in phrases.items():
            examples = info.get("examples", [])
            if examples and not any(phrase in genuine_example(e) for e in examples):
                info["quarantine_reason"] = "renderer_metadata_not_user_speech"
    return count


def _proxy_connect_failed(exc: BaseException) -> bool:
    """True only when the proxy connection itself failed before the POST was sent.

    An HTTP response (even an error status) means the request reached the
    server; a read timeout or an unclear delivery must never be retried
    blindly, or the push could be delivered twice.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return False
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        return isinstance(reason, OSError) and not isinstance(reason, TimeoutError)
    return False


@register("astrbot_plugin_xiaojinmao_behavior", "gongxian",
          "小金毛核心行为引擎 — 替代self-learning", "0.2.0")
class XiaojinmaoSpeechPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig = None):
        super().__init__(context)
        self._data = _load_data()
        migrated = _migrate_legacy_phrase_quality(self._data)
        migrated += _quarantine_control_only_habits(self._data)
        if migrated:
            _save_data(self._data)
            logger.info("[小金毛行为] 已停用旧版低信息词条=%d", migrated)

        # 统计预筛：内存计数器，定期持久化。
        # {user_qq: {phrase: {"count": N, "msg_ids": [ts...], "examples": [str...]}}}
        self._counts: dict[str, dict[str, dict]] = {}
        self._load_counts()
        self._last_bark_date = ""
        self._bark_retry_after = 0.0

        self._bg_task: asyncio.Task | None = None
        logger.info("[小金毛行为] 已启动，现有词条=%d", len(self._data.get("phrases", [])))

    # ── 持久化 helpers ──

    def _load_counts(self):
        self._counts = self._data.get("_counts", {}) or {}
        # 保证两个用户都有计数器
        for qq in (GONGXIAN_QQ, JINGYI_QQ):
            self._counts.setdefault(qq, {})
            self._counts[qq] = {
                phrase: info
                for phrase, info in self._counts[qq].items()
                if len(re.sub(r"\s+", "", str(phrase or ""))) >= MIN_AUTO_PHRASE_CHARS
            }

    def _persist(self):
        self._data["_counts"] = self._counts
        _save_data(self._data)

    @filter.llm_tool(name="record_daily_expression")
    async def record_daily_expression(
        self,
        event: AstrMessageEvent,
        expression: str,
        source_text: str = "",
    ) -> str:
        """仅在用户明确说明某个表达不是外部梗时，记录这一小段日常表达。"""
        if not event.is_private_chat():
            return "只允许在老大或姐姐的私聊中记录日常表达。"
        qq = str(event.get_sender_id() or "")
        if qq not in (GONGXIAN_QQ, JINGYI_QQ):
            return "当前对象不是可记录日常表达的主人。"

        phrase = re.sub(r"\s+", " ", str(expression or "")).strip()[:240]
        if not phrase:
            return "没有收到明确的表达片段，暂不记录。"

        existing = _get_phrase(self._data, phrase, qq)
        examples = list(existing.get("examples", [])) if existing else []
        source = str(source_text or "").strip()[:300]
        if source and source not in examples:
            examples.append(source)
        _upsert_phrase(
            self._data,
            phrase,
            qq,
            meaning="对方确认的日常表达；结合上下文理解，不按网络梗搜索。",
            examples=examples[-5:],
            active=True,
            source="confirmed_daily_expression",
        )
        self._persist()
        logger.info("[小金毛行为] 已记录确认的日常表达(%s): %s", qq, phrase[:80])
        return "已记录这段日常表达；后续只在语境合适时理解或使用。"

    def _add_to_count(self, user_qq: str, phrase: str, msg_text: str):
        now = time.time()
        c = self._counts.setdefault(user_qq, {}).setdefault(phrase, {"count": 0, "msg_ids": [], "examples": []})
        # 避免同一条消息被多次计数（用时间戳近似去重）
        if c["msg_ids"] and now - c["msg_ids"][-1] < 0.5:
            return
        c["count"] += 1
        c["msg_ids"].append(now)
        if len(c["examples"]) < 5:
            c["examples"].append(msg_text)

    # ── 生命周期 ──

    async def initialize(self):
        self._bg_task = asyncio.create_task(self._bg_loop())

    async def terminate(self):
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
        self._persist()

    async def _get_recent_bot_replies(self, umo: str, n: int = 3) -> list[str]:
        """从 conversation_manager 取最近 n 条 bot 回复。"""
        try:
            cm = getattr(self.context, "conversation_manager", None)
            if not cm:
                return []
            cid = await cm.get_curr_conversation_id(umo)
            if not cid:
                return []
            conv = await cm.get_conversation(umo, cid)
            if not conv or not conv.history:
                return []
            h = json.loads(conv.history) if isinstance(conv.history, str) else conv.history
            if not isinstance(h, list):
                return []
            replies = []
            for message in h:
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                spoken_text = _assistant_history_text(message.get("content"))
                if spoken_text:
                    replies.append(spoken_text)
            return replies[-n:]
        except Exception:
            return []

    @staticmethod
    def sanitize_assistant_history_text(text: str) -> str:
        """Expose the shared deterministic assistant-history cleanup."""
        return _sanitize_assistant_history_text(text)

    @staticmethod
    def sanitize_model_contexts(contexts) -> list:
        """Build a model-only history view without changing persisted history."""
        return _sanitize_model_contexts(contexts)

    def _build_style_guardrail(self, recent_replies: list[str]) -> str:
        if len(recent_replies) < 2:
            return ""
        openings = [
            re.split(r"[，。！？!?\n]", str(reply or ""), maxsplit=1)[0].strip()[:8]
            for reply in recent_replies[-2:]
        ]
        if not openings[0] or openings[0] != openings[1]:
            return ""
        return (
            "[本轮防重复]\n"
            "最近连续回复的开头相似，本轮不要复用这个起手式；仍按主人格和当前对话自然回应。"
        )

    async def build_runtime_style_note(self, umo: str, text: str) -> str:
        del text
        replies = await self._get_recent_bot_replies(umo, n=3)
        return self._build_style_guardrail(replies)

    async def _bg_loop(self):
        await asyncio.sleep(30)
        while True:
            try:
                now = time.time()
                # 每 6 小时挖一次（有候选人时）
                last_mine = self._data.get("last_mine", 0)
                if now - last_mine >= MINING_INTERVAL:
                    candidates = self._collect_candidates()
                    if candidates:
                        await self._run_mining(candidates)
                        self._data["last_mine"] = now
                        self._persist()
                # 每周自评一次
                last_eval = self._data.get("last_eval", 0)
                if now - last_eval >= EVAL_INTERVAL:
                    await self._run_eval()
                    self._data["last_eval"] = now
                    self._persist()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.error("[小金毛行为] bg_loop 异常", exc_info=True)
            await asyncio.sleep(BG_TICK)

    def _collect_candidates(self) -> list[dict]:
        """从计数器里提取候选词（出现 ≥ 3 条不同消息的）。"""
        candidates = []
        for user_qq, phrases in self._counts.items():
            for phrase, info in phrases.items():
                if info.get("quarantine_reason"):
                    continue
                compact_len = len(re.sub(r"\s+", "", str(phrase or "")))
                # 两三字普通口语的歧义极高，不能靠少量聊天自动猜出反字面
                # 含义；真有特殊用法时走已有的用户明确确认通道。
                if compact_len < MIN_AUTO_PHRASE_CHARS:
                    continue
                if _is_obviously_literal_candidate(phrase):
                    continue
                threshold = (
                    SHORT_PHRASE_THRESHOLD
                    if compact_len <= 5
                    else CANDIDATE_THRESHOLD
                )
                distinct_examples = {
                    re.sub(r"\s+", " ", str(example or "")).strip()
                    for example in info.get("examples", [])
                    if str(example or "").strip()
                }
                required_examples = 3 if compact_len <= 5 else 2
                if info["count"] >= threshold and len(distinct_examples) >= required_examples:
                    # 如果已经是已确认的词条，跳过
                    if _get_phrase(self._data, phrase, user_qq):
                        continue
                    candidates.append({
                        "phrase": phrase,
                        "user_qq": user_qq,
                        "user_name": _user_name(user_qq),
                        "count": info["count"],
                        "examples": info["examples"][:3],
                    })
        # 最多一次跑 10 个，避免 Haiku 处理超长
        return candidates[:10]

    # ── LLM 挖掘（三重推理，一次 Haiku 批量处理） ──

    async def _run_mining(self, candidates: list[dict]):
        """用 Haiku 三重推理确定哪些是真正的说话习惯。"""
        lines = []
        for i, c in enumerate(candidates, 1):
            ex = "；".join(c["examples"][:3])
            lines.append(f'{i}. "{c["phrase"]}" — {c["user_name"]} 常说')
            lines.append(f'   上下文举例：{ex}')
        prompt = (
            "你是一个语言习惯分析器。分析以下短语是否为该用户的独特表达习惯（黑话/惯用语/特殊语气词）。\n\n"
            "对每个短语按三步判断：\n"
            "1. 带上下文看：该词在提供的对话实例里是什么意思？有什么特殊用法？\n"
            "2. 只看词本身：该词脱离上下文后，常规的字面含义是什么？\n"
            "3. 对比判定：上下文含义 vs 字面含义是否明显不同？如果不同 → 说明这可能是一个独特表达。\n\n"
            "必须同时参考至少两条不同语境；只要不同语境仍可按普通字面解释，就不能擅自创造反字面含义。\n"
            "confidence 表示证据对特殊含义的支持度，不是语言是否自然；证据互相矛盾时必须低于0.8。\n"
            "has_semantic_shift 只有在至少两条实例共同证明它不能按普通字面直接理解时才可为 true。\n"
            "evidence 必须列出至少两条相互独立的简短证据，说明特殊含义如何稳定复现。\n\n"
            "注意：'豪'（豪）是'好'（好）的谐音/变体，这种属于表达习惯。\n"
            "'嗯呰嗯呰'（嗯呐嗯呐）是'好的好的'的可爱变体，也属于表达习惯。\n\n"
            "以下情况通常应判定 is_habit=false：\n"
            "1. 只是普通 bot 套话、通用寒暄，如“hi”“你好”“晚安”之类，不能算用户独特表达。\n"
            "2. 只是常规词语的正常用法，没有明显的语义偏移、谐音变体或固定玩梗。\n"
            "3. meaning 要写出这句话在这里的特殊意思，而不是只重复它的字面意思。\n"
            "4. 只有在它明显带有这个人的个人说法、黑话意味、特殊语气或固定用法时，才判 true。\n\n"
            "短语列表：\n" + "\n".join(lines) + "\n\n"
            "只输出 JSON 数组，不要其他文字：\n"
            '[{"candidate_id": 1, "phrase": "豪", "is_habit": true, '
            '"has_semantic_shift": true, "confidence": 0.96, '
            '"meaning": "代替\'好\'，表示肯定/赞同", '
            '"evidence": ["实例1中的用法", "实例2中的用法"]}, ...]'
        )
        try:
            provider = self.context.get_provider_by_id(MINING_MODEL)
            if not provider:
                logger.warning("[小金毛行为] 挖掘失败：无可用行为归纳模型")
                return
            resp = await provider.text_chat(prompt=prompt, contexts=[])
            txt = (resp.completion_text or "").strip()
            m = re.search(r"\[.*\]", txt, re.DOTALL)
            if not m:
                logger.warning(f"[小金毛行为] 挖掘结果解析失败:\n{txt[:200]}")
                return
            results = json.loads(m.group(0))
            for r in results:
                if not isinstance(r, dict):
                    continue
                phrase = str(r.get("phrase", "") or "").strip()
                is_habit = r.get("is_habit", False)
                has_semantic_shift = r.get("has_semantic_shift") is True
                meaning = r.get("meaning", "")
                evidence = [
                    str(item).strip()
                    for item in (r.get("evidence") or [])
                    if str(item).strip()
                ]
                try:
                    confidence = float(r.get("confidence", 0) or 0)
                except (TypeError, ValueError):
                    confidence = 0.0
                # 找到对应的候选
                candidate_id = r.get("candidate_id")
                matched = []
                if isinstance(candidate_id, int) and 1 <= candidate_id <= len(candidates):
                    candidate = candidates[candidate_id - 1]
                    if candidate["phrase"] == phrase:
                        matched = [candidate]
                if not matched:
                    same_phrase = [c for c in candidates if c["phrase"] == phrase]
                    if len(same_phrase) == 1:
                        matched = same_phrase
                if not matched:
                    continue
                user_qq = matched[0]["user_qq"]
                min_confidence = 0.95 if len(re.sub(r"\s+", "", phrase)) <= 5 else 0.90
                if (
                    is_habit
                    and has_semantic_shift
                    and meaning
                    and len(evidence) >= 2
                    and confidence >= min_confidence
                ):
                    _upsert_phrase(self._data, phrase, user_qq,
                                   meaning=meaning,
                                   confidence=confidence,
                                   examples=matched[0].get("examples", [])[:5],
                                   evidence=evidence[:5],
                                   source="auto_mined_semantic_shift",
                                   active=True)
                    logger.info(f"[小金毛行为] ✅ 新习惯: {phrase}({user_qq}) → {meaning} (confidence={confidence:.2f})")
                    await self._push_bark(f"新习惯: {phrase}",
                                          f"{_user_name(user_qq)} 喜欢说「{phrase}」→ {meaning}")
                else:
                    logger.info(
                        "[小金毛行为] ❌ 排除: %s(%s) — 证据不足或非独特表达(confidence=%.2f)",
                        phrase,
                        user_qq,
                        confidence,
                    )
                # 从计数器里删除已处理项
                self._counts.get(user_qq, {}).pop(phrase, None)
            self._persist()
        except Exception:
            logger.error("[小金毛行为] 挖掘异常", exc_info=True)

    # ── 每周自评 ──

    async def _run_eval(self):
        """LLM 扫 usage_log，判断近期使用是否正确。"""
        log = self._data.get("usage_log", [])
        recent = [r for r in log if r.get("ts", 0) > time.time() - EVAL_INTERVAL]
        if not recent:
            logger.info("[小金毛行为] 本周无使用记录，跳过自评")
            return
        lines = [f'({r["ts"]:.0f}) 用户说"{r.get("user_msg","")}" → 狗回"{r.get("bot_reply","")}" 命中词"{r.get("phrase","")}"'
                 for r in recent[:20]]
        prompt = (
            "以下是小金毛近一周使用了学到的说话习惯的记录。请分析每条是否使用正确：\n"
            "- 用得对：在合适的场合自然地用了该习惯\n"
            "- 用得过多：不该用的时候也用了\n"
            "- 用错了：意思用反了或用在不合适的语境\n\n"
            "使用记录：\n" + "\n".join(lines) + "\n\n"
            "输出 JSON：\n"
            '{"summary": "整体评价", "good_phrases": ["在合适场合用的词..."], '
            '"overused": ["用太多的词..."], "misused": {"phrase": "原因说明"}, '
            '"adjustments": [{"phrase": "豪", "action": "keep|weaken|remove"}]}'
        )
        try:
            provider = self.context.get_provider_by_id(MINING_MODEL)
            if not provider:
                return
            resp = await provider.text_chat(prompt=prompt, contexts=[])
            txt = (resp.completion_text or "").strip()
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            if not m:
                return
            result = json.loads(m.group(0))
            for adj in result.get("adjustments", []):
                phrase = adj.get("phrase", "")
                action = adj.get("action")
                for p in self._data.get("phrases", []):
                    if p["phrase"] == phrase:
                        if action == "remove":
                            self._data["phrases"].remove(p)
                            logger.info(f"[小金毛行为] 自评移除: {phrase}")
                        elif action == "weaken" and p.get("active", True):
                            p["eval_weakened"] = True
                        elif action == "keep":
                            p.pop("eval_weakened", None)
                        break
            self._persist()
            logger.info(f"[小金毛行为] 自评完成: {result.get('summary','')}")
        except Exception:
            logger.warning("[小金毛行为] 自评失败", exc_info=True)

    async def _push_bark(self, title: str, body: str):
        """通过 UTF-8 JSON POST 推送 Bark，一天最多一次。

        不把中文拼进 URL 路径，避免 Windows/代理链路把非 ASCII 字符降级为问号。
        请求仍在线程中执行，并明确走本机 Mihomo 代理，避免 TUN 下直连握手不稳定。
        未配 Bark key 时直接跳过；代理连接在 POST 发出前失败时直连试一次，
        HTTP 错误、读超时或送达不明不重发。
        """
        if not BARK_KEY.strip():
            return
        today = datetime.now().strftime("%Y-%m-%d")
        if self._last_bark_date == today:
            return
        if time.monotonic() < self._bark_retry_after:
            return

        # ASCII-only JSON uses \u escapes for Chinese, while the server still receives
        # the exact Unicode text after JSON decoding.
        payload = json.dumps(
            {"title": title, "body": body, "sound": "default"},
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
        request = urllib.request.Request(
            BARK_API_BASE,
            data=payload,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )
        proxy_url = BARK_PROXY_URL.strip()
        if proxy_url:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler(
                    {"http": proxy_url, "https": proxy_url}
                )
            )
        else:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def _send(via):
            with via.open(request, timeout=BARK_TIMEOUT) as response:
                status = response.status if response.status is not None else response.getcode()
                response.read()
                if not 200 <= status < 300:
                    raise RuntimeError(f"HTTP {status}")
                return status

        def _failed(exc):
            self._bark_retry_after = time.monotonic() + 300
            logger.warning(
                "[小金毛行为] Bark 推送失败: %s: %s；5分钟后允许重试",
                type(exc).__name__,
                exc,
            )

        try:
            status = await asyncio.to_thread(_send, opener)
        except Exception as exc:
            if proxy_url and _proxy_connect_failed(exc):
                logger.warning("[小金毛行为] Bark 代理连接失败，直连重试一次: %s", exc)
                try:
                    status = await asyncio.to_thread(
                        _send,
                        urllib.request.build_opener(urllib.request.ProxyHandler({})),
                    )
                except Exception as exc2:
                    _failed(exc2)
                    return
            else:
                _failed(exc)
                return
        self._last_bark_date = today
        self._bark_retry_after = 0.0
        logger.info("[小金毛行为] Bark 推送成功: status=%s", status)

    @filter.on_llm_request(priority=-9000)
    async def inject_expression_core(self, event: AstrMessageEvent, req=None, *args, **kwargs):
        """Clean the temporary model view; the active persona owns expression style."""
        if req is None:
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        if not umo.startswith("小金毛:"):
            return
        from ._optional_core import supports_native_images

        selected = event.get_extra("_astrbot_main_selected_provider", {}) or {}
        provider_id = selected.get("provider_id") if isinstance(selected, dict) else None
        provider = self.context.get_provider_by_id(provider_id) if provider_id else None
        req.contexts = _context_sanitizer.finalize_private_contexts(
            getattr(req, "contexts", None),
            authoritative_timeline=(
                event.get_extra("_xiaojinmao_controlled_qq_context_source") == "durable_world"
                and isinstance(event.get_extra("_astrbot_canonical_history_before_request"), list)
                and not event.get_extra("_xiaojinmao_role_dialogue_ready", False)
            ),
            allow_images=supports_native_images(provider),
        )
        system_prompt = str(getattr(req, "system_prompt", "") or "")
        if "[对话历史用法]" not in system_prompt:
            req.system_prompt = system_prompt.rstrip() + "\n\n" + MODEL_VIEW_HISTORY_RULE

        attention = (getattr(req, "_xiaojinmao_semantic_action_plan", {}) or {}).get("attention", {})
        if attention.get("disposition") == "settling" and attention.get("confidence", 0) >= 0.8:
            extra_parts = getattr(req, "extra_user_content_parts", None)
            if extra_parts is None:
                extra_parts = []
                req.extra_user_content_parts = extra_parts
            acknowledgement_marker = "[本轮自然收住]"
            has_acknowledgement_rule = any(
                acknowledgement_marker in str(
                    getattr(part, "text", part.get("text", ""))
                    if isinstance(part, dict)
                    else getattr(part, "text", "")
                )
                for part in extra_parts
            )
            if not has_acknowledgement_rule and TextPart is not None:
                extra_parts.append(
                    TextPart(
                        text=(
                            "[本轮自然收住]\n"
                            "完整语境看起来正在自然收下这一轮交流。可以简短接住、继续自己的事，"
                            "也可以有真实的新反应；不重讲已经说过的背景，不强行结束或编造告别。"
                        )
                    ).mark_as_temp()
                )

        if _request_has_visual_input(req):
            extra_parts = getattr(req, "extra_user_content_parts", None)
            if extra_parts is None:
                extra_parts = []
                req.extra_user_content_parts = extra_parts
            media_marker = "[视觉媒体在本轮中的作用]"
            has_media_rule = any(
                media_marker in str(
                    getattr(part, "text", part.get("text", ""))
                    if isinstance(part, dict)
                    else getattr(part, "text", "")
                )
                for part in extra_parts
            )
            if not has_media_rule and TextPart is not None:
                extra_parts.append(TextPart(text=_MODEL_VIEW_MEDIA_RULE))

    # ── 核心 hook①：统计预筛（高优先级，在 xiaojinmao_life 之前跑） ──

    @filter.on_llm_request(priority=500)
    async def count_phrases(self, event: AstrMessageEvent, req=None, *args, **kwargs):
        """每条消息进 LLM 前，把用户的独特表达记进计数器。"""
        if req is None:
            return
        try:
            qq = str(event.get_sender_id())
        except Exception:
            logger.warning("[小金毛行为] count_phrases 取 sender_id 失败", exc_info=True)
            return
        if qq not in (GONGXIAN_QQ, JINGYI_QQ):
            return
        text = _spoken_input_text(event)
        if not text:
            return
        phrases = _extract_phrases(text)
        for phrase in phrases:
            self._add_to_count(qq, phrase, text)
        # 每 20 条消息持久化一次（防重启丢数据）
        if random.random() < 0.05:
            self._persist()

    # ── 核心 hook②：注入（在 xiaojinmao_life 之后、self_learning 之前） ──

    @filter.on_llm_request(priority=200)
    async def inject_habit(self, event: AstrMessageEvent, req=None, *args, **kwargs):
        """当前用户消息命中已有黑话 -> 注入对应解释。"""
        if req is None or TextPart is None:
            return
        if not hasattr(req, "extra_user_content_parts"):
            return
        try:
            qq = str(event.get_sender_id())
        except Exception:
            logger.warning("[小金毛行为] inject_habit 取 sender_id 失败", exc_info=True)
            return
        if qq not in (GONGXIAN_QQ, JINGYI_QQ):
            return
        text = _spoken_input_text(event)
        if not text:
            return
        if len(re.sub(r"\s+", "", text)) <= 2:
            return

        hits = []
        for p in self._data.get("phrases", []):
            if p.get("user_qq") != qq or not p.get("active", True):
                continue
            phrase = str(p.get("phrase", "") or "").strip()
            if phrase in _NON_INJECTABLE_HABIT_PHRASES:
                continue
            if phrase and phrase in text:
                hits.append(p)

        if not hits:
            return

        lines = [f'[{_user_name(qq)}的黑话提示]']
        has_regular_hint = False
        has_weakened_hint = False
        for h in hits:
            line = f'- "{h["phrase"]}" 在这里大意是：{h.get("meaning", "独特表达")}'
            if h.get("eval_weakened"):
                line += "（这个说法仅供理解，回复时不要主动借用。）"
                has_weakened_hint = True
            else:
                has_regular_hint = True
            lines.append(line)
        if has_regular_hint:
            scope = "以下借用许可仅适用于未标记为仅供理解的说法。" if has_weakened_hint else ""
            lines.append(scope + '先听懂意思和气氛就好。只有在语境真的合适、而且像你自己会说出口时，才允许顺手借用一下；不要硬学，更不要抄成固定模板。')
        note = "\n".join(lines)
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
            logger.info(f"[小金毛行为] 黑话注入({qq}): {[h['phrase'] for h in hits]}")
        except Exception:
            logger.warning("[小金毛行为] 注入失败", exc_info=True)

    @filter.on_llm_request(priority=140)
    async def inject_anti_repetition(self, event: AstrMessageEvent, req=None, *args, **kwargs):
        """Only intervene when recent replies actually reuse the same opening."""
        if req is None:
            return
        if not event.is_private_chat():
            return
        try:
            qq = str(event.get_sender_id())
        except Exception:
            return
        if qq not in (GONGXIAN_QQ, JINGYI_QQ):
            return

        if TextPart is None or not hasattr(req, "extra_user_content_parts"):
            return
        text = (getattr(req, "prompt", "") or event.message_str or "").strip()
        compact_text = re.sub(r"\s+", "", text)
        if len(compact_text) <= 2:
            return
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        note = await self.build_runtime_style_note(umo, text)
        if not note:
            return
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
            logger.debug("[小金毛行为] 本轮防重复提示已注入")
        except Exception:
            logger.warning("[小金毛行为] 本轮防重复提示注入失败", exc_info=True)

    @filter.after_message_sent()
    async def log_usage(self, event: AstrMessageEvent):
        """小金毛回复后，检查是否用了学到的习惯，记录到日志。"""
        try:
            result = event.get_result()
            if not result or not result.chain:
                return
            # 提取 bot 回复文本
            text_parts = []
            for comp in result.chain:
                if isinstance(comp, Plain):
                    text_parts.append(comp.text)
                elif isinstance(comp, dict) and comp.get("type") == "plain":
                    text_parts.append(comp.get("text", ""))
            reply = "".join(text_parts).strip()
            if not reply:
                return
            try:
                qq = str(event.get_sender_id())
            except Exception:
                qq = ""
            # 检测回复中是否命中已有词条
            for p in self._data.get("phrases", []):
                if not p.get("active", True):
                    continue
                if p["phrase"] in reply:
                    try:
                        qq = str(event.get_sender_id())
                    except Exception:
                        qq = "unknown"
                    entry = {
                        "ts": time.time(),
                        "phrase": p["phrase"],
                        "user_msg": getattr(event, "message_str", "") or "",
                        "bot_reply": reply[:200],
                        "user_qq": qq,
                    }
                    self._data.setdefault("usage_log", []).append(entry)
                    # 只保留最近 200 条
                    if len(self._data["usage_log"]) > 200:
                        self._data["usage_log"] = self._data["usage_log"][-200:]
                    self._persist()
                    break  # 一条回复只记一次
        except Exception:
            logger.warning("[小金毛行为] log_usage 异常", exc_info=True)
