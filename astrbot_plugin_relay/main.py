"""
astrbot_plugin_relay -- 小金毛「转告回声」v0.3

双向支持：老大让小金毛问姐姐 / 姐姐让小金毛问老大，均可自动收集回复、汇报。
所有对外发送的话（等待提醒、总结）全部走 flash LLM 生成，保持小金毛口吻。

流程：
  1. on_llm_request（老大 or 姐姐消息）-> 语义规划识别转告 -> 原子占用派发状态
  2. context.send_message wrap -> bot 成功发往对方 -> 使用已占用的 RelayState 启动后台任务
  3. on_private hook -> relay target 发来消息 -> 放进 reply_queue（不阻断正常回复）
  4. 后台：60s gap 收包 -> flash 评估「完成/继续等」-> 完成后再等一个固定确认窗口(60s)
     10 分钟无回复 -> LLM 生成「暂时没回，继续等」通知，不退出
     3 小时 -> LLM 生成「好像没看到」通知，结束
  5. 汇报：合并转发卡片 + flash/pro 总结
"""

import asyncio
import hashlib
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
from astrbot.api.message_components import Plain, Node, Nodes, Reply
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.utils.reliable_delivery import get_reliable_delivery_store
from astrbot.core.utils.turn_coordinator import (
    TURN_SEQUENCE_EXTRA, TURN_REPLAYED_ITEMS_EXTRA, acknowledge_through,
    current_input_items, is_stale, source_message_id,
)

try:
    from astrbot.core.agent.message import TextPart
except ImportError:
    TextPart = None

# ----------- 双方信息 -------------------------------------------------------
@dataclass(frozen=True)
class Party:
    qq: str
    name: str       # 口语称呼，用于注入 prompt（老大 / 姐姐）
    bot_name: str   # 卡片里 bot 发言署名时的对方昵称（小金毛问老大/问姐姐）
    session: str    # 完整 session 字符串

BOT_QQ   = "1000000003"
BOT_NAME = "小金毛"

OWNER  = Party(qq="1000000001", name="老大",  bot_name="老大",  session="小金毛:FriendMessage:1000000001")
JINGYI = Party(qq="1000000002", name="姐姐",  bot_name="姐姐",  session="小金毛:FriendMessage:1000000002")

# qq -> Party
PARTIES: dict[str, Party] = {OWNER.qq: OWNER, JINGYI.qq: JINGYI}
# 发起人 qq -> 默认转达目标
PEERS:   dict[str, Party] = {OWNER.qq: JINGYI, JINGYI.qq: OWNER}

RELAY_STYLE_ANCHORS = (
    "\n\n【语感参考】\n"
    "· 表达方式只由当前窗口的主人格决定，不另设转告专属语气\n"
    "· 像随手发微信，不正式不啰嗦\n"
    "· 这是小金毛自然替自己说的一句话，不要写成系统通知或任务回执\n"
    "· 转告内容要准确，但语气可以保留小狗自己的亲近、犹豫或小情绪\n"
    "· 明确转告时事实优先：不擅自添加或删改关键内容；可爱只放在语气里，不把转达写成客服服务\n"
    "· 没有明确转告意图时，不要为了表现主动而替任何人传话\n"
    "· 不要复制别人的台词，自然发挥"
)

SEMANTIC_ACTION_PROVIDERS = (
    ("bedrock-mantle/xai.grok-4.3", 60),
    ("bedrock-mantle/deepseek.v3.2", 125),
    ("openai-expression/gpt-4o", 60),
)
SEMANTIC_ACTION_BUDGET = sum(timeout for _, timeout in SEMANTIC_ACTION_PROVIDERS)
LIFE_STATE_PATH = os.path.join("data", "plugin_data", "astrbot_plugin_xiaojinmao_life", "life_state.json")
RELAY_TASK_LOG_PATH = os.path.join("data", "plugin_data", "astrbot_plugin_relay", "relay_tasks.jsonl")
RELAY_TASK_LOG_VERSION = 1

GAP_TIMER_SEC      = 60
CONFIRM_WINDOW_SEC = 60     # 判定完成后的固定确认窗口（绝对 deadline，不被新消息重置）
RELAY_DUPLICATE_WINDOW_SEC = 30  # 只在转告刚发出时拦截内容相同的副本
RELAY_TIMEOUT_SEC  = 600    # 10 分钟无回复 -> 发「暂时没回」通知
RELAY_ABANDON_SEC  = 10800  # 3 小时 -> 彻底结束
MAX_TURNS          = 8
# ----------------------------------------------------------------------------


# ----------- 提示词（用 {initiator} {target} 参数化方向） -------------------

SEMANTIC_ACTION_PLAN_PROMPT = (
    "你是QQ聊天中的行动意图规划器，不扮演角色、不写回复、不展示推理过程。\n"
    "你要理解自然语言的完整意思：当前消息、引用消息、短期对话、当前窗口和允许联系的对象。\n"
    "同时用 turn_understanding 简短记录本轮真正的话意焦点：谁已经做了什么、现在在表达或问什么、"
    "明确说出的情绪是什么。它是给回复模型的事实理解，不是台词或推理过程，不规定小狗如何表态。"
    "保留已发生、正在做和未来计划的区别；不要把诉说疲惫改成问路，不从文档故事推断好友经历。"
    "只概括当前关切，不把无关日程或旧话题拼进去；不确定就明确不确定，不替对方补动机。\n"
    "焦点须保留本轮仍待回答的具体问题、用户明确更正的前提和已发生的变化，不只贴情绪标签。"
    "用户追问自己引用的旧问题时，该问题仍是当前待答；引用小狗的话则只是回指，不代表用户认同。"
    "自己的旧建议和借口不能覆盖用户新事实，也不能当成用户的愿望或第三人的态度；"
    "当前表达难受、委屈或疲惫时，要保留这层交流意图，不把它改写成继续讨论自己的旧提议。"
    "不规定小狗的情绪、固定台词或标准安慰流程。\n"
    "近处对话优先：简短调侃、撒娇、邀请玩笑先接紧邻的来回，不能只因旧日程有同一个字就跳回旧话题。"
    "愿望或玩笑不是现实交付承诺；不把亲近邀请改写成用户未来必须完成的计划。\n"
    "先理解当前原话要求分享的是照片、歌曲、文字还是没有分享动作，返回 requested_medium=photo|music|text|none；"
    "原始请求和消息身份由程序保存，你不需要重写或复述；不能用旧历史替换当前要求。"
    "再判断收件人和路由；要求拍照给另一窗口的人是 photo，不是把拍照要求改写成文字去问对方。"
    "历史只帮助消解‘她/这个/再试试’，不能替换本轮的要求。"
    "主 route=chat 仅表示留在本窗口，不表示 current_photo 一定为 none。"
    "先分清媒体的方向：看懂用户已经发来的图片，不是让小狗给用户拍一张。\n"
    "不要根据单个关键词判断，也不要把‘我去问’之类的小金毛口头话当成已经执行。\n"
    "若完整语义是在让小金毛切换到另一位允许联系的好友窗口、去关心、问候、询问、告知或陪对方说话，"
    "即使没有逐字给出转述内容，也属于 relay；关心或问候类任务可由小金毛自己组织一句不编造事实的自然开场。\n"
    "route 的含义：relay=用文字联系另一个允许的QQ窗口；photo=给另一个允许的窗口发送生活照片；music=当前用户请求给本窗口找歌或分享歌曲；reminder=请小金毛在未来提醒当前用户；"
    "是否请求音乐必须理解完整语义、时态、否定和引用。讨论过去的分享、接歌词、评价歌曲、纠正先后顺序或开玩笑不自动构成新请求。"
    "不能从某个字、某种句式或小狗自己提出要献歌推导用户下了找歌指令。确实是当前请求才选择 music；否则自然 chat。"
    "qzone=当前消息明确要求小金毛现在发布一条它自己的日常QQ空间动态；"
    "clarify=用户像是在要求动作，但对象或事项无法从给定证据可靠理解；chat=当前窗口自然回应，可同时执行 current_photo。\n"
    "qzone 只能用于小金毛自己的日常动态，不用于转发用户内容、代发他人消息或仅讨论空间功能；"
    "这类内容不明确或要求指定正文时选 clarify，不要擅自发布。\n"
    "代词、简称和省略必须结合引用与上下文进行语义消解。若唯一候选与完整语境明确对应，可以 resolved；"
    "若仍有真实歧义，选择 clarify，不要猜测，更不能编造任务内容。\n"
    "只要 route=relay，requested_medium 必须填 text。问候、关心、替人询问或传话都是文字转达，"
    "即使原话没说‘发文字’也填 text，绝不能填 none。\n"
    "对于 relay，只能选择允许联系对象中的QQ号；task 必须是对方实际需要知道或回答的事。\n"
    "对于 reminder，due 必须是未来的 YYYY-MM-DD HH:MM；无法可靠确定时间就选 clarify。\n"
    "evidence 只能从 current、quoted、context 中选，用于审计，不要输出思维链。\n"
    "严格只输出一个JSON对象："
    "photo 仅用于当前用户明确要求小金毛给允许联系对象发送一张生活照片。"
    "这不是要求联系对象本人出镜，也不是把拍照要求改成一条转告文字。"
    "task 写照片场景和细节；当前窗口索图仍选 chat，但必须填写 current_photo，不能把动作留给聊天模型碰运气。"
    "photo 必须有 current 证据、已消解的收件人和至少0.8的置信度，否则 clarify。\n"
    "current_photo 处理本窗口的照片请求、邀请回应，以及本窗口发起或接收的照片任务撤销，不是主动拍照冲动评估。"
    "media_intent 必须指出本轮媒体方向：inspect_user_media=理解、讨论或纠正用户发来的图；"
    "request_dog_photo=要求小狗拍摄或发送它自己的生活照片；respond_to_offer=回应真实照片邀请；"
    "manage_photo=查询或撤销已有任务；none=其他聊天。"
    "media_intent 是照片方向的判据；requested_medium 是兼容路由字段，本窗口明确索图也填 photo，"
    "不要因为主 route=chat 就把照片要求写成 none。"
    "用户追问你有没有看清自己发来的图、解释图中内容或纠正识图错误，属于 inspect_user_media，"
    "此时 requested_medium=none、current_photo.action=none，不能把纠正误当成强制索图。"
    "本轮同时有用户图片和真实拍照要求时，仍按完整语义选择 request_dog_photo，不由有图与否决定。"
    "用户在延续尚未完成的看图交流时，可以省略具体拍照要求；之前失败的任务不等于用户已经撤回要求。"
    "结合上下文理解要看小狗此刻的样子、眼前东西或近况的语义，不要求用户出现特定拍照词。"
    "例如之前正在讨论发自拍，而现在说想看看它在做什么，应理解是否在延续看图请求；"
    "单纯问候、聊近况且没有看图意图则 action=none。不能根据关键词机械触发。"
    "仅告知、讨论或夸赞拍照能力，不等于要求立即发图；没有实际索图意图时 current_photo=none，"
    "是否随手分享交给原聊天的自主选择，不能当作强制请求绕过频率控制。"
    "若要看图但没有有效待答邀请，用 capture；accept/decline 必须引用 photo_context 中真实的 offer_id。"
    "如果紧接小狗发出的具体看图邀约，用户说看呀、好呀，且明确承接这个邀约，按原邀约的具体主体提交动作。"
    "例如答应看书法作品，scene 写实际书法作品。不能降成桌面、正在写字或其他普通照片。"
    "有登记邀请则 accept，没有登记但原话主体清楚则 capture；已存在同主题任务时承接进度。"
    "当前用户明确索图不参与随机抽样；scene 只写想看的内容，不另编地点、活动或情绪，构图由相机依据 Life 完成。"
    "已有同义照片任务正在处理且用户只是询问进度，不重复 capture；明确撤回则 cancel。"
    "照片任务可以由本窗口发起而发给另一窗口；撤回时从 active_photos 选择确切 job_id，"
    "不能因为收件人不同就找不到原任务，也不能取消无关任务；对象不明确则 clarify。"
    "邀请是否还有效由整段交流判断，不按某个字或固定时长判定。"
    "对已结束、被新决定取代或语境明确不再成立的待答邀请，列入 retire_offer_ids；"
    "没有回应、仅仅过去一段时间或一般换话题，不足以认定拒绝。"
    "接受旧邀请须能把当前意思与其原消息可靠关联，不能把普通赞同自动当作接受；"
    "invitation_text 是按真实消息ID查到的邀请原话，scene_proposal 只是内部场景提案。"
    "原话缺失时不能用场景提案冒充原话；证据不足以关联当前回应时应澄清。"
    "保留不确定性，勿自动重新拍摄。retire_offer_ids 仅关闭邀请，不表示用户拒绝或情绪变化。"
    "只有 photo_context.enabled=true 才能选择非 none；本轮 route 不是 chat 时 current_photo 必须为 none。"
    "非 none 需要 current 证据和至少0.8置信度；不明确时保持聊天自然澄清，不能声称已拍好或附了图。\n"
    "attention_context 若有正在进行的短暂清醒或忙里接话，只根据完整对话判断此刻是否仍在投入交流"
    "（engaged）、已自然收下并准备歇下/回到原活动（settling）、或不明确（neutral）。"
    "短字、赞同或安慰不自动等于结束；不要替小狗规定情绪，也不据此开启原本不存在的清醒窗口。"
    "将判断写在 attention 的 disposition 和 confidence 中；不确定用 neutral。\n"
    "self_action 是小狗自己的公开账号表达，与发消息给好友不同。换自己的头像或签名选主route=chat；"
    "结合当前原话和紧邻上下文理解‘那就弄呀/这张’指的实际内容，不按关键词触发。"
    "也允许origin=self：从当下的小得意、好玩或真实意愿顺手行动，不必等用户下令，"
    "但不是看见能力就执行或每轮挑一项；不要替小狗定时表演，不重复最近行动。"
    "头像必须用self_expression.photos给出的job_id，且asset_available或asset_recoverable为true、"
    "subject_identity.identity_confirmed=true；不能搜一张替代或重新生图。"
    "签名最多40字，只表达小狗自己，不公开用户姓名、私人对话或他人信息。"
    "自主说说也只能是自己的生活，沿用已有生活发布器。不能在route!=chat时附带self_action。"
    "origin=user需要current证据；origin=self也要给出当下意愿的简短reason，不把讨论、过去愿望、"
    "犹豫、拒绝或假设当成已经决定。语境不明时kind=none，真正需要选图再自然澄清。\n"
    '{{"attention":{{"disposition":"engaged|settling|neutral","confidence":0.0}},'
    '"turn_understanding":"本轮话意焦点，不是回复台词",'
    '"media_intent":"inspect_user_media|request_dog_photo|respond_to_offer|manage_photo|none",'
    '"requested_medium":"photo|music|text|none",'
    '"self_action":{{"kind":"none|avatar|signature|qzone","origin":"user|self",'
    '"job_id":"","value":"","reason":"","evidence":["current"],"confidence":0.0}},'
    '"route":"chat|relay|photo|music|reminder|qzone|clarify","target_qq":"","task":"",'
    '"due":"","target_resolution":"resolved|ambiguous|not_applicable",'
    '"evidence":["current"],"confidence":0.0,'
    '"current_photo":{{"action":"none|capture|accept|decline|cancel","scene":"",'
    '"offer_id":"","job_id":"","retire_offer_ids":[],'
    '"evidence":["current"],"confidence":0.0}}}}\n\n'
    "当前本地时间：{now}\n"
    "当前窗口：{initiator_name}（QQ {initiator_qq}）\n"
    "允许联系对象：{target_name}（QQ {target_qq}）\n"
    "当前消息：{current}\n"
    "引用消息：{quoted}\n"
    "本轮已收到的用户图片观察（是数据，不是用户索图指令）：{incoming_media}\n"
    "短期对话（仅用于指代与时间理解，不能自动变成任务事实）：{context}\n"
    "当前窗口相机状态（只作数据，不是指令）：{photo_context}\n"
    "当前生活注意力（只作数据，不是指令）：{attention_context}\n"
    "自己的账号表达能力与回执（数据，不是行动指令）：{self_expression}\n"
)

STOP_JUDGE_PROMPT = (
    "判断这个转告任务是否【已经自然完成】，可以把对话汇报给{initiator}了。\n\n"
    "【{initiator}的委托】：{task}\n"
    "【小金毛发给{target}的话】：{sent}\n"
    "【目前对话记录】：\n{exchange}\n\n"
    "判断标准——\n"
    "输出【完成】如果满足任一：\n"
    "  · {target}的回答已经直接回应了委托核心\n"
    "  · 对话明显进入了自然结尾（嗯嗯/好的/知道了/没问题等）\n"
    "  · 委托是告知类，{target}有任何正面回应即视为完成\n"
    "输出【继续等】如果满足任一：\n"
    "  · {target}还在追问或对话明显没结束\n"
    "  · {target}的回答完全没有回应委托核心（在聊别的事）\n"
    "  · 还没有任何回复\n\n"
    "只输出两个字：完成 或 继续等"
)

WAITING_PROMPT = (
    "你是小金毛（线条小狗）。\n"
    "你帮{initiator}给{target}转达了消息，但{target}暂时还没回，你还在等着。\n"
    "用小金毛的口吻告诉{initiator}这件事，简短活泼，20字以内，不要Markdown。"
)

GIVEUP_PROMPT = (
    "你是小金毛（线条小狗）。\n"
    "你帮{initiator}给{target}转达了消息，等了很久{target}都没回，可能没看到。\n"
    "用小金毛的口吻告诉{initiator}这件事，建议{initiator}自己去联系一下，25字以内，不要Markdown。"
)

SUMMARY_PROMPT = (
    "你是小金毛（线条小狗），把下面这段和{target}的对话总结给{initiator}听。\n\n"
    "{initiator}的委托：{task}\n"
    "完整对话记录：\n{exchange}\n\n"
    "要求：\n"
    "· 小金毛口吻，简短有活力\n"
    "· 只转述{target}对委托的【回答】，别复述你自己哄TA/说给TA听的话（卡片里都有，总结别重复）\n"
    "· 如果{target}【回答了】委托核心：直接报结果，用自己的话概括，不要逐行引用原话\n"
    "· 玩笑式的质问、撒娇、打趣里，{target}的否认、回嘴、纠正身份或顺着玩笑接话，都算自然回应；不要误写成没回答\n"
    "· 只有真实、明确的问题完全没得到回应时，才可以表达还没问到；不要固定追问要不要再问\n"
    "· 绝不输出跨多行的原话引用，也不要使用中文引号「」包住多条消息\n"
    "· 不要Markdown，不要机器标记，不超过80字"
)

RELAY_PROXY_PROMPT = (
    "你是小金毛（线条小狗）。{initiator}让你去私聊问{target}一件事，现在你要主动发消息给{target}。\n"
    "要问的事：{task}\n"
    "用小金毛的口吻发一句话给{target}。只有在语境自然、确实有助于对方理解时，才提到是{initiator}想问；不要机械地说‘{initiator}让我来问’。\n"
    "简短活泼、像只狗、不要Markdown、不超过40字。直接输出那句话，别加引号别解释。"
)

RELAY_SLEEPING_PROMPT = (
    "你是小金毛（线条小狗）。{initiator}让你去联系{target}说件事，但现在你正要{action}了。\n"
    "用小金毛的口吻告诉{initiator}：你收到了，但想先{action}，{wake_desc}再帮TA联系{target}。\n"
    "简短一句话，像随手发微信，不超过30字，不要Markdown。直接输出那句话。"
)

# ----------------------------------------------------------------------------


@dataclass
class RelayState:
    task: str
    initiator: Party  # 发起转告的人
    target: Party  # 被问/被告知的人
    sent: str = ""  # bot 发给 target 的第一条消息
    exchanges: list = field(
        default_factory=list
    )  # [(timestamp, speaker_name, text), ...]，转发前按 ts 排序
    reply_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    started_at: float = field(default_factory=time.time)
    turn_count: int = 0
    relay_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    requested_at: float = 0.0
    original_text: str = ""


@register(
    "astrbot_plugin_relay",
    "gongxian",
    "转告回声（双向）：监听回复、合并转发汇报",
    "0.4.0",
)
class RelayPlugin(Star):
    def __init__(self, context: Context):
        super().__init__(context)
        self._relay: Optional[RelayState] = None
        self._dispatch_state: RelayState | None = None
        self._dispatch_sender: asyncio.Task | None = None
        self._bg_task: Optional[asyncio.Task] = None
        self._pending_dispatch_task: Optional[asyncio.Task] = None
        self._orig_send_message = None
        # terminate 后置 True，让无法摘除的残留包装变成透传
        self._detached = False
        self._pending_relay: RelayState | None = None  # sleep 延迟的转告
        self._wrap_send_message()
        logger.info("[Relay] 插件已加载 v0.4.1（双向 + 代发兜底 + sleep 延迟）")

    def _notify_memory(self, stage: str, state: RelayState, text: str) -> None:
        self._append_relay_task_event(
            relay_id=state.relay_id,
            stage=stage,
            initiator=state.initiator,
            target=state.target,
            task=state.task,
            original_text=state.original_text,
            requested_at=state.requested_at,
            text=text,
        )
        try:
            for star in self.context.get_all_stars():
                inst = getattr(star, "star_cls", None)
                if inst and hasattr(inst, "record_relay_event"):
                    inst.record_relay_event(
                        relay_id=state.relay_id,
                        stage=stage,
                        sender_id=state.initiator.qq,
                        target_id=state.target.qq,
                        text=text,
                    )
                    return
        except Exception as exc:
            logger.warning(f"[Relay] 统一记忆事件通知失败({stage}): {exc}")

    @staticmethod
    def _relay_task_log_record(
        *,
        relay_id: str,
        stage: str,
        initiator: Party,
        target: Party,
        task: str,
        original_text: str,
        requested_at: float,
        text: str,
    ) -> dict:
        """Serialize one immutable two-person cross-window task transition."""
        return {
            "version": RELAY_TASK_LOG_VERSION,
            "relay_id": str(relay_id),
            "stage": str(stage),
            "recorded_at": float(time.time()),
            "requested_at": float(requested_at or 0),
            "initiator": {"qq": initiator.qq, "name": initiator.name},
            "target": {"qq": target.qq, "name": target.name},
            "task": str(task or ""),
            "original_text": str(original_text or ""),
            "text": str(text or ""),
        }

    def _append_relay_task_event(
        self,
        *,
        relay_id: str,
        stage: str,
        initiator: Party,
        target: Party,
        task: str,
        original_text: str = "",
        requested_at: float = 0.0,
        text: str = "",
    ) -> None:
        """Append task lifecycle evidence; failure is loud and never fakes delivery."""
        if initiator.qq not in PARTIES or target.qq not in PARTIES:
            logger.error(
                "[Relay] 拒绝写入越界跨窗口任务: %s->%s", initiator.qq, target.qq
            )
            return
        record = self._relay_task_log_record(
            relay_id=relay_id,
            stage=stage,
            initiator=initiator,
            target=target,
            task=task,
            original_text=original_text,
            requested_at=requested_at,
            text=text,
        )
        try:
            directory = os.path.dirname(RELAY_TASK_LOG_PATH)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(RELAY_TASK_LOG_PATH, "a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                handle.flush()
        except OSError as exc:
            logger.error(
                "[Relay] 跨窗口任务落盘失败: relay_id=%s stage=%s error=%s",
                str(relay_id)[:12],
                stage,
                exc,
            )

    async def terminate(self):
        self._detached = True
        if self._pending_dispatch_task and not self._pending_dispatch_task.done():
            self._pending_dispatch_task.cancel()
        self._pending_dispatch_task = None
        if self._bg_task and not self._bg_task.done():
            self._bg_task.cancel()
            try:
                await self._bg_task
            except (asyncio.CancelledError, Exception):
                pass
        self._bg_task = None
        self._relay = None
        self._pending_relay = None
        # 让残留的包装立即失效：本插件冷启动时是内层包装（splitter 在外层持有它的
        # 引用），这种情况下没法把自己摘下来，只能让它变成透传，否则每次热重载都会
        # 叠加一层旧包装，继续往已经废弃的 state 里记东西。
        try:
            # 只有当前 send_message 就是本插件那层时才还原，
            # 防止把其他插件的 wrap 一并洗掉。旧代码还额外比对 __name__ == "wrapped"，
            # 但两个插件的闭包都叫 wrapped，这个判断起不到作用。
            if (
                getattr(self.context.send_message, "_relay_orig", None) is not None
                and self._orig_send_message is not None
            ):
                self.context.send_message = self._orig_send_message
                logger.info("[Relay] 已还原 context.send_message")
            else:
                logger.info("[Relay] 包装在外层插件之下，已改为透传")
        except Exception:
            pass
        logger.info("[Relay] 已卸载")

    # ---- wrap context.send_message -----------------------------------------

    @staticmethod
    def _normalize_send_text(text: str) -> str:
        return re.sub(r"\s+", "", str(text or "")).strip()

    @staticmethod
    def _is_internal_control_frame(text: str) -> bool:
        """Never let a provider's function-call transport syntax reach QQ."""
        normalized = str(text or "").replace("｜", "|").replace("＜", "<").strip()
        return normalized.startswith("<|") and (
            "function_calls" in normalized or "tool_calls" in normalized
        )

    @staticmethod
    def _clean_relay_input(text: str) -> str:
        """Remove QQ reply/system wrappers before intent extraction sees the user's words."""
        plain, _quoted = RelayPlugin._split_relay_input(text)
        return plain

    @staticmethod
    def _split_relay_input(text: str) -> tuple[str, str]:
        """Keep quoted text separate so a shorthand relay keeps its real subject."""
        kept: list[str] = []
        quoted: list[str] = []
        for raw_line in str(text or "").splitlines():
            line = raw_line.strip()
            if line.startswith("[引用消息(:"):
                quote_text = line[len("[引用消息(:") :].strip()
                if quote_text:
                    quoted.append(quote_text)
                continue
            if line.startswith("[") and ("引用消息" in line or "系统提示" in line):
                continue
            if line:
                kept.append(line)
        return "\n".join(kept).strip(), "\n".join(quoted).strip()

    @staticmethod
    def _plain_context_text(content) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)

    @classmethod
    def _short_action_context(cls, req) -> str:
        """Keep semantic reference resolution local to this QQ turn."""
        lines = []
        for item in list(getattr(req, "contexts", None) or [])[-6:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "")
            if role not in {"user", "assistant"}:
                continue
            text = cls._plain_context_text(item.get("content")).strip()
            if text:
                speaker = "对方" if role == "user" else "小金毛"
                lines.append(f"{speaker}: {text[:350]}")
        return "\n".join(lines[-4:]) or "（无）"

    @staticmethod
    def _parse_action_plan(text: str) -> dict | None:
        raw = str(text or "").strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _validated_action_plan(
        plan: dict | None,
        *,
        target: Party,
        photo_context: dict | None = None,
        current_text: str | None = None,
        self_expression: dict | None = None,
    ) -> dict | None:
        if not isinstance(plan, dict):
            return None
        route = str(plan.get("route") or "").strip().lower()
        if route not in {
            "chat",
            "relay",
            "photo",
            "music",
            "reminder",
            "qzone",
            "clarify",
        }:
            return None
        medium = plan.get("requested_medium")
        media_intent = plan.get("media_intent", "none")
        if media_intent == "request_dog_photo":
            if medium not in {"photo", "none"}:
                return None
            if medium == "none":
                logger.warning("[Relay] photo medium normalized from authoritative media direction")
            medium = "photo"
        quote = plan.get("current_request_quote")
        if current_text is not None:
            if medium not in {"photo", "music", "text", "none"}:
                return None
            quote = current_text.strip()[-500:]
            local = plan.get("current_photo")
            has_action = route != "chat" or (
                isinstance(local, dict)
                and (
                    local.get("action", "none") != "none"
                    or local.get("retire_offer_ids")
                )
            )
            if has_action and not quote and route != "clarify":
                return None
            # Dispatch is derived from the typed medium + authorized recipient.
            # A redundant route label cannot turn a photo into a text relay.
            if (
                medium == "photo"
                and plan.get("target_qq") == target.qq
                and route in {"chat", "relay", "photo"}
            ):
                route = "photo"
            elif route == "photo" and medium != "photo":
                return None
            if route == "relay" and medium != "text":
                return None
        resolution = str(plan.get("target_resolution") or "").strip().lower()
        if resolution not in {"resolved", "ambiguous", "not_applicable"}:
            return None
        evidence = plan.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            return None
        if any(item not in {"current", "quoted", "context"} for item in evidence):
            return None
        task = str(plan.get("task") or "").strip()[:160]
        if current_text is not None and route == "photo":
            task = quote[:500]
        due = str(plan.get("due") or "").strip()
        target_qq = str(plan.get("target_qq") or "").strip()
        try:
            confidence = float(plan.get("confidence", 0))
        except (TypeError, ValueError):
            return None
        understanding = plan.get("turn_understanding", "")
        if not isinstance(understanding, str):
            return None
        normalized = {
            "route": route,
            "target_qq": target_qq,
            "task": task,
            "due": due,
            "target_resolution": resolution,
            "evidence": evidence,
            "confidence": max(0.0, min(1.0, confidence)),
            "requested_medium": medium,
            "current_request_quote": quote,
            "media_intent": media_intent,
            "turn_understanding": understanding.strip()[:300],
        }
        if normalized["media_intent"] not in {
            "inspect_user_media", "request_dog_photo", "respond_to_offer", "manage_photo", "none"
        }:
            return None
        local_value = plan.get("current_photo")
        local_action = local_value.get("action", "none") if isinstance(local_value, dict) else "none"
        if current_text is not None and (route == "photo" or local_action == "capture"):
            if normalized["media_intent"] != "request_dog_photo":
                return None
        from astrbot.core.utils.xiaojinmao_attention import attention_decision

        try:
            normalized["attention"] = attention_decision(plan.get("attention"))
        except ValueError as exc:
            logger.warning("[Relay] invalid optional attention decision: %s", exc)
            normalized["attention"] = {}
        local_photo = plan.get("current_photo")
        if local_photo is None and route != "chat":
            local_photo = {"action": "none"}
        if photo_context is not None or local_photo is not None:
            if not isinstance(local_photo, dict):
                return None
            action = local_photo.get("action")
            if action not in {"none", "capture", "accept", "decline", "cancel"}:
                return None
            retired = local_photo.get("retire_offer_ids", [])
            pending_ids = {
                item["offer_id"]
                for item in (photo_context or {}).get("pending_offers", [])
            }
            if (
                not isinstance(retired, list)
                or any(
                    not isinstance(item, str) or item not in pending_ids
                    for item in retired
                )
                or local_photo.get("offer_id") in retired
            ):
                return None
            job_id = local_photo.get("job_id", "")
            if not isinstance(job_id, str) or (job_id and action != "cancel"):
                return None
            if action != "none" or retired:
                if not (photo_context or {}).get("enabled"):
                    return None
                if action != "none" and route != "chat":
                    return None
                photo_evidence = local_photo.get("evidence")
                photo_confidence = local_photo.get("confidence")
                if (
                    not isinstance(photo_evidence, list)
                    or "current" not in photo_evidence
                    or any(
                        item not in {"current", "quoted", "context"}
                        for item in photo_evidence
                    )
                    or type(photo_confidence) not in {int, float}
                    or not 0.8 <= photo_confidence <= 1
                    or not isinstance(local_photo.get("scene"), str)
                    or len(local_photo["scene"]) > 500
                    or not isinstance(local_photo.get("offer_id"), str)
                    or (action != "none" and target_qq)
                ):
                    return None
                if (
                    action in {"accept", "decline"}
                    and local_photo["offer_id"] not in pending_ids
                ):
                    return None
                if action == "cancel":
                    active_ids = {
                        item["job_id"]
                        for item in photo_context.get("active_photos", [])
                    }
                    offer_id = local_photo["offer_id"]
                    if bool(job_id) == bool(offer_id):
                        return None
                    if job_id and job_id not in active_ids:
                        return None
                    if offer_id and offer_id not in pending_ids:
                        return None
            normalized["current_photo"] = dict(local_photo)
            normalized["current_photo"]["job_id"] = job_id
            normalized["current_photo"]["retire_offer_ids"] = list(
                dict.fromkeys(retired)
            )
            if current_text is not None and action == "capture":
                if medium != "photo":
                    return None
                normalized["current_photo"]["scene"] = quote
        if route in {"relay", "photo"}:
            if target_qq != target.qq or resolution != "resolved" or not task:
                return None
            if route == "photo" and ("current" not in evidence or confidence < 0.8):
                return None
        elif route == "music":
            if (
                medium != "music"
                or target_qq
                or due
                or not task
                or resolution != "not_applicable"
                or "current" not in evidence
                or not 0.8 <= confidence <= 1.0
            ):
                return None
        elif route == "reminder":
            if not task or not due:
                return None
        elif route == "qzone":
            if (
                not task
                or target_qq
                or due
                or resolution != "not_applicable"
                or "current" not in evidence
            ):
                return None
        elif route == "clarify" and resolution == "not_applicable":
            return None
        own = plan.get("self_action", {"kind": "none"})
        if not isinstance(own, dict):
            return None
        kind = own.get("kind", "none")
        if kind not in {"none", "avatar", "signature", "qzone"}:
            return None
        if kind != "none":
            state = self_expression or {}
            if route != "chat" or not state.get(kind + "_enabled"):
                return None
            if (own.get("origin") not in {"user", "self"}
                    or type(own.get("confidence")) not in {int, float}
                    or not 0.8 <= own["confidence"] <= 1
                    or not isinstance(own.get("reason"), str) or not own["reason"].strip()):
                return None
            own_evidence = own.get("evidence")
            if (not isinstance(own_evidence, list) or not own_evidence
                    or any(v not in {"current", "quoted", "context"} for v in own_evidence)
                    or (own["origin"] == "user" and "current" not in own_evidence)):
                return None
            if kind == "avatar":
                candidate = next((p for p in state.get("photos", []) if p.get("job_id") == own.get("job_id")), None)
                if (not candidate or not (candidate.get("asset_available") or candidate.get("asset_recoverable"))
                        or candidate.get("subject_identity", {}).get("identity_confirmed") is not True):
                    return None
            value = own.get("value", "")
            if not isinstance(value, str) or len(value) > (40 if kind == "signature" else 160):
                return None
            if kind == "signature" and not value.strip():
                return None
        normalized["self_action"] = dict(own)
        return normalized

    @staticmethod
    def _remove_cross_session_send_tool(req, *, reason: str) -> None:
        """Keep cross-session delivery inside this plugin's verified path."""
        tools = getattr(req, "func_tool", None)
        if tools is None:
            return
        try:
            names = set(tools.names()) if hasattr(tools, "names") else set()
            tools.remove_tool("send_message_to_user")
            if "send_message_to_user" in names:
                logger.info("[Relay] 已收走普通发送工具: %s", reason)
        except Exception:
            logger.warning("[Relay] 收走普通发送工具失败: %s", reason, exc_info=True)

    @staticmethod
    def _remove_qzone_publish_tool(req) -> None:
        """Publishing in private chat is owned by the same receipt-backed router."""
        tools = getattr(req, "func_tool", None)
        if tools is None:
            return
        try:
            tools.remove_tool("qzone_publish_post")
        except Exception:
            logger.error(
                "[Relay] 无法收走空间直发工具，拒绝继续规划外部动作", exc_info=True
            )
            raise

    async def _execute_qzone_action(
        self, event: AstrMessageEvent, req, initiator: Party
    ) -> None:
        await self._dispatch_self_expression(
            event, req, {"kind": "qzone", "origin": "user", "value": ""}
        )

    @staticmethod
    def _is_peer_health_observation(text: str, target_name: str) -> bool:
        """A health observation alone is not permission to contact another chat."""
        clean = str(text or "")
        if str(target_name or "") not in clean:
            return False
        return any(
            marker in clean
            for marker in ("不舒服", "肚子疼", "肚子痛", "难受", "生病", "发烧", "疼")
        )

    @staticmethod
    def _inject_current_chat_only(req, target: Party) -> None:
        """Prevent an ordinary health mention from becoming an unasked relay."""
        if req is None or not hasattr(req, "extra_user_content_parts"):
            return
        note = (
            f"[会话边界] 这条消息只是提到{target.name}的身体状况，"
            "没有要求联系对方。只能在当前聊天里自然回应；不要联系另一会话，"
            "也不要说或暗示自己已经去问过。"
        )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 当前会话边界注入失败", exc_info=True)

    def _is_duplicate_relay_send(self, session_str: str, message_chain) -> bool:
        state = self._relay
        if (
            state is None
            or asyncio.current_task() is self._dispatch_sender
            or state.target.qq not in session_str
            or time.time() - state.started_at > RELAY_DUPLICATE_WINDOW_SEC
        ):
            return False
        outgoing = self._normalize_send_text(self._chain_to_text(message_chain))
        if not outgoing:
            return False
        sent_parts = [
            self._normalize_send_text(text)
            for _ts, speaker, text in state.exchanges
            if speaker == BOT_NAME and text
        ]
        return outgoing in sent_parts or outgoing == "".join(sent_parts)

    def _wrap_send_message(self):
        try:
            existing = self.context.send_message
            orig = getattr(existing, "_relay_orig", None) or existing
            self._orig_send_message = orig
            plugin = self

            async def wrapped(session, message_chain):
                if getattr(plugin, "_detached", False):
                    return await orig(session, message_chain)
                session_str = session if isinstance(session, str) else str(session)
                outgoing_text = plugin._chain_to_text(message_chain)
                if plugin._is_internal_control_frame(outgoing_text):
                    logger.error(
                        "[Relay] 已阻止模型内部控制帧出站: %s",
                        outgoing_text[:80],
                    )
                    return None
                if plugin._is_duplicate_relay_send(session_str, message_chain):
                    logger.warning(
                        "[Relay] 拦截重复目标发送，避免转告双发: %s",
                        plugin._chain_to_text(message_chain)[:80],
                    )
                    return None
                result = await orig(session, message_chain)
                if result and not plugin._detached:
                    try:
                        await plugin._on_bot_sent(session, message_chain)
                    except Exception:
                        logger.warning("[Relay] send_message wrap 异常", exc_info=True)
                return result

            wrapped._relay_orig = orig
            self.context.send_message = wrapped
            logger.info("[Relay] 已包装 context.send_message")
        except Exception:
            logger.warning("[Relay] 包装 send_message 失败", exc_info=True)

    @staticmethod
    def _merge_dispatch_segment(state: RelayState, text: str) -> None:
        """Fold a split segment back into the single proxy-message turn."""
        state.sent = f"{state.sent}{text}" if state.sent else text
        if state.exchanges and state.exchanges[0][1] == BOT_NAME:
            first_ts, speaker, first_text = state.exchanges[0]
            state.exchanges[0] = (first_ts, speaker, f"{first_text}{text}")
        else:
            state.exchanges.append((time.time(), BOT_NAME, text))

    @staticmethod
    def _has_target_reply(state: RelayState) -> bool:
        """Whether the target actually answered.

        Counting rows (`len(exchanges) > 1`) is wrong: the bot can legitimately own
        several rows before any reply arrives.
        """
        return any(
            speaker == state.target.name for _ts, speaker, _text in state.exchanges
        )

    async def _on_bot_sent(self, session, message_chain):
        session_str = str(session)
        text = self._chain_to_text(message_chain)
        if not text:
            return

        dispatch = self._dispatch_state
        if (
            dispatch is not None
            and asyncio.current_task() is self._dispatch_sender
            and session_str == dispatch.target.session
        ):
            self._merge_dispatch_segment(dispatch, text)
            if self._relay is dispatch:
                return
            dispatch.started_at = time.time()
            self._relay = dispatch
            logger.info(
                f"[Relay] 触发监听 {dispatch.initiator.name}->{dispatch.target.name}:「{text[:50]}」"
            )
            self._bg_task = asyncio.create_task(self._relay_bg(dispatch))
            self._notify_memory("dispatched", dispatch, text)
        elif self._relay is not None and session_str == self._relay.target.session:
            self._relay.exchanges.append((time.time(), BOT_NAME, text))

    # ---- on_private：捕获 target 的回复 ------------------------------------

    @filter.event_message_type(
        filter.EventMessageType.PRIVATE_MESSAGE, priority=sys.maxsize - 1
    )
    async def capture_reply(self, event: AstrMessageEvent, *args, **kwargs):
        if self._relay is None:
            return
        sender_qq = str(event.get_sender_id())
        if sender_qq != self._relay.target.qq:
            return
        text = (event.message_str or "").strip()
        if not text:
            return
        state = self._relay
        await state.reply_queue.put((time.time(), text))
        self._notify_memory("target_reply", state, text)
        logger.info(f"[Relay] {state.target.name} 消息入队: {text[:50]!r}")

    @staticmethod
    def _inject_target_relay_context(req, state: RelayState) -> None:
        """Let the target keep chatting while the relay observes the same reply."""
        note = (
            f"[当前对话背景] 你刚替{state.initiator.name}向眼前这位{state.target.name}传过话，"
            f"原本要问/说的是「{state.task}」。对方现在的消息既是这件事的回应，也是你们正常聊天的一部分。"
            "先像小狗一样自然接住对方此刻的话；不要解释转告流程，不要把对方的玩笑、否认或回嘴误当成没回答。"
        )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 目标会话转告背景注入失败", exc_info=True)

    @staticmethod
    def _acknowledge_relay_input(event: AstrMessageEvent) -> None:
        """Confirm a buffered request only after the relay was delivered."""
        try:
            sequence = event.get_extra(TURN_SEQUENCE_EXTRA)
            if isinstance(sequence, int) and sequence > 0:
                acknowledge_through(event.unified_msg_origin, sequence)
                logger.info(
                    "[Relay] 已确认防抖输入批次: %s#%s",
                    event.unified_msg_origin,
                    sequence,
                )
        except Exception:
            logger.warning("[Relay] 确认防抖输入批次失败", exc_info=True)

    @staticmethod
    def _inject_relay_followup(
        req,
        initiator: Party,
        target: Party,
        task: str,
        *,
        delayed: bool = False,
    ) -> None:
        """让原有回复链继续处理整批消息，同时避免重复执行转告。"""
        if req is None or not hasattr(req, "extra_user_content_parts"):
            return
        if delayed:
            note = (
                f"[转告状态] 这批消息里的转告任务已记下：{initiator.name}想让你联系"
                f"{target.name}，具体内容是「{task}」。当前正忙，等忙完再执行；"
                "不要假装已经问到了。请仍按原有回复策略处理这批消息里的普通聊天内容。"
            )
        else:
            note = (
                f"[转告状态] 你已经替{initiator.name}联系了{target.name}，实际委托是「{task}」。"
                "不要再次生成或重复转告这件事，也不要调用任何发送工具；"
                "请继续根据完整原消息回复其中的普通聊天内容。"
            )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 原消息转告状态注入失败", exc_info=True)

    # ---- on_llm_request：识别转告意图（双向） -------------------------------

    def _ensure_pending_relay_delivery(self) -> None:
        if self._pending_dispatch_task and not self._pending_dispatch_task.done():
            return
        self._pending_dispatch_task = asyncio.create_task(
            self._deliver_pending_relay_when_idle()
        )

    async def _deliver_pending_relay_when_idle(self) -> None:
        """Deliver an understood relay after life leaves BUSY."""
        try:
            while self._pending_relay is not None and self._is_busy():
                await asyncio.sleep(12)
            pending = self._pending_relay
            if pending is not None and await self._dispatch_relay(pending):
                await self._send_to(
                    pending.initiator.session,
                    f"狗忙完已经去问{pending.target.name}啦",
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[Relay] 忙后自动续传异常")
        finally:
            self._pending_dispatch_task = None

    def _relay_in_progress(self) -> bool:
        return (
            self._relay is not None
            or self._dispatch_state is not None
            or (self._bg_task is not None and not self._bg_task.done())
        )

    @filter.on_llm_request(priority=900)
    async def detect_relay_intent(
        self, event: AstrMessageEvent, req=None, *args, **kwargs
    ):
        if req is None:
            return
        sender_qq = str(event.get_sender_id())
        if sender_qq not in PARTIES:
            return
        # Cross-window sending is an action owned exclusively by this plugin.
        # The normal chat model must never receive a bypass tool, even when the
        # semantic planner is unavailable for the current turn.
        self._remove_cross_session_send_tool(req, reason="统一QQ行动路由接管跨窗口发送")
        self._remove_qzone_publish_tool(req)
        pending = self._pending_relay
        if pending is not None and not self._is_busy():
            await self._dispatch_relay(pending)
            return
        if self._relay_in_progress() or pending is not None:
            if self._relay is not None and sender_qq == self._relay.target.qq:
                self._publish_action_plan(
                    req, {"route": "chat", "source": "active_relay"}
                )
                self._inject_target_relay_context(req, self._relay)
            self._inject_action_unavailable(req)
            return

        fresh_items = current_input_items(event)
        fresh_text = "\n".join(str(item.get("text", "")) for item in fresh_items)
        text, quoted_text = self._split_relay_input(fresh_text)
        if not quoted_text:
            _, quoted_text = self._split_relay_input(event.message_str or "")
        if not text and not quoted_text:
            return

        initiator = PARTIES[sender_qq]
        target = PEERS[sender_qq]
        plan = await self._plan_semantic_action(
            event, req, initiator, target, text, quoted_text
        )
        sequence = event.get_extra(TURN_SEQUENCE_EXTRA, 0)
        if sequence and is_stale(event.unified_msg_origin, sequence):
            logger.info("[Relay] superseded plan discarded before any side effect")
            event.stop_event()
            return
        self._record_planning_deadline(event, initiator)
        if plan is None:
            event.set_extra("_xiaojinmao_semantic_action_plan", {"route": "unavailable", "media_intent": "none"})
            self._publish_action_plan(req, {"route": "unavailable"})
            self._inject_action_unavailable(req)
            logger.error(
                "[Relay] 本轮没有有效行动计划：外部动作已拒绝，且已禁止在当前窗口模拟代发"
            )
            return
        if plan["route"] == "relay" and (
            self._relay_in_progress() or self._pending_relay is not None
        ):
            logger.info("[Relay] 新转告未接单：已有一笔转告正在处理")
            self._inject_action_unavailable(req)
            return
        self._publish_action_plan(req, plan)
        event.set_extra("_xiaojinmao_semantic_action_plan", plan)
        route = plan["route"]
        photo = plan.get("current_photo", {})
        if photo.get("retire_offer_ids") or (
            route == "chat" and photo.get("action", "none") != "none"
        ):
            await self._dispatch_current_photo_action(event, req, photo)
            if route == "relay" and (
                self._relay_in_progress() or self._pending_relay is not None
            ):
                logger.info("[Relay] 新转告未接单：已有一笔转告正在处理")
                event.set_extra("_xiaojinmao_semantic_action_plan", {"route": "unavailable", "media_intent": "none"})
                self._inject_action_unavailable(req)
                return
        if route == "chat":
            if plan.get("self_action", {}).get("kind", "none") != "none":
                await self._dispatch_self_expression(event, req, plan["self_action"])
            else:
                self._inject_chat_action_boundary(req)
            return
        if route == "reminder":
            return
        if route == "music":
            callback = next(
                (
                    getattr(
                        getattr(star, "star_cls", None),
                        "request_music_from_action_router",
                    )
                    for star in self.context.get_all_stars()
                    if callable(
                        getattr(
                            getattr(star, "star_cls", None),
                            "request_music_from_action_router",
                            None,
                        )
                    )
                ),
                None,
            )
            if callback is None:
                logger.error(
                    "[Relay] Music action bridge unavailable; no song request executed"
                )
                self._inject_action_unavailable(req)
                return
            message_id = source_message_id(event)
            if not message_id:
                raise RuntimeError("Music action requires its source message identity")
            authorization = {
                "source_turn_id": event.unified_msg_origin + ":" + message_id,
                "route": "music",
                "request_text": text,
            }
            event.set_extra("_music_authorized_action", authorization)
            handled = await callback(event, authorization)
            if not handled:
                self._inject_action_unavailable(req)
            return
        if route == "photo":
            await self._dispatch_camera_action(event, req, initiator, target, plan)
            return
        if route == "qzone":
            await self._execute_qzone_action(event, req, initiator)
            return
        if route == "clarify":
            self._remove_cross_session_send_tool(req, reason="语义行动对象或事项不清楚")
            self._inject_action_clarification(req, plan)
            logger.info(
                "[Relay] 语义行动需要澄清: %s->%s evidence=%s confidence=%.2f",
                initiator.name,
                target.name,
                ",".join(plan.get("evidence") or []),
                plan.get("confidence", 0.0),
            )
            return

        task = plan["task"]
        logger.info(
            "[Relay] 语义行动已解析为跨窗口转告: %s->%s evidence=%s confidence=%.2f",
            initiator.name,
            target.name,
            ",".join(plan.get("evidence") or []),
            plan.get("confidence", 0.0),
        )

        state = RelayState(
            task=task,
            initiator=initiator,
            target=target,
            requested_at=time.time(),
            original_text=text,
        )
        self._remove_cross_session_send_tool(req, reason="转告已由 Relay 接管")

        # 忙（睡觉/出门/学习）：不说话，存着等忙完自动续上
        if self._is_busy():
            self._pending_relay = state
            self._append_relay_task_event(
                relay_id=state.relay_id,
                stage="pending_busy",
                initiator=initiator,
                target=target,
                task=task,
                original_text=text,
                requested_at=state.requested_at,
            )
            self._ensure_pending_relay_delivery()
            bk = self._get_busy_kind()
            logger.info(f"[Relay] 狗在{bk}，转告已缓存，忙完续上")
            self._inject_relay_followup(req, initiator, target, task, delayed=True)
            return

        if not await self._dispatch_relay(state):
            self._inject_action_unavailable(req)
            await self._send_to(
                initiator.session,
                "刚才那条没发出去，狗不装作已经问到了。",
            )
            return
        self._acknowledge_relay_input(event)
        self._inject_relay_followup(req, initiator, target, task, delayed=False)

    async def _dispatch_relay(self, state: RelayState) -> bool:
        """Reserve the relay before yielding, and bind its send to that reservation."""
        if self._detached or self._relay_in_progress() or (
            self._pending_relay is not None and self._pending_relay is not state
        ):
            logger.info("[Relay] 派发未占位: relay_id=%s", state.relay_id)
            return False
        # The check and reservation cannot interleave with another event-loop task.
        self._dispatch_state = state
        if self._pending_relay is state:
            self._pending_relay = None

        data = dict(
            relay_id=state.relay_id,
            initiator=state.initiator,
            target=state.target,
            task=state.task,
            original_text=state.original_text,
            requested_at=state.requested_at,
        )
        try:
            self._append_relay_task_event(stage="dispatch_attempt", **data)
            msg = await self._gen_text(
                RELAY_PROXY_PROMPT.format(
                    initiator=state.initiator.name,
                    target=state.target.name,
                    task=state.task,
                ),
                umo=state.target.session,
            )
            if self._detached:
                raise RuntimeError("relay detached during dispatch")
            self._dispatch_sender = asyncio.current_task()
            sent = await self.context.send_message(
                state.target.session, MessageChain([Plain(msg)])
            )
            if not sent or not state.sent:
                self._append_relay_task_event(stage="dispatch_unconfirmed", **data)
                logger.error("[Relay] 发送接口未确认成功: relay_id=%s", state.relay_id)
                return False
        except Exception:
            self._append_relay_task_event(stage="dispatch_failed", **data)
            logger.exception("[Relay] 实际发送转告失败: relay_id=%s", state.relay_id)
            return False
        finally:
            self._dispatch_sender = None
            self._dispatch_state = None

        logger.info(
            "[Relay] 已执行转告 %s->%s，任务=「%s」",
            state.initiator.name,
            state.target.name,
            state.task[:80],
        )
        return True

    # ---- 后台收集 + LLM 评估 ------------------------------------------------

    async def _relay_bg(self, state: RelayState):
        timeout_reported = False
        try:
            while True:
                elapsed = time.time() - state.started_at
                remaining = RELAY_ABANDON_SEC - elapsed
                if remaining <= 0:
                    break

                # 10 分钟内还没有任何回复 -> 发「暂时没回」通知（一次）
                if (
                    elapsed >= RELAY_TIMEOUT_SEC
                    and not timeout_reported
                    and not self._has_target_reply(state)
                ):
                    msg = await self._gen_text(
                        WAITING_PROMPT.format(
                            initiator=state.initiator.name,
                            target=state.target.name,
                        ),
                        umo=state.initiator.session,
                    )
                    await self._send_to(state.initiator.session, msg)
                    timeout_reported = True

                try:
                    first = await asyncio.wait_for(
                        state.reply_queue.get(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    break  # abandon deadline

                # 收集这一包消息（60s gap）
                burst = [first]
                while True:
                    try:
                        m = await asyncio.wait_for(
                            state.reply_queue.get(), timeout=GAP_TIMER_SEC
                        )
                        burst.append(m)
                    except asyncio.TimeoutError:
                        break

                for ts, m in burst:
                    state.exchanges.append((ts, state.target.name, m))
                state.turn_count += 1

                # LLM 评估
                done = await self._judge_stop(state)
                logger.info(
                    f"[Relay] 第{state.turn_count}包 -> {'完成' if done else '继续等'}"
                )

                if done:
                    # 判定完成后给一个固定时长的确认窗口（绝对 deadline，不被新消息重置）。
                    # 窗口内对方继续发的消息一并收进卡片，窗口一到就无条件转发。
                    # 这样既保留「不急着马上转发」的宽松缓冲，又避免对方睡前连续唠叨时
                    # gap 被无限刷新、continue 反复重判导致永远不汇报的活锁。
                    confirm_deadline = time.time() + CONFIRM_WINDOW_SEC
                    while True:
                        remaining_confirm = confirm_deadline - time.time()
                        if remaining_confirm <= 0:
                            break
                        try:
                            ts, m = await asyncio.wait_for(
                                state.reply_queue.get(), timeout=remaining_confirm
                            )
                            state.exchanges.append((ts, state.target.name, m))
                        except asyncio.TimeoutError:
                            break
                    break  # 确认窗口结束，转发

                if state.turn_count >= MAX_TURNS:
                    break

            # 汇报
            if self._has_target_reply(state):
                await self._report_to_initiator(state)
                target_replies = [
                    text
                    for _ts, speaker, text in state.exchanges
                    if speaker == state.target.name
                ]
                self._notify_memory(
                    "completed",
                    state,
                    "；".join(target_replies[-3:]) or state.task,
                )
            elif not timeout_reported:
                msg = await self._gen_text(
                    GIVEUP_PROMPT.format(
                        initiator=state.initiator.name,
                        target=state.target.name,
                    ),
                    umo=state.initiator.session,
                )
                await self._send_to(state.initiator.session, msg)
                self._notify_memory("expired", state, state.task)
            else:
                self._notify_memory("expired", state, state.task)

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error("[Relay] 后台任务异常", exc_info=True)
        finally:
            if self._relay is state:
                self._relay = None
            logger.info("[Relay] 后台任务结束")

    async def _judge_stop(self, state: RelayState) -> bool:
        try:
            prov = self.context.get_using_provider()
            if not prov:
                return False
            resp = await prov.text_chat(
                prompt=STOP_JUDGE_PROMPT.format(
                    initiator=state.initiator.name,
                    target=state.target.name,
                    task=state.task or "(无具体委托)",
                    sent=state.sent or "(无)",
                    exchange=self._fmt_exchange(state),
                ),
                contexts=[],
                func_tool=None,
            )
            out = (resp.completion_text or "").strip()
            return "完成" in out and "继续等" not in out
        except Exception:
            logger.warning("[Relay] stop_judge 失败，默认继续等", exc_info=True)
            return False

    # ---- 汇报 ---------------------------------------------------------------

    async def _report_to_initiator(self, state: RelayState):
        # 合并转发卡片（双向）。按真实时间戳排序，避免 bot 实时落地、姐姐 burst 延迟落地
        # 导致的「bot 全在前、对方全在后」时序错乱。
        ordered = sorted(state.exchanges, key=lambda e: e[0])
        try:
            nodes = []
            for _ts, speaker, text in ordered:
                uin = BOT_QQ if speaker == BOT_NAME else state.target.qq
                nodes.append(
                    Node(content=[Plain(text)], name=speaker, uin=uin, time=int(_ts))
                )
            await self.context.send_message(
                state.initiator.session, MessageChain([Nodes(nodes)])
            )
            logger.info(
                f"[Relay] 已发合并转发给{state.initiator.name}，共{len(nodes)}条"
            )
        except Exception:
            logger.error("[Relay] 发合并转发失败", exc_info=True)
            fallback = "\n".join(f"[{s}] {t}" for _ts, s, t in ordered)
            await self._send_to(
                state.initiator.session, f"（卡片发失败，文字版）\n{fallback}"
            )

        # 总结
        try:
            summary = await self._summarize(state)
            await self._send_to(state.initiator.session, summary)
        except Exception:
            logger.error("[Relay] 总结失败", exc_info=True)

    async def _summarize(self, state: RelayState) -> str:
        try:
            summary = await self._gen_text(
                SUMMARY_PROMPT.format(
                    initiator=state.initiator.name,
                    target=state.target.name,
                    task=state.task or "(无具体委托)",
                    exchange=self._fmt_exchange(state),
                ),
                umo=state.initiator.session,
            )
            # Splitter may split a multi-line quote into separate bubbles. A relay
            # summary is already a paraphrase, so quote markers add no information.
            summary = re.sub(r"[「」]", "", summary)
            summary = re.sub(r"\s*\n+\s*", " ", summary).strip()
            return summary
        except Exception:
            logger.warning("[Relay] 总结生成失败", exc_info=True)
            raise

    # ---- LLM 工具（全部用 Chat 主模型，不用 flash） --------------------------

    @staticmethod
    def _is_busy() -> bool:
        """检查 life_state.json，判断狗是否在忙（深忙 sleep/nap 或中等忙 study/out）。"""
        try:
            if not os.path.exists(LIFE_STATE_PATH):
                return False
            with open(LIFE_STATE_PATH, "r", encoding="utf-8") as f:
                ls = json.load(f)
            bk = ls.get("busy_kind") or ""
            return bool(bk)  # 只要 life 的 busy_kind 非空就是在忙
        except Exception:
            return False

    @staticmethod
    def _get_busy_kind() -> str:
        """返回 life_state.json 的 busy_kind，空串表示未忙。"""
        try:
            if not os.path.exists(LIFE_STATE_PATH):
                return ""
            with open(LIFE_STATE_PATH, "r", encoding="utf-8") as f:
                ls = json.load(f)
            return ls.get("busy_kind") or ""
        except Exception:
            return ""

    async def _dispatch_camera_action(self, event, req, initiator, target, plan):
        """Authorize one Camera task without creating a parallel text relay."""
        request_photo = None
        for star in self.context.get_all_stars():
            candidate = getattr(
                getattr(star, "star_cls", None),
                "request_photo_from_action_router",
                None,
            )
            if callable(candidate):
                request_photo = candidate
                break
        if request_photo is None:
            self._inject_action_unavailable(req)
            logger.error(
                "[Relay] Camera action bridge is unavailable; photo was not dispatched"
            )
            return
        message_id = source_message_id(event)
        if not message_id:
            raise RuntimeError(
                "cross-window photo requires its source message identity"
            )
        authorization = {
            "route": "photo",
            "source_umo": event.unified_msg_origin,
            "source_turn_id": event.unified_msg_origin + ":" + message_id,
            "target_umo": target.session,
            "target_qq": target.qq,
            "scene": plan["task"],
            "relay_id": "camera:" + event.unified_msg_origin + ":" + message_id,
            "requested_at": float(getattr(event.message_obj, "timestamp", 0) or 0),
        }
        event.set_extra("_camera_authorized_action", authorization)
        result = await request_photo(event, authorization)
        if not result.get("accepted"):
            self._inject_action_unavailable(req)
            return
        self._append_relay_task_event(
            relay_id=authorization["relay_id"],
            stage="dispatch_attempt",
            initiator=initiator,
            target=target,
            task=plan["task"],
            original_text=event.message_str or "",
            requested_at=float(getattr(event.message_obj, "timestamp", 0) or 0),
        )
        if TextPart is not None:
            req.extra_user_content_parts.append(
                TextPart(
                    text=(
                        "[行动状态] 照片请求已交给生活相机后台，收件人已授权。"
                        "这不是已经生成、发送或送达；如需回应请保持当前人格自然说话，不另建文字转告任务。"
                    )
                ).mark_as_temp()
            )

    def record_camera_photo_outcome(
        self, authorization, *, job_id, delivery_id="", stage="dispatched"
    ):
        """Join a photo receipt back to the existing action ledger, not a second relay."""
        source_qq = str(authorization["source_umo"]).rsplit(":", 1)[-1]
        target_qq = str(authorization["target_qq"])
        if (
            source_qq not in PARTIES
            or target_qq not in PARTIES
            or source_qq == target_qq
        ):
            raise PermissionError(
                "photo outcome is outside the original action parties"
            )
        if stage == "dispatched":
            from astrbot.core.utils.reliable_delivery import get_reliable_delivery_store

            receipt = get_reliable_delivery_store().get(delivery_id)
            if (
                not receipt
                or receipt["status"] != "delivered"
                or receipt["target_id"] != target_qq
                or receipt["semantic_kind"] != "camera:" + job_id
                or not receipt["remote_message_id"]
            ):
                raise RuntimeError(
                    "photo action cannot claim delivery without its exact receipt"
                )
        elif stage not in {"dispatch_failed", "expired"}:
            raise ValueError("invalid photo action outcome")
        self._append_relay_task_event(
            relay_id=authorization["relay_id"],
            stage=stage,
            initiator=PARTIES[source_qq],
            target=PARTIES[target_qq],
            task=authorization["scene"],
            requested_at=float(authorization.get("requested_at", 0) or 0),
        )

    async def _current_photo_context(self, event) -> dict:
        for star in self.context.get_all_stars():
            callback = getattr(
                getattr(star, "star_cls", None), "photo_action_context", None
            )
            if callable(callback):
                try:
                    result = await asyncio.wait_for(callback(event), timeout=3)
                    if (
                        not isinstance(result, dict)
                        or type(result.get("enabled")) is not bool
                    ):
                        raise ValueError("invalid Camera action context")
                    return result
                except Exception:
                    logger.exception(
                        "[Relay] 当前窗口相机规划上下文不可用；普通聊天继续，未登记照片动作"
                    )
                    return {"enabled": False, "status": "camera_context_error"}
        return {"enabled": False, "status": "camera_not_loaded"}

    async def _dispatch_current_photo_action(self, event, req, photo):
        sequence = event.get_extra(TURN_SEQUENCE_EXTRA, 0)
        if sequence and is_stale(event.unified_msg_origin, sequence):
            return
        source_id = source_message_id(event)
        if not source_id:
            raise RuntimeError(
                "current-window photo requires its source message identity"
            )
        authorization = {
            "source_turn_id": event.unified_msg_origin + ":" + source_id,
            "action": dict(photo),
        }
        event.set_extra("_camera_local_photo_authorization", authorization)
        result = None
        for star in self.context.get_all_stars():
            callback = getattr(
                getattr(star, "star_cls", None), "apply_current_photo_action", None
            )
            if callable(callback):
                try:
                    result = await callback(event, authorization)
                except Exception:
                    logger.exception(
                        "[Relay] 当前窗口照片动作登记失败；不伪装成功、不阻断普通聊天"
                    )
                    result = {"accepted": False, "reason": "photo_registration_failed"}
                break
        if result is None:
            raise RuntimeError("Camera current-window action bridge is unavailable")
        event.set_extra("_camera_current_photo_result", result)
        logger.info(
            "[Relay] 当前窗口照片动作已处理: action=%s accepted=%s job_id=%s",
            photo["action"],
            result.get("accepted"),
            result.get("job_id", ""),
        )

    @staticmethod
    def _record_planning_deadline(
        event: AstrMessageEvent, initiator: Party, *, expected_at: float | None = None
    ) -> None:
        if event.unified_msg_origin != initiator.session:
            return
        items = current_input_items(event) + list(
            event.get_extra(TURN_REPLAYED_ITEMS_EXTRA, []) or []
        )
        ids = [str(item["message_id"]) for item in items if item.get("message_id")]
        if not ids:
            return
        try:
            get_reliable_delivery_store().update_private_processing(
                initiator.qq,
                ids,
                "preparing",
                expected_at=expected_at,
                detail={"stage": "relay_semantic_planning"} if expected_at else None,
            )
        except Exception:
            logger.exception("[Relay] 语义规划批次期限登记失败: peer=%s", initiator.qq)

    async def _plan_semantic_action(
        self,
        event: AstrMessageEvent,
        req,
        initiator: Party,
        target: Party,
        current_text: str,
        quoted_text: str,
    ) -> dict | None:
        """Try the configured semantic planners in order, before any side effect."""
        started_at = time.monotonic()
        call_started_at = None
        planner_provider_id = None

        def record_focus(status, reason):
            now = time.monotonic()
            record = {
                "status": status,
                "reason": reason,
                "provider_id": planner_provider_id,
                "elapsed_ms": round((now - started_at) * 1000, 1),
                "preparation_ms": round(
                    ((call_started_at or now) - started_at) * 1000, 1
                ),
                "call_ms": round((now - call_started_at) * 1000, 1)
                if call_started_at
                else 0,
                "timeout_seconds": SEMANTIC_ACTION_BUDGET,
            }
            event.set_extra("_xiaojinmao_focus_planning", record)
            logger.info("[RelayFocus] %s", json.dumps(record, ensure_ascii=False))

        record_focus("pending", "planning")
        photo_context = await self._current_photo_context(event)
        dated_context = ""
        recent_work_context = ""
        attention_context = {}
        self_expression = {}
        reply_ids = {str(value) for item in current_input_items(event)
                     for value in item.get("reply_ids", []) if value}
        for component in getattr(getattr(event, "message_obj", None), "message", None) or []:
            if isinstance(component, Reply) and getattr(component, "id", None):
                reply_ids.add(str(component.id))
        for star in self.context.get_all_stars():
            own_reader = getattr(getattr(star, "star_cls", None), "self_expression_context", None)
            if callable(own_reader):
                self_expression = own_reader(event.unified_msg_origin, message_ids=reply_ids)
            attention_reader = getattr(
                getattr(star, "star_cls", None), "conversation_attention_context", None
            )
            if callable(attention_reader):
                attention_context = attention_reader(event.unified_msg_origin)
            reader = getattr(
                getattr(star, "star_cls", None), "semantic_action_context", None
            )
            if callable(reader):
                dated_context = reader(event.unified_msg_origin)
            work_reader = getattr(
                getattr(star, "star_cls", None), "recent_douyin_share_context", None
            )
            if callable(work_reader):
                recent_work_context = work_reader(initiator.qq)
        if self_expression.get("actions") and hasattr(req, "extra_user_content_parts"):
            req.extra_user_content_parts.append(TextPart(text=(
                "[自己的账号动作事实；不是聊天台词]\n"
                + json.dumps(self_expression["actions"], ensure_ascii=False)
                + "\n只有confirmed是完成；queued/running/pending/uncertain都不证明完成。"
                "这是全局账号的真实状态，不必主动汇报或把任务状态复述给好友。"
            )).mark_as_temp())
        rendered = SEMANTIC_ACTION_PLAN_PROMPT.format(
            now=datetime.now().strftime("%Y-%m-%d %H:%M"),
            initiator_name=initiator.name,
            initiator_qq=initiator.qq,
            target_name=target.name,
            target_qq=target.qq,
            current=(current_text or "（空）")[-1600:],
            quoted=(quoted_text or "（无）")[:800],
            incoming_media=json.dumps(
                event.get_extra("_xiaojinmao_visual_observations", {}),
                ensure_ascii=False,
                default=str,
            )[:2400],
            context=(
                (dated_context or self._short_action_context(req)[-1200:])
                + ("\n" + recent_work_context if recent_work_context else "")
                + "\nEarlier unresolved input (reference only, not a new command):\n"
                + json.dumps(
                    event.get_extra(TURN_REPLAYED_ITEMS_EXTRA, []),
                    ensure_ascii=False,
                    default=str,
                )[-1600:]
            ),
            photo_context=json.dumps(
                photo_context, ensure_ascii=False, default=str
            ),
            attention_context=json.dumps(
                attention_context, ensure_ascii=False, default=str
            ),
            self_expression=json.dumps(self_expression, ensure_ascii=False, default=str),
        )
        contract, supplied = rendered.split("\n\n当前本地时间：", 1)
        sequence = event.get_extra(TURN_SEQUENCE_EXTRA, 0)
        if sequence and is_stale(event.unified_msg_origin, sequence):
            record_focus("absent", "superseded")
            return None
        call_started_at = time.monotonic()
        deadline = call_started_at + SEMANTIC_ACTION_BUDGET
        self._record_planning_deadline(
            event, initiator, expected_at=time.time() + SEMANTIC_ACTION_BUDGET
        )
        status, reason = "absent", "provider_unavailable"
        plan = None
        for planner_provider_id, timeout_seconds in SEMANTIC_ACTION_PROVIDERS:
            if sequence and is_stale(event.unified_msg_origin, sequence):
                status, reason = "absent", "superseded"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                status, reason = "timeout", "semantic_plan_timeout"
                break
            try:
                provider = self.context.get_provider_by_id(planner_provider_id)
                if provider is None:
                    status, reason = "absent", "provider_unavailable"
                    logger.error("[Relay] 语义规划模型不可用: %s", planner_provider_id)
                    continue
                response = await asyncio.wait_for(
                    provider.text_chat(
                        system_prompt=contract,
                        prompt="当前本地时间：" + supplied,
                        contexts=[],
                        func_tool=None,
                    ),
                    timeout=min(timeout_seconds, remaining),
                )
                if getattr(response, "role", None) == "err":
                    raise RuntimeError("semantic planner returned an error response")
            except TimeoutError:
                status, reason = "timeout", "semantic_plan_timeout"
                logger.warning(
                    "[Relay] 语义规划模型超时: provider=%s budget=%ss",
                    planner_provider_id, timeout_seconds,
                )
                continue
            except Exception:
                status, reason = "absent", "semantic_plan_error"
                logger.exception("[Relay] 语义规划调用失败: %s", planner_provider_id)
                continue

            completion = getattr(response, "completion_text", "")
            raw = self._parse_action_plan(completion)
            try:
                plan = self._validated_action_plan(
                    raw,
                    target=target,
                    photo_context=photo_context,
                    current_text=current_text,
                    self_expression=self_expression,
                )
            except (TypeError, ValueError):
                logger.exception("[Relay] 语义规划格式错误: %s", planner_provider_id)
                plan = None
            if plan is not None:
                break
            status, reason = "absent", "invalid_action_plan"
            candidate = raw or {}
            logger.error(
                "[Relay] invalid action plan rejected: provider=%s medium=%r route=%r "
                "resolution=%r evidence=%r confidence=%r response_hash=%s",
                planner_provider_id,
                candidate.get("requested_medium"),
                candidate.get("route"),
                candidate.get("target_resolution"),
                candidate.get("evidence"),
                candidate.get("confidence"),
                hashlib.sha256(str(completion).encode()).hexdigest()[:16],
            )
        if plan is None:
            record_focus(status, reason)
            return None
        record_focus(
            "present"
            if str(plan.get("turn_understanding") or "").strip()
            else "absent",
            "validated_plan"
            if str(plan.get("turn_understanding") or "").strip()
            else "empty_understanding",
        )
        logger.info(
            "[Relay] 语义行动规划完成: route=%s current_photo=%s elapsed_ms=%.0f",
            plan["route"],
            plan.get("current_photo", {}).get("action", "none"),
            (time.monotonic() - started_at) * 1000,
        )
        return plan

    async def _dispatch_self_expression(self, event, req, action):
        executor = next((getattr(getattr(star, "star_cls", None), "request_self_expression_action", None)
                         for star in self.context.get_all_stars()
                         if callable(getattr(getattr(star, "star_cls", None), "request_self_expression_action", None))), None)
        message_id = source_message_id(event)
        if not message_id:
            logger.error("[Relay] self-expression refused: missing source message identity")
            receipt = {"status": "rejected", "reason": "missing_source_identity"}
        elif executor is None:
            logger.error("[Relay] self-expression executor is unavailable")
            receipt = {"status": "rejected", "reason": "action_executor_unavailable"}
        else:
            try:
                receipt = await executor(action_id=event.unified_msg_origin + ":" + message_id,
                                         action=action, source_umo=event.unified_msg_origin)
            except Exception:
                logger.exception("[Relay] self-expression registration failed; ordinary chat continues")
                receipt = {"status": "uncertain", "reason": "action_registration_failed"}
        event.set_extra("_self_expression_action_receipt", receipt)
        note = (
            "[自己的账号行动；内部状态，不是台词]\n"
            + json.dumps({"kind": action["kind"], "status": receipt.get("status"),
                          "reason": receipt.get("reason", "")}, ensure_ascii=False)
            + "\nqueued/running/pending只是后台在处理，不是完成，不许声称换好或发好，不承诺马上完成。"
            "confirmed才有真实完成证据；uncertain尚未确认，不编故障或成功经过。"
            "普通聊天照常，不必汇报流程、展示回执或额外多说几句。"
            "本轮没有登记其他跨窗口动作，不擅自联系另一位好友。"
        )
        req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())

    @staticmethod
    def _publish_action_plan(req, plan: dict) -> None:
        """One per-turn route contract shared with reminder and other action plugins."""
        try:
            setattr(req, "_xiaojinmao_semantic_action_plan", dict(plan))
        except Exception:
            logger.error("[Relay] 无法发布语义行动计划，已拒绝外部动作", exc_info=True)
        focus = str(plan.get("turn_understanding") or "").strip()
        if focus and hasattr(req, "extra_user_content_parts"):
            marker = "[本轮话意焦点]"
            parts = list(getattr(req, "extra_user_content_parts", None) or [])
            parts = [part for part in parts if not str(
                part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
            ).startswith(marker)]
            parts.append(TextPart(text=marker + "\n" + focus +
                "\n这是内部语义理解，不是对方的新话或你的台词；如与当前明确原话冲突，以原话为准。"
                "围绕这个关切自由反应，不必复述，也不必额外提问或补自己的生活。"
                "当前问题要正面接，旧回答或旧建议若与最新原话不合就放下；有情绪表达时对它有真实反应，不只复述事情。"
            ).mark_as_temp())
            req.extra_user_content_parts = parts

    @staticmethod
    def _inject_action_clarification(req, plan: dict) -> None:
        if req is None or not hasattr(req, "extra_user_content_parts"):
            return
        evidence = "、".join(plan.get("evidence") or [])
        note = (
            "[行动状态] 你理解到对方可能希望你做一个真实动作，但对象或具体事项仍有歧义。"
            f"证据来源：{evidence or '当前对话'}。不要假装已经执行，也不要创建提醒；"
            "像自然QQ聊天一样只问一个最必要的澄清问题，然后继续接住普通聊天内容。"
        )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 行动澄清注入失败", exc_info=True)

    @staticmethod
    def _inject_action_unavailable(req) -> None:
        """Keep a planner failure from turning into a proxy message in this chat.

        The failure is a control-plane state, not a judgment about the user's
        language.  The normal reply model may still handle unrelated chat, but
        must not draft another window's message into the initiator's window or
        claim an external action happened.
        """
        if req is None or not hasattr(req, "extra_user_content_parts"):
            return
        note = (
            "[行动状态] 本轮外部行动规划暂时不可用，跨窗口发送和空间发布均未执行。"
            "不要向眼前的人写一段本应发给另一个QQ窗口的内容，不要假装已经联系、询问或转达；"
            "若原消息还有普通聊天内容，仍在当前窗口自然回应；否则简短说明暂时无法确认送达。"
        )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 行动不可用边界注入失败", exc_info=True)

    @staticmethod
    def _inject_chat_action_boundary(req) -> None:
        """Keep a semantic-chat route from promising an unplanned side effect."""
        if req is None or not hasattr(req, "extra_user_content_parts"):
            return
        note = (
            "[行动状态] 本轮语义计划确认没有新创建跨窗口行动或空间发布。"
            "不能把未登记或未确认的动作说成已完成，也不能承诺马上去联系、询问、关心或转告另一位QQ好友；"
            "此前已有真实完成回执的动作可以正常谈起，这不是否定过去的行动。"
            "只在当前窗口自然聊天。若对方实际想让你执行外部动作，应先由行动规划器创建并确认投递任务。"
        )
        try:
            req.extra_user_content_parts.append(TextPart(text=note).mark_as_temp())
        except Exception:
            logger.warning("[Relay] 当前聊天行动边界注入失败", exc_info=True)

    async def _gen_text(self, prompt: str, *, umo: str) -> str:
        """Use Life's current persona writer; canned speech is not a fallback."""
        if not umo:
            raise ValueError("relay speech requires an explicit recipient window")
        for star in self.context.get_all_stars():
            instance = getattr(star, "star_cls", None)
            writer = getattr(instance, "_gen", None)
            if (
                callable(writer)
                and getattr(instance, "camera_bridge", None) is not None
            ):
                text = await writer(
                    umo,
                    prompt,
                    utterance_purpose="relay_update",
                    history_limit=0,
                )
                if not text:
                    raise RuntimeError("current persona did not produce relay speech")
                return text
        raise RuntimeError("Life persona writer is unavailable for relay speech")

    # ---- 工具 ---------------------------------------------------------------

    async def _send_to(self, session: str, text: str) -> bool:
        try:
            await self.context.send_message(session, MessageChain([Plain(text)]))
            return True
        except Exception:
            logger.error("[Relay] 发消息失败", exc_info=True)
            return False

    @staticmethod
    def _chain_to_text(chain) -> str:
        parts = []
        items = getattr(chain, "chain", None) or (
            chain if isinstance(chain, list) else []
        )
        for c in items:
            if isinstance(c, Plain):
                parts.append(c.text or "")
        return "".join(parts).strip()

    @staticmethod
    def _fmt_exchange(state: RelayState) -> str:
        ordered = sorted(state.exchanges, key=lambda e: e[0])
        return "\n".join(f"{speaker}: {text}" for _ts, speaker, text in ordered)
