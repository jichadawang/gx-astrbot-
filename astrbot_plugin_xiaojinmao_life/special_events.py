"""

特殊事件系统（v0.6）：小金毛的生活叙事弧。



7 类事件，每类有 2-3 个阶段，阶段由 phase_until 时间戳驱动（重启安全）。

所有状态只存 special_events.json，绝不依赖进程生命周期。



情绪原则：事件在注入中写成情绪底色（"心里美滋滋的""有点着急"），

LLM 读到后自然会在合适的时候流露，不会每条都提也不会完全不提。

"""



import random

import uuid

from datetime import datetime, timedelta



try:

    from . import persistence

except ImportError:

    import persistence





# ── 朋友池 ─────────────────────────────────────────

FRIEND_WEIGHTS = [("小白", 5), ("水豚", 1), ("海獭", 1), ("小熊猫", 1)]

FRIENDS = [f for f, _ in FRIEND_WEIGHTS]

FRIEND_W = [w for _, w in FRIEND_WEIGHTS]



# ── 活动池（appointment）────────────────────────────

OUTING_POOLS = {

    "小白": [

        ("一起去公园玩飞盘", "low", None, None),

        ("一起去看电影", "medium", None, None),

        ("一起逛街买零食", "low", None, None),

        ("一起去温泉泡澡", "medium", None, None),

        ("一起去咖啡馆窝着", "low", None, None),

        ("去外地旅游", "high", None, None),

    ],

    "水豚": [

        ("去水豚家做客", "low", None, None),

        ("一起去草地发呆", "low", None, None),

    ],

    "海獭": [

        ("去水族馆玩", "medium", None, None),

        ("一起去海边", "medium", None, None),

    ],

    "小熊猫": [

        ("去小熊猫家尝新零食", "low", None, None),

        ("一起去夜市逛", "medium", None, None),

    ],

}



# discovery 内容池（备选，LLM 生成失败时兜底）

DISCOVERY_POOLS = [

    ("show",   "一部新动画",     "medium"),

    ("show",   "一部治愈系短片", "low"),

    ("book",   "一本有趣的书",   "low"),

    ("snack",  "一款新口味零食", "medium"),

    ("snack",  "一家新奶茶店",   "high"),

    ("music",  "一首很好听的歌", "medium"),

    ("music",  "一个喜欢的歌手", "high"),

]



# ── illness 池 ──────────────────────────────────────

ILLNESS_POOL = [

    ("鼻塞头疼", "感冒", "mild"),

    ("嗓子有点疼", "感冒", "mild"),

    ("肚子不舒服", "肠胃不好", "mild"),

    ("发烧有点烫", "感冒", "moderate"),

    ("全身没力气", "感冒", "moderate"),

    ("发烧全身疼", "重感冒", "severe"),

]



# ── homework 科目池 ────────────────────────────────

HOMEWORK_SUBJECTS = ["数学", "英语", "语文", "物理", "化学"]



# ── package 物品池 ─────────────────────────────────

PACKAGE_ITEMS = [

    "零食大礼包", "毛绒玩具", "新文具", "好看的本子",

    "水彩笔", "卡片贴纸", "护毛素", "小挂件",

]



# ── 节日表 ──────────────────────────────────────────

HOLIDAYS = [

    ("01-01", "元旦"),

    ("02-14", "情人节"),

    ("05-01", "劳动节"),

    ("06-01", "儿童节"),

    ("10-01", "国庆节"),

    ("12-25", "圣诞节"),

]

FRIEND_BIRTHDAYS = [

    ("03-15", "小白的生日"),

    ("08-20", "水豚的生日"),

]





def _now_iso() -> str:

    return datetime.now().isoformat(timespec="seconds")





def _dt(iso: str) -> datetime:

    return datetime.fromisoformat(iso)





def _new_id() -> str:

    return "evt_" + uuid.uuid4().hex[:8]




LLM_LINE_ACTIVE_COOLDOWN = timedelta(hours=2)

LLM_LINE_ACTIVE_MAX_PER_DAY = 2

LLM_LINE_COMPLETED_COOLDOWN = timedelta(hours=3)

LLM_LINE_COMPLETED_MAX_PER_DAY = 2

LLM_LINE_COMPLETED_TTL = timedelta(hours=6)

EVENT_CONTEXT_ACTIVE_COOLDOWN = timedelta(hours=3)
EVENT_CONTEXT_ACTIVE_MAX_PER_DAY = 3
PACKAGE_ARRIVAL_BURST = timedelta(hours=6)
PACKAGE_SETTLED_TTL = timedelta(hours=18)


def appointment_details_requested(user_text: str) -> bool:
    """Return whether the user is explicitly asking about the dog's future plan."""

    text = str(user_text or "").strip()
    if not text:
        return False

    question_markers = (
        "什么", "啥", "哪", "几号", "什么时候", "干嘛", "做什么",
        "安排", "计划", "约", "为什么", "怎么", "是不是", "会不会",
    )
    plan_markers = (
        "明天", "后天", "以后", "最近", "接下来", "未来", "出去",
        "出门", "去玩", "开心", "兴奋", "期待",
    )
    mentions_friend = any(friend in text for friend in FRIENDS)
    return any(marker in text for marker in question_markers) and (
        mentions_friend or any(marker in text for marker in plan_markers)
    )


def _appointment_question_context(e: dict, date_str: str) -> str:
    data = e.get("data", {})
    friend = data.get("friend", "朋友")
    activity = data.get("activity", "出去玩")
    event_date = data.get("event_date", "")
    try:
        days_left = (
            datetime.strptime(event_date, "%Y-%m-%d")
            - datetime.strptime(date_str, "%Y-%m-%d")
        ).days
    except Exception:
        days_left = 1
    when = "明天" if days_left == 1 else ("后天" if days_left == 2 else f"{max(1, days_left)}天后")
    return (
        f"对方正在明确问你的未来安排：你{when}要和{friend}{activity}。"
        "正常回答当前问题即可，不要借机把这件事反复扩展成后续每轮的话题。"
    )


def get_spontaneous_appointment(date_str: str, target_key: str) -> dict | None:
    """Return one future appointment not yet disclosed to this user."""

    target_key = str(target_key or "").strip()
    if not target_key:
        return None
    for event in load_events().get("active", []):
        if event.get("type") != "appointment" or event.get("phase") != "anticipation":
            continue
        data = event.get("data", {})
        disclosed_to = data.get("_disclosed_to", {})
        if isinstance(disclosed_to, dict) and target_key in disclosed_to:
            continue
        context = _appointment_question_context(event, date_str)
        return {
            "event_id": str(event.get("id", "") or ""),
            "target_key": target_key,
            "friend": str(data.get("friend", "") or ""),
            "activity": str(data.get("activity", "") or ""),
            "event_date": str(data.get("event_date", "") or ""),
            "prompt": (
                context
                + " 这是一次尚未告诉对方的小期待；只有此刻自然合适时才可以透露，"
                "不合适就聊别的，不要因此提高主动联系频率。"
            ),
        }
    return None


def text_mentions_appointment(text: str, appointment: dict | None) -> bool:
    """Detect whether generated text actually disclosed the selected appointment."""

    if not isinstance(appointment, dict):
        return False
    text = str(text or "").strip()
    friend = str(appointment.get("friend", "") or "").strip()
    if not text or not friend or friend not in text:
        return False
    plan_markers = ("明天", "后天", "天后", "做客", "去玩", "约", "要去", "一起去")
    return any(marker in text for marker in plan_markers)


def mark_appointment_disclosed(event_id: str, target_key: str, now: datetime | None = None) -> bool:
    """Persist a disclosure only after the outbound message has succeeded."""

    event_id = str(event_id or "").strip()
    target_key = str(target_key or "").strip()
    if not event_id or not target_key:
        return False
    events = load_events()
    for event in events.get("active", []):
        if str(event.get("id", "") or "") != event_id:
            continue
        data = event.setdefault("data", {})
        disclosed_to = data.setdefault("_disclosed_to", {})
        if not isinstance(disclosed_to, dict):
            disclosed_to = {}
            data["_disclosed_to"] = disclosed_to
        if target_key in disclosed_to:
            return False
        disclosed_to[target_key] = (now or datetime.now()).isoformat(timespec="seconds")
        save_events(events)
        return True
    return False


def mark_appointment_known_from_question(
    date_str: str,
    target_key: str,
    now: datetime | None = None,
) -> bool:
    """Suppress a later proactive reveal after the user has asked directly."""

    appointment = get_spontaneous_appointment(date_str, target_key)
    if not appointment:
        return False
    return mark_appointment_disclosed(
        appointment.get("event_id", ""),
        target_key,
        now=now,
    )




def _parse_iso_maybe(value: str | None) -> datetime | None:

    if not value:

        return None

    try:

        return datetime.fromisoformat(value)

    except Exception:

        return None





def _weighted_choice(rng, items, weights):

    total = sum(weights)

    r = rng.random() * total

    for item, w in zip(items, weights):

        r -= w

        if r <= 0:

            return item

    return items[-1]





# ── 读写 ────────────────────────────────────────────

def load_events() -> dict:

    data = persistence.load_json(persistence.SPECIAL_EVENTS_FILE, {})

    if not isinstance(data, dict):

        data = {}

    data.setdefault("active", [])

    data.setdefault("completed", [])

    return data





def save_events(ev: dict):

    persistence.save_json(persistence.SPECIAL_EVENTS_FILE, ev)





def get_active_events() -> list:

    """返回当前活跃事件的列表（供 main.py 快速读取）。"""

    ev = load_events()

    return ev.get("active", [])





def get_schedule_guidance(date_str: str) -> str:

    """返回给日程生成器的特殊事件提示。"""

    ev = load_events()

    lines = []

    for e in ev.get("active", []):

        line = _schedule_guidance_line(e, date_str)

        if line:

            lines.append(line)

        rhythm = _schedule_rhythm_hint(e, date_str)

        if rhythm:

            lines.append(rhythm)

    return "；".join(lines)


def _schedule_rhythm_hint(e: dict, date_str: str) -> str:

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})

    if t == "appointment":

        if phase == "anticipation":

            excitement = data.get("excitement", "medium")

            if excitement == "high":

                return "今天只是因为快到约好的日子而有点开心和期待；这种期待只能轻微带动作息，不能盖过今天本来的生活主线。"

            return "今天虽然还没真正出门，但心里会轻轻记着这件事；日程可以带一点准备感，但不要写成整天都在等人或守着门口。"

        if phase == "aftermath":

            return "今天更像玩完回来后的回味日，节奏可以稍微松一点，别再安排第二条同样强的主线。"

    elif t == "discovery":

        if phase in ("fresh", "obsessed"):

            return (
                "这个新发现只是最近会惦记的长期兴趣，不是今天已经安排好的行动，"
                "更不能据此生成忙碌、出门或学习时段。日程仍以真实锚点为准；"
                "若今天本来就有空闲，可以轻微带出一点回味感。"
            )

    elif t == "homework_crunch":

        if phase == "building":

            return "今天要有一点任务在心里的感觉，但不是整天都埋头苦做；晚些时候可以更容易被作业牵住。"

        if phase == "crunch":

            return "今天的主节奏会被作业压住，晚上学习时段要明显变重，闲聊和外出感都要收一点。"

        if phase == "relief":

            return "今天是任务刚松下来的感觉，节奏可以比前两天轻一点，像终于喘了口气。"

    elif t == "package_waiting":

        if phase == "ordered":

            return "今天会一直惦记快递，别安排太长时间离家太远；空闲时更容易分心去想它。"

        if phase == "arrived":

            return "今天快递到了，节奏会被这份开心打断一下，可以留出拆开、摆弄、回味的小段落。"

    elif t == "friend_conflict":

        if phase == "sulky":

            return "今天心里有点小别扭，整体节奏不用大改，但空闲时会更容易发呆、在意、想找人说一句。"

        if phase == "making_up":

            return "今天像刚和好后的松气状态，节奏可以慢慢放松下来。"

    elif t == "holiday_countdown":

        if phase == "countdown":

            return "今天会带一点临近节日的期待感，整体更轻快，但不要夸张到整天都只围着节日转。"

        if phase == "event_day":

            return "今天就是节日，整体气氛可以比平时更轻松、更开心一点。"

    elif t == "illness":

        if phase == "onset":

            return "今天开始有点不舒服，节奏要收一点，别再安排太耗精力的长时外出。"

        if phase == "peak":

            return "今天的作息要明显让位给身体状态，休息和养病优先，其它事都只能往后让。"

        if phase == "recovery":

            return "今天是在慢慢恢复，已经比最难受的时候好，但还不适合完全回到精力满格的节奏。"

    return ""


def _add_route_bonus(base: dict, **kwargs) -> dict:

    route_bonus = dict(base.get("route_bonus", {}))

    for route, bonus in kwargs.items():

        route_bonus[route] = route_bonus.get(route, 0.0) + float(bonus)

    base["route_bonus"] = route_bonus

    return base


def get_proactive_bias(date_str: str, now: datetime | None = None) -> dict:

    if now is None:

        now = datetime.now()

    bias = {

        "urge_bonus": 0.0,

        "poisson_bonus": 0.0,

        "stage0_interval_scale": 1.0,

        "recent_chat_grace_sec": 0,

        "route_bonus": {"chat": 0.0, "music": 0.0, "news": 0.0},

        "summary": [],

    }

    for e in load_events().get("active", []):

        t = e.get("type", "")

        phase = e.get("phase", "")

        data = e.get("data", {})

        if t == "appointment":

            if phase == "anticipation":

                # Future appointments are offered through the one-time disclosure
                # channel, never through recurring urge or route bias.
                pass

            elif phase == "aftermath":

                bias["urge_bonus"] += 0.15

                _add_route_bonus(bias, chat=0.25)

                bias["summary"].append("还在回味前一阵子的出门")

        elif t == "discovery":

            category = data.get("category", "")

            if phase == "fresh":

                bias["urge_bonus"] += 0.35

                bias["poisson_bonus"] += 0.05

                bias["recent_chat_grace_sec"] = max(bias["recent_chat_grace_sec"], 12 * 60)

                if category == "music":

                    _add_route_bonus(bias, music=0.95, chat=0.15)

                else:

                    _add_route_bonus(bias, chat=0.6)

                bias["summary"].append("刚发现了想分享的新东西")

            elif phase == "obsessed":

                bias["urge_bonus"] += 0.25

                if category == "music":

                    _add_route_bonus(bias, music=0.65, chat=0.2)

                else:

                    _add_route_bonus(bias, chat=0.45)

                bias["summary"].append("最近一直惦记着某个新发现")

            elif phase == "cooling":

                if category == "music":

                    _add_route_bonus(bias, music=0.25)

        elif t == "homework_crunch":

            if phase == "building":

                bias["urge_bonus"] -= 0.10

                _add_route_bonus(bias, chat=0.15, news=-0.1)

                bias["summary"].append("心里挂着还没做完的任务")

            elif phase == "crunch":

                bias["urge_bonus"] -= 0.45

                bias["stage0_interval_scale"] = max(bias["stage0_interval_scale"], 1.15)

                _add_route_bonus(bias, chat=0.05, music=-0.35, news=-0.35)

                bias["summary"].append("今天被作业压着，有空也更像忙里偷闲说一句")

            elif phase == "relief":

                bias["urge_bonus"] += 0.20

                _add_route_bonus(bias, chat=0.25)

        elif t == "package_waiting":

            if phase == "ordered":
                phase_since = _parse_iso_maybe(e.get("phase_since"))
                age = now - phase_since if phase_since else timedelta(0)
                if age < timedelta(hours=12):
                    bias["urge_bonus"] += 0.30
                    bias["poisson_bonus"] += 0.04
                    bias["stage0_interval_scale"] = min(bias["stage0_interval_scale"], 0.85)
                    bias["recent_chat_grace_sec"] = max(bias["recent_chat_grace_sec"], 12 * 60)
                    _add_route_bonus(bias, chat=0.7, news=-0.1)
                    bias["summary"].append("刚买了东西，偶尔惦记着快递")
                elif age < timedelta(hours=36):
                    bias["urge_bonus"] += 0.10
                    _add_route_bonus(bias, chat=0.2)
                    bias["summary"].append("偶尔想起还在路上的快递")

            elif phase == "arrived":
                phase_since = _parse_iso_maybe(e.get("phase_since"))
                age = now - phase_since if phase_since else timedelta(0)
                if age < PACKAGE_ARRIVAL_BURST:
                    bias["urge_bonus"] += 0.65
                    bias["poisson_bonus"] += 0.12
                    bias["stage0_interval_scale"] = min(bias["stage0_interval_scale"], 0.72)
                    bias["recent_chat_grace_sec"] = max(bias["recent_chat_grace_sec"], 25 * 60)
                    _add_route_bonus(bias, chat=1.0, music=-0.1, news=-0.2)
                    bias["summary"].append("快递刚到，分享欲很强")

        elif t == "friend_conflict":

            if phase == "sulky":

                bias["urge_bonus"] += 0.22

                _add_route_bonus(bias, chat=0.55, music=-0.15, news=-0.2)

                bias["summary"].append("心里有点小别扭，想找人说一句")

            elif phase == "making_up":

                bias["urge_bonus"] += 0.12

                _add_route_bonus(bias, chat=0.25)

        elif t == "holiday_countdown":

            if phase == "countdown":

                bias["urge_bonus"] += 0.12

                _add_route_bonus(bias, chat=0.2, news=0.05)

                bias["summary"].append("最近有点节日前的期待")

            elif phase == "event_day":

                bias["urge_bonus"] += 0.25

                bias["poisson_bonus"] += 0.04

                _add_route_bonus(bias, chat=0.35, news=0.1)

        elif t == "illness":

            if phase == "onset":

                bias["urge_bonus"] -= 0.35

                _add_route_bonus(bias, chat=-0.1, music=-0.25, news=-0.25)

                bias["summary"].append("身体有点不舒服，主动劲头低")

            elif phase == "peak":

                bias["urge_bonus"] -= 0.85

                bias["stage0_interval_scale"] = max(bias["stage0_interval_scale"], 1.35)

                _add_route_bonus(bias, chat=-0.25, music=-0.7, news=-0.8)

                bias["summary"].append("今天身体状态最优先，不太想主动冒出来")

            elif phase == "recovery":

                bias["urge_bonus"] -= 0.25

                _add_route_bonus(bias, chat=-0.05, music=-0.15, news=-0.2)

                bias["summary"].append("还在恢复，精力没完全回来")

    bias["urge_bonus"] = max(-1.2, min(1.2, bias["urge_bonus"]))

    bias["poisson_bonus"] = max(-0.15, min(0.2, bias["poisson_bonus"]))

    bias["stage0_interval_scale"] = max(0.65, min(1.4, bias["stage0_interval_scale"]))

    bias["summary"] = "；".join(bias["summary"][:3])

    return bias





def store_event_llm_line(event_id: str, line: str):

    """把 LLM 生成的事件行存进事件 data.llm_line（供注入时优先使用）。"""

    today = datetime.now().strftime("%Y-%m-%d")

    ev = load_events()

    for e in ev.get("active", []):

        if e.get("id") == event_id:

            e.setdefault("data", {})["llm_line"] = line

            e["data"]["llm_date"] = today

            save_events(ev)

            return

    for e in ev.get("completed", []):

        if e.get("id") == event_id:

            e.setdefault("data", {})["llm_line"] = line

            e["data"]["llm_date"] = today

            save_events(ev)

            return





# ── 注入上下文 ──────────────────────────────────────

def build_event_line_prompt(e: dict, fallback_line: str) -> str | None:

    """给 LLM 生成小狗口吻事件描述行的提示词。

    返回 None 表示不需要生成；返回字符串传给 LLM 生成。

    """

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})



    if t == "appointment":

        friend = data.get("friend", "朋友")

        activity = data.get("activity", "出去玩")

        if phase == "anticipation":

            return (f"你和一个朋友约好了要去{activity}。用小狗口吻跟主人说这件事——"

                    f"像憋不住想分享的样子，短句，热情自然。\n"

                    f"事实：和{friend}约好了要去{activity}。")

        elif phase == "event_day":

            return (f"你今天和朋友约好{activity}，现在正在外面。用小狗口吻随口提一句——"

                    f"像在跟主人汇报今天干嘛了，短句自然。\n"

                    f"事实：今天和{friend}{activity}。")

        elif phase.startswith("event_day_"):

            n = phase.split("_")[-1]

            return (f"你正在外面旅游第{n}天。用小狗口吻随口说一句今天在干嘛——"

                    f"短句，自然，像发朋友圈。\n"

                    f"事实：和{friend}出行第{n}天。")

        elif phase == "aftermath":

            return (f"你昨天和朋友{activity}玩完回来了。用小狗口吻回味一句——"

                    f"像事后满足地嘀咕，短句。\n"

                    f"事实：昨天和{friend}{activity}，很开心。")



    elif t == "discovery":

        name = data.get("name", "")

        excitement = data.get("excitement", "medium")

        mood_hint = {"high": "超级兴奋想安利", "medium": "觉得真不错", "low": "还挺喜欢的"}.get(excitement, "挺喜欢")

        if phase == "fresh":

            return (f"你最近发现了一个有趣的新东西。用小狗口吻跟主人分享——{mood_hint}，短句自然。\n"

                    f"事实：最近发现了{name}。")

        elif phase == "obsessed":

            return (f"你最近对一个东西特别上心，偶尔会想起它。它只是你的长期兴趣，不代表此刻正在做、"
                    f"也不代表今天已经安排要去做。用小狗口吻随口提一句——{mood_hint}，短句。\n"

                    f"事实：最近对{name}特别上心。")

        elif phase == "cooling":

            return (f"你前阵子喜欢一个东西，现在热情退了一点但还挺喜欢的。用小狗口吻提一句。\n"

                    f"事实：之前喜欢{name}，现在还在看/听。")



    elif t == "homework_crunch":

        subject = data.get("subject", "作业")

        if phase == "building":

            return (f"你最近作业有点多起来了。用小狗口吻跟主人嘀咕一句——像随口抱怨但不是真的烦恼，短句。\n"

                    f"事实：最近{subject}作业有点多。")

        elif phase == "crunch":

            return (f"你今天作业堆了一堆，正在赶。用小狗口吻表达着急——但不是催主人，是自己着急，短句。\n"

                    f"事实：今天{subject}作业堆了一堆。")

        elif phase == "relief":

            return (f"你昨天作业终于做完了！用小狗口吻松口气——短句，轻松。\n"

                    f"事实：{subject}作业做完了。")



    elif t == "package_waiting":

        item = data.get("item", "快递")

        if phase == "ordered":

            return (f"你在网上买了个东西还没到。用小狗口吻跟主人说——期待、着急，短句。\n"

                    f"事实：买了{item}，还没到。")

        elif phase == "arrived":

            return (f"你买的东西今天到了！用小狗口吻超开心地告诉主人——短句。\n"

                    f"事实：{item}今天到了。")



    elif t == "friend_conflict":

        friend = data.get("friend", "朋友")

        if phase == "sulky":

            return (f"今天一个朋友做了件让你有点郁闷的小事。用小狗口吻跟主人说——"

                    f"像小孩告状但不是真的生气，闷闷的又有点可爱，短句。\n"

                    f"事实：今天{friend}做了件让你有点郁闷的事。")

        elif phase == "making_up":

            return (f"你和朋友的小摩擦刚化解了。用小狗口吻松口气——短句。\n"

                    f"事实：和{friend}和好了。")



    elif t == "holiday_countdown":

        holiday = data.get("holiday", "节日")

        if phase == "countdown":

            return (f"快到某个节日了。用小狗口吻期待地提一句——短句自然。\n"

                    f"事实：快到{holiday}了。")

        elif phase == "event_day":

            return (f"今天就是某个节日！用小狗口吻开心地提一句——短句。\n"

                    f"事实：今天是{holiday}。")



    elif t == "illness":

        symptom = data.get("symptom", "不舒服")

        illness = data.get("illness_type", "感冒")

        severity = data.get("severity", "mild")

        if phase in ("onset", "peak"):

            return (f"你生病了。用小狗口吻跟主人说——{severity}程度，短句自然，不夸张。\n"

                    f"事实：{illness}，{symptom}。")

        elif phase == "recovery":

            return (f"你之前生病，现在好多了。用小狗口吻告诉主人——短句。\n"

                    f"事实：{illness}好多了。")



    return None





def _consume_llm_inject_budget(data: dict, now: datetime, *, is_completed: bool, phase_since: str | None) -> tuple[bool, bool]:

    dirty = False

    meta = data.get("_llm_inject_meta")

    if not isinstance(meta, dict):

        meta = {}

        data["_llm_inject_meta"] = meta

        dirty = True

    today = now.strftime("%Y-%m-%d")

    if meta.get("date") != today:

        meta["date"] = today

        meta["count"] = 0

        meta.pop("last_inject_at", None)

        dirty = True

    phase_dt = _parse_iso_maybe(phase_since)

    if is_completed and phase_dt and now - phase_dt > LLM_LINE_COMPLETED_TTL:

        if data.pop("llm_line", None) is not None:

            dirty = True

        if data.pop("llm_date", None) is not None:

            dirty = True

        if data.pop("_llm_inject_meta", None) is not None:

            dirty = True

        return False, dirty

    count = int(meta.get("count", 0) or 0)

    limit = LLM_LINE_COMPLETED_MAX_PER_DAY if is_completed else LLM_LINE_ACTIVE_MAX_PER_DAY

    if count >= limit:

        return False, dirty

    cooldown = LLM_LINE_COMPLETED_COOLDOWN if is_completed else LLM_LINE_ACTIVE_COOLDOWN

    last_inject = _parse_iso_maybe(meta.get("last_inject_at"))

    if last_inject and now - last_inject < cooldown:

        return False, dirty

    meta["date"] = today

    meta["count"] = count + 1

    meta["last_inject_at"] = now.isoformat(timespec="seconds")

    return True, True


def _consume_event_context_budget(data: dict, now: datetime, phase_since: str | None) -> tuple[bool, bool]:
    """Throttle persistent event context without removing the event itself."""
    dirty = False
    meta = data.get("_event_context_meta")
    if not isinstance(meta, dict):
        meta = {}
        data["_event_context_meta"] = meta
        dirty = True

    today = now.strftime("%Y-%m-%d")
    if meta.get("date") != today:
        meta["date"] = today
        meta["count"] = 0
        meta.pop("last_inject_at", None)
        dirty = True

    phase_dt = _parse_iso_maybe(phase_since)
    if phase_dt and now - phase_dt < timedelta(minutes=1):
        return False, dirty

    count = int(meta.get("count", 0) or 0)
    if count >= EVENT_CONTEXT_ACTIVE_MAX_PER_DAY:
        return False, dirty

    last_inject = _parse_iso_maybe(meta.get("last_inject_at"))
    if last_inject and now - last_inject < EVENT_CONTEXT_ACTIVE_COOLDOWN:
        return False, dirty

    meta["count"] = count + 1
    meta["last_inject_at"] = now.isoformat(timespec="seconds")
    return True, True




def _event_inject_line_impl(
    e: dict,
    date_str: str,
    now: datetime,
    *,
    is_completed: bool = False,
    reveal_appointment_details: bool = False,
) -> tuple[str, bool]:

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})

    dirty = False

    if t == "appointment" and phase == "anticipation":
        if reveal_appointment_details:
            return _appointment_question_context(e, date_str), dirty
        return "", dirty

    package_context_allowed = True
    if t == "package_waiting" and not is_completed:
        package_context_allowed, budget_dirty = _consume_event_context_budget(
            data, now, e.get("phase_since")
        )
        dirty = dirty or budget_dirty
        if not package_context_allowed:
            return "", dirty



    # Throttle same-day LLM event lines so they do not dominate every round.

    # An ordered-phase sentence must not survive into arrived or settled.
    llm_line = data.get("llm_line", "") if not (t == "package_waiting" and phase != "ordered") else ""

    if llm_line:

        llm_date = data.get("llm_date", "")

        today = now.strftime("%Y-%m-%d")

        if llm_date == today:

            if t == "package_waiting" and not is_completed:
                allow_llm_line, consume_dirty = package_context_allowed, False
            else:
                allow_llm_line, consume_dirty = _consume_llm_inject_budget(

                    data,

                    now,

                    is_completed=is_completed,

                    phase_since=e.get("phase_since"),

                )

            dirty = dirty or consume_dirty

            if allow_llm_line:

                return llm_line, dirty

        else:

            if data.pop("llm_line", None) is not None:

                dirty = True

            if data.pop("llm_date", None) is not None:

                dirty = True

            if data.pop("_llm_inject_meta", None) is not None:

                dirty = True

    fallback_event = dict(e)

    fallback_data = dict(data)

    fallback_data.pop("llm_line", None)

    fallback_data.pop("llm_date", None)

    fallback_data.pop("_llm_inject_meta", None)

    fallback_event["data"] = fallback_data

    return _event_inject_line(fallback_event, date_str, now), dirty



def get_inject_context(
    date_str: str,
    now: datetime,
    *,
    reveal_appointment_details: bool = False,
) -> str:

    """Build transient event context for the inject block without forcing a fixed line."""

    ev = load_events()

    lines = []

    dirty = False

    for e in ev["active"]:

        line, line_dirty = _event_inject_line_impl(
            e,
            date_str,
            now,
            is_completed=False,
            reveal_appointment_details=reveal_appointment_details,
        )

        dirty = dirty or line_dirty

        if line:

            if line not in lines:
                lines.append(line)

    for e in ev["completed"]:

        line, line_dirty = _event_inject_line_impl(
            e,
            date_str,
            now,
            is_completed=True,
            reveal_appointment_details=reveal_appointment_details,
        )

        dirty = dirty or line_dirty

        if line:

            if line not in lines:
                lines.append(line)

    if dirty:

        save_events(ev)

    return "\uFF1B".join(lines) if lines else ""




def _schedule_guidance_line(e: dict, date_str: str) -> str:

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})

    fake_now = datetime.strptime(date_str, "%Y-%m-%d")



    if t == "appointment":

        friend = data.get("friend", "朋友")

        activity = data.get("activity", "出去玩")

        event_date = data.get("event_date", "")

        multi_day_end = data.get("multi_day_end")

        if phase == "event_day" and event_date == date_str:

            return f"今天和{friend}{activity}，整天主线要围绕这件事展开，不要再安排互相冲突的主线。"

        if phase.startswith("event_day_") and multi_day_end and event_date <= date_str <= multi_day_end:

            n = phase.split("_")[-1]

            return f"今天是和{friend}{activity}的第{n}天，整天主线要延续这个跨天事件，不要跳出这个状态。"

        if phase == "anticipation":

            try:

                days_left = (datetime.strptime(event_date, "%Y-%m-%d") - datetime.strptime(date_str, "%Y-%m-%d")).days

            except Exception:

                days_left = 1

            if days_left <= 0:

                return ""

            return (
                f"你{'明天' if days_left == 1 else f'{days_left}天后'}和{friend}{activity}，"
                "这件事今天只能作为轻背景心情或准备感，不能变成整天守门等人、等谁回家或围着别人打转。"
                )

        return ""



    if t == "package_waiting" and phase == "ordered":
        item = data.get("item", "快递")
        return (
            f"小狗在等{item}，今天只把这件事当作轻微的期待背景，最多自然出现一两次，"
            "不要让它占满整天，也不要每个时间段都重复。"
        )

    if t in {"illness", "homework_crunch", "discovery", "friend_conflict"}:

        return _event_inject_line(e, date_str, fake_now)



    return ""





def _event_inject_line(e: dict, date_str: str, now: datetime) -> str:

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})



    # LLM 生成过 → 优先用（带时效：每天换一次，新鲜感）

    llm_line = data.get("llm_line", "")

    if llm_line:

        llm_date = data.get("llm_date", "")

        today = now.strftime("%Y-%m-%d")

        if llm_date == today:

            return llm_line

        # 跨天了——旧的 LLM 行清除，下次 _build_inject 重新生成

        data.pop("llm_line", None)

        data.pop("llm_date", None)



    if t == "appointment":

        friend = data.get("friend", "朋友")

        activity = data.get("activity", "出去玩")

        event_date = data.get("event_date", "")

        if phase == "anticipation":

            try:

                days_left = (datetime.strptime(event_date, "%Y-%m-%d") - datetime.strptime(date_str, "%Y-%m-%d")).days

            except Exception:

                days_left = 3

            if days_left <= 0:

                return ""

            eagerness = data.get("excitement", "medium")

            if eagerness == "high":

                return f"你记得{'明天' if days_left==1 else f'{days_left}天后'}要和{friend}{activity}，想起来会开心一下"

            elif eagerness == "low":

                return f"你记着{'明天' if days_left==1 else f'{days_left}天后'}要和{friend}{activity}"

            else:

                return f"你记得{'明天' if days_left==1 else f'{days_left}天后'}要和{friend}{activity}，心里有一点期待"

        elif phase == "event_day":

            return f"今天你和{friend}{activity}，心情很不错"

        elif phase.startswith("event_day_"):

            n = phase.split("_")[-1]

            return f"今天是和{friend}出行的第{n}天，在外面玩呢"

        elif phase == "aftermath":

            return f"昨天和{friend}{activity}，玩得很开心，偶尔还会回味一下"

        return ""



    elif t == "discovery":

        name = data.get("name", "")

        if not name:

            return ""

        excitement = data.get("excitement", "medium")

        if phase == "fresh":

            mood = {"high": "心里美滋滋的超想跟人安利", "medium": "觉得真不错", "low": "还挺喜欢的"}.get(excitement, "挺喜欢的")

            return f"你最近发现了{name}，{mood}——想到就心情好"

        elif phase == "obsessed":

            return f"你最近对{name}特别上心，偶尔想起会有点高兴；这是长期兴趣，不是此刻正在做的事"

        elif phase == "cooling":

            return f"你最近有在看/听{name}，还挺喜欢的"

        return ""



    elif t == "homework_crunch":

        subject = data.get("subject", "作业")

        if phase == "building":

            return f"最近{subject}作业有点多，想到有点头疼"

        elif phase == "crunch":

            return f"今天{subject}作业堆了一堆，有点着急赶不完"

        elif phase == "relief":

            return f"昨天作业终于做完了，今天轻松多了"

        return ""



    elif t == "package_waiting":

        item = data.get("item", "快递")

        if phase == "ordered":

            return f"你网上买了{item}，还没到想到就有点小期待"

        elif phase == "arrived":

            return f"你买的{item}今天到了！！超开心"

        return ""



    elif t == "friend_conflict":

        friend = data.get("friend", "朋友")

        if phase == "sulky":

            return f"今天{friend}他…做了件让你有点郁闷的事，心里不太得劲，想找人说一说又觉得是小事（心里闷着，不是特别低落，就是有点在意）"

        elif phase == "making_up":

            return f"你和{friend}的小摩擦刚化解了，心里松了口气"

        elif phase == "resolved":

            return ""

        return ""



    elif t == "holiday_countdown":

        holiday = data.get("holiday", "节日")

        holiday_date = data.get("holiday_date", "")

        if phase == "countdown":

            try:

                days_left = (datetime.strptime(holiday_date, "%Y-%m-%d") - datetime.strptime(date_str, "%Y-%m-%d")).days

            except Exception:

                days_left = 3

            return f"再过{days_left}天就是{holiday}了，心里有点期待"

        elif phase == "event_day":

            return f"今天是{holiday}，心情不错"

        elif phase == "aftermath":

            return ""

        return ""



    elif t == "illness":

        symptom = data.get("symptom", "不舒服")

        illness = data.get("illness_type", "感冒")

        severity = data.get("severity", "mild")

        if phase == "onset":

            return f"你今天下午开始感觉有点{symptom}，但不严重，还能撑着"

        elif phase == "peak":

            if severity == "severe":

                return f"你{illness}了，{symptom}，很难受下午去了一趟医院，人蔫蔫的"

            elif severity == "moderate":

                return f"你{illness}了，{symptom}，有点难受在家养病"

            else:

                return f"你{illness}了，{symptom}，轻微不舒服在家休息"

        elif phase == "recovery":

            return f"你昨天{illness}，今天好多了还有点没力气"

        return ""



    return ""





# ── slot 修改 ──────────────────────────────────────

def get_slot_mods(date_str: str) -> list:

    """返回今天需要叠加/替换的 slot 列表（供 life_engine.apply_slot_mods 使用）。"""

    ev = load_events()

    mods = []

    for e in ev["active"]:

        mods.extend(_event_slot_mods(e, date_str))

    return mods





def _random_outing_slots(friend: str, activity: str) -> list:

    """生成外出 slot，时长加权随机，前后半小时浮动。"""

    roll = random.random()

    # 13:00 基准，±30min

    base_start = 13 * 60

    start_offset = random.randint(-30, 30)

    start = base_start + start_offset



    if roll < 0.60:

        # 半天 4h

        end = start + 4 * 60 + random.randint(-30, 30)

    elif roll < 0.90:

        # 大半天 6h

        end = start + 6 * 60 + random.randint(-30, 30)

    else:

        # 全天 09:00-22:00

        start = 9 * 60 + random.randint(-30, 30)

        end = 22 * 60 + random.randint(-30, 30)



    if end > 24 * 60:

        end = 24 * 60

    if start < 0:

        start = 0

    if end <= start:

        end = start + 120



    label = f"和{friend}{activity}"

    return [

        {"start": start, "end": end, "activity": label, "kind": "out",

         "mood": "开心", "replace_overlap": True},

    ]





def _tourism_slots(friend: str, day_n: int) -> list:

    """旅游日程：拆成多段，穿插吃饭/休息空隙，不连续 24h out。



    生成 3 段 out slot + 中间穿插 idle 空隙：

    - 上午外出 09:00-12:00

    - 午饭/休息 12:00-13:30 (idle，不覆盖)

    - 下午外出 13:30-18:00

    - 晚饭/休息 18:00-19:30 (idle，不覆盖)

    - 晚上外出 19:30-22:00



    每段时间 ±20min 浮动，让每天看起来不完全一样。

    """

    rng = random

    day_label = f"和{friend}旅游第{day_n}天" if day_n > 1 else f"和{friend}外出旅游中"



    morning_end = 12 * 60 + rng.randint(-20, 20)

    afternoon_start = 13 * 60 + 30 + rng.randint(-20, 20)

    afternoon_end = 18 * 60 + rng.randint(-20, 20)

    evening_start = 19 * 60 + 30 + rng.randint(-20, 20)

    evening_end = min(22 * 60 + rng.randint(-20, 20), 24 * 60)



    # 防越界

    if morning_end > afternoon_start:

        morning_end = afternoon_start - 30

    if afternoon_end > evening_start:

        afternoon_end = evening_start - 30



    return [

        {"start": 9 * 60, "end": morning_end,

         "activity": day_label, "kind": "out", "mood": "开心", "replace_overlap": True},

        {"start": morning_end, "end": afternoon_start,

         "activity": "旅游间隙吃饭休息", "kind": "idle", "mood": "惬意", "replace_overlap": False},

        {"start": afternoon_start, "end": afternoon_end,

         "activity": day_label, "kind": "out", "mood": "开心", "replace_overlap": True},

        {"start": afternoon_end, "end": evening_start,

         "activity": "旅游间隙吃饭休息", "kind": "idle", "mood": "惬意", "replace_overlap": False},

        {"start": evening_start, "end": evening_end,

         "activity": day_label, "kind": "out", "mood": "开心", "replace_overlap": True},

    ]





def _event_slot_mods(e: dict, date_str: str) -> list:

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})



    if t == "appointment":

        friend = data.get("friend", "朋友")

        activity = data.get("activity", "出去玩")

        event_date = data.get("event_date", "")

        multi_day_end = data.get("multi_day_end")



        if phase == "event_day" and event_date == date_str:

            # 旅游：拆段穿插吃饭/休息空隙，不连续 24h out

            if activity == "去外地旅游":

                return _tourism_slots(friend, 1)

            return _random_outing_slots(friend, activity)



        elif phase.startswith("event_day_") and multi_day_end:

            if event_date <= date_str <= multi_day_end:

                n = int(phase.split("_")[-1])

                return _tourism_slots(friend, n)



    elif t == "discovery":

        # Discovery describes an enduring preference, not an appointment or an
        # observable current action.  Turning it into a schedule slot used to
        # fabricate a busy fact (and then a QQ "going to ..." announcement).
        # Keep the event available to mood/proactive reasoning, but never let
        # it assert that the dog is currently doing it.
        return []



    elif t == "homework_crunch":

        if phase == "crunch":

            # 19:00-22:30，中间留 15min 空隙

            return [

                {"start": "19:00", "end": "20:30", "activity": f"赶{data.get('subject','作业')}作业",

                 "kind": "study", "mood": "紧张", "replace_overlap": True},

                {"start": "20:45", "end": "22:00", "activity": f"继续赶{data.get('subject','作业')}作业",

                 "kind": "study", "mood": "紧张", "replace_overlap": True},

                {"start": "22:15", "end": "22:30", "activity": f"最后收尾{data.get('subject','作业')}",

                 "kind": "idle", "mood": "放松", "replace_overlap": True},

            ]

        return []



    elif t == "illness":

        severity = data.get("severity", "mild")

        illness = data.get("illness_type", "感冒")

        if phase == "peak":

            if severity == "severe":

                return [{"start": "09:00", "end": "12:00", "activity": "去医院看病", "kind": "out", "mood": "不舒服", "replace_overlap": True},

                        {"start": "13:00", "end": "17:00", "activity": f"{illness}在家卧床休息", "kind": "nap", "mood": "蔫蔫的", "replace_overlap": True}]

            elif severity == "moderate":

                return [{"start": "14:00", "end": "17:30", "activity": f"{illness}在家养病、吃药", "kind": "idle", "mood": "蔫蔫的", "replace_overlap": True}]

            else:

                return [{"start": "14:00", "end": "17:30", "activity": f"{illness}在家养病、休息", "kind": "idle", "mood": "蔫蔫的", "replace_overlap": True}]

        return []



    return []





# ── 阶段推进 ────────────────────────────────────────

def tick_phases(now: datetime) -> list:

    ev = load_events()

    changed = False

    logs = []

    new_active = []

    for e in ev["active"]:

        if e.get("type") == "package_waiting" and e.get("phase") == "arrived":
            phase_since = _parse_iso_maybe(e.get("phase_since"))
            if phase_since:
                expected_until = phase_since + PACKAGE_ARRIVAL_BURST
                if now >= expected_until:
                    e["phase"] = "settled"
                    e["phase_since"] = _now_iso()
                    e["phase_until"] = (now + PACKAGE_SETTLED_TTL).isoformat(timespec="seconds")
                    data = e.setdefault("data", {})
                    data.pop("llm_line", None)
                    data.pop("llm_date", None)
                    data.pop("_llm_inject_meta", None)
                    changed = True
                    logs.append("快递事件进入收束期")
                else:
                    expected_text = expected_until.isoformat(timespec="seconds")
                    if e.get("phase_until") != expected_text:
                        e["phase_until"] = expected_text
                        changed = True

        until_str = e.get("phase_until")

        if until_str is None:

            new_active.append(e)

            continue

        try:

            until = _dt(until_str)

        except Exception:

            new_active.append(e)

            continue

        if now < until:

            new_active.append(e)

            continue

        next_phase, next_until, log = _advance_phase(e, now)

        changed = True

        if log:

            logs.append(log)

        if next_phase is None:

            e["phase"] = "done"

            ev["completed"].append(e)

        else:

            e["phase"] = next_phase

            e["phase_since"] = _now_iso()

            e["phase_until"] = next_until

            new_active.append(e)



    cutoff = (now - timedelta(days=3)).isoformat(timespec="seconds")

    ev["completed"] = [c for c in ev["completed"] if c.get("phase_since", "9999") > cutoff]

    ev["active"] = new_active

    if changed:

        save_events(ev)

    return logs





def _advance_phase(e: dict, now: datetime):

    t = e.get("type", "")

    phase = e.get("phase", "")

    data = e.get("data", {})



    if t == "appointment":

        friend = data.get("friend", "朋友")

        activity = data.get("activity", "出去玩")

        event_date = data.get("event_date", "")

        multi_day_end = data.get("multi_day_end")

        if phase == "anticipation":

            # Keep the appointment in its real event-day phase until midnight.
            # The previous start timestamp was already expired when this phase
            # was entered, so the next tick immediately rewrote it as yesterday.
            return "event_day", _event_day_end(event_date), None

        elif phase == "event_day":

            if multi_day_end and multi_day_end > event_date:

                day2 = (datetime.strptime(event_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

                return "event_day_2", _event_day_end(day2), None

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "aftermath", after.isoformat(timespec="seconds"), f"和{friend}{activity}玩完回来了"

        elif phase.startswith("event_day_"):

            n = int(phase.split("_")[-1])

            next_date = (now.date() + timedelta(days=1)).strftime("%Y-%m-%d")

            if multi_day_end and next_date <= multi_day_end:

                return f"event_day_{n+1}", _event_day_end(next_date), None

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "aftermath", after.isoformat(timespec="seconds"), f"和{friend}出行结束回来了"

        elif phase == "aftermath":

            return None, None, None



    elif t == "discovery":

        if phase == "fresh":

            until = (now + timedelta(hours=random.randint(18, 48))).isoformat(timespec="seconds")

            return "obsessed", until, None

        elif phase == "obsessed":

            until = (now + timedelta(hours=random.randint(12, 24))).isoformat(timespec="seconds")

            return "cooling", until, None

        elif phase == "cooling":

            return None, None, None



    elif t == "homework_crunch":

        if phase == "building":

            until = (now + timedelta(hours=random.randint(12, 36))).isoformat(timespec="seconds")

            return "crunch", until, None

        elif phase == "crunch":

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "relief", after.isoformat(timespec="seconds"), "作业终于做完了"

        elif phase == "relief":

            return None, None, None



    elif t == "package_waiting":

        if phase == "ordered":

            # 下单后 2-4 天到

            wait_hours = random.randint(48, 96)

            after = (now + timedelta(hours=wait_hours)).isoformat(timespec="seconds")

            return "arrived", after, None

        elif phase == "arrived":
            return "settled", (now + PACKAGE_SETTLED_TTL).isoformat(timespec="seconds"), "快递兴奋期结束"

        elif phase == "settled":

            return None, None, None



    elif t == "friend_conflict":

        if phase == "sulky":

            until = (now + timedelta(hours=random.randint(4, 12))).isoformat(timespec="seconds")

            return "making_up", until, None

        elif phase == "making_up":

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "resolved", after.isoformat(timespec="seconds"), "和朋友和好了"

        elif phase == "resolved":

            return None, None, None



    elif t == "holiday_countdown":

        if phase == "countdown":

            holiday_date = data.get("holiday_date", "")

            return "event_day", _event_day_start(holiday_date), None

        elif phase == "event_day":

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "aftermath", after.isoformat(timespec="seconds"), None

        elif phase == "aftermath":

            return None, None, None



    elif t == "illness":

        if phase == "onset":

            hours = random.randint(3, 10)

            until = (now + timedelta(hours=hours)).isoformat(timespec="seconds")

            return "peak", until, f"生病了（{data.get('illness_type','感冒')}）"

        elif phase == "peak":

            after = (now + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)

            return "recovery", after.isoformat(timespec="seconds"), "开始恢复了"

        elif phase == "recovery":

            return None, None, None



    return None, None, None





def _event_day_start(date_str: str) -> str:

    try:

        dt = datetime.strptime(date_str, "%Y-%m-%d")

        return dt.replace(hour=0, minute=1).isoformat(timespec="seconds")

    except Exception:

        return _now_iso()


def _event_day_end(date_str: str) -> str:
    """Return the first moment after the local event day."""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)
        return dt.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(
            timespec="seconds"
        )
    except Exception:
        return _now_iso()





# ── 随机生成新事件 ──────────────────────────────────

def has_upcoming_appointment(date_str: str, within_days: int = 7) -> bool:
    """Return whether the special-event store already owns a future appointment."""

    try:
        today = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return False
    for event in load_events().get("active", []):
        if event.get("type") != "appointment":
            continue
        event_date = str(event.get("data", {}).get("event_date", "") or "")
        try:
            days_left = (datetime.strptime(event_date, "%Y-%m-%d") - today).days
        except ValueError:
            continue
        if 0 <= days_left <= within_days:
            return True
    return False


def spawn_random_event(
    rng: random.Random,
    date_str: str,
    is_weekday: bool = True,
    *,
    allow_appointment: bool = True,
):

    ev = load_events()

    active = ev["active"]

    if len(active) >= 2:

        return

    types_active = {e["type"] for e in active}



    rolls = [

        (
            "appointment",
            0.20,
            lambda: allow_appointment
            and "appointment" not in types_active
            and "illness" not in types_active,
        ),

        ("discovery",        0.15, lambda: True),

        ("homework_crunch",  0.15, lambda: is_weekday),

        ("package_waiting",  0.10, lambda: "package_waiting" not in types_active),

        ("friend_conflict",  0.05, lambda: "friend_conflict" not in types_active),

        ("holiday_countdown", 0.0, lambda: False),

        ("illness",          0.03, lambda: "illness" not in types_active),

    ]

    for etype, prob, cond in rolls:

        if not cond():

            continue

        if rng.random() < prob:

            new_event = _make_event(etype, rng, date_str)

            if new_event:

                ev["active"].append(new_event)

                save_events(ev)

                return



    _maybe_holiday_countdown(ev, rng, date_str)





def _make_event(etype: str, rng: random.Random, date_str: str) -> dict | None:

    now = datetime.now()

    if etype == "appointment":

        friend = _weighted_choice(rng, FRIENDS, FRIEND_W)

        pool = OUTING_POOLS.get(friend, [("出去玩", "low", None, None)])

        activity, excitement, _, _ = rng.choice(pool)

        max_days = {"none": 0, "low": 1, "medium": 2, "high": 7}.get(excitement, 3)

        days_ahead = rng.randint(1, max(1, max_days)) if max_days > 0 else 0

        event_date = (now.date() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")

        multi_day_end = None

        if activity == "去外地旅游":

            trip_days = rng.randint(2, 3)

            multi_day_end = (now.date() + timedelta(days=days_ahead + trip_days - 1)).strftime("%Y-%m-%d")

        if days_ahead == 0 or excitement == "none":

            first_phase = "event_day"

            phase_until = _event_day_end(event_date)

        else:

            first_phase = "anticipation"

            phase_until = _event_day_start(event_date)

        return {

            "id": _new_id(), "type": "appointment",

            "phase": first_phase, "phase_since": _now_iso(), "phase_until": phase_until,

            "data": {

                "friend": friend, "activity": activity, "excitement": excitement,

                "event_date": event_date, "multi_day_end": multi_day_end,

            },

        }



    elif etype == "discovery":

        cat, name, excitement = rng.choice(DISCOVERY_POOLS)

        until = (now + timedelta(hours=rng.randint(4, 18))).isoformat(timespec="seconds")

        return {

            "id": _new_id(), "type": "discovery",

            "phase": "fresh", "phase_since": _now_iso(), "phase_until": until,

            "data": {"category": cat, "name": name, "excitement": excitement},

        }



    elif etype == "homework_crunch":

        subject = rng.choice(HOMEWORK_SUBJECTS)

        deadline = (now.date() + timedelta(days=rng.randint(1, 3))).strftime("%Y-%m-%d")

        until = (now + timedelta(hours=rng.randint(6, 18))).isoformat(timespec="seconds")

        return {

            "id": _new_id(), "type": "homework_crunch",

            "phase": "building", "phase_since": _now_iso(), "phase_until": until,

            "data": {"subject": subject, "deadline_date": deadline, "intensity": rng.choice(["medium", "high"])},

        }



    elif etype == "package_waiting":

        item = rng.choice(PACKAGE_ITEMS)

        wait_hours = rng.randint(48, 96)

        until = (now + timedelta(hours=wait_hours)).isoformat(timespec="seconds")

        return {

            "id": _new_id(), "type": "package_waiting",

            "phase": "ordered", "phase_since": _now_iso(), "phase_until": until,

            "data": {"item": item},

        }



    elif etype == "friend_conflict":

        friend = _weighted_choice(rng, FRIENDS, FRIEND_W)

        until = (now + timedelta(hours=rng.randint(2, 8))).isoformat(timespec="seconds")

        return {

            "id": _new_id(), "type": "friend_conflict",

            "phase": "sulky", "phase_since": _now_iso(), "phase_until": until,

            "data": {"friend": friend, "reason": "为一件小事闹了别扭"},

        }



    elif etype == "illness":

        symptom, illness_type, severity = rng.choice(ILLNESS_POOL)

        until = (now + timedelta(hours=rng.randint(2, 8))).isoformat(timespec="seconds")

        return {

            "id": _new_id(), "type": "illness",

            "phase": "onset", "phase_since": _now_iso(), "phase_until": until,

            "data": {"symptom": symptom, "illness_type": illness_type, "severity": severity},

        }



    return None





def _maybe_holiday_countdown(ev: dict, rng: random.Random, date_str: str):

    types_active = {e["type"] for e in ev["active"]}

    if "holiday_countdown" in types_active:

        return

    today = datetime.strptime(date_str, "%Y-%m-%d")

    for md, name in HOLIDAYS + FRIEND_BIRTHDAYS:

        month, day = map(int, md.split("-"))

        candidate = today.replace(month=month, day=day)

        if candidate < today:

            candidate = candidate.replace(year=today.year + 1)

        days_left = (candidate - today).days

        if 3 <= days_left <= 7:

            if rng.random() < 0.4:

                holiday_date = candidate.strftime("%Y-%m-%d")

                until = _event_day_start(holiday_date)

                ev["active"].append({

                    "id": _new_id(), "type": "holiday_countdown",

                    "phase": "countdown", "phase_since": _now_iso(), "phase_until": until,

                    "data": {"holiday": name, "holiday_date": holiday_date},

                })

                save_events(ev)

            break

