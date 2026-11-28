"""
生活引擎：小金毛的一天，用「slots 时段列表」描述（v0.4，可变量、像人一样灵活）。

每天的日程是一串 slots：[{start, end, activity, kind, mood}, ...]（start/end 为分钟 0-1440）。
- 由 main.py 用 LLM 每天生成（可临时取消午睡、去学校、换活动、起睡时间浮动）；
- 解析失败时用本文件的 `generate_schedule` 确定性兜底（保证总有日程）。
查询全部基于 slots：当前在哪个 slot → 活动/忙碌类型；睡觉时段是 slots 的补集。

kind（忙碌类型，决定延迟方式）：
  idle 空闲(秒回) / study 学习(短延迟) / nap 午睡(推时段结束) / out 外出(推时段结束) / sleep 睡觉(推次日)
"""

import random
import re
from datetime import datetime, timedelta

# ── 活动池（确定性兜底用；LLM 生成时只当参考模板）──────────
MORNING_POOL = [
    ("在小区里跑步遛弯", "idle", "精神抖擞"), ("窝在沙发上看书", "idle", "平静"),
    ("趴窗台晒太阳发呆", "idle", "懒洋洋"), ("背英语单词", "study", "认真"),
    ("啃骨头玩玩具", "idle", "开心"), ("帮忙浇花、收拾窝", "idle", "勤快"),
]
AFTERNOON_STUDY = [
    ("做数学题", "study", "认真"), ("写英语阅读", "study", "专注"),
    ("背语文古诗", "study", "认真"), ("练字写作业", "study", "专注"),
]
AFTERNOON_OUT = [
    ("去公园玩飞盘", "out", "超开心"), ("去河边散步", "out", "开心"),
    ("去附近书店转转", "out", "惬意"), ("去逛小店买零食", "out", "雀跃"),
]
EVENING_POOL = [
    ("看动画片", "idle", "放松"), ("和小白视频聊天", "idle", "甜甜的"),
    ("看会儿书", "idle", "平静"), ("趴地毯上发呆想心事", "idle", "放空"),
    ("啃零食追剧", "idle", "满足"),
]
SPECIAL_DAYS = [
    {"key": "感冒", "activity": "感冒了窝在床上养病", "kind": "idle",
     "mood": "蔫蔫的、想被照顾", "desc": "今天感冒了，没什么力气，窝在家里养病"},
    {"key": "出去玩一整天", "activity": "在外面到处逛逛玩玩", "kind": "out",
     "mood": "超级开心", "desc": "今天想出门到处逛逛"},
    {"key": "郊外散心", "activity": "去郊外玩一整天", "kind": "out",
     "mood": "开心又新奇", "desc": "今天去郊外看看新鲜东西"},
]

BREAKFAST_LEN = 70
LUNCH_START = 11 * 60 + 40
NAP_START = 12 * 60 + 40
AFTERNOON_START = 14 * 60
DINNER_START = 17 * 60 + 40
EVENING_START = 18 * 60 + 40

VALID_KINDS = ("idle", "study", "nap", "out", "sleep")
UNPLANNED_LEISURE_ACTIVITIES = ("在家歇歇，做点自己的事", "在家休息，做点自己的事")
MAX_SCHEDULE_SLOT_COUNT = 20
DETAIL_SLOT_THRESHOLD = 16
MIN_NON_RECOVERY_DETAIL_MINUTES = 20
KIND_ALIASES = {
    "空闲": "idle",
    "休息": "idle",
    "发呆": "idle",
    "学习": "study",
    "做作业": "study",
    "午睡": "nap",
    "小睡": "nap",
    "外出": "out",
    "出门": "out",
    "出去玩": "out",
    "睡觉": "sleep",
    "睡眠": "sleep",
}


def _normalize_kind(value) -> str:
    text = str(value or "idle").strip().lower()
    return KIND_ALIASES.get(text, text)
WAKE_RECOVERY_MIN = 15
RETURN_TO_FOCUS_MIN = 10

# These are internal facts, not reply templates.  They keep a synthetic daily
# life concrete when the schedule provider omits a meal or outing detail.
_MEAL_FACTS = {
    "breakfast": ("鸡蛋、吐司和一杯热牛奶", "小区门口的早餐店", "在早餐店吃了鸡蛋、吐司和热牛奶"),
    "lunch": ("鸡肉饭和一小碟青菜", "附近的小店", "在附近的小店吃了鸡肉饭和青菜"),
    "dinner": ("番茄鸡蛋面和几块卤肉", "家里", "在家吃了番茄鸡蛋面和几块卤肉"),
}


def _default_life_fact(activity: str, kind: str, start: int, date_str: str) -> str:
    """Return a concrete internal fact without turning it into dialogue."""
    text = str(activity or "").strip()
    compact = "".join(text.split())
    seed = sum(ord(ch) for ch in f"{date_str}|{start}|{compact}")
    if "赖床" in compact and any(token in compact for token in ("早饭", "早餐", "吃")):
        return "在家吃了鸡蛋、吐司和热牛奶"
    if any(token in compact for token in ("早饭", "早餐")) or ("吃饭" not in compact and start < 10 * 60 and "吃" in compact):
        return "吃了鸡蛋、吐司和热牛奶"
    if any(token in compact for token in ("午饭", "午餐")) or ("吃饭" in compact and start < 15 * 60):
        return _MEAL_FACTS["lunch"][2]
    if any(token in compact for token in ("晚饭", "晚餐")) or ("吃饭" in compact and start >= 15 * 60):
        return _MEAL_FACTS["dinner"][2]
    if "去吃好吃的" in compact:
        choices = ("和朋友在小店吃了鸡肉饭和烤玉米", "和朋友在面馆吃了番茄牛肉面", "和朋友在街边小店吃了煎饼和肉串")
        return choices[seed % len(choices)]
    if "买零食" in compact or "逛小店" in compact:
        choices = ("买了一小袋肉干和海苔", "买了酸奶和一包脆脆的饼干", "挑了几颗水果糖和一小包坚果")
        return choices[seed % len(choices)]
    if kind == "out" and any(token in compact for token in ("散步", "遛弯", "公园", "河边")):
        return "在外面走了一圈，路上看见了几只路过的小动物"
    return ""


def _normalize_life_fact(value, activity: str, kind: str, start: int, date_str: str) -> str:
    fact = str(value or "").replace("\r", " ").replace("\n", " ").strip(" ，。；;\t")
    fact = re.sub(r"\s+", " ", fact)
    if len(fact) > 160:
        fact = fact[:160].rstrip("，。；; ")
    if fact and any(marker in fact for marker in ("只输出", "JSON", "日程台词", "作为AI")):
        fact = ""
    return fact or _default_life_fact(activity, kind, start, date_str)


def _enrich_life_facts(slots: list[dict], date_str: str) -> list[dict]:
    enriched = []
    for raw in slots:
        slot = dict(raw)
        slot["life_fact"] = _normalize_life_fact(
            slot.get("life_fact"),
            str(slot.get("activity", "") or ""),
            str(slot.get("kind", "idle") or "idle"),
            int(slot.get("start", 0) or 0),
            date_str,
        )
        enriched.append(slot)
    return enriched


def _weekday_cn(dt: datetime) -> str:
    return "周" + "一二三四五六日"[dt.weekday()]


def _period_cn(minute: int) -> str:
    h, m = minute // 60, minute % 60
    period = ("凌晨" if h < 6 else "上午" if h < 11 else "中午" if h < 13 else "下午" if h < 18 else "晚上")
    h12 = h if h <= 12 else h - 12
    tail = f"{h12}点" if m < 15 else (f"{h12}点半" if m < 45 else f"{(h12 + 1) if h12 < 12 else 1}点")
    return period + tail


def _kind2level(kind: str) -> str:
    return {"idle": "idle", "study": "light", "nap": "deep", "out": "medium", "sleep": "deep"}.get(kind, "idle")


def _schedule_summary(slots: list[dict]) -> str:
    """取日程摘要"""
    mains = [
        _normalize_activity_for_slot(
            s.get("activity", ""),
            s.get("kind", "idle"),
            int(s.get("start", 0) or 0),
        )
        for s in slots
        if s.get("kind") != "idle" and s.get("activity")
    ]
    if not mains:
        return "日常"
    seen = []
    for m in mains:
        if m not in seen:
            seen.append(m)
    return "、".join(seen)


def _normalize_activity_for_slot(activity: str, kind: str, start: int) -> str:
    """Keep schedule activities factual so they can be said naturally if asked."""
    text = _sanitize_activity_text(activity)
    for filler in (
        "慢悠悠地", "慢悠悠", "慢吞吞地", "慢吞吞", "美滋滋地", "美滋滋",
        "悠哉地", "悠哉", "认认真真地", "认认真真", "紧张地", "焦虑地",
    ):
        text = text.replace(filler, "")
    text = re.sub(r"^(?:继续|最后|正在)\s*", "", text).strip("，、。；～~ ")

    if "赖床" in text and "早饭" in text:
        return "刚起床，在吃早饭"
    if "饭" in text and any(marker in text for marker in ("吃", "早饭", "午饭", "晚饭")):
        if start < 10 * 60:
            return "吃早饭"
        if start < 15 * 60:
            return "吃午饭"
        return "吃晚饭"
    if kind == "nap":
        return "午睡"
    if kind == "sleep":
        return "睡觉"
    if not text or text in ("空闲", "发呆", "休息一下", "休息会儿"):
        return {"study": "学习", "out": "出门", "idle": "休息"}.get(kind, "休息")
    return text[:30]


def _normalize_mood_for_slot(mood: str, kind: str) -> str:
    """Use a small, believable state instead of an LLM-written stage direction."""
    text = str(mood or "").strip("，、。；～~ ")
    if any(marker in text for marker in ("生病", "蔫", "失落", "难过", "委屈")):
        return text[:10]
    if any(marker in text for marker in ("焦虑", "紧张", "紧绷", "压力")):
        return "专注" if kind == "study" else "平常"
    if any(marker in text for marker in ("困", "昏")):
        return "有点困"
    if any(marker in text for marker in ("疲惫", "累")):
        return "有点累"
    if any(marker in text for marker in ("开心", "雀跃", "兴奋")):
        return "开心"
    if any(marker in text for marker in ("认真", "专注")):
        return "专注"
    if any(marker in text for marker in ("放松", "平静", "懒")):
        return "放松"
    return {"study": "专注", "nap": "有点困", "sleep": "熟睡", "out": "平常"}.get(kind, "平常")


def _sanitize_activity_text(activity: str) -> str:
    text = str(activity or "空闲").strip()
    if not text:
        return "空闲"

    exact_rewrites = {
        "跟着主人做睡前准备，最后出门上个厨所，回窝准备睡觉": "做睡前准备，出门上个厨所，回窝准备睡觉",
        "主人准备出门上班，陪在旁边看他收拾，目送他离开": "在门口看主人收拾出门，目送主人离开",
    }
    if text in exact_rewrites:
        return exact_rewrites[text]

    replacements = (
        ("跟着主人", ""),
        ("跟着老大", ""),
        ("跟着姐姐", ""),
        ("陪主人一起", ""),
        ("陪老大一起", ""),
        ("陪姐姐一起", ""),
        ("和主人一起", "自己"),
        ("和老大一起", "自己"),
        ("和姐姐一起", "自己"),
    )
    for old, new in replacements:
        text = text.replace(old, new)

    text = " ".join(text.split())
    text = text.replace("自己散步", "散步")
    text = text.replace("自己出门", "出门")
    text = text.replace("自己做睡前准备", "做睡前准备")
    return text[:30] if text else "空闲"


def describe_busy_transition(kind: str, minute: int, phase: str = "winddown") -> str:
    """描述忙碌状态的切换（进忙/退忙），供 _notify_busy_enter/exit 使用。
    phase: "winddown" = 进忙描述, "wake" = 退忙描述。"""
    mapping = {
        "study": ("正准备去学习", "刚写完一阵作业"),
        "out": ("正准备出门", "刚从外面回来"),
        "sleep": ("准备睡了", "刚睡醒"),
        "nap": ("准备午睡一会儿", "午睡醒了"),
    }
    winddown, wake = mapping.get(kind, ("准备忙了", "刚忙完"))
    return winddown if phase == "winddown" else wake


def describe_busy_fact(
    kind: str, minute: int, target: str, activity: str = "", *, phase: str = "planned"
) -> str:
    """Render phase-bearing facts, never a future-tense reply template."""
    if phase not in {"planned", "ongoing", "completed"}:
        raise ValueError("invalid life activity phase")
    activity_text = _sanitize_activity_text(activity) or {
        "study": "学习", "out": "外出", "sleep": "睡觉", "nap": "午睡"
    }.get(kind, "忙自己的事")
    return f"活动={activity_text}；阶段={phase}；记录时刻={minute // 60:02d}:{minute % 60:02d}"


def hm_to_min(s) -> int | None:
    """'07:30' → 450；容错。"""
    try:
        if isinstance(s, (int, float)):
            return int(s)
        h, m = str(s).strip().split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return None


# ── 确定性兜底：生成一天的 slots ────────────────────────
def _apply_cancelled_appointment_overlay(slots: list[dict], event: dict) -> None:
    """Attach one cancelled appointment to one observable moment only.

    A cancelled plan is a dated event, not the dog's all-day activity.  Keeping
    its semantic id on one bounded slot lets downstream delivery code dedupe the
    same event across proactive and transition messages.
    """
    if not isinstance(event, dict):
        return
    candidates = [
        slot for slot in slots
        if isinstance(slot, dict)
        and str(slot.get("kind", "") or "") == "idle"
        and int(slot.get("end", 0) or 0) - int(slot.get("start", 0) or 0) >= 20
    ]
    if not candidates:
        return
    target = min(candidates, key=lambda slot: int(slot.get("start", 0) or 0))
    target.update({
        "activity": str(event["activity"]),
        "kind": "idle",
        "mood": "有点失落",
        "life_fact": str(event["life_fact"]),
        "event_id": str(event["event_id"]),
        "event_type": "appointment_cancelled",
        "event_state": "cancelled",
    })


def generate_schedule(date_str, special_prob=0.12, weather_today=None, due_appointment=None):
    seed = int(date_str.replace("-", ""))
    rng = random.Random(seed)
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    is_weekend = dt.weekday() >= 5

    wake = 7 * 60 + 30 + rng.randint(-25, 30)
    sleep = 23 * 60 + rng.randint(-40, 40)
    morning = list(rng.choice(MORNING_POOL))
    evening = list(rng.choice(EVENING_POOL))
    afternoon = list(rng.choice(AFTERNOON_OUT if rng.random() < (0.6 if is_weekend else 0.3) else AFTERNOON_STUDY))

    special = dict(rng.choice(SPECIAL_DAYS)) if rng.random() < special_prob else None
    note = ""
    appointment_note = None
    cancelled_appointment = None

    # 约定兑现
    if due_appointment:
        friend = due_appointment.get("friend", "小白")
        act = due_appointment.get("activity", "出去玩")
        if weather_today in {"rainy", "snowy", "stormy"}:
            cause = {"rainy": "下雨", "snowy": "下雪", "stormy": "雷雨"}[weather_today]
            # A weather-cancelled appointment is one event, never a substitute
            # for breakfast, naps, study, and the rest of the dog's day.
            special = None
            cancelled_appointment = {
                "event_id": f"appointment_cancelled:{date_str}:{friend}:{act}",
                "activity": f"本来要和{friend}{act}，{cause}没去成",
                "life_fact": f"原本约好和{friend}{act}，因为{cause}取消了。",
            }
            appointment_note = f"（和{friend}的约定因为{cause}取消了）"
        else:
            afternoon = [f"和{friend}{act}", "out", "超开心"]
            appointment_note = f"（今天如约和{friend}{act}）"

    # 偶尔取消午睡（作业多/不困）——让兜底也别太死板
    has_nap = rng.random() > 0.25

    slots = [
        {"start": wake, "end": min(wake + BREAKFAST_LEN, LUNCH_START), "activity": "赖床、啃早饭", "kind": "idle", "mood": "迷迷糊糊", "role": "meal", "meal": "breakfast"},
        {"start": min(wake + BREAKFAST_LEN, LUNCH_START), "end": LUNCH_START, "activity": morning[0], "kind": morning[1], "mood": morning[2]},
        {"start": LUNCH_START, "end": NAP_START, "activity": "吃午饭", "kind": "idle", "mood": "满足", "role": "meal", "meal": "lunch"},
    ]
    if has_nap:
        slots.append({"start": NAP_START, "end": AFTERNOON_START, "activity": "睡午觉", "kind": "nap", "mood": "困乎乎"})
    else:
        slots.append({"start": NAP_START, "end": AFTERNOON_START, "activity": "没午睡，翻翻闲书消消食", "kind": "idle", "mood": "懒散"})
        note = "今天没睡午觉"
    slots += [
        {"start": AFTERNOON_START, "end": DINNER_START, "activity": afternoon[0], "kind": afternoon[1], "mood": afternoon[2], "appointment": bool(due_appointment and weather_today not in {"rainy", "snowy", "stormy"})},
        {"start": DINNER_START, "end": EVENING_START, "activity": "吃晚饭", "kind": "idle", "mood": "满足", "role": "meal", "meal": "dinner"},
        {"start": EVENING_START, "end": sleep, "activity": evening[0], "kind": "idle", "mood": evening[2]},
    ]
    slots = _insert_recovery_transitions(slots, wake)

    # 特殊日：保留吃饭、休息和回家时段，不把整天粗暴覆盖成同一种活动。
    if special and special.get("key"):
        note = special.get("desc", "")
        if special.get("kind") == "out":
            for s in slots:
                activity = str(s.get("activity", "") or "")
                start = int(s.get("start", 0) or 0)
                preserve = (
                    s.get("kind") == "nap"
                    or (start < NAP_START and any(token in activity for token in ("饭", "吃")))
                    or NAP_START <= start < AFTERNOON_START
                    or start >= DINNER_START
                    or activity.startswith("和")
                )
                if not preserve:
                    s["activity"], s["kind"], s["mood"] = (
                        special["activity"], special["kind"], special["mood"]
                    )
        else:
            for s in slots:
                if s.get("role") == "meal" or s.get("kind") == "nap" or _is_recovery_buffer(s):
                    continue
                s["activity"], s["kind"], s["mood"] = (
                    special["activity"], special["kind"], special["mood"]
                )

    if cancelled_appointment:
        _apply_cancelled_appointment_overlay(slots, cancelled_appointment)

    schedule = _finalize(date_str, dt, wake, sleep, slots, note, weather_today, appointment_note)
    schedule["_life_policy"] = {
        "version": 2,
        "health": "recovering" if special and special.get("key") == "感冒" else "normal",
        "wind_down_minutes": rng.randint(15, 40),
    }
    return _constrain_daily_life(schedule)


PLAN_ANCHOR_PERIODS = ("morning", "afternoon", "evening")
PLAN_ANCHOR_KINDS = ("idle", "study", "out")
_PLAN_ANCHOR_WINDOWS = {
    "morning": (0, LUNCH_START),
    "afternoon": (AFTERNOON_START, DINNER_START),
    "evening": (EVENING_START, 24 * 60),
}


_STUDY_ACTIVITY_MARKERS = (
    "学习", "复习", "写作业", "作业", "刷题", "题目", "做题", "论文",
    "看书", "背书", "背单词", "上课", "课程", "备考", "练习", "图书馆",
)
_STUDY_INCOMPATIBLE_ACTIVITY_MARKERS = (
    "奶茶", "咖啡", "饮品", "逛街", "散步", "看电影", "游乐",
    "聚餐", "火锅", "海边", "河边", "公园", "打游戏", "玩游戏",
)


def _activity_kind_conflict_reason(activity: str, kind: str) -> str:
    """Reject only clear activity/type contradictions from a model anchor.

    An anchor remains free-form; this boundary merely prevents its declared
    state from contradicting the plain activity fact that drives busy notices,
    proactive messages, and later QQ context.  A study activity may still take
    place in a cafe or elsewhere when the text explicitly says it is studying.
    """
    text = str(activity or "").strip()
    if kind != "study" or not text:
        return ""
    has_study_signal = any(marker in text for marker in _STUDY_ACTIVITY_MARKERS)
    has_incompatible_signal = any(
        marker in text for marker in _STUDY_INCOMPATIBLE_ACTIVITY_MARKERS
    )
    if has_incompatible_signal and not has_study_signal:
        return "study_kind_with_leisure_activity"
    return ""


def normalize_schedule_anchors_with_reason(raw):
    """Validate the small LLM-owned part of a daily plan.

    The model may suggest only one independent activity for each broad period.
    It never owns the continuous timeline, meal timing, or sleep boundaries.
    """
    if not isinstance(raw, dict):
        return None, "anchor_payload_not_object"
    anchors = raw.get("anchors")
    if not isinstance(anchors, list):
        return None, "anchors_not_list"
    if not 1 <= len(anchors) <= len(PLAN_ANCHOR_PERIODS):
        return None, f"anchor_count={len(anchors)} outside 1..3"

    clean = []
    seen_periods = set()
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            return None, f"anchor[{index}]_not_object"
        period = str(anchor.get("period", "") or "").strip().lower()
        if period not in PLAN_ANCHOR_PERIODS:
            return None, f"anchor[{index}]_invalid_period"
        if period in seen_periods:
            return None, f"anchor[{index}]_duplicate_period"
        seen_periods.add(period)

        kind = _normalize_kind(anchor.get("kind", ""))
        if kind not in PLAN_ANCHOR_KINDS:
            return None, f"anchor[{index}]_invalid_kind"
        raw_activity = str(anchor.get("activity", "") or "").strip()
        if not raw_activity or not re.search(r"[\u4e00-\u9fff]", raw_activity):
            return None, f"anchor[{index}]_activity_not_chinese"
        activity = _normalize_activity_for_slot(raw_activity, kind, _PLAN_ANCHOR_WINDOWS[period][0])
        if not activity or activity == "空闲":
            return None, f"anchor[{index}]_activity_empty"
        conflict_reason = _activity_kind_conflict_reason(activity, kind)
        if conflict_reason:
            return None, f"anchor[{index}]_{conflict_reason}"

        raw_mood = str(anchor.get("mood", "") or "").strip()
        if not raw_mood or not re.search(r"[\u4e00-\u9fff]", raw_mood):
            return None, f"anchor[{index}]_mood_not_chinese"
        life_fact = str(anchor.get("life_fact", "") or "").strip()
        if len(life_fact) > 160:
            return None, f"anchor[{index}]_life_fact_too_long"
        duration = anchor.get("duration_minutes")
        if duration is not None and (type(duration) is not int or not 10 <= duration <= 180):
            return None, f"anchor[{index}]_invalid_duration_budget"
        effort = anchor.get("effort", "ordinary")
        if effort not in {"gentle", "ordinary", "energetic"}:
            return None, f"anchor[{index}]_invalid_effort"
        clean.append({
            "period": period,
            "activity": activity,
            "kind": kind,
            "mood": _normalize_mood_for_slot(raw_mood, kind),
            "life_fact": life_fact,
            "duration_minutes": duration,
            "effort": effort,
        })

    note = str(raw.get("note", "") or "").replace("\r", " ").replace("\n", " ").strip()
    if len(note) > 100:
        return None, "note_too_long"
    return {"anchors": clean, "note": note}, ""


def _slot_for_anchor_period(slots: list[dict], period: str) -> dict | None:
    start, end = _PLAN_ANCHOR_WINDOWS[period]
    candidates = []
    for slot in slots:
        slot_start = int(slot.get("start", 0) or 0)
        slot_end = int(slot.get("end", 0) or 0)
        overlap = max(0, min(slot_end, end) - max(slot_start, start))
        if (overlap > 0 and slot.get("role") not in {"meal", "wind_down", "recovery"}
                and slot.get("kind") != "nap" and not slot.get("appointment")
                and "饭" not in str(slot.get("activity", "") or "")):
            candidates.append((overlap, slot_start, slot))
    return max(candidates, default=(0, 0, None), key=lambda item: (item[0], -item[1]))[2]


def compile_schedule_from_anchors(
    date_str,
    raw_anchors,
    special_prob=0.12,
    weather_today=None,
    due_appointment=None,
    appointment_note=None,
):
    """Compile validated broad-period anchors into a continuous local schedule."""
    anchors, reject_reason = normalize_schedule_anchors_with_reason(raw_anchors)
    if anchors is None:
        return None, reject_reason

    schedule = generate_schedule(date_str, special_prob, weather_today, due_appointment)
    slots = [dict(slot) for slot in schedule.get("slots", [])]
    for anchor in anchors["anchors"]:
        target = _slot_for_anchor_period(slots, anchor["period"])
        if target is None:
            return None, f"anchor_target_missing:{anchor['period']}"
        recovering = schedule["_life_policy"]["health"] == "recovering"
        if recovering and (anchor["effort"] == "energetic" or
                           anchor["kind"] == "out" and anchor["effort"] != "gentle"):
            return None, "recovering_day_requires_gentle_short_activity"
        original = dict(target)
        available = int(target["end"]) - int(target["start"])
        rng = random.Random(f"{date_str}:{anchor['period']}:{anchor['kind']}")
        duration = anchor["duration_minutes"] or (
            rng.randint(40, 100) if anchor["kind"] == "out" else available
        )
        if recovering and anchor["kind"] in {"out", "study"}:
            duration = min(duration, rng.randint(20, 40))
        duration = min(available, duration)
        if 0 < available - duration < 10:
            duration = available
        target["end"] = int(target["start"]) + duration
        target["activity"] = anchor["activity"]
        target["kind"] = anchor["kind"]
        target["mood"] = anchor["mood"]
        target["effort"] = anchor["effort"]
        target["activity_id"] = f"plan:{date_str}:{anchor['period']}"
        target.pop("life_fact", None)
        if anchor["life_fact"]:
            target["life_fact"] = anchor["life_fact"]
        if target["end"] < original["end"]:
            slots.append({
                "start": target["end"], "end": original["end"],
                "activity": UNPLANNED_LEISURE_ACTIVITIES[0], "kind": "idle", "mood": "放松",
            })

    schedule["slots"] = _enrich_life_facts(
        _insert_recovery_transitions(slots, int(schedule.get("wake", 0) or 0)),
        date_str,
    )
    schedule["summary"] = _schedule_summary(schedule["slots"])
    if anchors["note"]:
        schedule["note"] = "；".join(filter(None, (schedule.get("note"), anchors["note"])))
    schedule["_plan_anchor_periods"] = [anchor["period"] for anchor in anchors["anchors"]]
    schedule["_plan_anchor_compiler"] = "v2"
    schedule = _constrain_daily_life(schedule)
    issue = schedule_semantics_issue(schedule)
    return (schedule, "") if issue is None else (None, issue)


def _constrain_daily_life(schedule: dict) -> dict:
    """Preserve recovery and close outings interrupted by another life episode."""
    policy = schedule.get("_life_policy") or {}
    if policy.get("version") != 2:
        return schedule
    slots = sorted(schedule["slots"], key=lambda item: int(item["start"]))
    sleep = int(schedule["sleep"])
    wind_start = sleep - int(policy["wind_down_minutes"])
    for slot in slots:
        if int(slot["start"]) < wind_start < int(slot["end"]) and wind_start - int(slot["start"]) < 10:
            wind_start = int(slot["start"])
            break
    seen_outings = set()
    active_outing = None
    adjusted = []
    deferred = set(schedule.get("_deferred_outing_ids") or [])
    for raw in slots:
        if int(raw["start"]) >= wind_start:
            continue
        slot = {**raw, "end": min(int(raw["end"]), wind_start)}
        episode = slot.get("activity_id") if slot.get("kind") == "out" else None
        if episode and episode in seen_outings and episode != active_outing:
            deferred.add(episode)
            slot = {"start": slot["start"], "end": slot["end"],
                    "activity": UNPLANNED_LEISURE_ACTIVITIES[1], "kind": "idle", "mood": "放松"}
            episode = None
        if episode:
            seen_outings.add(episode)
        active_outing = episode
        adjusted.append(slot)
    adjusted.append({"start": wind_start, "end": sleep,
                     "activity": "洗漱、收拾，慢慢准备休息", "kind": "idle", "mood": "有些困",
                     "role": "wind_down"})
    schedule["slots"] = _enrich_life_facts(
        _merge_identical_adjacent_slots(adjusted), schedule["date"]
    )
    schedule["_deferred_outing_ids"] = sorted(deferred)
    schedule["summary"] = _schedule_summary(schedule["slots"])
    return schedule


def _merge_identical_adjacent_slots(slots: list[dict]) -> list[dict]:
    """Merge only provably duplicate neighboring facts before judging detail level."""
    merged: list[dict] = []
    for raw in sorted(slots, key=lambda item: int(item.get("start", 0) or 0)):
        slot = dict(raw)
        previous = merged[-1] if merged else None
        same_fact = (
            previous is not None
            and int(previous.get("end", -1) or -1) == int(slot.get("start", -2) or -2)
            and all(
                previous.get(key) == slot.get(key)
                for key in ("activity", "kind", "mood", "life_fact", "role", "meal", "activity_id")
            )
        )
        if same_fact:
            previous["end"] = slot["end"]
        else:
            merged.append(slot)
    return merged


def _is_recovery_buffer(slot: dict) -> bool:
    """Recognize the only short slots that carry independent schedule meaning."""
    if str(slot.get("kind", "") or "") != "idle":
        return False
    activity = str(slot.get("activity", "") or "")
    return any(marker in activity for marker in ("刚起床", "刚睡醒", "刚回来", "缓一缓", "歇一会", "收拾"))


def normalize_slots_with_reason(date_str, raw, weather_today=None, appointment_note=None, note=""):
    """规整 LLM 日程，并返回 ``(schedule, reject_reason)``。"""
    try:
        if not isinstance(raw, list):
            return None, "slots_not_list"
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        clean = []
        for s in raw:
            if not isinstance(s, dict):
                continue
            st, en = hm_to_min(s.get("start")), hm_to_min(s.get("end"))
            kind = _normalize_kind(s.get("kind", "idle"))
            if st is None or en is None or en <= st or kind not in VALID_KINDS:
                continue
            clean.append({
                "start": st,
                "end": en,
                "activity": _normalize_activity_for_slot(s.get("activity", "发呆"), kind, st),
                "kind": kind,
                "mood": _normalize_mood_for_slot(s.get("mood", "平常"), kind),
                "life_fact": _normalize_life_fact(
                    s.get("life_fact", s.get("fact", "")),
                    s.get("activity", "发呆"),
                    kind,
                    st,
                    date_str,
                ),
            })
        clean = _merge_identical_adjacent_slots(clean)
        if len(clean) < 3:
            return None, f"slot_count={len(clean)} below 3"
        wake = clean[0]["start"]
        clean = _insert_recovery_transitions(clean, wake)
        sleep = clean[-1]["end"]
        candidate = _finalize(date_str, dt, wake, sleep, clean, note, weather_today, appointment_note)
        issue = schedule_semantics_issue(candidate)
        return (candidate, "") if issue is None else (None, issue)
    except Exception as exc:
        return None, f"normalization_error={type(exc).__name__}"


def normalize_slots(date_str, raw, weather_today=None, appointment_note=None, note=""):
    """把 LLM 原始 slots 规整成标准 schedule；非法则返回 None。"""
    schedule, _reason = normalize_slots_with_reason(
        date_str,
        raw,
        weather_today,
        appointment_note,
        note,
    )
    return schedule


def schedule_semantics_issue(schedule: dict) -> str | None:
    """Return a stable rejection reason, or ``None`` when semantics are valid."""
    if not isinstance(schedule, dict):
        return "schedule_not_dict"
    slots = schedule.get("slots") or []
    if len(slots) < 3:
        return f"final_slot_count={len(slots)} below 3"
    if len(slots) > MAX_SCHEDULE_SLOT_COUNT:
        return f"final_slot_count={len(slots)} above {MAX_SCHEDULE_SLOT_COUNT}"
    if (schedule.get("_life_policy") or {}).get("version") == 2:
        meals = {slot.get("meal") for slot in slots if slot.get("role") == "meal"}
        if meals != {"breakfast", "lunch", "dinner"}:
            return "protected_meal_missing"
        if slots[-1].get("role") != "wind_down" or slots[-1].get("kind") != "idle":
            return "bedtime_recovery_missing"
    previous = None
    cancelled_appointment_slots = []
    event_slots: dict[str, list[int]] = {}
    for index, slot in enumerate(slots):
        if not isinstance(slot, dict):
            return f"slot[{index}]_not_dict"
        start = int(slot.get("start", -1) or 0)
        end = int(slot.get("end", -1) or 0)
        activity = str(slot.get("activity", "") or "").strip()
        mood = str(slot.get("mood", "") or "").strip()
        if start < 0 or end <= start or end - start < 10:
            return f"slot[{index}]_invalid_duration"
        if (
            len(slots) > DETAIL_SLOT_THRESHOLD
            and end - start < MIN_NON_RECOVERY_DETAIL_MINUTES
            and not _is_recovery_buffer(slot)
        ):
            return f"slot[{index}]_too_fragmented_for_detail_level"
        if not re.search(r"[\u4e00-\u9fff]", activity):
            return f"slot[{index}]_activity_not_chinese"
        if not re.search(r"[\u4e00-\u9fff]", mood):
            return f"slot[{index}]_mood_not_chinese"
        event_id = str(slot.get("event_id", "") or "").strip()
        if event_id:
            event_slots.setdefault(event_id, []).append(index)
        if (
            str(slot.get("event_type", "") or "") == "appointment_cancelled"
            or "下雨没去成" in activity
        ):
            cancelled_appointment_slots.append(index)
        if previous is not None:
            if int(previous.get("end", -1) or 0) != start:
                return f"slot[{index}]_not_contiguous"
            if _needs_recovery_transition(
                str(previous.get("kind", "") or ""),
                str(slot.get("kind", "") or ""),
            ):
                return f"slot[{index}]_missing_recovery_transition"
        elif start == int(schedule.get("wake", start) or start) and slot.get("kind") in ("study", "out"):
            return "first_slot_missing_wake_transition"
        previous = slot
    if len(cancelled_appointment_slots) > 1:
        return "cancelled_appointment_repeated"
    for event_id, indexes in event_slots.items():
        if len(indexes) > 1:
            return f"event_id_repeated:{event_id}"
    awake_slots = slots
    if (
        slots
        and slots[0].get("kind") == "idle"
        and int(slots[0].get("start", -1) or -1) == int(schedule.get("wake", -2) or -2)
    ):
        awake_slots = slots[1:]
    if awake_slots and all(slot.get("kind") == "out" for slot in awake_slots):
        # A special outing still needs meals/rest/home time.  This catches the
        # legacy fallback that overwrote every awake slot with `out`.
        return "all_awake_slots_are_out"
    naps = [slot for slot in slots if isinstance(slot, dict) and slot.get("kind") == "nap"]
    if not naps:
        return None
    context = " ".join(
        str(value or "")
        for value in [schedule.get("note", ""), *(slot.get("activity", "") for slot in naps)]
    )
    recovery_rest = any(token in context for token in ("生病", "养病", "卧床", "发烧", "恢复", "不舒服"))
    if recovery_rest:
        return None
    if len(naps) > 1:
        return "multiple_ordinary_naps"
    if int(naps[0].get("start", 0) or 0) >= 16 * 60:
        return "ordinary_nap_too_late"
    return None


def schedule_semantics_ok(schedule: dict) -> bool:
    """Validate time continuity and reject implausible ordinary naps."""
    return schedule_semantics_issue(schedule) is None


def _needs_recovery_transition(previous_kind: str, next_kind: str) -> bool:
    """Return whether two adjacent activities need a real recovery window."""
    return (
        (previous_kind == "nap" and next_kind in ("study", "out"))
        or (previous_kind == "out" and next_kind == "study")
    )


def _insert_recovery_transitions(
    slots: list[dict], wake_minute: int | None = None
) -> list[dict]:
    """Insert bounded awake/return buffers before focus or going out.

    Slots are continuous schedule facts, not instantaneous state changes. A dog
    cannot wake from a nap and be studying in the same minute, or arrive home
    from an outing and immediately be focused on homework.
    """
    normalized = [dict(slot) for slot in slots if isinstance(slot, dict)]
    if not normalized:
        return []
    normalized.sort(key=lambda item: int(item.get("start", 0) or 0))
    out: list[dict] = []

    first = normalized[0]
    first_start = int(first.get("start", 0) or 0)
    first_end = int(first.get("end", first_start) or first_start)
    if (
        wake_minute is not None
        and first_start == int(wake_minute)
        and first.get("kind") in ("study", "out")
        and first_end - first_start >= WAKE_RECOVERY_MIN + 10
    ):
        first["start"] = first_start + WAKE_RECOVERY_MIN
        out.append({
            "start": first_start,
            "end": first["start"],
            "activity": "刚起床，喝水缓一缓",
            "kind": "idle",
            "mood": "刚清醒",
            "role": "recovery",
        })

    for index, slot in enumerate(normalized):
        next_slot = normalized[index + 1] if index + 1 < len(normalized) else None
        previous_kind = str(slot.get("kind", "") or "")
        next_kind = str(next_slot.get("kind", "") or "") if isinstance(next_slot, dict) else ""
        transition_min = (
            WAKE_RECOVERY_MIN if previous_kind == "nap" else RETURN_TO_FOCUS_MIN
        )
        if (
            isinstance(next_slot, dict)
            and _needs_recovery_transition(previous_kind, next_kind)
            and int(slot.get("end", 0) or 0) == int(next_slot.get("start", -1) or -1)
            and int(slot.get("end", 0) or 0) - int(slot.get("start", 0) or 0) >= transition_min + 10
        ):
            transition_end = int(slot["end"])
            transition_start = transition_end - transition_min
            slot["end"] = transition_start
            out.append(slot)
            out.append({
                "start": transition_start,
                "end": transition_end,
                "activity": (
                    "刚睡醒，喝水缓一缓"
                    if previous_kind == "nap"
                    else "刚回来，喝水歇一会儿"
                ),
                "kind": "idle",
                "mood": "刚清醒" if previous_kind == "nap" else "放松",
                "role": "recovery",
            })
            continue
        out.append(slot)
    return out


def _finalize(date_str, dt, wake, sleep, slots, note, weather, appointment_note):
    slots = _enrich_life_facts(slots, date_str)
    # 今日安排概述（注入用）：挑非吃饭/赖床的主要活动
    mains = [s["activity"] for s in slots if s["kind"] != "idle" or ("饭" not in s["activity"] and "赖床" not in s["activity"])]
    summary = "、".join(dict.fromkeys(mains)) if mains else "悠闲过一天"
    return {
        "date": date_str, "weekday": _weekday_cn(dt), "wake": wake, "sleep": sleep,
        "slots": slots, "summary": summary, "note": note or "",
        "weather": weather, "appointment_note": appointment_note,
    }


# ── 特殊事件 slot 叠加 ──────────────────────────────────
def apply_slot_mods(schedule: dict, mods: list) -> dict:
    """
    把特殊事件的 slot 修改列表叠加进 schedule。
    每条 mod: {start, end, activity, kind, mood, replace_overlap: bool}
    replace_overlap=True（默认）时删掉原 slots 中与该区间重叠的部分再插入；
    False 时直接插入（适合追加不覆盖原有时段）。
    """
    import copy
    sched = copy.deepcopy(schedule)
    slots = sched.get("slots", [])
    if (sched.get("_life_policy") or {}).get("version") == 2:
        expanded = []
        protected = [s for s in slots if s.get("role") in {"meal", "wind_down"}]
        for mod in mods:
            start, end = hm_to_min(mod.get("start")), hm_to_min(mod.get("end"))
            if start is None or end is None or end <= start:
                continue
            ranges = [(start, end)]
            for fixed in protected:
                remaining = []
                for left, right in ranges:
                    if right <= fixed["start"] or left >= fixed["end"]:
                        remaining.append((left, right))
                    else:
                        remaining.extend([(left, min(right, fixed["start"])),
                                          (max(left, fixed["end"]), right)])
                ranges = [(left, right) for left, right in remaining if right - left >= 10]
            expanded.extend({**mod, "start": left, "end": right} for left, right in ranges)
            if ranges != [(start, end)]:
                adjustment = {"start": start, "end": end, "activity": mod.get("activity"),
                              "reason": "protected_meal_or_bedtime_recovery"}
                if adjustment not in sched.setdefault("_deferred_slot_mods", []):
                    sched["_deferred_slot_mods"].append(adjustment)
        mods = expanded
    for mod in mods:
        st, en = hm_to_min(mod.get("start")), hm_to_min(mod.get("end"))
        if st is None or en is None or en <= st:
            continue
        kind = mod.get("kind", "idle")
        if kind not in VALID_KINDS:
            continue
        new_slot = {
            "start": st, "end": en,
            "activity": str(mod.get("activity", "发呆"))[:30],
            "kind": kind,
            "mood": str(mod.get("mood", "平常"))[:10],
        }
        should_replace_overlap = bool(mod.get("replace_overlap", True)) or kind == "idle"
        if should_replace_overlap:
            kept = []
            for s in slots:
                if s["end"] <= st or s["start"] >= en:
                    kept.append(s)
                else:
                    if s["start"] < st:
                        kept.append({**s, "end": st})
                    if s["end"] > en:
                        kept.append({**s, "start": en})
            slots = kept
        slots.append(new_slot)
    slots.sort(key=lambda x: x["start"])
    slots = _insert_recovery_transitions(slots, int(sched.get("wake", 0) or 0))
    sched["slots"] = slots
    sched["summary"] = _schedule_summary(slots)
    return normalize_schedule_coverage(sched)


def normalize_schedule_coverage(schedule: dict) -> dict:
    """Fill accidental awake-time holes created by slot overlays with idle time.

    A missing daytime slot is incomplete schedule data, not evidence that the dog
    went to sleep. This keeps state lookup, delayed replies, and busy transitions
    on the same schedule contract.
    """
    if not isinstance(schedule, dict):
        return schedule

    slots = [dict(slot) for slot in schedule.get("slots", []) if isinstance(slot, dict)]
    if not slots:
        return schedule

    try:
        wake = int(schedule.get("wake", slots[0].get("start", 0)) or 0)
        sleep = int(schedule.get("sleep", slots[-1].get("end", 24 * 60)) or 24 * 60)
    except (TypeError, ValueError):
        return schedule
    wake = max(0, min(24 * 60, wake))
    sleep = max(wake, min(24 * 60, sleep))
    if sleep <= wake:
        return schedule

    normalized = []
    cursor = wake
    for slot in sorted(slots, key=lambda item: int(item.get("start", 0) or 0)):
        try:
            start = max(wake, int(slot.get("start", 0) or 0))
            end = min(sleep, int(slot.get("end", 0) or 0))
        except (TypeError, ValueError):
            continue
        if end <= cursor:
            continue
        if start > cursor:
            normalized.append({
                "start": cursor,
                "end": start,
                "activity": "在家休息",
                "kind": "idle",
                "mood": "平常",
            })
        start = max(start, cursor)
        if end <= start:
            continue
        item = dict(slot)
        item["start"] = start
        item["end"] = end
        normalized.append(item)
        cursor = end

    if cursor < sleep:
        normalized.append({
            "start": cursor,
            "end": sleep,
            "activity": "在家休息",
            "kind": "idle",
            "mood": "平常",
        })

    schedule["slots"] = _enrich_life_facts(
        _insert_recovery_transitions(normalized, wake),
        str(schedule.get("date", "") or ""),
    )
    schedule["summary"] = _schedule_summary(schedule["slots"])
    return _constrain_daily_life(schedule)


# ── 查询（全部基于 slots）──────────────────────────────
def _cur_slot(schedule, minute):
    for s in schedule.get("slots", []):
        if s["start"] <= minute < s["end"]:
            return s
    return None


def _is_sleep_time(schedule: dict, minute: int) -> bool:
    """Only the period outside the explicit wake/sleep window is sleep."""
    wake = int(schedule.get("wake", 450) or 450)
    sleep = int(schedule.get("sleep", 23 * 60) or 23 * 60)
    return minute < wake or minute >= sleep


def get_current_state(schedule, now=None):
    now = now or datetime.now()
    minute = now.hour * 60 + now.minute
    s = _cur_slot(schedule, minute)
    if s:
        kind = s["kind"]
        activity = _normalize_activity_for_slot(s.get("activity", ""), kind, int(s.get("start", minute) or minute))
        mood = _normalize_mood_for_slot(s.get("mood", ""), kind)
        life_fact = str(s.get("life_fact", "") or "").strip()
    elif _is_sleep_time(schedule, minute):
        activity, kind, mood = "睡觉，梦里全是肉干", "sleep", "熟睡"
        life_fact = ""
    else:
        activity, kind, mood = "在家休息", "idle", "平常"
        life_fact = ""
    return {
        "activity": activity, "kind": kind, "level": _kind2level(kind), "mood": mood,
        "life_fact": life_fact,
        "time_desc": f"{schedule.get('weekday', '')}{_period_cn(minute)}",
        "weather": schedule.get("weather"), "appointment_note": schedule.get("appointment_note"),
        "summary": _schedule_summary(schedule.get("slots", [])) or schedule.get("summary", ""),
        "note": schedule.get("note", ""),
    }


def delay_kind(schedule, now=None):
    """当前忙碌类型：idle 空闲返回 None；其余返回 sleep/nap/out/study。"""
    now = now or datetime.now()
    minute = now.hour * 60 + now.minute
    s = _cur_slot(schedule, minute)
    kind = s["kind"] if s else ("sleep" if _is_sleep_time(schedule, minute) else "idle")
    return None if kind == "idle" else kind


def busy_end_dt(schedule, now=None):
    """当前忙碌时段结束的绝对时刻；同类连续日程会合并为一个阶段。"""
    now = now or datetime.now()
    minute = now.hour * 60 + now.minute
    s = _cur_slot(schedule, minute)
    kind = s["kind"] if s else ("sleep" if _is_sleep_time(schedule, minute) else "idle")
    if kind == "idle":
        return None
    if kind in ("nap", "out", "study") and s:
        end = s["end"]
        for next_slot in sorted(schedule.get("slots", []), key=lambda item: int(item.get("start", 0) or 0)):
            if int(next_slot.get("start", -1) or -1) != int(end):
                continue
            if next_slot.get("kind") != kind:
                break
            end = next_slot.get("end", end)
        return now.replace(hour=min(end // 60, 23), minute=end % 60, second=0, microsecond=0)
    if kind == "sleep":
        wake = schedule.get("wake", 450)
        if minute < wake:  # 凌晨，今天起床
            return now.replace(hour=wake // 60, minute=wake % 60, second=0, microsecond=0)
        return (now + timedelta(days=1)).replace(hour=wake // 60, minute=wake % 60, second=0, microsecond=0)
    return None
