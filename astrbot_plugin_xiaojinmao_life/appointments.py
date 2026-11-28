"""
未来约定 + 天气兑现。

小金毛偶尔会和朋友约好"几天后出去玩"，到那天看天气：晴就去（下午变外出），
雨就泡汤并 emo。约定提前几天就会在聊天里被预告。
"""

import logging
import random
from datetime import datetime, timedelta

try:
    from . import persistence
except ImportError:  # 兼容插件被当顶层模块加载的情况
    import persistence

log = logging.getLogger(__name__)

# 约定用的朋友与活动池；小白是头号挚友，权重最高
FRIEND_WEIGHTS = [("小白", 5), ("水豚", 1), ("海獭", 1), ("小熊猫", 1)]
OUTING_POOL = [
    "去公园玩飞盘",
    "去河边散步",
    "去吃好吃的",
    "一起泡温泉",
    "去野餐",
    "去逛街买零食",
]


# ── 天气 ──────────────────────────────────────────────
async def get_weather_state(offset: int = 0, *, service=None) -> str:
    """Use the shared dated forecast, never turn a failed lookup into sunshine.

    Returns "unknown" when weather is not configured or cannot be fetched,
    so a due appointment never breaks the whole day's schedule generation.
    """
    from .weather import WeatherService, WeatherUnavailable

    weather = service if service is not None else WeatherService()
    try:
        await weather.ensure()
    except WeatherUnavailable as exc:
        log.warning("[LifeAppointments] Weather unavailable, state unknown: %s", exc)
        return "unknown"
    date = (datetime.now() + timedelta(days=offset)).date().isoformat()
    try:
        return weather.appointment_weather(date)
    except WeatherUnavailable as exc:
        log.warning("[LifeAppointments] Weather unavailable, state unknown: %s", exc)
        return "unknown"


# ── 约定存取 ──────────────────────────────────────────
def _load() -> list:
    data = persistence.load_json(persistence.APPOINTMENTS_FILE, {"list": []})
    lst = data.get("list", []) if isinstance(data, dict) else []
    return lst if isinstance(lst, list) else []


def _save(lst: list):
    persistence.save_json(persistence.APPOINTMENTS_FILE, {"list": lst})


def get_due(today_str: str) -> dict | None:
    """今天到期且还没处理的约定（取第一个）。"""
    for a in _load():
        if a.get("date") == today_str and a.get("status") == "pending":
            return a
    return None


def get_upcoming(today_str: str, within_days: int = 4) -> dict | None:
    """最近一个未到期的约定，供聊天里提前预告。"""
    today = datetime.strptime(today_str, "%Y-%m-%d")
    best = None
    best_d = None
    for a in _load():
        if a.get("status") != "pending":
            continue
        try:
            d = datetime.strptime(a["date"], "%Y-%m-%d")
        except Exception:
            continue
        delta = (d - today).days
        if 1 <= delta <= within_days and (best_d is None or delta < best_d):
            best, best_d = a, delta
    return best


def mark_done(date_str: str, friend: str):
    lst = _load()
    for a in lst:
        if a.get("date") == date_str and a.get("friend") == friend:
            a["status"] = "done"
    _save(lst)


def cleanup(today_str: str):
    """删掉已过期还 pending 的脏数据 + 太老的 done 记录。"""
    today = datetime.strptime(today_str, "%Y-%m-%d")
    keep = []
    for a in _load():
        try:
            d = datetime.strptime(a["date"], "%Y-%m-%d")
        except Exception:
            continue
        age = (today - d).days
        if a.get("status") == "pending" and age > 2:
            continue  # 过期超 2 天没兑现才丢（2 天内保留，供"错过的约定"提示用）
        if a.get("status") == "done" and age > 7:
            continue  # 太老的 done，清理
        keep.append(a)
    _save(keep)


def maybe_make(rng: random.Random, today_str: str, make_prob: float = 0.18):
    """若近期无 pending 约定，小概率约一个未来 2–4 天的局。"""
    today = datetime.strptime(today_str, "%Y-%m-%d")
    # 已有未来约定就不再约，避免堆叠
    for a in _load():
        if a.get("status") == "pending":
            try:
                if (datetime.strptime(a["date"], "%Y-%m-%d") - today).days >= 0:
                    return
            except Exception:
                pass
    if rng.random() >= make_prob:
        return
    friends = [f for f, w in FRIEND_WEIGHTS for _ in range(w)]
    friend = rng.choice(friends)
    activity = rng.choice(OUTING_POOL)
    days_ahead = rng.randint(2, 4)
    date = (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    lst = _load()
    lst.append({
        "date": date,
        "friend": friend,
        "activity": activity,
        "made_on": today_str,
        "status": "pending",
    })
    _save(lst)
