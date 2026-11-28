"""
持久化工具：所有状态都落到 plugin_data 下的 JSON，原子写避免半截文件。

文件列表：
- schedule_today.json   当天日程（每天生成一次）
- appointments.json     未来约定（跨天）
- life_state.json       实时状态快照（供协作插件读取）
- pending_replies.json  待回复队列（防 AstrBot 重启丢消息）
- msg_state.json        v0.3 状态机：mode/队列/未回复计数等
- special_events.json   v0.5 特殊事件弧（appointment/illness/discovery 等 7 类）
- life_facts.json        小狗自己的已发生生活事实（有界保留，不进入人类长期记忆）
"""

import json
import os
import threading
from pathlib import Path

# Keep a single canonical data root even when AstrBot is launched from a
# different current working directory.  ``parents[3]`` is the AstrBot root for
# ``data/plugins/astrbot_plugin_xiaojinmao_life/persistence.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = (PROJECT_ROOT / "data" / "plugin_data" / "astrbot_plugin_xiaojinmao_life").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

SCHEDULE_FILE = DATA_DIR / "schedule_today.json"
APPOINTMENTS_FILE = DATA_DIR / "appointments.json"
LIFE_STATE_FILE = DATA_DIR / "life_state.json"
PENDING_FILE = DATA_DIR / "pending_replies.json"
MSG_STATE_FILE = DATA_DIR / "msg_state.json"       # v0.3 状态机：mode/队列/未回复计数等
SPECIAL_EVENTS_FILE = DATA_DIR / "special_events.json"  # v0.5 特殊事件弧
LIFE_FACTS_FILE = DATA_DIR / "life_facts.json"  # 小狗自己的生活事实账本

# life_state.json 的规范路径字符串，供协作插件读取。
LIFE_STATE_PATH_STR = str(LIFE_STATE_FILE)

_lock = threading.Lock()


def load_json(path, default):
    """读 JSON，任何异常（不存在/损坏）都返回 default，绝不抛。"""
    try:
        p = Path(path)
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def save_json(path, data):
    """原子写：先写 .tmp 再 os.replace，避免被读到半截。失败静默（不阻塞主流程）。"""
    with _lock:
        try:
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            return True
        except Exception:
            return False
