from __future__ import annotations

import json
import time
import uuid
from typing import Any

from .memory_models import ProfileFact
from .memory_store import UnifiedMemoryStore
from .settings import MemorySettings


class MemoryAdminService:
    def __init__(self, store: UnifiedMemoryStore, settings: MemorySettings):
        self.store = store
        self.settings = settings

    def is_admin(self, sender_id: str) -> bool:
        return str(sender_id) == self.settings.admin_id

    def status_text(self, engine_ready: bool, shadow_mode: bool) -> str:
        stats = self.store.admin_stats()
        return (
            "统一记忆状态\n"
            f"- 运行模式：{'影子记录' if shadow_mode else '正式注入'}\n"
            f"- 情景检索：{'已就绪' if engine_ready else '未就绪'}\n"
            f"- 72小时原话：{stats['raw_turns']}\n"
            f"- 近期事实：{stats['events']}\n"
            f"- 长期档案：{stats['profiles']}\n"
            f"- 情景记忆：{stats['episodic']}\n"
            f"- 待分享话题：{stats['share_pending']}\n"
            f"- 反思失败：{stats['reflections_failed']}\n"
            f"- 已迁移记录：{stats['migrations']}"
        )

    def search_text(self, query: str, limit: int = 20) -> str:
        rows = self.store.search_admin(query, limit=limit)
        if not rows:
            return "没有找到匹配记忆。"
        lines = [f"记忆搜索：{query or '全部'}"]
        for row in rows:
            record_id = str(row.get("record_id") or "")
            body = str(row.get("text") or "").strip().replace("\n", " ")
            lines.append(
                f"- [{row.get('record_type')}/{row.get('status')}] "
                f"{record_id}：{body[:120]}"
            )
        return "\n".join(lines)

    def detail_text(self, record_id: str) -> str:
        row = self.store.get_admin_record(record_id)
        if not row:
            return f"没有找到记忆：{record_id}"
        printable: dict[str, Any] = {}
        for key, value in row.items():
            if key in {"legacy_payload", "metadata"} and isinstance(value, str):
                try:
                    value = json.loads(value)
                except (TypeError, ValueError):
                    pass
            printable[key] = value
        return json.dumps(printable, ensure_ascii=False, indent=2, default=str)

    def remember(self, owner_token: str, text: str) -> str:
        clean = text.strip()
        if len(clean) < 2:
            return "内容太短。用法：/memory remember 归属 内容"
        owner_id = self._resolve_owner(owner_token)
        if owner_id is None:
            return "归属只能是：老大、姐姐、通用。"
        now = time.time()
        fact_id = "manual:" + uuid.uuid4().hex[:16]
        self.store.upsert_profile_fact(
            ProfileFact(
                fact_id=fact_id,
                owner_id=owner_id,
                kind="fact",
                text=clean,
                importance=5,
                pinned=True,
                status="active",
                source="manual_unified_memory",
                created_at=now,
                updated_at=now,
                visibility="shared",
                confidence=1.0,
            ),
            legacy_payload={"manual_owner_token": owner_token},
        )
        return f"已永久记住：{fact_id}"

    def edit(self, record_id: str, text: str) -> str:
        if not text.strip():
            return "修改后的内容不能为空。"
        if self.store.update_admin_record(record_id, text):
            return f"已修改：{record_id}"
        return f"没有找到记忆：{record_id}"

    def set_status(self, record_id: str, status: str) -> str:
        if status not in {"active", "pending", "rejected", "archived"}:
            raise ValueError(f"不支持的记忆状态: {status}")
        if self.store.set_admin_record_status(record_id, status):
            return f"已将 {record_id} 设为 {status}。"
        return f"没有找到记忆：{record_id}"

    def help_text(self) -> str:
        return (
            "统一记忆命令（仅老大可用）\n"
            "/memory status\n"
            "/memory search 关键词\n"
            "/memory detail 记忆ID\n"
            "/memory remember 老大|姐姐|通用 内容\n"
            "/memory edit 记忆ID 新内容\n"
            "/memory approve 记忆ID\n"
            "/memory reject 记忆ID\n"
            "/memory archive 记忆ID\n"
            "/memory forget 情景记忆数字ID\n"
            "/memory reflect\n"
            "/memory rebuild-index\n"
            "/memory rebuild-graph"
        )

    def _resolve_owner(self, token: str) -> str | None:
        clean = token.strip()
        if clean in {"通用", "共享", "shared"}:
            return "shared"
        for user_id, name in self.settings.tracked_users.items():
            aliases = {name, *self.settings.nicknames.get(user_id, [])}
            if clean in aliases:
                return user_id
        return None
