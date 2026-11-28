from __future__ import annotations

import re


_SYSTEM_BLOCK_RE = re.compile(
    r"<system_reminder>.*?</system_reminder>", re.IGNORECASE | re.DOTALL
)
_QUOTE_NOTICE_RE = re.compile(
    r"\[系统提示：以上引用的消息是你\(助手\)之前发送的内容，不是用户说的话\]"
)


class PrivacyService:
    def __init__(
        self,
        tracked_users: dict[str, str],
        nicknames: dict[str, list[str]],
    ):
        self.tracked_users = tracked_users
        self.nicknames = nicknames

    @staticmethod
    def clean_user_text(text: str) -> str:
        cleaned = _SYSTEM_BLOCK_RE.sub("", text or "")
        cleaned = _QUOTE_NOTICE_RE.sub("", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def visibility_for(self, speaker_id: str, text: str) -> str:
        """普通内容默认共享，明确要求不告诉另一位时转为说话人私密。"""
        clean = self.clean_user_text(text)
        other_ids = [uid for uid in self.tracked_users if uid != speaker_id]
        for other_id in other_ids:
            aliases = self.nicknames.get(other_id, []) + [
                self.tracked_users.get(other_id, "")
            ]
            for alias in {item for item in aliases if item}:
                escaped = re.escape(alias)
                patterns = (
                    rf"别告诉{escaped}",
                    rf"不要告诉{escaped}",
                    rf"不许告诉{escaped}",
                    rf"别和{escaped}说",
                    rf"不要和{escaped}说",
                    rf"瞒着{escaped}",
                )
                if any(re.search(pattern, clean) for pattern in patterns):
                    return f"private:{speaker_id}"
        return "shared"

    @staticmethod
    def can_view(visibility: str, viewer_id: str) -> bool:
        if visibility == "shared":
            return True
        if visibility.startswith("private:"):
            return visibility.partition(":")[2] == viewer_id
        return False

