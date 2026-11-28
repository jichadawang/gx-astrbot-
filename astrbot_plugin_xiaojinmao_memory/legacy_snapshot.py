from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any


class LegacySnapshotError(RuntimeError):
    pass


class LegacySnapshotService:
    """首次冷启动时复制 LivingMemory 的成熟数据库与索引。"""

    SQLITE_FILES = (
        "livingmemory.db",
        "livingmemory_graph_documents.db",
        "conversations.db",
    )
    INDEX_FILES = (
        "livingmemory.index",
        "livingmemory_graph.index",
    )
    OPTIONAL_FILES = (
        "decay_state.json",
        ".plugin_version",
    )

    def __init__(self, source_dir: Path, target_dir: Path):
        self.source_dir = source_dir
        self.target_dir = target_dir
        self.marker_path = target_dir / "legacy_snapshot.json"

    @staticmethod
    def _sqlite_backup(source: Path, target: Path) -> None:
        source_uri = f"file:{source.as_posix()}?mode=ro"
        with sqlite3.connect(source_uri, uri=True, timeout=30) as src:
            with sqlite3.connect(target, timeout=30) as dst:
                src.backup(dst)
                check = dst.execute("PRAGMA quick_check").fetchone()
                if not check or check[0] != "ok":
                    raise LegacySnapshotError(
                        f"SQLite 快照完整性检查失败: {target.name}"
                    )

    def is_ready(self) -> bool:
        required = (*self.SQLITE_FILES, *self.INDEX_FILES)
        return self.marker_path.exists() and all(
            (self.target_dir / name).exists() for name in required
        )

    def prepare_once(self) -> dict[str, Any]:
        if self.is_ready():
            return {"status": "already_ready", "target": str(self.target_dir)}
        if not self.source_dir.exists():
            raise LegacySnapshotError(
                f"旧 LivingMemory 数据目录不存在: {self.source_dir}"
            )

        missing = [
            name
            for name in (*self.SQLITE_FILES, *self.INDEX_FILES)
            if not (self.source_dir / name).exists()
        ]
        if missing:
            raise LegacySnapshotError(
                "旧 LivingMemory 数据不完整，缺少: " + ", ".join(missing)
            )

        self.target_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        try:
            for name in self.SQLITE_FILES:
                self._sqlite_backup(
                    self.source_dir / name,
                    self.target_dir / name,
                )
                copied.append(name)
            for name in self.INDEX_FILES:
                shutil.copy2(self.source_dir / name, self.target_dir / name)
                copied.append(name)
            for name in self.OPTIONAL_FILES:
                source = self.source_dir / name
                if source.exists():
                    shutil.copy2(source, self.target_dir / name)
                    copied.append(name)
            source_stopwords = self.source_dir / "stopwords"
            target_stopwords = self.target_dir / "stopwords"
            if source_stopwords.exists() and not target_stopwords.exists():
                shutil.copytree(source_stopwords, target_stopwords)
                copied.append("stopwords")
        except Exception as exc:
            raise LegacySnapshotError(f"旧记忆快照失败: {exc}") from exc

        payload = {
            "status": "completed",
            "source": str(self.source_dir),
            "target": str(self.target_dir),
            "copied": copied,
            "created_at": time.time(),
            "requires_old_plugin_disabled": True,
        }
        self.marker_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload
