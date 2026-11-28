from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from .memory_models import MemoryEvent, ProfileFact, ShareCandidate
from .world_state import DogWorldStore


SCHEMA_VERSION = 3


class UnifiedMemoryStore:
    """统一保存近期原话、结构化事实、档案与跨主人分享账本。"""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=15
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._initialize_schema()
        self.dog_world = DogWorldStore(self._conn, self._lock)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS raw_turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    speaker_id TEXT NOT NULL,
                    recipient_id TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'shared',
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_raw_turns_speaker_time
                    ON raw_turns(speaker_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_raw_turns_expiry
                    ON raw_turns(expires_at);

                CREATE TABLE IF NOT EXISTS memory_events (
                    event_id TEXT PRIMARY KEY,
                    subject_id TEXT NOT NULL,
                    speaker_id TEXT NOT NULL,
                    recipient_id TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL,
                    canonical_fact TEXT NOT NULL,
                    raw_text TEXT NOT NULL DEFAULT '',
                    visibility TEXT NOT NULL DEFAULT 'shared',
                    event_time REAL NOT NULL,
                    observed_at REAL NOT NULL,
                    valid_until REAL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source_turn_id TEXT NOT NULL DEFAULT '',
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    supersedes TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_events_subject_time
                    ON memory_events(subject_id, observed_at DESC);
                CREATE INDEX IF NOT EXISTS idx_events_validity
                    ON memory_events(status, valid_until);

                CREATE TABLE IF NOT EXISTS profile_facts (
                    fact_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 3,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    source TEXT NOT NULL DEFAULT 'auto',
                    visibility TEXT NOT NULL DEFAULT 'shared',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    supersedes TEXT,
                    legacy_payload TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_profile_owner_status
                    ON profile_facts(owner_id, status, pinned DESC, importance DESC);

                CREATE TABLE IF NOT EXISTS episodic_memories (
                    memory_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.5,
                    status TEXT NOT NULL DEFAULT 'active',
                    source TEXT NOT NULL,
                    legacy_id TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_episode_source_legacy
                    ON episodic_memories(source, legacy_id);
                CREATE INDEX IF NOT EXISTS idx_episode_status_time
                    ON episodic_memories(status, updated_at DESC);

                CREATE TABLE IF NOT EXISTS reflection_runs (
                    batch_id TEXT PRIMARY KEY,
                    start_at REAL NOT NULL,
                    end_at REAL NOT NULL,
                    turn_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    memory_id TEXT,
                    created_at REAL NOT NULL,
                    error TEXT,
                    analysis_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_reflection_status_time
                    ON reflection_runs(status, end_at DESC);

                CREATE TABLE IF NOT EXISTS share_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    priority REAL NOT NULL,
                    created_at REAL NOT NULL,
                    not_before REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending',
                    disclosed_at REAL,
                    UNIQUE(event_id, target_id, version),
                    FOREIGN KEY(event_id) REFERENCES memory_events(event_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_share_target_pending
                    ON share_candidates(target_id, status, priority DESC, created_at);

                CREATE TABLE IF NOT EXISTS relay_events (
                    relay_event_id TEXT PRIMARY KEY,
                    relay_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    initiator_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_relay_id_time
                    ON relay_events(relay_id, created_at);

                CREATE TABLE IF NOT EXISTS remembered_works (
                    work_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    observation TEXT
                );
                CREATE TABLE IF NOT EXISTS work_share_sources (
                    source_id TEXT PRIMARY KEY,
                    work_id TEXT NOT NULL REFERENCES remembered_works(work_id),
                    person_id TEXT NOT NULL,
                    sent_at REAL NOT NULL,
                    evidence TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_work_sources_chronology
                    ON work_share_sources(work_id, sent_at DESC);
                CREATE TABLE IF NOT EXISTS work_quote_receipts (
                    source_id TEXT NOT NULL REFERENCES work_share_sources(source_id),
                    action_id TEXT PRIMARY KEY,
                    sent_at REAL NOT NULL,
                    evidence TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_work_quote_source
                    ON work_quote_receipts(source_id, sent_at DESC);

                CREATE TABLE IF NOT EXISTS work_mentions (
                    person_id TEXT NOT NULL,
                    work_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    action_id TEXT NOT NULL,
                    receipt_id TEXT,
                    baseline TEXT,
                    PRIMARY KEY(person_id, work_id),
                    UNIQUE(platform, action_id, work_id),
                    CHECK(receipt_id IS NULL OR length(receipt_id) > 0)
                );

                CREATE TABLE IF NOT EXISTS migration_ledger (
                    source TEXT NOT NULL,
                    legacy_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    migrated_at REAL NOT NULL,
                    details TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY(source, legacy_id)
                );
                """
            )
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(reflection_runs)")
            }
            if "analysis_json" not in columns:
                self._conn.execute("ALTER TABLE reflection_runs ADD COLUMN analysis_json TEXT NOT NULL DEFAULT '{}'")
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES('version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self._conn.commit()

    @staticmethod
    def _dump_json(value: dict[str, Any] | None) -> str:
        return json.dumps(value or {}, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _load_json(value: str | None) -> dict[str, Any]:
        if not value:
            return {}
        try:
            data = json.loads(value)
            return data if isinstance(data, dict) else {}
        except (TypeError, ValueError):
            return {}

    def record_raw_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        speaker_id: str,
        recipient_id: str,
        role: str,
        text: str,
        visibility: str,
        created_at: float | None = None,
        expires_at: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        clean = text.strip()
        if not clean:
            return False
        created = created_at or time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO raw_turns(
                    turn_id, session_id, speaker_id, recipient_id, role, text,
                    visibility, created_at, expires_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    session_id,
                    speaker_id,
                    recipient_id,
                    role,
                    clean,
                    visibility,
                    created,
                    expires_at,
                    self._dump_json(metadata),
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def project_verified_channel_turn(self, **turn: Any) -> bool:
        """Migrate a known source in place without generating another extraction."""
        metadata = turn["metadata"]
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            old = self.get_raw_turn(turn["turn_id"])
            if old is None:
                return self.record_raw_turn(**turn)
            for key in ("session_id", "speaker_id", "recipient_id", "role", "text", "created_at"):
                if old[key] != turn[key]:
                    raise ValueError(f"Conflicting channel memory source: {key}")
            prior = self._load_json(old["metadata"])
            for key in ("platform", "person_id", "account_uid", "conversation_id", "remote_message_id"):
                if prior.get(key) != metadata[key]:
                    raise ValueError(f"Conflicting channel memory provenance: {key}")
            if prior.get("delivery_action_id", metadata.get("delivery_action_id")) != metadata.get(
                "delivery_action_id"
            ):
                raise ValueError("A channel turn cannot acquire a different delivery action")
            merged = self._dump_json({**prior, **metadata})
            if old["visibility"] != turn["visibility"] or old["metadata"] != merged:
                self._conn.execute(
                    "UPDATE raw_turns SET visibility=?, metadata=? WHERE turn_id=?",
                    (turn["visibility"], merged, turn["turn_id"]),
                )
            return False

    def latest_shared_turns(
        self,
        *,
        exclude_speaker_id: str,
        since: float,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Return recent shared transcript rows outside the current private chat.

        The argument name is kept for compatibility with existing callers.  A
        private conversation is identified by either participant, so both the
        speaker and recipient are excluded.  Keeping both roles here is
        important: a shared transcript must preserve what the dog said as well
        as what the other person said.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM raw_turns
                WHERE speaker_id<>?
                  AND recipient_id<>?
                  AND visibility='shared'
                  AND created_at>=?
                  AND (expires_at IS NULL OR expires_at>?)
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (
                    exclude_speaker_id,
                    exclude_speaker_id,
                    since,
                    time.time(),
                    max(1, limit),
                ),
            ).fetchall()
        return [dict(row) for row in rows]

    def latest_group_turns(
        self,
        *,
        group_id: str | None,
        since: float,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Return recent raw turns from one group, including speaker metadata."""
        session_id = f"group:{str(group_id or '').strip()}"
        if group_id is None:
            where_session = "session_id LIKE 'group:%'"
            params: tuple[Any, ...] = (since, time.time(), max(1, limit))
        elif session_id == "group:":
            return []
        else:
            where_session = "session_id=?"
            params = (session_id, since, time.time(), max(1, limit))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM raw_turns
                WHERE {where_session} AND visibility='shared' AND created_at>=?
                  AND (expires_at IS NULL OR expires_at>?)
                ORDER BY created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_raw_turn(self, turn_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM raw_turns WHERE turn_id=?", (turn_id,)
            ).fetchone()
        return dict(row) if row else None

    def latest_own_turns(
        self,
        *,
        speaker_id: str,
        since: float,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM raw_turns
                WHERE role='user' AND speaker_id=?
                  AND (visibility='shared' OR visibility=?)
                  AND created_at>=?
                  AND (expires_at IS NULL OR expires_at>?)
                ORDER BY created_at DESC LIMIT ?
                """,
                (
                    speaker_id,
                    f"private:{speaker_id}",
                    since,
                    time.time(),
                    max(1, limit),
                ),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_raw_turns_for_speaker(
        self,
        *,
        speaker_id: str,
        visibility: str,
        since: float,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM raw_turns
                WHERE speaker_id=? AND visibility=?
                  AND created_at>=?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (speaker_id, visibility, since, max(1, limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_raw_turns_for_session(
        self,
        *,
        session_id: str,
        visibility: str,
        since: float,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Return a bounded chronological window for a shared conversation."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM raw_turns
                WHERE session_id=? AND visibility=? AND created_at>=?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (session_id, visibility, since, max(1, limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def recent_person_dialogue(
        self, *, person_id: str, self_person_id: str = "xiaojinmao",
        since: float, until: float, limit: int = 80, platform: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read one person's latest dialogue across windows, preserving provenance."""
        if not person_id or person_id == self_person_id or since > until or limit < 1:
            raise ValueError("Invalid person dialogue scope")
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT rowid AS dialogue_order, * FROM raw_turns
                    WHERE ((role='user' AND speaker_id=? AND recipient_id=?)
                        OR (role='assistant' AND speaker_id=? AND recipient_id=?))
                      AND visibility IN ('shared', ?)
                      AND (? IS NULL OR json_extract(metadata, '$.platform')=?)
                      AND created_at>=? AND created_at<=?
                      AND (expires_at IS NULL OR expires_at>?)
                    ORDER BY created_at DESC, rowid DESC LIMIT ?
                ) ORDER BY created_at ASC, dialogue_order ASC
                """,
                (person_id, self_person_id, self_person_id, person_id,
                 f"private:{person_id}", platform, platform, since, until, until, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_event(self, event: MemoryEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memory_events(
                    event_id, subject_id, speaker_id, recipient_id, kind,
                    canonical_fact, raw_text, visibility, event_time, observed_at,
                    valid_until, confidence, source_turn_id, version, status,
                    supersedes, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    canonical_fact=excluded.canonical_fact,
                    raw_text=excluded.raw_text,
                    visibility=excluded.visibility,
                    valid_until=excluded.valid_until,
                    confidence=excluded.confidence,
                    version=excluded.version,
                    status=excluded.status,
                    supersedes=excluded.supersedes,
                    metadata=excluded.metadata
                """,
                (
                    event.event_id,
                    event.subject_id,
                    event.speaker_id,
                    event.recipient_id,
                    event.kind,
                    event.canonical_fact,
                    event.raw_text,
                    event.visibility,
                    event.event_time,
                    event.observed_at,
                    event.valid_until,
                    event.confidence,
                    event.source_turn_id,
                    event.version,
                    event.status,
                    event.supersedes,
                    self._dump_json(event.metadata),
                ),
            )
            self._conn.commit()

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_events WHERE event_id=?", (event_id,)
            ).fetchone()
        return dict(row) if row else None

    def recent_share_experiences(
        self, recipient_id: str, *, limit: int = 8, message_ids=()
    ) -> list[dict[str, Any]]:
        """Read private dog-owned shares only for their actual recipient."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_events WHERE kind='pet_share' AND recipient_id=? "
                "AND status='active' ORDER BY event_time DESC LIMIT ?",
                (str(recipient_id), max(1, min(50, int(limit)))),
            ).fetchall()
            focused = tuple(dict.fromkeys(str(value) for value in message_ids if value))
            if len(focused) > 50:
                raise ValueError("Too many referenced share messages in one turn")
            if focused:
                rows += self._conn.execute(
                    "SELECT * FROM memory_events WHERE kind='pet_share' AND recipient_id=? "
                    "AND status='active' AND json_extract(metadata, '$.share_experience.message_id') "
                    "IN (" + ",".join("?" for _ in focused) + ")",
                    (str(recipient_id), *focused),
                ).fetchall()
        unique = {row["event_id"]: dict(row) for row in rows}
        return list(unique.values())

    def recent_events(
        self,
        *,
        viewer_id: str,
        subject_id: str | None = None,
        since: float | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        clauses = ["status='active'", "(valid_until IS NULL OR valid_until>?)"]
        params: list[Any] = [time.time()]
        clauses.append("(visibility='shared' OR subject_id=? OR speaker_id=?)")
        params.extend([viewer_id, viewer_id])
        if subject_id:
            clauses.append("subject_id=?")
            params.append(subject_id)
        if since is not None:
            clauses.append("observed_at>=?")
            params.append(since)
        params.append(max(1, limit))
        sql = (
            "SELECT * FROM memory_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY observed_at DESC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def supersede_active_plan(
        self,
        *,
        subject_id: str,
        topic_key: str,
        resolved_by_event_id: str,
        exclude_event_id: str = "",
    ) -> int:
        """Retire only the exact pending plan that later evidence resolves."""
        normalized_topic = str(topic_key or "").strip()
        if not normalized_topic:
            return 0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, metadata
                FROM memory_events
                WHERE subject_id=? AND kind='plan' AND status='active'
                """,
                (str(subject_id),),
            ).fetchall()
            matched_ids = []
            for row in rows:
                event_id = str(row["event_id"] or "")
                if not event_id or event_id == exclude_event_id:
                    continue
                metadata = self._load_json(row["metadata"])
                if str(metadata.get("topic_key") or "").strip() == normalized_topic:
                    matched_ids.append(event_id)
            if not matched_ids:
                return 0
            self._conn.executemany(
                """
                UPDATE memory_events
                SET status='superseded', supersedes=?
                WHERE event_id=?
                """,
                [(str(resolved_by_event_id), event_id) for event_id in matched_ids],
            )
            self._conn.commit()
        return len(matched_ids)

    def recent_group_events(
        self,
        *,
        viewer_id: str,
        since: float,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Return active facts extracted from group-scoped shared sessions."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_events
                WHERE status='active'
                  AND (valid_until IS NULL OR valid_until>?)
                  AND visibility='shared'
                  AND subject_id LIKE 'group:%'
                  AND observed_at>=?
                ORDER BY observed_at DESC
                LIMIT ?
                """,
                (time.time(), since, max(1, limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_profile_fact(
        self, fact: ProfileFact, legacy_payload: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO profile_facts(
                    fact_id, owner_id, kind, text, importance, pinned, status,
                    source, visibility, confidence, created_at, updated_at,
                    supersedes, legacy_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fact_id) DO UPDATE SET
                    owner_id=excluded.owner_id,
                    kind=excluded.kind,
                    text=excluded.text,
                    importance=excluded.importance,
                    pinned=excluded.pinned,
                    status=excluded.status,
                    source=excluded.source,
                    visibility=excluded.visibility,
                    confidence=excluded.confidence,
                    updated_at=excluded.updated_at,
                    supersedes=excluded.supersedes,
                    legacy_payload=excluded.legacy_payload
                """,
                (
                    fact.fact_id,
                    fact.owner_id,
                    fact.kind,
                    fact.text,
                    fact.importance,
                    int(fact.pinned),
                    fact.status,
                    fact.source,
                    fact.visibility,
                    fact.confidence,
                    fact.created_at,
                    fact.updated_at,
                    fact.supersedes,
                    self._dump_json(legacy_payload),
                ),
            )
            self._conn.commit()

    def profile_facts(
        self,
        *,
        owner_ids: Iterable[str] | None = None,
        statuses: Iterable[str] = ("active",),
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        owners = list(owner_ids or [])
        states = list(statuses)
        if owners:
            clauses.append(f"owner_id IN ({','.join('?' for _ in owners)})")
            params.extend(owners)
        if states:
            clauses.append(f"status IN ({','.join('?' for _ in states)})")
            params.extend(states)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM profile_facts"
                + where
                + " ORDER BY pinned DESC, importance DESC, updated_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_profile_fact(self, fact_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM profile_facts WHERE fact_id=?", (fact_id,)
            ).fetchone()
        return dict(row) if row else None

    def upsert_episodic_memory(
        self,
        *,
        memory_id: str,
        text: str,
        importance: float,
        status: str,
        source: str,
        legacy_id: str | None,
        created_at: float,
        updated_at: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        clean = text.strip()
        if not clean:
            raise ValueError("情景记忆正文不能为空")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO episodic_memories(
                    memory_id, text, importance, status, source, legacy_id,
                    created_at, updated_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    text=excluded.text,
                    importance=excluded.importance,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    metadata=excluded.metadata
                """,
                (
                    memory_id,
                    clean,
                    importance,
                    status,
                    source,
                    legacy_id,
                    created_at,
                    updated_at,
                    self._dump_json(metadata),
                ),
            )
            self._conn.commit()

    def episodic_by_legacy_ids(
        self, source: str, legacy_ids: Iterable[str]
    ) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(str(item) for item in legacy_ids))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM episodic_memories
                WHERE source=? AND legacy_id IN ({placeholders}) AND status='active'
                """,
                [source, *ids],
            ).fetchall()
        return {str(row["legacy_id"]): dict(row) for row in rows}

    def conversation_turns_since(
        self, since: float, limit: int = 120
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM raw_turns
                WHERE visibility='shared' AND created_at>?
                  AND role IN ('user', 'assistant')
                ORDER BY created_at ASC LIMIT ?
                """,
                (since, max(1, limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def latest_reflection_end(self) -> float:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT MAX(end_at) AS end_at FROM reflection_runs
                WHERE status IN ('completed', 'skipped')
                """
            ).fetchone()
        return float(row["end_at"] or 0.0) if row else 0.0

    def record_reflection_run(
        self,
        *,
        batch_id: str,
        start_at: float,
        end_at: float,
        turn_count: int,
        status: str,
        memory_id: str | None = None,
        error: str | None = None,
        analysis: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reflection_runs(
                    batch_id, start_at, end_at, turn_count, status,
                    memory_id, created_at, error, analysis_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id) DO UPDATE SET
                    status=excluded.status,
                    memory_id=excluded.memory_id,
                    error=excluded.error,
                    analysis_json=excluded.analysis_json
                """,
                (
                    batch_id,
                    start_at,
                    end_at,
                    turn_count,
                    status,
                    memory_id,
                    time.time(),
                    error,
                    self._dump_json(analysis),
                ),
            )
            self._conn.commit()

    def queue_share_candidate(self, candidate: ShareCandidate) -> bool:
        with self._lock:
            self._conn.execute(
                """
                UPDATE share_candidates
                SET status='superseded'
                WHERE event_id=? AND target_id=? AND status='pending' AND version<?
                """,
                (candidate.event_id, candidate.target_id, candidate.version),
            )
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO share_candidates(
                    candidate_id, event_id, subject_id, target_id, topic,
                    priority, created_at, not_before, expires_at, version,
                    status, disclosed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    candidate.event_id,
                    candidate.subject_id,
                    candidate.target_id,
                    candidate.topic,
                    candidate.priority,
                    candidate.created_at,
                    candidate.not_before,
                    candidate.expires_at,
                    candidate.version,
                    candidate.status,
                    candidate.disclosed_at,
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def pending_share_candidate(
        self,
        target_id: str,
        now: float | None = None,
        max_age_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        current = now or time.time()
        max_age = max(60.0, float(max_age_seconds or 0))
        with self._lock:
            self._conn.execute(
                """
                UPDATE share_candidates
                SET status='expired'
                WHERE status='pending'
                  AND (expires_at<=? OR created_at<=?)
                """,
                (current, current - max_age),
            )
            row = self._conn.execute(
                """
                SELECT c.*, e.kind, e.visibility, e.canonical_fact,
                       e.speaker_id, e.recipient_id, e.event_time, e.source_turn_id
                FROM share_candidates c
                JOIN memory_events e ON e.event_id=c.event_id
                WHERE c.target_id=?
                  AND c.status='pending'
                  AND c.not_before<=?
                  AND c.expires_at>?
                  AND e.status='active'
                  AND e.visibility='shared'
                  AND (e.valid_until IS NULL OR e.valid_until>?)
                ORDER BY c.priority DESC, c.created_at ASC
                LIMIT 1
                """,
                (target_id, current, current, current),
            ).fetchone()
            self._conn.commit()
        return dict(row) if row else None

    def mark_candidate_disclosed(
        self, candidate_id: str, disclosed_at: float | None = None
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE share_candidates
                SET status='disclosed', disclosed_at=?
                WHERE candidate_id=? AND status='pending'
                """,
                (disclosed_at or time.time(), candidate_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_candidate_disclosed_for_target(
        self,
        *,
        candidate_id: str,
        target_id: str,
        disclosed_at: float | None = None,
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE share_candidates
                SET status='disclosed', disclosed_at=?
                WHERE candidate_id=? AND target_id=? AND status='pending'
                """,
                (disclosed_at or time.time(), candidate_id, target_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def mark_related_candidates_disclosed(
        self, *, target_id: str, event_ids: Iterable[str]
    ) -> int:
        ids = list(dict.fromkeys(event_ids))
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            cur = self._conn.execute(
                f"""
                UPDATE share_candidates
                SET status='disclosed', disclosed_at=?
                WHERE target_id=? AND status='pending'
                  AND event_id IN ({placeholders})
                """,
                [time.time(), target_id, *ids],
            )
            self._conn.commit()
            return cur.rowcount

    def record_relay_event(
        self,
        *,
        relay_event_id: str,
        relay_id: str,
        stage: str,
        initiator_id: str,
        target_id: str,
        text: str,
        created_at: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO relay_events(
                    relay_event_id, relay_id, stage, initiator_id, target_id,
                    text, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    relay_event_id,
                    relay_id,
                    stage,
                    initiator_id,
                    target_id,
                    text.strip(),
                    created_at or time.time(),
                    self._dump_json(metadata),
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def recent_completed_relay_events(
        self,
        *,
        initiator_id: str,
        since: float,
        limit: int = 1,
    ) -> list[dict[str, Any]]:
        """Return only freshly completed relays for the initiator's live context."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT relay_event_id, relay_id, initiator_id, target_id, text,
                       created_at, metadata
                FROM relay_events
                WHERE initiator_id=? AND stage='completed' AND created_at>=?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (str(initiator_id), float(since), max(1, int(limit))),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_work_share(
        self, *, work_id: str, title: str, source: dict[str, Any],
        observation: dict[str, Any] | None,
    ) -> None:
        """Keep one work with source-bearing records for every authenticated share."""
        source_id = source["source_event_id"]
        person_id = source["person_id"]
        sent_at = source["sent_at"]
        source_json = self._dump_json(source)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO remembered_works VALUES (?, ?, ?) "
                "ON CONFLICT(work_id) DO UPDATE SET "
                "title=CASE WHEN title='' THEN excluded.title ELSE title END, "
                "observation=CASE WHEN json_extract(observation, '$.status')='succeeded' "
                "AND json_extract(excluded.observation, '$.status') IS NOT 'succeeded' "
                "THEN observation ELSE COALESCE(excluded.observation, observation) END "
                "WHERE (title='' AND excluded.title<>'') OR "
                "(excluded.observation IS NOT NULL AND excluded.observation IS NOT observation "
                "AND (json_extract(observation, '$.status') IS NOT 'succeeded' "
                "OR json_extract(excluded.observation, '$.status')='succeeded'))",
                (work_id, title, self._dump_json(observation) if observation else None),
            )
            self._conn.execute(
                "INSERT INTO work_share_sources VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(source_id) DO NOTHING",
                (source_id, work_id, person_id, sent_at, source_json),
            )
            row = self._conn.execute(
                "SELECT work_id, evidence FROM work_share_sources WHERE source_id=?",
                (source_id,),
            ).fetchone()
            if tuple(row) == (work_id, source_json):
                return

            # A history read has its own observation time, independent of the message.
            prior_source = json.loads(row["evidence"])
            if "observed_at" in prior_source and "observed_at" in source:
                replay = {**source, "observed_at": prior_source["observed_at"]}
                if tuple(row) == (work_id, self._dump_json(replay)):
                    return
            raise ValueError("A work share cannot change its verified source")

    def record_work_quote(
        self, *, source_id: str, action_id: str, sent_at: float, evidence: dict[str, Any]
    ) -> None:
        """Attach independently confirmed quote evidence to the original share."""
        value = (source_id, sent_at, self._dump_json(evidence))
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO work_quote_receipts VALUES (?, ?, ?, ?) "
                "ON CONFLICT(action_id) DO NOTHING",
                (source_id, action_id, *value[1:]),
            )
            row = self._conn.execute(
                "SELECT source_id, sent_at, evidence FROM work_quote_receipts WHERE action_id=?",
                (action_id,),
            ).fetchone()
            if tuple(row) != value:
                raise ValueError("A work quote cannot change its confirmed receipt")

    def remembered_works(
        self, *, since: float, until: float, query: str = "", limit: int = 30,
        proactive_target: str | None = None, person_id: str | None = None,
        explicit_reference: str = "", inbound_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Read durable work evidence for either channel and preserve source ownership."""
        with self._lock:
            works = self._conn.execute(
                """
                SELECT w.*, MAX(s.sent_at) AS last_shared_at
                FROM remembered_works w JOIN work_share_sources s USING (work_id)
                WHERE s.sent_at<=? AND (? IS NULL OR s.person_id=?)
                  AND (NOT ? OR COALESCE(json_extract(s.evidence, '$.direction'), 'inbound')='inbound')
                  AND (s.sent_at>=? OR (w.title<>'' AND instr(lower(?), lower(w.title))>0)
                       OR (?<>'' AND instr(lower(COALESCE(
                           json_extract(w.observation, '$.content.overall'), '')), lower(?))>0)
                       OR instr(?, w.work_id)>0)
                  AND (? IS NULL OR (
                      json_extract(w.observation, '$.status')='succeeded'
                      AND NOT EXISTS (
                          SELECT 1 FROM work_mentions m
                          WHERE m.person_id=? AND m.work_id=w.work_id
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM work_quote_receipts q
                          JOIN work_share_sources origin ON origin.source_id=q.source_id
                          WHERE origin.work_id=w.work_id AND origin.person_id=?
                      )
                  ))
                GROUP BY w.work_id
                ORDER BY (instr(?, w.work_id)>0
                         OR (w.title<>'' AND instr(lower(?), lower(w.title))>0)
                         OR (?<>'' AND instr(lower(COALESCE(
                           json_extract(w.observation, '$.content.overall'), '')), lower(?))>0)) DESC,
                         MAX(s.person_id=?) DESC, last_shared_at DESC, w.work_id
                LIMIT ?
                """,
                (until, person_id, person_id, inbound_only, since, query, explicit_reference,
                 explicit_reference, query, proactive_target, proactive_target,
                 proactive_target, query, query, explicit_reference, explicit_reference,
                 proactive_target, limit),
            ).fetchall()
            result = []
            for work in works:
                work_id = work["work_id"]
                share_rows = self._conn.execute(
                    "SELECT evidence FROM work_share_sources WHERE work_id=? AND sent_at<=? "
                    "ORDER BY sent_at DESC, source_id",
                    (work_id, until),
                ).fetchall()
                quote_rows = self._conn.execute(
                    "SELECT q.evidence FROM work_quote_receipts q "
                    "JOIN work_share_sources s ON s.source_id=q.source_id "
                    "WHERE s.work_id=? AND q.sent_at<=? ORDER BY q.sent_at DESC, q.action_id",
                    (work_id, until),
                ).fetchall()
                result.append({
                    "work_id": work_id,
                    "title": work["title"],
                    "observation": json.loads(work["observation"]) if work["observation"] else None,
                    "shares": [json.loads(row["evidence"]) for row in share_rows],
                    "quotes": [json.loads(row["evidence"]) for row in quote_rows],
                })
        return result

    def reserve_work_mention(
        self, *, person_id: str, work_id: str, platform: str, action_id: str,
        baseline: dict[str, Any] | None = None,
    ) -> bool:
        """Claim a work before sending. A different action cannot reuse the claim."""
        if not all((person_id, work_id, action_id)) or platform not in {"qq", "douyin"}:
            raise ValueError("A work mention requires a person, work, and channel action")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO work_mentions(person_id,work_id,platform,action_id,baseline) "
                "SELECT ?, ?, ?, ?, ? WHERE NOT EXISTS ("
                "SELECT 1 FROM work_quote_receipts q JOIN work_share_sources s "
                "ON s.source_id=q.source_id WHERE s.person_id=? AND s.work_id=?) "
                "ON CONFLICT(person_id, work_id) DO NOTHING",
                (person_id, work_id, platform, action_id,
                 self._dump_json(baseline) if baseline is not None else None,
                 person_id, work_id),
            )
            row = self._conn.execute(
                "SELECT platform, action_id, receipt_id FROM work_mentions "
                "WHERE person_id=? AND work_id=?",
                (person_id, work_id),
            ).fetchone()
        return row is not None and tuple(row) == (platform, action_id, None)

    def pending_work_mentions(self, platform: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM work_mentions WHERE platform=? AND receipt_id IS NULL",
                (platform,),
            ).fetchall()
        return [dict(row) for row in rows]

    def settle_work_mention(
        self, *, person_id: str, work_id: str, platform: str, action_id: str,
        outcome: str, receipt_id: str | None = None,
    ) -> bool:
        """Apply scoped delivery evidence. Unknown outcomes never free the work."""
        if outcome == "unknown" and receipt_id is None:
            return False
        if outcome not in {"delivered", "not_sent"} or bool(receipt_id) != (outcome == "delivered"):
            raise ValueError("A delivered work mention requires a remote receipt")
        key = (person_id, work_id, platform, action_id)
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT receipt_id FROM work_mentions "
                "WHERE person_id=? AND work_id=? AND platform=? AND action_id=?",
                key,
            ).fetchone()
            if row is None:
                return False
            if row["receipt_id"] is not None:
                if outcome == "delivered" and row["receipt_id"] == receipt_id:
                    return True
                raise ValueError("A confirmed work mention cannot be changed")
            if outcome == "not_sent":
                cursor = self._conn.execute(
                    "DELETE FROM work_mentions WHERE person_id=? AND work_id=? "
                    "AND platform=? AND action_id=? AND receipt_id IS NULL",
                    key,
                )
            else:
                cursor = self._conn.execute(
                    "UPDATE work_mentions SET receipt_id=? WHERE person_id=? AND work_id=? "
                    "AND platform=? AND action_id=? AND receipt_id IS NULL",
                    (receipt_id, *key),
                )
            if cursor.rowcount != 1:
                raise RuntimeError("Work mention changed during reconciliation")
        return True

    def record_migration(
        self,
        *,
        source: str,
        legacy_id: str,
        target_id: str,
        status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO migration_ledger(
                    source, legacy_id, target_id, status, migrated_at, details
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    source,
                    legacy_id,
                    target_id,
                    status,
                    time.time(),
                    self._dump_json(details),
                ),
            )
            self._conn.commit()

    def migration_target(self, source: str, legacy_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT target_id FROM migration_ledger
                WHERE source=? AND legacy_id=? AND status='completed'
                """,
                (source, legacy_id),
            ).fetchone()
        return str(row["target_id"]) if row else None

    def migration_status(self, source: str, legacy_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT status FROM migration_ledger
                WHERE source=? AND legacy_id=?
                """,
                (source, legacy_id),
            ).fetchone()
        return str(row["status"]) if row else None

    def search_admin(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        pattern = f"%{query.strip()}%"
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT 'profile' AS record_type, fact_id AS record_id,
                       owner_id AS subject_id, kind, text, status, updated_at AS ts
                FROM profile_facts WHERE text LIKE ?
                UNION ALL
                SELECT 'event', event_id, subject_id, kind,
                       canonical_fact, status, observed_at
                FROM memory_events WHERE canonical_fact LIKE ? OR raw_text LIKE ?
                UNION ALL
                SELECT 'episodic', memory_id, 'shared', source,
                       text, status, updated_at
                FROM episodic_memories WHERE text LIKE ?
                ORDER BY ts DESC LIMIT ?
                """,
                (pattern, pattern, pattern, pattern, max(1, limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_admin_record(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT *, 'profile' AS record_type FROM profile_facts WHERE fact_id=?",
                (record_id,),
            ).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT *, 'event' AS record_type FROM memory_events WHERE event_id=?",
                    (record_id,),
                ).fetchone()
            if row is None:
                row = self._conn.execute(
                    """
                    SELECT *, 'episodic' AS record_type
                    FROM episodic_memories WHERE memory_id=?
                    """,
                    (record_id,),
                ).fetchone()
        return dict(row) if row else None

    def update_admin_record(self, record_id: str, text: str) -> bool:
        clean = text.strip()
        if not clean:
            return False
        with self._lock:
            cur = self._conn.execute(
                "UPDATE profile_facts SET text=?, updated_at=? WHERE fact_id=?",
                (clean, time.time(), record_id),
            )
            if cur.rowcount == 0:
                cur = self._conn.execute(
                    """
                    UPDATE memory_events
                    SET canonical_fact=?, version=version+1, observed_at=?
                    WHERE event_id=?
                    """,
                    (clean, time.time(), record_id),
                )
            if cur.rowcount == 0:
                cur = self._conn.execute(
                    """
                    UPDATE episodic_memories SET text=?, updated_at=?
                    WHERE memory_id=?
                    """,
                    (clean, time.time(), record_id),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def set_admin_record_status(self, record_id: str, status: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE profile_facts SET status=?, updated_at=? WHERE fact_id=?",
                (status, time.time(), record_id),
            )
            if cur.rowcount == 0:
                cur = self._conn.execute(
                    "UPDATE memory_events SET status=? WHERE event_id=?",
                    (status, record_id),
                )
            if cur.rowcount == 0:
                cur = self._conn.execute(
                    """
                    UPDATE episodic_memories SET status=?, updated_at=?
                    WHERE memory_id=?
                    """,
                    (status, time.time(), record_id),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def admin_stats(self) -> dict[str, int]:
        with self._lock:
            tables = {
                "raw_turns": "raw_turns",
                "events": "memory_events",
                "profiles": "profile_facts",
                "episodic": "episodic_memories",
                "share_pending": "share_candidates WHERE status='pending'",
                "reflections_failed": "reflection_runs WHERE status='failed'",
                "migrations": "migration_ledger WHERE status='completed'",
            }
            result: dict[str, int] = {}
            for key, expression in tables.items():
                row = self._conn.execute(
                    f"SELECT COUNT(*) AS count FROM {expression}"
                ).fetchone()
                result[key] = int(row["count"] or 0)
        return result

    def cleanup_expired_raw_turns(self, now: float | None = None) -> int:
        with self._lock:
            self._conn.execute(
                "UPDATE reflection_runs SET analysis_json='{}' "
                "WHERE json_extract(analysis_json, '$.expires_at')<=?",
                (now or time.time(),),
            )
            cur = self._conn.execute(
                "DELETE FROM raw_turns WHERE expires_at IS NOT NULL AND expires_at<=?",
                (now or time.time(),),
            )
            self._conn.commit()
            return cur.rowcount

    def compact_reflected_shared_turns(self, *, cutoff: float, limit: int = 500) -> int:
        """Drop old shared evidence only after a reflection window covered it."""
        with self._lock:
            ids = self._conn.execute(
                """
                SELECT r.turn_id
                FROM raw_turns AS r
                WHERE r.visibility='shared'
                  AND r.created_at<?
                  AND EXISTS (
                    SELECT 1 FROM reflection_runs AS f
                    WHERE f.status IN ('completed', 'skipped')
                      AND f.end_at>=r.created_at
                  )
                ORDER BY r.created_at ASC
                LIMIT ?
                """,
                (float(cutoff), max(1, int(limit))),
            ).fetchall()
            if not ids:
                return 0
            cur = self._conn.executemany(
                "DELETE FROM raw_turns WHERE turn_id=?",
                [(row["turn_id"],) for row in ids],
            )
            self._conn.commit()
            return cur.rowcount
