"""Versioned dog-owned attributes; private conversation inference is not authority."""

from __future__ import annotations

import hashlib
import json
import math
import time

from astrbot.core.utils.xiaojinmao_world_contract import (
    WORLD_ACTIONS,
    WorldConflict,
    validate_facts,
)


class DogWorldStore:
    def __init__(self, connection, lock):
        self.connection, self.lock = connection, lock
        with lock, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS dog_world_head (
                    dog_id TEXT PRIMARY KEY, revision INTEGER NOT NULL
                );
                INSERT OR IGNORE INTO dog_world_head VALUES ('xiaojinmao', 0);
                CREATE TABLE IF NOT EXISTS dog_world_events (
                    event_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                    occurred_at REAL NOT NULL, recorded_at REAL NOT NULL,
                    action TEXT NOT NULL, source_id TEXT NOT NULL,
                    reason TEXT NOT NULL, fingerprint TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dog_world_facts (
                    fact_id INTEGER PRIMARY KEY, attribute_key TEXT NOT NULL,
                    value TEXT NOT NULL, scope TEXT NOT NULL, context_id TEXT NOT NULL,
                    valid_from REAL NOT NULL, valid_until REAL,
                    event_id TEXT NOT NULL REFERENCES dog_world_events(event_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_dog_world_current
                    ON dog_world_facts(attribute_key) WHERE valid_until IS NULL;
                CREATE INDEX IF NOT EXISTS idx_dog_world_time ON dog_world_facts(valid_from, valid_until);
            """)

    def snapshot(self, *, at=None, context_id=None):
        at = time.time() if at is None else float(at)
        if not math.isfinite(at):
            raise ValueError("World observation time must be finite")
        with self.lock:
            revision = self.connection.execute(
                "SELECT revision FROM dog_world_head WHERE dog_id='xiaojinmao'"
            ).fetchone()[0]
            rows = self.connection.execute(
                "SELECT attribute_key AS key,value,scope,context_id,valid_from,event_id "
                "FROM dog_world_facts WHERE valid_from<=? AND (valid_until IS NULL OR valid_until>?) ORDER BY attribute_key",
                (at, at),
            ).fetchall()
        facts = [
            dict(row)
            for row in rows
            if row["scope"] != "activity"
            or context_id is None
            or row["context_id"] == context_id
        ]
        return {"revision": revision, "at": at, "facts": facts}

    def apply(
        self,
        *,
        event_id,
        expected_revision,
        facts,
        source_id,
        action="initialize",
        reason="",
        occurred_at=None,
    ):
        facts = validate_facts(facts)
        if (
            action not in WORLD_ACTIONS
            or not str(event_id).strip()
            or not str(source_id).strip()
        ):
            raise ValueError(
                "World mutation requires a supported action and source identity"
            )
        if action != "initialize" and not str(reason).strip():
            raise ValueError("World changes require an actual dog-life action reason")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("World mutation requires its expected revision")
        occurred_at = time.time() if occurred_at is None else float(occurred_at)
        if not math.isfinite(occurred_at) or occurred_at > time.time() + 5:
            raise ValueError("World changes cannot invent a future observation")
        fingerprint = hashlib.sha256(
            json.dumps([facts, action, source_id, reason], sort_keys=True).encode()
        ).hexdigest()
        with self.lock, self.connection:
            old = self.connection.execute(
                "SELECT fingerprint FROM dog_world_events WHERE event_id=?", (event_id,)
            ).fetchone()
            if old:
                if old[0] != fingerprint:
                    raise WorldConflict("A world event cannot be rewritten by a retry")
                return self.snapshot()
            revision = self.connection.execute(
                "SELECT revision FROM dog_world_head WHERE dog_id='xiaojinmao'"
            ).fetchone()[0]
            if expected_revision != revision:
                raise WorldConflict(
                    "World revision changed; replan before any paid request"
                )
            changes = []
            for fact in facts:
                if action == "change_clothes" and fact["scope"] != "outfit":
                    raise ValueError(
                        "Changing clothes cannot rewrite the room or other objects"
                    )
                if action == "rearrange_space" and not fact["key"].startswith("home."):
                    raise ValueError(
                        "Room actions cannot change the dog or an activity"
                    )
                if action == "activity_progress" and fact["scope"] != "activity":
                    raise ValueError(
                        "Activity progress cannot overwrite persistent attributes"
                    )
                if action == "update_object" and fact["scope"] == "outfit":
                    raise ValueError("Clothing changes require the clothing action")
                previous = self.connection.execute(
                    "SELECT * FROM dog_world_facts WHERE attribute_key=? AND valid_until IS NULL",
                    (fact["key"],),
                ).fetchone()
                if (
                    previous
                    and previous["value"] == fact["value"]
                    and previous["context_id"] == fact["context_id"]
                ):
                    continue
                if previous:
                    if occurred_at < previous["valid_from"]:
                        raise WorldConflict(
                            "An old photo cannot overwrite current life"
                        )
                    if action == "initialize" and not (
                        fact["scope"] == previous["scope"] == "activity"
                        and fact["context_id"] != previous["context_id"]
                    ):
                        raise WorldConflict(
                            "Established attributes require a real change event"
                        )
                changes.append(fact)
            if not changes:
                self.connection.execute(
                    "INSERT INTO dog_world_events VALUES (?,?,?,?,?,?,?,?)",
                    (
                        event_id,
                        revision,
                        occurred_at,
                        time.time(),
                        action,
                        source_id,
                        reason,
                        fingerprint,
                    ),
                )
                return self.snapshot()
            updated = self.connection.execute(
                "UPDATE dog_world_head SET revision=revision+1 WHERE dog_id='xiaojinmao' AND revision=?",
                (expected_revision,),
            )
            if updated.rowcount != 1:
                raise WorldConflict("Concurrent world update rejected")
            revision += 1
            self.connection.execute(
                "INSERT INTO dog_world_events VALUES (?,?,?,?,?,?,?,?)",
                (
                    event_id,
                    revision,
                    occurred_at,
                    time.time(),
                    action,
                    source_id,
                    reason,
                    fingerprint,
                ),
            )
            for fact in changes:
                self.connection.execute(
                    "UPDATE dog_world_facts SET valid_until=? WHERE attribute_key=? AND valid_until IS NULL",
                    (occurred_at, fact["key"]),
                )
                self.connection.execute(
                    "INSERT INTO dog_world_facts(attribute_key,value,scope,context_id,valid_from,event_id) VALUES (?,?,?,?,?,?)",
                    (
                        fact["key"],
                        fact["value"],
                        fact["scope"],
                        fact["context_id"],
                        occurred_at,
                        event_id,
                    ),
                )
        return self.snapshot()
