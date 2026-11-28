from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class MemoryEvent:
    event_id: str
    subject_id: str
    speaker_id: str
    recipient_id: str
    kind: str
    canonical_fact: str
    raw_text: str
    visibility: str
    event_time: float
    observed_at: float
    valid_until: float | None
    confidence: float
    source_turn_id: str
    version: int = 1
    status: str = "active"
    supersedes: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class ProfileFact:
    fact_id: str
    owner_id: str
    kind: str
    text: str
    importance: int
    pinned: bool
    status: str
    source: str
    created_at: float
    updated_at: float
    visibility: str = "shared"
    confidence: float = 1.0
    supersedes: str | None = None


@dataclass(slots=True)
class ShareCandidate:
    candidate_id: str
    event_id: str
    subject_id: str
    target_id: str
    topic: str
    priority: float
    created_at: float
    not_before: float
    expires_at: float
    version: int
    status: str = "pending"
    disclosed_at: float | None = None

