from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class MemorySettings:
    admin_id: str = "1000000001"
    tracked_users: dict[str, str] = field(
        default_factory=lambda: {
            "1000000001": "老大",
            "1000000002": "姐姐",
        }
    )
    nicknames: dict[str, list[str]] = field(
        default_factory=lambda: {
            "1000000001": ["老大"],
            "1000000002": ["姐姐"],
        }
    )
    shadow_mode: bool = False
    legacy_engine_enabled: bool = True
    raw_retention_hours: int = 72
    group_raw_retention_hours: int = 168
    extraction_debounce_seconds: float = 10.0
    extraction_min_turns: int = 3
    extraction_max_wait_seconds: float = 180.0
    recent_raw_limit: int = 3
    recent_event_limit: int = 4
    profile_limit: int = 6
    episodic_limit: int = 2
    episodic_timeout_seconds: float = 2.0
    # Semantic planning is a model request, not the sub-second proactive path.
    causal_recall_timeout_seconds: float = 15.0
    memory_card_max_chars: int = 900
    reflection_min_user_turns: int = 15
    reflection_max_turns: int = 60
    reflection_debounce_seconds: float = 30.0
    share_not_before_min_seconds: int = 120
    share_not_before_max_seconds: int = 720
    share_default_expiry_hours: float = 8.0
    # Proactive cross-owner sharing is for fresh updates, not stored biography.
    share_candidate_max_age_seconds: int = 45 * 60
    share_candidate_max_fact_valid_hours: float = 24.0
    livingmemory_config: dict = field(
        default_factory=lambda: {
            "bot_language": "zh",
            "provider_settings": {
                "embedding_provider_id": "",
                "llm_provider_id": "bedrock-mantle/deepseek.v3.2",
            },
            "recall_engine": {
                "top_k": 8,
                "max_k": 12,
                "importance_weight": 1.0,
                "fallback_to_vector": True,
                "search_cache_enabled": True,
                "search_cache_ttl_seconds": 60.0,
                "search_cache_max_size": 200,
            },
            "reflection_engine": {"summary_trigger_rounds": 15},
            "graph_memory": {
                "enabled": True,
                "atom_enabled": True,
                "document_route_weight": 0.65,
                "graph_route_weight": 0.35,
                "cross_route_bonus": 0.08,
                "expansion_limit": 24,
                "expansion_hops": 1,
                "second_hop_weight": 0.4,
                "dynamic_route_weighting": True,
                "max_topics_per_memory": 6,
                "max_participants_per_memory": 8,
                "max_facts_per_memory": 8,
            },
            "migration_settings": {"auto_migrate": True, "create_backup": True},
            "backup_settings": {"enabled": True, "keep_days": 14},
        }
    )

    @classmethod
    def load(
        cls,
        path: Path,
        legacy_livingmemory_config: Path | None = None,
    ) -> "MemorySettings":
        if not path.exists():
            settings = cls()
            if legacy_livingmemory_config and legacy_livingmemory_config.exists():
                legacy_data = json.loads(
                    legacy_livingmemory_config.read_text(encoding="utf-8-sig")
                )
                if not isinstance(legacy_data, dict):
                    raise ValueError("旧 LivingMemory 配置根节点必须是对象")
                settings.livingmemory_config = legacy_data
            settings.save(path)
            return settings
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("统一记忆配置根节点必须是对象")
        defaults = asdict(cls())
        defaults.update(data)
        return cls(**defaults)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
