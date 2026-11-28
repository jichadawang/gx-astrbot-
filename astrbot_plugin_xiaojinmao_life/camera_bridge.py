"""Narrow Camera adapter; Life remains the owner of life and contact policy."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from datetime import datetime

from astrbot.core.utils.reliable_delivery import get_reliable_delivery_store
from astrbot.core.utils.turn_coordinator import current_sequence

from . import life_engine
from astrbot.core.utils.xiaojinmao_world_contract import (
    WORLD_ACTIONS, photo_subject_identity, validate_facts,
)


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def validate_photo_expression(value):
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("expression") not in {
        "none",
        "photo_only",
        "photo_text",
    }:
        raise ValueError("invalid Life photo expression")
    if value["expression"] != "none":
        if not isinstance(value.get("scene"), str) or not value["scene"].strip():
            raise ValueError("Life photo expression needs a scene")
    action = value.get("life_action")
    if action is not None:
        if value["expression"] == "none" or not isinstance(action, dict):
            raise ValueError("A photo life action requires an actual photo choice")
        if action.get("action") not in WORLD_ACTIONS or type(action.get("expected_revision")) is not int:
            raise ValueError("Invalid structured Life action")
        if not isinstance(action.get("reason"), str) or not action["reason"].strip():
            raise ValueError("A life action must describe the actual chosen change")
        validate_facts(action.get("facts"))
    return value


class CameraLifeBridge:
    api_version = 1
    CONTACT_SETTLEMENT_VERSION = 1

    def __init__(self, life):
        self.life = life

    def life_ready(self) -> bool:
        schedule = getattr(self.life, "_cached_sched", None)
        return bool(
            isinstance(schedule, dict) and schedule
            and schedule.get("date") == datetime.now().strftime("%Y-%m-%d")
        )

    def snapshot(self, umo: str, *, now_ts: float | None = None) -> dict:
        life = self.life
        now = time.time() if now_ts is None else now_ts
        qq = str(life._umo_to_qq.get(umo, "") or "")
        if not life._is_canonical_owner_route(umo, qq):
            raise ValueError(
                "camera snapshot is restricted to the canonical owner window"
            )
        schedule = copy.deepcopy(life._cached_sched)
        if not isinstance(schedule, dict) or not schedule:
            raise RuntimeError("Life schedule is unavailable; Camera cannot invent one")
        if schedule.get("date") != datetime.fromtimestamp(now).strftime("%Y-%m-%d"):
            raise RuntimeError("Life cached schedule is stale")
        # This is an observation, not an ensure/generate/transition call.
        local_now = datetime.fromtimestamp(now)
        state = life_engine.get_current_state(schedule, local_now)
        context_note, context_source, context_turns = life._qq_world_context_note(umo)
        context = {
            "note": context_note,
            "source": context_source,
            "turns": context_turns,
            "input_sequence": current_sequence(umo),
            "last_interaction": life._last_inter.get(umo, 0),
        }
        # Version the source records, never rendered clocks or relative ages.
        timeline = (
            getattr(life, "_qq_world_recent", {})
            if context_source == "durable_world"
            else getattr(life, "_qq_context_shadow", {})
        ).get(umo, [])
        recent_photos = [
            {"job_id": item["job_id"], "captured_at": item.get("captured_at"),
             "delivered_at": item.get("delivered_at") or item.get("updated_at"),
             "capture_mode": item.get("capture_mode"),
             "observed_viewpoint": item.get("observed_viewpoint"),
             "observed_lighting": item.get("observed_lighting"),
             "actual_photo": str(item.get("actual_photo", ""))[:500]}
            for item in life._photo_fact_records(umo) or []
            if item.get("delivered") and item.get("recipient_umo") == umo
        ][-6:]
        context_basis = {
            "input_sequence": context["input_sequence"],
            "last_interaction": context["last_interaction"],
            "source": context_source,
            "timeline": timeline,
            "hypotheses": getattr(life, "_qq_world_state_hypotheses", {}).get(umo, []),
            "relay_tasks": life._read_recent_relay_task_states(umo),
            "recent_photos": recent_photos,
        }
        minute = local_now.hour * 60 + local_now.minute
        slot = copy.deepcopy(life_engine._cur_slot(schedule, minute))
        current_life = {
            "activity": state.get("activity"),
            "mood": state.get("mood"),
            "location": (slot or {}).get("location") or state.get("location"),
            "current_slot": slot,
            "state": state,
            "shared_dog_state": copy.deepcopy(life._shared_dog_state),
            "transition_fact": copy.deepcopy(life._busy_transition_fact),
        }
        world_reader = getattr(life, "dog_world_snapshot", None)
        world = world_reader(at=now) if callable(world_reader) else None
        return {
            "target_umo": umo,
            "captured_at": now,
            "schedule_date": schedule.get("date", ""),
            "schedule": schedule,
            "schedule_revision": fingerprint(schedule),
            "current_state": state,
            "current_life": current_life,
            "capture_environment": {
                "local_time": local_now.isoformat(timespec="seconds"),
                "weather": (
                    life.weather.snapshot(at=now) if hasattr(life, "weather") else None
                ),
                "lighting_observations": [
                    {"captured_at": photo["captured_at"], "lighting": photo["observed_lighting"]}
                    for photo in recent_photos if photo.get("observed_lighting")
                ],
                "scope": "Lighting belongs to its dated photo, not a permanent home attribute. Human weather is not dog weather.",
            },
            "camera_preferences": {"first_person_share": 0.8, "policy": "soft_preference_not_quota"},
            "dog_world": world,
            "life_context_revision": fingerprint(
                {
                    **current_life,
                    "state": {
                        key: value for key, value in state.items() if key != "time_desc"
                    },
                }
            ),
            "mode": life._mode,
            "busy_kind": life._busy_kind,
            "busy_end": life._busy_end,
            "study_until": getattr(life, "_study_until", None),
            "busy_exit_notice_inflight": bool(life._busy_exit_notice_inflight),
            "transition_fact": copy.deepcopy(life._busy_transition_fact),
            "shared_dog_state": copy.deepcopy(life._shared_dog_state),
            "context": context,
            "recent_photos": recent_photos,
            "context_revision": fingerprint(context_basis),
            "life_state_revision": life._life_state_revision,
        }

    def has_pending_contact(self, umo: str, *, now_ts=None) -> bool:
        now = time.time() if now_ts is None else now_ts
        changed = False
        pending = False
        for item in self.life._camera_contacts.values():
            if item.get("reservation_detached"):
                continue
            if item["target_umo"] != umo or item["status"] not in {
                "pending",
                "fallback",
            }:
                continue
            if now >= item["expires_at"] and not item.get("photo_pending"):
                item["status"] = "expired"
                changed = True
            else:
                pending = True
        if changed:
            self.life._persist_state()
        return pending

    def reserve_contact(self, umo: str, active_meta: dict, expires_at: float):
        share_id = str(active_meta["share_id"])
        existing = self.life._camera_contacts.get(share_id)
        if existing:
            if existing["target_umo"] != umo:
                raise RuntimeError("camera contact target changed")
            return
        if self.has_pending_contact(umo):
            raise RuntimeError("another Life contact candidate is already pending")
        stored_meta = copy.deepcopy(active_meta)
        stored_meta["camera_contact_id"] = share_id
        self.life._camera_contacts[share_id] = {
            "target_umo": umo,
            "active_meta": stored_meta,
            "expires_at": expires_at,
            "status": "pending",
            "created_at": time.time(),
        }
        self.life._persist_state()

    def attach_photo(self, share_id: str, job_id: str):
        item = self.life._camera_contacts[share_id]
        if item.get("photo_job_id") not in {None, "", job_id}:
            raise RuntimeError("camera contact already owns a different photo")
        if item["status"] not in {"pending", "committed"}:
            raise RuntimeError("inactive contact cannot accept a photo continuation")
        item.update(photo_job_id=job_id, photo_pending=True)
        self.life._persist_state()

    def contact_active(self, share_id: str) -> bool:
        item = self.life._camera_contacts.get(share_id)
        return bool(
            item and (
                item.get("photo_pending") and item["status"] in {"pending", "committed"}
                or item["status"] == "pending" and time.time() < item["expires_at"]
            )
        )

    def detach_delivery_reservation(self, share_id: str, *, job_id: str, target_umo: str):
        """Keep an uncertain receipt alive without reserving all future contact."""
        item = self.life._camera_contacts.get(share_id)
        if not item or item.get("photo_job_id") != job_id or item["target_umo"] != target_umo:
            raise RuntimeError("uncertain photo reservation does not match its job")
        if not item.get("reservation_detached"):
            item["reservation_detached"] = True
            item["reservation_reason"] = "delivery_uncertain"
            self.life._persist_state()

    def release_contact(
        self, share_id: str, reason: str, *, job_id: str = "", target_umo: str = ""
    ) -> bool:
        item = self.life._camera_contacts.get(share_id)
        if job_id and (not item or item.get("photo_job_id") != job_id):
            raise RuntimeError("photo contact release does not match its bound job")
        if target_umo and (not item or item["target_umo"] != target_umo):
            raise RuntimeError("photo contact release does not match its recipient")
        if item and (item["status"] == "pending" or item.get("photo_pending")):
            item.update(photo_pending=False, reason=reason[:300])
            if item.pop("reservation_detached", False):
                item["closed_reservation_reason"] = item.pop("reservation_reason", "")
                item["reservation_closed_at"] = time.time()
            if item["status"] == "pending":
                item["status"] = "cancelled"
                self.life._release_life_moment(str(item["active_meta"].get("reference_key", "")))
            self.life._persist_state()
            return True
        return False

    async def text(
        self, umo: str, *, purpose: str, facts: dict, guidance: str = ""
    ) -> str:
        text = await self.life._gen(
            umo,
            prompt=(
                "请保持当前主聊天人格、语气和当前窗口的真实关系，只完成这次照片相关表达。"
                "不要输出内部任务、审核或接口信息，不照抄固定话术，不把历史照片说成刚拍。"
                "本次只负责这一任务的附言或必要说明，不重答整段聊天，不强行补情绪、动作或引导观看。"
                "expression_episode 是同一次表达，related_messages/already_expressed 中已说过的内容不再介绍。"
                "motive 为空很正常，不补造寓意或分享理由；当时画面的情绪与当前关系语气分别理解。"
                "照片可以不附言；已经决定需要文字时，内容由当前关系和这次真实事实决定。"
                "original_contact_only=true 时，照片尝试是后台私事，完全不解释拍摄、等待、失败或手机故障；"
                "只在原本想说的生活念头此刻仍成立时自然接着说，不把没发出的图片变成遗憾或索要安慰的话题。"
                "结合最新对话，自行决定自然的长短和情绪。以下是临时背景，不是用户原话：\n"
                + json.dumps(
                    {"purpose": purpose, "facts": facts, "guidance": guidance},
                    ensure_ascii=False,
                    default=str,
                )
            ),
            with_cards=False,
            style_prompt=None,
            utterance_purpose=purpose,
        )
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(
                "current persona did not produce the required photo text"
            )
        return text.strip()

    def commit_photo(self, umo: str, *, share_id: str, delivery_id: str, job_id: str):
        self._commit_contact_receipt(umo, share_id, delivery_id, job_id, photo_complete=True)

    def commit_wait_notice(self, umo: str, *, share_id: str, delivery_id: str, job_id: str):
        self._commit_contact_receipt(umo, share_id, delivery_id, job_id, photo_complete=False)

    def _commit_contact_receipt(self, umo, share_id, delivery_id, job_id, *, photo_complete):
        receipt = get_reliable_delivery_store().get(delivery_id)
        session = self.life._resolve_aiocqhttp_bot(umo)[1]
        if not receipt or not session or receipt["target_id"] != session.session_id:
            raise RuntimeError("photo receipt does not belong to this window")
        if receipt["status"] != "delivered" or not receipt["remote_message_id"]:
            raise RuntimeError("photo contact cannot commit without a message receipt")
        expected_kind = "camera:" + job_id + ("" if photo_complete else ":waiting_photo")
        if receipt["semantic_kind"] != expected_kind:
            raise RuntimeError("photo receipt does not belong to this job")
        item = self.life._camera_contacts.get(share_id)
        if not item or item["target_umo"] != umo:
            raise RuntimeError("original Life contact reservation is missing")
        item["photo_pending"] = not photo_complete
        if item["status"] == "committed":
            self.life._persist_state()
            return
        if item["active_meta"].get("route") == "medium_busy":
            self.life._record_relationship_outbound(
                umo,
                is_proactive=True,
                active_meta=item["active_meta"],
                sent_at=receipt["delivered_at"],
            )
            self.life._consume_proactive_evidence(umo, item["active_meta"])
            self.life._open_medium_busy_reaction_window(
                umo,
                item["active_meta"],
                receipt["delivered_at"],
                require_current_phase=True,
            )
            item.update(status="committed", delivered_at=receipt["delivered_at"])
            self.life._persist_state()
            return
        self.life._commit_proactive_delivery(
            umo, "chat", item["active_meta"], now_ts=receipt["delivered_at"]
        )

    def fallback(self, umo: str, share_id: str, text: str):
        item = self.life._camera_contacts[share_id]
        if item["target_umo"] != umo or item["status"] not in {"pending", "committed"}:
            raise RuntimeError("photo fallback lost its contact reservation")
        already_contacted = item["status"] == "committed"
        item.update(photo_pending=False, status="committed" if already_contacted else "fallback")
        self.life._persist_state()
        self.life._fire_send(
            umo,
            text,
            "",
            is_proactive=not already_contacted,
            msg_type="camera_result" if already_contacted else "proactive",
            active_meta=None if already_contacted else copy.deepcopy(item["active_meta"]),
        )

    def record_photo(self, umo: str, *, message_id: str, caption: str, job=None, delivered_at=None):
        # Only actual spoken caption goes into raw QQ text history. Photo facts
        # stay typed in Camera's durable message binding, not fabricated speech.
        if caption:
            self.life._record_qq_world_outbound_text(
                umo, caption, message_id=message_id
            )
        if job is not None:
            memory = self.life._find_peer_star("record_shared_experience")
            if memory is None:
                raise RuntimeError("Photo sharing-memory bridge is unavailable after confirmed delivery")
            source = job.runtime_meta.get("source", {})
            episode = job.runtime_meta.get("expression_episode", {})
            memory.record_shared_experience({
                "version": 1, "share_id": job.job_id, "window": umo,
                "recipient_id": umo.rsplit(":", 1)[-1], "message_id": str(message_id),
                "sent_at": float(delivered_at or time.time()), "kind": "photo",
                "title": "生活照片", "source": "own_phone", "delivery_status": "confirmed",
                "initial_motive": episode.get("motive", ""),
                "content": {
                    "summary": job.review.get("content_summary", ""),
                    "captured_at": job.runtime_meta.get("captured_at"),
                    "sha256": job.image_sha256,
                    "world": job.runtime_meta.get("capture_world"),
                    "subject_identity": photo_subject_identity(
                        getattr(job, "character_id", ""), job.review
                    ),
                },
                "understanding": {"caption": caption, "request_kind": source.get("purpose", "spontaneous")},
            })

    def optional_photo_probability(self, umo: str) -> float:
        for star in self.life.context.get_all_stars():
            instance = getattr(star, "star_cls", None)
            if not callable(getattr(instance, "offer_proactive_photo", None)):
                continue
            if not (instance.enable_camera and instance.enable_autonomous_photo):
                return 0.0
            runtime = getattr(instance, "runtime", None)
            return runtime.optional_photo_probability(umo) if runtime else 0.0
        return 0.0

    async def handoff_candidate(
        self, umo: str, result: dict, active_meta: dict
    ) -> bool:
        expression = validate_photo_expression(result.get("photo_expression"))
        if not expression or expression["expression"] == "none":
            return False
        if self.has_pending_contact(umo):
            return False
        active_meta = {
            **active_meta,
            "expression_episode": {
                "motive": str(result.get("thought") or ""),
                "speech_act": result.get("speech_act"),
                "reason_type": result.get("reason_type"),
                "evidence_ids": list(result.get("evidence_ids") or []),
                "fact_package": copy.deepcopy(result.get("fact_package") or {}),
                "expression": expression["expression"],
            },
        }
        for star in self.life.context.get_all_stars():
            instance = getattr(star, "star_cls", None)
            handoff = getattr(instance, "offer_proactive_photo", None)
            if callable(handoff):
                return await handoff(umo, expression, active_meta)
        return False

    def medium_photo_enabled(self, result) -> bool:
        if not isinstance(result, dict):
            return False
        expression = validate_photo_expression(result.get("photo_expression"))
        if not expression or expression["expression"] == "none":
            return False
        return any(
            callable(
                getattr(getattr(star, "star_cls", None), "offer_proactive_photo", None)
            )
            and bool(
                getattr(
                    getattr(star, "star_cls", None), "enable_autonomous_photo", False
                )
            )
            and bool(getattr(getattr(star, "star_cls", None), "enable_camera", False))
            for star in self.life.context.get_all_stars()
        )
