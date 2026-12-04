"""Execution slot, idempotency keys, records and polling coordinator for Inferway ComfyUI."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .client import KNOWN_STATES, InferwayClient
from .contracts import ContractError
from .credentials import ClientError, settings_provider

_logger = logging.getLogger(__name__)

# ``wait_timeout_seconds`` semantics: 0 means "wait on the queue automatically",
# anything else is an explicit local deadline in seconds. A video order is
# rendered serially behind every order ahead of it, so a fixed limit that used to
# be long enough still cuts customers off mid-queue.
AUTO_WAIT_TIMEOUT = 0
AUTO_WAIT_MAX_SECONDS = 7200
WAIT_TIMEOUT_MIN_SECONDS = 60
WAIT_TIMEOUT_MAX_SECONDS = 7200

# A status callback must never be able to break polling: orders keep running
# and keep billing whether or not the UI is listening.
StatusCallback = Callable[[dict], None]


#: Hosted (Studio) video polls use the same cadence as ``wait_for_terminal``:
#: 2 s, then 2 s longer each time, at most 10 s. The gateway throttles every run
#: to ``app.studio_internal_api.ThrottleConfig`` (120 node calls per 60 s) and a
#: run may render up to 4 videos at once. A fixed 0.5 s poll spent that budget in
#: about 50 s with two videos; the 429 failed the node while both videos were
#: still rendering and were later billed (2026-11-14 Studio smoke S2, run
#: srn_53ab0e4a..., T-2718). ``check_execution`` pins the arithmetic.
HOSTED_VIDEO_POLL_INITIAL_SECONDS = 2.0
HOSTED_VIDEO_POLL_STEP_SECONDS = 2.0
HOSTED_VIDEO_POLL_MAX_SECONDS = 10.0


def next_hosted_poll_delay(previous: float | None) -> float:
    """The wait before the next hosted ``video_get``; ``None`` starts the schedule."""
    if previous is None:
        return HOSTED_VIDEO_POLL_INITIAL_SECONDS
    return min(HOSTED_VIDEO_POLL_MAX_SECONDS, previous + HOSTED_VIDEO_POLL_STEP_SECONDS)


def is_valid_wait_timeout(value: Any) -> bool:
    """True for the auto marker (0) or an explicit limit in [60, 7200].

    ``type(...) is int`` keeps ``True``/``False`` out: bool is an int subclass
    and would otherwise pass as 1.
    """
    return type(value) is int and (
        value == AUTO_WAIT_TIMEOUT
        or WAIT_TIMEOUT_MIN_SECONDS <= value <= WAIT_TIMEOUT_MAX_SECONDS
    )


def resolve_wait_timeout(value: int) -> int:
    """Turn a validated ``wait_timeout_seconds`` into a local deadline in seconds."""
    return AUTO_WAIT_MAX_SECONDS if value == AUTO_WAIT_TIMEOUT else value


STUDIO_MAX_ATTEMPTS_PER_NODE = 5
MAX_REPLAY_TRIES = 6

_node_attempts: dict[tuple[str, int], int] = {}


def get_node_attempt(node_id: str, list_index: int = 0) -> int:
    """Get the current attempt number for (node_id, list_index), starting at 1."""
    return _node_attempts.get((str(node_id), int(list_index)), 1)


def next_node_attempt(node_id: str, list_index: int = 0) -> int:
    """Increment and return the next attempt number for (node_id, list_index)."""
    key = (str(node_id), int(list_index))
    current = _node_attempts.get(key, 1)
    nxt = current + 1
    if nxt > STUDIO_MAX_ATTEMPTS_PER_NODE:
        raise ContractError("max_replays_exceeded")
    _node_attempts[key] = nxt
    return nxt


def reset_node_attempts() -> None:
    """Reset node attempt counts (for test cleanup)."""
    _node_attempts.clear()


@dataclass(frozen=True)
class ExecutionSlot:
    """Execution identity slot binding workflow and environment context."""

    origin: str
    profile: str
    prompt_id: str
    node_id: str
    list_index: int | None = None
    contract_version: str = "v1"
    attempt: int | None = None


def generate_idempotency_key(slot: ExecutionSlot) -> str:
    """Generate a deterministic, printable ASCII Idempotency-Key for an execution slot.

    Uses unambiguous canonical structured JSON with length boundaries for slot-key preimage.
    Never includes API key, raw prompt or media.
    """
    canonical_data = [
        "inferway-comfy",
        slot.contract_version,
        slot.origin,
        slot.profile,
        slot.prompt_id,
        slot.node_id,
        slot.list_index,
    ]
    preimage = json.dumps(canonical_data, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(preimage.encode("utf-8")).hexdigest()
    return f"ik_{slot.contract_version}_{digest}"


def resolve_idempotency_key(slot: ExecutionSlot) -> str:
    """Provider key while a hosted settings provider is installed, local else.

    A hosted run's key must survive worker restarts and re-queues, so it comes
    from the provider (bound to run/node/attempt) instead of the prompt id the
    local generator hashes. The provider's value is held to the exact shape the
    client enforces before it ever reaches a header.
    """
    provider = settings_provider()
    if provider is None:
        return generate_idempotency_key(slot)
    key = provider.idempotency_key(slot)
    if not isinstance(key, str) or not (1 <= len(key) <= 191):
        raise ClientError("invalid_idempotency_key")
    if not all(32 <= ord(c) <= 126 for c in key):
        raise ClientError("invalid_idempotency_key")
    return key


class ExecutionConflict(Exception):
    """Raised when an execution slot is bound to differing content or intents."""


class WaitTimeoutError(ClientError):
    """Raised when waiting times out locally. Carries interaction_id and never cancels remote work."""

    def __init__(self, interaction_id: str) -> None:
        self.interaction_id = interaction_id
        super().__init__("wait_timeout")


class ExecutionRecord:
    """Execution record bound to an ExecutionSlot."""

    def __init__(self, slot: ExecutionSlot) -> None:
        self.slot = slot
        self._key = resolve_idempotency_key(slot)
        self._fingerprint: str | None = None
        self._body: dict | None = None
        self._uploaded_ids: dict[str, str] = {}
        self._interaction_id: str | None = None
        self._cache_token: str | None = None
        self._result_ref: weakref.ref[Any] | None = None

    @property
    def key(self) -> str:
        return self._key

    @property
    def body(self) -> dict | None:
        if self._body is None:
            return None
        return copy.deepcopy(self._body)

    @property
    def fingerprint(self) -> str | None:
        return self._fingerprint

    @property
    def uploaded_ids(self) -> dict[str, str]:
        return dict(self._uploaded_ids)

    def set_uploaded_id(self, slot_name: str, upload_id: str) -> None:
        self._uploaded_ids[slot_name] = upload_id

    @property
    def interaction_id(self) -> str | None:
        return self._interaction_id

    @interaction_id.setter
    def interaction_id(self, val: str | None) -> None:
        self._interaction_id = val

    @property
    def cache_token(self) -> str | None:
        return self._cache_token

    @cache_token.setter
    def cache_token(self, val: str | None) -> None:
        self._cache_token = val

    @property
    def result(self) -> Any:
        if self._result_ref is not None:
            return self._result_ref()
        return None

    @result.setter
    def result(self, val: Any) -> None:
        if val is None:
            self._result_ref = None
        else:
            try:
                self._result_ref = weakref.ref(val)
            except TypeError:
                self._result_ref = None

    def bind(self, fingerprint: str, body: dict) -> None:
        """Bind fingerprint and body to this execution slot.

        A second identical bind reuses; any changed fingerprint/body raises ExecutionConflict.
        Caller mutation must not change stored bytes.
        """
        if not isinstance(body, dict):
            raise ExecutionConflict("invalid_body")

        if self._fingerprint is None and self._body is None:
            self._fingerprint = fingerprint
            self._body = copy.deepcopy(body)
            return

        if self._fingerprint != fingerprint or self._body != body:
            raise ExecutionConflict("changed_intent_same_slot")


class ExecutionRegistry:
    """Registry mapping ExecutionSlot to an ExecutionRecord and an asyncio.Lock."""

    def __init__(self, capacity: int = 1000) -> None:
        self.capacity = capacity
        self._entries: dict[ExecutionSlot, tuple[ExecutionRecord, asyncio.Lock]] = {}

    def get_or_create(
        self, slot: ExecutionSlot
    ) -> tuple[ExecutionRecord, asyncio.Lock]:
        if slot in self._entries:
            return self._entries[slot]

        if len(self._entries) >= self.capacity:
            raise ExecutionConflict("registry_full")

        record = ExecutionRecord(slot)
        lock = asyncio.Lock()
        self._entries[slot] = (record, lock)
        return record, lock

    def release(self, slot: ExecutionSlot) -> None:
        if slot in self._entries:
            _, lock = self._entries[slot]
            if lock.locked():
                raise ExecutionConflict("cannot_release_locked_record")
            del self._entries[slot]

    def close_prompt(self, prompt_id: str) -> None:
        """Release all records belonging to prompt_id, rejecting still-locked records."""
        matching = [slot for slot in self._entries if slot.prompt_id == prompt_id]
        for slot in matching:
            _, lock = self._entries[slot]
            if lock.locked():
                raise ExecutionConflict("cannot_release_locked_record")
        for slot in matching:
            del self._entries[slot]


async def wait_for_result(
    client: InferwayClient,
    interaction_id: str,
    *,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_status: StatusCallback | None = None,
) -> dict:
    """Poll interaction status until completion or deadline.

    Polls get only. Backoff for queued/running states grows from 2 to 10 seconds.
    Temporary network/429/5xx delays are bounded at 30 seconds unless a longer
    Retry-After is specified, always constrained by the remaining local deadline.
    A deadline stops waiting with WaitTimeoutError without calling cancel or create.

    Every payload that arrives is handed to ``on_status`` before the next step.
    The callback is advisory: any exception it raises is logged and swallowed so
    a dead PromptServer cannot abort a live order.
    """
    poll_delay = 2.0
    error_delay = 2.0

    def report(payload: dict) -> None:
        if on_status is None:
            return
        try:
            on_status(payload)
        except Exception as exc:  # noqa: BLE001
            _logger.debug(
                "Inferway status callback failed for %s: %s",
                interaction_id,
                type(exc).__name__,
            )

    while True:
        now = clock()
        remaining = deadline - now
        if remaining <= 0:
            raise WaitTimeoutError(interaction_id)

        step_delay = poll_delay

        try:
            payload = await asyncio.wait_for(
                client.get(interaction_id),
                timeout=remaining,
            )
            if not isinstance(payload, dict):
                raise ClientError("invalid_payload")

            state = payload.get("state")
            if not isinstance(state, str) or state not in KNOWN_STATES:
                raise ClientError("unknown_state")

            report(payload)

            if state in ("succeeded", "failed", "cancelled"):
                if state == "succeeded":
                    result = payload.get("result")
                    if result is not None and not isinstance(result, dict):
                        raise ClientError("invalid_payload")
                return payload

            if state in ("queued", "running"):
                error_delay = 2.0
                step_delay = poll_delay
                poll_delay = min(10.0, poll_delay + 2.0)
            else:
                raise ClientError("unknown_state")

        # Python 3.10: asyncio.wait_for raises asyncio.TimeoutError, which only
        # became an alias of the builtin in 3.11.
        except (TimeoutError, asyncio.TimeoutError):
            raise WaitTimeoutError(interaction_id) from None
        except ClientError as e:
            if e.code in (
                "timeout",
                "network_error",
                "server_error",
                "rate_limited",
            ) or (
                e.status_code is not None
                and (e.status_code == 429 or e.status_code >= 500)
            ):
                if e.retry_after_seconds is not None and e.retry_after_seconds > 0:
                    step_delay = e.retry_after_seconds
                else:
                    step_delay = min(30.0, error_delay)
                    error_delay = min(30.0, error_delay * 1.5)
            else:
                raise

        now = clock()
        remaining = deadline - now
        if remaining <= 0:
            raise WaitTimeoutError(interaction_id)

        sleep_duration = min(step_delay, remaining)
        await sleep(sleep_duration)

        if clock() >= deadline:
            raise WaitTimeoutError(interaction_id)
