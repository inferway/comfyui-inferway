"""Client transport and API surface for Inferway ComfyUI."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import math
import random
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from .credentials import (
    DEFAULT_API_ORIGIN,
    HOSTED_ALLOWED_HOSTS,
    LOOPBACK_HOSTS,
    ClientError,
    ClientSettings,
    create_http_client,
)

KNOWN_STATES: frozenset[str] = frozenset(
    {"queued", "running", "succeeded", "failed", "cancelled"}
)
KNOWN_CANCEL_OUTCOMES: frozenset[str] = frozenset(
    {"pending", "cancelled", "delivering", "delivered", "refused"}
)
KNOWN_SERVER_ERROR_CODES: frozenset[str] = frozenset(
    {
        "activation_disabled",
        "mode_unavailable",
        "mode_media_conflict",
        "first_frame_required",
        "unsupported_interaction_mode",
        "unsupported_model",
        "invalid_prompt",
        "invalid_seed",
        "invalid_duration",
        "missing_duration",
        "invalid_size",
        "inline_media_unsupported",
        "missing_idempotency_key",
        "invalid_idempotency_key",
        "payment_required",
        "account_restricted",
        "rate_limited",
        "service_unavailable",
        "conflict",
        "not_found",
        "unauthorized",
        "forbidden",
        "bad_request",
        "invalid_request",
    }
)


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    header_val = header_val.strip()
    try:
        val = float(header_val)
        if not math.isfinite(val) or val < 0.0:
            return None
        return val
    except (ValueError, TypeError):
        pass
    try:
        import time
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(header_val)
        diff = dt.timestamp() - time.time()
        if not math.isfinite(diff) or diff < 0.0:
            return None
        return diff
    except (ValueError, TypeError, OverflowError):
        return None


def _derive_delivered_cancel(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Derive a normalized cancel block for an already-terminal succeeded interaction.

    Fails closed: requires state == "succeeded", result_available is True,
    and a structurally valid server billing block with currency == "USD"
    and a finite non-negative string Decimal charged_amount.
    """
    if payload.get("state") != "succeeded":
        return None
    if payload.get("result_available") is not True:
        return None

    billing = payload.get("billing")
    if not isinstance(billing, Mapping):
        return None
    if billing.get("currency") != "USD":
        return None

    charged_amount_raw = billing.get("charged_amount")
    if type(charged_amount_raw) is not str:
        return None

    try:
        amt = Decimal(charged_amount_raw)
    except (InvalidOperation, TypeError, ValueError):
        return None

    if not amt.is_finite() or amt < Decimal(0):
        return None

    return {
        "outcome": "delivered",
        "charged": amt > Decimal(0),
    }


#: Budget for one internal Studio node call (``studio_request_with_replay``).
#: The gateway answers ``expand`` synchronously: it runs the whole
#: non-streaming chat completion inside the request, bounded by
#: ``app.inference_runtime.INFERENCE_TIMEOUT_VECTOR`` (connect + write +
#: non-stream read = 335 s). A 10 s cap used to drop every expand slower than
#: that; the same-number replay then hit the attempt still in flight and the
#: gateway answered 409 ``attempt_in_flight`` (a text send is never driven
#: twice). The relay and the private edge listener both allow 400 s, so the
#: read budget sits between the gateway's own bound and theirs;
#: ``test_hosted_main`` pins both sides. The connect budget stays short: a
#: refused or unreachable listener is the replayable case (spec section 5.3).
#: A same-number replay that still meets the other call in flight now waits
#: for it (``HOSTED_IN_FLIGHT_*`` below, T-2910) instead of failing the node.
HOSTED_NODE_CONNECT_TIMEOUT_SECONDS = 10.0
HOSTED_NODE_READ_TIMEOUT_SECONDS = 360.0

#: T-2910: ``expand`` and ``storyboard`` answer 409 ``attempt_in_flight`` while
#: another call (a lost response's replay, or a second runner) is still sending
#: the SAME attempt; a text send is never driven twice, and that other call's
#: answer is stored on the attempt. The node waits and replays the same attempt
#: number with the same body, so the gateway's replay rule hands it the stored
#: result (or the attempt's closed or unknown code) once the other call ends.
#: Waits are 2, 4, 8, 15, 15 ... s with the transport's +-20 % jitter, and the
#: waits in all stay within ``HOSTED_NODE_READ_TIMEOUT_SECONDS``: one text call
#: lasts at most 335 s on the gateway, so by then the other call has answered or
#: the supervisor's sweep has made the attempt terminal or unknown. A wait never
#: crosses ``deadline_at``. Every other 409 is final at once. ``image_create``
#: waits the same way: the image keeps being drawn after a dropped connection,
#: so failing the node here would throw away a finished image.
#: ``video_create`` and concat keep their own handling and do not wait here.
HOSTED_IN_FLIGHT_ERROR_TYPE = "attempt_in_flight"
HOSTED_IN_FLIGHT_WAIT_BASE_SECONDS = 2.0
HOSTED_IN_FLIGHT_WAIT_MAX_SECONDS = 15.0
HOSTED_IN_FLIGHT_WAIT_BUDGET_SECONDS = HOSTED_NODE_READ_TIMEOUT_SECONDS

#: The gateway's per-run node-call throttle (``app.studio_internal_api``
#: ``_authenticate``) answers 429 ``rate_limit_exceeded`` before it reads the
#: body or touches an attempt, so replaying the same attempt number cannot place
#: a second order. The window is 60 s, so the replay waits long enough to reach
#: the next window (5, 10, 20, 30, 30 s) instead of the transport's short
#: backoff, which would spend its attempts inside the window that refused
#: them. Any other 429 code (an attempt or in-flight ceiling) is a real
#: refusal and stays final.
HOSTED_THROTTLE_ERROR_TYPE = "rate_limit_exceeded"
HOSTED_THROTTLE_BACKOFF_BASE_SECONDS = 5.0
HOSTED_THROTTLE_BACKOFF_MAX_SECONDS = 30.0
HOSTED_THROTTLE_MAX_ATTEMPTS = 6

#: How long a node call keeps replaying after its connection drops. A single
#: wait doubles from ``backoff_base`` with +-20 % jitter and is capped at 5 s
#: after jitter, so the call resumes soon after the connection is back.
HOSTED_NODE_DISCONNECT_WINDOW_SECONDS = 90.0
HOSTED_NODE_DISCONNECT_BACKOFF_MAX_SECONDS = 5.0
HOSTED_NODE_REPLAY_MIN_ATTEMPTS = 6
#: Cancellation is a best-effort finishing action (the gateway cancels on its
#: own once the task turns terminal), so keep its old ~1.5 s six-try budget:
#: the first five backoff waits already total ~1.55 s (min ~1.24 s with
#: jitter), so a 1 s window ends it at the sixth try and never extends the wait.
HOSTED_NODE_CANCEL_DISCONNECT_WINDOW_SECONDS = 1.0


class _DisconnectWindow:
    """Counts disconnect-class failures since the first one in one call."""

    def __init__(
        self,
        window_seconds: float,
        min_attempts: int = HOSTED_NODE_REPLAY_MIN_ATTEMPTS,
    ) -> None:
        self._window_seconds = window_seconds
        self._min_attempts = min_attempts
        self.started_at: float | None = None
        self.attempts = 0

    def record_failure(self, now: float) -> bool:
        """Count one disconnect-class failure; False once the window is spent."""
        if self.started_at is None:
            self.started_at = now
        self.attempts += 1
        return not (
            self.attempts >= self._min_attempts
            and now - self.started_at >= self._window_seconds
        )

    def reset(self) -> None:
        self.started_at = None
        self.attempts = 0


def _disconnect_backoff_seconds(base: float, attempt: int, jitter: float) -> float:
    exponent = min(max(attempt - 1, 0), 16)
    return min(
        base * (2**exponent) * jitter,
        HOSTED_NODE_DISCONNECT_BACKOFF_MAX_SECONDS,
    )


def _response_error_code(resp: Any) -> str:
    err_code = f"http_{resp.status_code}"
    with contextlib.suppress(Exception):
        err_data = resp.json().get("error", {})
        if isinstance(err_data, dict) and "type" in err_data:
            err_code = err_data["type"]
    return err_code


def _error_type(resp: Any) -> str | None:
    """The ``error.type`` of a gateway error body, or ``None``."""
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001 - an unreadable body has no type
        return None
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and isinstance(err.get("type"), str):
        return err["type"]
    return None


def _retry_after_seconds(resp: Any) -> float | None:
    raw = resp.headers.get("Retry-After") if resp.headers is not None else None
    try:
        value = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    return min(value, HOSTED_THROTTLE_BACKOFF_MAX_SECONDS)


def _throttle_wait_seconds(resp: Any, throttle_attempts: int) -> float:
    wait = _retry_after_seconds(resp)
    if wait is not None:
        return wait
    return min(
        HOSTED_THROTTLE_BACKOFF_BASE_SECONDS * (2 ** (throttle_attempts - 1)),
        HOSTED_THROTTLE_BACKOFF_MAX_SECONDS,
    )


class InferwayClient:
    """Injectable client for Inferway models and interactions API."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        settings: ClientSettings | None = None,
        base_origin: str | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        self._http = http
        self._settings = settings
        self._base_origin = base_origin
        self._clock = clock
        self._sleep = sleep
        # Set by chat_completion so a caller can notice a truncated answer
        # while the method keeps returning the plain completion text.
        self.last_chat_finish_reason: str | None = None
        # Set by images_generate so callers can inspect 202 status/header id
        # while the method keeps returning the JSON dict payload.
        self.last_image_status_code: int | None = None
        self.last_image_interaction_id: str | None = None

        if base_origin is not None:
            # base_origin string must not authorize external arbitrary origin
            try:
                parsed = urllib.parse.urlsplit(base_origin.strip())
            except (ValueError, AttributeError):
                raise ClientError("invalid_origin") from None

            if parsed.scheme not in ("http", "https"):
                raise ClientError("invalid_origin")
            if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
                raise ClientError("invalid_origin")
            if (parsed.path and parsed.path != "/") or parsed.query or parsed.fragment:
                raise ClientError("invalid_origin")

            norm_origin = f"{parsed.scheme}://{parsed.netloc}"
            dev_mode = settings.development_mode if settings else False
            if norm_origin != DEFAULT_API_ORIGIN:
                if not dev_mode:
                    raise ClientError("unauthorized_origin")
                hostname = parsed.hostname
                is_hosted = (
                    settings is not None
                    and getattr(settings, "profile", "") == "hosted"
                )
                allowed_hosts = HOSTED_ALLOWED_HOSTS if is_hosted else LOOPBACK_HOSTS
                if not hostname or hostname not in allowed_hosts:
                    raise ClientError("unauthorized_origin")

    def _now(self) -> float:
        clock = getattr(self, "_clock", None)
        return time.time() if clock is None else clock()

    async def _async_sleep(self, delay: float) -> None:
        sleep = getattr(self, "_sleep", None)
        if sleep is None:
            await asyncio.sleep(delay)
        else:
            await sleep(delay)

    def _verify_origin(self) -> None:
        """Verify the client base origin before sending any authenticated request."""
        base_url_str = str(self._http.base_url).rstrip("/")
        if not base_url_str:
            raise ClientError("invalid_origin")

        try:
            parsed = urllib.parse.urlsplit(base_url_str)
        except (ValueError, AttributeError):
            raise ClientError("invalid_origin") from None

        if parsed.scheme not in ("http", "https"):
            raise ClientError("invalid_origin")
        if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
            raise ClientError("invalid_origin")
        if (parsed.path and parsed.path != "/") or parsed.query or parsed.fragment:
            raise ClientError("invalid_origin")

        origin = f"{parsed.scheme}://{parsed.netloc}"

        dev_mode = False
        if self._settings is not None:
            dev_mode = self._settings.development_mode
            if origin != self._settings.api_origin:
                raise ClientError("unauthorized_origin")

        if self._base_origin is not None and origin != self._base_origin:
            raise ClientError("unauthorized_origin")

        # External arbitrary origins are NEVER authorized
        if origin != DEFAULT_API_ORIGIN:
            if not dev_mode:
                raise ClientError("unauthorized_origin")
            hostname = parsed.hostname
            is_hosted = (
                self._settings is not None
                and getattr(self._settings, "profile", "") == "hosted"
            )
            allowed_hosts = HOSTED_ALLOWED_HOSTS if is_hosted else LOOPBACK_HOSTS
            if not hostname or hostname not in allowed_hosts:
                raise ClientError("unauthorized_origin")

    async def _send_request(
        self,
        method: str,
        path: str,
        *,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> httpx.Response:
        self._verify_origin()

        try:
            # Force follow_redirects=False on every request
            if timeout is None:
                resp = await self._http.request(
                    method,
                    path,
                    content=content,
                    headers=headers,
                    follow_redirects=False,
                )
            else:
                resp = await self._http.request(
                    method,
                    path,
                    content=content,
                    headers=headers,
                    follow_redirects=False,
                    timeout=timeout,
                )
        except httpx.TimeoutException:
            raise ClientError("timeout") from None
        except httpx.RequestError:
            raise ClientError("network_error") from None
        except Exception:  # noqa: BLE001
            raise ClientError("network_error") from None

        if 300 <= resp.status_code < 400:
            raise ClientError("redirect_refused", status_code=resp.status_code)

        return resp

    def _upload_request_timeout(
        self, deadline_ts: float | None
    ) -> httpx.Timeout | None:
        if deadline_ts is None:
            return None
        remaining = deadline_ts - self._now()
        if remaining <= 0:
            raise ClientError("run_deadline_exceeded")
        cap = max(0.001, remaining)
        current = self._http.timeout
        return httpx.Timeout(
            connect=cap if current.connect is None else min(current.connect, cap),
            read=cap if current.read is None else min(current.read, cap),
            write=cap if current.write is None else min(current.write, cap),
            pool=cap if current.pool is None else min(current.pool, cap),
        )

    def _handle_response(self, resp: httpx.Response) -> dict:
        retry_after = _parse_retry_after(resp.headers.get("retry-after"))

        if 200 <= resp.status_code < 300:
            try:
                payload = resp.json()
            except (ValueError, TypeError):
                raise ClientError(
                    "invalid_json",
                    status_code=resp.status_code,
                    retry_after_seconds=retry_after,
                ) from None
            if not isinstance(payload, dict):
                raise ClientError(
                    "invalid_response_shape",
                    status_code=resp.status_code,
                    retry_after_seconds=retry_after,
                )
            return payload

        # Extract closed allowlist server error code if available
        code = None
        try:
            data = resp.json()
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    for k in ("code", "type"):
                        val = err.get(k)
                        if isinstance(val, str) and val in KNOWN_SERVER_ERROR_CODES:
                            code = val
                            break
                elif isinstance(err, str) and err in KNOWN_SERVER_ERROR_CODES:
                    code = err
                if code is None:
                    for k in ("code", "detail"):
                        val = data.get(k)
                        if isinstance(val, str) and val in KNOWN_SERVER_ERROR_CODES:
                            code = val
                            break
        except (ValueError, TypeError):
            pass

        if code is None:
            if resp.status_code == 401:
                code = "unauthorized"
            elif resp.status_code == 402:
                # Wallet is empty or on hold. Named explicitly so the node can
                # send the customer to the console instead of "request failed".
                code = "payment_required"
            elif resp.status_code == 403:
                code = "forbidden"
            elif resp.status_code == 404:
                code = "not_found"
            elif resp.status_code == 409:
                code = "conflict"
            elif resp.status_code == 429:
                code = "rate_limited"
            elif resp.status_code >= 500:
                code = "server_error"
            else:
                code = "client_error"

        raise ClientError(
            code,
            status_code=resp.status_code,
            retry_after_seconds=retry_after,
        )

    async def models(self) -> dict:
        """GET /v1/models."""
        resp = await self._send_request("GET", "/v1/models")
        return self._handle_response(resp)

    async def prepare_upload(
        self,
        *,
        purpose: str,
        content_type: str,
        content_length: int,
    ) -> dict:
        """POST /v1/interactions with op=prepare_upload."""
        body = {
            "op": "prepare_upload",
            "purpose": purpose,
            "content_type": content_type,
            "content_length": content_length,
        }
        content = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        resp = await self._send_request(
            "POST",
            "/v1/interactions",
            content=content,
            headers=headers,
        )
        return self._handle_response(resp)

    @staticmethod
    def _validate_idempotency_key(idempotency_key: Any) -> str:
        if not isinstance(idempotency_key, str):
            raise ClientError("invalid_idempotency_key")
        if not (1 <= len(idempotency_key) <= 191):
            raise ClientError("invalid_idempotency_key")
        if not all(32 <= ord(c) <= 126 for c in idempotency_key):
            raise ClientError("invalid_idempotency_key")
        return idempotency_key

    async def create(
        self,
        body: dict,
        *,
        idempotency_key: str,
        sleep: Any = None,
    ) -> dict:
        """POST /v1/interactions with caller-validated body and Idempotency-Key.

        Freezes serialized request bytes before transmission. Retries at most
        three attempts total for transport/5xx ambiguity. 4xx is never retried.
        """
        self._validate_idempotency_key(idempotency_key)

        if not isinstance(body, dict):
            raise ClientError("invalid_body")

        # Freeze serialized request bytes before transmission
        serialized_bytes = json.dumps(
            body, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
        }

        attempts = 0
        last_error: ClientError | None = None

        while attempts < 3:
            attempts += 1
            try:
                resp = await self._send_request(
                    "POST",
                    "/v1/interactions",
                    content=serialized_bytes,
                    headers=headers,
                )
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))

                if 200 <= resp.status_code < 300:
                    try:
                        payload = resp.json()
                    except (ValueError, TypeError):
                        last_error = ClientError(
                            "malformed_response",
                            status_code=resp.status_code,
                            retry_after_seconds=retry_after,
                        )
                        continue

                    if not isinstance(payload, dict):
                        last_error = ClientError(
                            "malformed_response",
                            status_code=resp.status_code,
                            retry_after_seconds=retry_after,
                        )
                        continue

                    interaction_id = payload.get("id")
                    state = payload.get("state")
                    if (
                        not isinstance(interaction_id, str)
                        or not interaction_id.strip()
                        or not isinstance(state, str)
                        or state not in KNOWN_STATES
                    ):
                        last_error = ClientError(
                            "malformed_response",
                            status_code=resp.status_code,
                            retry_after_seconds=retry_after,
                        )
                        continue

                    return payload

                # Non-2xx response
                if 400 <= resp.status_code < 500:
                    # 4xx (including 409) is never converted to a new key and never retried
                    self._handle_response(resp)

                # 5xx error: record ambiguity and allow retry
                last_error = ClientError(
                    "server_error",
                    status_code=resp.status_code,
                    retry_after_seconds=retry_after,
                )

            except ClientError as e:
                # Do not retry 4xx errors, redirect_refused, unauthorized_origin, etc.
                if e.status_code is not None and 400 <= e.status_code < 500:
                    raise
                if e.code in (
                    "redirect_refused",
                    "unauthorized_origin",
                    "invalid_idempotency_key",
                ):
                    raise
                last_error = e

            if attempts < 3 and sleep is not None:
                delay = last_error.retry_after_seconds if last_error else None
                if delay is not None and delay > 0:
                    await sleep(delay)

        if last_error is not None:
            raise last_error

        raise ClientError("create_ambiguous")

    async def get(self, interaction_id: str) -> dict:
        """POST /v1/interactions with op=get."""
        if not isinstance(interaction_id, str) or not interaction_id.strip():
            raise ClientError("invalid_interaction_id")

        body = {"op": "get", "interaction_id": interaction_id}
        content = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        resp = await self._send_request(
            "POST",
            "/v1/interactions",
            content=content,
            headers=headers,
        )
        payload = self._handle_response(resp)

        state = payload.get("state")
        if not isinstance(state, str) or state not in KNOWN_STATES:
            raise ClientError("unknown_state")

        return payload

    async def list(
        self,
        *,
        limit: int = 20,
        cursor: str | None = None,
        state: str | list[str] | None = None,
        since: str | None = None,
    ) -> dict:
        """POST /v1/interactions with op=list."""
        if type(limit) is not int or isinstance(limit, bool) or not (1 <= limit <= 50):
            raise ClientError("invalid_limit")

        body: dict[str, Any] = {"op": "list", "limit": limit}
        if cursor is not None:
            body["cursor"] = cursor
        if state is not None:
            states = [state] if isinstance(state, str) else state
            if (
                type(states) is not list
                or not 1 <= len(states) <= len(KNOWN_STATES)
                or any(
                    type(value) is not str or value not in KNOWN_STATES
                    for value in states
                )
            ):
                raise ClientError("invalid_state")
            body["state"] = list(states)
        if since is not None:
            body["since"] = since

        content = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        resp = await self._send_request(
            "POST",
            "/v1/interactions",
            content=content,
            headers=headers,
        )
        payload = self._handle_response(resp)

        items = payload.get("items")
        if not isinstance(items, (list, tuple)):
            raise ClientError("invalid_list_response")

        for item in items:
            if not isinstance(item, dict):
                raise ClientError("invalid_list_response")
            if "state" in item:
                s = item["state"]
                if not isinstance(s, str) or s not in KNOWN_STATES:
                    raise ClientError("invalid_list_response")
            if "id" in item:
                iid = item["id"]
                if not isinstance(iid, str) or not iid.strip():
                    raise ClientError("invalid_list_response")

        next_cursor = payload.get("next_cursor")
        if next_cursor is not None and (
            type(next_cursor) is not str or not next_cursor.strip()
        ):
            raise ClientError("invalid_list_response")

        return payload

    async def cancel(self, interaction_id: str) -> dict:
        """POST /v1/interactions with op=cancel."""
        if not isinstance(interaction_id, str) or not interaction_id.strip():
            raise ClientError("invalid_interaction_id")

        body = {"op": "cancel", "interaction_id": interaction_id}
        content = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        resp = await self._send_request(
            "POST",
            "/v1/interactions",
            content=content,
            headers=headers,
        )
        payload = self._handle_response(resp)

        cancel_info = payload.get("cancel")
        if not isinstance(cancel_info, dict):
            if cancel_info is None:
                derived = _derive_delivered_cancel(payload)
                if derived is not None:
                    cancel_info = derived
                    payload["cancel"] = cancel_info
                else:
                    raise ClientError("missing_cancel_outcome")
            else:
                raise ClientError("missing_cancel_outcome")

        outcome = cancel_info.get("outcome")
        if not isinstance(outcome, str) or outcome not in KNOWN_CANCEL_OUTCOMES:
            raise ClientError("unknown_cancel_outcome")
        if type(cancel_info.get("charged")) is not bool:
            raise ClientError("invalid_cancel_charged")

        return payload

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """POST /v1/chat/completions, non-streaming, returning the reply text.

        Shares the interactions transport: same origin verification, same
        timeout, same closed error mapping, and the same no-retry behaviour of
        op=list/op=get (a retried completion would be billed twice). The body
        carries exactly model, messages, max_tokens and temperature -- never a
        ``reasoning*`` or ``enable_thinking`` field, because thinking is off by
        default on the platform. ``finish_reason == "length"`` still returns
        the text and is recorded in :attr:`last_chat_finish_reason`.
        """
        self.last_chat_finish_reason = None

        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        content = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        headers = {"Content-Type": "application/json"}
        resp = await self._send_request(
            "POST",
            "/v1/chat/completions",
            content=content,
            headers=headers,
        )
        payload = self._handle_response(resp)

        choices = payload.get("choices")
        if not isinstance(choices, (list, tuple)) or not choices:
            raise ClientError("empty_completion")
        first = choices[0]
        if not isinstance(first, dict):
            raise ClientError("empty_completion")
        finish_reason = first.get("finish_reason")
        if isinstance(finish_reason, str):
            self.last_chat_finish_reason = finish_reason
        message = first.get("message")
        if not isinstance(message, dict):
            raise ClientError("empty_completion")
        text = message.get("content")
        if not isinstance(text, str):
            raise ClientError("empty_completion")
        text = text.strip()
        if not text:
            raise ClientError("empty_completion")
        return text

    def _normalize_deadline(self, deadline_at: Any) -> float | None:
        if deadline_at is None:
            return None
        if isinstance(deadline_at, bool):
            raise ClientError("invalid_deadline")
        if isinstance(deadline_at, (int, float)):
            if not math.isfinite(deadline_at):
                raise ClientError("invalid_deadline")
            return float(deadline_at)
        if isinstance(deadline_at, str):
            deadline_str = deadline_at.strip()
            if not deadline_str:
                raise ClientError("invalid_deadline")
            try:
                val = float(deadline_str)
                if not math.isfinite(val):
                    raise ClientError("invalid_deadline")
                return val
            except ValueError:
                try:
                    dt = datetime.datetime.fromisoformat(
                        deadline_str.replace("Z", "+00:00")
                    )
                    return dt.timestamp()
                except (ValueError, TypeError):
                    raise ClientError("invalid_deadline") from None
        raise ClientError("invalid_deadline")

    async def studio_request_with_replay(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
        disconnect_window_seconds: float = HOSTED_NODE_DISCONNECT_WINDOW_SECONDS,
    ) -> dict[str, Any]:
        """Execute request to internal node route with same-attempt-number replay.

        Spec §5.3: a lost response, a connection refused, and a 502/503/504
        are replayed with the SAME attempt number and same body.
        Disconnect-class failures are retried until at least 6 tries and
        ``disconnect_window_seconds`` (90 s) have both elapsed, with jittered
        doubling waits capped at 5 s. The 429 throttle has its own six-attempt
        budget and wait schedule, and any non-disconnect answer resets the
        disconnect clock. Never past deadline_at (a deadline already passed =>
        no try at all).
        """
        deadline_ts = self._normalize_deadline(deadline_at)

        url = urllib.parse.urljoin(
            self._settings.api_origin.rstrip("/") + "/", path.lstrip("/")
        )
        headers = {
            "Authorization": f"Bearer {grant}",
            "Content-Type": "application/json",
        }

        # Spec §5.3: a deadline already passed => no try at all
        if deadline_ts is not None and self._now() >= deadline_ts:
            raise ClientError("run_deadline_exceeded")

        disconnect_window = _DisconnectWindow(disconnect_window_seconds)
        throttle_attempts = 0

        while True:
            if deadline_ts is not None and self._now() >= deadline_ts:
                raise ClientError("run_deadline_exceeded")

            connect_s = HOSTED_NODE_CONNECT_TIMEOUT_SECONDS
            read_s = HOSTED_NODE_READ_TIMEOUT_SECONDS
            if deadline_ts is not None:
                remaining = deadline_ts - self._now()
                if remaining <= 0:
                    raise ClientError("run_deadline_exceeded")
                connect_s = min(connect_s, max(0.001, remaining))
                read_s = min(read_s, max(0.001, remaining))
            req_timeout = httpx.Timeout(read_s, connect=connect_s)

            wait_kind: str | None = None
            throttle_wait: float | None = None
            try:
                resp = await self._http.request(
                    method,
                    url,
                    json=payload,
                    headers=headers,
                    timeout=req_timeout,
                )
                if 200 <= resp.status_code < 300:
                    try:
                        return resp.json()
                    except Exception as exc:
                        raise ClientError("invalid_response_shape") from exc

                if (
                    resp.status_code == 429
                    and _error_type(resp) == HOSTED_THROTTLE_ERROR_TYPE
                ):
                    disconnect_window.reset()
                    throttle_attempts += 1
                    if throttle_attempts >= HOSTED_THROTTLE_MAX_ATTEMPTS:
                        raise ClientError(
                            HOSTED_THROTTLE_ERROR_TYPE, status_code=resp.status_code
                        )
                    wait_kind = "throttle"
                    throttle_wait = _throttle_wait_seconds(resp, throttle_attempts)
                elif resp.status_code in (502, 503, 504):
                    if not disconnect_window.record_failure(self._now()):
                        raise ClientError(
                            _response_error_code(resp),
                            status_code=resp.status_code,
                        )
                    wait_kind = "disconnect"
                else:
                    disconnect_window.reset()
                    raise ClientError(
                        _response_error_code(resp), status_code=resp.status_code
                    )

            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.WriteTimeout,
                httpx.PoolTimeout,
                httpx.RemoteProtocolError,
                httpx.NetworkError,
                httpx.TimeoutException,
            ) as exc:
                if deadline_ts is not None and self._now() >= deadline_ts:
                    raise ClientError("run_deadline_exceeded") from exc
                if not disconnect_window.record_failure(self._now()):
                    raise ClientError("network_error") from exc
                wait_kind = "disconnect"

            jitter = random.uniform(0.8, 1.2)
            if wait_kind == "throttle":
                assert throttle_wait is not None
                backoff = throttle_wait * jitter
            else:
                backoff = _disconnect_backoff_seconds(
                    backoff_base, disconnect_window.attempts, jitter
                )
            if deadline_ts is not None and self._now() + backoff >= deadline_ts:
                raise ClientError("run_deadline_exceeded")
            await self._async_sleep(backoff)

    async def _studio_request_waiting_in_flight(
        self,
        path: str,
        body: dict[str, Any],
        grant: str,
        deadline_at: Any,
        *,
        backoff_base: float,
        in_flight_wait_base: float,
    ) -> dict[str, Any]:
        """``studio_request_with_replay`` for a text or image node, waiting out
        ``attempt_in_flight``.

        Another call is still sending this SAME attempt; its answer is stored
        on the attempt. Wait, then replay the same attempt number with the
        same body until the gateway answers anything else. The waits double
        from ``in_flight_wait_base`` up to ``HOSTED_IN_FLIGHT_WAIT_MAX_SECONDS``
        with the transport's jitter; when the next wait would take the waits in
        all past ``HOSTED_IN_FLIGHT_WAIT_BUDGET_SECONDS`` the last
        ``attempt_in_flight`` error is raised unchanged, and a wait that would
        cross ``deadline_at`` ends the node with ``run_deadline_exceeded``.
        Every other error is raised at once.
        """
        if not (math.isfinite(in_flight_wait_base) and in_flight_wait_base > 0):
            raise ValueError("in_flight_wait_base must be a positive number")
        deadline_ts = self._normalize_deadline(deadline_at)
        waited = 0.0
        wait_idx = 0
        while True:
            try:
                return await self.studio_request_with_replay(
                    "POST", path, body, grant, deadline_at, backoff_base=backoff_base
                )
            except ClientError as exc:
                if exc.code != HOSTED_IN_FLIGHT_ERROR_TYPE:
                    raise
                delay = min(
                    in_flight_wait_base * (2 ** min(wait_idx, 16)),
                    HOSTED_IN_FLIGHT_WAIT_MAX_SECONDS,
                ) * random.uniform(0.8, 1.2)
                if waited + delay > HOSTED_IN_FLIGHT_WAIT_BUDGET_SECONDS:
                    raise
                if deadline_ts is not None and self._now() + delay >= deadline_ts:
                    raise ClientError("run_deadline_exceeded") from exc
            await self._async_sleep(delay)
            waited += delay
            wait_idx += 1

    async def studio_expand(
        self,
        run_id: str,
        node_id: str,
        list_index: int = 0,
        attempt: int | None = None,
        messages: list[dict[str, Any]] | None = None,
        grant: str = "",
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
        in_flight_wait_base: float = HOSTED_IN_FLIGHT_WAIT_BASE_SECONDS,
    ) -> str:
        from .execution import get_node_attempt

        cur_attempt = (
            attempt if attempt is not None else get_node_attempt(node_id, list_index)
        )
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/expand"
        body = {
            "list_index": list_index,
            "attempt": cur_attempt,
            "messages": messages or [],
        }
        # A writing completion is billed per call and the gateway already spent
        # its one bounded retry inside this attempt. Opening a new attempt here
        # would bill the same failure again up to the attempt ceiling; the
        # server's closed code becomes this node's error unchanged. Only the
        # transport layer above replays (lost response or timeout), always with
        # this same attempt number and the server's idempotency; an
        # ``attempt_in_flight`` answer is waited out the same way (T-2910).
        data = await self._studio_request_waiting_in_flight(
            path,
            body,
            grant,
            deadline_at,
            backoff_base=backoff_base,
            in_flight_wait_base=in_flight_wait_base,
        )
        att = data.get("attempt", {})
        if att.get("state") == "failed" and "output" not in data:
            raise ClientError(att.get("error_code") or "attempt_failed")
        output = data.get("output", {})
        text = output.get("text")
        if not isinstance(text, str):
            raise ClientError("empty_completion")
        return text

    async def studio_storyboard(
        self,
        run_id: str,
        node_id: str,
        list_index: int = 0,
        attempt: int | None = None,
        idea: str = "",
        shot_count: int = 4,
        character: str = "",
        language: str = "auto",
        grant: str = "",
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
        in_flight_wait_base: float = HOSTED_IN_FLIGHT_WAIT_BASE_SECONDS,
    ) -> list[str]:
        """Drive the gateway's storyboard split; return the shot strings.

        The gateway owns the prompt template, the one retry and the validation;
        the node only carries the user's inputs. A failed attempt surfaces its
        closed error code (``storyboard_invalid_output`` included).
        """
        from .execution import get_node_attempt

        cur_attempt = (
            attempt if attempt is not None else get_node_attempt(node_id, list_index)
        )
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/storyboard"
        body = {
            "list_index": list_index,
            "attempt": cur_attempt,
            "idea": idea,
            "shot_count": shot_count,
            "character": character,
            "language": language,
        }
        # The gateway already retried once inside this attempt and billed each
        # real completion call. Opening a new attempt would pay again for the
        # same invalid answer, so the server's closed code becomes this node's
        # error unchanged; only the transport replays a lost response, always
        # with this same attempt number, and an ``attempt_in_flight`` answer is
        # waited out the same way (T-2910).
        data = await self._studio_request_waiting_in_flight(
            path,
            body,
            grant,
            deadline_at,
            backoff_base=backoff_base,
            in_flight_wait_base=in_flight_wait_base,
        )
        att = data.get("attempt", {})
        if att.get("state") == "failed" and "output" not in data:
            raise ClientError(att.get("error_code") or "attempt_failed")
        shots = (data.get("output") or {}).get("shots")
        if (
            not isinstance(shots, list)
            or not shots
            or any(not isinstance(shot, str) or not shot for shot in shots)
        ):
            raise ClientError("empty_completion")
        return shots

    async def _studio_closed_attempt_result(
        self,
        *,
        is_video: bool,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        grant: str,
        deadline_at: Any,
        backoff_base: float,
    ) -> dict[str, Any]:
        """Read a closed attempt through its query action; never mint a new one.

        A lost success response replays the same idempotency key and the
        gateway answers ``attempt_closed``.  The result may still exist, so
        this asks the attempt's own query action (``video_get`` / ``image_get``)
        instead of creating a second chargeable attempt.  A query that cannot
        answer is reported as the closed, unconfirmed outcome.
        """
        try:
            if is_video:
                data = await self.studio_video_get(
                    run_id,
                    node_id,
                    list_index,
                    attempt,
                    grant,
                    deadline_at,
                    backoff_base=backoff_base,
                )
            else:
                data = await self.studio_image_get(
                    run_id,
                    node_id,
                    list_index,
                    attempt,
                    grant,
                    deadline_at,
                    backoff_base=backoff_base,
                )
        except ClientError:
            raise ClientError("attempt_result_unknown") from None
        if not isinstance(data, dict):
            raise ClientError("attempt_result_unknown")
        if is_video:
            att = data.get("attempt")
            state = att.get("state") if isinstance(att, dict) else None
            if state == "succeeded":
                return data
            if state in ("failed", "cancelled"):
                code = att.get("error_code") if isinstance(att, dict) else None
                raise ClientError(code or f"attempt_{state}")
            raise ClientError("attempt_result_unknown")
        state = data.get("state")
        if state == "succeeded":
            return data
        if state in ("failed", "cancelled"):
            code = data.get("error_code")
            raise ClientError(
                code if isinstance(code, str) and code else "attempt_failed"
            )
        raise ClientError("attempt_result_unknown")

    async def studio_video_create(
        self,
        run_id: str,
        node_id: str,
        list_index: int = 0,
        attempt: int | None = None,
        prompt: str = "",
        inputs: dict[str, str] | None = None,
        grant: str = "",
        deadline_at: Any = None,
        *,
        auto_retry_of_attempt: int | None = None,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        from .execution import get_node_attempt

        cur_attempt = (
            attempt if attempt is not None else get_node_attempt(node_id, list_index)
        )
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/video_create"
        body = {
            "list_index": list_index,
            "attempt": cur_attempt,
            "prompt": prompt,
        }
        if inputs:
            body["inputs"] = inputs
        if auto_retry_of_attempt is not None:
            # T-2726: names the failed attempt whose server-side verdict
            # authorizes this automatic retry. Manual creates omit it.
            body["auto_retry_of_attempt"] = auto_retry_of_attempt
        try:
            data = await self.studio_request_with_replay(
                "POST", path, body, grant, deadline_at, backoff_base=backoff_base
            )
        except ClientError as exc:
            if exc.code != "attempt_closed":
                raise
            return await self._studio_closed_attempt_result(
                is_video=True,
                run_id=run_id,
                node_id=node_id,
                list_index=list_index,
                attempt=cur_attempt,
                grant=grant,
                deadline_at=deadline_at,
                backoff_base=backoff_base,
            )
        att = data.get("attempt")
        state = att.get("state") if isinstance(att, dict) else None
        if state in ("failed", "cancelled"):
            code = att.get("error_code") if isinstance(att, dict) else None
            raise ClientError(code or f"attempt_{state}")
        return data

    async def studio_video_get(
        self,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/video_get"
        body = {
            "list_index": list_index,
            "attempt": attempt,
        }
        return await self.studio_request_with_replay(
            "POST", path, body, grant, deadline_at, backoff_base=backoff_base
        )

    async def studio_video_cancel(
        self,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/video_cancel"
        body = {
            "list_index": list_index,
            "attempt": attempt,
        }
        return await self.studio_request_with_replay(
            "POST",
            path,
            body,
            grant,
            deadline_at,
            backoff_base=backoff_base,
            disconnect_window_seconds=HOSTED_NODE_CANCEL_DISCONNECT_WINDOW_SECONDS,
        )

    async def studio_concat_create(
        self,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        interaction_ids: list[str],
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/concat_create"
        body = {
            "list_index": list_index,
            "attempt": attempt,
            "interaction_ids": interaction_ids,
        }
        return await self.studio_request_with_replay(
            "POST", path, body, grant, deadline_at, backoff_base=backoff_base
        )

    async def studio_concat_get(
        self,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/concat_get"
        body = {
            "list_index": list_index,
            "attempt": attempt,
        }
        return await self.studio_request_with_replay(
            "POST", path, body, grant, deadline_at, backoff_base=backoff_base
        )

    async def studio_image_get(
        self,
        run_id: str,
        node_id: str,
        list_index: int,
        attempt: int,
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
    ) -> dict[str, Any]:
        """Read this attempt's terminal image state; never places an order."""
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/image_get"
        body = {
            "list_index": list_index,
            "attempt": attempt,
        }
        return await self.studio_request_with_replay(
            "POST", path, body, grant, deadline_at, backoff_base=backoff_base
        )

    async def studio_image_create(
        self,
        run_id: str,
        node_id: str,
        list_index: int = 0,
        attempt: int | None = None,
        prompt: str = "",
        grant: str = "",
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
        in_flight_wait_base: float = HOSTED_IN_FLIGHT_WAIT_BASE_SECONDS,
    ) -> dict[str, Any]:
        """POST the image node's request; the gateway snapshots and prices it."""
        from .execution import get_node_attempt

        cur_attempt = (
            attempt if attempt is not None else get_node_attempt(node_id, list_index)
        )
        path = f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/image_create"
        # The gateway snapshotted model and aspect_ratio at run creation;
        # its image_create body refuses unknown fields, so never resend them.
        body = {
            "list_index": list_index,
            "attempt": cur_attempt,
            "prompt": prompt,
        }
        try:
            # A replay that meets the first call still drawing waits for it
            # instead of failing the node.
            data = await self._studio_request_waiting_in_flight(
                path,
                body,
                grant,
                deadline_at,
                backoff_base=backoff_base,
                in_flight_wait_base=in_flight_wait_base,
            )
        except ClientError as exc:
            if exc.code != "attempt_closed":
                raise
            return await self._studio_closed_attempt_result(
                is_video=False,
                run_id=run_id,
                node_id=node_id,
                list_index=list_index,
                attempt=cur_attempt,
                grant=grant,
                deadline_at=deadline_at,
                backoff_base=backoff_base,
            )
        if data.get("state") == "failed":
            code = data.get("error_code")
            raise ClientError(
                code if isinstance(code, str) and code else "attempt_failed"
            )
        return data

    async def studio_media_upload(
        self,
        run_id: str,
        node_id: str,
        field: str,
        list_index: int,
        content: bytes,
        content_type: str,
        grant: str,
        deadline_at: Any = None,
        *,
        backoff_base: float = 0.05,
        disconnect_window_seconds: float = HOSTED_NODE_DISCONNECT_WINDOW_SECONDS,
    ) -> str:
        """PUT one image input to the internal upload route; returns the ref."""
        import urllib.parse

        deadline_ts = self._normalize_deadline(deadline_at)
        path = (
            f"/v1/studio/internal/runs/{run_id}/nodes/{node_id}/inputs/"
            f"{urllib.parse.quote(field, safe='')}"
        )
        if list_index:
            path += f"?list_index={int(list_index)}"
        url = urllib.parse.urljoin(
            self._settings.api_origin.rstrip("/") + "/", path.lstrip("/")
        )
        headers = {
            "Authorization": f"Bearer {grant}",
            "Content-Type": content_type,
        }
        if deadline_ts is not None and self._now() >= deadline_ts:
            raise ClientError("run_deadline_exceeded")
        last: ClientError | None = None
        disconnect_window = _DisconnectWindow(disconnect_window_seconds)
        throttle_attempts = 0
        while True:
            if deadline_ts is not None and self._now() >= deadline_ts:
                raise ClientError("run_deadline_exceeded")
            req_timeout = self._upload_request_timeout(deadline_ts)
            try:
                resp = await self._send_request(
                    "PUT",
                    url,
                    content=content,
                    headers=headers,
                    timeout=req_timeout,
                )
                if resp.status_code in (502, 503, 504):
                    last = ClientError("upload_failed", status_code=resp.status_code)
                elif (
                    resp.status_code == 429
                    and _error_type(resp) == HOSTED_THROTTLE_ERROR_TYPE
                ):
                    disconnect_window.reset()
                    throttle_attempts += 1
                    if throttle_attempts >= HOSTED_THROTTLE_MAX_ATTEMPTS:
                        self._handle_response(resp)
                        raise ClientError("rate_limited", status_code=resp.status_code)
                    backoff = _throttle_wait_seconds(
                        resp, throttle_attempts
                    ) * random.uniform(0.8, 1.2)
                    if deadline_ts is not None and self._now() + backoff >= deadline_ts:
                        raise ClientError("run_deadline_exceeded")
                    await self._async_sleep(backoff)
                    continue
                else:
                    data = self._handle_response(resp)
                    ref = data.get("upload_ref")
                    if not isinstance(ref, str) or not ref:
                        raise ClientError("invalid_upload_ticket")
                    return ref
            except ClientError as exc:
                if exc.code in ("network_error", "timeout"):
                    last = exc
                else:
                    raise
            if not disconnect_window.record_failure(self._now()):
                raise last or ClientError("upload_failed")
            backoff = _disconnect_backoff_seconds(
                backoff_base,
                disconnect_window.attempts,
                random.uniform(0.8, 1.2),
            )
            if deadline_ts is not None and self._now() + backoff >= deadline_ts:
                raise ClientError("run_deadline_exceeded")
            await self._async_sleep(backoff)

    async def images_generate(
        self,
        body: dict,
        *,
        idempotency_key: str | None = None,
        timeout: float = 120.0,
        sleep: Any = None,
    ) -> dict[str, Any]:
        """Direct (non-hosted) POST /v1/images/generations with Idempotency-Key.

        Accepts both synchronous 200 ``data`` responses and 202 accepted
        pending orders. When ``idempotency_key`` is provided, freezes the
        serialized body bytes and retries transport/5xx/malformed ambiguity up
        to three attempts total with the exact same key and bytes. 4xx is never
        retried.
        """
        self.last_image_status_code = None
        self.last_image_interaction_id = None

        if idempotency_key is not None:
            self._validate_idempotency_key(idempotency_key)

        if not isinstance(body, dict):
            raise ClientError("invalid_body")

        serialized_bytes = json.dumps(
            body, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key

        max_attempts = 3 if idempotency_key is not None else 1
        attempts = 0
        last_error: ClientError | None = None

        old_timeout = self._http.timeout
        self._http.timeout = httpx.Timeout(timeout, connect=10.0)
        try:
            while attempts < max_attempts:
                attempts += 1
                try:
                    resp = await self._send_request(
                        "POST",
                        "/v1/images/generations",
                        content=serialized_bytes,
                        headers=headers,
                    )
                    retry_after = _parse_retry_after(resp.headers.get("retry-after"))

                    if 200 <= resp.status_code < 300:
                        try:
                            payload = resp.json()
                        except (ValueError, TypeError):
                            if max_attempts > 1:
                                last_error = ClientError(
                                    "malformed_response",
                                    status_code=resp.status_code,
                                    retry_after_seconds=retry_after,
                                )
                                continue
                            raise ClientError(
                                "invalid_json",
                                status_code=resp.status_code,
                                retry_after_seconds=retry_after,
                            ) from None

                        if not isinstance(payload, dict):
                            if max_attempts > 1:
                                last_error = ClientError(
                                    "malformed_response",
                                    status_code=resp.status_code,
                                    retry_after_seconds=retry_after,
                                )
                                continue
                            raise ClientError(
                                "invalid_response_shape",
                                status_code=resp.status_code,
                                retry_after_seconds=retry_after,
                            )

                        header_iid = resp.headers.get("x-inferway-interaction-id")
                        if isinstance(header_iid, str):
                            header_iid = header_iid.strip() or None
                        else:
                            header_iid = None
                        self.last_image_status_code = resp.status_code
                        self.last_image_interaction_id = header_iid
                        return payload

                    if 400 <= resp.status_code < 500:
                        self._handle_response(resp)

                    last_error = ClientError(
                        "server_error",
                        status_code=resp.status_code,
                        retry_after_seconds=retry_after,
                    )

                except ClientError as exc:
                    if exc.status_code is not None and 400 <= exc.status_code < 500:
                        raise
                    if exc.code in (
                        "redirect_refused",
                        "unauthorized_origin",
                        "invalid_idempotency_key",
                    ):
                        raise
                    last_error = exc

                if attempts < max_attempts and sleep is not None:
                    delay = last_error.retry_after_seconds if last_error else None
                    if delay is not None and delay > 0:
                        await sleep(delay)

            if last_error is not None:
                raise last_error

            raise ClientError("create_ambiguous")
        finally:
            self._http.timeout = old_timeout


def create_client(
    settings: ClientSettings,
    *,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[Any]] | None = None,
) -> InferwayClient:
    """Create an InferwayClient with settings and http client."""
    http = create_http_client(settings)
    return InferwayClient(http, settings=settings, clock=clock, sleep=sleep)
