"""Runtime execution coordinator for Inferway ComfyUI nodes."""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import hashlib
import io
import logging
import os
import random
import re
import shutil
import ssl
import stat
import tempfile
import time
import urllib.parse
import weakref
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import av
import httpx
import numpy as np
import torch
from comfy_execution.utils import get_executing_context
from PIL import Image

from .client import create_client
from .contracts import (
    H3_VIDEO_MODEL,
    SHA256_HEX_RE,
    TEXT_ONLY_VIDEO_MODELS,
    ContractError,
    DownloadSpec,
    read_models,
    read_result,
    validate_create,
    validate_media_slots,
)
from .credential_store import is_valid_profile_name
from .credentials import ClientError, ClientSettings, load_settings, settings_provider
from .execution import (
    AUTO_WAIT_TIMEOUT,
    WAIT_TIMEOUT_MIN_SECONDS,
    ExecutionConflict,
    ExecutionRecord,
    ExecutionRegistry,
    ExecutionSlot,
    StatusCallback,
    WaitTimeoutError,
    is_valid_wait_timeout,
    next_hosted_poll_delay,
    resolve_wait_timeout,
    wait_for_result,
)
from .media import (
    MediaCache,
    download_result,
    encode_input_image,
    upload_image,
    upload_studio_input,
)
from .messages import (
    bilingual_errors,
    create_uncertain_message,
    describe_status,
    failure_message,
    human_message,
    interrupt_message,
    is_closed_code,
    order_placed_failure,
)

_logger = logging.getLogger(__name__)

# Windows has no POSIX uid or permission bits (see media._IS_WINDOWS). The
# runtime keeps its own flag so each module can be patched independently.
_IS_WINDOWS = os.name == "nt"

VERIFIED_PRODUCTION_RESULT_ORIGIN = (
    "https://60a726db174bce17c89497b7184eb752.r2.cloudflarestorage.com"
)

INTERACTION_ID_RE = re.compile(r"^int_[0-9a-f]{32}$")

_INTERACTION_TO_NODE: dict[str, tuple[str, int, int]] = {}


def record_interaction_node(
    interaction_id: str, node_id: str, list_index: int = 0, attempt: int = 1
) -> None:
    """Record originating video node identity for downstream resume/cancel."""
    if interaction_id:
        _INTERACTION_TO_NODE[interaction_id] = (
            str(node_id),
            int(list_index),
            int(attempt),
        )


def get_interaction_node(interaction_id: str) -> tuple[str, int, int] | None:
    """Get originating (node_id, list_index, attempt) for an interaction."""
    return _INTERACTION_TO_NODE.get(interaction_id)


# Codes a create request can fail with *without* the client knowing whether the
# order reached the service. Only these (and Stop landing mid-create) may say
# "the outcome is unknown"; every other failure is a definitive rejection.
_CREATE_UNCERTAIN_CODES = frozenset(
    {
        "timeout",
        "network_error",
        "server_error",
        "service_unavailable",
        "create_ambiguous",
    }
)


def validate_interaction_id(interaction_id: object) -> str:
    if not isinstance(interaction_id, str):
        raise ContractError("invalid_interaction_id")
    if not INTERACTION_ID_RE.fullmatch(interaction_id):
        raise ContractError("invalid_interaction_id")
    return interaction_id


# ---------------------------------------------------------------------------
# T-2726: the narrow automatic retry of a failed hosted video attempt
# ---------------------------------------------------------------------------

#: One automatic retry waits this long (plus 0..15 s of jitter) before it
#: mints the next attempt, so a transient provider failure is not hammered.
HOSTED_VIDEO_RETRY_BASE_SECONDS = 30.0
HOSTED_VIDEO_RETRY_JITTER_SECONDS = 15.0

#: The attempt ceiling the runner enforces locally; the server's admission
#: gate is the authority, this only stops a malformed answer from looping.
HOSTED_VIDEO_RETRY_MAX_ATTEMPT = 2

#: The only interaction failure codes the server can mark retryable. The
#: runner still reads the server's own ``retryable`` verdict; this set is a
#: second, local read of the same closed vocabulary.
RETRYABLE_INTERACTION_FAILURE_CODES = frozenset(
    {"provider_unavailable", "generation_failed"}
)


def hosted_video_retry_delay(random_source: Any = None) -> float:
    """The pre-retry wait: 30 s plus up to 15 s of jitter, source injectable."""
    draw = random.uniform if random_source is None else random_source
    return HOSTED_VIDEO_RETRY_BASE_SECONDS + draw(
        0.0, HOSTED_VIDEO_RETRY_JITTER_SECONDS
    )


def hosted_video_failure_retryable(get_data: Mapping[str, Any]) -> bool:
    """True only when the server's terminal-failed poll carries every proof.

    Both the attempt's ``retryable`` verdict and the interaction's failure
    block must be present; a missing or malformed block fails closed, and a
    charged failure is never retried.
    """
    attempt = get_data.get("attempt")
    interaction = get_data.get("interaction")
    if not isinstance(attempt, Mapping) or not isinstance(interaction, Mapping):
        return False
    if attempt.get("retryable") is not True:
        return False
    failure = interaction.get("failure")
    if not isinstance(failure, Mapping):
        return False
    if failure.get("charged") is not False:
        return False
    return failure.get("code") in RETRYABLE_INTERACTION_FAILURE_CODES


@dataclass(frozen=True)
class VideoResultReference:
    """Hosted-mode video output: the interaction id plus result metadata.

    A hosted run never moves video bytes through the runner, so the node hands
    downstream a reference instead of a decoded tensor. The metadata is the
    result's own descriptive block (size, digest, media type) and deliberately
    carries no download URL: the signed link is served to the browser by the
    gateway, never held by the runner.
    """

    interaction_id: str
    metadata: Mapping[str, Any]


def hosted_video_reference(
    interaction_id: str, spec: DownloadSpec
) -> VideoResultReference:
    """Build the by-reference result for one succeeded interaction."""
    return VideoResultReference(
        interaction_id=interaction_id,
        metadata={
            "byte_count": spec.byte_count,
            "sha256": spec.sha256,
            "mime_type": spec.mime_type,
        },
    )


# Shared with nodes_extra, which must not import this module (torch/av).
_bilingual_errors = bilingual_errors


def _send_progress_text(text: str, node_id: str) -> None:
    """Show one bilingual status line on the node.

    Never raises: a dead or absent PromptServer must not be able to abort a
    live, billable order.
    """
    try:
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return
        instance.send_progress_text(text, node_id)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Inferway progress text failed: %s", type(exc).__name__)


# One ProgressBar per *wait*, held by the status callback that owns that wait.
# Reusing a bar across runs would keep ComfyUI 0.37.0's ``_last_sent_value``
# throttle armed, and the second run's smaller first value would never reach
# the frontend.


def _make_status_callback(
    node_id: str | None,
    *,
    deadline: float,
    auto_wait: bool,
    interaction_id: str | None = None,
) -> StatusCallback | None:
    """Bridge one wait's ``op=get`` payloads to ComfyUI's progress surfaces."""
    if node_id is None:
        return None
    node_id = str(node_id)
    holder: dict[str, Any] = {}

    def on_status(payload: dict) -> None:
        report = describe_status(
            payload,
            remaining_seconds=deadline - time.monotonic(),
            auto_wait=auto_wait,
            interaction_id=interaction_id,
        )
        _send_progress_text(report.text, node_id)
        if report.bar_value is None:
            return
        bar = holder.get("bar")
        if bar is None:
            from comfy.utils import ProgressBar

            # node_id is resolved from the executing context by ComfyUI's hook,
            # which keeps this working on builds whose ProgressBar has no such
            # constructor argument.
            bar = ProgressBar(report.bar_total)
            holder["bar"] = bar
        bar.update_absolute(report.bar_value, report.bar_total)

    return on_status


def _is_processing_interrupt(exc: BaseException) -> bool:
    try:
        from comfy.model_management import InterruptProcessingException
    except Exception:  # noqa: BLE001
        return False
    return isinstance(exc, InterruptProcessingException)


def _note_interrupt(node_id: str | None, interaction_id: str) -> None:
    """Explain what Stop did *without* changing the exception ComfyUI catches."""
    if node_id is None:
        return
    try:
        _send_progress_text(interrupt_message(interaction_id), str(node_id))
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Inferway interrupt note failed: %s", type(exc).__name__)


def _note_create_uncertain(node_id: str | None, code: str) -> None:
    """Stop landed mid-create: the order may exist, so say so on the node."""
    if node_id is None:
        return
    try:
        _send_progress_text(create_uncertain_message(code), str(node_id))
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Inferway create note failed: %s", type(exc).__name__)


def _order_placed_error(exc: BaseException, interaction_id: str) -> ContractError:
    """Re-render a post-create failure so it never suggests a second order.

    Text that is already rendered (the service's own terminal verdict, or a
    local wait timeout) is passed through untouched -- those already say the
    right thing and carry their own code line.
    """
    code = exc.code if isinstance(exc, ClientError) else str(exc)
    if not is_closed_code(code):
        return exc if isinstance(exc, ContractError) else ContractError(code)
    if code.endswith(f"_{interaction_id}"):
        code = code[: -(len(interaction_id) + 1)]
    return ContractError(order_placed_failure(code, interaction_id))


def _terminal_message(payload: dict, state: str, interaction_id: str) -> str:
    failure = payload.get("failure")
    if not isinstance(failure, dict):
        failure = {}
    return failure_message(
        state,
        interaction_id,
        failure.get("charged"),
        failure.get("message"),
    )


_registry = ExecutionRegistry()
_cache: MediaCache | None = None
_cache_dir: Path | None = None
_slot_fingerprints: dict[ExecutionSlot, str] = {}


def get_registry() -> ExecutionRegistry:
    return _registry


def clear_prompt_fingerprints(prompt_id: str) -> None:
    slots_to_delete = [s for s in _slot_fingerprints if s.prompt_id == prompt_id]
    for s in slots_to_delete:
        del _slot_fingerprints[s]


def reset_runtime_state() -> None:
    """Reset registry, media cache, and slot fingerprints deterministically."""
    global _registry
    _slot_fingerprints.clear()
    _registry = ExecutionRegistry()
    _cleanup_cache_dir()


def _cleanup_cache_dir() -> None:
    global _cache_dir, _cache
    cache, _cache = _cache, None
    d = _cache_dir
    _cache_dir = None
    if d is not None and d.exists():
        if cache is not None:
            # Retry files Windows parked because ComfyUI still held them open.
            cache.retry_deferred_unlinks()
        if _IS_WINDOWS:
            # ComfyUI empties its own temp directory on the next start, so a
            # file still held open by a preview/save node may survive until
            # then; ignore_errors covers exactly those locked files.
            shutil.rmtree(d, ignore_errors=True)
            return
        st = d.stat()
        if st.st_uid == os.getuid():
            shutil.rmtree(d)


def get_media_cache() -> MediaCache:
    global _cache, _cache_dir
    if _cache is None:
        try:
            import folder_paths

            base_tmp = Path(folder_paths.get_temp_directory())
            base_tmp.mkdir(parents=True, exist_ok=True)
            # Resolve now that the directory exists: users commonly keep the
            # ComfyUI temp directory behind a symlink/junction, and the cache
            # rejects any symlink ancestor below this trusted root.
            base_tmp = base_tmp.resolve()
        except Exception as e:
            raise RuntimeError("comfy_temp_directory_unavailable") from e

        if not base_tmp.is_dir():
            raise RuntimeError("comfy_temp_directory_unavailable")

        target_dir = Path(
            tempfile.mkdtemp(prefix=f"inferway_proc_{os.getpid()}_", dir=base_tmp)
        )
        st = target_dir.lstat()
        if not stat.S_ISDIR(st.st_mode):
            raise RuntimeError("invalid_cache_directory")
        if not _IS_WINDOWS:
            if st.st_uid != os.getuid():
                raise RuntimeError("unowned_cache_directory")
            # mkdtemp creates an owner-only directory. Verify that boundary instead
            # of broadening permissions if a restrictive umask or filesystem differs.
            if stat.S_IMODE(st.st_mode) != 0o700:
                # This newly created directory is empty; rmdir needs no read access.
                target_dir.rmdir()
                raise RuntimeError("invalid_cache_directory_permissions")
        try:
            cache = MediaCache(target_dir)
        except Exception:
            # Only remove the exact directory we created, never a replacement.
            try:
                current = target_dir.lstat()
                if (current.st_dev, current.st_ino) == (st.st_dev, st.st_ino):
                    shutil.rmtree(target_dir)
            except FileNotFoundError:
                pass
            except OSError:
                _logger.warning("Failed to remove rejected private cache directory")
            raise
        _cache_dir = target_dir
        _cache = cache
        atexit.register(_cleanup_cache_dir)
    return _cache


def get_allowed_download_origins(development_mode: bool) -> set[str]:
    origins = {VERIFIED_PRODUCTION_RESULT_ORIGIN}
    custom = os.environ.get("INFERWAY_COMFY_DOWNLOAD_ORIGINS")
    if custom:
        if not development_mode:
            raise ContractError("invalid_download_origin")
        for orig in custom.split(","):
            orig = orig.strip()
            if not orig:
                continue
            if any(ord(c) < 32 or ord(c) == 127 for c in orig):
                raise ContractError("invalid_download_origin")
            try:
                parsed = urllib.parse.urlsplit(orig)
                _ = parsed.port
            except (ValueError, Exception):  # noqa: BLE001
                raise ContractError("invalid_download_origin") from None
            if (
                parsed.scheme == "https"
                and parsed.hostname in ("127.0.0.1", "localhost", "::1")
                and not (
                    parsed.username
                    or parsed.password
                    or (parsed.path and parsed.path != "/")
                    or parsed.query
                    or parsed.fragment
                )
            ):
                origins.add(f"{parsed.scheme}://{parsed.netloc}")
            else:
                raise ContractError("invalid_download_origin")
    return origins


def create_download_client(development_mode: bool) -> httpx.AsyncClient:
    verify: ssl.SSLContext | bool = True
    if development_mode:
        ca_file = os.environ.get("INFERWAY_COMFY_CA_FILE")
        if ca_file:
            try:
                ctx = ssl.create_default_context(cafile=ca_file)
                verify = ctx
            except Exception:  # noqa: BLE001
                raise ContractError("ca_load_failed") from None
    return httpx.AsyncClient(
        verify=verify,
        follow_redirects=False,
        trust_env=False,
    )


def check_processing_interrupted() -> None:
    try:
        from comfy import model_management

        if hasattr(model_management, "throw_exception_if_processing_interrupted"):
            model_management.throw_exception_if_processing_interrupted()
    except (ImportError, Exception):  # noqa: BLE001, S110
        pass


async def interruptible_sleep(seconds: float) -> None:
    interval = 0.05
    remaining = seconds
    while remaining > 0:
        check_processing_interrupted()
        step = min(interval, remaining)
        await asyncio.sleep(step)
        remaining -= step
        check_processing_interrupted()


_T = TypeVar("_T")


async def run_interruptible(coro: Awaitable[_T]) -> _T:
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            check_processing_interrupted()
            done, _ = await asyncio.wait([task], timeout=0.05)
            if done:
                return await task
            check_processing_interrupted()
        return await task
    except BaseException:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001, S110
                pass
        raise


def compute_content_fingerprint(
    model: str,
    prompt: str,
    duration_seconds: int,
    seed: int | None,
    width: int | None,
    height: int | None,
    image_bytes: dict[str, bytes],
    aspect_ratio: str | None = None,
) -> str:
    hasher = hashlib.sha256()
    parts = [
        model,
        prompt,
        str(duration_seconds),
        str(seed) if seed is not None else "",
        str(width) if width is not None else "",
        str(height) if height is not None else "",
    ]
    for p in parts:
        hasher.update(p.encode("utf-8"))
        hasher.update(b"\x00")
    if aspect_ratio:
        hasher.update(aspect_ratio.encode("utf-8"))
        hasher.update(b"\x00")
    for slot in sorted(image_bytes.keys()):
        hasher.update(slot.encode("utf-8"))
        hasher.update(hashlib.sha256(image_bytes[slot]).digest())
    return hasher.hexdigest()


async def download_and_wrap_video(
    spec: DownloadSpec,
    settings: ClientSettings,
    record: ExecutionRecord | None,
) -> Any:
    cache = get_media_cache()
    lease = cache.allocate(spec.byte_count)
    download_success = False
    try:
        dl_client = create_download_client(settings.development_mode)
        try:
            allowed_origins = get_allowed_download_origins(settings.development_mode)
            await run_interruptible(
                download_result(
                    dl_client,
                    spec=spec,
                    allowed_origins=allowed_origins,
                    destination=lease.path,
                    development_mode=settings.development_mode,
                )
            )
        finally:
            await dl_client.aclose()

        lease.mark_complete()

        try:
            with av.open(str(lease.path)) as container:
                if not container.streams.video:
                    raise ContractError("invalid_video_stream")
                v_stream = container.streams.video[0]
                if (v_stream.width or 0) <= 0 or (v_stream.height or 0) <= 0:
                    raise ContractError("invalid_video_dimensions")
                frame_found = False
                for frame in container.decode(v_stream):
                    if frame.width <= 0 or frame.height <= 0:
                        raise ContractError("invalid_video_dimensions")
                    frame_found = True
                    break
                if not frame_found:
                    raise ContractError("empty_video_stream")
        except ContractError:
            raise
        except Exception:  # noqa: BLE001
            raise ContractError("video_decode_failed") from None

        from comfy_api.latest import InputImpl

        video = InputImpl.VideoFromFile(str(lease.path))
        weakref.finalize(video, lease.release)
        if record is not None:
            record.result = video
            record.cache_token = str(lease.path)
        download_success = True
        return video
    finally:
        if not download_success:
            try:
                lease.release()
            except Exception as cleanup_err:  # noqa: BLE001
                _logger.warning(
                    "Failed to release lease during cleanup: %s", cleanup_err
                )


@_bilingual_errors
async def execute_generate(
    model: str = H3_VIDEO_MODEL,
    prompt: str = "",
    duration_seconds: int = 5,
    resolution: str = "default",
    seed: str = "",
    first_frame: torch.Tensor | None = None,
    last_frame: torch.Tensor | None = None,
    ref_image_1: torch.Tensor | None = None,
    ref_image_2: torch.Tensor | None = None,
    ref_image_3: torch.Tensor | None = None,
    ref_image_4: torch.Tensor | None = None,
    ref_image_5: torch.Tensor | None = None,
    ref_image_6: torch.Tensor | None = None,
    ref_image_7: torch.Tensor | None = None,
    ref_image_8: torch.Tensor | None = None,
    ref_image_9: torch.Tensor | None = None,
    ref_image_10: torch.Tensor | None = None,
    ref_image_11: torch.Tensor | None = None,
    ref_image_12: torch.Tensor | None = None,
    ref_image_13: torch.Tensor | None = None,
    ref_image_14: torch.Tensor | None = None,
    ref_image_15: torch.Tensor | None = None,
    ref_image_16: torch.Tensor | None = None,
    ref_image_17: torch.Tensor | None = None,
    ref_image_18: torch.Tensor | None = None,
    ref_image_19: torch.Tensor | None = None,
    ref_image_20: torch.Tensor | None = None,
    ref_image_21: torch.Tensor | None = None,
    ref_image_22: torch.Tensor | None = None,
    ref_image_23: torch.Tensor | None = None,
    ref_image_24: torch.Tensor | None = None,
    ref_image_25: torch.Tensor | None = None,
    ref_image_26: torch.Tensor | None = None,
    ref_image_27: torch.Tensor | None = None,
    ref_image_28: torch.Tensor | None = None,
    ref_image_29: torch.Tensor | None = None,
    ref_image_30: torch.Tensor | None = None,
    aspect_ratio: str | None = None,
    profile: str = "default",
    wait_timeout_seconds: int = 0,
    node_id: str | None = None,
    legacy: bool = False,
    **extra: Any,
) -> tuple[Any, str, str]:
    if legacy and type(wait_timeout_seconds) is int and 1 <= wait_timeout_seconds <= 59:
        # 0.1.3 and older workflows saved 1-59 s; honour them as a 60 s wait
        # rather than failing a workflow that used to run. V2 keeps the strict
        # rule: it never shipped with those values.
        wait_timeout_seconds = WAIT_TIMEOUT_MIN_SECONDS

    # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
    if settings_provider() is None and not is_valid_profile_name(profile):
        raise ContractError("invalid_profile")

    if not is_valid_wait_timeout(wait_timeout_seconds):
        raise ContractError("invalid_wait_timeout")

    auto_wait = wait_timeout_seconds == AUTO_WAIT_TIMEOUT
    wait_budget = resolve_wait_timeout(wait_timeout_seconds)

    ctx = get_executing_context()
    if ctx is None or not ctx.prompt_id or not ctx.node_id:
        raise ContractError("missing_execution_context")
    status_node_id = node_id if node_id is not None else str(ctx.node_id)

    # Parse and validate seed. The legacy node hands over a decimal string (an
    # empty one means "no seed pinned"); the V2 node always sends digits.
    seed_val: int | None = None
    if seed is not None and str(seed).strip() != "":
        s = str(seed).strip()
        if len(s) > 20 or not s.isdigit():
            raise ContractError("invalid_seed")
        try:
            seed_val = int(s)
        except (ValueError, OverflowError):
            raise ContractError("invalid_seed") from None
        if not (0 <= seed_val < 2**64):
            raise ContractError("invalid_seed")

    # Parse and validate resolution
    width_val: int | None = None
    height_val: int | None = None
    if resolution is None or not isinstance(resolution, str):
        raise ContractError("invalid_resolution")
    if resolution != "default":
        parts = resolution.split("x")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ContractError("invalid_resolution")
        width_val = int(parts[0])
        height_val = int(parts[1])
        if width_val <= 0 or height_val <= 0:
            raise ContractError("invalid_resolution")

    aspect_ratio_val: str | None = None
    if aspect_ratio is not None:
        if not isinstance(aspect_ratio, str):
            raise ContractError("invalid_aspect_ratio")
        s = aspect_ratio.strip()
        if s != "":
            aspect_ratio_val = s

    settings = load_settings(os.environ, profile=profile)
    slot = ExecutionSlot(
        origin=settings.api_origin,
        profile=settings.profile,
        prompt_id=ctx.prompt_id,
        node_id=str(ctx.node_id),
        list_index=ctx.list_index,
    )
    record, lock = get_registry().get_or_create(slot)

    async with lock:
        # Validate and serialize IMAGE tensors
        images: dict[str, torch.Tensor | None] = {
            "first_frame": first_frame,
            "last_frame": last_frame,
            "ref_image_1": ref_image_1,
            "ref_image_2": ref_image_2,
            "ref_image_3": ref_image_3,
            "ref_image_4": ref_image_4,
            "ref_image_5": ref_image_5,
            "ref_image_6": ref_image_6,
            "ref_image_7": ref_image_7,
            "ref_image_8": ref_image_8,
            "ref_image_9": ref_image_9,
            "ref_image_10": ref_image_10,
            "ref_image_11": ref_image_11,
            "ref_image_12": ref_image_12,
            "ref_image_13": ref_image_13,
            "ref_image_14": ref_image_14,
            "ref_image_15": ref_image_15,
            "ref_image_16": ref_image_16,
            "ref_image_17": ref_image_17,
            "ref_image_18": ref_image_18,
            "ref_image_19": ref_image_19,
            "ref_image_20": ref_image_20,
            "ref_image_21": ref_image_21,
            "ref_image_22": ref_image_22,
            "ref_image_23": ref_image_23,
            "ref_image_24": ref_image_24,
            "ref_image_25": ref_image_25,
            "ref_image_26": ref_image_26,
            "ref_image_27": ref_image_27,
            "ref_image_28": ref_image_28,
            "ref_image_29": ref_image_29,
            "ref_image_30": ref_image_30,
        }
        # Refused here, before the first upload or order request.
        if model in TEXT_ONLY_VIDEO_MODELS and any(
            image is not None for image in images.values()
        ):
            raise ContractError("model_text_only")
        image_bytes: dict[str, bytes] = {}
        image_types: dict[str, str] = {}
        for sname, img_tensor in images.items():
            if img_tensor is not None:
                if (
                    not isinstance(img_tensor, torch.Tensor)
                    or img_tensor.ndim != 4
                    or img_tensor.shape[0] != 1
                ):
                    raise ContractError("invalid_image_batch")
                if not torch.isfinite(img_tensor).all():
                    raise ContractError("invalid_image_values")
                if (img_tensor < 0.0).any() or (img_tensor > 1.0).any():
                    raise ContractError("invalid_image_values")
                if img_tensor.shape[3] not in (1, 3, 4):
                    raise ContractError("invalid_image_channels")

                t = img_tensor[0]
                arr = (t.cpu().numpy() * 255.0).round().astype(np.uint8)
                if arr.shape[2] == 1:
                    pil_img = Image.fromarray(arr.squeeze(2), mode="L")
                elif arr.shape[2] == 3:
                    pil_img = Image.fromarray(arr, mode="RGB")
                elif arr.shape[2] == 4:
                    pil_img = Image.fromarray(arr, mode="RGBA")
                else:
                    raise ContractError("invalid_image_channels")

                image_bytes[sname], image_types[sname] = await asyncio.to_thread(
                    encode_input_image, pil_img
                )

        # Slot relationship validation before upload
        attached_slots = set(image_bytes.keys())
        frames = [s for s in attached_slots if s in ("first_frame", "last_frame")]
        refs = [s for s in attached_slots if s.startswith("ref_image")]
        if frames and refs:
            raise ContractError("mode_media_conflict")
        if "last_frame" in frames and "first_frame" not in frames:
            raise ContractError("first_frame_required")
        for index in range(1, 31):
            if f"ref_image_{index}" in refs and not all(
                f"ref_image_{earlier}" in refs for earlier in range(1, index)
            ):
                raise ContractError("ref_image_gap")

        fingerprint = compute_content_fingerprint(
            model=model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            seed=seed_val,
            width=width_val,
            height=height_val,
            image_bytes=image_bytes,
            aspect_ratio=aspect_ratio_val,
        )

        existing_fp = _slot_fingerprints.get(slot)
        if existing_fp is not None and existing_fp != fingerprint:
            raise ExecutionConflict("changed_intent_same_slot")
        if record.fingerprint is not None and record.fingerprint != fingerprint:
            raise ExecutionConflict("changed_intent_same_slot")

        # Pin fingerprint in runtime map BEFORE first upload
        _slot_fingerprints[slot] = fingerprint

        client = create_client(settings)
        provider = settings_provider()
        if provider is not None and getattr(provider, "run_id", None):
            run_id = provider.run_id
            grant = getattr(provider, "grant", provider.settings.api_key)
            deadline_at = getattr(provider, "deadline_at", None)
            from .execution import get_node_attempt

            attempt = get_node_attempt(slot.node_id, slot.list_index or 0)
            upload_refs: dict[str, str] = {}
            for sname, raw_bytes in sorted(image_bytes.items()):
                if sname in record.uploaded_ids:
                    upload_refs[sname] = record.uploaded_ids[sname]
                    continue
                upload_refs[sname] = await run_interruptible(
                    upload_studio_input(
                        client,
                        run_id=run_id,
                        node_id=slot.node_id,
                        field=sname,
                        list_index=slot.list_index or 0,
                        content=raw_bytes,
                        content_type=image_types[sname],
                        grant=grant,
                        deadline_at=deadline_at,
                    )
                )
                record.set_uploaded_id(sname, upload_refs[sname])
            try:
                # T-2726: at most one automatic retry, and only after a polled
                # terminal failure the server itself marked retryable. A create
                # that answers a terminal failure (the client raises), a poll
                # exception, a timeout and the closed/result-unknown reads
                # never reach this loop's retry branch.
                current_attempt = attempt
                retry_of_attempt: int | None = None
                retry_used = False
                while True:
                    create_data = await client.studio_video_create(
                        run_id=run_id,
                        node_id=slot.node_id,
                        list_index=slot.list_index or 0,
                        attempt=current_attempt,
                        prompt=prompt,
                        grant=grant,
                        deadline_at=deadline_at,
                        inputs=upload_refs or None,
                        auto_retry_of_attempt=retry_of_attempt,
                    )
                    att_info = create_data.get("attempt", {})
                    interaction_id = att_info.get("interaction_id") or ""
                    record.interaction_id = interaction_id
                    cur_attempt = att_info.get("attempt", current_attempt)
                    record_interaction_node(
                        interaction_id, slot.node_id, slot.list_index or 0, cur_attempt
                    )

                    if att_info.get("state") == "succeeded":
                        interaction = create_data.get("interaction", {})
                        spec = DownloadSpec(
                            url="",
                            byte_count=interaction.get("byte_count", 0),
                            sha256=interaction.get("sha256", ""),
                            mime_type=interaction.get("mime_type", "video/mp4"),
                        )
                        reference = hosted_video_reference(interaction_id, spec)
                        record.result = reference
                        return reference, interaction_id, "succeeded"

                    poll_deadline = time.monotonic() + resolve_wait_timeout(
                        wait_timeout_seconds
                    )
                    poll_delay: float | None = None
                    while True:
                        if time.monotonic() >= poll_deadline:
                            raise WaitTimeoutError(interaction_id)
                        get_data = await client.studio_video_get(
                            run_id=run_id,
                            node_id=slot.node_id,
                            list_index=slot.list_index or 0,
                            attempt=cur_attempt,
                            grant=grant,
                            deadline_at=deadline_at,
                        )
                        att = get_data.get("attempt", {})
                        att_state = att.get("state")
                        if att_state == "succeeded":
                            interaction = get_data.get("interaction", {})
                            spec = DownloadSpec(
                                url="",
                                byte_count=interaction.get("byte_count", 0),
                                sha256=interaction.get("sha256", ""),
                                mime_type=interaction.get("mime_type", "video/mp4"),
                            )
                            reference = hosted_video_reference(interaction_id, spec)
                            record.result = reference
                            return reference, interaction_id, "succeeded"
                        elif att_state in ("failed", "cancelled"):
                            if (
                                att_state == "failed"
                                and not retry_used
                                and cur_attempt < HOSTED_VIDEO_RETRY_MAX_ATTEMPT
                                and hosted_video_failure_retryable(get_data)
                            ):
                                retry_used = True
                                break
                            err_code = att.get("error_code") or f"attempt_{att_state}"
                            raise ContractError(err_code)
                        poll_delay = next_hosted_poll_delay(poll_delay)
                        await asyncio.sleep(poll_delay)
                    # Stop lands before and after the wait; the sleep itself
                    # polls the interrupt every 50 ms.
                    check_processing_interrupted()
                    await interruptible_sleep(hosted_video_retry_delay())
                    check_processing_interrupted()
                    retry_of_attempt = cur_attempt
                    current_attempt = cur_attempt + 1
            finally:
                await client._http.aclose()

        try:
            # Model capability preflight
            models_payload = await run_interruptible(client.models())
            caps = read_models(models_payload)
            cap = next((c for c in caps if c.model == model), None)
            if cap is None:
                raise ContractError("unknown_model")

            # Validate media slots against capability before upload
            validate_media_slots(attached_slots, cap)

            # Preflight validation with placeholder references
            preflight_body: dict[str, Any] = {
                "op": "create",
                "mode": "background",
                "model": model,
                "prompt": prompt,
                "duration_seconds": duration_seconds,
            }
            if seed_val is not None:
                preflight_body["seed"] = seed_val
            if width_val is not None and height_val is not None:
                preflight_body["width"] = width_val
                preflight_body["height"] = height_val
            if aspect_ratio_val is not None:
                preflight_body["aspect_ratio"] = aspect_ratio_val
            for sname in image_bytes:
                preflight_body[sname] = {"upload_id": "iup_placeholder.sig"}

            validate_create(preflight_body, cap)

            # Upload images wrapped in run_interruptible
            for sname, raw_bytes in sorted(image_bytes.items()):
                if sname in record.uploaded_ids:
                    continue
                purpose = "ref_image" if sname.startswith("ref_image") else sname
                ticket = await run_interruptible(
                    client.prepare_upload(
                        purpose=purpose,
                        content_type=image_types[sname],
                        content_length=len(raw_bytes),
                    )
                )
                upload_id = ticket.get("upload_id")
                upload_url = ticket.get("upload_url", "")
                if not upload_id or not upload_url.endswith(upload_id):
                    raise ContractError("invalid_upload_ticket")

                await run_interruptible(
                    upload_image(
                        client._http,
                        api_origin=settings.api_origin,
                        upload_path=upload_url,
                        content=raw_bytes,
                        content_type=image_types[sname],
                        declared_content_length=len(raw_bytes),
                        development_mode=settings.development_mode,
                    )
                )
                record.set_uploaded_id(sname, upload_id)

            # Build and freeze final validated create body
            final_body: dict[str, Any] = {
                "op": "create",
                "mode": "background",
                "model": model,
                "prompt": prompt,
                "duration_seconds": duration_seconds,
            }
            if seed_val is not None:
                final_body["seed"] = seed_val
            if width_val is not None and height_val is not None:
                final_body["width"] = width_val
                final_body["height"] = height_val
            if aspect_ratio_val is not None:
                final_body["aspect_ratio"] = aspect_ratio_val
            for sname in sorted(image_bytes.keys()):
                final_body[sname] = {"upload_id": record.uploaded_ids[sname]}

            validated_final = validate_create(final_body, cap)
            record.bind(fingerprint, validated_final)

            # Create if needed. A create that fails without an answer may
            # still have reached the service, so it must never say "run it
            # again" -- there is no id to collect it with yet.
            if record.interaction_id is None:
                try:
                    create_resp = await run_interruptible(
                        client.create(record.body, idempotency_key=record.key)
                    )
                except (ClientError, ContractError) as exc:
                    code = exc.code if isinstance(exc, ClientError) else str(exc)
                    if code in _CREATE_UNCERTAIN_CODES:
                        raise ContractError(create_uncertain_message(code)) from None
                    raise
                except BaseException as exc:
                    if _is_processing_interrupt(exc):
                        _note_create_uncertain(status_node_id, "interrupted")
                    raise
                raw_id = create_resp.get("id")
                record.interaction_id = validate_interaction_id(raw_id)
                _logger.info(
                    "Inferway node %s interaction %s state %s",
                    slot.node_id,
                    record.interaction_id,
                    create_resp.get("state"),
                )

            # From here the order exists: every failure below is re-rendered by
            # ``_order_placed_error`` so it points at Resume instead of a blind
            # second Generate run.
            try:
                # Poll until completion or deadline. Neither a deadline nor the
                # Stop button ever sends op=cancel: the order keeps running and
                # is only billed when the video exists.
                deadline = time.monotonic() + wait_budget
                try:
                    interaction = await run_interruptible(
                        wait_for_result(
                            client,
                            record.interaction_id,
                            deadline=deadline,
                            clock=time.monotonic,
                            sleep=interruptible_sleep,
                            on_status=_make_status_callback(
                                status_node_id,
                                deadline=deadline,
                                auto_wait=auto_wait,
                                interaction_id=record.interaction_id,
                            ),
                        )
                    )
                except WaitTimeoutError:
                    raise ContractError(
                        human_message(f"wait_timeout_{record.interaction_id}")
                    ) from None
                except ClientError as e:
                    raise ContractError(f"{e.code}_{record.interaction_id}") from None
                except BaseException as exc:
                    if _is_processing_interrupt(exc):
                        _note_interrupt(status_node_id, record.interaction_id)
                    raise

                resp_id = interaction.get("id")
                if resp_id is not None and resp_id != record.interaction_id:
                    raise ContractError(f"interaction_mismatch_{record.interaction_id}")

                state = interaction.get("state")
                if state in ("failed", "cancelled"):
                    raise ContractError(
                        _terminal_message(interaction, state, record.interaction_id)
                    )

                if state != "succeeded":
                    raise ContractError(f"interaction_unknown_{record.interaction_id}")

                try:
                    spec = read_result(interaction)
                except ContractError as e:
                    raise ContractError(f"{e}_{record.interaction_id}") from None

                if spec is None:
                    raise ContractError(f"delivery_unavailable_{record.interaction_id}")

                if settings_provider() is not None:
                    # Hosted: result by reference, never download_and_wrap_video.
                    reference = hosted_video_reference(record.interaction_id, spec)
                    record.result = reference
                    return reference, record.interaction_id, "succeeded"

                try:
                    video = await download_and_wrap_video(spec, settings, record)
                    return video, record.interaction_id, "succeeded"
                except ContractError as e:
                    err_str = str(e)
                    if record.interaction_id not in err_str:
                        err_str = f"{err_str}_{record.interaction_id}"
                    raise ContractError(err_str) from None
            except (ClientError, ContractError) as exc:
                raise _order_placed_error(exc, record.interaction_id) from None
        finally:
            await client._http.aclose()


@_bilingual_errors
async def execute_resume(
    interaction_id: str = "",
    profile: str = "default",
    wait_timeout_seconds: int = 0,
    node_id: str | None = None,
    legacy: bool = False,
    **extra: Any,
) -> tuple[Any, str, str]:
    if legacy and type(wait_timeout_seconds) is int and 1 <= wait_timeout_seconds <= 59:
        # 0.1.3 and older workflows saved 1-59 s; honour them as a 60 s wait
        # rather than failing a workflow that used to run.
        wait_timeout_seconds = WAIT_TIMEOUT_MIN_SECONDS

    # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
    if settings_provider() is None and not is_valid_profile_name(profile):
        raise ContractError("invalid_profile")

    if not is_valid_wait_timeout(wait_timeout_seconds):
        raise ContractError("invalid_wait_timeout")

    auto_wait = wait_timeout_seconds == AUTO_WAIT_TIMEOUT
    wait_budget = resolve_wait_timeout(wait_timeout_seconds)

    interaction_id = validate_interaction_id(interaction_id)

    if node_id is None:
        ctx = get_executing_context()
        if ctx is not None and getattr(ctx, "node_id", None):
            node_id = str(ctx.node_id)

    settings = load_settings(os.environ, profile=profile)
    client = create_client(settings)
    provider = settings_provider()
    if provider is not None and getattr(provider, "run_id", None):
        run_id = provider.run_id
        grant = getattr(provider, "grant", provider.settings.api_key)
        deadline_at = getattr(provider, "deadline_at", None)
        from .execution import get_node_attempt

        origin = get_interaction_node(interaction_id)
        if origin is not None:
            node_id_val, list_index_val, attempt = origin
        else:
            node_id_val = node_id or "InferwayH3Resume"
            list_index_val = 0
            ctx = get_executing_context()
            if ctx is not None and hasattr(ctx, "list_index"):
                list_index_val = int(ctx.list_index or 0)
            attempt = get_node_attempt(node_id_val, list_index_val)

        try:
            poll_deadline = time.monotonic() + wait_budget
            resume_poll_delay: float | None = None
            while True:
                if time.monotonic() >= poll_deadline:
                    raise ContractError(human_message(f"wait_timeout_{interaction_id}"))
                get_data = await client.studio_video_get(
                    run_id=run_id,
                    node_id=node_id_val,
                    list_index=list_index_val,
                    attempt=attempt,
                    grant=grant,
                    deadline_at=deadline_at,
                )
                att = get_data.get("attempt", {})
                att_state = att.get("state")
                if att_state == "succeeded":
                    interaction = get_data.get("interaction", {})
                    spec = DownloadSpec(
                        url="",
                        byte_count=interaction.get("byte_count", 0),
                        sha256=interaction.get("sha256", ""),
                        mime_type=interaction.get("mime_type", "video/mp4"),
                    )
                    reference = hosted_video_reference(interaction_id, spec)
                    return reference, interaction_id, "succeeded"
                elif att_state in ("failed", "cancelled"):
                    err_code = att.get("error_code") or f"attempt_{att_state}"
                    raise ContractError(err_code)
                resume_poll_delay = next_hosted_poll_delay(resume_poll_delay)
                await asyncio.sleep(resume_poll_delay)
        finally:
            await client._http.aclose()

    try:
        # Resume is entered with an order that already exists, so every failure
        # here is re-rendered to point back at this node rather than Generate.
        try:
            deadline = time.monotonic() + wait_budget
            try:
                interaction = await run_interruptible(
                    wait_for_result(
                        client,
                        interaction_id,
                        deadline=deadline,
                        clock=time.monotonic,
                        sleep=interruptible_sleep,
                        on_status=_make_status_callback(
                            node_id,
                            deadline=deadline,
                            auto_wait=auto_wait,
                            interaction_id=interaction_id,
                        ),
                    )
                )
            except WaitTimeoutError:
                raise ContractError(
                    human_message(f"wait_timeout_{interaction_id}")
                ) from None
            except ClientError as e:
                raise ContractError(f"{e.code}_{interaction_id}") from None
            except BaseException as exc:
                if _is_processing_interrupt(exc):
                    _note_interrupt(node_id, interaction_id)
                raise

            resp_id = interaction.get("id")
            if resp_id is not None and resp_id != interaction_id:
                raise ContractError(f"interaction_mismatch_{interaction_id}")

            state = interaction.get("state")
            if state in ("failed", "cancelled"):
                raise ContractError(
                    _terminal_message(interaction, state, interaction_id)
                )
            if state != "succeeded":
                raise ContractError(f"interaction_unknown_{interaction_id}")

            try:
                spec = read_result(interaction)
            except ContractError as e:
                raise ContractError(f"{e}_{interaction_id}") from None

            if spec is None:
                raise ContractError(f"delivery_unavailable_{interaction_id}")

            if settings_provider() is not None:
                # Hosted: result by reference, never download_and_wrap_video.
                reference = hosted_video_reference(interaction_id, spec)
                return reference, interaction_id, "succeeded"

            try:
                video = await download_and_wrap_video(spec, settings, None)
                return video, interaction_id, "succeeded"
            except ContractError as e:
                err_str = str(e)
                if interaction_id not in err_str:
                    err_str = f"{err_str}_{interaction_id}"
                raise ContractError(err_str) from None
        except (ClientError, ContractError) as exc:
            raise _order_placed_error(exc, interaction_id) from None
    finally:
        await client._http.aclose()


@_bilingual_errors
async def execute_cancel(
    interaction_id: str = "",
    profile: str = "default",
    **extra: Any,
) -> tuple[str, str]:
    # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
    if settings_provider() is None and not is_valid_profile_name(profile):
        raise ContractError("invalid_profile")

    interaction_id = validate_interaction_id(interaction_id)

    settings = load_settings(os.environ, profile=profile)
    client = create_client(settings)
    provider = settings_provider()
    if provider is not None and getattr(provider, "run_id", None):
        run_id = provider.run_id
        grant = getattr(provider, "grant", provider.settings.api_key)
        deadline_at = getattr(provider, "deadline_at", None)
        from .execution import get_node_attempt

        origin = get_interaction_node(interaction_id)
        if origin is not None:
            node_id_val, list_index_val, attempt = origin
        else:
            node_id_val = "InferwayH3Cancel"
            list_index_val = 0
            with contextlib.suppress(Exception):
                from comfy_execution.utils import get_executing_context

                ctx = get_executing_context()
                if ctx is not None and getattr(ctx, "node_id", None):
                    node_id_val = str(ctx.node_id)
                if ctx is not None and hasattr(ctx, "list_index"):
                    list_index_val = int(ctx.list_index or 0)
            attempt = get_node_attempt(node_id_val, list_index_val)
        try:
            await client.studio_video_cancel(
                run_id=run_id,
                node_id=node_id_val,
                list_index=list_index_val,
                attempt=attempt,
                grant=grant,
                deadline_at=deadline_at,
            )
            return interaction_id, "outcome=cancelled, charged=False"
        finally:
            await client._http.aclose()

    try:
        resp = await run_interruptible(client.cancel(interaction_id))
        resp_id = resp.get("id")
        if resp_id is not None and resp_id != interaction_id:
            raise ContractError(f"interaction_mismatch_{interaction_id}")
        cancel_info = resp.get("cancel", {})
        outcome = cancel_info.get("outcome", "unknown")
        charged = cancel_info.get("charged", False)
        status = f"outcome={outcome}, charged={charged}"
        return interaction_id, status
    finally:
        await client._http.aclose()


def _image_b64_tensor(encoded: str) -> torch.Tensor:
    """Decode one base64 image into ComfyUI's [1,H,W,C] float tensor."""
    import base64
    import binascii

    if isinstance(encoded, str) and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ContractError("invalid_image_data") from None
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise ContractError("invalid_image_data")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ContractError("invalid_image_data") from None
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels)[None, ...]


def _image_size_for_ratio(payload: object, *, model: str, aspect_ratio: str) -> str:
    """Resolve the model's published size matching the requested ratio."""
    from math import gcd

    if not isinstance(payload, dict):
        raise ContractError("unknown_model")
    rows = payload.get("async_interactions")
    if not isinstance(rows, (list, tuple)):
        raise ContractError("unknown_model")
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("product_sku_id") != model
            or row.get("modality") != "image"
            or row.get("available") is not True
        ):
            continue
        profile = row.get("capability_profile")
        sizes = profile.get("sizes") if isinstance(profile, dict) else None
        if not isinstance(sizes, (list, tuple)):
            raise ContractError("unknown_model")
        for size in sizes:
            if (
                isinstance(size, (list, tuple))
                and len(size) == 2
                and type(size[0]) is int
                and type(size[1]) is int
                and size[0] > 0
                and size[1] > 0
            ):
                divisor = gcd(int(size[0]), int(size[1]))
                if f"{size[0] // divisor}:{size[1] // divisor}" == aspect_ratio:
                    return f"{size[0]}x{size[1]}"
    raise ContractError("unsupported_node_inputs")


MAX_IMAGE_DOWNLOAD_BYTES = 20 * 1024 * 1024
_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_HOSTED_IMAGE_PENDING_STATES = frozenset({"submitted", "result_unknown"})
_HOSTED_IMAGE_RETRYABLE_POLL_CODES = frozenset(
    {
        "attempt_result_unknown",
        "timeout",
        "network_error",
        "rate_limit_exceeded",
        "max_replays_exceeded",
        "http_502",
        "http_503",
        "http_504",
    }
)
_REAL_WALL_TIME = time.time


def _wall_now() -> float:
    wall_fn = getattr(time, "time", None)
    return float(wall_fn()) if callable(wall_fn) else float(_REAL_WALL_TIME())


def _read_image_result(payload: object) -> DownloadSpec | None:
    """Read deliverable image DownloadSpec from an interaction payload, or None if not ready."""
    if not isinstance(payload, dict):
        raise ContractError("invalid_payload")
    if payload.get("state") != "succeeded":
        return None
    if "result" not in payload or payload["result"] is None:
        return None
    res = payload["result"]
    if not isinstance(res, dict):
        raise ContractError("invalid_result_shape")
    if res.get("kind") != "image":
        raise ContractError("invalid_result_kind")

    raw_url = res.get("download_url")
    if type(raw_url) is not str or not raw_url.strip():
        raise ContractError("invalid_result_url")
    if any(ord(c) <= 32 or ord(c) == 127 for c in raw_url):
        raise ContractError("invalid_result_url")
    try:
        parsed = urllib.parse.urlsplit(raw_url)
        _ = parsed.port
    except (ValueError, AttributeError):
        raise ContractError("invalid_result_url") from None
    if parsed.scheme != "https":
        raise ContractError("invalid_result_url")
    if not parsed.netloc or not parsed.hostname:
        raise ContractError("invalid_result_url")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise ContractError("invalid_result_url")

    raw_byte_count = res.get("byte_count")
    if (
        type(raw_byte_count) is not int
        or isinstance(raw_byte_count, bool)
        or raw_byte_count <= 0
        or raw_byte_count > MAX_IMAGE_DOWNLOAD_BYTES
    ):
        raise ContractError("invalid_result_byte_count")

    raw_sha256 = res.get("sha256")
    if type(raw_sha256) is not str or SHA256_HEX_RE.fullmatch(raw_sha256) is None:
        raise ContractError("invalid_result_sha256")

    raw_mime = res.get("mime_type")
    if type(raw_mime) is not str or raw_mime not in _IMAGE_MIME_TYPES:
        raise ContractError("invalid_result_mime_type")

    return DownloadSpec(
        url=raw_url,
        byte_count=raw_byte_count,
        sha256=raw_sha256,
        mime_type=raw_mime,
    )


async def _download_image_bytes(
    spec: DownloadSpec,
    settings: ClientSettings,
    *,
    total_timeout_seconds: float = 60.0,
) -> bytes:
    """Download an image from a signed HTTPS URL with origin, length and sha256 checks."""
    allowed_origins = get_allowed_download_origins(settings.development_mode)
    try:
        parsed_url = urllib.parse.urlsplit(spec.url)
        _ = parsed_url.port
    except ValueError:
        raise ContractError("invalid_origin") from None

    origin = f"{parsed_url.scheme}://{parsed_url.netloc}"
    if origin not in allowed_origins or parsed_url.scheme != "https":
        raise ContractError("invalid_origin")
    if parsed_url.username or parsed_url.password:
        raise ContractError("invalid_origin")
    if any(ord(c) < 32 or ord(c) == 127 for c in spec.url):
        raise ContractError("invalid_origin")

    dl_client = create_download_client(settings.development_mode)
    try:
        if (
            "Authorization" in dl_client.headers
            or "authorization" in dl_client.headers
            or dl_client.cookies
            or dl_client.auth
        ):
            raise ContractError("auth_forwarding_forbidden")

        async def _fetch() -> bytes:
            hasher = hashlib.sha256()
            buf = bytearray()
            timeout = httpx.Timeout(total_timeout_seconds)
            async with dl_client.stream(
                "GET", spec.url, follow_redirects=False, timeout=timeout
            ) as response:
                if 300 <= response.status_code < 400 or response.status_code != 200:
                    raise ContractError("download_failed")
                if response.headers.get("Content-Encoding") not in (None, "identity"):
                    raise ContractError("invalid_encoding")
                ct = (
                    (response.headers.get("Content-Type") or "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                if ct != spec.mime_type:
                    raise ContractError("invalid_mime_type")
                cl = response.headers.get("Content-Length")
                if cl is not None:
                    try:
                        if int(cl) != spec.byte_count:
                            raise ContractError("mismatched_length")
                    except ValueError:
                        raise ContractError("mismatched_length") from None

                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if len(buf) + len(chunk) > spec.byte_count:
                        raise ContractError("oversized_result")
                    hasher.update(chunk)
                    buf.extend(chunk)

            if len(buf) != spec.byte_count:
                raise ContractError("mismatched_length")
            if hasher.hexdigest().lower() != spec.sha256.lower():
                raise ContractError("digest_mismatch")
            return bytes(buf)

        try:
            return await run_interruptible(
                asyncio.wait_for(_fetch(), total_timeout_seconds)
            )
        except httpx.RequestError:
            raise ContractError("download_network_error") from None
        # Python 3.10: asyncio.TimeoutError is not yet an alias of TimeoutError.
        except (TimeoutError, asyncio.TimeoutError):
            raise ContractError("download_timeout") from None
    finally:
        await dl_client.aclose()


def _extract_pending_image_interaction_id(
    response: Mapping[str, Any],
    *,
    status_code: int | None,
    header_interaction_id: str | None,
) -> str | None:
    """Return validated interaction_id when images_generate accepted a 202/pending order."""
    is_pending = status_code == 202 or (
        "data" not in response and response.get("status") == "pending"
    )
    if not is_pending:
        return None

    header_id = (
        header_interaction_id.strip()
        if isinstance(header_interaction_id, str) and header_interaction_id.strip()
        else None
    )
    body_id = response.get("id")
    if body_id is not None and body_id != "":
        if header_id is not None and body_id != header_id:
            raise ContractError("interaction_mismatch")
        return validate_interaction_id(body_id)
    if header_id is not None:
        return validate_interaction_id(header_id)

    poll = response.get("poll")
    if isinstance(poll, Mapping) and isinstance(poll.get("body"), Mapping):
        poll_id = poll["body"].get("interaction_id")
        if poll_id is not None and poll_id != "":
            return validate_interaction_id(poll_id)
    return validate_interaction_id(None)


async def _poll_direct_image(
    client: Any,
    settings: ClientSettings,
    interaction_id: str,
    *,
    status_node_id: str,
    wait_budget: int,
    auto_wait: bool,
) -> torch.Tensor:
    """Poll one accepted direct image order until terminal state or local deadline."""
    try:
        deadline = time.monotonic() + wait_budget
        try:
            interaction = await run_interruptible(
                wait_for_result(
                    client,
                    interaction_id,
                    deadline=deadline,
                    clock=time.monotonic,
                    sleep=interruptible_sleep,
                    on_status=_make_status_callback(
                        status_node_id,
                        deadline=deadline,
                        auto_wait=auto_wait,
                        interaction_id=interaction_id,
                    ),
                )
            )
        except WaitTimeoutError:
            raise ContractError(
                human_message(f"wait_timeout_{interaction_id}")
            ) from None
        except ClientError as exc:
            raise ContractError(f"{exc.code}_{interaction_id}") from None
        except BaseException as exc:
            if _is_processing_interrupt(exc):
                _note_interrupt(status_node_id, interaction_id)
            raise

        resp_id = interaction.get("id")
        if resp_id is not None and resp_id != interaction_id:
            raise ContractError(f"interaction_mismatch_{interaction_id}")

        state = interaction.get("state")
        if state in ("failed", "cancelled"):
            raise ContractError(_terminal_message(interaction, state, interaction_id))
        if state != "succeeded":
            raise ContractError(f"interaction_unknown_{interaction_id}")

        try:
            spec = _read_image_result(interaction)
        except ContractError as exc:
            raise ContractError(f"{exc}_{interaction_id}") from None

        if spec is None:
            raise ContractError(f"delivery_unavailable_{interaction_id}")

        try:
            raw_bytes = await _download_image_bytes(spec, settings)
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            return _image_b64_tensor(encoded)
        except ContractError as exc:
            err_str = str(exc)
            if interaction_id not in err_str:
                err_str = f"{err_str}_{interaction_id}"
            raise ContractError(err_str) from None
    except (ClientError, ContractError) as exc:
        raise _order_placed_error(exc, interaction_id) from None


async def _execute_hosted_image(
    client: Any,
    *,
    run_id: str,
    node_id: str,
    list_index: int,
    attempt: int,
    prompt: str,
    grant: str,
    deadline_at: Any,
    wait_budget: int,
) -> torch.Tensor:
    """Drive hosted image_create and poll studio_image_get on pending/unknown outcomes."""
    norm_deadline = client._normalize_deadline(deadline_at)
    budget = float(wait_budget)
    if norm_deadline is not None:
        budget = min(budget, max(0.0, norm_deadline - _wall_now()))
    poll_deadline = time.monotonic() + budget

    need_poll = False
    try:
        data = await run_interruptible(
            client.studio_image_create(
                run_id=run_id,
                node_id=node_id,
                list_index=list_index,
                attempt=attempt,
                prompt=prompt,
                grant=grant,
                deadline_at=deadline_at,
            )
        )
    except ClientError as exc:
        if exc.code == "attempt_result_unknown":
            need_poll = True
        elif exc.code == "run_deadline_exceeded":
            raise ContractError(human_message("attempt_result_unknown")) from None
        else:
            raise ContractError(human_message(exc.code)) from None
    else:
        state = data.get("state")
        if (
            state == "succeeded"
            and isinstance(data.get("image_b64"), str)
            and data["image_b64"]
        ):
            return _image_b64_tensor(data["image_b64"])
        if state in ("failed", "cancelled"):
            code = data.get("error_code") or (
                "attempt_failed" if state == "failed" else "attempt_cancelled"
            )
            raise ContractError(human_message(str(code)))
        if state in _HOSTED_IMAGE_PENDING_STATES or state == "succeeded":
            need_poll = True
        else:
            code = data.get("error_code") or "attempt_failed"
            raise ContractError(human_message(str(code)))

    if not need_poll:
        raise ContractError(human_message("attempt_result_unknown"))

    poll_delay: float | None = None
    while True:
        if time.monotonic() >= poll_deadline or (
            norm_deadline is not None and _wall_now() >= norm_deadline
        ):
            raise ContractError(human_message("attempt_result_unknown"))

        try:
            get_data = await run_interruptible(
                client.studio_image_get(
                    run_id=run_id,
                    node_id=node_id,
                    list_index=list_index,
                    attempt=attempt,
                    grant=grant,
                    deadline_at=deadline_at,
                )
            )
        except ClientError as exc:
            if exc.code == "run_deadline_exceeded":
                raise ContractError(human_message("attempt_result_unknown")) from None
            if exc.code not in _HOSTED_IMAGE_RETRYABLE_POLL_CODES:
                raise ContractError(human_message(exc.code)) from None
        else:
            g_state = get_data.get("state")
            if (
                g_state == "succeeded"
                and isinstance(get_data.get("image_b64"), str)
                and get_data["image_b64"]
            ):
                return _image_b64_tensor(get_data["image_b64"])
            if g_state in ("failed", "cancelled"):
                code = get_data.get("error_code") or (
                    "attempt_failed" if g_state == "failed" else "attempt_cancelled"
                )
                raise ContractError(human_message(str(code)))

        poll_delay = next_hosted_poll_delay(poll_delay)
        remaining = poll_deadline - time.monotonic()
        if norm_deadline is not None:
            remaining = min(remaining, norm_deadline - _wall_now())
        if remaining <= 0:
            raise ContractError(human_message("attempt_result_unknown"))
        check_processing_interrupted()
        await asyncio.sleep(min(poll_delay, remaining))
        check_processing_interrupted()


@_bilingual_errors
async def execute_image_generate(
    model: str = "",
    prompt: str = "",
    aspect_ratio: str = "",
    profile: str = "default",
    wait_timeout_seconds: int = 0,
    **extra: Any,
) -> torch.Tensor:
    """Run one image generation and return the ComfyUI IMAGE tensor.

    Hosted Studio runs snapshot the model/ratio and bill through the internal
    ``image_create`` route (polling ``image_get`` on submitted/unknown states);
    every other run calls ``/v1/images/generations`` with one slot-bound
    ``Idempotency-Key`` and polls ``/v1/interactions`` on 202 accepted orders.
    """
    if not isinstance(model, str) or not model.strip() or len(model) > 191:
        raise ContractError("invalid_model")
    if not isinstance(prompt, str) or len(prompt) > 4000:
        raise ContractError("invalid_prompt")
    if not isinstance(aspect_ratio, str) or not aspect_ratio.strip():
        raise ContractError("unsupported_node_inputs")
    if not is_valid_wait_timeout(wait_timeout_seconds):
        raise ContractError("invalid_wait_timeout")

    auto_wait = wait_timeout_seconds == AUTO_WAIT_TIMEOUT
    wait_budget = resolve_wait_timeout(wait_timeout_seconds)

    ctx = get_executing_context()
    if ctx is None or not ctx.prompt_id or not ctx.node_id:
        raise ContractError("missing_execution_context")
    node_id = str(ctx.node_id)
    raw_list_index = getattr(ctx, "list_index", None)
    list_index = int(raw_list_index or 0)

    if settings_provider() is None and not is_valid_profile_name(profile):
        raise ContractError("invalid_profile")

    settings = load_settings(os.environ, profile=profile)
    slot = ExecutionSlot(
        origin=settings.api_origin,
        profile=settings.profile,
        prompt_id=ctx.prompt_id,
        node_id=node_id,
        list_index=raw_list_index,
    )
    record, lock = get_registry().get_or_create(slot)

    async with lock:
        client = create_client(settings)
        provider = settings_provider()
        try:
            if provider is not None and getattr(provider, "run_id", None):
                grant = getattr(provider, "grant", provider.settings.api_key)
                deadline_at = getattr(provider, "deadline_at", None)
                from .execution import get_node_attempt

                return await _execute_hosted_image(
                    client,
                    run_id=provider.run_id,
                    node_id=node_id,
                    list_index=list_index,
                    attempt=get_node_attempt(node_id, list_index),
                    prompt=prompt,
                    grant=grant,
                    deadline_at=deadline_at,
                    wait_budget=wait_budget,
                )

            fingerprint = compute_content_fingerprint(
                model=model,
                prompt=prompt,
                duration_seconds=0,
                seed=None,
                width=None,
                height=None,
                image_bytes={},
                aspect_ratio=aspect_ratio.strip(),
            )
            existing_fp = _slot_fingerprints.get(slot)
            if existing_fp is not None and existing_fp != fingerprint:
                raise ExecutionConflict("changed_intent_same_slot")
            if record.fingerprint is not None and record.fingerprint != fingerprint:
                raise ExecutionConflict("changed_intent_same_slot")
            _slot_fingerprints[slot] = fingerprint

            if record.body is None:
                models_payload = await run_interruptible(client.models())
                size = _image_size_for_ratio(
                    models_payload, model=model, aspect_ratio=aspect_ratio
                )
                body = {
                    "model": model,
                    "prompt": prompt,
                    "size": size,
                    "n": 1,
                    "response_format": "b64_json",
                }
                record.bind(fingerprint, body)
            else:
                record.bind(fingerprint, record.body)

            if record.interaction_id is None:
                try:
                    response = await run_interruptible(
                        client.images_generate(record.body, idempotency_key=record.key)
                    )
                except (ClientError, ContractError) as exc:
                    code = exc.code if isinstance(exc, ClientError) else str(exc)
                    if code in _CREATE_UNCERTAIN_CODES:
                        raise ContractError(create_uncertain_message(code)) from None
                    raise
                except BaseException as exc:
                    if _is_processing_interrupt(exc):
                        _note_create_uncertain(node_id, "interrupted")
                    raise

                pending_id = _extract_pending_image_interaction_id(
                    response,
                    status_code=getattr(client, "last_image_status_code", None),
                    header_interaction_id=getattr(
                        client, "last_image_interaction_id", None
                    ),
                )
                if pending_id is None:
                    rows = response.get("data")
                    if not isinstance(rows, (list, tuple)) or len(rows) != 1:
                        raise ContractError("invalid_image_response")
                    encoded = (
                        rows[0].get("b64_json") if isinstance(rows[0], dict) else None
                    )
                    if not isinstance(encoded, str) or not encoded:
                        raise ContractError("invalid_image_response")
                    return _image_b64_tensor(encoded)

                record.interaction_id = pending_id

            return await _poll_direct_image(
                client,
                settings,
                record.interaction_id,
                status_node_id=node_id,
                wait_budget=wait_budget,
                auto_wait=auto_wait,
            )
        finally:
            await client._http.aclose()
