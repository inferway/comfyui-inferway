"""Hosted-only ComfyUI node that joins the successful shots of one Studio run.

Contract D (as ruled 2026-11-14): ``video_1`` .. ``video_8`` are link-only
STRING inputs wired to a video node's ``interaction_id`` output. The node
declares INPUT_IS_LIST, so each slot receives every fan-out item of its
upstream node, in ``list_index`` order, and the node runs once. The shot order
is slot number first, then ``list_index`` inside the slot; an empty slot is
skipped. The gateway checks the real ids (count 2..8, same run and account,
succeeded, still kept) when the task is created.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Any

from comfy_api.latest import io
from comfy_execution.utils import get_executing_context

from .client import create_client
from .contracts import ContractError
from .credentials import ClientError, settings_provider
from .execution import get_node_attempt, next_hosted_poll_delay

SLOT_NAMES: tuple[str, ...] = tuple(f"video_{index}" for index in range(1, 9))
_MIN_SHOTS = 1
_MAX_SHOTS = 8
#: How long a running concat may take before the node stops waiting (the
#: gateway's own budget is 120 s); a queued one may wait longer for a slot.
_RUNNING_WAIT_SECONDS = 130.0
_QUEUED_WAIT_SECONDS = 600.0
#: The node's clock and sleep, named so a test can move time without touching
#: the event loop's own. The poll waits on the hosted video schedule (2, 4, 6,
#: 8, then 10 s): a fixed 0.5 s poll spent about 75% of the gateway's per-run
#: budget (120 node calls per 60 s) on one queued concat (2026-11-15).
_monotonic = time.monotonic
_sleep = asyncio.sleep

#: Customer-readable text for every code this node can end with. Each one
#: says what to change; none names a model, a vendor or a route.
_MESSAGES: dict[str, tuple[str, str]] = {
    "concat_shot_count": (
        "拼接需要 2 到 8 段视频。请给拼接节点连上 2 到 8 段视频后再运行。",
        (
            "A concat needs 2 to 8 videos. Connect 2 to 8 videos to the concat "
            "node and run again."
        ),
    ),
    "concat_missing_shot": (
        "有一段视频不是本次运行生成成功的，或已过保留期。请重新生成视频后再拼接。",
        (
            "One of the videos is not a finished video of this run, or it has "
            "expired. Generate the videos again, then run the concat."
        ),
    ),
    "concat_mismatched_shots": (
        "镜头规格不一致，无法直接拼接。请让所有镜头使用同一个型号和比例后重新生成。",
        (
            "The shots do not share one format, so they cannot be joined directly. "
            "Use the same model and aspect ratio for every shot and generate again."
        ),
    ),
    "concat_failed": (
        "拼接失败，没有扣费。请稍后重新运行。",
        "The concat failed and nothing was charged. Run it again later.",
    ),
    "concat_unavailable": (
        "拼接服务暂时不可用，没有扣费。请稍后重新运行。",
        (
            "Concat is temporarily unavailable and nothing was charged. Run it "
            "again later."
        ),
    ),
    "concat_queue_refused": (
        "这次运行里排队的拼接任务太多。请等前面的拼接完成后再运行。",
        (
            "This run already has too many concat tasks waiting. Wait for them to "
            "finish, then run again."
        ),
    ),
    "concat_wait_timeout": (
        "拼接等待超时，没有扣费。请稍后重新运行。",
        "The concat took too long and nothing was charged. Run it again later.",
    ),
    "run_not_active": (
        "这次运行已经结束，拼接没有完成，没有扣费。",
        "The run has ended before the concat finished; nothing was charged.",
    ),
    "concat_requires_studio_run": (
        "拼接节点只能在 Inferway Studio 里运行。",
        "The concat node runs only inside Inferway Studio.",
    ),
    "invalid_concat_shots": (
        "拼接节点的输入只能连到视频节点的 interaction_id 输出。",
        "The concat inputs must be wired to a video node's interaction_id output.",
    ),
}


def _render(code: str) -> str:
    zh, en = _MESSAGES.get(code, ("出错了", "Something went wrong"))
    return f"{zh}\n{en}\n(code: {code})"


class ConcatNodeError(ContractError):
    """A rendered, closed node error (already customer-readable text)."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(_render(code))


def ordered_shots(slots: Mapping[str, Any]) -> list[str]:
    """The shot ids in contract-D order: slot number, then list_index.

    Each slot holds the upstream node's fan-out list as ComfyUI delivers it
    for an INPUT_IS_LIST node (already in ``list_index`` order); a slot with
    no link, or an empty item, is skipped.
    """
    ids: list[str] = []
    for name in SLOT_NAMES:
        value = slots.get(name)
        if value is None:
            continue
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if item is None or item == "":
                continue
            if not isinstance(item, str):
                raise ConcatNodeError("invalid_concat_shots")
            ids.append(item)
    return ids


#: What a hosted Studio run describes (pinned by studio/object_info.json) and
#: what a local install shows (the same text plus a Studio-only sentence).
_HOSTED_DESCRIPTION = (
    "Join 2-8 videos generated in this Studio run into one video, "
    "in slot order. Free: the shots were already paid."
)
_STUDIO_ONLY_SENTENCE = "Only available inside Inferway Studio."
_LOCAL_DESCRIPTION = f"{_HOSTED_DESCRIPTION} {_STUDIO_ONLY_SENTENCE}"


class InferwayVideoConcat(io.ComfyNode):
    """Join already-generated videos of the same Studio run (gateway-side)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        # Local installs cannot run this node: it needs a Studio run id and
        # grant. Outside a hosted run the description says so (Kaige 2026-11-28,
        # ruling 555-3) instead of marking the node deprecated. A hosted Studio
        # run keeps the exact structure and description studio/object_info.json
        # pins; a hosted provider may be installed after the node classes are
        # imported, and a missing node would be worse than a different
        # description (see __init__.py's late provider handling for the local
        # routes).
        description = (
            _HOSTED_DESCRIPTION
            if settings_provider() is not None
            else _LOCAL_DESCRIPTION
        )
        return io.Schema(
            node_id="InferwayVideoConcat",
            display_name="Inferway Video Concat",
            category="Inferway",
            description=description,
            inputs=[
                io.String.Input(
                    name,
                    force_input=True,
                    optional=index > 0,
                    tooltip=(
                        "Connect a video node's interaction_id output. Every "
                        "video of that node is used, in order."
                    ),
                )
                for index, name in enumerate(SLOT_NAMES)
            ],
            outputs=[
                io.String.Output("concat_id", tooltip="Concat video identifier"),
                io.String.Output("status", tooltip="Safe status text"),
            ],
            hidden=[io.Hidden.unique_id],
            is_input_list=True,
            is_output_node=True,
        )

    @classmethod
    async def execute(cls, **kwargs: Any) -> io.NodeOutput:
        try:
            return await _execute(kwargs)
        except ConcatNodeError:
            raise
        except ClientError as exc:
            raise ConcatNodeError(exc.code) from None


async def _execute(kwargs: Mapping[str, Any]) -> io.NodeOutput:
    interaction_ids = ordered_shots(kwargs)
    if not _MIN_SHOTS <= len(interaction_ids) <= _MAX_SHOTS:
        raise ConcatNodeError("concat_shot_count")
    provider = settings_provider()
    run_id = getattr(provider, "run_id", None) if provider is not None else None
    if provider is None or not run_id:
        raise ConcatNodeError("concat_requires_studio_run")

    ctx = get_executing_context()
    node_id = str(ctx.node_id)
    list_index = int(getattr(ctx, "list_index", 0) or 0)
    attempt = get_node_attempt(node_id, list_index)
    grant = getattr(provider, "grant", provider.settings.api_key)
    deadline_at = getattr(provider, "deadline_at", None)
    client = create_client(provider.settings)

    data = await client.studio_concat_create(
        run_id=run_id,
        node_id=node_id,
        list_index=list_index,
        attempt=attempt,
        interaction_ids=interaction_ids,
        grant=grant,
        deadline_at=deadline_at,
    )
    queued_until = _monotonic() + _QUEUED_WAIT_SECONDS
    running_until: float | None = None
    delay: float | None = None
    while True:
        state = data.get("state")
        if state == "failed":
            raise ConcatNodeError(str(data.get("error_code") or "concat_failed"))
        if state == "succeeded":
            concat_id = data.get("concat_id")
            if not isinstance(concat_id, str):
                raise ConcatNodeError("concat_failed")
            return io.NodeOutput(concat_id, "succeeded")
        moment = _monotonic()
        if state == "running" and running_until is None:
            running_until = moment + _RUNNING_WAIT_SECONDS
        until = running_until if running_until is not None else queued_until
        if moment >= until:
            raise ConcatNodeError("concat_wait_timeout")
        delay = next_hosted_poll_delay(delay)
        # Never sleep past the active budget: the last wait is what is left.
        await _sleep(min(delay, until - moment))
        data = await client.studio_concat_get(
            run_id=run_id,
            node_id=node_id,
            list_index=list_index,
            attempt=attempt,
            grant=grant,
            deadline_at=deadline_at,
        )
