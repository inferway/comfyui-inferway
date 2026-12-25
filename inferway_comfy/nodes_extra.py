"""Extra Inferway ComfyUI nodes: recent-interaction history and prompt expansion.

Both nodes are thin wrappers in the style of ``nodes.py``: the schema lives in
``define_schema()``, the transport work is delegated to ``client.py``, and the
machine-local profile store stays the single source of API keys.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from typing import Any

from comfy_api.latest import io

from .client import create_client
from .contracts import ContractError
from .credential_store import is_valid_profile_name
from .credentials import load_settings, profile_choices, settings_provider
from .messages import bilingual_errors
from .model_discovery import ROUTE_WRITING
from .remote_combo import remote_combo_options

_logger = logging.getLogger(__name__)

#: ``all`` means "no state filter"; every other value is forwarded to op=list.
HISTORY_STATES: tuple[str, ...] = (
    "all",
    "succeeded",
    "failed",
    "queued",
    "running",
    "cancelled",
)
NO_HISTORY_LINE = "No interactions found."

#: Local mode (no hosted settings provider) has no Studio catalog to read,
#: so an empty ``model`` falls back to the historical local chat model.
#: Hosted runs always carry the user's selected id in the node snapshot.
LOCAL_DEFAULT_PROMPT_MODEL = "xiaomi/mimo-v2.6-flash"
PROMPT_EXPAND_MAX_TOKENS = 600
PROMPT_EXPAND_TEMPERATURE = 0.7
PROMPT_EXPAND_TRUNCATED_TEXT = (
    "提示词被截断：回复到了长度上限，结尾可能不完整。"
    "送去生成视频前先看一眼，或者把想法写短一点再扩写。 / "
    "Prompt truncated: the reply hit its length limit, so the ending may be "
    "cut off. Check it before it reaches Generate, or shorten the idea and "
    "expand again."
)

PROMPT_EXPAND_IMAGE_TRUNCATED_TEXT = (
    "提示词被截断：回复到了长度上限，结尾可能不完整。"
    "送去出图前先看一眼，或者把想法写短一点再扩写。 / "
    "Prompt truncated: the reply hit its length limit, so the ending may be "
    "cut off. Check it before it reaches Image Generate, or shorten the idea "
    "and expand again."
)

#: The rules that do not depend on what the prompt is for.
_PROMPT_EXPAND_COMMON_RULES = (
    "- Keep it under 120 words in English, or under 200 Chinese characters.\n"
    "- Match the language of the user's idea unless the user explicitly asks "
    "for another language.\n"
    "- No preamble, no explanation, no Markdown, no quotation marks around the "
    "prompt.\n"
    "- Never invent people's names or brands that the input does not mention."
)

PROMPT_EXPAND_SYSTEM_PROMPT = (
    "You rewrite a short idea into one paragraph of prompt text for AI video "
    "generation.\n"
    "- Output exactly one paragraph of prompt text that can be used as-is for "
    "video generation.\n"
    "- Describe the subject, the action, the scene, the camera movement, the "
    "lighting and the atmosphere.\n" + _PROMPT_EXPAND_COMMON_RULES
)
PROMPT_EXPAND_IMAGE_SYSTEM_PROMPT = (
    "You rewrite a short idea into one paragraph of prompt text for AI image "
    "generation.\n"
    "- Output exactly one paragraph of prompt text that can be used as-is for "
    "image generation.\n"
    "- Describe the subject, the action, the scene, the composition, the "
    "lighting and the atmosphere.\n" + _PROMPT_EXPAND_COMMON_RULES
)

#: Per-language framing for the user turn; ``auto`` adds no language demand.
PROMPT_EXPAND_LANGUAGES: tuple[str, ...] = ("auto", "zh", "en")
_USER_FRAMING = {
    "auto": "Expand this idea into a video prompt:\n\n{idea}",
    "zh": "把下面的想法扩写成中文视频提示词：\n\n{idea}",
    "en": "Expand the idea below into an English video prompt:\n\n{idea}",
}
_IMAGE_USER_FRAMING = {
    "auto": "Expand this idea into an image prompt:\n\n{idea}",
    "zh": "把下面的想法扩写成中文图片提示词：\n\n{idea}",
    "en": "Expand the idea below into an English image prompt:\n\n{idea}",
}

#: What an expansion is written for.
TARGET_VIDEO = "video"
TARGET_IMAGE = "image"
_IMAGE_PROMPT_INPUTS = frozenset({("InferwayImageGenerate", "prompt")})
#: The nodes that generate media. A text that reaches one of them goes no
#: further; reaching anything but an image prompt means "not images only".
_GENERATE_NODES = frozenset(
    {
        "InferwayImageGenerate",
        "InferwayH3Generate",
        "InferwayH3GenerateV2",
        "InferwayVideoGenerate",
    }
)
#: Nodes that only show a text; they do not say what it is for.
_DISPLAY_NODES = frozenset({"PreviewAny"})

# "YYYY-MM-DDTHH:MM[:SS[.fff]]Z" -- anything else is shown as it arrived.
_UTC_TO_THE_MINUTE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?Z$"
)


def writing_model_options() -> list[str]:
    """The ``model`` combo options for writing nodes.

    Hosted mode installs ``HostedSettingsProvider`` before ComfyUI loads this
    extension; its ``writing_models`` are the values this run's graph selects.
    ComfyUI's ``/prompt`` validation compares a combo value against this list,
    so an empty list would refuse every non-empty selection (#4092). The empty
    string is always present: it means "the Studio default".
    """
    provider = settings_provider()
    models = getattr(provider, "writing_models", ()) if provider is not None else ()
    return ["", *dict.fromkeys(m for m in models if isinstance(m, str) and m)]


def build_prompt_expand_messages(
    idea: str, language: str, target: str = TARGET_VIDEO
) -> list[dict]:
    """Assemble the system + user turns for one expansion request."""
    if language not in _USER_FRAMING:
        raise ContractError("invalid_language")
    if target == TARGET_IMAGE:
        system, framing = PROMPT_EXPAND_IMAGE_SYSTEM_PROMPT, _IMAGE_USER_FRAMING
    else:
        system, framing = PROMPT_EXPAND_SYSTEM_PROMPT, _USER_FRAMING
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": framing[language].format(idea=idea)},
    ]


def prompt_expand_target(graph: dict, node_id: str) -> str:
    """``image`` when the text of ``node_id`` only ends up making images.

    ``graph`` is an API-format prompt. The text is followed through every node
    that is fed by it until it reaches a node that generates media. A video
    node, a node that generates from something other than its prompt, or a
    chain ending in a node this cannot judge all answer ``video``, as does a
    text that is not wired to anything.
    """
    consumers: dict[str, list[tuple[str, str, str]]] = {}
    for consumer_id, node in graph.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        for name, value in node["inputs"].items():
            # A link is [source node id, output slot].
            if isinstance(value, list) and len(value) == 2:
                consumers.setdefault(str(value[0]), []).append(
                    (str(consumer_id), str(node.get("class_type")), name)
                )

    reaches_image = False
    seen = {node_id}
    pending = [node_id]
    while pending:
        for consumer_id, class_type, name in consumers.get(pending.pop(), []):
            if (class_type, name) in _IMAGE_PROMPT_INPUTS:
                reaches_image = True
            elif class_type in _GENERATE_NODES:
                return TARGET_VIDEO
            elif consumer_id not in consumers:
                if class_type not in _DISPLAY_NODES:
                    return TARGET_VIDEO
            elif consumer_id not in seen:
                seen.add(consumer_id)
                pending.append(consumer_id)
    return TARGET_IMAGE if reaches_image else TARGET_VIDEO


def _running_expand_target() -> str:
    """:func:`prompt_expand_target` for the node ComfyUI is working on now.

    Read from the running queue entry, not from the ``PROMPT`` hidden input:
    ComfyUI calls ``fingerprint_inputs`` without the graph, and the cache key
    and the request have to come from the same answer. Never raises, because a
    failing fingerprint reruns, and bills, the node on every queue.
    """
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer

        context = get_executing_context()
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        for item in running:
            # (number, prompt_id, prompt, extra_data, outputs, sensitive)
            if item[1] == context.prompt_id:
                return prompt_expand_target(item[2], str(context.node_id))
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Inferway prompt graph unreadable: %s", type(exc).__name__)
    return TARGET_VIDEO


def _as_text(value: object) -> str:
    """One display-safe cell: whitespace collapsed, control characters escaped."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return "-"
    text = " ".join(str(value).split())
    if not text:
        return "-"
    return "".join(
        char if ord(char) >= 32 and ord(char) != 127 else f"\\u{ord(char):04x}"
        for char in text
    )


def _created_at_text(value: object) -> str:
    """UTC timestamp truncated to the minute, as the history line shows it."""
    if not isinstance(value, str):
        return "-"
    text = value.strip()
    if not text:
        return "-"
    if _UTC_TO_THE_MINUTE.match(text):
        return text[:16] + "Z"
    return _as_text(text)


def _history_line(item: dict) -> str:
    request = item.get("request")
    request = request if isinstance(request, dict) else {}
    billing = item.get("billing")
    billing = billing if isinstance(billing, dict) else {}

    duration = request.get("duration_seconds")
    duration_text = (
        f"{duration}s"
        if isinstance(duration, (int, float)) and not isinstance(duration, bool)
        else "-"
    )

    amount = _as_text(billing.get("charged_amount"))
    currency = _as_text(billing.get("currency"))
    if amount == "-" or currency == "-":
        charge = amount
    else:
        charge = f"{amount} {currency}"

    available = item.get("result_available")
    if available is True:
        availability = "downloadable"
    elif available is False:
        availability = "expired"
    else:
        availability = "-"

    return " | ".join(
        (
            _created_at_text(item.get("created_at")),
            _as_text(item.get("state")),
            _as_text(request.get("mode")),
            duration_text,
            charge,
            availability,
            _as_text(item.get("id")),
            _as_text(request.get("prompt_excerpt")),
        )
    )


def format_history(items: object) -> tuple[str, str]:
    """Render one line per interaction plus the newest resumable success id.

    The second element is the first ``succeeded`` item whose result can still
    be downloaded; a succeeded row whose ``result_available`` is not true is
    skipped because Resume would have nothing to fetch.
    """
    lines: list[str] = []
    latest_succeeded_id = ""
    if isinstance(items, (list, tuple)):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            lines.append(_history_line(entry))
            if (
                not latest_succeeded_id
                and entry.get("state") == "succeeded"
                and entry.get("result_available") is True
            ):
                candidate = entry.get("id")
                if isinstance(candidate, str) and candidate.strip():
                    latest_succeeded_id = candidate
    if not lines:
        return NO_HISTORY_LINE, ""
    return "\n".join(lines), latest_succeeded_id


class InferwayH3History(io.ComfyNode):
    """List this account's most recent Inferway interactions."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="InferwayH3History",
            display_name="Inferway H3 History",
            category="Inferway",
            description=(
                "List recent Inferway interactions for this account. Read-only "
                "op=list: it never issues a download link and never creates a task."
            ),
            inputs=[
                io.Combo.Input(
                    "profile",
                    options=profile_choices(),
                    default="default",
                    tooltip=(
                        "API key profile. Add or switch keys: "
                        "Settings → Inferway, or the Inferway menu."
                    ),
                ),
                io.Int.Input(
                    "limit",
                    default=10,
                    min=1,
                    max=50,
                    tooltip="How many recent interactions to list (1-50)",
                ),
                io.Combo.Input(
                    "state",
                    options=list(HISTORY_STATES),
                    default="all",
                    tooltip="Filter by state; 'all' sends no state filter",
                ),
            ],
            outputs=[
                io.String.Output(
                    "history",
                    tooltip=(
                        "One line per interaction: created_at (UTC, to the "
                        "minute), state, mode, duration, charge, availability, "
                        "id, prompt excerpt"
                    ),
                ),
                io.String.Output(
                    "latest_succeeded_id",
                    tooltip=(
                        "Newest succeeded interaction with a downloadable "
                        "result; empty when there is none. Wire into Resume."
                    ),
                ),
            ],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> Any:
        # History is live data: a cached page would hide a task that finished
        # after the first queue, so every queue must refetch (NaN != NaN).
        return float("nan")

    @classmethod
    @bilingual_errors
    async def execute(
        cls,
        profile: str = "default",
        limit: int = 10,
        state: str = "all",
        **kwargs: Any,
    ) -> io.NodeOutput:
        # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
        if settings_provider() is None and not is_valid_profile_name(profile):
            raise ContractError("invalid_profile")
        if type(limit) is not int or isinstance(limit, bool) or not (1 <= limit <= 50):
            raise ContractError("invalid_limit")
        if state not in HISTORY_STATES:
            raise ContractError("invalid_history_state")

        settings = load_settings(os.environ, profile=profile)
        client = create_client(settings)
        try:
            payload = await client.list(
                limit=limit, state=None if state == "all" else state
            )
            history, latest_succeeded_id = format_history(payload.get("items"))
            return io.NodeOutput(history, latest_succeeded_id)
        finally:
            await client._http.aclose()


def _node_id(cls: Any) -> str | None:
    """The executing node's id from the v3 hidden inputs, else None."""
    hidden = getattr(cls, "hidden", None)
    unique_id = getattr(hidden, "unique_id", None)
    return str(unique_id) if unique_id is not None else None


def _show_on_node(text: str, node_id: str | None) -> None:
    """Show one status line on the node; never raises.

    Kept local instead of importing runtime, which pulls in torch and av.
    """
    if node_id is None:
        return
    try:
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is not None:
            instance.send_progress_text(text, node_id)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("Inferway node text failed: %s", type(exc).__name__)


class InferwayPromptExpand(io.ComfyNode):
    """Expand a short idea into a video or image prompt with a writing model."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="InferwayPromptExpand",
            display_name="Inferway Prompt Expand",
            category="Inferway",
            description=(
                "Expand a short idea into a ready-to-use prompt with the selected "
                "writing model: a video prompt, or an image prompt when the text "
                "only goes on to Inferway Image Generate. Billed per token from "
                "this profile's balance. Re-queuing with the same inputs and "
                "wiring usually reuses ComfyUI's cache; a restart, --cache-none "
                "or cache eviction bills again."
            ),
            inputs=[
                io.Combo.Input(
                    "profile",
                    options=profile_choices(),
                    default="default",
                    tooltip=(
                        "API key profile whose balance pays for the writing "
                        "tokens. Add or switch keys: Settings → Inferway, or "
                        "the Inferway menu."
                    ),
                ),
                io.String.Input(
                    "idea",
                    multiline=True,
                    default="",
                    tooltip="Short idea to expand into a full prompt",
                ),
                io.Combo.Input(
                    "language",
                    options=list(PROMPT_EXPAND_LANGUAGES),
                    default="auto",
                    tooltip="Prompt language; 'auto' answers in the idea's language",
                ),
                io.Combo.Input(
                    "model",
                    options=writing_model_options(),
                    default="",
                    # Local mode fetches the chat-capable text models; hosted
                    # runs keep the graph's selections and a plain combo.
                    **remote_combo_options(ROUTE_WRITING),
                    tooltip=(
                        "Writing model. Choose another one under Advanced to "
                        "switch model and price."
                    ),
                ),
            ],
            outputs=[
                io.String.Output(
                    "prompt", tooltip="Prompt text ready for a Generate node"
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs: Any) -> Any:
        # ComfyUI's cache key covers a node's inputs and what feeds it, never
        # what it feeds, so a rewired output would get the old text back. The
        # value stays equal while the target does: same wiring, no second bill.
        return _running_expand_target()

    @classmethod
    @bilingual_errors
    async def execute(
        cls,
        profile: str = "default",
        idea: str = "",
        language: str = "auto",
        model: str = "",
        **kwargs: Any,
    ) -> io.NodeOutput:
        if not isinstance(idea, str) or not idea.strip():
            raise ContractError("empty_idea")
        # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
        if settings_provider() is None and not is_valid_profile_name(profile):
            raise ContractError("invalid_profile")

        target = _running_expand_target()
        messages = build_prompt_expand_messages(idea.strip(), language, target)

        settings = load_settings(os.environ, profile=profile)
        client = create_client(settings)
        try:
            provider = settings_provider()
            if provider is not None and getattr(provider, "run_id", None):
                run_id = provider.run_id
                grant = getattr(provider, "grant", provider.settings.api_key)
                deadline_at = getattr(provider, "deadline_at", None)
                node_id = kwargs.get("unique_id")
                if not node_id:
                    with contextlib.suppress(Exception):
                        from comfy_execution.utils import get_executing_context

                        ctx = get_executing_context()
                        if ctx is not None and getattr(ctx, "node_id", None):
                            node_id = str(ctx.node_id)
                if not node_id:
                    node_id = "InferwayPromptExpand"
                list_index = 0
                with contextlib.suppress(Exception):
                    from comfy_execution.utils import get_executing_context

                    ctx = get_executing_context()
                    if ctx is not None and hasattr(ctx, "list_index"):
                        list_index = int(ctx.list_index or 0)
                from .execution import get_node_attempt

                attempt = get_node_attempt(node_id, list_index)
                prompt = await client.studio_expand(
                    run_id=run_id,
                    node_id=node_id,
                    list_index=list_index,
                    attempt=attempt,
                    messages=messages,
                    grant=grant,
                    deadline_at=deadline_at,
                )
            else:
                selected = model.strip() if isinstance(model, str) else ""
                prompt = await client.chat_completion(
                    model=selected or LOCAL_DEFAULT_PROMPT_MODEL,
                    messages=messages,
                    max_tokens=PROMPT_EXPAND_MAX_TOKENS,
                    temperature=PROMPT_EXPAND_TEMPERATURE,
                )
        finally:
            await client._http.aclose()

        if client.last_chat_finish_reason == "length":
            # The single output stays clean prompt text; the warning goes on
            # the node itself, where the user sees it before paying for video.
            _logger.warning(
                "prompt_expand_output_truncated model=%s", model or "default"
            )
            warning = (
                PROMPT_EXPAND_IMAGE_TRUNCATED_TEXT
                if target == TARGET_IMAGE
                else PROMPT_EXPAND_TRUNCATED_TEXT
            )
            _show_on_node(warning, _node_id(cls))
        return io.NodeOutput(prompt)
