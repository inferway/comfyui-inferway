"""Studio storyboard node (T-2688, C3): one idea -> a list of shot prompts.

The node's output is a ComfyUI output list (``is_output_list``): a downstream
video node connected to it executes once per shot with ``list_index`` 0..N-1,
which is the existing Studio fan-out mechanism. The gateway owns the prompt
template, the one retry on malformed answers and the strict validation (exact
shot count, per-shot character repetition); local mode keeps a compact copy of
the same rules so the standalone plugin still works without a Studio run.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from comfy_api.latest import io

from .client import create_client
from .contracts import ContractError
from .credential_store import is_valid_profile_name
from .credentials import load_settings, profile_choices, settings_provider
from .messages import bilingual_errors
from .model_discovery import ROUTE_WRITING
from .nodes_extra import writing_model_options
from .remote_combo import remote_combo_options

#: Contract bounds (gateway ``app/studio_storyboard.py`` mirrors these).
MIN_SHOTS = 2
MAX_SHOTS = 8
DEFAULT_SHOTS = 4
MAX_SHOT_CHARS = 2000
#: Same completion budget as the gateway's ``STORYBOARD_MAX_TOKENS``: eight
#: shots of up to ``MAX_SHOT_CHARS`` characters do not fit the expand node's
#: 600-token budget.
MAX_TOKENS = 16384
LANGS: tuple[str, ...] = ("auto", "zh", "en")

#: Local (non-Studio) mode has no Studio catalog: the writing model comes from
#: the node's own selection, or from a JSON catalog file named by this
#: environment variable (``{"default": "<id>", "models": [{"id": "<id>"}, ...]}``).
#: A model id is never hard-coded here; a missing choice is a node error that
#: tells the user how to select or configure one.
WRITING_MODEL_CATALOG_ENV = "INFERWAY_WRITING_MODEL_CATALOG"

_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)

_SYSTEM = (
    "You split one idea into exactly {shot_count} video shots. Output only a "
    "JSON array of exactly {shot_count} strings; no explanation, no preamble "
    "and no Markdown code fence. Each string is a complete, self-contained "
    "shot description for video generation (subject, action, scene, camera, "
    "lighting, atmosphere), at most {max_chars} characters. Order the shots "
    "in time order. When a character description is given, every string must "
    "repeat it verbatim. Never invent names or brands the input does not "
    "mention."
)


def build_storyboard_messages(
    idea: str, shot_count: int, character: str, language: str
) -> list[dict[str, str]]:
    if language not in LANGS:
        raise ContractError("invalid_language")
    user = (
        f"把下面的想法拆成中文镜头描述：\n\n{idea}"
        if language == "zh"
        else f"Split the idea below into English shot descriptions:\n\n{idea}"
    )
    if character.strip():
        user = f"{user}\n\n人物描述（每一段都要原样包含）：{character.strip()}"
    return [
        {
            "role": "system",
            "content": _SYSTEM.format(shot_count=shot_count, max_chars=MAX_SHOT_CHARS),
        },
        {"role": "user", "content": user},
    ]


def local_writing_model(selected: Any, environ: Mapping[str, str] | None = None) -> str:
    """The writing model for a local-mode storyboard node.

    An explicit node selection always wins. With no selection the model comes
    from the JSON catalog named by :data:`WRITING_MODEL_CATALOG_ENV`; there is
    deliberately no built-in model id, so a user who has configured neither
    gets a clear instruction instead of a silent substitution.
    """
    choice = selected.strip() if isinstance(selected, str) else ""
    if choice:
        return choice
    env = os.environ if environ is None else environ
    raw_path = env.get(WRITING_MODEL_CATALOG_ENV)
    path = raw_path.strip() if isinstance(raw_path, str) else ""
    if not path:
        raise ContractError("writing_model_not_selected")
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - unreadable config is a closed node error
        raise ContractError("writing_model_catalog_invalid") from None
    if not isinstance(document, dict):
        raise ContractError("writing_model_catalog_invalid")
    models = document.get("models")
    ids = [
        entry.get("id")
        for entry in (models if isinstance(models, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
    ]
    default_id = document.get("default")
    if not isinstance(default_id, str) or not default_id or default_id not in ids:
        raise ContractError("writing_model_catalog_invalid")
    return default_id


def parse_storyboard_output(
    text: str, *, shot_count: int, character: str
) -> list[str] | None:
    """The local copy of the gateway parser: fence-tolerant JSON + strict shape."""
    if not isinstance(text, str):
        return None
    candidate = text.strip()
    fence = _FENCE_RE.search(candidate)
    if fence is not None:
        candidate = fence.group(1).strip()
    value: Any = None
    try:
        value = json.loads(candidate)
    except Exception:  # noqa: BLE001 - the bounds below are the real check
        start, end = candidate.find("["), candidate.rfind("]")
        if start != -1 and end > start:
            with contextlib.suppress(Exception):
                value = json.loads(candidate[start : end + 1])
    if not isinstance(value, list) or len(value) != shot_count:
        return None
    required = character.strip()
    shots: list[str] = []
    for item in value:
        if not isinstance(item, str):
            return None
        shot = item.strip()
        if not shot or len(shot) > MAX_SHOT_CHARS:
            return None
        if required and required not in shot:
            return None
        shots.append(shot)
    return shots


class InferwayStoryboard(io.ComfyNode):
    """Split an idea into several shots for a video node's list fan-out."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="InferwayStoryboard",
            display_name="Inferway Storyboard",
            category="Inferway",
            description=(
                "Split one idea into 2-8 shots. Connect the output list to a "
                "video node's prompt and it runs once per shot, keeping the "
                "same character description in every shot."
            ),
            inputs=[
                io.Combo.Input(
                    "profile",
                    options=profile_choices(),
                    default="default",
                    tooltip=(
                        "API key profile whose balance pays for the writing "
                        "tokens. Add or switch keys: Settings → Inferway."
                    ),
                ),
                io.String.Input(
                    "idea",
                    multiline=True,
                    default="",
                    tooltip="The one-line idea to split into shots",
                ),
                io.Int.Input(
                    "shot_count",
                    default=DEFAULT_SHOTS,
                    min=MIN_SHOTS,
                    max=MAX_SHOTS,
                    tooltip="How many shots to create (2-8)",
                ),
                io.String.Input(
                    "character",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Optional character description repeated verbatim in "
                        "every shot, so the same person appears in each one"
                    ),
                ),
                io.Combo.Input(
                    "language",
                    options=list(LANGS),
                    default="auto",
                    tooltip="Shot language; 'auto' answers in the idea's language",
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
                    "shots",
                    tooltip="One video prompt per shot; connect to a video node",
                    is_output_list=True,
                )
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    @bilingual_errors
    async def execute(
        cls,
        profile: str = "default",
        idea: str = "",
        shot_count: int = DEFAULT_SHOTS,
        character: str = "",
        language: str = "auto",
        model: str = "",
        **kwargs: Any,
    ) -> io.NodeOutput:
        if not isinstance(idea, str) or not idea.strip():
            raise ContractError("empty_idea")
        if (
            isinstance(shot_count, bool)
            or not isinstance(shot_count, int)
            or not MIN_SHOTS <= shot_count <= MAX_SHOTS
        ):
            raise ContractError("invalid_shot_count")
        if not isinstance(character, str):
            raise ContractError("invalid_character")
        if language not in LANGS:
            raise ContractError("invalid_language")
        # Hosted mode ignores ``profile`` entirely: there is no machine-local key.
        if settings_provider() is None and not is_valid_profile_name(profile):
            raise ContractError("invalid_profile")

        host_character = character.strip()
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
                    node_id = "InferwayStoryboard"
                list_index = 0
                with contextlib.suppress(Exception):
                    from comfy_execution.utils import get_executing_context

                    ctx = get_executing_context()
                    if ctx is not None and hasattr(ctx, "list_index"):
                        list_index = int(ctx.list_index or 0)
                from .execution import get_node_attempt

                attempt = get_node_attempt(node_id, list_index)
                shots = await client.studio_storyboard(
                    run_id=run_id,
                    node_id=node_id,
                    list_index=list_index,
                    attempt=attempt,
                    idea=idea.strip(),
                    shot_count=shot_count,
                    character=host_character,
                    language=language,
                    grant=grant,
                    deadline_at=deadline_at,
                )
            else:
                text = await client.chat_completion(
                    model=local_writing_model(model),
                    messages=build_storyboard_messages(
                        idea.strip(), shot_count, host_character, language
                    ),
                    max_tokens=MAX_TOKENS,
                    temperature=0.7,
                )
                shots = parse_storyboard_output(
                    text, shot_count=shot_count, character=host_character
                )
                if shots is None:
                    raise ContractError("storyboard_invalid_output")
        finally:
            await client._http.aclose()

        return io.NodeOutput(shots)
