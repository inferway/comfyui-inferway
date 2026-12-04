"""Dropdown choices served by the local ``GET /inferway/models`` route.

An external customer runs the node pack inside their own ComfyUI with their own
Inferway API key. There is no Studio editor to project the catalog into the
widgets there, so the combos that stay empty in local mode ask this route for
the option list, and every list is read from the authenticated ``GET /v1/models``
answer that same key just fetched. Nothing here hard-codes a model.

The choices share the one discovery route path and are selected with
``?list=``. ``check_hosted.py`` pins the machine-local route table at exactly
five entries, so a separate path per list would be a hosted-mode regression for
a local-only facility; the selector keeps the route count unchanged while all
four lists stay available.

Row shapes (gateway projection):

* video -- ``async_interactions`` rows :func:`inferway_comfy.contracts.read_models`
  accepts; these are the rows a run's capability preflight accepts too.
* image -- ``async_interactions`` rows carrying
  ``ImageAsyncInteractionClientProjectionV1`` (``modality`` ``image``).
* image aspect ratios -- the reduced width:height of each published image size,
  the same rule the gateway admits with
  (``app/studio_internal_media.py: aspect_ratios_from_sizes``).
* writing -- ``data`` rows with ``supports_chat_completions`` true, the same
  filter the Studio writing menu applies (``app/studio_writing.py``).
"""

from __future__ import annotations

from math import gcd
from typing import Any

from .contracts import read_models

#: One route path, four lists. The route itself is registered once by
#: ``__init__.py``; ``RemoteOptions`` carries the whole string to the browser.
ROUTE_VIDEO = "/inferway/models"
ROUTE_IMAGE = "/inferway/models?list=image"
ROUTE_IMAGE_ASPECTS = "/inferway/models?list=image-aspects"
ROUTE_WRITING = "/inferway/models?list=writing"

SELECTOR_IMAGE = "image"
SELECTOR_IMAGE_ASPECTS = "image-aspects"
SELECTOR_WRITING = "writing"

IMAGE_SCHEMA_ID = "ImageAsyncInteractionClientProjectionV1"


def _rows(payload: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    rows = payload.get(key)
    if not isinstance(rows, (list, tuple)):
        return []
    return [row for row in rows if isinstance(row, dict)]


def video_model_ids(payload: Any) -> list[str]:
    """The video ids the existing discovery route publishes, unchanged."""
    return [capability.model for capability in read_models(payload)]


def _image_rows(payload: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in _rows(payload, "async_interactions"):
        if row.get("available") is not True:
            continue
        if row.get("execution_family") != "async_interaction":
            continue
        if row.get("modality") != "image":
            continue
        schema_id = row.get("schema_id")
        if schema_id is not None and schema_id != IMAGE_SCHEMA_ID:
            continue
        outputs = row.get("output_modalities")
        if not isinstance(outputs, (list, tuple)) or list(outputs) != ["image"]:
            continue
        model_id = row.get("product_sku_id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        rows.append(row)
    return rows


def image_model_ids(payload: Any) -> list[str]:
    """Available image model ids, in published order."""
    ids: list[str] = []
    for row in _image_rows(payload):
        model_id = str(row["product_sku_id"])
        if model_id not in ids:
            ids.append(model_id)
    return ids


def image_aspect_ratios(payload: Any) -> list[str]:
    """Reduced width:height ratios of every published image size, in order."""
    ratios: list[str] = []
    for row in _image_rows(payload):
        profile = row.get("capability_profile")
        if not isinstance(profile, dict):
            continue
        sizes = profile.get("sizes")
        if not isinstance(sizes, (list, tuple)):
            continue
        for size in sizes:
            if (
                not isinstance(size, (list, tuple))
                or len(size) != 2
                or type(size[0]) is not int
                or type(size[1]) is not int
                or size[0] <= 0
                or size[1] <= 0
            ):
                continue
            divisor = gcd(int(size[0]), int(size[1]))
            ratio = f"{size[0] // divisor}:{size[1] // divisor}"
            if ratio not in ratios:
                ratios.append(ratio)
    return ratios


def writing_model_ids(payload: Any) -> list[str]:
    """Text model ids that answer chat completions, in published order."""
    ids: list[str] = []
    for row in _rows(payload, "data"):
        if row.get("supports_chat_completions") is not True:
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        if model_id not in ids:
            ids.append(model_id)
    return ids


def writing_choices(payload: Any) -> list[str]:
    """Writing options with the blank "use the default" entry first."""
    return ["", *writing_model_ids(payload)]


def choice_list(payload: Any, selector: str | None) -> list[str]:
    """The option list for one ``?list=`` selector; ``None`` keeps video."""
    if selector in (None, ""):
        return video_model_ids(payload)
    if selector == SELECTOR_IMAGE:
        return image_model_ids(payload)
    if selector == SELECTOR_IMAGE_ASPECTS:
        return image_aspect_ratios(payload)
    if selector == SELECTOR_WRITING:
        return writing_choices(payload)
    return []
