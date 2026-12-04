"""Remote dropdown wiring for the node schemas, local mode only.

A remote combo makes the pinned ComfyUI frontend fetch its option list from a
route and adds the auto-refresh toggle and the refresh button. Studio hosted
runs must not grow those widgets: the gateway converts the editor graph through
the slot tables derived from ``studio/object_info.json``, which were captured
without them. An external customer's own ComfyUI has no Studio editor to
project a catalog, so local mode binds the same ``/inferway/models`` routes the
H3 nodes already use.
"""

from __future__ import annotations

from typing import Any

from .credentials import settings_provider

#: Same bounded refresh settings the H3 model combo has shipped with.
REMOTE_TIMEOUT_MS = 10000
REMOTE_MAX_RETRIES = 2


def remote_combo_options(route: str) -> dict[str, Any]:
    """Keyword arguments that make a combo remote, or nothing when hosted.

    Hosted mode returns no keyword at all, so ``io.Combo.Input`` is called with
    exactly the baseline arguments and the node structure stays byte-identical.
    A platform without ``RemoteOptions`` (older than the pinned ComfyUI) also
    gets a plain combo instead of a node that fails to register.
    """
    if settings_provider() is not None:
        return {}
    from comfy_api.latest import io

    remote_options = getattr(io, "RemoteOptions", None)
    if remote_options is None:
        return {}
    return {
        "remote": remote_options(
            route=route,
            refresh_button=True,
            control_after_refresh="first",
            timeout=REMOTE_TIMEOUT_MS,
            max_retries=REMOTE_MAX_RETRIES,
        )
    }
