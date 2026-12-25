"""Inferway ComfyUI extension entrypoint."""

from __future__ import annotations

import logging
import os
from typing import Any

# Served at /extensions/<module-name>/ so the browser can import ./web/inferway.js.
WEB_DIRECTORY = "./web"

_logger = logging.getLogger(__name__)


def _static_model_options() -> list[str]:
    """The models on sale among the generate node's static ``model`` options.

    Used when discovery cannot answer. The node schema also lists the retired
    model so that saved workflows load; the dropdown does not offer it.
    """
    try:
        from .inferway_comfy.contracts import H3_RETIRED_VIDEO_MODEL
        from .inferway_comfy.nodes import InferwayH3Generate

        schema = InferwayH3Generate.GET_SCHEMA()
        for item in getattr(schema, "inputs", []):
            if getattr(item, "id", None) == "model":
                options = getattr(item, "options", None)
                if isinstance(options, list) and options:
                    return [
                        str(option)
                        for option in options
                        if option != H3_RETIRED_VIDEO_MODEL
                    ]
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "Inferway static model options unavailable: %s", type(exc).__name__
        )
    return []


def _static_writing_options() -> list[str]:
    """Static writing options; the blank entry means "use the default"."""
    try:
        from .inferway_comfy.nodes_extra import writing_model_options

        return writing_model_options()
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "Inferway static writing options unavailable: %s", type(exc).__name__
        )
        return [""]


def _static_choices(selector: str | None) -> list[str]:
    """The options each combo already carries when discovery cannot answer."""
    from .inferway_comfy.model_discovery import (
        SELECTOR_IMAGE,
        SELECTOR_WRITING,
    )

    if selector in (None, ""):
        return _static_model_options()
    if selector == SELECTOR_IMAGE:
        from .inferway_comfy.credentials import image_model_choices

        try:
            return [
                model
                for model in image_model_choices()
                if isinstance(model, str) and model
            ]
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "Inferway static image options unavailable: %s", type(exc).__name__
            )
            return []
    if selector == SELECTOR_WRITING:
        return _static_writing_options()
    return []


def _list_selector(request: Any) -> str | None:
    """The ``?list=`` selector of a discovery request, if any."""
    query = getattr(request, "query", None)
    if query is None:
        return None
    try:
        value = query.get("list")
    except Exception:  # noqa: BLE001 - an odd query object means "no selector"
        return None
    return value if isinstance(value, str) and value else None


async def comfy_entrypoint() -> Any:
    from aiohttp import web
    from comfy_api.latest import ComfyAPI_latest, ComfyExtension, io
    from comfy_execution.cache_provider import (
        CacheContext,
        CacheProvider,
        CacheValue,
    )

    from .inferway_comfy.nodes import (
        InferwayH3Cancel,
        InferwayH3Generate,
        InferwayH3GenerateV2,
        InferwayH3Resume,
        InferwayVideoGenerate,
    )
    from .inferway_comfy.nodes_concat import InferwayVideoConcat
    from .inferway_comfy.nodes_extra import InferwayH3History, InferwayPromptExpand
    from .inferway_comfy.nodes_media import InferwayImageGenerate
    from .inferway_comfy.nodes_storyboard import InferwayStoryboard
    from .inferway_comfy.runtime import clear_prompt_fingerprints, get_registry

    class InferwayCacheProvider(CacheProvider):
        """External cache provider used only for prompt lifecycle cleanup."""

        async def on_lookup(self, context: CacheContext) -> CacheValue | None:
            return None

        async def on_store(self, context: CacheContext, value: CacheValue) -> None:
            pass

        def should_cache(
            self, context: CacheContext, value: CacheValue | None = None
        ) -> bool:
            return False

        def on_prompt_end(self, prompt_id: str) -> None:
            errors: list[Exception] = []
            try:
                get_registry().close_prompt(prompt_id)
            except Exception as e:  # noqa: BLE001
                errors.append(e)
                _logger.warning(
                    "Failed to close prompt %s in registry: %s", prompt_id, e
                )
            finally:
                try:
                    clear_prompt_fingerprints(prompt_id)
                except Exception as e:  # noqa: BLE001
                    errors.append(e)
                    _logger.warning(
                        "Failed to clear fingerprints for prompt %s: %s",
                        prompt_id,
                        e,
                    )

            if errors:
                raise RuntimeError(f"prompt_end_cleanup_failed_{prompt_id}")

    def register_model_discovery_route() -> None:
        """Register local Comfy route for on-demand model discovery."""
        from server import PromptServer

        server_instance = getattr(PromptServer, "instance", None)
        if server_instance is None:
            return

        routes = getattr(server_instance, "routes", None)
        if routes is None:
            raise RuntimeError("prompt_server_routes_unavailable")

        route_path = "/inferway/models"
        for r in routes:
            if (
                getattr(r, "path", None) == route_path
                and getattr(r, "method", "").upper() == "GET"
            ):
                return

        from .inferway_comfy.client import create_client
        from .inferway_comfy.credentials import (
            ClientError,
            load_settings,
            settings_provider,
        )
        from .inferway_comfy.local_routes import REASON_HOSTED
        from .inferway_comfy.model_discovery import choice_list

        @routes.get(route_path)
        async def handle_get_models(request: web.Request) -> web.Response:
            # A provider installed after this route was registered closes it:
            # machine-local model discovery is a local-mode facility only.
            if settings_provider() is not None:
                return web.json_response({"error": REASON_HOSTED}, status=403)
            # One route serves the video, image, aspect-ratio and writing
            # combos; ?list= picks the answer.
            selector = _list_selector(request)
            try:
                settings = load_settings(os.environ)
            except (ClientError, Exception):  # noqa: BLE001
                # A missing or broken key must not leave the dropdown empty.
                return web.json_response(_static_choices(selector))

            client = create_client(settings)
            try:
                payload = await client.models()
                return web.json_response(choice_list(payload, selector))
            except (ClientError, Exception):  # noqa: BLE001
                return web.json_response(_static_choices(selector))
            finally:
                await client._http.aclose()

    class InferwayExtension(ComfyExtension):
        """Inferway native extension for ComfyUI."""

        async def on_load(self) -> None:
            # Register uniquely named no-op cache provider for prompt lifecycle
            provider = InferwayCacheProvider()
            await ComfyAPI_latest.Caching().register_provider(provider)

            # Hosted mode registers neither local route family: no machine-local
            # model discovery (it would read INFERWAY_API_KEY) and no
            # /inferway/* credential routes (there is no credential store).
            from .inferway_comfy.credentials import settings_provider

            if settings_provider() is not None:
                return

            # Register local authenticated route for remote model discovery
            register_model_discovery_route()

            # Register the local-only API key profile routes
            from .inferway_comfy.local_routes import register_local_credential_routes

            register_local_credential_routes()

        async def get_node_list(self) -> list[type[io.ComfyNode]]:
            return [
                InferwayH3GenerateV2,
                InferwayH3Generate,
                InferwayH3Resume,
                InferwayH3Cancel,
                InferwayH3History,
                InferwayPromptExpand,
                InferwayStoryboard,
                InferwayVideoGenerate,
                InferwayImageGenerate,
                InferwayVideoConcat,
            ]

    return InferwayExtension()
