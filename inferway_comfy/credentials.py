"""Credentials and client transport settings for Inferway ComfyUI."""

from __future__ import annotations

import logging
import math
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from .credential_store import (
    DEFAULT_PROFILE,
    CredentialStore,
    is_valid_profile_name,
    normalize_api_key,
)
from .credential_store import profile_choices as _store_profile_choices
from .version import USER_AGENT

_logger = logging.getLogger(__name__)


class ClientError(Exception):
    """Closed safe error for client operations.

    Carries only a closed safe code, optional HTTP status and parsed retry_after_seconds;
    no raw response, URL/query or original exception text.
    """

    def __init__(
        self,
        code: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.code = code
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        super().__init__(code)

    def __repr__(self) -> str:
        parts = [f"code={self.code!r}"]
        if self.status_code is not None:
            parts.append(f"status_code={self.status_code}")
        if self.retry_after_seconds is not None:
            parts.append(f"retry_after_seconds={self.retry_after_seconds}")
        return f"ClientError({', '.join(parts)})"

    def __str__(self) -> str:
        return self.code


@dataclass(frozen=True)
class ClientSettings:
    api_origin: str
    api_key: str = field(repr=False)
    profile: str = "default"
    development_mode: bool = False


DEFAULT_API_ORIGIN = "https://api.inferway.ai"
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
HOSTED_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {"127.0.0.1", "localhost", "::1", "relay"}
)


def _resolve_profile(environ: Mapping[str, str], profile: object) -> str:
    """Pick the effective profile name; refuse anything outside the name shape."""
    if not is_valid_profile_name(profile):
        raise ClientError("unsupported_profile")

    env_profile = environ.get("INFERWAY_PROFILE")
    if env_profile is None:
        return str(profile)
    if not is_valid_profile_name(env_profile):
        raise ClientError("unsupported_profile")
    if profile == DEFAULT_PROFILE and env_profile != DEFAULT_PROFILE:
        return str(env_profile)
    return str(profile)


def _stored_key(store: CredentialStore | None, profile: str) -> str | None:
    """Read one profile from the machine-local store; an unreadable store is empty."""
    try:
        active = store if store is not None else CredentialStore()
        return active.get_key(profile)
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Inferway profile store unavailable: %s", type(exc).__name__)
        return None


def _require_printable_api_key(key: str) -> str:
    """Strip surrounding whitespace, then demand a printable ASCII key.

    Whitespace inside the stripped key is rejected the same way control
    characters are: header values must be printable ASCII with no blanks.
    """
    normalized = normalize_api_key(key)
    if normalized is None:
        raise ClientError("invalid_api_key")
    return normalized


def _resolve_api_key(
    environ: Mapping[str, str], profile: str, store: CredentialStore | None
) -> str:
    """Resolve the key: env first for ``default``, store for everything else."""
    if profile != DEFAULT_PROFILE:
        stored = _stored_key(store, profile)
        if stored is None:
            raise ClientError("missing_api_key")
        return _require_printable_api_key(stored)

    env_key = environ.get("INFERWAY_API_KEY")
    if isinstance(env_key, str) and env_key.strip():
        return _require_printable_api_key(env_key)

    stored = _stored_key(store, DEFAULT_PROFILE)
    if stored is None:
        raise ClientError("missing_api_key")
    return _require_printable_api_key(stored)


@runtime_checkable
class SettingsProvider(Protocol):
    """Hosted-mode settings source (the ``settings_provider`` seam).

    Installed by the Studio run launcher for exactly one run container. The
    hosted provider replaces *every* machine-local credential source:

    * ``settings`` is returned by :func:`load_settings` without consulting
      ``INFERWAY_API_KEY``, ``INFERWAY_PROFILE`` or any ``INFERWAY_COMFY_*``
      variable and without opening the credential store / ``credentials.json``;
    * ``profile`` is ignored while a provider is installed;
    * ``idempotency_key`` supplies the Idempotency-Key for one execution slot
      instead of the local prompt-derived generator.

    The runner's transport into the gateway's internal worker API is wired in a
    later round; this round only fixes the seam and its guarantees.
    """

    @property
    def settings(self) -> ClientSettings: ...

    def idempotency_key(self, slot: Any) -> str: ...


#: A Studio run grant (``iws_<base64url body>.<base64url mac>``) is the hosted
#: runner's only credential. It carries its signed claims, so it is longer than
#: a customer API key: a real one is about 540 characters, past the 512 a
#: customer key may have (``MAX_API_KEY_LENGTH``), and every hosted node used to
#: fail locally with ``invalid_api_key`` before sending a byte (2026-11-13
#: Studio smoke). The gateway bounds a grant at ``GRANT_MAX_CHARS``
#: (``app/studio_grants.py``); ``test_hosted_main`` pins the two equal.
RUN_GRANT_PREFIX = "iws_"
RUN_GRANT_MAX_CHARS = 2048


def is_valid_run_grant(value: object) -> bool:
    """A printable-ASCII ``iws_`` token within the gateway's grant bound."""
    return (
        isinstance(value, str)
        and value.startswith(RUN_GRANT_PREFIX)
        and len(RUN_GRANT_PREFIX) < len(value) <= RUN_GRANT_MAX_CHARS
        and all(33 <= ord(c) <= 126 for c in value)
    )


class HostedSettingsProvider:
    """Hosted-mode settings provider installed by the Studio runner (spec §5.2)."""

    def __init__(
        self,
        run_id: str,
        grant: str,
        internal_base: str,
        deadline_at: float | str,
        video_models: Sequence[str] = (),
        image_models: Sequence[str] = (),
        image_aspects: Sequence[str] = (),
        writing_models: Sequence[str] = (),
    ) -> None:
        self._run_id = str(run_id)
        # The video model ids this run's graph asks for. The gateway already
        # bound each one to the caller's published catalog before the run was
        # created (``validate_video_catalog``); the runner only needs them as
        # the ``model`` combo's options so ComfyUI's own prompt validation,
        # which compares against the schema's option list, accepts them.
        self._video_models = tuple(
            dict.fromkeys(m for m in video_models if isinstance(m, str) and m)
        )
        # The image model ids and the aspect ratios this run's images ask for.
        # The same rule applies: the gateway bound them to the published catalog
        # before the run existed, so they are used only as combo options.
        self._image_models = tuple(
            dict.fromkeys(m for m in image_models if isinstance(m, str) and m)
        )
        self._image_aspects = tuple(
            dict.fromkeys(a for a in image_aspects if isinstance(a, str) and a)
        )
        # The writing model ids this run's writing nodes select (T-2689, D1).
        # Same reason: an empty ``options`` list would refuse every value
        # ComfyUI's /prompt validation sees.
        self._writing_models = tuple(
            dict.fromkeys(m for m in writing_models if isinstance(m, str) and m)
        )
        self._grant = str(grant)
        base = str(internal_base).rstrip("/")
        parsed = urllib.parse.urlsplit(base)
        if (
            parsed.scheme != "http"
            or parsed.username
            or parsed.password
            or "@" in (parsed.netloc or "")
            or not parsed.hostname
            or parsed.hostname not in HOSTED_ALLOWED_HOSTS
            or parsed.port is None
            or not (1 <= parsed.port <= 65535)
            or (parsed.path and parsed.path != "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ClientError("invalid_origin")
        self._internal_base = base
        self._deadline_at = deadline_at
        self._settings = ClientSettings(
            api_origin=self._internal_base,
            api_key=self._grant,
            profile="hosted",
            development_mode=True,
        )

    @property
    def settings(self) -> ClientSettings:
        return self._settings

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def grant(self) -> str:
        return self._grant

    @property
    def internal_base(self) -> str:
        return self._internal_base

    @property
    def deadline_at(self) -> float | str:
        return self._deadline_at

    @property
    def video_models(self) -> tuple[str, ...]:
        return self._video_models

    @property
    def image_models(self) -> tuple[str, ...]:
        return self._image_models

    @property
    def image_aspects(self) -> tuple[str, ...]:
        return self._image_aspects

    @property
    def writing_models(self) -> tuple[str, ...]:
        return self._writing_models

    def idempotency_key(self, slot: Any) -> str:
        import hashlib

        node_id = getattr(slot, "node_id", str(slot))
        list_index = getattr(slot, "list_index", 0) or 0
        attempt = getattr(slot, "attempt", 1) or 1
        digest = hashlib.sha256(
            f"{self._run_id}|{node_id}|{list_index}|{attempt}".encode()
        ).hexdigest()
        return f"iks_{digest}"


_settings_provider: SettingsProvider | None = None


def install_settings_provider(provider: SettingsProvider) -> None:
    """Install the hosted provider once; fails closed on a bad or second install.

    One-shot: ComfyUI loads the extension exactly once per process, so a second
    install can only be a launcher bug. It raises (``invalid_settings`` -- a
    closed code that already renders in both languages, ``messages.py`` is a
    closed table) instead of silently swapping the transport settings under a
    run that is already executing. Use :func:`clear_settings_provider` first
    when a test (or a genuine restart of the seam) needs to move back to local
    mode.
    """
    if not isinstance(provider, SettingsProvider):
        raise ClientError("invalid_settings")
    if not isinstance(provider.settings, ClientSettings):
        raise ClientError("invalid_settings")
    global _settings_provider
    if _settings_provider is not None:
        raise ClientError("invalid_settings")
    _settings_provider = provider
    import sys

    sys._inferway_hosted_settings_provider = provider


def settings_provider() -> SettingsProvider | None:
    """The installed hosted provider, or ``None`` in local (non-hosted) mode."""
    if _settings_provider is not None:
        return _settings_provider
    import sys

    return getattr(sys, "_inferway_hosted_settings_provider", None)


def clear_settings_provider() -> None:
    """Return to local mode: env var and credential-store loading apply again."""
    global _settings_provider
    _settings_provider = None
    import sys

    if hasattr(sys, "_inferway_hosted_settings_provider"):
        delattr(sys, "_inferway_hosted_settings_provider")


def profile_choices(store: CredentialStore | None = None) -> list[str]:
    """Schema ``profile`` dropdown options.

    Hosted mode never opens the credential store, so the dropdown collapses to
    the single neutral entry. Local mode is byte-for-byte the store's own read.
    """
    if settings_provider() is not None:
        return [DEFAULT_PROFILE]
    return _store_profile_choices(store)


def video_model_choices() -> list[str]:
    """Schema ``model`` options for the generic video node.

    Local mode returns ``[]``: the Studio editor projects the caller's
    orderable catalog into the widget itself (``EditorBridgeHandlers.ts``).
    Hosted mode returns the models the run's graph uses, which the gateway has
    already checked against the caller's catalog; without them ComfyUI's prompt
    validation refuses every model as ``value_not_in_list`` (2026-11-13 Studio
    smoke, run ``srn_8cf748bd``).
    """
    provider = settings_provider()
    if provider is None:
        return []
    models = getattr(provider, "video_models", ())
    return [m for m in models if isinstance(m, str) and m]


def image_model_choices() -> list[str]:
    """Schema ``model`` options for the image node.

    Local mode returns ``[]``: the Studio editor projects the caller's
    orderable image catalog into the widget. Hosted mode returns the image
    models the run's graph uses, already bound to the caller's catalog.
    """
    provider = settings_provider()
    if provider is None:
        return []
    models = getattr(provider, "image_models", ())
    return [m for m in models if isinstance(m, str) and m]


def image_aspect_choices() -> list[str]:
    """Schema ``aspect_ratio`` options; hosted-only, like the model choices."""
    provider = settings_provider()
    if provider is None:
        return []
    ratios = getattr(provider, "image_aspects", ())
    return [r for r in ratios if isinstance(r, str) and r]


def load_settings(
    environ: Mapping[str, str],
    *,
    profile: str = DEFAULT_PROFILE,
    store: CredentialStore | None = None,
) -> ClientSettings:
    """Load and validate client settings from environment mapping.

    Key source for the ``default`` profile is INFERWAY_API_KEY when it is set,
    otherwise the machine-local credential store; any other profile name is read
    from the store only, and a name that resolves nowhere fails closed with
    ``missing_api_key``. INFERWAY_PROFILE selects a stored profile for headless
    callers that ask for ``default``; a value outside the profile-name shape is
    refused with ``unsupported_profile``. Empty or header-control-character
    containing key values fail with a fixed safe error. Do not read dotenv files
    or browser state.
    Production origin is exactly https://api.inferway.ai. Only an explicit
    INFERWAY_COMFY_DEVELOPMENT_MODE=1 plus INFERWAY_COMFY_API_ORIGIN allows a loopback
    HTTP origin for isolated tests; reject external hosts, userinfo, path/query/fragment,
    ambiguous ports and redirects.

    Hosted mode: while a :func:`settings_provider` is installed this returns the
    provider's settings untouched -- ``environ``, ``profile`` and the credential
    store are never consulted.
    """
    provider = settings_provider()
    if provider is not None:
        hosted = provider.settings
        if not isinstance(hosted, ClientSettings):
            raise ClientError("invalid_settings")
        return hosted

    if not isinstance(environ, Mapping):
        raise ClientError("invalid_environment")

    resolved_profile = _resolve_profile(environ, profile)
    api_key = _resolve_api_key(environ, resolved_profile, store)

    dev_flag = environ.get("INFERWAY_COMFY_DEVELOPMENT_MODE") == "1"
    custom_origin = environ.get("INFERWAY_COMFY_API_ORIGIN")

    if custom_origin is not None:
        if not dev_flag:
            raise ClientError("invalid_origin")

        if not isinstance(custom_origin, str) or not custom_origin.strip():
            raise ClientError("invalid_origin")

        # Reject control characters and whitespace before urlsplit (urlsplit strips newlines/tabs)
        if any(ord(c) <= 32 or ord(c) == 127 for c in custom_origin):
            raise ClientError("invalid_origin")

        try:
            parsed = urllib.parse.urlsplit(custom_origin.strip())
        except (ValueError, AttributeError):
            raise ClientError("invalid_origin") from None

        if parsed.scheme not in ("http", "https"):
            raise ClientError("invalid_origin")

        if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
            raise ClientError("invalid_origin")

        if (parsed.path and parsed.path != "/") or parsed.query or parsed.fragment:
            raise ClientError("invalid_origin")

        # Reject empty or ambiguous ports
        if parsed.netloc.endswith(":"):
            raise ClientError("invalid_origin")

        hostname = parsed.hostname
        if not hostname or hostname not in LOOPBACK_HOSTS:
            raise ClientError("invalid_origin")

        try:
            port = parsed.port
        except ValueError:
            raise ClientError("invalid_origin") from None

        after_host = parsed.netloc.split("]")[-1]
        if ":" in after_host:
            port_str = after_host.split(":")[-1]
            if (
                not port_str.isdigit()
                or port is None
                or not (1 <= port <= 65535)
                or str(port) != port_str
            ):
                raise ClientError("invalid_origin")

        # IPv6 hostname must be reconstructed with RFC 3986 brackets
        if ":" in hostname:
            api_origin = f"{parsed.scheme}://[{hostname}]" + (
                f":{port}" if port else ""
            )
        else:
            api_origin = f"{parsed.scheme}://{hostname}" + (f":{port}" if port else "")
    else:
        api_origin = DEFAULT_API_ORIGIN

    return ClientSettings(
        api_origin=api_origin,
        api_key=api_key,
        profile=resolved_profile,
        development_mode=dev_flag,
    )


def validate_settings(settings: ClientSettings) -> None:
    """Validate ClientSettings integrity before factory instantiation."""
    if not isinstance(settings, ClientSettings):
        raise ClientError("invalid_settings")

    if normalize_api_key(settings.api_key) != settings.api_key and not (
        is_valid_run_grant(settings.api_key) and settings_provider() is not None
    ):
        raise ClientError("invalid_api_key")

    if not is_valid_profile_name(settings.profile):
        raise ClientError("unsupported_profile")

    if not isinstance(settings.api_origin, str) or not settings.api_origin.strip():
        raise ClientError("invalid_origin")

    try:
        parsed = urllib.parse.urlsplit(settings.api_origin.strip())
    except (ValueError, AttributeError):
        raise ClientError("invalid_origin") from None

    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise ClientError("invalid_origin")
    if (parsed.path and parsed.path != "/") or parsed.query or parsed.fragment:
        raise ClientError("invalid_origin")

    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin != DEFAULT_API_ORIGIN:
        if not settings.development_mode:
            raise ClientError("unauthorized_origin")
        hostname = parsed.hostname
        # Same allowlist choice as client.py (_verify_origin / base origin check):
        # the hosted profile may reach HOSTED_ALLOWED_HOSTS, everything else loopback only.
        is_hosted = getattr(settings, "profile", "") == "hosted"
        allowed_hosts = HOSTED_ALLOWED_HOSTS if is_hosted else LOOPBACK_HOSTS
        if not hostname or hostname not in allowed_hosts:
            raise ClientError("unauthorized_origin")


def create_http_client(
    settings: ClientSettings, *, timeout: float = 30.0
) -> httpx.AsyncClient:
    """Create a configured httpx AsyncClient for Inferway API calls."""
    validate_settings(settings)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ClientError("invalid_timeout")
    finite_timeout = httpx.Timeout(timeout, connect=10.0)
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "User-Agent": USER_AGENT,
    }
    return httpx.AsyncClient(
        base_url=settings.api_origin,
        headers=headers,
        timeout=finite_timeout,
        follow_redirects=False,
        trust_env=False,
    )
