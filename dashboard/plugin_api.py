"""Dashboard backend for gaming-mode: one status route for the header badge.

Exposes ``router`` (FastAPI APIRouter), mounted by the dashboard under
``/api/plugins/gaming-mode/``. The snapshot reuses the plugin's own state and
probes (``gaming.core`` + ``gaming.vram``), so the badge shows exactly what
``/gaming status`` shows. The blocking memory probes run in a worker thread
(``plugins.isolation: in_process`` default: handlers run on the event loop).
"""
from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path

from fastapi import APIRouter, Request

router = APIRouter()

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]


def _gaming_pkg():
    """The plugin's ``gaming`` package, loaded by path when the host has not
    imported it yet (the dashboard's single-file importer does not add the
    plugin root to ``sys.path``). A same-process gateway import is reused."""
    if "gaming" in sys.modules:
        return sys.modules["gaming"]
    spec = importlib.util.spec_from_file_location(
        "gaming",
        _PLUGIN_ROOT / "gaming" / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_ROOT / "gaming")],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the gaming package from {_PLUGIN_ROOT / 'gaming'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gaming"] = module
    spec.loader.exec_module(module)
    return module


_gaming_pkg()

from gaming import vram  # noqa: E402
from gaming.dashboard_status import (  # noqa: E402
    build_status,
    normalize_chip_click,
    read_state_file,
)


def _state_path() -> Path:
    from hermes_cli.plugins_state import PluginState
    return PluginState("gaming-mode").path


def _snapshot() -> dict:
    state = read_state_file(_state_path())
    return build_status(state, vram.report())


@router.get("/status")
async def status() -> dict:
    """Badge payload: mode ON/OFF, model loaded/unloaded, VRAM/RAM counters,
    auto-off deadline. Safe to poll: read-only, best-effort probes."""
    return await asyncio.to_thread(_snapshot)


# ---------------------------------------------------------------------------
# Desktop UI control plane (desktop/plugin.js talks to these via ctx.rest).
#
# The backend runs in the SAME process as the gateway, so it can drive the
# plugin's real operations. It cannot share the live plugin's module state, so
# it builds its own GamingMode over the file-backed PluginState (the single
# source of truth both the backend and the live plugin read/write) and injects
# resume messages through the gateway injector via a minimal context shim.
# ---------------------------------------------------------------------------

_ALLOWED_OPS = ("on", "off")


class _GatewayInjectCtx:
    """Minimal ``PluginContext`` stand-in so ``plugins_injection`` can route a
    resume into the live gateway from this backend. ``plugins_injection`` only
    touches ``_manager``, ``plugin_id`` and ``_gateway_injection_allowed()``,
    so this is all it needs. Fail-closed on anything unexpected."""

    plugin_id = "gaming-mode"

    def __init__(self) -> None:
        from hermes_cli.plugins import get_plugin_manager
        self._manager = get_plugin_manager()

    def _gateway_injection_allowed(self) -> bool:
        try:
            from hermes_cli.config import load_config_readonly
            from hermes_cli.plugins_state import _plugin_settings_entry
            cfg = load_config_readonly() or {}
            entry = _plugin_settings_entry(cfg, self.plugin_id) or {}
            return entry.get("allow_gateway_injection") is True
        except Exception:
            return False

    def inject_message(self, content, role: str = "user", *,
                       session_key: str | None = None, origin=None) -> bool:
        from hermes_cli.plugins_injection import inject_plugin_message
        return inject_plugin_message(self, content, role,
                                     session_key=session_key, origin=origin)


def _gaming_mode():
    """A GamingMode bound to the file-backed state + the gateway injector."""
    from gaming.core import GamingMode
    from hermes_cli.plugins_state import PluginState
    return GamingMode(state=PluginState("gaming-mode"), ctx=_GatewayInjectCtx())


def _parse_hhmm(value) -> tuple[int, int] | None:
    """'HH:MM' (24h) -> (hour, minute); None when invalid. Accepts 'H:MM'."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return h, m


async def _json_body(request: Request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@router.post("/command")
async def command(request: Request) -> dict:
    """Run a gaming-mode operation ('on' | 'off') exactly as the slash command
    does: 'on' blocks new local turns + stops every running local turn in all
    chats and unloads the model; 'off' reloads it and auto-resumes the paused
    chats. Runs off the event loop (blocking probes + turn interrupts)."""
    body = await _json_body(request)
    op = str(body.get("op") or "").strip().lower()
    if op not in _ALLOWED_OPS:
        return {"success": False, "error": "op must be 'on' or 'off'"}

    def _run():
        return _gaming_mode()._run(op)

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:  # pragma: no cover - defensive
        return {"success": False, "error": f"internal error: {exc}"}


@router.get("/settings")
async def settings() -> dict:
    """Current auto-off schedule + the flags the UI renders."""
    def _read():
        from hermes_cli.plugins_state import PluginState
        st = PluginState("gaming-mode")
        auto_minutes = st.get("auto_minutes")
        try:
            from hermes_cli.config import load_config_readonly
            from hermes_cli.plugins_state import _plugin_settings_entry
            entry = _plugin_settings_entry(load_config_readonly() or {}, "gaming-mode") or {}
            inject_ok = entry.get("allow_gateway_injection") is True
        except Exception:
            inject_ok = False
        return {
            "auto_minutes": auto_minutes,
            "auto_off": None if auto_minutes is None
            else f"{int(auto_minutes) // 60:02d}:{int(auto_minutes) % 60:02d}",
            "allow_gateway_injection": inject_ok,
            # v0.7.0: the chip's toggle trigger ("single" | "double").
            "chip_click": normalize_chip_click(st.get("chip_click")),
        }
    return await asyncio.to_thread(_read)


@router.post("/settings")
async def set_settings(request: Request) -> dict:
    """Set plugin preferences. Accepts ``auto_off`` and/or ``chip_click``
    (at least one key required, each applied independently).

    ``auto_off``: ``{"auto_off": "HH:MM"}`` arms the daily auto-off,
    ``{"auto_off": null}`` disables it. The live plugin's timer loop re-reads
    ``auto_minutes`` every tick, so a schedule already running picks the change
    up on its own; a timer is only armed here on the off->on transition (when
    nothing is running yet), which keeps a single auto-off timer alive.

    ``chip_click`` (v0.7.0): ``{"chip_click": "single"|"double"}`` chooses the
    status-bar chip's toggle trigger — a single click toggles, or a double
    click toggles (a lone click then opens the settings page). Stored in the
    plugin state, so every surface reads the same choice.
    """
    body = await _json_body(request)
    if "auto_off" not in body and "chip_click" not in body:
        return {"success": False,
                "error": "auto_off (HH:MM or null) and/or chip_click ('single'/'double') required"}
    raw = body.get("auto_off")
    has_chip = "chip_click" in body
    raw_chip = body.get("chip_click")

    def _apply():
        gm = _gaming_mode()
        out: dict = {"success": True}
        if has_chip:
            if not isinstance(raw_chip, str):
                return {"success": False,
                        "error": "chip_click must be 'single' or 'double'"}
            mode = raw_chip.strip().lower()
            if mode not in ("single", "double"):
                return {"success": False,
                        "error": "chip_click must be 'single' or 'double'"}
            gm._set("chip_click", mode)
            out["chip_click"] = mode
        if "auto_off" in body:
            old = gm.auto_minutes
            if raw is None:
                gm._set("auto_minutes", None)
                gm._set("auto_hour", None)
                out["auto_off"] = None
                out["message"] = "Auto-off disabled."
            else:
                parsed = _parse_hhmm(raw)
                if parsed is None:
                    return {"success": False,
                            "error": "auto_off must be HH:MM (24h) or null"}
                h, m = parsed
                minutes = h * 60 + m
                gm._set("auto_minutes", minutes)
                gm._set("auto_hour", None)
                if old is None:
                    gm._start_timer()  # nothing was scheduled -> arm the one timer
                out["auto_off"] = f"{h:02d}:{m:02d}"
                out["message"] = f"Auto-off set to {h:02d}:{m:02d} daily."
        elif has_chip:
            out["message"] = (f"Status-bar chip: {out['chip_click']} click "
                              f"{'toggles' if out['chip_click'] == 'single' else 'double-click toggles'} gaming mode.")
        return out

    try:
        return await asyncio.to_thread(_apply)
    except Exception as exc:  # pragma: no cover - defensive
        return {"success": False, "error": f"internal error: {exc}"}
