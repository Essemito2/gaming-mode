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

from fastapi import APIRouter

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
from gaming.dashboard_status import build_status, read_state_file  # noqa: E402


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
