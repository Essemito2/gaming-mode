"""Dashboard status snapshot for the Web UI header badge.

Pure functions over the persisted state dict and the ``vram.report()`` dict:
the same data ``/gaming status`` shows (mode ON/OFF, model loaded/unloaded,
VRAM/RAM counters, auto-off deadline), in a compact JSON shape for the
dashboard badge. Deliberately free of Hermes imports: the dashboard backend
(``dashboard/plugin_api.py``) and the unit tests use it without a gateway.
"""
from __future__ import annotations

import json
from pathlib import Path

from .core import GamingMode


class _DictState:
    """Read-mostly ``get``/``set`` wrapper over a plain dict (test pattern)."""

    def __init__(self, data: dict):
        self._d = data

    def get(self, key, default=None):
        return self._d.get(key, default)

    def set(self, key, value):
        self._d[key] = value


def read_state_file(path: str | Path) -> dict:
    """Tolerant read of the persisted plugin state: missing/corrupt file -> {}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def build_status(state: dict, memory: object = None) -> dict:
    """Compact status payload for the badge, from the raw persisted state dict.

    ``memory`` is the ``vram.report()`` dict ({"gpu", "ram", "note"}); a
    non-dict (e.g. a failed probe) is normalised to all-None counters so the
    client never has to special-case the shape. The auto-off deadline is the
    same one the daily loop fires on (first occurrence after ``since``).
    """
    gm = GamingMode(state=_DictState(dict(state or {})))
    deadline = gm._session_deadline() if gm.active else None
    auto_minutes = gm.auto_minutes
    paused = gm.paused_sessions
    return {
        "active": gm.active,
        "since": gm.since_str(),
        "since_ts": float(state["since"]) if (gm.active and state.get("since")) else None,
        "unloaded": gm.unloaded,
        "models": gm.models,
        "paused": len(paused),
        "auto_off": "off" if auto_minutes is None
        else GamingMode._fmt_mm(auto_minutes),
        "auto_off_ts": deadline.timestamp() if deadline else None,
        "auto_off_local": deadline.strftime("%H:%M") if deadline else None,
        "note": gm._get("note", "") or "",
        "memory": memory if isinstance(memory, dict)
        else {"gpu": None, "ram": None, "note": None},
    }
