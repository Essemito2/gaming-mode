"""gaming-mode - pause local inference (Strata or llama.cpp) to free VRAM for gaming.

Slash command (any surface with an agent):

    /gaming on     block new model turns + unload the model (VRAM freed)
    /gaming off    unblock (model reloads on the first request)
    /gaming status live snapshot
    /gaming auto   show/set daily auto-off (``auto <hour>`` / ``auto off``)

The model-callable ``gaming`` tool is READ-ONLY (``status``): on a shared
gateway a model must not be able to block, stop or resume other sessions'
work (catalog review, 2026-12). ``on``/``off`` are user-initiated only -
``/gaming`` command, dashboard, desktop app. No running turn is ever
interrupted: ``on`` blocks new turns and unloads once the runtime is idle.
"""
from __future__ import annotations

import logging

from .gaming.core import GamingMode

log = logging.getLogger("gaming_mode")

_DESCRIPTION = (
    "Read-only gaming-mode status: shows whether local inference (Strata or "
    "llama.cpp) is paused for gaming, the live model/memory snapshot and the "
    "auto-off schedule. Changing the mode (on/off/auto) is user-only via the "
    "/gaming slash command, the dashboard or the desktop app - this tool "
    "cannot block, stop or resume anything."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "enum": ["status"],
            "description": (
                "status = show the live gaming-mode state (the only operation "
                "available to a model; on/off/auto are user-only)"
            ),
        },
    },
    "required": ["command"],
}


def register(ctx):
    """Plugin entry point (Hermes calls this once at load)."""
    core = GamingMode(state=ctx.state)

    ctx.register_tool(
        name="gaming",
        toolset="gaming",
        schema=_SCHEMA,
        handler=core.handle_tool,
        description=_DESCRIPTION,
        emoji="\U0001f3ae",
    )
    # ``busy_policy="dispatch"`` lets /gaming on run while a turn is still
    # running (the default policy holds the command until the turn ends).
    # Gateways without this kwarg still load; the command just queues.
    try:
        ctx.register_command(
            "gaming",
            core.handle_command,
            description="Gaming mode: /gaming on | off | status | auto [HH[:MM]] | auto off",
            args_hint="on|off|status|auto [HH[:MM]]",
            busy_policy="dispatch",
        )
    except TypeError:
        ctx.register_command(
            "gaming",
            core.handle_command,
            description="Gaming mode: /gaming on | off | status | auto [HH[:MM]] | auto off",
            args_hint="on|off|status|auto [HH[:MM]]",
        )
    ctx.register_hook("pre_llm_call", core.hook_pre_llm_call)

    core.recover_on_load()
