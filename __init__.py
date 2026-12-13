"""gaming-mode — pause local inference (Strata or llama.cpp) to free VRAM for gaming.

Commands (any surface that has an agent, and the ``/gaming`` slash command on
any surface):

    gaming on     block new model turns + unload the model (VRAM freed)
    gaming off    resume (sessions continue; model reloads on first request)
    gaming status live snapshot
    gaming auto   show/set daily auto-off (``auto <hour>`` / ``auto off``)

On Hermes 1.0.0, ``on`` first stops the running local-model turn of the
calling chat with the Stop-button hard interrupt: the work is paused (not
lost) and resumes when you send the next message in that chat.
"""
from __future__ import annotations

import logging

from .gaming.core import GamingMode

log = logging.getLogger("gaming_mode")

_DESCRIPTION = (
    "Pause/resume the local model (Strata or llama.cpp) to free VRAM for gaming. "
    "command=on blocks new model turns and unloads the model; command=off resumes "
    "(sessions continue, the model reloads on the first request); command=status "
    "shows the live state; command=auto shows or sets the daily auto-off (HH:MM)."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "enum": ["on", "off", "status", "auto"],
            "description": (
                "on = block new model turns and unload the model (frees VRAM); "
                "off = resume; status = show state; auto = show/set daily auto-off"
            ),
        },
        "hour": {
            "type": "integer",
            "minimum": 0,
            "maximum": 23,
            "description": (
                "Only with command=auto: hour of day (0-23, local time) for the daily "
                "auto-off. Use with 'minute' to set HH:MM. Omit to just show the "
                "current schedule; to disable, use the /gaming auto off slash command."
            ),
        },
        "minute": {
            "type": "integer",
            "minimum": 0,
            "maximum": 59,
            "description": (
                "Only with command=auto and 'hour': minutes (0-59) for the daily "
                "auto-off (sets the HH:MM schedule). Omit for :00."
            ),
        },
    },
    "required": ["command"],
}


def register(ctx):
    """Plugin entry point (Hermes calls this once at load)."""
    # ctx is kept on the core so the auto-off timer / boot catch-up can inject
    # the status command into the chat that sent /gaming on (v0.1.4).
    core = GamingMode(state=ctx.state, ctx=ctx)

    ctx.register_tool(
        name="gaming",
        toolset="gaming",
        schema=_SCHEMA,
        handler=core.handle_tool,
        description=_DESCRIPTION,
        emoji="\U0001f3ae",
    )
    # ``busy_policy="dispatch"`` lets /gaming on run while a turn is still
    # running (the default policy holds the command until the turn ends —
    # exactly the case that needs the new in-flight stop). Gateways without
    # this kwarg still load; the command just queues like before.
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
