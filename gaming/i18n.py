"""User-facing strings (English base).

All user-visible text lives in this one module on purpose. When we decide to
adapt the plugin to the languages Hermes supports, two paths are available
without touching the core:

1. JSON catalogs (same approach as hermes-gaming-tray's ``translations/``):
   add a loader here that picks a catalog file and merges it over ``_M``.
   Adding a language = dropping one JSON file.

2. Hermes locale packs (native): declare ``provides_locales: [it]`` in
   plugin.yaml and add ``locales/it.yaml`` — the loader registers the strings
   with the CLI/gateway/TUI/desktop without any Python.
"""

_M = {
    # pre_llm_call block message (what any session sees while gaming mode is ON)
    "block": (
        "\u26a1 **Gaming mode is active** \u2014 the local model is not loaded, so this "
        "turn was not processed. In-flight work was paused and VRAM is being freed. "
        "When you are done gaming, send `/gaming off` to resume: open sessions continue "
        "where they left off and the model reloads on the first request."
    ),
    "on_ok": (
        "Gaming mode ON \u2014 new model turns are blocked. {models} will be unloaded as "
        "soon as in-flight work finishes; check `/gaming status` for confirmation."
    ),
    "on_ok_already_unloaded": (
        "Gaming mode ON \u2014 new model turns are blocked. The model was already "
        "unloaded ({models}); no VRAM to free."
    ),
    "on_no_runtime": (
        "No local model runtime found (no llama.cpp server) \u2014 there is nothing to "
        "pause. Enable a local runtime first."
    ),
    "on_server_error": (
        "The local model server is not reachable ({error}). Gaming mode was not activated."
    ),
    "on_already": "Gaming mode is already ON (since {since}).",
    "no_models": "the router has no staged models \u2014 nothing to pause",
    "off_ok": (
        "Gaming mode OFF \u2014 sessions can resume now. The model reloads on the first "
        "request."
    ),
    "off_already": "Gaming mode is already OFF.",
    "auto_set": "Auto-off set: gaming mode turns itself off every day at {hour:02d}:00 (local time).",
    "auto_disabled": "Auto-off disabled.",
    "auto_status": "Auto-off: {value}.",
    "status_header": "Gaming mode status",
    "cmd_help": "Usage: /gaming on | off | status | auto [hour 0-23] | auto off",
    "cmd_bad": "Unrecognized command. {help}",
    "recovered": "Gaming mode was ON when the gateway (re)started; the model is being unloaded to free VRAM.",
}


def t(key, **kwargs):
    """Translate a message key; missing kwargs are left as-is by str.format."""
    text = _M[key]
    return text.format(**kwargs) if kwargs else text
