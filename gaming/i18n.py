"""User-facing strings (English base).

All user-visible text lives in this one module on purpose. English is the
base language: every key in ``_M`` is the fallback, so a fresh install and
any unshipped language behave identically (English).

Adding a language
-----------------
Drop one JSON catalog in the plugin's ``locales/`` directory — no code
changes, no change to ``_M``:

    locales/it.json  ->  {"off_already": "Modalità gaming già spenta."}

Only the keys you want to override are needed; a missing key (or a missing
file) falls back to English per key. Placeholders must match the English
ones (``{models}``, ``{since}``, ...); a mismatched key renders in English.

Which language is active follows the same order as Hermes itself
(``agent/i18n``): ``HERMES_LANGUAGE`` env (per-profile ``.env``) > the
profile's ``display.language`` config > ``en``. The language is resolved
once per process start, like Hermes' own locale layers — after changing
the language, restart the gateway.

The ``provides_locales`` / Hermes-locale-pack route is *not* used on
purpose: those translate Hermes' own static UI strings, while this plugin's
messages are tool/command output, which Hermes leaves untouched.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("gaming_mode")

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
        "No local model runtime found (no Strata engine or llama.cpp server) "
        "\u2014 there is nothing to "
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
    "turn_stopped": (
        "\u23f9 In-flight work was stopped \u2014 paused, context preserved. It resumes "
        "when you send a message in this chat."
    ),
    "turn_stop_failed": (
        "\u26a0 A running work could not be stopped; the model will be unloaded "
        "when the turn ends on its own."
    ),
    "on_paused_one": (
        "Also paused in {chat} — it resumes automatically when you send "
        "`/gaming off` (or send a message in that chat to resume it earlier)."
    ),
    "on_paused_many": (
        "Also paused in {n} other chats: {chats} — they resume automatically "
        "when you send `/gaming off`."
    ),
    "paused_work_line": (
        "Paused work in {chat} \u2014 it resumes automatically when you send "
        "`/gaming off` (or send a message in that chat to resume it earlier)."
    ),
    "paused_work_count": (
        "Paused work in {n} chats: {chats} \u2014 they resume automatically when "
        "you send `/gaming off`."
    ),
    # v0.3.1 auto-resume: the user message injected into each paused session
    # when gaming mode turns off (read by the model, any language works)
    "resume_prompt": (
        "Gaming mode is off. Resume the paused task from the last unfinished "
        "step — do not redo work you already completed."
    ),
    "off_resumed": (
        "Paused work now resumes automatically in {n} chat(s): {chats}."
    ),
    "off_resumed_manual": (
        "Already resumed by hand (a turn was running) \u2014 no action needed: "
        "{chats}."
    ),
    "off_resume_denied": (
        "Auto-resume was not possible for: {chats} \u2014 send a message in those "
        "chats to resume the work. To enable auto-resume, set "
        "plugins.entries.gaming-mode.allow_gateway_injection: true."
    ),
    "auto_set": "Auto-off set: gaming mode turns itself off every day at {time} (local time).",
    "auto_disabled": "Auto-off disabled.",
    "auto_status": "Auto-off: {value}.",
    "auto_bad_time": "Invalid auto-off time: use HH:MM (hour 0-23, minute 0-59), e.g. 05:30.",
    "auto_off_catchup": "Gaming mode was ON but its auto-off time had already passed, so it was turned off automatically.",
    "status_header": "Gaming mode status",
    "cmd_help": "Usage: /gaming on | off | status | auto [HH[:MM]] | auto off",
    "cmd_bad": "Unrecognized command. {help}",
    "recovered": "Gaming mode was ON when the gateway (re)started; the model is being unloaded to free VRAM.",
}

# ---------------- catalog loading ----------------

_DEFAULT_LOCALES = Path(__file__).resolve().parent.parent / "locales"
_LOCALES_DIR: Path = _DEFAULT_LOCALES
_LANG: str | None = None    # resolved lazily on the first t(); None until then
_CATALOG: dict = {}         # active-language catalog ({} for English)


def configure(locales_dir: "str | os.PathLike | None" = None) -> None:
    """Point the loader at an alternate locales/ directory (tests) and reset
    the cached language so the next ``t()`` re-resolves."""
    global _LOCALES_DIR, _LANG, _CATALOG
    _LOCALES_DIR = Path(locales_dir) if locales_dir is not None else _DEFAULT_LOCALES
    _LANG = None
    _CATALOG = {}


def set_language(lang: str) -> None:
    """Force the active language and (re)load its catalog (tests / explicit use)."""
    global _LANG, _CATALOG
    _LANG = _normalize(lang)
    _CATALOG = _load_catalog(_LANG)


def _normalize(lang) -> str:
    return str(lang or "en").strip().lower() or "en"


def _resolve_language() -> str:
    """Same precedence as Hermes (``agent/i18n``): HERMES_LANGUAGE >
    ``display.language`` > ``en``. The config read is lazy and defensive so
    this module stays importable outside Hermes (unit tests)."""
    env_lang = os.environ.get("HERMES_LANGUAGE", "")
    if env_lang.strip():
        return _normalize(env_lang)
    try:
        from hermes_cli.config import load_config_readonly  # public plugin API
        cfg = load_config_readonly() or {}
        val = (cfg.get("display") or {}).get("language")
        if isinstance(val, str) and val.strip():
            return _normalize(val)
    except Exception:
        pass  # no Hermes config visible (tests / CLI tooling) -> English
    return "en"


def _load_catalog(lang: str) -> dict:
    """Load ``locales/<lang>.json``; only known keys with string values
    survive, anything else is dropped (and unknown keys are logged)."""
    if lang == "en":
        return {}
    path = _LOCALES_DIR / f"{lang}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.info("gaming-mode i18n: no catalog for %r (%s) — using English", lang, path)
        return {}
    if not isinstance(data, dict):
        log.warning("gaming-mode i18n: %s is not a JSON object — using English", path)
        return {}
    unknown = [k for k in data if k not in _M]
    if unknown:
        log.warning(
            "gaming-mode i18n: %s has unknown keys (ignored): %s",
            path.name, ", ".join(sorted(unknown)))
    return {k: v for k, v in data.items() if isinstance(v, str) and k in _M}


# ---------------- public API ----------------

def t(key: str, **kwargs) -> str:
    """Translate a message key; a missing catalog or key falls back to English."""
    if _LANG is None:
        set_language(_resolve_language())
    text = _CATALOG.get(key, _M[key])
    if not kwargs:
        return text
    try:
        return text.format(**kwargs)
    except (KeyError, IndexError, ValueError):
        # Placeholder mismatch in the catalog -> English for that key, the
        # same guarantee Hermes gives for its locale packs.
        log.warning(
            "gaming-mode i18n: placeholder mismatch in key %r (%s) — using English",
            key, _LANG)
        try:
            return _M[key].format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return _M[key]
