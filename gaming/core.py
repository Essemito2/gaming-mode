"""Core controller for gaming-mode.

Deliberately free of Hermes imports: it talks to a small ``state`` interface
(anything with ``get(key, default)`` / ``set(key, value)``) and to the runtime
(Strata engine or llama.cpp router) via :mod:`gaming.server`, so the whole
behaviour is unit-testable with a fake state and a stub HTTP server.
``register()`` in the plugin package wires in Hermes' real objects.

Semantics
---------
* ``on``    -> block new model turns immediately (``pre_llm_call`` veto), wait
               for in-flight work to drain, unload the model(s) so the VRAM is
               actually freed, and confirm the unload.
* ``off``   -> unblock. Conversation state lives on disk, so open sessions
               resume on their next message; the model reloads lazily on the
               first request (native runtime behaviour). v0.3.1 additionally
               *auto-resumes* the work the plugin paused: each paused session
               gets an injected "continue" user message (see
               ``_resume_paused``), so the work picks up without the user
               having to ping every chat. The injection needs
               ``plugins.entries.gaming-mode.allow_gateway_injection: true``;
               without it (or when a paused chat was already resumed by hand)
               the normal manual-resume behaviour applies.
* ``status``-> live snapshot (mode, model statuses, memory, auto-off).
* ``auto``  -> daily auto-off at HH:MM local time, kept in plugin state and
               re-armed on every gateway start (no systemd/cron dependency).

Work pauses at the *turn* boundary: a running multi-step agent loop finishes
its current step and is stopped at the next model call with a clear message.
Nothing is lost; everything resumes after ``off``.

Hermes 1.0.0: stopping in-flight work
-------------------------------------
Before, the unload waited on the router's busy flag alone, which is idle
while a turn executes tools — the unload then landed mid-turn, the next
model call reloaded the model immediately, and the turn ran slower with the
model churning. On Hermes 1.0.0 the plugin instead:

* ``on`` stops every running *local-model* turn — all chats, not just the
  caller's (v0.4.0) — with the same hard interrupt the Stop button uses
  (``agent/interrupt_compat``): the work is paused, not lost — the context
  stays and each paused chat auto-resumes on ``off`` (or on its next
  message). Cloud-model turns are left alone (no VRAM at stake). The stop
  needs the in-process gateway runner (``gateway.run._gateway_runner_ref``);
  outside it (tests, a bare CLI) the plugin falls back to waiting the turn
  out, which the unload now also does.
* The unload additionally waits while *any* session has a local-model turn
  running (``GatewayRunner._running_agent_items()``; the legacy
  ``_running_agents`` dict on older builds), closing the window the router
  busy flag cannot see.
* ``off`` reports the paused work, if any, and how to resume it.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import threading
import time

from . import i18n, server, vram

log = logging.getLogger("gaming_mode")

BUSY_POLL_S = 3        # while waiting for in-flight work to drain
UNLOAD_WAIT_S = 300    # max wait before unloading anyway
UNLOAD_VERIFY_S = 90   # max wait to confirm the model left VRAM
TIMER_TICK_S = 15      # auto-off loop re-check interval (max sleep per iteration)
# v0.3.1: auto-resume injection settle/retry (the boot catch-up fires at plugin
# load, before inbound is ready; one retry after a rejection for readiness races).
RESUME_TIMER_WAIT_S = 1.0   # timer path: short settle after the fire
RESUME_BOOT_WAIT_S = 10.0   # boot catch-up: wait for inbound gateway readiness
RESUME_RETRY_WAIT_S = 15.0  # one retry after a rejection
# Hermes 1.0.0: stopping the caller's running turn (see module docstring).
INTERRUPT_POLL_S = 0.4  # poll interval while a starting turn adopts its agent
INTERRUPT_WAIT_S = 6.0  # max wait for a starting (pending) turn before giving up
HOUR_RE = re.compile(r"^(0|[1-9]|[12]\d|3[01])$")
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")  # HH:MM (validated numerically below)

def _human_since(ts) -> str:
    try:
        s = max(0, int(time.time() - float(ts)))
    except (TypeError, ValueError):
        return "n/a"
    if s < 60:
        return f"{s}s ago"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h {s % 3600 // 60} min ago"
    return f"{s // 86400} d ago"


def _gateway_runner():
    """The live in-process ``GatewayRunner`` (Hermes 1.0.0) or ``None``.

    The plugin runs inside the gateway process, so this is the same object
    the session machinery uses to track running agents. Outside the gateway
    (unit tests, a bare CLI) it is ``None`` and the callers fall back to the
    router-level busy wait only. The import is lazy and defensive so this
    module stays importable without Hermes (tests).
    """
    try:
        from gateway.run import _gateway_runner_ref
        return _gateway_runner_ref()
    except Exception:
        return None


class GamingMode:
    def __init__(self, state, spawn=None, server_info_path=None, ctx=None):
        """
        :param state: object with ``get(key, default)`` / ``set(key, value)``
                      (Hermes' ``ctx.state`` satisfies this; tests use a dict wrapper).
        :param spawn: optional ``fn(thread_target, name)`` for background work;
                      defaults to a daemon thread.
        :param server_info_path: override path of the llama.cpp router's
                      ``server.json`` (tests point this at a fixture). Strata
                      engines are detected from ``~/.strata/data/native-instances``
                      (``HERMES_GAMING_STRATA_DIR`` overrides — tests use it).
        :param ctx: the plugin context from ``register()``; lets ``off`` and
                      the background auto-off path inject the continue message
                      into the paused chats (v0.3.1+). ``None`` in
                      standalone/test use.
        """
        self._st = state
        self._spawn = spawn
        self._info_path = server_info_path
        self._ctx = ctx
        self._timer_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ---------------- state ----------------
    def _get(self, key, default=None):
        return self._st.get(key, default)

    def _set(self, key, value):
        self._st.set(key, value)

    @property
    def active(self) -> bool:
        return bool(self._get("active", False))

    @property
    def models(self) -> list:
        return list(self._get("models") or [])

    @property
    def unloaded(self) -> bool:
        return bool(self._get("unloaded", False))

    @property
    def paused_sessions(self) -> list:
        """Sessions whose local-model turn the plugin stopped (v0.3.0+): a
        list of ``{"key": session_key, "id": session_id | None}``, in the
        order they were paused. Pre-0.3.1 state kept a single
        ``stopped_session_key`` string; it is read through here so an
        upgrade never loses a paused chat. Never mutated here — callers go
        through :meth:`_record_paused` / :meth:`_clear_paused`."""
        out = []
        seen = set()
        raw = self._get("stopped_sessions", None)
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                key = entry.get("key")
                if not (isinstance(key, str) and key.strip()):
                    continue
                key = key.strip()
                if key in seen:
                    continue
                seen.add(key)
                sid = entry.get("id")
                out.append({"key": key, "id": sid if isinstance(sid, str) and sid.strip() else None})
        legacy = self._get("stopped_session_key", None)  # pre-0.3.1 single-key state
        if isinstance(legacy, str) and legacy.strip() and legacy.strip() not in seen:
            out.append({"key": legacy.strip(), "id": None})
        return out

    def _record_paused(self, session_key: str, session_id: str | None = None) -> None:
        """Remember a session whose local-model turn was stopped by ``on``
        (v0.3.0+), so ``off`` can auto-resume it. Dedupes by key; keeps the
        first session id seen for a key (it is stable per session)."""
        if not (isinstance(session_key, str) and session_key.strip()):
            return
        key = session_key.strip()
        entries = [e for e in self._get("stopped_sessions", []) if isinstance(e, dict)]
        for e in entries:
            if e.get("key") == key:
                if e.get("id") in (None, "") and isinstance(session_id, str) and session_id.strip():
                    e["id"] = session_id.strip()
                break
        else:
            entries.append({"key": key,
                            "id": session_id.strip() if isinstance(session_id, str) and session_id.strip() else None})
        self._set("stopped_sessions", entries)
        # the pre-0.3.1 key mirrors the first paused chat so old state readers
        # (and /gaming status on an unupgraded gateway) keep working
        if not self._get("stopped_session_key"):
            self._set("stopped_session_key", key)

    def _clear_paused(self) -> None:
        self._set("stopped_sessions", [])
        self._set("stopped_session_key", None)

    @property
    def auto_minutes(self) -> int | None:
        """Minutes-of-day (0-1439) for the daily auto-off, or None. Legacy
        ``auto_hour`` (0-23, i.e. :00) pre-0.1.2 state is read through here."""
        v = self._get("auto_minutes", None)
        if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 1439:
            return int(v)
        h = self._get("auto_hour", None)  # legacy state key
        if isinstance(h, int) and not isinstance(h, bool) and 0 <= h <= 23:
            return int(h) * 60
        return None

    @property
    def auto_hour(self) -> int | None:
        """Legacy accessor: the hour part of ``auto_minutes`` (or None)."""
        m = self.auto_minutes
        return None if m is None else m // 60

    def since_str(self) -> str:
        return _human_since(self._get("since"))

    def _set_active(self, on: bool, source: str = "", **extra) -> None:
        with self._lock:
            self._set("active", on)
            if on:
                self._set("since", time.time())
            for k, v in extra.items():
                self._set(k, v)
        if source:
            self._broadcast_state(source)

    def _broadcast_state(self, source: str) -> None:
        """Fan the new state out to connected Desktop clients (v0.6.0).

        Every real state transition (chat command, palette/button, auto-off
        timer, boot catch-up) goes through ``_set_active``, so this one hook
        covers all of them and the desktop half never double-fires. The
        payload is a plain dict (the wire contract: ``plugin.gaming-mode.
        state_changed`` → ``{active, source, paused, models}``); the renderer
        shows one toast per transition and refreshes its chip.

        Fire-and-forget and hermes-independent at import time (late import):
        an old Hermes without ``plugin_events``, a missing gateway or a wedged
        peer must never break the mode itself — the chat surfaces never depend
        on the broadcast."""
        try:
            from hermes_cli.plugin_events import broadcast_plugin_event
            broadcast_plugin_event(
                "gaming-mode",
                "state_changed",
                {
                    "active": bool(self._get("active")),
                    "source": source,
                    "paused": len(self.paused_sessions),
                    "models": list(self._get("models") or []),
                },
            )
        except Exception:
            log.debug("gaming-mode: desktop state broadcast skipped",
                      exc_info=True)

    @staticmethod
    def _fmt_mm(minutes: int) -> str:
        """Minutes-of-day (0-1439) as ``HH:MM``."""
        return f"{int(minutes) // 60:02d}:{int(minutes) % 60:02d}"

    @staticmethod
    def _parse_time_arg(tok: str):
        """Parse an auto-off argument: ``HH`` (0-23, legacy) or ``HH:MM``.
        Returns ``(hour, minute)`` or ``None`` when unparseable/invalid."""
        m = TIME_RE.fullmatch(tok)
        if m:
            h, mm = int(m.group(1)), int(m.group(2))
            if 0 <= h <= 23 and 0 <= mm <= 59:
                return h, mm
            return None
        if HOUR_RE.fullmatch(tok) and int(tok) <= 23:
            return int(tok), 0
        return None

    # ---------------- runtime ----------------
    def _info(self):
        return server.server_info(self._info_path)

    # ---------------- operations ----------------
    def op_on(self, kwargs=None, caller_agent=None) -> dict:
        if self.active:
            return {"success": True, "message": i18n.t("on_already", since=self.since_str()),
                    "state": self._status()}
        info = self._info()
        if not info:
            return {"success": False, "error": i18n.t("on_no_runtime")}
        try:
            models = server.list_models(info)
            ids = [m["id"] for m in models if m.get("id")]
        except server.RouterError as e:
            return {"success": False, "error": i18n.t("on_server_error", error=e)}
        if not ids:
            return {"success": False, "error": i18n.t("no_models")}
        loaded_ids = [i for i in ids
                      if (next((m["status"] for m in models if m.get("id") == i), None) or {}).get("value")
                      in (*server.RESIDENT, "sleeping")]
        self._set("models", ids)
        # Hermes 1.0.0: stop the caller's running local-model turn *before*
        # unloading, so the unload can never land mid-turn (which used to make
        # the next model call reload the model immediately). Command path:
        # ``kwargs`` carries the caller's session context; tool path:
        # ``caller_agent`` is the agent invoking the tool (its own turn).
        stop_note = None
        if kwargs is not None:
            stop_note = self._interrupt_session(kwargs)
            if stop_note and isinstance(kwargs.get("session_key"), str):
                self._record_paused(kwargs["session_key"], kwargs.get("session_id"))
        elif caller_agent is not None:
            stop_note = self._interrupt_agent(caller_agent)
        # v0.4.0: stop the OTHER chats running on the local model too, so one
        # ``on`` pauses the whole local workload; each stopped session is
        # recorded and auto-resumes on ``off``.
        exclude_keys = set()
        exclude_ids = set()
        if isinstance(kwargs, dict):
            k = kwargs.get("session_key")
            if isinstance(k, str) and k.strip():
                exclude_keys.add(k.strip())
            sid = kwargs.get("session_id")
            if isinstance(sid, str) and sid.strip():
                exclude_ids.add(sid.strip())
        stopped_others = self._stop_all_local_turns(exclude_keys, exclude_ids)
        if loaded_ids:
            self._set_active(True, source="on", unloaded=False, note="")
            self._background(self._ensure_unloaded, "gaming-mode-unload")
            message = i18n.t("on_ok", models=", ".join(ids))
        else:
            self._set_active(True, source="on", unloaded=True, note="")
            message = i18n.t("on_ok_already_unloaded", models=", ".join(ids))
        if stopped_others:
            if len(stopped_others) == 1:
                paused_msg = i18n.t("on_paused_one", chat=stopped_others[0])
            else:
                paused_msg = i18n.t("on_paused_many", n=len(stopped_others),
                                    chats=", ".join(stopped_others))
            message = paused_msg + "\n" + message
        if stop_note:
            message = stop_note + "\n" + message
        return {"success": True, "message": message, "state": self._status()}

    def op_off(self) -> dict:
        if not self.active:
            return {"success": True, "message": i18n.t("off_already")}
        paused = self.paused_sessions
        self._set_active(False, source="off", unloaded=False, note="")
        self._clear_paused()
        message = i18n.t("off_ok")
        # v0.3.1: auto-resume the work the plugin paused (injected "continue"
        # per paused session). Never fatal: a resume problem only degrades to
        # the manual-resume messaging below.
        resumed, skipped, denied = self._resume_paused(paused, source="off")
        if resumed:
            message += "\n" + i18n.t("off_resumed", n=len(resumed), chats=", ".join(resumed))
        if skipped:
            message += "\n" + i18n.t("off_resumed_manual", chats=", ".join(skipped))
        if denied:
            message += "\n" + i18n.t("off_resume_denied", chats=", ".join(denied))
        return {"success": True, "message": message}

    # ---------------- auto-resume of paused work (v0.3.1) ----------------
    def _session_running(self, entry: dict) -> bool:
        """True when the session already has a turn running (the user already
        resumed it by hand). Conservative: a pending (starting) turn keyed on
        the session counts; the pending sentinel of *another* session does
        not. Without a visible gateway runner (tests, a bare CLI) the answer
        is ``False`` — the injection then proceeds and, worst case, produces
        one harmless "nothing to resume" turn."""
        items = self._running_items()
        if items is None:
            return False
        key = entry.get("key")
        sid = entry.get("id")
        try:
            from gateway.run import _AGENT_PENDING_SENTINEL
        except Exception:
            _AGENT_PENDING_SENTINEL = None
        for k, agent in items:
            if agent is None:
                continue
            if k == key:  # includes this session's pending sentinel
                return True
            if sid and agent is not _AGENT_PENDING_SENTINEL \
                    and getattr(agent, "session_id", None) == sid:
                return True
        return False

    def _resume_paused(self, paused: list, source: str = "off"):
        """Inject a "continue" user message into each paused session so the
        work resumes automatically once gaming mode ends (v0.3.1).

        Returns ``(resumed, skipped, denied)`` — lists of session keys:
        *resumed* = the host accepted the injection (the work now resumes,
        the model reloads lazily on first request); *skipped* = the session
        already had a turn running (resumed by hand); *denied* = the host
        rejected the injection (e.g. ``allow_gateway_injection`` not set) —
        those chats need a manual message. Never raises: a resume problem
        must not break ``off``."""
        resumed, skipped, denied = [], [], []
        if not paused:
            return resumed, skipped, denied
        if self._ctx is None:
            return resumed, skipped, [e["key"] for e in paused]
        for entry in paused:
            key = entry["key"]
            try:
                if self._session_running(entry):
                    skipped.append(key)
                    continue
                ok = bool(self._ctx.inject_message(
                    i18n.t("resume_prompt"), session_key=key))
            except Exception:
                log.exception("gaming-mode: auto-resume (%s) injection crashed "
                              "for %s", source, key)
                ok = False
            if ok:
                resumed.append(key)
                log.info("gaming-mode: auto-resume (%s): %s", source, key)
            else:
                denied.append(key)
                log.warning("gaming-mode: auto-resume (%s): injection rejected "
                            "for %s (plugins.entries.gaming-mode."
                            "allow_gateway_injection set?)", source, key)
        return resumed, skipped, denied

    def _resume_paused_background(self, source: str) -> None:
        """Auto-off path (timer / boot catch-up): resume the paused work in a
        background thread after a short settle — the boot catch-up fires at
        plugin load, before inbound is ready. One retry for rejected
        injections. The paused list is captured and cleared up front so a
        re-entry cannot double-inject; ``_resume_paused`` skips sessions that
        resumed in the meantime.
        """
        paused = self.paused_sessions
        if not paused:
            return
        self._clear_paused()
        wait_s = RESUME_BOOT_WAIT_S if source == "catchup" else RESUME_TIMER_WAIT_S

        def _deliver():
            if wait_s:
                time.sleep(wait_s)
            resumed, skipped, denied = self._resume_paused(paused, source=source)
            if denied:
                time.sleep(RESUME_RETRY_WAIT_S)
                retried, _sk2, denied2 = self._resume_paused(
                    [e for e in paused if e["key"] in set(denied)], source=source)
                log.info("gaming-mode: auto-resume (%s): retry resumed %d, "
                         "still denied %d", source, len(retried), len(denied2))
            log.info("gaming-mode: auto-resume (%s): %d resumed, %d skipped, "
                     "%d denied", source, len(resumed), len(skipped), len(denied))

        self._background(_deliver, f"gaming-mode-resume-{source}")

    def op_status(self) -> dict:
        return {"success": True, "message": i18n.t("status_header"), "state": self._status()}

    def op_auto(self, hour: int | None = None, minute: int | None = None,
                disable: bool = False) -> dict:
        if disable:
            self._set("auto_minutes", None)
            self._set("auto_hour", None)  # clear the legacy key
            # the timer loop re-checks the schedule every cycle and exits on its own
            return {"success": True, "message": i18n.t("auto_disabled")}
        if hour is not None or minute is not None:
            try:
                h = int(hour) if hour is not None else 0
                m = int(minute) if minute is not None else 0
            except (TypeError, ValueError):
                return {"success": False, "error": i18n.t("auto_bad_time")}
            if not (0 <= h <= 23 and 0 <= m <= 59):
                return {"success": False, "error": i18n.t("auto_bad_time")}
            minutes = h * 60 + m
            self._set("auto_minutes", minutes)
            self._set("auto_hour", None)  # drop the legacy key
            self._start_timer()
            return {"success": True, "message": i18n.t("auto_set", time=self._fmt_mm(minutes))}
        value = "off" if self.auto_minutes is None else f"{self._fmt_mm(self.auto_minutes)} daily"
        return {"success": True, "message": i18n.t("auto_status", value=value)}

    def _status(self) -> dict:
        st = {
            "active": self.active,
            "since": self.since_str(),
            "unloaded": self.unloaded,
            "models": {},
            "auto_off": "off" if self.auto_minutes is None else self._fmt_mm(self.auto_minutes),
            "note": self._get("note", "") or "",
        }
        paused = self.paused_sessions
        if paused:
            st["paused_work"] = [e["key"] for e in paused]
        info = self._info()
        if not info:
            st["server"] = {"present": False}
        else:
            st["server"] = {"present": True, "pid_alive": server.server_alive(info)}
            try:
                st["models"] = server.models_by_status(info)
            except server.RouterError:
                st["server"]["reachable"] = False
        st["memory"] = vram.report()
        return st

    # ---------------- pre_llm_call hook ----------------
    def hook_pre_llm_call(self, **kw):
        """Block turns that would reach the local runtime while gaming mode is ON.

        Only calls whose model matches a model listed by the local runtime are
        blocked; other models (e.g. a cloud provider) pass through untouched.
        Fails open on any internal error: worst case the model reloads, which
        the user can fix with ``/gaming off`` — never a lockout.
        """
        try:
            if not self.active:
                return None
            models = self.models
            if not models:
                return None
            model = str(kw.get("model") or "").strip()
            if model and model.lower() not in {m.lower() for m in models}:
                return None
            return {"action": "block", "message": i18n.t("block")}
        except Exception:
            return None

    # ---------------- background work ----------------
    def _background(self, fn, name: str) -> None:
        if self._spawn is not None:
            try:
                self._spawn(fn, name)
                return
            except Exception:
                log.exception("gaming-mode: custom spawn failed; falling back to a thread")
        t = threading.Thread(target=fn, name=name, daemon=True)
        t.start()

    def _ensure_unloaded(self) -> None:
        """Wait for in-flight work to drain, unload the model(s), verify VRAM freed."""
        try:
            deadline = time.time() + UNLOAD_WAIT_S
            while self.active:
                info = self._info()
                if not info or not server.server_alive(info):
                    break
                try:
                    busy = server.is_busy(info, self.models)
                except Exception:
                    busy = False
                if not busy:
                    # The runtime busy flag is idle while a turn executes
                    # tools; a local-model turn still running would reload the
                    # model the moment it is unloaded. Wait for those too.
                    busy = self._local_turn_running()
                if not busy:
                    break
                if time.time() > deadline:
                    break
                time.sleep(BUSY_POLL_S)

            info = self._info()
            if not info or not server.server_alive(info):
                self._set("unloaded", True)
                self._set("note", "runtime is no longer running; nothing to unload")
                return
            if not self.active:  # user turned gaming mode off while we were waiting
                return

            ids = self.models
            failures = []
            for mid in ids:
                try:
                    server.unload(info, mid)
                except server.RouterError as e:
                    failures.append(f"{mid}: {e}")

            confirmed = True
            end = time.time() + UNLOAD_VERIFY_S
            while time.time() < end:
                try:
                    statuses = server.models_by_status(info)
                    if all(statuses.get(i) not in (*server.RESIDENT, "sleeping") for i in ids):
                        break
                except server.RouterError:
                    break  # runtime gone == freed
                time.sleep(2)
            else:
                confirmed = False

            self._set("unloaded", confirmed and not failures)
            if failures or not confirmed:
                self._set("note", "; ".join(failures)
                          if failures else f"unload not confirmed within {UNLOAD_VERIFY_S}s")
        except Exception as e:
            log.exception("gaming-mode: ensure_unloaded failed")
            self._set("note", f"unload problem: {e}")

    # ---------------- in-flight turn stopping (Hermes 1.0.0) ----------------
    def _running_items(self) -> "list | None":
        """Live ``(key, agent)`` pairs for sessions with a running turn
        (incl. pending sentinels), or ``None`` when no in-process gateway is
        visible (unit tests, a bare CLI) or no usable runner API exists.

        Prefers the current runner API (``_running_agent_items()``) and falls
        back to the legacy ``_running_agents`` dict on older Hermes builds.
        On the refactored 1.0.0 runner that attribute is a dict-*like*
        ``SessionFieldView`` (not a ``dict``), so an ``isinstance(dict)``
        check alone silently no-ops — that is what killed the in-flight stop
        in v0.3.0 (fixed v0.3.2).
        """
        runner = _gateway_runner()
        if runner is None:
            return None
        try:
            items = runner._running_agent_items()
            if isinstance(items, list):
                return items
        except Exception:
            pass
        agents = getattr(runner, "_running_agents", None)
        if isinstance(agents, dict):
            return list(agents.items())
        return None

    def _interrupt_session(self, kwargs: dict) -> "str | None":
        """Stop the caller's running *local-model* turn with the same hard
        interrupt the Stop button uses (``agent.interrupt_compat``): paused,
        not lost — the context stays and the next message in the chat resumes
        it. Cloud-model turns are left alone (no VRAM at stake).

        Returns the i18n stop note when a turn was stopped, the failure note
        when a local-model turn was found but could not be interrupted (the
        unload then simply waits it out), or ``None`` when nothing had to
        stop (no running turn, no in-process gateway, or the turn is a
        cloud-model one).
        """
        if not isinstance(kwargs, dict):
            return None
        _KEY = "session_key"
        session_key = kwargs.get(_KEY)
        if not isinstance(session_key, str) or not session_key.strip():
            session_key = None
        session_id = kwargs.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            session_id = None
        if not session_key and not session_id:
            return None

        items = self._running_items()
        if items is None:
            return None
        try:
            from gateway.run import _AGENT_PENDING_SENTINEL
        except Exception:
            _AGENT_PENDING_SENTINEL = None

        # The session map may key the running agent by the plain session key
        # or by the detached "running" key; the exact format is an internal
        # detail, so also scan for the caller's session id.
        by_key = {key: agent for key, agent in items}
        candidates: "list[str]" = []
        if session_id:
            for key, agent in items:
                if getattr(agent, "session_id", None) == session_id:
                    candidates.append(key)
        if session_key not in candidates:
            candidates.append(session_key)
        candidates = list(dict.fromkeys(candidates))

        local = {m.lower() for m in self.models}
        deadline = time.time() + INTERRUPT_WAIT_S
        for candidate in candidates:
            agent = by_key.get(candidate)
            if agent is None:
                continue
            if agent is _AGENT_PENDING_SENTINEL:
                # Turn claimed but not adopted yet: give it a few seconds to
                # adopt so the interrupt lands on the real agent.
                while time.time() < deadline:
                    time.sleep(INTERRUPT_POLL_S)
                    agent = {k: a for k, a in (self._running_items() or [])}.get(candidate)
                    if agent is None or agent is not _AGENT_PENDING_SENTINEL:
                        break
                if agent is None or agent is _AGENT_PENDING_SENTINEL:
                    # Still starting: _local_turn_running keeps the model
                    # loaded until the turn ends; the veto blocks the next one.
                    continue
            m = getattr(agent, "model", None)
            if not (isinstance(m, str) and m.lower() in local):
                continue  # not a local-model turn: no VRAM at stake
            try:
                from agent.interrupt_compat import request_hard_interrupt
                # the message becomes the user-visible stop banner;
                # tool_reason tags tool-visible cancellation output
                if request_hard_interrupt(agent, i18n.t("turn_stopped"),
                                          tool_reason="gaming-mode"):
                    log.info("gaming-mode: stopped running turn %s (model %s)",
                             candidate, m)
                    return i18n.t("turn_stopped")
            except Exception:
                log.exception("gaming-mode: interrupt of %s failed", candidate)
            return i18n.t("turn_stop_failed")
        return None

    def _interrupt_agent(self, agent) -> "str | None":
        """Tool path: the calling agent stops its own turn — it invoked the
        tool, so stopping it is the requested behavior (the hard interrupt
        lands right after the tool result is recorded). Only local-model
        turns are stopped; see :meth:`_interrupt_session` for the contract."""
        if agent is None:
            return None
        m = getattr(agent, "model", None)
        if not (isinstance(m, str) and m.lower() in {x.lower() for x in self.models}):
            return None
        try:
            from agent.interrupt_compat import request_hard_interrupt
            if request_hard_interrupt(agent, i18n.t("turn_stopped"),
                                      tool_reason="gaming-mode"):
                log.info("gaming-mode: stop requested for the calling agent "
                         "(model %s)", m)
                return i18n.t("turn_stopped")
        except Exception:
            log.exception("gaming-mode: interrupt of the calling agent failed")
        return i18n.t("turn_stop_failed")

    def _stop_all_local_turns(self, exclude_keys: set,
                              exclude_ids: set) -> "list[str]":
        """v0.4.0: stop every running local-model turn *other* than the
        caller's session (identified by the keys/ids in ``exclude_*`` — the
        caller was already handled by :meth:`_interrupt_session`). Each
        stopped session is recorded in ``stopped_sessions`` so ``off``
        auto-resumes it — one ``on`` pauses the whole local workload.
        Cloud-model turns and pending (starting) turns are left alone: the
        unload's busy-wait bounds them out. Never fatal: a missing runner
        (tests, a bare CLI) or any error returns whatever could be stopped.

        Returns the session keys of the sessions that were stopped.
        """
        stopped = []
        items = self._running_items()
        if not items:
            return stopped
        try:
            from gateway.run import _AGENT_PENDING_SENTINEL
        except Exception:
            _AGENT_PENDING_SENTINEL = None
        local = {m.lower() for m in self.models}
        turn_stopped = i18n.t("turn_stopped")
        try:
            for key, agent in items:
                if not isinstance(key, str) or not key.strip():
                    continue
                if key.strip() in exclude_keys:
                    continue
                if agent is None or agent is _AGENT_PENDING_SENTINEL:
                    continue  # starting turn: the busy-wait lets it run out
                sid = getattr(agent, "session_id", None)
                if isinstance(sid, str) and sid.strip() in exclude_ids:
                    continue  # the caller's own turn under a detached key
                m = getattr(agent, "model", None)
                if not (isinstance(m, str) and m.lower() in local):
                    continue  # cloud-model turn: no VRAM at stake
                if self._interrupt_agent(agent) == turn_stopped:
                    stopped.append(key.strip())
                    self._record_paused(key.strip(), sid)
        except Exception:
            log.exception("gaming-mode: stop-all-local failed; %d stopped so far",
                          len(stopped))
        return stopped

    def _local_turn_running(self) -> bool:
        """True while any gateway session has a running (or starting) turn
        whose agent targets a router model. The router busy flag alone cannot
        see this: it is idle while the turn executes tools, and unloading in
        that window makes the next model call reload the model. The check is
        conservative — a starting (pending) turn counts because its model is
        not known yet; the UNLOAD_WAIT_S deadline bounds the wait."""
        runner = _gateway_runner()
        if runner is None:
            return False
        items = self._running_items()
        if items is None:
            return False
        try:
            from gateway.run import _AGENT_PENDING_SENTINEL
        except Exception:
            _AGENT_PENDING_SENTINEL = None
        local = {m.lower() for m in self.models}
        for _key, agent in items:
            if agent is None:
                continue
            if agent is _AGENT_PENDING_SENTINEL:
                return True
            m = getattr(agent, "model", None)
            if isinstance(m, str) and m.lower() in local:
                return True
        return False

    # ---------------- daily auto-off ----------------
    def _start_timer(self) -> None:
        if self._timer_thread is not None and self._timer_thread.is_alive():
            return
        self._timer_thread = threading.Thread(
            target=self._auto_off_loop, name="gaming-mode-autooff", daemon=True)
        self._timer_thread.start()
        log.info("gaming-mode: auto-off timer armed (schedule %s)",
                 "off" if self.auto_minutes is None else self._fmt_mm(self.auto_minutes))

    def _auto_off_loop(self) -> None:
        # Idempotent: while the mode is ON the deadline is derived from ``since``
        # (when it was turned ON), never from the drifting ``now`` — so a sleep/
        # wake, a clock slip or a restart can never skip the tick. It is
        # re-derived on *every* tick (not once per wait), so a schedule change or
        # a re-``on`` while the loop waits is picked up on the next tick instead
        # of sleeping toward a stale deadline. The sleep is capped at the time
        # left, so the fire lands within one tick of the deadline.
        while True:
            if self.auto_minutes is None:
                return
            if not self.active:
                time.sleep(15)  # wait until (re)turned on
                continue
            target = self._session_deadline()
            if target is None:
                return
            now = dt.datetime.now()
            if now >= target:
                self._set_active(False, source="auto_off", unloaded=False,
                                 note="auto-off")
                log.warning("gaming-mode: daily auto-off fired (deadline %s)",
                            target.strftime("%H:%M"))
                self._resume_paused_background("timer")
                continue
            time.sleep(min(TIMER_TICK_S, max(1.0, (target - now).total_seconds())))

    def _session_deadline(self) -> "dt.datetime | None":
        """First auto-off strictly after the mode was turned ON (``since``); falls
        back to ``now`` when there is no ``since``. ``None`` when no auto-off is
        set. Derived from ``since`` (not ``now``) so the deadline is stable for the
        whole ON session and the loop can re-check it idempotently."""
        minutes = self.auto_minutes
        if minutes is None:
            return None
        since = self._get("since")
        try:
            after = (dt.datetime.fromtimestamp(float(since))
                     if since is not None else dt.datetime.now())
        except (OverflowError, OSError, ValueError, TypeError):
            after = dt.datetime.now()
        return self._next_off_after(after)

    def _next_off_after(self, after: "dt.datetime") -> "dt.datetime | None":
        """First auto-off occurrence (local time) strictly after ``after``;
        ``None`` when no auto-off is set. Shared by the daily loop and the boot
        catch-up so both always agree on *which* deadline is next."""
        minutes = self.auto_minutes
        if minutes is None:
            return None
        target = after.replace(
            hour=minutes // 60, minute=minutes % 60, second=0, microsecond=0)
        if target <= after:
            target += dt.timedelta(days=1)
        return target

    # ---------------- lifecycle ----------------
    def recover_on_load(self) -> None:
        """Run at plugin (re)start: re-arm the auto-off timer and, if gaming mode
        was ON, make sure the model really leaves VRAM (e.g. after a gateway
        restart that would otherwise re-load it).

        Boot catch-up: if gaming mode was ON and the auto-off deadline that
        followed the ``on`` has already elapsed (e.g. the PC was off through
        it), fire the auto-off now instead of waiting a whole more day. The
        catch-up runs *before* the timer is armed so it always wins the race and
        sets its own note; the armed loop then idles until the mode is on again."""
        try:
            # v0.4.0: the v0.1.4 auto-off notification is gone — drop its
            # legacy state so the store stays clean
            self._set("notify_session_key", None)
            self._set("notify_platform", None)
            if self.active:
                if self._catchup_auto_off():
                    self._start_timer()  # re-arm for future sessions; idles now
                    return
            if self.auto_minutes is not None:
                self._start_timer()
            if self.active:
                self._set("note", i18n.t("recovered"))
                self._background(self._ensure_unloaded, "gaming-mode-recovery")
        except Exception:
            log.exception("gaming-mode: recovery failed")

    def _catchup_auto_off(self) -> bool:
        """If the auto-off scheduled after the ``on`` has already elapsed, turn
        gaming mode off now. Returns True when it fired. Fail-safe: any doubt
        leaves the mode untouched."""
        since = self._get("since")
        if since is None or self.auto_minutes is None:
            return False
        try:
            sched = self._next_off_after(dt.datetime.fromtimestamp(float(since)))
        except (OverflowError, OSError, ValueError, TypeError):
            return False
        if sched is not None and dt.datetime.now() >= sched:
            self._set_active(False, source="auto_off_catchup",
                             unloaded=False, note=i18n.t("auto_off_catchup"))
            log.warning("gaming-mode: boot catch-up fired (auto-off already elapsed)")
            self._resume_paused_background("catchup")
            return True
        return False

    # ---------------- adapters (tool / slash command) ----------------
    def _run(self, cmd: str, hour: int | None = None, minute: int | None = None,
             disable: bool = False, on_kwargs: dict | None = None,
             on_agent=None) -> dict:
        try:
            if cmd == "on":
                # ``on_kwargs`` (command path): the caller's session context,
                # used to stop its running local-model turn before unloading
                # (Hermes 1.0.0). ``on_agent`` (tool path): the calling agent.
                return self.op_on(kwargs=on_kwargs, caller_agent=on_agent)
            if cmd == "off":
                return self.op_off()
            if cmd == "status":
                return self.op_status()
            if cmd == "auto":
                return self.op_auto(hour=hour, minute=minute, disable=disable)
            return {"success": False, "error": i18n.t("cmd_bad", help=i18n.t("cmd_help"))}
        except Exception as e:
            log.exception("gaming-mode: op %r failed", cmd)
            return {"success": False, "error": f"internal error: {e}"}

    def handle_tool(self, args: dict, **kwargs) -> str:
        """Agent-facing tool handler; returns a JSON string."""
        args = args or {}
        cmd = str(args.get("command") or "status")
        hour = args.get("hour")
        minute = args.get("minute")
        if hour is not None:
            try:
                hour = int(hour)
            except (TypeError, ValueError):
                return json.dumps({"success": False, "error": "hour must be an integer 0-23"})
        if minute is not None:
            try:
                minute = int(minute)
            except (TypeError, ValueError):
                return json.dumps({"success": False, "error": "minute must be an integer 0-59"})
        if cmd == "auto":
            if hour is not None and not 0 <= hour <= 23:
                return json.dumps({"success": False, "error": "hour must be between 0 and 23"})
            if minute is not None and not 0 <= minute <= 59:
                return json.dumps({"success": False, "error": "minute must be between 0 and 59"})
        # Tool path: the dispatch kwargs carry the caller's session id, which
        # _interrupt_session uses to find (and stop) the calling agent's own
        # running local-model turn, if any.
        return json.dumps(self._run(cmd, hour=hour, minute=minute,
                                    on_kwargs=kwargs or None))

    def handle_command(self, raw_args: str, **kwargs) -> str:
        """Slash-command handler (``/gaming ...``); no LLM involved, so it works
        even while gaming mode is blocking every model turn."""
        parts = (raw_args or "").strip().split()
        if not parts or parts[0].lower() in ("help", "?"):
            return i18n.t("cmd_help")
        cmd = parts[0].lower()
        if cmd in ("on", "off", "status"):
            res = self._run(cmd, on_kwargs=kwargs)
        elif cmd == "auto":
            if len(parts) >= 2 and parts[1] == "off":
                res = self._run("auto", disable=True)
            elif len(parts) >= 2:
                parsed = self._parse_time_arg(parts[1])
                if parsed is None:
                    return i18n.t("cmd_bad", help=i18n.t("cmd_help"))
                res = self._run("auto", hour=parsed[0], minute=parsed[1])
            else:
                res = self._run("auto")
        else:
            return i18n.t("cmd_bad", help=i18n.t("cmd_help"))
        return self._command_text(res)

    def _command_text(self, res: dict) -> str:
        if not res.get("success"):
            return "\u2717 " + res.get("error", "failed")
        lines = [res["message"]]
        if res.get("state"):
            lines.append(self._format_status(res["state"]))
        return "\n".join(lines)

    @staticmethod
    def _format_status(st: dict) -> str:
        models = ", ".join(f"{m} ({s})" for m, s in (st.get("models") or {}).items()) or "n/a"
        mem = st.get("memory") or {}
        bits = []
        gpu, ram = mem.get("gpu"), mem.get("ram")
        if gpu:
            bits.append(f"GPU {gpu['used_mb']}/{gpu['total_mb']} MB ({gpu.get('name')})")
        if ram:
            bits.append(f"RAM available {ram['available']} of {ram['total']}")
        server = st.get("server") or {}
        srv = "server down" if not server.get("present") else (
            "server ok" if server.get("pid_alive") else "server gone")
        paused = st.get("paused_work")
        if paused:
            if len(paused) == 1:
                paused_part = i18n.t("paused_work_line", chat=paused[0])
            else:
                paused_part = i18n.t("paused_work_count", n=len(paused),
                                     chats=", ".join(paused))
        else:
            paused_part = ""
        return (f"mode: {'ON' if st['active'] else 'off'} | unloaded: {st['unloaded']} | "
                f"since: {st['since']} | auto-off: {st['auto_off']} | {srv} | "
                f"models: {models} | " + (", ".join(bits) if bits else "memory: n/a")
                + (f" | note: {st['note']}" if st.get("note") else "")
                + (f" | {paused_part}" if paused_part else ""))
