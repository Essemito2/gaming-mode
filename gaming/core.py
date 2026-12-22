"""Core controller for gaming-mode.

Deliberately free of Hermes imports: it talks to a small ``state`` interface
(anything with ``get(key, default)`` / ``set(key, value)``) and to the runtime
(Strata engine or llama.cpp router) via :mod:`gaming.server`, so the whole
behaviour is unit-testable with a fake state and a stub HTTP server.
``register()`` in the plugin package wires in Hermes' real objects.

Semantics
---------
* ``on``    -> block new model turns immediately (``pre_llm_call`` veto),
               wait for the runtime's own busy flag to go idle, unload the
               model(s) so the VRAM is actually freed, and confirm the unload.
* ``off``   -> unblock. Conversation state lives on disk, so open sessions
               continue on their next message; the Strata engine / llama.cpp
               router reloads the model lazily on the first request (native
               runtime behaviour, nothing is injected into any chat).
* ``status``-> live snapshot (mode, model statuses, memory, auto-off).
* ``auto``  -> daily auto-off at HH:MM local time, kept in plugin state and
               re-armed on every gateway start (no systemd/cron dependency).

No turn is ever interrupted
---------------------------
``on`` blocks *new* turns and waits for the runtime's own busy flag (Strata
``/status``, the router's ``/slots``/``/metrics``) before unloading; a turn
already in flight finishes on its own. The wait has no deadline: unloading
under running work would just be undone by its next model call (the model
comes straight back and the VRAM stays taken), so the worker keeps waiting
and surfaces the progress in the status note instead. The plugin
deliberately reads nothing from the gateway's internals - no session map, no
agent interrupt, no message injection - so it can never stop, pause or
resume another session's work (catalog review, 2026-12). A public
turn-control API (NousResearch/hermes-agent#169921) would allow precise
drain detection in a future release.
"""
from __future__ import annotations

import datetime as dt
import functools
import json
import logging
import re
import threading
import time

from . import i18n, server, vram

log = logging.getLogger("gaming_mode")

BUSY_POLL_S = 3          # while waiting for in-flight work to drain
UNLOAD_NOTE_EVERY_S = 15 # min seconds between "waiting for work" note refreshes
UNLOAD_VERIFY_S = 90     # max wait to confirm the model left VRAM
TIMER_TICK_S = 15      # auto-off loop re-check interval (max sleep per iteration)
HOUR_RE = re.compile(r"^(0|[1-9]|[12]\d|3[01])$")
TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")  # HH:MM (validated numerically below)

def _fmt_elapsed(seconds: float) -> str:
    """Human waiting time for status notes ('45s', '3m 20s')."""
    s = int(seconds)
    return f"{s}s" if s < 60 else f"{s // 60}m {s % 60}s"


def _vram_used_mb():
    """Best-effort dedicated-VRAM usage in MB; ``None`` when no probe works."""
    try:
        gpu = vram.report().get("gpu") or {}
        used = gpu.get("used_mb")
        return int(used) if isinstance(used, int) else None
    except Exception:
        return None


def _vram_delta(before) -> str:
    """'14336 MB -> 512 MB' when both probes work, else 'n/a'."""
    after = _vram_used_mb()
    if before is None or after is None:
        return "n/a"
    return f"{before} MB -> {after} MB"


def _unload_error(e) -> str:
    """Friendlier wording for the errors users actually see in the note.

    A 409 means the engine went busy again between the idle check and the
    unload POST — a new request reloaded it. The raw "HTTP 409 for
    POST /unload?wait=60" only confused (field report, 2026-12-16).
    """
    if getattr(e, "code", None) == 409:
        return ("runtime busy again — a new request reloaded it while the "
                "unload was being sent; turn gaming mode on again once the "
                "current work finishes")
    return str(e)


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


class GamingMode:
    def __init__(self, state, spawn=None, server_info_path=None):
        """
        :param state: object with ``get(key, default)`` / ``set(key, value)``
                      (Hermes' ``ctx.state`` satisfies this; tests use a dict wrapper).
        :param spawn: optional ``fn(thread_target, name)`` for background work;
                      defaults to a daemon thread.
        :param server_info_path: override path of the llama.cpp router's
                      ``server.json`` (tests point this at a fixture). Strata
                      engines are detected from the AppImage state dir and the
                      terminal state dir (``HERMES_GAMING_STRATA_DIR`` /
                      ``HERMES_GAMING_STRATA_STATE_DIR`` override - tests use them).
        """
        self._st = state
        self._spawn = spawn
        self._info_path = server_info_path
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
        state_changed`` → ``{active, source, models}``); the renderer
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
    def _info(self, api_key: str | None = None):
        return server.server_info(self._info_path, api_key)

    # ---------------- operations ----------------
    def op_on(self) -> dict:
        if self.active:
            return {"success": True, "message": i18n.t("on_already", since=self.since_str()),
                    "state": self._status()}
        # Resolve the engine key HERE — in the command/dashboard request
        # context, where the active profile's secret scope is bound (catalog
        # review, 2026-12-22) — and hand the value to the background unload
        # worker: the worker must never re-resolve the key itself, because a
        # background thread has no profile scope of its own.
        api_key = server.strata_api_key()
        info = self._info(api_key)
        if not info:
            return {"success": False, "error": i18n.t("on_no_runtime")}
        try:
            models = server.list_models(info)
            ids = [m["id"] for m in models if m.get("id")]
        except server.RouterError as e:
            return {"success": False, "error": i18n.t("on_server_error", error=e)}
        if not ids:
            return {"success": False, "error": i18n.t("no_models")}
        # Image-only listings are a feature flag, not residency (Strata marks
        # its image model "loaded" unconditionally — the weights load per
        # request in a separate process): they never gate activation and never
        # ride the unload.
        by_id = {m.get("id"): m for m in models if m.get("id")}
        loaded_ids = [i for i in ids
                      if not server.is_image_model(by_id.get(i))
                      and ((by_id.get(i) or {}).get("status") or {}).get("value")
                      in (*server.RESIDENT, "sleeping")]
        self._set("models", ids)
        # No turn is interrupted and no other session is touched: new turns are
        # vetoed by ``hook_pre_llm_call`` and the unload below waits for the
        # runtime's own busy flag, so any turn already in flight finishes on its
        # own before the model leaves VRAM (catalog review, 2026-12).
        if loaded_ids:
            self._set_active(True, source="on", unloaded=False, note="")
            self._background(functools.partial(self._ensure_unloaded, api_key),
                             "gaming-mode-unload")
            message = i18n.t("on_ok", models=", ".join(ids))
        else:
            self._set_active(True, source="on", unloaded=True, note="")
            message = i18n.t("on_ok_already_unloaded", models=", ".join(ids))
        return {"success": True, "message": message, "state": self._status()}

    def op_off(self) -> dict:
        if not self.active:
            return {"success": True, "message": i18n.t("off_already")}
        self._set_active(False, source="off", unloaded=False, note="")
        # Resume is manual by design: conversation state lives on disk, so each
        # chat simply continues on its next message and the model reloads on the
        # first request. Nothing was interrupted, so there is nothing to resume.
        return {"success": True, "message": i18n.t("off_ok")}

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
        info = self._info()
        if not info:
            st["server"] = {"present": False}
        else:
            st["server"] = {"present": True, "pid_alive": server.server_alive(info)}
            try:
                # image-only listings are "on demand", never resident
                st["models"] = {
                    m["id"]: ("on demand" if server.is_image_model(m)
                              else server.model_status(m))
                    for m in server.list_models(info) if m.get("id")
                }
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

    def _ensure_unloaded(self, api_key: str | None = None) -> None:
        """Wait for running work to finish, then unload the model(s) and verify VRAM freed.

        ``api_key`` is the engine key handed over by the request that turned
        the mode on (catalog review, 2026-12-22): the worker never
        re-resolves the key itself, because a background thread has no
        profile scope bound. ``None`` (the boot catch-up, which has no
        request context) resolves it best-effort here — failing closed to
        keyless when no scope is bound."""
        try:
            # Wait for the runtime's own busy flag to go idle. No deadline:
            # unloading under running work would just be undone by its next
            # model call, so keep waiting and surface the progress in the
            # status note instead (catalog review: never interrupt work).
            waited = 0.0
            last_note = -UNLOAD_NOTE_EVERY_S
            log.info("gaming-mode: unload worker started; waiting for the runtime to go idle")
            while self.active:
                info = self._info(api_key)
                if not info or not server.server_alive(info):
                    break
                try:
                    busy = server.is_busy(info, self.models)
                except Exception:
                    busy = False
                if not busy:
                    break
                if waited - last_note >= UNLOAD_NOTE_EVERY_S:
                    self._set("note", i18n.t("unload_waiting", elapsed=_fmt_elapsed(waited)))
                    last_note = waited
                time.sleep(BUSY_POLL_S)
                waited += BUSY_POLL_S

            if not self.active:  # user turned gaming mode off while we were waiting
                log.info("gaming-mode: gaming mode turned off while waiting; unload skipped")
                self._set("note", "")
                return
            info = self._info(api_key)
            if not info or not server.server_alive(info):
                self._set("unloaded", True)
                self._set("note", i18n.t("unload_runtime_gone"))
                log.info("gaming-mode: runtime is no longer running; nothing to unload")
                return

            before = _vram_used_mb()
            # Strata's /unload is engine-wide (the body carries no model id):
            # one call frees the whole engine, and a second per-model call
            # while a new request reloaded it answered 409 — the field failure
            # of 2026-12-16 ("unload failed ... wait=60" aimed at the image
            # model). Image-only listings are never targets; the router
            # unloads per model, so there every id stays a target.
            targets = server.unload_targets(info, self.models)
            failures = []
            for mid in targets:
                try:
                    server.unload(info, mid)
                    log.info("gaming-mode: unload requested for %s (runtime went idle after %s of waiting)",
                             mid, _fmt_elapsed(waited))
                except server.RouterError as e:
                    failures.append(f"{mid}: {_unload_error(e)}")
                    log.warning("gaming-mode: unload failed for %s: %s", mid, e)

            # verify it actually left VRAM (lazy reload race, see README).
            # Only the unload targets count: an image listing stays "loaded"
            # forever by design and would keep the check unconfirmed.
            confirmed = True
            end = time.time() + UNLOAD_VERIFY_S
            while time.time() < end:
                try:
                    statuses = server.models_by_status(info)
                    if all(statuses.get(i) not in (*server.RESIDENT, "sleeping") for i in targets):
                        break
                except server.RouterError:
                    break  # runtime gone == freed
                time.sleep(2)
            else:
                confirmed = False

            when = time.strftime("%H:%M:%S")
            self._set("unloaded", confirmed and not failures)
            if failures:
                self._set("note", i18n.t("unload_failed", errors="; ".join(failures)))
                log.warning("gaming-mode: unload failed: %s", "; ".join(failures))
            elif not confirmed:
                self._set("note", i18n.t("unload_unconfirmed", time=when, seconds=UNLOAD_VERIFY_S))
                log.warning("gaming-mode: unload sent at %s but the model is still resident after %ss "
                            "- a new request probably reloaded it", when, UNLOAD_VERIFY_S)
            else:
                freed = _vram_delta(before)
                self._set("note", i18n.t("unload_confirmed", time=when, freed=freed))
                log.info("gaming-mode: unload confirmed at %s - VRAM freed: %s", when, freed)
        except Exception as e:
            log.exception("gaming-mode: ensure_unloaded failed")
            self._set("note", f"unload problem: {e}")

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
            return True
        return False

    # ---------------- adapters (tool / slash command) ----------------
    def _run(self, cmd: str, hour: int | None = None, minute: int | None = None,
             disable: bool = False) -> dict:
        try:
            if cmd == "on":
                return self.op_on()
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
        """Agent-facing tool handler; returns a JSON string. Read-only by
        design (catalog review, 2026-12): a model must not be able to block,
        stop or resume sessions - ``on``/``off``/``auto`` are user-only
        (``/gaming`` command, dashboard, desktop app)."""
        cmd = str((args or {}).get("command") or "status").lower()
        if cmd != "status":
            return json.dumps({
                "success": False,
                "error": i18n.t("tool_read_only"),
            })
        return json.dumps(self.op_status())

    def handle_command(self, raw_args: str, **kwargs) -> str:
        """Slash-command handler (``/gaming ...``); no LLM involved, so it works
        even while gaming mode is blocking every model turn."""
        parts = (raw_args or "").strip().split()
        if not parts or parts[0].lower() in ("help", "?"):
            return i18n.t("cmd_help")
        cmd = parts[0].lower()
        if cmd in ("on", "off", "status"):
            res = self._run(cmd)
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
        """One fact per line — the old single pipe-joined line was reported
        unreadable in the field (2026-12-16)."""
        lines = [f"mode: {'ON' if st['active'] else 'off'}"]
        if st["active"]:
            lines.append(f"since: {st['since']} — model unloaded: "
                         f"{'yes' if st['unloaded'] else 'no'}")
        models = st.get("models") or {}
        if models:
            lines.append("models:")
            lines.extend(f"  {m}: {s}" for m, s in models.items())
        else:
            lines.append("models: n/a")
        mem = st.get("memory") or {}
        bits = []
        gpu, ram = mem.get("gpu"), mem.get("ram")
        if gpu:
            bits.append(f"GPU {gpu['used_mb']}/{gpu['total_mb']} MB ({gpu.get('name')})")
        if ram:
            bits.append(f"RAM available {ram['available']} of {ram['total']}")
        lines.append(" | ".join(bits) if bits else "memory: n/a")
        server = st.get("server") or {}
        srv = "server down" if not server.get("present") else (
            "server ok" if server.get("pid_alive") else "server gone")
        lines.append(f"auto-off: {st['auto_off']} | {srv}")
        if st.get("note"):
            lines.append(f"note: {st['note']}")
        return "\n".join(lines)
