"""Core controller for gaming-mode.

Deliberately free of Hermes imports: it talks to a small ``state`` interface
(anything with ``get(key, default)`` / ``set(key, value)``) and to the router
via :mod:`gaming.server`, so the whole behaviour is unit-testable with a fake
state and a stub HTTP server. ``register()`` in the plugin package wires in
Hermes' real objects.

Semantics
---------
* ``on``    -> block new model turns immediately (``pre_llm_call`` veto), wait
               for in-flight work to drain, unload the model(s) so the VRAM is
               actually freed, and confirm the unload.
* ``off``   -> unblock. Conversation state lives on disk, so open sessions
               resume on their next message; the model reloads lazily on the
               first request (native runtime behaviour).
* ``status``-> live snapshot (mode, model statuses, memory, auto-off).
* ``auto``  -> daily auto-off at HH:MM local time, kept in plugin state and
               re-armed on every gateway start (no systemd/cron dependency).

Work pauses at the *turn* boundary: a running multi-step agent loop finishes
its current step and is stopped at the next model call with a clear message.
Nothing is lost; everything resumes after ``off``.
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

# v0.1.4: after an auto-off, the status command is injected into the chat that
# sent /gaming on (slash dispatch: no LLM turn, no model load). Timing knobs.
NOTIFY_STATUS_CMD = "/gaming status"
NOTIFY_TIMER_WAIT_S = 1.0     # timer path: short settle after the fire
NOTIFY_BOOT_WAIT_S = 10.0     # boot catch-up: wait for inbound gateway readiness
NOTIFY_RETRY_WAIT_S = 15.0    # one retry after a rejection (readiness races)

BUSY_POLL_S = 3        # while waiting for in-flight work to drain
UNLOAD_WAIT_S = 300    # max wait before unloading anyway
UNLOAD_VERIFY_S = 90   # max wait to confirm the model left VRAM
TIMER_TICK_S = 15      # auto-off loop re-check interval (max sleep per iteration)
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


class GamingMode:
    def __init__(self, state, spawn=None, server_info_path=None, ctx=None):
        """
        :param state: object with ``get(key, default)`` / ``set(key, value)``
                      (Hermes' ``ctx.state`` satisfies this; tests use a dict wrapper).
        :param spawn: optional ``fn(thread_target, name)`` for background work;
                      defaults to a daemon thread.
        :param server_info_path: override path of the runtime's ``server.json``
                      (tests point this at a fixture).
        :param ctx: the plugin context from ``register()``; lets background
                      threads (auto-off timer, boot catch-up) inject the status
                      command into the chat that sent ``/gaming on`` (v0.1.4).
                      ``None`` in standalone/test use.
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
    def notify_session_key(self) -> str | None:
        """Session key of the chat that sent ``/gaming on`` (v0.1.4): the
        auto-off notification target, or ``None`` when nothing is recorded."""
        v = self._get("notify_session_key", None)
        return v if isinstance(v, str) and v.strip() else None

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

    def _set_active(self, on: bool, **extra) -> None:
        with self._lock:
            self._set("active", on)
            if on:
                self._set("since", time.time())
            for k, v in extra.items():
                self._set(k, v)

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

    # ---------------- router ----------------
    def _info(self):
        return server.server_info(self._info_path)

    # ---------------- operations ----------------
    def op_on(self) -> dict:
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
        if loaded_ids:
            self._set_active(True, unloaded=False, note="")
            self._background(self._ensure_unloaded, "gaming-mode-unload")
            message = i18n.t("on_ok", models=", ".join(ids))
        else:
            self._set_active(True, unloaded=True, note="")
            message = i18n.t("on_ok_already_unloaded", models=", ".join(ids))
        return {"success": True, "message": message, "state": self._status()}

    def op_off(self) -> dict:
        if not self.active:
            return {"success": True, "message": i18n.t("off_already")}
        self._set_active(False, unloaded=False, note="")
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
            st["server"] = {"present": True, "pid_alive": server.pid_alive(info["pid"])}
            try:
                st["models"] = server.models_by_status(info)
            except server.RouterError:
                st["server"]["reachable"] = False
        st["memory"] = vram.report()
        return st

    # ---------------- pre_llm_call hook ----------------
    def hook_pre_llm_call(self, **kw):
        """Block turns that would reach the local router while gaming mode is ON.

        Only calls whose model matches a model staged on the local router are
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
                if not info or not server.pid_alive(info["pid"]):
                    break
                try:
                    busy = server.is_busy(info, self.models)
                except Exception:
                    busy = False
                if not busy:
                    break
                if time.time() > deadline:
                    break
                time.sleep(BUSY_POLL_S)

            info = self._info()
            if not info or not server.pid_alive(info["pid"]):
                self._set("unloaded", True)
                self._set("note", "router is no longer running; nothing to unload")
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
                    break  # router gone == freed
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
                self._set_active(False, unloaded=False, note="auto-off")
                log.warning("gaming-mode: daily auto-off fired (deadline %s)",
                            target.strftime("%H:%M"))
                self._notify_auto_off("timer")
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
            self._set_active(False, unloaded=False, note=i18n.t("auto_off_catchup"))
            log.warning("gaming-mode: boot catch-up fired (auto-off already elapsed)")
            self._notify_auto_off("catchup")
            return True
        return False

    # ---------------- auto-off notification (v0.1.4) ----------------
    def _record_notify_target(self, kwargs: dict) -> None:
        """Persist the session that sent ``/gaming on`` as the auto-off
        notification target. The dispatch passes the same context kwargs on
        every surface (Telegram, Web UI, TUI); a missing key is a no-op."""
        key = kwargs.get("session_key") if isinstance(kwargs, dict) else None
        if not isinstance(key, str) or not key.strip():
            return
        self._set("notify_session_key", key)
        plat = kwargs.get("platform")
        if plat:
            self._set("notify_platform", str(plat))
        log.info("gaming-mode: auto-off notification target -> platform %s", plat or "?")

    def _notify_auto_off(self, source: str) -> None:
        """After an auto-off, inject the status command into the chat that sent
        ``/gaming on``. It is a slash dispatch: no LLM turn, no model load, on
        whatever surface the chat lives on. Never fatal: no registered target
        or a rejected injection is logged, not raised."""
        key = self.notify_session_key
        if not key or self._ctx is None:
            log.info("gaming-mode: auto-off (%s): no chat notification "
                     "(no target registered or no host)", source)
            return
        plat = self._get("notify_platform") or "?"
        # The boot catch-up fires at plugin load, before inbound is ready: give
        # the gateway a moment. The timer path fires in a live gateway: settle
        # only briefly.
        wait_s = NOTIFY_BOOT_WAIT_S if source == "catchup" else NOTIFY_TIMER_WAIT_S

        def _deliver():
            if wait_s:
                time.sleep(wait_s)
            for attempt in (1, 2):
                try:
                    ok = bool(self._ctx.inject_message(
                        NOTIFY_STATUS_CMD, **{"session_key": key}))
                except Exception:
                    log.exception("gaming-mode: auto-off (%s) notification "
                                  "attempt %d crashed", source, attempt)
                    ok = False
                if ok:
                    log.info("gaming-mode: auto-off (%s) status posted "
                             "(platform %s, session %s)", source, plat, key)
                    return
                log.warning("gaming-mode: auto-off (%s) notification attempt %d "
                            "rejected (platform %s, session %s)",
                            source, attempt, plat, key)
                if attempt == 1:
                    time.sleep(NOTIFY_RETRY_WAIT_S)
            log.warning("gaming-mode: auto-off (%s) notification gave up", source)

        self._background(_deliver, f"gaming-mode-notify-{source}")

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
        return json.dumps(self._run(cmd, hour=hour, minute=minute))

    def handle_command(self, raw_args: str, **kwargs) -> str:
        """Slash-command handler (``/gaming ...``); no LLM involved, so it works
        even while gaming mode is blocking every model turn."""
        parts = (raw_args or "").strip().split()
        if not parts or parts[0].lower() in ("help", "?"):
            return i18n.t("cmd_help")
        cmd = parts[0].lower()
        if cmd in ("on", "off", "status"):
            res = self._run(cmd)
            if cmd == "on" and res.get("success"):
                # v0.1.4: remember this chat as the auto-off notification target
                self._record_notify_target(kwargs)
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
            "server ok" if server.get("pid_alive") else "server pid gone")
        return (f"mode: {'ON' if st['active'] else 'off'} | unloaded: {st['unloaded']} | "
                f"since: {st['since']} | auto-off: {st['auto_off']} | {srv} | "
                f"models: {models} | " + (", ".join(bits) if bits else "memory: n/a")
                + (f" | note: {st['note']}" if st.get("note") else ""))
