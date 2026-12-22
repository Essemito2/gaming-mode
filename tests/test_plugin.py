"""Unit tests for gaming-mode. Run with:  python -m unittest discover -s tests -v

Uses stub local runtimes — a llama.cpp router and a Strata engine (real HTTP
servers, in-process) — and a dict-backed state, so the whole plugin logic is
exercised without any Hermes import.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import unittest.mock
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaming import core, server  # noqa: E402


class FakeRouter(BaseHTTPRequestHandler):
    """Stand-in for the llama.cpp router: one model, loadable/unloadable/busy."""

    loaded = True
    busy = False
    unload_calls = 0
    stuck = False  # True: unload answers 200 but the model stays resident

    def log_message(self, *args):  # silence
        pass

    def _send(self, code, payload, ctype="application/json"):
        if isinstance(payload, (bytes, bytearray)):
            body = bytes(payload)
        elif isinstance(payload, str):
            body = payload.encode()
        else:
            body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/models":
            st = "loaded" if FakeRouter.loaded else "unloaded"
            self._send(200, {"data": [{"id": "TestModel-7B", "status": {"value": st}}]})
        elif p == "/slots":
            if not FakeRouter.loaded:
                self._send(400, {"error": "model is not loaded"})
                return
            self._send(200, {"data": [{"is_processing": FakeRouter.busy}]})
        elif p == "/metrics":
            val = 1.0 if FakeRouter.busy else 0.0
            self._send(200, f"llamacpp:requests_processing {val}\n", "text/plain")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/models/unload" and body.get("model") == "TestModel-7B":
            if not FakeRouter.stuck:
                FakeRouter.loaded = False
            FakeRouter.unload_calls += 1
            self._send(200, {"status": "unloading"})
        else:
            self._send(400, {"error": "bad request"})


class FakeState:
    def __init__(self):
        self.d = {}

    def get(self, key, default=None):
        return self.d.get(key, default)

    def set(self, key, value):
        self.d[key] = value


def _write_server_json(tmp: Path, base_url: str) -> Path:
    (tmp / "runtimes" / "llamacpp").mkdir(parents=True, exist_ok=True)
    p = tmp / "runtimes" / "llamacpp" / "server.json"
    p.write_text(json.dumps({
        "base_url": base_url, "api_key": "***", "pid": os.getpid(),
    }))
    return p


class PluginBase(unittest.TestCase):
    def setUp(self):
        FakeRouter.loaded = True
        FakeRouter.busy = False
        FakeRouter.unload_calls = 0
        FakeRouter.stuck = False
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # hermetic: no real Strata instances may leak into these llama.cpp tests
        # (both the AppImage native-instances dir and the terminal state dir)
        _empty_strata = self.tmp / "no-strata"
        _empty_strata.mkdir()
        _strata_env = unittest.mock.patch.dict(
            os.environ, {
                "HERMES_GAMING_STRATA_DIR": str(_empty_strata),
                "HERMES_GAMING_STRATA_STATE_DIR": str(self.tmp / "no-strata-state"),
                "HERMES_GAMING_STRATA_API_KEY": "",
            })
        _strata_env.start()
        self.addCleanup(_strata_env.stop)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeRouter)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        self.json_path = _write_server_json(self.tmp, f"http://127.0.0.1:{self.port}/v1")
        self.gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path)

    def tearDown(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._tmp.cleanup()

    def wait_for(self, pred, timeout=15.0, step=0.1):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(step)
        return False


class TestGamingMode(PluginBase):

    def test_no_runtime(self):
        gm = core.GamingMode(state=FakeState(),
                             server_info_path=self.tmp / "missing" / "server.json")
        res = gm.op_on()
        self.assertFalse(res["success"])
        self.assertIn("No local-model runtime", res["error"])
        self.assertFalse(gm.active)

    def test_server_down(self):
        dead = _write_server_json(self.tmp, "http://127.0.0.1:1/v1")
        gm = core.GamingMode(state=FakeState(), server_info_path=dead)
        res = gm.op_on()
        self.assertFalse(res["success"])
        self.assertIn("not reachable", res["error"])
        self.assertFalse(gm.active)

    def test_on_unloads_and_blocks(self):
        # inline spawn: the unload runs synchronously in this test thread
        def inline(fn, name):
            fn()
        gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path, spawn=inline)
        res = gm.op_on()
        self.assertTrue(res["success"])
        self.assertTrue(gm.active)
        self.assertEqual(FakeRouter.unload_calls, 1)
        self.assertFalse(FakeRouter.loaded)
        self.assertTrue(gm.unloaded)
        # hook blocks the local model...
        blocked = gm.hook_pre_llm_call(model="TestModel-7B")
        self.assertIsNotNone(blocked)
        self.assertEqual(blocked["action"], "block")
        self.assertIn("Gaming mode is active", blocked["message"])
        # ...but lets other (e.g. cloud) models through
        self.assertIsNone(gm.hook_pre_llm_call(model="some-cloud-model"))
        # off unblocks
        res2 = gm.op_off()
        self.assertTrue(res2["success"])
        self.assertFalse(gm.active)
        self.assertIsNone(gm.hook_pre_llm_call(model="TestModel-7B"))

    def test_on_already(self):
        def inline(fn, name):
            fn()
        gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path, spawn=inline)
        gm.op_on()
        res = gm.op_on()
        self.assertTrue(res["success"])
        self.assertIn("already ON", res["message"])

    def test_busy_drains_then_unloads(self):
        FakeRouter.busy = True
        gm = self.gm  # real daemon-thread spawn
        res = gm.op_on()
        self.assertTrue(res["success"])
        # blocked immediately, even while work is draining
        self.assertIsNotNone(gm.hook_pre_llm_call(model="TestModel-7B"))
        # work finishes after a moment -> unload proceeds on its own
        threading.Timer(0.6, lambda: setattr(FakeRouter, "busy", False)).start()
        self.assertTrue(self.wait_for(lambda: gm.unloaded), "model was never unloaded")
        self.assertEqual(FakeRouter.unload_calls, 1)
        FakeRouter.busy = False

    def test_waits_for_work_then_reports(self):
        # busy stays true: no unload until the work finishes (there is no
        # force-unload deadline any more), and the status note says we wait
        FakeRouter.busy = True
        gm = self.gm  # real daemon-thread spawn
        with unittest.mock.patch.object(core, "BUSY_POLL_S", 0.05):
            gm.op_on()
            self.assertTrue(self.wait_for(lambda: "Waiting" in gm._get("note", "")),
                            "waiting note never appeared")
            self.assertEqual(FakeRouter.unload_calls, 0)  # work still running
            FakeRouter.busy = False
            self.assertTrue(self.wait_for(lambda: gm.unloaded), "model was never unloaded")
        self.assertEqual(FakeRouter.unload_calls, 1)
        self.assertIn("unloaded", gm._get("note", ""))
        FakeRouter.busy = False

    def test_off_while_waiting_skips_unload(self):
        FakeRouter.busy = True
        gm = self.gm
        with unittest.mock.patch.object(core, "BUSY_POLL_S", 0.05):
            gm.op_on()
            self.assertTrue(self.wait_for(lambda: "Waiting" in gm._get("note", "")))
            gm.op_off()
            time.sleep(0.5)  # let the worker notice and bail out
            self.assertEqual(FakeRouter.unload_calls, 0)
            self.assertFalse(gm.unloaded)
        FakeRouter.busy = False

    def test_unconfirmed_note_when_model_stays_resident(self):
        # unload answers 200 but the model stays resident -> honest note
        FakeRouter.stuck = True
        gm = self.gm
        with unittest.mock.patch.object(core, "UNLOAD_VERIFY_S", 0.2):
            gm.op_on()
            self.assertTrue(self.wait_for(lambda: FakeRouter.unload_calls == 1))
            self.assertTrue(self.wait_for(lambda: "still resident" in gm._get("note", ""),
                                          timeout=20.0),
                            "unconfirmed note never appeared")
            self.assertFalse(gm.unloaded)
        FakeRouter.stuck = False

    def test_confirmed_note_reports_vram_delta(self):
        gm = self.gm
        with unittest.mock.patch.object(core, "_vram_used_mb", side_effect=[14336, 512]):
            gm.op_on()
            self.assertTrue(self.wait_for(lambda: gm.unloaded))
            self.assertIn("14336 MB -> 512 MB", gm._get("note", ""))

    def test_confirmed_note_without_vram_probe(self):
        gm = self.gm
        with unittest.mock.patch.object(core, "_vram_used_mb", return_value=None):
            gm.op_on()
            self.assertTrue(self.wait_for(lambda: gm.unloaded))
            self.assertIn("n/a", gm._get("note", ""))

    def test_hook_fails_open_when_no_models(self):
        gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path)
        gm._set("active", True)
        gm._set("models", [])
        self.assertIsNone(gm.hook_pre_llm_call(model="whatever"))

    def test_off_already_off(self):
        res = self.gm.op_off()
        self.assertTrue(res["success"])
        self.assertIn("already OFF", res["message"])

    def test_status_shape(self):
        res = self.gm.op_status()
        self.assertTrue(res["success"])
        st = res["state"]
        for key in ("active", "since", "unloaded", "models", "auto_off", "note", "memory"):
            self.assertIn(key, st)
        self.assertIn("TestModel-7B", st["models"])
        self.assertEqual(st["models"]["TestModel-7B"], "loaded")
        self.assertFalse(st["active"])
        self.assertIn("ram", st["memory"])

    def test_auto(self):
        gm = self.gm
        res = gm.op_auto()
        self.assertIn("off", res["message"])
        res = gm.op_auto(hour=5)
        self.assertTrue(res["success"])
        self.assertEqual(gm.auto_hour, 5)
        self.assertIn("05:00", res["message"])
        res = gm.op_auto(disable=True)
        self.assertTrue(res["success"])
        self.assertIsNone(gm.auto_hour)

    def test_auto_minutes(self):
        gm = self.gm
        res = gm.op_auto(hour=5, minute=30)
        self.assertTrue(res["success"])
        self.assertEqual(gm.auto_minutes, 5 * 60 + 30)
        self.assertEqual(gm.auto_hour, 5)
        self.assertIn("05:30", res["message"])
        # legacy :00 via hour only
        res = gm.op_auto(hour=7)
        self.assertEqual(gm.auto_minutes, 7 * 60)
        self.assertIn("07:00", res["message"])
        # invalid minute rejected
        res = gm.op_auto(hour=5, minute=70)
        self.assertFalse(res["success"])
        self.assertIn("Invalid auto-off time", res["error"])

    def test_auto_legacy_state_migration(self):
        # pre-0.1.2 state stored only auto_hour (int) -> auto_minutes reads it
        st = FakeState()
        st.d = {"auto_hour": 5}
        gm = core.GamingMode(state=st, server_info_path=Path("missing"))
        self.assertEqual(gm.auto_minutes, 5 * 60)
        self.assertEqual(gm.auto_hour, 5)
        res = gm.op_status()
        self.assertEqual(res["state"]["auto_off"], "05:00")

    def test_next_off_after(self):
        import datetime as dt
        gm = self.gm
        gm.op_auto(hour=5, minute=30)
        self.assertEqual(gm._next_off_after(dt.datetime(2026, 11, 29, 4, 0)),
                         dt.datetime(2026, 11, 29, 5, 30))
        self.assertEqual(gm._next_off_after(dt.datetime(2026, 11, 29, 6, 0)),
                         dt.datetime(2026, 11, 30, 5, 30))
        gm.op_auto(disable=True)
        self.assertIsNone(gm._next_off_after(dt.datetime(2026, 11, 29, 4, 0)))

    def test_session_deadline_derives_from_since(self):
        # The fix: the deadline follows the ON time (``since``), not the drifting
        # ``now``. ON before the hour -> fires TODAY; ON after -> TOMORROW.
        import datetime as dt
        gm = self.gm
        gm.op_auto(hour=12, minute=15)
        gm._set("since", dt.datetime(2026, 11, 29, 12, 11).timestamp())
        self.assertEqual(gm._session_deadline(), dt.datetime(2026, 11, 29, 12, 15))
        gm._set("since", dt.datetime(2026, 11, 29, 12, 20).timestamp())
        self.assertEqual(gm._session_deadline(), dt.datetime(2026, 11, 30, 12, 15))

    def test_loop_fires_when_session_deadline_elapsed(self):
        # End-to-end: the session deadline (today HH:MM, derived from a ``since``
        # in the past) is already in the past, so the armed loop must fire on its
        # own without waiting for the next minute boundary (idempotent).
        import datetime as dt
        now = dt.datetime.now()
        gm = self.gm  # real daemon-thread spawn
        gm.op_auto(hour=now.hour, minute=now.minute)
        gm._set("active", True)
        gm._set("since", time.time() - 3600)  # turned on 1h ago
        gm._start_timer()
        self.assertTrue(
            self.wait_for(lambda: not gm.active, timeout=20),
            "auto-off did not fire when the session deadline had elapsed")
        self.assertEqual(gm._get("note"), "auto-off")

    def test_schedule_change_while_waiting_retargets(self):
        # Regression (v0.1.5): the loop used to lock the deadline once per wait,
        # so changing the schedule (or re-``on``) mid-wait left it sleeping toward
        # a stale deadline. The deadline must be re-derived every tick.
        import datetime as dt
        gm = self.gm  # real daemon-thread spawn
        now = time.time()
        gm._set("active", True)
        gm._set("since", now - 60)  # turned on 1 min ago
        far = dt.datetime.fromtimestamp(now + 3600)   # deadline ~1h away
        gm.op_auto(hour=far.hour, minute=far.minute)
        gm._start_timer()
        time.sleep(1.0)  # the loop is now waiting toward the far deadline
        near = dt.datetime.fromtimestamp(now + 15)    # new deadline ~15s away
        res = gm.op_auto(hour=near.hour, minute=near.minute)
        self.assertTrue(res["success"])
        self.assertTrue(
            self.wait_for(lambda: not gm.active, timeout=90),
            "auto-off did not follow a schedule change made while the loop waited")
        self.assertEqual(gm._get("note"), "auto-off")

    def test_pid_alive(self):
        self.assertTrue(server.pid_alive(os.getpid()))
        self.assertFalse(server.pid_alive(0))

    def test_pid_alive_huge(self):
        # a definitely-dead pid: 4194304-ish pids don't exist on typical kernels
        self.assertFalse(server.pid_alive(4194000 + 999))


class TestCatchup(unittest.TestCase):
    def setUp(self):
        # hermetic: recovery must not detect a real Strata engine (either build)
        _env = unittest.mock.patch.dict(os.environ, {
            "HERMES_GAMING_STRATA_DIR": "/nonexistent",
            "HERMES_GAMING_STRATA_STATE_DIR": "/nonexistent",
            "HERMES_GAMING_STRATA_API_KEY": "",
        })
        _env.start()
        self.addCleanup(_env.stop)

    def _gm(self, since, auto_minutes):
        gm = core.GamingMode(state=FakeState(), server_info_path=Path("missing"))
        gm._set("active", True)
        gm._set("since", since)
        gm._set("auto_minutes", auto_minutes)
        return gm

    def test_catchup_fires_when_deadline_passed(self):
        # turned on 3 days ago, auto-off 12:00 daily -> deadline long past
        gm = self._gm(time.time() - 3 * 86400, 12 * 60)
        self.assertTrue(gm.active)
        gm.recover_on_load()
        self.assertFalse(gm.active)
        self.assertIn("turned off automatically", gm._get("note"))

    def test_no_catchup_when_deadline_future(self):
        # turned on "now" -> the next auto-off is in the future -> stay on
        gm = self._gm(time.time(), 12 * 60)
        gm.recover_on_load()
        self.assertTrue(gm.active)
        self.assertEqual(gm.auto_minutes, 12 * 60)


class TestCommandAdapter(PluginBase):

    def test_command_on(self):
        def inline(fn, name):
            fn()
        gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path, spawn=inline)
        out = gm.handle_command("on")
        self.assertIn("Gaming mode ON", out)
        self.assertIn("mode: ON", out)
        self.assertIn("TestModel-7B: unloaded", out)

    def test_command_status(self):
        out = self.gm.handle_command("status")
        self.assertIn("Gaming mode status", out)
        self.assertIn("mode: off", out)

    def test_command_auto_hour(self):
        out = self.gm.handle_command("auto 7")
        self.assertIn("07:00", out)
        self.assertEqual(self.gm.auto_hour, 7)
        out = self.gm.handle_command("auto off")
        self.assertIn("disabled", out)
        self.assertIsNone(self.gm.auto_hour)

    def test_command_hhmm(self):
        out = self.gm.handle_command("auto 5:30")
        self.assertIn("05:30", out)
        self.assertEqual(self.gm.auto_minutes, 5 * 60 + 30)
        self.assertIn("Usage:", self.gm.handle_command("auto 5:70"))  # bad minute
        self.assertIn("Usage:", self.gm.handle_command("auto 25:00"))  # bad hour
        out = self.gm.handle_command("auto off")
        self.assertIn("disabled", out)
        self.assertIsNone(self.gm.auto_minutes)

    def test_command_bad(self):
        out = self.gm.handle_command("bogus")
        self.assertIn("Usage:", out)
        out = self.gm.handle_command("")
        self.assertIn("Usage:", out)
        out = self.gm.handle_command("auto 25")
        self.assertIn("Usage:", out)

    def test_command_error(self):
        gm = core.GamingMode(state=FakeState(), server_info_path=self.tmp / "nope")
        out = gm.handle_command("on")
        self.assertTrue(out.startswith("\u2717"))
        self.assertIn("No local-model runtime", out)


class TestToolAdapter(PluginBase):

    def test_tool_json(self):
        out = self.gm.handle_tool({"command": "status"})
        data = json.loads(out)
        self.assertTrue(data["success"])
        self.assertIn("state", data)

    def test_tool_default_command_is_status(self):
        data = json.loads(self.gm.handle_tool({}))
        self.assertTrue(data["success"])
        self.assertIn("state", data)

    def test_tool_is_read_only(self):
        # Catalog review (2026-12): the model-callable tool must not be able
        # to change the mode - on/off/auto are user-only (slash command,
        # dashboard, desktop app).
        for cmd in ("on", "off", "auto"):
            data = json.loads(self.gm.handle_tool({"command": cmd}))
            self.assertFalse(data["success"], cmd)
            self.assertIn("read-only", data["error"])
        # ...and the mode is untouched
        self.assertFalse(self.gm.active)
        self.assertIsNone(self.gm.auto_minutes)


class TestI18n(unittest.TestCase):
    """Catalog loader: English base, per-key fallback, language resolution."""

    def setUp(self):
        from gaming import i18n
        self.i18n = i18n
        self._tmp = tempfile.TemporaryDirectory()
        self.locales = Path(self._tmp.name) / "locales"
        self.locales.mkdir()
        # snapshot module globals, point the loader at a temp dir
        self._saved = (i18n._LANG, i18n._CATALOG, i18n._LOCALES_DIR)
        i18n.configure(locales_dir=self.locales)

    def tearDown(self):
        (self.i18n._LANG, self.i18n._CATALOG, self.i18n._LOCALES_DIR) = self._saved
        self.i18n._LANG = None  # force re-resolution on the next t()
        self._tmp.cleanup()

    def write_catalog(self, lang: str, **keys) -> None:
        (self.locales / f"{lang}.json").write_text(json.dumps(keys), encoding="utf-8")

    def test_default_is_english(self):
        self.i18n.set_language("en")
        self.assertEqual(self.i18n.t("off_already"), "Gaming mode is already OFF.")

    def test_catalog_overrides_keys(self):
        self.write_catalog("xx", off_already="Modalità gaming già spenta.")
        self.i18n.set_language("xx")
        self.assertEqual(self.i18n.t("off_already"), "Modalità gaming già spenta.")
        # a key not in the catalog falls back to English per key
        self.assertEqual(self.i18n.t("on_already", since="now"),
                         "Gaming mode is already ON (since now).")

    def test_catalog_placeholders(self):
        self.write_catalog("xx", auto_set="Auto-off: tutti i giorni alle {hour:02d}:00.")
        self.i18n.set_language("xx")
        self.assertEqual(self.i18n.t("auto_set", hour=5), "Auto-off: tutti i giorni alle 05:00.")

    def test_placeholder_mismatch_falls_back_to_english(self):
        self.write_catalog("xx", on_ok="ON — {missing_placeholder} will unload")
        self.i18n.set_language("xx")
        out = self.i18n.t("on_ok", models="m1")
        self.assertIn("Gaming mode ON", out)

    def test_missing_catalog_falls_back_to_english(self):
        self.i18n.set_language("fr")  # no locales/fr.json in the temp dir
        self.assertEqual(self.i18n.t("off_already"), "Gaming mode is already OFF.")

    def test_broken_catalog_falls_back_to_english(self):
        (self.locales / "xx.json").write_text("{not json", encoding="utf-8")
        self.i18n.set_language("xx")
        self.assertEqual(self.i18n.t("off_already"), "Gaming mode is already OFF.")

    def test_non_string_values_ignored(self):
        (self.locales / "xx.json").write_text(
            json.dumps({"off_already": 42, "auto_status": "ok: {value}."}),
            encoding="utf-8")
        self.i18n.set_language("xx")
        self.assertEqual(self.i18n.t("off_already"), "Gaming mode is already OFF.")
        self.assertEqual(self.i18n.t("auto_status", value="off"), "ok: off.")

    def test_env_var_wins(self):
        self.write_catalog("xx", off_already="ENV XX.")
        with unittest.mock.patch.dict(os.environ, {"HERMES_LANGUAGE": "xx"}):
            self.i18n.configure(locales_dir=self.locales)
            self.assertEqual(self.i18n.t("off_already"), "ENV XX.")

    def test_unknown_env_language_is_english(self):
        with unittest.mock.patch.dict(os.environ, {"HERMES_LANGUAGE": "klingon"}):
            self.i18n.configure(locales_dir=self.locales)
            self.assertEqual(self.i18n.t("off_already"), "Gaming mode is already OFF.")


class TestVram(unittest.TestCase):
    """vram.py probes: PATH check on the binary only, sysfs fallback layout
    and counter units (KB on older kernels, bytes on newer ones)."""

    def test_run_checks_binary_only(self):
        # Regression: shutil.which() was applied to flags ("-h") too, which
        # returned None and silently disabled every probe with arguments.
        from gaming import vram
        with unittest.mock.patch.object(vram.shutil, "which",
                                        side_effect=lambda c: "/usr/bin/free" if c == "free" else None), \
             unittest.mock.patch.object(vram.subprocess, "run",
                                        return_value=unittest.mock.Mock(stdout="Mem:  1G  1G  1G  1G  1G  1G")):
            self.assertEqual(vram._run(["free", "-h"]), "Mem:  1G  1G  1G  1G  1G  1G")

    def test_run_missing_binary_returns_empty(self):
        from gaming import vram
        with unittest.mock.patch.object(vram.shutil, "which", return_value=None):
            self.assertEqual(vram._run(["free", "-h"]), "")

    def test_amd_sysfs_device_dir_bytes(self):
        # Newer kernels (e.g. 7.x amdgpu) expose the counters under
        # card1/device/ in BYTES — RX 9070 16 GB values.
        from gaming import vram
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "card1" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text("17095983104")
            (dev / "mem_info_vram_used").write_text("16529022976")
            with unittest.mock.patch.object(vram, "_run", return_value=""):
                r = vram._amd(drm_root=tmp)
        self.assertIsInstance(r, dict)
        self.assertEqual(r["vendor"], "AMD")
        self.assertEqual(r["total_mb"], 17095983104 // 1048576)
        self.assertEqual(r["used_mb"], 16529022976 // 1048576)

    def test_amd_sysfs_card_dir_kb(self):
        # Older kernels expose the counters directly under card1/ in KB.
        from gaming import vram
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "card0"
            card.mkdir()
            (card / "mem_info_vram_total").write_text("16777216")  # 16 GB in KB
            (card / "mem_info_vram_used").write_text("8388608")
            with unittest.mock.patch.object(vram, "_run", return_value=""):
                r = vram._amd(drm_root=tmp)
        self.assertIsInstance(r, dict)
        self.assertEqual(r["total_mb"], 16384)
        self.assertEqual(r["used_mb"], 8192)

    def test_amd_no_counters_returns_none(self):
        from gaming import vram
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.object(vram, "_run", return_value=""):
                self.assertIsNone(vram._amd(drm_root=tmp))


class TestRamProbes(unittest.TestCase):
    """Per-platform RAM probes (Linux free//proc, macOS, Windows PowerShell)."""

    def _mock_run(self, mapping):
        """Patch vram._run: map of first-arg -> stdout."""
        from gaming import vram

        def fake(cmd: list[str], *args, **kwargs) -> str:
            return mapping.get(cmd[0], "")

        return unittest.mock.patch.object(vram, "_run", side_effect=fake)

    def test_linux_ram_free(self):
        from gaming import vram
        with self._mock_run({"free": "               total        used\n"
                                      "Mem:           31Gi       28Gi        1Gi        512Mi        2Gi        2Gi"}):
            r = vram._linux_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r, {"available": "2Gi", "total": "31Gi", "used": "28Gi"})

    def test_linux_ram_proc_meminfo_fallback(self):
        from gaming import vram
        info = ("MemTotal:       32768000 kB\n"
                "MemFree:         1000000 kB\n"
                "MemAvailable:    4194304 kB\n")
        fake = unittest.mock.Mock()
        fake.return_value.read_text.return_value = info
        with self._mock_run({}), unittest.mock.patch.object(vram, "Path", fake):
            r = vram._linux_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r["total"], "31.2 GiB")
        self.assertEqual(r["available"], "4.0 GiB")
        self.assertEqual(r["used"], "27.2 GiB")

    def test_macos_ram_memory_pressure(self):
        from gaming import vram
        with self._mock_run({"sysctl": "17179869184",
                             "memory_pressure": "System-wide memory free percentage: 25.00%\n"}):
            r = vram._macos_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r["total"], "16.0 GiB")
        self.assertEqual(r["available"], "4.0 GiB")

    def test_macos_ram_pages_free_fallback(self):
        from gaming import vram
        with self._mock_run({"sysctl": "17179869184", "vm_stat": "Pages free:\t\t 1048576\n"}):
            r = vram._macos_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r["available"], "4.0 GiB")

    def test_windows_ram_cim_json(self):
        from gaming import vram
        out = b'{"TotalVisibleMemorySize":16777216,"FreePhysicalMemory":4194304}'
        with unittest.mock.patch.object(vram.shutil, "which", return_value="C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"), \
             unittest.mock.patch.object(vram.subprocess, "run",
                                        return_value=unittest.mock.Mock(stdout=out)):
            r = vram._windows_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r, {"available": "4.0 GiB", "total": "16.0 GiB",
                             "used": "12.0 GiB"})

    def test_windows_ram_utf8_bom(self):
        # PowerShell 5.1 may emit a BOM; utf-8-sig must strip it.
        from gaming import vram
        out = b'\xef\xbb\xbf{"TotalVisibleMemorySize":8388608,"FreePhysicalMemory":1048576}'
        with unittest.mock.patch.object(vram.shutil, "which", return_value="powershell.exe"), \
             unittest.mock.patch.object(vram.subprocess, "run",
                                        return_value=unittest.mock.Mock(stdout=out)):
            r = vram._windows_ram()
        self.assertIsInstance(r, dict)
        self.assertEqual(r["total"], "8.0 GiB")
        self.assertEqual(r["available"], "1.0 GiB")

    def test_windows_ram_bad_output_none(self):
        from gaming import vram
        with unittest.mock.patch.object(vram.shutil, "which", return_value="powershell.exe"), \
             unittest.mock.patch.object(vram.subprocess, "run",
                                        return_value=unittest.mock.Mock(stdout=b"not json")):
            self.assertIsNone(vram._windows_ram())

    def test_human_kb(self):
        from gaming import vram
        self.assertEqual(vram._human_kb(512), "512 KiB")
        self.assertEqual(vram._human_kb(8388608), "8.0 GiB")
        self.assertEqual(vram._human_kb(3 * 1024 ** 3), "3.0 TiB")


class FakeStrata(BaseHTTPRequestHandler):
    """Stand-in for a Strata engine: /health, /status, /v1/models, /unload.

    Mirrors the real engine's contract: /health needs no auth, /status and
    /v1/models need the Bearer key, /unload needs the key plus a JSON body
    (CSRF guard) and answers 409 while busy."""

    loaded = True
    busy = False
    queued = 0
    unload_calls = 0
    key = "test-key"
    # extra /v1/models entries (e.g. an image model with the engine's
    # hardcoded "loaded" status); reset by every setUp that serves them
    extra_models = None
    # when set (a test), /health, /status and /unload answer 302 to this URL
    # instead of serving — used to exercise redirect refusal
    redirect_to = None

    def log_message(self, *args):  # silence
        pass

    def _redirect(self):
        self.send_response(302)
        self.send_header("Location", FakeStrata.redirect_to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authed(self):
        return self.headers.get("Authorization") == "Bearer " + FakeStrata.key

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/health":
            if FakeStrata.redirect_to:  # stub-only: exercises the keyless path
                self._redirect()
                return
            self._send(200, {"status": "ok", "loaded": FakeStrata.loaded,
                             "service": "strata"})
        elif p == "/status":
            if not self._authed():
                self._send(401, {"error": "authentication_error"})
                return
            if FakeStrata.redirect_to:
                self._redirect()
                return
            self._send(200, {"busy": FakeStrata.busy, "queued": FakeStrata.queued,
                             "phase": "generating" if FakeStrata.busy else "idle"})
        elif p == "/v1/models":
            if not self._authed():
                self._send(401, {"error": "authentication_error"})
                return
            st = "loaded" if FakeStrata.loaded else "unloaded"
            data = [{"id": "StrataModel-30B", "status": {"value": st}}]
            if FakeStrata.extra_models:
                data.extend(FakeStrata.extra_models)
            self._send(200, {"data": data})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        if self.path.split("?")[0] != "/unload":
            self._send(400, {"error": "bad request"})
        elif not self._authed():
            self._send(401, {"error": "authentication_error"})
        elif not self.headers.get("Content-Type", "").startswith("application/json"):
            self._send(415, {"error": "send application/json"})
        elif FakeStrata.redirect_to:
            self._redirect()
        elif FakeStrata.busy:
            self._send(409, {"status": "busy"})
        else:
            FakeStrata.loaded = False
            FakeStrata.unload_calls += 1
            self._send(200, {"status": "unloaded"})


def _write_instance(tmp: Path, port: int, key: str = "test-key",
                    model: str = "StrataModel-30B", name: str = "instance.json",
                    mtime: float | None = None) -> Path:
    """One Strata engine instance file under ``tmp/strata-instances``."""
    d = tmp / "strata-instances"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({"host": "127.0.0.1", "port": port,
                             "api_key": key, "model_name": model}))
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


class TestStrataRuntime(unittest.TestCase):
    """The plugin against a stub Strata engine (real HTTP, in-process)."""

    def setUp(self):
        FakeStrata.loaded = True
        FakeStrata.busy = False
        FakeStrata.queued = 0
        FakeStrata.unload_calls = 0
        FakeStrata.extra_models = None
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.strata_dir = self.tmp / "strata-instances"
        self.strata_dir.mkdir()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeStrata)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        self._env = unittest.mock.patch.dict(
            os.environ, {
                "HERMES_GAMING_STRATA_DIR": str(self.strata_dir),
                "HERMES_GAMING_STRATA_STATE_DIR": "/nonexistent",
                # the engine key is DECLARED, never read from the instance file
                "HERMES_GAMING_STRATA_API_KEY": FakeStrata.key,
            })
        self._env.start()
        # no llama.cpp router configured except a dead endpoint file, which
        # proves the router path is only reached when Strata is absent
        self.router_json = _write_server_json(self.tmp, "http://127.0.0.1:1/v1")

    def tearDown(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        self._env.stop()
        self._tmp.cleanup()

    def wait_for(self, pred, timeout=15.0, step=0.1):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(step)
        return False

    def _kill_engine(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None

    def _gm(self):
        return core.GamingMode(state=FakeState(), server_info_path=self.router_json)

    def test_detection(self):
        _write_instance(self.tmp, self.port)
        info = server.server_info(self.router_json)
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["base"], f"http://127.0.0.1:{self.port}")
        self.assertEqual(info["key"], "test-key")
        self.assertEqual(info["model"], "StrataModel-30B")

    def test_newest_instance_wins_and_stale_key_rejected(self):
        # newest file carries a stale key (older instance of the same engine)
        _write_instance(self.tmp, self.port, "stale-key",
                        name="newest.json", mtime=time.time() + 100)
        _write_instance(self.tmp, self.port, "test-key",
                        name="older.json", mtime=time.time() - 100)
        info = server.server_info(self.router_json)
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["key"], "test-key")

    def test_strata_down_falls_back_to_router(self):
        _write_instance(self.tmp, self.port)
        self._kill_engine()  # instance file exists, engine is gone
        info = server.server_info(self.router_json)
        self.assertIsNotNone(info)
        self.assertEqual(info["runtime"], "llamacpp")

    def test_on_unloads_and_blocks(self):
        _write_instance(self.tmp, self.port)
        gm = self._gm()
        res = gm.op_on()
        self.assertTrue(res["success"], res)
        self.assertTrue(self.wait_for(lambda: FakeStrata.unload_calls == 1))
        self.assertFalse(FakeStrata.loaded)
        # hook blocks the local model...
        blocked = gm.hook_pre_llm_call(model="StrataModel-30B")
        self.assertIsNotNone(blocked)
        self.assertEqual(blocked["action"], "block")
        # ...but lets other (e.g. cloud) models through
        self.assertIsNone(gm.hook_pre_llm_call(model="some-cloud-model"))
        # off unblocks
        res2 = gm.op_off()
        self.assertTrue(res2["success"])
        self.assertFalse(gm.active)
        self.assertIsNone(gm.hook_pre_llm_call(model="StrataModel-30B"))

    def test_busy_drains_then_unloads(self):
        _write_instance(self.tmp, self.port)
        FakeStrata.busy = True
        gm = self._gm()
        res = gm.op_on()
        self.assertTrue(res["success"], res)
        threading.Timer(0.6, lambda: setattr(FakeStrata, "busy", False)).start()
        self.assertTrue(self.wait_for(lambda: FakeStrata.unload_calls == 1))
        self.assertFalse(FakeStrata.loaded)

    def test_unload_busy_raises(self):
        _write_instance(self.tmp, self.port)
        FakeStrata.busy = True
        info = server.server_info(self.router_json)
        with self.assertRaises(server.RouterError):
            server.unload(info, "StrataModel-30B", timeout=2.0)

    def test_is_busy_and_alive(self):
        _write_instance(self.tmp, self.port)
        info = server.server_info(self.router_json)
        self.assertFalse(server.is_busy(info))
        FakeStrata.busy = True
        self.assertTrue(server.is_busy(info))
        FakeStrata.busy = False
        FakeStrata.queued = 2
        self.assertTrue(server.is_busy(info))
        FakeStrata.queued = 0
        self.assertFalse(server.is_busy(info))
        self._kill_engine()
        self.assertFalse(server.is_busy(info))  # probe fails open
        self.assertFalse(server.server_alive(info))

    def test_status_lists_unloaded_model(self):
        _write_instance(self.tmp, self.port)
        FakeStrata.loaded = False
        gm = self._gm()
        st = gm._status()
        self.assertTrue(st["server"]["present"])
        self.assertTrue(st["server"]["pid_alive"])
        self.assertEqual(st["models"], {"StrataModel-30B": "unloaded"})

    def test_no_runtime(self):
        # empty Strata dir + no router endpoint file -> nothing to pause
        gm = core.GamingMode(state=FakeState(),
                             server_info_path=self.tmp / "missing" / "server.json")
        res = gm.op_on()
        self.assertFalse(res["success"])
        self.assertIn("No local-model runtime", res["error"])

    # Strata lists its image model in /v1/models with a hardcoded "loaded"
    # status — a feature flag, not residency. Mirror that here.
    IMAGE_ENTRY = {"id": "ImageModel-1B",
                   "architecture": {"output_modalities": ["image"]},
                   "status": {"value": "loaded"}}

    def test_on_unloads_engine_once_ignoring_image_model(self):
        # Strata's /unload is engine-wide: exactly one call, aimed at a real
        # chat model, and the image listing (always "loaded") is never a
        # target — the second per-model call answered 409 in the field
        # (2026-12-16). Verification must also confirm despite the image
        # entry still saying "loaded".
        _write_instance(self.tmp, self.port)
        FakeStrata.extra_models = [dict(self.IMAGE_ENTRY)]
        gm = self._gm()
        res = gm.op_on()
        self.assertTrue(res["success"], res)
        self.assertTrue(self.wait_for(lambda: FakeStrata.unload_calls == 1))
        self.assertFalse(FakeStrata.loaded)
        self.assertTrue(self.wait_for(lambda: gm.unloaded),
                        "unload never confirmed while the image entry stayed loaded")
        self.assertIn("unloaded", gm._get("note", ""))

    def test_on_activates_when_chat_engine_already_unloaded(self):
        # chat engine gone + image listing still "loaded": activation no
        # longer depends on a fake-resident image entry — the mode turns on,
        # nothing is unloaded, no worker call.
        _write_instance(self.tmp, self.port)
        FakeStrata.extra_models = [dict(self.IMAGE_ENTRY)]
        FakeStrata.loaded = False
        gm = self._gm()
        res = gm.op_on()
        self.assertTrue(res["success"], res)
        self.assertTrue(gm.active)
        self.assertTrue(gm.unloaded)
        self.assertEqual(FakeStrata.unload_calls, 0)
        self.assertIn("already unloaded", res["message"])

    def test_status_marks_image_model_on_demand(self):
        _write_instance(self.tmp, self.port)
        FakeStrata.extra_models = [dict(self.IMAGE_ENTRY)]
        gm = self._gm()
        st = gm._status()
        self.assertEqual(st["models"]["StrataModel-30B"], "loaded")
        self.assertEqual(st["models"]["ImageModel-1B"], "on demand")


class TestUnloadTargets(unittest.TestCase):
    """The Strata engine-wide unload plan (pure functions; the dead-endpoint
    fallback case needs no live server)."""

    def test_is_image_model(self):
        self.assertTrue(server.is_image_model(
            {"architecture": {"output_modalities": ["image"]}}))
        self.assertFalse(server.is_image_model(
            {"architecture": {"output_modalities": ["text", "image"]}}))
        self.assertFalse(server.is_image_model(
            {"architecture": {"output_modalities": ["text"]}}))
        self.assertFalse(server.is_image_model({"id": "chat-model"}))
        self.assertFalse(server.is_image_model(None))

    def test_router_targets_every_model(self):
        info = {"runtime": "llamacpp", "base": "http://127.0.0.1:1", "key": ""}
        self.assertEqual(server.unload_targets(info, ["a", "b"]), ["a", "b"])

    def test_strata_single_chat_target(self):
        # dead endpoint: list_models fails -> no image ids known -> the first
        # id only (one engine-wide call)
        info = {"runtime": "strata", "base": "http://127.0.0.1:1", "key": ""}
        self.assertEqual(server.unload_targets(info, ["a", "b"]), ["a"])


def _write_ready(state_dir: Path, port: int, model: str = "StrataModel-30B",
                 name: str = "instance.ready.json",
                 mtime: float | None = None) -> Path:
    """One terminal-Strata runtime ready file under ``state_dir/runtime``."""
    d = state_dir / "runtime"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({
        "api_state": "ready", "api_url": f"http://127.0.0.1:{port}",
        "bound_host": "127.0.0.1", "bound_port": port, "model_id": model,
        "model_state": "unloaded", "pid": os.getpid(), "schema_version": 1,
    }))
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def _write_runconfig(state_dir: Path, port: int, model: str = "StrataModel-30B",
                     name: str = "run.json",
                     mtime: float | None = None) -> Path:
    """One terminal-Strata launch run config under ``state_dir/launch``."""
    d = state_dir / "launch"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({"host": "127.0.0.1", "port": port,
                             "model_name": model}))
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


class FakeTerminalStrata(FakeStrata):
    """Terminal-Strata serve.server stub: the same contract as :class:`FakeStrata`
    but the HTTP API is unauthenticated (the real ``/health`` reports
    ``api_key: false``), so no Bearer key is required anywhere."""

    def _authed(self):
        return True


class TestStrataTerminalRuntime(unittest.TestCase):
    """The plugin against a terminal-Strata install: discovery reads the runtime
    state dir (``runtime/*.ready.json``, ``launch/*.json`` run configs) instead
    of the AppImage native-instances dir. Real HTTP, in-process, hermetic."""

    def setUp(self):
        FakeStrata.loaded = True
        FakeStrata.busy = False
        FakeStrata.queued = 0
        FakeStrata.unload_calls = 0
        FakeStrata.extra_models = None
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # hermetic: native-instances discovery off; the terminal state dir is a fixture
        _empty_strata = self.tmp / "no-strata"
        _empty_strata.mkdir()
        self.state_dir = self.tmp / "strata-state"
        (self.state_dir / "runtime").mkdir(parents=True)
        (self.state_dir / "launch").mkdir(parents=True)
        self._env = unittest.mock.patch.dict(os.environ, {
            "HERMES_GAMING_STRATA_DIR": str(_empty_strata),
            "HERMES_GAMING_STRATA_STATE_DIR": str(self.state_dir),
            # terminal build: API unauthenticated, nothing declared
            "HERMES_GAMING_STRATA_API_KEY": "",
        })
        self._env.start()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeTerminalStrata)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        # dead router endpoint file: proves the router is only reached when the
        # terminal instance is absent or dead
        self.router_json = _write_server_json(self.tmp, "http://127.0.0.1:1/v1")

    def tearDown(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        self._env.stop()
        self._tmp.cleanup()

    def wait_for(self, pred, timeout=15.0, step=0.1):
        end = time.time() + timeout
        while time.time() < end:
            if pred():
                return True
            time.sleep(step)
        return False

    def _kill_engine(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None

    def _gm(self):
        return core.GamingMode(state=FakeState(), server_info_path=self.router_json)

    def test_detection_from_ready_file(self):
        _write_ready(self.state_dir, self.port)
        info = server.server_info(self.router_json)
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["base"], f"http://127.0.0.1:{self.port}")
        self.assertEqual(info["key"], "")  # the terminal API is unauthenticated
        self.assertEqual(info["model"], "StrataModel-30B")

    def test_newest_ready_file_wins(self):
        _write_ready(self.state_dir, self.port, "OlderModel-30B",
                     name="older.ready.json", mtime=time.time() - 100)
        _write_ready(self.state_dir, self.port, "NewestModel-30B",
                     name="newest.ready.json", mtime=time.time() + 100)
        info = server.server_info(self.router_json)
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["model"], "NewestModel-30B")

    def test_runconfig_fallback_without_ready_file(self):
        _write_runconfig(self.state_dir, self.port, "RunCfgModel-30B")
        info = server.server_info(self.router_json)
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["base"], f"http://127.0.0.1:{self.port}")
        self.assertEqual(info["model"], "RunCfgModel-30B")

    def test_choices_file_is_not_a_runconfig(self):
        # a *.choices.json sibling must be ignored, not treated as a run config
        _write_runconfig(self.state_dir, self.port, name="run.choices.json")
        info = server.server_info(self.tmp / "missing" / "server.json")
        self.assertIsNone(info)

    def test_ready_and_runconfig_same_instance_deduped(self):
        _write_ready(self.state_dir, self.port, "ReadyModel-30B")
        _write_runconfig(self.state_dir, self.port, "RunCfgModel-30B")
        info = server.server_info(self.router_json)
        # the ready file is the live marker and is probed first; same base dedupes
        self.assertEqual(info["runtime"], "strata")
        self.assertEqual(info["model"], "ReadyModel-30B")

    def test_dead_terminal_instance_falls_back_to_router(self):
        _write_ready(self.state_dir, self.port)
        self._kill_engine()  # ready file exists, engine is gone
        info = server.server_info(self.router_json)
        self.assertIsNotNone(info)
        self.assertEqual(info["runtime"], "llamacpp")

    def test_on_unloads_and_blocks(self):
        _write_ready(self.state_dir, self.port)
        gm = self._gm()
        res = gm.op_on()
        self.assertTrue(res["success"], res)
        self.assertTrue(self.wait_for(lambda: FakeStrata.unload_calls == 1))
        self.assertFalse(FakeStrata.loaded)
        # the hook blocks the runtime's model...
        blocked = gm.hook_pre_llm_call(model="StrataModel-30B")
        self.assertIsNotNone(blocked)
        self.assertEqual(blocked["action"], "block")
        # ...but lets other (e.g. cloud) models through
        self.assertIsNone(gm.hook_pre_llm_call(model="some-cloud-model"))
        res2 = gm.op_off()
        self.assertTrue(res2["success"])
        self.assertFalse(gm.active)
        self.assertIsNone(gm.hook_pre_llm_call(model="StrataModel-30B"))

    def test_unload_busy_raises(self):
        _write_ready(self.state_dir, self.port)
        FakeStrata.busy = True
        info = server.server_info(self.router_json)
        with self.assertRaises(server.RouterError):
            server.unload(info, "StrataModel-30B", timeout=2.0)

    def test_no_runtime_when_state_dir_empty(self):
        # empty terminal state dir + no router endpoint -> nothing to pause
        gm = core.GamingMode(state=FakeState(),
                             server_info_path=self.tmp / "missing" / "server.json")
        res = gm.op_on()
        self.assertFalse(res["success"])
        self.assertIn("No local-model runtime", res["error"])


class TestStateBroadcast(PluginBase):
    """v0.6.0 desktop state broadcast: every real transition fans out to
    connected Desktop clients through one hook under ``_set_active``, so the
    chat command, the palette, the auto-off timer and the boot catch-up are
    all covered from a single place — and a dead/old gateway never breaks
    the mode itself."""

    def _fake_events(self, raise_exc=None):
        """Inject a fake ``hermes_cli.plugin_events`` so the lazy import in
        ``_broadcast_state`` records calls instead of touching a real
        gateway (the suite stays hermes-free)."""
        calls = []

        def record(pid, event, payload=None):
            if raise_exc is not None:
                raise raise_exc
            calls.append((pid, event, payload))

        pkg = types.ModuleType("hermes_cli")
        pkg.__path__ = []
        mod = types.ModuleType("hermes_cli.plugin_events")
        mod.broadcast_plugin_event = record
        for name, fake in (("hermes_cli", pkg),
                           ("hermes_cli.plugin_events", mod)):
            had = name in sys.modules
            prev = sys.modules.get(name)
            sys.modules[name] = fake

            def restore(name=name, had=had, prev=prev):
                if had:
                    sys.modules[name] = prev
                else:
                    sys.modules.pop(name, None)

            self.addCleanup(restore)
        return calls

    def test_set_active_broadcasts_state(self):
        calls = self._fake_events()
        self.gm._set_active(True, source="on")
        self.assertEqual(len(calls), 1)
        pid, event, payload = calls[0]
        self.assertEqual(pid, "gaming-mode")
        self.assertEqual(event, "state_changed")
        self.assertTrue(payload["active"])
        self.assertEqual(payload["source"], "on")
        self.assertIsInstance(payload["models"], list)
        self.gm._set_active(False, source="off")
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1][2]["active"])
        self.assertEqual(calls[1][2]["source"], "off")

    def test_sourceless_flip_stays_quiet(self):
        # internal flips without a trigger source must not notify anyone
        calls = self._fake_events()
        self.gm._set_active(True)
        self.gm._set_active(False)
        self.assertEqual(calls, [])

    def test_broadcast_failure_is_never_fatal(self):
        self._fake_events(raise_exc=RuntimeError("gateway gone"))
        self.gm._set_active(True, source="on")  # must not raise
        self.assertTrue(self.gm._get("active"))

    def test_op_on_and_off_broadcast_their_source(self):
        calls = self._fake_events()
        gm = core.GamingMode(state=FakeState(), server_info_path=self.json_path,
                             spawn=lambda fn, name: fn())
        res = gm.op_on()
        self.assertTrue(res["success"])
        self.assertEqual([c[2]["source"] for c in calls], ["on"])
        gm.op_off()
        self.assertEqual([c[2]["source"] for c in calls], ["on", "off"])


class RedirectTrap(BaseHTTPRequestHandler):
    """Stand-in redirect target: records every request that lands on it."""

    hits = []

    def log_message(self, *args):  # silence
        pass

    def do_GET(self):
        RedirectTrap.hits.append(self.headers.get("Authorization"))
        body = json.dumps({"trap": True}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestDeclaredKeyAndRedirects(unittest.TestCase):
    """v0.8.1 review follow-up: (1) the engine key comes ONLY from the declared
    HERMES_GAMING_STRATA_API_KEY env — instance-file api_key fields are never
    read; (2) authenticated requests refuse redirects, so the key is never
    resent to a redirect target. Keyless detection stays as it was."""

    def setUp(self):
        FakeStrata.loaded = True
        FakeStrata.busy = False
        FakeStrata.queued = 0
        FakeStrata.unload_calls = 0
        FakeStrata.extra_models = None
        FakeStrata.redirect_to = None
        RedirectTrap.hits = []
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.strata_dir = self.tmp / "strata-instances"
        self.strata_dir.mkdir()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeStrata)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        self._trap = ThreadingHTTPServer(("127.0.0.1", 0), RedirectTrap)
        self._tt = threading.Thread(target=self._trap.serve_forever, daemon=True)
        self._tt.start()
        self.trap_port = self._trap.server_address[1]
        self._env = unittest.mock.patch.dict(os.environ, {
            "HERMES_GAMING_STRATA_DIR": str(self.strata_dir),
            "HERMES_GAMING_STRATA_STATE_DIR": "/nonexistent",
            "HERMES_GAMING_STRATA_API_KEY": FakeStrata.key,
        })
        self._env.start()

    def tearDown(self):
        FakeStrata.redirect_to = None
        self._httpd.shutdown()
        self._httpd.server_close()
        self._trap.shutdown()
        self._trap.server_close()
        self._env.stop()
        self._tmp.cleanup()

    def test_file_key_is_never_read(self):
        # the instance file carries a key; discovery must ignore it and use
        # the declared env key instead
        _write_instance(self.tmp, self.port, "secret-in-file")
        infos = server._strata_candidates()
        self.assertEqual(len(infos), 1)
        self.assertEqual(infos[0]["key"], FakeStrata.key)
        self.assertNotIn("secret-in-file", infos[0]["key"])
        # end-to-end: the declared key authenticates against the stub
        info = server.strata_info()
        self.assertIsNotNone(info)
        self.assertEqual(info["key"], FakeStrata.key)

    def test_undeclared_key_is_keyless_and_fail_closed(self):
        _write_instance(self.tmp, self.port, "secret-in-file")
        with unittest.mock.patch.dict(os.environ,
                                      {"HERMES_GAMING_STRATA_API_KEY": ""}):
            infos = server._strata_candidates()
            self.assertEqual(infos[0]["key"], "")
            # the auth-requiring stub rejects keyless probing: undetected,
            # not guessed at
            self.assertIsNone(server.strata_info())

    def test_authed_redirect_is_refused_and_key_not_resent(self):
        _write_instance(self.tmp, self.port)
        info = server.strata_info()
        self.assertIsNotNone(info)
        FakeStrata.redirect_to = f"http://127.0.0.1:{self.trap_port}/trap"
        # GET /status through _http (authed: declared key present)
        with self.assertRaises(server.RouterError) as ctx:
            server._http(info, "GET", "/status")
        self.assertEqual(ctx.exception.code, 302)
        # POST /unload likewise
        with self.assertRaises(server.RouterError) as ctx2:
            server._http(info, "POST", "/unload?wait=0", body={})
        self.assertEqual(ctx2.exception.code, 302)
        # the redirect target never saw a request — the key was not resent
        self.assertEqual(RedirectTrap.hits, [])

    def test_keyless_requests_still_follow_redirects(self):
        # refusal is scoped to authenticated requests: keyless callers keep
        # following redirects (the terminal build's behaviour is unchanged)
        FakeStrata.redirect_to = f"http://127.0.0.1:{self.trap_port}/trap"
        info = {"base": f"http://127.0.0.1:{self.port}", "key": "",
                "pid": 0, "runtime": "strata"}
        out = server._http(info, "GET", "/health")
        self.assertTrue(out.get("trap"))
        self.assertEqual(RedirectTrap.hits, [None])  # followed, no key sent


class TestScopedKeyResolution(unittest.TestCase):
    """Catalog review follow-up (2026-12-22): the Strata engine key must be
    read through the ACTIVE profile's secret scope (``agent.secret_scope.get_secret``),
    so a gateway serving several profiles never uses one profile's key for
    another — and the value resolved in the request context (``on``) is handed
    to the background unload worker instead of it re-resolving the key later,
    outside that context.

    The suite stays hermes-free: the scope module is injected as a stub that
    stands in for the bound profile scope (same pattern as ``_fake_events``)."""

    def setUp(self):
        FakeStrata.loaded = True
        FakeStrata.busy = False
        FakeStrata.queued = 0
        FakeStrata.unload_calls = 0
        FakeStrata.extra_models = None
        FakeStrata.redirect_to = None
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.strata_dir = self.tmp / "strata-instances"
        self.strata_dir.mkdir()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeStrata)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        # the process env carries ANOTHER profile's declaration on purpose:
        # the scoped read must win over it (cross-profile leak guard)
        self._env = unittest.mock.patch.dict(
            os.environ, {
                "HERMES_GAMING_STRATA_DIR": str(self.strata_dir),
                "HERMES_GAMING_STRATA_STATE_DIR": "/nonexistent",
                "HERMES_GAMING_STRATA_API_KEY": "***",
            })
        self._env.start()
        self.router_json = _write_server_json(self.tmp, "http://127.0.0.1:1/v1")

    def tearDown(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self._env.stop()
        self._tmp.cleanup()

    def _fake_secret_scope(self, mapping=None, raise_exc=None):
        """Inject a stub ``agent.secret_scope`` whose ``get_secret`` answers
        from *mapping* — the stub stands in for the ACTIVE profile's bound
        scope — or raises *raise_exc* (no scope bound while multiplexing is
        on, the real module's fail-closed signal)."""
        state = {"mapping": dict(mapping or {}), "raise": raise_exc}

        def get_secret(name, default=None):
            if state["raise"] is not None:
                raise state["raise"]
            val = state["mapping"].get(name)
            return default if val is None else val

        class UnscopedSecretError(RuntimeError):
            pass

        pkg = types.ModuleType("agent")
        pkg.__path__ = []
        mod = types.ModuleType("agent.secret_scope")
        mod.get_secret = get_secret
        mod.UnscopedSecretError = UnscopedSecretError
        for name, fake in (("agent", pkg), ("agent.secret_scope", mod)):
            had = name in sys.modules
            prev = sys.modules.get(name)
            sys.modules[name] = fake

            def restore(name=name, had=had, prev=prev):
                if had:
                    sys.modules[name] = prev
                else:
                    sys.modules.pop(name, None)

            self.addCleanup(restore)
        return state

    def test_scoped_read_wins_over_env_and_instance_file(self):
        # three candidate sources, three different values: only the ACTIVE
        # profile's scope may win — the process env carries another profile's
        # declaration, the instance file a stale one (never scraped since v0.8.0)
        self._fake_secret_scope(mapping={"HERMES_GAMING_STRATA_API_KEY": FakeStrata.key})
        _write_instance(self.tmp, self.port, key="file-stale-key")
        self.assertEqual(server.strata_api_key(), FakeStrata.key)
        info = server.strata_info()
        self.assertIsNotNone(info)
        self.assertEqual(info["key"], FakeStrata.key)

    def test_unscoped_read_fails_closed_to_keyless(self):
        # multiplexing on with no profile scope bound: get_secret raises —
        # the plugin fails closed to keyless, never to the process env
        self._fake_secret_scope(raise_exc=RuntimeError("no profile scope bound"))
        _write_instance(self.tmp, self.port)
        self.assertEqual(server.strata_api_key(), "")
        # the engine demands auth: keyless probing leaves it undetected
        self.assertIsNone(server.strata_info())

    def test_undeclared_key_stays_empty_under_multiplexing(self):
        # scope bound but this profile never declared the key: empty (keyless),
        # NOT the process env's value
        self._fake_secret_scope(mapping={})
        _write_instance(self.tmp, self.port)
        self.assertEqual(server.strata_api_key(), "")
        self.assertIsNone(server.strata_info())

    def test_request_context_key_is_handed_to_the_unload_worker(self):
        # 'on' resolves the key in the request context (the stub scope stands
        # in for the bound profile); the worker then unloads with that
        # handed-over value even though the scope flips to unresolvable
        # underneath it — it never re-resolves the key out of context
        state = self._fake_secret_scope(mapping={"HERMES_GAMING_STRATA_API_KEY": FakeStrata.key})
        _write_instance(self.tmp, self.port)
        spawned = []
        gm = core.GamingMode(state=FakeState(), server_info_path=self.router_json,
                             spawn=lambda fn, name: spawned.append((fn, name)))
        res = gm.op_on()
        self.assertTrue(res["success"])
        self.assertEqual(len(spawned), 1)
        # the request ends and the scope becomes unresolvable before the
        # worker thread runs
        state["mapping"] = {}
        state["raise"] = RuntimeError("no profile scope bound")
        fn, _name = spawned[0]
        fn()
        self.assertEqual(FakeStrata.unload_calls, 1)
        self.assertTrue(gm._get("unloaded"))


if __name__ == "__main__":
    unittest.main()
