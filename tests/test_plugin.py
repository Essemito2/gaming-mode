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
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # hermetic: no real Strata instances may leak into these llama.cpp tests
        _empty_strata = self.tmp / "no-strata"
        _empty_strata.mkdir()
        _strata_env = unittest.mock.patch.dict(
            os.environ, {"HERMES_GAMING_STRATA_DIR": str(_empty_strata)})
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
        self.assertIn("No local model runtime", res["error"])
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
        # off resumes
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
        # hermetic: recovery must not detect a real Strata engine
        _env = unittest.mock.patch.dict(os.environ, {"HERMES_GAMING_STRATA_DIR": "/nonexistent"})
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
        self.assertIn("TestModel-7B (unloaded)", out)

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
        self.assertIn("No local model runtime", out)


class TestToolAdapter(PluginBase):

    def test_tool_json(self):
        out = self.gm.handle_tool({"command": "status"})
        data = json.loads(out)
        self.assertTrue(data["success"])
        self.assertIn("state", data)

    def test_tool_bad_hour(self):
        data = json.loads(self.gm.handle_tool({"command": "auto", "hour": 25}))
        self.assertFalse(data["success"])
        data = json.loads(self.gm.handle_tool({"command": "auto", "hour": "seven"}))
        self.assertFalse(data["success"])

    def test_tool_minute(self):
        data = json.loads(self.gm.handle_tool({"command": "auto", "hour": 5, "minute": 30}))
        self.assertTrue(data["success"])
        self.assertEqual(self.gm.auto_minutes, 5 * 60 + 30)
        data = json.loads(self.gm.handle_tool({"command": "auto", "minute": 5}))
        self.assertTrue(data["success"])
        self.assertEqual(self.gm.auto_minutes, 5)

    def test_tool_bad_minute(self):
        data = json.loads(self.gm.handle_tool({"command": "auto", "hour": 5, "minute": 60}))
        self.assertFalse(data["success"])
        data = json.loads(self.gm.handle_tool({"command": "auto", "hour": 5, "minute": "xx"}))
        self.assertFalse(data["success"])

    def test_tool_off(self):
        data = json.loads(self.gm.handle_tool({"command": "off"}))
        self.assertTrue(data["success"])
        self.assertIn("already OFF", data["message"])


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


class TestInFlightStop(PluginBase):
    """v0.3.0 / Hermes 1.0.0: ``on`` stops the caller's running *local-model*
    turn with the same hard interrupt the Stop button uses (paused, not lost),
    before unloading. Cloud-model turns are never interrupted."""

    class FakeRunner:
        def __init__(self):
            self._agents = {}
            self.sentinel = object()

        @property
        def _running_agents(self):
            return self._agents

        def _running_agent_items(self):
            return list(self._agents.items())

    class FakeAgent:
        def __init__(self, model, session_id=None):
            self.model = model
            self.session_id = session_id
            self.interrupts = []
            self._on_stop = None

        def hard_interrupt(self, message=None):
            self.interrupts.append(message)
            if self._on_stop is not None:
                self._on_stop()

    class RefactoredRunner:
        """Mimics the refactored Hermes 1.0.0 runner (SessionState): the
        ``_running_agents`` attribute is a dict-*like* view that is NOT a
        ``dict`` (a ``SessionFieldView`` with ``__slots__``), and the live
        pairs only come from ``_running_agent_items()``. This is the v0.3.2
        regression seam: the old ``isinstance(agents, dict)`` check silently
        no-opped against exactly this shape while the dict-based fakes kept
        passing."""

        class _View:
            __slots__ = ("_runner",)

            def __init__(self, runner):
                self._runner = runner

            def __getitem__(self, key):
                return self._runner._agents[key]

            def __contains__(self, key):
                return key in self._runner._agents

        def __init__(self):
            self._agents = {}
            self.sentinel = object()

        @property
        def _running_agents(self):
            return self._View(self)

        def _running_agent_items(self):
            return list(self._agents.items())

    @contextlib.contextmanager
    def _fake_gateway(self, runner):
        import types
        pkg = types.ModuleType("gateway")
        run = types.ModuleType("gateway.run")
        # the live-runner reference the core resolves through (gateway.run
        # sets it to a weakref of the runner when the gateway starts)
        run._gateway_runner_ref = lambda: runner
        run._AGENT_PENDING_SENTINEL = runner.sentinel
        pkg.run = run
        saved = {name: sys.modules.get(name) for name in ("gateway", "gateway.run")}
        sys.modules["gateway"] = pkg
        sys.modules["gateway.run"] = run
        try:
            yield
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod

    def _gm(self, spawn_inline=True):
        spawn = (lambda fn, name: fn()) if spawn_inline else None
        return core.GamingMode(state=FakeState(), server_info_path=self.json_path,
                               spawn=spawn)

    def _gm_with_models(self):
        gm = self._gm()
        gm._set("models", ["TestModel-7B"])
        return gm

    def test_local_turn_running_no_gateway(self):
        gm = self._gm_with_models()
        # no fake gateway: _gateway_runner() must return None -> not running
        with unittest.mock.patch.object(core, "_gateway_runner", return_value=None):
            self.assertFalse(gm._local_turn_running())

    def test_local_turn_running_by_agent_model(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        with self._fake_gateway(runner):
            self.assertFalse(gm._local_turn_running())
            agent = self.FakeAgent("TestModel-7B")
            runner._agents["telegram:1:main"] = agent
            self.assertTrue(gm._local_turn_running())
            # cloud-model turn: no VRAM at stake
            runner._agents.clear()
            runner._agents["telegram:2:main"] = self.FakeAgent("claude-sonnet-4")
            self.assertFalse(gm._local_turn_running())
            # None agents are skipped
            runner._agents.clear()
            runner._agents["telegram:3:main"] = None
            self.assertFalse(gm._local_turn_running())

    def test_local_turn_running_pending_counts(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        with self._fake_gateway(runner):
            runner._agents["telegram:4:main"] = runner.sentinel
            self.assertTrue(gm._local_turn_running())

    def test_interrupt_session_without_ids_is_noop(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        agent = self.FakeAgent("TestModel-7B", session_id="sid-x")
        runner._agents["telegram:5:main"] = agent
        with self._fake_gateway(runner):
            self.assertIsNone(gm._interrupt_session({}))
            self.assertIsNone(gm._interrupt_session({"other": "x"}))
            self.assertEqual(agent.interrupts, [])

    def test_interrupt_session_no_runner_is_noop(self):
        gm = self._gm_with_models()
        with unittest.mock.patch.object(core, "_gateway_runner", return_value=None):
            self.assertIsNone(
                gm._interrupt_session({"session_key": "telegram:6:main"}))

    def test_interrupt_session_local_agent_by_key(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        agent = self.FakeAgent("TestModel-7B", session_id="sid-1")
        runner._agents["telegram:1:main"] = agent
        with self._fake_gateway(runner):
            note = gm._interrupt_session({"session_key": "telegram:1:main"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_interrupt_session_local_agent_by_session_id(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        # the session map may key the agent by a detached "running" key
        agent = self.FakeAgent("TestModel-7B", session_id="sid-9")
        runner._agents["detached:running:xyz"] = agent
        with self._fake_gateway(runner):
            note = gm._interrupt_session({"session_key": "telegram:9:main",
                                          "session_id": "sid-9"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_interrupt_session_cloud_agent_not_touched(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        agent = self.FakeAgent("claude-sonnet-4", session_id="sid-c")
        runner._agents["telegram:7:main"] = agent
        with self._fake_gateway(runner):
            self.assertIsNone(gm._interrupt_session(
                {"session_key": "telegram:7:main", "session_id": "sid-c"}))
        self.assertEqual(agent.interrupts, [])

    def test_interrupt_session_agent_without_interrupt_api(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        class NoABI:
            model = "TestModel-7B"
            session_id = "sid-n"
        runner._agents["telegram:8:main"] = NoABI()
        with self._fake_gateway(runner):
            note = gm._interrupt_session({"session_key": "telegram:8:main"})
        self.assertIn("could not be stopped", note)

    def test_interrupt_session_pending_adopts_then_stops(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        runner._agents["telegram:10:main"] = runner.sentinel
        agent = self.FakeAgent("TestModel-7B", session_id="sid-10")
        threading.Timer(0.5, lambda: runner._agents.__setitem__("telegram:10:main", agent)).start()
        with self._fake_gateway(runner):
            note = gm._interrupt_session({"session_key": "telegram:10:main"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_interrupt_session_pending_never_adopts(self):
        gm = self._gm_with_models()
        runner = self.FakeRunner()
        runner._agents["telegram:11:main"] = runner.sentinel
        with unittest.mock.patch.object(core, "INTERRUPT_WAIT_S", 0.6), \
             unittest.mock.patch.object(core, "INTERRUPT_POLL_S", 0.2):
            with self._fake_gateway(runner):
                self.assertIsNone(gm._interrupt_session(
                    {"session_key": "telegram:11:main"}))

    def test_op_on_stops_running_local_turn(self):
        runner = self.FakeRunner()
        key = "telegram:1:main"
        agent = self.FakeAgent("TestModel-7B", session_id="sid-1")
        # the real gateway removes the agent once the interrupted turn ends;
        # emulate that so the unload wait can see the session clear
        agent._on_stop = lambda: runner._agents.pop(key, None)
        runner._agents[key] = agent
        gm = self._gm()
        with self._fake_gateway(runner):
            res = gm.op_on(kwargs={"session_key": key, "session_id": "sid-1"})
        self.assertTrue(res["success"])
        self.assertIn("stopped", res["message"])
        self.assertTrue(gm.active)
        self.assertEqual(len(agent.interrupts), 1)
        self.assertTrue(self.wait_for(lambda: gm.unloaded),
                        "model was never unloaded after the turn stop")
        self.assertEqual(FakeRouter.unload_calls, 1)
        self.assertEqual(gm._get("stopped_session_key"), key)
        # off reports the paused chat
        res2 = gm.op_off()
        self.assertIn("telegram:1:main", res2["message"])
        self.assertIsNone(gm._get("stopped_session_key"))

    def test_op_on_keeps_cloud_turn(self):
        runner = self.FakeRunner()
        agent = self.FakeAgent("claude-sonnet-4", session_id="sid-c")
        runner._agents["telegram:2:main"] = agent
        gm = self._gm()
        with self._fake_gateway(runner):
            res = gm.op_on(kwargs={"session_key": "telegram:2:main",
                                   "session_id": "sid-c"})
        self.assertTrue(res["success"])
        self.assertNotIn("stopped", res["message"])
        self.assertEqual(agent.interrupts, [])
        self.assertIsNone(gm._get("stopped_session_key"))
        self.assertTrue(self.wait_for(lambda: gm.unloaded))

    def test_op_on_without_gateway_keeps_old_behaviour(self):
        gm = self._gm()
        with unittest.mock.patch.object(core, "_gateway_runner", return_value=None):
            res = gm.op_on(kwargs={"session_key": "telegram:3:main"})
        self.assertTrue(res["success"])
        self.assertNotIn("stopped", res["message"])
        self.assertIsNone(gm._get("stopped_session_key"))

    def test_interrupt_agent_tool_path(self):
        gm = self._gm_with_models()
        agent = self.FakeAgent("TestModel-7B")
        note = gm._interrupt_agent(agent)
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)
        # cloud-model agent: never stopped
        cloud = self.FakeAgent("claude-sonnet-4")
        self.assertIsNone(gm._interrupt_agent(cloud))
        self.assertEqual(cloud.interrupts, [])
        self.assertIsNone(gm._interrupt_agent(None))

    def test_format_status_shows_paused_work(self):
        gm = self._gm()
        gm._set("stopped_session_key", "telegram:1:main")
        out = gm.handle_command("status")
        self.assertIn("telegram:1:main", out)
        gm._set("stopped_session_key", None)
        self.assertNotIn("telegram:1:main", gm.handle_command("status"))

    # v0.3.2: the refactored 1.0.0 runner exposes a dict-like (non-dict)
    # ``_running_agents`` view; the in-flight stop must work through
    # ``_running_agent_items()`` against exactly that shape.
    def test_interrupt_session_refactored_runner_by_key(self):
        gm = self._gm_with_models()
        runner = self.RefactoredRunner()
        agent = self.FakeAgent("TestModel-7B", session_id="sid-r1")
        runner._agents["agent:main:local:dm:x"] = agent
        with self._fake_gateway(runner):
            note = gm._interrupt_session(
                {"session_key": "agent:main:local:dm:x", "session_id": "sid-r1"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_interrupt_session_refactored_runner_by_session_id(self):
        gm = self._gm_with_models()
        runner = self.RefactoredRunner()
        # the session map may key the agent by a detached "running" key
        agent = self.FakeAgent("TestModel-7B", session_id="sid-r2")
        runner._agents["detached:running:xyz"] = agent
        with self._fake_gateway(runner):
            note = gm._interrupt_session(
                {"session_key": "agent:main:telegram:dm:1", "session_id": "sid-r2"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_interrupt_session_refactored_runner_pending_adopts(self):
        gm = self._gm_with_models()
        runner = self.RefactoredRunner()
        runner._agents["agent:main:local:dm:p"] = runner.sentinel
        agent = self.FakeAgent("TestModel-7B", session_id="sid-r3")
        threading.Timer(0.5, lambda: runner._agents.__setitem__("agent:main:local:dm:p", agent)).start()
        with self._fake_gateway(runner):
            note = gm._interrupt_session(
                {"session_key": "agent:main:local:dm:p", "session_id": "sid-r3"})
        self.assertIn("stopped", note)
        self.assertEqual(len(agent.interrupts), 1)

    def test_local_turn_running_refactored_runner(self):
        gm = self._gm_with_models()
        runner = self.RefactoredRunner()
        with self._fake_gateway(runner):
            self.assertFalse(gm._local_turn_running())
            runner._agents["k1"] = self.FakeAgent("TestModel-7B")
            self.assertTrue(gm._local_turn_running())
            runner._agents["k1"] = runner.sentinel
            self.assertTrue(gm._local_turn_running())
            runner._agents["k2"] = self.FakeAgent("claude-sonnet-4")
            runner._agents.pop("k1")
            self.assertFalse(gm._local_turn_running())


class TestAutoResume(PluginBase):
    """v0.3.1: when gaming mode ends (``off`` / auto-off / boot catch-up) the
    paused sessions get an injected ``continue`` user message so the work
    resumes without the user pinging every chat. Covered end-to-end."""

    class FakeCtx:
        def __init__(self, ok=True, raise_exc=False):
            self.ok = ok
            self.raise_exc = raise_exc
            self.calls = []

        def inject_message(self, content, role="user", **kw):
            if self.raise_exc:
                raise RuntimeError("injection exploded")
            self.calls.append((content, dict(kw)))
            return self.ok

    class FakeRunner:
        def __init__(self):
            self._agents = {}
            self.sentinel = object()

        @property
        def _running_agents(self):
            # _interrupt_session reads the live session map through this
            return self._agents

        def _running_agent_items(self):
            return list(self._agents.items())

    class FakeAgent:
        def __init__(self, model, session_id=None):
            self.model = model
            self.session_id = session_id
            self.interrupts = []
            self._on_stop = None

        def hard_interrupt(self, message=None):
            self.interrupts.append(message)
            if self._on_stop is not None:
                self._on_stop()

    @contextlib.contextmanager
    def _fake_gateway(self, runner):
        import types
        pkg = types.ModuleType("gateway")
        run = types.ModuleType("gateway.run")
        # the live-runner reference core resolves (gateway.run points it at a
        # weakref of the runner when the gateway starts)
        run._gateway_runner_ref = lambda: runner
        run._AGENT_PENDING_SENTINEL = runner.sentinel
        pkg.run = run
        saved = {name: sys.modules.get(name) for name in ("gateway", "gateway.run")}
        sys.modules["gateway"] = pkg
        sys.modules["gateway.run"] = run
        try:
            yield
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod

    def _gm(self, ctx=None):
        def inline(fn, name):
            fn()
        return core.GamingMode(state=FakeState(), server_info_path=self.json_path,
                               spawn=inline, ctx=ctx)

    # ---- paused_sessions / _record_paused / _clear_paused ----

    def test_paused_sessions_reads_list_and_legacy(self):
        gm = self._gm()
        gm._set("stopped_sessions", [
            {"key": "telegram:1:main", "id": "sid-1"},
            {"key": "telegram:2:main"},
        ])
        self.assertEqual(gm.paused_sessions, [
            {"key": "telegram:1:main", "id": "sid-1"},
            {"key": "telegram:2:main", "id": None},
        ])
        # pre-0.3.1 single key merges in when not already listed
        gm._set("stopped_session_key", "telegram:3:main")
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:1:main", "telegram:2:main", "telegram:3:main"])
        # ...but never duplicated
        gm2 = self._gm()
        gm2._set("stopped_sessions", [{"key": "telegram:9:main", "id": "s"}])
        gm2._set("stopped_session_key", "telegram:9:main")
        self.assertEqual([e["key"] for e in gm2.paused_sessions], ["telegram:9:main"])
        # junk entries (non-dict, blank key) are filtered out
        gm3 = self._gm()
        gm3._set("stopped_sessions", ["junk", None, {"key": "  "}, {"key": "ok:1"}])
        self.assertEqual([e["key"] for e in gm3.paused_sessions], ["ok:1"])

    def test_record_paused_dedupes_and_mirrors_key(self):
        gm = self._gm()
        gm._record_paused("telegram:1:main", "sid-1")
        gm._record_paused("telegram:2:main")
        # the legacy single key mirrors the FIRST paused chat only
        self.assertEqual(gm._get("stopped_session_key"), "telegram:1:main")
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:1:main", "telegram:2:main"])
        # re-recording an existing key backfills a missing id, no duplicate
        gm._record_paused("telegram:2:main", "sid-2")
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:1:main", "telegram:2:main"])
        self.assertEqual(gm.paused_sessions[1]["id"], "sid-2")
        # invalid keys are a no-op
        gm._record_paused("")
        gm._record_paused(None)
        self.assertEqual(len(gm.paused_sessions), 2)

    def test_clear_paused_wipes_both(self):
        gm = self._gm()
        gm._record_paused("telegram:1:main", "sid-1")
        gm._clear_paused()
        self.assertEqual(gm.paused_sessions, [])
        self.assertIsNone(gm._get("stopped_session_key"))

    # ---- op_off auto-resume ----

    def test_op_off_resumes_paused_with_ctx(self):
        ctx = self.FakeCtx(ok=True)
        gm = self._gm(ctx=ctx)
        gm._set_active(True, unloaded=True, note="")
        gm._set("stopped_sessions", [{"key": "telegram:1:main", "id": "sid-1"}])
        res = gm.op_off()
        self.assertTrue(res["success"])
        self.assertFalse(gm.active)
        # the paused list was cleared
        self.assertEqual(gm.paused_sessions, [])
        self.assertIsNone(gm._get("stopped_session_key"))
        # the continue message was injected into the paused chat
        self.assertEqual(len(ctx.calls), 1)
        self.assertEqual(ctx.calls[0][1], {"session_key": "telegram:1:main"})
        self.assertIn("resumes automatically", res["message"])

    def test_op_off_denied_without_ctx(self):
        gm = self._gm()  # no ctx -> injection is impossible
        gm._set_active(True, unloaded=True, note="")
        gm._set("stopped_sessions", [{"key": "telegram:1:main", "id": "sid-1"}])
        res = gm.op_off()
        self.assertTrue(res["success"])
        self.assertEqual(gm.paused_sessions, [])
        self.assertIn("not possible", res["message"])

    def test_op_off_injection_crash_is_denied(self):
        ctx = self.FakeCtx(ok=True, raise_exc=True)
        gm = self._gm(ctx=ctx)
        gm._set_active(True, unloaded=True, note="")
        gm._set("stopped_sessions", [{"key": "telegram:1:main", "id": "sid-1"}])
        res = gm.op_off()
        self.assertTrue(res["success"])  # a crash must not break `off`
        self.assertIn("not possible", res["message"])
        self.assertEqual(ctx.calls, [])

    def test_op_off_skips_already_running(self):
        ctx = self.FakeCtx(ok=True)
        gm = self._gm(ctx=ctx)
        gm._set_active(True, unloaded=True, note="")
        gm._set("stopped_sessions", [{"key": "telegram:1:main", "id": "sid-1"}])
        runner = self.FakeRunner()
        # the user already resumed it by hand -> a turn is running on that key
        runner._agents["telegram:1:main"] = self.FakeAgent("TestModel-7B",
                                                           session_id="sid-1")
        with self._fake_gateway(runner):
            res = gm.op_off()
        self.assertEqual(ctx.calls, [])  # no injection for the running one
        self.assertIn("Already resumed by hand", res["message"])

    # ---- _session_running ----

    def test_session_running(self):
        gm = self._gm()
        entry = {"key": "telegram:1:main", "id": "sid-1"}
        # no gateway runner -> never "running"
        self.assertFalse(gm._session_running(entry))
        runner = self.FakeRunner()
        with self._fake_gateway(runner):
            # matched by session key (a live turn)
            runner._agents["telegram:1:main"] = self.FakeAgent("TestModel-7B")
            self.assertTrue(gm._session_running(entry))
            # matched by session id on a detached key
            runner._agents.clear()
            runner._agents["detached:xyz"] = self.FakeAgent("TestModel-7B",
                                                            session_id="sid-9")
            self.assertTrue(gm._session_running({"key": "telegram:9:main",
                                                 "id": "sid-9"}))
            # this session's pending (starting) turn counts
            runner._agents.clear()
            runner._agents["telegram:2:main"] = runner.sentinel
            self.assertTrue(gm._session_running({"key": "telegram:2:main",
                                                 "id": None}))
            # another session's pending sentinel does NOT count
            runner._agents.clear()
            runner._agents["telegram:8:main"] = runner.sentinel
            self.assertFalse(gm._session_running({"key": "telegram:8:other",
                                                  "id": None}))
            # an unrelated running turn does not count
            runner._agents.clear()
            runner._agents["telegram:7:main"] = self.FakeAgent("TestModel-7B",
                                                               session_id="sid-other")
            self.assertFalse(gm._session_running({"key": "telegram:3:main",
                                                  "id": "sid-3"}))

    # ---- status: multiple paused chats ----

    def test_status_shows_multiple_paused(self):
        gm = self._gm()
        gm._set("stopped_sessions", [
            {"key": "telegram:1:main", "id": None},
            {"key": "api_server:web", "id": None},
        ])
        out = gm.handle_command("status")
        self.assertIn("2 chats", out)
        self.assertIn("telegram:1:main", out)
        self.assertIn("api_server:web", out)

    # ---- end-to-end: on stops+records, off resumes ----

    def test_on_off_full_cycle_resumes(self):
        ctx = self.FakeCtx(ok=True)
        gm = self._gm(ctx=ctx)
        runner = self.FakeRunner()
        key = "telegram:1:main"
        agent = self.FakeAgent("TestModel-7B", session_id="sid-1")
        agent._on_stop = lambda: runner._agents.pop(key, None)
        runner._agents[key] = agent
        with self._fake_gateway(runner):
            out = gm.op_on(kwargs={"session_key": key, "session_id": "sid-1"})
        self.assertTrue(out["success"])
        self.assertTrue(gm.active)
        self.assertEqual(len(agent.interrupts), 1)
        # the paused chat was recorded ...
        self.assertEqual([e["key"] for e in gm.paused_sessions], [key])
        self.assertEqual(gm._get("stopped_session_key"), key)
        # ...and off auto-resumes it with exactly one injected continue
        res = gm.op_off()
        self.assertTrue(res["success"])
        self.assertEqual(len(ctx.calls), 1)
        self.assertEqual(ctx.calls[0][1], {"session_key": key})


class TestStopAllLocal(PluginBase):
    """v0.4.0: ``on`` stops every running local-model turn in *all* chats
    (not just the caller's) and records each so ``off`` auto-resumes them.
    Cloud-model turns and pending (starting) turns are left alone."""

    def _gm(self, spawn_inline=True):
        return TestInFlightStop._gm(self, spawn_inline)

    def _gm_with_models(self):
        gm = self._gm()
        gm._set("models", ["TestModel-7B"])
        return gm

    def _fake_gateway(self, runner):
        return TestInFlightStop._fake_gateway(self, runner)

    def test_stop_all_stops_only_other_local_chats(self):
        FR = TestInFlightStop
        runner = FR.FakeRunner()
        agent_a = FR.FakeAgent("TestModel-7B", session_id="sid-a")
        agent_b = FR.FakeAgent("TestModel-7B", session_id="sid-b")
        agent_c = FR.FakeAgent("cloud-model", session_id="sid-c")
        runner._agents["telegram:A:main"] = agent_a
        runner._agents["telegram:B:main"] = agent_b
        runner._agents["telegram:C:main"] = agent_c
        runner._agents["telegram:D:pending"] = runner.sentinel
        runner._agents["telegram:E:none"] = None
        gm = self._gm_with_models()
        with self._fake_gateway(runner):
            stopped = gm._stop_all_local_turns({"telegram:A:main"}, {"sid-a"})
        self.assertEqual(stopped, ["telegram:B:main"])
        self.assertEqual(agent_a.interrupts, [])  # caller excluded
        self.assertEqual(len(agent_b.interrupts), 1)
        self.assertEqual(agent_c.interrupts, [])  # cloud untouched
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:B:main"])

    def test_stop_all_without_runner_is_empty(self):
        gm = self._gm_with_models()
        with unittest.mock.patch.object(core, "_gateway_runner",
                                        return_value=None):
            self.assertEqual(gm._stop_all_local_turns(set(), set()), [])

    def test_stop_all_skips_caller_under_detached_key(self):
        FR = TestInFlightStop
        runner = FR.FakeRunner()
        # the caller's running turn under a detached key (only its
        # session_id identifies it), plus another local chat
        caller = FR.FakeAgent("TestModel-7B", session_id="sid-a")
        other = FR.FakeAgent("TestModel-7B", session_id="sid-b")
        runner._agents["running:sid-a:main"] = caller
        runner._agents["telegram:B:main"] = other
        gm = self._gm_with_models()
        with self._fake_gateway(runner):
            stopped = gm._stop_all_local_turns(set(), {"sid-a"})
        self.assertEqual(stopped, ["telegram:B:main"])
        self.assertEqual(caller.interrupts, [])
        self.assertEqual(len(other.interrupts), 1)

    def test_stop_all_interrupt_failure_not_fatal(self):
        FR = TestInFlightStop
        runner = FR.FakeRunner()

        class Boom(FR.FakeAgent):
            def hard_interrupt(self, message=None):
                raise RuntimeError("boom")

        bad = Boom("TestModel-7B", session_id="sid-x")
        good = FR.FakeAgent("TestModel-7B", session_id="sid-y")
        runner._agents["telegram:X:main"] = bad
        runner._agents["telegram:Y:main"] = good
        gm = self._gm_with_models()
        with self._fake_gateway(runner):
            stopped = gm._stop_all_local_turns(set(), set())
        # the failed one is NOT recorded (nothing was paused); the good one
        # still is, and the failure must not abort the loop
        self.assertEqual(stopped, ["telegram:Y:main"])
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:Y:main"])

    def test_stop_all_with_refactored_runner(self):
        FR = TestInFlightStop
        runner = FR.RefactoredRunner()
        agent_b = FR.FakeAgent("TestModel-7B", session_id="sid-b")
        runner._agents["telegram:B:main"] = agent_b
        gm = self._gm_with_models()
        with self._fake_gateway(runner):
            stopped = gm._stop_all_local_turns(set(), set())
        self.assertEqual(stopped, ["telegram:B:main"])
        self.assertEqual(len(agent_b.interrupts), 1)
        self.assertEqual([e["key"] for e in gm.paused_sessions],
                         ["telegram:B:main"])

    def test_on_stops_all_other_chats_and_off_resumes_them(self):
        """Full cycle: on (from chat A) pauses A + B + C (local), leaves D
        (cloud); off auto-resumes A, B and C."""
        FR = TestInFlightStop
        runner = FR.FakeRunner()
        agent_a = FR.FakeAgent("TestModel-7B", session_id="sid-a")
        agent_b = FR.FakeAgent("TestModel-7B", session_id="sid-b")
        agent_c = FR.FakeAgent("TestModel-7B", session_id="sid-c")
        agent_d = FR.FakeAgent("cloud-model", session_id="sid-d")
        for key, ag in (("telegram:A:main", agent_a),
                        ("telegram:B:main", agent_b),
                        ("telegram:C:main", agent_c),
                        ("telegram:D:main", agent_d)):
            # a stopped turn leaves the session map
            ag._on_stop = lambda k=key: runner._agents.pop(k, None)
            runner._agents[key] = ag
        gm = core.GamingMode(state=FakeState(),
                             server_info_path=self.json_path,
                             spawn=(lambda fn, name: fn()),
                             ctx=TestAutoResume.FakeCtx(ok=True))
        with self._fake_gateway(runner):
            res = gm.op_on(kwargs={"session_key": "telegram:A:main",
                                   "session_id": "sid-a"})
        self.assertTrue(res["success"])
        self.assertTrue(gm.active)
        self.assertEqual(len(agent_a.interrupts), 1)  # the caller
        self.assertEqual(len(agent_b.interrupts), 1)  # other local chats
        self.assertEqual(len(agent_c.interrupts), 1)
        self.assertEqual(agent_d.interrupts, [])  # cloud untouched
        self.assertIn("paused", res["message"].lower())
        self.assertIn("telegram:B:main", res["message"])
        self.assertIn("telegram:C:main", res["message"])
        self.assertNotIn("telegram:D:main", res["message"])
        # all three recorded for auto-resume
        self.assertEqual(sorted(e["key"] for e in gm.paused_sessions),
                         ["telegram:A:main", "telegram:B:main",
                          "telegram:C:main"])
        self.assertTrue(self.wait_for(lambda: gm.unloaded),
                        "model was never unloaded after the turn stops")
        # off auto-resumes every paused chat (ctx was given at construction)
        res2 = gm.op_off()
        self.assertTrue(res2["success"])
        ctx = gm._ctx
        resumed = sorted(kw["session_key"] for _c, kw in ctx.calls)
        self.assertEqual(resumed, ["telegram:A:main", "telegram:B:main",
                                   "telegram:C:main"])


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

    def log_message(self, *args):  # silence
        pass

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
            self._send(200, {"status": "ok", "loaded": FakeStrata.loaded,
                             "service": "strata"})
        elif p == "/status":
            if not self._authed():
                self._send(401, {"error": "authentication_error"})
                return
            self._send(200, {"busy": FakeStrata.busy, "queued": FakeStrata.queued,
                             "phase": "generating" if FakeStrata.busy else "idle"})
        elif p == "/v1/models":
            if not self._authed():
                self._send(401, {"error": "authentication_error"})
                return
            st = "loaded" if FakeStrata.loaded else "unloaded"
            self._send(200, {"data": [{"id": "StrataModel-30B",
                                       "status": {"value": st}}]})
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
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.strata_dir = self.tmp / "strata-instances"
        self.strata_dir.mkdir()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeStrata)
        self._t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._t.start()
        self.port = self._httpd.server_address[1]
        self._env = unittest.mock.patch.dict(
            os.environ, {"HERMES_GAMING_STRATA_DIR": str(self.strata_dir)})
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
        # off resumes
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
        self.assertIn("No local model runtime", res["error"])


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
        self.assertEqual(payload["paused"], 0)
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


if __name__ == "__main__":
    unittest.main()
