"""Tests for gaming.dashboard_status (dashboard badge payload).

Pure-dict tests: no gateway, no Hermes imports, no real state file needed.
"""
import datetime
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaming import dashboard_status  # noqa: E402
from gaming.core import GamingMode  # noqa: E402


class DashboardStatusTest(unittest.TestCase):
    def _state(self, **overrides):
        st = {
            "active": False,
            "since": 0,
            "models": ["Qwen3.8-27B-UD-Q4_K_M"],
            "unloaded": False,
            "auto_minutes": None,
            "note": "",
        }
        st.update(overrides)
        return st

    def _active(self, since_ago_s: float = 120, auto_minutes: int = 23 * 60 + 30):
        return self._state(active=True, since=time.time() - since_ago_s,
                           auto_minutes=auto_minutes)

    def test_inactive_defaults(self):
        payload = dashboard_status.build_status(self._state())
        self.assertFalse(payload["active"])
        self.assertIsNone(payload["since_ts"])
        self.assertEqual(payload["auto_off"], "off")
        self.assertIsNone(payload["auto_off_ts"])
        self.assertIsNone(payload["auto_off_local"])
        self.assertEqual(payload["models"], ["Qwen3.8-27B-UD-Q4_K_M"])
        self.assertEqual(payload["unloaded"], False)

    def test_inactive_with_auto_scheduled(self):
        # Auto-off configured but mode OFF: the schedule is visible, there is
        # no live deadline (the loop fires on the next session start).
        payload = dashboard_status.build_status(
            self._state(auto_minutes=23 * 60 + 30))
        self.assertEqual(payload["auto_off"], "23:30")
        self.assertIsNone(payload["auto_off_ts"])

    def test_midnight_schedule_is_valid(self):
        # auto_minutes=0 is a real 00:00 schedule, not "off" (None is off).
        payload = dashboard_status.build_status(self._state(auto_minutes=0))
        self.assertEqual(payload["auto_off"], "00:00")

    def test_active_with_auto_deadline(self):
        payload = dashboard_status.build_status(self._active())
        self.assertTrue(payload["active"])
        self.assertIsNotNone(payload["since_ts"])
        self.assertEqual(payload["auto_off"], "23:30")
        self.assertIsNotNone(payload["auto_off_ts"])
        # Deadline = first 23:30 after `since`, i.e. in the future.
        self.assertGreater(payload["auto_off_ts"], time.time() - 60)
        # Local HH:MM of the deadline matches the 23:30 schedule.
        self.assertEqual(payload["auto_off_local"], "23:30")

    def test_active_auto_deadline_rolls_to_next_day(self):
        # A session started AFTER the 23:30 schedule must roll its deadline
        # to the next day, not the one that already passed today. Robust at
        # any wall-clock time (the anchor day is chosen relative to now).
        now = datetime.datetime.now().replace(microsecond=0)
        since_dt = now.replace(hour=23, minute=40, second=0, microsecond=0)
        if since_dt <= now:
            since_dt += datetime.timedelta(days=1)
        since = since_dt.timestamp()
        payload = dashboard_status.build_status(self._active(
            since_ago_s=time.time() - since, auto_minutes=23 * 60 + 30))
        expected = (since_dt + datetime.timedelta(days=1)).replace(
            hour=23, minute=30)
        self.assertAlmostEqual(payload["auto_off_ts"],
                               expected.timestamp(), delta=2)

    def test_memory_normalised(self):
        # vram.report() shape passes through; non-dict is normalised.
        mem = {"gpu": {"vendor": "amd", "used_mb": 12000, "total_mb": 16384},
               "ram": {"used": "12Gi", "total": "31Gi", "available": "18Gi"},
               "note": None}
        payload = dashboard_status.build_status(self._state(), memory=mem)
        self.assertEqual(payload["memory"]["gpu"]["total_mb"], 16384)
        payload = dashboard_status.build_status(self._state(), memory="boom")
        self.assertEqual(payload["memory"],
                         {"gpu": None, "ram": None, "note": None})

    def test_note_passthrough(self):
        payload = dashboard_status.build_status(
            self._state(note="model unloaded from VRAM"))
        self.assertEqual(payload["note"], "model unloaded from VRAM")

    def test_since_str_is_human(self):
        payload = dashboard_status.build_status(self._active(since_ago_s=7200))
        self.assertIn("h", payload["since"])

    def test_read_state_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            p.write_text(json.dumps(self._state(active=True)), encoding="utf-8")
            data = dashboard_status.read_state_file(p)
            self.assertTrue(data["active"])
            # Missing file -> {} (never raises).
            self.assertEqual(dashboard_status.read_state_file(p.with_suffix(".x")), {})
            # Corrupt file -> {}.
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(dashboard_status.read_state_file(p), {})
            # Root not an object -> {}.
            p.write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(dashboard_status.read_state_file(p), {})

    def test_payload_is_json_serialisable(self):
        payload = dashboard_status.build_status(self._active(), memory=None)
        text = json.dumps(payload)
        self.assertIn('"active":true', text.replace(" ", ""))


class ChipClickSettingTest(unittest.TestCase):
    """v0.7.0: the status-bar chip's toggle trigger in the badge payload."""

    def test_defaults_to_single(self):
        # Missing key (state predates v0.7.0, or hand-edited) -> "single",
        # the direct click-to-toggle the chip shipped with.
        self.assertEqual(
            dashboard_status.build_status({})["chip_click"], "single")

    def test_double_passes_through(self):
        payload = dashboard_status.build_status({"chip_click": "double"})
        self.assertEqual(payload["chip_click"], "double")

    def test_normalisation_rules(self):
        n = dashboard_status.normalize_chip_click
        self.assertEqual(n("DOUBLE"), "double")
        self.assertEqual(n(" double "), "double")
        self.assertEqual(n("single"), "single")
        # Garbage falls back to "single" — one rule shared by the snapshot,
        # the settings route and the desktop chip.
        self.assertEqual(n("triple"), "single")
        self.assertEqual(n(None), "single")
        self.assertEqual(n(42), "single")
        self.assertEqual(n(""), "single")

    def test_corrupt_state_value_falls_back(self):
        payload = dashboard_status.build_status({"chip_click": ["double"]})
        self.assertEqual(payload["chip_click"], "single")

    def test_payload_is_json_serialisable(self):
        payload = dashboard_status.build_status({"chip_click": "double"})
        json.dumps(payload)


class SessionDeadlineConsistencyTest(unittest.TestCase):
    """The badge deadline must equal the one the daily loop fires on."""

    def test_same_deadline_as_core(self):
        now = datetime.datetime.now().replace(microsecond=0)
        st = {"active": True, "since": (now - datetime.timedelta(hours=2)).timestamp(),
              "models": ["m"], "unloaded": False, "auto_minutes": 4 * 60, "note": ""}
        gm = GamingMode(state=dashboard_status._DictState(dict(st)))
        payload = dashboard_status.build_status(st)
        deadline = gm._session_deadline()
        self.assertIsNotNone(deadline)
        if deadline is None:
            self.fail("session deadline is None")
        self.assertAlmostEqual(payload["auto_off_ts"], deadline.timestamp(),
                               delta=2)


if __name__ == "__main__":
    unittest.main()
