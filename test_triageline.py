"""Automated verification tests for TriageLine AI.

Tests DB initialization, tools.py CRUD & dry-run SMS logic, FastAPI HTTP
endpoints (/health, /voice TwiML XML, /dashboard, /api/state, /api/demo/simulate)
using an isolated temporary SQLite database.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

import app as app_module
import db
import tools


class TriageLineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_triageline.db")
        os.environ["SQLITE_DB_PATH"] = self.db_path
        os.environ["PUBLIC_HOST"] = "demo.triageline.test"
        os.environ["TWILIO_ACCOUNT_SID"] = ""
        os.environ["TWILIO_AUTH_TOKEN"] = ""
        os.environ["TWILIO_PHONE_NUMBER"] = ""
        db.init_db()
        self.client = TestClient(app_module.app)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_health_endpoint(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "TriageLine AI")
        self.assertGreater(data["stats"]["available_urgent_slots"], 0)
        self.assertGreater(data["stats"]["available_routine_slots"], 0)

    def test_voice_webhook_twiml_xml(self) -> None:
        res = self.client.post(
            "/voice",
            data={"CallSid": "CA123456", "From": "+14165550100"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("application/xml", res.headers.get("content-type", ""))
        root = ET.fromstring(res.text)
        self.assertEqual(root.tag, "Response")
        relay = root.find("./Connect/ConversationRelay")
        self.assertIsNotNone(relay)
        self.assertEqual(relay.attrib["url"], "wss://demo.triageline.test/ws")
        self.assertTrue(relay.attrib["voice"].startswith("ElevenLabs."))
        self.assertEqual(relay.attrib["interruptible"], "true")
        self.assertEqual(relay.attrib["dtmfDetection"], "true")

    def test_dashboard_and_state_endpoints(self) -> None:
        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn("TriageLine AI", dash.text)

        state = self.client.get("/api/state")
        self.assertEqual(state.status_code, 200)
        payload = state.json()
        self.assertIn("stats", payload)
        self.assertIn("calls", payload)
        self.assertIn("appointments", payload)
        self.assertIn("er_escalations", payload)
        self.assertIn("slots", payload)
        self.assertGreater(len(payload["slots"]), 5)

    def test_tools_check_slots_and_critical_directive(self) -> None:
        urgent = tools.check_available_slots("URGENT")
        self.assertTrue(urgent["ok"])
        self.assertGreater(urgent["slot_count"], 0)

        routine = tools.check_available_slots("ROUTINE")
        self.assertTrue(routine["ok"])
        self.assertGreater(routine["slot_count"], 0)

        critical = tools.check_available_slots("CRITICAL")
        self.assertTrue(critical["ok"])
        self.assertEqual(critical["slots"], [])
        self.assertIn("911", critical["directive"])

    def test_tools_book_appointment_atomic_and_dry_run_sms(self) -> None:
        slots = tools.check_available_slots("URGENT")["slots"]
        slot_time = slots[0]["slot_time"]

        # Critical booking must be rejected
        rejected = tools.book_appointment(
            patient_name="Test Patient",
            callback_number="+14165550101",
            symptom_summary="Red flag swelling",
            slot_time=slot_time,
            urgency_level="CRITICAL",
        )
        self.assertFalse(rejected["ok"])

        # Valid booking succeeds with dry-run SMS
        booked = tools.book_appointment(
            patient_name="Alex Rivera",
            callback_number="416-555-0192",
            symptom_summary="Severe throbbing toothache since last night",
            slot_time=slot_time,
            urgency_level="URGENT",
            call_sid="CA_TEST_BOOK",
        )
        self.assertTrue(booked["ok"])
        self.assertEqual(booked["appointment"]["callback_number"], "+14165550192")
        self.assertEqual(booked["sms_patient"]["status"], "dry_run")

        # Double booking same slot must fail cleanly
        duplicate = tools.book_appointment(
            patient_name="Second Caller",
            callback_number="416-555-0193",
            symptom_summary="Broken tooth",
            slot_time=slot_time,
            urgency_level="URGENT",
        )
        self.assertFalse(duplicate["ok"])

    def test_tools_flag_er_escalation(self) -> None:
        db.upsert_call("CA_TEST_ER", caller_number="+14165550188")
        res = tools.flag_er_escalation(
            reason="Facial swelling spreading to eye with fever",
            call_sid="CA_TEST_ER",
            callback_number="+14165550188",
            patient_name="Taylor Morgan",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["urgency_level"], "CRITICAL")
        self.assertIn("911", res["directive"])

        state = db.get_dashboard_state()
        self.assertEqual(state["stats"]["critical_er_escalations"], 1)

    def test_demo_simulate_all_scenarios(self) -> None:
        for scenario in ("critical", "urgent", "routine"):
            res = self.client.post("/api/demo/simulate", json={"scenario": scenario})
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.json()["ok"])

        state = self.client.get("/api/state").json()
        self.assertEqual(state["stats"]["total_calls"], 3)
        self.assertEqual(state["stats"]["critical_er_escalations"], 1)
        self.assertEqual(state["stats"]["urgent_same_day"], 1)
        self.assertEqual(state["stats"]["routine_booked"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
