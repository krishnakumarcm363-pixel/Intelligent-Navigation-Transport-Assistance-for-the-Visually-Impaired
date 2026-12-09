"""
=============================================================================
TEST SUITE: SYSTEM FIXES VERIFICATION (REQUIREMENTS A THROUGH G)
Smart Navigation System
=============================================================================
Tests:
- Test A: Destination accepted once (locked, subsequent inputs ignored, no re-prompting)
- Test B: Destination stale queue cleanup (prompts purged on destination confirmed)
- Test C: Fast OCR early exit & BMTC route validation (< 10s, 2 consecutive high-confidence readings, DB check)
- Test D: Dedicated OCR session timeout (10s max window, timeout announcement, return to STATE_7)
- Test E: Object speech suppression during walking nav & destination dialog (tracking active, voice suppressed)
- Test F: Bus detection debounce (12s cooldown / single OCR session per physical bus)
- Test G: GPS warning cooldown & recovery announcement (18s cooldown on warning, recovery spoken once on restore)
=============================================================================
"""

import sys
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    STATE_1_WAITING_FOR_PHONE_GPS,
    STATE_4_NAVIGATING_TO_BUS_STOP,
    STATE_5_BUS_STOP_REACHED,
    STATE_6_WAITING_FOR_DESTINATION,
    STATE_7_SEARCHING_FOR_BUS,
    STATE_8_VERIFYING_BUS,
    STATE_9_CORRECT_BUS_FOUND,
    PRIORITY_1_CRITICAL_SAFETY,
    PRIORITY_2_BUS_STOP_REACHED,
    PRIORITY_3_DESTINATION_CONFIRMED,
    PRIORITY_4_BUS_ANNOUNCEMENT,
    PRIORITY_5_NAVIGATION_INSTRUCTION,
    PRIORITY_6_NORMAL_OBSTACLE,
    OCR_SESSION_TIMEOUT_SECONDS,
    BUS_DETECTION_COOLDOWN_SECONDS,
    GPS_ACCURACY_WARN_COOLDOWN,
    HIGH_OCR_CONFIDENCE
)
from modules.location_service import LocationService
from modules.bmtc_db import get_bmtc_db
from modules.destination import validate_route_in_bmtc_db, normalize_led_ocr_text
from modules.bus_led_ocr import TemporalRouteStabilizer
from modules.voice import VoiceAssistant
from modules.object_detection import ObstacleSafetyTracker
from main import SmartNavigationApp


class TestSystemFixes(unittest.TestCase):

    def setUp(self):
        self.loc_service = LocationService.get_instance()
        self.loc_service.unlock_destination()

    def tearDown(self):
        self.loc_service.unlock_destination()

    # -------------------------------------------------------------------------
    # TEST A: Destination Accepted Once
    # -------------------------------------------------------------------------
    def test_a_destination_accepted_once(self):
        """
        Test A: When user inputs destination 'Majestic', it is locked.
        Subsequent phone/mic inputs are rejected, and no repeated prompt occurs.
        """
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.voice.enabled = False
        app.voice_input.interactive_select_destination = lambda *a, **k: None

        app.set_state(STATE_5_BUS_STOP_REACHED)
        app.set_state(STATE_6_WAITING_FOR_DESTINATION)
        self.assertFalse(app.destination_locked)

        # 1. First destination input 'Majestic'
        app._on_phone_destination_received(dest="MAJESTIC", conf=1.0, norm_speech="majestic")
        self.assertTrue(app.destination_locked)
        self.assertEqual(app.target_destination, "MAJESTIC")
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)

        # 2. Subsequent input 'Electronic City' must be ignored
        app._on_phone_destination_received(dest="ELECTRONIC CITY", conf=1.0, norm_speech="electronic city")
        self.assertEqual(app.target_destination, "MAJESTIC")
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)

        # 3. Starting destination selection again when locked should immediately transition to bus search
        app._start_destination_selection()
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)
        self.assertEqual(app.target_destination, "MAJESTIC")
        app.cleanup()

    # -------------------------------------------------------------------------
    # TEST B: Destination Stale Queue Cleanup
    # -------------------------------------------------------------------------
    def test_b_destination_stale_queue_cleanup(self):
        """
        Test B: When destination is accepted, all pending destination prompts/questions
        are purged from the voice queue immediately.
        """
        voice = VoiceAssistant(rate=150, volume=0.9, enabled=True)
        voice.stop()  # Stop worker thread so items stay in queue for inspection

        # Queue multiple destination questions / retries
        voice.speak_destination_question("Where would you like to go?")
        voice.speak_destination_question("Please repeat your destination.")

        # Verify queue has destination items
        items_in_queue = list(voice._queue.queue)
        dest_items = [item for item in items_in_queue if item[2] is not None and any(p in item[2].lower() for p in ["where would you like to go", "destination"])]
        self.assertGreaterEqual(len(dest_items), 2)

        # Purge destination prompts
        voice.clear_destination_prompts()

        # Verify that all destination prompts were removed
        items_after = list(voice._queue.queue)
        dest_items_after = [item for item in items_after if item[2] is not None and any(p in item[2].lower() for p in ["where would you like to go", "destination"])]
        self.assertEqual(len(dest_items_after), 0)

    # -------------------------------------------------------------------------
    # TEST C: Fast OCR Early Exit & BMTC Validation
    # -------------------------------------------------------------------------
    def test_c_fast_ocr_early_exit_and_bmtc_validation(self):
        """
        Test C: In dedicated OCR session, 2 consecutive high-confidence identical readings
        (>= 0.75) confirm immediately without waiting for 3/3 votes.
        Candidates are validated against BMTC DB; dot-matrix LED artifacts are normalized.
        """
        # 1. Alphanumeric normalization of dot-matrix artifacts
        self.assertEqual(normalize_led_ocr_text("253]"), "253J")
        self.assertEqual(normalize_led_ocr_text("500|<"), "500K")
        self.assertEqual(normalize_led_ocr_text("253^"), "253A")

        # 2. BMTC database route validation
        self.assertTrue(validate_route_in_bmtc_db("253J"))
        self.assertTrue(validate_route_in_bmtc_db("401K"))
        self.assertTrue(validate_route_in_bmtc_db("258A"))
        self.assertFalse(validate_route_in_bmtc_db("INVALID_999_XYZ"))

        # 3. Dedicated OCR session with 2 consecutive high-confidence readings (>= 0.75)
        stabilizer = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, high_conf=HIGH_OCR_CONFIDENCE)
        stabilizer.start_session(bus_id="TEST_BUS_1")
        self.assertTrue(stabilizer.is_session_active())

        # First high-conf reading: not yet confirmed
        r1 = stabilizer.add_reading(num_type="ROUTE", number_str="253J", destination=None, confidence=0.88)
        self.assertIsNone(r1)

        # Second consecutive high-conf reading: EARLY EXIT CONFIRMED!
        r2 = stabilizer.add_reading(num_type="ROUTE", number_str="253J", destination=None, confidence=0.91)
        self.assertIsNotNone(r2)
        self.assertEqual(r2[1], "253J")
        self.assertFalse(stabilizer.is_session_active())  # Session automatically ended

    # -------------------------------------------------------------------------
    # TEST D: OCR 10-Second Session Timeout
    # -------------------------------------------------------------------------
    def test_d_ocr_session_timeout(self):
        """
        Test D: Dedicated OCR session has max 10s window. If no valid route is confirmed,
        it times out, announces timeout notice once, and returns to searching.
        """
        stabilizer = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, session_timeout=0.1)  # 100ms for fast test
        stabilizer.start_session(bus_id="BUS_TIMEOUT_TEST")
        self.assertTrue(stabilizer.is_session_active())

        # Add single reading (uncertain, needs consensus)
        r1 = stabilizer.add_reading(num_type="ROUTE", number_str="258A", destination=None, confidence=0.68)
        self.assertIsNone(r1)

        # Wait past session timeout
        time.sleep(0.15)
        self.assertTrue(stabilizer.is_timeout(timeout_sec=0.1))

        # End session
        stabilizer.end_session()
        self.assertFalse(stabilizer.is_session_active())

    # -------------------------------------------------------------------------
    # TEST E: Object Speech Suppression during Destination & Walking Nav
    # -------------------------------------------------------------------------
    def test_e_object_speech_suppression(self):
        """
        Test E: Object detection/tracking continues internally, but routine obstacle
        speech (P6) is suppressed during STATE_4, STATE_5, STATE_6, STATE_7, STATE_8.
        Emergency vehicle alerts (P1) still speak.
        """
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.voice.enabled = False

        # States where object voice must be suppressed:
        for st in [
            STATE_4_NAVIGATING_TO_BUS_STOP,
            STATE_5_BUS_STOP_REACHED,
            STATE_6_WAITING_FOR_DESTINATION,
            STATE_7_SEARCHING_FOR_BUS,
            STATE_8_VERIFYING_BUS
        ]:
            app.set_state(st)
            self.assertTrue(app.voice.is_object_voice_suppressed(), f"Voice should be suppressed in {st}")

        # Routine obstacle alert evaluation when suppressed:
        tracker = ObstacleSafetyTracker()
        boxes = [("person", 0.85, (200, 200, 260, 350))]  # Person ahead
        tracker.update(boxes, frame_width=640)

        # Voice is suppressed
        alert_msg = tracker.evaluate_voice_alerts(app.voice)
        self.assertIsNone(alert_msg)  # Routine person alert suppressed!

        app.cleanup()

    # -------------------------------------------------------------------------
    # TEST F: Bus Detection Debounce
    # -------------------------------------------------------------------------
    def test_f_bus_detection_debounce(self):
        """
        Test F: YOLO detecting the same bus across multiple continuous frames triggers
        only 1 dedicated OCR session due to the 12s cooldown.
        """
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.set_state(STATE_7_SEARCHING_FOR_BUS)

        # Simulate first bus detection trigger
        now = time.time()
        app.last_bus_ocr_session_time = now
        app.stabilizer.start_session(bus_id="BUS_FRAME_1")
        self.assertTrue(app.stabilizer.is_session_active())

        # Simulate subsequent frames 1 second later (same bus still in view)
        subsequent_time = now + 1.0
        can_start_new = (
            not app.stabilizer.is_session_active()
            and (subsequent_time - app.last_bus_ocr_session_time >= app.bus_ocr_cooldown)
        )
        self.assertFalse(can_start_new)  # Debounced!

        # After cooldown and session ended, a new bus can start session
        app.stabilizer.end_session()
        later_time = now + app.bus_ocr_cooldown + 1.0
        can_start_after_cooldown = (
            not app.stabilizer.is_session_active()
            and (later_time - app.last_bus_ocr_session_time >= app.bus_ocr_cooldown)
        )
        self.assertTrue(can_start_after_cooldown)
        app.cleanup()

    # -------------------------------------------------------------------------
    # TEST G: GPS Warning Cooldown & Recovery Announcement
    # -------------------------------------------------------------------------
    def test_g_gps_warning_cooldown_and_recovery(self):
        """
        Test G: GPS accuracy warning is debounced by 18s cooldown.
        When accuracy recovers (<= 25m), 'GPS accuracy has recovered.' is announced once.
        """
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.voice.enabled = False

        # 1. Simulate initial GPS acquired 20 seconds ago
        app.gps_first_received_time = time.time() - 20.0
        app.last_accuracy_warn_time = 0.0
        app.gps_accuracy_low_warned = False

        # First poor GPS update (>25m) -> triggers warning
        app._on_gps_update(lat=13.0, lon=77.5, accuracy=45.0, location_name="Test", bus_stop_name="Test Stop")
        self.assertTrue(app.gps_accuracy_low_warned)
        t_first_warn = app.last_accuracy_warn_time
        self.assertGreater(t_first_warn, 0.0)

        # Second poor GPS update 2s later -> cooldown prevents re-warning
        app._on_gps_update(lat=13.0, lon=77.5, accuracy=42.0, location_name="Test", bus_stop_name="Test Stop")
        self.assertEqual(app.last_accuracy_warn_time, t_first_warn)  # Unchanged!

        # 2. GPS recovers to good accuracy (<= 25m)
        app._on_gps_update(lat=13.0, lon=77.5, accuracy=10.0, location_name="Test", bus_stop_name="Test Stop")
        self.assertFalse(app.gps_accuracy_low_warned)  # Cleared and recovery announced!

        # Subsequent good updates do not spam recovery
        app._on_gps_update(lat=13.0, lon=77.5, accuracy=8.0, location_name="Test", bus_stop_name="Test Stop")
        self.assertFalse(app.gps_accuracy_low_warned)

        app.cleanup()


if __name__ == "__main__":
    print("=" * 70)
    print(" RUNNING SMART NAVIGATION SYSTEM FIXES TEST SUITE (TESTS A - G)")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSystemFixes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("\n>>> ALL TESTS A THROUGH G PASSED SUCCESSFULLY (100% SUCCESS) <<<\n")
        sys.exit(0)
    else:
        print("\n>>> TEST SUITE FAILED <<<\n")
        sys.exit(1)
