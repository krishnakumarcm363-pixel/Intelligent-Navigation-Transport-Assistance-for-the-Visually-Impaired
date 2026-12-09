"""
=============================================================================
END-TO-END TEST: DESTINATION LOCKING, REJECTION & FULL LIFECYCLE
Smart Navigation System
=============================================================================
"""

import sys
import os
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    STATE_1_WAITING_FOR_PHONE_GPS,
    STATE_2_CURRENT_LOCATION_DETECTED,
    STATE_3_FINDING_NEAREST_BUS_STOP,
    STATE_4_NAVIGATING_TO_BUS_STOP,
    STATE_5_BUS_STOP_REACHED,
    STATE_6_WAITING_FOR_DESTINATION,
    STATE_7_SEARCHING_FOR_BUS,
    STATE_8_VERIFYING_BUS,
    STATE_9_CORRECT_BUS_FOUND,
    STATE_10_ON_BUS_NAVIGATION,
    STATE_11_DESTINATION_REACHED,
    PRIORITY_1_CRITICAL_SAFETY,
    PRIORITY_2_BUS_STOP_REACHED,
    PRIORITY_3_DESTINATION_CONFIRMED,
    PRIORITY_4_BUS_ANNOUNCEMENT,
    PRIORITY_5_NAVIGATION_INSTRUCTION,
    PRIORITY_6_NORMAL_OBSTACLE
)
from modules.location_service import LocationService
from modules.bmtc_db import get_bmtc_db
from modules.voice_input import match_destination
from modules.bus_led_ocr import TemporalRouteStabilizer
from main import SmartNavigationApp


class TestDestinationLockAndE2E(unittest.TestCase):

    def setUp(self):
        self.loc_service = LocationService.get_instance()
        self.loc_service.unlock_destination()

    def tearDown(self):
        self.loc_service.unlock_destination()

    def test_destination_lock_in_location_service(self):
        """Tests that LocationService locks destination and rejects subsequent voice inputs."""
        loc = self.loc_service
        loc.unlock_destination()
        self.assertFalse(loc.is_destination_locked())

        # First valid destination
        dest1, conf1, _ = loc.submit_voice_destination(spoken_text="I want to go to Yeshwanthpur")
        self.assertEqual(dest1, "YESHWANTHPUR")
        loc.set_target_destination(dest1, locked=True)
        self.assertTrue(loc.is_destination_locked())
        self.assertEqual(loc.target_destination, "YESHWANTHPUR")

        # Second accidental destination must be IGNORED
        dest2, conf2, msg2 = loc.submit_voice_destination(spoken_text="Whitefield")
        self.assertEqual(dest2, "YESHWANTHPUR")
        self.assertEqual(loc.target_destination, "YESHWANTHPUR")
        self.assertIn("locked", msg2)

    def test_main_app_destination_lock_and_ignore_flow(self):
        """Tests that SmartNavigationApp locks destination in STATE_6 and ignores subsequent voice inputs."""
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.voice.enabled = False
        app.voice_input.interactive_select_destination = lambda *a, **k: None
        app.start_location_name = "GORAGUNTEPALYA"
        app.target_bus_stop_name = "Goraguntepalya Bus Stop"

        # 1. Initially destination is NOT set and NOT locked
        self.assertIsNone(app.target_destination)
        self.assertFalse(app.destination_locked)

        # 2. Simulate reaching bus stop
        app._trigger_bus_stop_arrival(simulated=True)
        self.assertEqual(app.current_state, STATE_5_BUS_STOP_REACHED)

        # Transition to destination prompt state
        app.set_state(STATE_6_WAITING_FOR_DESTINATION)
        self.assertEqual(app.current_state, STATE_6_WAITING_FOR_DESTINATION)

        # 3. User speaks destination "Yeshwantpur" -> Accepted and LOCKED
        app._on_phone_destination_received(dest="YESHWANTHPUR", conf=1.0, norm_speech="yeshwantpur")
        self.assertEqual(app.target_destination, "YESHWANTHPUR")
        self.assertTrue(app.destination_locked)
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)

        # 4. Accidental voice input "Whitefield" received while in STATE_7
        app._on_phone_destination_received(dest="WHITEFIELD", conf=1.0, norm_speech="whitefield")
        # Must strictly preserve YESHWANTHPUR and remain in STATE_7
        self.assertEqual(app.target_destination, "YESHWANTHPUR")
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)

        # 5. Temporal OCR readings for bus 258A
        r1 = app.stabilizer.add_reading("ROUTE", "258A", None, 0.90, "OTSU")
        self.assertIsNone(r1)
        r2 = app.stabilizer.add_reading("ROUTE", "258A", None, 0.92, "CLAHE")
        self.assertIsNone(r2)
        r3 = app.stabilizer.add_reading("ROUTE", "258A", None, 0.95, "CANNY")
        self.assertIsNotNone(r3)

        # Handle confirmed route
        app._handle_confirmed_route("ROUTE", "258A", None)
        self.assertEqual(app.confirmed_route, "258A")
        self.assertEqual(app.current_state, STATE_9_CORRECT_BUS_FOUND)

        # 6. Auto-boarding transition to STATE_10
        app.auto_board_bus()
        self.assertEqual(app.current_state, STATE_10_ON_BUS_NAVIGATION)

        app.cleanup()

    def test_mismatch_bus_resets_to_bus_search(self):
        """Tests that a non-matching bus announcement resets state to STATE_7 so OCR continues scanning."""
        app = SmartNavigationApp(is_prototype=True, is_demo=True)
        app.voice.enabled = False
        app.start_location_name = "GORAGUNTEPALYA"
        app.target_destination = "YESHWANTHPUR"
        app.destination_locked = True
        app.set_state(STATE_8_VERIFYING_BUS)

        # Bus 500D does not go Goraguntepalya -> Yeshwanthpur
        app._handle_confirmed_route("ROUTE", "500D", None)
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)

        app.cleanup()


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("\n>>> ALL DESTINATION LOCK & E2E TESTS PASSED (100% SUCCESS) <<<\n")
        os._exit(0)
    else:
        os._exit(1)
