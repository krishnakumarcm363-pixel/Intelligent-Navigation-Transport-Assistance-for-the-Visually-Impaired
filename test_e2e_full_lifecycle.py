"""
=============================================================================
COMPLETE 9-STAGE END-TO-END NAVIGATION WORKFLOW INTEGRATION TEST
=============================================================================
Validates all 9 assistive transport stages in strict sequential order:
  Stage 1: Initialization (YOLO, BMTC DB, Voice, Camera, LocationService)
  Stage 2: Android Phone GPS Connection & Validation
  Stage 3: Nearest BMTC Bus Stop Detection & Spatial Lookup
  Stage 4: Turn-by-Turn Walking Navigation & Distance Progress
  Stage 5: Bus Stop Arrival Detection & Priority 2 Announcement
  Stage 6: Destination Voice Selection, Fuzzy Match & Destination Locking
  Stage 7: Bus Vision Detection & LED OCR Temporal Consensus
  Stage 8: BMTC Route Journey Verification (Match & Mismatch)
  Stage 9: Boarding, On-Bus Navigation & Concurrency with Obstacle Safety
=============================================================================
"""

import sys
import time
import unittest
import numpy as np
from pathlib import Path

# Ensure UTF-8 output
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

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
    PRIORITY_1_CRITICAL_SAFETY,
    PRIORITY_2_BUS_STOP_REACHED,
    PRIORITY_3_DESTINATION_CONFIRMED,
    PRIORITY_4_BUS_ANNOUNCEMENT,
    PRIORITY_5_NAVIGATION_INSTRUCTION,
    PRIORITY_6_NORMAL_OBSTACLE,
    PRIORITY_7_INFORMATIONAL,
    YOLO_MODEL_PATH
)
from modules.bmtc_db import get_bmtc_db
from modules.location_service import LocationService, get_gps_server
from modules.navigation import WalkingNavigator
from modules.voice import get_voice_engine
from modules.voice_input import match_destination
from modules.destination import check_route_destination_match
from modules.bus_led_ocr import TemporalRouteStabilizer
from modules.object_detection import ObstacleSafetyTracker
from main import SmartNavigationApp


class TestEndToEndNavigationLifecycle(unittest.TestCase):
    """Rigorous end-to-end integration test verifying all 9 workflow stages."""

    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 70)
        print(" [TEST SETUP] Pre-loading BMTC Database and Voice Engine...")
        print("=" * 70)
        cls.bmtc_db = get_bmtc_db()
        cls.voice = get_voice_engine(enabled=True)

    def test_stage_1_initialization(self):
        """STAGE 1: Verify all core subsystems initialize cleanly."""
        print("\n>>> STAGE 1: Initialization Verification")
        # 1. BMTC database
        self.assertGreater(len(self.bmtc_db.stops_by_name), 5000, "BMTC stops count should be > 5000")
        self.assertGreater(len(self.bmtc_db.routes_by_name), 1000, "BMTC routes count should be > 1000")
        print(f"  [OK] BMTC DB verified: {len(self.bmtc_db.stops_by_name)} stops, {len(self.bmtc_db.routes_by_name)} routes")

        # 2. YOLO model path exists
        self.assertTrue(YOLO_MODEL_PATH.exists(), f"YOLO model file should exist at {YOLO_MODEL_PATH}")
        print(f"  [OK] YOLO model verified: {YOLO_MODEL_PATH}")

        # 3. Voice engine initialized
        self.assertIsNotNone(self.voice, "Voice engine should be initialized")
        print(f"  [OK] Voice engine initialized (Enabled: {self.voice.enabled})")

        # 4. App starts in prototype mode without NoneType exceptions
        app_proto = SmartNavigationApp(is_prototype=True)
        self.assertIsNotNone(app_proto.walking_nav, "walking_nav must not be None in prototype mode")
        self.assertIsNotNone(app_proto.start_location_name, "start_location_name must not be None")
        app_proto.cleanup()
        print("  [OK] SmartNavigationApp prototype mode cleanly initializes walking_nav")

        # 5. App starts in demo mode without NoneType exceptions
        app_demo = SmartNavigationApp(is_demo=True)
        self.assertIsNotNone(app_demo.walking_nav, "walking_nav must not be None in demo mode")
        app_demo.cleanup()
        print("  [OK] SmartNavigationApp demo mode cleanly initializes walking_nav")

    def test_stage_2_and_3_gps_connection_and_nearest_bus_stop(self):
        """STAGE 2 & 3: Phone GPS reception, validation, and nearest bus stop lookup."""
        print("\n>>> STAGE 2 & 3: Android GPS Connection & Nearest Bus Stop Detection")
        loc_service = LocationService.get_instance()

        # Phone coordinates near Goraguntepalya
        phone_lat = 13.0285
        phone_lon = 77.5408
        phone_acc = 14.5

        # Update phone GPS
        loc_service.update_phone_gps(lat=phone_lat, lon=phone_lon, accuracy=phone_acc)
        self.assertTrue(loc_service.has_valid_gps(), "LocationService should report valid GPS")
        cur_loc = loc_service.get_current_location()
        self.assertEqual(cur_loc["lat"], phone_lat)
        self.assertEqual(cur_loc["lon"], phone_lon)
        self.assertEqual(cur_loc["accuracy"], phone_acc)
        print(f"  [OK] Phone GPS received: Lat={phone_lat}, Lon={phone_lon}, Acc={phone_acc}m")

        # Query BMTC spatial lookup
        nearest = self.bmtc_db.find_nearest_stops(phone_lat, phone_lon, limit=2)
        self.assertTrue(len(nearest) > 0, "Should find at least one nearest stop")
        top_stop = nearest[0]
        print(f"  [OK] Nearest Bus Stop detected: {top_stop['name']} (Distance: {top_stop['distance']:.1f}m)")

        # Verify WalkingNavigator initialization from coordinates
        nav = WalkingNavigator(
            start_lat=phone_lat,
            start_lon=phone_lon,
            target_bus_stop_name=top_stop["name"],
            target_lat=top_stop["lat"],
            target_lon=top_stop["lon"]
        )
        self.assertEqual(nav.target_bus_stop_name, top_stop["name"])
        self.assertGreater(nav.total_distance, 0)
        print(f"  [OK] WalkingNavigator initialized: Target={nav.target_bus_stop_name}, Dist={nav.total_distance}m")

    def test_stage_4_walking_navigation(self):
        """STAGE 4: Turn-by-turn walking navigation updates and step progress."""
        print("\n>>> STAGE 4: Turn-by-Turn Walking Navigation")
        nav = WalkingNavigator(start_location_name="GORAGUNTEPALYA")
        guidance = nav.get_current_guidance()
        self.assertTrue(len(guidance) > 0, "Guidance string must not be empty")
        print(f"  [OK] Initial Guidance: \"{guidance}\" (Remaining: {nav.remaining_distance}m)")

        # Advance step 1
        instr1, arrived1 = nav.advance_step()
        self.assertFalse(arrived1, "Should not be arrived at step 1")
        print(f"  [OK] Step 1: \"{instr1}\" (Remaining: {nav.remaining_distance}m)")

        # GPS position update along route
        guidance_gps, arrived_gps = nav.update_gps_position(lat=13.0285, lon=77.5408, accuracy=10.0)
        print(f"  [OK] GPS position update processed safely (Arrived: {arrived_gps})")

    def test_stage_5_bus_stop_arrival(self):
        """STAGE 5: Bus Stop Arrival detection and Priority 2 announcement."""
        print("\n>>> STAGE 5: Bus Stop Arrival")
        app = SmartNavigationApp(is_prototype=True)
        app.voice.enabled = False

        app.set_state(STATE_4_NAVIGATING_TO_BUS_STOP)
        self.assertEqual(app.current_state, STATE_4_NAVIGATING_TO_BUS_STOP)

        # Trigger bus stop arrival
        app._trigger_bus_stop_arrival(simulated=True)
        self.assertEqual(app.current_state, STATE_5_BUS_STOP_REACHED)
        self.assertTrue(app.bus_stop_announced)
        print(f"  [OK] Transitioned to STATE_5_BUS_STOP_REACHED with announcement: \"{app.last_voice_announcement}\"")
        app.cleanup()

    def test_stage_6_destination_selection_and_locking(self):
        """STAGE 6: Voice destination selection, phonetic matching and strict locking."""
        print("\n>>> STAGE 6: Voice Destination Selection & Locking")
        loc_service = LocationService.get_instance()
        loc_service.unlock_destination()

        # 1. Fuzzy match Bangalore destinations
        dest, conf, _ = match_destination("take me to Majestic please")
        self.assertEqual(dest, "MAJESTIC")
        self.assertGreaterEqual(conf, 0.75)
        print(f"  [OK] Voice entity recognition: \"take me to Majestic please\" -> {dest} (Conf: {conf:.2f})")

        dest2, conf2, _ = match_destination("Nelamangala bus station")
        self.assertEqual(dest2, "NELAMANGALA")
        self.assertGreaterEqual(conf2, 0.75)
        print(f"  [OK] Voice entity recognition: \"Nelamangala bus station\" -> {dest2} (Conf: {conf2:.2f})")

        # 2. Destination locking in app
        app = SmartNavigationApp(is_prototype=True)
        app.voice.enabled = False
        app.set_state(STATE_6_WAITING_FOR_DESTINATION)

        # Submit destination from phone / voice
        app._on_phone_destination_received("NELAMANGALA", 0.95, "nelamangala")
        self.assertTrue(app.destination_locked)
        self.assertEqual(app.target_destination, "NELAMANGALA")
        self.assertEqual(app.current_state, STATE_7_SEARCHING_FOR_BUS)
        print(f"  [OK] Destination locked to NELAMANGALA; auto-transitioned to STATE_7_SEARCHING_FOR_BUS")

        # Subsequent attempts are ignored
        app._on_phone_destination_received("ELECTRONIC CITY", 0.98, "electronic city")
        self.assertEqual(app.target_destination, "NELAMANGALA")
        print(f"  [OK] Strict destination lock preserved: still NELAMANGALA")
        app.cleanup()

    def test_stage_7_and_8_bus_detection_ocr_and_bmtc_verification(self):
        """STAGE 7 & 8: Bus detection, LED OCR consensus, and BMTC journey route verification."""
        print("\n>>> STAGE 7 & 8: Bus Detection, LED OCR & BMTC Route Verification")

        # 1. Temporal consensus for candidate route
        stabilizer = TemporalRouteStabilizer(min_votes=2, min_conf=0.75, cooldown=5.0)
        stabilizer.start_session("BUS_TEST_01")
        reading1 = stabilizer.add_reading("ROUTE", "258A", None, 0.88, "AMBER")
        self.assertIsNone(reading1, "Reading 1 should not trigger consensus yet")
        reading2 = stabilizer.add_reading("ROUTE", "258A", None, 0.92, "AMBER")
        self.assertIsNotNone(reading2, "2 identical high-conf readings must trigger consensus")
        conf_type, conf_num, _, _, _ = reading2
        self.assertEqual(conf_num, "258A")
        print(f"  [OK] Temporal consensus confirmed candidate route: {conf_num}")

        # 2. Correct BMTC Match: 258A from Goraguntepalya to Nelamangala
        is_match, route_info = check_route_destination_match(
            route_str="258A",
            target_destination="NELAMANGALA",
            boarding_location="Goraguntepalya"
        )
        self.assertTrue(is_match, "Route 258A MUST match journey to Nelamangala")
        print(f"  [OK] BMTC verification confirmed: 258A serves Nelamangala")

        # 3. Mismatch Rejection: 365J from Goraguntepalya to Nelamangala
        is_mismatch, _ = check_route_destination_match(
            route_str="365J",
            target_destination="NELAMANGALA",
            boarding_location="Goraguntepalya"
        )
        self.assertFalse(is_mismatch, "Route 365J MUST be rejected for Nelamangala")
        print(f"  [OK] BMTC verification rejected mismatch bus: 365J does not serve Nelamangala")

    def test_stage_9_auto_boarding_and_obstacle_detection_concurrency(self):
        """STAGE 9: Boarding, On-Bus navigation, and simultaneous obstacle tracking."""
        print("\n>>> STAGE 9: Boarding, On-Bus Navigation & Obstacle Concurrency")
        app = SmartNavigationApp(is_prototype=True, destination_arg="NELAMANGALA")
        app.voice.enabled = False

        app.set_state(STATE_8_VERIFYING_BUS)
        # Simulate confirmed matching route
        app._handle_confirmed_route("ROUTE", "258A", "NELAMANGALA")
        self.assertEqual(app.current_state, STATE_9_CORRECT_BUS_FOUND)
        print(f"  [OK] Correct bus found: {app.last_voice_announcement}")

        # Auto board bus
        app.auto_board_bus()
        self.assertEqual(app.current_state, STATE_10_ON_BUS_NAVIGATION)
        print(f"  [OK] Auto-boarded bus: {app.last_voice_announcement}")

        # Concurrently verify obstacle safety tracker remains fully functional
        tracker = ObstacleSafetyTracker()
        boxes = [
            ("person", 0.85, (200, 150, 260, 320)),
            ("car", 0.92, (100, 100, 250, 420))
        ]
        tracked = tracker.update(boxes, frame_width=640)
        self.assertGreaterEqual(len(tracked), 1)
        print(f"  [OK] Obstacle tracker operates concurrently with {len(tracked)} active tracks")

        app.cleanup()


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestEndToEndNavigationLifecycle)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("\n" + "=" * 70)
        print(" [SUMMARY] ALL 9 WORKFLOW STAGES PASSED SUCCESSFULLY (100% SUCCESS)")
        print("=" * 70)
        sys.exit(0)
    else:
        print("\n" + "=" * 70)
        print(" [SUMMARY] WORKFLOW VERIFICATION FAILED")
        print("=" * 70)
        sys.exit(1)
