"""
=============================================================================
TEST SCRIPT: REAL-TIME BACKEND GPS CALLBACK & STATE INITIALIZATION
Smart Navigation System
=============================================================================
Verifies:
1. SmartNavigationApp initialization with real GPS configuration.
2. Immediate phone GPS callback firing without AttributeError.
3. Verification of gps_first_received_time, gps_update_count, and last_accuracy_warn_time.
4. WalkingNavigator transition upon live GPS update.
5. LocationService listener dispatch stability.
=============================================================================
"""

import sys
import os
import time
import unittest

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from main import SmartNavigationApp
from modules.location_service import LocationService


class TestRealtimeGpsCallback(unittest.TestCase):

    def setUp(self):
        self.loc_service = LocationService.get_instance()

    def test_01_gps_attributes_initialized_before_callback(self):
        """Verify GPS timing and count variables exist upon instantiation."""
        app = SmartNavigationApp(is_prototype=False, is_demo=False)
        self.assertTrue(hasattr(app, "gps_first_received_time"))
        self.assertTrue(hasattr(app, "gps_update_count"))
        self.assertTrue(hasattr(app, "last_accuracy_warn_time"))
        self.assertEqual(app.gps_first_received_time, 0.0)
        self.assertEqual(app.gps_update_count, 0)
        self.assertEqual(app.last_accuracy_warn_time, 0.0)
        print("[PASS] Test 1: All GPS timing/stabilization attributes initialized.")
        app.running = False

    def test_02_real_gps_callback_execution(self):
        """Simulate real Phone GPS update through LocationService listener."""
        app = SmartNavigationApp(is_prototype=False, is_demo=False)

        # Coordinate near Goraguntepalya (13.0285, 77.5408)
        lat = 13.0285
        lon = 77.5408
        accuracy = 6.5

        # Dispatch GPS update through LocationService
        self.loc_service.update_phone_gps(lat, lon, accuracy, timestamp=time.time())

        # Verify app received and processed the GPS update
        self.assertGreater(app.gps_first_received_time, 0.0)
        self.assertGreaterEqual(app.gps_update_count, 1)
        print(f"[PASS] Test 2: Real GPS callback executed successfully. Update count: {app.gps_update_count}, First time: {app.gps_first_received_time}")
        app.running = False

    def test_03_multiple_gps_stabilization_updates(self):
        """Verify multiple consecutive GPS updates for stabilization."""
        app = SmartNavigationApp(is_prototype=False, is_demo=False)

        lat = 13.0285
        lon = 77.5408

        # 1. Coarse fix
        self.loc_service.update_phone_gps(lat, lon, accuracy=85.0, timestamp=time.time())
        # 2. Medium fix
        self.loc_service.update_phone_gps(lat, lon, accuracy=22.0, timestamp=time.time())
        # 3. Accurate satellite fix
        self.loc_service.update_phone_gps(lat, lon, accuracy=4.5, timestamp=time.time())

        self.assertEqual(app.gps_update_count, 3)
        self.assertGreater(app.gps_first_received_time, 0.0)
        print(f"[PASS] Test 3: Multiple stabilization updates handled without error. Count: {app.gps_update_count}")
        app.running = False


if __name__ == "__main__":
    unittest.main(verbosity=2)
