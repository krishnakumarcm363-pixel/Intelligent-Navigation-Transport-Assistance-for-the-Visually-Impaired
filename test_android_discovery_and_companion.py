"""
=============================================================================
TEST SUITE: ANDROID ZERO-CONFIG DISCOVERY & COMPANION INTEGRATION
Smart Navigation System
=============================================================================
Verifies:
1. DiscoveryBeaconServer UDP broadcast & probe handling (Zero-Config discovery).
2. query_local_discovery client function.
3. /api/discover HTTP/HTTPS fallback endpoint.
4. Companion GPS streaming to /api/gps with accuracy filtering.
5. Voice destination submission to /api/voice (text and audio).
6. Multi-client discovery resilience and server lifecycle.
7. End-to-end integration with LocationService and Priority TTS Manager.
=============================================================================
"""

import sys
import os
import time
import json
import socket
import unittest
import urllib.request
import ssl

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.discovery import DiscoveryBeaconServer, query_local_discovery, DISCOVERY_PORT
from modules.location_service import LocationService, GPSReceiverServer
from modules.voice import VoiceAssistant, PRIORITY_1_CRITICAL_SAFETY, PRIORITY_6_NORMAL_OBSTACLE
from modules.navigation import WalkingNavigator
from modules.voice_input import match_destination


class TestAndroidDiscoveryAndCompanion(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n========================================================")
        print(" RUNNING ANDROID DISCOVERY & COMPANION INTEGRATION TESTS")
        print("========================================================")
        cls.ssl_ctx = ssl.create_default_context()
        cls.ssl_ctx.check_hostname = False
        cls.ssl_ctx.verify_mode = ssl.CERT_NONE

    def test_01_discovery_beacon_server_lifecycle(self):
        """Test DiscoveryBeaconServer starts and stops without error."""
        server = DiscoveryBeaconServer(host_ip="127.0.0.1", port=5000, protocol="https")
        self.assertFalse(server.running)
        server.start()
        self.assertTrue(server.running)
        time.sleep(0.5)
        server.stop()
        self.assertFalse(server.running)
        print("[PASS] Test 1: DiscoveryBeaconServer lifecycle start/stop")

    def test_02_udp_probe_response(self):
        """Test Android companion UDP probe returns server metadata."""
        server = DiscoveryBeaconServer(host_ip="127.0.0.1", port=5000, protocol="https")
        server.start()
        time.sleep(0.3)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        client_sock.settimeout(2.0)
        try:
            probe_payload = json.dumps({
                "type": "SMART_NAV_DISCOVER",
                "client": "android_companion"
            }).encode("utf-8")

            client_sock.sendto(probe_payload, ("127.0.0.1", DISCOVERY_PORT))
            data, addr = client_sock.recvfrom(2048)
            resp = json.loads(data.decode("utf-8"))

            self.assertEqual(resp.get("service"), "SmartNavigation")
            self.assertEqual(resp.get("port"), 5000)
            self.assertEqual(resp.get("protocol"), "https")
            self.assertIn("version", resp)
            print(f"[PASS] Test 2: UDP Probe response verified: {resp}")
        finally:
            client_sock.close()
            server.stop()

    def test_03_query_local_discovery_helper(self):
        """Test query_local_discovery helper function."""
        server = DiscoveryBeaconServer(host_ip="127.0.0.1", port=5000, protocol="https")
        server.start()
        time.sleep(0.3)

        try:
            info = query_local_discovery(timeout=2.0)
            self.assertIsNotNone(info)
            self.assertEqual(info.get("service"), "SmartNavigation")
            self.assertEqual(info.get("port"), 5000)
            print(f"[PASS] Test 3: query_local_discovery helper returned: {info}")
        finally:
            server.stop()

    def test_04_http_api_discover_endpoint(self):
        """Test /api/discover HTTP/HTTPS endpoint on GPSReceiverServer."""
        gps_server = GPSReceiverServer(host="127.0.0.1", port=5002, use_https=False)
        gps_server.start()
        time.sleep(0.8)

        try:
            req = urllib.request.Request(f"http://127.0.0.1:{gps_server.port}/api/discover")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertIn(body.get("status"), ["ok", "ready"])
                self.assertIn(body.get("service"), ["smart_navigation_system", "SmartNavigation"])
                self.assertEqual(body.get("port"), gps_server.port)
                print(f"[PASS] Test 4: /api/discover endpoint returned: {body}")
        finally:
            gps_server.stop()

    def test_05_companion_gps_streaming_simulation(self):
        """Test streaming Android companion GPS packets to /api/gps."""
        loc_service = LocationService.get_instance()
        gps_server = GPSReceiverServer(host="127.0.0.1", port=5003, use_https=False)
        gps_server.start()
        time.sleep(0.8)

        received_coords = []
        def on_gps(lat, lon, acc, stop_name, dist):
            received_coords.append((lat, lon, acc, stop_name, dist))

        loc_service.add_listener(on_gps)

        try:
            # Send high-accuracy GPS update (near Kempegowda Bus Station / Majestic)
            gps_payload = json.dumps({
                "latitude": 12.9778,
                "longitude": 77.5713,
                "accuracy": 4.2,
                "speed": 1.1,
                "heading": 90.0,
                "altitude": 920.0,
                "timestamp": time.time()
            }).encode("utf-8")

            req = urllib.request.Request(
                f"http://127.0.0.1:{gps_server.port}/api/gps",
                data=gps_payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                resp_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp_json.get("status"), "ok")

            time.sleep(0.3)
            self.assertGreater(len(received_coords), 0)
            last_coord = received_coords[-1]
            self.assertAlmostEqual(last_coord[0], 12.9778, places=3)
            self.assertAlmostEqual(last_coord[1], 77.5713, places=3)
            self.assertAlmostEqual(last_coord[2], 4.2, places=1)
            print(f"[PASS] Test 5: Companion GPS streaming verified, nearest stop: {last_coord[3]}")
        finally:
            loc_service.remove_listener(on_gps)
            gps_server.stop()

    def test_06_companion_voice_destination_submission(self):
        """Test submitting voice destination from Android companion to /api/voice."""
        loc_service = LocationService.get_instance()
        gps_server = GPSReceiverServer(host="127.0.0.1", port=5004, use_https=False)
        gps_server.start()
        time.sleep(0.8)

        received_dests = []
        def on_dest(dest, conf=None, norm=""):
            received_dests.append(dest)

        loc_service.add_destination_listener(on_dest)

        try:
            # Send destination text from companion
            voice_payload = json.dumps({
                "text": "Please take me to Majestic bus stand"
            }).encode("utf-8")

            req = urllib.request.Request(
                f"http://127.0.0.1:{gps_server.port}/api/voice",
                data=voice_payload,
                headers={"Content-Type": "application/json", "Connection": "close"}
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                self.assertEqual(resp.status, 200)
                resp_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp_json.get("status"), "ok")
                self.assertEqual(resp_json.get("destination"), "MAJESTIC")

            time.sleep(0.3)
            self.assertIn("MAJESTIC", received_dests)
            print(f"[PASS] Test 6: Companion Voice Destination matched and received: {received_dests}")
        finally:
            loc_service.remove_destination_listener(on_dest)
            gps_server.stop()

    def test_07_gps_jitter_accuracy_gating(self):
        """Test WalkingNavigator accuracy gating ignores noisy single packets and debounces arrival."""
        # Place target approximately 13 meters away
        target_lat = 12.971600
        target_lon = 77.594600
        user_lat = 12.971600 + (13.0 / 111111.0) # ~13 meters north
        user_lon = 77.594600

        navigator = WalkingNavigator(
            start_lat=12.9700,
            start_lon=77.5900,
            target_bus_stop_name="Test Stop",
            target_lat=target_lat,
            target_lon=target_lon
        )

        # 1. Coordinate within 15m but with poor accuracy (50m > 25m threshold)
        msg, is_arrived = navigator.update_gps_position(user_lat, user_lon, accuracy=50.0)
        self.assertFalse(is_arrived, "Should not declare arrival when accuracy > 25.0m")

        # 2. Coordinate within 15m (13m) with high accuracy (5m), 1st reading -> requires 2 consecutive
        msg, is_arrived = navigator.update_gps_position(user_lat, user_lon, accuracy=5.0)
        self.assertFalse(is_arrived, "Requires 2 consecutive accurate readings for debounce between 10m and 15m")

        # 3. Coordinate within 15m (13m) with high accuracy (5m), 2nd reading -> arrival confirmed
        msg, is_arrived = navigator.update_gps_position(user_lat, user_lon, accuracy=5.0)
        self.assertTrue(is_arrived, "Should declare arrival on 2nd consecutive accurate reading")
        print("[PASS] Test 7: GPS jitter accuracy gating & consecutive reading debounce verified")

    def test_08_audio_priority_arbitration(self):
        """Test priority speech queue suppresses low-priority YOLO obstacle speech during critical announcements."""
        voice = VoiceAssistant(enabled=True)

        # Suppress normal obstacle voice (e.g. while approaching bus stop / entering destination)
        voice.set_suppress_object_voice(True)
        self.assertTrue(voice.object_voice_suppressed)

        # Submit normal obstacle alert (P6) -> should be suppressed
        voice.speak(
            text="Object ahead on center",
            priority_tier=PRIORITY_6_NORMAL_OBSTACLE,
            cooldown_key="test_p6",
            cooldown_duration=0.0
        )
        self.assertTrue(voice._queue.empty())

        # Submit critical safety alert (P1) -> should bypass suppression and queue immediately
        voice.speak(
            text="Stop! Critical obstacle ahead",
            priority_tier=PRIORITY_1_CRITICAL_SAFETY,
            cooldown_key="test_p1",
            cooldown_duration=0.0
        )
        self.assertFalse(voice._queue.empty())

        voice.set_suppress_object_voice(False)
        voice.stop_speaking()
        print("[PASS] Test 8: Audio Priority Arbitration & Object Suppression verified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
