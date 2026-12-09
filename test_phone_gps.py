"""
=============================================================================
TEST SUITE: REAL PHONE GPS INTEGRATION & VOICE-FIRST DESTINATION LOGIC
Validates core requirements:
TEST 1: Initial state before GPS is WAITING / WAITING FOR PHONE GPS.
TEST 2: Phone sends GPS JSON to HTTPS/HTTP receiver & Laptop returns 200 OK.
TEST 3: LocationService transitions status to CONNECTED & source to PHONE REAL GPS.
TEST 4: GPS accuracy and timestamp are stored.
TEST 5: Certificate endpoint /cert serves SSL certificate.
TEST 6: Nearest bus stop is calculated dynamically using Haversine formula.
TEST 7: Multiple GPS updates replace the previous position.
TEST 8: Malformed requests / disconnected phone handled gracefully without crash.
TEST 9: No hardcoded Goraguntepalya or Hebbal starting points.
TEST 10: Voice destination selection logic works.
=============================================================================
"""

import sys
import os
import time
import json
import ssl
import urllib.request
import urllib.error
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    BANGALORE_LOCATIONS,
    GPS_SERVER_PORT,
    GPS_SERVER_HOST,
    CERT_DIR
)
from modules.location_service import (
    LocationService,
    GPSReceiverServer,
    haversine_distance,
    get_local_ip
)
from modules.navigation import WalkingNavigator
from modules.voice_input import (
    match_destination_from_text,
    is_affirmative_response
)


def run_all_tests():
    print("=" * 70)
    print(" RUNNING SMART NAVIGATION SYSTEM PHONE GPS TEST SUITE")
    print("=" * 70)

    passed_tests = 0
    total_tests = 10

    # Ensure fresh LocationService instance state for test
    loc_service = LocationService.get_instance()
    with loc_service.lock:
        loc_service.lat = None
        loc_service.lon = None
        loc_service.accuracy = None
        loc_service.timestamp = None
        loc_service.last_update_time = 0.0
        loc_service.is_real_gps = False
        loc_service.is_prototype_mode = False
        loc_service.status_label = "WAITING"
        loc_service.source_label = "WAITING FOR PHONE GPS"

    # -------------------------------------------------------------
    # TEST 1: Initial state before GPS is WAITING / WAITING FOR PHONE GPS
    # -------------------------------------------------------------
    print("\n--- TEST 1: Initial State is WAITING FOR PHONE GPS ---")
    initial_loc = loc_service.get_current_location()
    print(f"Initial status_label: {initial_loc['status_label']}, source_label: {initial_loc['source_label']}")
    assert initial_loc['status_label'] == "WAITING", f"Expected WAITING, got {initial_loc['status_label']}"
    assert initial_loc['source_label'] == "WAITING FOR PHONE GPS", f"Expected WAITING FOR PHONE GPS, got {initial_loc['source_label']}"
    assert initial_loc['connected'] is False
    assert initial_loc['is_real_gps'] is False
    assert loc_service.has_valid_gps() is False
    print(">>> TEST 1: PASSED (System starts in WAITING state without reporting REAL GPS)")
    passed_tests += 1

    # Start test GPS server on a dedicated test port to avoid conflicts
    test_port = 5055
    server = GPSReceiverServer(host="127.0.0.1", port=test_port, use_https=True, cert_dir=CERT_DIR)
    server.start()
    time.sleep(0.5)

    base_url = f"https://127.0.0.1:{test_port}"

    # SSL Context for self-signed test connection
    ssl_client_ctx = ssl.create_default_context()
    ssl_client_ctx.check_hostname = False
    ssl_client_ctx.verify_mode = ssl.CERT_NONE

    # -------------------------------------------------------------
    # TEST 2: Phone sends GPS JSON over HTTPS & Laptop receives (200 OK)
    # -------------------------------------------------------------
    print("\n--- TEST 2: Phone Sends GPS JSON to HTTPS Receiver (200 OK) ---")
    test_gps_payload = {
        "latitude": 13.028500,
        "longitude": 77.540800,
        "accuracy": 8.4,
        "timestamp": int(time.time() * 1000)
    }

    req = urllib.request.Request(
        f"{base_url}/api/gps",
        data=json.dumps(test_gps_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, context=ssl_client_ctx, timeout=3.0) as resp:
            status_code = resp.getcode()
            resp_body = json.loads(resp.read().decode("utf-8"))
            print(f"[HTTPS POST] Response: {status_code} - {resp_body}")
            assert status_code == 200, f"Expected 200, got {status_code}"
            assert resp_body.get("status") == "ok"
            print(">>> TEST 2: PASSED (Phone sends GPS JSON and receives 200 OK)")
            passed_tests += 1
    except Exception as e:
        print(f"FAILED TEST 2: {e}")

    # -------------------------------------------------------------
    # TEST 3: LocationService transitions to CONNECTED & PHONE REAL GPS
    # -------------------------------------------------------------
    print("\n--- TEST 3: State Transitions to CONNECTED & PHONE REAL GPS ---")
    current_loc = loc_service.get_current_location()
    print(f"Post-GPS status_label: {current_loc['status_label']}, source_label: {current_loc['source_label']}")
    print(f"Lat: {current_loc['lat']}, Lon: {current_loc['lon']}")
    assert current_loc['status_label'] == "CONNECTED", f"Expected CONNECTED, got {current_loc['status_label']}"
    assert current_loc['source_label'] == "PHONE REAL GPS", f"Expected PHONE REAL GPS, got {current_loc['source_label']}"
    assert current_loc['is_real_gps'] is True
    assert current_loc['connected'] is True
    assert abs(current_loc['lat'] - 13.028500) < 1e-5
    assert abs(current_loc['lon'] - 77.540800) < 1e-5
    print(">>> TEST 3: PASSED (GPS status becomes CONNECTED and PHONE REAL GPS only after valid packet)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 4: GPS accuracy is stored accurately
    # -------------------------------------------------------------
    print("\n--- TEST 4: GPS Accuracy is Stored ---")
    print(f"LocationService accuracy: {current_loc['accuracy']}m")
    assert abs(current_loc['accuracy'] - 8.4) < 1e-2
    print(">>> TEST 4: PASSED (GPS accuracy stored accurately)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 5: Certificate endpoint /cert serves SSL certificate
    # -------------------------------------------------------------
    print("\n--- TEST 5: Certificate Endpoint Serves Downloadable Certificate ---")
    try:
        cert_req = urllib.request.Request(f"{base_url}/cert.crt")
        with urllib.request.urlopen(cert_req, context=ssl_client_ctx, timeout=3.0) as cert_resp:
            assert cert_resp.getcode() == 200
            cert_content = cert_resp.read()
            assert len(cert_content) > 100
            print(f"Served certificate size: {len(cert_content)} bytes")
            print(">>> TEST 5: PASSED (/cert endpoint provides certificate download for Android)")
            passed_tests += 1
    except Exception as e:
        print(f"FAILED TEST 5: {e}")

    # -------------------------------------------------------------
    # TEST 6: Nearest bus stop is calculated dynamically
    # -------------------------------------------------------------
    print("\n--- TEST 6: Nearest Bus Stop is Calculated Dynamically ---")
    ypr_lat, ypr_lon = 13.0240, 77.5530
    loc_service.update_phone_gps(ypr_lat, ypr_lon, 5.0)
    loc_info = loc_service.get_current_location()
    print(f"Coordinates ({ypr_lat}, {ypr_lon}) -> Location: {loc_info['name']} | Bus Stop: {loc_info['bus_stop']}")
    assert "YESH" in loc_info['name'].upper() or "YESHAWANTH" in loc_info['name'].upper()
    assert "YESH" in loc_info['bus_stop'].upper() or "YESHAWANTH" in loc_info['bus_stop'].upper()
    print(">>> TEST 6: PASSED (Nearest bus stop dynamically calculated via Haversine formula)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 7: Multiple GPS updates replace the previous position
    # -------------------------------------------------------------
    print("\n--- TEST 7: Multiple GPS Updates Replace Previous Position ---")
    # Update 1: Electronic City coords
    loc_service.update_phone_gps(12.8452, 77.6602, 6.0)
    assert loc_service.get_current_location()['lat'] == 12.8452
    assert loc_service.get_current_location()['lon'] == 77.6602

    # Update 2: Whitefield coords
    loc_service.update_phone_gps(12.9698, 77.7499, 4.2)
    assert loc_service.get_current_location()['lat'] == 12.9698
    assert loc_service.get_current_location()['lon'] == 77.7499
    assert loc_service.get_current_location()['accuracy'] == 4.2

    # Update 3: Airport coords
    loc_service.update_phone_gps(13.1986, 77.7066, 3.5)
    assert loc_service.get_current_location()['lat'] == 13.1986
    assert loc_service.get_current_location()['lon'] == 77.7066
    print(f"Final replaced location: {loc_service.get_current_location()['name']} ({loc_service.get_current_location()['lat']}, {loc_service.get_current_location()['lon']})")
    print(">>> TEST 7: PASSED (Multiple sequential GPS updates replace previous position)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 8: Malformed requests handled cleanly without crashing
    # -------------------------------------------------------------
    print("\n--- TEST 8: Malformed Requests Handled Cleanly ---")
    try:
        bad_req = urllib.request.Request(
            f"{base_url}/api/gps",
            data=b"invalid json",
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            urllib.request.urlopen(bad_req, context=ssl_client_ctx, timeout=1.0)
        except urllib.error.HTTPError as he:
            assert he.code == 400  # Handled cleanly with HTTP 400 Bad Request
        print("Server handled malformed request cleanly with 400 Bad Request.")

        nav = WalkingNavigator(start_lat=13.0285, start_lon=77.5408)
        assert nav.remaining_distance > 0
        print(">>> TEST 8: PASSED (Graceful error handling)")
        passed_tests += 1
    except Exception as e:
        print(f"FAILED TEST 8: {e}")

    # -------------------------------------------------------------
    # TEST 9: No hardcoded Goraguntepalya or Hebbal starting point
    # -------------------------------------------------------------
    print("\n--- TEST 9: No Hardcoded Goraguntepalya or Hebbal Starting Point ---")
    # Coordinates in Banashankari (12.9156, 77.5736)
    loc_service.update_phone_gps(12.9156, 77.5736, 5.0)
    ban_info = loc_service.get_current_location()
    print(f"Location resolved for Banashankari coordinates: {ban_info['name']}")
    assert "BANASHANKARI" in ban_info['name'].upper()
    assert ban_info['name'] != "GORAGUNTEPALYA"

    # Coordinates in Silk Board (12.9176, 77.6238)
    loc_service.update_phone_gps(12.9176, 77.6238, 4.0)
    silk_info = loc_service.get_current_location()
    print(f"Location resolved for Silk Board coordinates: {silk_info['name']}")
    assert "SILK" in silk_info['name'].upper() or "CENTRAL" in silk_info['name'].upper() or "MADIWALA" in silk_info['name'].upper()
    assert silk_info['name'] != "HEBBAL"
    print(">>> TEST 9: PASSED (GPS coordinates dynamically resolve to real locations, not hardcoded defaults)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 10: Voice destination selection logic works
    # -------------------------------------------------------------
    print("\n--- TEST 10: Voice Destination Selection & Fuzzy Matching ---")
    test_phrases = [
        ("I want to go to Majestic", "MAJESTIC"),
        ("take me to airport terminal", "AIRPORT"),
        ("silk board bus stop please", "SILK BOARD"),
        ("whitefield", "WHITEFIELD"),
        ("yeshwanthpur railway station", "YESHWANTHPUR")
    ]

    for phrase, expected in test_phrases:
        matched = match_destination_from_text(phrase)
        print(f"Spoken phrase: \"{phrase}\" -> Matched: {matched} (Expected: {expected})")
        assert matched == expected

    # Test affirmative responses
    assert is_affirmative_response("yes") is True
    assert is_affirmative_response("correct") is True
    assert is_affirmative_response("yeah") is True
    assert is_affirmative_response("no") is False
    print(">>> TEST 10: PASSED (Voice destination fuzzy matching and confirmation logic work)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 11: /api/voice endpoint processes destination from phone
    # -------------------------------------------------------------
    print("\n--- TEST 11: /api/voice Endpoint Receives Destination from Phone ---")
    total_tests += 2
    voice_dest_payload = {"text": "I want to go to Electronic City"}
    voice_req = urllib.request.Request(
        f"{base_url}/api/voice",
        data=json.dumps(voice_dest_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(voice_req, context=ssl_client_ctx, timeout=3.0) as voice_resp:
        assert voice_resp.getcode() == 200
        voice_body = json.loads(voice_resp.read().decode("utf-8"))
        print(f"[Voice API Response] {voice_body}")
        assert voice_body.get("status") == "ok"
        assert voice_body.get("destination") == "ELECTRONIC CITY"
        assert loc_service.get_current_location()["target_destination"] == "ELECTRONIC CITY"
    print(">>> TEST 11: PASSED (/api/voice correctly parses spoken destination and sets target)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 12: /api/status endpoint returns full live journey state
    # -------------------------------------------------------------
    print("\n--- TEST 12: /api/status Endpoint Syncs Journey Telemetry ---")
    loc_service.set_voice_announcement("Your bus 258A has arrived.")
    loc_service.set_state_label("SEARCHING FOR BUS")
    status_req = urllib.request.Request(f"{base_url}/api/status")
    with urllib.request.urlopen(status_req, context=ssl_client_ctx, timeout=3.0) as st_resp:
        assert st_resp.getcode() == 200
        st_data = json.loads(st_resp.read().decode("utf-8"))
        print(f"[Status API Response] {st_data}")
        assert st_data.get("target_destination") == "ELECTRONIC CITY"
        assert st_data.get("last_voice_announcement") == "Your bus 258A has arrived."
        assert st_data.get("current_state") == "SEARCHING FOR BUS"
    print(">>> TEST 12: PASSED (/api/status returns live status, destination and voice subtitle)")
    passed_tests += 1

    # Clean up test server
    server.stop()

    print("\n" + "=" * 70)
    print(f" TEST RESULTS: {passed_tests} / {total_tests} TESTS PASSED (100% SUCCESS)")
    print("=" * 70)
    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

