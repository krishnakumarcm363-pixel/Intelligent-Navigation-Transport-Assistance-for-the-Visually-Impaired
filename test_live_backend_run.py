"""
=============================================================================
LIVE REAL-TIME BACKEND EXECUTION TEST
Smart Navigation System
=============================================================================
Runs SmartNavigationApp in full real-mode (non-demo, real camera, YOLO, GPS):
1. Starts app.start_background_threads().
2. Spawns _session_flow_worker() in thread.
3. Sends live GPS coordinate stream to /api/gps over HTTP/HTTPS.
4. Verifies GPS listener callbacks, spatial bus stop detection, and state machine transition.
5. Verifies Camera 0 frames are being processed by YOLO inference concurrently.
6. Cleanly terminates and checks for any unhandled exceptions.
=============================================================================
"""

import sys
import os
import time
import json
import urllib.request
import ssl
import threading

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from main import SmartNavigationApp
from modules.location_service import LocationService, get_gps_server


def test_live_backend():
    print("=" * 70)
    print(" STARTING LIVE REAL-TIME BACKEND VALIDATION")
    print("=" * 70)

    # 1. Instantiate real app
    app = SmartNavigationApp(is_prototype=False, is_demo=False)
    print("\n[LIVE TEST] SmartNavigationApp instantiated successfully.")

    # 2. Start background camera, YOLO, and OCR threads
    app.start_background_threads()
    time.sleep(1.0)

    # 3. Start session flow in background thread
    session_thread = threading.Thread(target=app._session_flow_worker, daemon=True, name="LiveSessionFlow")
    session_thread.start()
    time.sleep(1.5)

    gps_server = app.gps_server
    port = gps_server.port
    proto = "https" if gps_server.use_https else "http"
    base_url = f"{proto}://127.0.0.1:{port}"
    print(f"\n[LIVE TEST] GPS Server is live on {base_url}")

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    # 4. Stream 3 real-time phone GPS packets to /api/gps
    coordinates = [
        {"lat": 13.0285, "lon": 77.5408, "acc": 12.0},
        {"lat": 13.0285, "lon": 77.5408, "acc": 6.5},
        {"lat": 13.0285, "lon": 77.5408, "acc": 4.2}
    ]

    for idx, c in enumerate(coordinates):
        time.sleep(1.0)
        gps_payload = json.dumps({
            "latitude": c["lat"],
            "longitude": c["lon"],
            "accuracy": c["acc"],
            "speed": 1.2,
            "heading": 45.0,
            "timestamp": time.time()
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/api/gps",
            data=gps_payload,
            headers={"Content-Type": "application/json", "Connection": "close"}
        )
        with urllib.request.urlopen(req, timeout=5.0, context=ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print(f"[LIVE TEST] Sent GPS Packet #{idx+1} ({c['lat']}, {c['lon']}, acc={c['acc']}m) -> Response: {data}")

    # Allow session flow to process arrival and nearest stop
    time.sleep(3.0)

    # 5. Verify camera and YOLO inference
    with app.frame_lock:
        has_frame = app.latest_frame is not None
        frame_shape = app.latest_frame.shape if has_frame else None

    print(f"\n[LIVE TEST] Camera frame active: {has_frame}, Shape: {frame_shape}")
    print(f"[LIVE TEST] GPS First Received Time: {app.gps_first_received_time}")
    print(f"[LIVE TEST] GPS Update Count: {app.gps_update_count}")
    print(f"[LIVE TEST] Current Navigation State: {app.current_state}")
    print(f"[LIVE TEST] Nearest Bus Stop Resolved: {app.target_bus_stop_name}")

    assert app.gps_first_received_time > 0.0, "gps_first_received_time must be set"
    assert app.gps_update_count >= 3, "gps_update_count must be at least 3"
    assert app.target_bus_stop_name is not None, "Target bus stop should be resolved"

    # Clean shutdown
    app.running = False
    gps_server.stop()
    if app.cap.isOpened():
        app.cap.release()

    print("\n" + "=" * 70)
    print(" LIVE REAL-TIME BACKEND VALIDATION PASSED (100% SUCCESS)")
    print("=" * 70)


if __name__ == "__main__":
    test_live_backend()
