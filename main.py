"""
=============================================================================
SMART NAVIGATION SYSTEM — DYNAMIC ASSISTIVE VISION & ROUTE GUIDE
=============================================================================
Complete 12-State Voice-First Assistive Navigation for Visually Impaired Users:
- STATE 1: Waiting for Phone GPS
- STATE 2: Current Location Detected
- STATE 3: Finding Nearest Bus Stop
- STATE 4: Navigating to Bus Stop (Live Walking Guidance + Obstacle Alerts)
- STATE 5: Bus Stop Reached (<= 15m)
- STATE 6: Waiting for Destination (Voice Query & Confirmation)
- STATE 7: Searching for Bus (YOLO Bus Detection)
- STATE 8: Verifying Bus (LED OCR Consensus)
- STATE 9: Correct Bus Found (Automatic Arrival Announcement)
- STATE 10: On-Bus Navigation (Sequential GPS Stop Tracking)
- STATE 11: Destination Reached (Egress Prompts)
- STATE 12: Post-Bus Walking (Assistive Egress Mode)
=============================================================================
"""

import os
os.environ["MPLBACKEND"] = "Agg"
import sys
import time
import argparse
import threading
from pathlib import Path
import cv2
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    YOLO_MODEL_PATH,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TARGET_FPS,
    BUS_CONFIDENCE_THRESHOLD,
    OBJECT_CONFIDENCE_THRESHOLD,
    YOLO_IMG_SIZE,
    OCR_INTERVAL,
    MIN_VOTES,
    MIN_OCR_CONFIDENCE,
    SAME_ROUTE_COOLDOWN,
    ENABLE_VOICE,
    VOICE_RATE,
    VOICE_VOLUME,
    IMPORTANT_OBJECTS,
    BANGALORE_LOCATIONS,
    GPS_ARRIVAL_DISTANCE_METERS,
    ON_BUS_STOP_ARRIVAL_RADIUS_METERS,
    PRIORITY_1_CRITICAL_SAFETY,
    PRIORITY_2_BUS_STOP_REACHED,
    PRIORITY_3_DESTINATION_CONFIRMED,
    PRIORITY_4_BUS_ANNOUNCEMENT,
    PRIORITY_5_NAVIGATION_INSTRUCTION,
    PRIORITY_6_NORMAL_OBSTACLE,
    PRIORITY_7_INFORMATIONAL,
    HIGH_OCR_CONFIDENCE,
    OCR_SESSION_TIMEOUT_SECONDS,
    BUS_DETECTION_COOLDOWN_SECONDS,
    VOICE_DESTINATION_TIMEOUT_SECONDS,
    VOICE_DESTINATION_MAX_RETRIES,
    GPS_ACCURACY_WARN_COOLDOWN,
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
    STATE_12_POST_BUS_WALKING
)
from modules.voice import get_voice_engine
from modules.location_service import (
    LocationService,
    get_gps_server,
    get_local_ip,
    haversine_distance
)
from modules.bmtc_db import get_bmtc_db
from modules.navigation import (
    WalkingNavigator,
    estimate_distance_zone,
    estimate_horizontal_position
)
from modules.object_detection import ObstacleSafetyTracker
from modules.bus_led_ocr import (
    BusLEDDetector,
    extract_led_region,
    extract_top_right_led_region,
    extract_route_number_led_region,
    TemporalRouteStabilizer
)
from modules.destination import (
    check_route_destination_match,
    get_route_stops,
    get_route_stops_between,
    get_exact_voice_announcement,
    validate_route_in_bmtc_db
)
from modules.voice_input import get_voice_input_engine


class SmartNavigationApp:
    """
    Main Coordinator and Central Navigation Controller for the 12-State Assistive Navigation System.
    Manages priority-based event/TTS arbitration and state-specific function control.
    """

    def __init__(
        self,
        start_location_arg: str | None = None,
        destination_arg: str | None = None,
        is_prototype: bool = False,
        is_demo: bool = False,
        mic_device_arg: int | None = None
    ):
        print("=" * 70)
        print(" SMART NAVIGATION SYSTEM: COMPLETE ASSISTIVE VISION & ROUTE GUIDE")
        print("=" * 70)

        # 1. Voice Engine & Central Event/TTS Manager
        self.voice = get_voice_engine(
            rate=VOICE_RATE,
            volume=VOICE_VOLUME,
            enabled=ENABLE_VOICE
        )

        # 2. Database, Location Service & GPS Receiver
        self.bmtc_db = get_bmtc_db()
        self.location_service = LocationService.get_instance()
        self.gps_server = get_gps_server()
        self.voice_input = get_voice_input_engine(device_index=mic_device_arg)
        self.obstacle_tracker = ObstacleSafetyTracker()

        # Journey State
        self.start_location_name = None
        self.target_bus_stop_name = None
        self.target_destination = None
        self.destination_locked = False
        self.is_demo_mode = is_demo
        self.is_prototype_mode = is_prototype or (start_location_arg is not None)

        # One-time bus stop announcement tracking
        self.bus_stop_announced = False
        self.announced_bus_stops = set()

        # GPS tracking & quality stabilization metrics
        self.gps_first_received_time = 0.0
        self.gps_update_count = 0
        self.last_accuracy_warn_time = 0.0
        self.gps_accuracy_low_warned = False

        # Bus OCR debounce & session metrics
        self.last_bus_ocr_session_time = 0.0
        self.bus_ocr_cooldown = BUS_DETECTION_COOLDOWN_SECONDS
        self.ocr_timeout_announced = False

        if start_location_arg:
            matched_start = start_location_arg.upper().strip()
            self.start_location_name = matched_start
            self.current_location_info = self.location_service.set_prototype_location(self.start_location_name)
            self.walking_nav = WalkingNavigator(start_location_name=self.start_location_name)
            self.target_bus_stop_name = self.walking_nav.target_bus_stop_name
        elif self.is_prototype_mode or self.is_demo_mode:
            default_start = "GORAGUNTEPALYA"
            self.start_location_name = default_start
            self.current_location_info = self.location_service.set_prototype_location(default_start)
            self.walking_nav = WalkingNavigator(start_location_name=default_start)
            self.target_bus_stop_name = self.walking_nav.target_bus_stop_name
        else:
            self.current_location_info = self.location_service.get_current_location()
            self.walking_nav = None

        if destination_arg:
            self.target_destination = destination_arg.upper().strip()
            self.destination_locked = True
            self.location_service.set_target_destination(self.target_destination, locked=True)

        # Register live Phone GPS and Destination listeners
        self.location_service.add_listener(self._on_gps_update)
        self.location_service.add_destination_listener(self._on_phone_destination_received)

        # 3. Vision Detector & Temporal Stabilizer
        self.detector = BusLEDDetector(
            yolo_model_path=str(YOLO_MODEL_PATH),
            gpu=False
        )
        self.stabilizer = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, cooldown=5.0)

        # 4. Camera Setup
        print(f"[Camera] Connecting to camera index {CAMERA_INDEX}...")
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(CAMERA_INDEX)

        if self.cap.isOpened():
            print("[Camera] Camera opened successfully")
        else:
            print(f"[WARNING] Camera could not be opened on index {CAMERA_INDEX}. Trying alternative camera indexes (1, 2)...")
            for alt_idx in [1, 2]:
                self.cap = cv2.VideoCapture(alt_idx, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(alt_idx)
                if self.cap.isOpened():
                    print(f"[Camera] Camera opened successfully on index {alt_idx}")
                    break
            if not self.cap.isOpened():
                print("[WARNING] Camera could not be opened. Verify webcam connection.")

        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        # 5. State Machine Management
        self.running = True
        self.current_state = STATE_1_WAITING_FOR_PHONE_GPS
        self.state_lock = threading.RLock()

        # Detection & OCR Buffers
        self.detected_bus_box = None
        self.detected_bus_conf = 0.0
        self.last_bus_detect_print = 0.0
        self.active_scan_box = None
        self.active_scan_label = "ROUTE NUMBER ONLY"
        self.active_route_number = None
        self.active_route_info = None
        self.latest_led_crop_preview = None

        # Route confirmation & mismatch tracking
        self.confirmed_route = None
        self.arrival_announced = False
        self.last_mismatch_spoken = {}

        # On-Bus Navigation State
        self.on_bus_route_id = None
        self.on_bus_stops = []          # list of stop dicts: [{'name': ..., 'lat': ..., 'lon': ...}]
        self.on_bus_stop_index = 0
        self.last_stop_announce_time = 0.0

        # Obstacles
        self.detected_obstacles = []
        self.last_voice_announcement = ""

        # Performance Stats
        self.fps = 0.0
        self.frame_counter = 0
        self.fps_timer = time.time()

        # Synchronization
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.ocr_busy = False
        self.last_ocr_time = 0.0

    def set_state(self, new_state: str, voice_msg: str | None = None, priority_tier: int | None = None):
        """
        Thread-safe central navigation state transition with prioritized voice announcement,
        mobile HUD sync, and dynamic function / voice suppression control.
        """
        with self.state_lock:
            if self.current_state != new_state:
                print(f"\n[STATE TRANSITION] >>> {self.current_state} -> {new_state}")
                self.current_state = new_state
                clean_name = new_state.replace("STATE_", "").replace("_", " ")
                self.location_service.set_state_label(clean_name)

        # Dynamic State-Based Voice Suppression (Suppresses routine obstacle alerts in States 4, 5, 6, 7, 8; emergency vehicles still speak)
        if new_state in [
            STATE_4_NAVIGATING_TO_BUS_STOP,
            STATE_5_BUS_STOP_REACHED,
            STATE_6_WAITING_FOR_DESTINATION,
            STATE_7_SEARCHING_FOR_BUS,
            STATE_8_VERIFYING_BUS
        ]:
            self.voice.set_suppress_object_voice(True)
        else:
            self.voice.set_suppress_object_voice(False)

        # Clear stale lower priority audio on state changes
        self.voice.clear_stale_lower_priority(PRIORITY_6_NORMAL_OBSTACLE)

        if voice_msg and self.voice.enabled:
            self.last_voice_announcement = voice_msg
            self.location_service.set_voice_announcement(voice_msg)

            if priority_tier is None:
                if new_state == STATE_5_BUS_STOP_REACHED:
                    priority_tier = PRIORITY_2_BUS_STOP_REACHED
                elif new_state == STATE_6_WAITING_FOR_DESTINATION:
                    priority_tier = PRIORITY_3_DESTINATION_CONFIRMED
                elif new_state in [STATE_7_SEARCHING_FOR_BUS, STATE_8_VERIFYING_BUS]:
                    priority_tier = PRIORITY_4_BUS_ANNOUNCEMENT
                elif new_state == STATE_9_CORRECT_BUS_FOUND:
                    priority_tier = PRIORITY_4_BUS_ANNOUNCEMENT
                elif new_state == STATE_10_ON_BUS_NAVIGATION:
                    priority_tier = PRIORITY_5_NAVIGATION_INSTRUCTION
                elif new_state == STATE_11_DESTINATION_REACHED:
                    priority_tier = PRIORITY_2_BUS_STOP_REACHED
                elif new_state in [STATE_1_WAITING_FOR_PHONE_GPS, STATE_2_CURRENT_LOCATION_DETECTED, STATE_3_FINDING_NEAREST_BUS_STOP]:
                    priority_tier = PRIORITY_7_INFORMATIONAL
                else:
                    priority_tier = PRIORITY_5_NAVIGATION_INSTRUCTION

            self.voice.speak(voice_msg, priority_tier=priority_tier)

    def _on_phone_destination_received(self, dest: str, conf: float, norm_speech: str):
        """
        Callback triggered when user speaks destination into Android Phone (/api/voice).
        Enforces destination locking: Once first valid destination is set, ignores subsequent inputs.
        """
        with self.state_lock:
            if self.destination_locked and self.target_destination:
                print(f"\n[Main] Destination is LOCKED to \"{self.target_destination}\". Ignoring subsequent voice destination: \"{dest}\"")
                return
            state = self.current_state

        print(f"\n[Main] Phone Voice Destination Accepted & Locked: \"{dest}\" (Confidence: {conf:.2f})")
        self.target_destination = dest.upper()
        self.destination_locked = True
        self.location_service.set_target_destination(dest.upper(), locked=True)

        # Cancel microphone listening immediately and purge stale prompts from TTS queue
        self.voice_input.cancel_listening()
        self.voice.clear_destination_prompts()

        dest_msg = f"Destination is set to {dest.title()}."
        print(f"[Destination] {dest_msg}")
        # Priority 3: Destination Confirmed (Preempts obstacle audio)
        self.voice.speak_destination_confirmed(dest_msg, dest.upper())

        # If already at or past bus stop, transition straight to searching for bus
        if state in [STATE_5_BUS_STOP_REACHED, STATE_6_WAITING_FOR_DESTINATION]:
            self._transition_to_bus_search()
        else:
            print(f"[Main] Destination saved ahead of time. Will scan for buses after reaching {self.target_bus_stop_name or 'the bus stop'}.")

    def _on_gps_update(self, lat: float, lon: float, accuracy: float, location_name: str, bus_stop_name: str):
        """
        Callback triggered whenever new real GPS coordinates arrive from the phone.
        Includes quality filtering, warning cooldown (15-20s), and recovery announcements.
        """
        now = time.time()
        if self.gps_first_received_time == 0.0:
            self.gps_first_received_time = now
        self.gps_update_count += 1

        with self.state_lock:
            state = self.current_state

        # Check GPS Accuracy: Do not warn immediately on initial fixes; only warn if poor for sustained period (>15s)
        if accuracy > 25.0:
            if (now - self.gps_first_received_time > 15.0) and (now - self.last_accuracy_warn_time >= GPS_ACCURACY_WARN_COOLDOWN):
                self.last_accuracy_warn_time = now
                self.gps_accuracy_low_warned = True
                warn_msg = "GPS accuracy is currently low. Please wait for a better location."
                print(f"[GPS WARNING] {warn_msg} (Accuracy: {accuracy:.1f}m)")
                self.voice.speak_gps_status(warn_msg, cooldown_key="gps_accuracy_low", cooldown_duration=GPS_ACCURACY_WARN_COOLDOWN)
        else:
            if self.gps_accuracy_low_warned:
                self.gps_accuracy_low_warned = False
                recovery_msg = "GPS accuracy has recovered."
                print(f"[GPS RECOVERY] {recovery_msg} (Accuracy: {accuracy:.1f}m)")
                self.voice.speak_gps_status(recovery_msg, cooldown_key="gps_accuracy_recovered", cooldown_duration=10.0)

        # Stage 1: Walking Navigation updates
        if state in [STATE_1_WAITING_FOR_PHONE_GPS, STATE_2_CURRENT_LOCATION_DETECTED, STATE_3_FINDING_NEAREST_BUS_STOP, STATE_4_NAVIGATING_TO_BUS_STOP]:
            if self.walking_nav is not None:
                guidance, is_arrived = self.walking_nav.update_gps_position(lat, lon, accuracy)

                if is_arrived:
                    self._trigger_bus_stop_arrival()
                elif guidance:
                    print(f"[WalkingNav GPS Guidance] {guidance} (Remaining: {self.walking_nav.remaining_distance}m)")
                    self.voice.speak_navigation_instruction(guidance, cooldown_key="walking_guidance", cooldown_duration=7.0)

        # Stage 3: On-Bus Navigation stop proximity tracking
        elif state == STATE_10_ON_BUS_NAVIGATION:
            self._check_on_bus_gps_progress(lat, lon)

    def _trigger_bus_stop_arrival(self, simulated: bool = False):
        """
        Triggered when user physically reaches the bus stop (via Phone GPS <= 15m)
        or when simulated via 'W' in --demo mode.
        """
        with self.state_lock:
            if self.current_state in [
                STATE_5_BUS_STOP_REACHED,
                STATE_6_WAITING_FOR_DESTINATION,
                STATE_7_SEARCHING_FOR_BUS,
                STATE_8_VERIFYING_BUS,
                STATE_9_CORRECT_BUS_FOUND,
                STATE_10_ON_BUS_NAVIGATION,
                STATE_11_DESTINATION_REACHED
            ]:
                return
            stop_name = self.target_bus_stop_name or (self.walking_nav.target_bus_stop_name if self.walking_nav else "the bus stop")

            if self.bus_stop_announced and stop_name in self.announced_bus_stops:
                return

            self.bus_stop_announced = True
            self.announced_bus_stops.add(stop_name)

        arrival_msg = f"You have reached {stop_name}."
        print(f"\n[BUS STOP REACHED] {arrival_msg}")

        # Priority 2: Preempts any normal object TTS and sets object voice suppression
        self.set_state(STATE_5_BUS_STOP_REACHED, arrival_msg, priority_tier=PRIORITY_2_BUS_STOP_REACHED)

        # Check if destination is already locked (e.g. from command line --dest or earlier input)
        with self.state_lock:
            has_locked_dest = bool(self.target_destination and self.destination_locked)

        if has_locked_dest:
            print(f"[Main] Destination is already set to '{self.target_destination}'. Transitioning directly to bus scanning.")
            t_search = threading.Timer(2.5, self._transition_to_bus_search)
            t_search.daemon = True
            t_search.start()
        else:
            # Transition to asking destination after reaching bus stop
            t_dest = threading.Timer(2.5, self._start_destination_selection)
            t_dest.daemon = True
            t_dest.start()

    def _start_destination_selection(self):
        """
        Interactive destination dialog initiated AFTER reaching the bus stop.
        Asks 'Where would you like to go?' and activates phone voice receiver.
        """
        with self.state_lock:
            if self.target_destination and self.destination_locked:
                # If destination was already confirmed & locked, proceed straight to bus search
                self._transition_to_bus_search()
                return

        # Purge any stale destination prompts
        self.voice.clear_destination_prompts()

        ask_msg = "Where would you like to go?"
        print(f"\n[DESTINATION PROMPT] {ask_msg}")
        self.set_state(STATE_6_WAITING_FOR_DESTINATION, ask_msg, priority_tier=PRIORITY_3_DESTINATION_CONFIRMED)

        def _voice_listen_task():
            if not self.running or self.destination_locked:
                return
            selected_dest = self.voice_input.interactive_select_destination(
                self.voice,
                max_attempts=VOICE_DESTINATION_MAX_RETRIES + 1
            )
            if selected_dest:
                with self.state_lock:
                    if self.destination_locked:
                        return
                    self.target_destination = selected_dest.upper()
                    self.destination_locked = True
                self.location_service.set_target_destination(self.target_destination, locked=True)
                self.voice_input.cancel_listening()
                self.voice.clear_destination_prompts()
                dest_msg = f"Destination is set to {self.target_destination.title()}."
                print(f"[Destination] {dest_msg}")
                # Priority 3: Destination Confirmed
                self.voice.speak_destination_confirmed(dest_msg, self.target_destination)
                self._transition_to_bus_search()
            else:
                with self.state_lock:
                    if not self.destination_locked:
                        print("[Main] Destination selection pending. Waiting for voice input from phone...")

        threading.Thread(target=_voice_listen_task, daemon=True, name="DestListenWorker").start()

    def _transition_to_bus_search(self):
        """Starts camera bus scanning and LED OCR."""
        with self.state_lock:
            if self.current_state in [
                STATE_7_SEARCHING_FOR_BUS,
                STATE_8_VERIFYING_BUS,
                STATE_9_CORRECT_BUS_FOUND,
                STATE_10_ON_BUS_NAVIGATION
            ]:
                return
            dest = self.target_destination or "your destination"

        # Clear any leftover destination questions
        self.voice.clear_destination_prompts()

        prompt_msg = f"Searching for buses heading towards {dest}."
        print(f"\n[BUS SEARCH] {prompt_msg}")
        self.set_state(STATE_7_SEARCHING_FOR_BUS, prompt_msg, priority_tier=PRIORITY_4_BUS_ANNOUNCEMENT)

    def _session_flow_worker(self):
        """
        Background worker managing initial phone GPS connection and walking guidance.
        Runs asynchronously without blocking the live camera preview.
        """
        try:
            if self.is_demo_mode:
                self.gps_server.start()
                if self.walking_nav is None:
                    default_start = self.start_location_name or "GORAGUNTEPALYA"
                    self.start_location_name = default_start
                    self.current_location_info = self.location_service.set_prototype_location(default_start)
                    self.walking_nav = WalkingNavigator(start_location_name=default_start)
                    self.target_bus_stop_name = self.walking_nav.target_bus_stop_name

                target_stop = self.walking_nav.target_bus_stop_name if self.walking_nav else (self.target_bus_stop_name or "Nearest Bus Stop")
                initial_msg = (
                    f"College demonstration mode active. Starting at {self.start_location_name}. "
                    f"Walking to {target_stop}. "
                    f"Press W or Space to simulate reaching the bus stop."
                )
                print(f"\n[DEMO MODE] {initial_msg}")
                self.set_state(STATE_4_NAVIGATING_TO_BUS_STOP, initial_msg, priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION)
                return

            if self.is_prototype_mode:
                self.gps_server.start()
                if self.walking_nav is None:
                    default_start = self.start_location_name or "GORAGUNTEPALYA"
                    self.start_location_name = default_start
                    self.current_location_info = self.location_service.set_prototype_location(default_start)
                    self.walking_nav = WalkingNavigator(start_location_name=default_start)
                    self.target_bus_stop_name = self.walking_nav.target_bus_stop_name

                target_stop = self.walking_nav.target_bus_stop_name if self.walking_nav else (self.target_bus_stop_name or "Nearest Bus Stop")
                initial_msg = (
                    f"Navigation initialized. Starting at {self.start_location_name}. "
                    f"Walking to {target_stop}."
                )
                print(f"\n[PROTOTYPE MODE] {initial_msg}")
                self.set_state(STATE_4_NAVIGATING_TO_BUS_STOP, initial_msg, priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION)
                return

            # Real Phone GPS Mode
            self.gps_server.start()

            # Startup Announcements (Priority 7: Informational)
            self.voice.speak_informational("Smart Navigation is starting.")
            time.sleep(1.8)
            self.voice.speak_informational("Waiting for your phone GPS location.")

            print("\n[SmartNav] Waiting for real GPS coordinates from Android phone...")
            self.location_service.wait_for_initial_gps(timeout_seconds=None, print_interval=4.0)

            if not self.running:
                return

            # Allow phone GPS 1-3 seconds to lock onto high-accuracy satellite fix
            stab_start = time.time()
            while self.running and (time.time() - stab_start < 3.0):
                cur = self.location_service.get_current_location()
                if cur.get("accuracy") is not None and cur.get("accuracy") <= 25.0:
                    break
                time.sleep(0.2)

            loc_info = self.location_service.get_current_location()
            self.set_state(STATE_2_CURRENT_LOCATION_DETECTED, priority_tier=PRIORITY_7_INFORMATIONAL)

            lat = loc_info["lat"]
            lon = loc_info["lon"]

            self.set_state(STATE_3_FINDING_NEAREST_BUS_STOP, priority_tier=PRIORITY_7_INFORMATIONAL)
            nearest_stops = self.bmtc_db.find_nearest_stops(lat, lon, limit=2)

            top_lat = None
            top_lon = None
            if nearest_stops:
                top_stop = nearest_stops[0]
                self.target_bus_stop_name = top_stop["name"]
                top_lat = top_stop.get("lat")
                top_lon = top_stop.get("lon")
                dist_m = int(top_stop["distance"])
                detected_msg = "Your current location has been detected."
                stop_msg = f"The nearest bus stop is {self.target_bus_stop_name}, approximately {dist_m} meters away."

                if len(nearest_stops) > 1 and dist_m > 30:
                    second_stop = nearest_stops[1]
                    second_msg = f"Second nearest stop is {second_stop['name']}, {int(second_stop['distance'])} meters away."
                else:
                    second_msg = None
            else:
                self.target_bus_stop_name = loc_info.get("bus_stop") or "Nearest Bus Stop"
                top_lat = loc_info.get("lat")
                top_lon = loc_info.get("lon")
                dist_m = int(loc_info.get("distance_to_bus_stop", 90))
                detected_msg = "Your current location has been detected."
                stop_msg = f"The nearest bus stop is {self.target_bus_stop_name}, approximately {dist_m} meters away."
                second_msg = None

            print(f"\n[Location] {detected_msg}")
            print(f"[Location] {stop_msg}")
            self.voice.speak_informational(detected_msg)
            time.sleep(2.0)
            self.voice.speak_informational(stop_msg)
            time.sleep(2.5)

            if second_msg:
                print(f"[Location] {second_msg}")
                self.voice.speak_informational(second_msg)
                time.sleep(2.0)

            # Initialize walking navigator to the nearest bus stop safely
            self.walking_nav = WalkingNavigator(
                start_lat=lat,
                start_lon=lon,
                target_bus_stop_name=self.target_bus_stop_name,
                target_lat=top_lat,
                target_lon=top_lon
            )

            # Check if user is already at bus stop (<= 15m)
            if (self.walking_nav and self.walking_nav.reached_bus_stop) or dist_m <= GPS_ARRIVAL_DISTANCE_METERS:
                self._trigger_bus_stop_arrival()
            else:
                guidance = self.walking_nav.get_current_guidance() if self.walking_nav else f"Head towards {self.target_bus_stop_name}."
                start_walk_msg = f"Walking to {self.target_bus_stop_name}. {guidance}"
                self.set_state(STATE_4_NAVIGATING_TO_BUS_STOP, start_walk_msg, priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION)

        except Exception as e:
            import traceback
            print(f"\n[SessionFlowWorker ERROR] Exception in SessionFlowWorker: {e}")
            traceback.print_exc()

    def initialize_phone_gps_session(self):
        """Synchronous session initialization wrapper for standalone/test execution."""
        self._session_flow_worker()

    def start_background_threads(self):
        """Spawns non-blocking background workers for Camera Capture, Object/Bus Detection and LED OCR."""
        cam_thread = threading.Thread(target=self._camera_capture_worker, daemon=True, name="CamCaptureWorker")
        detect_thread = threading.Thread(target=self._detection_worker, daemon=True, name="DetectWorker")
        ocr_thread = threading.Thread(target=self._ocr_worker, daemon=True, name="OCRWorker")
        cam_thread.start()
        detect_thread.start()
        ocr_thread.start()
        print("[Threads] Background camera capture, detection & OCR workers running.")

    def _camera_capture_worker(self):
        """Dedicated DirectShow camera capture thread ensuring silky smooth preview with zero latency."""
        while self.running:
            if self.cap.isOpened():
                success, frame = self.cap.read()
                if success and frame is not None:
                    with self.frame_lock:
                        self.latest_frame = frame.copy()
                else:
                    time.sleep(0.01)
            else:
                time.sleep(0.05)

    def _detection_worker(self):
        """
        Runs YOLO obstacle and bus detection.
        Feeds obstacle safety tracker for non-disturbing prioritized warnings.
        """
        first_frame_logged = False

        while self.running:
            time.sleep(0.03)
            with self.frame_lock:
                if self.latest_frame is None:
                    continue
                frame_copy = self.latest_frame.copy()

            if not first_frame_logged:
                first_frame_logged = True
                h, w = frame_copy.shape[:2]
                print(f"[Camera] First frame captured successfully | Resolution: {w}x{h} | Mean: {np.mean(frame_copy):.1f}")
                print(f"[YOLO] Frame received | Shape: ({h}, {w}, 3) | Inference running")

            with self.state_lock:
                state = self.current_state

            try:
                results = self.detector.yolo.predict(
                    source=frame_copy,
                    conf=BUS_CONFIDENCE_THRESHOLD,
                    imgsz=YOLO_IMG_SIZE,
                    verbose=False
                )


                best_bus = None
                best_bus_conf = 0.0
                detected_raw_boxes = []

                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = self.detector.yolo.names[cls_id]
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        # Bus detection
                        if cls_name.lower() in ["bus", "truck"] and conf > best_bus_conf:
                            best_bus = (x1, y1, x2, y2)
                            best_bus_conf = conf

                        # Obstacle detection
                        if cls_name in IMPORTANT_OBJECTS and conf >= 0.40:
                            detected_raw_boxes.append((cls_name, conf, (x1, y1, x2, y2)))

                # Update Obstacle Safety Tracker
                tracked_obstacles = self.obstacle_tracker.update(detected_raw_boxes, frame_copy.shape[1])

                now = time.time()
                if best_bus is not None:
                    # Debounce bus detection and trigger dedicated OCR session if in searching state
                    with self.state_lock:
                        st = self.current_state

                    if st == STATE_7_SEARCHING_FOR_BUS:
                        if not self.stabilizer.is_session_active() and (now - self.last_bus_ocr_session_time >= self.bus_ocr_cooldown):
                            self.last_bus_ocr_session_time = now
                            self.stabilizer.start_session(bus_id=f"BUS_{int(now)}")
                            self.ocr_timeout_announced = False
                            print(f"[BUS DETECTED] New bus in view (Confidence: {best_bus_conf:.2f}). Starting dedicated LED OCR session.")
                            self.set_state(STATE_8_VERIFYING_BUS)
                    elif now - self.last_bus_detect_print >= 12.0:
                        self.last_bus_detect_print = now
                        print(f"[BUS DETECTED] Bus in view (Confidence: {best_bus_conf:.2f})")

                with self.state_lock:
                    self.detected_bus_box = best_bus
                    self.detected_bus_conf = best_bus_conf
                    self.detected_obstacles = tracked_obstacles                # Intelligent Non-Disturbing Voice Alerts (Active in walking, standing & egress modes)
                if state in [
                    STATE_1_WAITING_FOR_PHONE_GPS,
                    STATE_2_CURRENT_LOCATION_DETECTED,
                    STATE_3_FINDING_NEAREST_BUS_STOP,
                    STATE_4_NAVIGATING_TO_BUS_STOP,
                    STATE_5_BUS_STOP_REACHED,
                    STATE_6_WAITING_FOR_DESTINATION,
                    STATE_12_POST_BUS_WALKING
                ]:
                    alert_msg = self.obstacle_tracker.evaluate_voice_alerts(self.voice)
                    if alert_msg:
                        self.last_voice_announcement = alert_msg
                        print(f"  [OBSTACLE ALERT] {alert_msg}")

            except Exception as e:
                print(f"[DetectWorker] Error: {e}")

    def _ocr_worker(self):
        """
        Asynchronously reads Front LED displays via OCR.
        Dedicated OCR session runs for max 10 seconds.
        Early confirmation exits on 2 consecutive high-confidence identical readings.
        ACTIVE ONLY during STATE_7_SEARCHING_FOR_BUS and STATE_8_VERIFYING_BUS.
        """
        while self.running:
            time.sleep(0.02)
            now = time.time()
            if self.ocr_busy:
                continue

            with self.state_lock:
                state = self.current_state
                bus_box = self.detected_bus_box

            # Check dedicated OCR session timeout (10 seconds max window)
            if self.stabilizer.is_session_active() and self.stabilizer.is_timeout(OCR_SESSION_TIMEOUT_SECONDS):
                print(f"[OCR TIMEOUT] 10-second OCR session window expired.")
                self.stabilizer.end_session()
                if not self.ocr_timeout_announced:
                    self.ocr_timeout_announced = True
                    timeout_msg = "Unable to read the bus number. Searching for the next bus."
                    print(f"[OCR TIMEOUT] {timeout_msg}")
                    self.voice.speak_bus_announcement(timeout_msg, route_id="TIMEOUT", is_match=False)
                with self.state_lock:
                    if self.current_state == STATE_8_VERIFYING_BUS:
                        self.set_state(STATE_7_SEARCHING_FOR_BUS)
                self.last_bus_ocr_session_time = time.time()
                continue

            if (now - self.last_ocr_time < OCR_INTERVAL):
                continue

            # OCR is ONLY active in SEARCHING_FOR_BUS and VERIFYING_BUS states, and stops immediately once bus confirmed
            if state not in [STATE_7_SEARCHING_FOR_BUS, STATE_8_VERIFYING_BUS] or self.confirmed_route is not None or self.arrival_announced:
                continue

            with self.frame_lock:
                if self.latest_frame is None:
                    continue
                frame_copy = self.latest_frame.copy()

            h, w = frame_copy.shape[:2]
            crop_to_scan = None
            scan_box_coords = None
            scan_label = "ROUTE NUMBER ONLY"
            t_crop_start = time.perf_counter()

            if bus_box is not None:
                bx1, by1, bx2, by2 = bus_box
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(w, bx2), min(h, by2)
                bus_crop = frame_copy[by1:by2, bx1:bx2]

                if bus_crop.size > 0:
                    route_coords = extract_route_number_led_region(bus_crop)
                    if route_coords is not None:
                        tx1, ty1, tx2, ty2 = route_coords
                        crop_to_scan = bus_crop[ty1:ty2, tx1:tx2]
                        scan_box_coords = (bx1 + tx1, by1 + ty1, bx1 + tx2, by1 + ty2)
                        scan_label = "ROUTE NUMBER ONLY"
                    else:
                        bh, bw = bus_crop.shape[:2]
                        tx1 = int(bw * 0.04)
                        tx2 = int(bw * 0.48)
                        ty1 = int(bh * 0.02)
                        ty2 = int(bh * 0.42)
                        crop_to_scan = bus_crop[ty1:ty2, tx1:tx2]
                        scan_box_coords = (bx1 + tx1, by1 + ty1, bx1 + tx2, by1 + ty2)
                        scan_label = "ROUTE NUMBER ONLY"

            # Fallback scan zone
            if crop_to_scan is None or crop_to_scan.size == 0:
                cw_start, cw_end = int(w * 0.04), int(w * 0.48)
                ch_start, ch_end = int(h * 0.02), int(h * 0.42)
                crop_to_scan = frame_copy[ch_start:ch_end, cw_start:cw_end]
                scan_box_coords = (cw_start, ch_start, cw_end, ch_end)
                scan_label = "ROUTE NUMBER ONLY"

            t_crop_end = time.perf_counter()
            crop_time_ms = (t_crop_end - t_crop_start) * 1000.0

            with self.state_lock:
                self.active_scan_box = scan_box_coords
                self.active_scan_label = scan_label
                self.latest_led_crop_preview = crop_to_scan.copy()

            self.ocr_busy = True
            self.last_ocr_time = now

            try:
                ocr_results = self.detector.read_bus_numbers(crop_to_scan)

                if ocr_results:
                    num_type, number_str, dest_str, conf, variant_name = ocr_results[0]

                    # Filter low-confidence OCR noise
                    if conf >= MIN_OCR_CONFIDENCE:
                        # Validate candidate against BMTC route database
                        if not validate_route_in_bmtc_db(number_str):
                            print(f"[OCR REJECT] Candidate '{number_str}' not found in BMTC route database.")
                        else:
                            # Start dedicated session if not already running
                            if not self.stabilizer.is_session_active():
                                self.stabilizer.start_session(bus_id=f"BUS_{int(now)}")
                                self.ocr_timeout_announced = False

                            print(f"[LED OCR] {number_str} | Conf: {conf:.2f} | Var: {variant_name}")

                            # Update state to verifying bus
                            if state == STATE_7_SEARCHING_FOR_BUS:
                                self.set_state(STATE_8_VERIFYING_BUS)

                            # Feed Stabilizer consensus (supports early exit on 2 consecutive high-conf readings)
                            confirmed = self.stabilizer.add_reading(
                                num_type=num_type,
                                number_str=number_str,
                                destination=dest_str,
                                confidence=conf,
                                variant_name=variant_name
                            )

                            # Synchronize active candidate with leading stabilizer candidate
                            st_num, st_conf, _, st_votes, _, _, _, _ = self.stabilizer.get_status_summary()
                            with self.state_lock:
                                if st_num and st_num != "SCANNING":
                                    self.active_route_number = st_num

                            # Route confirmed by temporal consensus / early exit
                            if confirmed is not None and not self.arrival_announced:
                                conf_type, conf_number, conf_dest, conf_score, conf_var = confirmed
                                self.stabilizer.end_session()
                                self._handle_confirmed_route(conf_type, conf_number, conf_dest)

            except Exception as e:
                print(f"[OCRWorker] Error: {e}")
            finally:
                self.ocr_busy = False

    def _handle_confirmed_route(self, num_type: str, number_str: str, dest_str: str | None):
        """
        Handles confirmed route reading:
        - Checks match with target destination.
        - Announces arrival if match (Priority 4).
        - Announces rejection if mismatch (Priority 4).
        - Automatically transitions to boarding.
        """
        boarding_loc = self.target_bus_stop_name or self.start_location_name or ""
        target_dest = self.target_destination

        if not target_dest:
            print(f"[OCR] Route {number_str} detected, but target destination is not set yet.")
            return

        is_match, route_info = check_route_destination_match(
            route_str=number_str,
            target_destination=target_dest,
            boarding_location=boarding_loc
        )

        now = time.time()

        if is_match:
            print("\n" + "=" * 60)
            print(f"[MATCH CONFIRMED] Bus {number_str} matches journey to {target_dest}!")
            print("=" * 60)

            self.arrival_announced = True
            self.confirmed_route = number_str
            self.on_bus_route_id = number_str
            self.active_route_info = route_info

            # Load verified stop sequence for on-bus navigation
            self.on_bus_stops = self.bmtc_db.get_stop_sequence_between(
                route_id=number_str,
                boarding_stop=boarding_loc,
                destination_stop=target_dest
            )
            self.on_bus_stop_index = 0

            # Arrival voice announcement (Priority 4: CORRECT BUS)
            arrival_msg = f"Your bus has arrived. Bus number {number_str} towards {target_dest}. Please board the bus."
            self.last_voice_announcement = arrival_msg
            self.set_state(STATE_9_CORRECT_BUS_FOUND, arrival_msg, priority_tier=PRIORITY_4_BUS_ANNOUNCEMENT)

            # Automatic transition to on-bus navigation after 5 seconds
            t_board = threading.Timer(5.0, self.auto_board_bus)
            t_board.daemon = True
            t_board.start()

        else:
            # End OCR session and set debounce cooldown on mismatch
            self.stabilizer.end_session()
            self.last_bus_ocr_session_time = time.time()

            # Mismatch bus announcement with cooldown (Priority 4: Wrong BUS)
            last_spoken = self.last_mismatch_spoken.get(number_str, 0)
            if now - last_spoken > 10.0:
                self.last_mismatch_spoken[number_str] = now
                mismatch_msg = f"Bus number {number_str} detected, but this bus does not go to {target_dest}. Continue waiting."
                print(f"[MISMATCH] {mismatch_msg}")
                self.last_voice_announcement = mismatch_msg
                self.voice.speak_bus_announcement(mismatch_msg, number_str, is_match=False)

            with self.state_lock:
                if self.current_state == STATE_8_VERIFYING_BUS:
                    self.set_state(STATE_7_SEARCHING_FOR_BUS)

    def auto_board_bus(self):
        """Automatically transitions to on-bus navigation without pressing any key."""
        with self.state_lock:
            state = self.current_state

        if state == STATE_9_CORRECT_BUS_FOUND:
            board_msg = f"Boarded bus {self.on_bus_route_id}. Starting on-bus navigation towards {self.target_destination}."
            print(f"\n[BOARDING] {board_msg}")
            self.set_state(STATE_10_ON_BUS_NAVIGATION, board_msg, priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION)

            if len(self.on_bus_stops) > 1:
                next_stop = self.on_bus_stops[1]["name"]
                self.on_bus_stop_index = 1
                threading.Timer(
                    3.0,
                    lambda: self.voice.speak_navigation_instruction(f"Next stop: {next_stop}.")
                ).start()

    def _check_on_bus_gps_progress(self, lat: float, lon: float):
        """Tracks live GPS progress along verified sequential on-bus stops."""
        if not self.on_bus_stops:
            return

        now = time.time()
        if now - self.last_stop_announce_time < 12.0:
            return

        # Check proximity to current target intermediate stop
        if self.on_bus_stop_index < len(self.on_bus_stops):
            target_stop = self.on_bus_stops[self.on_bus_stop_index]
            s_lat = target_stop.get("lat")
            s_lon = target_stop.get("lon")

            if s_lat is not None and s_lon is not None:
                dist = haversine_distance(lat, lon, s_lat, s_lon)

                # Approaching stop (within 60 meters)
                if dist <= ON_BUS_STOP_ARRIVAL_RADIUS_METERS:
                    self.last_stop_announce_time = now

                    # Destination stop reached!
                    if self.on_bus_stop_index >= len(self.on_bus_stops) - 1:
                        dest_msg = (
                            f"You have reached your destination: {self.target_destination}. "
                            "Please prepare to leave the bus. You may leave the bus now."
                        )
                        print(f"\n[DESTINATION ARRIVAL] {dest_msg}\n")
                        self.set_state(STATE_11_DESTINATION_REACHED, dest_msg, priority_tier=PRIORITY_2_BUS_STOP_REACHED)
                        threading.Timer(6.0, self._transition_to_post_bus).start()
                    else:
                        stop_name = target_stop["name"]
                        stop_msg = f"Approaching stop: {stop_name}."
                        print(f"[OnBusNav] {stop_msg}")
                        self.voice.speak_navigation_instruction(stop_msg)
                        self.on_bus_stop_index += 1

    def advance_next_stop(self):
        """Manual developer override to advance sequential on-bus stops."""
        if self.current_state != STATE_10_ON_BUS_NAVIGATION:
            return

        self.on_bus_stop_index += 1
        if self.on_bus_stop_index >= len(self.on_bus_stops) - 1:
            dest_msg = (
                f"You have reached your destination: {self.target_destination}. "
                "Please prepare to leave the bus. You may leave the bus now."
            )
            print(f"\n[DESTINATION ARRIVAL] {dest_msg}\n")
            self.set_state(STATE_11_DESTINATION_REACHED, dest_msg, priority_tier=PRIORITY_2_BUS_STOP_REACHED)
            threading.Timer(5.0, self._transition_to_post_bus).start()
        else:
            current_stop = self.on_bus_stops[self.on_bus_stop_index]["name"]
            stop_msg = f"Next stop: {current_stop}."
            print(f"[OnBusNav] {stop_msg}")
            self.last_voice_announcement = stop_msg
            self.voice.speak_navigation_instruction(stop_msg)

    def _transition_to_post_bus(self):
        """Transitions to post-bus walking / environment mode."""
        post_msg = "Post-bus walking mode active. Assistive obstacle detection resumed."
        print(f"\n[POST-BUS] {post_msg}\n")
        self.set_state(STATE_12_POST_BUS_WALKING, post_msg, priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION)

    def advance_walking_step(self):
        """Manual developer step advance during walking."""
        if not self.walking_nav:
            return
        instruction, is_arrived = self.walking_nav.advance_step()
        if is_arrived:
            self._trigger_bus_stop_arrival()
        else:
            self.voice.speak_navigation_instruction(instruction)

    def draw_hud(self, frame: np.ndarray) -> np.ndarray:
        """Renders clean, non-intrusive HUD overlay."""
        h, w = frame.shape[:2]
        canvas = frame.copy()

        with self.state_lock:
            state = self.current_state
            bus_box = self.detected_bus_box
            bus_conf = self.detected_bus_conf
            scan_box = self.active_scan_box
            scan_label = self.active_scan_label
            obstacles = list(self.detected_obstacles)

        loc_info = self.location_service.get_current_location()

        # Top Status Bar
        cv2.rectangle(canvas, (0, 0), (w, 36), (15, 15, 18), -1)

        state_display = state.replace("STATE_", "").replace("_", " ")
        if "CORRECT_BUS" in state or "DESTINATION_REACHED" in state:
            theme_color = (0, 255, 0)
        elif "BUS" in state:
            theme_color = (0, 215, 255)
        else:
            theme_color = (255, 200, 0)

        cv2.line(canvas, (0, 36), (w, 36), theme_color, 2)

        start_name = self.start_location_name or loc_info.get("name") or "DETECTING..."
        dest_name = self.target_destination or "PENDING"
        left_text = f"LOC: {start_name}  |  DEST: {dest_name}  |  STATUS: {state_display}"
        cv2.putText(canvas, left_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        # GPS Badge
        if loc_info.get("is_real_gps") and loc_info.get("connected"):
            acc_str = f" ({loc_info.get('accuracy', 0):.1f}m)" if loc_info.get('accuracy') else ""
            gps_label = f"PHONE GPS{acc_str}"
            gps_color = (0, 255, 100)
        elif loc_info.get("is_prototype"):
            gps_label = "PROTOTYPE GPS"
            gps_color = (0, 180, 255)
        else:
            gps_label = "WAITING GPS"
            gps_color = (0, 215, 255)

        right_text = f"{gps_label}  |  FPS: {self.fps:.0f}"
        cv2.putText(canvas, right_text, (w - 220, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.40, gps_color, 1)

        # Phone Connection QR Code Card on Preview (Active in STATE_1 when NOT connected)
        phone_connected = (
            loc_info.get("connected", False)
            or loc_info.get("is_real_gps", False)
            or self.location_service.has_valid_gps()
            or (self.gps_update_count > 0)
        )
        if state == STATE_1_WAITING_FOR_PHONE_GPS and not phone_connected and getattr(self.gps_server, "qr_image", None) is not None:
            try:
                qr_img = self.gps_server.qr_image
                qh, qw = qr_img.shape[:2]
                card_w = qw + 30
                card_h = qh + 75
                cx1 = w - card_w - 15
                cy1 = 45
                cx2 = cx1 + card_w
                cy2 = cy1 + card_h

                if cx1 > 0 and cy2 < h:
                    overlay = canvas.copy()
                    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (12, 18, 30), -1)
                    cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
                    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (0, 215, 255), 2)

                    cv2.putText(canvas, "SCAN TO CONNECT PHONE", (cx1 + 10, cy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

                    q_x = cx1 + 15
                    q_y = cy1 + 28
                    canvas[q_y:q_y + qh, q_x:q_x + qw] = qr_img

                    url_short = f"https://{self.gps_server.lan_ip}:{self.gps_server.port}"
                    cv2.putText(canvas, url_short, (cx1 + 8, cy2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            except Exception:
                pass

        # Bounding Boxes for Obstacles
        if state in [
            STATE_1_WAITING_FOR_PHONE_GPS,
            STATE_2_CURRENT_LOCATION_DETECTED,
            STATE_3_FINDING_NEAREST_BUS_STOP,
            STATE_4_NAVIGATING_TO_BUS_STOP,
            STATE_5_BUS_STOP_REACHED,
            STATE_6_WAITING_FOR_DESTINATION,
            STATE_12_POST_BUS_WALKING
        ]:
            for name, zone, pos, (ox1, oy1, ox2, oy2), conf, traj in obstacles:
                color = (0, 0, 255) if zone == "CRITICAL" else ((0, 215, 255) if zone == "CLOSE" else (0, 255, 0))
                cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), color, 2)
                cv2.putText(canvas, f"{name.upper()} ({zone})", (ox1, max(48, oy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

            if self.walking_nav and state == STATE_4_NAVIGATING_TO_BUS_STOP:
                walk_sub = f"Walking to {self.walking_nav.target_bus_stop_name}: {self.walking_nav.remaining_distance}m remaining"
                cv2.putText(canvas, walk_sub, (12, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1)

        # Bus & LED Scan Boxes
        elif state in [STATE_7_SEARCHING_FOR_BUS, STATE_8_VERIFYING_BUS, STATE_9_CORRECT_BUS_FOUND]:
            if bus_box is not None:
                bx1, by1, bx2, by2 = bus_box
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.putText(canvas, f"BUS {bus_conf:.2f}", (bx1, max(48, by1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)

            if scan_box is not None:
                sx1, sy1, sx2, sy2 = scan_box
                cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (0, 215, 255), 2)
                cv2.putText(canvas, scan_label, (sx1, max(48, sy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1)

            # OCR Thumbnail Preview & Voting Panel
            if self.latest_led_crop_preview is not None and self.latest_led_crop_preview.size > 0:
                try:
                    pw, ph = 140, 42
                    px, py = w - pw - 12, 45
                    preview_thumb = cv2.resize(self.latest_led_crop_preview, (pw, ph), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(canvas, (px - 2, py - 2), (px + pw + 2, py + ph + 46), (20, 20, 25), -1)
                    cv2.rectangle(canvas, (px - 2, py - 2), (px + pw + 2, py + ph + 46), (0, 215, 255), 1)
                    canvas[py:py + ph, px:px + pw] = preview_thumb

                    st_number, st_conf, st_var, st_votes, st_min_votes, st_elapsed, st_window, st_confirmed = self.stabilizer.get_status_summary()

                    if state == STATE_9_CORRECT_BUS_FOUND or self.confirmed_route:
                        dbg1 = f"BUS: {self.active_route_number or self.confirmed_route}"
                        dbg2 = f"DEST: {self.target_destination}"
                        dbg3 = "STATUS: CORRECT BUS FOUND"
                        st_col = (0, 255, 0)
                    elif st_number and st_number != "SCANNING" and st_votes > 0:
                        dbg1 = f"VERIFYING: {st_number}"
                        dbg2 = f"TIME: {st_elapsed:.1f}s"
                        dbg3 = f"SEEN: {st_votes}/{st_min_votes}"
                        st_col = (0, 215, 255)
                    else:
                        dbg1 = "OCR: SCANNING"
                        dbg2 = "VAR: SEARCHING"
                        dbg3 = f"STABLE: 0/{st_min_votes}"
                        st_col = (180, 180, 180)

                    cv2.putText(canvas, dbg1, (px + 3, py + ph + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                    cv2.putText(canvas, dbg2, (px + 3, py + ph + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 220, 255), 1)
                    cv2.putText(canvas, dbg3, (px + 3, py + ph + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.35, st_col, 1)
                except Exception:
                    pass

        # Spoken Voice Subtitle
        if self.last_voice_announcement:
            sub_text = f"VOICE: \"{self.last_voice_announcement}\""
            (sw, sh), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.putText(canvas, sub_text, ((w - sw) // 2, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        return canvas

    def run(self):
        """Main application loop."""
        print()
        print("=" * 70)
        mode_label = "COLLEGE DEMO MODE" if self.is_demo_mode else ("PROTOTYPE MODE" if self.is_prototype_mode else "REAL PHONE GPS MODE")
        print(f" OPERATING MODE: {mode_label}")
        print(f" START LOCATION: {self.start_location_name or 'Auto-Detecting via Phone GPS...'}")
        print(f" TARGET DESTINATION: {self.target_destination or 'Will ask after reaching bus stop'}")
        print(f" LOCATION SOURCE: {self.location_service.get_current_location()['source_label']}")
        if self.walking_nav:
            print(f" NEAREST BUS STOP: {self.walking_nav.target_bus_stop_name} ({self.walking_nav.total_distance}m)")
        print(" Controls:")
        if self.is_demo_mode:
            print("   [W/SPACE] Simulate Bus Stop Arrival & Ask Destination (Demo Mode)")
        else:
            print("   [W/SPACE] Advance Step (Developer Override)")
        print("   [D] Choose/Speak Destination | [N] Next Stop | [V] Voice Mute | [E] Env Query | [Q] Quit")
        print("=" * 70)
        print()

        # Start background workers (Camera Capture, YOLO, OCR)
        self.start_background_threads()

        # Start non-blocking session workflow worker
        session_thread = threading.Thread(target=self._session_flow_worker, daemon=True, name="SessionFlowWorker")
        session_thread.start()

        while self.running:
            frame = None
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()

            if frame is None:
                # Direct read fallback if background capture hasn't produced a frame yet
                if self.cap.isOpened():
                    success, direct_frame = self.cap.read()
                    if success and direct_frame is not None:
                        frame = direct_frame
                        with self.frame_lock:
                            self.latest_frame = frame.copy()

                if frame is None:
                    time.sleep(0.02)
                    continue

            self.frame_counter += 1
            now = time.time()
            if now - self.fps_timer >= 1.0:
                self.fps = self.frame_counter / (now - self.fps_timer)
                self.frame_counter = 0
                self.fps_timer = now

            annotated_frame = self.draw_hud(frame)
            cv2.imshow("Smart Navigation System", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [ord("q"), ord("Q"), 27]:
                break
            elif key in [ord("w"), ord("W"), ord(" ")]:
                if self.is_demo_mode:
                    if self.current_state in [
                        STATE_1_WAITING_FOR_PHONE_GPS,
                        STATE_2_CURRENT_LOCATION_DETECTED,
                        STATE_3_FINDING_NEAREST_BUS_STOP,
                        STATE_4_NAVIGATING_TO_BUS_STOP
                    ]:
                        print(f"\n[DEMO] 'W' key pressed -> Simulating Arrival at Bus Stop: {self.target_bus_stop_name or 'Nearest Bus Stop'}")
                        self._trigger_bus_stop_arrival(simulated=True)
                    elif self.current_state == STATE_10_ON_BUS_NAVIGATION:
                        self.advance_next_stop()
                else:
                    if self.current_state in [STATE_1_WAITING_FOR_PHONE_GPS, STATE_4_NAVIGATING_TO_BUS_STOP]:
                        self.advance_walking_step()
                    elif self.current_state == STATE_10_ON_BUS_NAVIGATION:
                        self.advance_next_stop()
            elif key in [ord("d"), ord("D")]:
                if self.current_state in [
                    STATE_1_WAITING_FOR_PHONE_GPS,
                    STATE_2_CURRENT_LOCATION_DETECTED,
                    STATE_3_FINDING_NEAREST_BUS_STOP,
                    STATE_4_NAVIGATING_TO_BUS_STOP,
                    STATE_5_BUS_STOP_REACHED,
                    STATE_6_WAITING_FOR_DESTINATION
                ]:
                    print("\n[KEYBOARD] 'D' pressed -> Activating Destination Selection")
                    self._start_destination_selection()
            elif key in [ord("n"), ord("N")]:
                self.advance_next_stop()
            elif key in [ord("e"), ord("E")]:
                # Environment Query ("What's ahead?")
                env_desc = self.obstacle_tracker.get_environment_summary()
                print(f"\n[ENV QUERY] \"{env_desc}\"")
                self.voice.speak_user_query(env_desc)
            elif key in [ord("v"), ord("V")]:
                is_on = self.voice.toggle()
                state_str = "enabled" if is_on else "muted"
                print(f"[Main] Voice {state_str}")

        self.cleanup()

    def cleanup(self):
        """Releases all resources."""
        print("[SmartNav] Shutting down...")
        self.running = False
        self.location_service.remove_listener(self._on_gps_update)
        self.location_service.remove_destination_listener(self._on_phone_destination_received)
        self.gps_server.stop()
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.voice.stop()
        print("[SmartNav] Shutdown complete.")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Smart Navigation System for Visually Impaired Users")
    parser.add_argument("--demo", action="store_true", help="Enable college demonstration mode (W key simulates bus stop arrival)")
    parser.add_argument("--start", type=str, default=None, help="Starting Location (Prototype mode override)")
    parser.add_argument("--dest", type=str, default=None, help="Target Destination (e.g. Jalahalli Cross, Majestic, Airport)")
    parser.add_argument("--prototype", action="store_true", help="Force developer prototype mode without phone GPS")
    parser.add_argument("--diag-mic", action="store_true", help="Run microphone and Whisper speech recognition diagnostics")
    parser.add_argument("--diag-camera", action="store_true", help="Run camera hardware diagnostics and frame verification")
    parser.add_argument("--mic-device", type=int, default=None, help="Force specific microphone device index (e.g. 1 for Camo, 13 for Realtek)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    if args.diag_mic:
        from modules.voice_input import run_microphone_diagnostics
        run_microphone_diagnostics(force_device_index=args.mic_device)
        sys.exit(0)

    if args.diag_camera:
        from modules.camera_diag import run_camera_diagnostics
        run_camera_diagnostics(show_preview=False)
        sys.exit(0)

    start_loc = args.start
    dest_loc = args.dest
    is_proto = args.prototype or (start_loc is not None)

    app = SmartNavigationApp(
        start_location_arg=start_loc,
        destination_arg=dest_loc,
        is_prototype=is_proto,
        is_demo=args.demo,
        mic_device_arg=args.mic_device
    )
    app.run()


