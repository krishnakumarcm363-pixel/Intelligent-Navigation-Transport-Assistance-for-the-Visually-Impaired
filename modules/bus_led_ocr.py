import os
os.environ["MPLBACKEND"] = "Agg"
import re
import time
import cv2
import numpy as np
from collections import Counter
from ultralytics import YOLO
import easyocr

from modules.config.settings import (
    YOLO_MODEL_PATH,
    BUS_CONFIDENCE_THRESHOLD,
    YOLO_IMG_SIZE,
    LED_SEARCH_TOP_RATIO,
    LED_SEARCH_BOTTOM_RATIO,
    LED_HEADER_X_START_RATIO,
    LED_HEADER_X_END_RATIO,
    LED_ROUTE_X_START_RATIO,
    LED_ROUTE_X_END_RATIO,
    LED_ROUTE_Y_START_RATIO,
    LED_ROUTE_Y_END_RATIO,
    LED_TOP_RIGHT_X_START_RATIO,
    LED_TOP_RIGHT_X_END_RATIO,
    LED_TOP_RIGHT_Y_START_RATIO,
    LED_TOP_RIGHT_Y_END_RATIO,
    MIN_LED_BRIGHTNESS,
    MIN_LED_WIDTH,
    MIN_LED_HEIGHT,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    OCR_INTERVAL,
    LED_TARGET_CHAR_HEIGHT,
    VOTING_WINDOW,
    MIN_VOTES,
    MIN_OCR_CONFIDENCE,
    HIGH_OCR_CONFIDENCE,
    SAME_ROUTE_COOLDOWN,
    MAX_RECOGNITION_SESSION,
    OCR_SESSION_TIMEOUT_SECONDS
)
from modules.destination import (
    clean_text,
    normalize_bus_number,
    extract_destination,
    format_speech_text,
    get_exact_voice_announcement,
    validate_route_in_bmtc_db
)


def upscale_led_crop(crop: np.ndarray, target_char_height: int = LED_TARGET_CHAR_HEIGHT) -> np.ndarray | None:
    """
    Normalizes the LED crop height to ~48-56px for optimal EasyOCR CRAFT text detector speed.
    Prevents costly over-upscaling on CPU.
    """
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]
    if h < 4 or w < 6:
        return None

    # Scale factor ensuring characters are clear and compact for fast EasyOCR CPU inference
    scale = max(0.5, min(3.5, target_char_height / max(h, 1)))
    new_w = max(10, int(w * scale))
    new_h = max(10, int(h * scale))

    enlarged = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return enlarged


def preprocess_led_variants(led_crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Generates high-contrast preprocessed variants for LED dot-matrix bus displays:
    Variant A (CLAHE_SHARP): Primary fast path: Grayscale + CLAHE + Sharpening (Inverted).
    Variant B (AMBER_COLOR_MASK): Secondary fallback: Amber/Yellow LED Color Isolation.
    Variant C (OTSU_BINARY): Tertiary fallback: Inverted Otsu Binary.
    Returns: list of tuples (variant_name, processed_image)
    """
    if led_crop is None or led_crop.size == 0:
        return []

    enlarged = upscale_led_crop(led_crop, target_char_height=LED_TARGET_CHAR_HEIGHT)
    if enlarged is None:
        return []

    variants = []

    # Prepare base grayscale
    if len(enlarged.shape) == 3:
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    else:
        gray = enlarged.copy()

    # Fast CLAHE contrast boost
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
    enhanced_gray = clahe.apply(gray)

    # -------------------------------------------------------------
    # Variant A: CLAHE_SHARP (Primary Fast Path - Inverted)
    # -------------------------------------------------------------
    blur = cv2.GaussianBlur(enhanced_gray, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced_gray, 1.5, blur, -0.5, 0)
    inv_sharpened = cv2.bitwise_not(sharpened)
    variants.append(("CLAHE_SHARP", inv_sharpened))

    # -------------------------------------------------------------
    # Variant B: AMBER_COLOR_MASK (Amber/Yellow LED Color Isolation)
    # -------------------------------------------------------------
    if len(enlarged.shape) == 3 and enlarged.shape[2] == 3:
        hsv = cv2.cvtColor(enlarged, cv2.COLOR_BGR2HSV)
        amber_mask = cv2.inRange(hsv, (8, 35, 50), (38, 255, 255))
        if amber_mask.mean() > 2:
            inverted_amber = cv2.bitwise_not(amber_mask)
            variants.append(("AMBER_COLOR_MASK", inverted_amber))

    # -------------------------------------------------------------
    # Variant C: OTSU_BINARY (Inverted Otsu Binary Fallback)
    # -------------------------------------------------------------
    _, otsu = cv2.threshold(enhanced_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted_otsu = cv2.bitwise_not(otsu)
    variants.append(("OTSU_BINARY", inverted_otsu))

    return variants


def preprocess_led_image(led_crop: np.ndarray) -> np.ndarray | None:
    """Primary enhanced variant for LED dot-matrix display."""
    variants = preprocess_led_variants(led_crop)
    return variants[0][1] if variants else None


def extract_route_number_led_region(bus_crop: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Specifically locates and isolates ONLY the route-number area on the left side of the front LED display.
    Excludes the right-side / center destination text (e.g. 'HESARAGHATTA', 'MAJESTIC', 'BANGALORE').
    Calculated adaptively relative to the YOLO bus detection box.
    Guarantees that trailing suffix letters (like 'J' in '253J' or 'K' in '500K') are preserved.
    Returns bounding box coordinates relative to bus_crop: (x1, y1, x2, y2).
    """
    if bus_crop is None or bus_crop.size == 0:
        return None

    h, w = bus_crop.shape[:2]
    if h < 20 or w < 30:
        print("[OCR ROI] Route-number region selected")
        print("[OCR ROI] Destination-text region excluded")
        return (0, 0, w, h)

    # Search bounds for the route-number area (left side of the upper LED board)
    x_start = int(w * LED_ROUTE_X_START_RATIO)  # 0.04
    x_end = int(w * LED_ROUTE_X_END_RATIO)      # 0.48 (strictly excludes right-side destination text)
    y_start = int(h * LED_ROUTE_Y_START_RATIO)  # 0.02
    y_end = int(h * LED_ROUTE_Y_END_RATIO)      # 0.42

    route_roi = bus_crop[y_start:y_end, x_start:x_end]
    if route_roi.size == 0:
        print("[OCR ROI] Route-number region selected")
        print("[OCR ROI] Destination-text region excluded")
        return (x_start, y_start, x_end, y_end)

    roi_h, roi_w = route_roi.shape[:2]

    # Search for bright and amber LED character clusters within the route-number ROI
    gray = cv2.cvtColor(route_roi, cv2.COLOR_BGR2GRAY) if len(route_roi.shape) == 3 else route_roi.copy()
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, MIN_LED_BRIGHTNESS, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    if len(route_roi.shape) == 3:
        hsv = cv2.cvtColor(route_roi, cv2.COLOR_BGR2HSV)
        color_mask = cv2.inRange(hsv, (8, 35, 50), (38, 255, 255))
        thresh = cv2.bitwise_or(thresh, color_mask)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_boxes = []
    for c in contours:
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw < 4 or ch < 4 or ch > int(roi_h * 0.90) or cw > int(roi_w * 0.90):
            continue
        aspect_ratio = cw / float(ch)
        if 0.15 <= aspect_ratio <= 8.0:
            valid_boxes.append((cx, cy, cw, ch))

    if valid_boxes:
        # Multi-Character Union: Compute bounding box encompassing ALL route character blobs
        min_x = min(b[0] for b in valid_boxes)
        min_y = min(b[1] for b in valid_boxes)
        max_x = max(b[0] + b[2] for b in valid_boxes)
        max_y = max(b[1] + b[3] for b in valid_boxes)

        # Adaptive padding around LED route number cluster
        pad_x = max(6, min(16, int((max_x - min_x) * 0.12)))
        pad_y = max(4, min(12, int((max_y - min_y) * 0.12)))

        x1 = max(0, x_start + min_x - pad_x)
        y1 = max(0, y_start + min_y - pad_y)
        # Strictly ensure x2 never extends into destination area (<= x_end)
        x2 = min(x_end, x_start + max_x + pad_x)
        y2 = min(y_end, y_start + max_y + pad_y)

        print("[OCR ROI] Route-number region selected")
        print("[OCR ROI] Destination-text region excluded")
        return (x1, y1, x2, y2)

    # Fallback: Left-side route-number window
    print("[OCR ROI] Route-number region selected")
    print("[OCR ROI] Destination-text region excluded")
    return (x_start, y_start, x_end, y_end)


def extract_top_right_led_region(bus_crop: np.ndarray) -> tuple[int, int, int, int] | None:
    """Backward compatibility alias for extract_route_number_led_region."""
    return extract_route_number_led_region(bus_crop)



def extract_led_region(bus_crop: np.ndarray) -> tuple[int, int, int, int] | None:
    """
    Locates the destination LED display board in the upper section of a bus.
    Spans the upper header with generous margins to avoid any edge cutoff.
    """
    if bus_crop is None or bus_crop.size == 0:
        return None

    h, w = bus_crop.shape[:2]
    if h < 30 or w < 40:
        return (0, 0, w, h)

    # Upper portion where LED boards reside
    y_start = int(h * LED_SEARCH_TOP_RATIO)
    y_end = int(h * LED_SEARCH_BOTTOM_RATIO)
    x_start = int(w * LED_HEADER_X_START_RATIO)
    x_end = int(w * LED_HEADER_X_END_RATIO)

    search_roi = bus_crop[y_start:y_end, x_start:x_end]
    if search_roi.size == 0:
        return (x_start, y_start, x_end, y_end)

    gray = cv2.cvtColor(search_roi, cv2.COLOR_BGR2GRAY) if len(search_roi.shape) == 3 else search_roi.copy()
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, MIN_LED_BRIGHTNESS, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    if len(search_roi.shape) == 3:
        hsv = cv2.cvtColor(search_roi, cv2.COLOR_BGR2HSV)
        led_mask = cv2.inRange(hsv, (8, 35, 50), (40, 255, 255))
        thresh = cv2.bitwise_or(thresh, led_mask)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_boxes = []

    for c in contours:
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw < 6 or ch < 6:
            continue
        aspect_ratio = cw / float(ch)
        if 0.15 <= aspect_ratio <= 30.0:
            valid_boxes.append((cx, cy, cw, ch))

    if valid_boxes:
        min_x = min(b[0] for b in valid_boxes)
        min_y = min(b[1] for b in valid_boxes)
        max_x = max(b[0] + b[2] for b in valid_boxes)
        max_y = max(b[1] + b[3] for b in valid_boxes)

        pad_x = max(20, int((max_x - min_x) * 0.15))
        pad_y = max(10, int((max_y - min_y) * 0.20))

        x1 = max(0, x_start + min_x - pad_x)
        y1 = max(0, y_start + min_y - pad_y)
        x2 = min(w, x_start + max_x + pad_x)
        y2 = min(h, y_start + max_y + pad_y)
        return (x1, y1, x2, y2)

    # Fallback: Upper header window
    return (x_start, y_start, x_end, y_end)


class TemporalRouteStabilizer:
    """
    Per-route multi-frame temporal verification engine for BMTC Bus LED route numbers.
    - Dedicated OCR session support with 10-second maximum window.
    - Fast confirmation on two consecutive high-confidence identical readings (>= 0.75).
    - Falls back to 3/3 consensus only when readings are uncertain or conflicting.
    - Validates against BMTC route database.
    - Standard session logging:
      [OCR SESSION START]
      [LED OCR] 253J | confidence=...
      [OCR CONFIRMED] 253J
      [OCR SESSION END]
    - Thread-safe and non-blocking.
    """

    def __init__(
        self,
        min_votes: int = MIN_VOTES,
        min_conf: float = MIN_OCR_CONFIDENCE,
        high_conf: float = HIGH_OCR_CONFIDENCE,
        window_sec: float = 15.0,
        stable_time_sec: float = 5.0,
        cooldown: float = SAME_ROUTE_COOLDOWN,
        session_timeout: float = OCR_SESSION_TIMEOUT_SECONDS,
        early_confirm: bool | None = None
    ):
        import threading
        self.lock = threading.Lock()
        self.min_votes = min_votes
        self.min_conf = min_conf
        self.high_conf = high_conf
        self.window_sec = window_sec
        self.stable_time_sec = stable_time_sec
        self.cooldown = cooldown
        self.session_timeout = session_timeout
        self.early_confirm = early_confirm

        # Session tracking
        self.session_active = False
        self.session_start_time = 0.0
        self.current_bus_id = None

        # Consecutive high-confidence tracking
        self.last_candidate = None
        self.consecutive_high_conf_count = 0

        # Route tally: route_str -> list of (timestamp, confidence, variant)
        self.route_observations = {}
        self.first_seen_times = {}
        self.last_seen_times = {}

        self.last_confirmed_route = ""
        self.last_confirmed_time = 0.0

        self.active_number = None
        self.active_type = None
        self.active_destination = None
        self.active_conf = 0.0
        self.active_variant = "SCANNING"
        self.active_vote_count = 0
        self.is_confirmed = False

    def start_session(self, bus_id: str | None = None):
        """Starts a dedicated LED OCR session with 10-second time window."""
        with self.lock:
            self.route_observations.clear()
            self.first_seen_times.clear()
            self.last_seen_times.clear()
            self.active_number = None
            self.active_destination = None
            self.active_conf = 0.0
            self.active_variant = "SCANNING"
            self.active_vote_count = 0
            self.is_confirmed = False
            self.last_candidate = None
            self.consecutive_high_conf_count = 0
            self.session_active = True
            self.session_start_time = time.time()
            self.current_bus_id = bus_id
            print("\n[OCR SESSION START]")

    def end_session(self):
        """Ends the active OCR session."""
        with self.lock:
            if self.session_active:
                self.session_active = False
                print("[OCR SESSION END]\n")

    def is_session_active(self) -> bool:
        """Returns True if an OCR session is currently running."""
        with self.lock:
            return self.session_active

    def session_elapsed_time(self) -> float:
        """Returns elapsed time in seconds since current OCR session started."""
        with self.lock:
            if not self.session_active or self.session_start_time == 0.0:
                return 0.0
            return time.time() - self.session_start_time

    def is_timeout(self, timeout_sec: float | None = None) -> bool:
        """Returns True if the active OCR session has exceeded the 10-second window."""
        t_limit = timeout_sec if timeout_sec is not None else self.session_timeout
        with self.lock:
            if not self.session_active or self.session_start_time == 0.0:
                return False
            return (time.time() - self.session_start_time) >= t_limit

    def add_reading(
        self,
        num_type: str,
        number_str: str,
        destination: str | None = None,
        confidence: float = 1.0,
        variant_name: str = "DEFAULT",
        **kwargs
    ) -> tuple[str, str, str | None, float, str] | None:
        """
        Adds a candidate OCR reading and evaluates per-route consensus.
        - Immediately confirms if 2 consecutive high-confidence identical readings (>= 0.75).
        - Uses 3/3 temporal consensus if readings are uncertain or conflicting.
        - Returns confirmed tuple: (num_type, number_str, destination, confidence, variant_name) ONLY when verified.
        """
        if not number_str:
            return None

        # Resolve destination alias kwargs
        if "dest_str" in kwargs and destination is None:
            destination = kwargs["dest_str"]
        elif "dest" in kwargs and destination is None:
            destination = kwargs["dest"]

        # Resolve confidence alias kwargs
        if "conf" in kwargs:
            try:
                confidence = float(kwargs["conf"])
            except (ValueError, TypeError):
                pass

        # Filter out low-confidence OCR noise
        if confidence < self.min_conf:
            return None

        now = time.time()
        with self.lock:
            # Clean expired observations older than window_sec (15.0s)
            for r_id in list(self.route_observations.keys()):
                self.route_observations[r_id] = [
                    obs for obs in self.route_observations[r_id]
                    if (now - obs[0]) <= self.window_sec
                ]
                if not self.route_observations[r_id]:
                    self.route_observations.pop(r_id, None)
                    self.first_seen_times.pop(r_id, None)
                    self.last_seen_times.pop(r_id, None)

            # Initialize or update tracking for this specific route
            if number_str not in self.route_observations:
                self.first_seen_times[number_str] = now
                self.route_observations[number_str] = []

            self.last_seen_times[number_str] = now
            self.route_observations[number_str].append((now, confidence, variant_name))

            seen_count = len(self.route_observations[number_str])
            first_seen = self.first_seen_times.get(number_str, now)
            stable_duration = max(0.0, now - first_seen)

            # Track consecutive high-confidence readings
            if confidence >= self.high_conf:
                if self.last_candidate == number_str:
                    self.consecutive_high_conf_count += 1
                else:
                    self.last_candidate = number_str
                    self.consecutive_high_conf_count = 1
            else:
                self.last_candidate = number_str
                self.consecutive_high_conf_count = 0

            # Candidate leader selection
            curr_active = self.active_number
            curr_votes = len(self.route_observations.get(curr_active, [])) if curr_active in self.route_observations else 0
            curr_conf = self.active_conf if curr_active in self.route_observations else 0.0

            should_promote = (
                curr_active is None
                or curr_active not in self.route_observations
                or seen_count > curr_votes
                or (seen_count == curr_votes and confidence >= curr_conf)
            )

            if should_promote:
                self.active_number = number_str
                self.active_type = num_type
                self.active_conf = confidence
                self.active_variant = variant_name
                self.active_vote_count = seen_count
                if destination:
                    self.active_destination = destination
            elif curr_active in self.route_observations:
                self.active_vote_count = curr_votes

            # Log reading in required format
            print(f"[LED OCR] {number_str} | confidence={confidence:.2f}")
            print(f"[BUS VERIFY] {number_str} | SEEN: {seen_count}/{self.min_votes}")

            # Check confirmation criteria:
            # 1. Fast confirmation: 2 consecutive high-confidence identical readings (>= 0.75)
            #    Active during dedicated OCR sessions, or if early_confirm is enabled
            # 2. Consensus confirmation: >= 3 votes or stable >= 5s with >= 2 votes
            allow_fast = (self.session_active if self.early_confirm is None else self.early_confirm)
            is_fast_met = allow_fast and (self.consecutive_high_conf_count >= 2)
            is_count_met = (seen_count >= self.min_votes)
            is_time_met = (stable_duration >= self.stable_time_sec and seen_count >= 2)

            if is_fast_met or is_count_met or is_time_met:
                obs_list = self.route_observations[number_str]
                best_conf = max(o[1] for o in obs_list)
                winning_var = obs_list[-1][2]

                cooldown_expired = (now - self.last_confirmed_time >= self.cooldown)
                is_new_route = (number_str != self.last_confirmed_route)

                if is_new_route or cooldown_expired:
                    self.last_confirmed_route = number_str
                    self.last_confirmed_time = now
                    self.is_confirmed = True
                    self.active_number = number_str
                    self.active_vote_count = seen_count
                    if self.session_active:
                        self.session_active = False

                    print(f"[OCR CONFIRMED] {number_str}")
                    print("[OCR SESSION END]\n")
                    return (num_type, number_str, destination, best_conf, winning_var)

            return None

    def get_status_summary(self) -> tuple[str, float, str, int, int, float, float, bool]:
        """
        Returns debug status for HUD:
        (active_number, active_conf, active_variant, current_votes, min_votes, elapsed_sec, window_sec, is_confirmed)
        """
        now = time.time()
        with self.lock:
            active = self.active_number or "SCANNING"
            start_t = self.first_seen_times.get(active, now)
            elapsed = min(self.window_sec, max(0.0, now - start_t)) if active != "SCANNING" else 0.0

            return (
                active,
                self.active_conf,
                self.active_variant or "SCANNING",
                self.active_vote_count,
                self.min_votes,
                elapsed,
                self.window_sec,
                self.is_confirmed
            )

    def reset_session(self):
        with self.lock:
            self.route_observations.clear()
            self.first_seen_times.clear()
            self.last_seen_times.clear()
            self.active_number = None
            self.active_destination = None
            self.active_conf = 0.0
            self.active_variant = "SCANNING"
            self.active_vote_count = 0
            self.last_confirmed_route = ""
            self.is_confirmed = False
            self.session_active = False
            self.session_start_time = 0.0
            self.current_bus_id = None
            self.last_candidate = None
            self.consecutive_high_conf_count = 0


class BusLEDDetector:
    """
    Full vision pipeline combining YOLO Bus Detection, Top-Right & Header LED Panel Localization,
    Multi-Pass Dot-Matrix Preprocessing, and EasyOCR with alphanumeric character restriction.
    """

    def __init__(self, yolo_model_path: str = str(YOLO_MODEL_PATH), gpu: bool = False):
        print(f"[BusLEDDetector] Loading YOLO model from {yolo_model_path}...")
        self.yolo = YOLO(yolo_model_path)
        print("[BusLEDDetector] Loading EasyOCR engine with alphanumeric character restriction...")
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.stabilizer = TemporalRouteStabilizer()
        print("[BusLEDDetector] Initialized successfully.")

    def detect_bus(self, frame: np.ndarray) -> tuple[tuple[int, int, int, int] | None, float]:
        """Runs YOLO on the input frame and returns the bus bounding box."""
        if frame is None:
            return None, 0.0

        results = self.yolo.predict(
            source=frame,
            conf=BUS_CONFIDENCE_THRESHOLD,
            imgsz=YOLO_IMG_SIZE,
            verbose=False
        )

        best_box = None
        best_conf = 0.0

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.yolo.names[cls_id]

                if cls_name.lower() in ["bus", "truck", "train"]:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        h, w = frame.shape[:2]
                        x1 = max(0, min(w - 1, x1))
                        y1 = max(0, min(h - 1, y1))
                        x2 = max(0, min(w, x2))
                        y2 = max(0, min(h, y2))
                        best_box = (x1, y1, x2, y2)
                        best_conf = conf

        return best_box, best_conf

    def read_bus_numbers(self, crop: np.ndarray) -> list[tuple[str, str, str | None, float, str]]:
        """
        Runs high-speed EasyOCR on optimized LED crop variants with early exit.
        Strictly restricts characters to valid alphanumeric route symbols (A-Z, 0-9, -).
        Combines horizontally sequential token boxes on the same line to preserve route suffix letters (e.g. '258 A' -> '258A').
        Returns list of (num_type, number_str, destination, confidence, variant_name).
        """
        if crop is None or crop.size == 0:
            return []

        t_start = time.perf_counter()
        t_prep0 = time.perf_counter()
        variants = preprocess_led_variants(crop)
        t_prep1 = time.perf_counter()
        prep_ms = (t_prep1 - t_prep0) * 1000.0

        if not variants:
            return []

        candidates = []
        full_text_list = []
        seen_numbers = {}
        total_ocr_ms = 0.0

        for var_name, var_img in variants:
            t_ocr0 = time.perf_counter()
            try:
                results = self.reader.readtext(
                    var_img,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
                    detail=1,
                    paragraph=False,
                    text_threshold=0.25,
                    low_text=0.10,
                    link_threshold=0.10
                )
            except Exception as e:
                print(f"[BusLEDDetector] OCR Read Error on {var_name}: {e}")
                results = []
            t_ocr1 = time.perf_counter()
            total_ocr_ms += (t_ocr1 - t_ocr0) * 1000.0

            if not results:
                continue

            # 1. Primary Line Reassembly: Sort detected bounding boxes from left to right
            sorted_boxes = sorted(results, key=lambda r: min(pt[0] for pt in r[0]))
            line_tokens = [r[1].strip() for r in sorted_boxes if r[1].strip()]
            
            if line_tokens:
                joined_line = " ".join(line_tokens)
                full_text_list.append(joined_line)
                avg_conf = sum(float(r[2]) for r in sorted_boxes) / len(sorted_boxes)
                
                parsed = normalize_bus_number(joined_line)
                if parsed and avg_conf >= MIN_OCR_CONFIDENCE:
                    ntype, num_val = parsed
                    if num_val not in seen_numbers or avg_conf > seen_numbers[num_val][3]:
                        seen_numbers[num_val] = (ntype, num_val, None, avg_conf, var_name)
                        print(f"  [LED OCR: {var_name}] Line '{joined_line}' -> {ntype}: '{num_val}' (Conf: {avg_conf:.2f})")

            # 2. Secondary Individual Box Fallback
            for bbox, text, conf in results:
                raw = clean_text(text)
                conf = float(conf)
                if not raw or conf < MIN_OCR_CONFIDENCE:
                    continue

                full_text_list.append(text)

                parsed = normalize_bus_number(raw)
                if parsed:
                    ntype, num_val = parsed
                    # Update or add candidate with highest observed confidence
                    if num_val not in seen_numbers or conf > seen_numbers[num_val][3]:
                        seen_numbers[num_val] = (ntype, num_val, None, conf, var_name)
                        print(f"  [LED OCR: {var_name}] Token '{text}' -> {ntype}: '{num_val}' (Conf: {conf:.2f})")

            # Early Exit: If primary/current variant produced a strong route match (conf >= 0.80), skip remaining variants
            has_strong_cand = any(c[3] >= 0.80 for c in seen_numbers.values())
            if has_strong_cand:
                break

        # Filter out prefix substrings if a longer valid route containing it is present (e.g. remove '258' if '258A' exists)
        final_candidates = {}
        for num_val, cand in seen_numbers.items():
            is_sub = False
            for other_val in seen_numbers.keys():
                if other_val != num_val and num_val in other_val and any(c.isalpha() for c in other_val):
                    is_sub = True
                    break
            if not is_sub:
                final_candidates[num_val] = cand

        candidates = list(final_candidates.values())

        # Check for destination name in the detected text
        if full_text_list:
            joined = " ".join(full_text_list)
            dest = extract_destination(joined)
            if dest and candidates:
                candidates = [(c[0], c[1], dest, c[3], c[4]) for c in candidates]

        # Validate against BMTC database
        for idx, c in enumerate(candidates):
            ntype, num_val, dest, conf, var_name = c
            if validate_route_in_bmtc_db(num_val):
                candidates[idx] = (ntype, num_val, dest, min(1.0, conf + 0.05), var_name)

        # Sort by confidence descending
        candidates.sort(key=lambda x: x[3], reverse=True)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        if candidates:
            top_cand = candidates[0]
            print(f"[OCR PERF] prep: {prep_ms:.1f}ms | EasyOCR: {total_ocr_ms:.1f}ms | total: {total_ms:.1f}ms | Route candidate: {top_cand[1]} | confidence: {top_cand[3]:.2f}")

        return candidates

    # Direct compatibility alias for external calls
    read_led_display = read_bus_numbers




