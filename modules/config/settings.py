from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================
MODULES_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = MODULES_DIR.parent
DATA_DIR = BASE_DIR / "data" / "bmtc"

YOLO_MODEL_PATH = BASE_DIR / "yolo11s.pt"
if not YOLO_MODEL_PATH.exists():
    YOLO_MODEL_PATH = BASE_DIR / "yolo11n.pt"

# ============================================================
# CAMERA SETTINGS
# ============================================================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30

# ============================================================
# YOLO DETECTION SETTINGS
# ============================================================
BUS_CONFIDENCE_THRESHOLD = 0.30
OBJECT_CONFIDENCE_THRESHOLD = 0.50
YOLO_IMG_SIZE = 416
BUS_DETECT_INTERVAL = 0.25  # Run bus detection every 0.25s

# Objects important for assistive mobility & safety
IMPORTANT_OBJECTS = [
    "person",
    "bus",
    "car",
    "truck",
    "motorcycle",
    "bicycle",
    "traffic light",
    "stop sign",
    "chair",
    "bench",
    "dog"
]

# ============================================================
# SYSTEM STATES (12-STATE COMPLETE ACCESSIBLE LIFECYCLE)
# ============================================================
STATE_1_WAITING_FOR_PHONE_GPS = "STATE_1_WAITING_FOR_PHONE_GPS"
STATE_2_CURRENT_LOCATION_DETECTED = "STATE_2_CURRENT_LOCATION_DETECTED"
STATE_3_FINDING_NEAREST_BUS_STOP = "STATE_3_FINDING_NEAREST_BUS_STOP"
STATE_4_NAVIGATING_TO_BUS_STOP = "STATE_4_NAVIGATING_TO_BUS_STOP"
STATE_5_BUS_STOP_REACHED = "STATE_5_BUS_STOP_REACHED"
STATE_6_WAITING_FOR_DESTINATION = "STATE_6_WAITING_FOR_DESTINATION"
STATE_7_SEARCHING_FOR_BUS = "STATE_7_SEARCHING_FOR_BUS"
STATE_8_VERIFYING_BUS = "STATE_8_VERIFYING_BUS"
STATE_9_CORRECT_BUS_FOUND = "STATE_9_CORRECT_BUS_FOUND"
STATE_10_ON_BUS_NAVIGATION = "STATE_10_ON_BUS_NAVIGATION"
STATE_11_DESTINATION_REACHED = "STATE_11_DESTINATION_REACHED"
STATE_12_POST_BUS_WALKING = "STATE_12_POST_BUS_WALKING"

# Legacy and architectural aliases for state machine compatibility
STATE_INITIALIZING = "INITIALIZING"
STATE_WAITING_FOR_GPS = STATE_1_WAITING_FOR_PHONE_GPS
STATE_VALIDATING_GPS = STATE_2_CURRENT_LOCATION_DETECTED
STATE_FINDING_NEAREST_BUS_STOP = STATE_3_FINDING_NEAREST_BUS_STOP
STATE_WALKING_TO_BUS_STOP = STATE_4_NAVIGATING_TO_BUS_STOP
STATE_REACHED_BUS_STOP = STATE_5_BUS_STOP_REACHED
STATE_WAITING_FOR_DESTINATION = STATE_6_WAITING_FOR_DESTINATION
STATE_DESTINATION_SELECTED = "DESTINATION_SELECTED"
STATE_DETECTING_BUS = STATE_7_SEARCHING_FOR_BUS
STATE_RECOGNIZING_ROUTE = "RECOGNIZING_ROUTE"
STATE_VERIFYING_ROUTE = STATE_8_VERIFYING_BUS
STATE_CORRECT_BUS_IDENTIFIED = STATE_9_CORRECT_BUS_FOUND
STATE_ERROR_RECOVERY = "ERROR_RECOVERY"

# Legacy aliases for backward compatibility
STATE_START_LOCATION = STATE_1_WAITING_FOR_PHONE_GPS
STATE_NAVIGATING_TO_BUS_STOP = STATE_4_NAVIGATING_TO_BUS_STOP
STATE_BUS_STOP_REACHED = STATE_5_BUS_STOP_REACHED
STATE_SEARCHING_FOR_BUS = STATE_7_SEARCHING_FOR_BUS
STATE_READING_LED = STATE_8_VERIFYING_BUS
STATE_CHECKING_ROUTE = STATE_8_VERIFYING_BUS
STATE_CORRECT_BUS_FOUND = STATE_9_CORRECT_BUS_FOUND
STATE_ON_BUS_NAVIGATION = STATE_10_ON_BUS_NAVIGATION
STATE_DESTINATION_REACHED = STATE_11_DESTINATION_REACHED

# ============================================================
# VOICE PRIORITY TIERS (1 = Highest, 7 = Lowest)
# ============================================================
# Priority 1: CRITICAL safety/emergency obstacle (e.g. "Stop. Vehicle approaching.")
PRIORITY_1_CRITICAL_SAFETY = 1
VOICE_PRIORITY_CRITICAL_SAFETY = PRIORITY_1_CRITICAL_SAFETY

# Priority 2: BUS STOP REACHED (e.g. "You have reached Nelamangala Cement Factory.")
PRIORITY_2_BUS_STOP_REACHED = 2
VOICE_PRIORITY_STOP_ARRIVAL = PRIORITY_2_BUS_STOP_REACHED

# Priority 3: DESTINATION CONFIRMED (e.g. "Destination is set to Jalahalli Cross.")
PRIORITY_3_DESTINATION_CONFIRMED = 3
VOICE_PRIORITY_DESTINATION_DIALOG = PRIORITY_3_DESTINATION_CONFIRMED

# Priority 4: CORRECT/Wrong BUS announcement (e.g. "Your bus has arrived..." / "Bus 500D does not go to...")
PRIORITY_4_BUS_ANNOUNCEMENT = 4
VOICE_PRIORITY_BUS_ARRIVAL = PRIORITY_4_BUS_ANNOUNCEMENT

# Priority 5: Important navigation instruction (e.g. "Walking to ...", "Where would you like to go?", "Next stop...")
PRIORITY_5_NAVIGATION_INSTRUCTION = 5
VOICE_PRIORITY_NAVIGATION = PRIORITY_5_NAVIGATION_INSTRUCTION
VOICE_PRIORITY_NEXT_STOP = PRIORITY_5_NAVIGATION_INSTRUCTION

# Priority 6: Normal object-detection warning (e.g. "Car ahead", "Obstacle very close")
PRIORITY_6_NORMAL_OBSTACLE = 6
VOICE_PRIORITY_NORMAL_OBSTACLE = PRIORITY_6_NORMAL_OBSTACLE
VOICE_PRIORITY_USER_QUERY = PRIORITY_6_NORMAL_OBSTACLE

# Priority 7: Informational/background messages (e.g. "Smart Navigation is starting", "Waiting for phone GPS")
PRIORITY_7_INFORMATIONAL = 7
VOICE_PRIORITY_INFORMATIONAL = PRIORITY_7_INFORMATIONAL

# ============================================================
# LOCATION SERVICE & PHONE GPS RECEIVER SETTINGS
# ============================================================
GPS_SERVER_HOST = "0.0.0.0"
GPS_SERVER_PORT = 5000
USE_HTTPS = True
CERT_DIR = BASE_DIR / "certs"
GPS_ACCURACY_THRESHOLD_METERS = 25.0  # Alert user if GPS accuracy is worse than this
GPS_STALE_TIMEOUT_SECONDS = 15.0      # Mark as disconnected if no updates for 15 seconds
GPS_ARRIVAL_DISTANCE_METERS = 15.0     # Distance to consider bus stop reached (meters)
ON_BUS_STOP_ARRIVAL_RADIUS_METERS = 60.0 # Distance to consider intermediate stop reached on bus
HAS_HARDWARE_GPS = False
GPS_SERIAL_PORT = "COM3"
GPS_SERIAL_BAUDRATE = 9600

# Developer Prototype Preset Directory (Used ONLY when --prototype flag is passed)
BANGALORE_LOCATIONS = {
    "GORAGUNTEPALYA": {
        "name": "Goraguntepalya",
        "lat": 13.0285,
        "lon": 77.5408,
        "bus_stop": "Goraguntepalya Bus Stop",
        "walk_distance_meters": 90
    },
    "YESHWANTHPUR": {
        "name": "Yeshwanthpur",
        "lat": 13.0238,
        "lon": 77.5529,
        "bus_stop": "Yeshwanthpur TTMC Bus Stop",
        "walk_distance_meters": 100
    },
    "HEBBAL": {
        "name": "Hebbal",
        "lat": 13.0382,
        "lon": 77.5975,
        "bus_stop": "Hebbal Flyover Bus Stop",
        "walk_distance_meters": 90
    },
    "NELAMANGALA": {
        "name": "Nelamangala",
        "lat": 13.0998,
        "lon": 77.3941,
        "bus_stop": "Nelamangala Bus Station",
        "walk_distance_meters": 80
    },
    "MAJESTIC": {
        "name": "Majestic",
        "lat": 12.9772,
        "lon": 77.5713,
        "bus_stop": "Kempegowda Bus Station (Majestic Terminal)",
        "walk_distance_meters": 60
    },
    "SHIVAJINAGAR": {
        "name": "Shivajinagar",
        "lat": 12.9857,
        "lon": 77.6057,
        "bus_stop": "Shivajinagar Bus Station",
        "walk_distance_meters": 75
    },
    "SILK BOARD": {
        "name": "Silk Board",
        "lat": 12.9176,
        "lon": 77.6238,
        "bus_stop": "Central Silk Board Bus Stop",
        "walk_distance_meters": 90
    },
    "ELECTRONIC CITY": {
        "name": "Electronic City",
        "lat": 12.8452,
        "lon": 77.6602,
        "bus_stop": "Electronic City Toll Gate Bus Stop",
        "walk_distance_meters": 100
    },
    "WHITEFIELD": {
        "name": "Whitefield",
        "lat": 12.9698,
        "lon": 77.7499,
        "bus_stop": "Whitefield TTMC Bus Stop",
        "walk_distance_meters": 90
    },
    "BANASHANKARI": {
        "name": "Banashankari",
        "lat": 12.9156,
        "lon": 77.5736,
        "bus_stop": "Banashankari TTMC Bus Stop",
        "walk_distance_meters": 80
    },
    "AIRPORT": {
        "name": "Airport",
        "lat": 13.1986,
        "lon": 77.7066,
        "bus_stop": "Kempegowda International Airport Bus Bay",
        "walk_distance_meters": 50
    }
}

# Obstacle distance sizing (in pixels)
FAR_OBJECT_HEIGHT = 100
WARNING_OBJECT_HEIGHT = 180
CRITICAL_OBJECT_HEIGHT = 320

# Obstacle safety & cooldowns
OBSTACLE_ALERT_COOLDOWN = 5.0
OBSTACLE_DANGER_ESCALATION_COOLDOWN = 2.0

# ============================================================
# LED DISPLAY DETECTION SETTINGS
# ============================================================
LED_SEARCH_TOP_RATIO = 0.02
LED_SEARCH_BOTTOM_RATIO = 0.48
LED_HEADER_X_START_RATIO = 0.08
LED_HEADER_X_END_RATIO = 0.95
# LED Route Number Display Detection (Left Side of Front LED Board)
LED_ROUTE_X_START_RATIO = 0.04
LED_ROUTE_X_END_RATIO = 0.48
LED_ROUTE_Y_START_RATIO = 0.02
LED_ROUTE_Y_END_RATIO = 0.42

# Backwards compatibility aliases
LED_TOP_RIGHT_X_START_RATIO = LED_ROUTE_X_START_RATIO
LED_TOP_RIGHT_X_END_RATIO = LED_ROUTE_X_END_RATIO
LED_TOP_RIGHT_Y_START_RATIO = LED_ROUTE_Y_START_RATIO
LED_TOP_RIGHT_Y_END_RATIO = LED_ROUTE_Y_END_RATIO

MIN_LED_BRIGHTNESS = 60
MIN_LED_WIDTH = 15
MIN_LED_HEIGHT = 8
MIN_ASPECT_RATIO = 1.0
MAX_ASPECT_RATIO = 30.0

# ============================================================
# OCR & ROUTE PARSING SETTINGS
# ============================================================
OCR_INTERVAL = 0.30            # Controlled interval between OCR background attempts (~3.3 attempts/sec max)
LED_TARGET_CHAR_HEIGHT = 52    # Optimized character height for fast EasyOCR CRAFT inference
VOTING_WINDOW = 6              # Number of recent OCR predictions kept
MIN_VOTES = 3                  # Require at least 3 consistent readings within window for confirmation (uncertain/conflicting)
MIN_OCR_CONFIDENCE = 0.65      # Strictly filter out low-confidence noise fragments
HIGH_OCR_CONFIDENCE = 0.75     # Confidence threshold for 2-vote fast early confirmation
SAME_ROUTE_COOLDOWN = 5.0      # Cooldown before re-announcing same bus
MAX_RECOGNITION_SESSION = 6.0  # Max target recognition time (seconds)
OCR_SESSION_TIMEOUT_SECONDS = 10.0      # Maximum 10-second time window for bus LED OCR session
BUS_DETECTION_COOLDOWN_SECONDS = 12.0   # Debounce/cooldown to prevent repeated OCR sessions for the same physical bus
VOICE_DESTINATION_TIMEOUT_SECONDS = 6.0 # Limited 5-7s window for voice destination listening
VOICE_DESTINATION_MAX_RETRIES = 2       # Maximum 2 retries for destination input
GPS_ACCURACY_WARN_COOLDOWN = 18.0       # Cooldown (15-20s) between repeated low-accuracy warnings

# Common Bangalore Destinations
COMMON_DESTINATIONS = [
    "MAJESTIC",
    "KEMPEGOWDA BUS STATION",
    "KBS",
    "ELECTRONIC CITY",
    "SILK BOARD",
    "HEBBAL",
    "WHITEFIELD",
    "BANASHANKARI",
    "YESHWANTHPUR",
    "SHIVAJINAGAR",
    "TIN FACTORY",
    "KR PURAM",
    "AIRPORT",
    "JAYANAGAR",
    "KORAMANGALA",
    "MARATHAHALLI",
    "YELAHANKA",
    "KENGERI",
    "VIJAYANAGAR",
    "INDIRANAGAR",
    "NELAMANGALA",
    "GORAGUNTEPALYA",
    "8TH MILE",
    "PEENYA",
    "JALAHALLI CROSS",
    "JALAHALLI"
]

# ============================================================
# VOICE & AUDIO SETTINGS
# ============================================================
ENABLE_VOICE = True
USE_HUMAN_NEURAL_VOICE = False  # Set to False for instant, reliable, 100% offline Windows SAPI5 voice output
HUMAN_VOICE_NAME = "en-IN-NeerjaNeural"  # Options: en-IN-NeerjaNeural, en-IN-PrabhatNeural
VOICE_RATE = 155
VOICE_VOLUME = 1.0
VOICE_COOLDOWN_DEFAULT = 4.0
SPELL_OUT_DIGITS = False