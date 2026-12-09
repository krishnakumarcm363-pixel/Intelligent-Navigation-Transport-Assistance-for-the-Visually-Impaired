import cv2
import easyocr
import time
import re
import threading
from pathlib import Path
from ultralytics import YOLO
import pyttsx3

BASE_DIR = Path(__file__).resolve().parent.parent

model = YOLO(str(BASE_DIR / "yolo11s.pt"))

reader = easyocr.Reader(["en"], gpu=False)

engine = pyttsx3.init()
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()

last_bus_box = None
last_bus_confidence = 0.0

ocr_running = False
last_ocr_time = 0
OCR_INTERVAL = 3

number_history = []
last_spoken_number = ""


def clean_text(text):
    return re.sub(
        r"[^A-Z0-9]",
        "",
        text.upper()
    )


def normalize_ocr(text):

    text = clean_text(text)

    replacements = {
        "O": "0",
        "I": "1",
        "L": "1"
    }

    result = ""

    for char in text:
        result += replacements.get(
            char,
            char
        )

    return result


def extract_number(text):

    text = clean_text(text)

    # Remove common bus/body words
    for word in [
        "BUS",
        "VEHICLE",
        "INDIA",
        "TRANSPORT"
    ]:
        text = text.replace(
            word,
            ""
        )

    # Karnataka-style registration
    # Example: KA19F2789
    pattern = (
        r"(KA[0-9]{1,2}"
        r"[A-Z]{1,3}"
        r"[0-9]{1,4})"
    )

    match = re.search(
        pattern,
        text
    )

    if match:
        return match.group(1)

    # General Indian registration
    pattern = (
        r"([A-Z]{2}"
        r"[0-9]{1,2}"
        r"[A-Z]{1,3}"
        r"[0-9]{1,4})"
    )

    match = re.search(
        pattern,
        text
    )

    if match:
        return match.group(1)

    return None


def find_plate_candidates(bus):

    h, w = bus.shape[:2]

    lower = bus[
        int(h * 0.45):h,
        :
    ]

    hsv = cv2.cvtColor(
        lower,
        cv2.COLOR_BGR2HSV
    )

    # Yellow plate detection
    mask = cv2.inRange(
        hsv,
        (15, 50, 50),
        (45, 255, 255)
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        x, y, cw, ch = cv2.boundingRect(
            contour
        )

        if ch <= 0:
            continue

        area = cw * ch
        ratio = cw / ch

        if (
            area > 150
            and cw > 25
            and ch > 8
            and 1.5 <= ratio <= 10
        ):

            y += int(h * 0.45)

            x1 = max(
                0,
                x - int(cw * 0.20)
            )

            y1 = max(
                0,
                y - int(ch * 0.40)
            )

            x2 = min(
                w,
                x + cw + int(cw * 0.20)
            )

            y2 = min(
                h,
                y + ch + int(ch * 0.40)
            )

            plate = bus[
                y1:y2,
                x1:x2
            ]

            candidates.append(
                plate
            )

    return candidates


def ocr_plate(plate):

    if plate is None or plate.size == 0:
        return None

    plate = cv2.resize(
        plate,
        None,
        fx=6,
        fy=6,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        plate,
        cv2.COLOR_BGR2GRAY
    )

    images = [
        plate,
        gray
    ]

    # Contrast
    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(
        gray
    )

    images.append(
        enhanced
    )

    # Threshold
    _, threshold = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY +
        cv2.THRESH_OTSU
    )

    images.append(
        threshold
    )

    fragments = []

    for image in images:

        results = reader.readtext(
            image,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,
            paragraph=False,
            text_threshold=0.20,
            low_text=0.10,
            link_threshold=0.10
        )

        for _, text, confidence in results:

            print(
                "OCR:",
                text,
                "CONF:",
                round(
                    confidence,
                    2
                )
            )

            if confidence >= 0.20:

                fragments.append(
                    normalize_ocr(text)
                )

    # Try every combination
    for i in range(
        len(fragments)
    ):

        combined = ""

        for j in range(
            i,
            min(
                i + 6,
                len(fragments)
            )
        ):

            combined += fragments[j]

            number = extract_number(
                combined
            )

            if number:
                return number

    combined = "".join(
        fragments
    )

    return extract_number(
        combined
    )


def perform_ocr(bus):

    global ocr_running
    global number_history
    global last_spoken_number

    try:

        print()
        print(
            "========== OCR STARTED =========="
        )

        candidates = find_plate_candidates(
            bus
        )

        found_number = None

        for plate in candidates:

            number = ocr_plate(
                plate
            )

            if number:

                found_number = number

                print(
                    "OCR NUMBER:",
                    number
                )

                break

        if found_number:

            number_history.append(
                found_number
            )

            # Keep only latest 5 readings
            number_history = number_history[-5:]

            # Require same number twice
            count = number_history.count(
                found_number
            )

            print(
                "NUMBER CONFIRMATION:",
                count,
                "/ 2"
            )

            if (
                count >= 2
                and
                found_number != last_spoken_number
            ):

                last_spoken_number = found_number

                message = (
                    f"Bus number "
                    f"{found_number} detected."
                )

                print(
                    "VOICE:",
                    message
                )

                engine.say(
                    message
                )

                engine.runAndWait()

        else:

            print(
                "No valid bus number."
            )

    except Exception as e:

        print(
            "OCR ERROR:",
            e
        )

    finally:

        ocr_running = False


frame_count = 0

print()
print(
    "======================================"
)
print(
    "LIVE BUS NUMBER DETECTION"
)
print(
    "Show FULL bus image to camera"
)
print(
    "Press Q to exit"
)
print(
    "======================================"
)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame_count += 1

    if frame_count % 2 == 0:

        results = model.predict(
            source=frame,
            conf=0.50,
            imgsz=640,
            verbose=False
        )

        current_bus = None
        current_confidence = 0.0

        for result in results:

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )

                name = model.names[
                    class_id
                ]

                if name.lower() != "bus":
                    continue

                confidence = float(
                    box.conf[0]
                )

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                x1 = max(
                    0,
                    x1
                )

                y1 = max(
                    0,
                    y1
                )

                x2 = min(
                    frame.shape[1],
                    x2
                )

                y2 = min(
                    frame.shape[0],
                    y2
                )

                current_bus = (
                    x1,
                    y1,
                    x2,
                    y2
                )

                current_confidence = (
                    confidence
                )

                break

        if current_bus:

            last_bus_box = current_bus
            last_bus_confidence = (
                current_confidence
            )

            print(
                "BUS DETECTED:",
                round(
                    current_confidence,
                    2
                )
            )

    if last_bus_box:

        x1, y1, x2, y2 = (
            last_bus_box
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"BUS {last_bus_confidence:.2f}",
            (
                x1,
                max(
                    y1 - 10,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        current_time = time.time()

        if (
            current_time - last_ocr_time
            >= OCR_INTERVAL
            and not ocr_running
        ):

            bus_crop = frame[
                y1:y2,
                x1:x2
            ].copy()

            if bus_crop.size > 0:

                ocr_running = True
                last_ocr_time = current_time

                threading.Thread(
                    target=perform_ocr,
                    args=(bus_crop,),
                    daemon=True
                ).start()

    cv2.imshow(
        "Bus Number OCR",
        frame
    )

    if (
        cv2.waitKey(1) & 0xFF
        == ord("q")
    ):
        break

cap.release()
cv2.destroyAllWindows()