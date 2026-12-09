"""
============================================================
BMTC BUS LED ROUTE NUMBER DETECTOR (STANDALONE RUNNER)
============================================================
"""

import sys
import time
from pathlib import Path
import cv2

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from modules.config.settings import (
    YOLO_MODEL_PATH,
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TARGET_FPS,
    OCR_INTERVAL
)
from modules.voice import get_voice_engine
from modules.bus_led_ocr import (
    BusLEDDetector,
    extract_led_region,
    TemporalRouteStabilizer
)


def main():
    print("=" * 60)
    print(" BMTC BUS LED ROUTE DETECTOR")
    print(" Show bus LED display / photo to camera")
    print(" Press 'Q' or ESC to exit")
    print("=" * 60)

    voice = get_voice_engine(rate=165, volume=1.0, enabled=True)
    detector = BusLEDDetector(yolo_model_path=str(YOLO_MODEL_PATH), gpu=False)
    stabilizer = TemporalRouteStabilizer()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    last_ocr_time = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            break

        # 1. Bus Detection
        bus_box, bus_conf = detector.detect_bus(frame)

        if bus_box is not None:
            bx1, by1, bx2, by2 = bus_box
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"BUS {bus_conf:.2f}",
                (bx1, max(25, by1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            # 2. LED Extraction
            bus_crop = frame[by1:by2, bx1:bx2]
            led_coords = extract_led_region(bus_crop)

            if led_coords is not None:
                lx1, ly1, lx2, ly2 = led_coords
                flx1, fly1 = bx1 + lx1, by1 + ly1
                flx2, fly2 = bx1 + lx2, by1 + ly2

                cv2.rectangle(frame, (flx1, fly1), (flx2, fly2), (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    "LED DISPLAY",
                    (flx1, max(25, fly1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (0, 255, 255),
                    2
                )

                # 3. Periodic OCR
                now = time.time()
                if now - last_ocr_time >= OCR_INTERVAL:
                    last_ocr_time = now
                    led_crop = bus_crop[ly1:ly2, lx1:lx2]
                    candidates = detector.read_bus_led(led_crop)
                    for route, dest, conf in candidates:
                        announcement = stabilizer.add_reading(route, dest, conf)
                        if announcement:
                            voice.speak(
                                announcement,
                                cooldown_key=route,
                                cooldown_duration=5.0,
                                priority=True
                            )

            # Display active route badge
            if stabilizer.active_route:
                badge = f"ROUTE: {stabilizer.active_route}"
                if stabilizer.active_destination:
                    badge += f" -> {stabilizer.active_destination}"
                cv2.putText(
                    frame,
                    badge,
                    (30, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Bus LED Route Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break

    cap.release()
    cv2.destroyAllWindows()
    voice.stop()


if __name__ == "__main__":
    main()