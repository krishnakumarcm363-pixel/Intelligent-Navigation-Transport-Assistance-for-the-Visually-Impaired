"""
=============================================================================
BUS TOP-RIGHT LED OCR & EXACT VOICE OUTPUT - IMAGE TESTER
=============================================================================
Tests bus LED route number extraction from synthetic or real bus photos
and plays/prints the exact voice announcement for the user.
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np

# Project path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    YOLO_MODEL_PATH,
    VOICE_RATE,
    VOICE_VOLUME
)
from modules.bus_led_ocr import (
    BusLEDDetector,
    extract_top_right_led_region,
    extract_led_region,
    preprocess_led_variants
)
from modules.destination import (
    normalize_bus_number,
    extract_destination,
    format_speech_text,
    get_exact_voice_announcement
)
from modules.voice import get_voice_engine


def create_synthetic_bus_image(route_text: str = "500-D", dest_text: str = "MAJESTIC") -> np.ndarray:
    """
    Creates a realistic synthetic bus front view with top-right LED display board.
    """
    bus_img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Bus body (Blue/Teal transit bus body)
    cv2.rectangle(bus_img, (60, 40), (580, 440), (140, 70, 20), -1)
    cv2.rectangle(bus_img, (60, 40), (580, 440), (220, 220, 220), 4)

    # Windshield (Dark grey)
    cv2.rectangle(bus_img, (80, 140), (560, 320), (45, 45, 45), -1)
    cv2.rectangle(bus_img, (80, 140), (560, 320), (180, 180, 180), 2)

    # Top Header Board (Black LED casing)
    cv2.rectangle(bus_img, (100, 60), (540, 130), (15, 15, 15), -1)
    cv2.rectangle(bus_img, (100, 60), (540, 130), (80, 80, 80), 2)

    # Top-Right LED route number section (Amber glowing LED characters)
    # Route on Top-Right (x: 360 to 520, y: 70 to 120)
    cv2.rectangle(bus_img, (360, 68), (525, 122), (25, 20, 10), -1)
    cv2.putText(
        bus_img,
        route_text,
        (375, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 215, 255),  # Glowing amber LED
        3
    )

    # Destination on Left / Center of Header (Amber LED text)
    if dest_text:
        cv2.putText(
            bus_img,
            dest_text,
            (115, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 190, 230),
            2
        )

    # Lower License Plate area
    cv2.rectangle(bus_img, (250, 380), (390, 420), (240, 240, 240), -1)
    cv2.rectangle(bus_img, (250, 380), (390, 420), (0, 0, 0), 2)
    cv2.putText(bus_img, "KA-01-F-1234", (255, 408), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    return bus_img


def run_image_test(image_path: str = None, enable_audio: bool = True):
    print("=" * 65)
    print(" BUS TOP-RIGHT LED OCR & VOICE OUTPUT TEST")
    print("=" * 65)

    voice = get_voice_engine(rate=VOICE_RATE, volume=VOICE_VOLUME, enabled=enable_audio)
    detector = BusLEDDetector(yolo_model_path=str(YOLO_MODEL_PATH), gpu=False)

    if image_path and Path(image_path).exists():
        print(f"[ImageTest] Loading image from: {image_path}")
        frame = cv2.imread(str(image_path))
    else:
        print("[ImageTest] No image supplied or found. Generating synthetic bus with Top-Right LED: 500-D (MAJESTIC)...")
        frame = create_synthetic_bus_image("500-D", "MAJESTIC")

    h, w = frame.shape[:2]
    print(f"[ImageTest] Frame size: {w}x{h}")

    # 1. Bus Detection
    bus_box, bus_conf = detector.detect_bus(frame)
    if bus_box is not None:
        bx1, by1, bx2, by2 = bus_box
        print(f"[ImageTest] Bus detected with confidence {bus_conf:.2f} at {bus_box}")
        bus_crop = frame[by1:by2, bx1:bx2]
    else:
        print("[ImageTest] No full bus detected by YOLO; using entire frame.")
        bus_crop = frame
        bx1, by1, bx2, by2 = 0, 0, w, h

    # 2. Top-Right LED Extraction
    tr_coords = extract_top_right_led_region(bus_crop)
    if tr_coords:
        tx1, ty1, tx2, ty2 = tr_coords
        top_right_crop = bus_crop[ty1:ty2, tx1:tx2]
        print(f"[ImageTest] Extracted Top-Right LED region: {(tx1, ty1, tx2, ty2)}")
    else:
        top_right_crop = bus_crop

    # 3. Fast OCR & Number Recognition
    print("[ImageTest] Running Multi-Pass OCR on Top-Right LED Crop...")
    candidates = detector.read_bus_numbers(top_right_crop)

    if not candidates and bus_crop is not None:
        print("[ImageTest] Checking full LED header fallback...")
        hdr_coords = extract_led_region(bus_crop)
        if hdr_coords:
            hx1, hy1, hx2, hy2 = hdr_coords
            header_crop = bus_crop[hy1:hy2, hx1:hx2]
            candidates = detector.read_bus_numbers(header_crop)

    print("\n" + "=" * 65)
    print(" DETECTION RESULTS:")
    print("=" * 65)
    if candidates:
        for idx, item in enumerate(candidates, 1):
            num_type, num_val, dest, conf = item[0], item[1], item[2], item[3]
            exact_speech = get_exact_voice_announcement(num_type, num_val, dest)
            print(f" Candidate #{idx}:")
            print(f"   -> Type:              {num_type}")
            print(f"   -> Bus LED Number:    {num_val}")
            print(f"   -> Destination:       {dest if dest else 'None'}")
            print(f"   -> Confidence:        {conf:.2f}")
            print(f"   -> EXACT VOICE OUTPUT: \"{exact_speech}\"")
            print()

        top_candidate = candidates[0]
        top_type, top_num, top_dest, _ = top_candidate[0], top_candidate[1], top_candidate[2], top_candidate[3]
        announcement = get_exact_voice_announcement(top_type, top_num, top_dest)

        if enable_audio:
            print(f"[Audio] Speaking exact voice announcement: \"{announcement}\"...")
            voice.speak(announcement, priority=True)
            import time
            time.sleep(3.0)
    else:
        print(" [!] No bus LED route number detected.")

    print("=" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Bus Top-Right LED Number OCR and Voice Output")
    parser.add_argument("--image", type=str, default=None, help="Path to input bus image file")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio TTS output")
    args = parser.parse_args()

    run_image_test(image_path=args.image, enable_audio=not args.no_audio)
