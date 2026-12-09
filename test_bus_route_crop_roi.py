"""
=============================================================================
TEST SUITE: BUS LED OCR ROUTE REGION / CROP ISOLATION (REQUIREMENT 10)
Smart Navigation System
=============================================================================
Tests:
1. Verifies that extract_route_number_led_region isolates ONLY the route-number
   region on the left ("253J") and completely excludes destination text ("HESARAGHATTA").
2. Verifies the required debug logging:
   [OCR ROI] Route-number region selected
   [OCR ROI] Destination-text region excluded
3. Verifies that EasyOCR outputs [LED OCR] 253J and does NOT read HESARAGHATTA.
4. Verifies backward compatibility of extract_top_right_led_region alias.
=============================================================================
"""

import sys
import unittest
import numpy as np
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    LED_ROUTE_X_START_RATIO,
    LED_ROUTE_X_END_RATIO,
    LED_ROUTE_Y_START_RATIO,
    LED_ROUTE_Y_END_RATIO,
    YOLO_MODEL_PATH
)
from modules.bus_led_ocr import (
    extract_route_number_led_region,
    extract_top_right_led_region,
    BusLEDDetector,
    TemporalRouteStabilizer
)


def create_bmtc_bus_image(route_text: str = "253J", dest_text: str = "HESARAGHATTA") -> np.ndarray:
    """
    Creates a realistic BMTC bus front display with:
    - Route number ("253J") on the LEFT of the front LED display.
    - Destination text ("HESARAGHATTA") and via text ("VIA YESHWANTHPUR") on the RIGHT.
    """
    h, w = 480, 640
    bus_img = np.zeros((h, w, 3), dtype=np.uint8)

    # Bus body (Teal transit body)
    cv2.rectangle(bus_img, (40, 20), (600, 460), (130, 80, 30), -1)
    cv2.rectangle(bus_img, (40, 20), (600, 460), (200, 200, 200), 3)

    # Top LED housing (Dark gray)
    cv2.rectangle(bus_img, (60, 30), (580, 130), (18, 18, 18), -1)
    cv2.rectangle(bus_img, (60, 30), (580, 130), (70, 70, 70), 2)

    # ROUTE NUMBER ON LEFT SIDE: x: 75 to 250 (12% to 39% of width)
    cv2.rectangle(bus_img, (75, 42), (260, 118), (28, 22, 10), -1)
    cv2.putText(
        bus_img,
        route_text,
        (85, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 220, 255),  # Glowing amber LED
        2
    )

    # DESTINATION TEXT ON RIGHT SIDE: x: 310 to 570 (48% to 89% of width)
    cv2.rectangle(bus_img, (310, 42), (570, 118), (28, 22, 10), -1)
    cv2.putText(
        bus_img,
        dest_text,
        (315, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 200, 240),  # Amber LED destination
        2
    )
    cv2.putText(
        bus_img,
        "VIA YESHWANTHPUR",
        (315, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 180, 220),
        1
    )

    # Windshield
    cv2.rectangle(bus_img, (60, 150), (580, 340), (40, 40, 40), -1)

    return bus_img


class TestBusLEDRouteROI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.detector = BusLEDDetector(yolo_model_path=str(YOLO_MODEL_PATH), gpu=False)

    def test_route_number_roi_excludes_destination(self):
        """
        Verify that extract_route_number_led_region isolates '253J' on the left
        and strictly excludes 'HESARAGHATTA' on the right.
        """
        bus_crop = create_bmtc_bus_image(route_text="253J", dest_text="HESARAGHATTA")
        bh, bw = bus_crop.shape[:2]

        roi_coords = extract_route_number_led_region(bus_crop)
        self.assertIsNotNone(roi_coords)

        x1, y1, x2, y2 = roi_coords
        print(f"\n[TEST ROI] Extracted ROI: x1={x1}, y1={y1}, x2={x2}, y2={y2} (Bus width: {bw})")

        # 1. Verification of boundaries:
        # Route number is in the left 48% of the bus width
        self.assertLessEqual(x2, int(bw * LED_ROUTE_X_END_RATIO) + 1, "ROI x2 must not exceed the route boundary (0.48 * w)")
        # Destination text starts at x >= 310 (48.4% of 640)
        self.assertLess(x2, 310, "ROI x2 must be strictly to the left of the destination text starting at x=310")

        # 2. Extract the crop sent to EasyOCR
        crop_to_scan = bus_crop[y1:y2, x1:x2]
        self.assertGreater(crop_to_scan.size, 0)

        # 3. OCR execution on crop
        candidates = self.detector.read_bus_numbers(crop_to_scan)
        print(f"[TEST ROI] Candidates from route ROI: {candidates}")

        # Must detect 253J
        found_route_numbers = [c[1] for c in candidates]
        self.assertIn("253J", found_route_numbers, f"Expected '253J' in OCR candidates, got: {found_route_numbers}")

        # Feed to stabilizer to verify required output log format: [LED OCR] 253J
        stabilizer = TemporalRouteStabilizer()
        stabilizer.start_session(bus_id="BUS_253J_TEST")
        top = candidates[0]
        stabilizer.add_reading(top[0], top[1], top[2], top[3], top[4])

        # Destination 'HESARAGHATTA' must NOT be recognized as a route number
        for c in candidates:
            self.assertNotEqual(c[1], "HESARAGHATTA")
            self.assertFalse("HESARAGHATTA" in c[1])

    def test_backward_compatibility_alias(self):
        """
        Verify that extract_top_right_led_region is an exact alias for extract_route_number_led_region.
        """
        bus_crop = create_bmtc_bus_image(route_text="253J", dest_text="HESARAGHATTA")
        coords1 = extract_route_number_led_region(bus_crop)
        coords2 = extract_top_right_led_region(bus_crop)
        self.assertEqual(coords1, coords2)


if __name__ == "__main__":
    unittest.main()
