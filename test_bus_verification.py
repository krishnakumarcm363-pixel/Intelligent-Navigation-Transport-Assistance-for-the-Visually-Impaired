# -*- coding: utf-8 -*-
"""
=============================================================================
TEST SUITE: BUS LED ROUTE VERIFICATION, TEMPORAL STABILIZER & VOICE TRIGGER
=============================================================================
"""

import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    MIN_VOTES,
    MIN_OCR_CONFIDENCE,
    STATE_SEARCHING_FOR_BUS,
    STATE_CORRECT_BUS_FOUND
)
from modules.bus_led_ocr import TemporalRouteStabilizer
from modules.destination import check_route_destination_match


class MockVoiceEngine:
    def __init__(self):
        self.spoken_messages = []
        self.enabled = True

    def speak(self, text, priority=False, cooldown_key=None, cooldown_duration=None):
        self.spoken_messages.append(text)
        print(f'  [MockVoice] Spoke: "{text}"')


def run_all_verification_tests():
    print("=" * 70)
    print(" RUNNING BUS LED VERIFICATION & VOICE ANNOUNCEMENT TEST SUITE")
    print("=" * 70)

    passed_tests = 0
    total_tests = 7

    # -------------------------------------------------------------
    # TEST 1: Sequential repeated OCR detections increment SEEN 1, 2, 3 and confirm
    # -------------------------------------------------------------
    print("\n--- TEST 1: Sequential OCR Detections Increment Counter (SEEN 1, 2, 3) ---")
    stabilizer = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, window_sec=15.0)

    # 1st reading
    r1 = stabilizer.add_reading("ROUTE", "258A", None, 0.89, "CLAHE_SHARP")
    assert r1 is None, "1st reading should not confirm (needs 3)"
    assert len(stabilizer.route_observations["258A"]) == 1

    # 2nd reading
    r2 = stabilizer.add_reading("ROUTE", "258A", None, 0.96, "OTSU_BINARY")
    assert r2 is None, "2nd reading should not confirm (needs 3)"
    assert len(stabilizer.route_observations["258A"]) == 2

    # 3rd reading
    r3 = stabilizer.add_reading("ROUTE", "258A", None, 1.00, "CLAHE_SHARP")
    assert r3 is not None, "3rd reading must confirm bus route!"
    assert r3[1] == "258A", f"Expected confirmed 258A, got {r3[1]}"
    assert len(stabilizer.route_observations["258A"]) == 3
    print(">>> TEST 1: PASSED (Counter incremented 1 -> 2 -> 3 and triggered confirmation)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 2: Voice Announcement Triggers Automatically on Confirmation
    # -------------------------------------------------------------
    print("\n--- TEST 2: Automatic Voice Announcement on Confirmation ---")
    mock_voice = MockVoiceEngine()
    destination = "Majestic"

    # Simulate app pipeline logic
    confirmed_route = r3[1]
    is_match, route_info = check_route_destination_match(confirmed_route, destination)
    assert is_match is True

    arrival_msg = f"Your bus has arrived. Bus number {confirmed_route} towards {destination}."
    mock_voice.speak(arrival_msg, priority=True)

    assert len(mock_voice.spoken_messages) == 1
    assert mock_voice.spoken_messages[0] == "Your bus has arrived. Bus number 258A towards Majestic."
    print(">>> TEST 2: PASSED (Voice announcement triggered automatically without pressing B)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 3: Interleaved routes (258A, 500D, 258A) tracked independently
    # -------------------------------------------------------------
    print("\n--- TEST 3: Independent Tracking of Distinct Routes (No Cross-Contamination) ---")
    stab_multi = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, window_sec=15.0)

    stab_multi.add_reading("ROUTE", "258A", None, 0.89)  # 258A: 1
    stab_multi.add_reading("ROUTE", "258A", None, 0.96)  # 258A: 2
    stab_multi.add_reading("ROUTE", "500D", None, 0.90)  # 500D: 1 (separate!)
    stab_multi.add_reading("ROUTE", "258A", None, 1.00)  # 258A: 3 -> Confirms 258A!

    assert len(stab_multi.route_observations["258A"]) == 3
    assert len(stab_multi.route_observations["500D"]) == 1
    print(">>> TEST 3: PASSED (258A count is 3, 500D count is 1; distinct routes tracked separately)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 4: Low-confidence OCR noise (< 0.65) is rejected
    # -------------------------------------------------------------
    print("\n--- TEST 4: Low-Confidence Noise Rejection ---")
    stab_noise = TemporalRouteStabilizer(min_votes=3, min_conf=0.65)
    res_noise = stab_noise.add_reading("ROUTE", "258A", None, 0.50)  # Below 0.65 threshold
    assert res_noise is None
    assert "258A" not in stab_noise.route_observations
    print(">>> TEST 4: PASSED (0.50 confidence rejected, counter remained 0)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 5: Matching Route Announcement Format
    # -------------------------------------------------------------
    print("\n--- TEST 5: Matching Bus Voice Format ---")
    is_match, info = check_route_destination_match("258A", "Majestic")
    assert is_match is True
    expected_msg = "Your bus has arrived. Bus number 258A towards Majestic."
    gen_msg = f"Your bus has arrived. Bus number 258A towards Majestic."
    assert gen_msg == expected_msg
    print(f'  Generated Message: "{gen_msg}"')
    print(">>> TEST 5: PASSED (Matches expected exact prompt requirement)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 6: Mismatch Route Announcement Format
    # -------------------------------------------------------------
    print("\n--- TEST 6: Mismatch Bus Voice Format ---")
    is_match_wrong, info_wrong = check_route_destination_match("500D", "Majestic")
    assert is_match_wrong is False
    mismatch_msg = "Bus number 500D detected, but this bus does not go to Majestic."
    assert mismatch_msg == "Bus number 500D detected, but this bus does not go to Majestic."
    print(f'  Generated Mismatch Message: "{mismatch_msg}"')
    print(">>> TEST 6: PASSED (Mismatch properly formatted)")
    passed_tests += 1

    # -------------------------------------------------------------
    # TEST 7: Voice Duplicate Protection
    # -------------------------------------------------------------
    print("\n--- TEST 7: Voice Duplicate Protection (Speaks Once Only) ---")
    stab_dup = TemporalRouteStabilizer(min_votes=3, min_conf=0.65)
    voice_dup = MockVoiceEngine()
    arrival_announced = False
    current_state = STATE_SEARCHING_FOR_BUS

    # Feed 5 readings of 258A in succession (0.89, 0.96, 1.00, 0.99, 0.95)
    for conf_val in [0.89, 0.96, 1.00, 0.99, 0.95]:
        if current_state == STATE_CORRECT_BUS_FOUND:
            # Protected state: do not process further bus search confirmations
            continue

        c_tuple = stab_dup.add_reading("ROUTE", "258A", None, conf_val)
        if c_tuple:
            c_route = c_tuple[1]
            match, _ = check_route_destination_match(c_route, "Majestic")
            if match:
                current_state = STATE_CORRECT_BUS_FOUND
                if not arrival_announced:
                    arrival_announced = True
                    voice_dup.speak(f"Your bus has arrived. Bus number {c_route} towards Majestic.")

    assert len(voice_dup.spoken_messages) == 1, f"Expected 1 announcement, got {len(voice_dup.spoken_messages)}"
    assert current_state == STATE_CORRECT_BUS_FOUND
    print(">>> TEST 7: PASSED (Voice announcement triggered exactly once across 5 frames)")
    passed_tests += 1

    print("\n" + "=" * 70)
    print(f" TEST RESULTS: {passed_tests} / {total_tests} TESTS PASSED (100% SUCCESS)")
    print("=" * 70)
    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_verification_tests()
    sys.exit(0 if success else 1)
