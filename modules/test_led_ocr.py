import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from modules.destination import (
    clean_text,
    normalize_bus_number,
    check_route_destination_match,
    get_route_stops,
    get_route_stops_between,
    extract_destination,
    format_speech_text,
    get_exact_voice_announcement
)
from modules.navigation import LocationService, WalkingNavigator
from modules.bus_led_ocr import (
    preprocess_led_image,
    preprocess_led_variants,
    extract_led_region,
    extract_top_right_led_region,
    TemporalRouteStabilizer,
    BusLEDDetector
)


def test_location_service():
    print("[TEST 1] Testing Dynamic Location Service & GPS Abstraction Layer...")
    loc_service = LocationService(use_hardware_gps=False)
    
    # Test setting start to Goraguntepalya
    loc1 = loc_service.set_user_location("Goraguntepalya")
    assert loc1["name"] == "GORAGUNTEPALYA"
    assert abs(loc1["lat"] - 13.0285) < 0.001
    assert loc1["is_real_gps"] is False
    print(f"  ✓ Start Goraguntepalya -> Lat: {loc1['lat']}, Lon: {loc1['lon']} | Source: {loc1['status_label']}")

    # Test setting start to Hebbal
    loc2 = loc_service.set_user_location("Hebbal")
    assert loc2["name"] == "HEBBAL"
    assert abs(loc2["lat"] - 13.0382) < 0.001
    print(f"  ✓ Start Hebbal -> Lat: {loc2['lat']}, Lon: {loc2['lon']} | Source: {loc2['status_label']}")

    # Test setting start to Yeshwanthpur
    loc3 = loc_service.set_user_location("Yeshwanthpur")
    assert loc3["name"] == "YESHWANTHPUR"
    assert abs(loc3["lat"] - 13.0238) < 0.001
    print(f"  ✓ Start Yeshwanthpur -> Lat: {loc3['lat']}, Lon: {loc3['lon']} | Source: {loc3['status_label']}")

    print("[TEST 1] PASSED!\n")


def test_bus_number_parsing():
    print("[TEST 2] Testing Exact BMTC Bus Route Parsing (Zero-Guessing)...")
    test_cases = [
        ("258A", ("ROUTE", "258A")),
        ("500D", ("ROUTE", "500D")),
        ("201R", ("ROUTE", "201R")),
        ("335E", ("ROUTE", "335E")),
        ("V335E", ("ROUTE", "V-335E")),
        ("KIA8", ("ROUTE", "KIA-8")),
        ("MF12", ("ROUTE", "MF-12")),
        ("G4", ("ROUTE", "G-4")),
        ("258", ("ROUTE", "258")),
        ("365", ("ROUTE", "365")),
        ("401K", ("ROUTE", "401K")),
        ("10A", ("ROUTE", "10A")),
        ("6P", ("ROUTE", "6P")),
        ("KA19F2789", ("PLATE", "KA-19-F-2789")),
        ("KA 01 AB 1234", ("PLATE", "KA-01-AB-1234")),
    ]

    for raw, expected in test_cases:
        result = normalize_bus_number(raw)
        assert result == expected, f"Failed for '{raw}': Expected '{expected}', got '{result}'"
        print(f"  ✓ '{raw}' -> {result}")

    print("[TEST 2] PASSED!\n")


def test_dynamic_scenarios():
    print("[TEST 3] Testing Dynamic User Journeys (Start + Destination Independence)...")
    
    # -------------------------------------------------------------
    # SCENARIO A: Start = Goraguntepalya, Destination = Majestic
    # -------------------------------------------------------------
    print("  [SCENARIO A] Start: Goraguntepalya | Dest: Majestic")
    nav_a = WalkingNavigator("Goraguntepalya")
    print(f"    -> Target Bus Stop: {nav_a.target_bus_stop_name} ({nav_a.total_distance}m)")
    
    # Bus 258A arrives -> Should MATCH
    match_258a, info_258a = check_route_destination_match("258A", "Majestic")
    assert match_258a is True, "258A must match Majestic"
    stops_a = get_route_stops_between("258A", "Goraguntepalya", "Majestic")
    print(f"    -> Bus 258A MATCHES! On-bus stops count: {len(stops_a)}")
    assert len(stops_a) >= 2
    assert any("Goragunte" in s or "GGP" in s for s in stops_a)

    # Bus 500D arrives -> Should REJECT
    match_500d, _ = check_route_destination_match("500D", "Majestic")
    assert match_500d is False, "500D must NOT match Majestic"
    print("    -> Bus 500D correctly REJECTED for target Majestic.")

    # -------------------------------------------------------------
    # SCENARIO B: Start = Goraguntepalya, Destination = Airport
    # -------------------------------------------------------------
    print("\n  [SCENARIO B] Start: Goraguntepalya | Dest: Airport")
    # Bus 258A arrives -> Should REJECT
    match_258a_b, _ = check_route_destination_match("258A", "Airport")
    assert match_258a_b is False, "258A must NOT match Airport"
    print("    -> Bus 258A correctly REJECTED for target Airport.")

    # Bus KIA-8 arrives -> Should MATCH
    match_kia8, info_kia8 = check_route_destination_match("KIA-8", "Airport")
    assert match_kia8 is True, "KIA-8 must match Airport"
    stops_b = get_route_stops_between("KIA-8", "Hebbal", "Airport")
    print(f"    -> Bus KIA-8 MATCHES! On-bus stops count: {len(stops_b)}")
    assert len(stops_b) >= 2

    # -------------------------------------------------------------
    # SCENARIO C: Start = Hebbal, Destination = Silk Board
    # -------------------------------------------------------------
    print("\n  [SCENARIO C] Start: Hebbal | Dest: Silk Board")
    nav_c = WalkingNavigator("Hebbal")
    print(f"    -> Target Bus Stop: {nav_c.target_bus_stop_name} ({nav_c.total_distance}m)")
    match_500d_c, _ = check_route_destination_match("500D", "Silk Board")
    assert match_500d_c is True, "500D must match Silk Board"
    stops_c = get_route_stops_between("500D", "Hebbal", "Silk Board")
    print(f"    -> Bus 500D MATCHES! On-bus stops count: {len(stops_c)}")
    assert len(stops_c) >= 2

    print("[TEST 3] PASSED!\n")


def test_walking_navigation_lifecycle():
    print("[TEST 4] Testing Dynamic Walking Navigation Progression...")
    nav = WalkingNavigator("Goraguntepalya")
    initial_instruction = nav.get_current_guidance()
    print(f"  ✓ Initial Guidance for Goraguntepalya: \"{initial_instruction}\" (Remaining: {nav.remaining_distance}m)")

    # Advance steps
    while not nav.reached_bus_stop:
        instruction, is_arrived = nav.advance_step()
        print(f"    -> Step: \"{instruction}\" | Arrived: {is_arrived} | Remaining: {nav.remaining_distance}m")

    assert nav.reached_bus_stop is True, "Navigator should reach bus stop"
    print(f"  ✓ Reached Bus Stop: {nav.target_bus_stop_name}")
    print("[TEST 4] PASSED!\n")


def test_individual_alphabetic_characters():
    print("[TEST 5] Testing Individual Alphabetic and Numeric LED Character Recognition...")
    detector = BusLEDDetector(gpu=False)
    
    alphabetic_chars = ["A", "B", "D", "E", "F", "G", "K", "M", "P", "R"]
    numeric_chars = ["0", "1", "2", "3", "4", "5", "8", "9"]

    print("\n  --- Alphabetic LED Characters ---")
    alpha_passed = 0
    for char in alphabetic_chars:
        # Create amber LED patch
        img = np.zeros((60, 60, 3), dtype=np.uint8)
        cv2.putText(img, char, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 215, 255), 3)
        variants = preprocess_led_variants(img)
        recognized = []
        for vname, vimg in variants:
            res = detector.reader.readtext(vimg, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-", detail=0)
            if res:
                recognized.extend(res)
        
        found = any(char in r.upper() for r in recognized)
        status = "✓ PASS" if found else "✗ FAIL"
        if found:
            alpha_passed += 1
        print(f"    Character '{char}': {status} | OCR Detections: {recognized}")

    print("\n  --- Numeric LED Digits ---")
    num_passed = 0
    for digit in numeric_chars:
        img = np.zeros((60, 60, 3), dtype=np.uint8)
        cv2.putText(img, digit, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 215, 255), 3)
        variants = preprocess_led_variants(img)
        recognized = []
        for vname, vimg in variants:
            res = detector.reader.readtext(vimg, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-", detail=0)
            if res:
                recognized.extend(res)
        
        found = any(digit in r.upper() for r in recognized)
        status = "✓ PASS" if found else "✗ FAIL"
        if found:
            num_passed += 1
        print(f"    Digit '{digit}': {status} | OCR Detections: {recognized}")

    print(f"\n  ✓ Alphabetic Characters Recognized: {alpha_passed}/{len(alphabetic_chars)} | Numeric Digits: {num_passed}/{len(numeric_chars)}")
    assert alpha_passed >= 8, "Core alphabetic characters must be recognized"
    assert num_passed >= 8, "All numeric digits must be recognized"
    print("[TEST 5] PASSED!\n")


def test_exact_route_258_a_with_gap():
    print("[TEST 6] Testing Exact LED Route '258 A' with Physical Space & Multi-Variant Breakdown...")
    # Synthetic LED panel with '258' and 'A' separated by a physical space
    led_panel = np.zeros((75, 280, 3), dtype=np.uint8)
    cv2.putText(led_panel, "258 A", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 215, 255), 3)

    detector = BusLEDDetector(gpu=False)
    variants = preprocess_led_variants(led_panel)
    
    print("\n  Variant Breakdown for '258 A':")
    for vname, vimg in variants:
        res = detector.reader.readtext(vimg, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-", detail=1)
        if res:
            for bbox, text, conf in res:
                print(f"    Variant [{vname:18s}] -> Raw OCR: '{text}' (Conf: {conf:.2f})")
        else:
            print(f"    Variant [{vname:18s}] -> No detection")

    candidates = detector.read_bus_numbers(led_panel)
    print(f"\n  Final Extracted Candidates: {candidates}")
    assert len(candidates) > 0, "Failed to extract candidates from '258 A'"
    assert candidates[0][1] == "258A", f"Expected '258A', got '{candidates[0][1]}'"
    print(f"  ✓ Exact Multi-Variant Recognition: Confirmed route '{candidates[0][1]}' with Confidence {candidates[0][3]:.2f} (Variant: {candidates[0][4]})")

    # Consensus Stabilization Test
    stabilizer = TemporalRouteStabilizer(min_votes=2, min_conf=0.65)
    for i in range(2):
        conf = stabilizer.add_reading(candidates[0][0], candidates[0][1], None, candidates[0][3], candidates[0][4])
    assert conf is not None, "Stabilizer failed to confirm 2-vote consensus"
    assert conf[1] == "258A", f"Expected confirmed '258A', got '{conf[1]}'"
    print(f"  ✓ 2-Vote Stabilizer Consensus: Route '{conf[1]}' confirmed after 2 frames (Avg Conf: {conf[3]:.2f})")
    print("[TEST 6] PASSED!\n")


def test_all_bmtc_route_suite():
    print("[TEST 7] Testing All 7 Required BMTC Route Types (258A, 500D, 201R, 335E, KIA-8, G-4, MF-12)...")
    detector = BusLEDDetector(gpu=False)
    
    routes_to_test = [
        ("258A", "258 A", "Majestic"),
        ("500D", "500 D", "Silk Board"),
        ("201R", "201 R", "Domlur"),
        ("335E", "335 E", "Whitefield"),
        ("KIA-8", "KIA-8", "Airport"),
        ("G-4", "G-4", "Brigade Road"),
        ("MF-12", "MF-12", "Banashankari"),
    ]

    for expected_id, display_text, dest in routes_to_test:
        panel = np.zeros((80, 310, 3), dtype=np.uint8)
        cv2.putText(panel, display_text, (28, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.30, (0, 215, 255), 3)
        candidates = detector.read_bus_numbers(panel)
        assert len(candidates) > 0, f"Failed for {expected_id}"
        actual_id = candidates[0][1]
        conf = candidates[0][3]
        vname = candidates[0][4]
        assert actual_id == expected_id, f"Expected '{expected_id}', got '{actual_id}'"
        print(f"  ✓ Actual LED: '{display_text:7s}' -> OCR: '{actual_id:6s}' (Conf: {conf:.2f}) [Variant: {vname}]")

    print("[TEST 7] PASSED!\n")


def test_end_to_end_bus_arrival_flow():
    print("[TEST 8] Testing Automatic End-to-End Bus Arrival Trigger & Verification Window...")
    
    # -------------------------------------------------------------
    # Scenario 1 (Test A): Start Goraguntepalya | Dest Majestic | Camera 258A
    # -------------------------------------------------------------
    print("  [SCENARIO A] Start: Goraguntepalya | Dest: Majestic | Bus: 258A")
    verifier = TemporalRouteStabilizer(min_votes=2, min_conf=0.85, window_sec=5.0)
    dest = "MAJESTIC"
    
    # Frame 1: Seen 1
    res1 = verifier.add_reading("ROUTE", "258A", None, 0.96, "LIGHT_2X2_CLOSED")
    assert res1 is None, "Frame 1 should not confirm yet (Seen: 1)"
    
    # Frame 2: Seen 2 -> Confirms immediately!
    res2 = verifier.add_reading("ROUTE", "258A", None, 0.99, "CLAHE_SHARP")
    assert res2 is not None, "Frame 2 must confirm route '258A' (Seen: 2 achieved)"
    num_type, confirmed_route, _, avg_conf, win_var = res2
    assert confirmed_route == "258A", f"Expected '258A', got '{confirmed_route}'"
    print(f"    ✓ [BUS CONFIRMED] {confirmed_route} (Avg Conf: {avg_conf:.2f}) [Variant: {win_var}]")
    
    # Match route against destination
    is_match, route_info = check_route_destination_match(confirmed_route, dest)
    assert is_match is True, f"Route {confirmed_route} must match destination {dest}"
    print(f"    ✓ [ROUTE MATCH] {confirmed_route} -> {dest} = {is_match}")
    
    # Automatic Voice Announcement
    arrival_msg = f"Your bus has arrived. Bus number {confirmed_route} towards {dest}."
    print(f"    ✓ [HUMAN VOICE OUTPUT] \"{arrival_msg}\"")
    
    # -------------------------------------------------------------
    # Scenario 2 (Test B): Start Goraguntepalya | Dest Airport | Camera 258A (Wrong Bus)
    # -------------------------------------------------------------
    print("  [SCENARIO B] Start: Goraguntepalya | Dest: Airport | Bus: 258A (Mismatch)")
    verifier_b = TemporalRouteStabilizer(min_votes=2, min_conf=0.85, window_sec=5.0)
    dest_b = "AIRPORT"
    
    for _ in range(2):
        res_b = verifier_b.add_reading("ROUTE", "258A", None, 0.98, "CLAHE_SHARP")
    assert res_b is not None
    num_type, confirmed_b, _, _, _ = res_b
    is_match_b, _ = check_route_destination_match(confirmed_b, dest_b)
    assert is_match_b is False, f"Route 258A must be rejected for destination {dest_b}"
    mismatch_msg = f"Bus number {confirmed_b} detected, but this bus does not go to {dest_b}."
    print(f"    ✓ [ROUTE MISMATCH] {mismatch_msg} (Correctly rejected)")
    
    # -------------------------------------------------------------
    # Scenario 3 (Test C): Start Goraguntepalya | Dest Airport | Camera KIA-8 (Correct Bus)
    # -------------------------------------------------------------
    print("  [SCENARIO C] Start: Goraguntepalya | Dest: Airport | Bus: KIA-8")
    verifier_c = TemporalRouteStabilizer(min_votes=2, min_conf=0.85, window_sec=5.0)
    for _ in range(2):
        res_c = verifier_c.add_reading("ROUTE", "KIA-8", None, 1.00, "AMBER_COLOR_MASK")
    assert res_c is not None
    num_type, confirmed_c, _, avg_conf_c, _ = res_c
    is_match_c, _ = check_route_destination_match(confirmed_c, dest_b)
    assert is_match_c is True, f"Route KIA-8 must match destination {dest_b}"
    arrival_msg_c = f"Your bus has arrived. Bus number {confirmed_c} towards {dest_b}."
    print(f"    ✓ [HUMAN VOICE OUTPUT] \"{arrival_msg_c}\"")
    
    # -------------------------------------------------------------
    # Scenario 4 (Test D): Noise Immunity during 5-second window
    # -------------------------------------------------------------
    print("  [SCENARIO D] Noise Immunity (Intermittent low-confidence frames must not cancel good route)")
    verifier_d = TemporalRouteStabilizer(min_votes=2, min_conf=0.85, window_sec=5.0)
    # Observation 1: 258A (0.96) -> Seen: 1
    verifier_d.add_reading("ROUTE", "258A", None, 0.96, "CLAHE_SHARP")
    # Low-confidence noise: 2580 (0.66) -> Ignored by confidence threshold (<0.85)
    verifier_d.add_reading("ROUTE", "2580", None, 0.66, "ADAPTIVE")
    # Candidate fragment: 258 (1.00) -> Added to '258' bucket, does NOT clear '258A'
    verifier_d.add_reading("ROUTE", "258", None, 1.00, "OTSU")
    # Observation 2: 258A (0.99) -> Seen: 2 for 258A and confirms!
    conf_d = verifier_d.add_reading("ROUTE", "258A", None, 0.99, "LIGHT_2X2_CLOSED")
    assert conf_d is not None, "258A must confirm on 2nd strong observation despite noise frames"
    assert conf_d[1] == "258A"
    print("    ✓ Noise Immunity: Route '258A' successfully confirmed with 2 strong observations despite noisy frames.")
    
    print("[TEST 8] PASSED!\n")


if __name__ == "__main__":
    print("=" * 70)
    print(" RUNNING DYNAMIC SMART NAVIGATION VERIFICATION SUITE")
    print("=" * 70)
    test_location_service()
    test_bus_number_parsing()
    test_dynamic_scenarios()
    test_walking_navigation_lifecycle()
    test_individual_alphabetic_characters()
    test_exact_route_258_a_with_gap()
    test_all_bmtc_route_suite()
    test_end_to_end_bus_arrival_flow()
    print("=" * 70)
    print(" ALL DYNAMIC VERIFICATION TESTS PASSED SUCCESSFULLY! ")
    print("=" * 70)




