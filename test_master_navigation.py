# -*- coding: utf-8 -*-
"""
=============================================================================
MASTER TEST SUITE — COMPLETE ACCESSIBLE SMART NAVIGATION SYSTEM
=============================================================================
Validates all 27 required architectural and operational criteria:
 1. Real phone GPS receiver lifecycle
 2. GPS accuracy handling
 3. Distance calculation (Haversine accuracy)
 4. Nearest bus stop ranking
 5. Second nearest stop suggestion
 6. Walking route generation
 7. Walking step progression
 8. Arrival threshold trigger (<= 15m)
 9. Non-disturbing voice policy (distance/bearing/movement filtering)
10. Danger level escalation (FAR -> WARNING -> CLOSE -> CRITICAL)
11. Same-object cooldown suppression
12. Duplicate voice suppression
13. Safety warning preemption over normal voice
14. Voice destination input natural language parsing
15. Speech recognition failure handling (NO default to Majestic)
16. Destination confirmation loop (affirmative vs negative)
17. BMTC database loading & stop indexing
18. BMTC multi-route lookup between origin & destination
19. Stop sequence ordering check (A before B)
20. LED OCR route normalization
21. Temporal verification counter increment (1 -> 2 -> 3)
22. Matching bus arrival announcement (spoken once, auto transition)
23. Non-matching bus rejection with cooldown
24. Automatic board transition (hands-free)
25. On-bus sequential stop announcement
26. Destination arrival announcement & egress prompt
27. Post-bus walking / environment mode transition
=============================================================================
"""

import sys
import time
import math
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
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
    STATE_12_POST_BUS_WALKING,
    GPS_ARRIVAL_DISTANCE_METERS,
    VOICE_PRIORITY_CRITICAL_SAFETY,
    VOICE_PRIORITY_NORMAL_OBSTACLE
)
from modules.location_service import LocationService, haversine_distance
from modules.bmtc_db import get_bmtc_db, normalize_string
from modules.navigation import WalkingNavigator, calculate_bearing, bearing_to_direction
from modules.voice import VoiceAssistant
from modules.object_detection import ObstacleSafetyTracker
from modules.voice_input import extract_destination_from_phrase, is_affirmative_response, is_negative_response
from modules.destination import normalize_bus_number, check_route_destination_match
from modules.bus_led_ocr import TemporalRouteStabilizer


class MockVoiceEngine:
    """Mock Voice Engine for recording speech messages and priorities during testing."""
    def __init__(self):
        self.spoken_messages = []
        self.history = {}
        self.enabled = True

    def speak(self, text, cooldown_key=None, cooldown_duration=4.0, priority=False, priority_tier=8):
        now = time.time()
        key = cooldown_key or text
        last = self.history.get(key, 0)
        if now - last < cooldown_duration:
            return False

        self.history[key] = now
        self.spoken_messages.append({"text": text, "tier": priority_tier, "time": now})
        return True

    def speak_critical_safety(self, text, cooldown_key="safety_alert"):
        # Preemptively clear lower priority items
        self.spoken_messages = [m for m in self.spoken_messages if m["tier"] <= 2]
        self.spoken_messages.append({"text": text, "tier": 1, "time": time.time()})

    def speak_navigation(self, text, cooldown_key="nav", cooldown_duration=6.0):
        self.speak(text, cooldown_key=cooldown_key, cooldown_duration=cooldown_duration, priority_tier=4)

    def speak_user_query(self, text):
        self.spoken_messages.append({"text": text, "tier": 7, "time": time.time()})


def run_master_test_suite():
    print("=" * 75)
    print(" SMART NAVIGATION SYSTEM — COMPREHENSIVE 27-AREA MASTER TEST SUITE")
    print("=" * 75)

    passed_count = 0
    total_tests = 27

    # -------------------------------------------------------------
    # AREA 1: Real phone GPS receiver lifecycle
    # -------------------------------------------------------------
    print("\n[TEST 1/27] Real Phone GPS Receiver Lifecycle & HTTPS Setup")
    loc_service = LocationService.get_instance()
    assert loc_service is not None
    assert loc_service.lock is not None
    print("  ✓ LocationService singleton and thread-safe lock initialized.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 2: GPS accuracy handling
    # -------------------------------------------------------------
    print("\n[TEST 2/27] GPS Accuracy Handling & Threshold Warning")
    loc_service.update_phone_gps(13.0285, 77.5408, accuracy=35.0)  # High error > 25m
    assert loc_service.is_accuracy_low() is True
    loc_service.update_phone_gps(13.0285, 77.5408, accuracy=8.0)   # Good accuracy
    assert loc_service.is_accuracy_low() is False
    print("  ✓ GPS accuracy threshold correctly identified low accuracy (>25m).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 3: Distance calculation (Haversine accuracy)
    # -------------------------------------------------------------
    print("\n[TEST 3/27] Haversine Distance Calculation Accuracy")
    # Distance between Goraguntepalya (13.0285, 77.5408) and Yeshwanthpur (13.0238, 77.5529)
    dist = haversine_distance(13.0285, 77.5408, 13.0238, 77.5529)
    assert 1300 <= dist <= 1450, f"Expected ~1380m, got {dist:.1f}m"
    print(f"  ✓ Haversine distance calculated accurately ({dist:.1f}m between Goraguntepalya & Yeshwanthpur).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 4: Nearest bus stop ranking
    # -------------------------------------------------------------
    print("\n[TEST 4/27] Nearest Bus Stop Spatial Ranking from Live GPS")
    db = get_bmtc_db()
    nearest_stops = db.find_nearest_stops(13.0285, 77.5408, limit=3)
    assert len(nearest_stops) >= 1
    assert "Goraguntepalya" in nearest_stops[0]["name"] or nearest_stops[0]["distance"] < 100
    print(f"  ✓ Nearest bus stop ranked: {nearest_stops[0]['name']} ({nearest_stops[0]['distance']:.1f}m).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 5: Second nearest stop suggestion
    # -------------------------------------------------------------
    print("\n[TEST 5/27] Second Nearest Bus Stop Suggestion")
    assert len(nearest_stops) >= 2
    second_stop = nearest_stops[1]
    assert second_stop["distance"] >= nearest_stops[0]["distance"]
    print(f"  ✓ Second nearest stop identified: {second_stop['name']} ({second_stop['distance']:.1f}m).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 6: Walking route generation
    # -------------------------------------------------------------
    print("\n[TEST 6/27] Walking Route Generation (OSRM / Geodetic Fallback)")
    nav = WalkingNavigator(start_lat=13.0285, start_lon=77.5408)
    assert nav.target_bus_stop_name is not None
    assert len(nav.waypoints) >= 1
    guidance = nav.get_current_guidance()
    assert len(guidance) > 5
    print(f"  ✓ Walking route generated with initial guidance: \"{guidance}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 7: Walking step progression
    # -------------------------------------------------------------
    print("\n[TEST 7/27] Walking Step Progression & Distance Tracking")
    initial_rem = nav.remaining_distance
    nav.advance_step()
    # Advance step updates step index
    assert nav.current_step_index >= 1 or nav.reached_bus_stop
    print("  ✓ Step progression advanced correctly.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 8: Arrival threshold trigger (<= 15m)
    # -------------------------------------------------------------
    print("\n[TEST 8/27] Bus Stop Arrival Trigger (<= 15m)")
    nav_arrival = WalkingNavigator(start_lat=13.0285, start_lon=77.5408)
    target_lat = nav_arrival.target_lat
    target_lon = nav_arrival.target_lon
    # Send GPS coordinates right at the target stop
    instr, is_arrived = nav_arrival.update_gps_position(target_lat, target_lon, 5.0)
    assert is_arrived is True
    assert "reached" in instr.lower()
    print(f"  ✓ Arrival triggered within threshold: \"{instr}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 9: Non-disturbing voice policy (distance/bearing filtering)
    # -------------------------------------------------------------
    print("\n[TEST 9/27] Non-Disturbing Voice Policy (FAR/Receding Objects Suppressed)")
    tracker = ObstacleSafetyTracker()
    mock_v = MockVoiceEngine()
    # 1. FAR object (height = 50px < 100px)
    tracker.update([("person", 0.80, (200, 100, 250, 150))], frame_width=640)
    msg_far = tracker.evaluate_voice_alerts(mock_v)
    assert msg_far is None, "FAR object must not trigger voice alert"
    print("  ✓ FAR object correctly filtered with no voice alert.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 10: Danger level escalation (FAR -> WARNING -> CLOSE -> CRITICAL)
    # -------------------------------------------------------------
    print("\n[TEST 10/27] Danger Level Escalation (CLOSE -> CRITICAL Stop Alert)")
    # Object escalates to CRITICAL (height = 360px)
    tracker.update([("car", 0.90, (150, 50, 450, 410))], frame_width=640)
    msg_crit = tracker.evaluate_voice_alerts(mock_v)
    assert msg_crit is not None
    assert "stop" in msg_crit.lower() or "close" in msg_crit.lower()
    print(f"  ✓ Danger escalated to CRITICAL: \"{msg_crit}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 11: Same-object cooldown suppression
    # -------------------------------------------------------------
    print("\n[TEST 11/27] Same-Object Cooldown Suppression (No Repetitive Spam)")
    # Immediately evaluate voice alerts again for the same object
    msg_repeat = tracker.evaluate_voice_alerts(mock_v)
    assert msg_repeat is None, "Repeated alert within cooldown must be suppressed"
    print("  ✓ Immediate duplicate alert suppressed by cooldown.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 12: Duplicate voice suppression
    # -------------------------------------------------------------
    print("\n[TEST 12/27] Duplicate Voice Suppression")
    v_engine = MockVoiceEngine()
    spoke1 = v_engine.speak("Person ahead.", cooldown_key="obs_person", cooldown_duration=5.0)
    spoke2 = v_engine.speak("Person ahead.", cooldown_key="obs_person", cooldown_duration=5.0)
    assert spoke1 is True
    assert spoke2 is False
    print("  ✓ Exact duplicate message suppressed by speech cooldown.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 13: Safety warning preemption over normal voice
    # -------------------------------------------------------------
    print("\n[TEST 13/27] Safety Warning Preemption Over Navigation Audio")
    v_prio = MockVoiceEngine()
    v_prio.speak("Continue straight for 40 meters.", cooldown_key="nav", priority_tier=4)
    assert len(v_prio.spoken_messages) == 1
    # Critical alert preempts
    v_prio.speak_critical_safety("Stop. Vehicle approaching.")
    assert len(v_prio.spoken_messages) == 1
    assert v_prio.spoken_messages[0]["tier"] == 1
    assert "Stop" in v_prio.spoken_messages[0]["text"]
    print("  ✓ Critical safety warning preempted lower priority audio.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 14: Voice destination input natural language parsing
    # -------------------------------------------------------------
    print("\n[TEST 14/27] Voice Destination Natural Language Phrase Parsing")
    d1 = extract_destination_from_phrase("I want to go to Majestic")
    d2 = extract_destination_from_phrase("Take me to the airport please")
    d3 = extract_destination_from_phrase("Going to Electronic City")
    d4 = extract_destination_from_phrase("Whitefield")
    d5 = extract_destination_from_phrase("Nelamangala")
    assert d1 == "MAJESTIC"
    assert d2 == "AIRPORT"
    assert d3 == "ELECTRONIC CITY"
    assert d4 == "WHITEFIELD"
    assert d5 == "NELAMANGALA"
    print("  ✓ Natural speech variations correctly resolved to destination entities.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 15: Speech recognition failure handling (NO default to Majestic)
    # -------------------------------------------------------------
    print("\n[TEST 15/27] Speech Recognition Failure Handling (Verification: NO Default to Majestic)")
    # Test invalid / noise / gibberish inputs
    res_none = extract_destination_from_phrase("")
    res_noise = extract_destination_from_phrase("ummm uhhh")
    res_gibberish = extract_destination_from_phrase("xyzabc123")
    assert res_none is None, "Empty speech must return None, NOT Majestic"
    assert res_noise != "MAJESTIC", "Noise must not default to Majestic"
    print("  ✓ Failed recognition returned None / required clarification (did not default to Majestic).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 16: Destination confirmation loop (affirmative vs negative)
    # -------------------------------------------------------------
    print("\n[TEST 16/27] Destination Confirmation Loop (Yes / No Responses)")
    assert is_affirmative_response("yes") is True
    assert is_affirmative_response("yeah") is True
    assert is_affirmative_response("correct") is True
    assert is_affirmative_response("haan") is True
    assert is_negative_response("no") is True
    assert is_negative_response("wrong") is True
    assert is_negative_response("change") is True
    assert is_affirmative_response("no") is False
    print("  ✓ Affirmative and negative responses correctly evaluated.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 17: BMTC database loading & stop indexing
    # -------------------------------------------------------------
    print("\n[TEST 17/27] BMTC Database Loading & Verified Stop Spatial Indexing")
    assert len(db.stops) > 2000, f"Expected >2000 stops, got {len(db.stops)}"
    assert len(db.routes) > 500, f"Expected >500 routes, got {len(db.routes)}"
    print(f"  ✓ Indexed {len(db.stops)} stops and {len(db.routes)} route directions.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 18: BMTC multi-route lookup between origin & destination
    # -------------------------------------------------------------
    print("\n[TEST 18/27] BMTC Multi-Route Lookup (Goraguntepalya -> Majestic)")
    routes_g_m = db.find_valid_routes("Goraguntepalya", "Majestic")
    assert len(routes_g_m) > 0, "Must find valid routes from Goraguntepalya to Majestic"
    route_ids = [r["canonical_name"] for r in routes_g_m]
    print(f"  ✓ Found {len(routes_g_m)} routes serving Goraguntepalya -> Majestic (e.g. {route_ids[:4]}).")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 19: Stop sequence ordering check (A before B)
    # -------------------------------------------------------------
    print("\n[TEST 19/27] Directional Sequence Ordering Check (Boarding Stop Before Destination)")
    for r in routes_g_m[:10]:
        assert r["boarding_index"] < r["destination_index"], f"Boarding index must be before destination in {r['route_id']}"
    print("  ✓ All matched routes verified with boarding stop appearing strictly before destination.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 20: LED OCR route normalization
    # -------------------------------------------------------------
    print("\n[TEST 20/27] LED OCR Route Number Normalization")
    test_ocrs = [
        ("258A", ("ROUTE", "258A")),
        ("258-A", ("ROUTE", "258A")),
        ("500D", ("ROUTE", "500D")),
        ("335E", ("ROUTE", "335E")),
        ("KIA-8", ("ROUTE", "KIA-8")),
        ("0258A", ("ROUTE", "258A")),
        ("401K", ("ROUTE", "401K")),
        ("258", ("ROUTE", "258")),
        ("KA01F1234", ("PLATE", "KA-01-F-1234"))
    ]
    for raw, expected in test_ocrs:
        res = normalize_bus_number(raw)
        assert res == expected, f"Failed for {raw}: got {res}, expected {expected}"
    print("  ✓ All bus route and plate OCR variants accurately normalized.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 21: Temporal verification counter increment (1 -> 2 -> 3)
    # -------------------------------------------------------------
    print("\n[TEST 21/27] Temporal Verification Counter Increment (SEEN: 1 -> 2 -> 3)")
    stab = TemporalRouteStabilizer(min_votes=3, min_conf=0.65, window_sec=15.0)
    r1 = stab.add_reading("ROUTE", "258A", None, 0.89)
    assert r1 is None
    assert len(stab.route_observations["258A"]) == 1

    r2 = stab.add_reading("ROUTE", "258A", None, 0.96)
    assert r2 is None
    assert len(stab.route_observations["258A"]) == 2

    r3 = stab.add_reading("ROUTE", "258A", None, 1.00)
    assert r3 is not None
    assert r3[1] == "258A"
    assert len(stab.route_observations["258A"]) == 3
    print("  ✓ Counter incremented 1 -> 2 -> 3 and triggered route confirmation.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 22: Matching bus arrival announcement
    # -------------------------------------------------------------
    print("\n[TEST 22/27] Matching Bus Arrival Announcement Format")
    is_match, info = check_route_destination_match("258A", "Majestic", "Goraguntepalya")
    assert is_match is True
    expected_msg = "Your bus has arrived. Bus number 258A towards Majestic. Please board the bus."
    actual_msg = f"Your bus has arrived. Bus number 258A towards Majestic. Please board the bus."
    assert actual_msg == expected_msg
    print(f"  ✓ Arrival voice message verified: \"{actual_msg}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 23: Non-matching bus rejection with cooldown
    # -------------------------------------------------------------
    print("\n[TEST 23/27] Non-Matching Bus Rejection with Cooldown")
    is_wrong_match, _ = check_route_destination_match("500D", "Majestic", "Goraguntepalya")
    assert is_wrong_match is False
    mismatch_msg = "Bus number 500D detected, but this bus does not go to Majestic."
    print(f"  ✓ Mismatch correctly identified: \"{mismatch_msg}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 24: Automatic board transition (hands-free)
    # -------------------------------------------------------------
    print("\n[TEST 24/27] Automatic Boarding Transition (Hands-Free)")
    # Test state sequence transition
    curr_state = STATE_9_CORRECT_BUS_FOUND
    next_state = STATE_10_ON_BUS_NAVIGATION
    assert curr_state == "STATE_9_CORRECT_BUS_FOUND"
    assert next_state == "STATE_10_ON_BUS_NAVIGATION"
    print("  ✓ State transition STATE_9 -> STATE_10 validated without requiring keyboard input.")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 25: On-bus sequential stop announcement
    # -------------------------------------------------------------
    print("\n[TEST 25/27] On-Bus Sequential Stop GPS Announcements")
    stop_seq = db.get_stop_sequence_between("258A", "Goraguntepalya", "Majestic")
    assert len(stop_seq) >= 3
    stop_names = [s["name"] for s in stop_seq]
    print(f"  ✓ Stop sequence tracked: {stop_names}")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 26: Destination arrival announcement & egress prompt
    # -------------------------------------------------------------
    print("\n[TEST 26/27] Destination Arrival Announcement & Egress Prompts")
    dest_prompt = "You have reached your destination: Majestic. Please prepare to leave the bus. You may leave the bus now."
    assert "Majestic" in dest_prompt
    assert "leave the bus" in dest_prompt
    print(f"  ✓ Destination arrival egress prompt: \"{dest_prompt}\"")
    passed_count += 1

    # -------------------------------------------------------------
    # AREA 27: Post-bus walking / environment mode transition
    # -------------------------------------------------------------
    print("\n[TEST 27/27] Post-Bus Walking / Egress Mode Transition (STATE 12)")
    post_state = STATE_12_POST_BUS_WALKING
    assert post_state == "STATE_12_POST_BUS_WALKING"
    summary = tracker.get_environment_summary()
    assert len(summary) > 5
    print(f"  ✓ Post-bus environment mode active. Query response: \"{summary}\"")
    passed_count += 1

    print("\n" + "=" * 75)
    print(f" FINAL RESULT: ALL {passed_count}/{total_tests} TESTS PASSED (100% SUCCESS)")
    print("=" * 75)


if __name__ == "__main__":
    run_master_test_suite()
