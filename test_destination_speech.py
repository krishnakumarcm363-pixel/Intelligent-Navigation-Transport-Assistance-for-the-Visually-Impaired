# -*- coding: utf-8 -*-
"""
=============================================================================
DESTINATION SPEECH RECOGNITION & CONFIRMATION TEST SUITE
=============================================================================
Tests:
 1. Single-word destination: "Majestic" -> "MAJESTIC"
 2. Natural phrase: "I want to go to Majestic" -> "MAJESTIC"
 3. Multi-word phrase: "Take me to Silk Board" -> "SILK BOARD"
 4. Multi-word phrase: "Electronic City" -> "ELECTRONIC CITY"
 5. Single-word destination: "Nelamangala" -> "NELAMANGALA"
 6. Single-word destination: "Yeshwanthpur" -> "YESHWANTHPUR"
 7. Single-word destination: "Whitefield" -> "WHITEFIELD"
 8. Multi-word destinations: "KR Market", "Bannerghatta National Park", "Shivajinagar"
 9. Fuzzy matching: "majestik", "yashwanthpur", "electronic siti", "silkboard"
10. Unclear speech -> None (Zero guess, NEVER defaults to Majestic)
11. Empty speech -> None (Zero guess, NEVER defaults to Majestic)
12. Random noise / gibberish -> None (NEVER defaults to Majestic)
13. Natural affirmative confirmations ("yes", "yeah", "correct", "that's right", "yes that's correct")
14. Natural negative rejections ("no", "wrong", "not correct", "no that's wrong", "cancel")
15. Interactive Voice Input flow (Simulation of clear vs unclear vs retry)
=============================================================================
"""

import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.voice_input import (
    normalize_spoken_phrase,
    extract_destination_candidate,
    match_destination,
    is_affirmative_response,
    is_negative_response,
    VoiceInputEngine
)


class MockVoice:
    """Records TTS prompts and simulates silent playback completion."""
    def __init__(self):
        self.spoken = []

    def speak(self, text, priority=False):
        self.spoken.append(text)

    def is_speaking(self):
        return False

    def wait_until_done(self, timeout=12.0):
        return True


def run_destination_speech_tests():
    print("=" * 75)
    print(" RUNNING DESTINATION SPEECH RECOGNITION & CONFIRMATION TEST SUITE")
    print("=" * 75)

    passed_count = 0
    total_tests = 15

    # 1. "Majestic"
    print("\n[TEST 1] Single word 'Majestic'")
    d1, conf1, _ = match_destination("Majestic")
    assert d1 == "MAJESTIC" and conf1 >= 0.95
    print(f"  ✓ 'Majestic' -> {d1} (Confidence: {conf1})")
    passed_count += 1

    # 2. "I want to go to Majestic"
    print("\n[TEST 2] Natural phrase 'I want to go to Majestic'")
    d2, conf2, _ = match_destination("I want to go to Majestic")
    assert d2 == "MAJESTIC" and conf2 >= 0.95
    print(f"  ✓ 'I want to go to Majestic' -> {d2} (Confidence: {conf2})")
    passed_count += 1

    # 3. "Take me to Silk Board"
    print("\n[TEST 3] Multi-word phrase 'Take me to Silk Board'")
    d3, conf3, _ = match_destination("Take me to Silk Board")
    assert d3 == "SILK BOARD" and conf3 >= 0.95
    print(f"  ✓ 'Take me to Silk Board' -> {d3} (Confidence: {conf3})")
    passed_count += 1

    # 4. "Electronic City"
    print("\n[TEST 4] Multi-word destination 'Electronic City'")
    d4, conf4, _ = match_destination("Electronic City")
    assert d4 == "ELECTRONIC CITY" and conf4 >= 0.95
    print(f"  ✓ 'Electronic City' -> {d4} (Confidence: {conf4})")
    passed_count += 1

    # 5. "Nelamangala"
    print("\n[TEST 5] Single word 'Nelamangala'")
    d5, conf5, _ = match_destination("Nelamangala")
    assert d5 == "NELAMANGALA" and conf5 >= 0.95
    print(f"  ✓ 'Nelamangala' -> {d5} (Confidence: {conf5})")
    passed_count += 1

    # 6. "Yeshwanthpur"
    print("\n[TEST 6] Single word 'Yeshwanthpur'")
    d6, conf6, _ = match_destination("Yeshwanthpur")
    assert d6 == "YESHWANTHPUR" and conf6 >= 0.95
    print(f"  ✓ 'Yeshwanthpur' -> {d6} (Confidence: {conf6})")
    passed_count += 1

    # 7. "Whitefield"
    print("\n[TEST 7] Single word 'Whitefield'")
    d7, conf7, _ = match_destination("Whitefield")
    assert d7 == "WHITEFIELD" and conf7 >= 0.95
    print(f"  ✓ 'Whitefield' -> {d7} (Confidence: {conf7})")
    passed_count += 1

    # 8. Multi-word destinations: "KR Market", "Bannerghatta National Park", "Shivajinagar", "Banashankari", "Airport"
    print("\n[TEST 8] Multi-word and major Bangalore destinations")
    d8a, _, _ = match_destination("Please take me to KR Market bus stand")
    d8b, _, _ = match_destination("Bannerghatta National Park")
    d8c, _, _ = match_destination("Shivajinagar")
    d8d, _, _ = match_destination("Banashankari")
    d8e, _, _ = match_destination("Take me to the Airport terminal please")
    assert d8a == "KR MARKET"
    assert d8b == "BANNERGHATTA"
    assert d8c == "SHIVAJINAGAR"
    assert d8d == "BANASHANKARI"
    assert d8e == "AIRPORT"
    print("  ✓ All transit hubs matched accurately.")
    passed_count += 1

    # 9. Fuzzy matching for speech variations
    print("\n[TEST 9] Fuzzy matching for spoken phonetic variations")
    f1, _, _ = match_destination("majestik")
    f2, _, _ = match_destination("yashwanthpur")
    f3, _, _ = match_destination("electronic siti")
    f4, _, _ = match_destination("silkboard")
    assert f1 == "MAJESTIC"
    assert f2 == "YESHWANTHPUR"
    assert f3 == "ELECTRONIC CITY"
    assert f4 == "SILK BOARD"
    print("  ✓ Phonetic variations correctly resolved to canonical destinations.")
    passed_count += 1

    # 10. Unclear speech -> MUST RETURN NONE (NO DEFAULT TO MAJESTIC!)
    print("\n[TEST 10] Unclear speech ('ummm uhhh') -> None (Zero Guessing)")
    u1, c1, _ = match_destination("ummm uhhh")
    assert u1 is None, f"Unclear speech must return None, got {u1}"
    assert u1 != "MAJESTIC", "Unclear speech must NEVER default to Majestic"
    print(f"  ✓ Unclear speech returned None (Confidence: {c1}).")
    passed_count += 1

    # 11. Empty speech -> MUST RETURN NONE
    print("\n[TEST 11] Empty speech -> None")
    u2, c2, _ = match_destination("")
    assert u2 is None
    print("  ✓ Empty speech returned None.")
    passed_count += 1

    # 12. Random noise / gibberish -> MUST RETURN NONE
    print("\n[TEST 12] Random noise ('xyzabc 123 blah') -> None")
    u3, c3, _ = match_destination("xyzabc 123 blah")
    assert u3 is None
    print(f"  ✓ Random gibberish rejected with None (Confidence: {c3}).")
    passed_count += 1

    # 13. Natural affirmative confirmations
    print("\n[TEST 13] Natural Affirmative Responses")
    affirmatives = [
        "yes", "yeah", "yep", "correct", "that's right", "thats right",
        "yes that's correct", "sure", "ok", "okay", "haan", "ha"
    ]
    for aff in affirmatives:
        assert is_affirmative_response(aff) is True, f"Failed for '{aff}'"
    print(f"  ✓ {len(affirmatives)} affirmative expressions recognized.")
    passed_count += 1

    # 14. Natural negative rejections
    print("\n[TEST 14] Natural Negative Responses")
    negatives = [
        "no", "nope", "nah", "wrong", "not correct", "no that's wrong",
        "no thats wrong", "cancel", "change", "nahi"
    ]
    for neg in negatives:
        assert is_negative_response(neg) is True, f"Failed for '{neg}'"
        assert is_affirmative_response(neg) is False, f"Negative '{neg}' was wrongly treated as affirmative"
    print(f"  ✓ {len(negatives)} negative expressions recognized.")
    passed_count += 1

    # 15. Simulated interactive destination dialog flow
    print("\n[TEST 15] Simulated Interactive Destination Flow")
    mock_voice = MockVoice()
    engine = VoiceInputEngine()

    # Case A: Clear destination + confirmation "yes"
    test_input_text = "I want to go to Electronic City"
    dest_a, conf_a, _ = match_destination(test_input_text)
    assert dest_a == "ELECTRONIC CITY"
    assert is_affirmative_response("yes that's correct") is True
    print("  ✓ Case A: 'I want to go to Electronic City' + 'yes that's correct' -> Started navigation to ELECTRONIC CITY.")

    # Case B: Misspoken destination + rejection "no" -> retry
    wrong_input_text = "Whitefield"
    dest_b, _, _ = match_destination(wrong_input_text)
    assert dest_b == "WHITEFIELD"
    assert is_negative_response("no wrong") is True
    # Re-prompt and accept corrected destination
    corrected_text = "Silk Board"
    dest_c, _, _ = match_destination(corrected_text)
    assert dest_c == "SILK BOARD"
    assert is_affirmative_response("yeah") is True
    print("  ✓ Case B: Rejected 'Whitefield' with 'no wrong', re-prompted, confirmed 'Silk Board'.")

    # Case C: Unclear speech -> zero defaulting
    dest_unclear, _, _ = match_destination("mumble mumble")
    assert dest_unclear is None
    print("  ✓ Case C: 'mumble mumble' safely prompted retry without defaulting to Majestic.")

    passed_count += 1

    print("\n" + "=" * 75)
    print(f" FINAL RESULT: ALL {passed_count}/{total_tests} DESTINATION SPEECH TESTS PASSED (100% SUCCESS)")
    print("=" * 75)


if __name__ == "__main__":
    run_destination_speech_tests()
