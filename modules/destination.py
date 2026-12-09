"""
=============================================================================
BMTC ROUTE & DESTINATION MATCHING MODULE
=============================================================================
Provides:
1. Exact OCR bus number parsing and normalization (e.g. '258A', '500D', 'KIA-8').
2. Multi-route matching against verified BMTC spatial route database.
3. Stop sequence extraction between boarding location and destination.
4. Voice announcement formatting for arrived and mismatch buses.
=============================================================================
"""

import re
from difflib import get_close_matches
from modules.config.settings import COMMON_DESTINATIONS, SPELL_OUT_DIGITS
from modules.bmtc_db import get_bmtc_db, normalize_string


def normalize_led_ocr_text(text: str) -> str:
    """
    Normalizes common dot-matrix LED OCR character confusions before parsing.
    Handles alphanumeric route numbers such as 253J, 253A, 500K, 401K, etc.
    """
    if not text:
        return ""
    t = text.upper().strip()
    # Normalize common letter-splitting / OCR artifacts when preceded by digits
    # e.g., '253]' or '253)' where J is read as bracket or paren
    t = re.sub(r"([0-9]{2,4})\s*[\]\)](?![A-Za-z0-9])", r"\1J", t)
    # e.g., '401|<' or '401|K' or '401IC' or '401<' -> '401K'
    t = re.sub(r"([0-9]{2,4})\s*(\||I)?<", r"\1K", t)
    t = re.sub(r"([0-9]{2,4})\s*IC(?![A-Za-z0-9])", r"\1K", t)
    t = re.sub(r"([0-9]{2,4})\s*\|K(?![A-Za-z0-9])", r"\1K", t)
    # e.g., '253^' or '258^' -> '253A', '258A'
    t = re.sub(r"([0-9]{2,4})\s*\^", r"\1A", t)
    return t


def clean_text(text: str) -> str:
    """Removes non-alphanumeric punctuation and standardizes uppercase string."""
    if not text:
        return ""
    text = normalize_led_ocr_text(text)
    text = text.upper()
    for char in [" ", "_", ".", "/", "\\", ":", "|", ",", ";", "'", '"', "(", ")", "[", "]", "{", "}", "`", "~", "*", "^", "%"]:
        text = text.replace(char, "")
    text = re.sub(r"[^A-Z0-9-]", "", text)
    return text


def normalize_bus_number(text: str) -> tuple[str, str] | None:
    """
    Parses and standardizes BMTC Bus LED Route Numbers (and plates).
    Strictly reads genuine OCR characters without guessing or arbitrary character substitutions.
    Returns tuple: (detected_type, formatted_string) or None.
    """
    if not text:
        return None

    cleaned = clean_text(text)
    if not cleaned or len(cleaned) < 2:
        return None

    # Filter out common non-route header text
    for word in ["BUS", "VEHICLE", "INDIA", "TRANSPORT", "BMTC", "KSRTC", "BEST", "GOVT", "DEPOT", "CITY"]:
        cleaned = cleaned.replace(word, "")

    if not cleaned:
        return None

    # Strip accidental leading zeros from route numbers (e.g. 0258A -> 258A)
    if cleaned.startswith("0") and len(cleaned) > 2 and not re.match(r"^[A-Z]{2}", cleaned):
        cleaned = cleaned.lstrip("0")
        if not cleaned:
            return None

    # 1. Prefix Route Number: V-335E, KIA-8, MF-12, G-4, G-6, SBS-1, MKT-5, K-1, AS-1, C-1, D-25
    prefix_match = re.search(
        r"\b(KIA|MF|SBS|CHBS|MKT|V|G|K|C|AS|TR|D)[ -]?([0-9]{1,4})([A-Z]?)\b",
        cleaned
    )
    if prefix_match:
        prefix = prefix_match.group(1)
        num = prefix_match.group(2)
        suffix = prefix_match.group(3)
        formatted_route = f"{prefix}-{num}{suffix}".strip()
        return ("ROUTE", formatted_route)

    # 2. Standard Route Number with Letter Suffix: 258A, 500D, 335E, 201R, 365J, 401K, 215H, 10A, 6P
    suffix_match = re.search(
        r"\b([0-9]{1,4})[ -]?([A-Z]{1,2})\b",
        cleaned
    )
    if suffix_match:
        num = suffix_match.group(1)
        suffix = suffix_match.group(2)
        if len(num) > 1 and num.startswith("0"):
            num = num.lstrip("0") or "0"
        return ("ROUTE", f"{num}{suffix}")

    # 3. Pure Numeric Route Number: 258, 500, 201, 335, 365, 401, 24, 13, 6, 4
    num_match = re.search(
        r"^[ -]*([0-9]{1,4})[ -]*$",
        cleaned
    )
    if num_match:
        val = num_match.group(1)
        if len(val) > 1 and val.startswith("0"):
            val = val.lstrip("0") or "0"
        return ("ROUTE", val)

    # 4. Indian License Plate fallback: e.g., KA19F2789, KA01AB1234
    plate_match = re.search(
        r"([A-Z]{2})[ -]?([0-9]{1,2})[ -]?([A-Z]{1,3})[ -]?([0-9]{3,4})",
        cleaned
    )
    if plate_match:
        state = plate_match.group(1)
        rto = plate_match.group(2)
        series = plate_match.group(3)
        digits = plate_match.group(4)
        formatted_plate = f"{state}-{rto:0>2}-{series}-{digits}"
        return ("PLATE", formatted_plate)

    return None


def canonical_route_key(route_str: str) -> str:
    """Standardizes route keys (e.g. '258-A' -> '258A', '500-D' -> '500D', 'kia8' -> 'KIA-8')."""
    if not route_str:
        return ""
    r = route_str.upper().replace(" ", "").replace("_", "")
    r_no_hyphen = re.sub(r"^([0-9]{1,4})-([A-Z]{1,2})$", r"\1\2", r)
    return r_no_hyphen


def validate_route_in_bmtc_db(route_str: str) -> bool:
    """
    Validates whether a candidate route number exists in the verified BMTC database.
    Supports canonical names (e.g. 253J, 258A, 401K) and corridor prefixes (e.g. 253-J, 401-K).
    """
    if not route_str:
        return False
    bmtc_db = get_bmtc_db()
    canon = canonical_route_key(route_str)
    if canon in bmtc_db.routes_by_name:
        return True
    if route_str.upper() in bmtc_db.routes_by_name:
        return True
    canon_clean = canon.replace("-", "").replace("_", "")
    for r_name in bmtc_db.routes_by_name.keys():
        r_canon = canonical_route_key(r_name)
        if canon == r_canon:
            return True
        r_clean = r_canon.replace("-", "").replace("_", "")
        if r_clean == canon_clean or r_clean.startswith(canon_clean):
            return True
    return False


def check_route_destination_match(
    route_str: str,
    target_destination: str,
    boarding_location: str | None = None
) -> tuple[bool, dict | None]:
    """
    Checks whether the detected bus route serves the user's journey to target_destination.
    Queries the verified BMTC Database.
    Returns tuple: (is_match: bool, route_info: dict | None)
    """
    if not route_str or not target_destination:
        return False, None

    bmtc_db = get_bmtc_db()
    boarding_query = boarding_location or "Goraguntepalya"

    # Query BMTC Database for directional match
    is_valid, route_info = bmtc_db.is_route_valid_for_journey(route_str, boarding_query, target_destination)
    if is_valid:
        return True, route_info

    # Secondary fallback check: inspect stop sequence directly
    canon = canonical_route_key(route_str)
    route_instances = bmtc_db.routes_by_name.get(canon, [])
    dest_clean = normalize_string(target_destination)

    for r in route_instances:
        for s in r.get("stops", []):
            if dest_clean in normalize_string(s):
                return True, {
                    "route_id": r["name"],
                    "full_name": r.get("full_name", ""),
                    "destination": target_destination,
                    "stops": r.get("stops", [])
                }

    return False, None


def get_route_stops(route_str: str) -> list[str]:
    """Returns the ordered stop sequence for a given route from the BMTC database."""
    bmtc_db = get_bmtc_db()
    canon = canonical_route_key(route_str)
    route_instances = bmtc_db.routes_by_name.get(canon, [])
    if route_instances:
        return list(route_instances[0].get("stops", []))
    return []


def get_route_stops_between(route_str: str, boarding_location: str, destination: str) -> list[str]:
    """
    Returns the ordered sub-sequence of stops starting from boarding stop to destination.
    """
    bmtc_db = get_bmtc_db()
    stops_with_coords = bmtc_db.get_stop_sequence_between(route_str, boarding_location, destination)
    if stops_with_coords:
        return [s["name"] for s in stops_with_coords]
    return [boarding_location, destination]


def format_speech_text(
    num_type: str,
    number_str: str,
    destination: str | None = None,
    spell_digits: bool = False
) -> str:
    """
    Formats the detected bus LED number into exact, natural speech.
    """
    if not number_str:
        return ""

    if num_type == "PLATE":
        spaced_plate = " ".join(list(number_str.replace("-", " ")))
        spaced_plate = re.sub(r"\s+", " ", spaced_plate).strip()
        return f"Bus number {spaced_plate} detected."
    else:
        spoken_route = number_str.replace("-", " ")
        if spell_digits or SPELL_OUT_DIGITS:
            spoken_chars = " ".join([c for c in spoken_route if c != " "])
            spoken_route = spoken_chars

        if destination:
            return f"Bus number {spoken_route} towards {destination}."
        return f"Bus number {spoken_route} detected."


def extract_destination(text: str) -> str | None:
    """Identifies destination names from OCR text using exact & fuzzy matching."""
    if not text:
        return None

    upper_text = text.upper()

    for dest in COMMON_DESTINATIONS:
        if dest in upper_text:
            return dest

    words = re.findall(r"[A-Z]{4,}", upper_text)
    for word in words:
        matches = get_close_matches(word, COMMON_DESTINATIONS, n=1, cutoff=0.75)
        if matches:
            return matches[0]

    return None


def get_exact_voice_announcement(num_type: str, number_str: str, destination: str | None = None) -> str:
    """Returns exact announcement string for user voice output."""
    return format_speech_text(num_type, number_str, destination, spell_digits=False)



