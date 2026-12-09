"""
=============================================================================
BMTC VERIFIED DATA LAYER & SPATIAL ROUTE DATABASE
=============================================================================
Indexes 2,700+ real Bangalore bus stops (coordinates, routes) and 900+ verified
BMTC routes from the official/GTFS dataset.
Provides:
1. Fast spatial search for nearest and 2nd-nearest bus stops from live Phone GPS.
2. Dynamic multi-route search connecting boarding stop to destination stop.
3. Sequential stop extraction with GPS coordinates for on-bus tracking.
4. Robust alias and fuzzy matching for Bengaluru transit hubs.
=============================================================================
"""

import os
import sys
import csv
import json
import math
import pickle
import ast
import re
from pathlib import Path
from difflib import get_close_matches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "bmtc"
CACHE_FILE = DATA_DIR / "bmtc_cache.pkl"

# Major transit hub aliases for Bangalore
BANGALORE_TRANSIT_ALIASES = {
    "MAJESTIC": ["Kempegowda Bus Station", "Kempegowda Bus Station (Majestic)", "KBS", "Majestic Bus Stand", "Kempegowda"],
    "KEMPEGOWDA BUS STATION": ["Kempegowda Bus Station", "KBS", "Majestic", "Kempegowda Bus Station (Majestic)"],
    "AIRPORT": ["Kempegowda International Airport", "Airport Terminal", "KIA", "Airport Bus Bay", "Airport"],
    "HEBBAL": ["Hebbal", "Hebbal Bridge", "Hebbal Flyover", "Hebbal Bus Stand", "Hebbal TTMC"],
    "YESHWANTHPUR": ["Yeshwanthpur", "Yeshwanthpur TTMC", "Yeshawanthapura Circle", "Yeshwanthpur Railway Station", "Yeshawanthapura Bus Station"],
    "GORAGUNTEPALYA": ["Goraguntepalya", "Reliance Petrol Bunk Goraguntepalya", "Modern Food Goraguntepalya", "CS-Goraguntepalya"],
    "NELAMANGALA": ["Nelamangala", "Nelamangala Bus Station", "Nelamangala TB", "Nursery Nelamangala", "TB Nelamangala"],
    "SILK BOARD": ["Central Silk Board", "Silk Board", "Central Silk Board Metro Station", "Central Silk Board Bus Stop"],
    "ELECTRONIC CITY": ["Electronic City", "Electronic City Toll Gate", "Electronic City Wipro Gate", "Electronic City 1st Phase"],
    "WHITEFIELD": ["Whitefield", "Whitefield TTMC", "Whitefield Bus Station", "Hope Farm"],
    "BANASHANKARI": ["Banashankari", "Banashankari Bus Station", "Banashankari TTMC", "Banashankari Hunasemara"],
    "SHIVAJINAGAR": ["Shivajinagara Bus Station", "Shivajinagar", "Shivajinagara", "Shivajinagar Bus Stand"],
    "JAYANAGAR": ["Jayanagara Bus Station", "3rd Block Jayanagara", "4th Block Jayanagara", "Jayanagar 4th Block"],
    "KORAMANGALA": ["Koramangala Bus Station", "Koramangala Water Tank", "Sony World 100ft Road Koramangala", "Koramangala TTMC"],
    "MARATHAHALLI": ["Marathahalli", "Marathahalli Bridge", "Marathahalli Multipler", "Marathahalli Multiplex"],
    "TIN FACTORY": ["Tin Factory", "Kasturinagara (Tin Factory)", "Tin Factory Flyover"],
    "KR PURAM": ["KR Puram Railway Station", "KR Puram", "KR Puram Govt Hospital", "K R Puram"],
    "YELAHANKA": ["Yelahanka", "Yelahanka Old Town", "Yelahanka NES", "Yelahanka Satellite Town"],
    "KENGERI": ["Kengeri Bus Station", "Kengeri TTMC", "Kengeri Railway Station", "Kengeri Satellite Town"],
    "VIJAYANAGAR": ["Vijayanagara Bus Station", "Vijayanagara TTMC", "Vijayanagar"],
    "INDIRANAGAR": ["Indiranagara", "Indiranagar 100ft Road", "CMH Hospital Indiranagar", "Indiranagar Police Station"],
    "8TH MILE": ["8th Mile Dasarahalli", "8th Mile", "Dasarahalli 8th Mile", "8th Mile Dasarahalli Arrival"],
    "JALAHALLI CROSS": ["Jalahalli Cross", "Ayyappa Temple Jalahalli Cross", "Jalahalli"],
    "PEENYA": ["Peenya 2nd Stage", "SRS Peenya", "Peenya Metro Station", "Peenya Industry", "Peenya 1st Stage"]
}


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates geodetic distance in meters between two GPS coordinates."""
    R = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def normalize_string(text: str) -> str:
    """Removes non-alphanumeric punctuation and standardizes uppercase string."""
    if not text:
        return ""
    cleaned = text.upper().strip()
    cleaned = re.sub(r"[^A-Z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class BMTCDatabase:
    """
    In-memory spatial index and route graph for the complete BMTC network in Bangalore.
    """

    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.stops = {}           # stop_id -> dict(id, name, lat, lon, routes)
        self.stops_by_name = {}   # normalized_name -> list of stop_ids
        self.routes = {}          # route_id -> dict(name, full_name, stops, direction_id)
        self.routes_by_name = {}  # canonical_route_name -> list of route dicts
        self.loaded = False
        self.load()

    def load(self, force_reload: bool = False):
        """Loads and indexes the BMTC routes and stops datasets."""
        if self.loaded and not force_reload:
            return

        # 1. Try loading from binary cache for sub-second startup
        if CACHE_FILE.exists() and not force_reload:
            try:
                with open(CACHE_FILE, "rb") as f:
                    cache_data = pickle.load(f)
                    self.stops = cache_data["stops"]
                    self.stops_by_name = cache_data["stops_by_name"]
                    self.routes = cache_data["routes"]
                    self.routes_by_name = cache_data["routes_by_name"]
                    self.loaded = True
                    print(f"[BMTCDatabase] Loaded from cache: {len(self.stops)} stops, {len(self.routes)} route directions.")
                    return
            except Exception as e:
                print(f"[BMTCDatabase] Cache load note: {e}. Rebuilding from raw files...")

        # 2. Build from raw datasets
        stops_file = DATA_DIR / "stops.geojson"
        routes_file = DATA_DIR / "routes.csv"

        if not stops_file.exists() or not routes_file.exists():
            self._load_built_in_fallback()
            return

        print("[BMTCDatabase] Indexing BMTC stops and routes...")

        # Load stops from geojson
        try:
            with open(stops_file, "r", encoding="utf-8") as f:
                geojson_data = json.load(f)

            for feat in geojson_data.get("features", []):
                props = feat.get("properties", {})
                geom = feat.get("geometry", {})
                coords = geom.get("coordinates", [])
                if len(coords) >= 2:
                    lon, lat = float(coords[0]), float(coords[1])
                    stop_id = str(props.get("id", ""))
                    name = str(props.get("name", "")).strip()
                    route_list = props.get("route_list", [])
                    if isinstance(route_list, str):
                        try:
                            route_list = ast.literal_eval(route_list)
                        except Exception:
                            route_list = [route_list]

                    stop_data = {
                        "id": stop_id,
                        "name": name,
                        "lat": lat,
                        "lon": lon,
                        "routes": route_list
                    }
                    self.stops[stop_id] = stop_data

                    norm_name = normalize_string(name)
                    if norm_name not in self.stops_by_name:
                        self.stops_by_name[norm_name] = []
                    self.stops_by_name[norm_name].append(stop_id)
        except Exception as e:
            print(f"[BMTCDatabase] Error loading stops: {e}")

        # Load routes from routes.csv
        routes_seen = {}
        try:
            with open(routes_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    route_name = row.get("name", "").strip()
                    full_name = row.get("full_name", "").strip()
                    route_id = row.get("id", "").strip()
                    dir_id = int(row.get("direction_id", 0))
                    raw_stops = row.get("stop_list", "[]")

                    try:
                        stop_list = ast.literal_eval(raw_stops)
                    except Exception:
                        stop_list = []

                    route_data = {
                        "id": route_id,
                        "name": route_name,
                        "full_name": full_name,
                        "stops": stop_list,
                        "direction_id": dir_id
                    }
                    unique_key = f"{route_name}_{route_id}_{dir_id}"
                    self.routes[unique_key] = route_data

                    canon = self._canonical_route_key(route_name)
                    if canon not in self.routes_by_name:
                        self.routes_by_name[canon] = []
                    self.routes_by_name[canon].append(route_data)

                    # Track which directions exist for route_name
                    if route_name not in routes_seen:
                        routes_seen[route_name] = {}
                    routes_seen[route_name][dir_id] = route_data

            # Generate return direction if missing for bidirectional corridors
            for route_name, dirs in routes_seen.items():
                if 0 in dirs and 1 not in dirs:
                    r0 = dirs[0]
                    reversed_stops = r0["stops"][::-1]
                    parts = r0["full_name"].split(" → ")
                    rev_full_name = f"{parts[1]} → {parts[0]}" if len(parts) == 2 else f"Return of {r0['full_name']}"
                    rev_route = {
                        "id": f"{r0['id']}_rev",
                        "name": route_name,
                        "full_name": rev_full_name,
                        "stops": reversed_stops,
                        "direction_id": 1
                    }
                    unique_key = f"{route_name}_{r0['id']}_1"
                    self.routes[unique_key] = rev_route
                    canon = self._canonical_route_key(route_name)
                    self.routes_by_name[canon].append(rev_route)
        except Exception as e:
            print(f"[BMTCDatabase] Error loading routes: {e}")

        # Save binary cache for subsequent instant starts
        try:
            with open(CACHE_FILE, "wb") as f:
                pickle.dump({
                    "stops": self.stops,
                    "stops_by_name": self.stops_by_name,
                    "routes": self.routes,
                    "routes_by_name": self.routes_by_name
                }, f)
        except Exception as e:
            print(f"[BMTCDatabase] Cache save note: {e}")

        self.loaded = True
        print(f"[BMTCDatabase] Successfully indexed {len(self.stops)} stops and {len(self.routes)} route directions.")

    def _canonical_route_key(self, route_str: str) -> str:
        """Standardizes route keys (e.g. '258-A' -> '258A', '500-D' -> '500D', 'v-500d' -> '500D')."""
        if not route_str:
            return ""
        r = route_str.upper().replace(" ", "").replace("_", "")
        # Remove hyphens between numbers and letters (e.g. 258-A -> 258A)
        r = re.sub(r"^([0-9]{1,4})-([A-Z]{1,2})$", r"\1\2", r)
        return r

    def _load_built_in_fallback(self):
        """Fallback in case data directory files are missing."""
        print("[BMTCDatabase] Using built-in corridor fallback data.")
        self.stops = {
            "1": {"id": "1", "name": "Nelamangala Bus Station", "lat": 13.0998, "lon": 77.3941, "routes": ["258A", "258"]},
            "2": {"id": "2", "name": "8th Mile Dasarahalli", "lat": 13.0450, "lon": 77.5130, "routes": ["258A", "258", "250"]},
            "3": {"id": "3", "name": "Jalahalli Cross", "lat": 13.0390, "lon": 77.5190, "routes": ["258A", "258"]},
            "4": {"id": "4", "name": "Goraguntepalya", "lat": 13.0285, "lon": 77.5408, "routes": ["258A", "258", "500D"]},
            "5": {"id": "5", "name": "Yeshwanthpur TTMC", "lat": 13.0238, "lon": 77.5529, "routes": ["258A", "258", "401K"]},
            "6": {"id": "6", "name": "Malleshwaram", "lat": 13.0030, "lon": 77.5700, "routes": ["258A", "258"]},
            "7": {"id": "7", "name": "Kempegowda Bus Station", "lat": 12.9772, "lon": 77.5713, "routes": ["258A", "258", "335E", "365"]},
            "8": {"id": "8", "name": "Hebbal Flyover", "lat": 13.0382, "lon": 77.5975, "routes": ["500D", "500", "KIA-8"]},
            "9": {"id": "9", "name": "Central Silk Board", "lat": 12.9176, "lon": 77.6238, "routes": ["500D", "500", "KIA-8"]}
        }
        for s_id, data in self.stops.items():
            norm = normalize_string(data["name"])
            self.stops_by_name[norm] = [s_id]

        self.routes = {
            "258A_0": {
                "id": "258A",
                "name": "258A",
                "full_name": "Nelamangala → Kempegowda Bus Station",
                "stops": ["Nelamangala Bus Station", "8th Mile Dasarahalli", "Jalahalli Cross", "Goraguntepalya", "Yeshwanthpur TTMC", "Malleshwaram", "Kempegowda Bus Station"],
                "direction_id": 0
            },
            "258A_1": {
                "id": "258A_rev",
                "name": "258A",
                "full_name": "Kempegowda Bus Station → Nelamangala",
                "stops": ["Kempegowda Bus Station", "Malleshwaram", "Yeshwanthpur TTMC", "Goraguntepalya", "Jalahalli Cross", "8th Mile Dasarahalli", "Nelamangala Bus Station"],
                "direction_id": 1
            },
            "500D_0": {
                "id": "500D",
                "name": "500D",
                "full_name": "Hebbal → Central Silk Board",
                "stops": ["Hebbal Flyover", "Tin Factory", "Marathahalli", "Kadubeesanahalli", "Bellandur", "Central Silk Board"],
                "direction_id": 0
            }
        }
        for r_id, r_data in self.routes.items():
            canon = self._canonical_route_key(r_data["name"])
            if canon not in self.routes_by_name:
                self.routes_by_name[canon] = []
            self.routes_by_name[canon].append(r_data)

        self.loaded = True

    def find_nearest_stops(self, lat: float, lon: float, limit: int = 3, max_radius_meters: float = 8000.0) -> list[dict]:
        """
        Dynamically finds and ranks verified BMTC bus stops nearest to the given GPS coordinates.
        Returns a list of dicts: [{'id': ..., 'name': ..., 'lat': ..., 'lon': ..., 'distance': ..., 'routes': [...]}]
        """
        if not self.stops:
            return []

        ranked = []
        for stop_id, stop in self.stops.items():
            s_lat = stop.get("lat")
            s_lon = stop.get("lon")
            if s_lat is not None and s_lon is not None:
                dist = haversine_distance(lat, lon, s_lat, s_lon)
                if dist <= max_radius_meters:
                    ranked.append({
                        "id": stop_id,
                        "name": stop["name"],
                        "lat": s_lat,
                        "lon": s_lon,
                        "distance": dist,
                        "routes": list(stop.get("routes", []))
                    })

        ranked.sort(key=lambda x: x["distance"])

        # Deduplicate identical stop names if multiple platforms exist nearby
        unique_stops = []
        seen_names = set()
        for s in ranked:
            norm = normalize_string(s["name"])
            # Strip platform / terminal suffix for deduplication
            base_norm = re.sub(r"\s*(ARRIVAL|DEPARTURE|PLATFORM|TTMC|BUS STAND|BUS STOP|GATE).*", "", norm)
            if base_norm not in seen_names or len(unique_stops) < 2:
                seen_names.add(base_norm)
                unique_stops.append(s)
                if len(unique_stops) >= limit:
                    break

        return unique_stops

    def resolve_stop_by_query(self, query: str) -> list[dict]:
        """
        Matches a user's spoken or typed place query to verified BMTC stop records.
        """
        if not query:
            return []

        norm_query = normalize_string(query)
        matches = []

        # 1. Check transit aliases
        for alias_key, alias_list in BANGALORE_TRANSIT_ALIASES.items():
            if norm_query in alias_key or alias_key in norm_query:
                for a in alias_list:
                    norm_a = normalize_string(a)
                    if norm_a in self.stops_by_name:
                        for s_id in self.stops_by_name[norm_a]:
                            matches.append(self.stops[s_id])

        # 2. Check direct substring match on stop names
        if not matches:
            for norm_name, stop_ids in self.stops_by_name.items():
                if norm_query in norm_name or norm_name in norm_query:
                    for s_id in stop_ids:
                        matches.append(self.stops[s_id])
                        if len(matches) >= 5:
                            break

        # 3. Fuzzy close matches
        if not matches:
            all_names = list(self.stops_by_name.keys())
            close = get_close_matches(norm_query, all_names, n=3, cutoff=0.65)
            for c in close:
                for s_id in self.stops_by_name[c]:
                    matches.append(self.stops[s_id])

        # Deduplicate by stop ID
        unique = []
        seen_ids = set()
        for m in matches:
            if m["id"] not in seen_ids:
                seen_ids.add(m["id"])
                unique.append(m)
        return unique

    def find_valid_routes(self, boarding_location_query: str, destination_query: str) -> list[dict]:
        """
        Finds all verified BMTC bus routes serving the user from boarding stop to destination.
        STRICT RULE: Only returns routes where the boarding stop appears BEFORE the destination stop.
        """
        if not boarding_location_query or not destination_query:
            return []

        boarding_norm = normalize_string(boarding_location_query)
        dest_norm = normalize_string(destination_query)

        # Get potential alias terms for boarding and destination
        boarding_terms = [boarding_norm]
        dest_terms = [dest_norm]

        for k, aliases in BANGALORE_TRANSIT_ALIASES.items():
            if boarding_norm in k or k in boarding_norm:
                boarding_terms.extend([normalize_string(a) for a in aliases])
            if dest_norm in k or k in dest_norm:
                dest_terms.extend([normalize_string(a) for a in aliases])

        valid_routes = []
        seen_route_names = set()

        for route_key, route in self.routes.items():
            stop_list = route.get("stops", [])
            if not stop_list or len(stop_list) < 2:
                continue

            norm_stop_list = [normalize_string(s) for s in stop_list]

            # Find boarding index
            b_idx = -1
            for b_term in boarding_terms:
                for i, s_norm in enumerate(norm_stop_list):
                    if b_term in s_norm or s_norm in b_term:
                        b_idx = i
                        break
                if b_idx != -1:
                    break

            if b_idx == -1:
                continue

            # Find destination index
            d_idx = -1
            for d_term in dest_terms:
                for i, s_norm in enumerate(norm_stop_list):
                    if d_term in s_norm or s_norm in d_term:
                        d_idx = i
                        break
                if d_idx != -1:
                    break

            if d_idx == -1:
                continue

            # Directional verification: Boarding stop must be before destination stop!
            if b_idx < d_idx:
                r_name = route["name"]
                canon = self._canonical_route_key(r_name)
                if canon not in seen_route_names:
                    seen_route_names.add(canon)
                    valid_routes.append({
                        "route_id": r_name,
                        "canonical_name": canon,
                        "full_name": route.get("full_name", ""),
                        "boarding_stop": stop_list[b_idx],
                        "destination_stop": stop_list[d_idx],
                        "boarding_index": b_idx,
                        "destination_index": d_idx,
                        "stops_subsequence": stop_list[b_idx:d_idx + 1],
                        "stops_count": d_idx - b_idx + 1
                    })

        return valid_routes

    def is_route_valid_for_journey(self, detected_route_number: str, boarding_location_query: str, destination_query: str) -> tuple[bool, dict | None]:
        """
        Verifies if a specific detected OCR route number serves the user's journey.
        """
        valid_routes = self.find_valid_routes(boarding_location_query, destination_query)
        detected_canon = self._canonical_route_key(detected_route_number)

        for vr in valid_routes:
            if vr["canonical_name"] == detected_canon or detected_canon in vr["canonical_name"] or vr["canonical_name"] in detected_canon:
                return True, vr

        # Secondary check: if route contains target destination in its verified sequence
        route_instances = self.routes_by_name.get(detected_canon, [])
        dest_norm = normalize_string(destination_query)
        for r in route_instances:
            stop_list = r.get("stops", [])
            for s in stop_list:
                s_norm = normalize_string(s)
                if dest_norm in s_norm or s_norm in dest_norm:
                    return True, {
                        "route_id": r["name"],
                        "canonical_name": detected_canon,
                        "full_name": r.get("full_name", ""),
                        "boarding_stop": boarding_location_query,
                        "destination_stop": destination_query,
                        "stops_subsequence": stop_list,
                        "stops_count": len(stop_list)
                    }

        return False, None

    def get_stop_sequence_between(self, route_id: str, boarding_stop: str, destination_stop: str) -> list[dict]:
        """
        Returns the ordered list of stop objects (name, lat, lon) from boarding stop to destination.
        """
        canon = self._canonical_route_key(route_id)
        route_instances = self.routes_by_name.get(canon, [])
        if not route_instances:
            # Fallback direct sequence
            return [
                {"name": boarding_stop, "lat": None, "lon": None},
                {"name": destination_stop, "lat": None, "lon": None}
            ]

        # Use the first route instance matching direction
        route = route_instances[0]
        stop_names = route.get("stops", [])
        norm_stop_names = [normalize_string(s) for s in stop_names]

        b_norm = normalize_string(boarding_stop)
        d_norm = normalize_string(destination_stop)

        b_idx = 0
        d_idx = len(stop_names) - 1

        for i, s in enumerate(norm_stop_names):
            if b_norm in s or s in b_norm:
                b_idx = i
                break

        for i, s in enumerate(norm_stop_names):
            if d_norm in s or s in d_norm:
                d_idx = i
                break

        if b_idx <= d_idx:
            sliced_names = stop_names[b_idx:d_idx + 1]
        else:
            sliced_names = stop_names[d_idx:b_idx + 1][::-1]

        # Attach coordinates
        stops_with_coords = []
        for name in sliced_names:
            norm = normalize_string(name)
            stop_ids = self.stops_by_name.get(norm, [])
            lat, lon = None, None
            if stop_ids:
                stop_obj = self.stops.get(stop_ids[0])
                if stop_obj:
                    lat, lon = stop_obj.get("lat"), stop_obj.get("lon")

            stops_with_coords.append({
                "name": name,
                "lat": lat,
                "lon": lon
            })

        return stops_with_coords


# Global singleton instance
_bmtc_db_instance = None


def get_bmtc_db() -> BMTCDatabase:
    global _bmtc_db_instance
    if _bmtc_db_instance is None:
        _bmtc_db_instance = BMTCDatabase.get_instance()
    return _bmtc_db_instance
