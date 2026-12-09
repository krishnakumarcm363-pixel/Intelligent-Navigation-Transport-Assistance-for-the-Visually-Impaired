"""
=============================================================================
NAVIGATION & ASSISTIVE WALKING ENGINE
=============================================================================
Calculates:
1. Turn-by-turn walking guidance from live Phone GPS to the nearest BMTC bus stop.
2. Real OSRM Foot Routing with fallback to geodetic bearing and waypoint progression.
3. Proximity zones, spatial horizontal positioning, and obstacle radar metrics.
=============================================================================
"""

import math
import json
import urllib.request
import urllib.parse
from pathlib import Path

from modules.config.settings import (
    FAR_OBJECT_HEIGHT,
    WARNING_OBJECT_HEIGHT,
    CRITICAL_OBJECT_HEIGHT,
    BANGALORE_LOCATIONS,
    GPS_ARRIVAL_DISTANCE_METERS
)
from modules.location_service import (
    LocationService,
    haversine_distance
)
from modules.bmtc_db import get_bmtc_db


def estimate_distance_zone(bbox_height: int) -> str:
    """
    Categorizes the proximity of an obstacle based on its pixel height on camera.
    Returns: 'FAR' | 'WARNING' | 'CLOSE' | 'CRITICAL'
    """
    if bbox_height < FAR_OBJECT_HEIGHT:
        return "FAR"
    elif bbox_height < WARNING_OBJECT_HEIGHT:
        return "WARNING"
    elif bbox_height < CRITICAL_OBJECT_HEIGHT:
        return "CLOSE"
    else:
        return "CRITICAL"


def estimate_horizontal_position(bbox_center_x: int, frame_width: int) -> str:
    """
    Determines if an obstacle is on the left, center, or right of the user's path.
    Returns: 'LEFT' | 'AHEAD' | 'RIGHT'
    """
    third = frame_width / 3.0
    if bbox_center_x < third:
        return "LEFT"
    elif bbox_center_x > 2 * third:
        return "RIGHT"
    else:
        return "AHEAD"


def calculate_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculates initial compass bearing in degrees (0..360) from point 1 to point 2.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)
    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    bearing = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0
    return bearing


def bearing_to_direction(bearing: float) -> str:
    """Converts compass bearing degrees to natural direction string."""
    directions = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest", "north"]
    idx = int((bearing + 22.5) // 45)
    return directions[idx]


class WalkingNavigator:
    """
    Stage 1: Turn-by-Turn Walking Navigation from User Live GPS to Nearest Bus Stop.
    Supports real OSRM foot routing with fallback to geodetic bearing waypoints.
    """

    def __init__(
        self,
        start_location_name: str | None = None,
        start_lat: float | None = None,
        start_lon: float | None = None,
        target_bus_stop_name: str | None = None,
        target_lat: float | None = None,
        target_lon: float | None = None
    ):
        self.start_location_name = "Current Location"
        self.target_bus_stop_name = target_bus_stop_name or "Nearest Bus Stop"
        self.start_lat = start_lat
        self.start_lon = start_lon
        self.target_lat = target_lat
        self.target_lon = target_lon

        self.current_lat = start_lat
        self.current_lon = start_lon
        self.current_accuracy = 10.0
        self.live_distance_to_bus_stop = 0.0
        self.using_real_gps = False
        self.reached_bus_stop = False
        self.distance_walked = 0
        self.current_step_index = 0
        self.waypoints = []
        self.total_distance = 90
        self.consecutive_arrival_count = 0

        if start_lat is not None and start_lon is not None:
            self.set_route_from_coordinates(
                lat=start_lat,
                lon=start_lon,
                target_bus_stop_name=target_bus_stop_name,
                target_lat=target_lat,
                target_lon=target_lon
            )
        elif start_location_name:
            self.set_route_by_name(start_location_name)

    def set_route_by_name(self, start_location_name: str):
        """Configures walking route based on prototype location name."""
        key = start_location_name.upper().strip()
        loc_data = BANGALORE_LOCATIONS.get(key)
        if not loc_data:
            for k, data in BANGALORE_LOCATIONS.items():
                if key in k or k in key:
                    loc_data = data
                    break

        if not loc_data:
            first_key = list(BANGALORE_LOCATIONS.keys())[0]
            loc_data = BANGALORE_LOCATIONS[first_key]

        self.start_location_name = loc_data["name"]
        self.target_bus_stop_name = loc_data["bus_stop"]
        self.target_lat = loc_data.get("lat")
        self.target_lon = loc_data.get("lon")
        self.total_distance = loc_data.get("walk_distance_meters", 90)
        self.live_distance_to_bus_stop = float(self.total_distance)
        self.distance_walked = 0
        self.current_step_index = 0
        self.reached_bus_stop = False
        self.consecutive_arrival_count = 0

        # Generate default waypoints
        self._generate_geodetic_waypoints(self.total_distance, self.target_bus_stop_name)

    def set_route_from_coordinates(
        self,
        lat: float,
        lon: float,
        accuracy: float = 10.0,
        target_bus_stop_name: str | None = None,
        target_lat: float | None = None,
        target_lon: float | None = None
    ):
        """
        Configures walking route dynamically from real Phone GPS coordinates.
        Queries verified BMTC database for nearest bus stop.
        """
        self.current_lat = lat
        self.current_lon = lon
        self.current_accuracy = accuracy
        self.using_real_gps = True

        bmtc_db = get_bmtc_db()

        if target_bus_stop_name and target_lat is not None and target_lon is not None:
            self.target_bus_stop_name = target_bus_stop_name
            self.target_lat = target_lat
            self.target_lon = target_lon
            self.start_location_name = "Current Location"
        else:
            nearest_stops = bmtc_db.find_nearest_stops(lat, lon, limit=2)
            if nearest_stops:
                top_stop = nearest_stops[0]
                self.target_bus_stop_name = top_stop["name"]
                self.target_lat = top_stop["lat"]
                self.target_lon = top_stop["lon"]
                self.start_location_name = top_stop["name"].replace(" Bus Stop", "").replace(" Bus Station", "").replace(" TTMC", "").strip()
            else:
                loc_service = LocationService.get_instance()
                key, loc_data, dist = loc_service.find_nearest_location(lat, lon)
                if loc_data:
                    self.target_bus_stop_name = loc_data["bus_stop"]
                    self.target_lat = loc_data["lat"]
                    self.target_lon = loc_data["lon"]
                    self.start_location_name = loc_data["name"]
                else:
                    self.target_bus_stop_name = "Nearest Bus Stop"
                    self.target_lat = lat + 0.0008
                    self.target_lon = lon + 0.0008
                    self.start_location_name = "Current Location"

        geo_dist = haversine_distance(lat, lon, self.target_lat, self.target_lon)
        self.total_distance = max(15, int(geo_dist))
        self.live_distance_to_bus_stop = float(self.total_distance)
        self.distance_walked = 0
        self.current_step_index = 0
        self.consecutive_arrival_count = 0
        self.reached_bus_stop = (self.total_distance <= GPS_ARRIVAL_DISTANCE_METERS and accuracy <= 25.0)

        # 1. Try real OSRM foot routing first
        osrm_success = self._fetch_osrm_foot_route(lat, lon, self.target_lat, self.target_lon)

        # 2. Fallback to geodetic step instructions if OSRM unavailable
        if not osrm_success:
            self._generate_geodetic_waypoints(self.total_distance, self.target_bus_stop_name, lat, lon, self.target_lat, self.target_lon)

    def _fetch_osrm_foot_route(self, lat1: float, lon1: float, lat2: float, lon2: float) -> bool:
        """Attempts to fetch real foot routing steps from public OSRM foot router."""
        try:
            url = f"http://router.project-osrm.org/route/v1/foot/{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}?steps=true&overview=false"
            req = urllib.request.Request(url, headers={"User-Agent": "SmartNavigationAssistiveApp/2.0"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode())
                    routes = data.get("routes", [])
                    if routes:
                        legs = routes[0].get("legs", [])
                        if legs:
                            steps = legs[0].get("steps", [])
                            waypoints = []
                            for s in steps:
                                instr = s.get("maneuver", {}).get("instruction")
                                if not instr:
                                    m_type = s.get("maneuver", {}).get("type", "turn")
                                    m_mod = s.get("maneuver", {}).get("modifier", "")
                                    name = s.get("name", "")
                                    instr = f"{m_type.title()} {m_mod} onto {name}".strip() if name else f"Head {m_mod}".strip()

                                dist = max(10, int(s.get("distance", 20)))
                                waypoints.append({"instruction": instr, "step_distance": dist})

                            if waypoints:
                                self.waypoints = waypoints
                                return True
        except Exception:
            pass
        return False

    def _generate_geodetic_waypoints(
        self,
        total_dist: int,
        stop_name: str,
        lat1: float | None = None,
        lon1: float | None = None,
        lat2: float | None = None,
        lon2: float | None = None
    ):
        """Generates clear, step-by-step waypoint guidance based on compass bearing and distance."""
        dir_str = "ahead"
        if lat1 is not None and lon1 is not None and lat2 is not None and lon2 is not None:
            bearing = calculate_bearing(lat1, lon1, lat2, lon2)
            dir_str = bearing_to_direction(bearing)

        if total_dist <= 30:
            self.waypoints = [
                {"instruction": f"Start walking {dir_str} towards {stop_name}.", "step_distance": total_dist // 2},
                {"instruction": f"{stop_name} is right ahead.", "step_distance": total_dist // 2}
            ]
        elif total_dist <= 80:
            d1 = total_dist // 3
            d2 = total_dist // 3
            d3 = total_dist - d1 - d2
            self.waypoints = [
                {"instruction": f"Start walking {dir_str} towards {stop_name}.", "step_distance": d1},
                {"instruction": f"Continue straight along the pedestrian path for {d2} meters.", "step_distance": d2},
                {"instruction": f"{stop_name} is {d3} meters ahead.", "step_distance": d3}
            ]
        else:
            d_step = max(25, total_dist // 4)
            self.waypoints = [
                {"instruction": f"Start walking {dir_str} towards {stop_name}.", "step_distance": d_step},
                {"instruction": f"Continue straight for {d_step} meters.", "step_distance": d_step},
                {"instruction": f"Keep going straight along the road for {d_step} meters.", "step_distance": d_step},
                {"instruction": f"{stop_name} is approximately 20 meters ahead.", "step_distance": 20}
            ]

    def update_gps_position(self, lat: float, lon: float, accuracy: float = 10.0) -> tuple[str | None, bool]:
        """
        Updates live phone GPS position and calculates remaining distance and step progression.
        Returns tuple: (guidance_instruction_or_None, is_arrived: bool)
        """
        self.current_lat = lat
        self.current_lon = lon
        self.current_accuracy = accuracy
        self.using_real_gps = True

        if self.target_lat is not None and self.target_lon is not None:
            dist = haversine_distance(lat, lon, self.target_lat, self.target_lon)
            self.live_distance_to_bus_stop = dist

            # Check arrival threshold (within 15 meters with reliable GPS accuracy <= 25m)
            if dist <= GPS_ARRIVAL_DISTANCE_METERS and accuracy <= 25.0:
                self.consecutive_arrival_count += 1
                if self.consecutive_arrival_count >= 2 or dist <= 10.0:
                    self.reached_bus_stop = True
                    return f"You have reached {self.target_bus_stop_name}.", True
            else:
                self.consecutive_arrival_count = 0
                self.reached_bus_stop = False

            # Update step index based on distance progress
            if self.total_distance > 0 and self.waypoints:
                fraction_walked = max(0.0, min(1.0, 1.0 - (dist / self.total_distance)))
                target_step = int(fraction_walked * len(self.waypoints))
                if target_step > self.current_step_index and target_step < len(self.waypoints):
                    self.current_step_index = target_step
                    return self.waypoints[self.current_step_index].get("instruction"), False

        return None, self.reached_bus_stop

    @property
    def remaining_distance(self) -> int:
        if self.using_real_gps and self.live_distance_to_bus_stop > 0:
            return max(0, int(self.live_distance_to_bus_stop))
        return max(0, self.total_distance - self.distance_walked)

    def get_current_guidance(self) -> str:
        """Returns current turn-by-turn guidance text."""
        if self.reached_bus_stop:
            return f"You have reached {self.target_bus_stop_name}."

        if self.waypoints and self.current_step_index < len(self.waypoints):
            return self.waypoints[self.current_step_index].get("instruction", "Continue walking straight.")
        else:
            return f"Walk towards {self.target_bus_stop_name}."

    def advance_step(self) -> tuple[str, bool]:
        """
        Manual / simulated step advance for testing.
        Returns tuple: (next_instruction, is_arrived)
        """
        if self.reached_bus_stop:
            return f"You have reached {self.target_bus_stop_name}.", True

        if self.waypoints and self.current_step_index < len(self.waypoints):
            step = self.waypoints[self.current_step_index]
            step_dist = step.get("step_distance", 30)
            self.distance_walked += step_dist
            self.live_distance_to_bus_stop = max(0.0, self.live_distance_to_bus_stop - step_dist)
            self.current_step_index += 1

        if not self.waypoints or self.current_step_index >= len(self.waypoints) or self.remaining_distance <= GPS_ARRIVAL_DISTANCE_METERS:
            self.reached_bus_stop = True
            return f"You have reached {self.target_bus_stop_name}.", True

        next_instruction = self.waypoints[self.current_step_index].get("instruction", "Continue straight.")
        return next_instruction, False

    def reset(self):
        """Resets walking navigation progress."""
        self.current_step_index = 0
        self.distance_walked = 0
        self.live_distance_to_bus_stop = float(self.total_distance)
        self.reached_bus_stop = False
