"""
=============================================================================
INTELLIGENT NON-DISTURBING OBSTACLE SAFETY TRACKER & RADAR
=============================================================================
Provides:
1. Multi-object tracking across frames with trajectory and speed estimation.
2. Intelligent Danger Level Escalation (FAR -> WARNING -> CLOSE -> CRITICAL).
3. Non-disturbing voice policy: suppresses repetitive alerts, only triggers on
   new obstacles in the user's path or safety escalations.
4. Voice environment query responder ("What's ahead?", "Where am I?").
=============================================================================
"""

import time
import math
from modules.config.settings import (
    FAR_OBJECT_HEIGHT,
    WARNING_OBJECT_HEIGHT,
    CRITICAL_OBJECT_HEIGHT,
    OBSTACLE_ALERT_COOLDOWN,
    OBSTACLE_DANGER_ESCALATION_COOLDOWN,
    IMPORTANT_OBJECTS,
    VOICE_PRIORITY_CRITICAL_SAFETY,
    VOICE_PRIORITY_NORMAL_OBSTACLE
)
from modules.navigation import estimate_distance_zone, estimate_horizontal_position


class TrackedObstacle:
    """Represents an active tracked obstacle across frames."""

    def __init__(self, track_id: int, class_name: str, bbox: tuple, conf: float, frame_width: int):
        self.track_id = track_id
        self.class_name = class_name
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.conf = conf
        self.frame_width = frame_width
        self.history = []  # list of (timestamp, bbox_height, center_x)
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.last_spoken_time = 0.0
        self.last_spoken_zone = "FAR"
        self.current_zone = "FAR"
        self.current_pos = "AHEAD"
        self.trajectory = "STATIONARY"  # 'APPROACHING' | 'STATIONARY' | 'RECEDING'
        self.update(bbox, conf, frame_width)

    def update(self, bbox: tuple, conf: float, frame_width: int):
        now = time.time()
        self.bbox = bbox
        self.conf = conf
        self.frame_width = frame_width
        self.last_seen = now

        x1, y1, x2, y2 = bbox
        h = y2 - y1
        cx = (x1 + x2) // 2

        self.current_zone = estimate_distance_zone(h)
        self.current_pos = estimate_horizontal_position(cx, frame_width)

        self.history.append((now, h, cx))
        if len(self.history) > 15:
            self.history.pop(0)

        # Estimate trajectory over recent history
        if len(self.history) >= 4:
            dt = self.history[-1][0] - self.history[0][0]
            dh = self.history[-1][1] - self.history[0][1]
            if dt > 0.15:
                rate = dh / dt
                if rate > 25:
                    self.trajectory = "APPROACHING"
                elif rate < -25:
                    self.trajectory = "RECEDING"
                else:
                    self.trajectory = "STATIONARY"


class ObstacleSafetyTracker:
    """
    Intelligent obstacle filtering engine ensuring visually impaired users receive
    critical safety alerts without annoying repetitive voice spam.
    """

    def __init__(self):
        self.active_tracks = {}  # track_id -> TrackedObstacle
        self.next_track_id = 1
        self.last_any_alert_time = 0.0
        self.alerts_muted = False

    def update(self, detected_boxes: list[tuple], frame_width: int) -> list[tuple]:
        """
        Updates tracking state with raw YOLO detections: [(class_name, conf, (x1,y1,x2,y2)), ...].
        Returns list of active tracked obstacles: [(class_name, zone, pos, bbox, conf, trajectory), ...]
        """
        now = time.time()
        updated_track_ids = set()

        for cls_name, conf, bbox in detected_boxes:
            if cls_name not in IMPORTANT_OBJECTS:
                continue

            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Find matching existing track (closest centroid)
            best_id = None
            min_dist = float('inf')

            for t_id, track in self.active_tracks.items():
                if track.class_name == cls_name:
                    tx1, ty1, tx2, ty2 = track.bbox
                    tcx, tcy = (tx1 + tx2) // 2, (ty1 + ty2) // 2
                    dist = math.hypot(cx - tcx, cy - tcy)
                    if dist < 80 and dist < min_dist:
                        min_dist = dist
                        best_id = t_id

            if best_id is not None:
                self.active_tracks[best_id].update(bbox, conf, frame_width)
                updated_track_ids.add(best_id)
            else:
                new_id = self.next_track_id
                self.next_track_id += 1
                self.active_tracks[new_id] = TrackedObstacle(new_id, cls_name, bbox, conf, frame_width)
                updated_track_ids.add(new_id)

        # Prune stale tracks older than 1.5 seconds
        stale_ids = [t_id for t_id, tr in self.active_tracks.items() if now - tr.last_seen > 1.5]
        for t_id in stale_ids:
            del self.active_tracks[t_id]

        output = []
        for t_id in updated_track_ids:
            tr = self.active_tracks[t_id]
            output.append((
                tr.class_name,
                tr.current_zone,
                tr.current_pos,
                tr.bbox,
                tr.conf,
                tr.trajectory
            ))

        return output

    def evaluate_voice_alerts(self, voice_engine) -> str | None:
        """
        Evaluates active tracked obstacles against the non-disturbing safety policy.
        Triggers prioritized speech only when necessary.
        """
        if self.alerts_muted or not voice_engine:
            return None

        now = time.time()
        zone_weights = {"CRITICAL": 3, "CLOSE": 2, "WARNING": 1, "FAR": 0}

        # Filter obstacles that warrant potential voice alerts
        urgent_tracks = [
            tr for tr in self.active_tracks.values()
            if tr.current_zone in ["WARNING", "CLOSE", "CRITICAL"]
        ]

        if not urgent_tracks:
            return None

        # Sort by danger priority
        urgent_tracks.sort(
            key=lambda tr: (
                zone_weights.get(tr.current_zone, 0),
                1 if tr.current_pos == "AHEAD" else 0,
                1 if tr.trajectory == "APPROACHING" else 0
            ),
            reverse=True
        )

        top_track = urgent_tracks[0]
        zone = top_track.current_zone
        pos = top_track.current_pos
        cls_name = top_track.class_name
        is_approaching = top_track.trajectory == "APPROACHING"

        # Check for danger escalation (e.g. was WARNING, now CLOSE or CRITICAL)
        zone_escalated = zone_weights.get(zone, 0) > zone_weights.get(top_track.last_spoken_zone, 0)
        cooldown = OBSTACLE_DANGER_ESCALATION_COOLDOWN if zone_escalated else OBSTACLE_ALERT_COOLDOWN

        if now - top_track.last_spoken_time < cooldown:
            return None

        # Global pacing cooldown (avoid back-to-back voice overlap)
        if now - self.last_any_alert_time < 2.5 and zone != "CRITICAL":
            return None

        # Distinguish high-speed / heavy vehicles from pedestrian / stationary obstacles
        is_vehicle = cls_name in ["car", "truck", "bus", "motorcycle"]

        # Suppress non-critical obstacle voice alerts if central navigation controller has suppressed them
        if getattr(voice_engine, "object_voice_suppressed", False):
            if not (is_vehicle and (zone == "CRITICAL" or is_approaching)):
                return None

        # Build concise assistive message
        if zone == "CRITICAL":
            if is_vehicle:
                if is_approaching:
                    msg = "Stop. Vehicle approaching."
                else:
                    msg = "Stop. Vehicle very close."
                voice_engine.speak_critical_safety(msg, cooldown_key=f"obs_crit_{cls_name}")
            else:
                # Non-vehicle obstacles (e.g. person, chair, bystander):
                if getattr(voice_engine, "object_voice_suppressed", False):
                    return None
                msg = f"{cls_name.title()} very close." if pos == "AHEAD" else f"{cls_name.title()} on your {pos.lower()}."
                voice_engine.speak_normal_obstacle(msg, cooldown_key=f"obs_{cls_name}", cooldown_duration=OBSTACLE_ALERT_COOLDOWN)

        elif zone == "CLOSE":
            if pos == "AHEAD":
                msg = f"{cls_name.title()} ahead."
            else:
                msg = f"{cls_name.title()} on your {pos.lower()}."
            voice_engine.speak_normal_obstacle(msg, cooldown_key=f"obs_{cls_name}", cooldown_duration=OBSTACLE_ALERT_COOLDOWN)

        elif zone == "WARNING" and (pos == "AHEAD" or is_approaching):
            msg = f"{cls_name.title()} ahead."
            voice_engine.speak_normal_obstacle(msg, cooldown_key=f"obs_{cls_name}", cooldown_duration=OBSTACLE_ALERT_COOLDOWN)
        else:
            return None

        top_track.last_spoken_time = now
        top_track.last_spoken_zone = zone
        self.last_any_alert_time = now
        return msg

    def get_environment_summary(self) -> str:
        """
        Generates a natural speech description of visible obstacles in response to user query:
        "What's ahead?" / "What objects are around me?"
        """
        if not self.active_tracks:
            return "The path ahead is clear. No obstacles detected."

        items = []
        for tr in self.active_tracks.values():
            if tr.current_zone == "CRITICAL":
                dist_str = "very close"
            elif tr.current_zone == "CLOSE":
                dist_str = "about 2 meters away"
            elif tr.current_zone == "WARNING":
                dist_str = "about 4 meters away"
            else:
                dist_str = "in the distance"

            pos_str = "ahead of you" if tr.current_pos == "AHEAD" else f"on your {tr.current_pos.lower()}"
            items.append(f"a {tr.class_name} {pos_str} {dist_str}")

        if len(items) == 1:
            return f"There is {items[0]}."
        elif len(items) == 2:
            return f"There is {items[0]}, and {items[1]}."
        else:
            return f"Detected {items[0]}, {items[1]}, and {len(items)-2} other objects."