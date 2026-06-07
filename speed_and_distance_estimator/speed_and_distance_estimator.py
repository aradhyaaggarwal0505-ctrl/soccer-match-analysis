import cv2
import numpy as np
from collections import defaultdict

from utils import get_foot_position, measure_distance

# Real-world constants
# Bbox height includes ~20% padding above head + below feet, so the
# effective reference is larger than actual player height.
PLAYER_HEIGHT_M   = 2.1    # calibrated bbox-effective height (metres)
MAX_SPEED_KMH     = 36.0   # hard cap
SMOOTHING_ALPHA   = 0.22   # lower = smoother, less noise
MIN_DISPLAY_KMH   = 0.8    # speeds below this treated as stationary (noise floor)


class SpeedAndDistanceEstimator:
    """
    Computes per-player speed (km/h) and cumulative distance (metres).

    Auto-calibration
    ----------------
    Instead of relying solely on the perspective-transformed positions
    (which require exact corner calibration), we estimate a
    pixels-per-metre scale from the median player bounding-box height
    across the first 60 frames.  This gives a reliable scale for any
    broadcast-camera angle without manual calibration.

    Speed is also smoothed per-player with an exponential moving average
    and hard-capped at MAX_SPEED_KMH.
    """

    def __init__(self, frame_window: int = 5, frame_rate: float = 24.0):
        self.frame_window   = frame_window
        self.frame_rate     = frame_rate
        self._px_per_metre  = None          # estimated at runtime
        self._smooth_speed  = defaultdict(float)   # {track_id: smoothed_speed}

    # ──────────────────────────────────────────────────────────────────────────
    # Scale auto-calibration
    # ──────────────────────────────────────────────────────────────────────────

    def _estimate_scale(self, tracks: dict):
        """
        Estimate pixels-per-metre from the median bbox height of players
        seen in the first 60 frames.
        """
        heights = []
        for frame_players in tracks["players"][:60]:
            for info in frame_players.values():
                bbox = info["bbox"]
                h = bbox[3] - bbox[1]
                if h > 20:          # ignore tiny/noisy boxes
                    heights.append(h)
        if heights:
            median_h_px = float(np.median(heights))
            self._px_per_metre = median_h_px / PLAYER_HEIGHT_M
        else:
            self._px_per_metre = 30.0   # fallback: ~30 px = 1 m

    # ──────────────────────────────────────────────────────────────────────────
    # Speed & distance calculation
    # ──────────────────────────────────────────────────────────────────────────

    def add_speed_and_distance_to_tracks(self, tracks: dict):
        self._estimate_scale(tracks)
        self._smooth_speed.clear()

        total_distance: dict = {}

        for obj, obj_tracks in tracks.items():
            if obj in ("ball", "referees"):
                continue

            n_frames = len(obj_tracks)

            for frame_num in range(0, n_frames, self.frame_window):
                last = min(frame_num + self.frame_window, n_frames - 1)

                for track_id in obj_tracks[frame_num]:
                    if track_id not in obj_tracks[last]:
                        continue

                    # Prefer pixel-based positions (position_adjusted) for
                    # scale correctness; fall back to transformed if missing.
                    start_px = obj_tracks[frame_num][track_id].get("position_adjusted")
                    end_px   = obj_tracks[last][track_id].get("position_adjusted")

                    if start_px is None or end_px is None:
                        start_px = obj_tracks[frame_num][track_id].get("position_transformed")
                        end_px   = obj_tracks[last][track_id].get("position_transformed")
                        use_transform = True
                    else:
                        use_transform = False

                    if start_px is None or end_px is None:
                        continue

                    dist_px = measure_distance(start_px, end_px)

                    # Convert to metres
                    if use_transform:
                        dist_m = dist_px          # already in metres (from transform)
                    else:
                        dist_m = dist_px / self._px_per_metre

                    elapsed = (last - frame_num) / self.frame_rate
                    if elapsed == 0:
                        continue

                    raw_speed_kmh = (dist_m / elapsed) * 3.6

                    # Smooth per-player
                    prev = self._smooth_speed[track_id]
                    if prev == 0:
                        smoothed = raw_speed_kmh
                    else:
                        smoothed = SMOOTHING_ALPHA * raw_speed_kmh + (1 - SMOOTHING_ALPHA) * prev
                    self._smooth_speed[track_id] = smoothed

                    # Hard cap + noise floor
                    speed_kmh = min(smoothed, MAX_SPEED_KMH)
                    if speed_kmh < MIN_DISPLAY_KMH:
                        speed_kmh = 0.0

                    total_distance.setdefault(obj, {}).setdefault(track_id, 0.0)
                    total_distance[obj][track_id] += dist_m

                    for f in range(frame_num, last):
                        if track_id not in tracks[obj][f]:
                            continue
                        tracks[obj][f][track_id]["speed"]    = speed_kmh
                        tracks[obj][f][track_id]["distance"] = total_distance[obj][track_id]

    # ──────────────────────────────────────────────────────────────────────────
    # Drawing
    # ──────────────────────────────────────────────────────────────────────────

    def draw_speed_and_distance(self, frames, tracks):
        output = []
        for frame_num, frame in enumerate(frames):
            for obj, obj_tracks in tracks.items():
                if obj in ("ball", "referees"):
                    continue
                for track_id, info in obj_tracks[frame_num].items():
                    speed = info.get("speed")
                    if speed is None:
                        continue

                    foot_x, foot_y = get_foot_position(info["bbox"])
                    label = f"{speed:.0f} km/h"
                    font  = cv2.FONT_HERSHEY_DUPLEX
                    scale = 0.38
                    thick = 1
                    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)

                    pad = 4
                    bx  = foot_x - tw // 2 - pad
                    by  = foot_y + 30
                    cv2.rectangle(frame,
                                  (bx, by),
                                  (bx + tw + pad * 2, by + th + pad * 2),
                                  (15, 15, 15), cv2.FILLED)
                    cv2.rectangle(frame,
                                  (bx, by),
                                  (bx + tw + pad * 2, by + th + pad * 2),
                                  (80, 80, 80), 1)
                    cv2.putText(frame, label,
                                (bx + pad, by + th + pad - 1),
                                font, scale, (220, 220, 220), thick, cv2.LINE_AA)
            output.append(frame)
        return output
