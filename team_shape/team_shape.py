"""
Team Shape (Convex Hull)
========================
Draws a semi-transparent filled polygon around each team's players on every
frame, giving an immediate visual sense of each team's formation / shape.
"""

import cv2
import numpy as np
from scipy.spatial import ConvexHull


class TeamShape:

    def __init__(self, alpha: float = 0.18, border_alpha: float = 0.7,
                 min_players: int = 4):
        """
        alpha        – fill transparency (0 = fully transparent, 1 = solid)
        border_alpha – border line opacity
        min_players  – minimum players needed to draw a convex hull
        """
        self.alpha        = alpha
        self.border_alpha = border_alpha
        self.min_players  = min_players

    def _hull_for_team(self, frame_players: dict, team_id: int):
        """Return (N, 2) int32 hull points for a given team, or None."""
        pts = []
        for info in frame_players.values():
            if info.get("team") == team_id:
                bbox = info["bbox"]
                # Use foot position (bottom-centre of bbox)
                cx = int((bbox[0] + bbox[2]) / 2)
                cy = int(bbox[3])
                pts.append([cx, cy])

        if len(pts) < self.min_players:
            return None

        pts_arr = np.array(pts, dtype=np.float32)
        if len(pts) < 4:
            return pts_arr.astype(np.int32)

        try:
            hull = ConvexHull(pts_arr)
            return pts_arr[hull.vertices].astype(np.int32)
        except Exception:
            return None

    def draw_frame(self, frame: np.ndarray,
                   frame_players: dict,
                   team_colors: dict) -> np.ndarray:
        """Draw hull polygons for both teams on a single frame."""
        for team_id in (1, 2):
            hull_pts = self._hull_for_team(frame_players, team_id)
            if hull_pts is None or len(hull_pts) < 3:
                continue

            color = team_colors.get(team_id, (100, 100, 255))

            # Filled semi-transparent hull
            overlay = frame.copy()
            cv2.fillPoly(overlay, [hull_pts], color)
            cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0, frame)

            # Crisp border line
            overlay2 = frame.copy()
            cv2.polylines(overlay2, [hull_pts], True, color, 2, cv2.LINE_AA)
            cv2.addWeighted(overlay2, self.border_alpha, frame,
                            1 - self.border_alpha, 0, frame)

        return frame

    def draw_frames(self, frames: list, tracks: dict,
                    team_colors: dict) -> list:
        output = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            frame_players = tracks["players"][frame_num] if frame_num < len(tracks["players"]) else {}
            frame = self.draw_frame(frame, frame_players, team_colors)
            output.append(frame)
        return output
