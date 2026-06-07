"""
Player Trails
=============
Draws fading coloured motion trails behind each player (~2 seconds of history).
Uses a single overlay per frame so performance is fast regardless of player count.
"""

import cv2
import numpy as np
from collections import defaultdict, deque


class PlayerTrails:

    def __init__(self, history_seconds: float = 1.8, fps: float = 25.0,
                 max_width: int = 4, min_alpha: float = 0.04):
        self.max_frames = max(4, int(history_seconds * fps))
        self.max_width  = max_width
        self.min_alpha  = min_alpha
        self._history: dict = defaultdict(lambda: deque(maxlen=self.max_frames))

    def _get_foot(self, bbox):
        return (int((bbox[0] + bbox[2]) / 2), int(bbox[3]))

    def draw_frame(self, frame: np.ndarray, frame_players: dict) -> np.ndarray:
        # Update history
        for track_id, info in frame_players.items():
            pt    = self._get_foot(info["bbox"])
            color = info.get("team_color", (180, 180, 180))
            self._history[track_id].append((pt, color))

        # Build one overlay, draw all segments on it, then blend once
        overlay = frame.copy()
        has_any = False

        for track_id, hist in self._history.items():
            pts_list = list(hist)
            n = len(pts_list)
            if n < 2:
                continue
            has_any = True
            for i in range(1, n):
                t = i / (n - 1)           # 0=oldest → 1=newest
                alpha     = self.min_alpha + (1.0 - self.min_alpha) * t
                thickness = max(1, int(self.max_width * t))
                pt_a, _       = pts_list[i - 1]
                pt_b, color_b = pts_list[i]
                # Scale colour by alpha so older segments are darker
                c = tuple(int(ch * alpha) for ch in color_b)
                cv2.line(overlay, pt_a, pt_b, c, thickness, cv2.LINE_AA)

        if has_any:
            # Single blend for all trails on this frame
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        return frame

    def draw_frames(self, frames: list, tracks: dict) -> list:
        self._history = defaultdict(lambda: deque(maxlen=self.max_frames))
        output = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            frame_players = (tracks["players"][frame_num]
                             if frame_num < len(tracks["players"]) else {})
            frame = self.draw_frame(frame, frame_players)
            output.append(frame)
        return output
