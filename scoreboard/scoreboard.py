"""
Scoreboard
==========
Broadcast-style scoreboard bar at the top of the frame showing:
  • Team colour chips + "TEAM 1 / TEAM 2" labels
  • Live possession % split
  • Match timer (frame number → MM:SS)
"""

import cv2
import numpy as np


class Scoreboard:

    def __init__(self, team_colors: dict = None, fps: float = 25.0,
                 team_names: tuple = ("TEAM 1", "TEAM 2")):
        self.team_colors = team_colors or {1: (50, 120, 220), 2: (220, 80, 50)}
        self.fps         = fps
        self.team_names  = team_names

    @staticmethod
    def _brighten(color, f=1.5):
        return tuple(min(255, int(c * f)) for c in color)

    def draw(self, frame: np.ndarray, frame_num: int,
             team_ball_control: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]

        # ── Dimensions ────────────────────────────────────────────────────
        bar_h  = 52
        bar_w  = 480
        bar_x  = w // 2 - bar_w // 2
        bar_y  = 12

        # ── Possession calc ───────────────────────────────────────────────
        ctrl  = team_ball_control[: frame_num + 1]
        t1    = int(np.sum(ctrl == 1))
        t2    = int(np.sum(ctrl == 2))
        total = (t1 + t2) or 1
        p1    = t1 / total
        p2    = t2 / total

        # ── Timer ─────────────────────────────────────────────────────────
        total_sec = int(frame_num / self.fps)
        mins, secs = divmod(total_sec, 60)
        timer_str = f"{mins:02d}:{secs:02d}"

        col1 = self.team_colors.get(1, (50, 120, 220))
        col2 = self.team_colors.get(2, (220, 80, 50))

        # ── Dark frosted backing panel ────────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (bar_x - 2, bar_y),
                      (bar_x + bar_w + 2, bar_y + bar_h),
                      (10, 10, 10), cv2.FILLED)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        # ── Team 1 colour chip (left) ─────────────────────────────────────
        chip_w, chip_h = 6, bar_h
        cv2.rectangle(frame,
                      (bar_x, bar_y),
                      (bar_x + chip_w, bar_y + chip_h),
                      col1, cv2.FILLED)

        # ── Team 2 colour chip (right) ────────────────────────────────────
        cv2.rectangle(frame,
                      (bar_x + bar_w - chip_w, bar_y),
                      (bar_x + bar_w, bar_y + chip_h),
                      col2, cv2.FILLED)

        font = cv2.FONT_HERSHEY_DUPLEX

        # ── Team 1 name + possession ──────────────────────────────────────
        name1 = self.team_names[0]
        cv2.putText(frame, name1,
                    (bar_x + chip_w + 10, bar_y + 22),
                    font, 0.52, self._brighten(col1), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{p1*100:.0f}%",
                    (bar_x + chip_w + 10, bar_y + 43),
                    font, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

        # ── Team 2 name + possession ──────────────────────────────────────
        name2 = self.team_names[1]
        (nw2, _), _ = cv2.getTextSize(name2, font, 0.52, 1)
        (pw2, _), _ = cv2.getTextSize(f"{p2*100:.0f}%", font, 0.52, 1)
        cv2.putText(frame, name2,
                    (bar_x + bar_w - chip_w - 10 - nw2, bar_y + 22),
                    font, 0.52, self._brighten(col2), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{p2*100:.0f}%",
                    (bar_x + bar_w - chip_w - 10 - pw2, bar_y + 43),
                    font, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

        # ── Centre timer ──────────────────────────────────────────────────
        (tw, th), _ = cv2.getTextSize(timer_str, font, 0.72, 2)
        cv2.putText(frame, timer_str,
                    (bar_x + bar_w // 2 - tw // 2, bar_y + bar_h // 2 + th // 2),
                    font, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        # ── Thin bottom border ────────────────────────────────────────────
        cv2.line(frame,
                 (bar_x, bar_y + bar_h),
                 (bar_x + bar_w, bar_y + bar_h),
                 (80, 80, 80), 1)

        return frame

    def draw_frames(self, frames: list, tracks: dict,
                    team_ball_control: np.ndarray) -> list:
        output = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            frame = self.draw(frame, frame_num, team_ball_control)
            output.append(frame)
        return output
