"""
StatsExporter
=============
Collects per-player and per-team match statistics and:
  1. Saves a CSV  → output_videos/match_stats.csv
  2. Renders a match-summary frame appended to the output video.

Stats tracked per player
------------------------
  team, frames_visible, frames_with_ball, max_speed_kmh,
  total_distance_m, avg_speed_kmh

Stats tracked per team
-----------------------
  possession_pct, total_passes, total_distance_m, avg_max_speed_kmh
"""

import csv
import os
from collections import defaultdict

import cv2
import numpy as np


class StatsExporter:

    def __init__(
        self,
        team_colors: dict = None,
        out_dir:     str  = "output_videos",
        resolution:  tuple = (1920, 1080),
    ):
        self.team_colors = team_colors or {1: (220, 80, 40), 2: (40, 220, 80)}
        self.out_dir     = out_dir
        self.res_w, self.res_h = resolution

    # ──────────────────────────────────────────────────────────────────────────

    def collect(self, tracks: dict, team_ball_control: np.ndarray,
                pass_summary: dict) -> dict:
        """
        Derive all per-player stats from tracks.
        Returns a dict structured as:
          { player_id: { team, frames_visible, frames_with_ball,
                         max_speed, total_distance, avg_speed } }
        """
        stats = defaultdict(lambda: {
            "team": None,
            "frames_visible": 0,
            "frames_with_ball": 0,
            "max_speed_kmh": 0.0,
            "total_distance_m": 0.0,
            "speed_samples": [],
        })

        for frame_players in tracks["players"]:
            for pid, info in frame_players.items():
                s = stats[pid]
                s["frames_visible"] += 1
                if s["team"] is None:
                    s["team"] = info.get("team")
                if info.get("has_ball"):
                    s["frames_with_ball"] += 1
                spd = info.get("speed")
                dst = info.get("distance")
                if spd is not None:
                    s["speed_samples"].append(spd)
                    s["max_speed_kmh"] = max(s["max_speed_kmh"], spd)
                if dst is not None:
                    s["total_distance_m"] = max(s["total_distance_m"], dst)

        for pid, s in stats.items():
            samples = s.pop("speed_samples")
            s["avg_speed_kmh"] = float(np.mean(samples)) if samples else 0.0

        # Team summaries
        t1_count = int(np.sum(team_ball_control == 1))
        t2_count = int(np.sum(team_ball_control == 2))
        total_ctrl = (t1_count + t2_count) or 1

        team_stats = {
            1: {
                "possession_pct": t1_count / total_ctrl * 100,
                "total_passes":   pass_summary.get("team1_passes", 0),
            },
            2: {
                "possession_pct": t2_count / total_ctrl * 100,
                "total_passes":   pass_summary.get("team2_passes", 0),
            },
        }
        for team_id in (1, 2):
            players_in_team = [s for s in stats.values() if s["team"] == team_id]
            team_stats[team_id]["total_distance_m"] = sum(
                p["total_distance_m"] for p in players_in_team
            )
            speeds = [p["max_speed_kmh"] for p in players_in_team if p["max_speed_kmh"] > 0]
            team_stats[team_id]["avg_max_speed_kmh"] = float(np.mean(speeds)) if speeds else 0.0

        return {"players": dict(stats), "teams": team_stats}

    # ──────────────────────────────────────────────────────────────────────────

    def save_csv(self, stats: dict) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        fpath = os.path.join(self.out_dir, "match_stats.csv")
        fields = [
            "player_id", "team", "frames_visible", "frames_with_ball",
            "max_speed_kmh", "avg_speed_kmh", "total_distance_m",
        ]
        with open(fpath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for pid, s in sorted(stats["players"].items()):
                w.writerow({
                    "player_id":         pid,
                    "team":              s["team"],
                    "frames_visible":    s["frames_visible"],
                    "frames_with_ball":  s["frames_with_ball"],
                    "max_speed_kmh":     f"{s['max_speed_kmh']:.2f}",
                    "avg_speed_kmh":     f"{s['avg_speed_kmh']:.2f}",
                    "total_distance_m":  f"{s['total_distance_m']:.1f}",
                })
        print(f"  Saved stats CSV: {fpath}")
        return fpath

    # ──────────────────────────────────────────────────────────────────────────

    def make_summary_frame(self, stats: dict, hold_seconds: float = 5.0,
                            fps: float = 24.0) -> list:
        """
        Build a dark-background summary scorecard frame.
        Returns a list (repeated hold_seconds × fps times) for appending.
        """
        W, H = self.res_w, self.res_h
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (18, 18, 28)   # dark navy background

        # ── Gradient-style header bar ─────────────────────────────────────
        for y in range(80):
            alpha = y / 80
            row_color = tuple(int(c * alpha) for c in (60, 60, 100))
            cv2.line(frame, (0, y), (W, y), row_color, 1)
        cv2.putText(frame, "MATCH SUMMARY", (W // 2 - 260, 55),
                    cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)

        # ── Team columns ──────────────────────────────────────────────────
        for t, cx in [(1, W // 4), (2, 3 * W // 4)]:
            ts   = stats["teams"][t]
            col  = self.team_colors.get(t, (200, 200, 200))
            col_light = tuple(min(255, int(c * 1.3)) for c in col)

            # Team badge circle
            cv2.circle(frame, (cx, 150), 50, col, -1)
            cv2.circle(frame, (cx, 150), 50, (255, 255, 255), 3)
            cv2.putText(frame, f"T{t}", (cx - 18, 162),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

            metrics = [
                ("Possession",   f"{ts['possession_pct']:.1f}%"),
                ("Passes",       str(ts["total_passes"])),
                ("Dist Covered", f"{ts['total_distance_m']:.0f} m"),
                ("Avg Top Speed",f"{ts['avg_max_speed_kmh']:.1f} km/h"),
            ]
            y_start = 250
            for label, value in metrics:
                cv2.putText(frame, label, (cx - 140, y_start),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA)
                cv2.putText(frame, value, (cx - 140, y_start + 36),
                            cv2.FONT_HERSHEY_DUPLEX, 1.1, col_light, 2, cv2.LINE_AA)
                y_start += 90

        # ── Divider ───────────────────────────────────────────────────────
        cv2.line(frame, (W // 2, 90), (W // 2, H - 40), (80, 80, 80), 1)

        # ── Top-3 players per team ────────────────────────────────────────
        y_top = 680
        cv2.putText(frame, "TOP PLAYERS BY DISTANCE", (W // 2 - 260, y_top),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
        y_top += 50
        cv2.line(frame, (80, y_top - 10), (W - 80, y_top - 10), (60, 60, 60), 1)

        for t in (1, 2):
            col = self.team_colors.get(t, (200, 200, 200))
            cx  = W // 4 if t == 1 else 3 * W // 4
            team_players = sorted(
                [(pid, s) for pid, s in stats["players"].items() if s["team"] == t],
                key=lambda x: x[1]["total_distance_m"],
                reverse=True,
            )[:3]
            yr = y_top
            for rank, (pid, s) in enumerate(team_players, 1):
                txt = (f"{rank}. Player #{pid}  —  "
                       f"{s['total_distance_m']:.0f}m  |  "
                       f"{s['max_speed_kmh']:.1f} km/h top")
                cv2.putText(frame, txt, (cx - 200, yr),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 1, cv2.LINE_AA)
                yr += 36

        n_hold = max(1, int(hold_seconds * fps))
        return [frame.copy() for _ in range(n_hold)]
