"""
MinimapDrawer
=============
Renders a real-time tactical bird's-eye minimap in the bottom-right corner
of each frame showing:
  • A scaled pitch section with white markings
  • Team-coloured player dots with ID labels
  • Ball position (yellow dot)
  • Recent pass lines (fading over ~2 seconds)
"""

import cv2
import numpy as np


# ── Minimap layout constants ──────────────────────────────────────────────────
MAP_W = 380          # minimap width  (px)
MAP_H = 240          # minimap height (px)
PADDING = 18         # margin inside minimap panel
PANEL_ALPHA = 0.82   # background panel opacity
PLAYER_RADIUS = 7
BALL_RADIUS = 6
PASS_FADE_FRAMES = 48   # ~2 s at 24 fps

TEAM1_DEFAULT = (220, 80,  40)   # fallback blue
TEAM2_DEFAULT = (40,  220, 80)   # fallback green


class MinimapDrawer:
    """
    Parameters
    ----------
    field_length : float   real-world length of the transformed zone (metres)
    field_width  : float   real-world width  of the transformed zone (metres)
    team_colors  : dict    {1: (B,G,R), 2: (B,G,R)}
    """

    def __init__(
        self,
        field_length: float = 23.32,
        field_width: float  = 68.0,
        team_colors: dict   = None,
    ):
        self.field_length = field_length
        self.field_width  = field_width
        self.team_colors  = team_colors or {1: TEAM1_DEFAULT, 2: TEAM2_DEFAULT}

        # Inner drawing area (excludes padding)
        self.draw_w = MAP_W - 2 * PADDING
        self.draw_h = MAP_H - 2 * PADDING

        # Pre-render the static pitch background once
        self._pitch_bg = self._make_pitch_bg()

        # Pass trail buffer: list of (frame_num, from_pos, to_pos, team_id)
        self._pass_trails = []

    # ──────────────────────────────────────────────────────────────────────────
    # Coordinate helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _to_map(self, pos):
        """Convert real-world (x, y) metres → minimap pixel (px, py)."""
        x, y = pos
        px = int(PADDING + (x / self.field_length) * self.draw_w)
        py = int(PADDING + (y / self.field_width)  * self.draw_h)
        return px, py

    # ──────────────────────────────────────────────────────────────────────────
    # Pitch background
    # ──────────────────────────────────────────────────────────────────────────

    def _make_pitch_bg(self):
        bg = np.zeros((MAP_H, MAP_W, 3), dtype=np.uint8)
        # Green pitch
        cv2.rectangle(bg, (0, 0), (MAP_W, MAP_H), (30, 120, 30), -1)
        # Alternating green stripes
        stripe_w = self.draw_w // 8
        for i in range(8):
            x0 = PADDING + i * stripe_w
            x1 = x0 + stripe_w
            col = (35, 130, 35) if i % 2 == 0 else (25, 110, 25)
            cv2.rectangle(bg, (x0, PADDING), (x1, MAP_H - PADDING), col, -1)

        white = (255, 255, 255)
        lw = 1

        # Boundary
        cv2.rectangle(bg,
                      (PADDING, PADDING),
                      (MAP_W - PADDING, MAP_H - PADDING),
                      white, lw)

        # Centre line (vertical, at x = field_length/2)
        cx = PADDING + self.draw_w // 2
        cv2.line(bg, (cx, PADDING), (cx, MAP_H - PADDING), white, lw)

        # Centre circle (radius 9.15 m)
        r_px = int((9.15 / self.field_width) * self.draw_h)
        cy = PADDING + self.draw_h // 2
        cv2.circle(bg, (cx, cy), r_px, white, lw)
        cv2.circle(bg, (cx, cy), 2, white, -1)

        return bg

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def register_pass(self, frame_num: int, from_pos, to_pos, team_id: int):
        """Call from pass_detector to record a new pass for the trail."""
        self._pass_trails.append((frame_num, from_pos, to_pos, team_id))

    def draw(self, frame: np.ndarray, frame_num: int, player_tracks: dict,
             ball_tracks: dict) -> np.ndarray:
        """
        Composite the minimap onto `frame` in-place and return it.
        player_tracks : {track_id: {bbox, team, team_color, position_transformed, ...}}
        ball_tracks   : {1: {bbox, position_transformed, ...}}
        """
        h, w = frame.shape[:2]

        # ── Build minimap canvas ───────────────────────────────────────────
        mm = self._pitch_bg.copy()

        # Expire old pass trails
        self._pass_trails = [
            t for t in self._pass_trails
            if frame_num - t[0] < PASS_FADE_FRAMES
        ]

        # Draw fading pass lines
        for (fn, fp, tp, tid) in self._pass_trails:
            age   = frame_num - fn
            alpha = max(0.0, 1.0 - age / PASS_FADE_FRAMES)
            color = tuple(int(c * alpha) for c in self.team_colors.get(tid, (200, 200, 200)))
            if fp is not None and tp is not None:
                p1 = self._to_map(fp)
                p2 = self._to_map(tp)
                cv2.line(mm, p1, p2, color, 1, cv2.LINE_AA)
                cv2.circle(mm, p2, 3, color, -1)

        # Draw players
        for track_id, info in player_tracks.items():
            pos = info.get("position_transformed")
            if pos is None:
                continue
            team   = info.get("team", 1)
            color  = self.team_colors.get(team, (200, 200, 200))
            px, py = self._to_map(pos)
            if not (PADDING <= px < MAP_W - PADDING and PADDING <= py < MAP_H - PADDING):
                continue
            cv2.circle(mm, (px, py), PLAYER_RADIUS, color, -1)
            cv2.circle(mm, (px, py), PLAYER_RADIUS, (0, 0, 0), 1)
            cv2.putText(mm, str(track_id), (px - 4, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1)

        # Draw ball
        for _, binfo in ball_tracks.items():
            bpos = binfo.get("position_transformed")
            if bpos is None:
                continue
            bx, by = self._to_map(bpos)
            if PADDING <= bx < MAP_W - PADDING and PADDING <= by < MAP_H - PADDING:
                cv2.circle(mm, (bx, by), BALL_RADIUS, (0, 220, 255), -1)
                cv2.circle(mm, (bx, by), BALL_RADIUS, (0, 0, 0), 1)

        # Border
        cv2.rectangle(mm, (0, 0), (MAP_W - 1, MAP_H - 1), (200, 200, 200), 2)

        # ── Composite onto frame ───────────────────────────────────────────
        x0 = w - MAP_W - 12
        y0 = h - MAP_H - 12

        roi = frame[y0:y0 + MAP_H, x0:x0 + MAP_W]
        cv2.addWeighted(mm, PANEL_ALPHA, roi, 1 - PANEL_ALPHA, 0, roi)
        frame[y0:y0 + MAP_H, x0:x0 + MAP_W] = roi

        return frame

    def draw_frames(self, frames, tracks, ball_tracks_all) -> list:
        """Vectorised: draw minimap on every frame in the list."""
        output = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            players = tracks["players"][frame_num]
            ball    = tracks["ball"][frame_num]
            frame   = self.draw(frame, frame_num, players, ball)
            output.append(frame)
        return output
