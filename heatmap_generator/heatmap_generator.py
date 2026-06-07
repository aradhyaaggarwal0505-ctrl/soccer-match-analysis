"""
HeatmapGenerator
================
Generates per-team (and combined) positional heatmaps from the
perspective-transformed player positions.

Outputs
-------
  • output_videos/heatmap_team1.png
  • output_videos/heatmap_team2.png
  • output_videos/heatmap_combined.png
  • A BGR numpy array (same resolution as the video) suitable for appending
    as summary frames at the end of the output video.
"""

import os
import cv2
import numpy as np


class HeatmapGenerator:

    def __init__(
        self,
        field_length: float = 23.32,
        field_width:  float = 68.0,
        team_colors:  dict  = None,
        out_dir:      str   = "output_videos",
        resolution:   tuple = (1920, 1080),   # (W, H) of output video frames
    ):
        self.field_length = field_length
        self.field_width  = field_width
        self.team_colors  = team_colors or {1: (220, 80, 40), 2: (40, 220, 80)}
        self.out_dir      = out_dir
        self.res_w, self.res_h = resolution

        # Accumulator grids: shape (grid_h, grid_w)
        self.grid_w = 200
        self.grid_h = int(self.grid_w * (field_width / field_length))
        self._grids = {1: np.zeros((self.grid_h, self.grid_w), dtype=np.float32),
                       2: np.zeros((self.grid_h, self.grid_w), dtype=np.float32)}

    # ──────────────────────────────────────────────────────────────────────────

    def accumulate(self, tracks: dict):
        """Sweep all frames and bin player positions into the grid."""
        for frame_players in tracks["players"]:
            for _, info in frame_players.items():
                pos  = info.get("position_transformed")
                team = info.get("team")
                if pos is None or team not in self._grids:
                    continue
                x, y = pos
                gx = int(np.clip(x / self.field_length * self.grid_w, 0, self.grid_w  - 1))
                gy = int(np.clip(y / self.field_width  * self.grid_h, 0, self.grid_h - 1))
                self._grids[team][gy, gx] += 1.0

    # ──────────────────────────────────────────────────────────────────────────

    def _grid_to_heatmap(self, grid: np.ndarray, color_map=cv2.COLORMAP_JET) -> np.ndarray:
        """Convert an accumulator grid to a colour heatmap image."""
        blurred = cv2.GaussianBlur(grid, (21, 21), 0)
        if blurred.max() > 0:
            normalised = (blurred / blurred.max() * 255).astype(np.uint8)
        else:
            normalised = blurred.astype(np.uint8)
        coloured = cv2.applyColorMap(normalised, color_map)
        return coloured

    def _make_pitch_overlay(self, img_w: int, img_h: int) -> np.ndarray:
        """Transparent pitch line overlay."""
        overlay = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        pad_x = int(img_w * 0.05)
        pad_y = int(img_h * 0.05)
        white = (255, 255, 255)
        # Boundary
        cv2.rectangle(overlay, (pad_x, pad_y), (img_w - pad_x, img_h - pad_y), white, 2)
        # Centre line
        cx = img_w // 2
        cv2.line(overlay, (cx, pad_y), (cx, img_h - pad_y), white, 1)
        # Centre circle
        r = int((9.15 / self.field_width) * (img_h - 2 * pad_y))
        cv2.circle(overlay, (cx, img_h // 2), r, white, 1)
        return overlay

    # ──────────────────────────────────────────────────────────────────────────

    def save(self) -> dict:
        """
        Save PNG heatmaps for each team + combined.
        Returns dict of saved file paths.
        """
        os.makedirs(self.out_dir, exist_ok=True)
        saved = {}

        cmaps = {1: cv2.COLORMAP_HOT, 2: cv2.COLORMAP_COOL}
        combined_grid = self._grids[1] + self._grids[2]

        targets = list(self._grids.items()) + [("combined", combined_grid)]
        for team, grid in targets:
            cmap  = cmaps.get(team, cv2.COLORMAP_JET)
            hmap  = self._grid_to_heatmap(grid, cmap)

            # Scale to a nice output size
            out_w, out_h = 900, int(900 * self.grid_h / self.grid_w)
            hmap_scaled = cv2.resize(hmap, (out_w, out_h))

            # Add pitch line overlay
            pitch = self._make_pitch_overlay(out_w, out_h)
            cv2.addWeighted(pitch, 0.6, hmap_scaled, 1.0, 0, hmap_scaled)

            label = f"Team {team}" if isinstance(team, int) else "Combined"
            cv2.putText(hmap_scaled, f"{label} Heatmap",
                        (20, 35), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

            fname = f"heatmap_{('team' + str(team)) if isinstance(team, int) else team}.png"
            fpath = os.path.join(self.out_dir, fname)
            cv2.imwrite(fpath, hmap_scaled)
            saved[team] = fpath
            print(f"  Saved heatmap: {fpath}")

        return saved

    # ──────────────────────────────────────────────────────────────────────────

    def make_summary_frames(self, hold_seconds: float = 4.0,
                             fps: float = 24.0) -> list:
        """
        Create a sequence of frames (at video resolution) showing the
        side-by-side team heatmaps.  Returned frames can be appended to
        the output video.
        """
        n_hold = max(1, int(hold_seconds * fps))
        frame_w, frame_h = self.res_w, self.res_h

        # Build side-by-side: [team1 | team2]
        half_w = frame_w // 2

        def team_panel(team, grid):
            cmap  = {1: cv2.COLORMAP_HOT, 2: cv2.COLORMAP_COOL}.get(team, cv2.COLORMAP_JET)
            hmap  = self._grid_to_heatmap(grid, cmap)
            panel = cv2.resize(hmap, (half_w, frame_h))
            pitch = self._make_pitch_overlay(half_w, frame_h)
            cv2.addWeighted(pitch, 0.5, panel, 1.0, 0, panel)
            label = f"Team {team} Heatmap"
            cv2.putText(panel, label, (20, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
            return panel

        p1 = team_panel(1, self._grids[1])
        p2 = team_panel(2, self._grids[2])
        combined = np.hstack([p1, p2])

        # Add dividing line
        cv2.line(combined, (half_w, 0), (half_w, frame_h), (200, 200, 200), 3)

        return [combined.copy() for _ in range(n_hold)]
