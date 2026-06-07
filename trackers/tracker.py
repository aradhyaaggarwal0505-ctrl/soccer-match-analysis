import os
import pickle

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from utils import get_bbox_width, get_center_of_bbox, get_foot_position

# Standard YOLOv8 COCO class IDs
PERSON_CLASS_ID = 0
SPORTS_BALL_CLASS_ID = 32

# Max fraction of frame area a valid player detection can occupy (filters crowd boxes)
MAX_PLAYER_AREA_FRACTION = 0.12
MIN_PLAYER_AREA = 400  # px²


class Tracker:
    """
    Detects and tracks players, referees, and ball using YOLOv8 + ByteTrack.

    Works with either:
      - A custom football model (classes: player, goalkeeper, referee, ball)
      - The standard YOLOv8 model (uses COCO person + sports-ball classes)
    """

    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        # Detect whether this is a football-specific model
        names = self.model.names
        self._custom_model = any(
            v.lower() in ("player", "goalkeeper", "referee", "ball")
            for v in names.values()
        )

    # ------------------------------------------------------------------
    # Ball position interpolation
    # ------------------------------------------------------------------

    def interpolate_ball_positions(self, ball_positions):
        positions = [x.get(1, {}).get("bbox", []) for x in ball_positions]
        df = pd.DataFrame(positions, columns=["x1", "y1", "x2", "y2"])
        df = df.interpolate()
        df = df.bfill()
        return [{1: {"bbox": x}} for x in df.to_numpy().tolist()]

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect_frames(self, frames):
        batch_size = 20
        detections = []
        for i in range(0, len(frames), batch_size):
            batch = self.model.predict(frames[i : i + batch_size], conf=0.1)
            detections += batch
        return detections

    # ------------------------------------------------------------------
    # Tracking
    # ------------------------------------------------------------------

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                return pickle.load(f)

        detections = self.detect_frames(frames)

        h, w = frames[0].shape[:2]
        frame_area = h * w

        tracks = {"players": [], "referees": [], "ball": []}

        for frame_num, detection in enumerate(detections):
            cls_name = detection.names  # id -> name
            cls_name_inv = {v.lower(): k for k, v in cls_name.items()}

            det_sv = sv.Detections.from_ultralytics(detection)

            if self._custom_model:
                # ---- Custom football model ----
                # Remap goalkeeper → player
                for idx, class_id in enumerate(det_sv.class_id):
                    if cls_name.get(class_id, "").lower() == "goalkeeper":
                        det_sv.class_id[idx] = cls_name_inv.get("player", class_id)

                det_with_tracks = self.tracker.update_with_detections(det_sv)

                tracks["players"].append({})
                tracks["referees"].append({})
                tracks["ball"].append({})

                for fd in det_with_tracks:
                    bbox = fd[0].tolist()
                    cls_id = fd[3]
                    track_id = fd[4]
                    name = cls_name.get(cls_id, "").lower()

                    if name == "player":
                        tracks["players"][frame_num][track_id] = {"bbox": bbox}
                    elif name == "referee":
                        tracks["referees"][frame_num][track_id] = {"bbox": bbox}

                for fd in det_sv:
                    bbox = fd[0].tolist()
                    cls_id = fd[3]
                    if cls_name.get(cls_id, "").lower() == "ball":
                        tracks["ball"][frame_num][1] = {"bbox": bbox}

            else:
                # ---- Standard YOLOv8 (COCO) ----
                # Filter detections by class: person or sports ball
                person_mask = det_sv.class_id == PERSON_CLASS_ID
                ball_mask = det_sv.class_id == SPORTS_BALL_CLASS_ID

                person_det = det_sv[person_mask]
                ball_det = det_sv[ball_mask]

                # Remove crowd / too-small boxes for persons
                # Also remove sideline staff: anyone whose foot (bbox bottom)
                # is in the top 10% or bottom 8% of the frame is likely a
                # manager/coach standing at the touchline, not a pitch player.
                if len(person_det) > 0:
                    bboxes = person_det.xyxy
                    areas  = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
                    feet_y = bboxes[:, 3]   # bottom of bbox = foot level
                    valid  = (
                        (areas >= MIN_PLAYER_AREA) &
                        (areas <= frame_area * MAX_PLAYER_AREA_FRACTION) &
                        (feet_y > h * 0.10) &   # not in top 10%
                        (feet_y < h * 0.92)      # not in bottom 8%
                    )
                    person_det = person_det[valid]

                person_tracked = self.tracker.update_with_detections(person_det)

                tracks["players"].append({})
                tracks["referees"].append({})
                tracks["ball"].append({})

                for fd in person_tracked:
                    bbox = fd[0].tolist()
                    track_id = fd[4]
                    # All persons treated as players; team assigner will sort colours
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}

                # Pick highest-confidence sports ball (if any)
                if len(ball_det) > 0:
                    best = int(np.argmax(ball_det.confidence))
                    tracks["ball"][frame_num][1] = {"bbox": ball_det.xyxy[best].tolist()}

        if stub_path:
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)

        return tracks

    # ------------------------------------------------------------------
    # Position helper
    # ------------------------------------------------------------------

    def add_position_to_tracks(self, tracks):
        for obj, obj_tracks in tracks.items():
            for frame_num, track in enumerate(obj_tracks):
                for track_id, info in track.items():
                    bbox = info["bbox"]
                    if obj == "ball":
                        position = get_center_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)
                    tracks[obj][frame_num][track_id]["position"] = position

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    # ── Aesthetic helpers ──────────────────────────────────────────────────

    @staticmethod
    def _brighten(color, factor=1.4):
        return tuple(min(255, int(c * factor)) for c in color)

    @staticmethod
    def _draw_rounded_rect(img, pt1, pt2, color, radius=8, filled=True):
        """Draw a filled rounded rectangle (pill shape)."""
        x1, y1 = pt1
        x2, y2 = pt2
        r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
        if filled:
            cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, cv2.FILLED)
            cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, cv2.FILLED)
            for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
                cv2.circle(img, (cx, cy), r, color, cv2.FILLED)
        else:
            cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, 1)
            cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, 1)
            for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
                cv2.circle(img, (cx, cy), r, color, 1)

    # ── Player / ball drawing ─���────────────────────────────────────────────

    def _draw_ellipse(self, frame, bbox, color, track_id=None, has_ball=False):
        y2      = int(bbox[3])
        x_c, _  = get_center_of_bbox(bbox)
        width   = get_bbox_width(bbox)
        bright  = self._brighten(color)

        # Subtle shadow ellipse
        cv2.ellipse(frame, (x_c + 2, y2 + 2),
                    (int(width * 0.55), int(0.22 * width)),
                    0, -45, 235, (0, 0, 0), 3, cv2.LINE_AA)

        # Main ellipse (two-tone: thick outer, thin inner bright)
        cv2.ellipse(frame, (x_c, y2),
                    (int(width * 0.55), int(0.22 * width)),
                    0, -45, 235, color, 3, cv2.LINE_AA)
        cv2.ellipse(frame, (x_c, y2),
                    (int(width * 0.55) - 2, int(0.22 * width) - 1),
                    0, -45, 235, bright, 1, cv2.LINE_AA)

        # Pill-shaped ID badge
        if track_id is not None:
            label  = str(track_id)
            font   = cv2.FONT_HERSHEY_DUPLEX
            scale  = 0.42
            thick  = 1
            (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
            pad    = 5
            bw, bh = tw + pad * 2, th + pad * 2
            bx     = x_c - bw // 2
            by     = y2 + 6

            # Badge background (team colour)
            self._draw_rounded_rect(frame, (bx, by), (bx + bw, by + bh), color, radius=5)
            # Bright top edge
            cv2.line(frame, (bx + 4, by + 1), (bx + bw - 4, by + 1),
                     bright, 1, cv2.LINE_AA)
            # Text
            cv2.putText(frame, label,
                        (bx + pad, by + bh - pad),
                        font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        return frame

    def _draw_speed_meter(self, frame, bbox, color, speed_kmh):
        """Thin speed bar pill directly below the player badge."""
        MAX_SPEED = 36.0
        fill  = max(0.0, min(1.0, speed_kmh / MAX_SPEED))
        x_c, _ = get_center_of_bbox(bbox)
        y2     = int(bbox[3])
        bar_w, bar_h = 36, 5
        bx = x_c - bar_w // 2
        by = y2 + 6 + 18 + 4   # just below the badge
        self._draw_rounded_rect(frame, (bx, by), (bx + bar_w, by + bar_h),
                                 (30, 30, 30), radius=2)
        fill_w = max(4, int(bar_w * fill))
        self._draw_rounded_rect(frame, (bx, by), (bx + fill_w, by + bar_h),
                                 self._brighten(color, 1.3), radius=2)
        return frame

    def _draw_ball_indicator(self, frame, bbox):
        """Pulsing diamond indicator above the ball."""
        x, y    = get_center_of_bbox(bbox)
        y_top   = int(bbox[1]) - 6
        size    = 8
        pts     = np.array([[x, y_top - size],
                             [x + size, y_top],
                             [x, y_top + size],
                             [x - size, y_top]], np.int32)
        # Shadow
        cv2.drawContours(frame, [pts + np.array([1, 1])], 0, (0, 0, 0), cv2.FILLED)
        # White diamond with yellow outline
        cv2.drawContours(frame, [pts], 0, (255, 255, 255), cv2.FILLED)
        cv2.drawContours(frame, [pts], 0, (0, 220, 255), 2, cv2.LINE_AA)
        return frame

    def _draw_has_ball_arc(self, frame, bbox, color):
        """Glowing arc above the player who possesses the ball."""
        x_c, _ = get_center_of_bbox(bbox)
        y_top  = int(bbox[1])
        bright = self._brighten(color)
        cv2.ellipse(frame, (x_c, y_top),
                    (18, 10), 0, 200, 340, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.ellipse(frame, (x_c, y_top),
                    (18, 10), 0, 200, 340, bright, 3, cv2.LINE_AA)
        return frame

    def _draw_ball_control(self, frame, frame_num, team_ball_control,
                            team_colors=None):
        """Sleek split possession bar at the bottom of the frame."""
        h, w   = frame.shape[:2]
        ctrl   = team_ball_control[: frame_num + 1]
        t1     = int(np.sum(ctrl == 1))
        t2     = int(np.sum(ctrl == 2))
        total  = (t1 + t2) or 1
        p1     = t1 / total
        p2     = t2 / total

        col1 = (team_colors or {}).get(1, (50, 120, 220))
        col2 = (team_colors or {}).get(2, (220, 80, 50))

        # Bar geometry
        bar_h   = 28
        bar_w   = 420
        bar_x   = w // 2 - bar_w // 2
        bar_y   = h - bar_h - 18
        split   = bar_x + int(bar_w * p1)

        # Frosted panel behind bar
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (bar_x - 100, bar_y - 30),
                      (bar_x + bar_w + 100, bar_y + bar_h + 10),
                      (10, 10, 10), cv2.FILLED)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # Team 1 side
        self._draw_rounded_rect(frame, (bar_x, bar_y),
                                 (split, bar_y + bar_h), col1, radius=6)
        # Team 2 side
        self._draw_rounded_rect(frame, (split, bar_y),
                                 (bar_x + bar_w, bar_y + bar_h), col2, radius=6)

        # Bright inner highlight strip
        cv2.line(frame, (bar_x + 6, bar_y + 4), (bar_x + bar_w - 6, bar_y + 4),
                 (255, 255, 255), 1, cv2.LINE_AA)

        # Percentage labels inside bar
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 0.55, 1
        lbl1 = f"{p1*100:.0f}%"
        lbl2 = f"{p2*100:.0f}%"
        cv2.putText(frame, lbl1,
                    (bar_x + 10, bar_y + bar_h - 8),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        cv2.putText(frame, lbl2,
                    (bar_x + bar_w - 42, bar_y + bar_h - 8),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        # Team labels above bar
        cv2.putText(frame, "TEAM 1",
                    (bar_x, bar_y - 8),
                    font, 0.42, self._brighten(col1), 1, cv2.LINE_AA)
        cv2.putText(frame, "TEAM 2",
                    (bar_x + bar_w - 54, bar_y - 8),
                    font, 0.42, self._brighten(col2), 1, cv2.LINE_AA)

        # Centre dot divider
        cv2.circle(frame, (w // 2, bar_y + bar_h // 2), 4, (255, 255, 255), cv2.FILLED)

        return frame

    def _draw_referee_label(self, frame, bbox):
        """Distinct yellow badge labelled REF for referees."""
        x_c, _ = get_center_of_bbox(bbox)
        y2     = int(bbox[3])
        label  = "REF"
        font   = cv2.FONT_HERSHEY_DUPLEX
        scale  = 0.38
        thick  = 1
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        pad    = 4
        bw, bh = tw + pad * 2, th + pad * 2
        bx     = x_c - bw // 2
        by     = y2 + 6
        ref_col = (20, 180, 240)   # amber-yellow
        self._draw_rounded_rect(frame, (bx, by), (bx + bw, by + bh), ref_col, radius=4)
        cv2.putText(frame, label, (bx + pad, by + bh - pad),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control,
                          team_colors=None):
        output = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            for track_id, player in tracks["players"][frame_num].items():
                color    = player.get("team_color", (50, 120, 220))
                has_ball = player.get("has_ball", False)
                speed    = player.get("speed")
                frame    = self._draw_ellipse(frame, player["bbox"], color,
                                              track_id, has_ball)
                if has_ball:
                    frame = self._draw_has_ball_arc(frame, player["bbox"], color)
                if speed is not None:
                    frame = self._draw_speed_meter(frame, player["bbox"], color, speed)
                # Speed text label
                if speed is not None:
                    foot_x, foot_y = get_foot_position(player["bbox"])
                    spd_label = f"{speed:.0f} km/h"
                    sfont, sscale, sthick = cv2.FONT_HERSHEY_DUPLEX, 0.36, 1
                    (sw, sh), _ = cv2.getTextSize(spd_label, sfont, sscale, sthick)
                    spad = 3
                    sx = foot_x - sw // 2 - spad
                    sy = foot_y + 38
                    cv2.rectangle(frame, (sx, sy), (sx + sw + spad * 2, sy + sh + spad * 2),
                                  (15, 15, 15), cv2.FILLED)
                    cv2.rectangle(frame, (sx, sy), (sx + sw + spad * 2, sy + sh + spad * 2),
                                  (70, 70, 70), 1)
                    cv2.putText(frame, spd_label, (sx + spad, sy + sh + spad - 1),
                                sfont, sscale, (210, 210, 210), sthick, cv2.LINE_AA)

            for _, referee in tracks["referees"][frame_num].items():
                frame = self._draw_ellipse(frame, referee["bbox"], (20, 180, 240))
                frame = self._draw_referee_label(frame, referee["bbox"])

            output.append(frame)
        return output
