import os
import pickle

import cv2
import numpy as np

from utils import measure_distance, measure_xy_distance


class CameraMovementEstimator:
    """
    Estimates per-frame camera pan/tilt using Lucas-Kanade optical flow
    on feature points found in the left and right margins of the frame
    (areas that typically show stable pitch markings rather than players).
    """

    def __init__(self, first_frame):
        self.min_distance = 5

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Feature mask: left and right strips (avoid player-heavy centre)
        mask = np.zeros_like(gray)
        mask[:, : max(1, w // 16)] = 1
        mask[:, w - max(1, w // 10) :] = 1

        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=3,
            blockSize=7,
            mask=mask,
        )

    # ------------------------------------------------------------------

    def get_camera_movement(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                return pickle.load(f)

        movement = [[0.0, 0.0]] * len(frames)
        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.feature_params)

        for i in range(1, len(frames)):
            new_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)

            if old_features is None or len(old_features) == 0:
                old_features = cv2.goodFeaturesToTrack(new_gray, **self.feature_params)
                old_gray = new_gray.copy()
                continue

            new_features, status, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, new_gray, old_features, None, **self.lk_params
            )

            max_dist = 0.0
            cam_x, cam_y = 0.0, 0.0

            if new_features is not None and status is not None:
                for j, (nf, of) in enumerate(zip(new_features, old_features)):
                    if status[j][0] == 0:
                        continue
                    np_ = nf.ravel()
                    op_ = of.ravel()
                    d = measure_distance(np_, op_)
                    if d > max_dist:
                        max_dist = d
                        cam_x, cam_y = measure_xy_distance(op_, np_)

            if max_dist > self.min_distance:
                movement[i] = [cam_x, cam_y]
                old_features = cv2.goodFeaturesToTrack(new_gray, **self.feature_params)

            old_gray = new_gray.copy()

        if stub_path:
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, "wb") as f:
                pickle.dump(movement, f)

        return movement

    def add_adjust_positions_to_tracks(self, tracks, camera_movement_per_frame):
        for obj, obj_tracks in tracks.items():
            for frame_num, track in enumerate(obj_tracks):
                cam = camera_movement_per_frame[frame_num]
                for track_id, info in track.items():
                    pos = info["position"]
                    tracks[obj][frame_num][track_id]["position_adjusted"] = (
                        pos[0] - cam[0],
                        pos[1] - cam[1],
                    )

    def draw_camera_movement(self, frames, camera_movement_per_frame):
        output = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (500, 100), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            x_mv, y_mv = camera_movement_per_frame[frame_num]
            cv2.putText(frame, f"Camera X: {x_mv:.2f}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
            cv2.putText(frame, f"Camera Y: {y_mv:.2f}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
            output.append(frame)
        return output
