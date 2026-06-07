import cv2
import numpy as np


class ViewTransformer:
    """
    Converts pixel-space foot positions to real-world field coordinates (metres)
    using a perspective transform.

    The four pixel_vertices must be the four corners of a known rectangle on the
    pitch — e.g. a penalty box or the visible section of the centre circle.
    Measure the real-world width and length of that rectangle and set
    field_width / field_length accordingly.

    IMPORTANT: These values are tuned for the original 1920×1080 demo video.
    If you use a different video, update pixel_vertices to match the four
    corners of a real-world rectangle visible in your footage.

    How to calibrate for your own video:
      1. Open your video in any player and note the (x, y) pixel coordinates
         of four pitch-line intersections that form a rectangle.
      2. Measure (or look up) the real dimensions of that rectangle in metres.
      3. Update pixel_vertices and field_width / field_length below.
    """

    def __init__(
        self,
        pixel_vertices=None,
        field_width: float = 68.0,
        field_length: float = 23.32,
    ):
        # Default: corners calibrated for the demo 1920×1080 video
        if pixel_vertices is None:
            pixel_vertices = np.array(
                [[110, 1035], [265, 275], [910, 260], [1640, 950]],
                dtype=np.float32,
            )
        else:
            pixel_vertices = np.array(pixel_vertices, dtype=np.float32)

        target_vertices = np.array(
            [
                [0, field_width],
                [0, 0],
                [field_length, 0],
                [field_length, field_width],
            ],
            dtype=np.float32,
        )

        self.pixel_vertices = pixel_vertices
        self.M = cv2.getPerspectiveTransform(pixel_vertices, target_vertices)

    def transform_point(self, point):
        p = (int(point[0]), int(point[1]))
        inside = cv2.pointPolygonTest(self.pixel_vertices, p, False) >= 0
        if not inside:
            return None
        pt = np.array(point, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pt, self.M)
        return transformed.reshape(-1, 2)

    def add_transformed_position_to_tracks(self, tracks):
        for obj, obj_tracks in tracks.items():
            for frame_num, track in enumerate(obj_tracks):
                for track_id, info in track.items():
                    pos = np.array(info["position_adjusted"])
                    t = self.transform_point(pos)
                    if t is not None:
                        t = t.squeeze().tolist()
                    tracks[obj][frame_num][track_id]["position_transformed"] = t
