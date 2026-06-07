from utils import get_center_of_bbox, measure_distance


class PlayerBallAssigner:
    """Assigns ball possession to the nearest player within max_distance pixels."""

    def __init__(self, max_distance: float = 70.0):
        self.max_distance = max_distance

    def assign_ball_to_player(self, players: dict, ball_bbox: list) -> int:
        """
        Returns the track_id of the player closest to the ball,
        or -1 if no player is within max_distance.
        """
        best_player = -1
        min_dist = float("inf")

        for player_id, player in players.items():
            bbox = player["bbox"]
            # Distance from each foot to ball centre
            dist_left = measure_distance((bbox[0], bbox[3]), get_center_of_bbox(ball_bbox))
            dist_right = measure_distance((bbox[2], bbox[3]), get_center_of_bbox(ball_bbox))
            dist = min(dist_left, dist_right)

            if dist < self.max_distance and dist < min_dist:
                min_dist = dist
                best_player = player_id

        return best_player
