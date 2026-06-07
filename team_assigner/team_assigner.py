import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    """
    Assigns players to one of two teams using K-means clustering on jersey colour.

    Strategy:
      1. For each player bbox, crop the top half (torso area).
      2. K-means(k=2) on the pixels → find which cluster is the player vs background
         (background tends to appear at the image corners).
      3. Use the player cluster centre as the player's jersey colour.
      4. Global K-means(k=2) on all player colours → two team colours.
    """

    def __init__(self):
        self.team_color: dict = {}
        self.player_team_dict: dict = {}
        self.kmeans = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cluster_image(self, image):
        image_2d = image.reshape(-1, 3)
        km = KMeans(n_clusters=2, init="k-means++", n_init=1, random_state=0)
        km.fit(image_2d)
        return km

    def get_player_color(self, frame, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        crop = frame[y1:y2, x1:x2]
        top_half = crop[: crop.shape[0] // 2, :]
        if top_half.size == 0:
            return np.array([128.0, 128.0, 128.0])

        km = self._cluster_image(top_half)
        labels = km.labels_.reshape(top_half.shape[:2])

        # Corners are likely background
        corner_labels = [labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]
        bg_cluster = max(set(corner_labels), key=corner_labels.count)
        player_cluster = 1 - bg_cluster
        return km.cluster_centers_[player_cluster]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_team_color(self, frame, player_detections: dict):
        """Run once on the first frame to fit the global team-color model."""
        colors = []
        for _, info in player_detections.items():
            color = self.get_player_color(frame, info["bbox"])
            colors.append(color)

        if len(colors) < 2:
            # Not enough players to cluster — use defaults
            self.team_color[1] = np.array([255.0, 0.0, 0.0])
            self.team_color[2] = np.array([0.0, 0.0, 255.0])
            self.kmeans = None
            return

        km = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=0)
        km.fit(colors)
        self.kmeans = km
        self.team_color[1] = km.cluster_centers_[0]
        self.team_color[2] = km.cluster_centers_[1]

    def get_player_team(self, frame, player_bbox, player_id: int) -> int:
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        if self.kmeans is None:
            team = 1
        else:
            color = self.get_player_color(frame, player_bbox)
            team = int(self.kmeans.predict(color.reshape(1, -1))[0]) + 1

        self.player_team_dict[player_id] = team
        return team

    def is_referee(self, frame, player_bbox, threshold: float = 85.0) -> bool:
        """
        Returns True if the player's jersey colour is far from both team
        centroids. A lower threshold catches black-kit referees whose colour
        is dark but distinct from bright team colours.
        """
        if self.kmeans is None:
            return False
        color = self.get_player_color(frame, player_bbox)
        d1 = float(np.linalg.norm(color - self.team_color[1]))
        d2 = float(np.linalg.norm(color - self.team_color[2]))
        return (d1 > threshold) and (d2 > threshold)
