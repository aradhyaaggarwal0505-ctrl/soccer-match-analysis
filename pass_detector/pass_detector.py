"""
PassDetector
============
Detects intra-team passes by watching ball-possession transitions:
  - A pass occurs when the player holding the ball changes within the same team.
  - Records (passer_id, receiver_id, team, from_pos, to_pos, frame_num).
  - Builds a pass-network adjacency matrix per team.
  - Draws the pass network on a pitch diagram as a summary image.
"""

from collections import defaultdict
import cv2
import numpy as np


class PassDetector:

    def __init__(self, team_colors: dict = None):
        self.team_colors = team_colors or {
            1: (220, 80, 40),
            2: (40, 220, 80),
        }
        # List of detected passes
        self.passes: list = []
        # pass_network[team][passer_id][receiver_id] = count
        self.pass_network: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    # ──────────────────────────────────────────────────────────────────────────

    def detect_passes(self, tracks: dict) -> list:
        """
        Scan all frames and detect passes.
        Populates self.passes and self.pass_network.
        Returns self.passes.
        """
        players_all = tracks["players"]
        n_frames = len(players_all)

        prev_holder_id   = None
        prev_holder_team = None
        prev_holder_pos  = None

        for frame_num in range(n_frames):
            frame_players = players_all[frame_num]

            # Find who currently has the ball
            curr_holder_id   = None
            curr_holder_team = None
            curr_holder_pos  = None

            for pid, info in frame_players.items():
                if info.get("has_ball", False):
                    curr_holder_id   = pid
                    curr_holder_team = info.get("team")
                    curr_holder_pos  = info.get("position_transformed")
                    break

            # Detect pass: same team, different player, both positions known
            if (
                curr_holder_id   is not None and
                prev_holder_id   is not None and
                curr_holder_id   != prev_holder_id and
                curr_holder_team == prev_holder_team and
                prev_holder_pos  is not None and
                curr_holder_pos  is not None
            ):
                pass_event = {
                    "frame":       frame_num,
                    "team":        curr_holder_team,
                    "passer_id":   prev_holder_id,
                    "receiver_id": curr_holder_id,
                    "from_pos":    prev_holder_pos,
                    "to_pos":      curr_holder_pos,
                }
                self.passes.append(pass_event)
                self.pass_network[curr_holder_team][prev_holder_id][curr_holder_id] += 1

            # Update previous holder (only when someone holds it)
            if curr_holder_id is not None:
                prev_holder_id   = curr_holder_id
                prev_holder_team = curr_holder_team
                prev_holder_pos  = curr_holder_pos

        print(f"  PassDetector: {len(self.passes)} passes detected "
              f"(Team1={sum(1 for p in self.passes if p['team']==1)}, "
              f"Team2={sum(1 for p in self.passes if p['team']==2)})")
        return self.passes

    # ──────────────────────────────────────────────────────────────────────────

    def get_summary(self) -> dict:
        """Returns a dict of match pass statistics."""
        total = len(self.passes)
        by_team = defaultdict(int)
        for p in self.passes:
            by_team[p["team"]] += 1
        return {
            "total_passes":    total,
            "team1_passes":    by_team.get(1, 0),
            "team2_passes":    by_team.get(2, 0),
        }

    # ──────────────────────────────────────────────────────────────────────────

    def draw_pass_network(
        self,
        field_length: float = 23.32,
        field_width:  float = 68.0,
        img_w: int = 900,
        img_h: int = 580,
    ) -> np.ndarray:
        """
        Render the full pass-network diagram as a BGR image.
        Player nodes are placed at their average position on the pitch.
        Edge thickness = number of passes between the two players.
        """
        PAD = 50
        draw_w = img_w - 2 * PAD
        draw_h = img_h - 2 * PAD

        def to_px(pos):
            x, y = pos
            px = int(PAD + (x / field_length) * draw_w)
            py = int(PAD + (y / field_width)  * draw_h)
            return px, py

        # ── Background pitch ──────────────────────────────────────────────
        img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        cv2.rectangle(img, (0, 0), (img_w, img_h), (25, 90, 25), -1)
        white = (255, 255, 255)
        cv2.rectangle(img, (PAD, PAD), (img_w - PAD, img_h - PAD), white, 2)
        cx = PAD + draw_w // 2
        cy = PAD + draw_h // 2
        cv2.line(img, (cx, PAD), (cx, img_h - PAD), white, 1)
        r_px = int((9.15 / field_width) * draw_h)
        cv2.circle(img, (cx, cy), r_px, white, 1)
        cv2.circle(img, (cx, cy), 3, white, -1)

        # ── Collect average positions per player ──────────────────────────
        player_positions: dict = defaultdict(list)   # {(team, pid): [pos, ...]}
        for p in self.passes:
            player_positions[(p["team"], p["passer_id"])].append(p["from_pos"])
            player_positions[(p["team"], p["receiver_id"])].append(p["to_pos"])

        avg_pos = {}
        for key, positions in player_positions.items():
            xs = [p[0] for p in positions]
            ys = [p[1] for p in positions]
            avg_pos[key] = (np.mean(xs), np.mean(ys))

        # ── Draw edges ────────────────────────────────────────────────────
        for team, network in self.pass_network.items():
            color = self.team_colors.get(team, (200, 200, 200))
            for passer_id, receivers in network.items():
                pkey = (team, passer_id)
                if pkey not in avg_pos:
                    continue
                p1 = to_px(avg_pos[pkey])
                for recv_id, count in receivers.items():
                    rkey = (team, recv_id)
                    if rkey not in avg_pos:
                        continue
                    p2 = to_px(avg_pos[rkey])
                    thickness = min(count, 8)
                    alpha_color = tuple(int(c * 0.7) for c in color)
                    cv2.line(img, p1, p2, alpha_color, thickness, cv2.LINE_AA)

        # ── Draw nodes ────────────────────────────────────────────────────
        for (team, pid), pos in avg_pos.items():
            color  = self.team_colors.get(team, (200, 200, 200))
            px, py = to_px(pos)
            # Node size = total passes involving this player
            total_p = sum(
                self.pass_network[team].get(pid, {}).values()
            ) + sum(
                self.pass_network[team].get(other, {}).get(pid, 0)
                for other in self.pass_network[team]
            )
            radius = max(12, min(24, 10 + total_p))
            cv2.circle(img, (px, py), radius, color, -1)
            cv2.circle(img, (px, py), radius, (0, 0, 0), 2)
            cv2.putText(img, str(pid), (px - 7, py + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Legend ────────────────────────────────────────────────────────
        summary = self.get_summary()
        cv2.putText(img, "PASS NETWORK", (PAD, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(img,
                    f"Team 1: {summary['team1_passes']} passes   "
                    f"Team 2: {summary['team2_passes']} passes",
                    (PAD, img_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

        return img
