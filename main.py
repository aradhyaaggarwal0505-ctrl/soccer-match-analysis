"""
Football Analysis System
========================
A fully original football video analysis pipeline.

Features
--------
  • Player + ball tracking  (YOLOv8 + ByteTrack, crowd filtering)
  • Team assignment          (K-means on jersey colour)
  • Ball possession          (nearest-player assignment)
  • Camera movement          (Lucas-Kanade optical flow)
  • Speed & distance         (perspective-corrected, km/h + metres)
  • Real-time Minimap        (bird's-eye tactical overlay, bottom-right)
  • Pass detection           (intra-team possession transitions)
  • Heatmaps                 (per-team PNG + summary frames in output video)
  • Match stats export       (CSV + end-of-video scorecard)

Usage
-----
  python main.py --input input_videos/clip.mp4

Optional flags
--------------
  --model     YOLO weights  (default: yolov8x.pt, auto-downloaded)
              For better accuracy use a football-specific model, e.g.:
                python -c "
                  from huggingface_hub import hf_hub_download
                  hf_hub_download(
                    'keremberke/yolov8m-football-player-detection',
                    'best.pt', local_dir='models'
                  )"
                then: --model models/best.pt

  --output    Output path   (default: output_videos/output.mp4)
  --no-stubs  Disable detection caching (re-runs YOLO every time)
  --fps       Override video frame-rate for speed calc (default: auto-detect)

View-Transformer calibration
-----------------------------
For your own footage, edit view_transformer/view_transformer.py and set
pixel_vertices to four pitch-line corners forming a known rectangle,
then set field_width/field_length to match (metres).
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistanceEstimator
from pass_detector import PassDetector
from heatmap_generator import HeatmapGenerator
from stats_exporter import StatsExporter


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Football Analysis System")
    p.add_argument("--input",    default="input_videos/clip.mp4")
    p.add_argument("--output",   default="output_videos/output.mp4")
    p.add_argument("--model",    default="yolov8x.pt")
    p.add_argument("--no-stubs", action="store_true")
    p.add_argument("--fps",      type=float, default=None)
    return p.parse_args()


# ── Helpers ────────────────────────────────────────────────────────────────────

def detect_fps(video_path: str, fallback: float = 24.0) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else fallback


def section(title: str):
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    use_stubs = not args.no_stubs

    # ── 1. Read video ──────────────────────────────────────────────────────
    section("1 / 10  Loading video")
    print(f"  {args.input}")
    frames = read_video(args.input)
    if not frames:
        print("ERROR: No frames read — check the input path.")
        sys.exit(1)

    fps = args.fps or detect_fps(args.input)
    H, W = frames[0].shape[:2]
    print(f"  {len(frames)} frames  |  {W}×{H}  |  {fps:.1f} fps")

    # ── 2. Tracking ────────────────────────────────────────────────────────
    section("2 / 10  YOLO + ByteTrack detection")
    tracker = Tracker(args.model)
    tracks  = tracker.get_object_tracks(
        frames,
        read_from_stub=use_stubs,
        stub_path="stubs/track_stubs.pkl",
    )
    tracker.add_position_to_tracks(tracks)

    # ── 3. Camera movement ─────────────────────────────────────────────────
    section("3 / 10  Camera movement estimation")
    cam_est = CameraMovementEstimator(frames[0])
    cam_mv  = cam_est.get_camera_movement(
        frames,
        read_from_stub=use_stubs,
        stub_path="stubs/camera_movement_stub.pkl",
    )
    cam_est.add_adjust_positions_to_tracks(tracks, cam_mv)

    # ── 4. Perspective transform ───────────────────────────────────────────
    section("4 / 10  Perspective transform → real-world coordinates")
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)

    # ── 5. Ball interpolation ──────────────────────────────────────────────
    section("5 / 10  Ball position interpolation")
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # ── 6. Speed & distance ────────────────────────────────────────────────
    section("6 / 10  Speed & distance calculation")
    speed_est = SpeedAndDistanceEstimator(frame_rate=fps)
    speed_est.add_speed_and_distance_to_tracks(tracks)

    # ── 7. Team assignment ─────────────────────────────────────────────────
    section("7 / 10  Team assignment (jersey K-means)")
    team_assigner = TeamAssigner()
    for f_num, f_players in enumerate(tracks["players"]):
        if len(f_players) >= 4:
            team_assigner.assign_team_color(frames[f_num], f_players)
            break

    for frame_num, player_tracks in enumerate(tracks["players"]):
        for pid, info in player_tracks.items():
            team = team_assigner.get_player_team(frames[frame_num], info["bbox"], pid)
            tracks["players"][frame_num][pid]["team"]       = team
            tracks["players"][frame_num][pid]["team_color"] = tuple(
                int(c) for c in team_assigner.team_color[team]
            )

    team_colors = {
        1: tuple(int(c) for c in team_assigner.team_color[1]),
        2: tuple(int(c) for c in team_assigner.team_color[2]),
    }

    # Re-classify colour-outlier players as referees (majority vote)
    print("  Detecting referees by jersey colour…")
    from collections import Counter
    vote_counts   = Counter()   # pid -> frames flagged as colour-outlier
    appear_counts = Counter()   # pid -> total frames seen
    # Store centre-x positions to detect goalkeepers (stay in one horizontal zone)
    cx_positions: dict = {}
    sample_step = max(1, len(frames) // 60)

    for frame_num in range(0, len(frames), sample_step):
        for pid, info in tracks["players"][frame_num].items():
            appear_counts[pid] += 1
            if team_assigner.is_referee(frames[frame_num], info["bbox"]):
                vote_counts[pid] += 1
            bbox = info["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cx_positions.setdefault(pid, []).append(cx / W)  # normalise 0-1

    colour_outliers = {
        pid for pid, cnt in vote_counts.items()
        if appear_counts[pid] > 0 and cnt / appear_counts[pid] > 0.55
    }

    # Filter colour outliers down to actual referees using two checks:
    # 1. Must appear in at least 25% of total frames (referees are on pitch
    #    the whole match; managers/staff appear briefly)
    # 2. x-variance must be > 0.03 (goalkeepers barely move horizontally;
    #    even a ref who doesn't move much will exceed pure-GK variance)
    total_frames = len(frames)
    referee_ids = set()
    for pid in colour_outliers:
        positions    = cx_positions.get(pid, [])
        frame_count  = appear_counts.get(pid, 0)
        presence_pct = frame_count / max(1, total_frames // sample_step)
        x_std        = float(np.std(positions)) if positions else 0.0

        is_gk       = x_std < 0.04
        is_fleeting = presence_pct < 0.25   # barely visible → manager/staff

        if is_gk:
            print(f"  Player {pid} → GK (x_std={x_std:.3f}), keeping as player")
        elif is_fleeting:
            print(f"  Player {pid} → fleeting appearance ({presence_pct:.0%}), keeping as player")
        else:
            referee_ids.add(pid)
            print(f"  Player {pid} → REFEREE (x_std={x_std:.3f}, presence={presence_pct:.0%})")

    for frame_num in range(len(frames)):
        to_move = [pid for pid in tracks["players"][frame_num] if pid in referee_ids]
        for pid in to_move:
            data = tracks["players"][frame_num].pop(pid)
            tracks["referees"][frame_num][pid] = data
    print(f"  Referee IDs detected: {sorted(referee_ids)}")

    # ── 8. Ball possession ─────────────────────────────────────────────────
    section("8 / 10  Ball possession assignment")
    ball_assigner    = PlayerBallAssigner()
    team_ball_control = []
    for frame_num, player_track in enumerate(tracks["players"]):
        ball_data = tracks["ball"][frame_num]
        if not ball_data or 1 not in ball_data:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else 1)
            continue
        ball_bbox = ball_data[1]["bbox"]
        assigned  = ball_assigner.assign_ball_to_player(player_track, ball_bbox)
        if assigned != -1:
            tracks["players"][frame_num][assigned]["has_ball"] = True
            team_ball_control.append(tracks["players"][frame_num][assigned]["team"])
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else 1)
    team_ball_control = np.array(team_ball_control)

    # ── 9. Pass detection ──────────────────────────────────────────────────
    section("9 / 10  Pass detection")
    pass_detector = PassDetector(team_colors=team_colors)
    passes        = pass_detector.detect_passes(tracks)

    # ── 10. Draw all annotations ───────────────────────────────────────────
    section("10 / 10  Rendering output")

    # Base annotations (ellipses, badges, speed labels)
    print("  Drawing base annotations…")
    output_frames = tracker.draw_annotations(frames, tracks, team_ball_control,
                                              team_colors=team_colors)

    # Heatmaps
    print("  Generating heatmaps…")
    heatmap_gen = HeatmapGenerator(
        team_colors=team_colors,
        out_dir=os.path.dirname(args.output) or "output_videos",
        resolution=(W, H),
    )
    heatmap_gen.accumulate(tracks)
    heatmap_gen.save()
    heatmap_frames = heatmap_gen.make_summary_frames(fps=fps)

    # Pass network diagram (saved + appended as summary frame)
    print("  Rendering pass network…")
    pass_net_img = pass_detector.draw_pass_network()
    pass_net_img_resized = cv2.resize(pass_net_img, (W, H))
    n_hold_pass = max(1, int(4.0 * fps))
    pass_net_frames = [pass_net_img_resized.copy() for _ in range(n_hold_pass)]
    pn_path = os.path.join(os.path.dirname(args.output) or "output_videos", "pass_network.png")
    cv2.imwrite(pn_path, pass_net_img)
    print(f"  Saved pass network: {pn_path}")

    # Stats export
    print("  Exporting match stats…")
    stats_exp = StatsExporter(
        team_colors=team_colors,
        out_dir=os.path.dirname(args.output) or "output_videos",
        resolution=(W, H),
    )
    all_stats      = stats_exp.collect(tracks, team_ball_control, pass_detector.get_summary())
    stats_exp.save_csv(all_stats)
    summary_frames = stats_exp.make_summary_frame(all_stats, fps=fps)

    # Append summary sections: heatmaps → pass network → scorecard
    all_output = output_frames + heatmap_frames + pass_net_frames + summary_frames

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_video(all_output, args.output, fps=fps)

    section("Done ✓")
    print(f"  Output video  : {args.output}")
    print(f"  Heatmap PNGs  : {os.path.dirname(args.output) or 'output_videos'}/heatmap_*.png")
    print(f"  Pass network  : {pn_path}")
    print(f"  Stats CSV     : {os.path.dirname(args.output) or 'output_videos'}/match_stats.csv")
    print()


if __name__ == "__main__":
    main()
