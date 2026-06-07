# Football Analysis System

A computer vision pipeline that analyses football match footage and overlays real-time tactical and performance data directly onto the video.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-green) ![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-orange)

---

## Features

- **Player & referee detection** — YOLOv8 + ByteTrack for multi-object tracking with crowd filtering. Referees are automatically identified by jersey colour and movement pattern and labelled separately.
- **Team assignment** — K-means clustering on jersey colours assigns every player to one of two teams automatically.
- **Speed & distance** — Per-player speed (km/h) and cumulative distance (metres) calculated from pixel movement with camera-motion compensation and smoothing. Displayed as a live bar + text label under each player.
- **Ball possession** — Nearest-player assignment determines who has the ball each frame, with a glowing arc indicator above the player in possession.
- **Pass detection** — Intra-team possession transitions are counted and visualised as a pass network diagram appended to the output video.
- **Heatmaps** — Per-team and combined positional heatmaps saved as PNG files.
- **Match stats export** — CSV with per-player speed, distance, and possession time. A summary scorecard is appended to the end of the output video.

---

## How it works

```
Input video
    │
    ├── YOLOv8 detection (persons + ball)
    ├── ByteTrack multi-object tracking
    ├── Camera movement estimation (Lucas-Kanade optical flow)
    ├── Team assignment (jersey K-means)
    ├── Referee detection (colour distance + movement variance)
    ├── Ball possession assignment
    ├── Speed & distance estimation (auto-calibrated px/metre scale)
    ├── Pass detection
    └── Annotated output video + heatmaps + pass network + stats CSV
```

---

## Setup

**Requirements:** Python 3.10+, macOS or Linux

```bash
git clone https://github.com/YOUR_USERNAME/football-analysis.git
cd football-analysis

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

```bash
source .venv/bin/activate
python main.py --input input_videos/clip.mp4
```

Output files are saved to `output_videos/`:
- `output.mp4` — annotated video
- `heatmap_team1.png`, `heatmap_team2.png`, `heatmap_combined.png`
- `pass_network.png`
- `match_stats.csv`

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | `input_videos/clip.mp4` | Path to input video |
| `--output` | `output_videos/output.mp4` | Path to output video |
| `--model` | `yolov8x.pt` | YOLO weights (auto-downloaded) |
| `--no-stubs` | off | Re-run YOLO instead of using cached detections |
| `--fps` | auto | Override frame rate for speed calculations |

### Using a football-specific model

For better detection accuracy, you can use a fine-tuned model:

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('keremberke/yolov8m-football-player-detection', 'best.pt', local_dir='models')
"
python main.py --input input_videos/clip.mp4 --model models/best.pt
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| ultralytics | YOLOv8 detection |
| supervision | ByteTrack tracking |
| opencv-python | Video I/O, drawing, optical flow |
| numpy | Numerical operations |
| pandas | Ball position interpolation |
| scikit-learn | K-means team colour clustering |
| scipy | Convex hull for team shape |

---

## Project structure

```
football-analysis/
├── main.py                          # Pipeline orchestrator
├── trackers/                        # YOLOv8 + ByteTrack + annotation drawing
├── team_assigner/                   # Jersey colour K-means
├── player_ball_assigner/            # Ball possession assignment
├── camera_movement_estimator/       # Lucas-Kanade optical flow
├── view_transformer/                # Perspective transform
├── speed_and_distance_estimator/    # Speed & distance calculation
├── pass_detector/                   # Pass detection + network diagram
├── heatmap_generator/               # Positional heatmaps
├── stats_exporter/                  # CSV export + summary frame
├── utils/                           # Shared helpers
├── input_videos/                    # Place input footage here
├── output_videos/                   # Output files saved here
└── stubs/                           # Cached YOLO detections (auto-generated)
```
