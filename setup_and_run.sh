#!/bin/bash
# ============================================================
# Football Analysis System — Setup & Run
# ============================================================
# Usage:
#   chmod +x setup_and_run.sh
#   ./setup_and_run.sh path/to/your_video.mp4
#
# Or just:
#   ./setup_and_run.sh          (uses input_videos/clip.mp4 if present)
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

INPUT="${1:-input_videos/clip.mp4}"
OUTPUT="output_videos/output.mp4"

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   Football Analysis System — Setup       ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── 1. Python check ──────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Install from https://www.python.org/downloads/"
  exit 1
fi
PYTHON=$(command -v python3)
echo "Python: $($PYTHON --version)"

# ── 2. Virtual environment ───────────────────────────────────
if [ ! -d ".venv" ]; then
  echo ""
  echo "Creating virtual environment…"
  $PYTHON -m venv .venv
fi
source .venv/bin/activate
echo "Venv: $VIRTUAL_ENV"

# ── 3. Install dependencies ──────────────────────────────────
echo ""
echo "Installing dependencies (first run may take a few minutes)…"
pip install --quiet --upgrade pip
pip install --quiet ultralytics supervision scikit-learn pandas opencv-python

echo "Dependencies installed ✓"

# ── 4. Copy video if given as argument ───────────────────────
if [ -n "$1" ] && [ "$1" != "input_videos/clip.mp4" ]; then
  mkdir -p input_videos
  echo ""
  echo "Copying video → input_videos/clip.mp4"
  cp "$1" input_videos/clip.mp4
  INPUT="input_videos/clip.mp4"
fi

# ── 5. Check input exists ────────────────────────────────────
if [ ! -f "$INPUT" ]; then
  echo ""
  echo "ERROR: No input video found at '$INPUT'"
  echo "Usage: ./setup_and_run.sh /path/to/your_football_clip.mp4"
  exit 1
fi

# ── 6. Run ───────────────────────────────────────────────────
mkdir -p output_videos stubs
echo ""
echo "╔══════════════════════════════════════════╗"
echo "║   Running Analysis Pipeline              ║"
echo "╚══════════════════════════════════════════╝"
echo ""

python3 main.py --input "$INPUT" --output "$OUTPUT"

# ── 7. Open output ───────────────────────────────────────────
echo ""
echo "Opening output folder…"
open output_videos/ 2>/dev/null || xdg-open output_videos/ 2>/dev/null || echo "Output saved to: $SCRIPT_DIR/output_videos/"
