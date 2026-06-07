import subprocess
import os
import cv2


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def save_video(output_video_frames, output_video_path, fps: float = 25.0):
    if not output_video_frames:
        return

    h, w = output_video_frames[0].shape[:2]

    # Write a lossless intermediate first, then re-encode with ffmpeg for quality
    tmp_path = output_video_path + "_tmp.mp4"

    # avc1 = H.264 on macOS (much higher quality than mp4v)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))

    if not out.isOpened():
        # fallback if avc1 not available
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))

    for frame in output_video_frames:
        out.write(frame)
    out.release()

    # Re-encode with ffmpeg for best quality + compatibility (if available)
    if _ffmpeg_available():
        try:
            subprocess.run([
                "ffmpeg", "-y",
                "-i", tmp_path,
                "-vcodec", "libx264",
                "-crf", "18",          # quality: 0=lossless, 51=worst; 18 is near-lossless
                "-preset", "fast",
                "-pix_fmt", "yuv420p",
                output_video_path
            ], check=True, capture_output=True)
            os.remove(tmp_path)
            print(f"Saved video to {output_video_path}")
            return
        except Exception:
            pass

    # No ffmpeg — just rename the tmp file
    if os.path.exists(output_video_path):
        os.remove(output_video_path)
    os.rename(tmp_path, output_video_path)
    print(f"Saved video to {output_video_path}")


def _ffmpeg_available():
    try:
        subprocess.run(["ffmpeg", "-version"],
                       capture_output=True, check=True)
        return True
    except Exception:
        return False
