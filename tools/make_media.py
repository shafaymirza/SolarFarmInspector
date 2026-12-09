"""README GIF, still frames, and a <10 MB 720p copy for social media, from a rendered video.

    python tools/make_media.py release/SolarFarmInspector_demo.mp4 --gif-start 20 --gif-len 5 --frame 12 30 --social release/SolarFarmInspector_720p.mp4
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def sh(*args):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *map(str, args)], check=True)


def gif(src, dst, start, length, width=720, fps=8):
    pal = Path(dst).with_suffix(".palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    sh("-ss", start, "-t", length, "-i", src, "-vf", f"{vf},palettegen=stats_mode=diff:max_colors=160", pal)
    sh("-ss", start, "-t", length, "-i", src, "-i", pal, "-lavfi",
       f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", dst)
    pal.unlink()


def small_mp4(src, dst, target_mb=9.3, height=720):
    """Two-pass x264 (music kept) sized to stay under a file-size limit (LinkedIn)."""
    cap = cv2.VideoCapture(str(src))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)
    cap.release()
    audio_kbps = 96
    kbps = int(target_mb * 8 * 1024 / dur * 0.97) - audio_kbps
    common = ["-i", src, "-vf", f"scale=-2:{height}:flags=lanczos", "-c:v", "libx264", "-preset", "slow",
              "-b:v", f"{kbps}k", "-pix_fmt", "yuv420p"]
    log = Path(dst).with_suffix("")
    sh(*common, "-pass", "1", "-passlogfile", log, "-an", "-f", "mp4", "NUL" if Path("C:/").exists() else "/dev/null")
    sh(*common, "-pass", "2", "-passlogfile", log, "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-movflags", "+faststart", dst)
    for p in Path(dst).parent.glob(log.name + "*.log*"):
        p.unlink()


def frame(src, dst, t):
    sh("-ss", t, "-i", src, "-frames:v", "1", "-q:v", "2", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="assets")
    ap.add_argument("--gif-start", type=float, default=None)
    ap.add_argument("--gif-len", type=float, default=5)
    ap.add_argument("--frame", type=float, nargs="*", default=[])
    ap.add_argument("--social", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    if a.gif_start is not None:
        gif(a.video, out / "demo.gif", a.gif_start, a.gif_len)
    for i, t in enumerate(a.frame):
        frame(a.video, out / f"frame_{i}.jpg", t)
    if a.social:
        small_mp4(a.video, a.social)
