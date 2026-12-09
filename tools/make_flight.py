"""Build a smooth "virtual flight" video by panning across a mosaic of held-out thermal drone images.

Thermal drone video under a free licence is hard to find, so the thermal demo uses real infrared images
from the test / validation splits (never seen in training), tiled into a strip and panned at drone-like
speed. Everything drawn on top later is real model output on these frames.

    python tools/make_flight.py --kind thermal --out data/demo/thermal_flight.mp4 --rows 2 --seconds 16
"""
from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILDS = {"thermal": ROOT / "data" / "kaggle_upload" / "defects" / "thermal",
          "rgb": ROOT / "data" / "kaggle_upload" / "defects" / "rgb"}
# thermal: drone nadir sources only (the web-scraped close-ups are left out of the flight)
SOURCES = {"thermal": ("ir_testsolar", "ir_anomalies", "rf100_taxvb", "ir_aus"),
           "rgb": ("rgb_solveview", "rgb_defects", "solar-panel-od-yolov8")}


def pick_images(n: int, seed: int, kind: str = "thermal") -> list[Path]:
    BUILD, FLIGHT_SOURCES = BUILDS[kind], SOURCES[kind]
    rng = random.Random(seed)
    pool = []
    for split in ("test", "val"):
        for ip in sorted((BUILD / split / "images").glob("*.jpg")):
            src = ip.name.split("__")[0]
            if src not in FLIGHT_SOURCES:
                continue
            lab = BUILD / split / "labels" / (ip.stem + ".txt")
            n_lab = len([l for l in lab.read_text().splitlines() if l.strip()]) if lab.exists() else 0
            im = cv2.imread(str(ip))
            h, w = im.shape[:2]
            # landscape drone frames that actually contain faults according to the ground truth
            if n_lab and w >= h * 0.95 and w >= 500:
                pool.append((src, ip))
    by = {}
    for src, ip in pool:
        by.setdefault(src, []).append(ip)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(by.values()):
        for src in FLIGHT_SOURCES:
            if by.get(src) and len(out) < n:
                out.append(by[src].pop())
    return out


def mosaic(paths: list[Path], rows: int, tile_h: int, gap: int = 8) -> np.ndarray:
    cols = int(np.ceil(len(paths) / rows))
    tiles = []
    for p in paths:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        tiles.append(cv2.resize(im, (int(w * tile_h / h), tile_h), interpolation=cv2.INTER_CUBIC))
    row_imgs = []
    for r in range(rows):
        t = tiles[r * cols:(r + 1) * cols]
        width = sum(x.shape[1] for x in t) + gap * (len(t) - 1)
        row = np.full((tile_h, width, 3), 12, np.uint8)
        x = 0
        for im in t:
            row[:, x:x + im.shape[1]] = im
            x += im.shape[1] + gap
        row_imgs.append(row)
    W = max(r.shape[1] for r in row_imgs)
    canvas = np.full((rows * tile_h + gap * (rows - 1), W, 3), 12, np.uint8)
    for r, row in enumerate(row_imgs):
        canvas[r * (tile_h + gap):r * (tile_h + gap) + tile_h, :row.shape[1]] = row
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "demo" / "thermal_flight.mp4"))
    ap.add_argument("--n", type=int, default=14)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--kind", choices=["thermal", "rgb"], default="thermal")
    ap.add_argument("--list", default=None, help="text file with explicit image paths (one per line)")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    paths = ([ROOT / l.strip() for l in open(a.list) if l.strip()] if a.list else pick_images(a.n, a.seed, a.kind))
    gap = 8
    tile_h = (H - gap * (a.rows - 1)) // a.rows
    canvas = mosaic(paths, a.rows, tile_h, gap)
    if canvas.shape[0] != H:
        canvas = cv2.copyMakeBorder(canvas, 0, H - canvas.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(12, 12, 12))
    travel = canvas.shape[1] - W
    n = int(a.seconds * a.fps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                          "-crf", "14", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    M = np.float32([[1, 0, 0], [0, 1, 0]])
    for i in range(n):
        u = i / max(1, n - 1)
        e = u * u * (3 - 2 * u)                    # smoothstep ease in / out
        x = (0.04 + 0.92 * e) * travel if travel > 0 else 0
        M[0, 2] = -x                               # sub-pixel pan
        frame = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p.stdin.write(frame.tobytes())
    p.stdin.close()
    p.wait()
    with open(Path(a.out).with_suffix(".sources.txt"), "w") as f:
        f.write("\n".join(str(x.relative_to(ROOT)) for x in paths))
    print(f"{a.out}: {len(paths)} images, mosaic {canvas.shape[1]}x{canvas.shape[0]}, pan {travel}px over {a.seconds}s")


if __name__ == "__main__":
    main()
