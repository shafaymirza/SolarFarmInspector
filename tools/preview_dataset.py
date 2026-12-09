"""Tile a few labelled images from a YOLO dataset to eyeball label quality.

    python tools/preview_dataset.py data/raw/ir_marius out.jpg [n] [seed]
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

COLORS = [(56, 189, 248), (251, 146, 60), (167, 139, 250), (244, 114, 182), (52, 211, 153), (253, 224, 71),
          (248, 72, 72), (255, 255, 255)]


def draw(img_path, lbl_path, names):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if lbl_path.exists():
        for line in lbl_path.read_text().split("\n"):
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            v = np.array(list(map(float, p[1:])))
            col = COLORS[c % len(COLORS)][::-1]
            if len(v) == 4:
                x, y, bw, bh = v
                cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                              (int((x + bw / 2) * w), int((y + bh / 2) * h)), col, 2)
                org = (int((x - bw / 2) * w), int((y - bh / 2) * h) - 3)
            else:
                pts = (v.reshape(-1, 2) * [w, h]).astype(np.int32)
                cv2.polylines(img, [pts], True, col, 2)
                org = tuple(pts[0])
            cv2.putText(img, str(names[c])[:14], org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * max(1, w / 640), col, 1)
    return cv2.resize(img, (400, int(400 * h / w)))


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    imgs = sorted((root / "train" / "images").glob("*"))
    tiles = [draw(p, root / "train" / "labels" / (p.stem + ".txt"), names) for p in random.sample(imgs, min(n, len(imgs)))]
    th = 300
    tiles = [cv2.resize(t, (400, th)) for t in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(out, np.vstack(rows))
    print(names, len(imgs))


if __name__ == "__main__":
    main()
