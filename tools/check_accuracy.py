"""Does it really work? Compare detections with human labels on the test split and draw both side by side.

    python tools/check_accuracy.py --data data/kaggle_upload/defects/thermal --model thermal --out runs/check
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x2, y2 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda t: (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(pred, pcls, gt, gcls, thr=0.5):
    """Greedy one-to-one matching. Predictions must be sorted by confidence. Returns matched label index per prediction."""
    out = np.full(len(pred), -1)
    if len(pred) and len(gt):
        m, used = iou(pred, gt), set()
        for i in range(len(pred)):
            for j in np.argsort(-m[i]):
                if m[i, j] < thr:
                    break
                if j not in used and pcls[i] == gcls[j]:
                    out[i] = j
                    used.add(j)
                    break
    return out


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["rgb", "thermal"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", type=int, default=8)
    ap.add_argument("--out", default="runs/check")
    a = ap.parse_args()
    model = YOLO(ROOT / "weights" / f"{a.model}_defects_yolo11m.pt")
    size = a.imgsz or (800 if a.model == "thermal" else 640)
    files = sorted((Path(a.data) / a.split / "images").iterdir())
    random.Random(0).shuffle(files)
    files = files[:a.limit] if a.limit else files
    n = len(model.names)
    tp, npred, ngt = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    tiles = []
    for f in files:
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        lab = Path(a.data) / a.split / "labels" / f"{f.stem}.txt"
        rows = [list(map(float, r.split()[:5])) for r in lab.read_text().splitlines() if r.strip()] if lab.exists() else []
        g = np.array(rows).reshape(-1, 5)
        gc = g[:, 0].astype(int)
        gb = np.stack([(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h,
                       (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h], 1)
        r = model.predict(im, imgsz=size, conf=a.conf, iou=0.5, agnostic_nms=True, device="cpu", verbose=False)[0]
        o = np.argsort(-r.boxes.conf.numpy())
        pb, pc = r.boxes.xyxy.numpy()[o], r.boxes.cls.numpy().astype(int)[o]
        hit = match(pb, pc, gb, gc)
        np.add.at(tp, pc[hit >= 0], 1)
        np.add.at(npred, pc, 1)
        np.add.at(ngt, gc, 1)
        if len(tiles) < a.show:
            k = 480 / max(h, w)
            pair = []
            for boxes, cls, cols in ((gb, gc, [(255, 200, 0)] * len(gb)),
                                     (pb, pc, [(80, 220, 80) if x >= 0 else (60, 60, 255) for x in hit])):
                t = cv2.resize(im, (int(w * k), int(h * k)))
                for b, c, col in zip(boxes, cls, cols):
                    x1, y1, x2, y2 = (b * k).astype(int)
                    cv2.rectangle(t, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(t, model.names[int(c)], (x1, max(12, y1 - 4)), 0, 0.42, col, 1, cv2.LINE_AA)
                c = np.full((480, 480, 3), 20, np.uint8)
                c[:t.shape[0], :t.shape[1]] = t
                pair.append(c)
            tiles.append(np.hstack(pair))
    print(f"{a.model}, {len(files)} {a.split} images, confidence >= {a.conf}, box overlap >= 50%")
    print(f"{'defect':14}{'labelled':>9}{'found':>7}{'missed':>8}{'false':>7}{'recall':>8}{'precision':>11}")
    for name, t, p, g in [(model.names[i], tp[i], npred[i], ngt[i]) for i in range(n)] + [("ALL", tp.sum(), npred.sum(), ngt.sum())]:
        print(f"{name:14}{g:9}{t:7}{g - t:8}{p - t:7}{t / max(1, g):8.0%}{t / max(1, p):11.0%}")
    if tiles:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        tiles += [np.full_like(tiles[0], 20)] * (len(tiles) % 2)
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(out / f"{a.model}_check.jpg"), sheet)
        print(f"side by side (left: human labels, right: model; green = correct, red = wrong): {out / (a.model + '_check.jpg')}")


if __name__ == "__main__":
    main()
