"""Pass 1: run the panel segmenter and the defect detector on every frame and cache the raw results.

The cache holds everything the later passes need (boxes, masks as polygons, camera motion), so the
analytics and the renderer can be re-run in seconds while thresholds, economics or styling change.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import cv2
import numpy as np


class CameraMotion:
    """Frame-to-frame similarity transform from sparse optical flow, chained into image->ground."""

    def __init__(self, scale_to: int = 640):
        self.scale_to = scale_to
        self.prev = None
        self.prev_pts = None
        self.H = np.eye(3)              # current image -> ground (ground = first frame's pixels)

    def update(self, frame: np.ndarray, ignore_boxes=None) -> np.ndarray:
        h, w = frame.shape[:2]
        s = self.scale_to / max(h, w)
        g = cv2.cvtColor(cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.prev is not None and self.prev_pts is not None and len(self.prev_pts) >= 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.prev_pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.reshape(-1) == 1
            a, b = self.prev_pts[ok], nxt[ok]
            if len(a) >= 12:
                M, inl = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if M is not None:
                    S = np.diag([s, s, 1.0])
                    step = np.linalg.inv(S) @ np.vstack([M, [0, 0, 1]]) @ S   # current px -> previous px
                    self.H = self.H @ step
        self.prev = g
        self.prev_pts = cv2.goodFeaturesToTrack(g, maxCorners=600, qualityLevel=0.01, minDistance=8, blockSize=7)
        return self.H.copy()


def mask_polygons(result, simplify: float = 1.5) -> list[np.ndarray]:
    """Largest contour of each instance mask as a float32 polygon in frame pixels."""
    if result.masks is None:
        return [np.asarray(b, np.float32)[[0, 1, 2, 1, 2, 3, 0, 3]].reshape(4, 2) for b in result.boxes.xyxy.cpu().numpy()]
    polys = []
    for seg in result.masks.xy:
        p = np.asarray(seg, np.float32)
        if len(p) >= 3:
            p = cv2.approxPolyDP(p.reshape(-1, 1, 2), simplify, True).reshape(-1, 2)
        polys.append(p if len(p) >= 3 else np.zeros((0, 2), np.float32))
    return polys


def iter_frames(path: str, max_width: int, start: float = 0.0, duration: float | None = None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    n_max = int(duration * fps) if duration else None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (n_max is not None and i >= n_max):
            break
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
        yield i, frame, fps
        i += 1
    cap.release()


def run_inference(video: str, cache: str | Path, cfg: dict, mode: str, start: float = 0.0,
                  duration: float | None = None, log_every: int = 50) -> dict:
    from ultralytics import YOLO

    ic = cfg["inference"]
    panels_model = YOLO(cfg["models"]["panels"])
    defect_model = YOLO(cfg["models"][mode])
    names = [defect_model.names[i] for i in range(len(defect_model.names))]
    motion = CameraMotion()
    frames = []
    t0 = time.time()
    fps = 30.0
    size = None
    stride = max(1, int(ic.get("frame_stride", 1)))
    for i, frame, fps in iter_frames(video, ic["max_width"], start, duration):
        size = frame.shape[1], frame.shape[0]
        H = motion.update(frame)
        if i % stride and frames:
            # in-between frame: carry the last detections along with the camera motion
            frames.append(_carry(frames[-1], H))
            continue
        rp = panels_model.predict(frame, imgsz=ic["imgsz_panels"], conf=ic["conf_panels"], iou=ic["iou"],
                                  device=ic["device"], verbose=False, retina_masks=False)[0]
        rd = defect_model.predict(frame, imgsz=ic["imgsz_defects"], conf=ic["conf_defects"], iou=ic["iou"],
                                  device=ic["device"], verbose=False, agnostic_nms=True)[0]
        frames.append({
            "H": H,
            "panels": {"xyxy": rp.boxes.xyxy.cpu().numpy(), "conf": rp.boxes.conf.cpu().numpy(),
                       "poly": mask_polygons(rp)},
            "defects": {"xyxy": rd.boxes.xyxy.cpu().numpy(), "conf": rd.boxes.conf.cpu().numpy(),
                        "cls": rd.boxes.cls.cpu().numpy().astype(int)},
        })
        if log_every and i % log_every == 0:
            print(f"  frame {i}  panels {len(rp.boxes)}  defects {len(rd.boxes)}  {(i + 1) / (time.time() - t0):.2f} fps",
                  flush=True)
    data = {"meta": {"video": str(video), "fps": fps, "size": size, "mode": mode, "names": names,
                     "start": start, "n": len(frames)}, "frames": frames}
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return data


def _carry(prev: dict, H: np.ndarray) -> dict:
    """Re-project the previous frame's detections into the current frame using the camera motion."""
    M = np.linalg.inv(H) @ prev["H"]          # previous image -> current image

    def wp(p):
        p = np.asarray(p, np.float64).reshape(-1, 2)
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2), M).reshape(-1, 2).astype(np.float32) if len(p) else p

    def wb(b):
        b = np.asarray(b, np.float64).reshape(-1, 4)
        if not len(b):
            return b
        c = wp(np.stack([b[:, [0, 1]], b[:, [2, 3]]], 1).reshape(-1, 2)).reshape(-1, 2, 2)
        return np.concatenate([c[:, 0], c[:, 1]], 1)

    return {"H": H, "carried": True,
            "panels": {"xyxy": wb(prev["panels"]["xyxy"]), "conf": prev["panels"]["conf"],
                       "poly": [wp(p) for p in prev["panels"]["poly"]]},
            "defects": {"xyxy": wb(prev["defects"]["xyxy"]), "conf": prev["defects"]["conf"],
                        "cls": prev["defects"]["cls"]}}


def load_cache(cache: str | Path) -> dict:
    with open(cache, "rb") as f:
        return pickle.load(f)
