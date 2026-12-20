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
    """Camera motion from sparse optical flow, measured against a keyframe and chained into image->ground.

    A similarity (shift, rotation, zoom) is enough for a camera looking straight down. An oblique or orbiting
    camera also changes perspective, so a full homography is used when it explains clearly more points.
    That change is tiny between neighbouring frames, hence the keyframe, which also keeps drift low.
    """

    def __init__(self, scale_to: int = 640, max_shift: float = 60.0, min_keep: float = 0.5):
        self.scale_to = scale_to
        self.max_shift, self.min_keep = max_shift, min_keep
        self.prev = None
        self.key_pts = self.cur_pts = None   # the same points in the keyframe and in the previous frame
        self.n_key = 0
        self.H_key = np.eye(3)               # keyframe image -> ground (ground = first frame's pixels)
        self.H = np.eye(3)                   # current image -> ground

    def _new_key(self, g: np.ndarray):
        pts = cv2.goodFeaturesToTrack(g, maxCorners=600, qualityLevel=0.01, minDistance=8, blockSize=7)
        self.key_pts = self.cur_pts = pts
        self.n_key = 0 if pts is None else len(pts)
        self.H_key = self.H.copy()

    @staticmethod
    def _fit(cur: np.ndarray, key: np.ndarray, tol: float = 1.5):
        """Best current->keyframe transform and its inlier mask."""
        M, _ = cv2.estimateAffinePartial2D(cur, key, method=cv2.RANSAC, ransacReprojThreshold=tol)
        P, _ = cv2.findHomography(cur, key, cv2.RANSAC, tol)
        fits = []
        for T in (None if M is None else np.vstack([M, [0, 0, 1]]), P):
            if T is not None:
                err = np.linalg.norm(cv2.perspectiveTransform(cur, T) - key, axis=2).reshape(-1)
                fits.append((T, err < tol))
        if not fits:
            return None, None
        if len(fits) == 2 and fits[1][1].sum() <= 1.5 * fits[0][1].sum():
            fits.pop()                       # the simpler model is just as good
        return fits[-1]

    def update(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        s = self.scale_to / max(h, w)
        g = cv2.cvtColor(cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.prev is None or self.cur_pts is None or len(self.cur_pts) < 12:
            self._new_key(g)
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, self.cur_pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.reshape(-1) == 1
            key, cur = self.key_pts[ok], nxt[ok]
            T, inl = self._fit(cur, key) if len(cur) >= 12 else (None, None)
            if T is None or inl.sum() < 12:
                self._new_key(g)             # lost: hold the last position and start again from here
            else:
                S = np.diag([s, s, 1.0])
                H = self.H_key @ np.linalg.inv(S) @ T @ S
                self.H = H / H[2, 2]
                self.key_pts, self.cur_pts = key, cur
                shift = np.median(np.linalg.norm(cur - key, axis=2))
                if shift > self.max_shift or inl.sum() < self.min_keep * self.n_key:
                    self._new_key(g)
        self.prev = g
        return self.H.copy()


def mask_polygons(result, simplify: float = 1.5) -> list[np.ndarray]:
    """Largest contour of each instance mask as a float32 polygon in frame pixels."""
    if result.masks is None:
        return [np.asarray(b, np.float32)[[0, 1, 2, 1, 2, 3, 0, 3]].reshape(4, 2) for b in result.boxes.xyxy.cpu().numpy()]
    from ultralytics.utils import ops

    # masks.xy joins every separate blob of a mask with straight lines, so take the largest blob only
    segs = ops.masks2segments(result.masks.data, strategy="largest")
    polys = []
    for seg in segs:
        p = np.asarray(ops.scale_coords(result.masks.data.shape[1:], np.array(seg, np.float32), result.orig_shape,
                                        normalize=False), np.float32).reshape(-1, 2)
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
