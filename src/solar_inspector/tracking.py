"""ByteTrack over cached detections, plus decaying class votes so a defect does not flicker between labels."""
from __future__ import annotations

from collections import Counter

import numpy as np


class _Dets:
    """Minimal container with the attributes Ultralytics' BYTETracker.update reads."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.asarray(cls, np.float32).reshape(-1)

    @property
    def xywh(self):
        x = self.xyxy
        return np.stack([(x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2, x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Dets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def make_tracker(p: dict, fps: float):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    args = IterableSimpleNamespace(
        tracker_type="bytetrack", track_high_thresh=p["track_high_thresh"], track_low_thresh=p["track_low_thresh"],
        new_track_thresh=p["new_track_thresh"], track_buffer=max(5, int(p["track_buffer"] * fps / 30)),
        match_thresh=p["match_thresh"], fuse_score=True)
    return BYTETracker(args)


class Tracker:
    """Class-agnostic ByteTrack. Returns rows: x1, y1, x2, y2, track_id, score, cls, det_index."""

    def __init__(self, p: dict, fps: float):
        self.t = make_tracker(p, fps)

    def update(self, xyxy, conf, cls) -> np.ndarray:
        d = _Dets(xyxy, conf, cls)
        out = self.t.update(d)
        return np.asarray(out, np.float64).reshape(-1, 8) if len(out) else np.zeros((0, 8))


class ClassVote:
    """Decaying confidence-weighted vote over the classes a track has been detected as."""

    def __init__(self, n: int, decay: float = 0.96):
        self.score = np.zeros(n)
        self.decay = decay

    def update(self, cls: int, conf: float) -> int:
        self.score *= self.decay
        self.score[cls] += conf
        return int(self.score.argmax())

    @property
    def best(self) -> int:
        return int(self.score.argmax())


class ModeVote:
    """Plain majority vote (used for which panel a defect belongs to)."""

    def __init__(self):
        self.c = Counter()

    def update(self, key, w: float = 1.0):
        if key is not None:
            self.c[key] += w

    @property
    def best(self):
        return self.c.most_common(1)[0][0] if self.c else None
