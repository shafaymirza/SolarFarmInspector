"""Pass 2a: turn cached per-frame detections into panels, unique defects, health scores and losses.

Panels and defects are tracked with ByteTrack in *ground* coordinates: every detection is first mapped
through the accumulated camera motion, so static objects stay still for the Kalman filter even while
the drone flies. A defect is only counted once its track has been confirmed for `min_hits` frames, and
its class and parent panel are decided by votes over the whole track.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .tracking import ClassVote, ModeVote, Tracker

OK, WARNING, CRITICAL = "OK", "WARNING", "CRITICAL"


# ----------------------------------------------------------------------------- pure helpers
def warp_points(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def warp_boxes(xyxy: np.ndarray, H: np.ndarray) -> np.ndarray:
    xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
    if len(xyxy) == 0:
        return xyxy
    c = np.stack([xyxy[:, [0, 1]], xyxy[:, [2, 1]], xyxy[:, [2, 3]], xyxy[:, [0, 3]]], 1).reshape(-1, 2)
    w = warp_points(c, H).reshape(-1, 4, 2)
    return np.concatenate([w.min(1), w.max(1)], 1)


def overlap_fraction(box: np.ndarray, poly: np.ndarray, shape: tuple | None = None) -> float:
    """Share of `box` (x1,y1,x2,y2) covered by polygon `poly` (K,2)."""
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if poly is None or len(poly) < 3:
        return 0.0
    px1, py1 = poly.min(0)
    px2, py2 = poly.max(0)
    if px2 < x1 or px1 > x2 or py2 < y1 or py1 > y2:
        return 0.0
    # rasterise inside the box at a coarse resolution
    s = 32.0 / max(bw, bh)
    w, h = max(2, int(bw * s)), max(2, int(bh * s))
    m = np.zeros((h, w), np.uint8)
    p = ((poly - [x1, y1]) * s).round().astype(np.int32)
    cv2.fillPoly(m, [p], 1)
    return float(m.mean())


def health_score(weights) -> float:
    return float(max(0.0, 100.0 - sum(weights)))


def severity(score: float, critical_below: float, warning_below: float) -> str:
    if score < critical_below:
        return CRITICAL
    if score < warning_below:
        return WARNING
    return OK


def loss_summary(kw: float, econ: dict) -> dict:
    """kW lost -> daily / annual energy and money, with the assumptions in `econ`."""
    daily_kwh = kw * econ["peak_sun_hours"] * econ["performance_ratio"]
    annual_kwh = daily_kwh * 365
    return {
        "kw": kw,
        "daily_kwh": daily_kwh,
        "annual_kwh": annual_kwh,
        "annual_money": annual_kwh * econ["tariff_per_kwh"],
        "until_repair_money": daily_kwh * econ["repair_days"] * econ["tariff_per_kwh"],
    }


def smooth_box(old: np.ndarray | None, new: np.ndarray, a: float = 0.35) -> np.ndarray:
    return new.copy() if old is None else (1 - a) * old + a * new


def same_spot(a: np.ndarray, b: np.ndarray, iou: float = 0.3, inside: float = 0.6) -> bool:
    """True when two ground boxes are the same defect seen twice (a large box around a small one is not)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    inter = iw * ih
    sa, sb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return bool(inter / (sa + sb - inter) >= iou and inter / min(sa, sb) >= inside)


class GroundMap:
    """Which panel owns each patch of ground, so one physical area is never counted as two panels.

    The segmenter may outline a whole row in one frame and parts of it in the next, and the tracker may
    jump between neighbouring rows. So a panel is identified by the ground it stands on, not by a track id.
    """

    def __init__(self, cell: float = 8.0, min_share: float = 0.5, merge_share: float = 0.7):
        self.cell, self.min_share, self.merge_share = cell, min_share, merge_share
        self.owner: dict[tuple, int] = {}
        self.size: dict[int, int] = {}
        self.parent: dict[int, int] = {}

    def find(self, p: int) -> int:
        while self.parent.get(p, p) != p:
            p = self.parent[p]
        return p

    def cells(self, poly: np.ndarray) -> list[tuple]:
        p = np.asarray(poly, np.float64) / self.cell
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [np.round(p - [x0, y0]).astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        return list(zip((xs + x0).tolist(), (ys + y0).tolist()))

    def locate(self, poly: np.ndarray, create: bool = False) -> int | None:
        """Panel standing on the ground under `poly`; with `create`, unowned ground becomes a new panel."""
        cells = self.cells(poly)
        hit: dict[int, int] = {}
        for c in cells:
            o = self.owner.get(c)
            if o is not None:
                o = self.find(o)
                hit[o] = hit.get(o, 0) + 1
        match = [o for o, n in hit.items() if n >= self.min_share * min(len(cells), self.size[o])]
        if match:
            pid = max(match, key=hit.get)
            # one outline that covers several known panels almost completely: they were parts of one panel
            whole = [o for o in match if hit[o] >= self.merge_share * self.size[o]]
            if len(whole) > 1 and pid in whole:
                pid = min(whole)
                for o in whole:
                    if o != pid:
                        self.parent[o] = pid
                        self.size[pid] += self.size.pop(o)
        elif create:
            pid = len(self.parent) + 1
            self.parent[pid] = pid
            self.size[pid] = 0
        else:
            return None
        for c in cells:
            if c not in self.owner:
                self.owner[c] = pid
                self.size[pid] += 1
        self.size[pid] = max(1, self.size[pid])
        return pid


# ----------------------------------------------------------------------------- state
@dataclass
class PanelTrack:
    """One tracker id. Several tracks over time (or at once) can belong to the same physical panel."""
    first_frame: int
    hits: int = 0
    panel: int | None = None            # key into Inspector.panels, set once confirmed
    stray: int = 0                      # consecutive hits away from that panel
    world_poly: np.ndarray | None = None
    last_seen: int = 0


@dataclass
class Panel:
    key: int
    pid: str                            # display id
    first_frame: int
    world_poly: np.ndarray | None = None
    world_area: float = 0.0
    best_area: float = 0.0
    best_frame: int = 0
    defects: set = field(default_factory=set)


@dataclass
class Defect:
    tid: int
    first_frame: int
    vote: ClassVote
    panel_vote: ModeVote = field(default_factory=ModeVote)
    hits: int = 0
    conf_max: float = 0.0
    world_box: np.ndarray | None = None
    last_seen: int = 0
    did: str | None = None              # display id, given once confirmed
    best_frame: int = 0
    best_conf: float = 0.0
    best_box: np.ndarray | None = None  # image box in best_frame


class Inspector:
    def __init__(self, cfg: dict, fps: float, defect_names: list[str], mode: str, segment: str = ""):
        self.cfg = cfg
        self.fps = fps
        self.mode = mode
        self.segment = segment
        self.names = defect_names
        tp = cfg["tracking"]
        self.min_hits = tp["min_hits"]
        self.decay = tp["vote_decay"]
        self.panel_trk = Tracker(tp, fps)
        self.defect_trk = Tracker(tp, fps)
        self.tracks: dict[int, PanelTrack] = {}
        self.panels: dict[int, Panel] = {}
        self.defects: dict[int, Defect] = {}
        self.ground = GroundMap()
        self.defect_alias: dict[int, int] = {}   # re-found defect track -> the defect it really is
        self.n_panels = 0
        self.n_defects = 0
        self.types = cfg["defect_types"]
        self.econ = cfg["economics"]
        self.hcfg = cfg["health"]
        self.hold = max(2, int(0.25 * fps))   # frames a lost track is still drawn

    # .......................................................................... per frame
    def step(self, fi: int, det: dict) -> dict:
        H = det["H"]                       # image -> ground
        Hinv = np.linalg.inv(H)
        pan = det["panels"]
        dfx = det["defects"]
        real = not det.get("carried", False)   # carried frames reuse the last detections; they do not add evidence

        # ---- panels
        vis_panels = []
        img_polys = {}
        if len(pan["conf"]):
            wb = warp_boxes(pan["xyxy"], H)
            rows = self.panel_trk.update(wb, pan["conf"], np.zeros(len(wb)))
        else:
            rows = self.panel_trk.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        for r in rows:
            tid, di = int(r[4]), int(r[7])
            t = self.tracks.get(tid)
            if t is None:
                t = self.tracks[tid] = PanelTrack(fi)
            t.hits += real
            t.last_seen = fi
            poly = pan["poly"][di]
            if poly is None or len(poly) < 3:
                bx1, by1, bx2, by2 = pan["xyxy"][di]
                poly = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], np.float32)
            t.world_poly = warp_points(poly, H)
            img_polys[tid] = poly
            if real and t.hits >= self.min_hits:
                self._place(t, fi, pan["xyxy"][di])
        for tid, t in self.tracks.items():
            if t.panel and fi - t.last_seen <= self.hold:
                poly = img_polys.get(tid)
                if poly is None:
                    poly = warp_points(t.world_poly, Hinv)
                vis_panels.append((t.panel, poly))

        # ---- defects
        vis_defects = []
        if len(dfx["conf"]):
            wb = warp_boxes(dfx["xyxy"], H)
            rows = self.defect_trk.update(wb, dfx["conf"], dfx["cls"])
        else:
            rows = self.defect_trk.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        seen = set()
        for r in rows:
            tid, di = int(r[4]), int(r[7])
            tid = self.defect_alias.get(tid, tid)
            d = self.defects.get(tid)
            if d is None:
                d = self.defects[tid] = Defect(tid, fi, ClassVote(len(self.names), self.decay))
            conf = float(dfx["conf"][di])
            if real:
                d.vote.update(int(dfx["cls"][di]), conf)
            d.hits += real
            d.last_seen = fi
            d.conf_max = max(d.conf_max, conf)
            box = dfx["xyxy"][di]
            d.world_box = smooth_box(d.world_box, warp_boxes(box[None], H)[0])
            if conf >= d.best_conf:
                d.best_conf, d.best_frame, d.best_box = conf, fi, box.copy()
            # which panel is it on?
            best, best_ov = None, self.cfg["assignment"]["min_overlap"]
            for ptid, poly in img_polys.items():
                ov = overlap_fraction(box, poly)
                if ov >= best_ov and self.tracks[ptid].panel:
                    best, best_ov = self.tracks[ptid].panel, ov
            d.panel_vote.update(best, conf)
            if d.did is None and d.hits >= self.min_hits:
                twin = next((o for o in self.defects.values()
                             if o.did and o.tid not in seen and same_spot(o.world_box, d.world_box)), None)
                if twin is not None:            # an earlier defect that was lost and found again
                    self._absorb(twin, d)
                    tid = twin.tid
                else:
                    self.n_defects += 1
                    d.did = f"D-{self.n_defects:03d}"
            seen.add(tid)
        for tid, d in self.defects.items():
            if fi - d.last_seen <= self.hold and d.hits >= 2:
                box = warp_boxes(d.world_box[None], Hinv)[0]
                vis_defects.append({"tid": tid, "box": box, "key": self.names[d.vote.best],
                                    "conf": d.conf_max, "confirmed": d.did is not None, "live": tid in seen})

        # ---- panel health from confirmed defects
        self._link()
        health = {p.key: self.panel_health(p) for p in self.roots()}
        return {
            "panels": [{"tid": t, "pid": self.root(t).pid, "poly": poly, **health[self.root(t).key]}
                       for t, poly in vis_panels],
            "defects": vis_defects,
            "totals": self.totals(),
        }

    # .......................................................................... aggregation
    def _place(self, t: PanelTrack, fi: int, box: np.ndarray):
        """Work out which physical panel a confirmed track is on right now."""
        # a track that jumps to empty ground must stay there for a few hits before it founds a new panel
        key = self.ground.locate(t.world_poly, create=t.panel is None or t.stray + 1 >= self.min_hits)
        if key is None:
            t.stray += 1
            return
        t.stray, t.panel = 0, key
        p = self.panels.get(key)
        if p is None:
            self.n_panels += 1
            p = self.panels[key] = Panel(key, f"P-{self.n_panels:03d}", fi)
        world_area = float(cv2.contourArea(t.world_poly.astype(np.float32)))
        if world_area > p.world_area:
            p.world_area, p.world_poly = world_area, t.world_poly
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        if area > p.best_area:
            p.best_area, p.best_frame = area, fi

    def root(self, key: int) -> Panel:
        return self.panels[self.ground.find(key)]

    def roots(self) -> list[Panel]:
        """Physical panels, leaving out any that turned out to be part of another one."""
        return [p for k, p in self.panels.items() if self.ground.find(k) == k]

    def _absorb(self, old: Defect, new: Defect):
        self.defect_alias[new.tid] = old.tid
        old.vote.score += new.vote.score
        old.panel_vote.c.update(new.panel_vote.c)
        old.hits += new.hits
        old.last_seen = new.last_seen
        old.world_box = new.world_box
        old.conf_max = max(old.conf_max, new.conf_max)
        if new.best_conf > old.best_conf:
            old.best_conf, old.best_frame, old.best_box = new.best_conf, new.best_frame, new.best_box
        del self.defects[new.tid]

    def _link(self):
        for p in self.panels.values():
            p.defects.clear()
        for d in self.defects.values():
            if d.did is None:
                continue
            if d.panel_vote.best is not None:
                self.root(d.panel_vote.best).defects.add(d.tid)

    def defect_key(self, d: Defect) -> str:
        return self.names[d.vote.best]

    def panel_health(self, p: Panel) -> dict:
        keys = [self.defect_key(self.defects[t]) for t in p.defects]
        score = health_score(self.types[k].severity_weight for k in keys)
        return {"health": score, "severity": severity(score, self.hcfg["critical_below"], self.hcfg["warning_below"]),
                "defect_keys": keys}

    def confirmed(self):
        return [d for d in self.defects.values() if d.did]

    def totals(self) -> dict:
        counts = {k: 0 for k in self.names}
        kw = 0.0
        for d in self.confirmed():
            k = self.defect_key(d)
            counts[k] += 1
            kw += self.types[k].kw_lost(self.econ["module_wp"])
        sev = {OK: 0, WARNING: 0, CRITICAL: 0}
        roots = self.roots()
        for p in roots:
            sev[self.panel_health(p)["severity"]] += 1
        n_panels = len(roots)
        return {"counts": counts, "n_defects": sum(counts.values()), "n_panels": n_panels, "severity": sev,
                **loss_summary(kw, self.econ)}

    def records(self) -> tuple[list[dict], list[dict]]:
        """Final defect log and panel table (called after the last frame)."""
        self._link()
        econ = self.econ
        defects = []
        for d in sorted(self.confirmed(), key=lambda d: d.did):
            k = self.defect_key(d)
            t = self.types[k]
            pid = self.root(d.panel_vote.best).pid if d.panel_vote.best is not None else None
            kw = t.kw_lost(econ["module_wp"])
            cx, cy = (d.world_box[:2] + d.world_box[2:]) / 2
            defects.append({
                "segment": self.segment, "mode": self.mode, "defect_id": d.did, "type": k, "label": t.label,
                "confidence": round(d.conf_max, 3), "panel_id": pid,
                "first_seen_s": round(d.first_frame / self.fps, 2), "best_frame": d.best_frame,
                "frames_tracked": d.hits, "kw_lost": round(kw, 4),
                "annual_kwh_lost": round(loss_summary(kw, econ)["annual_kwh"], 1),
                "annual_loss": round(loss_summary(kw, econ)["annual_money"], 2),
                "map_x": round(float(cx), 1), "map_y": round(float(cy), 1),
                "best_box": [round(float(v), 1) for v in d.best_box],
            })
        panels = []
        for p in self.roots():
            h = self.panel_health(p)
            kw = sum(self.types[k].kw_lost(econ["module_wp"]) for k in h["defect_keys"])
            panels.append({
                "segment": self.segment, "panel_id": p.pid, "health": round(h["health"], 1),
                "severity": h["severity"], "defects": ", ".join(sorted(set(h["defect_keys"]))),
                "n_defects": len(h["defect_keys"]), "kw_lost": round(kw, 4),
                "annual_loss": round(loss_summary(kw, econ)["annual_money"], 2),
                "first_seen_s": round(p.first_frame / self.fps, 2), "best_frame": p.best_frame,
                "world_poly": p.world_poly.round(1).tolist() if p.world_poly is not None else None,
            })
        return defects, panels
