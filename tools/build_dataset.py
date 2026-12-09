"""Merge the downloaded sources into three clean YOLO datasets.

    python tools/build_dataset.py            -> data/build/{thermal,rgb,panels}

* thermal  detection: hotspot, cell_fault, bypass_diode, string_fault
* rgb      detection: soiling, bird_drop, damage, snow, electrical
* panels   instance segmentation: panel (PV module in thermal, PV table / array in RGB aerial)

Class names from every source are mapped onto one vocabulary, polygons are converted to boxes for
the detection sets, exact and near duplicate images are removed (difference hash), and any training
image that also appears in a validation or test split is dropped so the reported metrics are honest.
"""
from __future__ import annotations

import glob
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KAG = ROOT / "data" / "kaggle"
HF = ROOT / "data" / "hf"
ZEN = ROOT / "data" / "zenodo"
OUT = ROOT / "data" / "build"
SPLITS = {"train": "train", "valid": "val", "test": "test"}

THERMAL = ["hotspot", "cell_fault", "bypass_diode", "string_fault"]
RGB = ["soiling", "bird_drop", "damage", "snow", "electrical"]

# source dir, {source class: target class or None to drop}
THERMAL_SOURCES = [
    (RAW / "ir_marius", {"Bypass Diode": "bypass_diode", "Cell Fault": "cell_fault", "Hotspot": "hotspot"}),
    (RAW / "ir_testsolar", {"diode": "bypass_diode", "hotspot": "hotspot", "multispot": "cell_fault",
                            "string": "string_fault"}),
    (RAW / "ir_anomalies", {
        "Low- Hot Spot": "hotspot", "Medium- Hot Spot": "hotspot", "High- Hot Spot": "hotspot",
        "Cell Low": "cell_fault", "Cell Medium": "cell_fault", "Cell High": "cell_fault",
        "High - Multi Cell": "cell_fault", "Low- MultipleHot Spot": "cell_fault",
        "Medium- Multiple Hot Spot": "cell_fault", "High- Multiple Hot Spot": "cell_fault",
        "Mixed- Multiple Hot Spot": "cell_fault", "Diode Failure": "bypass_diode",
        "Internal Short Circuit": "bypass_diode", "String Outage": "string_fault"}),
    (RAW / "ir_lucky", {"hotspot": "hotspot"}),           # its 'diode' boxes mark every junction box, not faults
    (RAW / "ir_aus", {"hotspot": "hotspot", "hotspots": "hotspot"}),
    (RAW / "ir_seg_hotspots", {"hotspots-in-solar-panel": "hotspot", "Damaged cell": "cell_fault"}),
    (HF / "rf100_taxvb", {"Cell": "hotspot", "Cell-Multi": "cell_fault"}),
]
RGB_SOURCES = [
    (RAW / "rgb_defects", {"bird-drop": "bird_drop", "dusty": "soiling", "electrical-damage": "electrical",
                           "physical-damage": "damage", "snow-covered": "snow"}),
    (RAW / "rgb_solveview", {"bird-droppings": "bird_drop", "soiling": "soiling", "cracks": "damage",
                             "snail trails": "damage"}),
    (KAG / "solar-panel-od-yolov8", {"Bird Drop": "bird_drop", "Dusty": "soiling", "Physical Damage": "damage",
                                     "Snow": "snow"}),
]
# images in these sources are only kept if at least one target label survives (the rest are near-empty noise)
DROP_EMPTY = {"ir_lucky", "rgb_defects", "solar-panel-od-yolov8", "ir_seg_hotspots"}


def dhash(img: np.ndarray, n: int = 12) -> int:
    g = cv2.cvtColor(cv2.resize(img, (n + 1, n), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def read_labels(p: Path):
    out = []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(v[0])
        xy = np.array(list(map(float, v[1:])))
        if len(xy) == 4:
            x, y, w, h = xy
            poly = np.array([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]])
            out.append((c, poly, True))
        else:
            out.append((c, xy.reshape(-1, 2), False))
    return out


def box_line(c, poly):
    poly = np.clip(poly, 0, 1)
    x1, y1 = poly.min(0)
    x2, y2 = poly.max(0)
    if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
        return None
    return f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def poly_line(c, poly):
    poly = np.clip(poly, 0, 1)
    if len(poly) < 3:
        return None
    return f"{c} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)


class Writer:
    def __init__(self, name, names, task="detect"):
        self.root = OUT / name
        shutil.rmtree(self.root, ignore_errors=True)
        for s in SPLITS.values():
            (self.root / s / "images").mkdir(parents=True)
            (self.root / s / "labels").mkdir(parents=True)
        self.names = names
        self.task = task
        self.items = []          # (split, src_name, stem, img array or path, lines, hash)
        self.stats = defaultdict(Counter)

    def add(self, split, src, stem, img_path, lines, img=None):
        im = img if img is not None else cv2.imread(str(img_path))
        if im is None:
            return
        self.items.append([split, src, stem, img_path if img is None else im, lines, dhash(im)])

    def finish(self):
        # 1) exact / near duplicate removal inside each split, 2) leakage guard: drop train copies of val/test images
        held = {it[5] for it in self.items if it[0] != "train"}
        seen = set()
        kept = []
        dup = leak = 0
        for it in sorted(self.items, key=lambda it: it[0] != "test"):   # test first, then val, then train
            key = (it[0], it[5])
            if key in seen:
                dup += 1
                continue
            if it[0] == "train" and it[5] in held:
                leak += 1
                continue
            seen.add(key)
            kept.append(it)
        for split, src, stem, img, lines, _ in kept:
            fn = f"{src}__{stem}"
            dst = self.root / split / "images" / (fn + ".jpg")
            if isinstance(img, np.ndarray):
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif str(img).lower().endswith((".jpg", ".jpeg")):
                shutil.copy(img, dst)
            else:
                cv2.imwrite(str(dst), cv2.imread(str(img)), [cv2.IMWRITE_JPEG_QUALITY, 95])
            (self.root / split / "labels" / (fn + ".txt")).write_text("\n".join(lines))
            self.stats[split]["images"] += 1
            for l in lines:
                self.stats[split][self.names[int(l.split()[0])]] += 1
        y = {"path": str(self.root).replace("\\", "/"), "train": "train/images", "val": "val/images",
             "test": "test/images", "names": dict(enumerate(self.names))}
        yaml.safe_dump(y, open(self.root / "data.yaml", "w"), sort_keys=False)
        rep = {"duplicates_removed": dup, "train_leaks_removed": leak,
               "splits": {k: dict(v) for k, v in self.stats.items()}}
        json.dump(rep, open(self.root / "stats.json", "w"), indent=1)
        print(self.root.name, json.dumps(rep, indent=1))


def build_det(name, names, sources):
    w = Writer(name, names)
    idx = {n: i for i, n in enumerate(names)}
    for src, cmap in sources:
        snames = yaml.safe_load(open(src / "data.yaml"))["names"]
        if isinstance(snames, dict):
            snames = [snames[i] for i in sorted(snames)]
        for s_in, s_out in SPLITS.items():
            for ip in sorted((src / s_in / "images").glob("*")):
                lines = []
                for c, poly, _ in read_labels(src / s_in / "labels" / (ip.stem + ".txt")):
                    t = cmap.get(str(snames[c]))
                    if t is None:
                        continue
                    l = box_line(idx[t], poly)
                    if l:
                        lines.append(l)
                if not lines and src.name in DROP_EMPTY:
                    continue
                w.add(s_out, src.name, ip.stem[:60], ip, lines)
    w.finish()


def components_to_polys(mask: np.ndarray, min_area: int):
    h, w = mask.shape
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float64)
        if len(c) >= 3:
            out.append(c / [w, h])
    return out


def build_panels():
    w = Writer("panels", ["panel"], task="segment")
    rng = random.Random(7)
    # thermal drone, every module outlined (any class in this source is a module)
    src = RAW / "ir_testsolar"
    for s_in, s_out in SPLITS.items():
        for ip in sorted((src / s_in / "images").glob("*")):
            lines = [poly_line(0, poly) for _, poly, _ in read_labels(src / s_in / "labels" / (ip.stem + ".txt"))]
            w.add(s_out, "ir_testsolar", ip.stem[:60], ip, [l for l in lines if l])
    # thermal drone, module corners (CC0); dataset_1 is held out entirely for the demo flight
    d2 = KAG / "photovoltaic-system-thermography" / "dataset_2"
    files = sorted((d2 / "annotations").glob("*.json"))
    for i, f in enumerate(files):
        ip = next((d2 / "images").glob(f.stem + ".*"))
        im = cv2.imread(str(ip))
        h, wd = im.shape[:2]
        lines = []
        for ins in json.load(open(f))["instances"]:
            p = np.array([[c["x"], c["y"]] for c in ins["corners"]]) / [wd, h]
            l = poly_line(0, p)
            if l:
                lines.append(l)
        w.add("val" if i % 6 == 0 else "train", "pv_thermography", f.stem, ip, lines, img=im)
    # RGB aerial (UAV 0.1 m and aerial 0.3 m) semantic masks split into connected components
    for sub, min_area in (("PV01", 25),):   # PV03 masks merge whole farms, so only the UAV set is used
        labs = sorted(glob.glob(str(ZEN / sub / "**" / "*_label.*"), recursive=True))
        rng.shuffle(labs)
        if sub == "PV03":
            labs = labs[:1800]
        for i, lp in enumerate(labs):
            ip = lp.replace("_label", "")
            if not Path(ip).exists():
                continue
            m = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
            polys = components_to_polys(m, min_area)
            split = "test" if i % 10 == 0 else "val" if i % 10 == 1 else "train"
            w.add(split, sub.lower(), Path(ip).stem, ip, [poly_line(0, p) for p in polys])
    w.finish()


if __name__ == "__main__":
    import sys

    which = sys.argv[1:] or ["thermal", "rgb", "panels"]
    if "thermal" in which:
        build_det("thermal", THERMAL, THERMAL_SOURCES)
    if "rgb" in which:
        build_det("rgb", RGB, RGB_SOURCES)
    if "panels" in which:
        build_panels()
