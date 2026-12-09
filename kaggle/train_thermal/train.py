"""Shared Kaggle training script (copied into each kernel folder with its settings filled in)."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

import torch  # noqa: E402
import yaml  # noqa: E402

NAME, DATASET, MODEL, IMGSZ, EPOCHS, BATCH, EXTRA = "thermal_defects_yolo11m", "thermal", "yolo11m.pt", 800, 70, 16, dict(degrees=10.0, flipud=0.5, fliplr=0.5, scale=0.5, mosaic=1.0, hsv_h=0.0, hsv_s=0.3)

_c = glob.glob(f"/kaggle/input/**/{DATASET}/data.yaml", recursive=True) or glob.glob("/kaggle/input/**/data.yaml", recursive=True)
print("data.yaml candidates:", _c)
src = os.path.dirname(_c[0])
data = f"/kaggle/working/{DATASET}.yaml"
cfg = yaml.safe_load(open(os.path.join(src, "data.yaml")))
cfg["path"] = src                     # absolute path inside the kernel
yaml.safe_dump(cfg, open(data, "w"))
print("dataset:", src, cfg["names"], flush=True)

from ultralytics import YOLO  # noqa: E402

ngpu = torch.cuda.device_count()
dev = list(range(ngpu)) if ngpu > 1 else 0
print("GPUs:", ngpu, [torch.cuda.get_device_name(i) for i in range(ngpu)], flush=True)
t0 = time.time()
model = YOLO(MODEL)
model.train(data=data, imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, device=dev, workers=4,
            optimizer="AdamW", lr0=1e-3, cos_lr=True, close_mosaic=10, patience=25,
            project="/kaggle/working/runs", name=NAME, exist_ok=True, plots=True, **EXTRA)
train_h = (time.time() - t0) / 3600

best = f"/kaggle/working/runs/{NAME}/weights/best.pt"
m = YOLO(best)
res = {}
for split in ("val", "test"):
    r = m.val(data=data, split=split, imgsz=IMGSZ, device=0, project="/kaggle/working/runs",
              name=f"{NAME}_{split}", exist_ok=True, plots=True)
    d = {"map50": float(r.box.map50), "map50_95": float(r.box.map), "precision": float(r.box.mp),
         "recall": float(r.box.mr), "per_class_map50": {cfg["names"][int(c)]: float(v) for c, v in
                                                       zip(r.box.ap_class_index, r.box.ap50)}}
    if hasattr(r, "seg"):
        d.update({"mask_map50": float(r.seg.map50), "mask_map50_95": float(r.seg.map)})
    res[split] = d
res["train_hours"] = train_h
res["gpus"] = ngpu
json.dump(res, open(f"/kaggle/working/{NAME}_metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
shutil.copy(best, f"/kaggle/working/{NAME}.pt")
shutil.rmtree(f"/kaggle/working/runs/{NAME}/weights", ignore_errors=True)
print("DONE", flush=True)
