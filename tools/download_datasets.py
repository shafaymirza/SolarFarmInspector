"""Download the Roboflow Universe datasets used for training (YOLO format).

The API key is read from the ROBOFLOW_API_KEY environment variable (or the Windows
user environment) and is never printed.

    python tools/download_datasets.py [name ...]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# (workspace, project, version, format, local name)
SOURCES = [
    # thermal / infrared defects
    ("marius-lee", "solar-x0bfa", 2, "yolov11", "ir_marius"),
    ("testsolar", "solar_04_02", 1, "yolov11", "ir_testsolar"),
    ("solar-panel-data-set", "thermal-anomalies-jev7w", 5, "yolov11", "ir_anomalies"),
    ("lucky-hexcr", "solar-infrared", 1, "yolov11", "ir_lucky"),
    ("american-university-of-sharjah", "hotspot-detection-in-solar-panel", 3, "yolov11", "ir_aus"),
    ("solar-error", "hotspots-kmhis", 3, "yolov11", "ir_seg_hotspots"),
    # RGB visual defects
    ("defects-kgig6", "detection-for-defects-in-solar-panels", 3, "yolov11", "rgb_defects"),
    ("solveview", "visual-detection2-wnjpw", 2, "yolov11", "rgb_solveview"),
    ("fyp-e2uue", "pv-soiling", 3, "yolov11", "rgb_soiling"),
    ("solar-pv-maintenance-drone-monitoring", "solar-pv-maintenance-combined-dataset", 3, "yolov11", "rgb_maint"),
    ("ramkumar", "solar-panel-fault-6-ids", 2, "yolov11", "rgb_ramkumar"),
    # panel instance segmentation
    ("horizoncv", "solar_instance", 1, "yolov11", "seg_horizon"),
    ("fabio-conti", "solar-panles-instance-segmentation", 7, "yolov11", "seg_fabio"),
    ("roshan-mp2t5", "solar-panel-instance-segmentation-snqqr", 1, "yolov11", "seg_roshan"),
]


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            key = winreg.QueryValueEx(k, "ROBOFLOW_API_KEY")[0]
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY first.")
    return key


def main():
    from roboflow import Roboflow

    only = set(sys.argv[1:])
    rf = Roboflow(api_key=api_key())
    RAW.mkdir(parents=True, exist_ok=True)
    for ws, proj, ver, fmt, name in SOURCES:
        if only and name not in only:
            continue
        dst = RAW / name
        if (dst / "data.yaml").exists():
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading {ws}/{proj} v{ver}", flush=True)
        try:
            rf.workspace(ws).project(proj).version(ver).download(fmt, location=str(dst), overwrite=True)
        except Exception as e:  # keep going, report at the end
            print(f"{name}: FAILED {str(e)[:200]}")


if __name__ == "__main__":
    main()
