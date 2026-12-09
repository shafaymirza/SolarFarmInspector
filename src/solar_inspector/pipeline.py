"""Glue: inference -> analytics -> rendering -> reports for one flight segment."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .analytics import Inspector
from .inference import iter_frames, load_cache, run_inference
from .render import FFmpegWriter, HudRenderer


def analyse(data: dict, cfg: dict, segment: str):
    """Run the analytics over a cache. Yields (frame index, state) and returns the Inspector at the end."""
    m = data["meta"]
    insp = Inspector(cfg, m["fps"], m["names"], m["mode"], segment)
    states = [insp.step(i, fr) for i, fr in enumerate(data["frames"])]
    return insp, states


def run_segment(video: str, out_dir: str | Path, cfg: dict, mode: str, name: str, title: str = "",
                start: float = 0.0, duration: float | None = None, render_only: bool = False,
                raw_copy: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"{name}.pkl"
    if render_only and cache.exists():
        data = load_cache(cache)
    else:
        print(f"[{name}] pass 1: inference on {video}", flush=True)
        data = run_inference(video, cache, cfg, mode, start, duration)
    t0 = time.time()
    insp, states = analyse(data, cfg, name)
    m = data["meta"]
    hud = HudRenderer(cfg, tuple(m["size"]), mode, m["names"], title)
    writer = FFmpegWriter(out / f"{name}_annotated.mp4", tuple(m["size"]), m["fps"])
    raw = FFmpegWriter(out / f"{name}_raw.mp4", tuple(m["size"]), m["fps"]) if raw_copy else None
    for (i, frame, fps), st in zip(iter_frames(video, cfg["inference"]["max_width"], start, duration), states):
        writer.write(hud.render(frame, st, data["frames"][i]["H"], i / fps))
        if raw:
            raw.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    writer.close()
    if raw:
        raw.close()
    defects, panels = insp.records()
    summary = {"segment": name, "mode": mode, "video": Path(video).name, "fps": m["fps"], "frames": m["n"],
               "totals": {k: v for k, v in states[-1]["totals"].items()} if states else {},
               "defects": defects, "panels": panels}
    with open(out / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=_np)
    print(f"[{name}] pass 2: analytics + render {time.time() - t0:.1f}s  "
          f"panels {summary['totals'].get('n_panels')}  defects {summary['totals'].get('n_defects')}  "
          f"kW lost {summary['totals'].get('kw', 0):.2f}", flush=True)
    return summary


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
