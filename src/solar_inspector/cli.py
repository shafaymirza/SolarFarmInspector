"""Command line entry point.

    solar-inspect run  VIDEO --mode rgb|thermal [--name NAME] [--out runs/site] [--render-only]
    solar-inspect report --out runs/site
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="solar-inspect", description="Drone-based solar farm inspection on YOLO11")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="inspect one flight video (pass 1 inference + pass 2 analytics/render)")
    r.add_argument("video")
    r.add_argument("--mode", choices=["rgb", "thermal"], required=True)
    r.add_argument("--name", default=None, help="segment name (default: video file stem)")
    r.add_argument("--title", default="", help="caption under the HUD title")
    r.add_argument("--out", default="runs/inspection")
    r.add_argument("--config", default=None)
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--duration", type=float, default=None)
    r.add_argument("--render-only", action="store_true", help="reuse the cached inference pickle")
    r.add_argument("--no-report", action="store_true")
    p = sub.add_parser("report", help="build CSV/JSON logs, maintenance list, site maps and the HTML report")
    p.add_argument("--out", default="runs/inspection")
    p.add_argument("--config", default=None)
    p.add_argument("--title", default="Solar Farm Inspection Report")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out = Path(a.out)
    if a.cmd == "run":
        from .pipeline import run_segment

        name = a.name or Path(a.video).stem
        run_segment(a.video, out, cfg, a.mode, name, a.title, a.start, a.duration, a.render_only)
        if a.no_report:
            return
    from .report import build_reports

    summaries = [json.load(open(f)) for f in sorted(out.glob("*_summary.json"))
                 if f.name != "inspection_summary.json"]  # our own combined output, not a segment
    comb, maint = build_reports(out, summaries, cfg, getattr(a, "title", "Solar Farm Inspection Report"))
    print(f"report: {comb['n_panels']} panels, {comb['n_defects']} defects, {comb['kw']:.2f} kW lost, "
          f"{len(maint)} maintenance items -> {out / 'inspection_report.html'}")


if __name__ == "__main__":
    main()
