"""Inspection outputs: defect log (CSV/JSON), maintenance list, site map, summary card and an HTML report."""
from __future__ import annotations

import base64
import csv
import html
import io
import json
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .analytics import CRITICAL, OK, WARNING, loss_summary
from .render import ACCENT, MUTED, SEV_COLORS, SEV_LABEL, TEXT, font, money

SEV_RANK = {CRITICAL: 0, WARNING: 1, OK: 2}
ACTIONS = {
    "hotspot": "IR re-scan, check cell / interconnect, replace module if > 20 K delta",
    "cell_fault": "Replace module (multi-cell heating)",
    "bypass_diode": "Replace junction box diode or module",
    "string_fault": "Check string fuse, connectors and inverter input",
    "soiling": "Schedule cleaning",
    "bird_drop": "Spot clean, consider bird deterrents",
    "damage": "Replace module (cracked glass / physical damage)",
    "snow": "Clear snow if safe, verify after melt",
    "electrical": "Isolate and replace module, inspect wiring",
}


def combine(summaries: list[dict], cfg: dict) -> dict:
    econ = cfg["economics"]
    defects = [d for s in summaries for d in s["defects"]]
    panels = [p for s in summaries for p in s["panels"]]
    counts = {}
    for d in defects:
        counts[d["type"]] = counts.get(d["type"], 0) + 1
    kw = sum(d["kw_lost"] for d in defects)
    sev = {OK: 0, WARNING: 0, CRITICAL: 0}
    for p in panels:
        sev[p["severity"]] += 1
    return {"defects": defects, "panels": panels, "counts": counts, "severity": sev, "n_panels": len(panels),
            "n_defects": len(defects), **loss_summary(kw, econ)}


def maintenance_list(panels: list[dict], defects: list[dict]) -> list[dict]:
    rows = []
    for p in panels:
        if p["severity"] == OK:
            continue
        keys = [d["type"] for d in defects if d["panel_id"] == p["panel_id"] and d["segment"] == p["segment"]]
        worst = max(keys, key=lambda k: list(ACTIONS).index(k) if k in ACTIONS else 0) if keys else None
        rows.append({**p, "action": "; ".join(dict.fromkeys(ACTIONS.get(k, "Inspect") for k in keys)) or "Inspect",
                     "worst": worst})
    # unassigned confirmed defects still need a visit
    for d in defects:
        if d["panel_id"] is None:
            rows.append({"segment": d["segment"], "panel_id": f"({d['defect_id']})", "health": None,
                         "severity": WARNING, "defects": d["type"], "n_defects": 1, "kw_lost": d["kw_lost"],
                         "annual_loss": d["annual_loss"], "first_seen_s": d["first_seen_s"],
                         "action": ACTIONS.get(d["type"], "Inspect"), "worst": d["type"]})
    rows.sort(key=lambda r: (SEV_RANK[r["severity"]], -r["kw_lost"]))
    for i, r in enumerate(rows, 1):
        r["priority"] = i
    return rows


def write_tables(out: Path, combined: dict, maint: list[dict]):
    keys = ["segment", "mode", "defect_id", "type", "label", "confidence", "panel_id", "first_seen_s",
            "frames_tracked", "kw_lost", "annual_kwh_lost", "annual_loss", "map_x", "map_y"]
    with open(out / "defects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(combined["defects"])
    with open(out / "defects.json", "w") as f:
        json.dump(combined["defects"], f, indent=1)
    mk = ["priority", "segment", "panel_id", "severity", "health", "defects", "kw_lost", "annual_loss",
          "first_seen_s", "action"]
    with open(out / "maintenance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, mk, extrasaction="ignore")
        w.writeheader()
        w.writerows(maint)


# ------------------------------------------------------------------------------------ images
def site_map(summary: dict, cfg: dict, size=(1200, 760), title: str = "") -> Image.Image:
    """Ground-plane map of every panel seen in a segment, coloured by health, with defect markers."""
    W, H = size
    img = Image.new("RGB", size, (11, 15, 24))
    d = ImageDraw.Draw(img, "RGBA")
    polys = [np.array(p["world_poly"]) for p in summary["panels"] if p.get("world_poly")]
    if not polys:
        return img
    allp = np.concatenate(polys)
    lo, hi = allp.min(0), allp.max(0)
    span = np.maximum(hi - lo, 1)
    m = 60
    sc = min((W - 2 * m) / span[0], (H - 2 * m - 40) / span[1])
    off = np.array([(W - span[0] * sc) / 2, 40 + (H - 40 - span[1] * sc) / 2])

    def tr(p):
        return (np.asarray(p) - lo) * sc + off

    for p in sorted(summary["panels"], key=lambda p: SEV_RANK[p["severity"]], reverse=True):
        if not p.get("world_poly"):
            continue
        col = SEV_COLORS[p["severity"]]
        pts = [tuple(q) for q in tr(p["world_poly"])]
        d.polygon(pts, fill=(*col, 70 if p["severity"] == OK else 150), outline=(*col, 230))
    fd = font(15, "semibold")
    for dd in summary["defects"]:
        t = cfg["defect_types"][dd["type"]]
        x, y = tr([dd["map_x"], dd["map_y"]])
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(*t.color, 255), outline=(10, 12, 18, 255), width=2)
    for p in summary["panels"]:
        if p["severity"] != OK and p.get("world_poly"):
            c = tr(p["world_poly"]).mean(0)
            d.text((c[0] + 8, c[1] - 22), p["panel_id"], font=fd, fill=TEXT)
    d.text((24, 16), title or f"Site map: {summary['segment']}", font=font(22, "bold"), fill=TEXT)
    lx = W - 24
    for sv in (CRITICAL, WARNING, OK):
        txt = SEV_LABEL[sv]
        tw = d.textlength(txt, font=font(16))
        lx -= tw + 34
        d.rounded_rectangle((lx, 22, lx + 16, 38), 4, fill=(*SEV_COLORS[sv], 160), outline=(*SEV_COLORS[sv], 255))
        d.text((lx + 22, 18), txt, font=font(16), fill=TEXT)
    return img


def summary_card(combined: dict, cfg: dict, size=(1920, 1080), subtitle: str = "") -> Image.Image:
    W, H = size
    s = H / 1080
    img = Image.new("RGB", size, (8, 11, 18))
    d = ImageDraw.Draw(img, "RGBA")
    # soft glow
    for r in range(600, 0, -20):
        a = int(10 * (1 - r / 600))
        d.ellipse((W * 0.78 - r, H * 0.1 - r, W * 0.78 + r, H * 0.1 + r), fill=(250, 204, 21, a))
    cur = cfg["economics"]["currency"]
    d.text((int(110 * s), int(90 * s)), "INSPECTION SUMMARY", font=font(int(26 * s), "semibold"), fill=ACCENT)
    d.text((int(110 * s), int(128 * s)), subtitle or "Drone survey, RGB + thermal", font=font(int(44 * s), "bold"),
           fill=TEXT)
    tiles = [("Panels inspected", f"{combined['n_panels']}"),
             ("Defects found", f"{combined['n_defects']}"),
             ("Power lost now", f"{combined['kw']:.1f} kW"),
             ("Revenue at risk / yr", money(combined["annual_money"], cur))]
    tw_, th_ = int(390 * s), int(190 * s)
    for i, (lab, val) in enumerate(tiles):
        x = int(110 * s) + i * (tw_ + int(30 * s))
        y = int(250 * s)
        d.rounded_rectangle((x, y, x + tw_, y + th_), int(18 * s), fill=(255, 255, 255, 12),
                            outline=(255, 255, 255, 36))
        d.text((x + int(28 * s), y + int(26 * s)), lab.upper(), font=font(int(18 * s), "semibold"), fill=MUTED)
        d.text((x + int(26 * s), y + int(64 * s)), val, font=font(int(72 * s), "num"),
               fill=ACCENT if i >= 2 else TEXT)
    # by type bars
    y = int(500 * s)
    d.text((int(110 * s), y), "DEFECTS BY TYPE", font=font(int(18 * s), "semibold"), fill=MUTED)
    items = sorted(combined["counts"].items(), key=lambda kv: -kv[1])
    mx = max([1] + [v for _, v in items])
    for j, (k, n) in enumerate(items[:8]):
        t = cfg["defect_types"][k]
        yy = y + int(44 * s) + j * int(48 * s)
        d.ellipse((int(110 * s), yy + int(8 * s), int(126 * s), yy + int(24 * s)), fill=t.color)
        d.text((int(142 * s), yy), t.label, font=font(int(24 * s)), fill=TEXT)
        bx = int(420 * s)
        d.rounded_rectangle((bx, yy + int(8 * s), bx + int(560 * s), yy + int(24 * s)), int(6 * s),
                            fill=(255, 255, 255, 18))
        d.rounded_rectangle((bx, yy + int(8 * s), bx + max(int(10 * s), int(560 * s * n / mx)), yy + int(24 * s)),
                            int(6 * s), fill=(*t.color, 255))
        d.text((bx + int(580 * s), yy), str(n), font=font(int(24 * s), "num"), fill=TEXT)
    # health split
    x = int(1180 * s)
    d.text((x, y), "PANEL HEALTH", font=font(int(18 * s), "semibold"), fill=MUTED)
    tot = max(1, sum(combined["severity"].values()))
    bx, by, bw = x, y + int(52 * s), int(630 * s)
    cx = bx
    for sv in (OK, WARNING, CRITICAL):
        w = int(bw * combined["severity"][sv] / tot)
        if w:
            d.rectangle((cx, by, cx + w, by + int(34 * s)), fill=SEV_COLORS[sv])
            cx += w
    for j, sv in enumerate((OK, WARNING, CRITICAL)):
        yy = by + int(64 * s) + j * int(52 * s)
        d.rounded_rectangle((x, yy + int(6 * s), x + int(22 * s), yy + int(28 * s)), int(5 * s), fill=SEV_COLORS[sv])
        d.text((x + int(36 * s), yy), f"{SEV_LABEL[sv]}", font=font(int(26 * s)), fill=TEXT)
        d.text((x + int(300 * s), yy), f"{combined['severity'][sv]}", font=font(int(26 * s), "num"), fill=TEXT)
    e = cfg["economics"]
    note = (f"Assumptions: {e['module_wp']} Wp modules, {e['peak_sun_hours']} peak sun hours, PR {e['performance_ratio']}, "
            f"{money(e['tariff_per_kwh'], cur)[0]}{e['tariff_per_kwh']:.2f}/kWh. Loss per defect type in configs/default.yaml")
    d.text((int(110 * s), H - int(80 * s)), note, font=font(int(18 * s)), fill=MUTED)
    return img


def _b64(img: Image.Image, fmt="PNG", q=88) -> str:
    buf = io.BytesIO()
    img.save(buf, fmt, quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def defect_thumbs(run_dir: Path, summaries: list[dict], maint: list[dict], n: int = 8) -> dict:
    """Crops of the highest-priority defects from their best frame in the raw segment video."""
    want = {}
    for d in sorted((d for s in summaries for d in s["defects"]), key=lambda d: (-d["kw_lost"], -d["confidence"])):
        want.setdefault(d["segment"], []).append(d)
    out = {}
    picked = 0
    for seg, ds in want.items():
        vid = run_dir / f"{seg}_raw.mp4"
        if not vid.exists():
            continue
        cap = cv2.VideoCapture(str(vid))
        for d in ds[:max(2, n // max(1, len(want)))]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, d["best_frame"])
            ok, fr = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = d["best_box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half = max(x2 - x1, y2 - y1) * 1.6 + 40
            h, w = fr.shape[:2]
            a, b = int(max(0, cx - half)), int(max(0, cy - half))
            c, e = int(min(w, cx + half)), int(min(h, cy + half))
            crop = fr[b:e, a:c].copy()
            cv2.rectangle(crop, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (21, 204, 250), 2)
            im = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            im.thumbnail((360, 260))
            out[(seg, d["defect_id"])] = _b64(im, "JPEG")
            picked += 1
        cap.release()
    return out


def html_report(path: Path, combined: dict, maint: list[dict], cfg: dict, maps: dict, thumbs: dict,
                title: str = "Solar Farm Inspection Report"):
    cur = cfg["economics"]["currency"]
    e = cfg["economics"]

    def sev_badge(s):
        c = {OK: "#34d399", WARNING: "#fbbf24", CRITICAL: "#f84848"}[s]
        return f'<span class="b" style="background:{c}">{SEV_LABEL[s]}</span>'

    rows = "".join(
        f"<tr><td>{r['priority']}</td><td>{html.escape(r['segment'])}</td><td><b>{html.escape(r['panel_id'])}</b></td>"
        f"<td>{sev_badge(r['severity'])}</td><td>{'' if r['health'] is None else f'{r[chr(104)+'ealth']:.0f}%'}</td>"
        f"<td>{html.escape(r['defects'])}</td><td>{r['kw_lost']:.3f}</td><td>{money(r['annual_loss'], cur)}</td>"
        f"<td>{html.escape(r['action'])}</td></tr>" for r in maint[:40])
    typ = "".join(
        f"<tr><td><span class='dot' style='background:#{''.join(f'{c:02x}' for c in cfg['defect_types'][k].color)}'></span>"
        f"{cfg['defect_types'][k].label}</td><td>{n}</td><td>{cfg['defect_types'][k].loss_fraction:.0%}"
        f"{'' if cfg['defect_types'][k].modules_affected == 1 else f' x {cfg[chr(100)+'efect_types'][k].modules_affected} modules'}"
        f"</td><td>{n * cfg['defect_types'][k].kw_lost(e['module_wp']):.2f}</td></tr>"
        for k, n in sorted(combined["counts"].items(), key=lambda kv: -kv[1]))
    ths = "".join(
        f"<figure><img src='data:image/jpeg;base64,{b}'><figcaption>{html.escape(seg)} {html.escape(did)}</figcaption></figure>"
        for (seg, did), b in list(thumbs.items())[:8])
    mp = "".join(f"<img class='map' src='data:image/png;base64,{b}' alt='{html.escape(k)}'>" for k, b in maps.items())
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
:root{{--bg:#0b0f18;--card:#121826;--line:#243043;--text:#e8edf5;--muted:#94a3b8;--acc:#facc15}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",system-ui,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:32px 20px}}h1{{margin:0;font-size:28px}}h2{{font-size:15px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:28px 0 10px}}
.sub{{color:var(--muted)}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:20px}}
.k{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}.k small{{color:var(--muted);text-transform:uppercase;font-size:11px;letter-spacing:.06em}}
.k div{{font-size:30px;font-weight:600}}.k.a div{{color:var(--acc)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border-radius:12px;overflow:hidden}}th,td{{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600;font-size:12px}}.b{{color:#0b0f18;border-radius:5px;padding:1px 7px;font-weight:600;font-size:12px}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}}.map{{width:100%;border-radius:12px;border:1px solid var(--line);margin-bottom:10px}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}}figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
figure img{{width:100%;display:block}}figcaption{{padding:4px 8px;color:var(--muted);font-size:12px}}.two{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
@media(max-width:800px){{.two{{grid-template-columns:1fr}}td,th{{padding:5px}}}}footer{{color:var(--muted);margin-top:30px;font-size:12px}}
</style></head><body><main>
<h1>{html.escape(title)}</h1><div class="sub">Generated {date.today().isoformat()} by Solar Farm Inspector (YOLO11 panel segmentation, RGB and thermal defect detection)</div>
<div class="kpis"><div class="k"><small>Panels inspected</small><div>{combined['n_panels']}</div></div>
<div class="k"><small>Defects found</small><div>{combined['n_defects']}</div></div>
<div class="k"><small>Critical panels</small><div>{combined['severity'][CRITICAL]}</div></div>
<div class="k a"><small>Power lost</small><div>{combined['kw']:.2f} kW</div></div>
<div class="k a"><small>Energy lost / year</small><div>{combined['annual_kwh'] / 1000:.1f} MWh</div></div>
<div class="k a"><small>Revenue at risk / year</small><div>{money(combined['annual_money'], cur)}</div></div></div>
<h2>Maintenance priorities</h2><table><tr><th>#</th><th>Segment</th><th>Panel</th><th>Severity</th><th>Health</th><th>Defects</th><th>kW lost</th><th>Per year</th><th>Action</th></tr>{rows}</table>
<div class="two"><div><h2>Defects by type</h2><table><tr><th>Type</th><th>Count</th><th>Assumed loss</th><th>kW</th></tr>{typ}</table></div>
<div><h2>Assumptions</h2><table>
<tr><td>Module rating</td><td>{e['module_wp']} Wp</td></tr><tr><td>Peak sun hours</td><td>{e['peak_sun_hours']} h/day</td></tr>
<tr><td>Performance ratio</td><td>{e['performance_ratio']}</td></tr><tr><td>Tariff</td><td>{e['tariff_per_kwh']} {cur}/kWh</td></tr>
<tr><td>Days until repair</td><td>{e['repair_days']} (cost if left: {money(combined['until_repair_money'], cur)})</td></tr></table></div></div>
<h2>Site maps</h2>{mp}<h2>Highest impact defects</h2><div class="g">{ths}</div>
<footer>Loss figures are estimates from detected defect types and the configurable assumptions above, not metered production data.
Detections should be confirmed on site before replacing hardware.</footer></main></body></html>"""
    path.write_text(doc, encoding="utf-8")


def build_reports(run_dir: str | Path, summaries: list[dict], cfg: dict, title: str = "Solar Farm Inspection Report"):
    out = Path(run_dir)
    comb = combine(summaries, cfg)
    maint = maintenance_list(comb["panels"], comb["defects"])
    write_tables(out, comb, maint)
    maps = {}
    for s in summaries:
        if s["panels"]:
            im = site_map(s, cfg, title=f"Site map: {s['segment']}")
            im.save(out / f"site_map_{s['segment']}.png")
            maps[s["segment"]] = _b64(im)
    summary_card(comb, cfg).save(out / "summary_card.png")
    thumbs = defect_thumbs(out, summaries, maint)
    html_report(out / "inspection_report.html", comb, maint, cfg, maps, thumbs, title)
    with open(out / "inspection_summary.json", "w") as f:
        json.dump({k: v for k, v in comb.items() if k not in ("defects", "panels")}, f, indent=1)
    return comb, maint
