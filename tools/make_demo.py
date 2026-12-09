"""Cut the rendered inspection segments into the showcase video: hook card, before/after reveal,
segments with lower-third titles and crossfades, animated stats card, closing card, music bed.

    python tools/make_demo.py --run runs/demo --plan configs/demo.yaml --out release/SolarFarmInspector_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solar_inspector.config import load_config  # noqa: E402
from solar_inspector.render import ACCENT, MUTED, TEXT, FFmpegWriter, font  # noqa: E402
from solar_inspector.report import combine, summary_card  # noqa: E402

W, H, FPS = 1920, 1080, 30


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def ease_out(u):
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


def read_frames(path, start=0.0, dur=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)))
    n = int(round(dur * FPS)) if dur else 10 ** 9
    i = 0
    while i < n:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] != W or f.shape[0] != H:
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def frame_at(path, t):
    return next(read_frames(path, t, 1 / FPS))


def lower_third(img: np.ndarray, num: str, title: str, sub: str, t: float, dur: float) -> np.ndarray:
    """Slide-in lower third, visible for `dur` seconds from t=0."""
    if t > dur + 0.5:
        return img
    a_in = ease_out(t / 0.45)
    a_out = 1 - ease(max(0.0, t - dur) / 0.45)
    a = a_in * a_out
    if a <= 0.01:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f1, f2, f3 = font(40, "bold"), font(22), font(22, "semibold")
    w = int(max(d.textlength(title, font=f1), d.textlength(sub, font=f2)) + 150)
    x = int(-w + (w + 60) * a_in) if a_out >= 1 else 60
    y = H - 210
    d.rounded_rectangle((x, y, x + w, y + 120), 16, fill=(10, 14, 22, int(215 * a)), outline=(255, 255, 255, int(30 * a)))
    d.rectangle((x, y + 18, x + 6, y + 102), fill=(*ACCENT, int(255 * a)))
    d.text((x + 34, y + 14), num, font=f3, fill=(*ACCENT, int(255 * a)))
    d.text((x + 80, y + 8), title, font=f1, fill=(*TEXT, int(255 * a)))
    d.text((x + 34, y + 68), sub, font=f2, fill=(*MUTED, int(255 * a)))
    return np.asarray(im)


def text_card(bg: np.ndarray | None, lines, t: float, dur: float, darken=0.55, blur=12, zoom=0.04) -> np.ndarray:
    """Big centred text over a blurred, slowly zooming background frame."""
    if bg is None:
        base = Image.new("RGB", (W, H), (8, 11, 18))
    else:
        s = 1 + zoom * t / max(dur, 1e-6)
        b = cv2.resize(bg, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        y0, x0 = (b.shape[0] - H) // 2, (b.shape[1] - W) // 2
        base = Image.fromarray(b[y0:y0 + H, x0:x0 + W]).filter(ImageFilter.GaussianBlur(blur))
        base = Image.blend(base, Image.new("RGB", (W, H), (6, 8, 14)), darken)
    d = ImageDraw.Draw(base, "RGBA")
    total_h = sum(f.size * 1.25 for _, f, _, _ in lines)
    y = (H - total_h) / 2
    for k, (txt, f, col, delay) in enumerate(lines):
        a = ease_out((t - delay) / 0.4)
        out = 1 - ease((t - (dur - 0.3)) / 0.3)
        a = max(0.0, min(a, out))
        tw = d.textlength(txt, font=f)
        dy = (1 - a) * 24
        d.text(((W - tw) / 2, y + dy), txt, font=f, fill=(*col, int(255 * a)))
        y += f.size * 1.25
    return np.asarray(base)


def wipe(raw: np.ndarray, ann: np.ndarray, u: float, label=True) -> np.ndarray:
    x = int(W * ease(u))
    out = raw.copy()
    out[:, :x] = ann[:, :x]
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im, "RGBA")
    if 0 < x < W:
        d.rectangle((x - 2, 0, x + 2, H), fill=(*ACCENT, 255))
        for r, a in ((26, 60), (14, 140)):
            d.rectangle((x - r // 6, 0, x + r // 6, H), fill=(*ACCENT, a // 4))
    if label:
        f = font(24, "semibold")
        if x > 160:
            d.rounded_rectangle((x - 150, H - 70, x - 20, H - 30), 8, fill=(10, 14, 22, 210))
            d.text((x - 136, H - 66), "AI VIEW", font=f, fill=ACCENT)
        if x < W - 160:
            d.rounded_rectangle((x + 20, H - 70, x + 168, H - 30), 8, fill=(10, 14, 22, 210))
            d.text((x + 34, H - 66), "RAW DRONE", font=f, fill=TEXT)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "demo"))
    ap.add_argument("--plan", default=str(ROOT / "configs" / "demo.yaml"))
    ap.add_argument("--out", default=str(ROOT / "release" / "SolarFarmInspector_demo.mp4"))
    ap.add_argument("--music", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    plan = yaml.safe_load(open(a.plan))
    cfg = load_config()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    silent = out.with_name(out.stem + "_silent.mp4")
    wr = FFmpegWriter(silent, (W, H), FPS, crf=16)
    xf = int(plan.get("crossfade", 0.5) * FPS)
    prev_tail = None                         # last frame of the previous block for crossfades

    def emit(frames):
        nonlocal prev_tail
        first = True
        k = 0
        for f in frames:
            if first and prev_tail is not None and xf:
                buf = [f]
                for g in frames:
                    buf.append(g)
                    if len(buf) >= xf:
                        break
                for j, g in enumerate(buf):
                    u = ease((j + 1) / (len(buf) + 1))
                    wr.write((prev_tail * (1 - u) + g * u).astype(np.uint8))
                    prev_tail_local = g
                first = False
                prev = prev_tail_local
                continue
            first = False
            wr.write(f)
            prev = f
            k += 1
        prev_tail = prev.astype(np.float32)

    summaries = [json.load(open(run / f"{s}_summary.json")) for s in plan["segments_for_totals"]]
    comb = combine(summaries, cfg)
    for blk in plan["timeline"]:
        kind = blk["type"]
        dur = blk.get("duration", 3)
        n = int(dur * FPS)
        if kind == "hook":
            bg = frame_at(run / f"{blk['bg']}_raw.mp4", blk.get("bg_t", 1.0))
            lines = [(l["text"], font(l["size"], l.get("weight", "bold")), ACCENT if l.get("accent") else TEXT,
                      l.get("delay", 0.0)) for l in blk["lines"]]
            emit(text_card(bg, lines, i / FPS, dur) for i in range(n))
        elif kind == "reveal":
            raw = read_frames(run / f"{blk['segment']}_raw.mp4", blk.get("start", 0), dur)
            ann = read_frames(run / f"{blk['segment']}_annotated.mp4", blk.get("start", 0), dur)
            hold = blk.get("hold", 0.6)
            emit(wipe(r, q, (i / FPS - hold) / max(0.1, dur - 2 * hold)) for i, (r, q) in enumerate(zip(raw, ann)))
        elif kind == "segment":
            frames = read_frames(run / f"{blk['segment']}_annotated.mp4", blk.get("start", 0), dur)
            lt = blk.get("lower_third")
            emit((lower_third(f, lt["num"], lt["title"], lt["sub"], i / FPS - lt.get("at", 0.3), lt.get("show", 3.2))
                  if lt else f) for i, f in enumerate(frames))
        elif kind == "image":
            im = cv2.cvtColor(cv2.imread(str(run / blk["file"])), cv2.COLOR_BGR2RGB)
            bgc = np.full((H, W, 3), (8, 11, 18), np.uint8)
            s = min(W * 0.92 / im.shape[1], H * 0.86 / im.shape[0])
            lt = blk.get("lower_third")

            def gen():
                for i in range(n):
                    z = s * (1 + 0.035 * i / n)
                    r = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
                    f = bgc.copy()
                    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
                    ys, xs = max(0, -y0), max(0, -x0)
                    r = r[ys:ys + H, xs:xs + W]
                    f[max(0, y0):max(0, y0) + r.shape[0], max(0, x0):max(0, x0) + r.shape[1]] = r
                    if lt:
                        f = lower_third(f, lt["num"], lt["title"], lt["sub"], i / FPS - lt.get("at", 0.3),
                                        lt.get("show", 3.0))
                    yield f
            emit(gen())
        elif kind == "stats":
            def gen():
                keys = ("n_panels", "n_defects", "kw", "annual_money", "annual_kwh", "daily_kwh", "until_repair_money")
                for i in range(n):
                    u = ease_out(i / (FPS * blk.get("count_up", 1.6)))
                    c = dict(comb)
                    for k in keys:
                        c[k] = comb[k] * u
                    c["n_panels"] = int(round(comb["n_panels"] * u))
                    c["n_defects"] = int(round(comb["n_defects"] * u))
                    c["counts"] = {k: int(round(v * u)) for k, v in comb["counts"].items()}
                    c["severity"] = {k: int(round(v * u)) for k, v in comb["severity"].items()}
                    yield np.asarray(summary_card(c, cfg, (W, H), blk.get("subtitle", "")))
            emit(gen())
        elif kind == "closing":
            lines = [(l["text"], font(l["size"], l.get("weight", "bold")), ACCENT if l.get("accent") else
                      (MUTED if l.get("muted") else TEXT), l.get("delay", 0.0)) for l in blk["lines"]]
            bg = frame_at(run / f"{blk['bg']}_annotated.mp4", blk.get("bg_t", 1.0)) if blk.get("bg") else None
            emit(text_card(bg, lines, i / FPS, dur + 10, darken=0.72, blur=16) for i in range(n))
    wr.close()

    music = a.music or plan.get("music")
    dur = cv2.VideoCapture(str(silent)).get(cv2.CAP_PROP_FRAME_COUNT) / FPS
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if music:
        vol = plan.get("music_volume", 0.8)
        fo = plan.get("music_fade_out", 2.5)
        af = f"afade=t=in:st=0:d=0.6,afade=t=out:st={max(0, dur - fo):.2f}:d={fo},volume={vol},loudnorm=I=-16:TP=-1.5:LRA=11"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(music), "-filter_complex",
                        f"[1:a]atrim=0:{dur:.3f},{af}[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
        silent.unlink()
    else:
        silent.replace(out)
    print(f"{out}: {dur:.1f}s")


if __name__ == "__main__":
    main()
