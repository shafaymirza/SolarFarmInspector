"""Pass 2b: draw the annotated inspection video (PIL overlays piped straight into ffmpeg)."""
from __future__ import annotations

import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analytics import CRITICAL, OK, WARNING, warp_points

# palette
PANEL_BG = (11, 15, 24, 222)
LINE = (255, 255, 255, 30)
TEXT = (236, 241, 247)
MUTED = (148, 163, 184)
ACCENT = (250, 204, 21)          # solar yellow
CYAN = (34, 211, 238)
SEV_COLORS = {OK: (52, 211, 153), WARNING: (251, 191, 36), CRITICAL: (248, 72, 72)}
SEV_LABEL = {OK: "Healthy", WARNING: "Warning", CRITICAL: "Critical"}

_FONTS = {}


def font(size: int, weight: str = "regular"):
    key = (size, weight)
    if key not in _FONTS:
        names = {"regular": ["segoeui.ttf", "DejaVuSans.ttf"],
                 "semibold": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"],
                 "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf"],
                 "num": ["bahnschrift.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]}[weight]
        for n in names:
            for base in ("C:/Windows/Fonts/", ""):
                try:
                    f = ImageFont.truetype(base + n, size)
                    if weight == "num":
                        try:
                            f.set_variation_by_name("SemiBold")
                        except Exception:
                            pass
                    _FONTS[key] = f
                    break
                except OSError:
                    continue
            if key in _FONTS:
                break
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def money(v: float, cur: str = "USD") -> str:
    sym = {"USD": "$", "EUR": "\u20ac", "GBP": "\u00a3"}.get(cur, cur + " ")
    if v >= 1e6:
        return f"{sym}{v / 1e6:.2f}M"
    if v >= 1e4:
        return f"{sym}{v / 1e3:.1f}k"
    return f"{sym}{v:,.0f}"


class FFmpegWriter:
    def __init__(self, path, size, fps, crf=17):
        import imageio_ffmpeg
        self.p = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
             "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, rgb: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def rounded(d: ImageDraw.ImageDraw, box, r=14, fill=PANEL_BG, outline=LINE, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def chip(d, xy, text, color, f, pad=(8, 3), text_color=(10, 12, 18), alpha=235):
    x, y = xy
    tw = d.textlength(text, font=f)
    h = f.size + 2 * pad[1] + 2
    d.rounded_rectangle((x, y, x + tw + 2 * pad[0], y + h), 5, fill=(*color, alpha))
    d.text((x + pad[0], y + pad[1] - 1), text, font=f, fill=text_color)
    return tw + 2 * pad[0], h


def brackets(d, box, color, w=3, frac=0.28):
    x1, y1, x2, y2 = box
    lx, ly = max(6, (x2 - x1) * frac), max(6, (y2 - y1) * frac)
    for (ax, ay, bx, by) in ((x1, y1, x1 + lx, y1), (x1, y1, x1, y1 + ly), (x2, y1, x2 - lx, y1), (x2, y1, x2, y1 + ly),
                             (x1, y2, x1 + lx, y2), (x1, y2, x1, y2 - ly), (x2, y2, x2 - lx, y2), (x2, y2, x2, y2 - ly)):
        d.line((ax, ay, bx, by), fill=(*color, 255), width=w)


class HudRenderer:
    """Draws panel health, defect boxes, the live stats panel and a mini site map onto frames."""

    def __init__(self, cfg: dict, size: tuple, mode: str, names: list[str], title: str = ""):
        self.cfg = cfg
        self.W, self.H = size
        self.mode = mode
        self.names = names
        self.title = title
        self.types = cfg["defect_types"]
        self.cur = cfg["economics"]["currency"]
        self.s = self.H / 1080.0
        self.kw_disp = 0.0
        self.map_pts = {}            # panel tid -> (ground centre, severity)
        self.map_bounds = None

    def S(self, v):
        return int(round(v * self.s))

    # ------------------------------------------------------------------ overlays on the scene
    def draw_scene(self, d: ImageDraw.ImageDraw, state: dict, show_ids: bool = True):
        f_id = font(self.S(15), "semibold")
        for p in state["panels"]:
            poly = p["poly"]
            if poly is None or len(poly) < 3:
                continue
            col = SEV_COLORS[p["severity"]]
            pts = [tuple(map(float, q)) for q in poly]
            a = 38 if p["severity"] == OK else 80
            d.polygon(pts, fill=(*col, a), outline=(*col, 200 if p["severity"] != OK else 120))
            if p["severity"] != OK:
                d.line(pts + [pts[0]], fill=(*col, 255), width=max(2, self.S(3)))
        # panel ids: label faulty panels always, healthy ones only when they are large enough
        if show_ids:
            widest = {}                     # a panel outlined in several parts gets one label, on the largest part
            for p in state["panels"]:
                if p["poly"] is not None and len(p["poly"]) >= 3:
                    area = float(np.prod(np.ptp(p["poly"], axis=0)))
                    if area > widest.get(p["pid"], (0, None))[0]:
                        widest[p["pid"]] = (area, p)
            for _, p in widest.values():
                poly = p["poly"]
                if poly is None or len(poly) < 3:
                    continue
                x1, y1 = poly.min(0)
                x2, y2 = poly.max(0)
                big = (x2 - x1) > self.S(150) and (y2 - y1) > self.S(40)
                if p["severity"] == OK and not big:
                    continue
                col = SEV_COLORS[p["severity"]]
                txt = p["pid"] if p["severity"] == OK else f"{p['pid']}  {p['health']:.0f}%"
                cx = (x1 + x2) / 2 - d.textlength(txt, font=f_id) / 2 - 7
                chip(d, (max(2, cx), max(2, y1 - f_id.size - 10)), txt, col, f_id, pad=(7, 2), alpha=225)
        f_lab = font(self.S(16), "semibold")
        for o in state["defects"]:
            t = self.types[o["key"]]
            col = t.color
            x1, y1, x2, y2 = map(float, o["box"])
            if x2 < 0 or y2 < 0 or x1 > self.W or y1 > self.H:
                continue
            d.rectangle((x1, y1, x2, y2), outline=(*col, 110 if o["confirmed"] else 70), width=1)
            brackets(d, (x1, y1, x2, y2), col, w=max(2, self.S(3)))
            if o["confirmed"]:
                lab = f"{t.label}  {o['conf']:.2f}"
                tw = d.textlength(lab, font=f_lab)
                ly = y1 - f_lab.size - 10 if y1 > f_lab.size + 14 else y2 + 4
                chip(d, (min(max(2, x1), self.W - tw - 20), ly), lab, col, f_lab, pad=(7, 2))

    # ------------------------------------------------------------------ HUD
    def draw_hud(self, d: ImageDraw.ImageDraw, state: dict, H_ground: np.ndarray | None, t: float):
        S = self.S
        tot = state["totals"]
        W = self.W
        # title bar
        f_t = font(S(24), "bold")
        f_s = font(S(15), "semibold")
        rounded(d, (S(28), S(26), S(28) + S(560), S(26) + S(58)), r=S(14))
        d.ellipse((S(48), S(48), S(62), S(62)), fill=(*ACCENT, 255))
        d.text((S(74), S(36)), "SOLAR FARM INSPECTOR", font=f_t, fill=TEXT)
        badge = "THERMAL IR  |  YOLO11" if self.mode == "thermal" else "RGB DRONE  |  YOLO11"
        chip(d, (S(28) + S(560) - d.textlength(badge, font=f_s) - S(34), S(43)), badge,
             CYAN if self.mode == "rgb" else (251, 146, 60), f_s, pad=(S(9), S(3)))
        if self.title:
            ft = font(S(17), "semibold")
            tw = d.textlength(self.title, font=ft)
            d.rounded_rectangle((S(28), S(92), S(28) + tw + S(28), S(92) + S(32)), S(9), fill=(11, 15, 24, 200))
            d.text((S(42), S(96)), self.title, font=ft, fill=(203, 213, 225))

        # stats panel (right)
        pw = S(400)
        x0, y0 = W - pw - S(28), S(26)
        rows = [k for k in self.names]
        ph = S(330) + S(34) * len(rows)
        rounded(d, (x0, y0, x0 + pw, y0 + ph), r=S(16))
        f_h = font(S(14), "semibold")
        f_big = font(S(54), "num")
        f_mid = font(S(30), "num")
        f_r = font(S(17), "regular")
        d.text((x0 + S(22), y0 + S(18)), "LIVE INSPECTION", font=f_h, fill=MUTED)
        d.ellipse((x0 + pw - S(36), y0 + S(21), x0 + pw - S(24), y0 + S(33)),
                  fill=(248, 72, 72, 255 if int(t * 2) % 2 == 0 else 90))
        # kW lost, eased so the number rolls instead of jumping
        self.kw_disp += (tot["kw"] - self.kw_disp) * 0.18
        if abs(tot["kw"] - self.kw_disp) < 0.001:
            self.kw_disp = tot["kw"]
        d.text((x0 + S(22), y0 + S(42)), f"{self.kw_disp:.2f}", font=f_big, fill=ACCENT)
        kx = x0 + S(22) + d.textlength(f"{self.kw_disp:.2f}", font=f_big) + S(8)
        d.text((kx, y0 + S(72)), "kW lost", font=f_r, fill=MUTED)
        ann = self.kw_disp / max(tot["kw"], 1e-9) * tot["annual_money"] if tot["kw"] else 0.0
        d.text((x0 + S(22), y0 + S(112)), f"{money(ann, self.cur)} / year  |  "
               f"{tot['annual_kwh'] / 1000:.1f} MWh / year", font=f_r, fill=TEXT)
        d.line((x0 + S(20), y0 + S(146), x0 + pw - S(20), y0 + S(146)), fill=LINE, width=1)
        # counters
        for j, (lab, val) in enumerate((("PANEL UNITS", tot["n_panels"]), ("DEFECTS", tot["n_defects"]),
                                         ("CRITICAL", tot["severity"][CRITICAL]))):
            cx = x0 + S(22) + j * S(124)
            d.text((cx, y0 + S(158)), lab, font=f_h, fill=MUTED)
            d.text((cx, y0 + S(178)), f"{val}", font=f_mid,
                   fill=SEV_COLORS[CRITICAL] if lab == "CRITICAL" and val else TEXT)
        d.line((x0 + S(20), y0 + S(226), x0 + pw - S(20), y0 + S(226)), fill=LINE, width=1)
        # per type
        d.text((x0 + S(22), y0 + S(238)), "DEFECTS BY TYPE", font=f_h, fill=MUTED)
        mx = max([1] + list(tot["counts"].values()))
        for j, k in enumerate(rows):
            t_ = self.types[k]
            yy = y0 + S(266) + j * S(34)
            n = tot["counts"].get(k, 0)
            d.ellipse((x0 + S(24), yy + S(6), x0 + S(36), yy + S(18)), fill=(*t_.color, 255))
            d.text((x0 + S(46), yy), t_.label, font=f_r, fill=TEXT if n else MUTED)
            bx = x0 + S(214)
            d.rounded_rectangle((bx, yy + S(7), bx + S(120), yy + S(17)), S(4), fill=(255, 255, 255, 22))
            if n:
                d.rounded_rectangle((bx, yy + S(7), bx + max(S(6), int(S(120) * n / mx)), yy + S(17)), S(4),
                                    fill=(*t_.color, 255))
            d.text((x0 + pw - S(24) - d.textlength(str(n), font=f_r), yy), str(n), font=f_r, fill=TEXT)
        # severity legend
        ly = y0 + S(274) + len(rows) * S(34)
        d.line((x0 + S(20), ly - S(8), x0 + pw - S(20), ly - S(8)), fill=LINE, width=1)
        lx = x0 + S(22)
        for sv in (OK, WARNING, CRITICAL):
            col = SEV_COLORS[sv]
            d.rounded_rectangle((lx, ly + S(10), lx + S(16), ly + S(26)), S(4), fill=(*col, 120), outline=(*col, 255))
            txt = f"{SEV_LABEL[sv]} {tot['severity'][sv]}"
            d.text((lx + S(22), ly + S(6)), txt, font=f_r, fill=TEXT)
            lx += S(22) + d.textlength(txt, font=f_r) + S(20)

        # mini site map (bottom left)
        if H_ground is not None:
            self.draw_minimap(d, state, H_ground)

    def draw_minimap(self, d, state, H_ground):
        S = self.S
        for p in state["panels"]:
            if p["poly"] is None or len(p["poly"]) < 3:
                continue
            c = warp_points(p["poly"].mean(0, keepdims=True), H_ground)[0]
            self.map_pts[p["tid"]] = (c, p["severity"])
        if len(self.map_pts) < 3:
            return
        pts = np.array([v[0] for v in self.map_pts.values()])
        lo, hi = pts.min(0), pts.max(0)
        span = np.maximum(hi - lo, 1)
        mw, mh = S(300), S(190)
        x0, y0 = S(28), self.H - mh - S(70)
        rounded(d, (x0, y0 - S(34), x0 + mw + S(24), y0 + mh + S(14)), r=S(14))
        d.text((x0 + S(14), y0 - S(26)), "SITE MAP", font=font(S(14), "semibold"), fill=MUTED)
        sc = min(mw / span[0], mh / span[1])
        ox = x0 + S(12) + (mw - span[0] * sc) / 2
        oy = y0 + (mh - span[1] * sc) / 2
        r = max(2, S(4))
        cur = {p["tid"] for p in state["panels"]}
        for tid, (c, sv) in sorted(self.map_pts.items(), key=lambda kv: kv[1][1] != OK):
            x = ox + (c[0] - lo[0]) * sc
            y = oy + (c[1] - lo[1]) * sc
            col = SEV_COLORS[sv]
            rr = r + (2 if sv != OK else 0)
            d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=(*col, 255 if tid in cur else 150))

    def render(self, frame_bgr: np.ndarray, state: dict, H_ground: np.ndarray | None, t: float,
               hud: bool = True) -> np.ndarray:
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img, "RGBA")
        self.draw_scene(d, state)
        if hud:
            self.draw_hud(d, state, H_ground, t)
        return np.asarray(img)
