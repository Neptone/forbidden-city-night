"""Code-generated textures (PIL + numpy). Every image is drawn here; nothing is
downloaded. Images are cached in blender/cache/tex and loaded by fc.mats."""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'cache', 'tex')
FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
FONT_TC = 3  # Traditional-Chinese glyph forms

# sRGB palette (Ming/Qing official palette approximations)
VERM = np.array([150, 28, 16], float)       # 朱红 lacquer
VERM_D = np.array([105, 18, 12], float)
GOLD = np.array([226, 176, 78], float)
GOLD_D = np.array([150, 104, 36], float)
QING = np.array([22, 52, 112], float)        # 青 (azure blue)
QING_L = np.array([60, 104, 168], float)
LV = np.array([22, 96, 70], float)           # 绿 (malachite green)
LV_L = np.array([66, 146, 112], float)
WHITE = np.array([232, 228, 212], float)
INK = np.array([18, 16, 18], float)
RED = np.array([140, 26, 18], float)


def p(name):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, name)


def save(arr, name, mode='RGB'):
    a = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(a, mode if a.ndim == 3 else 'L').save(p(name))
    return p(name)


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def fbm(h, w, seed=0, octaves=5, base=8):
    """Tileable value-noise fbm in [0,1]."""
    r = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = r.random((n, n))
        g = np.pad(g, ((0, 1), (0, 1)), mode='wrap')
        ys = np.linspace(0, n, h, endpoint=False)
        xs = np.linspace(0, n, w, endpoint=False)
        y0 = ys.astype(int)
        x0 = xs.astype(int)
        fy = ys - y0
        fx = xs - x0
        fy = fy * fy * (3 - 2 * fy)
        fx = fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0]
        b = g[y0][:, x0 + 1]
        c = g[y0 + 1][:, x0]
        d = g[y0 + 1][:, x0 + 1]
        v = (a * (1 - fx) + b * fx) * (1 - fy)[:, None] + (c * (1 - fx) + d * fx) * fy[:, None]
        out += amp * v
        tot += amp
        amp *= 0.5
    return out / tot


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) else t
    return a * (1 - t) + b * t


def grid_xy(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(float)
    return x + 0.5, y + 0.5


# ───────────────────────────────────────────── lattice (三交六椀菱花)
def lattice_fields(x, y, d, ang0=90.0):
    """Distances to three line families of a triangular lattice."""
    ds = []
    for k in range(3):
        a = math.radians(ang0 + 120 * k)
        n = (math.cos(a), math.sin(a))
        s = (x * n[0] + y * n[1]) / d
        ds.append(np.abs(s - np.round(s)) * d)
    return ds


def leaf_texture(kind='door', W=512, H=2048, seed=0):
    """隔扇 (door leaf) or 槛窗 (window leaf). Returns (color, emit-mask, height)."""
    x, y = grid_xy(H, W)
    col = np.zeros((H, W, 3)) + VERM
    emit = np.zeros((H, W))
    hgt = np.full((H, W), 0.85)
    fw = 0.075 * W  # 边梃 width
    rail = 0.022 * H if kind == 'door' else 0.045 * H

    if kind == 'door':
        # vertical layout fractions (top->bottom)
        zones = [('rail', 0.0, 0.03), ('lat', 0.03, 0.585), ('rail', 0.585, 0.605), ('tao', 0.605, 0.655),
                 ('rail', 0.655, 0.675), ('qun', 0.675, 0.895), ('rail', 0.895, 0.915), ('tao', 0.915, 0.955), ('rail', 0.955, 1.0)]
    else:
        zones = [('rail', 0.0, 0.06), ('lat', 0.06, 0.94), ('rail', 0.94, 1.0)]
    inner = (x > fw) & (x < W - fw)
    for kind_z, a, b in zones:
        y0, y1 = a * H, b * H
        band = (y >= y0) & (y < y1)
        m = band & inner
        if kind_z == 'lat':
            d = W * 0.205
            lx, ly = x - W / 2, y - y0
            d1, d2, d3 = lattice_fields(lx, ly, d)
            bw = d * 0.105
            bars = np.maximum.reduce([1 - sstep(bw * 0.8, bw * 1.15, d1), 1 - sstep(bw * 0.8, bw * 1.15, d2), 1 - sstep(bw * 0.8, bw * 1.15, d3)])
            dm = np.maximum.reduce([d1, d2, d3])
            ros = 1 - sstep(d * 0.17, d * 0.21, dm)
            ros_c = 1 - sstep(d * 0.06, d * 0.08, dm)
            # petal rings (六椀): circles around cell centres
            lat = np.clip(bars + ros, 0, 1)
            c = mix(np.broadcast_to(np.array([235, 215, 170.]), col.shape), VERM, lat)
            c = mix(c, GOLD, ros * (1 - ros_c) * 0.9)
            c = mix(c, VERM_D, ros_c)
            col[m] = c[m]
            emit[m] = (1 - lat)[m]
            hgt[m] = (0.15 + 0.6 * lat + 0.15 * ros)[m]
            # inner gilded bead line around lattice panel
            edge = band & inner & ((np.abs(x - fw) < 0.012 * W + 2) | (np.abs(x - (W - fw)) < 0.012 * W + 2) | (np.abs(y - y0) < 3) | (np.abs(y - y1) < 3))
            col[edge] = GOLD
            hgt[edge] = 1.0
        elif kind_z in ('qun', 'tao'):
            cx, cy = W / 2, (y0 + y1) / 2
            rx, ry = (W - 2 * fw) / 2, (y1 - y0) / 2
            col[m] = VERM
            hgt[m] = 0.55
            # gilded border line
            bl = m & ((np.abs(x - fw - 0.03 * W) < 2.5) | (np.abs(x - (W - fw - 0.03 * W)) < 2.5) | (np.abs(y - y0 - 0.03 * W) < 2.5) | (np.abs(y - y1 + 0.03 * W) < 2.5))
            col[bl] = GOLD
            hgt[bl] = 0.8
            if kind_z == 'qun':
                # 团龙 roundel: gold disc with swirl relief
                r = np.hypot((x - cx) / (rx * 0.78), (y - cy) / (ry * 0.62))
                th = np.arctan2(y - cy, x - cx)
                ring = (np.abs(r - 0.92) < 0.05)
                sw = (r < 0.85) & (np.sin(th * 3 + r * 9.0) > 0.25)
                g = m & (ring | sw)
                col[g] = mix(GOLD, GOLD_D, 0.25 * np.sin(r * 30)[g] ** 2)
                hgt[g] = 0.75 + 0.2 * np.cos(r * 12)[g]
                # cloud corners
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        rc = np.hypot(x - (cx + sx * rx * 0.75), y - (cy + sy * ry * 0.78))
                        cc = m & (rc < 0.11 * W) & (np.sin(rc * 0.25) > 0)
                        col[cc] = GOLD
                        hgt[cc] = 0.8
            else:
                r = np.hypot((x - cx) / (rx * 0.55), (y - cy) / (ry * 0.55))
                g = m & (r < 1.0) & (np.cos(r * 8 + np.arctan2(y - cy, x - cx) * 2) > 0.2)
                col[g] = GOLD
                hgt[g] = 0.75
        else:
            col[band] = VERM
            hgt[band] = 1.0
    # frame stiles
    st = ~inner
    col[st] = VERM
    hgt[st] = 1.0
    # gold edge lines on stiles
    gl = (np.abs(x - fw * 0.5) < 2) | (np.abs(x - (W - fw * 0.5)) < 2)
    col[gl] = mix(VERM, GOLD, 0.8)
    # weathering
    n = fbm(H, W, seed, 5, 4)
    col *= (0.88 + 0.24 * n)[..., None]
    return col, emit * 255, hgt * 255


# ───────────────────────────────────────────── 和玺 / 旋子 彩画 (beam painting)
def beam_texture(style='hexi', swap=False, W=2048, H=256, seed=1):
    x, y = grid_xy(H, W)
    u = x / W
    v = y / H
    c1, c2 = (QING, LV) if not swap else (LV, QING)
    c1l, c2l = (QING_L, LV_L) if not swap else (LV_L, QING_L)
    col = np.zeros((H, W, 3)) + c1
    um = np.minimum(u, 1 - u)  # distance from nearest end (0..0.5)
    gold = np.zeros((H, W))
    # 箍头 bands at the ends
    gt = um < 0.045
    col[gt] = c2
    col[(um > 0.012) & (um < 0.033)] = c1
    gold += (np.abs(um - 0.045) < 0.0025) | (np.abs(um - 0.006) < 0.0025)
    # borders top/bottom
    gold += (v < 0.035) | (v > 0.965)
    vv = np.abs(v - 0.5)
    if style == 'hexi':
        # 枋心 with pointed ends (圭线光): centre 0.33..0.67 minus V notch
        fx = 0.5 - um  # 0 at centre .. 0.5 at end
        edge = 0.17 + 0.06 * (vv / 0.5)  # pointed end: wider at top/bottom
        fang = (fx < edge - 0.0) & (vv < 0.40)
        col[fang] = c2
        gold += np.abs(fx - edge) < 0.004
        gold += np.abs(fx - edge - 0.03) < 0.003
        # zig-zag Σ lines in 找头 near 箍头
        z1 = 0.045 + 0.05 + 0.05 * (1 - 2 * vv)
        gold += (np.abs(um - z1) < 0.003)
        # gold dragon in 枋心: sinuous ridge
        s = 0.5 + 0.28 * np.sin((u - 0.5) * 2 * math.pi * 3.0)
        drag = fang & (np.abs(v - s) < 0.06 + 0.02 * np.sin(u * 200)) & (np.abs(fx) < edge - 0.02)
        gold += drag
        pearl = np.hypot((u - 0.5) * W / H, v - 0.5) < 0.08
        gold += pearl & ~drag
        # dragons in 找头 (gold circles + swirls)
        for cu in (0.25, 0.75):
            r = np.hypot((u - cu) * W / H, v - 0.5)
            th = np.arctan2(v - 0.5, (u - cu) * W / H)
            gold += (r < 0.34) & (np.sin(th * 2 + r * 26) > 0.55)
            gold += np.abs(r - 0.38) < 0.012
    else:  # 旋子
        fx = 0.5 - um
        fang = (fx < 0.16) & (vv < 0.36)
        col[fang] = c2
        gold += np.abs(fx - 0.16) < 0.003
        for cu in (0.21, 0.79):
            r = np.hypot((u - cu) * W / H, v - 0.5)
            th = np.arctan2(v - 0.5, (u - cu) * W / H)
            pet = (np.cos(th * 8) * 0.06 + 0.32)
            col[(r < pet) & (r > 0.22)] = c2l
            col[(r < 0.22) & (r > 0.12)] = c1l
            col[r < 0.12] = RED
            col[np.abs(r - pet) < 0.012] = WHITE
            col[np.abs(r - 0.22) < 0.01] = WHITE
            col[np.abs(r - 0.12) < 0.01] = WHITE
            gold += r < 0.05
        # black ink outline of 枋心
        col[np.abs(fx - 0.165) < 0.002] = INK
    gm = np.clip(gold, 0, 1) > 0
    col[gm] = GOLD
    # white powder outlines next to gold lines
    gb = np.array(Image.fromarray((gm * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
    wl = gb & ~gm
    col[wl] = mix(col[wl], WHITE, 0.55)
    n = fbm(H, W, seed, 5, 6)
    col *= (0.86 + 0.26 * n)[..., None]
    return col, gm * 255


def pingban_texture(W=1024, H=128):
    x, y = grid_xy(H, W)
    col = np.zeros((H, W, 3)) + QING
    u = x / H
    v = y / H
    g = (np.abs(np.sin(u * math.pi) * 0.3 + 0.5 - v) < 0.06) | (np.abs(np.sin(u * math.pi + 1.6) * 0.3 + 0.5 - v) < 0.06)
    g |= (v < 0.07) | (v > 0.93)
    col[g] = GOLD
    col *= (0.88 + 0.22 * fbm(H, W, 7, 4, 8))[..., None]
    return col


def ceiling_texture(W=512):
    x, y = grid_xy(W, W)
    u, v = x / W, y / W
    col = np.zeros((W, W, 3)) + LV
    gu = np.minimum(u, 1 - u)
    gv = np.minimum(v, 1 - v)
    frame = (gu < 0.06) | (gv < 0.06)
    col[frame] = QING
    col[(np.abs(gu - 0.06) < 0.006) | (np.abs(gv - 0.06) < 0.006)] = GOLD
    r = np.hypot(u - 0.5, v - 0.5)
    col[r < 0.3] = QING
    col[np.abs(r - 0.3) < 0.012] = GOLD
    th = np.arctan2(v - .5, u - .5)
    col[(r < 0.22) & (np.sin(th * 2 + r * 40) > 0.3)] = GOLD
    col *= (0.85 + 0.25 * fbm(W, W, 9, 4, 4))[..., None]
    return col


# ───────────────────────────────────────────── plaques (匾额), Ming: Chinese only
def plaque_texture(text, W=512, H=1152, seed=3):
    img = Image.new('RGB', (W, H), tuple(int(c) for c in GOLD_D))
    d = ImageDraw.Draw(img)
    fr = int(W * 0.16)
    # carved gilt frame with cloud-dragon relief (stylised)
    rng = np.random.default_rng(seed)
    d.rectangle([0, 0, W - 1, H - 1], fill=tuple(int(c) for c in GOLD))
    for i in range(260):
        cx = rng.uniform(0, W)
        cy = rng.uniform(0, H)
        if fr * 0.9 < cx < W - fr * 0.9 and fr * 0.9 < cy < H - fr * 0.9:
            continue
        r = rng.uniform(8, 26)
        d.ellipse([cx - r, cy - r * 0.7, cx + r, cy + r * 0.7], outline=tuple(int(c) for c in GOLD_D), width=3)
    d.rectangle([fr - 10, fr - 10, W - fr + 10, H - fr + 10], fill=tuple(int(c) for c in GOLD_D))
    d.rectangle([fr - 4, fr - 4, W - fr + 4, H - fr + 4], fill=tuple(int(c) for c in GOLD))
    d.rectangle([fr, fr, W - fr, H - fr], fill=(20, 36, 82))
    n = len(text)
    fs = int(min((W - 2 * fr) * 0.82, (H - 2 * fr) * 0.86 / n))
    font = ImageFont.truetype(FONT, fs, index=FONT_TC)
    tot = fs * n * 1.04
    y0 = H / 2 - tot / 2
    for i, ch in enumerate(text):
        bb = d.textbbox((0, 0), ch, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = W / 2 - tw / 2 - bb[0]
        ty = y0 + i * fs * 1.04 + (fs - th) / 2 - bb[1]
        d.text((tx + 3, ty + 3), ch, font=font, fill=(10, 14, 30))
        d.text((tx, ty), ch, font=font, fill=(236, 190, 90))
    a = np.asarray(img).astype(float)
    a *= (0.9 + 0.18 * fbm(H, W, seed, 4, 4))[..., None]
    return a


# ───────────────────────────────────────────── gate door with studs (门钉)
def gate_door_texture(W=1024, H=2048, rows=9, cols=9):
    x, y = grid_xy(H, W)
    col = np.zeros((H, W, 3)) + VERM
    hgt = np.full((H, W), 0.5)
    m = 0.1
    xs = np.linspace(W * m, W * (1 - m * 0.6), cols)
    ys = np.linspace(H * 0.07, H * 0.93, rows)
    rad = W * 0.034
    for cy in ys:
        for cx in xs:
            r = np.hypot(x - cx, y - cy)
            s = r < rad
            if not s.any():
                continue
            hh = np.sqrt(np.clip(1 - (r / rad) ** 2, 0, 1))
            col[s] = mix(GOLD_D, GOLD, hh[s])
            hgt[s] = 0.5 + 0.5 * hh[s]
    # 铺首 (knocker) near the inner edge at mid height
    cx, cy = W * 0.86, H * 0.53
    r = np.hypot(x - cx, y - cy)
    k = r < W * 0.075
    col[k] = GOLD
    hgt[k] = 0.9
    ring = np.abs(np.hypot(x - cx, y - (cy + W * 0.1)) - W * 0.06) < W * 0.008
    col[ring] = GOLD
    hgt[ring] = 1.0
    col *= (0.85 + 0.3 * fbm(H, W, 11, 5, 4))[..., None]
    return col, hgt * 255


def shanhua_texture(W=1024, H=512):
    x, y = grid_xy(H, W)
    u, v = x / W, y / H
    col = np.zeros((H, W, 3)) + VERM
    g = np.zeros((H, W), bool)
    # 绶带: ring and ribbons
    r = np.hypot((u - 0.5) * 2, (v - 0.62) * 1.0)
    g |= np.abs(r - 0.16) < 0.018
    g |= np.abs(r - 0.10) < 0.012
    for s in (-1, 1):
        ru = 0.5 + s * (0.17 + 0.25 * (v - 0.55)) + 0.03 * np.sin(v * 30)
        g |= (np.abs(u - ru) < 0.012) & (v > 0.55) & (v < 0.95)
    col[g] = GOLD
    col *= (0.85 + 0.25 * fbm(H, W, 13, 4, 4))[..., None]
    return col


# ───────────────────────────────────────────── moon
def moon_texture(S=1024, seed=5):
    """Full moon, near side as seen from the northern hemisphere: the real maria layout
    (Imbrium, Serenitatis, Tranquillitatis, Crisium, Procellarum, Nubium, ...), Tycho rays."""
    x, y = grid_xy(S, S)
    u = (x - S / 2) / (S / 2)
    v = -(y - S / 2) / (S / 2)          # up = +v
    r = np.hypot(u, v)
    n = fbm(S, S, seed, 6, 4)
    n2 = fbm(S, S, seed + 1, 7, 3)
    n3 = fbm(S, S, seed + 2, 9, 2)
    base = 0.80 + 0.12 * (n - 0.5) + 0.06 * (n3 - 0.5)
    # (cx, cy, rx, ry, depth)
    MARIA = [(-0.30, 0.42, 0.30, 0.25, 0.50),   # Imbrium
             (-0.62, 0.05, 0.26, 0.48, 0.42),   # Procellarum
             (-0.45, 0.30, 0.20, 0.25, 0.40),
             (0.22, 0.36, 0.17, 0.16, 0.50),    # Serenitatis
             (0.36, 0.06, 0.21, 0.17, 0.52),    # Tranquillitatis
             (0.74, 0.25, 0.10, 0.08, 0.55),    # Crisium
             (0.60, -0.12, 0.10, 0.18, 0.42),   # Fecunditatis
             (0.40, -0.30, 0.08, 0.08, 0.40),   # Nectaris
             (-0.22, -0.32, 0.18, 0.13, 0.40),  # Nubium
             (-0.50, -0.38, 0.09, 0.08, 0.42),  # Humorum
             (0.02, 0.12, 0.10, 0.08, 0.30),    # Vaporum / Sinus Medii
             (-0.12, 0.70, 0.36, 0.045, 0.25)]  # Frigoris
    maria = np.zeros_like(u)
    for cx, cy, rx, ry, dep in MARIA:
        d = np.hypot((u - cx) / rx, (v - cy) / ry) + 0.9 * (n2 - 0.5) + 0.3 * (n3 - 0.5)
        maria = np.maximum(maria, dep * (1 - sstep(0.55, 1.25, d)) * (0.8 + 0.4 * n3))
    val = base * (1 - maria)
    # rays from Tycho and Copernicus, bright craters
    rng = np.random.default_rng(seed)
    for (cx, cy, R, k) in [(-0.10, -0.70, 1.1, 22), (-0.30, 0.17, 0.45, 14), (-0.55, 0.12, 0.25, 8)]:
        ang = np.arctan2(v - cy, u - cx)
        dd = np.hypot(u - cx, v - cy)
        rays = np.zeros_like(u)
        for a0 in rng.uniform(-np.pi, np.pi, k):
            w = rng.uniform(0.04, 0.09)
            da = np.angle(np.exp(1j * (ang - a0)))
            rays = np.maximum(rays, np.exp(-(da / w) ** 2) * np.exp(-dd / (R * rng.uniform(0.25, 0.7))))
        val += 0.07 * rays * (0.5 + n2) * sstep(0.03, 0.15, dd)
        val += 0.22 * np.exp(-(dd / 0.022) ** 2)
    for i in range(90):
        cx, cy, rr = rng.uniform(-0.95, 0.95), rng.uniform(-0.95, 0.95), rng.uniform(0.006, 0.03)
        d = np.hypot(u - cx, v - cy) / rr
        val += 0.025 * (np.exp(-((d - 1) ** 2) * 10) - 0.3 * np.exp(-d ** 2 * 2))
    limb = np.sqrt(np.clip(1 - r ** 2, 0, 1)) ** 0.18
    val = np.clip(val * limb, 0, 1.2)
    a = (1 - sstep(0.993, 1.0, r))
    rgb = np.stack([val * 255 * 0.99, val * 255 * 0.975, val * 255 * 0.95], -1)
    return np.dstack([np.clip(rgb, 0, 255), a * 255])


# ───────────────────────────────────────────── lantern silk panel (宫灯 painted panel)
def lantern_panel_texture(W=256, H=384, char='福'):
    img = Image.new('RGB', (W, H), (215, 60, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - 1, H - 1], outline=(230, 170, 70), width=10)
    font = ImageFont.truetype(FONT, int(W * 0.62), index=FONT_TC)
    bb = d.textbbox((0, 0), char, font=font)
    d.text((W / 2 - (bb[2] - bb[0]) / 2 - bb[0], H / 2 - (bb[3] - bb[1]) / 2 - bb[1]), char, font=font, fill=(240, 200, 90))
    a = np.asarray(img).astype(float)
    return a


def build_all(force=False):
    """Generate all textures (cached)."""
    out = {}

    def need(n):
        return force or not os.path.exists(p(n))

    if need('leaf_door_col.png'):
        c, e, h = leaf_texture('door')
        save(c, 'leaf_door_col.png'); save(e, 'leaf_door_emit.png'); save(h, 'leaf_door_hgt.png')
    if need('leaf_win_col.png'):
        c, e, h = leaf_texture('window', 512, 1024, seed=2)
        save(c, 'leaf_win_col.png'); save(e, 'leaf_win_emit.png'); save(h, 'leaf_win_hgt.png')
    for nm, st, sw in [('hexi_a', 'hexi', False), ('hexi_b', 'hexi', True), ('xuanzi_a', 'xuanzi', False), ('xuanzi_b', 'xuanzi', True)]:
        if need(nm + '.png'):
            c, g = beam_texture(st, sw, seed=hash(nm) % 100)
            save(c, nm + '.png'); save(g, nm + '_gold.png')
    if need('pingban.png'):
        save(pingban_texture(), 'pingban.png')
    if need('ceiling.png'):
        save(ceiling_texture(), 'ceiling.png')
    if need('gate_door_col.png'):
        c, h = gate_door_texture()
        save(c, 'gate_door_col.png'); save(h, 'gate_door_hgt.png')
    if need('shanhua.png'):
        save(shanhua_texture(), 'shanhua.png')
    if need('moon.png'):
        a = moon_texture()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA').save(p('moon.png'))
    for ch, nm in [('福', 'lan_fu'), ('壽', 'lan_shou'), ('喜', 'lan_xi')]:
        if need(nm + '.png'):
            save(lantern_panel_texture(char=ch), nm + '.png')
    return CACHE


PLAQUES = {
    'huangji_dian': '皇極殿', 'zhongji_dian': '中極殿', 'jianji_dian': '建極殿', 'huangji_men': '皇極門',
    'qianqing_men': '乾清門', 'qianqing_gong': '乾清宮', 'jiaotai_dian': '交泰殿', 'kunning_gong': '坤寧宮',
    'kunning_men': '坤寧門', 'qinan_dian': '欽安殿', 'xuanwu_men': '玄武門', 'wu_men': '午門',
    'duan_men': '端門', 'chengtian_men': '承天門', 'daming_men': '大明門', 'donghua_men': '東華門',
    'xihua_men': '西華門', 'wenhua_dian': '文華殿', 'wuying_dian': '武英殿', 'taimiao': '太廟',
    'zhengyang_men': '正陽門', 'huiji_men': '會極門', 'guiji_men': '歸極門', 'wenzhao_ge': '文昭閣',
    'wucheng_ge': '武成閣', 'jiaotai_men': '交泰門', 'longzong_men': '隆宗門', 'jingyun_men': '景運門',
}


def plaque(key):
    n = f'plaque_{key}.png'
    if not os.path.exists(p(n)):
        save(plaque_texture(PLAQUES[key], seed=abs(hash(key)) % 1000), n)
    return p(n)


if __name__ == '__main__':
    import time
    t = time.time()
    build_all(force=True)
    for k in ('huangji_dian', 'wu_men'):
        plaque(k)
    print('done', time.time() - t)
