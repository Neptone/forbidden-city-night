"""Code-generated textures (PIL + numpy). Every image is drawn here; nothing is
downloaded. Images are cached in blender/cache/tex and loaded by fc.mats."""
import zlib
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
            bw = d * 0.14
            bars = np.maximum.reduce([1 - sstep(bw * 0.8, bw * 1.15, d1), 1 - sstep(bw * 0.8, bw * 1.15, d2), 1 - sstep(bw * 0.8, bw * 1.15, d3)])
            dm = np.maximum.reduce([d1, d2, d3])
            ros = 1 - sstep(d * 0.17, d * 0.21, dm)
            ros_c = 1 - sstep(d * 0.06, d * 0.08, dm)
            # petal rings (六椀): circles around cell centres
            lat = np.clip(bars + ros, 0, 1)
            c = mix(np.broadcast_to(np.array([235, 215, 170.]), col.shape), VERM, lat)
            c = mix(c, GOLD_D, ros * (1 - ros_c) * 0.75)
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
            iy0, iy1, ix0, ix1 = int(round(y0)), int(round(y1)), int(round(fw)), int(round(W - fw))
            pc, pg = _door_panel(ix1 - ix0, iy1 - iy0, kind_z, seed)
            sub = (slice(iy0, iy1), slice(ix0, ix1))
            g = pg > 0.4
            cs, hs = col[sub], hgt[sub]
            lum = pc.mean(-1) / 255.0
            cs[g] = pc[g]
            hs[g] = (0.66 + 0.3 * lum)[g]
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


def _door_panel(Wp, Hp, kind, seed=0):
    """Gilt carving for a door leaf's 裙板 (kind 'qun': a coiled 团龙 with a pearl in a
    roundel, 如意 clouds in the corners) or 绦环板 ('tao': a petal rosette between two
    cloud scrolls).  Returns (colour HxWx3, gold mask HxW in 0..1)."""
    S = 3
    pt = _Paint(Wp, Hp, S, VERM)
    U = Wp / Hp
    G, D = GOLD, GOLD_D

    def cloud(u, v, R, sd):
        pt.line([(u + sd * R * 0.6, v + R * 0.35), (u + sd * R * 1.5, v + R * 0.55), (u + sd * R * 2.2, v + R * 0.3)], R * 0.35, G, True)
        for du, dv, rr in ((-0.85, 0.1, 0.55), (0.0, -0.3, 0.68), (0.85, 0.1, 0.55)):
            pt.disc(u + sd * du * R, v + dv * R, rr * R, D, True)
            pt.disc(u + sd * du * R, v + dv * R, rr * R * 0.78, G, True)
    if kind == 'qun':
        cu, cv, R = U / 2, 0.5, min(U, 1.0) * 0.4
        ring = [(cu + R * math.cos(a), cv + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]
        pt.line(ring, R * 0.07, D, True)
        pt.line(ring, R * 0.04, G, True)
        a = np.linspace(math.radians(120), math.radians(120 + 320), 60)
        rr = R * np.linspace(0.42, 0.66, 60)
        path = np.stack([cu + rr * np.cos(a), cv + rr * np.sin(a)], 1)
        _dragon(pt, path, R * 0.12, seed=seed)
        _pearl(pt, cu - R * 0.05, cv + R * 0.05, R * 0.1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                cloud(cu + sx * (U / 2 - 0.13), cv + sy * 0.37, 0.07, -sx)
    else:
        cu, cv = U / 2, 0.5
        for k in range(8):
            a = 2 * math.pi * k / 8
            pt.disc(cu + 0.26 * math.cos(a), cv + 0.26 * math.sin(a), 0.14, D, True)
            pt.disc(cu + 0.26 * math.cos(a), cv + 0.26 * math.sin(a), 0.105, G, True)
        pt.disc(cu, cv, 0.2, D, True)
        pt.disc(cu, cv, 0.15, G, True)
        pt.disc(cu, cv, 0.06, D, True)
        for sx in (-1, 1):
            cloud(cu + sx * U * 0.3, 0.52, 0.11, sx)
    col, gm = pt.to_np()
    c = np.asarray(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), 'RGB').resize((Wp, Hp), Image.LANCZOS)).astype(float)
    g = np.asarray(Image.fromarray(np.clip(gm, 0, 255).astype(np.uint8), 'L').resize((Wp, Hp), Image.LANCZOS)).astype(float) / 255.0
    return c, g


# ───────────────────────────────────────────── 和玺 / 旋子 彩画 (beam painting)
class _Paint:
    """Supersampled PIL canvas in beam-height units: u along the beam (0..W/H), v across (0..1).
    Every stroke also writes a gold mask (metallic leaf) and, for structural lines, a line mask
    used for the 叠晕 colour gradation."""

    def __init__(self, W, H, S, bg):
        self.k = H * S
        self.size = (W * S, H * S)
        self.img = Image.new('RGB', self.size, tuple(int(c) for c in bg))
        self.gm = Image.new('L', self.size, 0)
        self.lm = Image.new('L', self.size, 0)
        self._draw()

    def _draw(self):
        self.d, self.g, self.l = ImageDraw.Draw(self.img), ImageDraw.Draw(self.gm), ImageDraw.Draw(self.lm)

    def pt(self, u, v):
        return (float(u) * self.k, float(v) * self.k)

    def poly(self, pts, col, gold=False):
        pp = [self.pt(*q) for q in pts]
        self.d.polygon(pp, fill=tuple(int(c) for c in col))
        self.g.polygon(pp, fill=255 if gold else 0)

    def line(self, pts, w, col, gold=False, struct=False):
        pp = [self.pt(*q) for q in pts]
        ww = max(1, int(round(w * self.k)))
        self.d.line(pp, fill=tuple(int(c) for c in col), width=ww, joint='curve')
        self.g.line(pp, fill=255 if gold else 0, width=ww, joint='curve')
        if struct:
            self.l.line(pp, fill=255, width=ww, joint='curve')

    def disc(self, u, v, r, col, gold=False):
        bb = [self.pt(u - r, v - r), self.pt(u + r, v + r)]
        self.d.ellipse(bb, fill=tuple(int(c) for c in col))
        self.g.ellipse(bb, fill=255 if gold else 0)

    def rect(self, u0, v0, u1, v1, col):
        self.d.rectangle([self.pt(u0, v0), self.pt(u1, v1)], fill=tuple(int(c) for c in col))
        self.g.rectangle([self.pt(u0, v0), self.pt(u1, v1)], fill=0)

    def to_np(self):
        return (np.asarray(self.img).astype(float), np.asarray(self.gm).astype(float))

    def from_np(self, col, gm):
        self.img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), 'RGB')
        self.gm = Image.fromarray(np.clip(gm, 0, 255).astype(np.uint8), 'L')
        self._draw()

    def mirror(self):
        """Copy the left half, flipped, onto the right half (painted beams are symmetric)."""
        w, h = self.size
        for im in (self.img, self.gm, self.lm):
            im.paste(im.crop((0, 0, w // 2, h)).transpose(Image.FLIP_LEFT_RIGHT), (w // 2, 0))
        self._draw()


def _dragon(pt, path, r0, seed=0):
    """Gilt dragon (行龙/升龙) drawn along a tail-to-head path: scaled body with a dark
    outline, dorsal spines, four clawed legs with elbow flames, horned head with an open
    mouth, mane and whiskers, flame wisps around the body."""
    P_ = np.asarray(path, float)
    n = len(P_)
    t = np.linspace(0, 1, n)
    tan = np.gradient(P_, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None] + 1e-9
    nor = np.stack([tan[:, 1], -tan[:, 0]], 1)
    if nor[:, 1].mean() > 0:
        nor = -nor                       # dorsal side faces up
    r = r0 * (0.16 + 0.84 * np.clip(t / 0.7, 0, 1) ** 0.6)
    r[t > 0.88] *= 0.86
    rg = np.random.default_rng(seed)
    G, D = GOLD, GOLD_D
    for i in range(3, n - 5, 3):         # dorsal spines, swept back
        p, a, s = P_[i], tan[i], nor[i]
        pt.poly([p + s * r[i] * 0.7 + a * r[i] * 0.6, p + s * r[i] * 2.0 - a * r[i] * 0.8,
                 p + s * r[i] * 0.7 - a * r[i] * 0.6], D, True)
    for tl, side in ((0.3, -1), (0.4, 1), (0.66, -1), (0.76, 1)):
        i = int(tl * (n - 1))
        p, a, s = P_[i], tan[i], nor[i] * side
        knee = p + s * r0 * 1.75 + a * r0 * 0.7
        foot = knee + s * r0 * 0.75 - a * r0 * 0.85
        pt.line([p, knee, foot], r0 * 0.78, D, True)
        pt.line([p, knee, foot], r0 * 0.5, G, True)
        d = (foot - knee) / (np.linalg.norm(foot - knee) + 1e-9)
        for ang in (-0.75, 0.0, 0.75):
            c, sn = math.cos(ang), math.sin(ang)
            dd = np.array([d[0] * c - d[1] * sn, d[0] * sn + d[1] * c])
            pt.line([foot, foot + dd * r0 * 0.6], r0 * 0.17, D, True)
        pt.line([knee, knee - a * r0 * 0.6 + s * r0 * 0.35, knee - a * r0 * 1.2 + s * r0 * 0.1,
                 knee - a * r0 * 1.5 + s * r0 * 0.4], r0 * 0.13, G, True)
    for i in range(n):
        pt.disc(*P_[i], r[i] * 1.24, D, True)
    for i in range(n):
        pt.disc(*P_[i], r[i], G, True)
    for i in range(2, n - 3, 2):         # scales: chevrons pointing at the tail
        p, a, s = P_[i], tan[i], nor[i]
        pt.line([p + s * r[i] * 0.8, p - a * r[i] * 0.4, p - s * r[i] * 0.8], max(r[i] * 0.11, 0.003), D, True)
    for i in range(1, n - 2):            # pale belly plates
        p, s = P_[i], nor[i]
        pt.disc(*(p - s * r[i] * 0.55), r[i] * 0.22, (236, 206, 130), True)
    p, a, s = P_[-1] + tan[-1] * r[-1] * 0.3, tan[-1], nor[-1]
    h = r0 * 1.05

    def L(pts):
        return [p + a * x * h + s * y * h for x, y in pts]
    for y0 in (-0.7, -0.2, 0.3, 0.8):    # mane flames streaming back
        pts = L([(0.3, y0), (-0.5, y0 * 1.3 + 0.35), (-1.1, y0 * 1.2 + 0.1), (-1.7, y0 * 1.5 + 0.5)])
        pt.line(pts, h * 0.28, D, True)
        pt.line(pts, h * 0.16, G, True)
    pts = L([(0.8, 1.15), (-0.2, 1.95), (-1.05, 2.0)])   # antler
    pt.line(pts, h * 0.32, D, True)
    pt.line(pts, h * 0.19, G, True)
    pt.line(L([(-0.1, 1.9), (-0.3, 2.5)]), h * 0.16, G, True)
    head = L([(0, 0.95), (0.5, 1.35), (1.1, 1.25), (1.7, 1.05), (2.5, 0.95), (2.85, 0.7), (2.7, 0.35),
              (1.6, 0.25), (1.1, 0.0), (1.7, -0.3), (2.45, -0.5), (2.5, -0.75), (1.5, -0.95), (0.6, -1.05), (0, -0.9)])
    cen = np.mean(head, 0)
    pt.poly([cen + (q - cen) * 1.13 for q in head], D, True)
    pt.poly(head, G, True)
    pt.poly(L([(1.15, 0.02), (2.6, 0.3), (2.35, -0.42)]), (120, 22, 16))
    pt.disc(*L([(1.3, 0.7)])[0], h * 0.21, WHITE)
    pt.disc(*L([(1.37, 0.7)])[0], h * 0.11, INK)
    for pts in ([(2.75, 0.75), (3.3, 1.45), (3.05, 2.05), (2.55, 2.3)], [(2.35, -0.65), (2.95, -1.35), (2.7, -1.95)]):
        pt.line(L(pts), h * 0.08, G, True)
    for i in rg.choice(np.arange(4, n - 6), 5, replace=False):
        sd = nor[i] * rg.choice([-1, 1])
        b0 = P_[i] + sd * r0 * 2.7
        pt.line([b0 + tan[i] * r0 * x + sd * r0 * y for x, y in ((0, 0), (-0.4, 0.3), (-0.2, 0.7), (-0.7, 1.0), (-0.5, 1.5))],
                r0 * 0.14, G, True)


def _pearl(pt, u, v, R):
    """火焰宝珠: the flaming pearl between two dragons."""
    for k in range(12):
        a0 = 2 * math.pi * k / 12
        pts = [(u + math.cos(a0 + 0.35 * j) * R * (1.1 + 0.32 * j), v + math.sin(a0 + 0.35 * j) * R * (1.1 + 0.32 * j))
               for j in range(5)]
        pt.line(pts, R * 0.2, GOLD_D, True)
        pt.line(pts, R * 0.12, GOLD, True)
    pt.disc(u, v, R * 1.14, GOLD_D, True)
    pt.disc(u, v, R, (196, 64, 40))
    pt.disc(u - R * 0.3, v - R * 0.3, R * 0.3, (238, 196, 160))


def _rosette(col, gm, k, cu, cv, R, c_in, c_out, N1=6, N2=10, rot=0.0):
    """旋花 whirl flower: gilt eye (旋眼), whirling inner petals (头路瓣) and a scalloped
    outer ring (二路瓣), each petal shaded light-to-dark (叠晕) with white and ink outlines."""
    Hh, Ww = gm.shape
    x0, x1 = max(int((cu - R * 1.1) * k), 0), min(int((cu + R * 1.1) * k) + 1, Ww)
    y0, y1 = max(int((cv - R * 1.1) * k), 0), min(int((cv + R * 1.1) * k) + 1, Hh)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    du, dv = (xx + 0.5) / k - cu, (yy + 0.5) / k - cv
    r = np.hypot(du, dv) / R
    th = np.arctan2(dv, du) - rot
    rout = 0.84 + 0.16 * np.abs(np.cos(N2 * th / 2))
    inside = r < rout + 0.035
    ph1 = (th * N1 / (2 * math.pi) + 1.3 * r) % 1.0
    ph2 = (th * N2 / (2 * math.pi) - 0.9 * r) % 1.0
    sub = col[y0:y1, x0:x1]
    g = gm[y0:y1, x0:x1]
    lt_in, lt_out = np.clip(c_in + 95, 0, 255), np.clip(c_out + 95, 0, 255)
    ring1 = (r >= 0.2) & (r < 0.52)
    ring2 = (r >= 0.52) & (r < rout)
    c1 = mix(lt_in, c_in, sstep(0.0, 0.85, ph1))
    c2 = mix(lt_out, c_out, sstep(0.0, 0.9, ph2))
    sub[ring1] = c1[ring1]
    sub[ring2] = c2[ring2]
    white = (ring1 & (ph1 < 0.07)) | (ring2 & (ph2 < 0.06)) | (np.abs(r - 0.52) < 0.022) | (np.abs(r - 0.2) < 0.022)
    sub[white] = WHITE
    ink = inside & (r >= rout)
    sub[ink] = INK
    eye = r < 0.18
    sub[eye] = GOLD
    g[eye] = 255
    g[inside & ~eye] = 0
    col[y0:y1, x0:x1] = sub
    gm[y0:y1, x0:x1] = g


def beam_texture(style='hexi', swap=False, W=2048, H=256, seed=1):
    """One bay of painted beam, u along the beam. 'hexi': 箍头 + 盒子, Σ-shaped 圭线光,
    升龙 in the 找头 and two 行龙 chasing the flaming pearl in the 枋心. 'xuanzi': Ming
    旋子彩画 (金线大点金) with 一整二破 whirl flowers and a dragon (a) or brocade (b) 枋心.
    Drawn on the left half and mirrored. Returns (rgb 0..255, gold mask 0..255)."""
    S = 2
    A = W / H
    HALF = A / 2
    c1, c2 = (QING, LV) if not swap else (LV, QING)
    pt = _Paint(W, H, S, c1)
    G = GOLD
    lw = 0.024
    if style == 'hexi':
        pt.rect(0.04, 0, 0.30, 1, c2)
        pt.rect(1.08, 0, 1.30, 1, c2)
        for tri in ([(0.30, 0.04), (0.69, 0.04), (0.30, 0.5)], [(0.69, 0.04), (1.08, 0.04), (1.08, 0.5)],
                    [(0.30, 0.96), (0.69, 0.96), (0.30, 0.5)], [(0.69, 0.96), (1.08, 0.96), (1.08, 0.5)]):
            pt.poly(tri, c2)
        sig = [(1.30, 0.04), (1.52, 0.27), (1.41, 0.5), (1.52, 0.73), (1.30, 0.96)]
        cha = [(2.53, 0.04), (2.28, 0.5), (2.53, 0.96)]
        fx = [(2.70, 0.12), (2.45, 0.5), (2.70, 0.88)]
        pt.poly(sig + cha[::-1], c2)
        pt.poly(fx + [(HALF + 0.02, 0.88), (HALF + 0.02, 0.12)], c1)
        for u in (0.04, 0.30, 1.08, 1.30):
            pt.line([(u, 0), (u, 1)], lw, G, True, True)
        for v in (0.035, 0.965):
            pt.line([(0, v), (HALF + 0.02, v)], lw, G, True, True)
        for v in (0.12, 0.88):
            pt.line([(2.70, v), (HALF + 0.02, v)], lw * 0.8, G, True, True)
        pt.line([(0.69, 0.06), (1.05, 0.5), (0.69, 0.94), (0.33, 0.5), (0.69, 0.06)], lw * 0.8, G, True, True)
        pt.line(sig, lw, G, True, True)
        pt.line(cha, lw, G, True, True)
        pt.line(fx, lw, G, True, True)
        th = np.linspace(0.75 * math.pi, 0.75 * math.pi + 1.7 * math.pi, 46)
        rad = np.linspace(0.06, 0.26, 46)
        _dragon(pt, np.stack([0.69 + rad * np.cos(th) * 0.95, 0.5 + rad * np.sin(th)], 1)[::-1], 0.032, seed + 1)
        t = np.linspace(0, 1, 44)
        _dragon(pt, np.stack([1.62 + 0.40 * t + 0.07 * np.sin(2 * math.pi * 1.1 * t),
                              0.80 - 0.52 * t + 0.07 * np.sin(2 * math.pi * 1.4 * t)], 1), 0.046, seed + 2)
        t = np.linspace(0, 1, 60)
        _dragon(pt, np.stack([2.86 + 0.76 * t, 0.5 + 0.18 * np.sin(2 * math.pi * 1.15 * t + 0.9) * (1 - 0.3 * t)], 1),
                0.06, seed + 3)
        _pearl(pt, HALF, 0.47, 0.072)
    else:
        cha = [(1.64, 0.04), (1.42, 0.5), (1.64, 0.96)]
        fx = [(1.78, 0.12), (1.56, 0.5), (1.78, 0.88)]
        pt.poly(cha + [(HALF + 0.02, 0.96), (HALF + 0.02, 0.04)], c2)
        pt.poly(fx + [(HALF + 0.02, 0.88), (HALF + 0.02, 0.12)], c1)
        col, gm = pt.to_np()
        k = pt.k
        _rosette(col, gm, k, 0.30, 0.27, 0.25, c2, c1, rot=0.3)
        _rosette(col, gm, k, 0.30, 0.73, 0.25, c2, c1, rot=-0.3)
        _rosette(col, gm, k, 0.87, 0.50, 0.335, c2, c1, rot=0.0)
        _rosette(col, gm, k, 1.30, 0.035, 0.24, c2, c1, rot=0.5)
        _rosette(col, gm, k, 1.30, 0.965, 0.24, c2, c1, rot=-0.5)
        if swap:                       # 锦枋心: gilt lattice brocade
            fm = Image.new('L', pt.size, 0)
            ImageDraw.Draw(fm).polygon([pt.pt(*q) for q in fx + [(HALF + 0.02, 0.88), (HALF + 0.02, 0.12)]], fill=255)
            fm = np.asarray(fm) > 127
            yy, xx = np.mgrid[0:fm.shape[0], 0:fm.shape[1]].astype(float)
            uu, vv = xx / k, yy / k
            a_, b_ = (uu / 0.19 + vv / 0.19) % 1.0, (uu / 0.19 - vv / 0.19) % 1.0
            latt = fm & ((np.abs(a_ - 0.5) < 0.045) | (np.abs(b_ - 0.5) < 0.045))
            dots = fm & (np.hypot(a_ - 0.0, b_ - 0.0) < 0.12) | fm & (np.hypot(a_ - 1, b_ - 1) < 0.12) | \
                fm & (np.hypot(a_ - 1, b_) < 0.12) | fm & (np.hypot(a_, b_ - 1) < 0.12)
            col[latt | dots] = GOLD
            gm[latt | dots] = 255
        pt.from_np(col, gm)
        pt.rect(0.04, 0, 0.30, 1, c2)
        for u in (0.04, 0.30):
            pt.line([(u, 0), (u, 1)], lw, G, True, True)
        for v in (0.035, 0.965):
            pt.line([(0, v), (HALF + 0.02, v)], lw, G, True, True)
        for v in (0.12, 0.88):
            pt.line([(1.78, v), (HALF + 0.02, v)], lw * 0.8, G, True, True)
        pt.line(cha, lw, G, True, True)
        pt.line(fx, lw, G, True, True)
        for (u, v) in ((0.58, 0.1), (0.58, 0.9), (1.08, 0.2), (1.08, 0.8)):   # 菱角地 gilt dots
            pt.disc(u, v, 0.03, G, True)
        if not swap:
            t = np.linspace(0, 1, 60)
            # (a bold body filling the panel, as painted: thin gilt lines read as squiggles at a distance)
            _dragon(pt, np.stack([1.98 + 1.62 * t, 0.5 + 0.13 * np.sin(2 * math.pi * 1.6 * t + 0.9) * (1 - 0.3 * t)], 1),
                    0.08, seed + 3)
            _pearl(pt, HALF, 0.47, 0.07)
    pt.mirror()
    col, gm = pt.to_np()
    lm = np.asarray(pt.lm.filter(ImageFilter.GaussianBlur(7 * S))).astype(float) / 255.0
    g = gm > 127
    near = np.clip(lm * 2.4, 0, 0.55)[..., None]
    col = np.where(g[..., None], col, col * (1 - near) + np.clip(col + 80, 0, 255) * near)
    sl = np.asarray(pt.lm) > 127
    dil = np.asarray(Image.fromarray((sl * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(4 * S + 1))) > 127
    wl = dil & ~g
    col[wl] = mix(col[wl], WHITE, 0.6)
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), 'RGB').resize((W, H), Image.LANCZOS)
    gmi = Image.fromarray(np.clip(gm, 0, 255).astype(np.uint8), 'L').resize((W, H), Image.LANCZOS)
    col = np.asarray(img).astype(float)
    n = fbm(H, W, seed, 5, 6)
    col *= (0.86 + 0.26 * n)[..., None]
    return col, np.asarray(gmi).astype(float)


def pingban_texture(W=1024, H=128):
    """平板枋: alternating 青 and 绿 segments, each carrying a gilt 降魔云 (a three-lobed
    cloud head with curling tails), between gilt border lines."""
    S = 3
    pt = _Paint(W, H, S, QING)
    U = W / H
    seg = 1.0
    for k in range(int(math.ceil(U / seg))):
        u0 = k * seg
        pt.rect(u0, 0, u0 + seg, 1, LV if k % 2 else QING)
        cu, sd = u0 + seg / 2, (1 if k % 2 else -1)
        for du, dv, rr in ((-0.2, 0.56, 0.13), (0.0, 0.42, 0.16), (0.2, 0.56, 0.13)):
            pt.disc(cu + du, dv, rr * 1.25, GOLD_D, True)
        for du, dv, rr in ((-0.2, 0.56, 0.13), (0.0, 0.42, 0.16), (0.2, 0.56, 0.13)):
            pt.disc(cu + du, dv, rr, GOLD, True)
        tail = [(cu + sd * 0.25, 0.66), (cu + sd * 0.38, 0.74), (cu + sd * 0.45, 0.62), (cu + sd * 0.4, 0.55)]
        pt.line(tail, 0.06, GOLD, True)
        pt.line([(u0, 0.12), (u0, 0.88)], 0.035, GOLD, True)
        for du, dv in ((-0.2, 0.56), (0.0, 0.42), (0.2, 0.56)):
            pt.line([(cu + du + 0.06 * math.cos(a), dv + 0.06 * math.sin(a)) for a in np.linspace(0, 5.5, 10)], 0.018, GOLD_D, True)
    pt.rect(0, 0, U, 0.075, GOLD)
    pt.rect(0, 0.925, U, 1.0, GOLD)
    col, gm = pt.to_np()
    col = np.asarray(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), 'RGB').resize((W, H), Image.LANCZOS)).astype(float)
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
    """A gilt-framed plaque: an upright 豎匾 (characters top to bottom) when H > W, a 橫匾
    (characters right to left) when W > H."""
    img = Image.new('RGB', (W, H), tuple(int(c) for c in GOLD_D))
    d = ImageDraw.Draw(img)
    fr = int(min(W, H) * 0.16)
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
    horiz = W > H
    if horiz:
        fs = int(min((H - 2 * fr) * 0.82, (W - 2 * fr) * 0.86 / n))
    else:
        fs = int(min((W - 2 * fr) * 0.82, (H - 2 * fr) * 0.86 / n))
    font = ImageFont.truetype(FONT, fs, index=FONT_TC)
    tot = fs * n * 1.04
    y0 = H / 2 - tot / 2
    x0 = W / 2 + tot / 2
    for i, ch in enumerate(text):
        bb = d.textbbox((0, 0), ch, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if horiz:
            tx = x0 - (i + 1) * fs * 1.04 + (fs - tw) / 2 - bb[0]
            ty = H / 2 - th / 2 - bb[1]
        else:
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
    """山花 gable board: vermilion, with 金錢綬帶 carved in relief and gilt - coins strung on broad
    silk ribbons that tie in a bow over the topmost coin and loop outward to the gable's feet.
    Returns (colour, gold mask).  u 0..W/H across, v 0 at the ridge, 1 at the foot."""
    pt = _Paint(W, H, 2, VERM)
    U = W / H / 2                                     # centre line

    def ribbon(ctrl, w, n=70):
        """A flat ribbon: shaded edge, gilt face, a groove down the middle, both halves of the board."""
        q = _catmull(ctrl, n)
        for sg in (-1, 1):
            pts = [(U + sg * x, y) for x, y in q]
            pt.line([(x + 0.006, y + 0.008) for x, y in pts], w * 1.5, VERM_D * 0.55)
            pt.line(pts, w * 1.3, GOLD_D * 0.7, True)
            pt.line(pts, w, GOLD, True)
            pt.line(pts, w * 0.16, GOLD_D * 0.8, True)

    def coin(u, v, R):
        pt.disc(u + 0.006, v + 0.01, R * 1.16, VERM_D * 0.55)
        pt.disc(u, v, R * 1.12, GOLD_D * 0.7, True)
        pt.disc(u, v, R, GOLD, True)
        pt.disc(u, v, R * 0.82, GOLD_D, True)
        pt.disc(u, v, R * 0.74, GOLD, True)
        q = R * 0.27
        pt.rect(u - q, v - q, u + q, v + q, VERM_D)
        for a in range(4):                            # four raised characters round the hole
            an = a * math.pi / 2
            pt.disc(u + math.cos(an) * R * 0.52, v + math.sin(an) * R * 0.52, R * 0.1, GOLD_D, True)
    w = 0.03
    # the outer tails: from the lower coins out along the foot of the gable, curling at the ends
    ribbon([(0.3, 0.72), (0.4, 0.62), (0.5, 0.72), (0.47, 0.86), (0.6, 0.93), (0.72, 0.84), (0.82, 0.92), (0.92, 0.955)], w)
    ribbon([(0.3, 0.76), (0.38, 0.9), (0.5, 0.955), (0.62, 0.86), (0.7, 0.945), (0.8, 0.965)], w * 0.8)
    # the great loops between the top coin and the lower pair
    ribbon([(0.05, 0.47), (0.16, 0.4), (0.27, 0.46), (0.3, 0.58), (0.22, 0.66), (0.13, 0.6), (0.15, 0.5), (0.25, 0.53), (0.3, 0.7)], w)
    # inner tails crossing below the top coin
    ribbon([(0.02, 0.5), (0.09, 0.62), (0.03, 0.74), (0.1, 0.86), (0.2, 0.8), (0.3, 0.74)], w * 0.9)
    ribbon([(0.0, 0.8), (0.07, 0.93), (0.17, 0.95), (0.24, 0.88)], w * 0.8)
    # the bow over the top coin
    ribbon([(0.01, 0.42), (0.07, 0.3), (0.05, 0.2), (0.012, 0.26), (0.0, 0.36)], w * 0.85)
    ribbon([(0.02, 0.4), (0.12, 0.33), (0.13, 0.25), (0.08, 0.26)], w * 0.7)
    coin(U, 0.45, 0.075)
    for sg in (-1, 1):
        coin(U + sg * 0.3, 0.74, 0.066)
    coin(U, 0.84, 0.058)
    col, gm = pt.to_np()
    col = np.asarray(Image.fromarray(col.astype(np.uint8), 'RGB').resize((W, H), Image.LANCZOS)).astype(float)
    gm = np.asarray(Image.fromarray(gm.astype(np.uint8), 'L').resize((W, H), Image.LANCZOS)).astype(float)
    col *= (0.85 + 0.25 * fbm(H, W, 13, 4, 4))[..., None]
    return col, gm


# ───────────────────────────────────────────── painted silk for the festival lantern archway
SILK_GRID = (3, 2)                                    # cells across, down


def silk_panels_texture(W=1152, H=768, seed=9):
    """Six painted silk panels (牡丹 蓮花 梅花 / 雲鶴 遊魚 雲龍) for lanterns built as boxes: ink
    outlines and thin pigment on silk, a gilt line inside the frame.  Drawn to be lit from behind."""
    pt = _Paint(W, H, 2, (230, 205, 160))
    rg = np.random.default_rng(seed)
    S = 0.5                                           # cell size in canvas units (canvas height = 1)
    INK_ = np.array([40, 26, 20], float)

    def cell(i, j):
        return lambda x, y: ((i + x) * S, (j + y) * S)

    def blob(c, pts, col, edge=INK_, e=1.12):
        """A closed shape with an ink outline."""
        q = np.array(pts, float)
        m_ = q.mean(0)
        pt.poly([c(*(m_ + (p_ - m_) * e)) for p_ in q], edge)
        pt.poly([c(*p_) for p_ in q], col)

    def leaf(c, p0, p1, w, col, vein=True):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        nn = np.array([-d[1], d[0]])
        t = np.linspace(0, 1, 12)
        off = np.sin(np.pi * t ** 0.8) * w / max(np.linalg.norm(d), 1e-6)
        a_ = [p0 + d * tt + nn * oo for tt, oo in zip(t, off)]
        b_ = [p0 + d * tt - nn * oo for tt, oo in zip(t[::-1], off[::-1])]
        blob(c, a_ + b_, col, e=1.08)
        if vein:
            pt.line([c(*p0), c(*(p0 + d * 0.9))], 0.004, np.asarray(col, float) * 0.55)

    def stroke(c, ctrl, w, col, n=40):
        pt.line([c(*q) for q in _catmull(ctrl, n)], w * S, col)

    def cloud(c, x, y, R, col, edge):
        for (dx, dy, rr) in ((-1.0, 0.1, 0.6), (0.0, -0.35, 0.8), (1.0, 0.1, 0.6), (0.0, 0.2, 0.7)):
            pt.disc(*c(x + dx * R, y + dy * R), rr * R * S * 1.12, edge)
        for (dx, dy, rr) in ((-1.0, 0.1, 0.6), (0.0, -0.35, 0.8), (1.0, 0.1, 0.6), (0.0, 0.2, 0.7)):
            pt.disc(*c(x + dx * R, y + dy * R), rr * R * S, col)
        for dx in (-0.5, 0.5):
            ring = [c(x + (dx + 0.32 * math.cos(a)) * R, y + 0.32 * math.sin(a) * R) for a in np.linspace(0.4, 5.6, 12)]
            pt.line(ring, 0.05 * R * S, edge)
    grounds = {(0, 0): (236, 214, 168), (1, 0): (206, 216, 178), (2, 0): (176, 30, 18), (0, 1): (92, 138, 158), (1, 1): (238, 218, 172), (2, 1): (164, 26, 16)}
    for (i, j), g in grounds.items():
        pt.rect(i * S, j * S, (i + 1) * S, (j + 1) * S, g)
    # 牡丹: two full peonies on leafy stems
    c = cell(0, 0)
    LEAF, LEAF2 = (44, 104, 58), (84, 132, 62)
    stroke(c, [(0.5, 0.98), (0.46, 0.8), (0.4, 0.62), (0.38, 0.45)], 0.02, (88, 74, 36))
    stroke(c, [(0.48, 0.86), (0.6, 0.78), (0.7, 0.7)], 0.017, (88, 74, 36))
    for p0, p1, ww, cc in (((0.44, 0.78), (0.16, 0.86), 0.055, LEAF), ((0.42, 0.7), (0.12, 0.66), 0.05, LEAF2), ((0.5, 0.84), (0.72, 0.95), 0.05, LEAF),
                           ((0.62, 0.76), (0.92, 0.88), 0.05, LEAF2), ((0.42, 0.62), (0.68, 0.5), 0.045, LEAF), ((0.36, 0.5), (0.1, 0.38), 0.05, LEAF),
                           ((0.72, 0.66), (0.94, 0.56), 0.045, LEAF)):
        leaf(c, p0, p1, ww, cc)

    def peony(x, y, R):
        for ring, (k, rr, pr, col) in enumerate(((9, 0.74, 0.4, (196, 56, 60)), (8, 0.5, 0.36, (216, 92, 88)), (6, 0.27, 0.3, (232, 140, 124)), (3, 0.08, 0.2, (240, 186, 150)))):
            for q in range(k):
                a = 2 * math.pi * (q + 0.5 * (ring % 2)) / k + ring * 0.4
                px, py = x + math.cos(a) * rr * R, y + math.sin(a) * rr * R * 0.88
                pt.disc(*c(px, py), pr * R * S * 1.13, (120, 26, 34))
                pt.disc(*c(px, py), pr * R * S, col)
        for q in range(9):
            a = q * 2.4
            pt.disc(*c(x + math.cos(a) * 0.12 * R, y + math.sin(a) * 0.1 * R), 0.04 * R * S, GOLD)
    peony(0.38, 0.34, 0.23)
    peony(0.74, 0.62, 0.15)
    # 蓮花: a lotus over its leaves, water lines below
    c = cell(1, 0)
    for k_, yy in enumerate((0.82, 0.88, 0.94)):
        stroke(c, [(0.06, yy), (0.28, yy - 0.02), (0.5, yy + 0.015), (0.74, yy - 0.02), (0.94, yy)], 0.009, (70, 120, 130))
    for (x, y, rx, ry, cc) in ((0.24, 0.68, 0.2, 0.09, (40, 100, 66)), (0.78, 0.74, 0.17, 0.07, (66, 122, 72))):
        stroke(c, [(x, y), (x + 0.04, y + 0.2)], 0.014, (74, 96, 44))
        blob(c, [(x + rx * math.cos(a), y + ry * math.sin(a) * (1.0 + 0.12 * math.sin(5 * a))) for a in np.linspace(0, 2 * math.pi, 28)[:-1]], cc, e=1.07)
        for a in np.linspace(0, 2 * math.pi, 11)[:-1]:
            pt.line([c(x, y), c(x + rx * 0.88 * math.cos(a), y + ry * 0.88 * math.sin(a))], 0.0032, (22, 60, 40))
    stroke(c, [(0.52, 0.5), (0.53, 0.72), (0.5, 0.9)], 0.018, (74, 96, 44))
    for dx, h_, ww, cc in ((-0.27, 0.16, 0.07, (226, 120, 124)), (0.27, 0.16, 0.07, (226, 120, 124)), (-0.17, 0.27, 0.075, (236, 150, 146)), (0.17, 0.27, 0.075, (236, 150, 146)),
                           (0.0, 0.34, 0.085, (246, 192, 178))):
        leaf(c, (0.52 + dx * 0.12, 0.54), (0.52 + dx, 0.54 - h_), ww, cc, vein=False)
        pt.line([c(0.52 + dx * 0.2, 0.52), c(0.52 + dx * 0.8, 0.54 - h_ * 0.75)], 0.0036, (180, 70, 86))
    blob(c, [(0.4, 0.52), (0.64, 0.52), (0.6, 0.6), (0.52, 0.62), (0.44, 0.6)], (226, 120, 124), e=1.06)
    # 梅花: gilt plum on vermilion silk
    c = cell(2, 0)
    B1 = (210, 160, 72)
    for ctrl, ww in (([(0.04, 0.94), (0.24, 0.76), (0.34, 0.54), (0.56, 0.4), (0.7, 0.18), (0.88, 0.1)], 0.03), ([(0.34, 0.56), (0.24, 0.38), (0.28, 0.2), (0.2, 0.1)], 0.018),
                     ([(0.54, 0.42), (0.74, 0.46), (0.9, 0.38)], 0.016), ([(0.24, 0.76), (0.46, 0.8), (0.64, 0.72), (0.82, 0.78)], 0.018)):
        stroke(c, ctrl, ww * 1.5, (92, 12, 8))
        stroke(c, ctrl, ww, B1)
    for (x, y, R) in ((0.28, 0.24, 0.07), (0.2, 0.42, 0.055), (0.44, 0.48, 0.075), (0.68, 0.24, 0.07), (0.8, 0.44, 0.06), (0.62, 0.74, 0.07), (0.86, 0.14, 0.05), (0.42, 0.78, 0.055), (0.8, 0.78, 0.045), (0.14, 0.84, 0.05)):
        a0 = rg.uniform(0, 6)
        for q in range(5):
            a = a0 + q * 2 * math.pi / 5
            pt.disc(*c(x + math.cos(a) * R * 0.62, y + math.sin(a) * R * 0.62), R * 0.5 * S, (92, 12, 8))
        for q in range(5):
            a = a0 + q * 2 * math.pi / 5
            pt.disc(*c(x + math.cos(a) * R * 0.62, y + math.sin(a) * R * 0.62), R * 0.42 * S, (244, 214, 150))
        pt.disc(*c(x, y), R * 0.2 * S, (200, 110, 40))
    # 雲鶴: a crane among clouds on blue silk
    c = cell(0, 1)
    for (x, y, R) in ((0.2, 0.2, 0.1), (0.82, 0.26, 0.085), (0.16, 0.82, 0.09), (0.76, 0.84, 0.11), (0.5, 0.1, 0.06)):
        cloud(c, x, y, R, (222, 224, 208), (44, 74, 100))
    body = _catmull([(0.68, 0.62), (0.56, 0.6), (0.46, 0.54), (0.36, 0.44), (0.3, 0.34), (0.22, 0.3)], 40)
    for w_, cc in ((0.075, (44, 50, 60)), (0.06, (240, 236, 222))):
        for q, t_ in zip(body, np.linspace(0, 1, 40)):
            pt.disc(*c(*q), w_ * S * (1.0 - 0.72 * t_), cc)
    for sg in (-1, 1):                                # wings spread, black at the tips
        for k_ in range(7):
            a = math.radians(-100 + sg * (18 + k_ * 9) + (0 if sg < 0 else 8))
            L_ = 0.36 - k_ * 0.018
            tip = (0.55 + math.cos(a) * L_, 0.57 + math.sin(a) * L_ * 0.95)
            leaf(c, (0.55, 0.57), tip, 0.022, (240, 236, 222), vein=False)
            leaf(c, (0.55 + (tip[0] - 0.55) * 0.72, 0.57 + (tip[1] - 0.57) * 0.72), tip, 0.014, (30, 32, 40), vein=False)
    pt.line([c(0.22, 0.3), c(0.12, 0.27)], 0.006, (180, 140, 70))
    pt.disc(*c(0.235, 0.29), 0.02 * S, (190, 34, 26))
    for dy in (0.0, 0.03):
        pt.line([c(0.68, 0.62 + dy), c(0.9, 0.68 + dy)], 0.004, (44, 44, 50))
    # 遊魚: two carp
    c = cell(1, 1)
    for k_ in range(5):
        yy = 0.12 + k_ * 0.19
        stroke(c, [(0.05, yy), (0.2, yy + 0.03), (0.36, yy - 0.02), (0.52, yy + 0.03)][: 4], 0.007, (96, 140, 140))
        stroke(c, [(0.56, yy + 0.08), (0.7, yy + 0.05), (0.84, yy + 0.1), (0.96, yy + 0.06)], 0.007, (96, 140, 140))

    def carp(ctrl, R, col):
        q = _catmull(ctrl, 46)
        t_ = np.linspace(0, 1, 46)
        rr = R * np.sin(np.pi * np.clip(t_ * 0.82 + 0.12, 0, 1)) ** 0.75
        tn = np.gradient(q, axis=0)
        tn /= np.linalg.norm(tn, axis=1)[:, None]
        nn = np.stack([-tn[:, 1], tn[:, 0]], 1)
        for sg in (-1, 1):                            # tail lobes and fins
            leaf(c, q[-1] - tn[-1] * 0.03, q[-1] + tn[-1] * R * 1.7 + nn[-1] * sg * R * 1.1, R * 0.36, np.array(col) * 0.86)
            leaf(c, q[14], q[14] + tn[14] * R * 1.1 + nn[14] * sg * R * 1.7, R * 0.3, np.array(col) * 0.86)
        for p_, r_ in zip(q, rr):
            pt.disc(*c(*p_), (r_ + 0.012) * S, INK_)
        for p_, r_ in zip(q, rr):
            pt.disc(*c(*p_), r_ * S, col)
        for k_ in range(9, 42, 3):
            for off in (-0.5, 0.0, 0.5):
                p_ = q[k_] + nn[k_] * rr[k_] * off
                arc = [c(*(p_ + tn[k_] * math.cos(a) * rr[k_] * 0.3 + nn[k_] * math.sin(a) * rr[k_] * 0.3)) for a in np.linspace(-1.3, 1.3, 6)]
                pt.line(arc, 0.0034, np.array(col) * 0.5)
        pt.disc(*c(*(q[4] + nn[4] * rr[4] * 0.4)), 0.016 * S, INK_)
    carp([(0.14, 0.4), (0.3, 0.28), (0.5, 0.3), (0.68, 0.42)], 0.1, (206, 62, 34))
    carp([(0.86, 0.66), (0.7, 0.78), (0.5, 0.78), (0.34, 0.68)], 0.085, (222, 142, 52))
    # 雲龍: a gilt dragon and its pearl
    c = cell(2, 1)
    for (x, y, R) in ((0.14, 0.16, 0.07), (0.86, 0.52, 0.07), (0.2, 0.62, 0.06), (0.62, 0.9, 0.07)):
        cloud(c, x, y, R, (206, 150, 70), (84, 10, 8))
    pth = _catmull([(0.88, 0.86), (0.62, 0.74), (0.36, 0.84), (0.2, 0.62), (0.42, 0.46), (0.68, 0.52), (0.76, 0.32), (0.54, 0.24)], 90)
    _dragon(pt, [c(*q) for q in pth], 0.052 * S, seed=3)
    _pearl(pt, *c(0.24, 0.32), 0.05 * S)
    # a gilt line inside every frame
    for (i, j) in grounds:
        c = cell(i, j)
        for e0, w_ in ((0.035, 0.009), (0.06, 0.004)):
            pt.line([c(e0, e0), c(1 - e0, e0), c(1 - e0, 1 - e0), c(e0, 1 - e0), c(e0, e0)], w_, (222, 170, 78), True)
    col, _ = pt.to_np()
    col = np.asarray(Image.fromarray(col.astype(np.uint8), 'RGB').resize((W, H), Image.LANCZOS)).astype(float)
    # the weave and uneven wash of the silk
    col *= (0.86 + 0.22 * fbm(H, W, 5, 5, 6))[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    col *= (1.0 + 0.025 * np.sin(xx * 2.1) * np.sin(yy * 2.1))[..., None]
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


def _catmull(ctrl, n=80):
    """Smooth path through control points (Catmull-Rom), resampled to n points."""
    C = np.asarray(ctrl, float)
    C = np.vstack([C[0] * 2 - C[1], C, C[-1] * 2 - C[-2]])
    out = []
    for i in range(1, len(C) - 2):
        p0, p1, p2, p3 = C[i - 1], C[i], C[i + 1], C[i + 2]
        for t in np.linspace(0, 1, 24, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(C[-2])
    P_ = np.array(out)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, P_[:, 0]), np.interp(si, s, P_[:, 1])], 1)


def yulu_texture(W=640, H=1024, seed=4):
    """Height map of a carved 御路 slab: a rising dragon chasing a flaming pearl among 如意
    clouds above 海水江崖 (sea waves and cliffs), inside a raised border.  u across the slab,
    v down it (v=0 at the top of the flight, where the dragon's head points)."""
    S = 2
    pt = _Paint(W, H, S, (88, 88, 88))
    rg = np.random.default_rng(seed)
    U = W / H

    def cloud(u, v, R, flip):
        sd = -1 if flip else 1
        tail = [(u + sd * R * x, v + R * y) for x, y in ((0.9, 0.3), (1.7, 0.55), (2.6, 0.5), (3.3, 0.7))]
        pt.line(tail, R * 0.42, (132, 132, 132))
        for du, dv, rr in ((-0.95, 0.05, 0.62), (0.0, -0.38, 0.72), (0.95, 0.05, 0.62)):
            pt.disc(u + sd * du * R, v + dv * R, rr * R, (150, 150, 150))
        for du, dv, rr in ((-0.95, 0.05, 0.62), (0.0, -0.38, 0.72), (0.95, 0.05, 0.62)):
            cu, cv = u + sd * du * R, v + dv * R
            ring = [(cu + math.cos(a) * rr * R * 0.55, cv + math.sin(a) * rr * R * 0.55) for a in np.linspace(0.6, 2 * math.pi + 0.2, 14)]
            pt.line(ring, R * 0.07, (112, 112, 112))
    # 如意 clouds scattered over the field (behind the dragon)
    for _ in range(22):
        u = rg.uniform(0.05, U - 0.05)
        v = rg.uniform(0.04, 0.8)
        cloud(u, v, rg.uniform(0.035, 0.05), rg.random() < 0.5)
    # 海水江崖: rows of carved wave scales and three cliffs
    for row, v0 in enumerate(np.arange(0.83, 1.0, 0.032)):
        off = 0.03 if row % 2 else 0.0
        for u0 in np.arange(-0.03 + off, U + 0.06, 0.06):
            for kk, rr in enumerate((0.034, 0.025, 0.016, 0.008)):
                pt.disc(u0, v0, rr, (142, 142, 142) if kk % 2 == 0 else (104, 104, 104))
    for cu, hh in ((U * 0.2, 0.16), (U * 0.5, 0.21), (U * 0.8, 0.15)):
        pt.poly([(cu - 0.075, 0.99), (cu - 0.03, 0.99 - hh * 0.7), (cu, 0.99 - hh), (cu + 0.035, 0.99 - hh * 0.75), (cu + 0.08, 0.99)],
                (196, 196, 196))
        for k in (-0.03, 0.0, 0.03):
            pt.line([(cu + k, 0.985), (cu + k * 0.4, 0.99 - hh * 0.8)], 0.006, (150, 150, 150))
    # the dragon (tail in the sea, head reaching up toward the hall) and the pearl
    path = _catmull([(U * 0.78, 0.84), (U * 0.25, 0.70), (U * 0.72, 0.52), (U * 0.28, 0.36), (U * 0.42, 0.22)], 90)
    _dragon(pt, path, 0.043, seed=seed)
    _pearl(pt, U * 0.8, 0.1, 0.032)
    # raised border
    b = 0.022
    for (u0, v0, u1, v1) in ((0, 0, U, b), (0, 1 - b, U, 1), (0, 0, b, 1), (U - b, 0, U, 1)):
        pt.rect(u0, v0, u1, v1, (196, 196, 196))
    col, gm = pt.to_np()
    lum = (0.299 * col[..., 0] + 0.587 * col[..., 1] + 0.114 * col[..., 2]) / 255.0
    h = np.where(gm > 127, 0.68 + 0.3 * lum, lum)
    img = Image.fromarray(np.clip(h * 255, 0, 255).astype(np.uint8), 'L').resize((W, H), Image.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    return np.asarray(img).astype(float)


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
            c, g = beam_texture(st, sw, seed=zlib.crc32(nm.encode()) % 100)
            save(c, nm + '.png'); save(g, nm + '_gold.png')
    if need('pingban.png'):
        save(pingban_texture(), 'pingban.png')
    if need('ceiling.png'):
        save(ceiling_texture(), 'ceiling.png')
    if need('gate_door_col.png'):
        c, h = gate_door_texture()
        save(c, 'gate_door_col.png'); save(h, 'gate_door_hgt.png')
    if need('shanhua_gold.png'):
        c, g = shanhua_texture()
        save(c, 'shanhua.png'); save(g, 'shanhua_gold.png')
    if need('silk_panels.png'):
        save(silk_panels_texture(), 'silk_panels.png')
    if need('moon.png'):
        a = moon_texture()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA').save(p('moon.png'))
    if need('yulu_hgt.png'):
        Image.fromarray(np.clip(yulu_texture(), 0, 255).astype(np.uint8), 'L').save(p('yulu_hgt.png'))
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
    'zhongzuo_men': '中左門', 'zhongyou_men': '中右門', 'houzuo_men': '後左門', 'houyou_men': '後右門', 'yuntai_men': '雲臺門',
    'rijing_men': '日精門', 'yuehua_men': '月華門', 'zhaoren_dian': '昭仁殿', 'hongde_dian': '弘德殿', 'wenhua_men': '文華門',
    'wuying_men': '武英門', 'quezuo_men': '闕左門', 'queyou_men': '闕右門',
    'rack_yumin': '與民同樂',
}
PLAQUE_SIZE = {'rack_yumin': (1152, 400)}       # 橫匾 on the festival archways


def plaque(key):
    n = f'plaque_{key}.png'
    if not os.path.exists(p(n)):
        W, H = PLAQUE_SIZE.get(key, (512, 1152))
        save(plaque_texture(PLAQUES[key], W=W, H=H, seed=sum(map(ord, key)) % 1000), n)
    return p(n)


if __name__ == '__main__':
    import time
    t = time.time()
    build_all(force=True)
    for k in ('huangji_dian', 'wu_men'):
        plaque(k)
    print('done', time.time() - t)
