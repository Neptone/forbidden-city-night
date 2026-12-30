"""Code-generated textures (PIL + numpy). Every image is drawn here; nothing is
downloaded. Images are cached in blender/cache/tex and loaded by fc.mats."""
import zlib
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from . import dragon
from .dragon import catmull as _catmull

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'cache', 'tex')
FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
FONT_TC = 3  # Traditional-Chinese glyph forms
BRUSH = '/usr/share/fonts/truetype/arphic/ukai.ttc'        # a written hand (楷書), for the name boards (apt: fonts-arphic-ukai); without it the printed one serves
BRUSH_TC = 2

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


def save16(arr, name):
    """Three channels of 16 bits (0..1), which PIL cannot write."""
    a = np.round(np.clip(arr, 0, 1) * 65535.0).astype('>u2')
    h, w, _ = a.shape
    rows = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1).view(np.uint8).reshape(h, -1)], 1)
    piece = lambda kind, data: len(data).to_bytes(4, 'big') + kind + data + zlib.crc32(kind + data).to_bytes(4, 'big')
    with open(p(name), 'wb') as fh:
        fh.write(b'\x89PNG\r\n\x1a\n' + piece(b'IHDR', w.to_bytes(4, 'big') + h.to_bytes(4, 'big') + bytes((16, 2, 0, 0, 0)))
                 + piece(b'IDAT', zlib.compress(rows.tobytes(), 3)) + piece(b'IEND', b''))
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
def pierced(x, y, side):
    """三交六椀菱花, the lattice of the first rank: one upright and two slanting bars through every crossing, and what is left open between them
    round holes (as fc.doors carves it).  Returns, in sides of its triangles: the distance from the middle of the hole a point belongs to, that from
    the crossing it belongs to, and how near it lies to the ridge of one of the six petals (0 on it, 1 half-way to the next)."""
    h = side * math.sqrt(3) / 2                            # (between two neighbouring lines of a family)
    s = [(x * math.cos(a) + y * math.sin(a)) / h for a in (0.0, 2 * math.pi / 3, 4 * math.pi / 3)]
    f = [q - np.floor(q) for q in s]
    c = np.where(f[0] + f[1] + f[2] < 1.5, 1 / 3, 2 / 3)
    hole = np.sqrt(2 / 3 * sum((q - c) ** 2 for q in f)) * math.sqrt(3) / 2
    # the nearest crossing: columns h apart, every second one shifted by half a side
    best = np.full(np.shape(x), np.inf)
    ang = np.zeros(np.shape(x))
    for k in (0, 1):
        i = 2 * np.round((x / h - k) / 2) + k
        j = np.round(y / side - 0.5 * k) + 0.5 * k
        dx, dy = x - i * h, y - j * side
        d = np.hypot(dx, dy) / side
        ang = np.where(d < best, np.arctan2(dx, dy), ang)
        best = np.minimum(best, d)
    off = np.abs((ang / (math.pi / 3) + 0.5) % 1.0 - 0.5) * 2
    return hole, best, off


def leaf_texture(kind='door', W=512, H=2048, seed=0):
    """A pair of 隔扇 (door leaves) or 槛窗 (window leaves), W x H pixels each, the right one the mirror image
    of the left. Returns (color, emit-mask, height)."""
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
            # (eight spaces across the leaf, about as on the great hall's; drawn with one bar level and four spaces it was a wallpaper of triangles)
            w = W - 2 * fw
            side = w / 8.0 / (math.sqrt(3) / 2)
            hole, cross, off = pierced(x - fw, y - (y0 + y1) / 2, side)
            px = 1.0 / side
            lat = sstep(0.232 - px, 0.232 + px, hole)
            shade = sstep(0.232, 0.31, hole)               # (the edge of every hole is cut away toward the paper)
            boss = 1 - sstep(0.075, 0.075 + 1.5 * px, cross)
            ridge = (1 - sstep(0.1, 0.22, off)) * (1 - sstep(0.3, 0.42, cross)) * sstep(0.1, 0.14, cross)
            c = mix(np.broadcast_to(VERM_D, col.shape), VERM, 0.25 + 0.75 * shade)
            c = mix(c, GOLD_D, np.clip(boss + 0.4 * ridge, 0, 1) * 0.8)
            c = mix(np.broadcast_to(np.array([235, 215, 170.]), col.shape), c, lat)
            col[m] = c[m]
            emit[m] = (1 - lat)[m]
            hgt[m] = (0.15 + 0.6 * lat * (0.6 + 0.4 * shade) + 0.15 * boss)[m]
            # inner gilded bead line around lattice panel
            edge = band & inner & ((np.abs(x - fw) < 0.006 * W + 1) | (np.abs(x - (W - fw)) < 0.006 * W + 1) | (np.abs(y - y0) < 3) | (np.abs(y - y1) < 3))
            col[edge] = GOLD_D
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
    # a pair of leaves, facing each other; the weather has treated them differently
    col = np.concatenate([col, col[:, ::-1]], 1)
    emit, hgt = (np.concatenate([a, a[:, ::-1]], 1) for a in (emit, hgt))
    n = fbm(H, 2 * W, seed, 5, 4)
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
        cu, cv, R = U / 2, 0.5, min(U, 1.0) * 0.43
        ring = [(cu + R * math.cos(a), cv + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]
        pt.line(ring, R * 0.07, D, True)
        pt.line(ring, R * 0.04, G, True)
        a = np.linspace(math.radians(96), math.radians(96 + 318), 36)
        rr = R * np.interp(np.linspace(0, 1, 36), [0, 0.35, 0.8, 1], [0.62, 0.68, 0.5, 0.3])
        h = np.array([math.cos(a[-1]), math.sin(a[-1])])
        dragon.draw(pt, np.stack([cu + rr * np.cos(a), cv + rr * np.sin(a)], 1), R * 0.125, seed=seed, up=h, head=1.1,
                    legs=((0.24, 1, 0.2), (0.5, 1, 0.5), (0.62, -1, 0.4)))
        dragon.pearl(pt, cu - R * 0.18, cv + R * 0.02, R * 0.1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                cloud(cu + sx * (U / 2 - 0.12), cv + sy * 0.4, 0.055, -sx)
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


def _rosette(col, gm, k, cu, cv, R, c_in, c_out, rot=0.0):
    """旋花: the whirl flower of the 旋子 beams - a ring of nine round petals, seven smaller ones laid over
    their gaps, a gilt heart in a red ring.  Every petal is graded in steps from its pale edge to a dark
    core pushed round in the sense of the whirl, inside a white line and an ink line."""
    Hh, Ww = gm.shape
    x0, x1 = max(int((cu - R * 1.1) * k), 0), min(int((cu + R * 1.1) * k) + 1, Ww)
    y0, y1 = max(int((cv - R * 1.1) * k), 0), min(int((cv + R * 1.1) * k) + 1, Hh)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    du, dv = ((xx + 0.5) / k - cu) / R, ((yy + 0.5) / k - cv) / R
    sub, g = col[y0:y1, x0:x1], gm[y0:y1, x0:x1]

    def steps(d, core, c):
        """Colour across a petal: d 0 at its middle .. 1 at its rim, core the same about the shifted dark core."""
        lt, md = np.clip(c + 118, 0, 255), np.clip(c + 52, 0, 255)
        out = np.where((core < 0.44)[..., None], c, np.where((core < 0.7)[..., None], md, lt))
        out = np.where((d > 0.8)[..., None], WHITE, out)
        return np.where((d > 0.92)[..., None], INK, out)
    for (n, rad, a, c, ph) in ((9, 0.7, 0.3, c_out, 0.0), (7, 0.4, 0.235, c_in, 0.5)):
        disc = np.hypot(du, dv) < rad
        sub[disc] = INK
        g[disc] = 0
        for j in range(n):                                                # each petal overlaps the last, all the way round
            t = rot + 2 * math.pi * (j + ph) / n
            pu, pv = rad * math.cos(t), rad * math.sin(t)
            d = np.hypot(du - pu, dv - pv) / a
            cd = np.hypot(du - pu * 0.94 + a * 0.24 * math.sin(t), dv - pv * 0.94 - a * 0.24 * math.cos(t)) / a
            m = d < 1.0
            sub[m] = steps(d, cd, np.asarray(c, float))[m]
            g[m] = 0
    r = np.hypot(du, dv)
    for lim, c, au in ((0.25, INK, 0), (0.232, GOLD, 255), (0.19, RED, 0), (0.125, GOLD, 255), (0.05, GOLD_D, 255)):
        m = r < lim
        sub[m] = c
        g[m] = au
    col[y0:y1, x0:x1] = sub
    gm[y0:y1, x0:x1] = g


def _dragon_field(pt, u0, half, seed):
    """The 枋心: a dragon striding among coloured clouds toward the pearl at mid-beam (u = half)."""
    rg = np.random.default_rng(seed)
    L = half - u0
    n = max(5, int(L * 5.2))
    for i in range(n):                                                    # clouds above and below the back, a colour each
        u = u0 + 0.12 + (L - 0.3) * (i + rg.uniform(0.25, 0.75)) / n
        dragon.cloud(pt, u, (0.245 if i % 2 else 0.765) + rg.uniform(-0.03, 0.03), rg.uniform(0.042, 0.055), int(rg.integers(0, 5)), 1 if rg.random() < 0.5 else -1)
    q = np.linspace(0, 1, 9)
    wave = np.sin(q * 2 * math.pi * (1.0 + 0.32 * L) + 0.5)
    path = np.stack([u0 + 0.2 + (L - 0.78) * q, 0.5 + 0.145 * wave * (1 - 0.35 * q)], 1)
    dragon.draw(pt, path, 0.074, seed + 3, head=1.05)
    dragon.pearl(pt, half, 0.53, 0.062)


def beam_texture(style='hexi', swap=False, W=4096, H=512, seed=1):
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
        a = np.linspace(math.radians(118), math.radians(118 + 292), 40)
        rad = np.linspace(0.2, 0.275, 40)
        dragon.draw(pt, np.stack([0.69 + rad * np.cos(a) * 0.95, 0.5 + rad * np.sin(a)], 1), 0.042, seed + 1)
        dragon.pearl(pt, 0.68, 0.52, 0.03)
        for (u, v, R, q, sd) in ((1.62, 0.25, 0.05, 0, 1), (2.06, 0.76, 0.055, 2, -1), (1.98, 0.2, 0.04, 3, 1)):
            dragon.cloud(pt, u, v, R, q, sd)
        dragon.draw(pt, [(1.62, 0.86), (1.86, 0.72), (1.66, 0.55), (1.9, 0.4), (2.06, 0.3)], 0.05, seed + 2)
        _dragon_field(pt, 2.72, HALF, seed)
    else:
        cha = [(1.80, 0.04), (1.58, 0.5), (1.80, 0.96)]
        fx = [(1.94, 0.12), (1.72, 0.5), (1.94, 0.88)]
        pt.poly(cha + [(HALF + 0.02, 0.96), (HALF + 0.02, 0.04)], c2)
        pt.poly(fx + [(HALF + 0.02, 0.88), (HALF + 0.02, 0.12)], c1)
        col, gm = pt.to_np()
        k = pt.k
        # 一整二破: one whole flower against the end band, two halves beyond it, cut by the beam's edges
        _rosette(col, gm, k, 0.745, 0.50, 0.435, c2, c1, rot=0.17)
        _rosette(col, gm, k, 1.335, 0.03, 0.40, c2, c1, rot=0.5)
        _rosette(col, gm, k, 1.335, 0.97, 0.40, c2, c1, rot=-0.5)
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
            pt.line([(1.94, v), (HALF + 0.02, v)], lw * 0.8, G, True, True)
        pt.line(cha, lw, G, True, True)
        pt.line(fx, lw, G, True, True)
        for (u, v, q) in ((0.355, 0.1, 1.0), (0.355, 0.9, 1.0), (1.385, 0.5, 1.6)):   # 菱角地: gilt lozenges in the gaps
            pt.poly([(u - 0.045 * q, v), (u, v - 0.06 * q), (u + 0.045 * q, v), (u, v + 0.06 * q)], G, True)
            pt.poly([(u - 0.02 * q, v), (u, v - 0.028 * q), (u + 0.02 * q, v), (u, v + 0.028 * q)], RED)
        if not swap:
            _dragon_field(pt, 1.96, HALF, seed)
    pt.mirror()
    col, gm = pt.to_np()
    lm = np.asarray(pt.lm.filter(ImageFilter.GaussianBlur(7 * S * H / 256))).astype(float) / 255.0
    g = gm > 127
    near = np.clip(lm * 2.4, 0, 0.55)[..., None]
    col = np.where(g[..., None], col, col * (1 - near) + np.clip(col + 80, 0, 255) * near)
    sl = np.asarray(pt.lm) > 127
    dil = Image.fromarray((sl * 255).astype(np.uint8))
    for _ in range(max(1, int(round(S * H / 256)))):
        dil = dil.filter(ImageFilter.MaxFilter(5))
    dil = np.asarray(dil) > 127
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
    from . import dragon
    fr = int(min(W, H) * 0.16)
    # the frame, carved and gilt: on each long side one dragon that climbs and one that comes down among clouds, the upper pair after the pearl in
    # the middle of the head, the lower pair after another in the foot; the ground of the carving dark with size and soot
    rng = np.random.default_rng(seed)
    horiz = W > H
    pt = _Paint(W, H, 2, (118, 74, 24))
    U, q = W / H, fr / H
    A, B = (U, 1.0) if not horiz else (1.0, U)                 # (short side, long side)
    at = (lambda a, b: (a, b)) if not horiz else (lambda a, b: (b, 1.0 - a))          # a across the short way, b along the long
    done = []
    for _ in range(900):                                       # clouds, close but none on another
        a, b = rng.uniform(0, A), rng.uniform(0, B)
        if q * 0.72 < a < A - q * 0.72 and q * 0.72 < b < B - q * 0.72:
            continue
        a, b = float(np.clip(a, 0.24 * q, A - 0.24 * q)), float(np.clip(b, 0.24 * q, B - 0.24 * q))
        R = q * rng.uniform(0.11, 0.17)
        if all(math.hypot(a - x, b - y) > 2.0 * (R + r_) for x, y, r_ in done):
            done.append((a, b, R))
            dragon.cloud(pt, *at(a, b), R, sd=1 if rng.random() < 0.5 else -1, gold=(196, 142, 58))
    for sd in (0, 1):
        for down in (0, 1):
            t = np.linspace(0, 1, 40)
            a = q * (0.5 + 0.2 * np.sin(2 * math.pi * 2.3 * t + 1.0 + 0.6 * sd + 2.0 * down))
            b = (0.485 if down else 0.515) * B - t * ((0.485 if down else 0.515) * B - 0.65 * q)
            # along the side, round the corner, along the head (the foot) to the pearl
            k = np.linspace(0, 1, 9)[1:]
            a, b = np.r_[a, q * 0.55 + k * (A / 2 - 1.15 * q)], np.r_[b, np.full(8, 0.5 * q) + 0.07 * q * np.sin(5 * k)]
            if down:
                b = B - b
            path = np.array([at(x if sd == 0 else A - x, y) for x, y in zip(a, b)])
            dragon.draw(pt, path, 0.17 * q, seed=seed + sd + 2 * down, head=1.0, legs=((0.26, -1, 0.1), (0.34, 1, 0.75), (0.56, 1, 0.15), (0.64, -1, 0.85)))
    for b in (0.5 * q, B - 0.5 * q):
        dragon.pearl(pt, *at(A / 2, b), 0.15 * q)
    img = pt.img.resize((W, H), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    gc = lambda c: tuple(int(v) for v in c)  # noqa: E731
    for e, c in ((0, GOLD), (max(3, fr // 14), GOLD_D), (max(5, fr // 9), None)):               # beads at the outer and the inner edge
        if c is not None:
            d.rectangle([e, e, W - 1 - e, H - 1 - e], outline=gc(c), width=max(3, fr // 14))
    d.rectangle([fr - 10, fr - 10, W - fr + 10, H - fr + 10], fill=gc(GOLD_D * 0.55))
    d.rectangle([fr - 7, fr - 7, W - fr + 7, H - fr + 7], fill=gc(GOLD))
    d.rectangle([fr, fr, W - fr, H - fr], fill=(17, 32, 76))
    n = len(text)
    if horiz:
        fs = int(min((H - 2 * fr) * 0.86, (W - 2 * fr) * 0.88 / n))
    else:
        fs = int(min((W - 2 * fr) * 0.86, (H - 2 * fr) * 0.88 / n))
    font = ImageFont.truetype(BRUSH, fs, index=BRUSH_TC) if os.path.exists(BRUSH) else ImageFont.truetype(FONT, fs, index=FONT_TC)
    bold = max(1, int(round(fs * 0.016))) if os.path.exists(BRUSH) else 0              # (a board is written with a brush as thick as a wrist)
    tot = fs * n * 1.04
    y0 = H / 2 - tot / 2
    x0 = W / 2 + tot / 2
    def write(ch, x, y, col):
        """One character; 門 without the hook at its foot, as the palace's boards have it (a hook was said to draw fire)."""
        m = Image.new('L', (W, H), 0)
        ImageDraw.Draw(m).text((x, y), ch, font=font, fill=255, stroke_width=bold, stroke_fill=255)
        if ch == '門':
            A_ = np.array(m)
            r_, c_ = np.nonzero(A_ > 128)
            top, h_ = r_.min(), r_.max() - r_.min()
            legs = np.nonzero((A_[top + int(0.6 * h_): top + int(0.7 * h_)] > 128).any(0))[0]                 # (there only its two legs are left)
            k_ = int(np.argmax(np.diff(legs)))
            A_[top + int(0.7 * h_):, legs[k_] + 1: legs[k_ + 1]] = 0
            m = Image.fromarray(A_)
        img.paste(col, (0, 0, W, H), m)
    for i, ch in enumerate(text):
        bb = d.textbbox((0, 0), ch, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if horiz:
            tx = x0 - (i + 1) * fs * 1.04 + (fs - tw) / 2 - bb[0]
            ty = H / 2 - th / 2 - bb[1]
        else:
            tx = W / 2 - tw / 2 - bb[0]
            ty = y0 + i * fs * 1.04 + (fs - th) / 2 - bb[1]
        for o in (4, 3, 2):                                    # (they stand a finger proud of the board: cast in bronze and gilt)
            write(ch, tx + o, ty + o, (8, 12, 28))
        write(ch, tx + 1, ty + 1, (150, 100, 34))
        write(ch, tx, ty, (240, 194, 94))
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
    # - the mask of a beast, a foot across, its curls round the edge, a ring hanging from its teeth: bronze, the gilding left on what stands out
    cx, cy, R = W * 0.86, H * 0.548, W * 0.058
    X, Y_ = (x - cx) / R, (y - cy) / R
    th, rr, ax = np.arctan2(Y_, X), np.hypot(X, Y_ * 0.93), np.abs(X)
    curls = np.cos(11 * th + math.pi / 2)
    edge = 1.0 + 0.085 * curls
    bump = lambda dx, dy, s: np.exp(-(dx * dx + dy * dy) / (s * s))
    f = 0.42 * np.sqrt(np.clip(1 - (rr / edge) ** 2, 0, 1)) + 0.1 * np.clip(rr - 0.7, 0, 1) * (1 + curls) * 3
    f += 0.4 * bump(ax - 0.36, Y_ + 0.17, 0.12) + 0.34 * bump(X / 1.5, Y_ - 0.17, 0.17)                          # eyes, nose,
    f += 0.32 * np.exp(-((np.hypot(ax - 0.36, Y_ + 0.05) - 0.36) / 0.085) ** 2) * (Y_ < -0.16)                      # brows,
    f -= 0.42 * np.exp(-((np.hypot(ax - 0.36, Y_ + 0.17) - 0.21) / 0.05) ** 2) * (Y_ > -0.36)                       # the hollows round the eyes,
    f -= 0.55 * np.exp(-((Y_ - 0.52 + 0.3 * X * X) / 0.1) ** 2) * (ax < 0.58)                                       # the mouth
    f -= 0.2 * np.exp(-((rr - 0.72) / 0.045) ** 2)
    k = rr < edge
    f = np.clip(f, 0.0, 1.0)
    col[k] = mix(GOLD_D * 0.22, GOLD * 0.92, np.clip(1.5 * f - 0.12, 0, 1))[k]
    hgt[k] = 0.55 + 0.45 * f[k]
    q = (np.hypot(x - cx, y - (cy + 1.42 * R)) - 0.86 * R) / (0.13 * R)
    ring = np.abs(q) < 1
    col[ring] = mix(GOLD_D * 0.45, GOLD, np.sqrt(np.clip(1 - q ** 2, 0, 1)))[ring]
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


def arch_silks_texture(W=2700, H=1800, seed=12):
    """Silk for the storeys of the festival archway: four long paintings, each running on behind the frames of its five
    panels - 雲龍 in gold on madder-red silk, 纏枝蓮 scrolling lotus, 雲鶴 cranes among clouds, 喜上眉梢 magpies on a
    plum bough - in thin colour on unbleached silk.  Drawn to be lit from behind: pigment only tints it."""
    pt = _Paint(W, H, 2, (222, 192, 142))
    rg = np.random.default_rng(seed)
    U, B = W / H, 0.25                                # a band is U long and B high (canvas height = 1)
    INK_, INK2 = (58, 38, 28), (104, 74, 52)
    pt.rect(0, 0, U, B, (150, 26, 14))

    def shape(P, col, edge=INK_, ew=0.0013):
        P = np.asarray(P, float)
        pt.poly(P, col)
        pt.line(np.vstack([P, P[:1]]), ew, edge)

    def petal(c, a, ln, w, col, edge=INK_, curl=0.0, base=0.0):
        """A pointed petal from c toward angle a, its tip leaning by curl."""
        t = np.linspace(0, 1, 11)
        e, f = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        mid = np.asarray(c)[None] + e[None] * (base + (ln - base) * t)[:, None] + f[None] * (curl * ln * t ** 2)[:, None]
        off = w * np.sin(np.pi * t ** 0.72) * (1 - 0.15 * t)
        shape(np.vstack([mid + f * off[:, None], (mid - f * off[:, None])[::-1]]), col, edge)

    # 雲龍: two dragons, one after the other, each after its pearl
    for k, x0 in enumerate((0.06, 0.8)):
        P = [(x0 + 0.02, 0.16), (x0 + 0.09, 0.075), (x0 + 0.19, 0.1), (x0 + 0.26, 0.185), (x0 + 0.36, 0.17), (x0 + 0.41, 0.085), (x0 + 0.5, 0.082)]
        dragon.draw(pt, P if k == 0 else [(a, B - b + 0.012) for a, b in P], 0.0165, seed=3 + k)
        dragon.pearl(pt, x0 + 0.61, 0.1 if k == 0 else 0.155, 0.0135)
        for (dx, y, R) in ((0.05, 0.04, 0.012), (0.3, 0.055, 0.014), (0.16, 0.2, 0.013), (0.5, 0.2, 0.014), (0.66, 0.04, 0.011)):
            dragon.cloud(pt, x0 + dx, y, R, sd=-1, gold=(196, 128, 52))
    # 纏枝蓮: one vine waving along the band, a lotus in every bend, leaves curling off it
    y0 = B
    x = np.linspace(-0.02, U + 0.02, 420)
    lam = 0.3
    vy = lambda q: y0 + 0.125 + 0.074 * np.sin(2 * np.pi * q / lam)
    for w, c in ((0.0062, INK_), (0.0042, (84, 104, 66))):
        pt.line(np.stack([x, vy(x)], 1), w, c)
    for i in range(int(U / (lam / 2)) + 1):
        xc = lam / 4 + i * lam / 2
        up = 1 if i % 2 == 0 else -1                  # the vine passes over (screen-below) on even bends
        c = np.array([xc, y0 + 0.125 - up * 0.012])
        for s_ in (-1, 1):                            # tendrils from the vine round the flower, ending in a curl
            q0 = np.array([xc + s_ * lam * 0.215, float(vy(xc + s_ * lam * 0.215))])
            e = c + np.array([s_ * 0.024, -up * 0.07])
            curl = [e + 0.0115 * (1 - 0.22 * j) * np.array([s_ * math.cos(2.4 + 1.15 * j), -up * math.sin(2.4 + 1.15 * j)]) for j in range(4)]
            ctrl = [q0, q0 + (-s_ * 0.007, -up * 0.026), c + (s_ * 0.059, -up * 0.045), c + (s_ * 0.045, -up * 0.074)] + curl
            P = dragon.catmull(ctrl, 60)
            dragon.ribbon(pt, P, 0.0027, 0.0011, (84, 104, 66), INK_, 0.0008, gold=False, smooth=False)
            for u_, sg, k_ in ((0.2, -1, 1.0), (0.3, 1, 1.15), (0.44, -1, 1.2), (0.55, 1, 1.0), (0.66, -1, 0.7)):
                j = int(u_ * 59)
                d = P[min(j + 1, 59)] - P[j - 1]
                petal(P[j], math.atan2(d[1], d[0]) + sg * 0.8, 0.03 * k_, 0.0068 * k_, (98, 118, 72) if sg > 0 else (70, 96, 70), curl=-sg * 0.55)
        tone = [((178, 74, 58), (206, 128, 100)), ((92, 114, 122), (146, 158, 150)), ((196, 134, 66), (216, 172, 108))][i % 3]
        for k in range(10):
            a = 2 * math.pi * k / 10 + 0.31
            petal(c, a, 0.047, 0.0092, tone[0], curl=0.22 if math.cos(a) * up > 0 else -0.22, base=0.012)
        for k in range(8):
            petal(c, 2 * math.pi * k / 8, 0.032, 0.0085, tone[1], base=0.006)
        pt.disc(*c, 0.0125, INK_)
        pt.disc(*c, 0.0112, (206, 170, 92))
        for k in range(6):
            pt.disc(c[0] + 0.0066 * math.cos(k * 1.047), c[1] + 0.0066 * math.sin(k * 1.047), 0.0016, INK2)
    # 雲鶴: cranes crossing drawn-out clouds
    y0 = 2 * B

    def cloud(cx, cy, R, sd, col):
        for (dy, ln, w) in ((0.5, 5.4, 0.2), (0.2, 3.8, 0.17), (0.75, 3.0, 0.14)):
            dragon.ribbon(pt, [(cx, cy + R * dy), (cx + sd * R * ln * 0.4, cy + R * (dy + 0.25)), (cx + sd * R * ln * 0.75, cy + R * (dy - 0.12)), (cx + sd * R * ln, cy + R * (dy + 0.08))],
                          w * R, 0.02 * R, col, INK2, 0.0011, gold=False)
        for q, c in ((1.0, INK2), (0.9, col)):
            for (du, dv, rr) in ((-0.8, 0.18, 0.52), (0.8, 0.18, 0.52), (0.0, -0.28, 0.72)):
                pt.disc(cx + du * R, cy + dv * R, rr * R * q, c)
        for (du, dv, rr) in ((-0.8, 0.18, 0.52), (0.8, 0.18, 0.52), (0.0, -0.28, 0.72)):
            a = np.linspace(0.4, 5.6, 16)
            rad = rr * R * np.linspace(0.62, 0.12, 16)
            pt.line(np.stack([cx + du * R + rad * np.cos(a), cy + dv * R + rad * np.sin(a)], 1), 0.0013, INK2)

    def crane(cx, cy, k, yaw, fl):
        """Seen from the side in flight: neck out, legs trailing, wings up."""
        M_ = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        def q(P):
            return np.array([cx, cy]) + (np.asarray(P, float) * (fl, 1.0) @ M_.T) * k
        W_, D_ = (240, 228, 200), (44, 40, 42)
        for (root, tip, near) in (((-0.02, -0.04), (-0.42, -1.02), False), ((0.1, -0.05), (0.3, -1.12), True)):
            # a wing: the arm along the front edge, flight feathers fanned back from it, dark along their ends
            root, tip = np.array(root), np.array(tip)
            t = np.linspace(0, 1, 11)
            arm = root[None] + (tip - root)[None] * t[:, None] + np.stack([0.12 * np.sin(np.pi * t), 0 * t], 1)
            back = np.stack([-0.52 * (1 - 0.45 * t) - 0.05, 0.3 - 0.42 * t], 1) * (0.95 if near else 0.8)
            for f_, c in ((1.0, D_), (0.72, W_)):
                edge = arm + back * f_ * (1 + 0.05 * np.cos(np.pi * np.arange(11)))[:, None]
                pt.poly(q(np.vstack([arm, edge[::-1]])), c)
            for a_, b_ in zip(arm[1:], back[1:]):
                pt.line(q([a_ + b_ * 0.12, a_ + b_ * 0.97]), 0.0009, INK2)
            pt.line(q(arm), 0.0022, INK_)
            for a_, b_ in zip(arm[1::2], back[1::2]):                 # the small feathers near the arm
                pt.line(q([a_ + b_ * 0.05, a_ + b_ * 0.3]), 0.0016, (206, 186, 150))
        body = q([(-0.42, 0.05), (-0.2, -0.05), (0.05, -0.08), (0.28, -0.05), (0.5, -0.1), (0.7, -0.19), (0.78, -0.22), (0.76, -0.17), (0.55, -0.055), (0.3, 0.05), (0.05, 0.1), (-0.2, 0.08)])
        shape(body, W_)
        pt.line(q([(0.52, -0.09), (0.7, -0.175)]), 0.03 * k, D_)
        pt.disc(*q([(0.78, -0.205)])[0], 0.034 * k, D_)
        pt.disc(*q([(0.785, -0.222)])[0], 0.02 * k, (176, 40, 28))
        pt.line(q([(0.8, -0.2), (0.96, -0.2)]), 0.016 * k, (120, 96, 60))
        pt.poly(q([(-0.36, 0.0), (-0.52, 0.02), (-0.5, 0.09), (-0.32, 0.08)]), D_)
        for dy in (0.0, 0.035):
            pt.line(q([(-0.3, 0.05 + dy), (-0.86, 0.12 + dy)]), 0.012 * k, INK_)
    for (cx, dy, R, sd, c) in ((0.1, 0.06, 0.019, 1, (176, 178, 152)), (0.34, 0.18, 0.022, -1, (206, 160, 118)), (0.6, 0.055, 0.017, 1, (150, 164, 150)),
                               (0.78, 0.19, 0.02, 1, (176, 178, 152)), (1.02, 0.07, 0.022, -1, (206, 160, 118)), (1.2, 0.19, 0.018, 1, (150, 164, 150)), (1.4, 0.07, 0.019, -1, (176, 178, 152))):
        cloud(cx, y0 + dy, R, sd, c)
    for (cx, dy, k, yaw, fl) in ((0.2, 0.15, 0.092, 0.12, 1), (0.48, 0.13, 0.1, -0.08, 1), (0.74, 0.115, 0.086, 0.1, 1), (1.07, 0.16, 0.098, -0.1, -1), (1.33, 0.16, 0.09, 0.06, -1)):
        crane(cx, y0 + dy, k, yaw, fl)
    # 喜上眉梢: a plum bough the length of the band, in flower and bud, three magpies on it
    y0 = 3 * B

    def clip(q):
        return np.array([q[0], min(max(q[1], y0 + 0.012), y0 + B - 0.012)])

    def blossom(f, R, col):
        a0 = rg.uniform(0, 6)
        for q, c in ((1.16, INK2), (1.0, col)):
            for j in range(5):
                a = a0 + 2 * math.pi * j / 5
                pt.disc(f[0] + R * 0.6 * math.cos(a), f[1] + R * 0.6 * math.sin(a), R * 0.5 * q, c)
        for j in range(8):
            a = a0 + 2 * math.pi * j / 8
            pt.line([f, (f[0] + R * 0.62 * math.cos(a), f[1] + R * 0.62 * math.sin(a))], 0.0007, INK2)
        pt.disc(f[0], f[1], R * 0.16, (206, 160, 70))

    def twig(p, ang, ln, w, depth):
        pts = [np.array(p, float)]
        for _ in range(4):
            ang += rg.normal(0, 0.3)
            pts.append(clip(pts[-1] + ln / 4 * np.array([math.cos(ang), math.sin(ang)])))
        dragon.ribbon(pt, pts, w, w * 0.4, (92, 66, 46), INK_, 0.0008, gold=False)
        for q in pts[1:]:
            if depth and rg.random() < 0.72:
                blossom(q + rg.normal(0, 0.004, 2), rg.uniform(0.0075, 0.0118), (206, 104, 86) if rg.random() < 0.7 else (232, 196, 158))
            if rg.random() < 0.6:
                d = q + rg.normal(0, 0.012, 2)
                pt.disc(d[0], d[1], 0.0034, (178, 66, 54))
        if depth < 2:
            for k in (1, 2, 3):
                if rg.random() < 0.85:
                    twig(pts[k], ang + rg.choice([-1, 1]) * rg.uniform(0.5, 1.1), ln * rg.uniform(0.45, 0.65), w * 0.5, depth + 1)
    bough = dragon.catmull([(-0.02, y0 + 0.235), (0.18, y0 + 0.17), (0.36, y0 + 0.185), (0.58, y0 + 0.12), (0.8, y0 + 0.15), (1.02, y0 + 0.1), (1.26, y0 + 0.14), (1.52, y0 + 0.06)], 90)
    dragon.ribbon(pt, bough, 0.0105, 0.0042, (84, 58, 42), INK_, 0.0012, gold=False, smooth=False)
    for j in range(4, 88, 6):
        up = -1 if (j // 6) % 2 else 1
        twig(bough[j], up * rg.uniform(0.7, 1.3), rg.uniform(0.07, 0.12), 0.0038, 0)
        blossom(bough[j] + rg.normal(0, 0.008, 2), 0.0115, (206, 104, 86))

    def magpie(p, k, fl):
        q = lambda P: np.array(p) + np.asarray(P, float) * (fl * k, k)
        D_ = (40, 38, 44)
        pt.poly(q([(-0.25, 0.02), (-1.15, 0.42), (-1.2, 0.34), (-0.3, -0.12)]), D_)      # long tail
        shape(q([(-0.35, 0.0), (-0.15, -0.26), (0.15, -0.38), (0.36, -0.34), (0.42, -0.2), (0.3, 0.02), (0.05, 0.14), (-0.2, 0.12)]), D_)
        pt.poly(q([(-0.05, 0.12), (0.26, 0.02), (0.34, -0.14), (0.16, -0.08), (-0.04, 0.02)]), (236, 220, 190))
        pt.poly(q([(-0.2, -0.17), (0.1, -0.24), (0.02, -0.08), (-0.22, -0.02)]), (120, 134, 150))
        pt.disc(*q([(0.36, -0.36)])[0], 0.13 * k, D_)
        pt.poly(q([(0.46, -0.4), (0.66, -0.35), (0.46, -0.31)]), INK_)
        pt.disc(*q([(0.4, -0.39)])[0], 0.022 * k, (236, 220, 190))
        for dx in (0.0, 0.1):
            pt.line(q([(dx, 0.1), (dx + 0.02, 0.26)]), 0.0014, INK_)
    for j, k, fl in ((22, 0.082, 1), (47, 0.088, -1), (71, 0.08, 1)):
        magpie(bough[j] + (0, -0.026), k, fl)
    col, _ = pt.to_np()
    col = np.asarray(Image.fromarray(col.astype(np.uint8), 'RGB').resize((W, H), Image.LANCZOS)).astype(float)
    # uneven dye, water stains and the weave of the silk
    col *= (0.84 + 0.3 * fbm(H, W, 5, 5, 6))[..., None]
    n = fbm(H, W, 6, 5, 40)
    col *= (1 - 0.09 * np.clip((n - 0.55) * 6, 0, 1))[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    col *= (1.0 + 0.03 * np.sin(xx * 2.1) * np.sin(yy * 2.1) + 0.02 * np.sin(yy * 0.9 + 3 * n))[..., None]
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


def badge_texture(S=512):
    """補子, the embroidered squares on breast and back.  Left: two cranes among clouds over the sea (civil
    officials of the first rank; at the distances of the film every bird reads alike).  Right: the lantern
    badge (燈景補子) worn in the palace on the fifteenth of the first month."""
    pt = _Paint(2 * S, S, 2, (22, 36, 62))
    rg = np.random.default_rng(31)
    G, W_, K = (214, 168, 84), (240, 236, 222), (26, 28, 36)
    for i, g in ((0, (22, 38, 66)), (1, (96, 16, 14))):
        pt.rect(i, 0, i + 1, 1, G)
        pt.rect(i + 0.018, 0.018, i + 0.982, 0.982, g)
        pt.rect(i + 0.03, 0.03, i + 0.97, 0.97, G)
        pt.rect(i + 0.038, 0.038, i + 0.962, 0.962, g)
        # clouds of five colours, close packed
        for k in range(26):
            x, y, R = i + rg.uniform(0.08, 0.92), rg.uniform(0.07, 0.72), rg.uniform(0.028, 0.05)
            c = [(196, 74, 60), (70, 132, 120), (86, 118, 168), (206, 178, 110), (214, 206, 188)][k % 5]
            for dx, dy, rr in ((-1.1, 0.15, 0.62), (0, -0.3, 0.85), (1.1, 0.15, 0.62), (0, 0.3, 0.7), (1.9, 0.5, 0.35), (-1.9, 0.5, 0.35)):
                pt.disc(x + dx * R, y + dy * R, rr * R * 1.2, G)
            for dx, dy, rr in ((-1.1, 0.15, 0.62), (0, -0.3, 0.85), (1.1, 0.15, 0.62), (0, 0.3, 0.7), (1.9, 0.5, 0.35), (-1.9, 0.5, 0.35)):
                pt.disc(x + dx * R, y + dy * R, rr * R, c)
        # the sea: rows of scale waves, a rock standing in it
        for r_ in range(5):
            for q in range(13):
                x, y = i + (q + 0.5 * (r_ % 2)) / 12, 0.8 + r_ * 0.045
                for rr, c in ((0.05, G), (0.045, (40, 92, 110)), (0.032, (120, 170, 164)), (0.02, (40, 92, 110)), (0.009, W_)):
                    if i + 0.04 < x < i + 0.96:
                        pt.disc(x, y + 0.02, rr, c)
        pt.rect(i, 0.982, i + 1, 1.0, G)
        dragon._blob(pt, [(i + 0.4, 0.96), (i + 0.43, 0.8), (i + 0.47, 0.84), (i + 0.5, 0.71), (i + 0.54, 0.83), (i + 0.58, 0.79), (i + 0.61, 0.96)], (60, 128, 96), (214, 168, 84), 0.007, gold=False)

    def crane(x, y, s, fl):
        def q(u, v):
            return x + fl * u * s, y + v * s
        for a, L in [(-2.55 + 0.17 * k, 0.36 - 0.012 * k) for k in range(7)] + [(-0.55 - 0.17 * k, 0.36 - 0.012 * k) for k in range(7)]:
            e = (0.02 + math.cos(a) * L, 0.02 + math.sin(a) * L * 0.8)
            for w, c in ((0.036, G), (0.027, W_)):
                pt.line([q(0.02, 0.02), q(*e)], w * s, c)
            pt.line([q(0.02 + (e[0] - 0.02) * 0.74, 0.02 + (e[1] - 0.02) * 0.74), q(*e)], 0.022 * s, K)
        neck = [q(-0.04, 0.03), q(-0.14, 0.0), q(-0.21, 0.07), q(-0.3, 0.09)]
        for w, c in ((0.05, G), (0.036, W_)):
            pt.line(_catmull(neck, 14), w * s, c)
            pt.line([q(-0.05, 0.02), q(0.12, 0.05)], w * 2.6 * s, c)
        pt.line([q(0.14, 0.05), q(0.24, 0.09)], 0.05 * s, K)
        for dy in (0.0, 0.03):
            pt.line([q(0.2, 0.08 + dy), q(0.38, 0.13 + dy)], 0.01 * s, G)
        pt.disc(*q(-0.29, 0.075), 0.026 * s, (196, 40, 30))
        pt.line([q(-0.31, 0.09), q(-0.4, 0.11)], 0.012 * s, G)
    crane(0.36, 0.3, 0.78, 1)
    crane(0.66, 0.56, 0.78, -1)
    pt.disc(0.84, 0.15, 0.05, (214, 60, 40))
    for (x, y, s) in ((1.5, 0.4, 1.0), (1.22, 0.42, 0.62), (1.78, 0.42, 0.62)):
        for w, c in ((1.12, G), (1.0, (232, 96, 44))):
            pt.poly([(x - 0.1 * s * w, y - 0.09 * s), (x + 0.1 * s * w, y - 0.09 * s), (x + 0.12 * s * w, y), (x + 0.1 * s * w, y + 0.12 * s), (x - 0.1 * s * w, y + 0.12 * s), (x - 0.12 * s * w, y)], c)
        for dx in (-0.05, 0.0, 0.05):
            pt.line([(x + dx * s, y - 0.09 * s), (x + dx * s, y + 0.12 * s)], 0.006 * s, G)
        pt.disc(x, y + 0.02 * s, 0.045 * s, (255, 214, 130))
        for dy, w in ((-0.1, 0.14), (0.13, 0.12)):
            pt.line([(x - w * s, y + dy * s), (x + w * s, y + dy * s)], 0.022 * s, G)
        pt.line([(x, y - 0.1 * s), (x, y - 0.2 * s)], 0.012 * s, G)
        for dx in (-0.13, 0.0, 0.13):
            pt.line([(x + dx * s, y + 0.13 * s), (x + dx * s, y + (0.3 if dx == 0 else 0.22) * s)], 0.018 * s, (240, 190, 90))
    img = np.asarray(pt.to_np()[0], float)
    img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB').resize((2 * S, S), Image.LANCZOS)).astype(float)
    # laid in stitches: short slanting ribs of thread
    yy, xx = np.mgrid[0:S, 0:2 * S]
    return img * (0.93 + 0.07 * np.sin(xx * 1.1 + yy * 0.7))[..., None]


def lantern_silks(W=960, H=560, seed=5):
    """Three tall paintings for the palace lanterns' silk, ink and thin colour on pale silk: a plum branch,
    bamboo by a rock, hills in mist.  White = lets all the light through."""
    S = 2
    pt = _Paint(W, H, S, (250, 240, 222))
    rg = np.random.default_rng(seed)
    U = W / H / 3
    ink, brown = (52, 38, 32), (92, 58, 40)

    def flowers(q, n, spread):
        for _ in range(n):
            f = np.asarray(q) + rg.normal(0, spread, 2)
            R = rg.uniform(0.013, 0.023)
            if not (0.02 < f[0] < U - 0.02 and 0.02 < f[1] < 0.98):
                continue
            t0, tone = rg.uniform(0, 6), (188, 44, 40) if rg.random() < 0.72 else (226, 118, 100)
            if rg.random() < 0.22:                                       # a bud
                pt.disc(f[0], f[1], R * 0.55, tone)
                continue
            for j in range(5):
                a = t0 + 2 * math.pi * j / 5
                pt.disc(f[0] + R * 0.62 * math.cos(a), f[1] + R * 0.62 * math.sin(a), R * 0.6, tone)
            pt.disc(f[0], f[1], R * 0.24, (250, 214, 120))

    # an old plum: the trunk leans in from the foot of the picture, breaks back on itself and goes out at the head; its boughs
    # fill the silk to either side, twigs shooting straight up from them, flowers in knots where they part
    P = lambda L: [np.array([x * U, y]) for x, y in L]
    trunk = P([(0.06, 1.02), (0.2, 0.86), (0.36, 0.76), (0.31, 0.62), (0.45, 0.5), (0.6, 0.4), (0.55, 0.28), (0.72, 0.17), (0.9, 0.1)])
    boughs = [(P([(0.36, 0.76), (0.56, 0.73), (0.72, 0.64), (0.94, 0.62)]), 0.011), (P([(0.31, 0.62), (0.16, 0.52), (0.2, 0.4), (0.07, 0.3)]), 0.011),
              (P([(0.6, 0.4), (0.76, 0.42), (0.86, 0.35), (0.95, 0.36)]), 0.009), (P([(0.55, 0.28), (0.38, 0.22), (0.3, 0.12), (0.14, 0.1)]), 0.009),
              (P([(0.2, 0.86), (0.4, 0.92), (0.58, 0.88), (0.78, 0.92)]), 0.009)]
    pt.disc(U * 0.8, 0.24, 0.085, (238, 208, 150))                       # (the full moon behind it)
    dragon.ribbon(pt, trunk, 0.03, 0.008, ink, ew=0, gold=False)
    for L, w in boughs:
        dragon.ribbon(pt, L, w, w * 0.35, brown, ew=0, gold=False)
        for q0, q1 in zip(L[:-1], L[1:]):
            for t in rg.uniform(0.1, 0.95, 2):
                q, up = q0 + (q1 - q0) * t, rg.uniform(0.05, 0.12)
                e = q + np.array([rg.normal(0, 0.018), -up if rg.random() < 0.75 else up * 0.6])
                dragon.ribbon(pt, [q, (q + e) / 2 + rg.normal(0, 0.006, 2), e], w * 0.38, 0.0015, brown, ew=0, gold=False)
                flowers((q + e) / 2, int(rg.integers(1, 4)), 0.016)
                flowers(e, 1, 0.004)
        for q in L[1:]:
            flowers(q, int(rg.integers(3, 6)), 0.024)
    for q in trunk[2:]:
        flowers(q, int(rg.integers(2, 5)), 0.028)
    # bamboo: jointed stems, leaves in downward sprays
    u0 = U
    for x, lean, tone in ((0.3, 0.1, (74, 108, 78)), (0.58, -0.05, (48, 82, 58)), (0.8, 0.06, (110, 138, 104))):
        ps = [np.array([u0 + U * (x + lean * t), 1.0 - 1.05 * t]) for t in np.linspace(0, 1, 9)]
        for q0, q1 in zip(ps[:-1], ps[1:]):
            d = (q1 - q0) * 0.04
            dragon.ribbon(pt, [q0 + d, q1 - d], 0.0085, 0.0075, tone, ew=0, gold=False, smooth=False)
        for q in ps[2:]:
            for _ in range(int(rg.integers(3, 7))):
                a, ln = rg.uniform(0.25, 2.9), rg.uniform(0.07, 0.14)
                e = q + ln * np.array([math.cos(a), abs(math.sin(a)) * 0.9 + 0.1])
                if u0 + 0.02 < e[0] < u0 + U - 0.02:
                    dragon.ribbon(pt, [q, (q + e) / 2 + np.array([0, -0.008]), e], 0.004, 0.001, tone, ew=0, belly=0.0085, gold=False, n=9)
    dragon._blob(pt, [(u0 + U * 0.08, 0.99), (u0 + U * 0.14, 0.86), (u0 + U * 0.3, 0.79), (u0 + U * 0.5, 0.85), (u0 + U * 0.62, 0.99)], (150, 140, 124), ink, 0.004, gold=False)
    # hills behind hills, each paler than the one before it
    u0 = 2 * U
    xs = np.linspace(0, 1, 90)
    for lv, (base, amp, c) in enumerate(((0.42, 0.2, (196, 202, 196)), (0.58, 0.2, (150, 168, 162)), (0.76, 0.17, (98, 122, 112)), (0.93, 0.08, (58, 72, 62)))):
        q = rg.uniform(0, 6, 4)
        h = base - amp * (0.5 * np.maximum(0, np.sin(4.4 * xs + q[0])) + 0.32 * np.maximum(0, np.sin(9.0 * xs + q[1])) + 0.1 * np.sin(21 * xs + q[2]) + 0.05 * np.sin(47 * xs + q[3]))
        pt.poly([(u0 + U * x, y) for x, y in zip(xs, h)] + [(u0 + U, 1.0), (u0, 1.0)], c)
        if lv >= 2:
            for k in rg.integers(0, 90, 16):
                for j in range(3):
                    pt.disc(u0 + U * xs[k] + rg.normal(0, 0.006), h[k] - 0.008 - 0.012 * j, 0.012 - 0.003 * j, tuple(int(v * 0.72) for v in c))
    pt.disc(u0 + U * 0.74, 0.16, 0.04, (236, 176, 120))
    col = np.asarray(pt.to_np()[0])
    img = np.asarray(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), 'RGB').filter(ImageFilter.GaussianBlur(0.8)).resize((W, H), Image.LANCZOS)).astype(float)
    # washes run into the silk, the weave shows
    img = 255 - (255 - img) * (0.8 + 0.35 * fbm(H, W, 8, 4, 8))[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    return img * (0.97 + 0.03 * np.sin(xx * 2.3) * np.sin(yy * 2.3))[..., None]


def yulu_texture(W=960, H=1536, seed=4, short=False):
    """The carved 御路 slab: dragons among 如意 clouds, each after its flaming pearl, above 海水江崖 (the sea and its cliffs), inside a plain raised
    border.  u across the slab, v down it (v=0 at the top of the flight, where the dragon's head points).  Red: the relief, 0 its ground .. 1, every
    form swelling from its edge as a chisel leaves it (drawn in lines alone it was chalk on a slate); green: the fine carving by itself, 0.5: none.
    Five of them, each curled in its own place (one alone, as big as the slab, was a fat snake), and the clouds nearly as proud as they are, so that
    from across the court the whole stone is carved.
    short: for a flight about as long as its ramp is wide, two that face each other with one pearl between them (二龍戲珠)."""
    S = 2
    pt = _Paint(W, H, S, (90, 90, 90))
    rg = np.random.default_rng(seed)
    U = W / H

    def cut():
        return np.asarray(pt.img.resize((W, H), Image.LANCZOS)).astype(float)

    def blur(q, s):
        f = np.fft.rfft2(np.pad(q, 80, mode='edge'))
        fy, fx = np.fft.fftfreq(H + 160)[:, None], np.fft.rfftfreq(W + 160)[None]
        return np.fft.irfft2(f * np.exp(-2 * (math.pi * s) ** 2 * (fx ** 2 + fy ** 2)), s=(H + 160, W + 160))[80:80 + H, 80:80 + W]

    def swell(m, sizes=(5, 12, 24)):
        """A cut-out shape rounded off toward its edges: 0 there, 1 well inside."""
        return np.mean([np.sqrt(np.clip(2 * blur(m, s) - 1, 0, 1)) for s in sizes], 0)
    lum = lambda c: (0.3 * c[..., 0] + 0.59 * c[..., 1] + 0.11 * c[..., 2]) / 255.0  # noqa: E731
    ground = cut()
    # the sea: rows of scale waves, one behind the other, and three cliffs that stand out of it
    y, x = np.mgrid[0:H, 0:W] / float(H)
    sea = np.zeros((H, W))
    for k, v0 in enumerate(np.arange(0.8, 1.02, 0.034)):
        off = 0.038 if k % 2 else 0.0
        c = np.round((x - off) / 0.076) * 0.076 + off
        r = np.hypot(x - c, (y - v0 - 0.03) * 1.05) / 0.04
        on = (r < 1) & (y < v0 + 0.034)
        sea = np.where(on, 0.16 + 0.05 * (1 - r) + 0.075 * (0.5 + 0.5 * np.cos(r * 2 * math.pi * 3.0)), sea)
    rock = np.zeros((H, W))
    for cu, hh, w in ((U * 0.17, 0.15, 0.075), (U * 0.5, 0.215, 0.095), (U * 0.83, 0.16, 0.078)):
        t = np.clip((0.985 - y) / hh, 0, 1)
        half = w * (1 - t) ** 0.75 * (1 + 0.12 * np.sin(9 * t + 5 * cu))
        s_ = np.abs(x - cu) / np.maximum(half, 1e-4)
        ledge = 0.5 + 0.5 * np.cos((x - cu) / w * 9.0 + 3.0 * t)
        rock = np.maximum(rock, np.where((s_ < 1) & (t < 1), (0.3 + 0.26 * np.sqrt(np.clip(1 - s_, 0, 1))) * (0.82 + 0.18 * ledge), 0.0))
    # clouds, set close, none on another and each a different size
    done = []
    for _ in range(3000):
        u, v, R = rg.uniform(0.06, U - 0.06), rg.uniform(0.05, 0.79), rg.uniform(0.021, 0.036)
        if all(math.hypot(u - a_, (v - b_) * 1.15) > 1.5 * (R + r_) for a_, b_, r_ in done):
            done.append((u, v, R))
            dragon.cloud(pt, u, v, R, gold=dragon.GOLD, sd=1 if rg.random() < 0.5 else -1)
    c0 = cut()
    if short:
        for sx in (1, -1):
            path = [(0.075, 0.85), (0.30, 0.815), (0.405, 0.71), (0.25, 0.615), (0.115, 0.5), (0.17, 0.36), (0.315, 0.275)]
            dragon.draw(pt, _catmull([(U * (0.5 + sx * (a_ - 0.5)), b_) for a_, b_ in path], 60), 0.0215, seed=seed + sx, head=1.5)
        dragon.pearl(pt, U * 0.5, 0.19, 0.036)
    else:
        grow = min(1.17, (U / 0.625) ** 0.9)
        path = [(0.44, 0.47), (0.1, 0.5), (-0.33, 0.37), (-0.24, 0.08), (0.2, 0.02), (0.4, -0.19), (0.16, -0.41), (-0.12, -0.34)]
        for i, (u0, v0, sx, sc, turn) in enumerate(((0.3, 0.165, 1, 0.215, 0.1), (0.72, 0.285, -1, 0.21, -0.25), (0.285, 0.435, -1, 0.205, 0.2), (0.7, 0.55, 1, 0.215, -0.1), (0.3, 0.69, 1, 0.19, 0.3))):
            c_, s_ = sc * grow * math.cos(turn), sc * grow * math.sin(turn)
            dragon.draw(pt, _catmull([(U * u0 + sx * (a_ * c_ - b_ * s_), v0 + a_ * s_ + b_ * c_) for a_, b_ in path], 60), 0.0112 * grow, seed=seed + i, head=1.6)
        for u0, v0 in ((0.76, 0.12), (0.17, 0.3), (0.84, 0.44), (0.72, 0.735)):
            dragon.pearl(pt, U * u0, v0, 0.0135 * grow)
    c1 = cut()
    mc = np.clip(blur((np.abs(c0 - ground).max(-1) > 14).astype(float), 1.2), 0, 1)
    md = np.clip(blur((np.abs(c1 - c0).max(-1) > 10).astype(float), 1.8) * 1.6 - 0.3, 0, 1)
    h = np.maximum(sea, rock)
    h = np.maximum(h, mc * (0.17 + 0.36 * swell(mc, (4, 9, 16)) + 0.24 * (lum(c0) - 0.62)))
    hd = 0.3 + 0.52 * swell(md, (6, 13, 24)) + 0.26 * (lum(c1) - 0.62)
    h = h * (1 - md) + hd * md
    # the border: a flat band, a bead, and the ground sunk behind it
    e = np.minimum(np.minimum(x, U - x), np.minimum(y, 1 - y))
    band = np.clip((0.034 - e) / 0.004, 0, 1)
    bead = np.clip(1 - np.abs(e - 0.042) / 0.005, 0, 1) ** 0.5
    h = np.maximum(h * np.clip((e - 0.046) / 0.004, 0, 1), np.maximum(0.62 * band, 0.36 * bead))
    h = np.clip(blur(h, 1.3), 0, 1)
    return np.stack([h, np.clip(0.5 + 1.2 * (h - blur(h, 6.0)), 0, 1), np.zeros_like(h)], -1) * 255.0


def xumi_texture(W=2048, H=1976):
    """須彌座, the carving of a terrace's base: two spans of its balustrade (3.1 m) by the length of its profile (parts.XUMI at the size of the 三台,
    2.99 m along its curves).  From below: 圭角 with scrolled feet, a plain 下枋, 下梟 with a row of lotus leaves turned down, 束腰 - the drawn-in
    waist - with knots of flowers and ribbons (椀花結帶), 上梟 with the leaves turned up, a plain 上枋.  Red: the relief, 0 its ground .. 1;
    green: the fine carving by itself, 0.5: none; blue: where soot and moss sit - the ground between the forms, the grooves, the joints."""
    px = 3.1 / W
    X, Y = np.meshgrid((np.arange(W) + 0.5) * px, (np.arange(H)[::-1] + 0.5) * px)
    rel, fine = np.zeros((H, W)), np.zeros((H, W))

    def blur(q, s):
        """(round and round along the wall, held at the top and the foot)"""
        f = np.fft.rfft2(np.pad(q, ((60, 60), (0, 0)), mode='edge'))
        fy, fx = np.fft.fftfreq(H + 120)[:, None], np.fft.rfftfreq(W)[None]
        return np.fft.irfft2(f * np.exp(-2 * (math.pi * s) ** 2 * (fx ** 2 + fy ** 2)), s=(H + 120, W))[60:60 + H]

    def leaves(base, tip, n, shift, low):
        """A row of n lotus leaves from their base to their tips, each with a rolled rim, two curls and a rib; (relief, fine lines, where they are)."""
        w = 3.1 / n / 2
        a = (((X / (2 * w) + shift) % 1.0) - 0.5) * 2                                # -1 .. 1 across a leaf
        t = (Y - base) / (tip - base)
        k = abs(tip - base) / w
        q = np.clip((t - 0.46) / 0.54, 0, 1)
        f = np.where(t < 0.46, 0.965, 0.965 * (1 - q ** 2.1) ** 0.62 + 0.05 * np.clip(1 - np.abs(q - 0.93) / 0.07, 0, 1))
        on = (np.abs(a) < f) & (t > 0) & (t < 1)
        s = np.minimum(f - np.abs(a), (1 - t) * k * 0.9)                              # how far in from the rim
        body = 0.42 + 0.3 * np.sqrt(np.clip(1 - (a / np.maximum(f, 0.05)) ** 2, 0, 1)) + 0.28 * sstep(0.45, 0.98, t)
        roll = 0.13 * np.exp(-((s - 0.055) / 0.045) ** 2) - 0.2 * np.exp(-((s - 0.16) / 0.035) ** 2)
        ln = np.zeros_like(a)
        for sx in (-1, 1):
            dx, dy = a - sx * 0.43, (t - 0.36) * k
            r, th = np.hypot(dx, dy), np.arctan2(dy, dx * sx)
            ln += np.where(r < 0.36, (0.5 + 0.5 * np.cos(2 * math.pi * (r / 0.155 - th / (2 * math.pi)))) - 0.55, 0.0) * sstep(0.36, 0.28, r)
        rib = np.exp(-(a / 0.05) ** 2) * sstep(0.1, 0.3, t) * sstep(0.9, 0.7, t)
        return np.where(on, (body + roll + 0.1 * rib) * low, 0.0), np.where(on, 0.6 * ln - 0.5 * np.exp(-((np.abs(a) - 0.11) / 0.03) ** 2) * sstep(0.1, 0.3, t) * sstep(0.88, 0.7, t), 0.0), on

    for base, tip in ((1.215, 0.762), (1.863, 2.338)):
        for shift, low in ((0.5, 0.52), (0.0, 1.0)):                                 # a row behind, its tips between the tips before it
            h, l, on = leaves(base, tip, 8, shift, low)
            rel, fine = np.where(on, h, rel), np.where(on, l, fine)

    def band(P, w0, w1, top, x0):
        """A ribbon along the points P (metres from (x0, the middle of the waist)), folded lengthwise, lying at `top` of the relief."""
        P = _catmull(P, 40)
        lx, hx = P[:, 0].min() - w0 * 1.3, P[:, 0].max() + w0 * 1.3
        i = np.arange(int(math.floor((x0 + lx) / px)), int(math.ceil((x0 + hx) / px)))
        j = np.nonzero(np.abs(Y[:, 0] - 1.539) < 0.3)[0]
        x, y = np.meshgrid((i + 0.5) * px - x0, Y[j, 0] - 1.539)
        best, at = np.full(x.shape, 9.0), np.zeros(x.shape)
        w = w0 + (w1 - w0) * np.linspace(0, 1, len(P))
        for n, (p_, q_) in enumerate(zip(P[:-1], P[1:])):
            d = q_ - p_
            m = np.clip(((x - p_[0]) * d[0] + (y - p_[1]) * d[1]) / (d @ d + 1e-12), 0, 1)
            r = np.hypot(x - p_[0] - m * d[0], y - p_[1] - m * d[1]) / w[n]
            nearer = r < best
            best, at = np.where(nearer, r, best), np.where(nearer, (n + m) / len(P), at)
        on = best < 1
        h = top * (0.62 + 0.38 * np.sqrt(np.clip(1 - best ** 2, 0, 1))) + 0.07 * np.sin(at * 2 * math.pi * 3.5) * top
        l = np.where(on, -0.8 * np.exp(-((best - 0.42) / 0.1) ** 2), 0.0)
        ii = i % W
        J, I_ = np.meshgrid(j, ii, indexing='ij')
        old = rel[J, I_]
        up = on & (h > old)
        rel[J, I_] = np.where(up, h, old)
        fine[J, I_] = np.where(up, l, fine[J, I_])

    for x0 in (0.775, 2.325):                                                        # one knot under every span
        for sx in (-1, 1):
            m = lambda P: np.array(P) * (sx, 1.0)  # noqa: B023, E731
            band(m([(0.06, -0.03), (0.17, -0.15), (0.31, -0.13), (0.42, -0.03), (0.53, -0.08), (0.62, -0.19), (0.7, -0.16)]), 0.042, 0.018, 0.62, x0)
            band(m([(0.07, 0.0), (0.24, 0.02), (0.37, 0.09), (0.47, 0.19), (0.58, 0.15), (0.66, 0.05)]), 0.034, 0.014, 0.5, x0)
            band(m([(0.05, 0.02), (0.13, 0.15), (0.26, 0.2), (0.33, 0.13), (0.24, 0.05), (0.07, 0.01)]), 0.032, 0.03, 0.8, x0)
        dx, dy = (X - x0 + 1.55) % 3.1 - 1.55, Y - 1.539
        r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
        for R, n, rot, top in ((0.15, 8, 0.0, 0.86), (0.098, 8, math.pi / 8, 1.0)):    # a flower in two rows of petals
            e = R * (0.8 + 0.2 * np.abs(np.cos(n / 2 * (th - rot))) ** 0.7)
            on = r < e
            h = top * (0.55 + 0.45 * np.sqrt(np.clip(1 - (r / e) ** 2, 0, 1)) ** 0.5) - 0.16 * np.exp(-(np.abs(np.sin(n / 2 * (th - rot))) - 1.0) ** 2 / 0.004)
            rel, fine = np.where(on & (h > rel * 0.7), h, rel), np.where(on, -0.5 * np.exp(-(np.abs(np.cos(n / 2 * (th - rot))) - 1.0) ** 2 / 0.0008), fine)
        rel = np.where(r < 0.036, 0.8 + 0.3 * np.sqrt(np.clip(1 - (r / 0.036) ** 2, 0, 1)), rel)
    # the feet: scrolls set in pairs, a low arch between one pair and the next
    c = 3.1 / 4
    a = ((X / c) % 1.0 - 0.5) * c
    for sx in (-1, 1):
        dx, dy = a - sx * 0.125, Y - 0.17
        r, th = np.hypot(dx, dy), np.arctan2(dy, dx * sx)
        on = r < 0.115
        rel = np.where(on, np.maximum(rel, 0.35 + 0.35 * np.sqrt(np.clip(1 - (r / 0.115) ** 2, 0, 1))), rel)
        fine = np.where(on, (np.cos(2 * math.pi * (r / 0.052 + th / (2 * math.pi))) - 0.2) * 0.8 * sstep(0.115, 0.095, r), fine)
    arch = (np.abs(np.abs(a) - c / 2) < 0.14 * np.sqrt(np.clip(1 - (Y / 0.15) ** 2, 0, 1))) & (Y < 0.15)
    rel = np.where(arch, -0.35, rel)
    # the plain bands: a drafted margin
    for y0, y1 in ((0.371, 0.751), (2.396, 2.992)):
        inside = np.minimum(Y - y0, y1 - Y)
        fine += np.where(inside > 0, -0.8 * np.exp(-((inside - 0.045) / 0.007) ** 2), 0.0)
    rel = np.clip(blur(rel, 1.6), -0.35, 1.2)
    joints = sum(np.exp(-((Y - y) / 0.006) ** 2) for y in (0.348, 0.751, 1.228, 1.85, 2.37))
    soot = np.clip(1.5 * (blur(rel, 16) - rel), 0, 1) + np.clip(2.2 * (blur(rel, 5) - rel), 0, 1) + 0.45 * np.clip(-fine, 0, 1) + joints
    return np.stack([np.clip((rel + 0.35) / 1.55, 0, 1), np.clip(0.5 + 0.4 * blur(fine, 1.2), 0, 1), np.clip(blur(np.clip(soot, 0, 1), 1.0), 0, 1)], -1) * 255.0


def _wound(W, H, seed, path, r0, head, clouds, copies=(2, 1, 0), up=(0, -1), legs=None):
    """A dragon wound about something round, among 如意 clouds, unrolled (once round it across, foot to crown up): it closes on
    itself from right to left.  path: its spine, in units of the height; clouds: [(u, v, size, which way it trails)].
    Red: the relief, 0 its ground .. 1; green: the fine carving alone, what is left of it beside the broad forms the mesh
    has itself (0.5: nothing)."""
    from . import dragon
    S, U = 2, W / H
    pt = _Paint(3 * W, H, S, (90, 90, 90))
    w = W * S

    def again(fn):
        """Draw at places a turn apart, what lies further along the turn on top."""
        for k in copies:
            fn(k * U)

    def cut():
        return np.asarray(pt.img.crop((w, 0, 2 * w, H * S)).resize((W, H), Image.LANCZOS)).astype(float)

    def blur(a, q):
        """Soft, round the drum without a seam."""
        f = np.fft.rfft2(np.pad(a, ((H // 4, H // 4), (0, 0)), mode='edge'))
        fy, fx = np.fft.fftfreq(H + 2 * (H // 4))[:, None], np.fft.rfftfreq(W)[None]
        return np.fft.irfft2(f * np.exp(-2 * (math.pi * q) ** 2 * (fx ** 2 + fy ** 2)), s=(H + 2 * (H // 4), W))[H // 4:H // 4 + H]

    def swell(m):
        """A cut-out shape rounded off toward its edges: 0 there, 1 well inside."""
        return np.mean([np.sqrt(np.clip(2 * blur(m, q) - 1, 0, 1)) for q in (4, 9, 17)], 0)
    ground = cut()
    for (u, v, R, sd) in clouds:
        again(lambda o: dragon.cloud(pt, u + o, v, R, gold=dragon.GOLD, sd=sd))
    c0 = cut()
    kw = {} if legs is None else {'legs': legs}
    again(lambda o: dragon.draw(pt, path + [o, 0], r0, head=head, up=up, **kw))
    c1 = cut()
    lum = lambda c: (0.3 * c[..., 0] + 0.59 * c[..., 1] + 0.11 * c[..., 2]) / 255.0
    mc = blur((np.abs(c0 - ground).max(-1) > 14).astype(float), 1.0)
    md = blur((np.abs(c1 - c0).max(-1) > 10).astype(float), 1.6)
    md = np.clip(md * 1.6 - 0.3, 0, 1)
    h = mc * (0.16 + 0.26 * swell(mc) + 0.2 * (lum(c0) - 0.62))
    hd = 0.3 + 0.52 * swell(md) + 0.26 * (lum(c1) - 0.62)
    h = np.clip(blur(h * (1 - md) + hd * md, 1.3), 0, 1)
    return np.stack([h, 0.5 + 0.5 * (h - blur(h, 9.0)), np.zeros_like(h)], -1) * 255.0


def post_relief(W=1536, H=720, seed=5):
    """雲龍望柱頭, the head of a balustrade post: a dragon wound once and a third about the drum."""
    U = W / H
    rg = np.random.default_rng(seed)
    q = np.linspace(0, 1, 34)
    path = np.stack([0.05 + 1.33 * U * q, 0.86 - 0.6 * q + 0.085 * np.sin(2 * math.pi * 3.4 * q + 0.6)], 1)
    return _wound(W, H, seed, path, 0.062, 1.05, [(rg.uniform(0, U), rg.uniform(0.06, 0.96), rg.uniform(0.042, 0.062), rg.choice((-1, 1))) for _ in range(46)])


def shaft_relief(W=1040, H=2140, seed=9):
    """蟠龍, the shaft of a 華表 (6.3 m of it, 3.1 m round): the dragon climbs it in not quite two turns, its head under the cloud board."""
    U = W / H
    rg = np.random.default_rng(seed)
    q = np.linspace(0, 1, 40)
    path = np.stack([0.04 + 1.85 * U * q, 0.93 - 0.76 * q + 0.022 * np.sin(2 * math.pi * 4.6 * q + 0.4)], 1)
    cl = []
    for _ in range(4000):                                 # clouds set close, none on another
        u, v, R = rg.uniform(0, U), rg.uniform(0.015, 0.985), rg.uniform(0.0155, 0.022)
        if all(math.hypot(min(abs(u - a), U - abs(u - a)), (v - b) * 1.25) > 1.55 * (R + c) for a, b, c, _ in cl):
            cl.append((u, v, R, rg.choice((-1, 1))))
    return _wound(W, H, seed, path, 0.0235, 1.12, cl, copies=(2, 1, 0, -1), legs=((0.27, -1, 0.1), (0.36, 1, 0.7), (0.66, 1, 0.15), (0.75, -1, 0.8)))


TREAD_STAGES = (0.27, 0.58, 1.0)        # the shares of all its prints that are there at the three stages of the trodden snow


def trodden_texture(S=2048, side=5.12, seed=6):
    """Snow that many have walked on: a square of `side` metres that repeats, every print of a boot pressed into it one after the other - a flat
    sole, a groove where the toe dragged coming out, what it squeezed out standing round it as a low, broken rim, crumbs kicked about.  Drawn at three
    stages (TREAD_STAGES: the prints of a few, of many, of a whole evening), each stage with every print of the one before it, on top; between two of
    them the shader goes over from the one picture to the other.  (With one picture and a mark on each print, when it appears, those that showed were
    cut off hard at those that did not yet: thin black outlines all along the edge of a road.)
    What was trodden first has been trodden down again: before the next prints come the old ones are worn to dimples and packed, so that only the last
    ones are sharp.  (All as sharp as one another they were, seen low over the court, the ripples that wind makes in sand.)
    Returns how high it lies at each stage (S, S, 3; 0.8: untouched, one unit = 8 cm), and the pits alone (S, S, 3), 1 where they are darkest."""
    px = side / S
    rg = np.random.default_rng(seed)
    unit = lambda a: (a - a.mean()) / a.std()
    n1, n2, n0 = unit(fbm(S, S, seed, 4, 24)), unit(fbm(S, S, seed + 1, 4, 90)), unit(fbm(S, S, seed + 2, 3, 5))
    steps = []
    for _ in range(120):                                                             # people crossing it, most of them along the way
        a = rg.normal(0.0, 0.3) + math.pi * rg.integers(0, 2) if rg.random() < 0.72 else rg.uniform(0, 2 * math.pi)
        x, y, gait = rg.uniform(0, side), rg.uniform(0, side), rg.uniform(0.5, 0.68)
        for k in range(int(side / gait) + 1):
            f = 1 if k % 2 else -1
            q = a + rg.normal(0, 0.05)
            steps.append((x + math.sin(q) * k * gait + math.cos(q) * f * 0.1, y + math.cos(q) * k * gait - math.sin(q) * f * 0.1, q + f * rg.uniform(0.05, 0.25)))
    steps += [(rg.uniform(0, side), rg.uniform(0, side), rg.uniform(0, 2 * math.pi)) for _ in range(420)]        # and some who stood about
    rg.shuffle(steps)
    N = len(steps)
    R = int(0.3 / px)
    j, i = np.mgrid[-R:R + 1, -R:R + 1]
    # (snow is soft and light goes through it: with every edge as sharp as it was cut, beside a fire the ground was cracked mud)
    f2 = np.fft.fftfreq(S)[:, None] ** 2 + np.fft.rfftfreq(S)[None, :] ** 2
    soft = lambda a, m: np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (math.pi * m / px) ** 2 * f2), (S, S))

    def prints(H, pit, first, last, shade, at_foot, hard):
        """Those from `first` to `last` pressed into it, their floors `shade` dark.  hard: how much of the ground they meet is packed already - there a boot
        leaves only its outline and a few crumbs."""
        for n in range(first, last):
            x, y, a = steps[n]
            rp = np.random.default_rng((seed, n))                                     # (the same foot at every stage)
            size, press, slant, squeezed, drag, dl = rp.uniform(0.92, 1.08), rp.uniform(0.03, 0.055), rp.uniform(-1, 1), rp.uniform(0.004, 0.012), rp.uniform(0.0, 0.02), rp.uniform(0.05, 0.14)
            u, v = i * px / size, j * px / size
            c, s = math.cos(a), math.sin(a)
            w, l = u * c - v * s, u * s + v * c                                       # across the sole, along it (toe +)
            J, I_ = (j + int(y / px)) % S, (i + int(x / px)) % S
            q2, q1 = n2[J, I_], n1[J, I_]
            half = np.interp(l, [-0.14, -0.1, -0.03, 0.05, 0.1, 0.145], [0.031, 0.039, 0.031, 0.049, 0.045, 0.018])
            d = np.maximum(np.abs(w + 0.006 * np.sin(l * 14.0)) - half, np.abs(l) - 0.14)     # how far out of the sole (m)
            d = np.maximum(d, np.hypot(np.maximum(np.abs(w) - half + 0.022, 0), np.maximum(np.abs(l) - 0.118, 0)) - 0.022) + 0.006 * q2
            old = H[J, I_]
            lies = float(old[d < 0].mean())
            loose = float(np.clip((lies + 0.045) / 0.035, 0.0, 1.0)) * (1.0 - hard) + 0.12 * (1.0 - hard) + 0.1        # (1: nobody has stood here yet)
            sole = lies - press * min(loose, 1.0) + 0.001 * np.cos(l * 95.0) * (np.abs(l) < 0.12) - 0.007 * loose * (l < -0.045) + 0.006 * slant * w / 0.05 + 0.0018 * q2
            k = sstep(0.005, -0.013, d)                                                # (its walls: steep, a finger's breadth)
            rim = np.exp(-np.maximum(d, 0) / 0.011) * sstep(-0.004, 0.004, d) * np.clip(0.4 + 0.6 * q1 + 0.5 * q2, 0, 1.8) * squeezed * (0.35 + 0.65 * loose)
            on = d < 0.036
            new = np.where(on, np.where(d < 0.004, old * (1 - k) + sole * k, old) + rim, old)
            if drag * loose > 0.004:                                                   # the toe drags on the way out
                g = np.exp(-(w / 0.026) ** 2) * sstep(0.09, 0.13, l) * sstep(0.13 + dl, 0.13 + 0.2 * dl, l) * drag * loose
                new = new - g * (d > -0.004)
            H[J, I_] = new
            foot = np.exp(-np.maximum(-d, 0) / 0.024) * sstep(0.004, -0.008, d)        # dark along the foot of its walls (a softer dark than a line: that was a drawing in ink)
            pit[J, I_] = np.where(on, np.clip(pit[J, I_] * (1 - k) + (shade * (0.35 + 0.65 * min(loose, 1.0)) + at_foot * foot) * k, 0, 1), pit[J, I_])
        return H, pit

    def crumbs(H, n, sd):
        """What the boots have kicked out and dropped: lumps of a finger's to a walnut's size, more in some places than in others."""
        rc = np.random.default_rng((seed, 99, sd))
        m = int(0.03 / px)
        jj, ii = np.mgrid[-m:m + 1, -m:m + 1]
        for x, y, r, keep in zip(rc.integers(0, S, n), rc.integers(0, S, n), rc.uniform(0.005, 0.02, n) ** 1.0, rc.normal(0, 1, n)):
            if n1[y, x] + 0.5 * keep < 0.2:
                continue
            J, I_ = (jj + y) % S, (ii + x) % S
            q = np.hypot(ii, jj) * px / r + 0.22 * n2[J, I_]
            H[J, I_] += 0.62 * r * np.sqrt(np.clip(1.0 - q * q, 0.0, 1.0))
        return H

    def worn(H, pit, m, keep):
        """Trodden over by all who came after: the edges gone, half of it filled with powder, the rest pressed flat."""
        wide = soft(H, 0.11)
        return wide + keep * (soft(H, m) - wide) + 0.0014 * n2, soft(pit, m) * keep * 0.75

    high, pits = [], []
    at = [int(round(N * (1.0 - q))) for q in TREAD_STAGES]                           # where in the row of all prints each stage begins (they all end with the last)
    for stage in range(3):
        # (how dark their floors are: single prints in white snow are dark all over, or they are taken for loaves lying on it; where step lies on step
        # the snow between them is gone, and only the foot of a wall is dark)
        H, pit = 0.002 * n1 + 0.0012 * n2 + (0.0, 0.002, 0.007)[stage] * n0, np.zeros((S, S))
        if stage == 2:
            H, pit = prints(H, pit, at[2], at[1], 0.4, 0.25, 0.0)
            H, pit = worn(crumbs(H, 700, 1), pit, 0.022, 0.5)
        if stage >= 1:
            H, pit = prints(H, pit, at[1], at[0], (0.0, 0.62, 0.45)[stage], 0.3, (0.0, 0.0, 0.3)[stage])
            H, pit = worn(crumbs(H, (0, 260, 700)[stage], 2), pit, (0.0, 0.010, 0.015)[stage], (0.0, 0.86, 0.66)[stage])
        H, pit = prints(H, pit, at[0], N, (0.86, 0.74, 0.6)[stage], 0.3, (0.0, 0.1, 0.45)[stage])
        H = crumbs(H, (130, 300, 650)[stage], 3)
        high.append(np.clip(0.8 + soft(H, 0.006) / 0.08, 0, 1))
        pits.append(np.clip(soft(pit, 0.008), 0, 1))
    return np.stack(high, -1), np.stack(pits, -1)


def build_all(force=False):
    """Generate all textures (cached; all of them again once the code that draws them has changed)."""
    src = zlib.crc32(b''.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read() for f in ('tex.py', 'dragon.py')))
    os.makedirs(CACHE, exist_ok=True)
    if not os.path.exists(p('drawn_by')) or open(p('drawn_by')).read() != str(src):
        force = True
        for f in os.listdir(CACHE):
            if f.startswith('plaque_'):
                os.remove(p(f))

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
    if need('arch_silks.png'):
        save(arch_silks_texture(), 'arch_silks.png')
    if need('badges.png'):
        save(badge_texture(), 'badges.png')
    if need('lan_silks.png'):
        save(lantern_silks(), 'lan_silks.png')
    if need('moon.png'):
        a = moon_texture()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA').save(p('moon.png'))
    if need('post_rel.png'):
        save(post_relief(), 'post_rel.png')
    if need('shaft_rel.png'):
        save(shaft_relief(), 'shaft_rel.png')
    if need('xumi_rel.png'):
        save(xumi_texture(), 'xumi_rel.png')
    if need('tread.png') or need('tread_hgt.png'):
        t, dark = trodden_texture()
        save16(t, 'tread_hgt.png')                                                 # (its slopes in 16 bits: in 8 the flat soles came out terraced)
        save(dark * 255.0, 'tread.png')
    if need('yulu_hgt.png'):
        # three slabs side by side: for long flights, and two for those not much longer than the ramp is wide (parts._ramp takes its third)
        slabs = [yulu_texture(), yulu_texture(H=1120, seed=9, short=True), yulu_texture(H=1286, seed=23)]
        save(np.concatenate([np.asarray(Image.fromarray(np.clip(s_, 0, 255).astype(np.uint8)).resize((960, 1536), Image.LANCZOS)).astype(float) for s_ in slabs], 1), 'yulu_hgt.png')
    for ch, nm in [('福', 'lan_fu'), ('壽', 'lan_shou'), ('喜', 'lan_xi')]:
        if need(nm + '.png'):
            save(lantern_panel_texture(char=ch), nm + '.png')
    with open(p('drawn_by'), 'w') as fh:
        fh.write(str(src))
    return CACHE


PLAQUES = {
    'huangji_dian': '皇極殿', 'zhongji_dian': '中極殿', 'jianji_dian': '建極殿', 'huangji_men': '皇極門',
    'qianqing_men': '乾清門', 'qianqing_gong': '乾清宮', 'jiaotai_dian': '交泰殿', 'kunning_gong': '坤寧宮',
    'kunning_men': '坤寧門', 'tianyi_men': '天一之門', 'qinan_dian': '欽安殿', 'xuanwu_men': '玄武門', 'wu_men': '午門',
    'duan_men': '端門', 'chengtian_men': '承天之門', 'daming_men': '大明門', 'donghua_men': '東華門',
    'xihua_men': '西華門', 'wenhua_dian': '文華殿', 'wuying_dian': '武英殿', 'taimiao': '太廟',
    'zhengyang_men': '正陽門', 'huiji_men': '會極門', 'guiji_men': '歸極門', 'wenzhao_ge': '文昭閣',
    'wucheng_ge': '武成閣', 'jiaotai_men': '交泰門', 'longzong_men': '隆宗門', 'jingyun_men': '景運門',
    'zhongzuo_men': '中左門', 'zhongyou_men': '中右門', 'houzuo_men': '後左門', 'houyou_men': '後右門', 'yuntai_men': '雲臺門',
    'rijing_men': '日精門', 'yuehua_men': '月華門', 'zhaoren_dian': '昭仁殿', 'hongde_dian': '弘德殿', 'wenhua_men': '文華門',
    'wuying_men': '武英門', 'quezuo_men': '闕左門', 'queyou_men': '闕右門',
    'rack_yumin': '與民同樂', 'aoshan': '鰲山', 'aoshan_r': '皇圖鞏固', 'aoshan_l': '帝道遐昌',
}
PLAQUE_SIZE = {'tianyi_men': (1640, 400), 'rack_yumin': (1152, 400), 'aoshan': (1152, 428), 'aoshan_r': (300, 1790), 'aoshan_l': (300, 1790)}       # 橫匾 on the festival archways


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
