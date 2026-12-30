"""鰲山, the lantern mountain before the 午門, rebuilt from the Ming pictures of one.

《憲宗元宵行樂圖》 (1485) shows the court's own: a timber shed "wholly covered in green boughs of pine and cypress",
stacked in four stages, every stage hung with canopy, ball and many-sided lanterns and set with images of
immortals - the Eight Immortals on the fourth - and a lantern in the arched door at the middle.  The one in 《南都繁會
景物圖卷》 has six doorways below, 鰲山 on the main lintel, deities with round haloes on its middle stage and a small
pavilion on the summit.  《酌中志》 卷十六 knows them in the last reigns "square and round, some as high as
thirteen tiers, the close attendants sent up to light the lamps".

So: a base with three arched passages through it (six doorways), four stages stepping back above it - the lower ones
square, the upper round - each with its great lanterns under the eave, painted silk lit from behind, and a row of lamps
along the railing that light the images from below; and the summit pavilion: thirteen tiers of light.
The size (30 m by 12, 23 m high), the swags, the silk pictures and the guy ropes are this model's own."""
import math
import numpy as np
import bpy
from mathutils import Matrix
from .core import MB, box, boxz, cyl, lathe, sweep, prism, grid, instance, proto_coll, quat_from_axes, quat_z, T, rng, coll
from . import env, mats, parts, dressing, figures

# half length, half depth, foot and head of each stage
STAGES = [(15.0, 6.2, 0.0, 6.2), (12.4, 5.1, 6.2, 9.9), (9.6, 4.3, 9.9, 13.4), (6.9, 3.6, 13.4, 16.6), (4.4, 2.9, 16.6, 19.4)]
SQUARE = (None, None, 5.0, 3.0, 2.4)                       # exponent of each stage's plan: None = square, 2 = round
DOORS = [(0.0, 5.4, 2.6), (-8.4, 3.4, 2.5), (8.4, 3.4, 2.5)]
EAVE = 0.45
DULL_RED, OLD_GOLD = (0.23, 0.014, 0.012), (0.3, 0.165, 0.035)
_protos = {}


# ─────────────────────────────────────────────────────────── materials
def m_bough(name):
    """Fresh-cut pine and cypress, some days old: at night, with the lamps in front of it, next to black.  (Any greener, hung with lamps and red
    silk, it was a Christmas tree; with as much red in it as a living pine shows by day, the lamplight turned it into a scorched brown crust.)"""
    return mats.m_foliage(name, (0.006, 0.027, 0.0155), (0.018, 0.053, 0.0275))


def m_twig(name):
    """The stems of the cut sprays: bare dark wood.  (The park trees' bark, with snow along the top of every twig, drew white scratches all over the
    mountain.)"""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    b.out(b.principled(base=(0.035, 0.024, 0.016), rough=0.9))
    return m


def m_matting(name):
    """Reed mats (蘆蓆) lashed over the frame behind the boughs."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uv = b.coord('UV')
    s = b.sep(uv)
    w = b.math('MULTIPLY', b.math('SINE', b.math('MULTIPLY', b.math('ADD', s[0], s[1]), 95.0)), b.math('SINE', b.math('MULTIPLY', b.math('SUBTRACT', s[0], s[1]), 95.0)))
    n = b.noise(b.geom('Position'), 1.7, 4, 0.6)
    k = b.math('MULTIPLY', b.maprange(w, -1, 1, 0.65, 1.1), b.maprange(n, 0.3, 0.7, 0.6, 1.1))
    b.out(b.principled(base=b.mixc(1.0, (0.12, 0.085, 0.045), b.comb(k, k, k), 'MULTIPLY'), rough=0.9, normal=b.bump(w, 0.4, 0.01)))
    return m


def m_fir_pole(name):
    """杉篙: barked fir poles, weathered grey-brown, their grain running the length."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    n = b.noise(b.vmath('MULTIPLY', b.geom('Position'), (14.0, 14.0, 1.2)), 1.0, 4, 0.6)
    b.out(b.principled(base=b.mixc(n, (0.09, 0.06, 0.038), (0.26, 0.19, 0.125)), rough=0.8, normal=b.bump(n, 0.5, 0.008)))
    return m


def m_red_cloth(name):
    """Coarse red cloth hung over the walls of the passages, in long folds."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    s = b.sep(b.geom('Position'))
    # folds of every width, that wander and run together, not a corrugated sheet
    f = b.noise(b.comb(b.math('MULTIPLY', b.math('ADD', s[1], b.math('MULTIPLY', b.math('SUBTRACT', b.noise(b.geom('Position'), 0.5, 2, 0.5), 0.5), 0.9)), 4.4), b.math('MULTIPLY', s[2], 0.22), b.math('MULTIPLY', s[0], 0.22)), 1.0, 3, 0.55)
    f = b.maprange(f, 0.3, 0.7, -1.0, 1.0)
    k = b.maprange(f, -1, 1, 0.45, 1.1)
    b.out(b.principled(base=b.mixc(1.0, (0.2, 0.012, 0.009), b.comb(k, k, k), 'MULTIPLY'), rough=0.9, sheen=0.2, normal=b.bump(f, 0.6, 0.05)))
    return m


def m_rope(name):
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    b.out(b.principled(base=(0.2, 0.15, 0.085), rough=0.95))
    return m


def m_scroll_silk(name):
    """Paintings on pale silk with lamps standing behind them: amber where a flame is near, sinking to umber at the
    frame, the silk's own creases and the shadow of the battens showing."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uvv = b.coord('UV')
    uv = b.sep(uvv)
    c = b.img(mats.T('lan_silks.png'), uvv)
    rnd = b.sep(b.attr('Col'))[0]
    px = b.math('FRACT', b.math('MULTIPLY', uv[0], 3.0))
    hot = None
    for k, (x0, y0, s) in enumerate(((0.33, 0.2, 1.0), (0.7, 0.5, 0.8), (0.36, 0.78, 0.7))):
        x0 = b.math('ADD', x0, b.math('MULTIPLY', b.math('SUBTRACT', b.math('FRACT', b.math('MULTIPLY', rnd, 7.3 + k)), 0.5), 0.2))
        dx = b.math('DIVIDE', b.math('SUBTRACT', px, x0), 0.34)
        dy = b.math('DIVIDE', b.math('SUBTRACT', uv[1], y0), 0.2)
        g = b.math('MULTIPLY', s, b.math('EXPONENT', b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dy, dy)), -1.0)))
        hot = g if hot is None else b.math('ADD', hot, g)
    ed = b.math('MINIMUM', b.math('MULTIPLY', b.math('MINIMUM', px, b.math('SUBTRACT', 1.0, px)), 0.55), b.math('MINIMUM', uv[1], b.math('SUBTRACT', 1.0, uv[1])))
    batten = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('MULTIPLY', uv[1], 3.0)), 0.5)), 0.46, 0.49, 1.0, 0.55)
    crease = b.maprange(b.noise(b.geom('Position'), 3.0, 4, 0.65), 0.3, 0.7, 0.7, 1.12)
    glow = b.math('MULTIPLY', b.math('ADD', 0.12, hot), b.math('MULTIPLY', b.maprange(ed, 0.0, 0.07, 0.3, 1.0), b.math('MULTIPLY', batten, crease)))
    glow = b.math('MULTIPLY', b.math('MULTIPLY', glow, b.maprange(rnd, 0.0, 1.0, 0.7, 1.25)), mats.flicker(b, 0.08, 0.15))
    # (ink and colour stand between the lamp and the eye: twice as dense as on a sheet looked at by day, and the lamps no brighter
    # than lets one see what is painted - brighter, these were empty boxes of light)
    dense = b.vmath('MULTIPLY', b.vmath('MULTIPLY', c, c), c)
    warm = b.mixc(1.0, dense, b.mixc(b.math('MINIMUM', hot, 1.0), (0.9, 0.36, 0.09), (1.0, 0.58, 0.2)), 'MULTIPLY')
    b.out(b.principled(base=b.vmath('MULTIPLY', c, (0.4, 0.36, 0.3)), rough=0.75, emit=warm, emit_s=b.math('MULTIPLY', glow, 0.85)))
    return m


def m_lamp_smoke(name):
    """The smoke of some hundreds of oil lamps going up from the mountain, seen by their light: a thin warm breath over the
    summit, without an edge anywhere, gone against the sky some metres up."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    t = b.sep(b.coord('UV'))[1]
    n = b.noise(b.vmath('MULTIPLY', b.coord('Object'), (0.26, 0.26, 0.17)), 1.0, 3, 0.5, dist=0.5)
    lw = b.n('ShaderNodeLayerWeight', Blend=0.5)
    core = b.math('POWER', b.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.6)
    torn = b.maprange(n, 0.3, 0.72, 0.12, 1.0, 'SMOOTHSTEP')
    # (thickest where it leaves the eaves: begun higher up it hung over the roof by itself, a stain on the sky)
    fade = b.math('MULTIPLY', b.math('POWER', b.math('SUBTRACT', 1.0, t), 1.7), b.maprange(t, 0.0, 0.05, 0.4, 1.0, 'SMOOTHSTEP'))
    e = b.n('ShaderNodeEmission')
    b.link(b.mixc(b.maprange(t, 0.02, 0.42, 0.0, 1.0, 'SMOOTHSTEP'), (1.0, 0.63, 0.35), (0.38, 0.47, 0.62)), e.inputs['Color'])      # warm over the lamps, grey by moonlight above
    b.link(b.math('ADD', 0.03, b.math('MULTIPLY', b.math('POWER', b.math('SUBTRACT', 1.0, t), 2.2), 0.42)), e.inputs['Strength'])
    mx = b.n('ShaderNodeMixShader')
    b.link(env.veil(b, b.math('MULTIPLY', b.math('MULTIPLY', core, torn), b.math('MULTIPLY', fade, 0.15))), mx.inputs[0])
    b.link(b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1, 1)).outputs[0], mx.inputs[1])
    b.link(e.outputs[0], mx.inputs[2])
    b.out(mx.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    return m


def m_lamp_air(name):
    """The night air about the mountain, lit by all its lamps together: a breath of rose-gold in the haze behind it, strongest over
    its shoulders, gone some way above the roofs, and nothing near the ground, where its lamps' light lies on the snow itself.
    UV.x: how far out (0..1)."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    q = b.sep(b.coord('UV'))[0]
    k = b.math('MULTIPLY', b.math('EXPONENT', b.math('MULTIPLY', b.math('POWER', b.math('DIVIDE', q, 0.4), 1.5), -1.0)), b.maprange(q, 0.6, 1.0, 1.0, 0.0, 'SMOOTHSTEP'))
    k = b.math('MULTIPLY', b.math('MULTIPLY', k, b.maprange(b.sep(b.geom('Position'))[2], 2.0, 20.0, 0.0, 1.0, 'SMOOTHSTEP')), b.math('SUBTRACT', 1.0, b.geom('Backfacing')))
    # (with its share of blue: orange alone, laid thin over a night sky, is brown smog; and the farther one stands off, the more of it there is to look through)
    k = b.math('MULTIPLY', k, b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 100.0, 1000.0, 0.3, 1.5))
    e = b.n('ShaderNodeEmission', Color=(1.0, 0.8, 0.8, 1.0), Strength=0.42)
    mx = b.n('ShaderNodeMixShader')
    b.link(env.veil(b, b.math('MULTIPLY', k, 0.12)), mx.inputs[0])
    b.link(b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1, 1)).outputs[0], mx.inputs[1])
    b.link(e.outputs[0], mx.inputs[2])
    b.out(mx.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    return m


for _f in (m_bough, m_twig, m_matting, m_fir_pole, m_rope, m_scroll_silk, m_red_cloth, m_lamp_smoke, m_lamp_air):
    setattr(mats, _f.__name__, _f)


# ─────────────────────────────────────────────────────────── boughs
def proto_bough(v=0):
    """A cut spray of pine 0.9 m long: stem along +x, face up +z.  v 3 and 4 carry snow."""
    key = ('bough', v)
    if key in _protos:
        return _protos[key]
    r = rng(880 + v)
    mb = MB()
    t = np.linspace(0, 1, 6)
    side = r.normal(0, 0.05)
    path = np.stack([0.86 * t, side * np.sin(3 * t), 0.05 * np.sin(math.pi * t) - 0.1 * t ** 2], 1)
    sweep(mb, [(0.012, 0.0), (-0.006, 0.0104), (-0.006, -0.0104)], path, mat=1, smooth=True)
    C, R, N = [], [], []
    for i in range(11):
        q = (i + 0.6) / 11
        sg = 1 if i % 2 else -1
        off = sg * r.uniform(0.07, 0.2) * math.sin(math.pi * min(1.0, 0.25 + q * 0.85)) if i < 10 else 0.0
        c = np.array([0.88 * q + abs(off) * 0.5, side * math.sin(3 * q) + off, 0.05 * math.sin(math.pi * q) - 0.1 * q ** 2 + r.normal(0, 0.012)])
        C.append(c)
        R.append(r.uniform(0.11, 0.185))
        N.append((0.25 + r.normal(0, 0.25), sg * 0.35 + r.normal(0, 0.25), 1.0))
        if abs(off) > 0.05:
            sweep(mb, [(0.006, 0.0), (-0.003, 0.0052), (-0.003, -0.0052)], np.array([(0.88 * q, side * math.sin(3 * q), c[2]), c]), mat=1)
    C, R, N = np.array(C), np.array(R), np.array(N, float)
    n = len(C)
    snowy = v >= 3
    dressing._tufts(mb, C, R, N, np.full(n, 0.9 if snowy else 0.0), r.uniform(0, 1, n), r, mat=0, k=11, inner=(0.1, 0.2), droop=0.35)
    if snowy:
        # thin broken pads on the tufts, the needles standing through between them
        for i in range(n):
            if r.random() < 0.8:
                dressing._snow_load(mb, C[i] + (0.0, 0.0, 0.028), R[i] * r.uniform(0.75, 1.1), R[i] * r.uniform(0.4, 0.7), 0.018, r, mat=2, reach=(0.3, 1.15), lift=r.uniform(0.012, 0.026), flat=True)
    ob = mb.obj(f'proto_bough_{v}', [mats.mat('bough'), mats.mat('twig'), mats.mat('snow')], proto_coll())
    _protos[key] = ob
    return ob


class Boughs:
    """Collects sprays, then instances them."""

    def __init__(self, r, proto=proto_bough):
        self.r, self.proto = r, proto
        self.P, self.X, self.Z, self.S, self.V = [], [], [], [], []

    def lay(self, P, N, down=0.75, out=(0.35, 0.8), scale=(0.8, 1.25), snow=0.0, side=0.35):
        """Sprays at P (n,3), pointing out along N (n,2 or n,3) and down."""
        P = np.asarray(P, float).reshape(-1, 3)
        n, r = len(P), self.r
        if n == 0:
            return
        N = np.asarray(N, float)
        if N.shape[1] == 2:
            N = np.c_[N, np.zeros(n)]
        t = np.c_[-N[:, 1], N[:, 0], np.zeros(n)]
        z = np.array([0.0, 0.0, 1.0])
        x = N * r.uniform(*out, n)[:, None] + t * r.normal(0, side, n)[:, None] - z * (down + r.normal(0, 0.18, n))[:, None]
        f = N * 0.8 + z * 0.6 + r.normal(0, 0.25, (n, 3))
        self.P.append(P)
        self.X.append(x / np.linalg.norm(x, axis=1, keepdims=True))
        self.Z.append(f)
        self.S.append(r.uniform(*scale, n))
        self.V.append(np.where(r.random(n) < snow, r.integers(3, 5, n), r.integers(0, 3, n)))

    def build(self, name, C):
        P, X, Z, S, V = (np.concatenate(q) for q in (self.P, self.X, self.Z, self.S, self.V))
        Z = Z - X * np.einsum('ij,ij->i', X, Z)[:, None]
        # a spray that hangs steeply has shed its snow
        V = np.where((V >= 3) & (Z[:, 2] < 0.7 * np.linalg.norm(Z, axis=1)), V - 3, V)
        Q = quat_from_axes(X, Z)
        for v in range(5):
            k = V == v
            if k.any():
                instance(f'{name}_bough_{v}', self.proto(v), P[k], Q[k], S[k], C)
        return len(P)


# ─────────────────────────────────────────────────────────── plan geometry
def outline(k, grow=0.0):
    """Plan of stage k, counter-clockwise."""
    a, b = STAGES[k][0] + grow, STAGES[k][1] + grow
    e = SQUARE[k]
    if e is None:
        c = 0.0 if k == 0 else 0.9
        if c == 0:
            return np.array([(-a, -b), (a, -b), (a, b), (-a, b)], float)
        return np.array([(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)], float)
    t = np.linspace(0, 2 * math.pi, 56, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.stack([a * np.sign(c) * np.abs(c) ** (2 / e), b * np.sign(s) * np.abs(s) ** (2 / e)], 1)


def walk(poly, ds, phase=0.5):
    """Points spaced ds along a closed plan with their outward normals."""
    Q = np.vstack([poly, poly[:1]])
    d = np.diff(Q, axis=0)
    ln = np.linalg.norm(d, axis=1)
    s = np.r_[0.0, np.cumsum(ln)]
    n = max(3, int(round(s[-1] / ds)))
    q = (np.arange(n) + phase) * s[-1] / n
    i = np.clip(np.searchsorted(s, q, side='right') - 1, 0, len(ln) - 1)
    f = (q - s[i]) / ln[i]
    return Q[i] + d[i] * f[:, None], np.stack([d[i, 1], -d[i, 0]], 1) / ln[i][:, None]


def front(k, x, off=0.0):
    """|y| of the face of stage k at x (its long sides), set off by `off`."""
    a, b = STAGES[k][0], STAGES[k][1]
    e = SQUARE[k]
    return (b if e is None else b * (1 - np.minimum(np.abs(np.asarray(x, float)) / a, 0.98) ** e) ** (1 / e)) + off


# on the long faces of each stage: the painted screens (x, width, height), the great lanterns between them, the images before them
SCREENS = {1: ((0.0, 3.45, 6.9, 10.2), 2.15, 1.75), 2: ((1.35, 4.05, 6.75), 1.85, 2.0), 3: ((0.0, 2.5, 4.75), 1.6, 1.85), 4: ((0.0, 1.95), 1.55, 1.6)}
GREAT = {1: ('gongdeng', 1.2, (1.72, 5.18, 8.55, 11.75)), 2: ('huagai', 1.2, (0.0, 2.7, 5.4, 8.0)), 3: ('gongdeng', 0.95, (1.25, 3.65, 5.75)), 4: ('lotus', 1.15, (0.97, 2.9))}


def screens():
    """(stage, x, z, w, h) of every painted screen on one long face."""
    out = []
    for k, (X, w, h) in SCREENS.items():
        z = STAGES[k][2] + 0.62 + h / 2 + (0.25 if k == 1 else 0.0)
        out += [(k, sx * px, z, w, h) for px in X for sx in ((-1, 1) if px else (1,))]
    return out


def in_door(x, z, m=0.0):
    x, z = np.asarray(x, float), np.asarray(z, float)
    o = np.zeros(np.broadcast(x, z).shape, bool)
    for (cx, w, hs) in DOORS:
        q = w / 2 + m
        dx = np.abs(x - cx)
        o |= (dx < q) & (z < hs + np.sqrt(np.maximum(q * q - dx * dx, 0.0)))
    return o


# ─────────────────────────────────────────────────────────── silk
def swag(mb, p0, p1, drop, rad, col, r, mat):
    """A length of dyed silk gathered between two knots."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n, m = 15, 13
    t = np.linspace(0, 1, n)
    P = p0 + (p1 - p0) * t[:, None]
    P[:, 2] -= drop * (1 - (2 * t - 1) ** 2)
    ax = (p1 - p0) / np.linalg.norm(p1 - p0)
    out = np.cross(ax, (0, 0, 1.0))
    a = np.linspace(0, 2 * math.pi, m)
    ph = r.uniform(0, 6)
    k = 0.35 + 0.65 * np.sin(math.pi * t) ** 0.8
    rr = rad * (1 + 0.24 * np.cos(4 * a[None, :] + ph + 2.2 * t[:, None]) + 0.1 * np.cos(7 * a[None, :] - 3 * t[:, None])) * k[:, None]
    G = P[:, None, :] + (rr * np.cos(a))[..., None] * out * 0.62 + (rr * np.sin(a))[..., None] * np.array([0, 0, 1.0])
    C = np.ones((n, m, 4))
    C[..., :3] = np.asarray(col) * (0.8 + 0.3 * np.cos(4 * a[None, :] + ph + 2.2 * t[:, None]))[..., None]
    grid(mb, G, mat=mat, UV=np.stack(np.meshgrid(t * 3, a * rad, indexing='ij'), -1), smooth=True, vcol=C)


def rosette(mb, c, R, nrm, col, r, mat, tails=0.7):
    """綵球: a knot of gathered silk with two hanging ends."""
    c, nrm = np.asarray(c, float), np.asarray(nrm, float)
    t = np.array([-nrm[1], nrm[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    a = np.linspace(0, 2 * math.pi, 37)
    q = np.linspace(0, 1, 5)
    for i, (s, dep) in enumerate(((1.0, 0.0), (0.74, 0.35), (0.45, 0.62))):
        ph = r.uniform(0, 6)
        rr = R * s * q[:, None] * (1 + 0.07 * np.sin(9 * a + ph))
        h = R * (dep + 0.2 * q[:, None] * np.sin(9 * a + ph) + 0.3 * (1 - q[:, None] ** 2))
        G = c + (rr * np.cos(a))[..., None] * t + (rr * np.sin(a))[..., None] * z + h[..., None] * nrm
        C = np.ones((5, 37, 4))
        C[..., :3] = np.asarray(col) * (0.72 + 0.3 * q[:, None] + 0.12 * np.sin(9 * a + ph))[..., None]
        grid(mb, G, mat=mat, UV=np.stack(np.meshgrid(q * R, a * R, indexing='ij'), -1), smooth=True, vcol=C)
    for sg in (-1, 1) if tails else ():
        u, v = np.linspace(0, 1, 5), np.linspace(0, 1, 9)
        U, V = np.meshgrid(u, v, indexing='ij')
        w = 0.16 * R / 0.24
        ph = r.uniform(0, 6)
        L = tails * r.uniform(0.85, 1.2)
        G = c + ((U - 0.5) * w * (0.5 + 0.6 * V) + sg * (0.05 + 0.13 * V))[..., None] * t - (V * L + 0.05 * np.abs(U - 0.5) * 2 * (V > 0.95))[..., None] * z \
            + (0.05 + 0.028 * np.sin(5 * U + 2 * V + ph) * V)[..., None] * nrm
        C = np.ones((5, 9, 4))
        C[..., :3] = np.asarray(col) * 0.92
        grid(mb, G, mat=mat, UV=np.stack([U * w, V * L], -1), smooth=True, vcol=C)


# ─────────────────────────────────────────────────────────── the mountain
def _rail(mb, k, r, gaps=()):
    """Vermilion railing round the terrace at the head of stage k."""
    z = STAGES[k][3] + 0.02
    pl = outline(k, EAVE - 0.1)
    P, N = walk(pl, 1.3, 0.0)
    for (x, y) in P:
        box(mb, (x, y, z + 0.4), (0.085, 0.085, 0.8), mat=2)
        lathe(mb, [(0.0, 0.0), (0.045, 0.02), (0.05, 0.06), (0.02, 0.1), (0.0, 0.12)], n=6, c=(x, y, z + 0.8), mat=3)
    B, _ = walk(pl, 0.26, 0.5)
    for (x, y) in B:
        box(mb, (x, y, z + 0.33), (0.032, 0.032, 0.5), mat=2)
    ring = np.vstack([pl, pl[:1]])
    for (h, w, t) in ((0.68, 0.07, 0.06), (0.58, 0.05, 0.035), (0.09, 0.06, 0.05)):
        for a, b in zip(ring[:-1], ring[1:]):
            d = b - a
            L = float(np.linalg.norm(d))
            box(mb, (0, 0, 0), (L, w, t), mat=2, M=Matrix.Translation(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, z + h)) @ Matrix.Rotation(math.atan2(d[1], d[0]), 4, 'Z'))


def _edge_snow(mb, k, r):
    """What lies along the edge of terrace k, on the pine at its lip and on the top rail: low rounded lengths, broken off where the boughs
    have shaken it down and where lamps hang under it."""
    z = STAGES[k][3]
    for grow, zz, wide, high, share, L0, L1 in ((EAVE + 0.06, z - 0.005, 0.19, 0.105, 0.56, 0.5, 2.6), (EAVE - 0.1, z + 0.735, 0.05, 0.05, 0.6, 0.3, 1.9)):
        pl = outline(k, grow)
        P, N = walk(pl, 0.1, 0.0)
        n = len(P)
        i = int(r.integers(0, 12))
        while i < n - 4:
            m = int(r.uniform(L0, L1) / 0.1)
            if r.random() < share:
                q = np.arange(i, min(i + m, n))
                if len(q) > 3 and np.max(np.linalg.norm(np.diff(P[q], axis=0), axis=1)) < 0.3:
                    t = np.linspace(0, 1, len(q))
                    env_ = np.sqrt(np.clip(np.sin(math.pi * np.clip(t, 0.02, 0.98)), 0, 1)) * (0.72 + 0.28 * np.sin(r.uniform(4, 9) * t + r.uniform(0, 6)) + r.normal(0, 0.05, len(q)))
                    w, h = wide * (0.55 + 0.45 * env_), high * np.clip(env_, 0.08, 1.4)
                    a = np.linspace(-0.12 * math.pi, 1.12 * math.pi, 9)
                    G = np.stack([P[q, 0][:, None] + N[q, 0][:, None] * w[:, None] * np.cos(a), P[q, 1][:, None] + N[q, 1][:, None] * w[:, None] * np.cos(a),
                                  zz + h[:, None] * np.sin(a) * (1 + 0.12 * np.sin(5 * a + 9 * t[:, None]))], -1)
                    grid(mb, G, mat=4, UV=np.stack(np.meshgrid(t * m * 0.1, a * 0.1, indexing='ij'), -1), smooth=True)
            i += m + int(r.uniform(0.2, 1.3) / 0.1)


def _panel(mb, x, z, w, h, y, sg, i, rnd):
    """A tall painting on silk (tex.lantern_silks: plum, bamboo, hills) in a lacquered frame, lit from behind, on the
    face y (sg: the way it looks)."""
    a, c = w / 2, h / 2
    V = [(x + a * sg, y, z - c), (x - a * sg, y, z - c), (x - a * sg, y, z + c), (x + a * sg, y, z + c)]
    UV = [((i + 0.02) / 3, 0.01), ((i + 0.98) / 3, 0.01), ((i + 0.98) / 3, 0.99), ((i + 0.02) / 3, 0.99)]
    mb.add(V, [(0, 1, 2, 3)], UV=UV, mat=7, col=(rnd, 0, 0, 1))
    for (dx, dz, wx, wz) in ((0, c + 0.05, w + 0.2, 0.1), (0, -c - 0.05, w + 0.2, 0.1), (a + 0.05, 0, 0.1, h), (-a - 0.05, 0, 0.1, h)):
        box(mb, (x + dx, y, z + dz), (wx, 0.14, wz), mat=2)
        box(mb, (x + dx, y + sg * 0.075, z + dz), (max(wx - 0.05, 0.035), 0.02, max(wz - 0.05, 0.035)), mat=3)


def _screen(mb, x, z, w, h, y, sg, band, i, r, yaw=0.0):
    """A painted silk (tex.arch_silks: 0 dragons, 1 lotus scroll, 2 cranes, 3 magpies) stretched over a lamp box on a stage's face,
    turned by `yaw` to follow the round ones."""
    a, c = w / 2, h / 2
    M = Matrix.Translation((x, y, z)) @ Matrix.Rotation(yaw, 4, 'Z')
    V = [(a * sg, 0, -c), (-a * sg, 0, -c), (-a * sg, 0, c), (a * sg, 0, c)]
    u0, u1, v0, v1 = (i + 0.02) / 5, (i + 0.98) / 5, 1 - (band + 0.98) / 4, 1 - (band + 0.02) / 4
    mb.add(V, [(0, 1, 2, 3)], UV=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)], mat=12, col=(float(r.uniform(0.2, 0.93)), float(r.random()), float(r.choice([0.55, 0.72, 0.85, 0.95], p=[0.24, 0.26, 0.26, 0.24])), 1), M=M)
    for (dx, dz, wx, wz) in ((0, c + 0.05, w + 0.2, 0.1), (0, -c - 0.05, w + 0.2, 0.1), (a + 0.05, 0, 0.1, h), (-a - 0.05, 0, 0.1, h)):
        box(mb, (dx, -sg * 0.02, dz), (wx, 0.2, wz), mat=2, M=M)
        box(mb, (dx, sg * 0.085, dz), (max(wx - 0.05, 0.035), 0.02, max(wz - 0.05, 0.035)), mat=3, M=M)


def _archivolt(mb, cx, w, hs, y, sg):
    """The painted board round an opening, gilt beads along its edges."""
    a = np.linspace(math.pi, 0, 25)
    lo = [(cx - w / 2, 0.0), (cx - w / 2, hs * 0.5)] + [(cx + w / 2 * math.cos(q), hs + w / 2 * math.sin(q)) for q in a] + [(cx + w / 2, hs * 0.5), (cx + w / 2, 0.0)]
    W = 0.32
    hi = [(cx - w / 2 - W, 0.0), (cx - w / 2 - W, hs * 0.5)] + [(cx + (w / 2 + W) * math.cos(q), hs + (w / 2 + W) * math.sin(q)) for q in a] + [(cx + w / 2 + W, hs * 0.5), (cx + w / 2 + W, 0.0)]
    lo, hi = np.array(lo), np.array(hi)
    yo = y + sg * 0.14
    G = np.stack([np.c_[lo[:, 0], np.full(len(lo), y), lo[:, 1]], np.c_[lo[:, 0], np.full(len(lo), yo), lo[:, 1]],
                  np.c_[hi[:, 0], np.full(len(lo), yo), hi[:, 1]], np.c_[hi[:, 0], np.full(len(lo), y), hi[:, 1]]], 1)
    grid(mb, G, mat=2, smooth=False, flip=sg > 0)
    for q in (lo * 0.9 + hi * 0.1, lo * 0.1 + hi * 0.9):
        sweep(mb, [(0.026 * math.cos(t), 0.026 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], np.c_[q[:, 0], np.full(len(q), yo), q[:, 1]], up=(0, 1, 0), mat=3, smooth=True)


def _peak(B, mb, x, y, z, H, R, r, snow=0.25):
    """A crag of the mountain: boughs lashed in a ragged cone round a pole."""
    cyl(mb, (x, y, z), 0.06, H * 0.95, n=6, mat=1)
    P, N = [], []
    n = int(26 * H * (R + 0.35))
    lean = r.normal(0, 0.1, 2)
    for _ in range(n):
        t = r.random() ** 1.35
        a = r.uniform(0, 2 * math.pi)
        q = R * (1 - t) ** 0.85 * (0.75 + 0.3 * math.sin(3 * a + 5 * t)) * 0.7
        P.append((x + lean[0] * t * H + q * math.cos(a), y + lean[1] * t * H + q * math.sin(a), z + 0.25 + t * (H - 0.2)))
        N.append((math.cos(a), math.sin(a)))
    B.lay(P, N, down=0.35, out=(0.5, 0.9), scale=(0.75, 1.15), snow=snow)


def _wash(name, C, loc, rot, sx, sy, power, col, spread=None):
    """A broad soft light standing for a whole face of lanterns.  It dies away with distance as the light of any lamp does: gold at
    the mountain's foot, half gone where the crowd stands, and at the far end of the square the snow is the moon's again.
    spread: the opening of its beam in degrees."""
    L = bpy.data.lights.new(name, 'AREA')
    if spread:
        L.spread = math.radians(spread)
    L.shape = 'RECTANGLE'
    L.size, L.size_y = sx, sy
    L.energy = power
    L.color = col
    o = bpy.data.objects.new(name, L)
    o.location = loc
    o.rotation_euler = rot
    C.objects.link(o)
    o.visible_camera = False
    o.visible_glossy = False
    return o


def build(name, x, y, coll_, seed=11, wash=1.0):
    C = coll(name, coll_)
    r = rng(seed)
    mb = MB()
    B = Boughs(r)
    # frame materials: 0 matting, 1 fir poles, 2 vermilion, 3 gilt, 4 snow, 5 rope, 6 dyed silk, 7 painted silk, then the boards
    ms = [mats.mat('matting'), mats.mat('fir_pole'), mats.mat('verm'), mats.mat('gold'), mats.mat('snow'), mats.mat('rope'), mats.mat('streamer_silk'), mats.mat('scroll_silk'),
          mats.plaque_mat('aoshan'), mats.plaque_mat('aoshan_r'), mats.plaque_mat('aoshan_l'), mats.mat('red_cloth'), mats.mat('gate_silk')]
    a0, b0, _, h0 = STAGES[0]
    # ── the base: matting on poles, three passages through it
    for sg in (-1, 1):
        parts.face_with_arches(mb, -a0, a0, sg * b0, 0.0, h0, DOORS, 0, outward=sg)
        V = [(sg * a0, -b0, 0), (sg * a0, b0, 0), (sg * a0, b0, h0), (sg * a0, -b0, h0)]
        mb.add(V, [(0, 1, 2, 3)] if sg > 0 else [(3, 2, 1, 0)], UV=[(v[1], v[2]) for v in V] if sg > 0 else [(v[1], v[2]) for v in V[::-1]], mat=0)
        for (cx, w, hs) in DOORS:
            _archivolt(mb, cx, w, hs, sg * b0, sg)
    for (cx, w, hs) in DOORS:                                  # their walls and vaults hung with red cloth
        q = np.linspace(math.pi, 0, 17)
        lo = np.array([(cx - w / 2, 0.0)] + [(cx + w / 2 * math.cos(t), hs + w / 2 * math.sin(t)) for t in q] + [(cx + w / 2, 0.0)])
        G = np.stack([np.c_[lo[:, 0], np.full(len(lo), yy), lo[:, 1]] for yy in np.linspace(-b0, b0, 5)], 1)
        grid(mb, G, mat=0, smooth=True)
        # ribs of bent poles that carry the matting, and rails lashed along them; the red cloth hangs from the rail at
        # head height, looped up between the ribs
        ribs = np.linspace(-b0 + 0.35, b0 - 0.35, 8)
        inner = lambda d: np.array([(cx - w / 2 + d, 0.0)] + [(cx + (w / 2 - d) * math.cos(t), hs + (w / 2 - d) * math.sin(t)) for t in q] + [(cx + w / 2 - d, 0.0)])
        for yy in ribs:
            L_ = inner(0.07)
            sweep(mb, [(0.075 * math.cos(t), 0.075 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], np.c_[L_[:, 0], np.full(len(L_), yy), L_[:, 1]], up=(0, 1, 0), mat=1, smooth=True)
        for sx in (-1, 1):
            for zz in (1.9, hs):
                cyl(mb, (0, 0, -b0 + 0.2), 0.05, 2 * b0 - 0.4, n=7, mat=1, M=Matrix.Translation((cx + sx * (w / 2 - 0.17), 0, zz)) @ Matrix.Rotation(-math.pi / 2, 4, 'X'))
            for y0, y1 in zip(ribs[:-1], ribs[1:]):
                t = np.linspace(0, 1, 9)
                top = 1.93 + 0.0 * t
                foot = 0.75 + 0.42 * np.sin(math.pi * t) + r.normal(0, 0.02, 9)
                bulge = 0.05 + 0.05 * np.abs(np.sin(3 * math.pi * t))
                cloth = np.stack([np.c_[cx + sx * (w / 2 - 0.2 - bulge * e), y0 + 0.08 + t * (y1 - y0 - 0.16), top + (foot - top) * s] for s, e in ((0, 0.4), (0.35, 0.8), (0.7, 1.0), (1.0, 1.1))], 1)
                grid(mb, cloth, mat=11, smooth=True, flip=sx > 0)
    # ── stages and terraces
    for k in range(1, 5):
        prism(mb, outline(k), STAGES[k][2], STAGES[k][3], mat=0, caps=False)
    for k in range(5):
        z = STAGES[k][3]
        prism(mb, outline(k, EAVE), z - 0.16, z, mat=1)
        prism(mb, outline(k, EAVE + 0.03), z - 0.2, z - 0.03, mat=2, caps=False)
        prism(mb, outline(k, EAVE - 0.28), z + 0.001, z + 0.05, mat=4)
        _rail(mb, k, r)
    # ── boughs over every face, laid like thatch from the foot up
    for k in range(5):
        a, b, z0, z1 = STAGES[k]
        for zz in np.arange(z0 + 0.35, z1 - 0.05, 0.36):
            P, N = walk(outline(k, 0.02), 0.36, r.random())
            P = P + r.normal(0, 0.05, P.shape)
            Z = zz + r.normal(0, 0.09, len(P))
            keep = np.ones(len(P), bool)
            if k == 0:
                f = np.abs(np.abs(P[:, 1]) - b0) < 0.4
                keep &= ~(f & in_door(P[:, 0], Z - 0.35, 0.42))
                for (px, pz, w_, h_) in _panels():              # leave the pictures clear
                    keep &= ~(f & (np.abs(np.abs(P[:, 0]) - px) < w_ / 2 + 0.16) & (np.abs(Z - 0.25 - pz) < h_ / 2 + 0.2))
                keep &= ~(f & (np.abs(np.abs(P[:, 0]) - 3.44) < 0.45) & (np.abs(Z - 2.9) < 2.2))
            else:
                f = np.abs(np.abs(P[:, 1]) - front(k, P[:, 0])) < 0.35
                for (k_, px, pz, w_, h_) in screens():
                    if k_ == k:
                        keep &= ~(f & (np.abs(P[:, 0] - px) < w_ / 2 + 0.2) & (np.abs(Z - 0.22 - pz) < h_ / 2 + 0.24))
            B.lay(np.c_[P, Z][keep], N[keep], down=0.8, out=(0.45, 1.05), scale=(0.95, 1.45))
        # a thick garland along the terrace's edge, holding the snow
        P, N = walk(outline(k, EAVE + 0.02), 0.27, r.random())
        B.lay(np.c_[P, np.full(len(P), z1 - 0.02) + r.normal(0, 0.04, len(P))], N, down=0.35, out=(0.5, 1.0), scale=(0.6, 1.05))
        # and long sprays nobody trimmed, by twos and threes, standing out past it and hanging over the storey below: no terrace ends in a ruled line
        P, N = walk(outline(k, EAVE - 0.02), 0.31, r.random())
        i = np.flatnonzero(np.convolve(r.random(len(P)) < 0.13, np.ones(3), 'same') > 0)
        B.lay(np.c_[P[i], np.full(len(i), z1 - 0.06) + r.normal(0, 0.06, len(i))], N[i], down=0.55, out=(0.7, 1.25), scale=(1.0, 1.6), side=0.6)
        _edge_snow(mb, k, r)
    # wreaths of pine round the passages
    for (cx, w, hs) in DOORS:
        R = w / 2 + 0.52
        arc = np.linspace(0.02, math.pi - 0.02, int(R * math.pi / 0.17))
        pts = [(cx + R * math.cos(t), hs + R * math.sin(t), math.cos(t), math.sin(t)) for t in arc] + \
              [(cx + sg * R, zz, sg, 0.0) for zz in np.arange(0.5, hs, 0.2) for sg in (-1, 1)]
        for sg in (-1, 1):
            q = np.array(pts)
            B.lay(np.c_[q[:, 0], np.full(len(q), sg * (b0 + 0.1)), q[:, 1]], np.c_[q[:, 2] * 0.35, np.full(len(q), sg * 0.8), q[:, 3] * 0.35], down=0.45, scale=(0.55, 0.85))
    # ── crags of pine that break the steps into a mountain
    for k in range(4):
        a1, b1 = STAGES[k + 1][:2]
        z = STAGES[k][3]
        w = (STAGES[k][0] - a1)
        for sx in (-1, 1):
            for (fx, fy, H, R) in ((0.45, -0.55, 3.1, 0.85), (0.5, 0.55, 2.6, 0.8), (0.62, 0.0, 1.9, 0.7)):
                H *= r.uniform(0.75, 1.2) * (1.0 - 0.1 * k)
                _peak(B, mb, sx * (a1 + w * fx), b1 * fy, z, H, R * r.uniform(0.85, 1.15), r)
    # whole young pines among them, set up where nobody would look for a step: they break the terraces' outline, on one side here, on the other there
    for (px, py, k, H, R) in ((-11.0, -4.1, 0, 5.4, 1.5), (13.2, -2.6, 0, 4.6, 1.4), (10.6, -3.4, 1, 4.9, 1.35), (-9.3, 0.6, 1, 4.4, 1.3), (-7.6, -2.7, 2, 4.5, 1.2), (7.9, 1.0, 2, 3.9, 1.15), (5.6, -1.9, 3, 3.4, 1.0),
                              (-5.4, 0.9, 3, 3.9, 1.05), (11.2, 3.9, 0, 5.2, 1.5), (-13.0, 2.4, 0, 4.8, 1.4), (-8.9, 3.2, 1, 4.6, 1.3), (7.2, 2.9, 2, 4.2, 1.2)):
        _peak(B, mb, px, py, STAGES[k][3], H, R, r, snow=0.32)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _peak(B, mb, sx * (a0 + 0.9), sy * (b0 - 0.4), 0.0, r.uniform(4.2, 5.6), 1.35, r)
            _peak(B, mb, sx * (a0 + 0.7), sy * (b0 - 2.6), 0.0, r.uniform(2.4, 3.4), 1.0, r)
    # ── the great posts (鰲柱) before the piers, twined with pine
    for sg in (-1, 1):
        for px in (3.44 - 0.0, 6.3, 10.55, 14.55):
            for sx in (-1, 1):
                if px == 3.44:
                    continue
                X, Y = sx * px, sg * (b0 + 0.45)
                cyl(mb, (X, Y, 0.0), 0.17, h0 - 0.05, n=12, mat=2)
                lathe(mb, [(0.3, 0.0), (0.32, 0.12), (0.26, 0.2), (0.19, 0.3)], n=12, c=(X, Y, 0.0), mat=3)
                t = np.linspace(0, 1, 34)
                an = t * 5.2 * math.pi + r.uniform(0, 6)
                B.lay(np.c_[X + 0.17 * np.cos(an), Y + 0.17 * np.sin(an), 0.6 + t * (h0 - 1.0)], np.c_[np.cos(an), np.sin(an)], down=0.7, scale=(0.4, 0.6))
    # ── pictures on the piers, the boards beside the middle door, the name over it
    for sg in (-1, 1):
        for i, (px, pz, w, h) in enumerate(_panels()):
            for sx in (-1, 1):
                _panel(mb, sx * px, pz, w, h, sg * (b0 + 0.1), sg, (i + (sx > 0) + (sg > 0)) % 3, float(r.random()) * 0.94)
        for sx, m in ((1, 9), (-1, 10)):                       # read from the right as one faces it
            X = sx * 3.44 * -sg
            _board(mb, X, sg * (b0 + 0.2), 2.95, 0.62, 3.7, sg, m)
        _board(mb, 0.0, sg * (b0 + EAVE + 0.12), h0 + 0.72, 3.5, 1.3, sg, 8, tilt=0.16)
        for j, (k, px, pz, w, h) in enumerate(screens()):
            yi, yo = float(front(k, max(abs(px) - w / 2, 0.0))), float(front(k, abs(px) + w / 2))
            if px == 0.0:
                yi = yo = float(front(k, w / 2, 0.02))
            _screen(mb, px, pz, w, h, sg * ((yi + yo) / 2 + 0.17), sg, {1: (0, 3)[int(round(abs(px) / 3.45)) % 2], 2: 2, 3: 1, 4: 2}[k], int(r.integers(0, 5)), r,
                    yaw=-sg * (1 if px >= 0 else -1) * math.atan2(yi - yo, w) * -1.0)
    # ── silk: one row of long swags, under the eave of the base, knotted at every other post.  The terraces above are pine and lamplight only
    P, N = walk(outline(0, EAVE + 0.1), 4.4, 0.0)
    z = STAGES[0][3] - 0.24
    for i in range(len(P)):
        p0, p1 = np.r_[P[i], z], np.r_[P[(i + 1) % len(P)], z]
        if np.linalg.norm(p1 - p0) < 5.5:
            swag(mb, p0, p1, 0.62, 0.16, (DULL_RED, OLD_GOLD)[i % 2], r, 6)
        rosette(mb, p0 + np.r_[N[i], 0] * 0.05, 0.3, np.r_[N[i], 0], DULL_RED, r, 6, tails=0.9)
    for sg in (-1, 1):                                       # long streamers at the corners
        for px in (12.9, 6.35):
            for sx in (-1, 1):
                q = px if px > 10 else px
                zt = STAGES[1][3] - 0.35 if px > 10 else STAGES[1][3] - 0.35
                yy = sg * (STAGES[1][1] + EAVE + 0.35)
                if px > 10:
                    yy, zt = sg * (b0 + EAVE + 0.4), h0 + 0.65
                    dressing.streamer(mb, sx * q, yy, zt, 0.6, 4.6, 0.0 if sg < 0 else math.pi, r, col=(0.5, 0.27, 0.04) if sx > 0 else (0.38, 0.022, 0.018),
                                      edge=(0.3, 0.02, 0.016) if sx > 0 else (0.5, 0.28, 0.05), mat=6, wood=2, nv=40)
    # ── how it stands up: poles and lashings at the ends, ladders, guy ropes
    for sx in (-1, 1):
        for yy in np.linspace(-b0 + 1.0, b0 - 1.0, 5):
            cyl(mb, (sx * (a0 + 0.16), yy, 0.0), 0.075, h0 + 0.5, n=7, mat=1)
            for zz in (1.5, 3.4, 5.2):
                cyl(mb, (sx * (a0 + 0.16), yy, zz - 0.1), 0.1, 0.2, n=7, mat=5)
        for zz in (1.5, 3.4, 5.2):
            cyl(mb, (0, 0, -b0 + 0.6), 0.06, 2 * b0 - 1.2, n=7, mat=1, M=Matrix.Translation((sx * (a0 + 0.3), 0, zz)) @ Matrix.Rotation(-math.pi / 2, 4, 'X'))
    _ladder(mb, (a0 + 1.75, 1.6, 0.0), (a0 + 0.55, 1.6, h0 + 1.0))
    _ladder(mb, (12.4 + 1.45, 2.4, h0), (12.4 + 0.5, 2.4, STAGES[1][3] + 0.9))
    for sx in (-1, 1):
        for sy in (-1, 1):
            p0, p1 = np.array([sx * 3.6, sy * 2.6, STAGES[4][3] - 0.1]), np.array([sx * 23.0, sy * 10.5, 0.1])
            t = np.linspace(0, 1, 14)[:, None]
            P = p0 + (p1 - p0) * t
            P[:, 2] -= 0.9 * np.sin(math.pi * t[:, 0])
            sweep(mb, [(0.013 * math.cos(q), 0.013 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 6)[:-1]], P, mat=5, smooth=True)
            cyl(mb, (p1[0], p1[1], 0.0), 0.07, 0.6, n=7, mat=1)
    ob = mb.obj(name + '_frame', ms, C)
    ob.location = (x, y, 0)
    # ── lanterns
    n_l = _lanterns(name, x, y, C, r)
    smoke(name, x, y, C)
    air(name, x, y, C)
    # ── immortals on the terraces: the Eight on the fourth stage, six haloed deities on the third, on the second
    #    boys, attendants and officials of heaven; some of the close attendants still up there lighting lamps
    _company(name, x, y, C, r)
    _summit(name, x, y, C, r)
    n_b = 0
    for q in B.P:
        q += (x, y, 0.0)
    n_b = B.build(name, C)
    # ── the light of it all on the forecourt: a broad glow from either face, and from the south door and the lamps
    #    massed over it a stronger one that gives everybody a long soft shadow
    warm = (1.0, 0.56, 0.23)
    if wash:
        down = math.radians(78)
        # (three hundred lamps are some three thousand candela: on the snow thirty metres off that is ten times the full moon,
        # at eighty no more than the moon itself.  The mountain is what lights this court, and the light goes blue where it ends)
        # Half of it comes from the middle of the upper tiers alone, and throws everybody's shadow away from the mountain.
        # (Three times as strong, the bare snow round it was the brightest thing in the picture, flat and cream as under floodlights,
        # and the mountain a dark mass on it.  It is the lanterns themselves that must be bright, look.LEVELS 'hill'.)
        _wash(name + '_wash_s', C, (x, y - b0 - 1.7, 8.6), (math.radians(75), 0, math.pi), 25.0, 12.5, 3000.0 * wash, warm)
        # (the upper storeys shine far over the heads of the crowd: long shadows come toward the lens, and the foot is not flooded for it)
        _wash(name + '_wash_key_s', C, (x, y - b0 - 1.7, 15.5), (math.radians(80), 0, math.pi), 3.0, 2.2, 7000.0 * wash, warm, spread=115.0)
        # (to the north mostly on the snow: let run on level as far as the 午門 it made that whole wall a flat red board)
        _wash(name + '_wash_n', C, (x, y + b0 + 1.7, 8.6), (math.radians(38), 0, 0), 25.0, 12.5, 2600.0 * wash, warm, spread=104.0)
        # (and the stronger light of the upper tiers here too, on the snow and on the backs of whoever goes toward the gate, spent before it gets there:
        # with as little of it as there was, one step past the mountain the court was steel grey, as if somebody had put it out)
        _wash(name + '_wash_key_n', C, (x, y + b0 + 1.7, 13.5), (math.radians(50), 0, 0), 3.0, 2.2, 6000.0 * wash, warm, spread=78.0)
        for sx in (-1, 1):
            _wash(name + f'_wash_{"we"[sx > 0]}', C, (x + sx * (a0 + 1.9), y, 7.5), (down, 0, -sx * math.pi / 2), 9.0, 10.0, 1300.0 * wash, warm)
            _wash(name + f'_wash_key_{"we"[sx > 0]}', C, (x + sx * (a0 + 1.9), y - 1.5, 13.5), (down, 0, -sx * math.pi / 2), 2.4, 2.0, 2000.0 * wash, warm, spread=125.0)
    print(f'[aoshan] lanterns {n_l}, boughs {n_b}, frame {len(ob.data.vertices)} verts')
    return ob


def _panels():
    """Centres (|x|, z), widths and heights of the silk pictures on the piers of the base."""
    return [(4.98, 2.6, 1.5, 2.75), (11.55, 2.6, 1.45, 2.65), (13.4, 2.6, 1.45, 2.65)]


def _board(mb, X, Y, z, w, h, sg, mat, tilt=0.0):
    M = Matrix.Translation((X, Y, z)) @ Matrix.Rotation(0.0 if sg < 0 else math.pi, 4, 'Z') @ Matrix.Rotation(tilt, 4, 'X')
    V = [(-w / 2, -0.06, -h / 2), (w / 2, -0.06, -h / 2), (w / 2, -0.06, h / 2), (-w / 2, -0.06, h / 2)]
    mb.add(V, [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=mat, M=M)
    box(mb, (0, 0.0, 0), (w + 0.06, 0.1, h + 0.06), mat=3, M=M)


def _ladder(mb, p0, p1, w=0.5):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0)
    for s in (-1, 1):
        d = np.array([0, s * w / 2, 0])
        sweep(mb, [(0.035 * math.cos(q), 0.035 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 7)[:-1]], np.array([p0 + d, p1 + d]), mat=1, caps=True, smooth=True)
    for t in np.arange(0.35, L - 0.1, 0.34) / L:
        q = p0 + (p1 - p0) * t
        sweep(mb, [(0.02 * math.cos(a), 0.02 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6)[:-1]], np.array([q - (0, w / 2 + 0.05, 0), q + (0, w / 2 + 0.05, 0)]), mat=1, smooth=True)


def _burn(r):
    """How a lamp burns: a few guttering or out, some low, most well, the odd one freshly trimmed."""
    return float(r.choice([-0.88, -0.6, -0.1, 0.6, 1.5], p=[0.14, 0.28, 0.3, 0.18, 0.1]))


def _lanterns(name, x, y, C, r):
    """Few and large, not a scatter of sparks: under the eave of every terrace the great lanterns, one between each two
    screens; at the ends two rows of ball, gourd and gauze ones; small lamps standing along the railings."""
    by, LP, LM, LF, n = {}, [], [], [], 0
    hue = {'gongdeng': ('red', 'red', 'yellow'), 'huagai': ('red', 'white', 'red', 'yellow'), 'lotus': ('white', 'red', 'white')}
    for k, (kind, s, X) in GREAT.items():
        z = STAGES[k][3] - 0.2 - 0.22 * s
        for sg in (-1, 1):
            for j, px in enumerate(X):
                for sx in ((-1, 1) if px else (1,)):
                    q = (x + sx * px + r.normal(0, 0.04), y + sg * front(k, px, 0.42), z + r.normal(0, 0.03))
                    # (big and small by turns, the biggest in the middle: all of a size and evenly spaced they were rows of bulbs)
                    # Each terrace has two or three that lead, trimmed bright; the others hang among them half burnt down
                    s_ = round(s * ((1.5, 0.72, 1.3, 0.62)[j] if k != 2 else (1.62, 0.7, 1.28, 0.8)[j]), 2)
                    by.setdefault((kind, hue[kind][(j + (sx > 0)) % len(hue[kind])], s_), []).append((*q, float(r.uniform(0.7, 1.4)) if j % 2 == 0 and r.random() < 0.8 else _burn(r) - 0.25))
                    LP.append((q[0], q[1] + sg * 0.32, q[2] - 0.8 * s))
        # the ends
        a, b = STAGES[k][0], STAGES[k][1]
        for sx in (-1, 1):
            for row, (dz, kd, cc, s2) in enumerate(((0.45, 'ball', ('red', 'yellow', 'white'), 1.0), (1.75, ('shadeng', 'gourd')[k % 2], ('red', 'red', 'green', 'yellow'), 0.8))):
                Yk = np.arange(-(b - 1.1), b - 1.0, 2.6) + (0.5 if row else 0.0)
                for j, py in enumerate(Yk):
                    px = a * (1 - min(abs(py) / b, 0.97) ** (SQUARE[k] or 40)) ** (1 / (SQUARE[k] or 40)) + 0.42
                    q = (x + sx * px, y + py, STAGES[k][3] - dz)
                    s3 = round(s2 * float(r.choice([0.72, 0.95, 1.25], p=[0.35, 0.4, 0.25])), 2)            # (no two neighbours of one size)
                    by.setdefault((kd, cc[(j + row + k) % len(cc)], s3), []).append((*q, _burn(r)))
                    (LP if row == 0 else LM).append((q[0] + sx * 0.3, q[1], q[2] - 0.7 * s3))
        # lamps along the railing of the terrace at the stage's foot
        zr = STAGES[k - 1][3] + 0.93
        P, N = walk(outline(k - 1, EAVE - 0.1), 2.6, 0.0)
        for (px, py), (nx, ny) in zip(P, N):
            if r.random() < 0.55:                                    # (one to every post, they were a string of fairy lights)
                continue
            s3 = float(r.choice([0.46, 0.64, 0.8], p=[0.4, 0.36, 0.24]))
            by.setdefault(('lotus', ('yellow', 'yellow', 'white', 'red')[int(r.integers(0, 4))], s3), []).append((x + px, y + py, zr + 0.62 * s3, _burn(r)))
            LF.append((x + px - nx * 0.18, y + py - ny * 0.18, zr + 0.3))
    # the base: a great lantern in every doorway, palace lanterns between the posts, small ones on the piers
    b0, h0 = STAGES[0][1], STAGES[0][3]
    for sg in (-1, 1):
        for (cx, w, hs) in DOORS:
            by.setdefault(('gongdeng', 'red', 1.45 if cx == 0 else 0.95), []).append((x + cx, y + sg * (b0 - 0.5), hs + w / 2 - (1.3 if cx == 0 else 0.85), 0.9))
        for px in (6.3, 10.55, 14.55):
            for sx in (-1, 1):
                by.setdefault(('shadeng', 'yellow' if px == 10.55 else 'red', 0.95), []).append((x + sx * px, y + sg * (b0 + 0.95), h0 - 1.35, _burn(r)))
                LP.append((x + sx * px, y + sg * (b0 + 1.1), h0 - 1.9))
        for px in (4.1, 9.45, 11.75):
            for sx in (-1, 1):
                by.setdefault(('tong' if px in (7.35, 9.45) else 'fish', 'red' if px != 11.75 else 'yellow', float(r.choice([0.55, 0.8, 1.1]))), []).append((x + sx * px, y + sg * (b0 + 0.7), h0 - 0.75, _burn(r)))
                n += 1
    n = 0
    for (kind, c, s), P in sorted(by.items()):
        P = np.array(P)
        n += len(P)
        up = P[:, 2] > h0 + 0.3                                 # (above the base they hang close under the eave, on a short line)
        for q, cord, tag in ((P[up], 0.02 if kind == 'lotus' and s < 0.7 else 0.22, 'u'), (P[~up], None, 'b')):
            if len(q):
                dressing.hang(f'{name}_lan_{kind}_{c}_{int(s * 100)}{tag}', q[:, :3], C, kind, c, s, seed=int(s * 1000) + len(kind), power=0.0, gain=q[:, 3], cord=cord,
                              yaw=None if kind != 'fish' else 0.0)
    warm = (1.0, 0.52, 0.2)
    dressing.light_rig(name + '_lights', np.array(LP), C, warm, 34.0)
    dressing.light_rig(name + '_lights_m', np.array(LM), C, warm, 18.0)
    dressing.light_rig(name + '_lights_f', np.array(LF), C, warm, 6.0)
    dressing.light_rig(name + '_doors', np.array([(x + cx, y + sg * 2.6, hs * 0.95) for (cx, w, hs) in DOORS for sg in (-1, 1)]), C, (1.0, 0.5, 0.2), 34.0)
    # the row of lamps along each railing, as the light they throw up on the images and the painted silk
    for k in range(1, 5):
        a = min(STAGES[k][0] - 0.6, STAGES[k - 1][0] - 1.2)
        for sg in (-1, 1):
            # (not one even bar of light: in a few lengths, bright where the lamps stand close, others all but out, and between them it is dark)
            n_ = 5 if k < 3 else 4
            for i, q in enumerate(r.permutation([0.12, 2.1, 0.35, 1.3, 0.08][:n_])):
                _strip(f'{name}_wash_foot_{k}{"sn"[sg > 0]}{i}', C, (x - a + 2 * a * (i + 0.5) / n_, y + sg * (front(k - 1, 0.0) + EAVE - 0.22), STAGES[k - 1][3] + 0.2), sg, 1.5 * a / n_,
                       5.5 * a / n_ * q, warm)
    return n


def _strip(name, C, loc, sg, ln, power, col):
    """Footlights: a long low light just inside a railing, thrown up and in at the stage's face (sg: the side it is on)."""
    L = bpy.data.lights.new(name, 'AREA')
    L.shape = 'RECTANGLE'
    L.size, L.size_y = ln, 0.25
    L.energy = power
    L.color = col
    o = bpy.data.objects.new(name, L)
    o.location = loc
    o.rotation_euler = (-sg * math.radians(150), 0.0, 0.0)
    C.objects.link(o)
    o.visible_camera = False
    o.visible_glossy = False
    return o


def smoke(name, x, y, C, seed=5):
    """The lamps' smoke over the summit and the upper terraces, leaning south-east as the chimney smoke does."""
    r = rng(seed)
    for i, (px, py, z, H, R) in enumerate(((-0.4, 0.5, 17.5, 20.0, 5.6), (-5.2, 0.8, 13.5, 16.0, 4.8), (5.6, 1.2, 13.0, 17.0, 5.0))):
        n, m = 26, 16
        t = np.linspace(0, 1, n)
        ax = px + 0.42 * H * t ** 1.5 + np.cumsum(r.normal(0, 0.09, n)) * t
        ay = py - 0.38 * H * t ** 1.5 + np.cumsum(r.normal(0, 0.09, n)) * t
        az = z + H * (0.9 * t + 0.1 * t ** 0.5)
        rad = R * (0.35 + 0.25 * t ** 0.5 + 0.9 * t)
        th = np.linspace(0, 2 * math.pi, m + 1)
        wob = 1 + 0.14 * np.sin(2 * th[None, :] + 5 * t[:, None] + i) + 0.09 * np.sin(3 * th[None, :] - 8 * t[:, None])
        G = np.stack([ax[:, None] + rad[:, None] * wob * np.cos(th), ay[:, None] + rad[:, None] * wob * np.sin(th), np.repeat(az[:, None], m + 1, 1)], -1)
        mb = MB()
        grid(mb, G, mat=0, UV=np.stack([np.zeros((n, m + 1)), np.repeat(t[:, None], m + 1, 1)], -1), smooth=True, flip=True)
        o = mb.obj(f'{name}_smoke_{i}', [mats.mat('lamp_smoke')], C)
        o.location = (x, y, 0.0)
        dressing.camera_only(o)


def air(name, x, y, C, R=150.0, z=17.0):
    """That lit air: a wide disc standing behind the mountain, seen from the south only (from the gates on the way up its light
    stands over their roofs long before the mountain itself is seen)."""
    rho, th = np.linspace(0, 1, 9) ** 1.2, np.linspace(0, 2 * math.pi, 49)
    G = np.stack([rho[:, None] * R * np.cos(th), np.zeros((9, 49)), rho[:, None] * R * 0.7 * np.sin(th)], -1)
    mb = MB()
    grid(mb, G, mat=0, UV=np.stack([np.repeat(rho[:, None], 49, 1), np.repeat(th[None], 9, 0)], -1), smooth=True, flip=False)
    o = mb.obj(f'{name}_air', [mats.mat('lamp_air')], C)
    o.location = (x, y + 13.0, z)
    dressing.camera_only(o)
    return o


def _company(name, x, y, C, r):
    items, tb = [], MB()

    def seat(px, py, z, h, R):                                    # a gilt lotus throne, high enough to lift the image over the railing
        lathe(tb, [(R * 0.95, 0.0), (R, 0.05), (R * 0.8, 0.1), (R * 0.72, h * 0.45), (R * 0.86, h * 0.55), (R * 1.06, h * 0.86), (R, h * 0.93), (R * 0.9, h), (0.0, h)], n=16, c=(px, py, z), mat=0)
        for i in range(8):
            q = 2 * math.pi * i / 8
            lathe(tb, [(0.0, -0.13), (0.075, -0.06), (0.085, 0.02), (0.0, 0.13)], n=6, c=(px + R * 0.92 * math.cos(q), py + R * 0.92 * math.sin(q), z + h * 0.72), mat=1)
        return z + h
    for sg in (-1, 1):
        yaw = 0.0 if sg < 0 else math.pi
        for i in range(8):                                    # 八仙慶壽, on the terrace under the fourth stage, in a shallow arc
            px = (i - 3.5) * 1.12
            py = sg * float(front(4, px * 0.9, 0.62))
            items.append((figures.immortal(i, back=2), px, py, seat(px, py, STAGES[3][3] + 0.05, 0.42, 0.36), yaw - 0.05 * (i - 3.5) * -sg + (0.22, -0.3, 0.16, -0.12, 0.2, -0.2, 0.3, -0.24)[i], 1.1, i / 8 + 0.03))
        for i, px in enumerate((-4.75, -2.5, 0.0, 2.5, 4.75)):           # five deities with round haloes
            py = sg * float(front(3, px, 0.68))
            items.append((figures.immortal((i * 3 + 1) % 8, back=1), px, py, seat(px, py, STAGES[2][3] + 0.05, 0.46, 0.46), yaw, 1.32 if px else 1.42, ((i * 5) % 8) / 8 + 0.03))
        for px in (-6.75, -4.05, -1.35, 1.35, 4.05, 6.75):          # and a company of immortals, some turned to their neighbour
            px += r.normal(0, 0.1)
            py = sg * float(front(2, px, 0.74))
            items.append((figures.immortal((0, 6, 4, 1, 3, 5)[int(round((px + 6.75) / 2.7)) % 6], back=3), px, py, seat(px, py, STAGES[1][3] + 0.05, 0.55, 0.42), yaw + float(np.clip(r.normal(0, 0.35), -0.6, 0.6)), 1.25, float(r.random())))
    o = tb.obj(name + '_thrones', [mats.mat('gold'), mats.mat('verm')], C)
    o.location = (x, y, 0.0)
    by = {}
    for it in items:
        by.setdefault(it[0], []).append(it[1:])
    for proto, L in by.items():
        A = np.array(L, float)
        instance(f'{name}_{proto.name[6:]}', proto, A[:, :3] + (x, y, 0.0), quat_z(A[:, 3]), A[:, 4], C, attrs={'pcol': A[:, 5]})
    # the lamp lighters: one on the first terrace to the south, others round the ends
    P = np.array([(-7.6, -5.75, STAGES[0][3] + 0.05), (13.7, -3.0, STAGES[0][3] + 0.05), (10.4, -4.9, STAGES[1][3] + 0.05), (-13.8, 2.0, STAGES[0][3] + 0.05)])
    instance(name + '_lighters', figures.eunuch('reach'), P + (x, y, 0.0), quat_z(np.array([math.pi - 0.2, math.pi / 2 * -1.0, math.pi + 0.5, math.pi / 2])), np.full(4, 1.0), C,
             attrs={'pcol': np.full(4, 0.2)})


def _summit(name, x, y, C, r):
    """The golden terrace on the summit: a small open pavilion with a deity seated in it."""
    from .roof import Roof, roof_mats
    z = STAGES[4][3]
    mb, rb, lb = MB(), MB(), MB()
    k = 0.8
    hw = 2.0 * k
    boxz(mb, -hw, -hw, z, hw, hw, z + 0.32, mat=0)
    boxz(mb, -hw - 0.06, -hw - 0.06, z + 0.32, hw + 0.06, hw + 0.06, z + 0.4, mat=1)
    zf = z + 0.4
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl(mb, (sx * 1.55 * k, sy * 1.55 * k, zf), 0.13 * k, 2.6 * k, n=10, mat=0)
    for (ux, uy, nx, ny) in ((1, 0, 0, -1), (0, 1, 1, 0), (-1, 0, 0, 1), (0, -1, -1, 0)):
        cx, cy = nx * 1.55 * k, ny * 1.55 * k
        for (zz, hh, m) in ((2.36, 0.24, 2), (2.05, 0.14, 0)):
            box(mb, (cx, cy, zf + zz * k), (3.1 * k * abs(ux) + 0.12, 3.1 * k * abs(uy) + 0.12, hh * k), mat=m)
        for q in np.linspace(-1, 1, 9):                    # the openwork under the lintel, and the railing
            box(mb, (cx + ux * 1.45 * k * q, cy + uy * 1.45 * k * q, zf + 1.86 * k), (0.035, 0.035, 0.24 * k), mat=0)
        ex, ey = nx * (hw - 0.05), ny * (hw - 0.05)
        for zz in (0.12, 0.52):
            box(mb, (ex, ey, zf + zz), (2 * hw * abs(ux) + 0.05, 2 * hw * abs(uy) + 0.05, 0.055), mat=1)
        for q in np.linspace(-1, 1, 12):
            box(mb, (ex + ux * hw * q, ey + uy * hw * q, zf + 0.3), (0.035, 0.035, 0.42), mat=0)
    Roof('zanjian', 2.65 * k, 2.65 * k, 0.0, 0.8, scale=0.4 * k, finial=True, beasts=0).build(rb, M=T(0, 0, zf + 2.62 * k))
    for m_, mt, nm in ((mb, [mats.mat('verm'), mats.mat('gold'), mats.mat('paint')], '_pavilion'), (rb, roof_mats('y'), '_pavroof')):
        o = m_.obj(name + nm, mt, C)
        o.location = (x, y, 0)
    P = np.array([(sx * 2.0 * k, sy * 2.0 * k, zf + 2.2 * k) for sx in (-1, 1) for sy in (-1, 1)]) + (x, y, 0.0)
    dressing.hang(name + '_lan_pav', P, C, 'gongdeng', 'red', 0.42, 21, power=0.0, gain=1.0)
    dressing.hang(name + '_lan_pav_in', [(x, y, zf + 2.25 * k)], C, 'shadeng', 'yellow', 0.6, 22, power=0.0, gain=1.0)
    dressing.light_rig(name + '_pav_in', np.array([(x, y, zf + 1.6 * k)]), C, (1.0, 0.52, 0.22), 70.0)
    items = [(figures.immortal(2, back=1), (x, y + 0.1, zf), 1.05, 0.4), (figures.immortal(0, back=3), (x - 0.95, y - 0.35, zf), 0.9, 0.7), (figures.immortal(5, back=3), (x + 0.95, y - 0.35, zf), 0.9, 0.2)]
    for i, (pr, p, s, c) in enumerate(items):
        instance(f'{name}_summit_{i}', pr, [p], quat_z(np.zeros(1)), np.full(1, s), C, attrs={'pcol': np.full(1, c)})
