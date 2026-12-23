"""Building parts: brackets (斗拱), beams (额枋), columns, walls, lattice bays,
platforms (须弥座 / 三台), railings (栏杆), stairs, arched gate platforms (墩台)."""
import math
import numpy as np
import bpy
from mathutils.geometry import tessellate_polygon
from mathutils import Vector
from .core import MB, box, boxz, cyl, lathe, sweep, prism, xform, instance, proto_coll, quat_z, quat_from_axes, grid, T, _BOXF
from . import mats

BLUE = (0.05, 0.115, 0.32, 1)
GREEN = (0.035, 0.22, 0.135, 1)
GOLDC = (0.50, 0.33, 0.10, 1)
REDC = (0.28, 0.03, 0.02, 1)
DARK = (0.02, 0.02, 0.025, 1)

_protos = {}


# ───────────────────────────────────────────────────────── brackets (斗拱)
def _gong(mb, cx, cy, cz, ln, th, h, col, axis='x'):
    """A bracket arm (拱 / 翘) of length ln, thickness th, height h, bottom at cz: flat top, the
    ends cut back in the curved 卷杀 profile so each arm reads as a carved piece, not a block."""
    e = min(0.32 * ln, 0.9 * h)
    prof = [(-ln / 2, h), (ln / 2, h), (ln / 2, 0.42 * h)]
    for t in np.linspace(0.0, 1.0, 5)[1:]:
        a = t * math.pi / 2
        prof.append((ln / 2 - e * (1 - math.cos(a)), 0.42 * h * (1 - math.sin(a))))
    prof += [(-x, z) for (x, z) in reversed(prof[3:])]
    prof.append((-ln / 2, 0.42 * h))
    n = len(prof)
    V = []
    for side in (-th / 2, th / 2):
        for (u, z) in prof:
            V.append((cx + u, cy + side, cz + z) if axis == 'x' else (cx + side, cy + u, cz + z))
    F = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        F.append((i, j, n + j, n + i))
    mb.add(np.array(V, float), F, col=col)


def _dou(mb, c, w, dp, h, col, k=0.7):
    """A bearing block (斗 / 升): square above, the lower two fifths cut back to its seat (斗欹)."""
    cx, cy, cz = c                                    # centre of the seat
    V = [(cx + sx * w / 2 * q, cy + sy * dp / 2 * q, cz + z) for (z, q) in ((0.0, k), (0.18 * h, k + (1 - k) * 0.25), (0.42 * h, 1.0), (h, 1.0))
         for (sx, sy) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F = [(3, 2, 1, 0), (12, 13, 14, 15)]
    F += [(r + i, r + (i + 1) % 4, r + 4 + (i + 1) % 4, r + 4 + i) for r in (0, 4, 8) for i in range(4)]
    mb.add(np.array(V, float), F, col=col)


def _ang(mb, y0, z0, d, lv, col, reach=3.0, drop=1.5):
    """昂: the beak that ends a slanting arm - a long tongue dipping outward from the bracket's face,
    hollowed on top, narrowing to a blunt lip."""
    V = []
    S = (0.0, 0.3, 0.62, 1.0)
    for t in S:
        y = y0 - reach * d * t
        w = d * (0.5 - 0.1 * t)
        zt = z0 + 0.96 * lv - (0.96 * lv + (drop - 0.42) * d) * t ** 0.74
        zb = z0 + 0.12 * d - (drop + 0.12) * d * t ** 1.08
        V += [(-w, y, zb), (w, y, zb), (w, y, zt), (-w, y, zt)]
    F = []
    for r in range(0, 4 * (len(S) - 1), 4):
        F += [(r + i, r + 4 + i, r + 4 + (i + 1) % 4, r + (i + 1) % 4) for i in range(4)]
    n = 4 * (len(S) - 1)
    F += [(n, n + 3, n + 2, n + 1), (0, 1, 2, 3)]
    mb.add(np.array(V, float), F, col=col)


TIE = (0.022, 0.07, 0.085, 1)                         # 枋: the tie beams, one colour through every set


def dougong_proto(steps=3, dk=0.12, corner=False):
    """One bracket set. Local frame: x along the wall, -y outward, z up; base at z=0.
    steps = 踩 outward steps (2→五踩, 3→七踩): 翹 at the bottom, 昂 beaks above it and a 耍頭 on top;
    over each step a short arm (瓜栱), a long arm (萬栱), then the tie beams that run from set to
    set.  Arms blue and blocks green, turned about in every other set (see m_dougong, 'dg_alt')."""
    key = ('dg', steps, round(dk, 3), corner)
    if key in _protos:
        return _protos[key]
    mb = MB()
    d = dk
    lv = 1.4 * d  # height per tier (拱 height)
    ARM, BLK = BLUE, GREEN
    _dou(mb, (0, 0, 0), 3.2 * d, 3.2 * d, 2.3 * d, BLK)                        # 大斗
    z = 2.0 * d
    for k in range(steps + 1):
        out = (k + 1) * 3.0 * d
        inn = (k + 1) * 2.0 * d
        # projecting arm along y, growing outward each tier
        if k < steps:
            _gong(mb, 0, (inn - out) / 2, z, out + inn, 1.0 * d, lv, ARM, axis='y')
        else:                                                                  # 耍頭: a cut nose, no block over it
            yo = -(k * 3.0 + 1.9) * d
            V = [(sx * 0.5 * d, y, zz) for sx in (-1, 1) for (y, zz) in ((inn, z), (inn, z + lv), (yo + 0.7 * d, z + lv), (yo, z + 0.62 * lv), (yo + 0.25 * d, z))]
            mb.add(np.array(V, float), [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5)] + [(i, 5 + i, 5 + (i + 1) % 5, (i + 1) % 5) for i in range(5)], col=ARM)
        if 1 <= k < steps:
            _ang(mb, -out + 0.2 * d, z, d, lv, ARM)
        for s in range(k + 1):
            y = -s * 3.0 * d
            if k - s >= 2:
                box(mb, (0, y, z + lv * 0.5), (11.0 * d, 0.9 * d, lv * 0.92), col=TIE)
                continue
            ln = (6.2 if k - s == 0 else 9.2) * d
            _gong(mb, 0, y, z, ln, 1.0 * d, lv * 0.9, ARM)
            for sx in (-1, 1):                                                 # small blocks (升) at the arm ends
                _dou(mb, (sx * (ln / 2 - 0.65 * d), y, z + lv * 0.9), 1.35 * d, 1.5 * d, 0.74 * d, BLK, 0.74)
        if k < steps:                                                          # the block that carries the next tier out
            _dou(mb, (0, -out + 0.55 * d, z + lv * 0.9), 1.5 * d, 1.5 * d, 0.74 * d, BLK, 0.74)
        z += lv + 0.6 * d
    # 挑檐枋 / 正心枋
    box(mb, (0, -steps * 3.0 * d, z + 0.6 * d), (11.0 * d, 1.2 * d, 1.2 * d), col=TIE)
    box(mb, (0, 0, z + 0.6 * d), (11.0 * d, 1.4 * d, 1.2 * d), col=TIE)
    if corner:
        # add diagonal arm
        Vd = MB()
        box(Vd, (0, -(steps + 1) * 2.0 * d, z * 0.6), (1.1 * d, (steps + 1) * 4.0 * d, z * 0.8), col=GREEN)
        for a in (math.radians(45),):
            from mathutils import Matrix
            mb.extend(Vd, M=Matrix.Rotation(a, 4, 'Z'))
            mb.extend(Vd, M=Matrix.Rotation(-a, 4, 'Z'))
    ob = mb.obj(f'proto_dg_{steps}_{dk:.3f}_{int(corner)}', [mats.mat('dougong')], proto_coll())
    ob['height'] = z + 1.2 * d
    ob['proj'] = (steps + 1) * 3.0 * d
    _protos[key] = ob
    return ob


def dougong_height(steps, dk):
    return 2.0 * dk + (steps + 1) * (1.4 * dk + 0.6 * dk) + 1.2 * dk


def dougong_proj(steps, dk):
    return steps * 3.0 * dk + 1.8 * dk


def dougong_ring(name, xs, ys, z, steps, dk, M, coll, per_bay=None, sides=(0, 1, 2, 3)):
    """Place bracket sets around a rectangular column ring (xs: column x's, ys: column y's).
    M: building->world matrix. Returns instancer object."""
    P, Q, A = [], [], []                              # A: 0/1, blue arms or green - turned about set by set
    sp = 11.0 * dk
    xmin, xmax, ymin, ymax = xs[0], xs[-1], ys[0], ys[-1]

    def line(a, b, fixed, axis, outward_angle):
        # columns along this side
        cols = xs if axis == 0 else ys
        m_ = 0
        for c0, c1 in zip(cols[:-1], cols[1:]):
            n = max(1, int(round((c1 - c0) / sp)) - 1) if per_bay is None else per_bay
            for i in range(n + 1):
                t = c0 + (c1 - c0) * i / (n + 1)
                if axis == 0:
                    P.append((t, fixed, z))
                else:
                    P.append((fixed, t, z))
                Q.append(outward_angle)
                A.append(m_ % 2)
                m_ += 1
    # outward direction: proto -y is outward
    if 0 in sides:
        line(None, None, ymin, 0, 0.0)            # front: outward -y
    if 1 in sides:
        line(None, None, ymax, 0, math.pi)        # back: outward +y
    if 2 in sides:
        line(None, None, xmin, 1, -math.pi / 2)   # left: outward -x
    if 3 in sides:
        line(None, None, xmax, 1, math.pi / 2)    # right: outward +x
    # corners
    for cx, cy in ((xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax)):
        P.append((cx, cy, z))
        Q.append(math.atan2(-cy, -cx) + math.pi / 2 if False else (math.atan2(cy, cx) + math.pi / 2))
        A.append(0)
    P = np.array(P, float)
    ang = np.array(Q, float)
    # transform to world
    from .core import xform as xf
    Pw = xf(P, M)
    Mrot = np.array(M)[:3, :3]
    rz = math.atan2(Mrot[1, 0], Mrot[0, 0])
    q = quat_z(ang + rz)
    proto = dougong_proto(steps, dk)
    return instance(name, proto, Pw, q, None, coll, attrs={'dg_alt': np.array(A, float)})


# ───────────────────────────────────────────────────────── beams with per-bay painting
def beam(mb, p0, p1, z0, z1, depth, mat, flip=False):
    """Box beam from p0 to p1 (2D points) between z0..z1, front/back faces UV-mapped 0..1."""
    p0 = np.array(p0, float)
    p1 = np.array(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    t = d / L
    n = np.array([t[1], -t[0]])  # right-hand normal
    h = depth / 2
    a0, a1 = p0 + n * h, p1 + n * h
    b0, b1 = p0 - n * h, p1 - n * h
    V = np.array([(*a0, z0), (*a1, z0), (*a1, z1), (*a0, z1), (*b0, z0), (*b1, z0), (*b1, z1), (*b0, z1)], float)
    F = [(0, 1, 2, 3), (5, 4, 7, 6), (3, 2, 6, 7), (4, 5, 1, 0), (4, 0, 3, 7), (1, 5, 6, 2)]
    uvf = [(0, 0), (1, 0), (1, 1), (0, 1)]
    uvb = [(1, 0), (0, 0), (0, 1), (1, 1)]
    blank = [(0.5, 0.5)] * 4
    UV = uvf + uvb + blank + blank + blank + blank
    mb.add(V, F, UV=UV, mat=mat)


def from_top(mb, k0, mat, top, M=None):
    """Mark every face of material `mat` added since chunk k0 with its height below the wall's top
    (loop colour r: 1 at the top, 0 ten metres down): walls weather by it (mats.m_wall_red)."""
    off = sum(len(v) for v in mb.V[:k0])
    for i in range(k0, len(mb.V)):
        L = mb.L[i]
        fm = np.repeat(mb.M[i], mb.S[i])
        if (fm == mat).any():
            z = mb.V[i][L - off][:, 2]
            c = mb.C[i] if mb.C[i] is not None else np.ones((len(L), 4), np.float32)
            c = np.array(c, np.float32)
            sel = fm == mat
            c[sel, 0] = np.clip(1.0 - (top - z[sel]) / 10.0, 0.0, 1.0)
            mb.C[i] = c
            mb.has_col = True
        off += len(mb.V[i])


def ring_points(xs, ys):
    """Column positions along the perimeter of a grid, CCW from front-left."""
    pts = [(x, ys[0]) for x in xs] + [(xs[-1], y) for y in ys[1:]] + [(x, ys[-1]) for x in xs[-2::-1]] + [(xs[0], y) for y in ys[-2:0:-1]]
    return pts


def ring_edges(xs, ys):
    pts = ring_points(xs, ys)
    return list(zip(pts, pts[1:] + pts[:1]))


# ───────────────────────────────────────────────────────── platform mouldings
XUMI = [(0.00, 0.00), (0.00, 0.12), (-0.02, 0.12), (-0.02, 0.26), (-0.05, 0.27), (-0.09, 0.34), (-0.12, 0.39), (-0.14, 0.40),
        (-0.14, 0.62), (-0.12, 0.63), (-0.09, 0.68), (-0.05, 0.75), (-0.02, 0.77), (0.0, 0.78), (0.0, 1.0)]


def poly_profile(mb, poly, prof, z0, h, mat, scale_o=None, M=None, closed=True, uvscale=1.0):
    """Extrude a vertical profile [(offset, zfrac)] along a CCW polygon with mitred corners."""
    P = np.asarray(poly, float)
    n = len(P)
    so = h if scale_o is None else scale_o
    rows = []
    for i in range(n):
        p = P[i]
        pp = P[i - 1] if closed or i > 0 else P[i] - (P[i + 1] - P[i])
        pn = P[(i + 1) % n] if closed or i < n - 1 else P[i] + (P[i] - P[i - 1])
        d0 = p - pp
        d1 = pn - p
        d0 /= np.linalg.norm(d0)
        d1 /= np.linalg.norm(d1)
        n0 = np.array([d0[1], -d0[0]])
        n1 = np.array([d1[1], -d1[0]])
        m = n0 + n1
        m /= np.linalg.norm(m)
        k = 1.0 / max(np.dot(m, n0), 0.2)
        rows.append([(p[0] + m[0] * o * so * k, p[1] + m[1] * o * so * k, z0 + zf * h) for o, zf in prof])
    R = np.array(rows)  # (n, np, 3)
    npf = len(prof)
    V = R.reshape(-1, 3)
    F, UV = [], []
    edges = range(n) if closed else range(n - 1)
    seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(np.array([q[0] for q in prof])) * so, np.diff(np.array([q[1] for q in prof])) * h))])
    run = 0.0
    for i in edges:
        j = (i + 1) % n
        L = np.linalg.norm(P[j] - P[i])
        for k in range(npf - 1):
            a, b = i * npf + k, j * npf + k
            F.append((a, b, b + 1, a + 1))
            UV += [(run, seg[k]), (run + L, seg[k]), (run + L, seg[k + 1]), (run, seg[k + 1])]
        run += L
    UV = np.array(UV) * uvscale
    mb.add(V if M is None else xform(V, M), F, UV=UV, mat=mat)
    return R


def poly_cap(mb, poly, z, mat, M=None, uvscale=1.0):
    pts = [Vector((p[0], p[1], z)) for p in poly]
    tris = tessellate_polygon([pts])
    V = np.array([(p[0], p[1], z) for p in poly], float)
    F = [(t[0], t[1], t[2]) for t in tris]
    # ensure upward normals
    F2 = []
    for a, b, c in F:
        n = np.cross(V[b] - V[a], V[c] - V[a])
        F2.append((a, b, c) if n[2] >= 0 else (a, c, b))
    UV = [(V[i][0] * uvscale, V[i][1] * uvscale) for f in F2 for i in f]
    mb.add(V if M is None else xform(V, M), F2, UV=UV, mat=mat)


def offset_poly(poly, d):
    """Offset a CCW polygon outward by d (negative = inward), mitred."""
    P = np.asarray(poly, float)
    n = len(P)
    out = []
    for i in range(n):
        d0 = P[i] - P[i - 1]
        d1 = P[(i + 1) % n] - P[i]
        d0 /= np.linalg.norm(d0)
        d1 /= np.linalg.norm(d1)
        n0 = np.array([d0[1], -d0[0]])
        n1 = np.array([d1[1], -d1[0]])
        m = n0 + n1
        m /= np.linalg.norm(m)
        k = 1.0 / max(np.dot(m, n0), 0.2)
        out.append(P[i] + m * d * k)
    return np.array(out)


def rect(cx, cy, hx, hy):
    return [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]


# ───────────────────────────────────────────────────────── railings (栏杆)
def railing_protos(scale=1.0, snow=True):
    key = ('rail', round(scale, 2), snow)
    if key in _protos:
        return _protos[key]
    s = scale
    ms = [mats.mat('marble'), mats.mat('snow')]
    # 望柱 post: a stout square shaft under a carved cloud head, a rounded cap of snow on top
    mb = MB()
    box(mb, (0, 0, 0.54 * s), (0.23 * s, 0.23 * s, 1.08 * s))
    lathe(mb, [(0.15 * s, 1.08 * s), (0.155 * s, 1.13 * s), (0.13 * s, 1.17 * s), (0.142 * s, 1.23 * s), (0.135 * s, 1.3 * s),
               (0.09 * s, 1.36 * s), (0.035 * s, 1.4 * s), (0.0, 1.41 * s)], n=12)
    if snow:
        lathe(mb, [(0.0, 1.448 * s), (0.055 * s, 1.44 * s), (0.092 * s, 1.41 * s), (0.106 * s, 1.37 * s), (0.1 * s, 1.35 * s), (0.0, 1.35 * s)],
              n=12, mat=1)
    post = mb.obj('proto_rail_post' + ('' if snow else '_dry'), ms, proto_coll())
    # 栏板 panel of unit length 1 along x (scaled per span): one carved slab - a solid 华板 below,
    # 净瓶 balusters with narrow openings, the 寻杖 handrail - so from any distance the
    # balustrade reads as an almost solid white band, its handrail drawn by a line of snow
    mb = MB()
    box(mb, (0, 0, 0.08 * s), (1.0, 0.14 * s, 0.16 * s))                # 地栿
    box(mb, (0, 0, 0.40 * s), (1.0, 0.11 * s, 0.44 * s))                # 华板
    box(mb, (0, 0, 0.645 * s), (1.0, 0.13 * s, 0.05 * s))
    for xx in (-0.33, 0.0, 0.33):                                        # 净瓶
        box(mb, (xx, 0, 0.74 * s), (0.15, 0.1 * s, 0.14 * s))
    box(mb, (0, 0, 0.855 * s), (1.0, 0.14 * s, 0.09 * s))               # 寻杖
    if snow:
        prof = [(-0.08 * s, 0.0), (-0.066 * s, 0.03 * s), (-0.036 * s, 0.05 * s), (0.0, 0.056 * s), (0.036 * s, 0.05 * s),
                (0.066 * s, 0.03 * s), (0.08 * s, 0.0)]
        sweep(mb, prof, [(-0.5, 0.0, 0.895 * s), (0.5, 0.0, 0.895 * s)], up=(0, 0, 1), mat=1, caps=True)
    panel = mb.obj('proto_rail_panel' + ('' if snow else '_dry'), ms, proto_coll())
    # 螭首 dragon-head spout: lofted head tapering to a snout, brow ridge, slightly raised tip.
    # It sits in the 上枋 just below the deck and projects ~0.8 m beyond the tier edge.
    mb = MB()
    secs = [(0.0, 0.30, -0.20, 0.10), (-0.36, 0.30, -0.20, 0.12), (-0.58, 0.28, -0.18, 0.17), (-0.74, 0.25, -0.16, 0.12),
            (-0.95, 0.19, -0.13, 0.08), (-1.10, 0.13, -0.08, 0.06), (-1.17, 0.07, -0.03, 0.04)]
    V, F = [], []
    for (y, w, zb, zt) in secs:
        V += [(-w / 2 * s, y * s, zb * s), (w / 2 * s, y * s, zb * s), (w / 2 * s, y * s, zt * s), (-w / 2 * s, y * s, zt * s)]
    for i in range(len(secs) - 1):
        a, b = 4 * i, 4 * (i + 1)
        for e in range(4):
            F.append((a + e, a + (e + 1) % 4, b + (e + 1) % 4, b + e))
    F.append((0, 3, 2, 1))
    m = 4 * (len(secs) - 1)
    F.append((m, m + 1, m + 2, m + 3))
    mb.add(np.array(V, float), F, smooth=True)
    if snow:
        # a cushion of snow along the spout's back, and short icicles from its lip (meltwater
        # from the deck runs out through the spout by day and freezes at dusk)
        Vc, Fc = [], []
        cs = secs[1:6]
        for (y, w, zb, zt) in cs:
            Vc += [(-w * 0.44 * s, y * s, (zt - 0.01) * s), (w * 0.44 * s, y * s, (zt - 0.01) * s), (w * 0.3 * s, y * s, (zt + 0.04) * s),
                   (-w * 0.3 * s, y * s, (zt + 0.04) * s)]
        for i in range(len(cs) - 1):
            a, b = 4 * i, 4 * (i + 1)
            for e in range(4):
                Fc.append((a + e, a + (e + 1) % 4, b + (e + 1) % 4, b + e))
        Fc.append((0, 3, 2, 1))
        m_ = 4 * (len(cs) - 1)
        Fc.append((m_, m_ + 1, m_ + 2, m_ + 3))
        mb.add(np.array(Vc, float), Fc, mat=1, smooth=True)
        for (ix, L_) in ((-0.025, 0.26), (0.03, 0.17), (0.0, 0.11)):
            lathe(mb, [(0.0, 0.0), (0.018 * s, 0.0), (0.012 * s, -0.3 * L_ * s), (0.005 * s, -0.75 * L_ * s), (0.0, -L_ * s)], n=6, mat=2,
                  M=T(ix * s, -1.12 * s, -0.06 * s, 0.0))
    chi = mb.obj('proto_chishou' + ('' if snow else '_dry'), [mats.mat('marble'), mats.mat('snow'), mats.mat('icicle')], proto_coll())
    _protos[key] = (post, panel, chi)
    return post, panel, chi


def railing(name, poly, z, coll, M=None, spacing=1.6, closed=True, scale=1.0, chishou=True, gaps=(), snow=True):
    """Balustrade along a polygon (in building/local coords), returns instancer objects.
    gaps: list of (x0,x1,y0,y1) boxes where no railing is placed (stair openings).
    snow: caps of snow on the handrail and post heads (off under eaves)."""
    post, panel, chi = railing_protos(scale, snow)
    P = np.asarray(poly, float)
    n = len(P)
    posts, pq, panels, panq, pans = [], [], [], [], []
    chis, chq, chs = [], [], []
    edges = range(n) if closed else range(n - 1)

    def ingap(p):
        for (x0, x1, y0, y1) in gaps:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                return True
        return False
    for i in edges:
        a, b = P[i], P[(i + 1) % n]
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        ang = math.atan2(d[1], d[0])
        # split the edge where it crosses a gap boundary, so the railing ends with a post
        # exactly at the stair's 垂带 instead of at the nearest regular post
        ts = {0.0, 1.0}
        for (x0, x1, y0, y1) in gaps:
            for ax, vals, lo, hi in ((0, (x0, x1), y0, y1), (1, (y0, y1), x0, x1)):
                if abs(b[ax] - a[ax]) < 1e-9:
                    continue
                for v in vals:
                    t = (v - a[ax]) / (b[ax] - a[ax])
                    if 1e-6 < t < 1 - 1e-6:
                        q = a + (b - a) * t
                        if lo - 1e-6 <= q[1 - ax] <= hi + 1e-6:
                            ts.add(t)
        ts = sorted(ts)
        segs = list(zip(ts[:-1], ts[1:]))
        open_ = [not ingap(a + (b - a) * (ta + tb) / 2) and (tb - ta) * L > 0.25 for ta, tb in segs]
        for si, (ta, tb) in enumerate(segs):
            if not open_[si]:
                continue
            pa, pb = a + (b - a) * ta, a + (b - a) * tb
            sl = L * (tb - ta)
            k = max(1, int(round(sl / spacing)))
            for j in range(k):
                p0 = pa + (pb - pa) * j / k
                p1 = pa + (pb - pa) * (j + 1) / k
                pm = (p0 + p1) / 2
                posts.append((*p0, z))
                pq.append(ang)
                if chishou and (j > 0 or ta > 0) and not (j == 0 and ta > 0):
                    chis.append((*p0, z - 0.12 * scale))
                    chq.append(ang)
                    chs.append((1.0, 1.0, 1.0))
                elif chishou and j == 0 and ta == 0 and (closed or i > 0):
                    dp = a - P[i - 1]
                    dp = dp / (np.linalg.norm(dp) + 1e-9)
                    turn = dp[0] * d[1] - dp[1] * d[0]
                    if turn > 0:            # convex corner of a CCW outline: big diagonal 螭首
                        bis = math.atan2(dp[1] + d[1], dp[0] + d[0])
                        chis.append((*p0, z - 0.14 * scale))
                        chq.append(bis)
                        chs.append((1.5, 1.6, 1.5))
                panels.append((*pm, z))
                panq.append(ang)
                pans.append((sl / k - 0.23 * scale, 1, 1))
            # closing post where the next piece is a gap (or the end of an open polyline)
            nxt_open = open_[si + 1] if si + 1 < len(segs) else None
            if (nxt_open is False) or (nxt_open is None and not closed and i == n - 2):
                posts.append((*pb, z))
                pq.append(ang)
    out = []
    if M is not None:
        Mrot = np.array(M)[:3, :3]
        rz = math.atan2(Mrot[1, 0], Mrot[0, 0])
    else:
        rz = 0.0
    f = (lambda A: xform(np.array(A, float), M)) if M is not None else (lambda A: np.array(A, float))
    if posts:
        out.append(instance(name + '_posts', post, f(posts), quat_z(np.array(pq) + rz), None, coll))
    if panels:
        out.append(instance(name + '_panels', panel, f(panels), quat_z(np.array(panq) + rz), np.array(pans), coll))
    if chis:
        out.append(instance(name + '_chi', chi, f(chis), quat_z(np.array(chq) + rz), np.array(chs), coll))
    return out


# ───────────────────────────────────────────────────────── stairs
def _quad(mb, pts, want, mat, M=None, UV=None):
    """Add a quad, flipping its winding so the normal points along `want`."""
    V = np.array(pts, float)
    nrm = np.cross(V[1] - V[0], V[2] - V[1])
    F = [(0, 1, 2, 3)]
    if np.dot(nrm, want) < 0:
        V = V[::-1]
        if UV is not None:
            UV = UV[::-1]
    mb.add(V if M is None else xform(V, M), F, UV=UV, mat=mat)


def stairs(mb, cx, y_top, z0, z1, width, run_per_step=0.32, rise=0.15, direction=-1, mat=0, side_mat=None, yulu=0.0, yulu_mat=None,
           riser_mat=None, M=None):
    """Straight stair descending from y_top (at z1) toward direction (-1: -y) down to z0.
    Each step is a tread with a 3 cm nosing over a recessed, darker riser (so the flight reads
    as steps rather than a ramp), closed by 垂带 side walls.
    yulu: width of a central carved ramp (御路) — steps split either side."""
    H = z1 - z0
    n = max(1, int(round(H / rise)))
    rh = H / n
    run = run_per_step
    L = n * run
    dv = np.array([0.0, float(direction), 0.0])
    rm = mat if riser_mat is None else riser_mat
    nose, nt = 0.03, 0.045
    if yulu > 0:
        parts = [(cx - width / 2, cx - yulu / 2), (cx + yulu / 2, cx + width / 2)]
    else:
        parts = [(cx - width / 2, cx + width / 2)]
    for (xa, xb) in parts:
        for i in range(n):
            zt = z1 - i * rh
            y0 = y_top + direction * i * run
            y1 = y0 + direction * run
            yn = y1 + direction * nose
            _quad(mb, [(xa, y0, zt), (xb, y0, zt), (xb, yn, zt), (xa, yn, zt)], (0, 0, 1), mat, M)                 # tread
            _quad(mb, [(xa, yn, zt - nt), (xb, yn, zt - nt), (xb, yn, zt), (xa, yn, zt)], dv, mat, M)              # nosing
            _quad(mb, [(xa, y1, zt - nt), (xb, y1, zt - nt), (xb, yn, zt - nt), (xa, yn, zt - nt)], (0, 0, -1), mat, M)
            _quad(mb, [(xa, y1, zt - rh), (xb, y1, zt - rh), (xb, y1, zt - nt), (xa, y1, zt - nt)], dv, rm, M)     # riser
            for xs, sd in ((xa, -1.0), (xb, 1.0)):                                                                  # step ends
                _quad(mb, [(xs, y0, z0), (xs, y1, z0), (xs, y1, zt), (xs, y0, zt)], (sd, 0, 0), mat, M)
    # side walls: a sloping 垂带 slab over a triangular 象眼 whose face is set back under the slab's
    # edge and sunk within a raised border, on a projecting 土衬 ground course - so the flank reads
    # as cut and fitted stone, not one blank wedge
    sm = mat if side_mat is None else side_mat
    W, tv, yf = 0.35, 0.15, y_top + direction * L
    zt0, zt1 = z1 + 0.15, z0 + 0.25                    # slab top at the head and at the foot
    for xi, o in ((cx - width / 2, -1.0), (cx + width / 2, 1.0)):
        xo = xi + o * W
        _hexa(mb, xi, xo + o * 0.04, y_top, yf + direction * 0.06, z0, z0, z0 + 0.08, z0 + 0.08, sm, M)           # 土衬
        _hexa(mb, xi, xo - o * 0.055, y_top, yf, z0 + 0.08, z0 + 0.08, zt0 - tv, zt1 - tv, rm, M)               # 象眼 field
        bw = 0.09
        _hexa(mb, xo - o * 0.055, xo - o * 0.03, y_top, yf, z0 + 0.08, z0 + 0.08, z0 + 0.08 + bw, z0 + 0.08 + bw, sm, M)
        _hexa(mb, xo - o * 0.055, xo - o * 0.03, y_top, y_top + direction * bw, z0 + 0.08, z0 + 0.08, zt0 - tv,
              zt0 - tv + (zt1 - zt0) * bw / max(L, 1e-6), sm, M)
        _hexa(mb, xo - o * 0.055, xo - o * 0.03, y_top, yf, zt0 - tv - bw, zt1 - tv - bw, zt0 - tv, zt1 - tv, sm, M)
        _hexa(mb, xi, xo, y_top, yf, zt0 - tv, zt1 - tv, zt0, zt1, sm, M)                                           # 垂带 slab
    if yulu > 0:
        ym = yulu_mat if yulu_mat is not None else mat
        V = np.array([(cx - yulu / 2, y_top, z1 + 0.02), (cx + yulu / 2, y_top, z1 + 0.02), (cx + yulu / 2, y_top + direction * L, z0 + 0.1), (cx - yulu / 2, y_top + direction * L, z0 + 0.1)], float)
        if direction > 0:
            V = V[[1, 0, 3, 2]]
        Vb = V.copy()
        Vb[:, 2] = z0
        # carved top: UV (0..1 across, 1 at the top of the flight -> 0 at its foot)
        mb.add(V if M is None else xform(V, M), [(0, 3, 2, 1)], UV=[(0, 1), (0, 0), (1, 0), (1, 1)], mat=ym)
        Vs = np.vstack([V, Vb])
        mb.add(Vs if M is None else xform(Vs, M), [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat=mat)
    return L


def _hexa(mb, xa, xb, ya, yb, zab, zbb, zat, zbt, mat, M=None):
    """Block spanning x xa..xb and y ya..yb whose bottom and top run straight from z(ya) to z(yb):
    bottom zab -> zbb, top zat -> zbt.  Faces are wound outward whatever the order of the bounds."""
    if zat - zab < 1e-4 and zbt - zbb < 1e-4:
        return
    zbt = max(zbt, zbb + 1e-3)
    zat = max(zat, zab + 1e-3)
    V = np.array([(xa, ya, zab), (xa, yb, zbb), (xa, yb, zbt), (xa, ya, zat),
                  (xb, ya, zab), (xb, yb, zbb), (xb, yb, zbt), (xb, ya, zat)], float)
    c = V.mean(0)
    F = []
    for f in ((0, 1, 2, 3), (4, 5, 6, 7), (3, 2, 6, 7), (0, 1, 5, 4), (0, 3, 7, 4), (1, 2, 6, 5)):
        P = V[list(f)]
        n = np.zeros(3)
        for i in range(4):
            a, b2 = P[i], P[(i + 1) % 4]
            n += np.array([(a[1] - b2[1]) * (a[2] + b2[2]), (a[2] - b2[2]) * (a[0] + b2[0]), (a[0] - b2[0]) * (a[1] + b2[1])])
        F.append(f if np.dot(n, P.mean(0) - c) >= 0 else tuple(reversed(f)))
    mb.add(V if M is None else xform(V, M), F, mat=mat)


def _shear_box(mb, x, ya, za, yb, zb, w0, w1, t, mat):
    """Box of thickness t (across x) between (ya,za)-(yb,zb), from w0 to w1 above that sloped
    line: a rail or panel that follows the pitch of a stair while staying vertical."""
    V = [(x - t / 2, ya, za + w0), (x + t / 2, ya, za + w0), (x + t / 2, yb, zb + w0), (x - t / 2, yb, zb + w0),
         (x - t / 2, ya, za + w1), (x + t / 2, ya, za + w1), (x + t / 2, yb, zb + w1), (x - t / 2, yb, zb + w1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    if yb < ya:
        F = [tuple(reversed(f)) for f in F]
    mb.add(np.array(V, float), F, mat=mat)


def _rail_post(mb, x, y, z, s, mat):
    box(mb, (x, y, z + 0.5 * s), (0.2 * s, 0.2 * s, 1.2 * s), mat=mat)
    lathe(mb, [(0.13 * s, 1.1 * s), (0.135 * s, 1.16 * s), (0.11 * s, 1.2 * s), (0.125 * s, 1.27 * s), (0.12 * s, 1.36 * s),
               (0.08 * s, 1.44 * s), (0.03 * s, 1.5 * s), (0.0, 1.52 * s)], n=12, c=(x, y, z), mat=mat)


def stair_rail(mb, x, pts, mat=0, spacing=1.45, s=1.0, first_post=False, drum=True):
    """Balustrade along a stair's 垂带 and its landings, at constant x.  pts = [(y, z), ...]
    are base points from the top down; spans between them are split at ~spacing with 望柱
    posts, the 栏板 panels are sheared to the pitch (posts and 净瓶 stay vertical), and the
    foot ends in a 抱鼓石 drum stone.  The first point is normally the end post of the deck
    railing and is not repeated."""
    P = [np.array(p, float) for p in pts]
    if first_post:
        _rail_post(mb, x, P[0][0], P[0][1], s, mat)
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(round(abs(b[0] - a[0]) / spacing)))
        sg = 1.0 if b[0] > a[0] else -1.0
        for j in range(k):
            ya, za = a + (b - a) * j / k
            yb, zb = a + (b - a) * (j + 1) / k
            # panel between the posts' faces
            slope = (zb - za) / (yb - ya)
            pa, pb = ya + sg * 0.1 * s, yb - sg * 0.1 * s
            qa, qb = za + slope * (pa - ya), za + slope * (pb - ya)
            _shear_box(mb, x, pa, qa, pb, qb, 0.0, 0.16 * s, 0.12 * s, mat)       # 地栿
            _shear_box(mb, x, pa, qa, pb, qb, 0.16 * s, 0.54 * s, 0.09 * s, mat)  # 华板
            _shear_box(mb, x, pa, qa, pb, qb, 0.54 * s, 0.59 * s, 0.13 * s, mat)
            _shear_box(mb, x, pa, qa, pb, qb, 0.82 * s, 0.91 * s, 0.13 * s, mat)  # 寻杖
            for f in (1 / 3, 2 / 3):                                              # 净瓶
                yc = pa + (pb - pa) * f
                zc = qa + (qb - qa) * f
                boxz(mb, x - 0.045 * s, yc - 0.045 * s, zc + 0.58 * s, x + 0.045 * s, yc + 0.045 * s, zc + 0.83 * s, mat=mat)
            _rail_post(mb, x, yb, zb, s, mat)
    if drum:
        # 抱鼓石: slab with a drum and a small scroll beyond the foot post
        y_e, z_e = P[-1]
        dirn = 1.0 if P[-1][0] > P[-2][0] else -1.0
        boxz(mb, x - 0.08 * s, min(y_e, y_e + dirn * 0.8 * s), z_e, x + 0.08 * s, max(y_e, y_e + dirn * 0.8 * s), z_e + 0.42 * s, mat=mat)
        from mathutils import Matrix as _M
        for (dy, dz, rr) in ((0.42, 0.66, 0.34), (0.86, 0.24, 0.14)):
            cyl(mb, (0, 0, 0), rr * s, 0.2 * s, n=18, mat=mat,
                M=_M.Translation((x - 0.1 * s, y_e + dirn * dy * s, z_e + dz * s)) @ _M.Rotation(math.pi / 2, 4, 'Y'))


# ───────────────────────────────────────────────────────── lattice bays
def leaf_bay(mb, x0, x1, y, z0, z1, kind, mat_door, mat_win, outward=-1, M=None, nleaf=None):
    """Lattice door/window panel in the plane y=const between x0..x1, z0..z1, facing outward (-y)."""
    w = x1 - x0
    if nleaf is None:
        nleaf = max(2, int(round(w / 1.25)))
        if kind == 'door' and nleaf % 2:
            nleaf += 1
    V = np.array([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], float)
    F = [(0, 1, 2, 3)] if outward < 0 else [(1, 0, 3, 2)]
    if outward < 0:
        UV = [(0, 0), (nleaf, 0), (nleaf, 1), (0, 1)]
    else:
        UV = [(nleaf, 0), (0, 0), (0, 1), (nleaf, 1)]
    mb.add(V if M is None else xform(V, M), F, UV=UV, mat=mat_door if kind == 'door' else mat_win)
    # mullions between leaves (thin raised stiles) for silhouette
    return nleaf


# ───────────────────────────────────────────────────────── arched platform (墩台)
def arch_loop(cx, w, hs, nseg=14):
    """Arch outline (x,z) CCW: rectangle up to springline hs, semicircle top."""
    r = w / 2
    pts = [(cx - r, 0.0), (cx + r, 0.0)]
    for i in range(nseg + 1):
        a = math.pi * i / nseg
        pts.append((cx + r * math.cos(a), hs + r * math.sin(a)))
    pts.append((cx - r, 0.0))
    # remove duplicate closing
    out = []
    for p in pts:
        if not out or (abs(out[-1][0] - p[0]) > 1e-6 or abs(out[-1][1] - p[1]) > 1e-6):
            out.append(p)
    if abs(out[0][0] - out[-1][0]) < 1e-6 and abs(out[0][1] - out[-1][1]) < 1e-6:
        out.pop()
    return out


def rect_loop(cx, w, hs):
    """Square-headed opening (x,z) CCW, as high as the arch of the same width would be."""
    r = w / 2
    return [(cx - r, 0.0), (cx + r, 0.0), (cx + r, hs + r), (cx - r, hs + r)]


def face_with_arches(mb, x0, x1, y, z0, z1, arches, mat, outward=-1, batter=0.0, M=None, uv_mode='box', square=False):
    """Vertical wall face (plane y) with arched holes. arches: list of (cx, w, hs).
    square: square-headed openings instead (the 外方 south face of 午門)."""
    outer = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    shape = rect_loop if square else arch_loop
    loops = [outer] + [[(p[0], z0 + p[1]) for p in shape(cx, w, hs)][::-1] for (cx, w, hs) in arches]
    vl = []
    allpts = []
    for lp in loops:
        vl.append([Vector((p[0], p[1], 0.0)) for p in lp])
        allpts += lp
    tris = tessellate_polygon(vl)
    V = np.array([(p[0], y + outward * batter * (1 - (p[1] - z0) / max(z1 - z0, 1e-6)), p[1]) for p in allpts], float)
    F = []
    for a, b, c in tris:
        nrm = np.cross(V[b] - V[a], V[c] - V[a])
        F.append((a, b, c) if nrm[1] * outward > 0 else (a, c, b))
    UV = [(V[i][0], V[i][2]) for f in F for i in f]
    mb.add(V if M is None else xform(V, M), F, UV=UV, mat=mat)


def arch_tunnel(mb, cx, w, hs, y0, y1, z0, mat, M=None):
    lp = arch_loop(cx, w, hs, 16)
    # only the curved + side walls (skip floor edge)
    pts = [(p[0], z0 + p[1]) for p in lp]
    n = len(pts)
    V = []
    for y in (y0, y1):
        for p in pts:
            V.append((p[0], y, p[1]))
    V = np.array(V, float)
    F = []
    for i in range(n):
        j = (i + 1) % n
        if pts[i][1] <= z0 + 1e-6 and pts[j][1] <= z0 + 1e-6:
            continue
        F.append((i, n + i, n + j, j))
    UV = None
    mb.add(V if M is None else xform(V, M), F, mat=mat)


def gate_tunnel(mb, cx, w, hs, hy, b, h, mat, M=None, square_front=False, door_at=None, mat_door=None, mat_face=None):
    """Tunnel through a battered 墩台 (faces at y = ±(hy + b(1 - z/h))).  square_front: the front
    (-y) part is square-headed back to the door plane, the rest arched (外方内圆).  door_at: the
    door plane as a fraction of the depth from the front; closed vermilion leaves with gilt studs."""
    r = w / 2
    yd = -hy + 2 * hy * (door_at if door_at is not None else 0.5)

    def yf(z, side):
        return side * (hy + b * (1 - z / h))

    def tube(loop, ya, yb, cap_a=False, cap_b=False):
        n = len(loop)
        V = [(x, ya if ya is not None else yf(z, -1), z) for x, z in loop] + \
            [(x, yb if yb is not None else yf(z, 1), z) for x, z in loop]
        arc = np.concatenate([[0.0], np.cumsum([math.hypot(loop[(i + 1) % n][0] - loop[i][0], loop[(i + 1) % n][1] - loop[i][1])
                                                 for i in range(n)])])
        F, UV = [], []
        for i in range(n):
            j = (i + 1) % n
            if loop[i][1] <= 1e-6 and loop[j][1] <= 1e-6:
                continue
            F.append((i, n + i, n + j, j))
            UV += [(V[i][1], arc[i]), (V[n + i][1], arc[i]), (V[n + j][1], arc[i + 1]), (V[j][1], arc[i + 1])]
        mb.add(np.array(V, float) if M is None else xform(np.array(V, float), M), F, UV=UV, mat=mat)

    arch = arch_loop(cx, w, hs, 16)
    if square_front:
        tube(rect_loop(cx, w, hs), None, yd)
        tube(arch, yd, None)
        # spandrels in the door plane between the square head and the arch, facing the front
        crown = hs + r
        for sx in (-1, 1):
            pts = [(cx + sx * r, hs)] + [(cx + sx * r * math.cos(a), hs + r * math.sin(a)) for a in np.linspace(0, math.pi / 2, 9)[1:]] + \
                  [(cx, crown), (cx + sx * r, crown)]
            pts = [p for k, p in enumerate(pts) if k == 0 or abs(p[0] - pts[k - 1][0]) + abs(p[1] - pts[k - 1][1]) > 1e-6]
            V = np.array([(x, yd, z) for x, z in pts], float)
            tri = tessellate_polygon([[Vector((x, z, 0)) for x, z in pts]])
            F = []
            for a_, b_, c_ in tri:
                nrm = np.cross(V[b_] - V[a_], V[c_] - V[a_])
                F.append((a_, b_, c_) if nrm[1] < 0 else (a_, c_, b_))
            mb.add(V if M is None else xform(V, M), F, UV=[(V[k][0], V[k][2]) for f in F for k in f],
                   mat=mat_face if mat_face is not None else mat)
    else:
        tube(arch, None, None)
    if door_at is None or mat_door is None:
        return
    # two leaves in the arch, front face toward -y and a back face toward +y
    for sx in (-1, 1):
        rim = [(cx, 0.0), (cx + sx * r, 0.0), (cx + sx * r, hs)] + \
              [(cx + sx * r * math.cos(a), hs + r * math.sin(a)) for a in np.linspace(0, math.pi / 2, 10)[1:]]
        rim = [(cx + sx * 0.012 if abs(x - cx) < 1e-6 else x, z) for x, z in rim]
        crown = hs + r
        for side, yy in ((-1, yd + 0.04), (1, yd + 0.2)):
            V = np.array([(x, yy, z) for x, z in rim], float)
            tri = tessellate_polygon([[Vector((x, z, 0)) for x, z in rim]])
            F = []
            for a_, b_, c_ in tri:
                nrm = np.cross(V[b_] - V[a_], V[c_] - V[a_])
                F.append((a_, b_, c_) if nrm[1] * side > 0 else (a_, c_, b_))
            UV = [(1.0 - abs(V[k][0] - cx) / r, V[k][2] / crown) for f in F for k in f]
            mb.add(V if M is None else xform(V, M), F, UV=UV, mat=mat_door)


BASE_PROF = [(0.0, 0.22, 0.2), (0.22, 0.34, 0.13), (0.34, 1.04, 0.07), (1.04, 1.18, 0.13), (1.18, 1.34, 0.17)]


def _base_course(mb, hx, hy, b, arches, mat, M):
    """Stone 須彌座-style base course round the foot of a battered 墩台: plinth, lower moulding,
    recessed waist, upper moulding and top slab, broken at each tunnel opening."""
    def segs(lo, hi, holes):
        out, x = [], lo
        for a, c in sorted(holes):
            if a > x:
                out.append((x, a))
            x = max(x, c)
        if hi > x:
            out.append((x, hi))
        return out
    pmax = max(p for _, _, p in BASE_PROF)
    holes = [(cx - w / 2, cx + w / 2) for (cx, w, hs) in arches]
    for sy in (-1, 1):
        yf = sy * (hy + b)
        for (z0, z1, p) in BASE_PROF:
            for (a, c) in segs(-hx - b - pmax, hx + b + pmax, holes):
                ya, yb = (yf - 0.05, yf + p) if sy > 0 else (yf - p, yf + 0.05)
                boxz(mb, a, ya, z0, c, yb, z1, mat=mat, M=M)
    for sx in (-1, 1):
        xf = sx * (hx + b)
        for (z0, z1, p) in BASE_PROF:
            xa, xb = (xf - 0.05, xf + p) if sx > 0 else (xf - p, xf + 0.05)
            boxz(mb, xa, -hy - b - pmax, z0, xb, hy + b + pmax, z1, mat=mat, M=M)


def gate_platform(mb, hx, hy, h, arches, mat_wall, mat_tunnel, mat_top, batter=0.5, M=None, cap_mat=None, parapet=True, mat_cap=None,
                  square_front=False, door_at=None, mat_door=None, mat_base=None, mat_snow=None):
    """Rectangular 墩台 centred at origin (|x|<=hx, |y|<=hy, 0..h) with arched tunnels through y.
    mat_base: stone base course round the foot; mat_snow: tonight's snow cushioned on the coping."""
    b = batter
    k0 = len(mb.V)
    if mat_base is not None:
        _base_course(mb, hx, hy, b, arches, mat_base, M)
    face_with_arches(mb, -hx - b, hx + b, -hy, 0, h, arches, mat_wall, outward=-1, batter=b, M=M, square=square_front)
    face_with_arches(mb, -hx - b, hx + b, hy, 0, h, arches, mat_wall, outward=1, batter=b, M=M)
    # side faces (battered)
    for sx in (-1, 1):
        V = np.array([(sx * (hx + b), -hy - b, 0), (sx * (hx + b), hy + b, 0), (sx * hx, hy, h), (sx * hx, -hy, h)], float)
        F = [(0, 1, 2, 3)] if sx > 0 else [(3, 2, 1, 0)]
        mb.add(V if M is None else xform(V, M), F, UV=[(V[i][1], V[i][2]) for i in F[0]], mat=mat_wall)
    # top
    V = np.array([(-hx, -hy, h), (hx, -hy, h), (hx, hy, h), (-hx, hy, h)], float)
    mb.add(V if M is None else xform(V, M), [(0, 1, 2, 3)], mat=mat_top)
    for (cx, w, hs) in arches:
        gate_tunnel(mb, cx, w, hs, hy, b, h, mat_tunnel, M=M, square_front=square_front, door_at=door_at,
                    mat_door=mat_door, mat_face=mat_wall)
    if parapet:
        # corbelled grey-brick cornice (冰盘檐) capping the red wall under the parapet: two courses
        # stepping out, so a hard shadow line runs along the top of every face
        # (a ring round the edge: as a solid box its top lay flush with the deck, hid the paving
        # behind brick and shadowed it black in the snow map)
        for (z0_, z1_, o_) in ((h - 0.46, h - 0.26, 0.09), (h - 0.26, h, 0.19)):
            ii = 0.3
            for (ax, ay, bx, by) in ((-hx - o_, -hy - o_, hx + o_, -hy + ii), (-hx - o_, hy - ii, hx + o_, hy + o_),
                                     (-hx - o_, -hy + ii, -hx + ii, hy - ii), (hx - ii, -hy + ii, hx + o_, hy - ii)):
                boxz(mb, ax, ay, z0_, bx, by, z1_, mat=mat_tunnel, M=M)
        # low parapet (宇墙) with coping around the top
        pt = 0.5
        ph = 1.1
        mc = mat_cap if mat_cap is not None else mat_wall
        for (ax, ay, bx, by) in [(-hx, -hy, hx, -hy + pt), (-hx, hy - pt, hx, hy), (-hx, -hy, -hx + pt, hy), (hx - pt, -hy, hx, hy)]:
            boxz(mb, ax, ay, h, bx, by, h + ph, mat=mat_wall, M=M)
            # 墙帽: a little glazed-tile roof over the parapet - eaves overhanging both faces, a
            # ridge roll along the top - that carries tonight's snow on its slopes
            along_x = (bx - ax) > (by - ay)
            ov, zc = 0.2, h + ph
            boxz(mb, ax - ov, ay - ov, zc, bx + ov, by + ov, zc + 0.09, mat=mc, M=M)
            if along_x:
                yc, hw = (ay + by) / 2, (by - ay) / 2 + ov
                V = np.array([(ax - ov, yc - hw, zc + 0.09), (bx + ov, yc - hw, zc + 0.09), (bx + ov, yc + hw, zc + 0.09), (ax - ov, yc + hw, zc + 0.09),
                              (ax - ov, yc, zc + 0.36), (bx + ov, yc, zc + 0.36)], float)
            else:
                xc, hw = (ax + bx) / 2, (bx - ax) / 2 + ov
                V = np.array([(xc + hw, ay - ov, zc + 0.09), (xc + hw, by + ov, zc + 0.09), (xc - hw, by + ov, zc + 0.09), (xc - hw, ay - ov, zc + 0.09),
                              (xc, ay - ov, zc + 0.36), (xc, by + ov, zc + 0.36)], float)
            F = [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5), (3, 2, 1, 0)]
            mb.add(V if M is None else xform(V, M), F, mat=mc)
            if mat_snow is not None:
                # the snow on it: a soft ridge of white along the crest, rounded over the roll
                prof = [(-hw * 0.95, -0.02), (-hw * 0.6, 0.1), (-hw * 0.25, 0.2), (0.0, 0.235), (hw * 0.25, 0.2), (hw * 0.6, 0.1), (hw * 0.95, -0.02)]
                z_ = zc + 0.17
                if along_x:
                    path = np.array([(ax - ov, yc, z_), (bx + ov, yc, z_)])
                else:
                    path = np.array([(xc, ay - ov, z_), (xc, by + ov, z_)])
                sweep(mb, prof, path, up=(0, 0, 1), mat=mat_snow, closed=True, caps=True, smooth=True, M=M)
    from_top(mb, k0, mat_wall, h + (0.0 if M is None else M.translation.z))
