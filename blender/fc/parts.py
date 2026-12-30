"""Building parts: brackets (斗拱), beams (额枋), columns, walls, lattice bays,
platforms (须弥座 / 三台), railings (栏杆), stairs, arched gate platforms (墩台)."""
import math
import numpy as np
from PIL import Image
import bpy
from mathutils.geometry import tessellate_polygon
from mathutils import Matrix, Vector
from .core import MB, box, boxz, cyl, lathe, sweep, prism, xform, instance, proto_coll, quat_z, quat_from_axes, grid, T, _BOXF
from . import mats

BLUE = (0.05, 0.115, 0.32, 1)
GREEN = (0.035, 0.22, 0.135, 1)
GOLDC = (0.50, 0.33, 0.10, 1)
REDC = (0.28, 0.03, 0.02, 1)
DARK = (0.02, 0.02, 0.025, 1)

_protos = {}


# ───────────────────────────────────────────────────────── brackets (斗拱)
def _inset(P, w):
    """A flat polygon drawn in by w all round, or by as much less as it can take, and by how much."""
    P = np.asarray(P, float)
    E = np.roll(P, -1, 0) - P
    N = np.cross(P, np.roll(P, -1, 0)).sum(0)
    N /= np.linalg.norm(N)
    I = np.cross(N, E / np.linalg.norm(E, axis=1)[:, None])                  # into the polygon, from each edge
    J = np.roll(I, 1, 0)
    B = (I + J) / (1.0 + (I * J).sum(1))[:, None]
    for _ in range(12):
        Q = P + B * w
        if (((np.roll(Q, -1, 0) - Q) * E).sum(1) > 0).all():
            break
        w *= 0.8
    return Q, w


def _painted(mb, P, col, w, kind=1.0):
    """A flat face with the painter's lines round it: UV = how far in from its edge, and which way it is painted (m_dougong)."""
    n = len(P)
    Q, w = _inset(P, w)
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n, 2 * n))]
    UV = [(0.0, kind), (0.0, kind), (w, kind), (w, kind)] * n + [(w, kind)] * n
    mb.add(np.concatenate([np.asarray(P, float), Q]), F, UV=UV, col=col)


def _plain(mb, V, F, col):
    mb.add(np.array(V, float), F, UV=[(9.0, 0.0)] * sum(len(f) for f in F), col=col)


def _tie(mb, y, z, wd, dp, h, d, col=None):
    """枋, a tie beam through the sets: a line along its upper and its lower edge, none where one set's length meets the next."""
    e = 0.3 * d
    for sy in (-1, 1):
        V = [(sx * wd / 2 * -sy, y + sy * dp / 2, z + v) for v in (-h / 2, -h / 2 + e, h / 2 - e, h / 2) for sx in (-1, 1)]
        F = [(k, k + 1, k + 3, k + 2) for k in (0, 2, 4)]
        mb.add(np.array(V, float), F, UV=[(q, 3.0) for a, b in ((0.0, e), (e, e), (e, 0.0)) for q in (a, a, b, b)], col=col or TIE)
    for z_ in (-h / 2, h / 2):
        V = [(-wd / 2, y - dp / 2, z + z_), (wd / 2, y - dp / 2, z + z_), (wd / 2, y + dp / 2, z + z_), (-wd / 2, y + dp / 2, z + z_)]
        _plain(mb, V if z_ > 0 else V[::-1], [(0, 1, 2, 3)], col or TIE)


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
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append((i, j, n + j, n + i))
    o = 1 if axis == 'x' else -1
    _plain(mb, V, [f[::o] for f in F], col)
    _painted(mb, V[:n][::-o], col, 0.45 * th)
    _painted(mb, V[n:][::o], col, 0.45 * th)


def _dou(mb, c, w, dp, h, col, k=0.7):
    """A bearing block (斗 / 升): square above, the lower two fifths cut back to its seat (斗欹)."""
    cx, cy, cz = c                                    # centre of the seat
    V = [(cx + sx * w / 2 * q, cy + sy * dp / 2 * q, cz + z) for (z, q) in ((0.0, k), (0.18 * h, k + (1 - k) * 0.25), (0.42 * h, 1.0), (h, 1.0))
         for (sx, sy) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F = [(3, 2, 1, 0), (12, 13, 14, 15)]
    F += [(r + i, r + (i + 1) % 4, r + 4 + (i + 1) % 4, r + 4 + i) for r in (0, 4) for i in range(4)]
    _plain(mb, V, F, col)
    for i in range(4):
        _painted(mb, [V[8 + i], V[8 + (i + 1) % 4], V[12 + (i + 1) % 4], V[12 + i]], col, 0.16 * w, 2.0)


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
        F += [(r + (i + 1) % 4, r + 4 + (i + 1) % 4, r + 4 + i, r + i) for i in (0, 2)]
    n = 4 * (len(S) - 1)
    F += [(0, 1, 2, 3)]
    _plain(mb, V, F, col)
    R = range(0, n + 1, 4)
    _painted(mb, [V[r + 1] for r in R][::-1] + [V[r + 2] for r in R], col, 0.42 * d)            # its two flanks, and the lip
    _painted(mb, [V[r] for r in R] + [V[r + 3] for r in R][::-1], col, 0.42 * d)
    _painted(mb, [V[n], V[n + 3], V[n + 2], V[n + 1]][::-1], col, 0.3 * d)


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
    # (the fourth value of a colour is how far out a piece stands: those behind lie in the shade of those before them, or a set is a heap of equal scales)
    back = lambda c, n: (*c[:3], (1.0, 0.42, 0.26, 0.2)[min(n, 3)])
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
            _plain(mb, V, [(i, 5 + i, 5 + (i + 1) % 5, (i + 1) % 5) for i in range(5)], ARM)
            _painted(mb, V[:5], ARM, 0.42 * d)
            _painted(mb, V[5:][::-1], ARM, 0.42 * d)
        if 1 <= k < steps:
            _ang(mb, -out + 0.2 * d, z, 1.12 * d, lv, ARM, reach=3.1, drop=1.45)
        for s in range(k + 1):
            y = -s * 3.0 * d
            if k - s >= 2:
                _tie(mb, y, z + lv * 0.5, 11.0 * d, 0.9 * d, lv * 0.92, d, col=back(TIE, k - s - 1))
                continue
            ln = (6.2 if k - s == 0 else 9.2) * d
            _gong(mb, 0, y, z, ln, 1.0 * d, lv * 0.9, back(ARM, k - s))
            for sx in (-1, 1):                                                 # small blocks (升) at the arm ends
                _dou(mb, (sx * (ln / 2 - 0.68 * d), y, z + lv * 0.88), 1.42 * d, 1.58 * d, 0.86 * d, back(BLK, k - s), 0.7)
        if k < steps:                                                          # the block that carries the next tier out
            _dou(mb, (0, -out + 0.55 * d, z + lv * 0.88), 1.85 * d, 1.62 * d, 0.88 * d, BLK, 0.7)
        z += lv + 0.6 * d
    # 挑檐枋 / 正心枋
    _tie(mb, -steps * 3.0 * d, z + 0.6 * d, 11.0 * d, 1.2 * d, 1.2 * d, d)
    _tie(mb, 0, z + 0.6 * d, 11.0 * d, 1.4 * d, 1.2 * d, d)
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


def purlin(mb, p0, p1, z, r, mat, n=16):
    """挑檐桁, the round purlin that the outermost beams of the bracket sets carry and on which the rafters lie: from p0 to p1, its underside at z.
    UV: once along it, and once round the half of it that looks outward (to the right of p0-p1), as parts.beam has it."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    t = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-6)
    o = np.array([t[1], -t[0]])
    V, F, UV = [], [], []
    for i in range(n + 1):
        a = -math.pi / 2 - 0.35 * math.pi + 2 * math.pi * i / n                          # from low on its inner side round by the front to the top
        q = o * r * math.cos(a)
        V += [(*(p0 + q), z + r + r * math.sin(a)), (*(p1 + q), z + r + r * math.sin(a))]
    for i in range(n):
        v0, v1 = np.clip([(i / n) / 0.62, ((i + 1) / n) / 0.62], 0, 1)
        F.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
        UV += [(0, v0), (1, v0), (1, v1), (0, v1)]
    mb.add(np.array(V), F, UV=UV, mat=mat, smooth=True)
    for k in (0, 1):
        ring = [2 * i + k for i in range(n)]
        mb.add(np.array(V)[ring], [tuple(range(n))[::1 if k else -1]], UV=[(0.0, 0.5)] * n, mat=mat)


def eave_purlins(mb, xs, ys, z, steps, dk, mat, roof=None):
    """The purlin all round over the outermost arms of a ring of bracket sets whose tops are at z; at the corners the two cross and run on a little.
    roof: what lies on it.  The end slopes of a hip-and-gable roof rise more gently than the long ones: there the purlin lies as much lower as keeps
    it under the tiles (at one height all round it came out through them, and through the snow, in the middle of the slope)."""
    o, r = steps * 3.0 * dk, 1.45 * dk
    low = [0.0, 0.0]
    if roof is not None:
        for i, (face, tip, run, col) in enumerate(((0, roof.B, roof.B, ys[-1]), (3, roof.A, roof.A - roof.R, xs[-1]))):
            low[i] = max(0.0, z - 0.01 + 2 * r + 0.02 - float(roof.P(face, 0.0, (tip - col - o) / run)[2]))
    for a, b in ring_edges(xs, ys):
        a, b = np.array(a, float), np.array(b, float)
        t = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
        n = np.array([t[1], -t[0]])
        if float(np.dot(n, (a + b) / 2 - np.array([(xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2]))) < 0:
            a, b, t, n = b, a, -t, -n
        end = lambda p: min(abs(p[0] - xs[0]), abs(p[0] - xs[-1])) < 1e-3 and min(abs(p[1] - ys[0]), abs(p[1] - ys[-1])) < 1e-3
        purlin(mb, a + n * o - t * ((o + 2.6 * r) if end(a) else 0.0), b + n * o + t * ((o + 2.6 * r) if end(b) else 0.0), z - 0.01 - low[int(abs(n[0]) > 0.5)], r, mat)


def dougong_height(steps, dk):
    return 2.0 * dk + (steps + 1) * (1.4 * dk + 0.6 * dk) + 1.2 * dk


def dougong_proj(steps, dk):
    return steps * 3.0 * dk + 1.8 * dk


def _set_places(c0, c1, dk, per_bay=None):
    """Where the bracket sets stand in the bay between two columns: over the first of them and evenly from there."""
    n = max(1, int(round((c1 - c0) / (11.0 * dk))) - 1) if per_bay is None else per_bay
    return [c0 + (c1 - c0) * i / (n + 1) for i in range(n + 1)]


def dougong_boards(mb, xs, ys, z, dk, mat, off=0.065):
    """栱墊板: the painted red board that closes the gap between one bracket set and the next, all round a column ring.
    UV: 0..1 from the middle of one set to the middle of the next, 0..1 from the plate up to the first tie beam."""
    h = 6.0 * dk
    for axis, cols, fixed, sg in ((0, xs, ys[0], -1), (0, xs, ys[-1], 1), (1, ys, xs[0], -1), (1, ys, xs[-1], 1)):
        t = [v for c0, c1 in zip(cols[:-1], cols[1:]) for v in _set_places(c0, c1, dk)] + [cols[-1]]
        for a, b in zip(t[:-1], t[1:]):
            q = fixed + sg * off
            V = [(a, q, z), (b, q, z), (b, q, z + h), (a, q, z + h)] if axis == 0 else [(q, a, z), (q, b, z), (q, b, z + h), (q, a, z + h)]
            UV = [(0, 0), (1, 0), (1, 1), (0, 1)]
            flip = (sg > 0) if axis == 0 else (sg < 0)
            mb.add(np.array(V, float), [(3, 2, 1, 0) if flip else (0, 1, 2, 3)], UV=UV[::-1] if flip else UV, mat=mat)


def dougong_ring(name, xs, ys, z, steps, dk, M, coll, per_bay=None, sides=(0, 1, 2, 3)):
    """Place bracket sets around a rectangular column ring (xs: column x's, ys: column y's).
    M: building->world matrix. Returns instancer object."""
    P, Q, A = [], [], []                              # A: 0/1, blue arms or green - turned about set by set
    xmin, xmax, ymin, ymax = xs[0], xs[-1], ys[0], ys[-1]

    def line(a, b, fixed, axis, outward_angle):
        # columns along this side
        cols = xs if axis == 0 else ys
        m_ = 0
        for c0, c1 in zip(cols[:-1], cols[1:]):
            for t in _set_places(c0, c1, dk, per_bay):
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
def beam(mb, p0, p1, z0, z1, depth, mat, flip=False, under=None):
    """Box beam from p0 to p1 (2D points) between z0..z1, front/back faces UV-mapped 0..1.  under: another material for its underside
    (UV: metres along it, 0..1 across)."""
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
    if under is None:
        mb.add(V, F, UV=uvf + uvb + blank + blank + blank + blank, mat=mat)
        return
    mb.add(V, F[:3] + F[4:], UV=uvf + uvb + blank + blank + blank, mat=mat)
    mb.add(V[[4, 5, 1, 0]], [(0, 1, 2, 3)], UV=[(0, 0), (L, 0), (L, 1), (0, 1)], mat=under)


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


def poly_profile(mb, poly, prof, z0, h, mat, scale_o=None, M=None, closed=True, uvscale=1.0, span=None):
    """Extrude a vertical profile [(offset, zfrac)] along a CCW polygon with mitred corners.
    span: for a carved base (mats.m_marble_base): u counts spans of about that length, a whole number of them to every side (as many as the
    balustrade above it has), v runs from 0 at the foot to 1 at the top, the carving of every member on that member at any size."""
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
    if span:
        q = np.array(prof)
        seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(q[:, 0]) * 2.3, np.diff(q[:, 1]) * 2.71))])
        seg /= seg[-1]
    for i in edges:
        j = (i + 1) % n
        L = np.linalg.norm(P[j] - P[i])
        if span:
            L = max(1.0, round(L / span))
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
def _loft(mb, secs, mat, M=None, n=10, caps=(True, True), smooth=True, square=2.6):
    """Skin over cross-sections (y, z, half-width, half-height) set along +y, each a rounded square."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / n
    e = 2.0 / square
    cx, cz = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    V = np.concatenate([np.stack([w * cx, np.full(n, y), z + h * cz], 1) for (y, z, w, h) in secs])
    F = [(k * n + j, k * n + (j + 1) % n, (k + 1) * n + (j + 1) % n, (k + 1) * n + j) for k in range(len(secs) - 1) for j in range(n)]
    if caps[0]:
        F.append(tuple(range(n))[::-1])
    if caps[1]:
        F.append(tuple(range((len(secs) - 1) * n, len(secs) * n)))
    mb.add(V if M is None else xform(V, M), [f[::-1] for f in F], mat=mat, smooth=smooth)


def _ball(mb, c, r, mat=0, n=12, m=7, M=None):
    """A smooth ellipsoid: centre c, radii r = (rx, ry, rz)."""
    prof = [(math.sin(math.pi * k / m), -math.cos(math.pi * k / m)) for k in range(m + 1)]
    prof[0], prof[-1] = (0.0, -1.0), (0.0, 1.0)
    Q = Matrix.Translation(c) @ Matrix.Diagonal((*r, 1.0))
    lathe(mb, prof, n=n, mat=mat, M=Q if M is None else M @ Q)


def dragon_head(mb, M=None, mat=0, horns=True, mane=True, gape=0.16):
    """A carved dragon's head looking along +y, about 1.6 long from the back of the skull to the nose and 1.1
    wide over the jaws (scale it with M): bossed brow, turned-up muzzle, open jaws with fangs, horns laid
    back, ears, a mane of flame locks."""
    M = Matrix.Identity(4) if M is None else M
    _loft(mb, [(-0.35, 0.0, 0.36, 0.36), (0.0, 0.05, 0.46, 0.42), (0.3, 0.12, 0.5, 0.4), (0.55, 0.2, 0.44, 0.33), (0.8, 0.13, 0.33, 0.22), (1.05, 0.12, 0.29, 0.18),
               (1.25, 0.18, 0.3, 0.19), (1.42, 0.17, 0.26, 0.15), (1.52, 0.13, 0.14, 0.08)], mat, M)
    g = gape
    _loft(mb, [(0.0, -0.3, 0.38, 0.17), (0.35, -0.34 - g * 0.3, 0.36, 0.13), (0.8, -0.3 - g * 0.9, 0.26, 0.085), (1.15, -0.24 - g * 1.4, 0.2, 0.07), (1.32, -0.2 - g * 1.5, 0.1, 0.045)], mat, M)
    for sx in (-1, 1):
        lathe(mb, [(0.0, -0.1), (0.075, -0.065), (0.1, 0.0), (0.075, 0.065), (0.0, 0.1)], n=8, mat=mat, M=M @ T(sx * 0.33, 0.62, 0.33))                     # eye
        lathe(mb, [(0.0, -0.09), (0.07, -0.05), (0.085, 0.0), (0.06, 0.06), (0.0, 0.08)], n=8, mat=mat, M=M @ T(sx * 0.17, 1.38, 0.3))                      # nostril
        for y, z, h in ((1.36, 0.02, -0.2), (1.05, -0.01, -0.12), (0.8, -0.03, -0.11)):                                                                    # upper teeth
            lathe(mb, [(0.0, h), (0.035, 0.0), (0.0, 0.01)], n=5, mat=mat, M=M @ T(sx * 0.2, y, z))
        for y, h in ((1.18, 0.17), (0.9, 0.1)):
            lathe(mb, [(0.0, -0.01), (0.032, 0.0), (0.0, h)], n=5, mat=mat, M=M @ T(sx * 0.15, y, -0.22 - g * (1.3 if y > 1 else 1.0)))
        # brow: three little flames
        for k in range(3):
            sweep(mb, [(-0.035, -0.02), (0.035, -0.02), (0.0, 0.03)], [(sx * (0.24 + 0.06 * k), 0.7 - 0.05 * k, 0.42), (sx * (0.27 + 0.09 * k), 0.58 - 0.1 * k, 0.56 + 0.03 * k),
                                                                       (sx * (0.3 + 0.13 * k), 0.42 - 0.16 * k, 0.6 + 0.02 * k)], mat=mat, caps=True, M=M)
        if horns:
            q = [(sx * 0.2, 0.32, 0.46), (sx * 0.3, 0.02, 0.68), (sx * 0.36, -0.38, 0.78), (sx * 0.36, -0.75, 0.72)]
            sweep(mb, [(0.055 * math.cos(t), 0.055 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7, endpoint=False)], q, mat=mat, caps=True, smooth=True, M=M)
            sweep(mb, [(0.04 * math.cos(t), 0.04 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)],
                  [(sx * 0.33, -0.15, 0.74), (sx * 0.37, -0.28, 0.93), (sx * 0.38, -0.48, 1.0)], mat=mat, caps=True, smooth=True, M=M)
        V = np.array([(sx * 0.42, 0.18, 0.3), (sx * 0.5, 0.02, 0.36), (sx * 0.78, -0.28, 0.5), (sx * 0.52, -0.12, 0.2)])                                     # ear
        mb.add(xform(V, M), [(0, 1, 2, 3), (3, 2, 1, 0)], mat=mat)
        if mane:
            for k, (x, z, ln, up) in enumerate(((0.44, 0.26, 0.62, 0.22), (0.47, 0.04, 0.75, 0.08), (0.43, -0.2, 0.7, -0.1), (0.3, -0.38, 0.55, -0.25))):
                sweep(mb, [(-0.05, -0.028), (0.05, -0.028), (0.05, 0.028), (-0.05, 0.028)],
                      [(sx * x, 0.02, z), (sx * (x + 0.12), -0.12 - ln * 0.2, z + up * 0.3 + 0.05), (sx * (x + 0.1), -0.1 - ln * 0.65, z + up * 0.6 - 0.04), (sx * (x + 0.2), -0.1 - ln, z + up)],
                      mat=mat, caps=True, M=M)
        # whisker curling from the lip
        sweep(mb, [(-0.018, -0.018), (0.018, -0.018), (0.018, 0.018), (-0.018, 0.018)], [(sx * 0.27, 1.22, 0.06), (sx * 0.42, 1.2, 0.0), (sx * 0.5, 1.02, -0.05), (sx * 0.5, 0.82, 0.02)],
              mat=mat, caps=True, M=M)
    for k in range(4):                                                                    # crest down the nape
        y = 0.12 - 0.2 * k
        V = np.array([(-0.03, y + 0.12, 0.4), (0.03, y + 0.12, 0.4), (0.03, y - 0.1, 0.37), (-0.03, y - 0.1, 0.37), (0.0, y - 0.16, 0.62)])
        mb.add(xform(V, M), [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], mat=mat)


def _carved_post(s=1.0, snow=True, sm=1):
    """望柱: a square shaft with a sunk panel on each face, a lotus collar, and a drum-shaped head cut
    with clouds and dragons in relief (the relief is real, about a finger deep), a cap of snow on it."""
    mb = MB()
    h, w = 1.0, 0.23
    box(mb, (0, 0, h / 2 * s), (w * s, w * s, h * s))
    for k in range(4):                                                   # a raised border on each face
        M = T(0, 0, 0, k * math.pi / 2)
        f = w / 2 + 0.004
        for (cx, cz, sx, sz) in ((-0.088, 0.57, 0.034, 0.672), (0.088, 0.57, 0.034, 0.672), (0.0, 0.923, 0.21, 0.034), (0.0, 0.217, 0.21, 0.034)):
            box(mb, (cx * s, -f * s, cz * s), (sx * s, 0.018 * s, sz * s), M=M)
    lathe(mb, [(0.115 * s, h * s), (0.142 * s, (h + 0.03) * s), (0.118 * s, (h + 0.065) * s), (0.086 * s, (h + 0.08) * s), (0.084 * s, (h + 0.105) * s),
               (0.118 * s, (h + 0.125) * s), (0.138 * s, (h + 0.155) * s), (0.13 * s, (h + 0.185) * s), (0.1 * s, (h + 0.195) * s)], n=28)
    # the head (雲龍望柱頭): a drum with a rounded crown, a dragon wound about it among clouds.  The mesh carries the
    # broad forms of the relief (tex.post_relief), the marble its fine lines (u = 50 + once round the drum)
    nz, na = 38, 72
    with Image.open(mats.T('post_rel.png')) as im:
        R = np.asarray(im.split()[0].resize((na, nz), Image.BOX), float)[::-1] / 255.0
    R = np.hstack([R, R[:, :1]])
    t, a = (np.arange(nz) + 0.5) / nz, 2 * math.pi * (np.arange(na + 1) + 0.5) / na
    t, R = np.r_[0.0, t, 1.0], np.vstack([R[:1], R, R[-1:]])
    A, Tt = np.meshgrid(a, t)
    r0 = np.interp(t, [0, 0.04, 0.1, 0.5, 0.78, 0.88, 0.95, 0.985, 1.0], [0.1, 0.114, 0.119, 0.123, 0.118, 0.103, 0.072, 0.036, 0.0])
    rr = r0[:, None] + 0.017 * (R - 0.35) * np.minimum(1.0, 9 * Tt * (1 - Tt) ** 0.7)
    P = np.stack([rr * np.cos(A) * s, rr * np.sin(A) * s, (h + 0.195 + 0.36 * Tt) * s], -1)
    grid(mb, P, smooth=True, flip=True, UV=np.stack([50.0 + A / (2 * math.pi), Tt], -1))
    if snow:
        # a cap of snow, blown thinner on one side, its rim uneven
        zt = h + 0.195 + 0.36
        a = np.linspace(0, 2 * math.pi, 25)
        lean = 0.5 + 0.5 * np.sin(a + 0.7)
        rows = []
        for (r_, z_, k) in ((0.1, -0.075, 1.0), (0.111, -0.055, 0.8), (0.107, -0.026, 0.5), (0.086, 0.006, 0.2), (0.05, 0.03, 0.0), (0.0, 0.04, 0.0)):
            q = r_ * (1 + 0.05 * np.sin(3 * a + 1.0) + 0.03 * np.sin(5 * a)) * (0.92 + 0.1 * lean)
            rows.append(np.stack([(q * np.cos(a) + 0.006) * s, (q * np.sin(a) + 0.008) * s,
                                  (zt + z_ + k * (0.03 * (1 - lean) + 0.007 * np.sin(4 * a + 2.0))) * s], -1))
        grid(mb, np.array(rows), mat=sm, smooth=True, flip=True)
    return mb


def _carved_panel(s=1.0, snow=True, sm=1, nom=1.32):
    """栏板, one span long (x from -0.5 to 0.5, stretched to the span; `nom`: the length it is drawn for):
    a ground sill, a slab with two sunk cartouches, a ledge, vases under cloud brackets, a round handrail."""
    mb = MB()
    X = 1.0 / nom
    box(mb, (0, 0, 0.07 * s), (1.0, 0.2 * s, 0.14 * s))
    box(mb, (0, 0, 0.36 * s), (1.0, 0.09 * s, 0.46 * s))
    for sy in (-1, 1):
        y = sy * 0.052 * s
        for (cx, cz, sx, sz) in ((0, 0.565, 1.0, 0.05), (0, 0.165, 1.0, 0.05), (-0.472, 0.365, 0.056, 0.35), (0.472, 0.365, 0.056, 0.35),
                                 (0.0, 0.365, 0.05, 0.35)):
            box(mb, (cx, y, cz * s), (sx, 0.026 * s, sz * s))
        for cx in (-0.24, 0.24):                                         # a knot of 如意 clouds carved in each cartouche
            gu, gv = np.meshgrid(np.linspace(-1, 1, 23), np.linspace(-1, 1, 15))
            H = np.zeros_like(gu)
            for (lx, lz, lr) in ((0, 0, 0.36), (-0.4, 0.05, 0.3), (0.4, 0.05, 0.3), (0, 0.52, 0.32), (-0.2, -0.45, 0.28), (0.2, -0.45, 0.28), (-0.7, -0.12, 0.2),
                                 (0.7, -0.12, 0.2), (-0.88, 0.08, 0.12), (0.88, 0.08, 0.12), (-0.42, 0.5, 0.2), (0.42, 0.5, 0.2)):
                d = np.hypot((gu - lx) * 1.35, gv - lz) / (lr * 1.25)
                H = np.maximum(H, np.sqrt(np.maximum(0.0, 1 - d ** 2)) * (0.8 + 0.2 * np.cos(d * 8.5)))
            G = np.stack([cx + gu * 0.185 * X * sy, np.full_like(gu, sy * 0.0435 * s) + sy * 0.03 * s * H, 0.365 * s + gv * 0.145 * s], -1)
            grid(mb, G, smooth=True, flip=True)
    box(mb, (0, 0, 0.612 * s), (1.0, 0.15 * s, 0.045 * s))
    for cx, half in ((0.0, 0), (-0.5, 1), (0.5, -1)):                    # a vase in mid-span, half a vase at each post
        S = Matrix.Diagonal((X, 1.0, 1.0, 1.0))
        lathe(mb, [(0.05 * s, 0.63 * s), (0.036 * s, 0.655 * s), (0.05 * s, 0.675 * s), (0.066 * s, 0.705 * s), (0.071 * s, 0.735 * s), (0.056 * s, 0.76 * s), (0.04 * s, 0.78 * s),
                   (0.05 * s, 0.8 * s)], n=16, M=T(cx, 0, 0) @ S)
        for dx, rr in ((-0.105, 0.045), (0.0, 0.056), (0.105, 0.045)):
            if half and dx * half < 0:
                continue
            lathe(mb, [(0.0, -1.0), (0.45, -0.9), (0.8, -0.6), (1.0, 0.0), (0.82, 0.57), (0.5, 0.87), (0.0, 1.0)], n=12,
                  M=T(cx + dx * X, 0, 0.815 * s) @ Matrix.Diagonal((rr * 1.25 * X, 0.055 * s, 0.036 * s, 1.0)))
    ring = [(0.068 * s * math.cos(a), 0.06 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
    sweep(mb, ring, [(-0.5, 0, 0.895 * s), (0.5, 0, 0.895 * s)], up=(0, 0, 1), smooth=True, caps=False)
    if snow:
        prof = [(-0.07 * s, -0.012 * s), (-0.064 * s, 0.022 * s), (-0.036 * s, 0.043 * s), (0.0, 0.05 * s), (0.034 * s, 0.041 * s),
                (0.062 * s, 0.018 * s), (0.068 * s, -0.012 * s)]
        sweep(mb, prof, [(-0.5, 0.0, 0.935 * s), (0.5, 0.0, 0.935 * s)], up=(0, 0, 1), mat=sm, smooth=True)
        # and a thin line on the ledge below
        box(mb, (0, 0, 0.64 * s), (0.8, 0.125 * s, 0.014 * s), mat=sm)
    return mb


def railing_protos(scale=1.0, snow=True):
    key = ('rail', round(scale, 2), snow)
    if key in _protos:
        return _protos[key]
    s = scale
    ms = [mats.mat('marble_rail'), mats.mat('snow')]
    post = _carved_post(s, snow).obj('proto_rail_post' + ('' if snow else '_dry'), ms, proto_coll())
    panel = _carved_panel(s, snow).obj('proto_rail_panel' + ('' if snow else '_dry'), ms, proto_coll())
    # 螭首, the terrace's rain spouts: a dragon's head at the end of a squared stone neck built into the
    # deck, just below it, reaching some 0.9 m out over the tier beneath
    mb = MB()
    _loft(mb, [(0.0, -0.05, 0.15, 0.15), (0.32, -0.05, 0.15, 0.15), (0.5, -0.03, 0.14, 0.14)], 0, Matrix.Diagonal((s, -s, s, 1.0)), n=8, square=6, caps=(False, False), smooth=False)
    dragon_head(mb, Matrix.Translation((0, -0.62 * s, -0.045 * s)) @ Matrix.Rotation(math.pi, 4, 'Z') @ Matrix.Scale(0.345 * s, 4), 0, gape=0.22)
    if snow:
        # snow along the neck and between the horns, icicles from the lip (meltwater from the deck runs
        # out through the spout by day and freezes at dusk)
        _loft(mb, [(0.02, 0.095, 0.11, 0.014), (0.42, 0.095, 0.1, 0.018), (0.62, 0.115, 0.06, 0.02), (0.78, 0.13, 0.03, 0.01)], 1, Matrix.Diagonal((s, -s, s, 1.0)), n=8)
        for (ix, iy, L_) in ((-0.03, -1.1, 0.26), (0.035, -1.08, 0.17), (0.0, -1.12, 0.11), (0.055, -0.95, 0.09)):
            lathe(mb, [(0.0, -L_ * s), (0.005 * s, -0.75 * L_ * s), (0.012 * s, -0.3 * L_ * s), (0.018 * s, 0.0), (0.0, 0.0)], n=6, mat=2, M=T(ix * s, iy * s, -0.11 * s))
    # (washed by the water it spouts, it is as pale as the rail over it: of one tone with the wall behind, the heads were lumps)
    chi = mb.obj('proto_chishou' + ('' if snow else '_dry'), [mats.mat('marble_rail'), mats.mat('snow'), mats.mat('icicle')], proto_coll())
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


def _noise1(r, s, step):
    """Smooth random numbers 0..1 along s (metres), a new value every `step` metres."""
    u = (s - s.min()) / step + r.random()
    c = r.random(int(u.max()) + 3)
    i = u.astype(int)
    f = u - i
    f = f * f * (3 - 2 * f)
    return c[i] * (1 - f) + c[i + 1] * f


def snow_lip(mb, poly, z, gaps=(), inner=0.25, h=(0.11, 0.21), over=0.09, mat=0, seed=0, step=0.13):
    """The night's snow on the ledge outside a balustrade: a soft roll banked against its foot and hanging a hand's
    breadth over the edge of the terrace, here and there a length of it fallen away.  poly: the terrace's edge (CCW);
    gaps: the stair openings, as for railing()."""
    from .core import rng, smoothstep
    r = rng(7300 + seed)
    P = np.asarray(poly, float)
    n = len(P)
    D = [(P[(i + 1) % n] - P[i]) / np.linalg.norm(P[(i + 1) % n] - P[i]) for i in range(n)]
    turn = [float(np.sign(D[i - 1][0] * D[i][1] - D[i - 1][1] * D[i][0])) for i in range(n)]        # at the start of edge i: 1 convex
    for i in range(n):
        a, d = P[i], D[i]
        L = float(np.linalg.norm(P[(i + 1) % n] - a))
        nrm = np.array([d[1], -d[0]])
        cuts = {0.0, L}
        for (x0, x1, y0, y1) in gaps:
            for ax, vals in ((0, (x0, x1)), (1, (y0, y1))):
                if abs(d[ax]) > 1e-9:
                    cuts |= {t for t in ((v - a[ax]) / d[ax] for v in vals) if 1e-3 < t < L - 1e-3}
        cuts = sorted(cuts)
        for ta, tb in zip(cuts[:-1], cuts[1:]):
            q = a + d * (ta + tb) / 2
            if tb - ta < 0.5 or any(x0 <= q[0] <= x1 and y0 <= q[1] <= y1 for (x0, x1, y0, y1) in gaps):
                continue
            s = np.linspace(ta, tb, max(4, int((tb - ta) / step) + 1))
            H = h[0] + (h[1] - h[0]) * (0.6 * _noise1(r, s, 3.1) + 0.4 * _noise1(r, s, 0.55)) + 0.03 * (_noise1(r, s, 0.24) - 0.5)
            O = over * (0.35 + 0.85 * _noise1(r, s, 0.9)) + 0.03 * (_noise1(r, s, 0.27) - 0.5)
            fell = smoothstep(0.17, 0.2, _noise1(r, s, 1.7) + 0.12 * (_noise1(r, s, 0.3) - 0.5))          # where a length has dropped off
            H = H * (0.22 + 0.78 * fell)
            O = O * fell - 0.07 * (1 - fell)
            end = np.ones_like(s)
            if ta > 0.0:
                end = end * smoothstep(-0.05, 0.4, s - ta)
            if tb < L:
                end = end * smoothstep(-0.05, 0.4, tb - s)
            H = H * end
            o = np.stack([np.full_like(s, -inner), np.full_like(s, -inner * 0.7), np.full_like(s, -inner * 0.3), O * 0.35, O * 0.85, O, O * 0.9, np.full_like(s, -0.02)], 1)
            zz = np.stack([H * 1.12, H * 1.05, H, H * 0.93, H * 0.66, H * 0.32, H * 0.04 - 0.01, np.full_like(s, -0.03)], 1)
            zz += 0.012 * (r.random(zz.shape) - 0.5) * end[:, None]
            S = np.repeat(s[:, None], o.shape[1], 1)                    # mitred at the corners, blended in over a metre
            if ta == 0.0:
                S = S - o * turn[i] * np.clip(1.0 - s, 0, 1)[:, None]
            if tb == L:
                S = S + o * turn[(i + 1) % n] * np.clip(1.0 - (L - s), 0, 1)[:, None]
            G = np.zeros((*o.shape, 3))
            G[..., :2] = a + S[..., None] * d + o[..., None] * nrm
            G[..., 2] = z + zz
            grid(mb, G, mat=mat, smooth=True, flip=True)


def trodden(cx, y, wide):
    """Where across a flight (middle at cx, `wide` across) the feet of those who climb it go, at y."""
    ph = 1.7 * cx + 0.6
    return cx + wide * (0.13 * math.sin(0.33 * y + ph) + 0.05 * math.sin(0.97 * y + 2.1 * ph) + 0.05 * math.sin(ph))


def tread_snow(mb, cx, y_top, z0, z1, width, run=0.32, rise=0.15, direction=-1, yulu=0.0, lane=None, t=0.085, mat=0, seed=0):
    """Snow lying on the steps of a flight made by stairs() with the same measures: on each tread a soft slab as thick as a
    hand, banked against the riser behind it.  lane: half-width swept clear in the middle of each side of the flight (None:
    nobody has swept it, only a line of feet has gone up).  The broom was not laid to a line: its margin wanders from step to
    step, trails off in a film, and leaves a little in the corner under every riser."""
    from .core import rng, smoothstep
    r = rng(8200 + seed)
    n = max(1, int(round((z1 - z0) / rise)))
    rh = (z1 - z0) / n
    spans = [(cx - width / 2, cx - yulu / 2), (cx + yulu / 2, cx + width / 2)] if yulu > 0 else [(cx - width / 2, cx + width / 2)]
    for (xa, xb) in spans:
        # (closed and rounded at both ends: beside the ramp one looks straight at them)
        x = np.linspace(xa + 0.08, xb - 0.08, int((xb - xa) / 0.12) + 2)
        # the feet that have gone up a flight nobody has swept: a handful of people, each in a line of his own, a boot to a step.  (The same
        # people on every flight of one stair, their lines running on beyond the landings, two close together and one far out by the
        # rail: with a new handful in the middle of each flight, one saw the same cluster stamped three times over)
        rw = rng(960 + int(abs(cx) * 7) + (cx > 0))
        near_ = min(1.0, (xb - xa) / 3.0)
        gone = [(float(np.clip(rw.normal(0, 0.19), -0.36, 0.36)) * (xb - xa), int(rw.integers(0, 2)), rw.uniform(0.7, 1.0), rw.uniform(0, 6.28), rw.uniform(0.35, 0.8),
                 rw.uniform(0.1, 0.34) * near_) for _ in range(6 if xb - xa > 4.0 else 4)] if lane is None else []
        line = lambda g, y: np.clip(cx + 0.6 * (trodden(cx, y, xb - xa) - cx) + g[0] + g[5] * math.sin(g[4] * y + g[3]), xa + 0.35, xb - 0.35)
        if gone and xb - xa > 2.5:
            for g in gone:
                c = [line(g, y_top + direction * i * run) for i in range(n)]
                x = np.r_[x, np.arange(min(c) - 0.3, max(c) + 0.3, 0.045)]
            x = np.unique(x[(x >= xa + 0.08) & (x <= xb - 0.08)])
            x = x[np.r_[True, np.diff(x) > 0.012]]
        x = np.r_[xa + 0.01, xa + 0.013, xa + 0.035, x, xb - 0.035, xb - 0.013, xb - 0.01]
        end = np.ones(len(x))
        end[[1, 2, -3, -2]] = 0.55, 0.88, 0.88, 0.55
        mid, wob = (xa + xb) / 2, r.uniform(0, 6, 2)
        edge = np.zeros((n, 2))                                              # how much farther in the margin lies on each step, at either side
        for i in range(n):
            edge[i] = (0.82 * edge[i - 1] if i else r.normal(0, 0.12, 2)) + r.normal(0, 0.075, 2)
        edge = edge + r.normal(0, 0.03, (n, 2))
        # What was left lies in patches that run over several steps, hard-trodden to nothing between them.  (Every step for itself
        # had its own strip of even thickness: from the court a flight looked like a comb.)
        gx, gy = np.arange(int((xb - xa) / 0.85) + 4), np.arange(int(n / 3.2) + 4)
        rnd = r.random((len(gy), len(gx)))
        px = (x - xa) / 0.85 + r.uniform(0, 1)
        ix = px.astype(int)
        fx = smoothstep(0.0, 1.0, px - ix)
        for i in range(n):
            zt, y0 = z1 - i * rh, y_top + direction * i * run
            k = t * (0.7 + 0.45 * _noise1(r, x, 0.9) + 0.25 * _noise1(r, x, 0.23))
            iy = int(i / 3.2)
            fy = smoothstep(0.0, 1.0, i / 3.2 - iy)
            lay = (rnd[iy, ix] * (1 - fx) + rnd[iy, ix + 1] * fx) * (1 - fy) + (rnd[iy + 1, ix] * (1 - fx) + rnd[iy + 1, ix + 1] * fx) * fy
            lay = lay + 0.3 * (_noise1(r, x, 0.3) - 0.5)
            if lane is None:                                             # the feet that went up it, some in a line, others where they liked
                # (nobody climbs along a ruler: the line bends as it goes up, and goes on where it left off beyond a landing.  Each boot
                # is a dent of its own in its own tread: a way trodden bare across all of them was a dark smear down the flight, like damp)
                k = k * (0.8 + 0.2 * smoothstep(0.2, 0.5, lay))
                for g in gone:
                    left_, deep = g[1:3]
                    foot = line(g, y0) + (0.1 if (i + left_) % 2 else -0.1) + r.normal(0, 0.045)
                    d = np.abs(x - foot)
                    # (now and then a step is missed; and few boots go through to the stone: when all did, from the court they were rows of black arrowheads)
                    sunk = 0.0 if r.random() < 0.14 else deep * (0.9 if r.random() < 0.16 else r.uniform(0.25, 0.68))
                    w = r.uniform(0.9, 1.25)
                    k = k * (1.0 - sunk * smoothstep(0.105 * w, 0.045 * w, d)) + 0.013 * sunk * np.exp(-((d - 0.13 * w) / 0.032) ** 2)
            else:                                                        # swept to a ragged margin
                room = (xb - xa) / 2 - lane
                m = np.abs(x - mid) - lane + np.where(x < mid, edge[i, 0], edge[i, 1]) * min(1.0, room / 0.45) + 0.42 * (_noise1(r, x, 0.45) - 0.5)
                bits = np.clip(2.4 * _noise1(r, x, 0.13) - 0.7, 0, 1)
                k = k * np.maximum(smoothstep(0.34, 0.62, lay + 0.35 * smoothstep(0.55, 0.1, np.minimum(x - xa, xb - x))), 0.02)
                k = k * smoothstep(0.0, 0.5, m) ** 0.8 * (1 - 0.75 * (1 - bits) * smoothstep(0.34, 0.05, m)) + 0.011 * bits * smoothstep(-0.38, 0.02, m)
            e = np.minimum(x - xa, xb - x)
            k = k * (1.0 + 0.5 * np.exp(-(e / 0.18) ** 2))                          # drifted into the corners
            up = np.minimum(k * 1.3, rh - 0.03)
            o = np.ones_like(x)
            # its lip has crumbled: here it hangs over the nosing, there it has dropped off and the stone's edge shows (rounded alike from
            # end to end, the treads were a sheet of corrugated iron)
            lip = 0.05 * (_noise1(r, x, 0.31) - 0.62) + 0.035 * (_noise1(r, x, 0.11) - 0.5) - 0.09 * smoothstep(0.72, 0.8, _noise1(r, x, 0.55))
            u = np.stack([0.004 * o, 0.09 * o, run * 0.7 * o + 0.6 * np.minimum(lip, 0), (run + 0.012) * o + lip, run + 0.03 + 0.16 * k + lip, run + 0.034 + 0.02 * k + lip], 1)
            left = 0.045 * np.clip(1.9 * _noise1(r, x, 0.38) - 0.55, 0, 1) * (0.5 + 0.8 * _noise1(r, x, 0.1)) if lane is not None else 0.0 * o
            zz = np.stack([np.maximum(up, left), np.maximum(k * 1.06, 0.25 * left), k, k * 0.86, k * 0.42, -0.012 * o], 1) * end[:, None]
            zz[k < 0.004, 2:] = -0.02
            zz[:, :2] = np.where(zz[:, :2] < 0.003, -0.02, zz[:, :2])
            zz[[0, -1]] = -0.02
            G = np.zeros((*u.shape, 3))
            G[..., 0] = x[:, None]
            G[..., 1] = y0 + direction * u
            G[..., 2] = zt + zz
            grid(mb, G, mat=mat, smooth=True, flip=(direction < 0))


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
           riser_mat=None, tread_mat=None, M=None):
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
    tm = mat if tread_mat is None else tread_mat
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
            _quad(mb, [(xa, y0, zt), (xb, y0, zt), (xb, yn, zt), (xa, yn, zt)], (0, 0, 1), tm, M)                  # tread
            _quad(mb, [(xa, yn, zt - nt), (xb, yn, zt - nt), (xb, yn, zt), (xa, yn, zt)], dv, tm, M)               # nosing
            _quad(mb, [(xa, y1, zt - nt), (xb, y1, zt - nt), (xb, yn, zt - nt), (xa, yn, zt - nt)], (0, 0, -1), tm, M)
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
        _hexa(mb, xi, xo - o * 0.055, y_top, yf, z0 + 0.08, z0 + 0.08, zt0 - tv, zt1 - tv, sm, M)               # 象眼 field (of the same stone: in the dark stone of the risers it was an olive block)
        bw = 0.09
        _hexa(mb, xo - o * 0.055, xo - o * 0.03, y_top, yf, z0 + 0.08, z0 + 0.08, z0 + 0.08 + bw, z0 + 0.08 + bw, sm, M)
        # (each a hair before or behind the next: in one plane, where they cross at the foot, they were a black wedge)
        _hexa(mb, xo - o * 0.055, xo - o * 0.0315, y_top, y_top + direction * bw, z0 + 0.08, z0 + 0.08, zt0 - tv,
              zt0 - tv + (zt1 - zt0) * bw / max(L, 1e-6), sm, M)
        _hexa(mb, xo - o * 0.055, xo - o * 0.0285, y_top, yf, zt0 - tv - bw, zt1 - tv - bw, zt0 - tv, zt1 - tv, sm, M)
        _hexa(mb, xi, xo, y_top, yf, zt0 - tv, zt1 - tv, zt0, zt1, sm, M)                                           # 垂带 slab
    if yulu > 0:
        ym = yulu_mat if yulu_mat is not None else mat
        # it lies level with the noses of the steps on either side (lower, and every step throws a tooth of shadow on it):
        # flat for one tread, then down the line of the noses to a kerb at the foot
        ya = y_top + direction * run
        _hexa(mb, cx - yulu / 2, cx + yulu / 2, y_top, ya, z0, z0, z1 + 0.02, z1 + 0.02, mat, M)
        V = np.array([(cx - yulu / 2, ya, z1 + 0.02), (cx + yulu / 2, ya, z1 + 0.02), (cx + yulu / 2, y_top + direction * L, z0 + rh + 0.02), (cx - yulu / 2, y_top + direction * L, z0 + rh + 0.02)], float)
        if direction > 0:
            V = V[[1, 0, 3, 2]]
        Vb = V.copy()
        Vb[:, 2] = z0
        # the carved top, a hand deep in the stone itself: the broad forms are in the mesh, the fine lines in the marble (mats.m_yulu)
        if yulu_mat is not None:
            _ramp(mb, cx - yulu / 2, cx + yulu / 2, ya, y_top + direction * L, z1 + 0.02, z0 + rh + 0.02, ym, M)
        else:
            mb.add(V if M is None else xform(V, M), [(0, 3, 2, 1)], UV=[(0, 1), (0, 0), (1, 0), (1, 1)], mat=ym)
        Vs = np.vstack([V, Vb])
        mb.add(Vs if M is None else xform(Vs, M), [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat=mat)
    return L


_SLAB = {}


def _ramp(mb, x0, x1, ya, yb, za, zb, mat, M=None, cell=0.034, deep=0.115):
    """The carved face of a 御路 from its top edge (ya, za) down to its foot (yb, zb): tex.yulu_texture in stone.  Its raised border lies in the
    plane of the slab, the ground of the carving sunk behind it, the dragons a little proud of it.  UV: the third of the texture that fits its shape;
    every other slab is the mirror of the last (u + 4), and those that fall to the north are marked as well (u + 2): mats.m_yulu."""
    run = math.hypot(yb - ya, zb - za)
    nx, ny = max(8, int(round((x1 - x0) / cell))), max(8, int(round(run / cell)))
    k = _SLAB['k'] = _SLAB.get('k', -1) + 1                                          # (the five dragons and the pair by turns down a stair of three flights)
    turned = k % 4 in (2, 3)
    part = 0 if run / (x1 - x0) > 1.45 else 2 - k % 2
    key = (part, nx, ny)
    if key not in _SLAB:
        with Image.open(mats.T('yulu_hgt.png')) as im:
            w = im.width // 3
            red = im.split()[0].crop((part * w, 0, (part + 1) * w, im.height)).resize((nx, ny), Image.BOX)
        R = np.asarray(red, float) / 255.0
        # (from the middles of the cells to their corners, the rim kept flat)
        R = np.pad(R, 1, mode='edge')
        R = 0.25 * (R[1:, 1:] + R[:-1, 1:] + R[1:, :-1] + R[:-1, :-1])
        R[[0, -1], :] = R[:, [0, -1]] = 0.62
        _SLAB[key] = R
    R = _SLAB[key]
    if turned:
        R = R[:, ::-1]
    s, u = np.meshgrid(np.linspace(0, 1, ny + 1), np.linspace(0, 1, nx + 1), indexing='ij')
    nrm = np.array([0.0, (za - zb) / run * (1 if yb > ya else -1), abs(yb - ya) / run])
    P = np.stack([x0 + (x1 - x0) * u, ya + (yb - ya) * s, za + (zb - za) * s], -1) + (R - 0.62)[..., None] * deep * nrm
    grid(mb, P if M is None else xform(P.reshape(-1, 3), M).reshape(P.shape), mat=mat, UV=np.stack([(part + (1 - u if turned else u)) / 3 + (2.0 if yb > ya else 0.0) + (4.0 if turned else 0.0), 1 - s], -1), smooth=True, flip=yb < ya)


def flight(mb, sb, cx, y_top, z0, z1, width, direction=-1, run=0.32, rise=0.15, yulu=0.0, lane=None, **k):
    """A flight of steps and the snow that lies on it: stairs() into mb, tread_snow() into sb."""
    stairs(mb, cx, y_top, z0, z1, width, run_per_step=run, rise=rise, direction=direction, yulu=yulu, **k)
    tread_snow(sb, cx, y_top, z0, z1, width, run=run, rise=rise, direction=direction, yulu=yulu, lane=lane,
               seed=int(abs(cx * 13.7 + y_top * 3.1)) % 9000 + (5 if direction > 0 else 0))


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


def _rail_piece(kind, s, snow_mat):
    key = ('piece', kind, round(s, 2), snow_mat)
    if key not in _protos:
        fn = _carved_post if kind == 'post' else _carved_panel
        _protos[key] = fn(s, snow_mat is not None, 0 if snow_mat is None else snow_mat)
    return _protos[key]


def _rail_post(mb, x, y, z, s, snow_mat=None):
    mb.extend(_rail_piece('post', s, snow_mat), T(x, y, z))


def stair_rail(mb, x, pts, mat=0, spacing=1.45, s=1.0, first_post=False, drum=True, snow_mat=None, last_post=True):
    """Balustrade along a stair's 垂带 and its landings, at constant x.  pts = [(y, z), ...]
    are base points from the top down; spans between them are split at ~spacing with 望柱
    posts, the 栏板 panels are sheared to the pitch (posts and 净瓶 stay vertical), and the
    foot ends in a 抱鼓石 drum stone.  The first point is normally the end post of the deck
    railing and is not repeated; last_post=False: nor is the last one (two posts in one place shut the light out of each other's sides)."""
    P = [np.array(p, float) for p in pts]
    if first_post:
        _rail_post(mb, x, P[0][0], P[0][1], s, snow_mat)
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
            # the level panel, laid along the pitch: its length runs down the slope, uprights stay upright
            M = Matrix(((0.0, -sg, 0.0, x), (pb - pa, 0.0, 0.0, (pa + pb) / 2), (qb - qa, 0.0, 1.0, (qa + qb) / 2), (0.0, 0.0, 0.0, 1.0)))
            mb.extend(_rail_piece('panel', s, snow_mat), M)
            if last_post or j < k - 1 or b is not P[-1]:
                _rail_post(mb, x, yb, zb, s, snow_mat)
    if drum:
        # 抱鼓石: slab with a drum and a small scroll beyond the foot post
        y_e, z_e = P[-1]
        dirn = 1.0 if P[-1][0] > P[-2][0] else -1.0
        boxz(mb, x - 0.08 * s, min(y_e, y_e + dirn * 0.8 * s), z_e, x + 0.08 * s, max(y_e, y_e + dirn * 0.8 * s), z_e + 0.42 * s, mat=mat)
        for (dy, dz, rr) in ((0.42, 0.66, 0.34), (0.86, 0.24, 0.14)):
            cyl(mb, (0, 0, 0), rr * s, 0.2 * s, n=18, mat=mat,
                M=Matrix.Translation((x - 0.1 * s, y_e + dirn * dy * s, z_e + dz * s)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))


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


def gate_tunnel(mb, cx, w, hs, hy, b, h, mat, M=None, square_front=False, door_at=None, mat_door=None, mat_face=None, blind=False, mat_dado=None):
    """Tunnel through a battered 墩台 (faces at y = ±(hy + b(1 - z/h))).  square_front: the front
    (-y) part is square-headed back to the door plane, the rest arched (外方内圆).  door_at: the
    door plane as a fraction of the depth from the front; closed vermilion leaves with gilt studs.
    mat_dado: courses of dressed stone along the foot of its walls."""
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
        tube(arch, yd, yd + 1.0 if blind else None)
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
    if mat_dado is not None:
        ye = yd + 1.0 if blind else hy + b - 0.12
        for sx in (-1, 1):
            for z0, z1, p in ((0.0, 0.34, 0.13), (0.34, 0.98, 0.075), (0.98, 1.12, 0.12)):
                xa, xb = sorted((cx + sx * (r - p), cx + sx * (r + 0.03)))
                boxz(mb, xa, -hy - b + 0.12, z0, xb, ye, z1, mat=mat_dado, M=M)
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


def _base_course(mb, hx, hy, b, arches, mat, M, sides=(-1, 1)):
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
            for (a, c) in segs(-hx - b - pmax, hx + b + pmax, holes if sy in sides else []):
                ya, yb = (yf - 0.05, yf + p) if sy > 0 else (yf - p, yf + 0.05)
                boxz(mb, a, ya, z0, c, yb, z1, mat=mat, M=M)
    for sx in (-1, 1):
        xf = sx * (hx + b)
        for (z0, z1, p) in BASE_PROF:
            xa, xb = (xf - 0.05, xf + p) if sx > 0 else (xf - p, xf + 0.05)
            boxz(mb, xa, -hy - b - pmax, z0, xb, hy + b + pmax, z1, mat=mat, M=M)


def gate_platform(mb, hx, hy, h, arches, mat_wall, mat_tunnel, mat_top, batter=0.5, M=None, cap_mat=None, parapet=True, mat_cap=None,
                  square_front=False, door_at=None, mat_door=None, mat_base=None, mat_snow=None, blind=False, mat_vault=None):
    """Rectangular 墩台 centred at origin (|x|<=hx, |y|<=hy, 0..h) with arched tunnels through y.
    mat_base: stone base course round the foot; mat_snow: tonight's snow cushioned on the coping.
    blind: the passages turn a corner inside (the 掖門 of the 午門): there are openings, with shut doors, in the front only.
    mat_vault: the lining of the passages, if not as the cornice (mat_tunnel)."""
    b = batter
    k0 = len(mb.V)
    if mat_base is not None:
        _base_course(mb, hx, hy, b, arches, mat_base, M, sides=(-1,) if blind else (-1, 1))
    face_with_arches(mb, -hx - b, hx + b, -hy, 0, h, arches, mat_wall, outward=-1, batter=b, M=M, square=square_front)
    face_with_arches(mb, -hx - b, hx + b, hy, 0, h, [] if blind else arches, mat_wall, outward=1, batter=b, M=M)
    # side faces (battered)
    for sx in (-1, 1):
        V = np.array([(sx * (hx + b), -hy - b, 0), (sx * (hx + b), hy + b, 0), (sx * hx, hy, h), (sx * hx, -hy, h)], float)
        F = [(0, 1, 2, 3)] if sx > 0 else [(3, 2, 1, 0)]
        mb.add(V if M is None else xform(V, M), F, UV=[(V[i][1], V[i][2]) for i in F[0]], mat=mat_wall)
    # top
    V = np.array([(-hx, -hy, h), (hx, -hy, h), (hx, hy, h), (-hx, hy, h)], float)
    mb.add(V if M is None else xform(V, M), [(0, 1, 2, 3)], mat=mat_top)
    for (cx, w, hs) in arches:
        gate_tunnel(mb, cx, w, hs, hy, b, h, mat_tunnel if mat_vault is None else mat_vault, M=M, square_front=square_front, door_at=door_at,
                    mat_door=mat_door, mat_face=mat_wall, blind=blind, mat_dado=mat_base)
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
