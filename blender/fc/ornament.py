"""Glazed roof ornaments sculpted in relief: the 正吻 that bites each end of the main ridge, the
合角吻 at the corners of a lower roof, the 垂獸 on the hips and the file of small beasts behind the
immortal on his phoenix.

Each is drawn as an outline in the plane of its ridge and modelled on both faces: a rounded body
plus eyes, brows, lips, scales, claws and curls laid on it as raised lines.  The real pieces are
press-moulded tiles made just this way, thin across the ridge and rich on the flanks.

Local axes: x along the ridge, z up, both in units of the ornament's height; y across the ridge.
Use wen(), beast(), and place()."""
import math
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt
from .core import T, grid, sweep, xform

_CACHE = {}
_SP = [0.016]                  # point spacing of the relief being modelled: finer lines are widened to it


# ───────────────────────────────────────────────────────── drawing
def _curve(P, n=5, closed=True):
    """Catmull-Rom through P; a point given twice makes a corner."""
    P = np.asarray(P, float)
    m = len(P)
    out = []
    for i in range(m if closed else m - 1):
        a, b, c, d = (P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]) if closed else (P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, m - 1)])
        if np.hypot(*(c - b)) < 1e-6:
            continue
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        m1, m2 = 0.5 * (c - a), 0.5 * (d - b)
        h = (2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m1 + (-2 * t ** 3 + 3 * t ** 2) * c + (t ** 3 - t ** 2) * m2
        out.append(h)
    Q = np.concatenate(out)
    return Q if closed else np.vstack([Q, P[-1]])


def _dist(X, Q, closed=True):
    """Distance from points X (n,2) to the polyline Q."""
    A = Q if closed else Q[:-1]
    B = np.roll(Q, -1, 0) if closed else Q[1:]
    D = B - A
    L2 = np.maximum((D * D).sum(1), 1e-12)
    best = np.full(len(X), 1e9)
    for a, d, l2 in zip(A, D, L2):
        t = np.clip(((X - a) @ d) / l2, 0, 1)
        q = X - a - t[:, None] * d
        best = np.minimum(best, (q * q).sum(1))
    return np.sqrt(best)


def _inside(X, Q):
    x, y = X[:, 0], X[:, 1]
    c = np.zeros(len(X), bool)
    for (x0, y0), (x1, y1) in zip(Q, np.roll(Q, -1, 0)):
        if y0 == y1:
            continue
        hit = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        c ^= hit
    return c


def _resample(Q, sp):
    """Points along the closed outline about `sp` apart, keeping its corners."""
    keep = [Q[0]]
    acc = 0.0
    for a, b, c in zip(Q[:-1], Q[1:], np.roll(Q, -2, 0)[:-1]):
        acc += np.hypot(*(b - a))
        u, v = b - a, c - b
        turn = abs(math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v)))
        if acc >= sp or (turn > 0.5 and acc > 0.3 * sp):
            keep.append(b)
            acc = 0.0
    if np.hypot(*(keep[-1] - keep[0])) < 0.4 * sp:
        keep.pop()
    return np.array(keep)


# raised detail: each returns heights at X
def line(P, w, amp, closed=False, wave=0.0, k=0.0):
    """A raised cord along P (width w each side); wave/k scallop it."""
    Q = _curve(P, 6, closed)

    def f(X):
        w_ = max(w, 0.75 * _SP[0])
        h = np.exp(-(_dist(X, Q, closed) / w_) ** 2) * amp * (w / w_) ** 0.5
        if wave:
            h *= 1 + wave * np.sin(k * (X[:, 0] + 0.7 * X[:, 1]))
        return h
    return f


def ball(c, r, amp, flat=0.0):
    def f(X):
        d = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1]) / r
        return amp * np.sqrt(np.clip(1 - d * d, 0, None)) if not flat else amp * np.clip((1 - d) / flat, 0, 1)
    return f


def curl(c, r, amp, w, turns=1.6, start=0.0, hand=1.0):
    """A spiral lock of hair, or the coil of a tail."""
    t = np.linspace(0.0, 1.0, int(18 * turns) + 2)
    a = start + hand * 2 * math.pi * turns * t
    q = r * (0.1 + 0.9 * t)
    Q = np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a)]

    def f(X):
        w_ = max(w, 0.75 * _SP[0])
        return np.exp(-(_dist(X, Q, False) / w_) ** 2) * amp * (w / w_)
    return f


def scales(box, sx, sz, amp, skew=0.0):
    x0, z0, x1, z1 = box

    def f(X):
        if sx < 2.6 * _SP[0]:
            return np.zeros(len(X))
        x, z = X[:, 0] + skew * X[:, 1], X[:, 1]
        v = z / sz
        row = np.floor(v)
        u = x / sx + 0.5 * np.mod(row, 2)
        fx, fz = u - np.floor(u) - 0.5, v - row
        s = np.sqrt((fx * 1.1) ** 2 + (1 - fz) ** 2 * 0.55)
        in_ = np.clip(np.minimum.reduce([x - x0, x1 - x, z - z0, z1 - z]) / 0.04, 0, 1)
        return amp * np.clip((0.62 - s) / 0.16, 0, 1) * in_
    return f


# ───────────────────────────────────────────────────────── modelling
def relief(outline, detail, sp, T, rho, edge=0.03, top=None):
    """Mesh of a two-faced relief: returns (V (n,3), F (m,3) int array)."""
    _SP[0] = sp
    Q = _curve(outline, 6)
    if np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]) < 0:
        Q = Q[::-1]                                         # counter-clockwise in (x, z)
    B = _resample(Q, sp)
    (x0, z0), (x1, z1) = B.min(0), B.max(0)
    nx, nz = int((x1 - x0) / sp) + 2, int((z1 - z0) / (sp * 0.87)) + 2
    gx, gz = np.meshgrid(x0 + (np.arange(nx) + 0.0) * sp, z0 + (np.arange(nz) + 0.5) * sp * 0.87)
    gx = gx + 0.5 * sp * (np.arange(nz)[:, None] % 2)
    G = np.c_[gx.ravel(), gz.ravel()]
    G = G[_inside(G, B)]
    G = G[_dist(G, B) > 0.55 * sp]
    P2 = np.vstack([B, G])
    nb = len(B)
    vs, _, fs, ov, _, _ = delaunay_2d_cdt([Vector(p) for p in P2], [], [list(range(nb))], 1, 1e-7)
    # (keep our own numbering: every output vertex comes from one of ours)
    back = np.array([o[0] if o else -1 for o in ov])
    F = np.array([[back[i] for i in f] for f in fs if len(f) == 3 and all(back[i] >= 0 for i in f)], np.int64)
    a = P2[F[:, 1]] - P2[F[:, 0]]
    c = P2[F[:, 2]] - P2[F[:, 0]]
    flip = a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0] < 0
    F[flip] = F[flip][:, ::-1]
    d = _dist(P2, B)
    d[:nb] = 0.0
    Tz = T if top is None else T + (top - T) * np.clip(P2[:, 1] / max(z1, 1e-6), 0, 1) ** 1.5
    t = edge + (Tz - edge) * np.sqrt(np.clip(1 - (1 - np.clip(d / rho, 0, 1)) ** 2, 0, 1))
    r = np.zeros(len(P2))
    for f in detail:
        h = f(P2)
        r = r + h
    t = np.maximum(t + r * np.clip(d / (1.2 * sp), 0, 1), 0.3 * edge)
    n = len(P2)
    V = np.vstack([np.c_[P2[:, 0], -t, P2[:, 1]], np.c_[P2[:, 0], t, P2[:, 1]]])
    i = np.arange(nb)
    j = (i + 1) % nb
    side = np.vstack([np.c_[i, i + n, j + n], np.c_[i, j + n, j]])
    # (seen from -y the outline runs counter-clockwise, so the near face keeps its order)
    Fa = np.vstack([F, F[:, ::-1] + n, side[:, ::-1]])
    # outward check on the rim: its normal must point away from the outline
    e = B[j] - B[i]
    out = np.c_[e[:, 1], np.zeros(nb), -e[:, 0]]
    q = Fa[-2 * nb:][:nb]
    nrm = np.cross(V[q[:, 1]] - V[q[:, 0]], V[q[:, 2]] - V[q[:, 0]])
    if (nrm * out).sum() < 0:
        Fa[-2 * nb:] = Fa[-2 * nb:][:, ::-1]
    return V, Fa


def _ellipsoid(c, r, n=10):
    th = np.linspace(0, math.pi, n // 2 + 2)[1:-1]
    ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
    V = [(0, 0, 1)] + [(math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)) for a in th for b in ph] + [(0, 0, -1)]
    F = []
    for k in range(n):
        F.append((0, 1 + k, 1 + (k + 1) % n))
        for i in range(len(th) - 1):
            a, b = 1 + i * n + k, 1 + i * n + (k + 1) % n
            F += [(a, a + n, b + n), (a, b + n, b)]
        a, b = 1 + (len(th) - 1) * n + k, 1 + (len(th) - 1) * n + (k + 1) % n
        F.append((a, len(V) - 1, b))
    return np.array(V) * np.array(r) + np.array(c), np.array(F, np.int64)


def _join(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.vstack(V), np.vstack(F)


def wen(sp=0.016):
    """正吻, one unit tall to the coil of its tail; x > 0 is outward, the mouth on the inner side
    closes on the ridge (which stands 0.38 high in it)."""
    key = ('wen', sp)
    if key in _CACHE:
        return _CACHE[key]
    O = [(0.34, 0.0), (0.34, 0.0), (0.355, 0.10), (0.345, 0.22), (0.35, 0.34), (0.335, 0.46), (0.345, 0.56), (0.325, 0.645), (0.325, 0.645),
         (0.375, 0.70), (0.43, 0.77), (0.445, 0.86), (0.41, 0.95), (0.335, 1.01), (0.235, 1.02), (0.15, 0.985),
         (0.085, 0.92), (0.05, 0.85), (0.05, 0.85), (0.02, 0.83), (0.0, 0.765), (0.0, 0.765), (-0.035, 0.765), (-0.065, 0.70), (-0.065, 0.70),
         (-0.115, 0.715), (-0.14, 0.655), (-0.14, 0.655), (-0.195, 0.675), (-0.225, 0.615), (-0.225, 0.615), (-0.285, 0.63), (-0.325, 0.58),
         (-0.385, 0.565), (-0.43, 0.555), (-0.485, 0.525), (-0.505, 0.465), (-0.485, 0.41), (-0.44, 0.39), (-0.44, 0.39),
         (-0.41, 0.385), (-0.41, 0.385), (-0.392, 0.315), (-0.392, 0.315), (-0.365, 0.375), (-0.365, 0.375), (-0.31, 0.365), (-0.31, 0.365),
         (-0.298, 0.32), (-0.298, 0.32), (-0.275, 0.36), (-0.275, 0.36), (-0.225, 0.34), (-0.19, 0.28), (-0.182, 0.21), (-0.205, 0.16),
         (-0.255, 0.15), (-0.255, 0.15), (-0.27, 0.195), (-0.27, 0.195), (-0.29, 0.15), (-0.29, 0.15), (-0.355, 0.15), (-0.355, 0.15),
         (-0.375, 0.215), (-0.375, 0.215), (-0.40, 0.15), (-0.40, 0.15), (-0.455, 0.14), (-0.475, 0.085), (-0.44, 0.03), (-0.42, 0.0), (-0.42, 0.0)]
    D = [ball((-0.262, 0.475), 0.044, 0.055), line([(-0.262 + 0.06 * math.cos(a), 0.475 + 0.06 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 10)[:-1]], 0.012, 0.02, True),
         line([(-0.365, 0.495), (-0.325, 0.55), (-0.25, 0.572), (-0.17, 0.55), (-0.12, 0.5)], 0.024, 0.05, wave=0.35, k=95),
         ball((-0.445, 0.47), 0.05, 0.045), ball((-0.462, 0.452), 0.017, -0.04),
         line([(-0.36, 0.45), (-0.41, 0.435), (-0.44, 0.42)], 0.012, -0.018),
         line([(-0.475, 0.408), (-0.39, 0.402), (-0.3, 0.385), (-0.22, 0.362), (-0.158, 0.29), (-0.15, 0.2)], 0.018, 0.034),
         line([(-0.15, 0.2), (-0.2, 0.125), (-0.3, 0.115), (-0.45, 0.115)], 0.018, 0.034),
         ball((-0.09, 0.34), 0.085, 0.035),
         # beard and mane in tight locks behind the jaw
         curl((-0.055, 0.455), 0.052, 0.035, 0.013, 1.5, 2.4), curl((-0.075, 0.215), 0.05, 0.035, 0.013, 1.5, 0.6, -1), curl((-0.115, 0.075), 0.045, 0.032, 0.012, 1.4, 1.2, -1),
         curl((-0.265, 0.06), 0.032, 0.026, 0.011, 1.3, 0.3), curl((-0.36, 0.06), 0.032, 0.026, 0.011, 1.3, 0.3),
         line([(-0.17, 0.60), (-0.08, 0.63), (0.01, 0.60), (0.05, 0.655), (0.03, 0.71)], 0.02, 0.04),          # horn
         line([(-0.03, 0.56), (0.03, 0.55), (0.07, 0.59)], 0.013, 0.026),
         # the small dragon climbing the flank (仔龍)
         line([(0.015, 0.36), (0.06, 0.43), (0.12, 0.425), (0.165, 0.35), (0.225, 0.325), (0.283, 0.375), (0.275, 0.46), (0.205, 0.505), (0.13, 0.525), (0.115, 0.6), (0.165, 0.645)],
              0.02, 0.05, wave=0.18, k=160),
         ball((0.195, 0.655), 0.036, 0.055), line([(0.16, 0.68), (0.12, 0.705)], 0.01, 0.03), line([(0.225, 0.325), (0.2, 0.265), (0.235, 0.25)], 0.012, 0.03),
         line([(0.13, 0.525), (0.065, 0.51), (0.05, 0.48)], 0.012, 0.03),
         # fore leg and claws gripping the base
         line([(0.13, 0.235), (0.05, 0.205), (0.0, 0.125)], 0.036, 0.042), line([(0.0, 0.12), (-0.05, 0.05)], 0.013, 0.04),
         line([(0.005, 0.115), (-0.005, 0.04)], 0.013, 0.04), line([(0.015, 0.12), (0.045, 0.045)], 0.013, 0.04),
         scales((0.02, 0.24, 0.34, 0.62), 0.052, 0.042, 0.013), scales((0.06, 0.6, 0.2, 0.86), 0.05, 0.042, 0.012),
         # the tail rolled outward, its fin rayed
         curl((0.292, 0.858), 0.145, 0.04, 0.017, 2.1, 2.7, -1),
         line([(0.105, 0.90), (0.075, 0.80), (0.05, 0.73)], 0.01, 0.024), line([(0.14, 0.93), (0.115, 0.82), (0.09, 0.72)], 0.01, 0.024),
         line([(-0.42, 0.012), (0.34, 0.012)], 0.012, 0.022),
         curl((0.12, 0.085), 0.036, 0.026, 0.011, 1.3, 0.0), curl((0.215, 0.085), 0.036, 0.026, 0.011, 1.3, 0.0), curl((0.3, 0.085), 0.03, 0.024, 0.011, 1.2, 0.0)]
    parts = [relief(O, D, sp, 0.15, 0.085, 0.045, top=0.095)]
    # sword hilt (劍把) driven in behind the tail: a fan of cloud heads on a short grip
    H = [(0.17, 0.98), (0.17, 0.98), (0.168, 1.055), (0.135, 1.095), (0.112, 1.155), (0.135, 1.205), (0.165, 1.2), (0.185, 1.24), (0.225, 1.245), (0.25, 1.21), (0.285, 1.2),
         (0.3, 1.15), (0.27, 1.095), (0.24, 1.055), (0.238, 0.98), (0.238, 0.98)]
    parts.append(relief(H, [line([(0.204, 1.06), (0.204, 1.2)], 0.01, 0.014), line([(0.19, 1.07), (0.15, 1.15)], 0.01, 0.014), line([(0.22, 1.07), (0.26, 1.15)], 0.01, 0.014),
                            line([(0.165, 1.05), (0.245, 1.05)], 0.012, 0.02)], sp * 1.2, 0.05, 0.04, 0.025))
    # 背獸: a little horned head looking out from the back
    for c, r in (((0.385, 0.0, 0.42), (0.075, 0.075, 0.07)), ((0.452, 0.0, 0.405), (0.045, 0.05, 0.036)), ((0.37, -0.05, 0.49), (0.022, 0.02, 0.05)), ((0.37, 0.05, 0.49), (0.022, 0.02, 0.05)),
                 ((0.425, -0.045, 0.45), (0.018, 0.016, 0.018)), ((0.425, 0.045, 0.45), (0.018, 0.016, 0.018))):
        parts.append(_ellipsoid(c, r, 10))
    _CACHE[key] = _join(parts)
    return _CACHE[key]


# the little beasts, seated, facing +x, one unit tall (heads higher by their horns)
_BODY = [(-0.40, 0.0), (-0.40, 0.0), (-0.47, 0.12), (-0.46, 0.30), (-0.37, 0.45), (-0.24, 0.58)]
_CHEST = [(0.15, 0.58), (0.21, 0.46), (0.22, 0.30), (0.23, 0.13), (0.34, 0.07), (0.34, 0.0), (0.34, 0.0)]
_TAIL = [(-0.46, 0.22), (-0.58, 0.34), (-0.57, 0.52), (-0.48, 0.66), (-0.48, 0.66), (-0.47, 0.5), (-0.41, 0.42)]
_LEGS = [line([(0.02, 0.0), (0.03, 0.2), (0.1, 0.34)], 0.03, -0.05), line([(-0.1, 0.0), (-0.06, 0.2), (-0.2, 0.36), (-0.36, 0.34)], 0.03, -0.035)]
_FACE = [ball((0.13, 0.86), 0.05, 0.05), line([(0.36, 0.78), (0.26, 0.77), (0.17, 0.72)], 0.022, -0.05)]
KINDS = {
    'dragon': (_BODY[:3] + _TAIL[1:] + [(-0.24, 0.58), (-0.17, 0.74), (-0.24, 0.92), (-0.33, 1.06), (-0.33, 1.06), (-0.2, 1.04), (-0.05, 0.96), (0.08, 1.0), (0.2, 0.95), (0.35, 0.9), (0.4, 0.82), (0.3, 0.77),
                                         (0.35, 0.7), (0.24, 0.65)] + _CHEST,
               _LEGS + _FACE + [curl((-0.08, 0.78), 0.08, 0.05, 0.025, 1.3), scales((-0.4, 0.2, 0.2, 0.6), 0.1, 0.09, 0.03)]),
    'phoenix': ([(-0.12, 0.0), (-0.12, 0.0), (-0.16, 0.16), (-0.34, 0.24), (-0.52, 0.44), (-0.62, 0.72), (-0.6, 0.98), (-0.6, 0.98), (-0.5, 0.82), (-0.42, 0.9), (-0.42, 0.9), (-0.36, 0.7), (-0.2, 0.62),
                 (-0.06, 0.72), (0.0, 0.9), (0.02, 1.08), (0.02, 1.08), (0.12, 1.02), (0.22, 0.97), (0.36, 0.86), (0.36, 0.86), (0.23, 0.84), (0.2, 0.7), (0.24, 0.52), (0.2, 0.34), (0.1, 0.22), (0.12, 0.05), (0.2, 0.0), (0.2, 0.0)],
                [ball((0.13, 0.93), 0.035, 0.04), line([(-0.28, 0.34), (-0.1, 0.42), (0.1, 0.42)], 0.03, 0.05), line([(-0.36, 0.44), (-0.14, 0.52), (0.08, 0.52)], 0.03, 0.05),
                 line([(-0.56, 0.8), (-0.46, 0.55), (-0.3, 0.4)], 0.02, 0.04)]),
    'lion': (_BODY[:3] + _TAIL[1:] + [(-0.27, 0.58), (-0.27, 0.72), (-0.22, 0.88), (-0.12, 1.0), (0.02, 1.04), (0.16, 1.0), (0.28, 0.94), (0.37, 0.86), (0.37, 0.77), (0.27, 0.74), (0.31, 0.66), (0.2, 0.62)] + _CHEST,
             _LEGS + _FACE + [curl((-0.1, 0.9), 0.07, 0.06, 0.025, 1.2), curl((-0.17, 0.74), 0.07, 0.06, 0.025, 1.2), curl((-0.04, 0.72), 0.07, 0.06, 0.025, 1.2), curl((0.03, 0.96), 0.05, 0.05, 0.022, 1.1)]),
    'horse': (_BODY[:3] + [(-0.56, 0.2), (-0.62, 0.36), (-0.54, 0.44), (-0.44, 0.38), (-0.34, 0.47), (-0.2, 0.58), (-0.16, 0.76), (-0.1, 0.94), (0.0, 1.06), (0.04, 1.13), (0.04, 1.13), (0.1, 1.02), (0.22, 0.92),
                           (0.38, 0.8), (0.4, 0.7), (0.3, 0.68), (0.18, 0.74), (0.12, 0.66)] + _CHEST,
              _LEGS + [ball((0.12, 0.92), 0.04, 0.045), line([(-0.14, 0.62), (-0.06, 0.84), (0.02, 1.0)], 0.035, 0.05, wave=0.5, k=60),
                       line([(0.1, 0.4), (-0.1, 0.5), (-0.34, 0.5)], 0.03, 0.055), line([(0.08, 0.32), (-0.12, 0.4), (-0.34, 0.42)], 0.03, 0.055)]),
    'unicorn': (_BODY[:3] + _TAIL[1:] + [(-0.25, 0.58), (-0.2, 0.76), (-0.12, 0.92), (0.0, 1.0), (0.06, 1.0), (0.06, 1.0), (0.16, 1.24), (0.16, 1.24), (0.16, 0.99), (0.28, 0.93), (0.38, 0.84), (0.38, 0.76), (0.28, 0.73), (0.31, 0.66), (0.2, 0.62)] + _CHEST,
                _LEGS + _FACE + [curl((-0.1, 0.78), 0.08, 0.05, 0.025, 1.3), scales((-0.4, 0.2, 0.2, 0.55), 0.1, 0.09, 0.03)]),
    'fish': (_BODY[:3] + [(-0.6, 0.3), (-0.72, 0.52), (-0.7, 0.74), (-0.7, 0.74), (-0.58, 0.62), (-0.5, 0.74), (-0.5, 0.74), (-0.46, 0.52), (-0.3, 0.54), (-0.2, 0.7), (-0.16, 0.86), (-0.04, 1.0), (0.12, 1.0), (0.28, 0.93), (0.4, 0.86),
                          (0.42, 0.78), (0.3, 0.75), (0.34, 0.68), (0.2, 0.62)] + _CHEST,
             _FACE + _LEGS[:1] + [scales((-0.5, 0.05, 0.2, 0.7), 0.1, 0.085, 0.04), line([(-0.64, 0.6), (-0.55, 0.4)], 0.02, 0.04)]),
    'bull': (_BODY[:3] + _TAIL[1:] + [(-0.24, 0.58), (-0.17, 0.76), (-0.12, 0.92), (-0.26, 1.02), (-0.26, 1.16), (-0.26, 1.16), (-0.14, 1.07), (0.02, 1.02), (0.16, 0.98), (0.3, 0.9), (0.4, 0.8), (0.38, 0.72), (0.26, 0.7), (0.18, 0.62)] + _CHEST,
             _LEGS + _FACE + [scales((-0.4, 0.2, 0.2, 0.6), 0.1, 0.09, 0.03)]),
}
ORDER = ('dragon', 'phoenix', 'lion', 'horse', 'horse', 'lion', 'fish', 'unicorn', 'bull')        # from the eave inward
_BIG = ([(-0.55, 0.0), (-0.55, 0.0), (-0.6, 0.16), (-0.52, 0.28), (-0.52, 0.28), (-0.68, 0.36), (-0.66, 0.5), (-0.52, 0.52), (-0.52, 0.52), (-0.7, 0.66), (-0.64, 0.8), (-0.48, 0.74), (-0.48, 0.74),
         (-0.58, 0.96), (-0.66, 1.16), (-0.66, 1.16), (-0.46, 1.12), (-0.28, 0.98), (-0.1, 0.96), (0.06, 1.02), (0.2, 0.96), (0.34, 0.86), (0.52, 0.86), (0.66, 0.8), (0.72, 0.7), (0.64, 0.6), (0.64, 0.6),
         (0.54, 0.6), (0.54, 0.6), (0.52, 0.48), (0.52, 0.48), (0.46, 0.58), (0.34, 0.54), (0.3, 0.46), (0.38, 0.42), (0.52, 0.42), (0.58, 0.34), (0.48, 0.24), (0.34, 0.2), (0.42, 0.1), (0.46, 0.0), (0.46, 0.0)],
        [ball((0.14, 0.76), 0.085, 0.09), line([(-0.02, 0.82), (0.1, 0.92), (0.26, 0.86), (0.34, 0.78)], 0.05, 0.08, wave=0.3, k=40), ball((0.58, 0.74), 0.09, 0.07), ball((0.62, 0.7), 0.035, -0.06),
         line([(0.64, 0.62), (0.46, 0.62), (0.3, 0.55), (0.24, 0.45), (0.34, 0.37), (0.54, 0.38)], 0.035, 0.05), curl((-0.1, 0.58), 0.13, 0.07, 0.035, 1.4, 2.0), curl((-0.12, 0.3), 0.12, 0.07, 0.035, 1.4, 1.0, -1),
         line([(-0.3, 0.92), (-0.46, 0.98), (-0.6, 1.1)], 0.04, 0.06), line([(-0.62, 0.42), (-0.44, 0.4), (-0.3, 0.44)], 0.03, 0.05), line([(-0.62, 0.72), (-0.44, 0.62), (-0.3, 0.62)], 0.03, 0.05),
         curl((0.14, 0.16), 0.1, 0.06, 0.03, 1.3)])
_RIDER = ([(-0.18, 0.0), (-0.18, 0.0), (-0.2, 0.12), (-0.36, 0.2), (-0.52, 0.34), (-0.6, 0.56), (-0.54, 0.74), (-0.54, 0.74), (-0.42, 0.6), (-0.36, 0.7), (-0.36, 0.7), (-0.28, 0.54), (-0.2, 0.62), (-0.2, 0.84), (-0.15, 0.98),
           (-0.17, 1.12), (-0.12, 1.24), (-0.06, 1.36), (-0.06, 1.36), (0.02, 1.24), (0.05, 1.12), (0.03, 1.0), (0.12, 0.92), (0.2, 0.76), (0.18, 0.6), (0.3, 0.62), (0.36, 0.76), (0.4, 0.86), (0.4, 0.86), (0.48, 0.78), (0.6, 0.7), (0.6, 0.7),
           (0.48, 0.66), (0.44, 0.48), (0.36, 0.3), (0.22, 0.18), (0.22, 0.04), (0.3, 0.0), (0.3, 0.0)],
          [ball((-0.06, 1.1), 0.08, 0.05), line([(-0.16, 0.9), (0.0, 0.8), (0.14, 0.74)], 0.035, 0.05), line([(-0.12, 0.66), (0.0, 0.5), (0.08, 0.34)], 0.03, -0.04), line([(-0.4, 0.44), (-0.2, 0.36), (0.1, 0.3)], 0.03, 0.05),
           ball((0.44, 0.76), 0.03, 0.03)])


def beast(kind, sp=0.075):
    """A seated ridge beast ('dragon' ... 'bull'), the 'big' 垂獸 or the 'rider', facing +x."""
    key = (kind, sp)
    if key not in _CACHE:
        O, D = _BIG if kind == 'big' else _RIDER if kind == 'rider' else KINDS[kind]
        T = {'big': 0.26, 'rider': 0.17}.get(kind, 0.2)
        _CACHE[key] = relief(O, D, sp, T, 0.17, 0.06)
    return _CACHE[key]


def place(mb, O, pos, ax, H, mat, M=None, thick=1.0, joints=False):
    """Add ornament O = (V, F) to mesh builder mb: base at pos, local x along the horizontal unit
    vector ax, H metres tall."""
    V, F = O
    ax = np.array([ax[0], ax[1], 0.0]) / max(math.hypot(ax[0], ax[1]), 1e-9)
    ay = np.array([-ax[1], ax[0], 0.0])
    W = np.asarray(pos, float) + H * (V[:, :1] * ax + thick * V[:, 1:2] * ay + V[:, 2:] * np.array([0, 0, 1.0]))
    # the glaze shows a mortar joint every 0.72 m of v: big ornaments are built of stacked pieces
    uv = np.zeros((F.size, 2), np.float32)
    if joints:
        uv[:, 1] = (H * V[F.ravel(), 2]).astype(np.float32)
    mb.add(W if M is None else xform(W, M), F.astype(np.int32), UV=uv, mat=mat, smooth=True)


# ─────────────────────────────────────────────────────────── glazed tile flowers
def _blade(mb, M, L, W, rise, cup, mat, tip=0.75, nu=6, nv=5, wave=0.0):
    """One petal or leaf in relief: from its foot at the origin along +x, face up +z.  rise: how high it stands at its highest; cup: its edges
    bent up (> 0) or down; tip: the smaller, the more pointed; wave: a crimped edge."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij')
    w = W * np.sin(math.pi * (0.1 + 0.9 * u) ** 0.85) ** tip
    w[-1] = 0.0 if tip > 0.9 else W * 0.18
    P = np.stack([L * u * (1 - 0.05 * v ** 2), w * v, rise * np.sin(math.pi * (0.12 + 0.72 * u)) + cup * W * v ** 2 * u + wave * W * np.sin(5 * v + 4 * u) * np.abs(v)], -1)
    grid(mb, xform(P.reshape(-1, 3), M).reshape(P.shape), mat=mat, smooth=True)


def peony(mb, M, R, mat, heart, r):
    """A glazed peony, face up +z, R across the half: three rings of petals, each standing higher and more upright than the last."""
    turn = r.uniform(0, 6.28)
    for k, (n, L, W, z, up, cup) in enumerate(((8, 1.0, 0.44, 0.02, 0.2, 0.25), (7, 0.74, 0.36, 0.16, 0.3, 0.5), (5, 0.47, 0.28, 0.32, 0.36, 0.8))):
        for i in range(n):
            a = turn + 0.4 * k + 2 * math.pi * (i + r.uniform(-0.12, 0.12)) / n
            q = r.uniform(0.9, 1.1)
            _blade(mb, M @ T(0, 0, z * R, a) @ Matrix.Rotation(-0.1 - 0.16 * k, 4, 'Y'), L * R * q, W * R, up * R, cup, mat, tip=0.6, wave=0.09)
    from . import parts
    parts._ball(mb, (0, 0, 0.42 * R), (0.17 * R, 0.17 * R, 0.13 * R), mat=heart, n=10, m=6, M=M)


def spray(mb, M, w, h, mats_, r):
    """盒子: the flowers in the middle of a glazed screen wall - an oval bunch of peonies among their leaves, 2w across and 2h high, facing +z.
    mats_: (petals, hearts, leaves)."""
    pet, heart, leaf_ = mats_
    F = [(0.0, 0.03, 0.31), (-0.6, 0.36, 0.215), (0.61, 0.33, 0.225), (-0.57, -0.42, 0.22), (0.56, -0.44, 0.21), (0.02, 0.76, 0.165), (-0.03, -0.77, 0.17)]
    # stems wind from the foot of the bunch to every flower
    for i, (u, v, R) in enumerate(F):
        t = np.linspace(0, 1, 9)
        x = w * (u * t ** 1.3 + 0.16 * math.sin(2.1 * i) * np.sin(math.pi * t))
        y = h * (-0.98 + (v + 0.98) * t)
        sweep(mb, [(0.018 * math.cos(q), 0.018 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 7)[:-1]], np.stack([x, y, 0.02 + 0 * t], 1), up=(0, 0, 1), mat=leaf_, smooth=True, M=M)
    # leaves by threes, filling whatever the flowers leave of the oval
    put = [(w * u, h * v, 1.02 * R * h) for u, v, R in F]
    n = 0
    for _ in range(900):
        a, q = r.uniform(0, 2 * math.pi), math.sqrt(r.random()) * 0.97
        x, y = w * q * math.cos(a), h * q * math.sin(a)
        if any(math.hypot(x - x_, y - y_) < R_ + 0.05 * h for x_, y_, R_ in put):
            continue
        put.append((x, y, 0.082 * h))
        o = min(F, key=lambda f: (w * f[0] - x) ** 2 + (h * f[1] - y) ** 2)
        b = math.atan2(y - h * o[1], x - w * o[0]) + r.normal(0, 0.35)
        for da, k in ((0.0, 1.0), (0.75, 0.78), (-0.75, 0.78)):
            _blade(mb, M @ T(x, y, 0.012, b + da), 0.25 * h * k * r.uniform(0.85, 1.15), 0.062 * h * k, 0.05 * h, -0.2, leaf_, tip=1.0, nv=3)
        n += 1
        if n > 80:
            break
    for u, v, R in F:
        peony(mb, M @ T(w * u, h * v, 0.015), R * h, pet, heart, r)


def corner_spray(mb, M, s, mats_, r):
    """岔角: the same in a corner of the screen: a flower where the frame meets, its leaves running out along both sides (+x and +y)."""
    pet, heart, leaf_ = mats_
    for i in range(5):
        for along in (0, 1):
            q = s * (0.3 + 0.165 * i)
            x, y = (q, s * (0.13 - 0.018 * i)) if along == 0 else (s * (0.13 - 0.018 * i), q)
            for da in (-0.5, 0.35):
                _blade(mb, M @ T(x, y, 0.01, (0.0 if along == 0 else math.pi / 2) + da), s * (0.27 - 0.03 * i), s * 0.06, 0.035, -0.2, leaf_, tip=1.0, nv=3)
    peony(mb, M @ T(0.2 * s, 0.2 * s, 0.01), 0.23 * s, pet, heart, r)
