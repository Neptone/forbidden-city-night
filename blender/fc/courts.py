"""What lies about in the courts of the state's offices on the evening after a snowfall, as one sees it from the air (S01).

A plan of walls and halls with a clean white floor in every court is an architect's model of a town.  In a court that is used
somebody has swept a way from the gate to the hall and thrown the snow up on either side of it; there are heaps in the corners, a
cart with its shafts on the ground, firewood under its own load of snow, tall water jars by the doors, sheds along the walls, a
well under its little roof, a screen wall inside the gate, and before the military commissions a pair of flagpoles.

Everything goes into the one mesh of the offices (materials by the slots of yamen.build) and is made for being seen from
seventy metres and more."""
import math
import numpy as np
from .core import boxz, lathe, T
from . import mats
from .mats import new_mat, NB
from .city import S_WALL, S_ROOF, S_RIDGE, S_WOOD, S_PAVE, S_SNOW, _wall

S_SWEPT = 11


def m_swept_office(name):
    """A way swept through a court: worn brick and stone with frost on it, some snow trodden fast that the broom has left, ragged at its sides.
    Col.r = 1 in the middle, 0 at the edges."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n, f = b.noise(pos, 0.45, 4, 0.62), b.noise(pos, 2.6, 4, 0.65)
    e = b.sep(b.attr('Col'))[0]
    k = b.math('ADD', e, b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 0.75), b.math('MULTIPLY', b.math('SUBTRACT', f, 0.5), 0.55)))
    w = b.maprange(k, 0.3, 0.52, 0.0, 1.0, 'SMOOTHSTEP')
    left = b.maprange(b.noise(pos, 0.9, 5, 0.68), 0.56, 0.68, 0.0, 0.55)
    col = b.mixc(f, (0.115, 0.108, 0.098), (0.235, 0.225, 0.208))
    col = b.mixc(left, col, (0.5, 0.51, 0.53))
    b.out(b.principled(base=b.mixc(w, mats.SNOW['col'], col), rough=0.82))
    return m


mats.m_swept_office = m_swept_office


def _line(P, step=1.1):
    """A polyline gone over again at even steps.  Returns points and their sideways directions."""
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    k = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], k)
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    d = np.gradient(Q, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
    return Q, np.c_[-d[:, 1], d[:, 0]], t


def _wave(r, t, a, *lengths):
    """An uneven line: `a` high, made of waves of these lengths (m)."""
    return a * sum(np.sin(t * 2 * math.pi / (l * r.uniform(0.8, 1.25)) + r.uniform(0, 6.3)) for l in lengths) / math.sqrt(len(lengths))


def _bent(P, n=3):
    """The corners of a polyline cut off, and cut off again: the way of a cart."""
    P = np.asarray(P, float)
    for _ in range(n):
        P = np.concatenate([P[:1], np.stack([0.75 * P[:-1] + 0.25 * P[1:], 0.25 * P[:-1] + 0.75 * P[1:]], 1).reshape(-1, 2), P[-1:]])
    return P


def swept(mb, r, P, hw, z=0.05, banks=(0.55, 0.3), much=1.0):
    """A swept way along P, `hw` to either side, with the snow of it thrown up along its edges.  banks: how wide and how high (m), or None.
    much: under 1, only trodden: the ground shows here and there."""
    Q, s, t = _line(P)
    k = len(Q)
    wl, wr = hw * (1 + _wave(r, t, 0.1, 3.1, 7.7, 1.9)), hw * (1 + _wave(r, t, 0.1, 2.7, 6.1, 1.7))
    off = (-1.35 * wl, -0.75 * wl, np.zeros(k), 0.75 * wr, 1.35 * wr)
    lev = (0.0, 0.85 * much, much, 0.85 * much, 0.0)
    V = np.concatenate([np.c_[Q + s * o[:, None], np.full(k, z)] for o in off])
    F = np.array([(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(4) for i in range(k - 1)])
    c = np.zeros((5 * k, 4), np.float32)
    c[:, 0], c[:, 3] = np.repeat(lev, k), 1.0
    c[np.r_[np.arange(5) * k, np.arange(5) * k + k - 1], 0] *= 0.45
    mb.add(V, F[:, ::-1], mat=S_SWEPT, col=c[F[:, ::-1].ravel()])
    if banks:
        for sg, w in ((-1, wl), (1, wr)):
            bank(mb, r, Q + s * (sg * 1.12 * w)[:, None], s * sg, t, *banks)


def bank(mb, r, Q, out, t, w=0.55, h=0.3):
    """Snow thrown up in a line by the broom and the shovel: never two paces alike, broken where a door is or somebody has stepped over."""
    k = len(Q)
    if k < 4:
        return
    hh = h * np.clip(0.75 + _wave(r, t, 0.55, 2.3, 5.9, 11.0) + r.normal(0, 0.12, k), 0.0, 1.9)
    hh[0] = hh[-1] = 0.0
    ww = w * np.clip(0.55 + 0.6 * hh / h, 0.3, 1.5)
    prof = ((-0.35, 0.0), (0.05, 0.62), (0.42, 1.0), (0.85, 0.55), (1.5, 0.0))
    V = np.concatenate([np.c_[Q + out * (a * ww * (1 + r.normal(0, 0.07, k)))[:, None], 0.015 + hh * b * (1 + r.normal(0, 0.1, k))] for a, b in prof])
    n = len(prof)
    F = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n - 1) for i in range(k - 1) if max(hh[i], hh[i + 1]) > 0.03]
    if not F:
        return
    F = np.array(F)
    a, b_, c = V[F[0][0]], V[F[0][1]], V[F[0][3]]
    if np.cross(b_ - a, c - a)[2] < 0:
        F = F[:, ::-1]
    mb.add(V, F, mat=S_SNOW, smooth=True)


def heap(mb, r, x, y, R, h):
    """Where the shovels were emptied: a lumpy cone, steeper on one side."""
    n = 11
    v = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rim = R * (1 + 0.16 * np.sin(2 * v + r.uniform(0, 6)) + 0.1 * np.sin(3 * v + r.uniform(0, 6)) + r.normal(0, 0.05, n))
    dx, dy = r.normal(0, 0.16 * R, 2)
    V = []
    for q, up in ((1.0, 0.0), (0.8, 0.3), (0.52, 0.68), (0.25, 0.93)):
        V.append(np.c_[x + dx * (1 - q) + q * rim * np.cos(v), y + dy * (1 - q) + q * rim * np.sin(v), 0.015 + h * up * (1 + r.normal(0, 0.1, n))])
    V = np.concatenate(V + [np.array([[x + dx, y + dy, h]])])
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(3) for j in range(n)] + [(3 * n + j, 3 * n + (j + 1) % n, 4 * n) for j in range(n)]
    mb.add(V, F, mat=S_SNOW, smooth=True)


def cushion(mb, r, L, W, z, t, M, ragged=0.06):
    """Tonight's snow on something flat, L x W, its top at z: thick as `t`, rounded off at the edges, uneven."""
    nx, ys = max(4, int(L / 0.55) + 1), np.array((-1.0, -0.86, -0.4, 0.4, 0.86, 1.0)) * W / 2
    xs = np.linspace(-L / 2, L / 2, nx)
    up = np.array((0.0, 0.7, 1.0, 1.0, 0.7, 0.0))
    V = []
    for i, x in enumerate(xs):
        e = 0.35 if i in (0, nx - 1) else 1.0
        V.append(np.c_[np.full(6, x), ys + r.normal(0, ragged, 6) * (np.abs(ys) > 0.8 * W / 2), z + t * up * e * (1 + r.normal(0, 0.16, 6))])
    F = np.array([(i * 6 + j, (i + 1) * 6 + j, (i + 1) * 6 + j + 1, i * 6 + j + 1) for i in range(nx - 1) for j in range(5)])
    mb.add(np.concatenate(V), F, mat=S_SNOW, smooth=True, M=M)


def _wheel(mb, x, y, R, M):
    n = 14
    v = np.linspace(0, 2 * math.pi, n, endpoint=False)
    V = np.concatenate([np.c_[x + a * np.cos(v), np.full(n, y + s), R + a * np.sin(v)] for a, s in ((R, -0.05), (R, 0.05), (0.82 * R, 0.05), (0.82 * R, -0.05))])
    F = [(i * n + j, i * n + (j + 1) % n, ((i + 1) % 4) * n + (j + 1) % n, ((i + 1) % 4) * n + j) for i in range(4) for j in range(n)]
    mb.add(V, F, mat=S_WOOD, M=M)
    for k in range(5):
        a = k * math.pi / 5 + 0.2
        c, s = math.cos(a), math.sin(a)
        e = 0.03
        mb.add([(x - c * 0.84 * R - s * e, y, R - s * 0.84 * R + c * e), (x + c * 0.84 * R - s * e, y, R + s * 0.84 * R + c * e),
                (x + c * 0.84 * R + s * e, y, R + s * 0.84 * R - c * e), (x - c * 0.84 * R + s * e, y, R - s * 0.84 * R - c * e)], [(0, 1, 2, 3)], mat=S_WOOD, M=M)


def cart(mb, r, x, y, yaw, hood=False):
    """A two-wheeled cart (騾車, 大車) stood by for the night, its shafts on the ground; one with a hood of matting for people."""
    M = T(x, y, 0.0, yaw)
    R, L = 0.66, 2.3
    for sy in (-1, 1):
        _wheel(mb, 0.0, sy * 0.72, R, M)
        # shafts and side beams, one run from the tail to where they lie on the snow
        V = [(-1.25, sy * 0.52 - 0.05, 0.86), (-1.25, sy * 0.52 + 0.05, 0.86), (3.4, sy * 0.44 + 0.05, 0.12), (3.4, sy * 0.44 - 0.05, 0.12)]
        V += [(a, b_, c - 0.1) for a, b_, c in V]
        mb.add(V, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat=S_WOOD, M=M)
    boxz(mb, -1.2, -0.56, 0.74, 1.1, 0.56, 0.84, mat=S_WOOD, M=M)
    if hood:
        n = 7
        a = np.linspace(0, math.pi, n)
        for (R1, z1, slot, x0, x1) in ((0.6, 0.0, S_WOOD, -1.1, 0.7), (0.68, 0.02, S_SNOW, -1.02, 0.62)):
            sel = a if slot == S_WOOD else np.linspace(0.45, math.pi - 0.45, n)
            V = np.concatenate([np.c_[np.full(n, q), R1 * np.cos(sel), 0.9 + 0.55 + z1 + R1 * 0.95 * np.sin(sel)] for q in (x0, x1)])
            mb.add(V, [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)], mat=slot, smooth=slot == S_SNOW, M=M)
        for sy in (-1, 1):
            boxz(mb, -1.1, sy * 0.6 - 0.02, 0.8, 0.7, sy * 0.6 + 0.02, 1.47, mat=S_WOOD, M=M)
        mb.add([(-1.1, -0.6, 0.84), (-1.1, 0.6, 0.84), (-1.1, 0.6, 1.5), (-1.1, 0.0, 2.0), (-1.1, -0.6, 1.5)], [(0, 4, 3, 2, 1)], mat=S_WOOD, M=M)
    else:
        for sy in (-1, 1):
            boxz(mb, -1.2, sy * 0.54 - 0.03, 0.84, 1.1, sy * 0.54 + 0.03, 1.14, mat=S_WOOD, M=M)
        cushion(mb, r, L - 0.15, 0.98, 0.86, 0.17, M @ T(-0.05, 0.0, 0.0, 0.0) if hasattr(M, '__matmul__') else M)


def chair(mb, r, x, y, yaw):
    """A sedan chair (轎) set down on its feet, the poles still in it."""
    M = T(x, y, 0.0, yaw)
    boxz(mb, -0.48, -0.48, 0.12, 0.48, 0.48, 1.5, mat=S_WOOD, M=M)
    for slot, a, z0, z1 in ((S_WOOD, 0.62, 1.5, 1.86), (S_SNOW, 0.58, 1.58, 2.0)):
        mb.add([(-a, -a, z0), (a, -a, z0), (a, a, z0), (-a, a, z0), (0, 0, z1)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], mat=slot, smooth=slot == S_SNOW, M=M)
    for sy in (-1, 1):
        boxz(mb, -2.3, sy * 0.52 - 0.035, 0.74, 2.3, sy * 0.52 + 0.035, 0.81, mat=S_WOOD, M=M)


def woodpile(mb, r, x, y, yaw, L, W=1.0, H=1.35):
    """Split firewood stacked against the winter, taken down from one end, with the snow on it."""
    M = T(x, y, 0.0, yaw)
    n = max(3, int(L / 0.7))
    h = H * np.clip(1.0 - np.linspace(0, 1, n) ** 3 * r.uniform(0.2, 0.75) + r.normal(0, 0.04, n), 0.2, 1.1)
    X = np.linspace(-L / 2, L / 2, n + 1)
    for i in range(n):
        boxz(mb, X[i], -W / 2 - r.uniform(0, 0.06), 0.0, X[i + 1], W / 2 + r.uniform(0, 0.06), h[i], mat=S_WOOD, M=M)
    V, ys, up = [], np.array((-0.56, -0.3, 0.3, 0.56)) * W, (0.0, 1.0, 1.0, 0.0)
    for i in range(n + 1):
        z = h[max(0, i - 1)] if i == n else 0.5 * (h[max(0, i - 1)] + h[i])
        V.append(np.c_[np.full(4, X[i]), ys, z + 0.01 + 0.17 * np.array(up) * (0.3 if i in (0, n) else 1.0) * (1 + r.normal(0, 0.15, 4))])
    mb.add(np.concatenate(V), np.array([(i * 4 + j, (i + 1) * 4 + j, (i + 1) * 4 + j + 1, i * 4 + j + 1) for i in range(n) for j in range(3)]), mat=S_SNOW, smooth=True, M=M)


def jar(mb, x, y, R=0.55, h=0.95):
    """A great water jar against fire (水缸), frozen over and snowed up."""
    lathe(mb, [(0.0, 0.0), (0.6 * R, 0.0), (0.95 * R, 0.45 * h), (R, 0.8 * h), (0.88 * R, h), (0.0, h - 0.02)], n=10, c=(x, y, 0.02), mat=S_RIDGE, smooth=True)
    lathe(mb, [(0.0, h - 0.01), (0.93 * R, h - 0.01), (0.8 * R, h + 0.09), (0.0, h + 0.13)], n=10, c=(x, y, 0.02), mat=S_SNOW, smooth=True)


def shed(mb, r, x, y, yaw, L, D=2.7, z0=1.95, z1=2.65):
    """A lean-to of poles and matting along a wall (local +y is the wall), for horses, carts and whatever must be kept dry."""
    M = T(x, y, 0.0, yaw)
    n = max(2, int(round(L / 2.6)))
    for q in np.linspace(-L / 2 + 0.12, L / 2 - 0.12, n + 1):
        boxz(mb, q - 0.07, -D / 2 + 0.05, 0.0, q + 0.07, -D / 2 + 0.19, z0, mat=S_WOOD, M=M)
    a, b_ = -D / 2 - 0.25, D / 2
    mb.add([(-L / 2 - 0.1, a, z0), (L / 2 + 0.1, a, z0), (L / 2 + 0.1, b_, z1), (-L / 2 - 0.1, b_, z1), (-L / 2 - 0.1, a, z0 - 0.12), (L / 2 + 0.1, a, z0 - 0.12), (L / 2 + 0.1, b_, z1 - 0.12), (-L / 2 - 0.1, b_, z1 - 0.12)],
           [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (3, 7, 4, 0)], mat=S_WOOD, M=M)
    m = max(4, int(L / 0.7) + 1)
    xs = np.linspace(-L / 2 - 0.05, L / 2 + 0.05, m)
    lip = a + 0.04 + np.clip(_wave(r, xs, 0.16, 1.7, 4.3) + r.normal(0, 0.05, m), -0.02, 0.7)
    rows = []
    for q, t in ((0.0, 0.03), (0.04, 0.15), (0.4, 0.2), (0.85, 0.22), (1.0, 0.16)):
        y_ = lip + (b_ - lip) * q
        rows.append(np.c_[xs, y_, z0 + (z1 - z0) * (y_ - a) / (b_ - a) + t * (1 + r.normal(0, 0.12, m))])
    mb.add(np.concatenate(rows), np.array([(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(4) for i in range(m - 1)]), mat=S_SNOW, smooth=True, M=M)
    for _ in range(int(r.integers(1, 1 + n))):              # what is kept under it
        q, w = r.uniform(-L / 2 + 0.6, L / 2 - 0.6), r.uniform(0.5, 1.2)
        boxz(mb, q - w / 2, 0.0, 0.0, q + w / 2, D / 2 - 0.2, r.uniform(0.5, 1.3), mat=S_WOOD, M=M)


def well(mb, r, x, y, yaw):
    """The office's well under a small roof on four posts (井亭)."""
    M = T(x, y, 0.0, yaw)
    lathe(mb, [(0.0, 0.0), (0.62, 0.0), (0.58, 0.55), (0.42, 0.55), (0.42, 0.3), (0.0, 0.3)], n=8, mat=S_PAVE, M=M, smooth=False)
    for sx in (-1, 1):
        for sy in (-1, 1):
            boxz(mb, sx * 1.25 - 0.09, sy * 1.25 - 0.09, 0.0, sx * 1.25 + 0.09, sy * 1.25 + 0.09, 2.7, mat=S_WOOD, M=M)
    for slot, a, z0, z1, k in ((S_RIDGE, 1.95, 2.55, 3.75, 0.28), (S_SNOW, 1.88, 2.66, 3.86, 0.26)):
        V = [(-a, -a, z0), (a, -a, z0), (a, a, z0), (-a, a, z0), (-0.55 * a, -0.55 * a, z0 + k * (z1 - z0)), (0.55 * a, -0.55 * a, z0 + k * (z1 - z0)), (0.55 * a, 0.55 * a, z0 + k * (z1 - z0)),
             (-0.55 * a, 0.55 * a, z0 + k * (z1 - z0)), (0, 0, z1)]
        mb.add(V, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 8), (5, 6, 8), (6, 7, 8), (7, 4, 8)] + ([(3, 2, 1, 0)] if slot == S_RIDGE else []), mat=slot, M=M)


def flagpole(mb, x, y, h=13.0):
    """A pole before the gate of a military commission (旗杆), with the box (斗) at two thirds of its height; the flag is down for the night."""
    boxz(mb, x - 0.6, y - 0.6, 0.0, x + 0.6, y + 0.6, 0.9, mat=S_PAVE)
    lathe(mb, [(0.0, 0.8), (0.17, 0.8), (0.12, 0.6 * h), (0.06, h), (0.0, h + 0.25)], n=6, c=(x, y, 0.0), mat=S_WOOD, smooth=True)
    z = 0.66 * h
    V = [(x + sx * a, y + sy * a, z_) for a, z_ in ((0.34, z), (0.52, z + 0.6)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mb.add(V, [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat=S_WOOD)
    boxz(mb, x - 0.46, y - 0.46, z + 0.5, x + 0.46, y + 0.46, z + 0.66, mat=S_SNOW)


def screen(mb, x0, x1, y, h=4.2):
    """影壁: the wall that stands before a gate, or inside it, and keeps the street from looking in."""
    boxz(mb, x0 - 0.25, y - 0.6, 0.0, x1 + 0.25, y + 0.6, 0.55, mat=S_PAVE)
    _wall(mb, x0, y - 0.32, x1, y + 0.32, h)


def office_courts(mb, r, W, y0, y1, c, ym, yh, yr, hw, rooms, night, poles=False):
    """What lies about in one office (its plan as in yamen.office: the front gate at y0, the middle gate at ym, the great hall at yh with its half
    width hw, the rear hall at yr, the middle courts `c` to either side of the axis).  rooms: the plots of the bureaus (side, x, width, front, back, kind).
    Returns nothing; the ways are its own, over and above those people have trodden."""
    tint = (0.5, 0.0, 0.0, 1.0)
    k0 = len(mb.V)
    ways, trails = [], []
    on_duty = night > 0.3
    # ── the axis: swept from gate to gate and on to the hall
    inside = r.random() < 0.55                               # a screen wall inside the front gate, and the way parts round it
    f0, f1 = y0 + 9.2, ym - 5.6
    if inside and f1 - f0 > 11:
        w = r.uniform(3.4, 4.6)
        screen(mb, -w, w, f0 + 3.4, r.uniform(3.6, 4.4))
        for sg in ((-1, 1) if r.random() < 0.6 else (r.choice([-1, 1]),)):
            ways.append(([(0.0, f0), (sg * (w + 1.9), f0 + 1.9), (sg * (w + 1.9), f0 + 5.4), (sg * 0.9, f0 + 9.2), (0.0, f1)], 1.0))
    else:
        ways.append(([(0.0, f0), (r.uniform(-0.4, 0.4), (f0 + f1) / 2), (0.0, f1)], r.uniform(1.4, 1.9)))
    yt = yh - 17.2                                           # the foot of the hall's steps
    if on_duty or r.random() < 0.8:
        ways.append(([(0.0, ym + 5.4), (r.uniform(-0.6, 0.6), 0.5 * (ym + yt)), (0.0, yt)], r.uniform(1.6, 2.2)))
    ya = ym + r.uniform(8.0, 11.0)
    if on_duty:
        ways.append(([(-(c - 7.6), yt - 1.2), (0.0, yt - 1.0 + r.uniform(-0.4, 0.4)), (c - 7.6, yt - 1.2)], 0.95))
        ways.append(([(hw / 2 + 5.4, yt - 0.8), (hw / 2 + 5.6, yh - 3.6)], 0.75))
        ways.append(([(r.uniform(-1, 1), yh + 10.2), (0.0, yr - 6.6)], 1.1))
    for sg in (-1, 1):
        if r.random() < (0.75 if on_duty else 0.3):
            ways.append(([(sg * 0.8, ya + r.uniform(-1, 1)), (sg * (c - 7.4), ya)], 0.8))
        if r.random() < (0.55 if on_duty else 0.25):         # along the front of a gallery
            ways.append(([(sg * (c - 8.0), ya), (sg * (c - 8.1), 0.5 * (ya + yt)), (sg * (c - 8.0), yt - 1.0)], 0.7))
    # ── the bureaus
    for (sx, x, w, a, b_, kind) in rooms:
        d = b_ - a
        if kind == 'open':                                   # a stack-yard
            stacks = []
            for _ in range(int(r.integers(2, 6))):
                L = r.uniform(2.6, 6.5)
                stacks.append((x + r.uniform(-0.3, 0.3) * (w - 5), a + r.uniform(0.18, 0.72) * d))
                woodpile(mb, r, *stacks[-1], r.choice([0.0, math.pi / 2]) + r.normal(0, 0.06), L, H=r.uniform(1.0, 1.9))
            # the men who fetch from there have swept as far as they must, the rest they tread; and a cart has been in and out.  (Dice of their own)
            o = np.random.default_rng(int(abs(x * 31.7 + a * 7.3 + w * 11.0)))
            g, m = (sx * (c + 1.0), a + 0.34 * d), (x - sx * 0.1 * w, a + o.uniform(0.28, 0.42) * d)
            ways.append(([g, (0.5 * (g[0] + m[0]), m[1] + o.uniform(-0.8, 0.8)), m], o.uniform(0.75, 1.1)))
            for (px, py) in stacks:
                trails.append((_bent([m, (0.5 * (m[0] + px) + o.uniform(-1.4, 1.4), 0.5 * (m[1] + py) + o.uniform(-1.0, 1.0)), (px + o.uniform(-0.8, 0.8), py - 1.5)], 2), o.uniform(0.32, 0.5), 0.66))
            q, side_, _ = _line(_bent([g, (x - sx * 0.32 * w, m[1] + 1.4), (x + sx * o.uniform(0.0, 0.2) * w, a + o.uniform(0.46, 0.66) * d), (x + sx * o.uniform(0.2, 0.36) * w, a + o.uniform(0.2, 0.5) * d)]))
            trails.extend([(q + side_ * e, 0.14, 0.78) for e in (-0.62, 0.62)])
            if d > 13:
                shed(mb, r, x - 0.5 * w + 1.9, a + 0.46 * d, math.pi / 2, min(0.6 * d, r.uniform(6.0, 13.0)))
            if r.random() < 0.6:
                cart(mb, r, x + r.uniform(-0.2, 0.3) * w, a + r.uniform(0.25, 0.6) * d, r.uniform(0, 6.28), hood=r.random() < 0.3)
            heap(mb, r, x + r.uniform(-0.3, 0.3) * w, a + 0.2 * d, r.uniform(1.0, 1.7), r.uniform(0.6, 1.1))
            continue
        door = (x + r.uniform(-1.2, 1.2), b_ - 9.0)
        if r.random() < 0.74:
            y_ = a + 0.35 * d
            ways.append(([(sx * (c + 1.0), y_), (x - sx * 1.0, y_ + r.uniform(-0.6, 0.6)), (door[0], y_ + 1.2), (door[0], door[1] + 0.9)], r.uniform(0.62, 0.95)))
            heap(mb, r, door[0] + r.choice([-1, 1]) * r.uniform(1.9, 3.0), y_ + r.uniform(1.5, 3.0), r.uniform(0.7, 1.4), r.uniform(0.45, 0.9))
        if r.random() < 0.55:
            jar(mb, door[0] + r.choice([-1, 1]) * r.uniform(2.2, 3.4), door[1] + 0.7)
        if r.random() < 0.62 and w > 15:
            woodpile(mb, r, x + r.choice([-1, 1]) * (0.5 * w - 1.6), a + 0.24 * d, math.pi / 2, r.uniform(2.2, 4.4), H=r.uniform(0.9, 1.6))
        if r.random() < 0.42 and d > 16 and w > 17:
            shed(mb, r, x + r.uniform(-0.15, 0.15) * w, a + 1.75, math.pi, r.uniform(4.5, 8.0))
        for _ in range(int(r.integers(0, 3))):               # and what was swept off steps and shovelled off roofs, wherever it was thrown
            heap(mb, r, x + r.uniform(-0.38, 0.38) * w, a + r.uniform(0.14, 0.62) * d, r.uniform(0.7, 1.6), r.uniform(0.35, 0.85))
        if r.random() < 0.2:
            well(mb, r, x + r.uniform(-0.2, 0.2) * w, a + 0.5 * d, r.normal(0, 0.05))
        if r.random() < 0.18:
            cart(mb, r, x + r.uniform(-0.25, 0.25) * w, a + 0.55 * d, r.uniform(0, 6.28), hood=r.random() < 0.5)
    # ── heaps in the corners of the middle courts and beside the way, jars before the hall
    for _ in range(int(r.integers(4, 9))):
        sg, y_ = r.choice([-1, 1]), r.uniform(ym + 7.0, yt - 2.0)
        heap(mb, r, sg * (r.uniform(3.1, 4.4) if r.random() < 0.6 else c - r.uniform(8.6, 9.6)), y_, r.uniform(0.8, 1.7), r.uniform(0.45, 1.05))
    for sg in (-1, 1):
        for q in (12.0, 14.4)[:int(r.integers(1, 3))]:
            jar(mb, sg * q, yh - 11.4, 0.7, 1.15)
    # ── the forecourt: carts, a chair or two by the inner gate, the well
    for _ in range(int(r.integers(1, 4))):
        cart(mb, r, r.choice([-1, 1]) * r.uniform(10.5, max(c - 9.0, 11.0)), r.uniform(f0 + 3.0, f1 - 1.0), r.uniform(0, 6.28), hood=r.random() < 0.5)
    if on_duty:
        for k in range(int(r.integers(1, 4))):
            chair(mb, r, 7.5 + 1.9 * k, f1 - 1.6 + r.normal(0, 0.15), math.pi / 2 + r.normal(0, 0.06))
    if r.random() < 0.6:
        well(mb, r, r.choice([-1, 1]) * r.uniform(13.0, max(c - 10.0, 13.5)), f0 + r.uniform(2.0, 6.0), r.normal(0, 0.05))
    if r.random() < 0.5:
        shed(mb, r, c - 1.9, 0.5 * (f0 + f1), -math.pi / 2, min(f1 - f0, r.uniform(6.0, 11.0)))
    # ── the kitchen yard at the back
    if y1 - 7.6 - (yr + 6.0) > 3.0:
        for _ in range(int(r.integers(1, 4))):
            woodpile(mb, r, r.uniform(-0.8, 0.8) * (c - 9.0), 0.5 * (yr + 6.0 + y1 - 7.6), r.normal(0, 0.05), r.uniform(2.4, 5.5), H=r.uniform(1.0, 1.8))
    if poles:
        for sg in (-1, 1):
            flagpole(mb, sg * 9.6, y0 - 3.6, 13.5)
    for i in range(k0, len(mb.V)):                           # (these are lit by nobody and warmed by nothing)
        mb.C[i] = np.tile(np.asarray(tint, np.float32), (len(mb.L[i]), 1))
    k0 = len(mb.V)
    for j, (P, hw_) in enumerate(ways):
        swept(mb, r, P, hw_, z=0.05 + 0.004 * (j % 7), banks=(r.uniform(0.5, 0.75), r.uniform(0.24, 0.42)) if hw_ > 0.9 else (0.42, 0.2))
    for j, (P, hw_, much) in enumerate(trails):
        swept(mb, r, P, hw_, z=0.03 + 0.003 * (j % 6), banks=None, much=much)
    for i in range(k0, len(mb.V)):
        if mb.C[i] is None:
            mb.C[i] = np.tile(np.asarray(tint, np.float32), (len(mb.L[i]), 1))
    mb.has_col = True


def house_court(mb, r, W, D, gate, door, side):
    """The same for a house of the town: a way swept from the gate to the main room's door, a heap, a jar, firewood; in some a cart."""
    if r.random() < 0.85:
        gx, gy = gate
        swept(mb, r, [(gx, gy), (gx, gy + 1.6), (0.5 * (gx + door[0]), gy + 0.45 * (door[1] - gy)), (door[0], door[1] - 1.4), (door[0], door[1])], r.uniform(0.55, 0.85), z=0.05,
              banks=(0.45, r.uniform(0.18, 0.32)))
    for _ in range(int(r.integers(1, 4))):
        heap(mb, r, r.uniform(-0.3, 0.3) * W, gate[1] + r.uniform(0.2, 0.75) * (door[1] - gate[1]), r.uniform(0.6, 1.3), r.uniform(0.35, 0.8))
    if r.random() < 0.7:
        jar(mb, door[0] + r.choice([-1, 1]) * r.uniform(1.8, 2.8), door[1] - 0.3)
    if r.random() < 0.6:
        woodpile(mb, r, side * (0.5 * W - 1.3), gate[1] + 0.25 * (door[1] - gate[1]), math.pi / 2, r.uniform(1.8, 3.4), W=0.9, H=r.uniform(0.9, 1.5))
    if r.random() < 0.28 and W > 18:
        cart(mb, r, r.uniform(-0.2, 0.2) * W, gate[1] + 0.42 * (door[1] - gate[1]), r.uniform(0, 6.28), hood=r.random() < 0.4)
