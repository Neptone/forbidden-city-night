"""綵坊: the archways set up over the avenue for the Lantern Festival, and taken down after it.

Not a building: riggers' work (棚匠).  Masts of fir stand in rough stone sockets, held up fore and aft by raking props and
tied, not joined, with hemp rope; two beams and the poles between them carry a canopy of cut pine that the night's snow
has settled on; gathered silk hangs from knot to knot along the lower beam, and the lanterns hang under that.

  build(name, places, C, L, bays)    the same archway at every (x, y, yaw) of `places`
"""
import math
import numpy as np
from mathutils import Matrix
from .core import MB, box, cyl, grid, sweep, rng
from . import mats, dressing
from .aoshan import swag, rosette, Boughs

RED, POLE, ROPE, STONE, SNOW, SILK, GOLD, BOARD = range(8)
MADDER, OCHRE, INDIGO, GREEN = (0.3, 0.026, 0.018), (0.4, 0.21, 0.05), (0.03, 0.055, 0.15), (0.045, 0.11, 0.06)


def _slots():
    return [mats.mat('verm'), mats.mat('fir_pole'), mats.mat('rope'), mats.mat('stone_gray'), mats.mat('snow'), mats.mat('streamer_silk'), mats.mat('gold'),
            mats.plaque_mat('rack_yumin')]


def _round(r, n=9, sx=1.0):
    return [(sx * r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]]


def pole(mb, p0, p1, r0, r1, r, mat=POLE, sag=0.0):
    """A trunk from p0 to p1, never quite straight."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, 7)
    P = p0 + (p1 - p0) * t[:, None]
    P += np.sin(math.pi * t)[:, None] * r.normal(0, 0.006 * np.linalg.norm(p1 - p0), 3)
    P[:, 2] -= sag * np.sin(math.pi * t)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    up = (1, 0, 0) if abs(d[2]) > 0.6 else (0, 0, 1)
    k = 10
    V, F = [], []
    from .core import frames
    _, S, U = frames(P, up)
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    rad = (r0 + (r1 - r0) * t)[:, None] * (1 + 0.04 * np.cos(3 * a[None, :] + r.uniform(0, 6)) + r.normal(0, 0.012, (7, k)))
    G = P[:, None, :] + (rad * np.cos(a))[..., None] * S[:, None, :] + (rad * np.sin(a))[..., None] * U[:, None, :]
    V = G.reshape(-1, 3)
    for i in range(6):
        F += [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for j in range(k)]
    mb.add(V, F, mat=mat, smooth=True)
    mb.add(V[:k], [tuple(range(k))[::-1]], mat=mat)
    mb.add(V[-k:], [tuple(range(k))], mat=mat)


def lash(mb, c, rad, ax, r, turns=6, wide=0.2):
    """Turns of hemp rope round a joint, along axis ax: 'z' round an upright, 'x' round a beam."""
    n = 11 * turns
    t = np.linspace(0, 1, n)
    q = 2 * math.pi * turns * t + r.uniform(0, 6)
    k = rad * (1 + 0.05 * np.sin(5 * q / turns) + r.normal(0, 0.01, n))
    s = (t - 0.5) * wide + 0.012 * np.sin(q * 0.5)
    P = np.stack([k * np.cos(q), k * np.sin(q), s] if ax == 'z' else [s, k * np.cos(q), k * np.sin(q)], 1) + np.asarray(c, float)
    sweep(mb, _round(0.017, 5), P, up=(0, 0, 1) if ax == 'x' else (1, 0, 0), mat=ROPE, smooth=True, caps=True)
    # the loose end
    e = P[-1]
    sweep(mb, _round(0.012, 5), np.array([e, e + (0.02, -0.05, -0.12), e + (0.05, -0.04, -0.34)]), up=(1, 0, 0), mat=ROPE, smooth=True, caps=True)


def snow_roll(mb, x0, x1, y, z, w, h, r, ends=0.35):
    """The night's snow along the top of something long and narrow: a soft uneven roll."""
    n, m = max(8, int(abs(x1 - x0) / 0.11)), 9
    t = np.linspace(0, 1, n)
    x = x0 + (x1 - x0) * t
    f = 1 + 0.3 * np.sin(2.3 * x + r.uniform(0, 6)) * np.sin(0.9 * x + r.uniform(0, 6)) + 0.16 * np.sin(5.9 * x + r.uniform(0, 6)) + r.normal(0, 0.05, n)
    f *= np.clip(np.minimum(x - min(x0, x1), max(x0, x1) - x) / ends, 0.02, 1) ** 0.5
    a = np.linspace(-0.2, math.pi + 0.2, m)
    G = np.stack([np.repeat(x[:, None], m, 1), y + (w / 2 * np.clip(f, 0.2, 1.15))[:, None] * np.cos(a), z + (h * f)[:, None] * np.maximum(np.sin(a), -0.25)], -1)
    G[:, 1:-1] += r.normal(0, 0.007, (n, m - 2, 3))
    grid(mb, G, mat=SNOW, smooth=True, flip=True)


def snow_foot(mb, x, y, w, d, r, h=0.1, reach=0.34, yaw=0.0):
    """Snow blown up against a block that stands in it, so that it sits in the ground and not on a sheet of paper: a low uneven
    collar, deepest at one corner, worn away at another."""
    n = 44
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    edge = 1.0 / np.maximum(np.abs(c) / (w / 2), np.abs(s) / (d / 2))
    wob = lambda q: sum(np.sin(k * a + r.uniform(0, 6.28)) * r.uniform(0.4, 1.0) / k ** 0.5 for k in range(1, q)) / q ** 0.5  # noqa: E731
    f = np.clip(0.62 + 0.45 * wob(5), 0.12, 1.3)
    out = reach * np.clip(0.8 + 0.4 * wob(6), 0.35, 1.4) * (0.5 + 0.5 * f)
    t = np.linspace(0, 1, 7)
    R = (edge - 0.03)[:, None] + (out + 0.03)[:, None] * t[None]
    z = (h * f)[:, None] * (1 - t[None]) ** 1.7 + r.normal(0, 0.004, (n, 7)) * (1 - t[None]) - 0.012 * t[None] ** 3
    ca, sa = math.cos(yaw), math.sin(yaw)
    px, py = R * c[:, None], R * s[:, None]
    G = np.stack([x + px * ca - py * sa, y + px * sa + py * ca, z], -1)
    grid(mb, np.concatenate([G, G[:1]], 0), mat=SNOW, smooth=True)


def frame(bays, r):
    """The archway across the x axis: (mesh, hooks for the lanterns, sprays of pine).  bays: (x0, x1, height of the upper beam)."""
    mb = MB()
    xs = sorted({b[0] for b in bays} | {b[1] for b in bays})
    top = {x: max(b[2] for b in bays if x in b[:2]) for x in xs}
    hooks, boughs = [], []                                        # (x, y, z, size), (points, outward)
    for x in xs:
        h = top[x] + 0.75
        big = h > 7.5
        r0 = 0.2 if big else 0.17
        pole(mb, (x, 0, 0), (x + r.normal(0, 0.03), r.normal(0, 0.03), h), r0, r0 * 0.78, r, mat=RED)
        # its foot: field stones heaped round it and driven tight, no two alike, half drifted over (one squared block with its edges
        # taken off, whatever was done to it, was a footing cast in concrete)
        s = (0.92 if big else 0.8) * r.uniform(0.94, 1.06)
        snow_foot(mb, x, 0.0, 0.9 * s, 0.9 * s, r, h=0.26, reach=0.5, yaw=r.uniform(0, 3.0))
        n_ = int(r.integers(7, 10))
        t0 = r.uniform(0, 6.28)
        for i in range(n_ + 4):
            up = i >= n_                                          # (a few smaller ones wedged in on top)
            t = t0 + 2 * math.pi * (i + r.uniform(-0.22, 0.22)) / (4 if up else n_)
            k = r.uniform(0.75, 1.3) * s
            d = r0 + (0.09 if up else 0.17) * k
            size = (0.13 * k, 0.1 * k, 0.085 * k) if up else (0.2 * k, 0.15 * k, 0.14 * k)
            q = (x + d * math.cos(t), d * math.sin(t), (0.27 if up else 0.1) * s)
            dressing.cobble(mb, q, size, r, mat=STONE)
            if r.random() < 0.6:
                dressing._snow_load(mb, (q[0], q[1], q[2] + 0.62 * size[2]), 0.7 * size[0], 0.7 * size[1], 0.05, r, mat=SNOW, flat=True, lift=0.02)
        for a in range(4):
            box(mb, (0, r0 + 0.035, 0.46), (0.1, 0.07, 0.26), mat=POLE, M=Matrix.Translation((x, 0, 0)) @ Matrix.Rotation(a * math.pi / 2 + 0.6, 4, 'Z') @ Matrix.Rotation(0.12, 4, 'X'))
        # raking props before and behind, their feet dug in and staked
        zt = 0.6 * top[x]
        for sy in (-1, 1):
            fy = sy * (0.34 * zt + 0.7 + r.uniform(0, 0.3))
            pole(mb, (x + r.normal(0, 0.12), fy, -0.05), (x + r.normal(0, 0.03), sy * (r0 + 0.03), zt + 0.25), 0.085, 0.06, r)
            pole(mb, (x + 0.16, fy + sy * 0.05, -0.05), (x + 0.12, fy + sy * 0.22, 0.42), 0.035, 0.03, r)
            dressing._snow_load(mb, (x, fy, 0.0), 0.3, 0.26, 0.1, r, mat=SNOW, flat=True, lift=0.05)
        lash(mb, (x, 0, zt), r0 * 0.9 + 0.075, 'z', r, 7, 0.26)
        # a tuft of pine on the masthead, and snow on that
        a = np.linspace(0, 2 * math.pi, 7)[:-1] + r.uniform(0, 1)
        boughs.append((np.stack([x + 0.08 * np.cos(a), 0.08 * np.sin(a), np.full(6, h - 0.12)], 1), np.stack([np.cos(a), np.sin(a)], 1), 0.25))
        dressing._snow_load(mb, (x, 0, h), 0.17, 0.17, 0.09, r, mat=SNOW, lift=0.03)
    cols = [MADDER, OCHRE, INDIGO, MADDER, GREEN]
    for (x0, x1, h) in bays:
        w, tall = x1 - x0, h > 7.5
        mid = (x0 + x1) / 2
        gap = 1.3 if tall else 1.05
        zl = h - gap
        ry = 0.17 if tall else 0.14
        # upper and lower beam, their ends run out past the masts
        for z, k in ((h, 0.92), (zl, 1.0)):
            pole(mb, (x0 - 0.42, 0.0, z), (x1 + 0.42, 0.0, z + r.normal(0, 0.03)), ry * k, ry * k * 0.86, r, mat=RED, sag=0.035)
            for x in (x0, x1):
                lash(mb, (x + (0.24 if x == x0 else -0.24), 0, z), ry * k + 0.05, 'x', r, 5, 0.17)
                lash(mb, (x, 0, z - 0.02), (0.2 if top[x] > 7.5 else 0.17) + 0.045, 'z', r, 5, 0.2)
        # uprights between them, and bamboo lashed across those
        n = int(round(w / 0.92))
        xx = np.linspace(x0, x1, n + 1)[1:-1] + r.normal(0, 0.05, n - 1)
        for x in xx:
            pole(mb, (x, 0.02, zl), (x + r.normal(0, 0.04), 0.0, h + 0.1), 0.05, 0.045, r)
        edges = np.r_[x0 + 0.15, xx, x1 - 0.15]
        for a, b in zip(edges[:-1], edges[1:]):
            for sy, (u, v) in ((-0.07, (a, b)), (0.07, (b, a))):
                pole(mb, (u, sy, zl + 0.15), (v, sy, h - 0.12), 0.02, 0.018, r)
        # pine laid thick over the upper beam: level sprays on top, which hold the snow, and hanging ones under them, dark; thinner along
        # the lower beam
        for z, st, sg, sn, off in ((h + 0.25, 0.15, 0.08, 0.92, 0.06), (h + 0.14, 0.2, 0.36, 0.5, 0.1), (h + 0.0, 0.17, 0.85, 0.0, 0.16), (zl + 0.15, 0.34, 0.22, 0.6, 0.12)):
            for sy in (-1, 1):
                xs_ = np.arange(x0 - 0.35, x1 + 0.36, st) + r.normal(0, 0.05, len(np.arange(x0 - 0.35, x1 + 0.36, st)))
                P = np.stack([xs_, np.full(len(xs_), sy * off), z + r.normal(0, 0.05, len(xs_))], 1)
                N_ = np.c_[r.normal(0, 0.35, len(xs_)), np.full(len(xs_), sy)]
                if tall and sy < 0 and sg > 0.1:                  # (kept off the board: whoever hung it wanted it read)
                    clear = np.abs(xs_ - mid) > 1.55
                    P, N_ = P[clear], N_[clear]
                boughs.append((P, N_, sn, sg))
        snow_roll(mb, x0 - 0.42, x1 + 0.42, 0.0, h + 0.27, 0.62, 0.17, r)
        # silk from knot to knot along the lower beam, front and back; a rosette at every knot
        m = max(2, int(round(w / 2.15)))
        kn = np.linspace(x0 + 0.16, x1 - 0.16, m + 1)
        for sy in (-1, 1):
            y = sy * (ry + 0.1)
            for i in range(m):
                swag(mb, (kn[i], y, zl - 0.06), (kn[i + 1], y, zl - 0.06), (0.52 if tall else 0.42) * r.uniform(0.88, 1.12), 0.15, cols[(i + (sy > 0)) % 5], r, SILK)
            for i, x in enumerate(kn):
                rosette(mb, (x, y + sy * 0.05, zl - 0.04), 0.27 if tall else 0.23, (0.0, sy, 0.0), cols[(i + 2) % 5], r, SILK, tails=(1.5 if i in (0, m) else 0.8) * r.uniform(0.85, 1.15))
        if tall:
            # 與民同樂, "joy shared with the people": the one board, leaning out from between the beams
            W, H = 2.5, 0.84
            M = Matrix.Translation((mid, -ry - 0.3, zl + gap / 2 + 0.02)) @ Matrix.Rotation(0.16, 4, 'X')
            for (cx, cz, a, b) in ((0, H / 2 + 0.05, W + 0.24, 0.12), (0, -H / 2 - 0.05, W + 0.24, 0.12), (W / 2 + 0.06, 0, 0.12, H), (-W / 2 - 0.06, 0, 0.12, H)):
                box(mb, (cx, 0.0, cz), (a, 0.11, b), mat=GOLD, M=M)
            box(mb, (0, 0.03, 0), (W, 0.05, H), mat=RED, M=M)
            mb.add([(-W / 2, 0, -H / 2), (W / 2, 0, -H / 2), (W / 2, 0, H / 2), (-W / 2, 0, H / 2)], [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=BOARD, M=M)
            snow_roll(mb, mid - W / 2 - 0.1, mid + W / 2 + 0.1, -ry - 0.14, zl + gap / 2 + H / 2 + 0.12, 0.15, 0.06, r, 0.15)
        # where the lanterns hang: a great one in the middle, smaller ones either side, no two on the same length of line
        if tall:
            hooks += [(mid, 0.0, zl - 0.2, 1.35), (mid - 0.31 * w, 0.0, zl - 0.45, 0.8), (mid + 0.31 * w, 0.0, zl - 0.36, 0.8)]
        else:
            hooks += [(mid + dx * w, 0.0, zl - 0.2 - dz, s) for dx, dz, s in ((-0.33, 0.28, 0.72), (0.02, 0.0, 0.98), (0.34, 0.2, 0.72))]
    return mb, hooks, boughs


def build(name, places, C, L, bays, seed=78, power=20.0):
    """The archway at every (x, y, yaw), each rigged afresh.  C: collection of the frames, L: of lanterns and light."""
    for i, (x, y, yaw) in enumerate(places):
        r = rng(seed + 17 * i)
        nm = f'{name}_{i}' if len(places) > 1 else name
        mb, hooks, boughs = frame(bays, r)
        c, s = math.cos(yaw), math.sin(yaw)
        ob = mb.obj(nm + '_frame', _slots(), C)
        ob.location = (x, y, 0.0)
        ob.rotation_euler = (0, 0, yaw)
        B = Boughs(r)
        R = np.array([[c, -s], [s, c]])
        for q in boughs:
            P, N, snow = q[0], q[1], q[2]
            P = np.c_[P[:, :2] @ R.T + (x, y), P[:, 2]]
            B.lay(P, N @ R.T, down=q[3] if len(q) > 3 else 0.1, scale=(0.7, 1.15), snow=snow)
        B.build(nm, C)
        for j, (hx, hy, hz, k) in enumerate(hooks):
            p = (x + c * hx - s * hy, y + s * hx + c * hy, hz - 1.4 * k)
            dressing.hang(f'{nm}_lan_{j}', [p], L, 'gongdeng', 'red', k, seed + i * 5 + j, yaw=yaw + float(r.normal(0, 0.12)), power=power * k ** 1.5)


def garland(mb, boughs, x, z0, z1, rad, r, col, turns=0.95):
    """Cut pine bound round a mast from foot to head, and a band of silk wound over it."""
    zz = np.repeat(np.arange(z0, z1, 0.19), 3)
    n = len(zz)
    a = 2.4 * np.arange(n) + r.normal(0, 0.3, n)
    P = np.stack([x + rad * np.cos(a), rad * np.sin(a), zz + r.normal(0, 0.05, n)], 1)
    boughs.append((P, np.stack([np.cos(a), np.sin(a)], 1), 0.16, 0.95))
    n = int((z1 - z0) * 16)
    t = np.linspace(0, 1, n)
    q = 2 * math.pi * (z1 - z0) / turns * t + r.uniform(0, 6)
    k = rad + 0.17 + 0.02 * np.sin(5.3 * q)
    v = np.linspace(-0.075, 0.075, 4)
    G = np.stack([x + k[:, None] * np.cos(q)[:, None] * np.ones(4), k[:, None] * np.sin(q)[:, None] * np.ones(4), z0 + (z1 - z0) * t[:, None] + v[None, :] * (1 + 0.25 * np.sin(3.1 * q)[:, None])], -1)
    G[..., :2] = (G[..., :2] - (x, 0.0)) * (1 + 0.1 * np.cos(v / 0.075 * 1.4)[None, :, None]) + (x, 0.0)
    C = np.ones((n, 4, 4))
    C[..., :3] = np.asarray(col) * (0.85 + 0.2 * np.sin(2.7 * q))[:, None, None]
    grid(mb, G, mat=SILK, UV=np.stack(np.meshgrid(t * (z1 - z0) * 4, v, indexing='ij'), -1), smooth=True, vcol=C)


def canopy(mb, boughs, x0, x1, z, r, wide=0.62, high=0.5):
    """The little roof of an archway made of pine: two slopes laid over poles, their ends turned up, and the night's snow on them."""
    for y, h in ((-wide * 0.72, 0.03), (wide * 0.72, 0.03), (0.0, high)):
        pole(mb, (x0 - 0.45, y, z + h + 0.07 * (h < 0.1)), (x1 + 0.45, y, z + h + 0.07 * (h < 0.1)), 0.045, 0.04, r, sag=0.05)
    for f in (0.0, 0.3, 0.62, 0.95):
        for sy in (-1, 1):
            xs = np.arange(x0 - 0.5, x1 + 0.51, 0.19) + r.normal(0, 0.05, len(np.arange(x0 - 0.5, x1 + 0.51, 0.19)))
            end = np.clip((np.abs(xs - (x0 + x1) / 2) - (x1 - x0) / 2 + 0.35) / 0.8, 0, 1) ** 2
            P = np.stack([xs, np.full(len(xs), sy * wide * f), z + 0.1 + high * (1 - f) + 0.32 * end + r.normal(0, 0.03, len(xs))], 1)
            boughs.append((P, np.c_[r.normal(0, 0.3, len(xs)), np.full(len(xs), sy)], 0.9 if f < 0.9 else 0.35, 0.3 if f < 0.9 else 0.75))
    snow_roll(mb, x0 - 0.45, x1 + 0.45, 0.0, z + 0.12 + high, 0.5, 0.15, r)
    for sy in (-1, 1):
        snow_roll(mb, x0 - 0.4, x1 + 0.4, sy * wide * 0.5, z + 0.12 + high * 0.5, 0.34, 0.07, r)


def stand(name, x, y, z, C, seed=77):
    """七層牌坊燈: "in the days before 上元, a lantern archway of seven storeys was set up on the red steps of the 乾清宮".
    An archway of three bays on four masts wound with cut pine and silk, seven storeys in the middle and four at the sides, each under a
    small roof of boughs; in every storey a few great lanterns of painted silk, the kinds changing from storey to storey, silk looped between
    them.  It is open to the night: the palace behind is seen through it."""
    r = rng(seed)
    mb = MB()
    inner, outer = 2.7, 5.5                                  # (the raised walkway is 12 m wide)
    z1 = 4.35                                                # the first rail, clear of the lanterns carried through underneath
    Z = z1 + np.r_[0.0, np.cumsum((1.55, 1.46, 1.38, 1.26, 1.16, 1.08))]        # the storeys draw closer as they rise
    H = {inner: Z[6] + 0.3, outer: Z[3] + 0.3}
    boughs, L = [], []
    for i, px in enumerate((-outer, -inner, inner, outer)):
        h = H[abs(px)]
        pole(mb, (px, 0, 0), (px + r.normal(0, 0.02), 0, h), 0.15, 0.1, r, mat=RED)
        for z0, w, d in ((0.0, 0.74, 0.3), (0.3, 0.56, 0.1)):
            box(mb, (px, 0, z0 + d / 2), (w, w, d), mat=STONE)
        snow_foot(mb, px, 0.0, 0.74, 0.74, r, h=0.12, reach=0.28)
        dressing._snow_load(mb, (px, 0.2, 0.4), 0.2, 0.12, 0.07, r, mat=SNOW, flat=True, lift=0.03)
        dressing._snow_load(mb, (px + 0.05, -0.2, 0.4), 0.2, 0.12, 0.07, r, mat=SNOW, flat=True, lift=0.03)
        for sy in (-1, 1):
            pole(mb, (px, sy * 2.0, 0.0), (px, sy * 0.14, 0.5 * h), 0.055, 0.04, r)
            dressing._snow_load(mb, (px, sy * 2.0, 0.0), 0.22, 0.2, 0.08, r, mat=SNOW, flat=True, lift=0.04)
        lash(mb, (px, 0, 0.5 * h - 0.05), 0.17, 'z', r, 6, 0.2)
        garland(mb, boughs, px, 0.75, h - 0.1, 0.13, r, (MADDER, OCHRE, OCHRE, MADDER)[i])
    # every storey has its kind of lantern, hung by turns high and low, and a candle of its own in each: few burn full, the paper shows
    G, S, O, U = ('gongdeng', 'red'), ('shadeng', 'red'), ('lotus', 'red'), ('huagai', 'yellow')
    TIER = [(G, 0.98), (S, 1.0), (O, 1.22), (U, 0.98), (G, 0.8), (S, 0.8), (O, 0.95)]
    rows = {}
    for (a, b, n) in ((-inner, inner, 7), (-outer, -inner, 4), (inner, outer, 4)):
        mid, half = (a + b) / 2, (b - a) / 2
        for k in range(n):
            zr = Z[k]
            pole(mb, (a, 0.0, zr), (b, 0.0, zr + r.normal(0, 0.012)), 0.06, 0.055, r, mat=RED, sag=0.02)
            for e in (a, b):
                lash(mb, (e, 0, zr), 0.135, 'z', r, 3, 0.07)
            kd, sz = TIER[(k + (0 if a == -inner else 1)) % 7]
            at = (-0.62, 0.0, 0.62) if n == 7 else (-0.42, 0.42)
            for i, f in enumerate(at):
                if k == 0 and n == 7 and i == 1:
                    continue                               # (the great one hangs here)
                hot = float(r.choice([-1.0, -0.65, -0.3, 0.05, 0.35], p=[0.08, 0.2, 0.32, 0.27, 0.13])) + (0.4 if kd[0] == 'gongdeng' else 0.45)
                rows.setdefault((*kd, sz), []).append((x + mid + f * half + r.normal(0, 0.04), y + r.normal(0, 0.03), z + zr - 0.08 - 0.12 * ((i + k) % 2) - 0.05 * r.random(), hot))
            L.append((x + mid + 0.25 * half * (1 if k % 2 else -1), y + (-0.45 if k % 2 else 0.45), z + zr - 0.75))
            # silk looped along the rail from lantern to lantern, both sides; pine and a little snow on top of it
            kn = np.r_[a + 0.14, mid + np.array(at) * half, b - 0.14]
            for sy in (-1, 1):
                for i in range(len(kn) - 1):
                    swag(mb, (kn[i], sy * 0.09, zr - 0.03), (kn[i + 1], sy * 0.09, zr - 0.03), (0.3 if k else 0.36) * r.uniform(0.85, 1.15) * min(1.0, (kn[i + 1] - kn[i]) / 1.2), 0.075,
                         (MADDER, OCHRE, MADDER, INDIGO)[(i + k + (sy > 0)) % 4], r, SILK)
                for i in (0, len(kn) - 1):
                    rosette(mb, (kn[i], sy * 0.2, zr - 0.02), 0.17, (0.0, sy, 0.0), (OCHRE, MADDER)[(k + i) % 2], r, SILK, tails=0.7 if k == 0 else 0.45)
                xs = np.arange(a + 0.2, b - 0.19, 0.3) + r.normal(0, 0.06, len(np.arange(a + 0.2, b - 0.19, 0.3)))
                boughs.append((np.stack([xs, np.full(len(xs), sy * 0.05), zr + 0.06 + r.normal(0, 0.02, len(xs))], 1), np.c_[r.normal(0, 0.5, len(xs)), np.full(len(xs), sy)], 0.55, 0.45))
            if k < n - 1:
                snow_roll(mb, a + 0.2, b - 0.2, 0.0, zr + 0.06, 0.2, 0.06, r)
        canopy(mb, boughs, a, b, Z[n - 1] + 0.1, r)
    ob = mb.obj(name + '_frame', _slots(), C)
    ob.location = (x, y, z)
    B = Boughs(r)
    for q in boughs:
        B.lay(q[0] + (x, y, z), q[1], down=q[3] if len(q) > 3 else 0.1, scale=(0.42, 0.7), snow=q[2])
    B.build(name, C)
    for i, ((kind, col, s), P) in enumerate(sorted(rows.items())):
        P = np.array(P)
        dressing.hang(f'{name}_lan_{i}', P[:, :3], C, kind, col, s, seed + i, yaw=None, power=0.0, gain=P[:, 3], cord=0.04)
    dressing.light_rig(name + '_lights', np.array(L), C, dressing.LIGHT_COLORS['red'], 19.0)
    dressing.hang(name + '_lan_big', [(x, y, z + z1 - 0.12)], C, 'gongdeng', 'red', 1.3, seed + 9, yaw=0.0, power=26.0, gain=-0.15, cord=0.1)
