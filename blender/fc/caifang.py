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
                boughs.append((P, np.c_[r.normal(0, 0.35, len(xs_)), np.full(len(xs_), sy)], sn, sg))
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
            M = Matrix.Translation((mid, -ry - 0.2, zl + gap / 2 + 0.02)) @ Matrix.Rotation(0.16, 4, 'X')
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


def stand(name, x, y, z, C, seed=77):
    """七層牌坊燈: "in the days before 上元, a lantern archway of seven storeys was set up on the red steps of the 乾清宮".
    Three bays of slender lacquered masts and seven rails, open to the night, a row of real lanterns under every rail: the
    palace behind is seen through it, not hidden by it."""
    r = rng(seed)
    mb = MB()
    inner, outer = 2.55, 5.3                                 # (the raised walkway is 12 m wide)
    z1 = 4.35                                                # the first rail, clear of the lanterns carried through underneath
    Z = z1 + np.r_[0.0, np.cumsum((1.12, 0.98, 1.05, 0.84, 0.78, 0.72))]        # the tiers draw closer as they rise
    H = {inner: Z[6] + 0.5, outer: Z[3] + 0.5}
    boughs, L = [], []
    for px in (-outer, -inner, inner, outer):
        h = H[abs(px)]
        pole(mb, (px, 0, 0), (px + r.normal(0, 0.02), 0, h), 0.13, 0.09, r, mat=RED)
        for z0, w, d in ((0.0, 0.7, 0.3), (0.3, 0.52, 0.1)):
            box(mb, (px, 0, z0 + d / 2), (w, w, d), mat=STONE)
        snow_foot(mb, px, 0.0, 0.7, 0.7, r, h=0.12, reach=0.28)
        dressing._snow_load(mb, (px, 0.18, 0.4), 0.2, 0.12, 0.07, r, mat=SNOW, flat=True, lift=0.03)
        dressing._snow_load(mb, (px + 0.05, -0.18, 0.4), 0.2, 0.12, 0.07, r, mat=SNOW, flat=True, lift=0.03)
        for sy in (-1, 1):
            pole(mb, (px, sy * 2.2, 0.0), (px, sy * 0.13, 0.62 * h), 0.055, 0.04, r)
            dressing._snow_load(mb, (px, sy * 2.2, 0.0), 0.22, 0.2, 0.08, r, mat=SNOW, flat=True, lift=0.04)
        lash(mb, (px, 0, 0.62 * h - 0.05), 0.15, 'z', r, 6, 0.2)
        a = np.linspace(0, 2 * math.pi, 6)[:-1] + r.uniform(0, 1)
        boughs.append((np.stack([px + 0.05 * np.cos(a), 0.05 * np.sin(a), np.full(5, h)], 1), np.stack([np.cos(a), np.sin(a)], 1), 0.4))
    # Rails and lanterns: every tier has its own kinds and its own rhythm - great and small by turns, one large one in the heart
    # of the archway - and every lamp its own candle: most burn well, some low, one here and there is nearly out.
    G, S, B_, T_, O, U, F = ('gongdeng', 'red'), ('shadeng', 'red'), ('ball', 'red'), ('tong', 'yellow'), ('lotus', 'red'), ('gourd', 'yellow'), ('fish', 'red')
    TIER = [((G, 0.66, 1.0), (B_, 0.44, 0.62)), ((S, 0.6, 0.8), (S, 0.46, 0.62), (U, 0.5, 0.6)), ((O, 0.52, 0.8), (T_, 0.46, 0.55)), ((S, 0.58, 0.8), (F, 0.6, 0.95)),
            ((G, 0.48, 0.78), (B_, 0.4, 0.56)), ((T_, 0.44, 0.52), (O, 0.42, 0.66)), ((S, 0.42, 0.56), (B_, 0.36, 0.5))]
    rows = {}

    def lamp(kd, s, px, zr, low=0.0):
        hot = float(r.choice([-0.8, -0.45, 0.1, 0.55, 1.0], p=[0.07, 0.13, 0.27, 0.33, 0.2])) + (0.0 if kd[0] == 'gongdeng' else 0.8)
        rows.setdefault((*kd, s), []).append((x + px, y + r.normal(0, 0.03), z + zr - 0.1 - low - 0.1 * r.random(), hot))
    for (a, b, n) in ((-inner, inner, 7), (-outer, -inner, 4), (inner, outer, 4)):
        for k in range(n):
            zr = Z[k]
            pole(mb, (a, 0.0, zr), (b, 0.0, zr + r.normal(0, 0.012)), 0.05, 0.045, r, mat=RED, sag=0.02)
            for e in (a, b):
                lash(mb, (e, 0, zr), 0.115, 'z', r, 3, 0.07)
            # hung from the middle outward, the kinds of the tier by turns, till the rail is full
            tier = TIER[(k + (0 if a == -inner else 2)) % 7]
            mid, half = (a + b) / 2, (b - a) / 2 - 0.16
            if k == 3 and a == -inner:                         # the great one, under the board of the sky
                lamp(('huagai', 'red'), 0.72, mid, zr)
                q = 0.72
            else:
                lamp(tier[0][0], tier[0][1], mid, zr)
                q = tier[0][2] / 2
            i = 1
            while True:
                kd, sz, wd = tier[i % len(tier)]
                if q + wd > half + 0.1:
                    break
                for sg in (-1, 1):
                    lamp(kd, sz * r.uniform(0.94, 1.06), mid + sg * (q + wd / 2) + r.normal(0, 0.03), zr, 0.12 * (i % 2))
                q += wd * r.uniform(0.96, 1.1)
                i += 1
            for px in np.linspace(a, b, int(round((b - a) / 1.28)) + 1)[1:-1]:      # thin uprights, from rail to rail
                if k + 1 < n:
                    pole(mb, (px, 0.05, zr), (px, 0.05, Z[k + 1]), 0.02, 0.018, r)
            for q in (-0.3, 0.3):
                L.append((x + mid + q * (b - a), y + (-0.3 if (k + (q > 0)) % 2 else 0.3), z + zr - 0.45))
            # a narrow valance of silk along the rail, in short looped lengths of changing colour
            if k:
                m = int(round((b - a) / 0.85))
                kn = np.linspace(a + 0.08, b - 0.08, m + 1)
                for sy in (-1, 1):
                    for i in range(m):
                        swag(mb, (kn[i], sy * 0.075, zr - 0.02), (kn[i + 1], sy * 0.075, zr - 0.02), 0.12 * r.uniform(0.8, 1.2), 0.06, (MADDER, OCHRE, GREEN, MADDER, INDIGO)[(i + 2 * k + (sy > 0)) % 5], r, SILK)
        zt = Z[n - 1]
        for zz, st, sg, sn in ((zt + 0.12, 0.2, 0.5, 0.8), (zt + 0.02, 0.26, 0.75, 0.5)):
            for sy in (-1, 1):
                xs = np.arange(a - 0.1, b + 0.11, st)
                boughs.append((np.stack([xs + r.normal(0, 0.04, len(xs)), np.full(len(xs), sy * 0.06), zz + r.normal(0, 0.03, len(xs))], 1), np.c_[r.normal(0, 0.35, len(xs)), np.full(len(xs), sy)], sn, sg))
        snow_roll(mb, a - 0.1, b + 0.1, 0.0, zt + 0.12, 0.36, 0.12, r)
        m = max(1, int(round((b - a) / 1.7)))
        kn = np.linspace(a + 0.1, b - 0.1, m + 1)
        for sy in (-1, 1):
            for i in range(m):
                swag(mb, (kn[i], sy * 0.1, z1 - 0.7), (kn[i + 1], sy * 0.1, z1 - 0.7), 0.3, 0.1, (MADDER, OCHRE, INDIGO)[(i + (sy > 0)) % 3], r, SILK)
            for i, e in enumerate(kn):
                rosette(mb, (e, sy * 0.13, z1 - 0.68), 0.17, (0.0, sy, 0.0), (OCHRE, MADDER, MADDER)[i % 3], r, SILK, tails=0.55)
        pole(mb, (a, 0.0, z1 - 0.68), (b, 0.0, z1 - 0.68), 0.045, 0.04, r, mat=RED)
    ob = mb.obj(name + '_frame', _slots(), C)
    ob.location = (x, y, z)
    B = Boughs(r)
    for q in boughs:
        B.lay(q[0] + (x, y, z), q[1], down=q[3] if len(q) > 3 else 0.1, scale=(0.5, 0.85), snow=q[2])
    B.build(name, C)
    for i, ((kind, col, s), P) in enumerate(sorted(rows.items())):
        P = np.array(P)
        dressing.hang(f'{name}_lan_{i}', P[:, :3], C, kind, col, s, seed + i, yaw=None, power=0.0, gain=P[:, 3], cord=0.04)
    dressing.light_rig(name + '_lights', np.array(L), C, dressing.LIGHT_COLORS['red'], 9.0)
    dressing.hang(name + '_lan_big', [(x, y, z + z1 - 1.0)], C, 'gongdeng', 'red', 0.8, seed + 9, yaw=0.0, power=16.0, cord=0.3)
