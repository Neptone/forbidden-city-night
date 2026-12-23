"""Tonight's snow, swept and shovelled: the low banks left along both kerbs of a swept way, the heaps waiting
for the carts, the clods that rolled off the shovel.

  bank(...)     the banks along one stretch of a straight north-south way (mesh added to an MB)
  clods(...)    the loose lumps, one instance per point collected by bank()

A bank is a height field over (y, distance from the kerb): cut by the spade on the side of the way, flat and
trampled on top, running out long and thin on the far side.  The outer slope is laid flatter than the moon
stands (it never gets under about 20 degrees), so the banks are drawn by their shading and not by a saw-toothed
shadow; the few tall things that do throw one are the heaps, a dozen metres and more apart."""
import math
import numpy as np
from .core import MB, grid, rng, instance, smoothstep, proto_coll
from . import mats

STEP = 0.17
D = np.array([-0.05, 0.03, 0.09, 0.15, 0.21, 0.28, 0.36, 0.46, 0.58, 0.72, 0.88, 1.05, 1.23, 1.42, 1.62, 1.83, 2.05, 2.28, 2.52, 2.78, 3.06, 3.4])


def noise1(r, s, step):
    """Smooth random numbers 0..1 along s (metres), one new value every `step` metres."""
    u = (s - s.min()) / step + r.random()
    c = r.random(int(u.max()) + 3)
    i = u.astype(int)
    f = u - i
    f = f * f * (3 - 2 * f)
    return c[i] * (1 - f) + c[i + 1] * f


def noise2(r, a, b, sa, sb):
    """The same over the grid a x b."""
    u, v = (a - a.min()) / sa + r.random(), (b - b.min()) / sb + r.random()
    c = r.random((int(u.max()) + 3, int(v.max()) + 3))
    i, j = u.astype(int), v.astype(int)
    f, g = u - i, v - j
    f, g = (f * f * (3 - 2 * f))[:, None], (g * g * (3 - 2 * g))[None, :]
    i, j = i[:, None], j[None, :]
    return (c[i, j] * (1 - f) + c[i + 1, j] * f) * (1 - g) + (c[i, j + 1] * (1 - f) + c[i + 1, j + 1] * f) * g


def stretches(lo, hi, skip):
    """What is left of lo..hi once the skipped spans are taken out."""
    out, a = [], lo
    for s0, s1 in sorted((min(s), max(s)) for s in skip):
        if s1 <= a or s0 >= hi:
            continue
        if s0 > a:
            out.append((a, s0))
        a = max(a, s1)
    if a < hi:
        out.append((a, hi))
    return out


def bank(mb, hw, y0, y1, z, mat, seed=0, skip=(), lumps=None, height=1.0):
    """Banks along both kerbs (x = ±hw) from y0 to y1.  `lumps`: a list that receives the loose clods
    as (x, y, z, radius)."""
    r = rng(seed + 900)
    for sx in (-1, 1):
        for (a, b) in stretches(min(y0, y1), max(y0, y1), skip):
            if b - a < 4.0:
                continue
            ys = np.linspace(a, b, int((b - a) / STEP) + 1)
            # both ends run out to nothing over a couple of metres
            end = smoothstep(0.0, 2.6, ys - a) * smoothstep(0.0, 2.6, b - ys)
            crest = (0.09 + 0.17 * noise1(r, ys, 6.5) + 0.09 * noise1(r, ys, 2.1)) * height
            # trodden down where people stepped over
            for yc in np.arange(a + r.uniform(3, 12), b - 3, 17.0):
                yc += r.uniform(-5, 5)
                crest = crest * (1 - r.uniform(0.7, 0.92) * np.exp(-((ys - yc) / r.uniform(0.6, 1.1)) ** 2))
            # the cut: a wandering line, square facets one spade wide, each set a little in or out and askew
            edges = a - 0.4 + np.cumsum(r.uniform(0.28, 0.42, int((b - a) / 0.28) + 4))
            k = np.searchsorted(edges, ys)
            mid = np.r_[a - 0.2, 0.5 * (edges[1:] + edges[:-1]), b + 0.2][np.clip(k, 0, len(edges))]
            facet = r.uniform(-0.035, 0.035, len(edges) + 1)[np.clip(k, 0, len(edges))] + \
                r.uniform(-0.16, 0.16, len(edges) + 1)[np.clip(k, 0, len(edges))] * (ys - mid)
            cut = 0.05 + 0.3 * noise1(r, ys, 11.0) ** 2 + 0.07 * noise1(r, ys, 2.6) + facet
            face = 0.09 + 0.2 * noise1(r, ys, 2.4) ** 1.5
            top = 0.22 + 0.6 * noise1(r, ys, 3.4)
            out = 0.4 + 3.3 * crest
            d = D[None, :] - cut[:, None]
            up = smoothstep(0.0, 1.0, d / face[:, None])
            dn = 1.0 - smoothstep(0.0, 1.0, (d - face[:, None] - top[:, None]) / out[:, None])
            h = crest[:, None] * up * dn
            rough = (0.075 * (noise2(r, ys, D, 0.62, 0.5) - 0.5) + 0.034 * (noise2(r, ys, D, 0.27, 0.22) - 0.5)) * \
                np.minimum(1.0, crest / 0.16)[:, None]
            h = h + rough * up * dn
            # heaps thrown up for the carts: one side, then the other
            yh = a + r.uniform(5, 12) + (6.5 if sx > 0 else 0.0)
            while yh < b - 4.0:
                H, R = r.uniform(0.38, 0.66) * height, r.uniform(1.0, 1.35)
                dc, ry = r.uniform(1.35, 1.9), R * r.uniform(1.0, 1.45)
                rho = np.sqrt(((ys[:, None] - yh) / ry) ** 2 + ((D[None, :] - dc) / R) ** 2)
                ang = np.arctan2(D[None, :] - dc, ys[:, None] - yh)
                rho = rho * (1 + 0.09 * np.sin(3 * ang + yh) + 0.06 * np.sin(5 * ang + 2 * yh))
                hh = H * (1 - np.clip(rho, 0, 1) ** 1.35) * (1 + 0.35 * (noise2(r, ys, D, 0.5, 0.45) - 0.5))
                hh = np.minimum(hh, H * (0.8 + 0.1 * np.sin(2.1 * ang + yh)))                      # its top knocked flat
                h = np.log(np.exp(16 * h) + np.exp(16 * hh) - 1.0) / 16
                if lumps is not None:
                    for _ in range(int(r.integers(7, 14))):
                        t, q = r.uniform(0, 2 * math.pi), r.uniform(0.55, 1.25)
                        lumps.append((sx * (hw + max(dc + R * q * math.sin(t), 0.1)), yh + ry * q * math.cos(t),
                                      z + float(H * max(1 - q ** 1.35, 0.0)), r.uniform(0.045, 0.13)))
                yh += r.uniform(12.0, 21.0)
            h = h * end[:, None]
            P = np.zeros((len(ys), len(D), 3))
            P[..., 0] = sx * (hw + D[None, :])
            P[..., 1] = ys[:, None]
            P[..., 2] = z + h - 0.035 * (h < 0.004)                          # where there is no bank it dips under the ground
            grid(mb, P, mat=mat, smooth=True, flip=(sx > 0))
            if lumps is not None:
                n = int((b - a) * 1.5)
                yy = r.uniform(a + 1.5, b - 1.5, n)
                i = np.clip(((yy - a) / (b - a) * (len(ys) - 1)).astype(int), 0, len(ys) - 1)
                near = r.random(n) < 0.42                                    # crumbs at the foot of the cut, the rest behind
                dd = np.where(near, cut[i] + r.normal(-0.03, 0.09, n), cut[i] + face[i] + r.random(n) ** 0.8 * (top[i] + out[i]))
                rr = np.where(near, r.uniform(0.022, 0.06, n), r.uniform(0.03, 0.1, n) * (0.7 + crest[i] * 1.6))
                dd = np.clip(dd, -0.12, 3.2)
                j = np.clip(np.searchsorted(D, dd), 0, len(D) - 1)
                lumps += [(sx * (hw + q), y_, z + float(hz), rad) for q, y_, hz, rad in zip(dd, yy, np.maximum(h[i, j], 0.0) * 0.96, rr)]


def _proto_clod(v):
    from . import dressing

    def make():
        r = rng(4100 + v)
        mb = MB()
        dressing.boulder(mb, (0, 0, 0.25), (1.0, r.uniform(0.7, 1.0), r.uniform(0.55, 0.8)), r, n=10, cuts=5)
        return mb.obj(f'proto_clod_{v}', [mats.mat('snow_bank')], proto_coll())
    return dressing._p(('clod', v), make)


def clods(name, L, C, seed=5):
    """The loose lumps gathered by bank(), as instances of a few prototypes."""
    from .core import quat_z
    L = np.asarray(L, float).reshape(-1, 4)
    r = rng(seed)
    k = r.integers(0, 4, len(L))
    for v in range(4):
        S = L[k == v]
        if len(S):
            instance(f'{name}_{v}', _proto_clod(v), S[:, :3], quat_z(r.uniform(0, 2 * math.pi, len(S))), S[:, 3], C)
    return len(L)
