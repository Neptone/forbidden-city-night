"""Tonight's snow, swept and shovelled: the low banks left along both kerbs of a swept way, the heaps waiting
for the carts, the clods that rolled off the shovel.

  bank(...)     the banks along one stretch of a straight north-south way (mesh added to an MB)
  clods(...)    the loose lumps, one instance per point collected by bank()

A bank is a height field over (y, distance from the kerb) - cut by the spade on the side of the way, lumpy on top,
running out thin on the far side - with the clods it was thrown up from lying on and about it."""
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


def bank(mb, hw, y0, y1, z, mat, seed=0, skip=(), lumps=None, height=1.0, close=()):
    """Banks along both kerbs (x = ±hw) from y0 to y1: a low ridge of broken snow thrown up by the shovel, never a
    smooth dune.  `lumps`: a list that receives the loose clods as (x, y, z, radius); `close`: stretches of y seen
    from near by, which get all of them (elsewhere a third)."""
    r = rng(seed + 900)
    for sx in (-1, 1):
        for (a, b) in stretches(min(y0, y1), max(y0, y1), skip):
            if b - a < 4.0:
                continue
            ys = np.linspace(a, b, int((b - a) / STEP) + 1)
            # both ends run out to nothing over a couple of metres
            end = smoothstep(0.0, 2.6, ys - a) * smoothstep(0.0, 2.6, b - ys)
            crest = (0.1 + 0.11 * noise1(r, ys, 5.0) + 0.07 * noise1(r, ys, 1.3)) * height
            # trodden down where people stepped over
            for yc in np.arange(a + r.uniform(3, 12), b - 3, 21.0):
                yc += r.uniform(-7, 7)
                crest = crest * (1 - r.uniform(0.7, 0.92) * np.exp(-((ys - yc) / r.uniform(0.6, 1.1)) ** 2))
            # the cut: a wandering line, facets one spade wide, each set in or out and askew, the face leaning back
            edges = a - 0.4 + np.cumsum(r.uniform(0.26, 0.4, int((b - a) / 0.26) + 4))
            k = np.searchsorted(edges, ys)
            mid = np.r_[a - 0.2, 0.5 * (edges[1:] + edges[:-1]), b + 0.2][np.clip(k, 0, len(edges))]
            facet = r.uniform(-0.055, 0.055, len(edges) + 1)[np.clip(k, 0, len(edges))] + \
                r.uniform(-0.2, 0.2, len(edges) + 1)[np.clip(k, 0, len(edges))] * (ys - mid)
            cut = -0.02 + 0.2 * noise1(r, ys, 9.0) ** 2 + 0.12 * noise1(r, ys, 1.9) + facet
            face = 0.16 + 0.26 * noise1(r, ys, 1.7)
            top = 0.08 + 0.4 * noise1(r, ys, 2.6)
            out = 0.4 + 2.4 * crest
            d = D[None, :] - cut[:, None]
            up = smoothstep(0.0, 1.0, d / face[:, None])
            dn = 1.0 - smoothstep(0.0, 1.0, (d - face[:, None] - top[:, None]) / out[:, None])
            h = crest[:, None] * up * dn
            rough = (0.1 * (noise2(r, ys, D, 0.5, 0.4) - 0.5) + 0.075 * (noise2(r, ys, D, 0.22, 0.19) - 0.5)) * \
                np.minimum(1.0, crest / 0.14)[:, None]
            h = np.maximum(h + rough * up * dn, 0.0)
            # heaps left for the carts, here and there: one side, then the other
            piles = []
            yh = a + r.uniform(9, 20) + (13.0 if sx > 0 else 0.0)
            while yh < b - 4.0:
                H, R = r.uniform(0.3, 0.52) * height, r.uniform(0.75, 1.05)
                dc, ry = r.uniform(1.1, 1.5), R * r.uniform(1.0, 1.4)
                rho = np.sqrt(((ys[:, None] - yh) / ry) ** 2 + ((D[None, :] - dc) / R) ** 2)
                ang = np.arctan2(D[None, :] - dc, ys[:, None] - yh)
                rho = rho * (1 + 0.12 * np.sin(3 * ang + yh) + 0.09 * np.sin(5 * ang + 2 * yh))
                hh = H * (1 - np.clip(rho, 0, 1) ** 1.2) * (1 + 0.6 * (noise2(r, ys, D, 0.42, 0.36) - 0.5) + 0.35 * (noise2(r, ys, D, 0.2, 0.18) - 0.5))
                h = np.log(np.exp(16 * h) + np.exp(16 * hh) - 1.0) / 16
                piles.append((yh, dc, R, ry))
                yh += r.uniform(24.0, 44.0)
            h = h * end[:, None]
            P = np.zeros((len(ys), len(D), 3))
            P[..., 0] = sx * (hw + D[None, :])
            P[..., 1] = ys[:, None]
            P[..., 2] = z + h - 0.035 * (h < 0.004)                          # where there is no bank it dips under the ground
            grid(mb, P, mat=mat, smooth=True, flip=(sx > 0))
            if lumps is None:
                continue
            # the clods the ridge is made of, thick on the crest and rolling off behind; crumbs on the stone
            n = int((b - a) * 11.0)
            yy = r.uniform(a + 1.0, b - 1.0, n)
            i = np.clip(((yy - a) / (b - a) * (len(ys) - 1)).astype(int), 0, len(ys) - 1)
            kind = r.random(n)
            dd = np.where(kind < 0.24, cut[i] + r.normal(-0.05, 0.12, n), cut[i] + face[i] * r.uniform(0.3, 1.0, n) + r.random(n) ** 1.7 * (top[i] + out[i] * 1.25))
            rr = np.where(kind < 0.24, r.uniform(0.012, 0.042, n), np.clip(0.062 * np.exp(r.normal(0, 0.5, n)), 0.02, 0.19) * (0.6 + 2.6 * crest[i]))
            for (yh, dc, R, ry) in piles:                                    # and heaped on the heaps
                m = int(r.integers(26, 44))
                t, q = r.uniform(0, 2 * math.pi, m), r.random(m) ** 0.7 * 1.3
                yy = np.r_[yy, yh + ry * q * np.cos(t)]
                dd = np.r_[dd, dc + R * q * np.sin(t)]
                rr = np.r_[rr, np.clip(0.085 * np.exp(r.normal(0, 0.45, m)), 0.03, 0.2)]
            i = np.clip(((yy - a) / (b - a) * (len(ys) - 1)).astype(int), 0, len(ys) - 1)
            dd = np.clip(dd, -0.32, 3.3)
            j = np.clip(np.searchsorted(D, dd), 0, len(D) - 1)
            hz = np.maximum(h[i, j], 0.0)
            near = np.zeros(len(yy), bool)
            for (c0, c1) in close:
                near |= (yy > c0) & (yy < c1)
            keep = near | (r.random(len(yy)) < 0.33)
            lumps += [(sx * (hw + q), y_, z + float(g) + 0.12 * float(rad), float(rad)) for q, y_, g, rad in zip(dd[keep], yy[keep], hz[keep], rr[keep])]


def _proto_clod(v):
    """A lump of packed snow as the shovel breaks it: blocky, with flat faces and sharp arrises where the spade
    went through, the rest crumbled."""
    from . import dressing

    def make():
        import bmesh
        r = rng(4100 + v)
        p = r.normal(size=(46, 3))
        p = p / (np.sum(np.abs(p) ** 3.6, 1) ** (1 / 3.6))[:, None]               # (toward a box)
        p = p * r.uniform(0.86, 1.04, (46, 1)) * (1.0, r.uniform(0.62, 0.95), r.uniform(0.45, 0.72))
        for _ in range(3):                                                          # spade cuts
            u = r.normal(size=3)
            u /= np.linalg.norm(u)
            p = p - np.maximum(p @ u - r.uniform(0.42, 0.6), 0.0)[:, None] * u
        bm = bmesh.new()
        for q in p:
            bm.verts.new(q)
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bmesh.ops.delete(bm, geom=[w for w in bm.verts if not w.link_faces], context='VERTS')
        bm.verts.index_update()
        mb = MB()
        mb.add(np.array([w.co[:] for w in bm.verts]), [tuple(w.index for w in f.verts) for f in bm.faces], mat=0, smooth=False)
        bm.free()
        return mb.obj(f'proto_clod_{v}', [mats.mat('snow_bank')], proto_coll())
    return dressing._p(('clod', v), make)


def clods(name, L, C, seed=5):
    """The loose lumps gathered by bank(), as instances of a few prototypes."""
    from .core import quat_z
    L = np.asarray(L, float).reshape(-1, 4)
    r = rng(seed)
    k = r.integers(0, 7, len(L))
    for v in range(7):
        S = L[k == v]
        if len(S):
            instance(f'{name}_{v}', _proto_clod(v), S[:, :3], quat_z(r.uniform(0, 2 * math.pi, len(S))), S[:, 3], C)
    return len(L)
