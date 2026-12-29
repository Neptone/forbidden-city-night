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

STEP, STEP_NEAR = 0.17, 0.08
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


def slabs(r, a, b, size):
    """The grid a x b laid with flat pieces about `size` across, each at its own height (-0.5..0.5) and tilted its own way: the
    creases between them are sharp, where noise2 only rolls."""
    na, nb = int((a.max() - a.min()) / size) + 4, int((b.max() - b.min()) / size) + 4
    jx, jy, hz, tx, ty = r.random((na, nb)), r.random((na, nb)), r.uniform(-0.5, 0.5, (na, nb)), r.normal(0, 0.55, (na, nb)), r.normal(0, 0.55, (na, nb))
    U, W = np.meshgrid((a - a.min()) / size + 1, (b - b.min()) / size + 1, indexing='ij')
    i0, j0 = np.floor(U).astype(int), np.floor(W).astype(int)
    best, out = np.full(U.shape, 9.0), np.zeros(U.shape)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = np.clip(i0 + di, 0, na - 1), np.clip(j0 + dj, 0, nb - 1)
            dx, dy = U - (i + jx[i, j]), W - (j + jy[i, j])
            q = dx * dx + dy * dy
            near = q < best
            best = np.where(near, q, best)
            out = np.where(near, hz[i, j] + tx[i, j] * dx + ty[i, j] * dy, out)
    return np.clip(out, -0.9, 0.9)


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


def bank(mb, hw, y0, y1, z, mat, seed=0, skip=(), lumps=None, height=1.0, close=(), crumbs=()):
    """Banks along both kerbs (x = ±hw) from y0 to y1: a low ridge of broken snow thrown up by the shovel, never a
    smooth dune.  `lumps`: a list that receives the loose clods as (x, y, z, radius); `close`: stretches of y seen
    from near by, which get all of them (elsewhere a third); `crumbs`: stretches the camera passes within a few paces, where
    every hollow has its crumbs as well."""
    r = rng(seed + 900)
    for sx in (-1, 1):
        for (a, b) in stretches(min(y0, y1), max(y0, y1), skip):
            if b - a < 4.0:
                continue
            ys, q = [], a                                                    # finer where it is seen from near by
            while q < b:
                ys.append(q)
                q += STEP_NEAR if any(c0 < q < c1 for (c0, c1) in close) else STEP
            ys = np.array(ys + [b])
            at = lambda y_: np.clip(np.searchsorted(ys, y_) - 1, 0, len(ys) - 1)      # noqa: E731
            # both ends run out to nothing over a couple of metres
            end = smoothstep(0.0, 2.6, ys - a) * smoothstep(0.0, 2.6, b - ys)
            # (it rises and falls over several paces: with a crest every metre a low light from behind made ribs of it)
            crest = (0.115 + 0.11 * noise1(r, ys, 6.0) + 0.035 * noise1(r, ys, 1.7)) * height
            # who worked here: 0 the broom - a low, smooth roll of powder with a few crumbs on it; 1 the shovel - a high broken ridge of
            # slabs and clods.  It changes every few paces (lump beside lump of one size, all the way along, read as a rope)
            dug = smoothstep(0.32, 0.68, noise1(r, ys, 6.5))
            crest = crest * (0.55 + 0.75 * dug)
            # trodden down where people stepped over
            open_ = np.ones(len(ys))
            for yc in np.arange(a + r.uniform(3, 12), b - 3, 21.0):
                yc += r.uniform(-7, 7)
                open_ *= 1 - r.uniform(0.82, 1.0) * np.exp(-((ys - yc) / r.uniform(0.6, 1.2)) ** 4)
            crest = crest * open_
            # the cut: a wandering line, a few strokes of the spade run into one another and the next set in or out and askew (all of
            # one width they read as a kerb of dressed stones)
            edges = a - 0.4 + np.cumsum(np.clip(r.gamma(1.7, 0.4, int((b - a) / 0.3) + 6), 0.17, 2.2))
            k = np.searchsorted(edges, ys)
            mid = np.r_[a - 0.2, 0.5 * (edges[1:] + edges[:-1]), b + 0.2][np.clip(k, 0, len(edges))]
            facet = r.normal(0, 0.02, len(edges) + 1)[np.clip(k, 0, len(edges))] + \
                (r.uniform(-0.05, 0.05, len(edges) + 1) * (r.random(len(edges) + 1) < 0.3))[np.clip(k, 0, len(edges))] * (ys - mid) * dug
            cut = -0.02 + 0.2 * noise1(r, ys, 9.0) ** 2 + 0.13 * noise1(r, ys, 2.4) + facet
            # cut nearly upright by most strokes, slumped where the next one broke it down
            # (how far each part is broken down changes over a few paces and never from one stroke to the next: with a new face every
            # half metre a low light from behind drew slanting ribs across the bank)
            face = 0.12 + 0.55 * smoothstep(0.3, 0.8, noise1(r, ys, 3.1)) + 0.05 * noise1(r, ys, 0.9)
            top = 0.12 + 0.4 * noise1(r, ys, 3.7)
            out = 0.4 + 2.4 * crest
            d = D[None, :] - cut[:, None]
            up = smoothstep(0.0, 1.0, d / face[:, None])
            dn = 1.0 - smoothstep(0.0, 1.0, (d - face[:, None] - top[:, None]) / out[:, None])
            h = crest[:, None] * up * dn * (1 - 0.5 * dug)[:, None]
            # where men dug it lies as it was thrown, shovel by shovel: heap beside heap, the later over the earlier, each let fall from its own
            # height and slid out its own way, flat on top where the blade's load came down in one piece (one ridge of one width with a
            # rough skin was a strip of torn foam)
            yt = a + r.uniform(0.2, 0.8)
            while yt < b - 0.4:
                i = int(at(yt))
                if r.random() < dug[i] and open_[i] > 0.5:
                    big_ = r.random() ** 1.6
                    ry, rd, H = 0.3 + 0.62 * big_, 0.34 + 0.6 * big_ * r.uniform(0.7, 1.3), crest[i] * r.uniform(0.62, 1.0) * (0.75 + 0.62 * big_)
                    dc = cut[i] + face[i] * 0.55 + r.uniform(0.02, 0.85) * (0.5 + 0.7 * top[i] / 0.32) * rd
                    i0, i1 = np.searchsorted(ys, (yt - 1.25 * ry, yt + 1.25 * ry))
                    if i1 - i0 > 2:
                        u_, w_ = (ys[i0:i1, None] - yt) / ry, (D[None, :] - dc) / rd
                        an = np.arctan2(w_, u_)
                        q_ = np.hypot(u_, w_) * (1 + 0.1 * np.sin(2 * an + 7 * yt) + 0.08 * np.sin(5 * an + 3 * yt))
                        hh = H * (1 - np.clip(q_, 0, 1.0) ** r.uniform(1.15, 1.7))
                        if r.random() < 0.5:                                         # (a load that kept the blade's shape: one slanting plane)
                            t_ = r.uniform(0, 2 * math.pi)
                            hh = np.minimum(hh, H * (r.uniform(0.45, 0.75) + r.uniform(0.15, 0.4) * (np.cos(t_) * u_ + np.sin(t_) * w_)))
                        h[i0:i1] = np.log(np.exp(34 * h[i0:i1]) + np.exp(34 * np.maximum(hh, 0.0) * up[i0:i1]) - 1.0) / 34
                yt += r.gamma(2.2, 0.17)
            # and what flew past it lies about behind, thin and soft, a good pace wider here than there
            h = h + (0.045 * noise1(r, ys, 2.2) * open_)[:, None] * up * np.exp(-(d / (0.7 + 1.5 * noise1(r, ys, 3.3))[:, None]) ** 2)
            # broken into slabs of every size, lying every way, crumbled between them (rolling waves of one length, lit from the side, were
            # piped icing)
            big = noise1(r, ys, 2.7)[:, None]
            plates = slabs(r, ys, D, 0.74) * (0.25 + 1.1 * big) + 0.62 * slabs(r, ys, D, 0.36) * (1.3 - 0.8 * big)
            rough = (0.05 * plates + 0.03 * (noise2(r, ys, D, 0.37, 0.3) - 0.5) + 0.022 * (noise2(r, ys, D, 0.19, 0.17) - 0.5)) * \
                (np.minimum(1.0, crest / 0.14) * (0.18 + 1.1 * dug))[:, None]
            h = np.maximum(h + rough * up * np.minimum(1.0, h / 0.09), 0.0)
            # heaps left for the carts, here and there: one side, then the other
            piles = []
            yh = a + r.uniform(9, 20) + (13.0 if sx > 0 else 0.0)
            while yh < b - 4.0:
                if any(c0 - 4 < yh < c1 + 4 for (c0, c1) in close):         # (not where the camera comes down among them)
                    yh = max(c1 for (c0, c1) in close if c0 - 4 < yh < c1 + 4) + r.uniform(4.5, 12.0)
                    continue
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
            P[..., 2] = z + h - 0.035 * (h < 0.012)                          # where there is no bank it dips under the ground
            grid(mb, P, mat=mat, smooth=True, flip=(sx > 0))
            if lumps is None:
                continue
            # the clods the ridge is made of, thick on the crest and rolling off behind; crumbs on the stone
            n = int((b - a) * 40.0)
            yy = r.uniform(a + 1.0, b - 1.0, n)
            i = at(yy)
            kind = r.random(n)
            dd = np.where(kind < 0.3, cut[i] + r.normal(-0.05, 0.12, n), cut[i] + face[i] * r.uniform(0.3, 1.0, n) + r.random(n) ** 1.7 * (top[i] + out[i] * 1.25))
            rr = np.where(kind < 0.3, r.uniform(0.01, 0.036, n), np.clip(0.036 * np.exp(r.normal(0, 0.82, n)), 0.012, 0.2) * (0.55 + 2.2 * crest[i]))
            use = r.random(n) < 0.14 + 0.86 * dug[i]                          # (few where the broom went)
            yy, dd, rr = yy[use], dd[use], rr[use]
            for (yh, dc, R, ry) in piles:                                    # and heaped on the heaps
                m = int(r.integers(26, 44))
                t, q = r.uniform(0, 2 * math.pi, m), r.random(m) ** 0.7 * 1.3
                yy = np.r_[yy, yh + ry * q * np.cos(t)]
                dd = np.r_[dd, dc + R * q * np.sin(t)]
                rr = np.r_[rr, np.clip(0.06 * np.exp(r.normal(0, 0.5, m)), 0.02, 0.14)]
            # and the blocks the spade cut out whole and tipped on top, edge up, lying across one another - by twos and threes, where men dug
            for yb in np.arange(a + 1.5, b - 1.5, 0.9):
                i = at(yb)
                if r.random() > 0.8 * dug[i] * min(1.0, crest[i] / 0.12):
                    continue
                m = int(r.integers(1, 4))
                q = yb + r.normal(0, 0.22, m)
                i = at(q)
                yy, dd = np.r_[yy, q], np.r_[dd, cut[i] + face[i] * r.uniform(0.5, 1.0, m) + r.uniform(0.0, 0.8, m) * top[i]]
                rr = np.r_[rr, r.uniform(0.06, 0.115, m)]
            # and close by the lens the crumbs, thousands of them: in every hollow, and thickest where the cut face shed them
            for (c0, c1) in crumbs:
                lo, hi = max(a + 0.6, c0), min(b - 0.6, c1)
                if hi <= lo:
                    continue
                m = int((hi - lo) * 190.0)
                q = r.uniform(lo, hi, m)
                i = at(q)
                m = r.random(m) < 0.25 + 0.75 * dug[i]
                q, i = q[m], i[m]
                foot = r.random(len(q)) < 0.4
                yy, dd = np.r_[yy, q], np.r_[dd, np.where(foot, cut[i] + np.abs(r.normal(0, 0.09, len(q))) - 0.07, cut[i] + face[i] * 0.4 + r.random(len(q)) ** 1.4 * (top[i] + out[i] * 1.1))]
                rr = np.r_[rr, np.clip(0.0125 * np.exp(r.normal(0, 0.55, len(q))), 0.005, 0.04)]
            i = at(yy)
            dd = np.clip(dd, -0.32, 3.3)
            j = np.clip(np.searchsorted(D, dd), 0, len(D) - 1)
            hz = np.maximum(h[i, j], 0.0)
            near = np.zeros(len(yy), bool)
            for (c0, c1) in close:
                near |= (yy > c0) & (yy < c1)
            keep = near | (r.random(len(yy)) < 0.09)
            # (the big ones lie half buried in what fell with them)
            lumps += [(sx * (hw + q), y_, z + float(g) + (0.12 - min(0.45, 5.0 * float(rad))) * float(rad), float(rad)) for q, y_, g, rad in zip(dd[keep], yy[keep], hz[keep], rr[keep])]


def crisp(ob, angle=0.5):
    """Break the smooth shading of a mesh wherever two faces meet at more than `angle` (radians): a lump that was cut or broken
    has edges."""
    ob.data.set_sharp_from_angle(angle=angle)
    return ob


def _proto_clod(v):
    """A lump of packed snow as the shovel breaks it: blocky, with flat faces and sharp arrises where the spade
    went through, the rest crumbled."""
    from . import dressing

    def make():
        import bmesh
        slab = v >= 7                                      # a plate of the crust, lying at a slant as it slid off the shovel
        r = rng(4100 + v)
        p = r.normal(size=(46, 3))
        p = p / (np.sum(np.abs(p) ** 3.6, 1) ** (1 / 3.6))[:, None]               # (toward a box)
        p = p * r.uniform(0.86, 1.04, (46, 1)) * ((1.25, r.uniform(0.8, 1.1), r.uniform(0.34, 0.46)) if slab else (1.0, r.uniform(0.62, 0.95), r.uniform(0.5, 0.75)))
        for _ in range(2):                                                          # broken corners (a third cut, or a deeper one, made splinters of rock of them)
            u = r.normal(size=3)
            u /= np.linalg.norm(u)
            p = p - np.maximum(p @ u - r.uniform(0.55, 0.75), 0.0)[:, None] * u
        bm = bmesh.new()
        for q in p:
            bm.verts.new(q)
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bmesh.ops.delete(bm, geom=[w for w in bm.verts if not w.link_faces], context='VERTS')
        # it is snow and not stone: the arrises crumble a little, the faces are grainy - but they stay faces (rounded any further, a
        # bank of them was a row of dollops of cream)
        bmesh.ops.dissolve_limit(bm, angle_limit=0.42, verts=bm.verts, edges=bm.edges)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.06, segments=2, affect='EDGES', clamp_overlap=True)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        for _ in range(2):
            bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if e.calc_length() > 0.26], cuts=1)
            bmesh.ops.triangulate(bm, faces=bm.faces)
        V = np.array([w.co[:] for w in bm.verts])
        K, ph = r.normal(size=(9, 3)) * np.r_[[2.5] * 3, [7.0] * 3, [15.0] * 3][:, None], r.uniform(0, 6.3, 9)
        g = np.sin(V @ K.T + ph) @ np.r_[[0.03] * 3, [0.028] * 3, [0.018] * 3]
        V = V * (1.0 + g + r.normal(0, 0.016, len(V)))[:, None]
        if slab:
            a, c = r.uniform(0.15, 0.75), r.uniform(-0.3, 0.3)
            V = V @ np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]]) @ np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
        bm.verts.index_update()
        mb = MB()
        mb.add(V, [tuple(w.index for w in f.verts) for f in bm.faces], mat=0, smooth=True)
        bm.free()
        return crisp(mb.obj(f'proto_clod_{v}', [mats.mat('snow_clod')], proto_coll()), 0.75)
    return dressing._p(('clod', v), make)


def clods(name, L, C, seed=5):
    """The loose lumps gathered by bank(), as instances of a few prototypes."""
    from .core import quat_z
    L = np.asarray(L, float).reshape(-1, 4)
    r = rng(seed)
    k = r.choice(11, len(L), p=[0.13] * 7 + [0.0225] * 4)                    # (few plates of the crust: many of them were a heap of slates)
    for v in range(11):
        S = L[k == v]
        if len(S):
            # (each as it fell: turned any way, and tipped)
            Q, t, u = quat_z(r.uniform(0, 2 * math.pi, len(S))), 0.5 * r.normal(0, 0.5, len(S)), r.uniform(0, 2 * math.pi, len(S))
            w, x, y = np.cos(t), np.sin(t) * np.cos(u), np.sin(t) * np.sin(u)
            Q = np.c_[w * Q[:, 0], x * Q[:, 0] + y * Q[:, 3], y * Q[:, 0] - x * Q[:, 3], w * Q[:, 3]]
            instance(f'{name}_{v}', _proto_clod(v), S[:, :3], Q, S[:, 3], C)
    return len(L)
