"""Top-down sun / shelter map of the palace, for snow that lies where it really would.

A few days after a snowfall the snow is gone from the sunny courts but lingers in the shade of
walls and halls, and none ever fell under the eaves.  This bakes, once per build:

  R  winter daytime sun: three low suns (SE, S, SW, 30 deg up) - 1 = sunlit flat ground, 0 = shade
  G  shelter: one sun straight overhead - 1 = open to the sky, 0 = under a roof or a tree canopy
  B  footfall: 1 = snow trodden and churned where people stood or walked (fc.people.FOOTFALL)

The same render also records the height of the top surface (in its blue channel, before the
footfall replaces it), from which drifts() heaps snow against the foot of every wall, terrace and
gate the night wind has blown it into.

with an orthographic camera looking straight down.  Roofs, brackets and trees are hidden from the
camera but still cast shadows, so the map records the ground (or terrace, or wall top) beneath
them.  Materials sample it by world XY (see mats._snow_field)."""
import os
import math
import numpy as np
import bpy
from mathutils import Vector
from . import tex

X0, X1, Y0, Y1 = -430.0, 430.0, -2110.0, 900.0
RES = 0.5                     # metres per pixel
NAME = os.environ.get('FC_MAP', 'shade_map') + '.png'      # (a test run beside another gives itself a map of its own)
OCCLUDE_ONLY = ('_roof', '_roofsnow', '_pavroof', '_cross', '_dg1', '_dg2')
TREES = ('pine', 'cypress', 'juniper', 'ancient', 'bare', 'willow', 'trees')          # (a kind forgotten here is a wall: the snow drifted round its crown and broke off black beneath it)
LOW = ('Lake_stones', 'Garden_kerbs')            # (things that shade the snow round them, but against which none is heaped)
SKIP = ('MoonDisc', 'Distant_hills', 'Aoshan_haze')
SHADED = ('_roofsnow', '_leaves')               # (the ground sees none of these: the tiles under the snow shade it as well, the doors stand under their eaves)


# Where many have gone, every step of theirs: a map of its own for the courts along the axis, five times as fine (steps(), the shader's _foot).
STEPS = NAME.replace('shade', 'foot') if 'shade' in NAME else 'foot_' + NAME
SX0, SX1, SY0, SY1, SRES = -130.0, 130.0, -1262.0, 520.0, 0.1


def path(name=None):
    return os.path.join(tex.CACHE, name or NAME)


def ensure_placeholder():
    """Materials load the maps by path; write neutral ones if they have never been baked."""
    q = path(STEPS)
    if not os.path.exists(q):
        from PIL import Image
        os.makedirs(os.path.dirname(q), exist_ok=True)
        Image.new('L', (4, 4), 0).save(q)
    p = path()
    if os.path.exists(p):
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    im = bpy.data.images.new('shade_map_tmp', 4, 4, alpha=False)
    im.pixels.foreach_set(np.tile(np.array([0.6, 1.0, 0.0, 1.0], np.float32), 16))
    im.filepath_raw = p
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)


def _box_blur(a, r, axis):
    if r <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def blur(a, sigma_px):
    """Gaussian-ish blur: three box passes per axis."""
    r = int(round((math.sqrt(4 * sigma_px * sigma_px + 1) - 1) / 2))
    for _ in range(3):
        a = _box_blur(a, r, 0)
        a = _box_blur(a, r, 1)
    return a


def _sun(name, az, el, color, energy, C):
    L = bpy.data.lights.new(name, 'SUN')
    L.color = color
    L.energy = energy
    L.angle = math.radians(3.0)
    ob = bpy.data.objects.new(name, L)
    C.objects.link(ob)
    d = Vector((math.sin(math.radians(az)) * math.cos(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el)),
                math.sin(math.radians(el))))
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    return ob


_WANDER = {}


def _wander_maps():
    """How far the ground's tracks stray from the straight line, in metres: two smooth random maps, x and y."""
    if not _WANDER:
        w, h = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
        rg = np.random.default_rng(1644)

        def drift(sigma, amp):
            q = blur(rg.standard_normal((h, w)).astype(np.float32), sigma / RES)
            return q * (amp / float(q.std()))
        for k in 'xy':
            _WANDER[k] = drift(2.4, 0.26) + drift(0.8, 0.09)
    return _WANDER['x'], _WANDER['y']


def wander(P, turn=None):
    """Points of a straight track moved to where trample() has painted them.  With `turn` (headings), a third column: the
    headings of the bent track."""
    if len(P) == 0:
        return np.zeros((0, 2 if turn is None else 3))
    wx, wy = _wander_maps()

    def at(Q):
        u, v = np.clip((Q[:, 0] - X0) / RES - 0.5, 0, wx.shape[1] - 1.001), np.clip((Q[:, 1] - Y0) / RES - 0.5, 0, wx.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        u, v = u - i, v - j
        return np.stack([(m[j, i] * (1 - u) + m[j, i + 1] * u) * (1 - v) + (m[j + 1, i] * (1 - u) + m[j + 1, i + 1] * u) * v for m in (wx, wy)], 1)

    def bent(Q):
        R = Q - at(Q)
        return Q - at(R)                                    # (twice: the map is read where the point ends up)
    P = np.asarray(P, float)
    A = bent(P)
    if turn is None:
        return A
    d = 0.8 * np.stack([-np.sin(turn), np.cos(turn)], 1)
    v = bent(P + d) - bent(P - d)
    return np.c_[A, np.arctan2(-v[:, 0], v[:, 1])]


def _blots(w, h):
    """Three smooth random fields, 0..1, by which a trodden way changes as it goes: how far its strands part, how wide it is, how
    much of it the wind has filled in again."""
    from .core import rng
    r = rng(97)
    out = []
    for cell in (11.0, 6.0, 4.5):
        f = np.zeros((h, w), np.float32)
        for k, amp in ((1.0, 0.68), (0.42, 0.32)):
            c = cell * k / RES
            g = r.random((int(h / c) + 3, int(w / c) + 3)).astype(np.float32)
            v, u = np.arange(h) / c, np.arange(w) / c
            i, j = v.astype(int), u.astype(int)
            fv, fu = (v - i).astype(np.float32), (u - j).astype(np.float32)
            fv, fu = (fv * fv * (3 - 2 * fv))[:, None], (fu * fu * (3 - 2 * fu))[None, :]
            f += amp * ((g[i][:, j] * (1 - fu) + g[i][:, j + 1] * fu) * (1 - fv) + (g[i + 1][:, j] * (1 - fu) + g[i + 1][:, j + 1] * fu) * fv)
        out.append(np.clip((f - 0.24) / 0.52, 0, 1))
    return out


def trample(w, h, beaten=True):
    """Rasterise fc.people.FOOTFALL onto the map grid: soft disks where people stand, capsules along the tracks they walked,
    the overlap churned hardest.  beaten=False: without the roads that many have gone (steps() draws those).  (A track of several lengths, each beginning where the last one ended, is one track: where
    its lengths join it has not been walked twice.)  The ground is pushed about by a few decimetres first, so that no track runs
    dead straight or keeps its width."""
    from . import people
    acc = np.zeros((h, w), np.float32)
    xs = X0 + (np.arange(w) + 0.5) * RES
    ys = Y0 + (np.arange(h) + 0.5) * RES
    wx, wy = _wander_maps()
    apart, wide, kept = _blots(w, h)
    own = set(people.WALKED)                               # (the film's own walkers print their tracks themselves, under their feet)
    runs = []
    for f in people.FOOTFALL:
        q = runs[-1][-1] if runs else None
        if f[0] == 'line' and q is not None and q[0] == 'line' and q[3:5] == f[1:3] and q[5:] == f[5:]:
            runs[-1].append(f)
        else:
            runs.append([f])
    for run in runs:
        rad, wt = run[0][-2:]
        if not beaten and is_beaten(run[0]):
            continue
        k = 0.0 if run[0] in own else 1.0
        P = np.array([f[1:3] for f in run] + ([run[-1][3:5]] if run[0][0] == 'line' else []), float)
        i0, i1 = np.searchsorted(xs, (P[:, 0].min() - rad * 2, P[:, 0].max() + rad * 2))
        j0, j1 = np.searchsorted(ys, (P[:, 1].min() - rad * 2, P[:, 1].max() + rad * 2))
        if i1 <= i0 or j1 <= j0:
            continue
        near = np.full((j1 - j0, i1 - i0), 1e9, np.float32)
        for a, b in zip(P[:-1], P[1:]) if len(P) > 1 else ((P[0], P[0]),):
            k0, k1 = np.searchsorted(xs, (min(a[0], b[0]) - rad * 2, max(a[0], b[0]) + rad * 2))
            m0, m1 = np.searchsorted(ys, (min(a[1], b[1]) - rad * 2, max(a[1], b[1]) + rad * 2))
            if k1 <= k0 or m1 <= m0:
                continue
            gx, gy = np.meshgrid(xs[k0:k1], ys[m0:m1])
            gx, gy = gx + k * wx[m0:m1, k0:k1], gy + k * wy[m0:m1, k0:k1]
            v = b - a
            t = np.clip(((gx - a[0]) * v[0] + (gy - a[1]) * v[1]) / max(float(v @ v), 1e-6), 0, 1)
            box = near[m0 - j0:m1 - j0, k0 - i0:k1 - i0]
            np.minimum(box, np.hypot(gx - (a[0] + t * v[0]), gy - (a[1] + t * v[1])), out=box)
        if run[0][0] == 'line' and wt < 0.66:
            # (a way that a few have gone: its strands part and meet again, it narrows and spreads, and here and there is half blown over.  Of one
            # width and one grey from end to end it was, from the air, a crack in the court)
            box = (slice(j0, j1), slice(i0, i1))
            near = np.abs(near - np.clip(apart[box] * 1.8 - 0.75, 0, 1) * min(0.8, 1.1 * rad))
            # (it is their boot prints that show it, fc.tracks, a dozen lines of them side by side; the snow between those is hardly dulled)
            wt = wt * (0.38 + 0.36 * kept[box])
            rad = rad * (0.7 + 0.75 * wide[box])
        elif run[0][0] == 'line' and rad > 0.5:
            # (and a road beaten hard is no strip of cloth either: it goes round an untrodden patch in two arms, swells and draws in, and has worn places)
            box = (slice(j0, j1), slice(i0, i1))
            near = np.abs(near - np.clip(apart[box] * 2.4 - 1.25, 0, 1) * min(1.15 * rad, 2.4))
            wt = wt * (0.84 + 0.18 * kept[box])
            rad = rad * (0.76 + 0.42 * wide[box])
        acc[j0:j1, i0:i1] = 1 - (1 - acc[j0:j1, i0:i1]) * (1 - np.clip(wt * np.clip(1.5 - near / rad, 0, 1), 0, 1))
    return blur(acc, 0.35 / RES)


def is_beaten(f):
    """Is this length of FOOTFALL part of a road that very many have gone, inside the fine map?"""
    return f[0] == 'line' and f[-1] >= 0.66 and f[-2] > 0.5 and SX0 + 6 < min(f[1], f[3]) and max(f[1], f[3]) < SX1 - 6 and SY0 + 6 < min(f[2], f[4]) and max(f[2], f[4]) < SY1 - 6


def walkers(seed=1645):
    """Every step taken on the roads of the courts by the evening: rows of (x, y, heading, how deep).  Hardly anybody breaks his own way through the snow:
    they go in the steps of those before them, in three or four lines to a road, that run beside one another, fall together and part again round snow
    that nobody has touched; and a few go beside them, each by himself.  (Painted as one band, soft at both edges, a road was a smear on the court.)"""
    from . import people, tracks
    from .core import rng
    r = rng(seed)
    out = []
    own = set(people.WALKED)
    runs, last = [], None
    for f in people.FOOTFALL:
        if not is_beaten(f) or f in own:
            last = None
            continue
        if last is not None and last[3:5] == f[1:3] and last[5:] == f[5:]:
            runs[-1][0].append(f[3:5])
        else:
            runs.append(([f[1:3], f[3:5]], f[5], f[6]))
        last = f
    for P, hw, w in runs:
        P = np.array(P, float)
        L = float(np.hypot(*np.diff(P, axis=0).T).sum())
        if L < 1.0:
            continue
        # (all in one line it was a crack in the plaster, seen from the air: half of them keep to three or four beaten lines, the other half go
        # where the snow is still whole between these)
        n = int(np.clip(round(1.8 + 1.9 * hw + r.uniform(-0.5, 0.5)), 3, 8))                     # lines
        at = (np.linspace(-0.95, 0.95, n) + r.normal(0, 0.1, n)) * hw
        share = r.dirichlet(np.full(n, 9.0))
        many = float(np.clip(w * hw * 24.0, 12, 80))
        for j in range(n):
            q = [(2 * math.pi / r.uniform(16.0, 36.0), r.uniform(0, 6.28), 0.1 * hw), (2 * math.pi / r.uniform(36.0, 100.0), r.uniform(0, 6.28), 0.34 * hw)]

            def line(s, q=q, c=at[j]):
                k = np.clip(np.minimum(s, L - s) / 9.0, 0.3, 1.0)                                   # (they draw together at the gate and at the steps)
                return k * (c + sum(a * np.sin(f_ * s + p) for f_, p, a in q))
            for _ in range(max(2, int(round(share[j] * many)))):
                d, ph = r.normal(0, 0.16), r.uniform(0, 6.28)
                Q = tracks.along(P, lambda s, d=d, ph=ph: line(s) + d + 0.07 * np.sin(0.5 * s + ph), r, step=r.uniform(0.5, 0.62), amp=0.03, back=r.random() < 0.45)
                if len(Q) > 40 and r.random() < 0.4:                                                # (who came in from the side, or left the road)
                    a, b = np.sort(r.integers(0, len(Q), 2))
                    Q = Q[a:b] if b - a > 20 else Q
                out.append(Q)
        for _ in range(int(round(0.9 * many))):
            q = [(2 * math.pi / r.uniform(25.0, 80.0), r.uniform(0, 6.28), 0.3 * hw)]
            c = float(np.clip(r.normal(0, 0.62), -1.5, 1.5)) * hw
            Q = tracks.along(P, lambda s, q=q, c=c: np.clip(np.minimum(s, L - s) / 9.0, 0.3, 1.0) * (c + sum(a * np.sin(f_ * s + p) for f_, p, a in q)), r,
                             step=r.uniform(0.5, 0.62), amp=0.1, back=r.random() < 0.45)
            if len(Q) > 40 and r.random() < 0.5:
                a, b = np.sort(r.integers(0, len(Q), 2))
                Q = Q[a:b] if b - a > 20 else Q
            out.append(Q)
    if not out:
        return np.zeros((0, 4))
    P = np.concatenate(out)
    P[:, :2] += 0.4 * (wander(P[:, :2]) - P[:, :2])                       # (looked along from the air, every wriggle of a line is drawn out threefold)
    return P


def steps(B):
    """The fine map of the trodden ground: B, the coarse one without the roads (trample(beaten=False)), and every single step on the roads pressed into it."""
    from PIL import Image
    t_ = __import__('time').time()
    W, H = int(round((SX1 - SX0) / SRES)), int(round((SY1 - SY0) / SRES))
    P = walkers()
    out = np.zeros((H, W), np.uint8)
    px, py = (P[:, 0] - SX0) / SRES - 0.5, (P[:, 1] - SY0) / SRES - 0.5
    ca, sa = np.cos(P[:, 2]), np.sin(P[:, 2])
    i0, j0 = np.floor(px).astype(int), np.floor(py).astype(int)
    xc, yc = (SX0 + (np.arange(W) + 0.5) * SRES - X0) / RES - 0.5, (SY0 + (np.arange(H) + 0.5) * SRES - Y0) / RES - 0.5
    iu = np.clip(np.floor(xc).astype(int), 0, B.shape[1] - 2)
    fu = np.clip(xc - iu, 0, 1).astype(np.float32)[None, :]
    BLOCK, M = 1500, 12
    for a in range(0, H, BLOCK):                                    # (a strip at a time: the whole of it in floats would take what memory the build has left)
        lo, hi = a - M, min(a + BLOCK, H) + M
        h = hi - lo
        q = np.flatnonzero((j0 >= lo + 2) & (j0 < hi - 3) & (i0 > 3) & (i0 < W - 4))
        acc = np.zeros(h * W, np.float32)
        for dj in range(-2, 4):
            for di in range(-2, 4):
                x, y = (i0[q] + di - px[q]) * SRES, (j0[q] + dj - py[q]) * SRES
                u, v = x * ca[q] + y * sa[q], -x * sa[q] + y * ca[q]                              # (across the sole and along it)
                c = np.clip(0.5 - (np.hypot(u / 0.055, v / 0.148) - 1.0) * 0.055 / SRES, 0, 1)
                k = c > 0
                acc += np.bincount((j0[q][k] + dj - lo) * W + i0[q][k] + di, np.log1p(-0.6 * c[k] * np.clip(P[q][k, 3], 0.4, 1.0)), minlength=h * W).astype(np.float32)
        S = 1.0 - np.exp(acc.reshape(h, W))
        S = 0.66 * S + 0.62 * blur(S, 1.4)
        S = S[M:h - M]
        jv = np.clip(np.floor(yc[a:a + BLOCK]).astype(int), 0, B.shape[0] - 2)
        fv = np.clip(yc[a:a + BLOCK] - jv, 0, 1).astype(np.float32)[:, None]
        base = (B[jv][:, iu] * (1 - fu) + B[jv][:, iu + 1] * fu) * (1 - fv) + (B[jv + 1][:, iu] * (1 - fu) + B[jv + 1][:, iu + 1] * fu) * fv
        out[a:a + BLOCK] = np.clip((1 - (1 - np.clip(S, 0, 0.96)) * (1 - np.clip(base, 0, 1))) * 255 + 0.5, 0, 255).astype(np.uint8)
    p = path(STEPS)
    Image.MAX_IMAGE_PIXELS = None
    Image.fromarray(out[::-1]).save(p, compress_level=1)
    old = bpy.data.images.get(STEPS)
    if old is not None:
        old.reload()
    print(f'[snowmap] {len(P)} steps on the roads of the courts, {W}x{H} in {__import__("time").time() - t_:.1f}s')
    return p


def melted(R, G):
    """Round every fire (people.MELTED) the snow has gone, to a ragged line: no longer open sky in G, but in full sun in R - which
    is nowhere so under a roof, and tells the paving (mats.m_pave) that it is wet and strewn with ash there."""
    from . import people
    from .core import smoothstep
    h, w = G.shape
    for x, y, rad in people.MELTED:
        i, j = int((x - X0) / RES), int((y - Y0) / RES)
        k = int((rad + 1.5) / RES) + 1
        if not (k < i < w - k and k < j < h - k):
            continue
        box = (slice(j - k, j + k + 1), slice(i - k, i + k + 1))
        gx, gy = np.meshgrid(X0 + (np.arange(i - k, i + k + 1) + 0.5) * RES - x, Y0 + (np.arange(j - k, j + k + 1) + 0.5) * RES - y)
        a = np.arctan2(gy, gx)
        d = np.hypot(gx, gy) + 0.16 * np.sin(2 * a + x) + 0.12 * np.sin(5 * a + y)
        s = smoothstep(rad - 0.95, rad + 0.55, d).astype(np.float32)
        G[box] = np.minimum(G[box], s)
        R[box] = np.maximum(R[box], 1 - s)
    return R, G


def store(R, G, B):
    """Write the map where the materials look for it, and have them read it again."""
    h, w = G.shape
    out = np.stack([R, G, B, np.ones_like(R)], -1).astype(np.float32)
    p = path()
    old = bpy.data.images.get(NAME)
    tmp = bpy.data.images.new('shade_map_out', w, h, alpha=False)
    tmp.pixels.foreach_set(out.ravel())
    tmp.filepath_raw = p
    tmp.file_format = 'PNG'
    tmp.save()
    bpy.data.images.remove(tmp)
    if old is not None:
        old.reload()
    return p


def _extent(ob):
    """The ground an object stands on: x and y from and to (None where that cannot be told).  Copies scattered over the points of a mesh
    stand where the points are, and a dozen metres round them."""
    if ob.modifiers:
        n = len(ob.data.vertices)
        if [m.name for m in ob.modifiers] != ['inst'] or not n:
            return None
        P = np.empty(3 * n, np.float32)
        ob.data.vertices.foreach_get('co', P)
        M = np.array(ob.matrix_world)
        P = P.reshape(n, 3) @ M[:3, :3].T + M[:3, 3]
        (x0, y0, _), (x1, y1, _) = P.min(0) - 12.0, P.max(0) + 12.0
        return x0, x1, y0, y1
    P = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    x, y = [p.x for p in P], [p.y for p in P]
    return min(x), max(x), min(y), max(y)


LENGTHS = 4                   # the map is taken in so many pieces, from south to north


def _near_map(e, y0=Y0, y1=Y1, margin=70.0):
    """Does anything of this extent lie on the map (or on this length of it), or near enough to shade it?"""
    return e is None or e[1] > X0 - margin and e[0] < X1 + margin and e[3] > y0 - margin and e[2] < y1 + margin


def bake(spp=4, sun_el=30.0):
    sc = bpy.context.scene
    r = sc.render
    vl = bpy.context.view_layer
    t_ = __import__('time').time()
    saved = dict(engine=r.engine, rx=r.resolution_x, ry=r.resolution_y, pct=r.resolution_percentage, cam=sc.camera, film=r.film_transparent,
                 comp=r.use_compositing, seq=r.use_sequencer, mb=r.use_motion_blur, vt=sc.view_settings.view_transform,
                 look=sc.view_settings.look, expo=sc.view_settings.exposure, gamma=sc.view_settings.gamma, world=sc.world,
                 samples=sc.cycles.samples, bounces=sc.cycles.max_bounces, denoise=sc.cycles.use_denoising,
                 adaptive=sc.cycles.use_adaptive_sampling, fmt=r.image_settings.file_format, depth=r.image_settings.color_depth,
                 mode=r.image_settings.color_mode, override=vl.material_override, fpath=r.filepath)
    vis = {}
    # people and the festival's lanterns, frames and fires neither stand in the map nor shade it:
    # snow lies on under them, and drifts never heap against them (the 鳌山 stays - it is a hill)
    crowd = set()
    for cn in ('People', 'Lanterns', 'Festival_fire'):
        pc = bpy.data.collections.get(cn)
        if pc is not None:
            crowd |= {o.name for o in pc.all_objects if not o.name.startswith('Aoshan')}
    for ob in sc.objects:
        if ob.name in crowd:
            # people neither stand in the map nor shade it: the snow lies on under their feet
            vis[ob.name] = ('hide_render', ob.hide_render)
            ob.hide_render = True
        elif ob.type == 'LIGHT' or ob.name in SKIP or any(t in ob.name.lower() for t in ('smoke', 'plume', 'steam')):    # (snow lies on none of these)
            vis[ob.name] = ('hide_render', ob.hide_render)
            ob.hide_render = True
        elif ob.name.endswith(OCCLUDE_ONLY) or ob.name.startswith(LOW) or any(t in ob.name.lower() for t in TREES):
            vis[ob.name] = ('visible_camera', ob.visible_camera)
            ob.visible_camera = False
    # The whole palace at once is more than any picture of the film has to hold: what cannot change the map stays out of it
    left, stays = 0, []
    for ob in sc.objects:
        if ob.type != 'MESH' or ob.name in vis and vis[ob.name][0] == 'hide_render' or ob.hide_render:
            continue
        e = _extent(ob)
        if any(t in ob.name for t in SHADED) or not _near_map(e):
            if ob.name in vis:                               # (seen again by the camera when all is put back)
                setattr(ob, *vis[ob.name])
            vis[ob.name] = ('hide_render', ob.hide_render)
            ob.hide_render = True
            left += len(ob.data.vertices)
        else:
            stays.append((ob, e))
    print(f'[snowmap] left out: {left / 1e6:.1f} million points')
    # and it is taken in lengths with as much to show in each (all at once it was more than fourteen gigabytes, in halves still over thirteen)
    span = sorted((0.5 * (e[2] + e[3]), len(ob.data.vertices)) for ob, e in stays if e)
    total, sofar, cuts = sum(n for _, n in span), 0, [0]                                      # (in rows of the picture)
    for y, n in span + [(Y1, total)]:
        sofar += n
        while len(cuts) < LENGTHS and sofar >= total * len(cuts) / LENGTHS:
            y_ = min(max(y, Y0 + cuts[-1] * RES + 250.0), Y1 - 250.0 * (LENGTHS - len(cuts)))
            cuts.append(int(round((y_ - Y0) / RES)))
    C = bpy.data.collections.new('ShadeBake')
    sc.collection.children.link(C)
    k = math.pi / (3 * math.sin(math.radians(sun_el)))         # flat open ground in full sun -> R = 1
    suns = [_sun(f'bake_sun_{a}', a, sun_el, (1, 0, 0), k, C) for a in (150, 180, 210)]
    suns.append(_sun('bake_sun_top', 0.0, 90.0, (0, 1, 0), math.pi, C))
    cd = bpy.data.cameras.new('bake_cam')
    cd.type = 'ORTHO'
    W, H = X1 - X0, Y1 - Y0
    cd.ortho_scale = max(W, H)
    cd.clip_start, cd.clip_end = 1.0, 2000.0
    cam = bpy.data.objects.new('bake_cam', cd)
    C.objects.link(cam)
    cam.location = ((X0 + X1) / 2, (Y0 + Y1) / 2, 600.0)
    cam.rotation_euler = (0, 0, 0)
    wd = bpy.data.worlds.new('bake_black')
    wd.color = (0, 0, 0)
    try:
        wd.use_nodes = True
    except Exception:
        pass
    if wd.node_tree:
        for nd in wd.node_tree.nodes:
            if nd.type == 'BACKGROUND':
                nd.inputs['Color'].default_value = (0, 0, 0, 1)
                nd.inputs['Strength'].default_value = 0.0
    white = bpy.data.materials.new('bake_white')
    white.diffuse_color = (1, 1, 1, 1)
    try:
        white.use_nodes = True
        bs = white.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (1, 1, 1, 1)
        bs.inputs['Roughness'].default_value = 1.0
        bs.inputs['Specular IOR Level'].default_value = 0.0
        # height of the surface seen from above, (z + 50) / 100, in the blue channel - the suns
        # are pure red and green, so it adds to nothing else
        nt = white.node_tree
        gm = nt.nodes.new('ShaderNodeNewGeometry')
        sx = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(gm.outputs['Position'], sx.inputs[0])
        ad = nt.nodes.new('ShaderNodeMath')
        ad.operation = 'MULTIPLY_ADD'
        nt.links.new(sx.outputs[2], ad.inputs[0])
        ad.inputs[1].default_value = 0.01
        ad.inputs[2].default_value = 0.5
        lp = nt.nodes.new('ShaderNodeLightPath')
        cr = nt.nodes.new('ShaderNodeMath')
        cr.operation = 'MULTIPLY'
        nt.links.new(ad.outputs[0], cr.inputs[0])
        nt.links.new(lp.outputs['Is Camera Ray'], cr.inputs[1])     # seen, but lighting nothing
        bs.inputs['Emission Color'].default_value = (0, 0, 1, 1)
        nt.links.new(cr.outputs[0], bs.inputs['Emission Strength'])
        white.cycles.emission_sampling = 'NONE'      # or every triangle becomes a light
    except Exception as e:
        print('[snowmap] height pass unavailable:', e)
    raws = [os.path.join(tex.CACHE, f'{NAME[:-4]}_raw{k}.exr') for k in range(LENGTHS)]
    border = r.use_border, r.use_crop_to_border, r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y
    try:
        sc.camera = cam
        sc.world = wd
        vl.material_override = white
        r.engine = 'CYCLES'
        r.resolution_x, r.resolution_y, r.resolution_percentage = int(W / RES), int(H / RES), 100
        r.film_transparent = False
        r.use_compositing = False
        r.use_sequencer = False
        r.use_motion_blur = False
        sc.view_settings.view_transform = 'Standard'
        sc.view_settings.look = 'None'
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.cycles.samples = spp
        sc.cycles.max_bounces = 0
        sc.cycles.use_denoising = False
        sc.cycles.use_adaptive_sampling = False
        r.image_settings.file_format = 'OPEN_EXR'
        r.image_settings.color_depth = '32'
        r.image_settings.color_mode = 'RGB'
        r.use_border = r.use_crop_to_border = True
        r.border_min_x, r.border_max_x = 0.0, 1.0
        for k, (j0, j1) in enumerate(zip(cuts, cuts[1:] + [r.resolution_y])):
            r.border_min_y, r.border_max_y = (j0 + 0.25 * (j0 > 0)) / r.resolution_y, min((j1 + 0.25) / r.resolution_y, 1.0)
            for ob, e in stays:
                ob.hide_render = not _near_map(e, Y0 + j0 * RES, Y0 + j1 * RES)
            r.filepath = raws[k]
            bpy.ops.render.render(write_still=True)
            print(f'[snowmap] y {Y0 + j0 * RES:.0f} to {Y0 + j1 * RES:.0f}: {sum(not ob.hide_render for ob, _ in stays)} of {len(stays)} objects, '
                  f'peak {__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB')
    finally:
        for ob, _ in stays:
            ob.hide_render = False
        r.use_border, r.use_crop_to_border, r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = border
        sc.camera = saved['cam']
        sc.world = saved['world']
        vl.material_override = saved['override']
        r.engine = saved['engine']
        r.resolution_x, r.resolution_y, r.resolution_percentage = saved['rx'], saved['ry'], saved['pct']
        r.film_transparent, r.use_compositing, r.use_sequencer, r.use_motion_blur = saved['film'], saved['comp'], saved['seq'], saved['mb']
        sc.view_settings.view_transform, sc.view_settings.look = saved['vt'], saved['look']
        sc.view_settings.exposure, sc.view_settings.gamma = saved['expo'], saved['gamma']
        sc.cycles.samples, sc.cycles.max_bounces = saved['samples'], saved['bounces']
        sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling = saved['denoise'], saved['adaptive']
        r.image_settings.file_format, r.image_settings.color_depth = saved['fmt'], saved['depth']
        r.image_settings.color_mode = saved['mode']
        r.filepath = saved['fpath']
        for name, (attr, v) in vis.items():
            setattr(bpy.data.objects[name], attr, v)
        for ob in list(C.objects):
            data = ob.data
            bpy.data.objects.remove(ob)
            if isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
        bpy.data.collections.remove(C)
        bpy.data.worlds.remove(wd)
        bpy.data.materials.remove(white)
    # post-process: soften (the sun moves through the day), store as an 8-bit data PNG
    parts = []
    for raw in raws:
        im = bpy.data.images.load(raw)
        buf = np.empty(im.size[0] * im.size[1] * 4, np.float32)
        im.pixels.foreach_get(buf)
        parts.append(buf.reshape(im.size[1], im.size[0], 4))
        bpy.data.images.remove(im)
    a = np.concatenate(parts)
    h, w = a.shape[:2]
    assert (w, h) == (int(W / RES), int(H / RES)), (w, h)
    R = blur(np.clip(a[..., 0], 0, 1), 2.0 / RES)
    G = blur(np.clip(a[..., 1], 0, 1), 0.6 / RES)
    B = trample(w, h)
    try:
        drifts(a[..., 2] * 100.0 - 50.0, blur(np.clip(a[..., 1], 0, 1), 0.2 / RES), B)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print('[snowmap] drifts failed:', e)
    try:
        from . import tracks
        tracks.place(a[..., 2] * 100.0 - 50.0, melted(R.copy(), blur(np.clip(a[..., 1], 0, 1), 0.2 / RES))[1], B)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print('[snowmap] boot prints failed:', e)
    p = store(*melted(R, G), B)
    steps(trample(w, h, beaten=False))
    try:
        tracks.relief(a[..., 2] * 100.0 - 50.0, melted(np.zeros((h, w), np.float32), blur(np.clip(a[..., 1], 0, 1), 0.2 / RES))[1], B)
    except Exception:
        import traceback
        traceback.print_exc()
        print('[snowmap] the trodden snow near the camera failed')
    for raw in raws:
        try:
            os.remove(raw)
        except OSError:
            pass
    print(f'[snowmap] baked {w}x{h} in {__import__("time").time() - t_:.1f}s  sunlit {float((R > 0.5).mean()):.2f}  open {float((G > 0.5).mean()):.2f}')
    return p


_NB9 = [(dj, di) for dj in (-1, 0, 1) for di in (-1, 0, 1)]
NEAR_X = 90.0                 # drifts within this distance of the axis keep the map's half-metre mesh
CLOSE = 75.0                  # and those this near to a low camera are made twice as fine


def _shift(a, dj, di, fill):
    """out[j, i] = a[j + dj, i + di] (fill off the edge)."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(0, -dj):h - max(0, dj), max(0, -di):w - max(0, di)] = a[max(0, dj):h - max(0, -dj), max(0, di):w - max(0, -di)]
    return out


def _dmax(a):
    """3x3 maximum filter."""
    b = a.copy()
    b[1:] = np.maximum(b[1:], a[:-1])
    b[:-1] = np.maximum(b[:-1], a[1:])
    c = b.copy()
    c[:, 1:] = np.maximum(c[:, 1:], b[:, :-1])
    c[:, :-1] = np.maximum(c[:, :-1], b[:, 1:])
    return c


def drifts(H, G, B, rise=1.4, reach=8, depth=0.75, seed=5):
    """Heap drifted snow against the feet of walls, terraces and gate platforms.

    H: top-surface height map (m; < -40 where nothing was seen), G: open-sky map, B: footfall.
    Every open, level cell within `reach` px of a cell standing `rise` m above it gets a drift
    that is deepest at the wall (about `depth` m, varying along it) and slopes away to nothing;
    the surface runs on into the wall itself so the two meet without a gap."""
    from .core import MB
    from . import mats
    t_ = __import__('time').time()
    if os.environ.get('FC_DRIFT_DEBUG'):
        np.save(os.environ['FC_DRIFT_DEBUG'], np.stack([H, G, B]).astype(np.float32))
    F_ = drift_field(H, G, B, rise, reach, depth, seed)
    return _drift_mesh(F_['Z'], F_['act'], F_['hgt'], F_['xs'], F_['ys'], t_, F_['Hg'])


def _flights(Hn):
    """Cells on a flight of steps: climbing steadily along the rows or the columns, a step or two to every half metre."""
    out = np.zeros(Hn.shape, bool)
    for dj, di in ((1, 0), (0, 1)):
        a, b = _shift(Hn, dj, di, -1e3) - Hn, Hn - _shift(Hn, -dj, -di, -1e3)
        on = (a * b > 0) & (np.minimum(np.abs(a), np.abs(b)) > 0.08) & (np.maximum(np.abs(a), np.abs(b)) < 0.42)
        out |= on | _shift(on, dj, di, False) | _shift(on, -dj, -di, False)
    return out


def drift_field(H, G, B, rise=1.4, reach=8, depth=0.75, seed=5):
    """The drift surface on the map grid: Z (m) and the active cells (see drifts())."""
    h_, w_ = H.shape
    valid = H > -40.0
    Hn = np.where(valid, H, -1e3).astype(np.float32)
    lo = -_dmax(-Hn)                                   # 3x3 minimum
    level = valid & (Hn - lo < 0.3)                    # not standing on the lip of a drop
    # distance (px) to the nearest wall: the top edge of a sheer face (a metre's drop within half a
    # metre - hill slopes never), standing `rise` above this cell
    cliff = valid & (Hn - lo > 1.0)
    dist = np.full(H.shape, 99, np.int16)
    M = np.where(cliff, Hn, -1e3).astype(np.float32)
    for k in range(1, reach + 1):
        M = _dmax(M)
        dist[(M - Hn > rise) & (dist == 99)] = k
    xs = X0 + (np.arange(w_) + 0.5) * RES
    ys = Y0 + (np.arange(h_) + 0.5) * RES
    ax, ay = np.abs(xs)[None, :], ys[:, None]
    axis = ax < 4.4                                    # the swept 御路 and its gate passages
    # the palace, the south axis and its walled square - not the lanes of the city round it
    # (and the foot of the city wall, which the film opens on: cut off sharp on the level snow it was a slab stood there)
    inside = np.where(ay < -1952, ax < 330, np.where(ay < -1240, ax < 58, np.where(ay < -578, ax < 320, np.where(ay < 800, ax < 420, ax < 240))))
    ok = level & (dist < 99) & inside
    # every other limit fades the drift out rather than cutting it off (a cut leaves a little cliff)
    # (towards an eave it runs out over a metre and a half: ended within a step it shows a cut face, black in the moon's shade)
    # (and it has run out before the snow layer itself ends there, at about half the sky (mats._fresh): its hem lay on the dry paving under the eave like a carpet)
    under = np.clip((G - 0.6) / 0.14, 0, 1).astype(np.float32)
    under = np.minimum(under, blur(under, 1.5)) ** 1.3
    soft = (under * np.clip(1.0 - B / 0.35, 0, 1) * np.clip((ax - 4.0) / 1.2, 0, 1)).astype(np.float32)
    # nor round the four marble columns before and behind the gate: a post stops no wind, and the heap round it, cut by the steps of the plinth,
    # hung over them like a sheet of paper
    for cx in (-34.0, 34.0):
        for cy in (-1172.0, -1070.0):
            j, i = slice(*np.searchsorted(ys, (cy - 10, cy + 10))), slice(*np.searchsorted(xs, (cx - 10, cx + 10)))
            soft[j, i] *= np.clip((np.hypot(xs[None, i] - cx, ys[j, None] - cy) - 7.0) / 1.5, 0, 1)
    # nor where the brooms have been: what was left of a drift lay on the bare slabs before the porch like cut paper
    from .mats import SWEPT
    for (x0, x1, y0, y1, _) in SWEPT:
        j, i = slice(*np.searchsorted(ys, (y0 - 4, y1 + 4))), slice(*np.searchsorted(xs, (x0 - 4, x1 + 4)))
        off = np.maximum(np.maximum(x0 - xs[i], xs[i] - x1)[None, :], np.maximum(y0 - ys[j], ys[j] - y1)[:, None])
        soft[j, i] *= np.clip((off - 0.9) / 1.5, 0, 1)
    # nor on steps: the snow there lies tread by tread (parts.tread_snow), not in a sheet across them
    steps = _flights(Hn)
    ok &= ~steps
    soft *= np.clip(1.0 - 2.2 * blur(steps.astype(np.float32), 1.0), 0, 1)
    # nor on anything small that stands above the ground: the map sees the tops of low boughs, of garden stones and their bases as well as the ground, and
    # where a wall was near, sheets of drift hung there in the air
    jj, ii = np.nonzero(ok & (Hn > 0.5))
    same = np.zeros(len(jj), np.int16)
    for dj in range(-4, 5):
        for di in range(-4, 5):
            same += np.abs(Hn[np.clip(jj + dj, 0, h_ - 1), np.clip(ii + di, 0, w_ - 1)] - Hn[jj, ii]) < 0.3
    ok[jj, ii] = same >= 24                            # (six square metres of it within a few steps)
    r = np.random.default_rng(seed)
    var = blur(r.random(H.shape).astype(np.float32), 3.0)
    var = (var - var.min()) / max(float(var.max() - var.min()), 1e-6)
    var = np.clip((var - 0.3) / 0.4, 0, 1)
    df = dist.astype(np.float32)
    wgt = np.clip(1.0 - (df - 0.5) / (reach + 0.5), 0, 1)
    hgt = np.where(ok, depth * wgt ** 1.45 * (0.3 + 0.95 * var) * soft, 0.0).astype(np.float32)
    hgt = blur(hgt, 0.8) * ok * np.clip((reach + 0.5 - df) / 2.5, 0, 1) * np.clip((G - 0.56) / 0.08, 0, 1)
    act = ok & (hgt > 0.03)
    Z = np.where(act, Hn + hgt - 0.03, -1e3).astype(np.float32)
    Hg = np.where(act, Hn, 1e3).astype(np.float32)           # the ground each drift lies on
    for it in range(3):
        # extend from the LOWEST drift beside each cell (a wall can have drift at its foot and
        # more on the terrace or wall-walk above it - the two must not be joined)
        Gd = np.full(Z.shape, 1e3, np.float32)
        for dj, di in _NB9:
            Gd = np.minimum(Gd, _shift(Hg, dj, di, 1e3))
        Zd = np.full(Z.shape, -1e3, np.float32)
        for dj, di in _NB9:
            Zn, Gn = _shift(Z, dj, di, -1e3), _shift(Hg, dj, di, 1e3)
            Zd = np.where(Gn <= Gd + 0.3, np.maximum(Zd, Zn), Zd)
        cand = ~act & (Zd > -1e2)
        # a wall face or its stone footing beside the drift: the snow buries it or runs into it
        wall = cand & (Hn > Gd + 0.1)
        Z = np.where(wall, Zd, Z)
        Hg = np.where(wall, Gd, Hg)
        act |= wall
        if it == 0:
            # open ground round the drift's outer edge: tuck the edge under the snow layer
            skirt = cand & ~wall & (Hn > Gd - 0.3)
            Z = np.where(skirt, Hn - 0.06, Z)
            Hg = np.where(skirt, Hn, Hg)
            act |= skirt
    # round off the creases where the drift runs into a footing or wall (0.5 m cells), averaging
    # only over cells of the same drift (same ground level)
    core = act & ~skirt
    for _ in range(3):
        acc = np.zeros(Z.shape, np.float32)
        wsum = np.zeros(Z.shape, np.float32)
        for dj, di in _NB9:
            Zn, Gn, Cn = _shift(Z, dj, di, 0.0), _shift(Hg, dj, di, 1e3), _shift(core, dj, di, False)
            w = (Cn & (np.abs(Gn - Hg) < 0.3)).astype(np.float32) * (1.0 if dj == 0 and di == 0 else 0.6)
            acc += w * Zn
            wsum += w
        Z = np.where(core & (wsum > 0), np.maximum(acc / np.maximum(wsum, 1e-6), Hg - 0.03), Z)
    return dict(Z=Z, act=act, core=core, skirt=skirt, Hg=Hg, hgt=hgt, Hn=Hn, xs=xs, ys=ys)


def _coarsen(Z, act):
    """Every second cell of the drift surface, first grown by a cell whose edge dips under the
    ground (or into the wall), so the 1 m quads still cover everything the 0.5 m ones did."""
    Zd = np.full(Z.shape, -1e3, np.float32)
    for dj, di in _NB9:
        Zd = np.maximum(Zd, np.where(_shift(act, dj, di, False), _shift(Z, dj, di, -1e3), -1e3))
    grow = ~act & (Zd > -1e2)
    Z1 = np.where(act, Z, np.where(grow, Zd - 0.12, -1e3)).astype(np.float32)
    return Z1[::2, ::2], (act | grow)[::2, ::2]


def _quads(Z, act, xs, ys, keep):
    """Vertices and quads over every 2x2 block of active cells that does not span a drop, in the
    columns where keep(x)."""
    a00, a01, a10, a11 = act[:-1, :-1], act[:-1, 1:], act[1:, :-1], act[1:, 1:]
    z00, z01, z10, z11 = Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]
    zmx = np.maximum(np.maximum(z00, z01), np.maximum(z10, z11))
    zmn = np.minimum(np.minimum(z00, z01), np.minimum(z10, z11))
    q = a00 & a01 & a10 & a11 & (zmx - zmn < 0.9) & keep(xs[:-1])[None, :]
    qj, qi = np.nonzero(q)
    used = np.zeros(Z.shape, bool)
    for dj in (0, 1):
        for di in (0, 1):
            used[qj + dj, qi + di] = True
    idx = np.full(Z.shape, -1, np.int64)
    vj, vi = np.nonzero(used)
    idx[vj, vi] = np.arange(len(vj))
    return (np.c_[xs[vi], ys[vj], Z[vj, vi]].astype(np.float32),
            np.c_[idx[qj, qi], idx[qj, qi + 1], idx[qj + 1, qi + 1], idx[qj + 1, qi]])


def _refine(V, F, pick):
    """One step of Catmull-Clark on the quads F[pick], the rest left as they are.  The border of the patch keeps its shape, so
    the new points on it lie on the straight edges of the coarse quads beyond."""
    A, n = F[pick], len(V)
    if not len(A):
        return V, F
    E = np.sort(np.stack([A, np.roll(A, -1, 1)], -1).reshape(-1, 2), 1)
    key, inv, cnt = np.unique(E[:, 0].astype(np.int64) * n + E[:, 1], return_inverse=True, return_counts=True)
    ev = np.c_[key // n, key % n]
    fp = V[A].mean(1)
    mid = V[ev].mean(1)
    fc = np.repeat(fp, 4, 0)
    fs = np.stack([np.bincount(inv, fc[:, k], len(key)) for k in range(3)], -1)
    ep = np.where((cnt == 2)[:, None], (2 * mid + fs) / 4, mid)
    val = np.bincount(A.ravel(), minlength=n)
    inner = (val > 0) & (val == np.bincount(F.ravel(), minlength=n))
    inner[ev[cnt == 1].ravel()] = False
    ne = np.maximum(np.bincount(ev.ravel(), minlength=n), 1)[:, None]
    Q = np.stack([np.bincount(A.ravel(), fc[:, k], n) for k in range(3)], -1) / np.maximum(val, 1)[:, None]
    R = np.stack([np.bincount(ev.ravel(), np.repeat(mid[:, k], 2), n) for k in range(3)], -1) / ne
    m = np.maximum(val, 1)[:, None]
    V1 = np.where(inner[:, None], (Q + 2 * R + (m - 3) * V) / m, V)
    e = n + inv.reshape(-1, 4)
    f = n + len(key) + np.arange(len(A))
    new = np.concatenate([np.stack([A[:, k], e[:, k], f, e[:, k - 1]], 1) for k in range(4)])
    return np.vstack([V1, ep, fp]).astype(np.float32), np.vstack([F[~pick], new])


def _paved(x, y):
    """Is the ground at these points the pavement of the courts and of the way to them (site: Ground_palace, Ground_south)?  All else is the town's own
    ground, whose snow has gone grey under its feet."""
    ax, ay = np.abs(x), np.abs(y)
    return (((ax < 376.5) & (ay < 480.5)) | ((ax < 63.0) & (y > -578.5) & (y < 0)) | ((ax < 60.0) & (y > -1090.0) & (y < -578.0))
            | ((ax < 232.0) & (y > -1227.0) & (y < -1110.0)) | ((ax < 52.0) & (y > -1826.0) & (y < -1227.0)))


def _drift_mesh(Z, act, hgt, xs, ys, t_, Hg):
    from .core import MB
    from . import mats
    C = bpy.data.collections.get('Ground') or bpy.context.scene.collection
    # near the axis the half-metre mesh of the map, a quarter of a metre where the tour passes close by so the low moon draws
    # smooth shadows on it; elsewhere, seen only from the air, a 1 m mesh
    from .shots import low_path
    Z2, act2 = _coarsen(Z, act)
    Gd = np.full(Z.shape, 1e3, np.float32)                  # the ground under it, also for the cells just beyond its edge
    for dj, di in _NB9:
        Gd = np.minimum(Gd, _shift(Hg, dj, di, 1e3))
    Gd = np.where(Hg < 1e2, Hg, Gd)
    obs, nq = [], []
    for name, (V, F) in (('Snow_drifts', _quads(Z2, act2, xs[::2], ys[::2], lambda x: np.abs(x) >= NEAR_X - 1.0)),
                         ('Snow_drifts_near', _quads(Z, act, xs, ys, lambda x: np.abs(x) < NEAR_X))):
        nq.append(len(F))
        if len(F) == 0:
            continue
        if name.endswith('_near'):
            c, L = V[F].mean(1)[:, :2], low_path()[:, :2]
            V, F = _refine(V, F, np.min([((c - q) ** 2).sum(1) for q in L], 0) < CLOSE ** 2)
            nq.append(len(F))
        mb = MB()
        # (how thick it lies, in metres, and whether on the town's ground: mats.m_snow_drift)
        thick = np.clip(V[:, 2] - Gd[np.clip(((V[:, 1] - Y0) / RES).astype(int), 0, Z.shape[0] - 1), np.clip(((V[:, 0] - X0) / RES).astype(int), 0, Z.shape[1] - 1)], 0.0, 2.0)
        mb.add(V, F, UV=np.c_[thick, ~_paved(V[:, 0], V[:, 1])].astype(np.float32)[F.ravel()], mat=0, smooth=True)
        ob = mb.obj(name, [mats.mat('snow_drift')], C)
        ob.shadow_terminator_geometry_offset = 1.0
        obs.append(ob)
    print(f'[snowmap] drifts: {nq[0]:,} quads afar, {nq[1]:,} near the axis ({nq[-1]:,} with the fine ones), {int(act.sum()):,} cells, '
          f'max {float(hgt.max()):.2f} m in {__import__("time").time() - t_:.1f}s')
    return obs
