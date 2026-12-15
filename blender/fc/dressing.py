"""Festival dressing: palace lanterns (宫灯), gauze lanterns (纱灯), lantern poles
(天灯杆), the lantern mountain (鳌山), trees, bronze vats, lions, sundial etc."""
import math
import numpy as np
import bpy
from mathutils import Matrix
from .core import MB, box, boxz, cyl, lathe, sweep, prism, xform, instance, proto_coll, quat_z, T, rng, coll
from . import mats

_protos = {}


def _p(key, fn):
    if key not in _protos:
        _protos[key] = fn()
    return _protos[key]


# ─────────────────────────────────────────────────────────── lanterns
def proto_gongdeng(color='red'):
    """Hexagonal palace lantern, 1 m tall body, origin at the hook (top), hangs down."""
    def make():
        mb = MB()
        h = 1.0
        r = 0.34
        n = 6
        a = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / 6
        # silk panels (UV per panel u 0..1, v 0..1) -> slot 0
        zt, zb = -0.30, -0.30 - 0.62 * h
        for i in range(n):
            a0, a1 = a[i], a[(i + 1) % n]
            p0 = (r * math.cos(a0), r * math.sin(a0))
            p1 = (r * math.cos(a1), r * math.sin(a1))
            V = [(p0[0], p0[1], zb), (p1[0], p1[1], zb), (p1[0], p1[1], zt), (p0[0], p0[1], zt)]
            mb.add(V, [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=0)
        # posts
        for i in range(n):
            cyl(mb, (r * 1.02 * math.cos(a[i]), r * 1.02 * math.sin(a[i]), zb - 0.04), 0.022, zt - zb + 0.08, n=6, mat=1)
        # top crown (flared, gold/dark) and bottom cap
        lathe(mb, [(0.03, 0.0), (0.05, -0.05), (0.2, -0.12), (r * 1.25, -0.22), (r * 1.2, -0.27), (r * 1.05, -0.3)], n=6, mat=1)
        lathe(mb, [(r * 1.05, zb), (r * 1.18, zb - 0.04), (r * 0.9, zb - 0.1), (0.12, zb - 0.16), (0.0, zb - 0.2)], n=6, mat=1)
        # hook ring + cord
        cyl(mb, (0, 0, 0.0), 0.012, 1.4, n=5, mat=2)
        # tassels at bottom corners and centre
        for i in range(n):
            x, y = r * 1.15 * math.cos(a[i]), r * 1.15 * math.sin(a[i])
            cyl(mb, (x, y, zb - 0.5), 0.03, 0.46, n=6, mat=2, r2=0.012)
        cyl(mb, (0, 0, zb - 0.75), 0.05, 0.57, n=8, mat=2, r2=0.02)
        L = mats.mat('lantern_panel') if color == 'panel' else mats.mat('lantern_silk')
        return mb.obj('proto_gongdeng_' + color, [L, mats.mat('lantern_cap'), mats.mat('cloth_dark')], proto_coll())
    return _p(('gongdeng', color), make)


def proto_shadeng(color='red'):
    """Round red gauze lantern (纱灯/红灯笼), ~0.85 m body; origin at hook."""
    def make():
        mb = MB()
        prof = [(0.12, -0.16), (0.28, -0.22), (0.38, -0.33), (0.42, -0.5), (0.38, -0.67), (0.28, -0.78), (0.12, -0.84)]
        lathe(mb, prof, n=20, mat=0)
        # fix UVs: lathe gives (arc-length, profile length); normalise v so the shader's vertical falloff works
        cyl(mb, (0, 0, -0.2), 0.14, 0.06, n=12, mat=1)
        cyl(mb, (0, 0, -0.86), 0.14, 0.06, n=12, mat=1)
        cyl(mb, (0, 0, -0.16), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.3), 0.045, 0.44, n=8, mat=2, r2=0.015)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_shadeng_' + color, [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('cloth_dark')], proto_coll())
    return _p(('shadeng', color), make)


LIGHT_COLORS = {'red': (1.0, 0.42, 0.15), 'yellow': (1.0, 0.55, 0.22), 'white': (1.0, 0.68, 0.42), 'green': (0.5, 0.9, 0.45), 'panel': (1.0, 0.42, 0.2)}
LIGHT_SCALE = 1.0  # global multiplier (set by build for engine/exposure)


def light_rig(name, P, coll_, color=(1.0, 0.4, 0.18), power=120.0, radius=0.25):
    """Point lights at P via vertex instancing (one light datablock, many instances)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 0 or power <= 0:
        return None
    me = bpy.data.meshes.new(name + '_pts')
    me.vertices.add(len(P))
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    par = bpy.data.objects.new(name + '_rig', me)
    coll_.objects.link(par)
    par.instance_type = 'VERTS'
    L = bpy.data.lights.new(name + '_L', 'POINT')
    L.energy = power * LIGHT_SCALE
    L.color = color
    # zero radius: Cycles tests every BSDF ray against all sphere lights (O(n) MIS loop) —
    # with ~1200 lantern lights that tripled render time.  Point lights are not intersectable.
    L.shadow_soft_size = 0.0
    try:
        L.use_soft_falloff = True
    except Exception:
        pass
    lo = bpy.data.objects.new(name + '_L', L)
    coll_.objects.link(lo)
    lo.parent = par
    return par


def hang(name, P, coll_, kind='gongdeng', color='red', scale=1.0, seed=0, yaw=None, power=None):
    """Instance hanging lanterns at hook points P (n,3) and light them."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 0:
        return None
    r = rng(seed)
    proto = proto_gongdeng(color) if kind == 'gongdeng' else proto_shadeng(color)
    ang = r.uniform(0, math.pi, len(P)) if yaw is None else np.full(len(P), yaw)
    S = np.full(len(P), scale) * r.uniform(0.95, 1.05, len(P))
    ob = instance(name, proto, P, quat_z(ang), S, coll_, attrs={'lan_rnd': r.random(len(P))})
    if power is None:
        power = 90.0 * scale ** 2
    centre = P + np.array([0, 0, -0.6 if kind == 'gongdeng' else -0.5]) * scale
    light_rig(name, centre, coll_, LIGHT_COLORS.get(color, (1, 0.4, 0.18)), power, 0.22 * scale)
    return ob


def proto_lamp_post():
    """Wooden lantern stand (燈架): stone footing, square post, braced arm, gilt cap."""
    def make():
        mb = MB()
        boxz(mb, -0.32, -0.32, 0, 0.32, 0.32, 0.38, mat=1)
        boxz(mb, -0.08, -0.08, 0.38, 0.08, 0.08, 3.75, mat=0)
        # arm toward +y with a diagonal brace
        boxz(mb, -0.06, -0.08, 3.38, 0.06, 1.12, 3.52, mat=0)
        sweep(mb, [(-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04)], [(0, 0.05, 2.85), (0, 0.62, 3.4)], mat=0, caps=True)
        lathe(mb, [(0.0, 3.75), (0.14, 3.75), (0.11, 3.85), (0.03, 3.98), (0.0, 4.02)], n=8, mat=2)
        return mb.obj('proto_lamppost', [mats.mat('wood_dark'), mats.mat('marble'), mats.mat('gold')], proto_coll())
    return _p('lamppost', make)


def lamp_posts(name, P, yaw, coll_, color='red', seed=3, scale=0.72):
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_posts', proto_lamp_post(), P, quat_z(yaw), None, coll_)
    # the lantern's cord (1.4 m x scale above its hook) ends at the arm
    hz = 3.38 - 1.4 * scale
    hooks = P + np.stack([-np.sin(yaw) * 1.0, np.cos(yaw) * 1.0, np.full(len(P), hz)], 1)
    return hang(name + '_lan', hooks, coll_, 'gongdeng', color, scale, seed, yaw=yaw, power=55.0)


def proto_pole():
    """天灯杆: tall lantern pole with a small canopy at the top."""
    def make():
        mb = MB()
        boxz(mb, -0.6, -0.6, 0, 0.6, 0.6, 0.5, mat=1)
        cyl(mb, (0, 0, 0.5), 0.16, 13.0, n=10, mat=0, r2=0.1)
        # canopy (small roof) at top
        lathe(mb, [(0.9, 12.6), (0.7, 12.9), (0.3, 13.25), (0.05, 13.5)], n=8, mat=2)
        cyl(mb, (0, 0, 13.4), 0.05, 0.6, n=6, mat=3)
        return mb.obj('proto_pole', [mats.mat('verm'), mats.mat('marble'), mats.mat('ridge_y'), mats.mat('gold')], proto_coll())
    return _p('pole', make)


def lantern_poles(name, P, coll_, seed=5):
    P = np.asarray(P, float).reshape(-1, 3)
    instance(name + '_poles', proto_pole(), P, None, None, coll_)
    return hang(name + '_lan', P + np.array([0, 0, 12.5]), coll_, 'shadeng', 'red', 1.5, seed, power=500.0)


# ─────────────────────────────────────────────────────────── trees
def proto_cypress(seed=0):
    """Ancient cypress (古柏): twisted trunk + clumped dark foliage masses."""
    def make():
        r = rng(100 + seed)
        mb = MB()
        h = 14.0
        # trunk: twisted sweep
        zs = np.linspace(0, h * 0.75, 12)
        wob = np.cumsum(r.normal(0, 0.15, (12, 2)), 0)
        path = np.c_[wob, zs]
        prof = [(0.45 * math.cos(a), 0.45 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        from .core import sweep as sw
        sw(mb, prof, path, up=(1, 0, 0), mat=1, caps=False, smooth=True)
        # foliage clumps
        for i in range(26):
            z = r.uniform(h * 0.28, h * 1.0)
            rad = (1.0 - (z / h) ** 1.6) * 3.4 + 0.9
            a = r.uniform(0, 2 * math.pi)
            d = r.uniform(0.2, 1.0) * rad * 0.8
            c = (wob[-1][0] + d * math.cos(a), wob[-1][1] + d * math.sin(a), z)
            s = r.uniform(1.2, 2.2) * (1.15 - z / h * 0.5)
            _blob(mb, c, (s, s, s * 0.75), r, mat=0)
        return mb.obj(f'proto_cypress_{seed}', [mats.mat('foliage'), mats.mat('bark')], proto_coll())
    return _p(('cypress', seed), make)


def proto_pine(seed=0):
    """Pine (油松) with flat layered crowns."""
    def make():
        r = rng(200 + seed)
        mb = MB()
        h = 12.0
        zs = np.linspace(0, h * 0.85, 10)
        wob = np.cumsum(r.normal(0, 0.25, (10, 2)), 0)
        path = np.c_[wob, zs]
        prof = [(0.35 * math.cos(a), 0.35 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
        from .core import sweep as sw
        sw(mb, prof, path, up=(1, 0, 0), mat=1, caps=False, smooth=True)
        for i in range(14):
            z = r.uniform(h * 0.45, h * 1.0)
            a = r.uniform(0, 2 * math.pi)
            d = r.uniform(0.5, 3.5)
            c = (wob[-1][0] + d * math.cos(a), wob[-1][1] + d * math.sin(a), z)
            s = r.uniform(1.6, 2.8)
            _blob(mb, c, (s * 1.3, s * 1.3, s * 0.45), r, mat=0)
            # branch
            sw(mb, [(0.08, 0), (0, 0.08), (-0.08, 0), (0, -0.08)], np.array([(wob[-1][0] * 0.7, wob[-1][1] * 0.7, z - 1.0), c]), up=(0, 0, 1), mat=1)
        return mb.obj(f'proto_pine_{seed}', [mats.mat('pine'), mats.mat('bark')], proto_coll())
    return _p(('pine', seed), make)


def proto_bare(seed=0):
    """Bare winter deciduous tree (槐/柳) — recursive branches."""
    def make():
        r = rng(300 + seed)
        mb = MB()
        segs = []

        def branch(p, d, L, rad, depth):
            n = 4
            pts = [np.array(p, float)]
            dd = np.array(d, float)
            for i in range(n):
                dd = dd + r.normal(0, 0.18, 3)
                dd[2] += 0.05
                dd /= np.linalg.norm(dd)
                pts.append(pts[-1] + dd * L / n)
            segs.append((np.array(pts), rad))
            if depth == 0:
                return
            k = 2 if depth > 1 else 3
            for j in range(k):
                t = r.uniform(0.5, 1.0)
                i = int(t * n)
                q = pts[i]
                nd = dd + r.normal(0, 0.6, 3)
                nd[2] = abs(nd[2]) + 0.25
                nd /= np.linalg.norm(nd)
                branch(q, nd, L * r.uniform(0.55, 0.75), rad * 0.6, depth - 1)
        branch((0, 0, 0), (0, 0, 1), 6.0, 0.32, 4)
        from .core import sweep as sw
        for pts, rad in segs:
            k = 6 if rad > 0.08 else 4
            prof = [(rad * math.cos(a), rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, k + 1)[:-1]]
            sw(mb, prof, pts, up=(1, 0.3, 0.2), mat=0, smooth=True)
        return mb.obj(f'proto_bare_{seed}', [mats.mat('bark')], proto_coll())
    return _p(('bare', seed), make)


def _blob(mb, c, s, r, mat=0, n=10):
    """Noisy ellipsoid clump."""
    u = np.linspace(0, math.pi, n // 2 + 1)
    v = np.linspace(0, 2 * math.pi, n, endpoint=False)
    U, Vv = np.meshgrid(u, v, indexing='ij')
    X = np.sin(U) * np.cos(Vv)
    Y = np.sin(U) * np.sin(Vv)
    Z = np.cos(U)
    k = 1 + r.normal(0, 0.18, X.shape)
    k[0, :] = k[0, 0]
    k[-1, :] = k[-1, 0]
    P = np.stack([c[0] + X * s[0] * k, c[1] + Y * s[1] * k, c[2] + Z * s[2] * k], -1)
    nu, nv = P.shape[:2]
    V = P.reshape(-1, 3)
    F = []
    for i in range(nu - 1):
        for j in range(nv):
            j1 = (j + 1) % nv
            F.append((i * nv + j, i * nv + j1, (i + 1) * nv + j1, (i + 1) * nv + j))
    mb.add(V, F, mat=mat, smooth=True)


def trees(name, P, kind, coll_, seed=0, scale=(0.8, 1.2), variants=3):
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    out = []
    groups = r.integers(0, variants, len(P))
    for v in range(variants):
        sel = groups == v
        if not sel.any():
            continue
        proto = {'cypress': proto_cypress, 'pine': proto_pine, 'bare': proto_bare}[kind](v)
        S = r.uniform(*scale, sel.sum())
        out.append(instance(f'{name}_{v}', proto, P[sel], quat_z(r.uniform(0, 2 * math.pi, sel.sum())), S, coll_))
    return out


# ─────────────────────────────────────────────────────────── courtyard furniture
def proto_vat():
    """Bronze water vat (铜缸) on a stone base."""
    def make():
        mb = MB()
        boxz(mb, -0.9, -0.9, 0, 0.9, 0.9, 0.35, mat=1)
        lathe(mb, [(0.9, 0.35), (1.1, 0.6), (1.2, 1.0), (1.15, 1.4), (1.05, 1.6), (1.12, 1.66), (1.0, 1.66), (0.9, 1.55)], n=24, mat=0)
        for a in (0, math.pi):
            box(mb, (1.18 * math.cos(a), 1.18 * math.sin(a), 1.3), (0.2, 0.25, 0.25), mat=0)
        return mb.obj('proto_vat', [mats.mat('bronze'), mats.mat('marble')], proto_coll())
    return _p('vat', make)


def proto_lion():
    """Bronze guardian lion on a plinth (simplified seated silhouette)."""
    def make():
        mb = MB()
        boxz(mb, -1.0, -0.7, 0, 1.0, 0.7, 1.4, mat=1)
        boxz(mb, -1.1, -0.8, 1.4, 1.1, 0.8, 1.6, mat=1)
        # body
        sil = [(-0.8, 0), (0.7, 0), (0.75, 0.5), (0.55, 1.0), (0.7, 1.5), (0.6, 2.0), (0.3, 2.25), (-0.1, 2.15), (-0.2, 1.7), (-0.75, 1.2), (-0.85, 0.5)]
        from .core import tess
        V = []
        t = 0.75
        for s in (-t, t):
            for a, b in sil:
                V.append((a, s, 1.6 + b))
        V = np.array(V)
        n = len(sil)
        tris = tess(sil)
        F = [(q[2], q[1], q[0]) for q in tris] + [(n + q[0], n + q[1], n + q[2]) for q in tris]
        F += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        mb.add(V, F, mat=0, smooth=False)
        lathe(mb, [(0.45, 3.3), (0.55, 3.55), (0.5, 3.85), (0.3, 4.0), (0.0, 4.05)], c=(0.4, 0, 0), n=12, mat=0)
        return mb.obj('proto_lion', [mats.mat('bronze'), mats.mat('marble')], proto_coll())
    return _p('lion', make)


def proto_huabiao():
    """华表: carved marble column with cloud board and crouching beast on top."""
    def make():
        mb = MB()
        boxz(mb, -1.6, -1.6, 0, 1.6, 1.6, 0.6, mat=0)
        lathe(mb, [(1.3, 0.6), (1.2, 0.9), (0.9, 1.1), (0.8, 1.6), (0.9, 1.9)], n=8, mat=0)
        cyl(mb, (0, 0, 1.9), 0.48, 8.0, n=8, mat=0, r2=0.44)
        # cloud board (云板)
        boxz(mb, -1.4, -0.12, 7.8, 1.4, 0.12, 8.6, mat=0)
        lathe(mb, [(0.7, 9.9), (0.8, 10.1), (0.75, 10.3), (0.0, 10.3)], n=12, mat=0)
        box(mb, (0, 0, 10.75), (0.55, 0.9, 0.9), mat=0)
        return mb.obj('proto_huabiao', [mats.mat('marble')], proto_coll())
    return _p('huabiao', make)


def proto_incense():
    """Bronze tripod incense burner (鼎) on a marble base."""
    def make():
        mb = MB()
        boxz(mb, -0.8, -0.8, 0, 0.8, 0.8, 0.9, mat=1)
        lathe(mb, [(0.2, 0.9), (0.55, 1.1), (0.7, 1.5), (0.55, 1.9), (0.62, 2.0), (0.45, 2.05)], n=16, mat=0)
        lathe(mb, [(0.62, 2.05), (0.5, 2.6), (0.25, 3.0), (0.1, 3.4), (0.0, 3.5)], n=8, mat=0)
        return mb.obj('proto_incense', [mats.mat('bronze'), mats.mat('marble')], proto_coll())
    return _p('incense', make)


def objects(name, kind, P, yaw, coll_, scale=None):
    fn = {'vat': proto_vat, 'lion': proto_lion, 'huabiao': proto_huabiao, 'incense': proto_incense}[kind]
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    return instance(name, fn(), P, quat_z(yaw), scale, coll_)


# ─────────────────────────────────────────────────────────── 鳌山 lantern mountain
def _crag(R, H, t, a, ph):
    """Radius of a 鳌山 peak at height fraction t and azimuth a: tapering mass with
    three main ridges and gullies (angular lobes) and terraced ledges."""
    base = R * max(1 - t ** 1.35, 0.0) ** 0.8
    ridges = 1 + 0.17 * math.sin(3 * a + ph) + 0.09 * math.sin(7 * a + 2 * ph)
    ledges = 1 + 0.10 * math.sin(t * math.pi * 5 + ph)
    return base * ridges * ledges + 0.2


def _peak(mb, cx, cy, R, H, r, mat=0, nr=26, nl=15, lean=0.0, ph=0.0):
    """Craggy peak (timber frame dressed in pine boughs and rockwork)."""
    V = []
    for i in range(nl + 1):
        t = i / nl
        z = H * t
        for j in range(nr):
            a = 2 * math.pi * (j + 0.5 * (i % 2)) / nr
            rad = _crag(R, H, t, a, ph) * (1 + 0.12 * (r.random() - 0.5) * (1 - t * 0.5))
            V.append((cx + rad * math.cos(a) + lean * t * H * 0.1, cy + rad * math.sin(a) * 0.8, z))
    V.append((cx + lean * H * 0.1, cy, H + 0.6))
    F = []
    for i in range(nl):
        for j in range(nr):
            a0 = i * nr + j
            a1 = i * nr + (j + 1) % nr
            F.append((a0, a1, a1 + nr, a0 + nr))
    top = len(V) - 1
    for j in range(nr):
        F.append((nl * nr + j, nl * nr + (j + 1) % nr, top))
    mb.add(V, F, mat=mat, smooth=True)


def aoshan(name, x, y, coll_, w=44.0, d=18.0, h=24.0, seed=11):
    """Ming Lantern-Festival 鳌山灯: an artificial mountain of timber frames dressed in
    pine boughs, with peaks, studded with hundreds of lanterns in tiers and a pavilion
    on the summit (after 《明宪宗元宵行乐图》: 结彩为山, 叠灯万盏)."""
    C = coll(name, coll_)
    r = rng(seed)
    mb = MB()
    # peaks: (dx, dy, base radius, height)
    peaks = [(0.0, 1.5, 9.5, h * 1.12), (-12.5, 0.5, 7.5, h * 0.66), (12.0, 1.0, 7.8, h * 0.72), (-21.0, 0.0, 5.8, h * 0.44),
             (21.0, 0.5, 5.6, h * 0.40), (-6.0, -4.0, 5.0, h * 0.34), (6.5, -3.5, 5.2, h * 0.38)]
    phs = r.uniform(0, 2 * math.pi, len(peaks))
    for (dx, dy, R, H), ph in zip(peaks, phs):
        _peak(mb, x + dx, y + dy, R, H, r, mat=0, ph=ph)
    # base platform (timber skirt) with six dark gate openings (六门)
    boxz(mb, x - w / 2, y - d / 2, 0, x + w / 2, y + d / 2, 2.2, mat=2)
    for i in range(6):
        cx = x + (i - 2.5) * w / 6.5
        boxz(mb, cx - 1.1, y - d / 2 - 0.05, 0, cx + 1.1, y - d / 2 + 0.6, 2.0, mat=3)
    # 叠灯: rows of lanterns packed over the peaks' front faces (a mountain made of lanterns)
    lan_pts, lan_cols = [], []
    for pi_, ((dx, dy, R, H), ph) in enumerate(zip(peaks, phs)):
        z = 2.9
        row = 0
        while z < H - 0.8:
            t0 = z / H
            arc = 2 * math.pi
            n = max(3, int(arc * _crag(R, H, t0, 0.0, ph) / r.uniform(1.05, 1.35)))
            for j in range(n):
                a = j / n * arc + (0.5 / n * arc if row % 2 else 0.0) + r.uniform(-0.04, 0.04)
                # rows follow tilted strata; gullies between the ridges stay dark (pine and rock)
                zz = z + 0.7 * math.sin(a + ph) * (1 - t0)
                if zz > H - 0.8 or math.sin(3 * a + ph) < -0.5 or r.random() < 0.12:
                    continue
                t = zz / H
                rad = _crag(R, H, t, a, ph)
                px = x + dx + (rad + 0.3) * math.cos(a)
                py = y + dy + (rad + 0.3) * math.sin(a) * 0.8
                lan_pts.append((px, py, zz + r.uniform(-0.15, 0.15)))
                # colour bands: red body, golden rows every 4th, a few white/green accents
                if row % 4 == 2:
                    c = 'yellow'
                else:
                    c = r.choice(['red'] * 8 + ['white', 'green', 'yellow'])
                lan_cols.append(c)
            z += 1.28
            row += 1
    # summit pavilion
    from .roof import Roof, roof_mats
    rb = MB()
    pz = h * 1.12 + 0.4
    boxz(mb, x - 2.2, y - 0.7, pz - 0.6, x + 2.2, y + 3.7, pz, mat=2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cyl(mb, (x + sx * 1.6, y + 1.5 + sy * 1.6, pz), 0.15, 3.0, n=8, mat=2)
    Roof('zanjian', 2.7, 2.7, 0.0, 0.8, scale=0.4, finial=True, beasts=0).build(rb, M=T(x, y + 1.5, pz + 3.2))
    rb.obj(name + '_pavroof', roof_mats('y'), C)
    mb.obj(name + '_mass', [mats.mat('aoshan_pine'), mats.mat('pine'), mats.mat('verm'), mats.mat('black')], C)
    P = np.array(lan_pts)
    cols = np.array(lan_cols)
    lit = r.random(len(P)) < 0.11
    for c in ('red', 'yellow', 'white', 'green'):
        sel = cols == c
        if sel.any():
            hang(f'{name}_lan_{c}', P[sel] + np.array([0, 0, 0.55]), C, 'shadeng', c, 0.6, seed + hash(c) % 100, power=0.0)
    # light from a sparse subset (the rest glow without lighting, to keep renders fast)
    light_rig(f'{name}_lights', P[lit] + np.array([0, -0.3, 0.2]), C, (1.0, 0.45, 0.2), 34.0)
    print('[aoshan] lanterns', len(P), 'lights', int(lit.sum()))
    # festoons: lantern strings draped between the peaks across the front
    pts = []
    for k in range(4):
        zz = 3.4 + k * 3.4
        ww = w * (0.95 - k * 0.2)
        for t in np.linspace(-0.5, 0.5, 30):
            pts.append((x + t * ww, y - d * 0.5 - 1.2 + k * 1.2, zz + 0.9 - 1.0 * math.cos(t * math.pi * 5) ** 2))
    hang(name + '_festoon', np.array(pts), C, 'shadeng', 'red', 0.42, seed + 1, power=8.0)
    # the glowing mountain washes the plaza: one broad soft area light on each face
    for side, yy, rot in (('S', y - d * 0.75, -math.pi / 2), ('N', y + d * 0.75, math.pi / 2)):
        L = bpy.data.lights.new(f'{name}_wash_{side}', 'AREA')
        L.shape = 'RECTANGLE'
        L.size, L.size_y = w * 0.8, h * 0.5
        L.energy = 2600.0 if side == 'S' else 1300.0
        L.color = (1.0, 0.62, 0.38)
        lo = bpy.data.objects.new(f'{name}_wash_{side}', L)
        C.objects.link(lo)
        lo.location = (x, yy, h * 0.3)
        lo.rotation_euler = (rot, 0.0, 0.0)
        lo.visible_camera = False
        lo.visible_glossy = False
    return C
