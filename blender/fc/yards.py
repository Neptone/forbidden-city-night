"""The palace quarters either side of the axis, as they stood in the last winter of the Ming.

Laid out after the walk through the palace in 劉若愚 《酌中志》 卷十七 (大內規制紀略), written by a eunuch
who had lived there: who had which yard, which way its gate looked, what stood next to it.  East of
the axis the Grand Secretariat, the silver vaults, the incense store and the long archive facing west,
the stables, the heir's 慈慶宮 with its four small palaces and its garden, the 奉先殿, the 仁壽宮 where old
consorts lived out their days; west of it the 仁智殿, the great kitchen, the wine house, the 慈寧宮 with
its garden, the 隆德殿 with its two flagpoles, the 英華殿 with its two bodhi trees; and along the foot of
the wall the fifty-four doors of the 廊下家, the eunuchs' lodgings among their jujube trees.

The memoir gives order and neighbours, not measurements: where a yard's size is not known from its
Qing successor on the same ground, it is fitted to the space between its neighbours (RESEARCH.md).

Every yard is drawn by hand below in a few lines; the halls come from fc.hall at its lighter level of
detail, equal ones sharing their meshes."""
import math
import numpy as np
import bpy
from .core import MB, boxz, cyl, lathe, coll, rng, T, sweep
from . import mats, parts, dressing
from .hall import Hall
from .mats import NB, new_mat

E, W_ = 1, -1
S0 = -472.0                                 # inner face of the palace wall, south; +472 north


# ───────────────────────────────────────────────────────────── materials
def m_yard_path(name):
    """A way swept through a court's snow for the evening round: grey brick between ragged edges, a
    film the broom left behind.  Col.r = 1 along the middle, 0 at the edges."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    br = b.N.new('ShaderNodeTexBrick')
    br.offset = 0.5
    b.set(br.inputs['Vector'], b.comb(s[0], s[1], 0.0))
    br.inputs['Color1'].default_value = (0.15, 0.147, 0.14, 1)
    br.inputs['Color2'].default_value = (0.09, 0.089, 0.087, 1)
    br.inputs['Mortar'].default_value = (0.4, 0.41, 0.43, 1)          # snow left in the joints
    br.inputs['Scale'].default_value = 1.0
    br.inputs['Mortar Size'].default_value = 0.016
    br.inputs['Brick Width'].default_value = 0.96
    br.inputs['Row Height'].default_value = 0.48
    n = b.noise(pos, 1.3, 4, 0.65)
    e = b.sep(b.attr('Col'))[0]
    bare = b.maprange(b.math('ADD', e, b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 0.75)), 0.26, 0.42, 0.0, 1.0)
    film = b.maprange(b.noise(pos, 0.45, 4, 0.7), 0.46, 0.72, 0.0, 0.55)
    col, rough, sm = mats._fresh(b, br.outputs['Color'], 0.8, up=(0.7, 0.9), scale=0.06, trample=True,
                                 swept=b.math('MULTIPLY', bare, b.math('SUBTRACT', 1.0, film)))
    b.out(b.principled(base=col, rough=rough, normal=mats._snow_normal(b, sm, None, trample=True)))
    return m


def m_brick_wall(name):
    """Service-yard walls: grey brick, rubbed and stained, tonight's snow blown against the foot."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    z = b.sep(pos)[2]
    h = mats._along(b)
    br = b.N.new('ShaderNodeTexBrick')
    br.offset = 0.5
    b.set(br.inputs['Vector'], b.comb(h, z, 0.0))
    br.inputs['Color1'].default_value = (0.135, 0.133, 0.128, 1)
    br.inputs['Color2'].default_value = (0.095, 0.094, 0.092, 1)
    br.inputs['Mortar'].default_value = (0.2, 0.198, 0.19, 1)
    br.inputs['Scale'].default_value = 1.0
    br.inputs['Mortar Size'].default_value = 0.008
    br.inputs['Brick Width'].default_value = 0.4
    br.inputs['Row Height'].default_value = 0.12
    n = b.noise(pos, 0.5, 5, 0.65)
    k = b.maprange(n, 0.3, 0.7, 0.62, 1.2)
    c = b.mixc(1.0, br.outputs['Color'], b.comb(k, k, k), 'MULTIPLY')
    sn = b.maprange(b.noise(pos, 1.1, 4, 0.65), 0.3, 0.7, 0.0, 0.8)
    c = b.mixc(b.maprange(b.math('SUBTRACT', sn, z), 0.0, 0.12, 0.0, 0.85), c, mats.SNOW['col'])
    b.out(b.principled(base=c, rough=0.9))
    return m


def m_flag(name):
    """Prayer pennants (神幡): old yellow silk, gathered by the frost."""
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.geom('Position'), 1.4, 4, 0.6)
    b.out(b.principled(base=b.mixc(n, (0.22, 0.12, 0.022), (0.4, 0.24, 0.05)), rough=0.85))
    return m


for _f in (m_yard_path, m_brick_wall, m_flag):
    setattr(mats, _f.__name__, _f)

X_MATS = ['wood_dark', 'stone_gray', 'snow_cap', 'marble', 'verm', 'flag', 'rock']


# ───────────────────────────────────────────────────────────── the halls, by use
def _bays(n, b, mid):
    v = [b] * n
    v[n // 2] = mid
    return v


def spec(kind, n, tile='y'):
    """Numbers for fc.hall by use and rank: few, so equal halls share their meshes."""
    g = dict(tile=tile, lod=1, paint='xuanzi', gallery='none', dg=None, doors=1, beasts=0)
    if kind == 'grand':                                      # the chief hall of a great palace
        g.update(bw=_bays(n, 4.8, 6.0), bd=[4.2, 5.6, 4.2], ch=5.8, roof='xieshan', gallery='front', dg=(2, 0.08), ove=1.8, doors=3, beasts=7,
                 tm=(1.5, 2.2))
    elif kind == 'hip':                                      # 廡殿: a hipped roof, for the few halls of that rank
        g.update(bw=_bays(n, 4.8, 6.0), bd=[4.2, 5.6, 4.2], ch=5.8, roof='wudian', gallery='front', dg=(2, 0.08), ove=1.8, doors=3, beasts=7,
                 tm=(1.5, 2.2), push=1.6)
    elif kind == 'double':                                   # 重檐
        g.update(bw=[2.6] + _bays(n, 4.8, 6.0) + [2.6], bd=[2.6, 4.8, 5.6, 4.8, 2.6], ch=5.6, roof='xieshan', double=True, gallery='around', dg=(2, 0.08),
                 dg2=(2, 0.08), ove=1.8, doors=3, beasts=7, tm=(1.6, 2.4))
    elif kind == 'double_hip':
        g.update(bw=[2.6] + _bays(n, 4.8, 6.0) + [2.6], bd=[2.6, 4.8, 5.6, 4.8, 2.6], ch=5.6, roof='wudian', double=True, gallery='around', dg=(2, 0.08),
                 dg2=(2, 0.08), ove=1.8, doors=3, beasts=7, tm=(1.6, 2.4), push=1.8)
    elif kind == 'tower':                                    # a two-storeyed pavilion (閣)
        g.update(bw=[2.2, 3.2, 3.6, 3.2, 2.2], bd=[2.2, 3.4, 3.4, 2.2], ch=5.0, roof='xieshan', double=True, gallery='around', dg=(1, 0.07), dg2=(2, 0.07),
                 ove=1.5, doors=3, beasts=5, tm=(1.2, 1.8))
    elif kind == 'main':
        g.update(bw=_bays(n, 3.9, 4.8), bd=[3.2, 4.8, 3.0], ch=4.7, roof='xieshan', gallery='front', dg=(1, 0.07), ove=1.5, doors=3, beasts=5, tm=(0.9, 1.5))
    elif kind == 'mainhip':                                  # 景陽宮 and 咸福宮 differ from the other ten: hipped, three bays
        g.update(bw=[4.7, 5.6, 4.7], bd=[2.9, 4.9, 2.9], ch=4.7, roof='wudian', gallery='front', dg=(1, 0.07), ove=1.5, doors=3, beasts=5,
                 tm=(0.9, 1.5), push=1.2)
    elif kind == 'hall':
        g.update(bw=_bays(n, 3.6, 4.2), bd=[1.7, 5.6], ch=4.1, roof='xuanshan', gallery='front', ove=1.2, beasts=3, doors=3 if n >= 5 else 1, tm=(0.6, 1.0))
    elif kind == 'rear':
        g.update(bw=_bays(n, 3.7, 4.2), bd=[1.7, 6.2], ch=4.3, roof='yingshan', gallery='front', ove=1.2, beasts=3, doors=3 if n >= 5 else 1, tm=(0.6, 1.0))
    elif kind == 'side':
        g.update(bw=[3.4] * n, bd=[1.5, 4.2], ch=3.7, roof='yingshan', gallery='front', ove=1.0, tm=(0.45, 0.7))
    elif kind == 'ear':                                      # 耳房 beside a rear hall
        g.update(bw=[3.0] * n, bd=[4.4], ch=3.4, roof='yingshan', ove=0.8, tm=(0.4, 0.5))
    elif kind == 'room':
        g.update(bw=[3.3] * n, bd=[4.6], ch=3.2, roof='yingshan', ove=0.8, tm=(0.3, 0.5), steps='f')
    elif kind == 'shed':                                     # 披屋, a low lean-to against the yard's wall: tools, coal, a hen-house
        g.update(bw=[2.7] * n, bd=[3.0], ch=2.35, roof='yingshan', ove=0.55, tm=(0.15, 0.3), steps='f')
    elif kind == 'row':
        g.update(bw=[3.4] * n, bd=[5.0], ch=3.4, roof='yingshan', ove=0.9, tm=(0.35, 0.5), steps='f', doors=3 if n >= 9 else 1)
    elif kind == 'store':                                    # 庫: thick walls, plank doors, no windows
        g.update(bw=[3.9] * n, bd=[6.6], ch=4.6, roof='yingshan', gate=True, ove=1.0, tm=(0.7, 0.8), steps='f', doors=3 if n >= 7 else 1)
    elif kind == 'kitchen':
        g.update(bw=[3.9] * n, bd=[2.6, 5.4, 2.6], ch=4.4, roof='xuanshan', ove=1.2, tm=(0.4, 0.8), steps='f', doors=5 if n >= 7 else 3)
    elif kind == 'gate':
        g.update(bw=[3.0, 4.0, 3.0], bd=[2.7, 2.7], ch=4.0, roof='xieshan', gallery='frontback', gate=True, ove=1.2, beasts=3, tm=(0.5, 1.0))
    elif kind == 'gate5':
        g.update(bw=[3.8, 4.2, 5.0, 4.2, 3.8], bd=[3.4, 3.4], ch=5.0, roof='xieshan', gallery='frontback', gate=True, doors=3, dg=(1, 0.08), ove=1.5, beasts=5,
                 tm=(0.9, 1.4))
    elif kind == 'gate1':
        g.update(bw=[3.4], bd=[2.6], ch=3.5, roof='xuanshan', gate=True, ove=0.9, tm=(0.25, 0.4))
    elif kind == 'ting':                                     # square pavilion
        g.update(bw=[2.2, 3.4, 2.2], bd=[2.2, 3.4, 2.2], ch=3.6, roof='xieshan', gallery='around', dg=(1, 0.06), ove=1.2, beasts=3, tm=(0.6, 1.0))
    elif kind == 'zan':
        g.update(bw=[4.8], bd=[4.8], ch=3.4, roof='zanjian', ove=1.1, finial=True, beasts=3, tm=(0.5, 0.9))
    elif kind == 'well':                                     # 井亭
        g.update(bw=[2.6], bd=[2.6], ch=2.9, roof='zanjian', ove=0.7, finial=True, beasts=0, gate=True, doors=1, tm=(0.25, 0.4))
    else:
        raise KeyError(kind)
    return g


def depth(kind, n=3):
    return float(sum(spec(kind, max(n, 3))['bd']))


def width(kind, n):
    return float(sum(spec(kind, n)['bw']))


# ───────────────────────────────────────────────────────────── the kit
class Kit:
    """Collects what all the yards share: walls by coping, swept ways, small things, trees, lamps,
    footprints."""
    COP = {'y': ['wall_red', 'wall_base', 'ridge_y'], 'green': ['wall_red', 'wall_base', 'ridge_green'],
           'gray': ['brick_wall', 'wall_base', 'ridge_gray']}

    def __init__(s, C):
        s.C = C
        s.W = {k: MB() for k in s.COP}
        s.P, s.X = MB(), MB()
        s.T = {'cypress': [], 'ancient': [], 'juniper': [], 'pine': [], 'bare': []}
        s.lamps, s.foot, s.stumps = [], [], []
        s.H, s.S, s.Y = [], [], []          # every hall, wall and yard, for live()
        s.n = 0
        s.r = rng(1644)

    def hall(s, kind, n, x, y, rz=0.0, tile='y', glow=0.0, z=0.0, name=None):
        s.n += 1
        sp = spec(kind, n, tile)
        h = Hall(name or f'Yard_{s.n:03d}_{kind}{n}', x, y, z, rz=rz, **dict(sp, glow=glow)).build(s.C)
        s.H.append(dict(kind=kind, x=x, y=y, rz=rz, w=float(sum(sp['bw'])), d=float(sum(sp['bd'])), ext=sp['tm'][1] + 0.34 * round(sp['tm'][0] / 0.16), glow=glow, hall=h))
        return h

    def wall(s, p0, p1, tile='y', h=5.0, t=1.1):
        from .site import red_wall
        if math.dist(p0, p1) > 0.6:
            red_wall(s.W[tile], p0, p1, h=h, t=t)
            s.S.append((*p0[:2], *p1[:2]))

    def way(s, P, hw=0.9, z=0.035):
        """A swept way along the polyline P."""
        P = np.asarray(P, float)
        for a, b in zip(P[:-1], P[1:]):
            s.nway = getattr(s, 'nway', 0) + 1
            z_ = z + 0.0009 * (s.nway % 17)                       # (where two of them cross they must not lie in one plane)
            L = float(np.linalg.norm(b - a))
            u = (b - a) / max(L, 1e-6)
            n = np.array([-u[1], u[0]])
            a_, b_ = a - u * hw * 0.8, b + u * hw * 0.8
            k = max(1, int(L / 6.0))
            V, c = [], []
            for i in range(k + 1):
                q = a_ + (b_ - a_) * i / k
                end = 0.0 if i in (0, k) else 1.0
                for d, r_ in ((-1.35, 0.0), (0.0, max(end, 0.45)), (1.35, 0.0)):
                    V.append((*(q + n * hw * d), z_))
                    c.append((r_, 0, 0, 1))
            F = [(3 * i + j, 3 * (i + 1) + j, 3 * (i + 1) + j + 1, 3 * i + j + 1) for i in range(k) for j in range(2)]
            F = [tuple(reversed(f)) for f in F] if np.cross(np.r_[u, 0], np.r_[n, 0])[2] < 0 else F
            F = [tuple(reversed(f)) for f in F] if np.cross(np.subtract(V[F[0][1]], V[F[0][0]]), np.subtract(V[F[0][2]], V[F[0][0]]))[2] < 0 else F
            cc = np.array(c, np.float32)
            s.P.add(np.array(V), F, col=cc[np.array(F).ravel()])

    def ridges(s, a, b, hw, E, ways):
        """What was shovelled off the way a-b, thrown out to either side of it: broken ridges, knee-high where the man stood longest,
        with the gaps he left.  E: walls and buildings (m, 4); ways: all swept ways of the yard, [(a, b, half-width)], kept clear."""
        from .core import grid
        a, b, r = np.asarray(a, float), np.asarray(b, float), s.r
        L = float(np.linalg.norm(b - a))
        if L < 2.5:
            return
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        k = max(6, int(L / 0.5))
        x = np.linspace(0, L, k + 1)
        for sg in (-1, 1):
            f = r.uniform(0, 6.28, 3)
            h = 0.42 + 0.36 * np.sin(x * 0.8 + f[0]) + 0.3 * np.sin(x * 2.0 + f[1]) + 0.2 * np.sin(x * 4.3 + f[2]) + r.normal(0, 0.1, k + 1)
            w = 0.42 + 0.3 * np.clip(h, 0, 1.2) + r.normal(0, 0.03, k + 1)
            c = a + u * x[:, None] + n * (sg * (hw * 1.25 + w * 0.85 + 0.12 * np.sin(x * 1.3 + f[1])))[:, None]
            if _blocked(c[:-1], c[1:], E).any() or _blocked(c[None, 0], c[None, -1], E).any():
                continue
            for (p, q, hq) in ways:                               # nobody heaps snow on another way
                p, q = np.asarray(p, float), np.asarray(q, float)
                d = q - p
                t = np.clip(((c - p) @ d) / max(float(d @ d), 1e-6), 0, 1)
                h = np.where(np.linalg.norm(c - p - t[:, None] * d, axis=1) < hq * 1.1 + w, 0.0, h)
            h = 0.4 * np.clip(h, 0, 1.25) * np.clip(np.minimum(x, L - x) / 0.9, 0, 1) * r.uniform(0.75, 1.25)
            if h.max() < 0.08:
                continue
            pr = np.array([(-1.0, -0.12), (-0.62, 0.55), (-0.2, 1.0), (0.3, 0.86), (0.7, 0.36), (1.0, -0.12)])
            V = np.zeros((k + 1, len(pr), 3))
            V[..., :2] = c[:, None] + n * (sg * pr[None, :, 0] * w[:, None])[..., None]
            V[..., 2] = h[:, None] * pr[None, :, 1] * r.uniform(0.86, 1.14, (k + 1, len(pr))) - 0.03
            grid(s.X, V, mat=2, smooth=True, flip=sg < 0)

    def walk(s, P, hw=0.5, w=0.42, wander=0.5, step=5.0):
        """Footprints along the polyline P (joined to fc.people.FOOTFALL)."""
        P = np.asarray(P, float)
        q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.linalg.norm(b - a))
            k = max(1, int(L / step))
            n = np.array([-(b - a)[1], (b - a)[0]]) / max(L, 1e-6)
            for j in range(1, k + 1):
                q.append(a + (b - a) * j / k + n * (0.0 if j == k else s.r.normal(0, wander)))
        for a, b in zip(q[:-1], q[1:]):
            s.foot.append(('line', float(a[0]), float(a[1]), float(b[0]), float(b[1]), hw, w))

    # small things
    def well(s, x, y):
        lathe(s.X, [(0.0, 0.0), (0.95, 0.0), (0.95, 0.16), (0.62, 0.16), (0.55, 0.62), (0.42, 0.66), (0.0, 0.5)], n=14, c=(x, y, 0), mat=1)

    def stack(s, x, y, L, w, h, rz=0.0, mat=0):
        """A rick of firewood, charcoal baskets or hay with the night's snow lying on it."""
        r = s.r
        M = T(x, y, 0.0, rz)
        k = max(2, int(L / 1.1))
        for i in range(k):
            x0 = -L / 2 + L * i / k
            hh = h * r.uniform(0.72, 1.05)
            ww = w * r.uniform(0.86, 1.0)
            boxz(s.X, x0 + 0.02, -ww / 2, 0, x0 + L / k - 0.02, ww / 2, hh, mat=mat, M=M)
            boxz(s.X, x0 - 0.02, -ww / 2 - 0.05, hh, x0 + L / k + 0.02, ww / 2 + 0.05, hh + r.uniform(0.12, 0.24), mat=2, M=M)

    def flagpole(s, x, y, h=23.0, face=0.0):
        """幡竿: a timber mast on clamp stones, a crossbar under its finial and a long pennant."""
        M = T(x, y, 0.0, face)
        for sx in (-1, 1):
            boxz(s.X, sx * 0.34 - 0.16, -0.3, 0, sx * 0.34 + 0.16, 0.3, 2.1, mat=3, M=M)
        cyl(s.X, (0, 0, 0), 0.24, h, n=10, mat=4, r2=0.11, M=M)
        lathe(s.X, [(0.0, h), (0.2, h + 0.05), (0.26, h + 0.25), (0.14, h + 0.45), (0.05, h + 0.75), (0.0, h + 0.8)], n=10, mat=4, M=M)
        boxz(s.X, -0.08, -1.5, h - 1.5, 0.08, 0.35, h - 1.36, mat=4, M=M)
        z0, L, r = h - 1.5, h * 0.46, s.r
        ph = r.uniform(0, 6.28)
        V, F = [], []
        k = 22
        for i in range(k + 1):
            t = i / k
            for u in (-0.36, 0.0, 0.36):
                a = 0.5 * math.sin(2.2 * t + ph) + 0.9 * t * t
                V.append((u * math.cos(a) * (1 - 0.15 * t) + 0.14 * t * math.sin(7 * t + ph), -1.35 + u * math.sin(a) + 0.2 * t * math.sin(5 * t + 2 * ph),
                          z0 - L * t))
        for i in range(k):
            for j in range(2):
                F.append((3 * i + j, 3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3))
        s.X.add(np.array(V), F, mat=5, M=M, smooth=True)

    def stele(s, x, y, h=2.6, rz=0.0):
        M = T(x, y, 0.0, rz)
        boxz(s.X, -0.75, -0.4, 0, 0.75, 0.4, 0.5, mat=3, M=M)
        boxz(s.X, -0.5, -0.13, 0.5, 0.5, 0.13, h, mat=3, M=M)
        boxz(s.X, -0.56, -0.18, h, 0.56, 0.18, h + 0.42, mat=3, M=M)

    def rocks(s, x, y, rad, n, h):
        for _ in range(n):
            a, q = s.r.uniform(0, 6.28), rad * math.sqrt(s.r.random())
            sz = s.r.uniform(0.35, 1.0)
            dressing.boulder(s.X, (x + q * math.cos(a), y + q * math.sin(a), h * 0.3 * sz), (1.6 * sz, 1.2 * sz, h * sz), s.r, mat=6)

    def finish(s):
        for k, mb in s.W.items():
            if mb.n:
                mb.obj(f'Yard_walls_{k}', [mats.mat(m) for m in s.COP[k] + ['pave'] * 3 + ['coping_snow' + {'y': '', 'green': '_green', 'gray': '_gray'}[k]]], s.C)
        s.P.obj('Yard_ways', [mats.mat('yard_path')], s.C)
        s.X.obj('Yard_things', [mats.mat(m) for m in X_MATS], s.C)
        for k, P in s.T.items():
            if P:
                P = np.array(P)
                for j, (lo, hi) in enumerate(((0.0, 0.62), (0.62, 0.95), (0.95, 9.0))):           # by size, so each size keeps its spread
                    sel = (P[:, 2] >= lo) & (P[:, 2] < hi)
                    if sel.any():
                        m_ = float(P[sel, 2].mean())
                        dressing.trees(f'Yard_{k}_{j}', np.c_[P[sel, :2], np.zeros(int(sel.sum()))], k, s.C, seed=71 + j, scale=(m_ * 0.85, m_ * 1.15))
        if s.lamps:
            L = np.array(s.lamps)
            for q, col in enumerate(('red', 'yellow')):
                sel = (np.arange(len(L)) % 5 == 4) == bool(q)
                if sel.any():
                    dressing.hang(f'Yard_lamps_{col}', L[sel], s.C, 'gongdeng' if q == 0 else 'shadeng', col, 0.75, seed=91 + q, power=34.0)


class Yard:
    """One walled yard between (x0, y0) and (x1, y1), its gate on side `face`.  Everything inside is
    placed as (u, v): u metres to the right of the middle as one comes in, v metres in from the gate's
    side."""
    ROT = {'S': 0.0, 'N': math.pi, 'W': -math.pi / 2, 'E': math.pi / 2}

    def __init__(s, K, x0, y0, x1, y1, face='S', tile='y', h=5.0, t=1.1, gate='gate', gu=0.0, lit=0.0, wall=None, lamp=False, back=None):
        s.K, s.tile, s.h, s.t, s.lit = K, tile, h, t, lit
        s.wt = wall or tile
        x0, x1 = min(x0, x1), max(x0, x1)
        s.x0, s.y0, s.x1, s.y1 = x0, y0, x1, y1
        s.rz = s.ROT[face]
        s.W, s.D = (x1 - x0, y1 - y0) if face in 'SN' else (y1 - y0, x1 - x0)
        s.o = {'S': ((x0 + x1) / 2, y0), 'N': ((x0 + x1) / 2, y1), 'W': (x0, (y0 + y1) / 2), 'E': (x1, (y0 + y1) / 2)}[face]
        s.gu, s.gate = gu, gate
        s.swept = False
        K.Y.append(s)
        gw = {'gate': 9.4, 'gate5': 20.4, 'gate1': 3.2, None: 0.0}[gate]
        hw = s.W / 2 - t / 2
        s.line((-hw, t / 2), (gu - gw / 2, t / 2)) if gate else s.line((-hw, t / 2), (hw, t / 2))
        if gate:
            s.line((gu + gw / 2, t / 2), (hw, t / 2))
            s.put(gate, {'gate': 3, 'gate5': 5, 'gate1': 1}[gate], gu, t / 2)
        s.line((-hw, t / 2), (-hw, s.D - t / 2))
        s.line((hw, t / 2), (hw, s.D - t / 2))
        if back is None:
            s.line((-hw, s.D - t / 2), (hw, s.D - t / 2))
        else:                                                # a back door at u = back
            s.line((-hw, s.D - t / 2), (back - 1.6, s.D - t / 2))
            s.line((back + 1.6, s.D - t / 2), (hw, s.D - t / 2))
            s.put('gate1', 1, back, s.D - t / 2, math.pi)
        if lamp:
            s.lamp(gu - 2.2, -2.6)
            s.lamp(gu + 2.2, -2.6)

    def pt(s, u, v):
        c, k = math.cos(s.rz), math.sin(s.rz)
        return (s.o[0] + u * c - v * k, s.o[1] + u * k + v * c)

    def line(s, a, b, h=None):
        s.K.wall(s.pt(*a), s.pt(*b), s.wt, h or s.h, s.t)

    def put(s, kind, n, u, v, a=0.0, glow=0.0, tile=None):
        x, y = s.pt(u, v)
        return s.K.hall(kind, n, x, y, s.rz + a, tile or s.tile, glow)

    def pair(s, kind, n, v, glow=(0.0, 0.0), inset=0.5, tile=None):
        """Two halls facing each other across the yard, centred v metres in."""
        d = depth(kind)
        u = s.W / 2 - s.t - inset - d / 2
        for sg, g in ((-1, glow[0]), (1, glow[1])):
            if g is not None:
                s.put(kind, n, sg * u, v, sg * -math.pi / 2, g, tile)

    def one(s, kind, n, side, v, glow=0.0, inset=0.5, tile=None):
        d = depth(kind)
        s.put(kind, n, side * (s.W / 2 - s.t - inset - d / 2), v, side * -math.pi / 2, glow, tile)

    def across(s, v, gate='gate1', u=0.0):
        """A cross wall v metres in, with a gate in it."""
        gw = {'gate': 9.4, 'gate1': 3.2, None: 0.0}[gate]
        hw = s.W / 2 - s.t / 2
        s.line((-hw, v), (u - gw / 2, v), s.h - 0.8)
        s.line((u + gw / 2, v), (hw, v), s.h - 0.8)
        if gate:
            s.put(gate, 3 if gate == 'gate' else 1, u, v)

    def way(s, P, hw=0.9):
        s.swept = True
        s.K.way([s.pt(*p) for p in P], hw)

    def walk(s, P, **kw):
        s.K.walk([s.pt(*p) for p in P], **kw)

    def tree(s, kind, u, v, k=1.0):
        s.K.T[kind].append((*s.pt(u, v), k))

    def grove(s, kind, u0, v0, u1, v1, n, k=(0.7, 1.1), keep=3.6):
        """n trees scattered in a box, no two closer than `keep`."""
        r, P = s.K.r, []
        for _ in range(n * 12):
            if len(P) >= n:
                break
            q = (r.uniform(u0, u1), r.uniform(v0, v1))
            if all(math.dist(q, p) > keep for p in P):
                P.append(q)
                s.tree(kind, *q, r.uniform(*k))

    def lamp(s, u, v, z=3.5):
        s.K.lamps.append((*s.pt(u, v), z))

    def well(s, u, v, roofed=False):
        if roofed:
            s.put('well', 1, u, v, tile=s.tile)
        else:
            s.K.well(*s.pt(u, v))

    def stack(s, u, v, L, w, h, a=0.0):
        s.K.stack(*s.pt(u, v), L, w, h, s.rz + a)


# ───────────────────────────────────────────────────────────── kinds of yard
def rooms(Y, r, main=('room', 5), sides=(3, 3), front=0, lit=None, tree=None):
    """A lodging: the main row at the back, one or two side rooms, perhaps a row by the gate."""
    k, n = main
    n = min(n, max(1, int((Y.W - 3.0) / (width(k, 3) / 3))))
    g = Y.lit if lit is None else lit
    v = Y.D - Y.t - 1.0 - depth(k) / 2
    Y.put(k, n, r.uniform(-0.5, 0.5) * max(0.0, Y.W - 3.0 - width(k, n)), v, glow=g)
    free = v - depth(k) / 2 - 3.0
    for sg, m in zip((-1, 1), sides):
        m = min(m, int((free - 5.0) / 3.3))
        if m > 0:
            Y.one('room', m, sg, free - 1.2 - m * 1.65 - r.uniform(0, max(0.1, free - 7 - m * 3.3)), glow=g * float(r.random() < 0.3))
    if front:
        m = min(front, int((Y.W - 8.0) / 3.3))
        if m > 0:
            Y.put('room', m, (Y.W / 2 - 1.4 - m * 1.65) * (-1 if Y.gu >= 0 else 1), Y.t + 0.9 + 2.3, math.pi)
    if tree:
        Y.tree(tree, r.uniform(-0.22, 0.22) * Y.W, r.uniform(0.32, 0.5) * Y.D, r.uniform(0.6, 1.0))
    if g > 0 or r.random() < 0.4:
        Y.way([(Y.gu, 2.0), (Y.gu * 0.4, v - depth(k) / 2 - 1.2)], 0.7)
        Y.walk([(Y.gu, -3.0), (Y.gu, 3.0), (Y.gu + r.uniform(-3, 3), v - depth(k) / 2 - 2.0)])
        trodden = True
    else:
        trodden = False
    # whoever lives there has been out since the snow fell: to the gate, to the side rooms, to the well.  (From the air one yard after another lay there as
    # nobody had ever set foot in it.)  Dice of its own, so that nothing else moves
    own, keep = rng(int(17 * abs(Y.x0) + 1000 * abs(Y.y0)) % 99991), Y.K.r
    Y.K.r = own
    far = v - depth(k) / 2 - 1.6
    if far > 6.0:
        if not trodden and own.random() < 0.6:
            Y.way([(Y.gu, 2.0), (Y.gu * 0.4, far + 0.4)], 0.65)
        elif not trodden:
            Y.walk([(Y.gu, -2.0), (Y.gu, 3.0), (Y.gu * 0.6 + own.uniform(-1.5, 1.5), 0.6 * far), (Y.gu * 0.4, far)], hw=0.5, w=0.62, wander=0.3)
        for sg in (-1, 1):
            if own.random() < 0.7:
                q = own.uniform(0.45, 0.85) * far
                Y.walk([(Y.gu * 0.7, 0.35 * far), (sg * 0.2 * Y.W, 0.8 * q), (sg * (Y.W / 2 - Y.t - 5.2), q)], hw=0.45, w=float(own.uniform(0.45, 0.62)), wander=0.35)
    Y.K.r = keep


def palace(Y, r, courts, side=3, pines=0, swept=True, ears=True, fore='gate'):
    """A palace of one or more courts on its axis: courts = [(kind, bays, share of the depth, glow)]."""
    v0 = 0.0
    for i, (k, n, share, g) in enumerate(courts):
        v1 = v0 + Y.D * share
        last = i == len(courts) - 1
        d = depth(k)
        v = v1 - d / 2 - (1.6 + Y.t if last else 0.0)
        Y.put(k, n, 0.0, v, glow=g)
        hw = width(k, n) / 2
        if ears and k in ('rear', 'hall') and Y.W / 2 - Y.t - hw > 7.4:
            m = 2 if Y.W / 2 - Y.t - hw > 7.4 else 1
            for sg in (-1, 1):
                Y.put('ear', m, sg * (hw + 0.5 + 3.0 * m / 2), v + 0.7)
        elif not last:                                       # walls close the gaps beside the hall
            for sg in (-1, 1):
                Y.line((sg * (hw + 1.6), v), (sg * (Y.W / 2 - Y.t), v), Y.h - 1.0)
        free = v - d / 2 - v0
        m = min(side if isinstance(side, int) else side[i], int((free - 6.0) / 3.4))
        if m > 0:
            Y.pair('side', m, v0 + free * 0.52 + 1.0, glow=tuple(float(r.random() < 0.35) * g * r.uniform(0.5, 1.0) for _ in range(2)))
        if swept:
            Y.way([(0, v0 + 2.5), (0, v - d / 2 - 2.6)], 1.2)
            if m > 0:
                vv = v0 + free * 0.52 + 1.0
                Y.way([(-(Y.W / 2 - Y.t - 8.0), vv), (Y.W / 2 - Y.t - 8.0, vv)], 0.7)
        else:
            Y.walk([(r.uniform(-1, 1), v0 + 1), (r.uniform(-2, 2), v - d / 2 - 2)], hw=0.4, w=0.3)
        v0 = v + d / 2
    if pines:
        Y.grove('pine', -Y.W * 0.36, 7, Y.W * 0.36, Y.D * 0.36, pines, (0.55, 0.85))


def stores(Y, r, ranges, tree=None):
    """Storehouses: ranges = [(bays, u, v, turn)], thick-walled, dark, their doors barred for the night."""
    for (n, u, v, a) in ranges:
        Y.put('store', n, u, v, a)
    if tree:
        Y.tree('bare', *tree)


def _rings(Y, u, v, rad, n=26, z=0.0, mat=3):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    P = [Y.pt(u + rad[0] * math.cos(t), v + rad[1] * math.sin(t)) for t in a]
    for i in range(n):
        parts.beam(Y.K.X, P[i], P[(i + 1) % n], z, z + 0.42, 0.4, mat)


# ───────────────────────────────────────────────────────────── the twelve palaces
SIX = {                                                     # (side, column, row): (name, what sets it apart)
    (1, 0, 0): 'Jingren', (1, 0, 1): 'Chengqian', (1, 0, 2): 'Zhongcui', (1, 1, 0): 'Yanqi', (1, 1, 1): 'Yonghe', (1, 1, 2): 'Jingyang',
    (-1, 0, 0): 'Yude', (-1, 0, 1): 'Yikun', (-1, 0, 2): 'Chuxiu', (-1, 1, 0): 'Qixiang', (-1, 1, 1): 'Yongning', (-1, 1, 2): 'Xianfu'}
LIT = {'Zhongcui': 0.5, 'Yikun': 0.45, 'Yonghe': 0.3, 'Jingren': 0.25, 'Xianfu': 0.3, 'Chuxiu': 0.2}


def twelve(K):
    """東西六宮: twelve palaces on one plan - gate, front hall, a cross wall, rear hall with 耳房, a well in
    its pavilion - and, for whoever knows them, twelve different ones: the 鍾粹宮, where the heir lived,
    has the only pines ("惟鍾粹宮有松數株耳"); the 啟祥宮 a stone archway behind its gate; the front halls of
    the 景陽宮 and 咸福宮 are hipped; some are lived in, swept and lit, some stand empty in clean snow."""
    r = rng(31)
    for (sx, col, row), nm in SIX.items():
        cx, cy = sx * (100 + 56 * col), 160 + 62 * row
        g = LIT.get(nm, 0.0)
        Y = Yard(K, cx - 25, cy - 27, cx + 25, cy + 27, 'S', 'y', h=5.4, lamp=g > 0)
        front = 'mainhip' if nm in ('Jingyang', 'Xianfu') else 'main'
        Y.put(front, 5, 0, 23.5, glow=g)
        Y.pair('side', 3, 11.8, glow=(g * 0.7 * float(r.random() < 0.5), g * 0.7 * float(r.random() < 0.5)))
        hw = width(front, 5) / 2
        for sg in (-1, 1):                                   # doors in the walls beside the front hall
            Y.line((sg * (hw + 1.8), 24.5), (sg * 16.4, 24.5), 4.2)
            Y.line((sg * 19.6, 24.5), (sg * 24.2, 24.5), 4.2)
        Y.put('rear', 5, 0, 46.6, glow=g * r.uniform(0.0, 1.0))
        for sg in (-1, 1):
            Y.put('ear', 2, sg * 14.0, 47.6, glow=0.0)
        Y.pair('side', 3, 35.6, glow=(0.0, g * 0.6 * float(r.random() < 0.6)))
        Y.put('well', 1, -17.5, 27.8)
        if nm == 'Qixiang':                                  # 內石坊: a stone archway facing back to the hall
            for u in (-3.4, -1.3, 1.3, 3.4):
                x, y = Y.pt(u, 6.4)
                boxz(K.X, x - 0.24, y - 0.24, 0, x + 0.24, y + 0.24, 4.4 if abs(u) < 2 else 3.6, mat=3)
            for (u0, u1, z) in ((-1.3, 1.3, 3.5), (-1.3, 1.3, 4.2), (-3.4, -1.3, 3.0), (1.3, 3.4, 3.0)):
                parts.beam(K.X, Y.pt(u0, 6.4), Y.pt(u1, 6.4), z, z + 0.4, 0.36, 3)
        if nm == 'Zhongcui':
            for (u, v, k) in ((-11.5, 9.0, 0.8), (10.0, 7.4, 0.95), (13.2, 13.6, 0.7), (-9.6, 15.4, 0.66)):
                Y.tree('pine', u, v, k)
        if g > 0 or r.random() < 0.3:
            Y.way([(0, 3.5), (0, 15.0)], 1.3)
            Y.way([(-15.5, 11.8), (15.5, 11.8)], 0.7)
            Y.way([(18.0, 12.0), (18.0, 38.0), (0, 38.5), (0, 41.0)], 0.7)
            Y.walk([(3, 13), (18, 21), (17, 31), (2, 36)])
        else:                                                # an empty palace: one line of prints, there and back
            Y.walk([(0.4, -2), (1.2, 8), (0.2, 14)], hw=0.35, w=0.3)


# ───────────────────────────────────────────────────────────── the five lodgings
def five_lodgings(K):
    """乾清宮東/西之房五所, side by side behind the six palaces: each three small courts deep, no two
    kept alike by now - some let go, some with a room added."""
    r = rng(77)
    plans = [((3, 3), 'rear', 0.0, 'y'), ((3, 0), 'hall', 0.3, 'y'), ((0, 3), 'rear', 0.0, 'green'), ((3, 3), 'hall', 0.0, 'y'), ((0, 0), 'rear', 0.25, 'gray')]
    for sx in (E, W_):
        order = [0, 1, 2, 3, 4] if sx > 0 else [3, 2, 0, 4, 1]
        for i, k in enumerate(order):
            sides, back, g, tile = plans[k]
            cx = sx * (90 + 24 * i)
            Y = Yard(K, cx - 11.7, 375, cx + 11.7, 415, 'S', tile, h=4.6, t=0.9, gate='gate1', gu=0.0, lit=g, lamp=g > 0, wall='y')
            Y.put('hall', 3, r.uniform(-1.5, 1.5), 14.6, glow=g)
            for sg, m in zip((-1, 1), sides):
                if m:
                    Y.one('room', 2, sg, 7.2)
                    Y.one('room', 2, sg, 25.6, glow=g * 0.8)
            Y.across(20.4, 'gate1', u=r.choice([-7.5, 7.5]))
            Y.put(back, 5, 0.0, 34.0, glow=g * 0.7)
            if k in (2, 4):
                Y.tree('bare', r.uniform(-5, 5), 25.5, r.uniform(0.45, 0.8))
            if g:
                Y.way([(0, 2), (0, 8.8)], 0.7)
            Y.walk([(0, -3), (0.6, 8)], hw=0.35, w=0.35)


# ───────────────────────────────────────────────────────────── 廊下家
def doors_along_the_wall(K):
    """廊下家, the lodgings of the lesser eunuchs along the foot of the palace wall: "eleven doors east of
    the 玄武門, nine west of it, then thirty-one down the west side, and three more: fifty-four in all",
    each with its chapel, "the jujube trees planted at every door grown dense and dark"; the drum
    house of the night watch at the far north-east corner."""
    r = rng(54)

    def door(x0, y0, x1, y1, face):
        Y = Yard(K, x0, y0, x1, y1, face, 'gray', h=2.9, t=0.6, gate='gate1', gu=r.uniform(-3.0, 3.0), lit=0.0)
        k = r.random()
        lit = 0.45 if r.random() < 0.24 else 0.0
        if Y.W > 21:
            n = int(r.choice([5, 5, 7]))
            u = r.uniform(-0.5, 0.5) * (Y.W - 2.0 - 3.3 * n)
            Y.put('room', n, u, Y.D - 3.1, glow=lit)
        else:
            n = int(r.choice([3, 5]))
            u = r.uniform(-0.5, 0.5) * (Y.W - 2.0 - 3.3 * n)
            Y.put('room', n, u, Y.D - 3.1, glow=lit)
        if k < 0.55 and Y.D > 16:
            Y.one('room', 2, int(r.choice([-1, 1])), Y.D - 11.5)
        if r.random() < 0.3:
            Y.stack(r.uniform(-0.35, 0.35) * Y.W, 1.6, r.uniform(2.0, 4.0), 1.1, 1.2)
        for _ in range(int(r.integers(1, 5))):
            Y.tree('bare', r.uniform(-0.42, 0.42) * Y.W, r.uniform(1.5, Y.D - 7.5), r.uniform(0.34, 0.6))
        for _ in range(int(r.integers(0, 3))):               # and outside the door
            Y.tree('bare', r.uniform(-0.45, 0.45) * Y.W, -r.uniform(1.2, 2.4), r.uniform(0.3, 0.5))
        if lit:
            Y.lamp(Y.gu + 1.7, -0.9, 2.6)
        if r.random() < 0.7:
            Y.walk([(Y.gu, -3.5), (Y.gu, 1.5), (u, Y.D - 7.0)], hw=0.35, w=0.36, wander=0.25)
    for sx, n in ((E, 11), (W_, 9)):
        x = 34.0
        for _ in range(n):
            w = 25.6 * r.uniform(0.9, 1.08)
            door(sx * x, 451.5, sx * (x + w), 471.0, 'S')
            x += w + 0.6
    y = 446.0
    for _ in range(31):
        w = 17.6 * r.uniform(0.92, 1.06)
        door(-367.0, y - w, -346.0, y, 'E')
        y -= w + 0.5
    y -= 26.0
    for _ in range(3):
        door(-367.0, y - 17.6, -346.0, y, 'E')
        y -= 18.2
    # 更鼓房
    Y = Yard(K, 326, 440, 353, 470, 'W', 'gray', h=4.0, t=0.8, gate='gate1', lit=0.4)
    Y.put('tower', 5, 0, 17.5, tile='gray', glow=0.3)
    Y.lamp(2.2, -0.9, 2.8)


# ───────────────────────────────────────────────────────────── east of the axis
def east(K):
    r = rng(17)
    # 內閣: "through the 會極門 and in to the south-east: the Grand Secretariat, where the drafts are written"
    Y = Yard(K, 126, -468, 176, -404, 'N', 'gray', h=5.0, lit=0.4, gu=-12, gate='gate1', lamp=True, wall='y')
    Y.put('main', 5, 0, 46, math.pi, glow=0.0, tile='green')                      # 文淵閣, looking south over the drafting rooms
    Y.put('row', 5, -13, 20, glow=0.5)
    Y.put('row', 5, 10, 20, glow=0.0)
    Y.one('room', 5, 1, 34)
    Y.one('room', 3, -1, 36, glow=0.35)
    Y.way([(-12, 2), (-12, 16)], 0.9)
    Y.grove('bare', -18, 28, 16, 38, 3, (0.7, 1.0))
    Y.walk([(-12, 0), (-12, 14), (-2, 30), (0, 38)])
    # 佑國殿, with its gold image of the Dark Warrior
    Y = Yard(K, 140, -399, 173, -363, 'S', 'y', h=4.4, gate='gate1', lamp=True, wall='y')
    Y.put('main', 3, 0, 24, glow=0.4)
    Y.pair('room', 2, 10.5, tile='gray')
    Y.grove('cypress', -9, 6, 9, 15, 3, (0.6, 0.85), 5)
    Y.way([(0, 2), (0, 16)], 0.9)
    # 內承運庫, silver and silk: two vaults, "between them an old 槐 ... and a well, sweet and cold"
    Y = Yard(K, 183, -468, 217, -353, 'N', 'gray', h=6.0, gate='gate')
    stores(Y, r, [(13, -10.6, 44, math.pi / 2), (13, 10.6, 50, -math.pi / 2), (7, 0, 102, 0)])
    Y.walk([(0, -4), (1, 20), (0, 60)], w=0.5)
    Y = Yard(K, 229, -468, 263, -353, 'N', 'gray', h=6.0, gate='gate')
    stores(Y, r, [(5, 0, 16, math.pi), (9, 10.6, 52, -math.pi / 2), (5, -10.6, 40, math.pi / 2), (7, 0, 84, 0), (7, 0, 104, 0)])
    K.T['bare'].append((223.0, -398.0, 1.75))
    K.well(222.4, -405.5)
    K.walk([(223, -352), (222.6, -404)])
    # 香庫 and the guards' rooms before the 東華門
    Y = Yard(K, 272, -468, 311, -414, 'N', 'green', h=4.6, gate='gate1', wall='gray')
    stores(Y, r, [(5, -4, 14, math.pi), (7, 2, 40, 0)], tree=(13, 24, 0.9))
    Y = Yard(K, 272, -406, 311, -353, 'N', 'gray', h=3.8, gate='gate1', gu=8, lit=0.45, lamp=True)
    rooms(Y, r, ('row', 7), (3, 5), 3, tree='bare')
    # 古今通集庫: "one long range sitting east and looking west, a stone tablet at its gate"
    Y = Yard(K, 322, -468, 362, -353, 'W', 'gray', h=4.6, gate='gate')
    Y.put('store', 23, 0, 30)
    K.stele(*Y.pt(-7.5, -2.5), rz=-math.pi / 2)
    Y.grove('bare', -44, 9, 44, 17, 4, (0.6, 1.0), 14)
    # beside the 文華殿: 九五齋 and the other study rooms to the west
    Y = Yard(K, 128, -326, 186, -285, 'E', 'green', h=4.6, gate='gate1', wall='y')
    Y.put('hall', 5, 0, 44, glow=0.0)
    Y.pair('room', 3, 24)
    Y.put('room', 3, -12, 9, math.pi, tile='gray')
    Y.tree('pine', 6, 16, 0.75)
    Y.tree('pine', -5, 25, 0.6)
    Y = Yard(K, 128, -279, 154, -238, 'S', 'gray', h=4.2, gate='gate1', gu=6, lit=0.3)
    rooms(Y, r, ('room', 5), (3, 0), 3)
    # the men on duty, beside it: two long rows of rooms on either side of a strip of yard, a well and an old locust tree in it
    Y = Yard(K, 160, -279, 186, -238, 'S', 'gray', h=3.4, t=0.8, gate='gate1', gu=1.5, lit=0.4, lamp=True)
    Y.put('row', 9, Y.W / 2 - Y.t - 0.4 - depth('row') / 2, 21.6, -math.pi / 2, 0.42)
    Y.put('row', 7, -(Y.W / 2 - Y.t - 0.4 - depth('row') / 2), 24.4, math.pi / 2)
    Y.well(-1.6, 9.5)
    Y.tree('bare', -0.6, 33.0, 1.25)
    # east of it: the shrine to the god of its well, and the 聖濟殿 with the old physicians
    Y = Yard(K, 258, -326, 292, -293, 'W', 'gray', h=4.0, gate='gate1')
    Y.put('hall', 3, 0, 25, tile='y')
    Y.well(-3, 11, True)
    Y.tree('cypress', 9, 10, 0.8)
    Y = Yard(K, 258, -286, 298, -238, 'S', 'green', h=4.6, gate='gate', wall='y')
    palace(Y, r, [('hall', 5, 1.0, 0.0)], 3, swept=False, ears=False)
    Y.tree('cypress', -11, 9, 0.9)
    # 馬神廟 and the stables of the horses on duty, "ten and more good horses"; two silk trees by the bridge
    Y = Yard(K, 306, -322, 362, -182, 'S', 'gray', h=4.0, gate='gate', lit=0.3)
    Y.put('row', 23, -21.5, 62, math.pi / 2, glow=0.0)
    Y.put('row', 13, 21.5, 40, -math.pi / 2, glow=0.25)
    Y.put('row', 9, 21.5, 88, -math.pi / 2)
    Y.put('hall', 3, 0, 126, tile='y', glow=0.2)
    Y.across(108, 'gate1')
    Y.pair('room', 2, 118)
    for (u, v, L) in ((-4, 34, 7), (3, 52, 5), (-2, 73, 8), (6, 92, 4)):
        Y.stack(u, v, L, 2.6, 2.3, r.uniform(-0.2, 0.2))
    Y.well(9, 30)
    Y.walk([(0, -4), (2, 20), (-12, 40), (-13, 90), (0, 104)], w=0.6, hw=0.9)
    Y.walk([(2, 20), (13, 40), (12, 86)], w=0.6, hw=0.8)
    K.T['bare'] += [(330.0, -327.5, 0.8), (337.5, -327.0, 0.7)]
    # 刻漏房: the water clock behind the 文華殿
    Y = Yard(K, 201, -232, 243, -213, 'N', 'gray', h=3.6, gate='gate1', gu=10, lit=0.5, lamp=True)
    Y.put('row', 9, 0, 14.5, glow=0.4)
    # 慈慶宮, the heir apparent's: 徽音門, 麟趾門, the great hall, and behind it four small palaces
    ciqing(K, r)
    # duty stables and the storehouses of the directorates, facing west on the lane
    Y = Yard(K, 306, -174, 362, -106, 'W', 'gray', h=4.2, gate='gate1', gu=18)
    Y.put('row', 13, 6, 14, 0.0)
    Y.put('row', 15, 0, 34, 0.0)
    Y.put('row', 9, -14, 49, 0.0, glow=0.3)
    Y.stack(18, 24, 6, 2.2, 2.0)
    Y = Yard(K, 306, -99, 362, -34, 'W', 'gray', h=5.0, gate='gate')
    stores(Y, r, [(7, -16, 14, 0), (13, 0, 31, 0), (13, 0, 47, 0)], tree=(24, 13, 0.9))
    # the open ground before the 寶善門: walnuts and jujubes two hundred years old stood here until the
    # summer of 1622, felled to make a riding ground
    K.wall((122.0, 7.0), (170.0, 7.0), 'y', 6.0, 1.3)
    K.wall((182.0, 7.0), (232.0, 7.0), 'y', 6.0, 1.3)
    K.hall('gate', 3, 176.0, 7.0, tile='y')
    K.lamps += [(173.6, 4.0, 3.5), (178.4, 4.0, 3.5)]
    for (x, y) in ((132, -12), (143, -19), (151, -8), (158, -22), (190, -14), (201, -21), (214, -10), (223, -19)):
        cyl(K.X, (x + r.normal(0, 1.5), y + r.normal(0, 1.5), 0), 0.42, 0.55, n=9, mat=0)
    K.T['bare'] += [(247.0, -20.0, 0.9), (262.0, -12.0, 1.1), (286.0, -21.0, 0.8)]
    K.walk([(124, -14), (160, -16), (176, -4), (176, 10)], hw=0.8)
    K.walk([(176, -4), (232, -8), (300, -16), (301, -330)], hw=0.7)
    # 奉先殿, the ancestral temple within the palace: a great hall on two marble steps, hall behind hall
    Y = Yard(K, 132, 14, 222, 93, 'S', 'y', h=6.2, t=1.3, gate='gate5', lamp=True)
    for (z0, z1, m) in ((0.0, 0.9, 0.0), (0.9, 1.8, 2.4)):
        x, y = Y.pt(0, 45)
        boxz(K.X, x - 27.5 + m, y - 17 + m, z0, x + 27.5 - m, y + 22 - m, z1, mat=3)
    K.hall('double_hip', 7, *Y.pt(0, 41), tile='y', z=1.8)
    K.hall('main', 7, *Y.pt(0, 61), tile='y', z=0.9)
    Y.pair('side', 5, 22)
    Y.way([(0, 4), (0, 25)], 1.8)
    # 外東裕庫 and, across the lane, two small yards
    Y = Yard(K, 238, -27, 298, 33, 'W', 'gray', h=5.2, gate='gate')
    stores(Y, r, [(9, 0, 50, 0), (7, -20, 26, math.pi / 2), (7, 20, 26, -math.pi / 2)])
    Y = Yard(K, 305, -26, 331, 32, 'S', 'gray', h=4.0, gate='gate1', gu=5, lit=0.35, lamp=True)
    rooms(Y, r, ('row', 5), (4, 3), 3, tree='bare')
    Y = Yard(K, 337, -26, 362, 32, 'S', 'gray', h=4.0, gate='gate1', gu=-5)
    rooms(Y, r, ('room', 5), (0, 5), 0)
    # the lane of women's offices beside the six palaces: 宮正司 and the six bureaux
    y = 106.0
    for i, (d, tile, main, sides, g) in enumerate(((40, 'y', ('hall', 5), (3, 3), 0.4), (30, 'gray', ('row', 5), (3, 0), 0.0), (46, 'gray', ('row', 7), (5, 3), 0.35),
                                                   (36, 'green', ('hall', 5), (0, 3), 0.0), (44, 'gray', ('row', 5), (4, 4), 0.3), (52, 'gray', ('row', 5), (3, 5), 0.0))):
        Y = Yard(K, 192, y, 222, y + d, 'S' if i % 3 == 0 else 'W', tile, h=4.2, t=0.9, gate='gate1', gu=(-1) ** i * 4.0, lit=g, lamp=g > 0, wall='y')
        rooms(Y, r, main, sides, 0, tree='bare' if i % 2 else None)
        y += d + 3.4
    # 仁壽宮, "the first hall": the old consorts' palace, its outer gates on the lane, 噦鸞宮 and 喈鳳宮 behind
    Y = Yard(K, 238, 41, 362, 172, 'S', 'y', h=6.2, t=1.3, gate='gate5')
    Y.across(32, 'gate')
    Y.put('double', 5, 0, 74, glow=0.0)
    Y.pair('side', 9, 60, glow=(0.0, 0.2), inset=14)
    Y.put('main', 7, 0, 112, glow=0.35)
    Y.pair('side', 5, 104, glow=(0.3, 0.0), inset=14)
    for sg in (-1, 1):                                       # side lanes with rooms along them
        Y.line((sg * 47, 33), (sg * 47, 129.6), 4.6)
        Y.one('row', 9, sg, 60, tile='gray')
        Y.one('row', 7, sg, 104, tile='gray', glow=0.25 * (sg > 0))
    Y.way([(0, 3), (0, 58)], 1.6)
    Y.way([(0, 84), (0, 101)], 1.2)
    Y.grove('cypress', -34, 6, 34, 26, 8, (0.7, 1.1), 7)
    Y = Yard(K, 238, 181, 297, 301, 'S', 'y', h=5.4, gate='gate', lit=0.35, lamp=True)
    palace(Y, r, [('main', 5, 0.42, 0.0), ('main', 5, 0.30, 0.35), ('rear', 7, 0.28, 0.0)], (5, 3, 3))
    Y = Yard(K, 303, 181, 362, 301, 'S', 'y', h=5.4, gate='gate')
    palace(Y, r, [('main', 5, 0.36, 0.0), ('rear', 5, 0.28, 0.0), ('rear', 7, 0.36, 0.3)], (3, 3, 5), swept=False)
    Y.grove('bare', -20, 90, 20, 104, 3, (0.7, 1.0), 8)
    # and the small yards where the consorts without a title live out their days
    y = 308.0
    for j, d in enumerate((38.0, 44.0, 36.0)):
        x = 238.0
        for i, w in enumerate((30.0, 26.0, 34.0, 28.0)):
            k = (i * 5 + j * 3) % 7
            g = 0.35 if r.random() < 0.3 else 0.0
            if (i, j) == (1, 1):                             # one yard has gone back to garden
                Y = Yard(K, x, y, x + w, y + d, 'S', 'gray', h=4.0, t=0.9, gate='gate1', wall='y')
                Y.grove('bare', -9, 7, 9, d - 13, 5, (0.5, 1.0), 5)
                Y.put('room', 3, 0, d - 5, glow=0.0)
            else:
                Y = Yard(K, x, y, x + w, y + d, 'S', ('y', 'gray', 'green', 'gray', 'y', 'gray', 'gray')[k], h=4.2, t=0.9, gate='gate1',
                         gu=(-1) ** k * w * 0.25, lit=g, lamp=g > 0, wall='y')
                rooms(Y, r, (('hall', 5), ('row', 7), ('room', 5), ('rear', 5))[k % 4], ((3, 3), (5, 0), (0, 3), (3, 5))[k % 4], 3 if k % 3 == 0 else 0,
                      tree='bare' if k % 3 == 1 else None)
            x += w + 1.8
        y += d + 5.0
    xixin(K, r, E)


def ciqing(K, r):
    """慈慶宮: the heir's palace, 162 by 172 m, "within it four palaces: 奉宸宮, 勖勤宮, 承華宮, 昭儉宮; its
    garden gates 韶舞門 and 麗園門, the 擷芳殿 and the 薦香亭"; on the west the 元輝殿, where brides were
    lodged before a wedding."""
    # the walls round it all
    for (a, b) in (((134, -206), (203, -206)), ((225, -206), (296, -206)), ((134, -206), (134, -34)), ((296, -206), (296, -34)), ((134, -34), (296, -34))):
        K.wall(a, b, 'y', 6.2, 1.3)
    K.hall('gate5', 5, 214, -206, tile='green')                                      # 徽音門
    K.lamps += [(207, -210.5, 4.2), (221, -210.5, 4.2)]
    # the middle: 麟趾門, the great hall, a rear hall
    Y = Yard(K, 178, -184, 250, -92, 'S', 'green', h=5.4, gate='gate', wall='y')
    Y.put('grand', 7, 0, 44, glow=0.35)
    Y.pair('side', 5, 22, glow=(0.25, 0.0))
    Y.put('main', 5, 0, 76, glow=0.3)
    Y.pair('side', 5, 62)
    Y.way([(0, 3), (0, 33)], 1.6)
    Y.way([(0, 53), (0, 66)], 1.1)
    Y.walk([(0, -20), (1, -4)], hw=1.2, w=0.6)
    # four small palaces in a row behind it, each let to someone else's fortunes
    x = 141.0
    for i, (nm, w, main, g, tile) in enumerate((('fengchen', 35, ('main', 5), 0.3, 'green'), ('xuqin', 32, ('hall', 5), 0.0, 'green'),
                                                ('chenghua', 36, ('main', 5), 0.0, 'y'), ('zhaojian', 30, ('hall', 5), 0.35, 'green'))):
        Y = Yard(K, x, -85, x + w, -38, 'S', tile, h=4.8, gate='gate1', lamp=g > 0, wall='y')
        Y.put(*main, 0, 24 + i % 2 * 2, glow=g)
        if w > 31:
            Y.pair('room', 2, 9.5, tile=tile)
        else:
            Y.one('room', 3, 1, 10.0)
        Y.put('rear', 5 if w > 31 else 3, 0, 41.5, glow=g * 0.7)
        if i == 1:
            Y.tree('pine', -8, 9, 0.7)
        if g:
            Y.way([(0, 2), (0, 16)], 0.9)
        x += w + 3.6
    # west: 元輝殿
    Y = Yard(K, 140, -198, 172, -140, 'E', 'green', h=4.6, gate='gate1', wall='y')
    Y.put('hall', 5, 0, 23, glow=0.3)
    Y.pair('room', 4, 11)
    Y.way([(0, 2), (0, 17)], 1.0)
    Y.tree('pine', -8.5, 15.5, 1.0)
    Y.tree('pine', 9.5, 14.0, 0.8)
    Y.lamp(2.3, -1.1, 3.0)
    Y = Yard(K, 140, -133, 172, -92, 'S', 'gray', h=4.4, gate='gate1', gu=8, lit=0.35, wall='y')
    rooms(Y, r, ('row', 7), (3, 3), 0)
    # east: the garden
    Y = Yard(K, 257, -198, 291, -92, 'S', 'green', h=4.4, gate='gate1', wall='y')
    Y.put('zan', 1, 0, 34)                                                              # 薦香亭
    Y.put('hall', 5, 0, 94, glow=0.0)                                                   # 擷芳殿
    _rings(Y, 2, 58, (9.0, 11.0))
    K.rocks(*Y.pt(-7, 72), 5.0, 12, 2.6)
    Y.grove('cypress', -13, 6, 13, 26, 6, (0.6, 1.0), 6)
    Y.grove('pine', -14, 42, -9, 84, 4, (0.6, 0.9), 7)
    Y.grove('bare', 9, 76, 14, 88, 2, (0.6, 0.9), 6)
    Y.walk([(0, 0), (2, 22), (-8, 40), (-10, 60), (0, 84)], hw=0.35, w=0.3)


def xixin(K, r, sx):
    """惜薪司's yards outside the little back gates: "gardens" of firewood and charcoal for the palaces."""
    Y = Yard(K, sx * 82, 421, sx * 202, 443, 'S', 'gray', h=3.2, t=0.8, gate='gate1', gu=sx * 22.0)
    k = 0
    u = -56.0
    while u < 52:
        L = r.uniform(4, 11)
        if abs(u + L / 2 - Y.gu) > 9:
            Y.stack(u + L / 2, r.uniform(6.5, 8.5) if k % 2 else r.uniform(13.5, 15.5), L, r.uniform(2.0, 3.2), r.uniform(1.5, 2.8))
        k += 1
        u += L * 0.62 + r.uniform(1.5, 4.0)
    Y.put('row', 5, -sx * 42, 18.6)
    Y.walk([(Y.gu, -3), (Y.gu, 10), (Y.gu - 24, 11)], w=0.55, hw=0.8)


# ───────────────────────────────────────────────────────────── west of the axis
def west(K):
    r = rng(29)
    # 六科廊: the offices of the six sections, two long ranges facing each other
    Y = Yard(K, -176, -468, -126, -404, 'N', 'gray', h=4.8, gate='gate1', gu=12, lit=0.35, lamp=True, wall='y')
    Y.put('row', 13, -19, 30, math.pi / 2, glow=0.25)
    Y.put('row', 13, 19, 30, -math.pi / 2, glow=0.0)
    Y.put('row', 7, 0, 57)
    Y.tree('bare', 2, 24, 1.1)
    Y.walk([(12, -3), (6, 14), (4, 46)])
    # where the copper vat stood in which the prince of Han was roasted, "the 逍遙城", only a fenced plot is left
    Y = Yard(K, -173, -399, -140, -363, 'S', 'gray', h=3.6, gate='gate1')
    Y.grove('bare', -12, 6, 12, 30, 5, (0.6, 1.1), 6)
    # 南薰殿: here the gold investiture books were engrossed
    Y = Yard(K, -228, -461, -184, -404, 'S', 'y', h=4.8, gate='gate', wall='y')
    Y.put('main', 5, 0, 38, glow=0.0)
    Y.pair('side', 3, 18, tile='green')
    Y.tree('cypress', -9, 12, 1.0)
    Y.tree('cypress', 10, 14, 0.85)
    Y.walk([(0, -4), (0.5, 28)], hw=0.35, w=0.3)
    Y = Yard(K, -228, -398, -184, -353, 'N', 'gray', h=4.0, gate='gate1', gu=-9, lit=0.35, lamp=True)
    rooms(Y, r, ('row', 9), (3, 3), 5, tree='bare')
    # 御用監裏監: the workshops' overseers
    Y = Yard(K, -300, -462, -236, -353, 'N', 'gray', h=4.6, gate='gate', lit=0.3)
    Y.put('row', 9, 0, 26, math.pi, glow=0.3)
    Y.pair('row', 5, 13)
    Y.across(38, 'gate1', u=-14)
    Y.put('store', 11, 0, 58, 0)
    Y.put('store', 7, -12, 78, 0)
    Y.put('row', 13, 0, 101, 0)
    Y.stack(20, 80, 9, 3.0, 2.2)
    Y.stack(18, 88, 6, 2.4, 1.6)
    Y.tree('bare', 18, 68, 0.9)
    Y.walk([(0, -4), (-3, 18), (-14, 38), (-10, 90)], w=0.5)
    Y = Yard(K, -362, -462, -308, -411, 'N', 'gray', h=4.0, gate='gate1', gu=12)
    rooms(Y, r, ('row', 13), (5, 3), 5, tree='bare')
    Y = Yard(K, -362, -404, -308, -353, 'N', 'gray', h=4.0, gate='gate1', gu=-14, lit=0.4, lamp=True)
    rooms(Y, r, ('row', 11), (3, 5), 7)
    # east of the 武英殿: 司禮監's clerks and the 南司房
    Y = Yard(K, -186, -326, -158, -285, 'S', 'gray', h=4.2, gate='gate1', gu=6, lit=0.4, lamp=True)
    rooms(Y, r, ('row', 5), (4, 0), 3)
    Y = Yard(K, -152, -326, -128, -285, 'S', 'gray', h=4.2, gate='gate1', gu=-4)
    rooms(Y, r, ('room', 5), (3, 3), 0, tree='bare')
    Y = Yard(K, -186, -279, -128, -238, 'E', 'gray', h=4.2, gate='gate1', gu=9)
    Y.put('row', 9, 0, 50, glow=0.3)
    Y.put('row', 5, -9, 30)
    Y.pair('room', 4, 16)
    Y.tree('bare', 8, 28, 1.0)
    # 大庖廚, 尚膳監: the great kitchen - three wide halls with louvres along their ridges, woodpiles, wells;
    # it cooks through the night for the morning
    shangshan(K, r)
    # 仁智殿, "the White Tiger Hall": where a dead emperor lies in state.  No lamp, no footprint
    Y = Yard(K, -218, -206, -134, -108, 'S', 'y', h=6.0, t=1.3, gate='gate5')
    x, y = Y.pt(0, 58)
    boxz(K.X, x - 24, y - 15, 0, x + 24, y + 13, 1.6, mat=3)
    K.hall('hip', 7, x, y, tile='y', z=1.6)
    Y.pair('side', 7, 34)
    Y.put('rear', 7, 0, 89)
    for u in (-22, -12, 12, 22):
        Y.tree('cypress', u, 13 + abs(u) * 0.1, 0.95)
    # 御酒房: the wine house
    Y = Yard(K, -293, -206, -228, -152, 'E', 'gray', h=4.2, gate='gate1', gu=-12, lit=0.3, lamp=True)
    Y.put('store', 9, 0, 57, glow=0.0)
    Y.put('row', 7, -8, 34, glow=0.3)
    Y.pair('store', 5, 16)
    Y.well(8, 24)
    for (u, v) in ((-14, 26), (-10, 26), (-14, 22), (13, 40)):
        lathe(K.X, [(0.0, 0.0), (0.5, 0.0), (0.72, 0.5), (0.66, 0.95), (0.4, 1.15), (0.0, 1.2)], n=10, c=(*Y.pt(u, v), 0), mat=1)
    # 馬房, "commonly the inner stable": where the inner court's offenders are questioned
    Y = Yard(K, -293, -144, -228, -86, 'E', 'gray', h=5.0, gate='gate1', gu=10, lit=0.25)
    Y.put('row', 11, 0, 58)
    Y.put('row', 9, 21, 32, -math.pi / 2)
    Y.put('row', 5, -21, 20, math.pi / 2, glow=0.25)
    Y.stack(2, 38, 7, 2.4, 2.0)
    Y.walk([(10, -3), (4, 14), (-14, 22)], w=0.5)
    # firewood for the kitchen
    Y = Yard(K, -340, -192, -300, -86, 'E', 'gray', h=3.4, gate='gate1')
    for (u, v, L, a) in ((-38, 10, 14, 0.0), (-38, 18, 11, 0.0), (-20, 12, 9, 1.57), (-20, 26, 12, 0.0), (8, 10, 8, 0.0), (22, 22, 16, 0.0), (34, 10, 9, 1.57), (40, 26, 8, 0.0),
                         (-40, 29, 9, 0.1), (6, 28, 10, 0.0)):
        Y.stack(u, v, L, r.uniform(2.4, 3.4), r.uniform(1.6, 3.0), a)
    Y.walk([(0, -3), (-2, 14), (-30, 14)], w=0.6, hw=0.9)
    # 慈寧宮 and its garden: the dowagers' palace
    cining(K, r)
    # 司禮監's paper store, the 北司房 (文書房), the 南司房, the outer kitchen
    Y = Yard(K, -284, -78, -232, -26, 'E', 'gray', h=4.4, gate='gate', lit=0.4, lamp=True)
    Y.put('row', 11, 0, 44, glow=0.4)
    Y.pair('row', 5, 21, glow=(0.0, 0.3))
    Y.tree('bare', -4, 22, 1.2)
    Y = Yard(K, -340, -78, -290, -26, 'E', 'gray', h=4.0, gate='gate1', gu=-8)
    stores(Y, r, [(9, 0, 42, 0), (5, 14, 18, -math.pi / 2), (7, -14, 22, math.pi / 2)])
    Y = Yard(K, -284, -20, -232, 40, 'S', 'gray', h=4.2, gate='gate1', gu=-12, lit=0.35)
    rooms(Y, r, ('row', 11), (5, 5), 7, tree='bare')
    Y = Yard(K, -340, -20, -290, 40, 'S', 'gray', h=4.2, gate='gate1', gu=10)
    Y.put('kitchen', 7, 0, 46, glow=0.0)
    Y.put('row', 9, -4, 25)
    Y.stack(16, 14, 8, 2.4, 1.8)
    Y.well(-12, 13)
    # 慈寧宮西第: apartments of the consorts of three reigns
    for (x0, y0, w, d, tile, main, sides, g) in ((-284, 48, 52, 58, 'green', ('main', 5), (5, 5), 0.35), (-340, 48, 50, 66, 'y', ('rear', 7), (5, 3), 0.0),
                                                 (-284, 114, 52, 62, 'y', ('hall', 7), (3, 5), 0.0), (-340, 122, 50, 54, 'green', ('main', 5), (3, 3), 0.3)):
        Y = Yard(K, x0, y0, x0 + w, y0 + d, 'S', tile, h=4.8, gate='gate', lit=g, lamp=g > 0, wall='y')
        rooms(Y, r, main, sides, 0, tree='bare' if g == 0 else None)
        if g:
            Y.put('room', 5, 12, 6.0, math.pi, tile='gray')
    # 咸安宮, where an empress who had lost her place lived, and after her the Tianqi emperor's nurse
    Y = Yard(K, -340, 184, -232, 288, 'S', 'y', h=5.8, t=1.2, gate='gate5')
    Y.put('grand', 5, 0, 42, glow=0.0)
    Y.pair('side', 5, 26, inset=18)
    Y.put('main', 5, 0, 66, glow=0.0)
    Y.put('rear', 7, 0, 93, glow=0.0)
    Y.pair('side', 3, 81, inset=18)
    for sg in (-1, 1):
        Y.line((sg * 36, 1), (sg * 36, 103), 4.4)
        Y.one('row', 7, sg, 30, tile='gray')
        Y.one('row', 9, sg, 70, tile='gray')
    Y.walk([(0, -5), (0.5, 12), (1, 32)], hw=0.35, w=0.3)
    Y.grove('bare', -28, 8, 28, 16, 4, (0.7, 1.1), 9)
    # 隆德殿, the Taoist chapel: "whose pennant poles pierce the clouds"
    Y = Yard(K, -222, 104, -192, 236, 'S', 'y', h=5.4, gate='gate', lit=0.35, lamp=True)
    for sg in (-1, 1):
        K.flagpole(*Y.pt(sg * 8.0, 12), 23.5)
    Y.put('main', 5, 0, 47, glow=0.35)
    Y.pair('room', 4, 26, tile='y')
    Y.put('ting', 3, 0, 70, tile='y')
    Y.put('rear', 5, 0, 92)
    Y.across(103, 'gate1')
    Y.put('row', 7, 0, 125, tile='gray')
    Y.way([(0, 2.5), (0, 38)], 1.2)
    lathe(K.X, [(0.0, 0.0), (0.7, 0.0), (0.7, 0.4), (0.4, 0.6), (0.62, 1.0), (0.7, 1.5), (0.0, 1.6)], n=14, c=(*Y.pt(0, 32), 0), mat=1)
    y = 242.0
    for i, (d, tile, main, sides, g) in enumerate(((38, 'gray', ('row', 7), (3, 3), 0.0), (42, 'green', ('hall', 5), (3, 0), 0.35), (44, 'gray', ('row', 5), (5, 3), 0.0))):
        Y = Yard(K, -222, y, -192, y + d, 'E' if i == 1 else 'S', tile, h=4.2, t=0.9, gate='gate1', gu=(-1) ** i * 5.0, lit=g, lamp=g > 0, wall='y')
        rooms(Y, r, main, sides, 0, tree='bare' if i != 1 else None)
        y += d + 3.4
    # 英華殿: "two bodhi trees before the hall ... and old pines and green cypresses, as still as a
    # wood in the hills"
    Y = Yard(K, -340, 296, -232, 440, 'S', 'y', h=5.4, gate='gate')
    Y.across(52, 'gate')
    Y.put('main', 5, 0, 108, glow=0.3)
    for sg in (-1, 1):
        Y.put('ear', 3, sg * 19, 109, tile='y')
        Y.tree('bare', sg * 11, 88, 1.55)
    Y.way([(0, 3), (0, 98)], 1.3)
    r_ = K.r
    P = []
    for _ in range(420):
        if len(P) > 46:
            break
        u, v = r_.uniform(-50, 50), r_.uniform(5, 138)
        if abs(u) < 5 or (abs(u) < 34 and 74 < v < 120) or 48 < v < 57 or any(math.dist((u, v), p) < 6.0 for p in P):
            continue
        P.append((u, v))
        Y.tree('pine' if r_.random() < 0.55 else 'cypress', u, v, r_.uniform(0.6, 1.25))
    xixin(K, r, W_)
    # 隆道閣, a tall two-eaved pavilion rising south-west of the 月華門
    K.hall('tower', 5, -97.0, 116.5, tile='y', glow=0.0)


def shangshan(K, r):
    Y = Yard(K, -340, -326, -258, -200, 'S', 'gray', h=4.6, gate='gate', gu=10, lit=0.5, lamp=True)
    for (v, u, n, g) in ((28, -10, 9, 0.5), (56, 6, 11, 0.4), (84, -6, 9, 0.0)):
        H = Y.put('kitchen', n, u, v, glow=g)
        # the louvre along the ridge: a little raised roof on posts, open to let the smoke out
        x, y = Y.pt(u, v)
        w, zr = 3.9 * n * 0.62, H.z + H.info['z_top']
        for k in range(int(w / 2.0) + 1):
            for dy in (-0.9, 0.9):
                boxz(K.X, x - w / 2 + 2.0 * k - 0.08, y + dy - 0.08, zr - 1.2, x - w / 2 + 2.0 * k + 0.08, y + dy + 0.08, zr + 0.75, mat=0)
        for dy in (-1.0, 1.0):
            V = [(x - w / 2 - 0.6, y + dy * 1.7, zr + 0.6), (x + w / 2 + 0.6, y + dy * 1.7, zr + 0.6), (x + w / 2 + 0.6, y, zr + 1.4), (x - w / 2 - 0.6, y, zr + 1.4)]
            K.X.add(np.array(V) + (0, 0, 0.1), [(0, 1, 2, 3) if dy < 0 else (3, 2, 1, 0)], mat=2)
            K.X.add(np.array(V), [(3, 2, 1, 0) if dy < 0 else (0, 1, 2, 3)], mat=0)
    Y.put('row', 15, 0, 112, glow=0.0)
    Y.one('row', 11, 1, 46)
    Y.one('store', 7, -1, 66)
    for (u, v, L) in ((-26, 14, 9), (-14, 13, 5), (27, 72, 8), (-20, 70, 6), (14, 98, 10)):
        Y.stack(u, v, L, 2.4, r.uniform(1.4, 2.4), r.uniform(-0.1, 0.1))
    Y.well(20, 40)
    Y.well(-22, 42)
    Y.walk([(10, -3), (10, 16), (-10, 19)], w=0.7, hw=1.2)
    Y.walk([(10, 16), (24, 40), (20, 48)], w=0.6, hw=0.8)
    Y.walk([(24, 40), (24, 76), (0, 78)], w=0.55, hw=0.8)
    K.smoke += [(*Y.pt(-10, 28), 9.6), (*Y.pt(3, 56), 9.6)]


def cining(K, r):
    """慈寧宮, rebuilt 1585: the great hall of the dowagers with a hall of the Buddha behind it; south of
    it its garden, a chapel among old cypresses, pavilions and a pool."""
    Y = Yard(K, -222, 12, -134, 97, 'S', 'y', h=6.0, t=1.3, gate='gate5', lit=0.4, lamp=True)
    x, y = Y.pt(0, 38)
    boxz(K.X, x - 24, y - 16, 0, x + 24, y + 13, 1.2, mat=3)
    K.hall('double', 5, x, y + 1.0, tile='y', glow=0.35, z=1.2)
    Y.pair('side', 7, 26, glow=(0.0, 0.25))
    Y.put('main', 7, 0, 72, glow=0.4)
    Y.pair('side', 5, 62)
    Y.way([(0, 4), (0, 22)], 1.7)
    Y.way([(0, 54), (0, 62)], 1.2)
    Y = Yard(K, -222, -100, -134, 4, 'N', 'y', h=4.6, gate='gate1', gu=0.0)
    Y.put('main', 5, 0, 34, math.pi, glow=0.3)                                         # the chapel, looking south
    Y.put('ting', 3, -21, 58, tile='green')
    Y.put('ting', 3, 21, 58, tile='green')
    Y.put('zan', 1, 0, 84, math.pi, tile='green')
    _rings(Y, 0, 66, (11.0, 7.0))
    K.rocks(*Y.pt(0, 95), 9.0, 20, 2.8)
    Y.way([(0, 2.5), (14, 8), (14, 45), (0, 48)], 0.8)
    for box_, n in (((-38, 8, -14, 46), 12), ((18, 8, 38, 46), 11), ((-38, 66, -16, 98), 12), ((15, 66, 38, 98), 12)):
        Y.grove('cypress' if n % 2 else 'pine', *box_, n, (0.65, 1.1), 6.5)


# ───────────────────────────────────────────────────────────── a day's coming and going
# how much each kind of building is gone in and out of, on an ordinary winter evening
USE = dict(kitchen=2.4, row=1.1, room=0.9, hall=0.9, rear=0.7, side=0.6, main=1.2, grand=1.0, hip=0.0, double=0.4, double_hip=0.1, store=0.3, well=0.8,
           tower=0.5, ear=0.25, mainhip=0.7, ting=0.1, zan=0.15, shed=0.35)


def _blocked(A, B, E):
    """For every segment A[i]-B[i], whether it crosses any of the segments E (m, 4)."""
    if len(E) == 0:
        return np.zeros(len(A), bool)
    p, r = A[:, None, :], (B - A)[:, None, :]
    q, s_ = E[None, :, :2], (E[:, 2:] - E[:, :2])[None]
    x = r[..., 0] * s_[..., 1] - r[..., 1] * s_[..., 0]
    d = q - p
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (d[..., 0] * s_[..., 1] - d[..., 1] * s_[..., 0]) / x
        u = (d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / x
    return ((np.abs(x) > 1e-9) & (t > 1e-4) & (t < 1 - 1e-4) & (u >= 0) & (u <= 1)).any(1)


def _box(h, grow):
    """Corners of a hall's plan, grown all round."""
    c, k = math.cos(h['rz']), math.sin(h['rz'])
    a, b = h['w'] / 2 + grow, h['d'] / 2 + grow
    return np.array([(h['x'] + u * c - v * k, h['y'] + u * k + v * c) for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))])


def live(K):
    """The snow of every yard trodden by the people who live and work there: from each door the shortest way round the
    buildings to the gate, and from each gate to the lane.  Where the ways of several join, the path is broader and
    beaten down; before a hall nobody uses the snow lies clean.  Some windows that were dark have a lamp in them."""
    from . import ming
    r, rs = rng(211), rng(212)
    ends = []                                                     # (outside the gate, how much used)
    for Y in K.Y:
        x0, y0, x1, y1 = Y.x0, Y.y0, Y.x1, Y.y1
        H = [h for h in K.H if x0 < h['x'] < x1 and y0 < h['y'] < y1]
        # what the years have added: a lean-to or two against the side walls, a screen wall inside the gate so that nobody sees in
        lived = H and all(h['kind'] not in ('store', 'double', 'double_hip', 'grand', 'zan', 'ting') for h in H)

        def room(u, v, a, b_):
            """Whether a thing a x b_ (across, along the yard) at (u, v) stands clear of the buildings."""
            q = Y.pt(u, v)
            for h in H:
                turn = abs(math.cos(h['rz'] - Y.rz)) > 0.5
                hw, hd = (h['w'] / 2, h['d'] / 2 + h['ext']) if turn else (h['d'] / 2 + h['ext'], h['w'] / 2)
                o = np.array([h['x'] - q[0], h['y'] - q[1]])
                c, k = math.cos(Y.rz), math.sin(Y.rz)
                if abs(o[0] * c + o[1] * k) < hw + a / 2 + 1.2 and abs(-o[0] * k + o[1] * c) < hd + b_ / 2 + 1.2:
                    return False
            return True
        screen = False
        if lived and Y.gate in ('gate1', 'gate') and Y.W > 15 and Y.D > 24 and not Y.swept and room(Y.gu, 5.6, 4.6, 1.0) and r.random() < 0.6:
            K.wall(Y.pt(Y.gu - 1.9, 5.6), Y.pt(Y.gu + 1.9, 5.6), 'gray' if Y.wt == 'gray' else Y.tile, 2.9, 0.5)
            screen = True
        for sg in (-1, 1):
            if lived and Y.W > 15 and r.random() < 0.62:
                m = int(r.integers(2, 6))
                for _ in range(8):
                    u, v = sg * (Y.W / 2 - Y.t - 1.75), r.uniform(4.0 + 1.35 * m, max(4.1 + 1.35 * m, Y.D - 3.5 - 1.35 * m))
                    if v + 1.35 * m < Y.D - 1.5 and room(u, v, 3.0, 2.7 * m):
                        Y.put('shed', m, u, v, sg * -math.pi / 2, 0.0, tile='gray')
                        H.append(K.H[-1])
                        break
        solid = [h for h in H if not h['kind'].startswith('gate')]
        E = [s_ for s_ in K.S if x0 - 1 < min(s_[0], s_[2]) and max(s_[0], s_[2]) < x1 + 1 and y0 - 1 < min(s_[1], s_[3]) and max(s_[1], s_[3]) < y1 + 1]
        for h in solid:
            q = _box(h, 0.4)
            E += [(*q[i], *q[(i + 1) % 4]) for i in range(4)]
        E = np.array(E, float).reshape(-1, 4)
        N, use = [Y.pt(Y.gu, 2.6)], [0.0]
        for h in solid:
            v = h['d'] / 2 + h['ext'] + 0.5
            N.append((h['x'] + v * math.sin(h['rz']), h['y'] - v * math.cos(h['rz'])))
            t = USE.get(h['kind'], 0.5) * r.uniform(0.5, 1.5) * (1.5 if h['glow'] > 0 else 0.0 if r.random() < 0.3 else 0.75)
            use.append(t)
            if h['glow'] <= 0 and h['kind'] in ('room', 'row', 'hall', 'rear', 'side') and r.random() < 0.4:
                for o in h['hall'].C.objects:
                    if o.name.endswith('_body'):
                        o['glow'] = float(r.uniform(0.3, 0.62))
                use[-1] += 0.5
        nd = len(N)
        for h in solid:
            N += [tuple(q) for q in _box(h, h['ext'] * 0.6 + 1.3)]
        # everyone comes in along the same few metres before they part: way-points in from the gate, cheaper to walk between
        hub = [0] + list(range(len(N), len(N) + 4))
        N += [Y.pt(Y.gu * (1 - 0.18 * i) + r.normal(0, 0.5) + (float(r.choice([-3.1, 3.1])) if screen and i == 0 else 0.0), v) for i, v in enumerate((5.4, 8.6, 12.6, 18.0))]
        N = np.array(N)
        ok = (N[:, 0] > x0 + 0.9) & (N[:, 0] < x1 - 0.9) & (N[:, 1] > y0 + 0.9) & (N[:, 1] < y1 - 0.9)
        n = len(N)
        i, j = np.triu_indices(n, 1)
        g = ok[i] & ok[j]
        i, j = i[g], j[g]
        g = ~_blocked(N[i], N[j], E)
        W = np.full((n, n), np.inf)
        W[i[g], j[g]] = W[j[g], i[g]] = np.linalg.norm(N[i[g]] - N[j[g]], axis=1) + 0.6
        for a, b in zip(hub[:-1], hub[1:]):
            W[a, b] = W[b, a] = 0.42 * W[a, b]
        far, prev, done = np.full(n, np.inf), np.full(n, -1), np.zeros(n, bool)
        far[0] = 0.0
        for _ in range(n):
            a = int(np.argmin(np.where(done, np.inf, far)))
            if done[a] or not np.isfinite(far[a]):
                break
            done[a] = True
            better = far[a] + W[a] < far
            far[better], prev[better] = (far[a] + W[a])[better], a
        T_ = {}
        tot = 0.0
        for k in range(1, nd):
            if use[k] <= 0.12 or not np.isfinite(far[k]):
                continue
            tot += use[k]
            # the snow before a door that is used is trodden wide: they stand there, shake out mats, throw out ash
            if use[k] > 0.45:
                K.foot.append(('spot', float(N[k][0]), float(N[k][1]), float(r.uniform(1.5, 2.2) + 1.1 * min(use[k], 1.6)), float(min(0.9, 0.4 + 0.3 * use[k]))))
            a = k
            while prev[a] >= 0:
                e = (min(a, int(prev[a])), max(a, int(prev[a])))
                T_[e] = T_.get(e, 0.0) + use[k]
                a = int(prev[a])
        # (people cut in behind one another: a walked line draws the next man onto it)
        # where somebody has charge of the yard the way most of them go has been swept down to the brick
        sweep = not Y.swept and tot > 0.5 and r.random() < 0.9
        clean = [(N[a], N[b], 0.64 + 0.18 * min(t, 2.0)) for (a, b), t in T_.items() if sweep and t > 0.2 * max(T_.values())]
        # (and along the front of every room that is lived in, from its door to the end of its steps)
        front = []
        for k, h in zip(range(1, nd), solid):
            if clean and use[k] > 0.4 and np.isfinite(far[k]):
                e = np.array([math.cos(h['rz']), math.sin(h['rz'])]) * min(0.36 * h['w'], r.uniform(2.0, 5.5))
                q = (N[k] - e * r.uniform(0.3, 1.0), N[k] + e * r.uniform(0.3, 1.0), r.uniform(0.65, 0.95))
                if not _blocked(q[0][None], q[1][None], E).any():
                    front.append(q)
        for (p, q, hw_) in clean + front:
            K.way([p, q], hw=hw_)
        for i_, (p, q, hw_) in enumerate(clean):
            K.ridges(p, q, hw_, E, [e for j_, e in enumerate(clean + front) if j_ != i_])
        # and in one yard of three somebody still has a fire: a stove pipe out under the eave, a thread of smoke over the roof
        if tot > 0.8 and rs.random() < 0.36:
            h = solid[int(rs.integers(0, len(solid)))]
            if h['kind'] in ('room', 'row', 'hall', 'rear', 'side', 'shed'):
                e = rs.uniform(-0.36, 0.36) * h['w']
                K.smoke.append((h['x'] + e * math.cos(h['rz']), h['y'] + e * math.sin(h['rz']), 5.2))
        # a lantern left burning at the door most used
        if tot > 0.8 and r.random() < 0.6:
            k = 1 + int(np.argmax(np.where(np.isfinite(far[1:nd]), use[1:nd], -1.0)))
            h = solid[k - 1]
            v = h['d'] / 2 + 0.75
            K.lamps.append((h['x'] + v * math.sin(h['rz']) + r.uniform(-1.5, 1.5) * math.cos(h['rz']), h['y'] - v * math.cos(h['rz']) + r.uniform(-1.5, 1.5) * math.sin(h['rz']), 3.05))
        for (a, b), t in T_.items():
            # (above two thirds it is trodden hard, fc.snowmap.trample: the way of a household, between doors and gate many times a day)
            K.walk([N[a], N[b]], hw=min(1.05, 0.32 + 0.3 * t ** 0.6), w=min(0.92, 0.52 + 0.28 * t ** 0.6), wander=0.3, step=4.0)
        if Y.gate and tot > 0:
            K.walk([Y.pt(Y.gu, 2.8), Y.pt(Y.gu, -3.2)], hw=min(1.2, 0.4 + 0.3 * tot ** 0.5), w=min(0.94, 0.56 + 0.24 * tot ** 0.5), wander=0.1, step=3.0)
            ends.append((*Y.pt(Y.gu, -3.2), tot))
        # odds and ends: snow shovelled into a heap or two by the gate, a pair of water vats before a chief hall
        u_ = Y.gu + float(r.choice([-1, 1])) * r.uniform(3.2, 5.0)
        if tot > 1.2 and abs(u_) < Y.W / 2 - 2.5:
            for _ in range(int(r.integers(1, 4))):
                q = Y.pt(u_ + r.normal(0, 0.8), 2.6 + r.uniform(0, 1.6))
                sz = r.uniform(0.7, 1.25)
                dressing.boulder(K.X, (*q, 0.16 * sz), (1.5 * sz, 1.1 * sz, 0.62 * sz), r, mat=2)
        for h in solid:
            if h['kind'] in ('main', 'mainhip', 'grand', 'double', 'double_hip', 'hall') and h['w'] > 17:
                c, k = math.cos(h['rz']), math.sin(h['rz'])
                for sg in (-1, 1):
                    u, v = sg * h['w'] * 0.3, -(h['d'] / 2 + h['ext'] + 1.4)
                    lathe(K.X, [(0.0, 0.0), (0.42, 0.0), (0.5, 0.12), (0.7, 0.55), (0.72, 0.82), (0.66, 0.86), (0.6, 0.8), (0.0, 0.84)], n=14,
                          c=(h['x'] + u * c - v * k, h['y'] + u * k + v * c, 0), mat=1)
        def clear(q, m=0.0):
            c = np.array([(h['x'], h['y']) for h in H])
            return len(H) == 0 or (np.abs(c - q) > np.array([(h['w'] / 2 + 2.6 - m, h['d'] / 2 + 3.4 - m) if abs(math.cos(h['rz'])) > 0.5 else (h['d'] / 2 + 3.4 - m, h['w'] / 2 + 2.6 - m)
                                                              for h in H])).any(1).all()
        # an old tree or two in most of the wider yards, no two yards alike
        if not any(x0 < t[0] < x1 and y0 < t[1] < y1 for P in K.T.values() for t in P) and Y.W > 14 and r.random() < 0.85:
            got = []
            many = int(r.integers(1, 6 if Y.W * Y.D > 700 else 3))
            for _ in range(60):
                if len(got) >= many:
                    break
                q = np.array([(r.uniform(x0 + 3, x1 - 3), r.uniform(y0 + 3, y1 - 3))])
                if clear(q) and all(math.dist(q[0], g_) > 5.0 for g_ in got):
                    got.append(q[0])
                    kind = str(r.choice(['bare', 'cypress', 'juniper'], p=[0.62, 0.22, 0.16]))
                    K.T[kind].append((*q[0], float(r.uniform(0.6, 1.3) if kind == 'bare' else r.uniform(0.45, 0.95))))
        # and what stands about in a yard that is lived in: a rick of firewood or charcoal baskets along a side wall, a shed's worth of gear under mats
        for _ in range(int(r.integers(1, 4)) if tot > 0.8 and Y.W > 12 else 0):
            u, v = float(r.choice([-1, 1])) * (Y.W / 2 - r.uniform(1.5, 2.1)), r.uniform(4.0, max(4.5, Y.D - 4.0))
            if clear(np.array([Y.pt(u, v)]), 2.0):
                Y.stack(u, v, r.uniform(1.6, 5.5), r.uniform(0.7, 1.3), r.uniform(0.7, 1.7), math.pi / 2)
    # the gates: each to the nearest lane or to a neighbour's gate already joined to one
    L = np.array([((f[1] + f[3]) / 2, (f[2] + f[4]) / 2) for f in ming.footpaths() + K.foot0 if f[0] == 'line'])
    Q = np.array([e[:2] for e in ends])
    R = []
    for Y in K.Y:
        q = [(Y.x0, Y.y0), (Y.x1, Y.y0), (Y.x1, Y.y1), (Y.x0, Y.y1)]
        R += [(*q[i], *q[(i + 1) % 4]) for i in range(4)]
    R = np.array(R + [s_ for s_ in K.S], float)
    order = np.argsort([np.linalg.norm(L - q, axis=1).min() for q in Q])
    joined = 0
    for k in order:
        d = np.linalg.norm(L - Q[k], axis=1)
        c = np.argsort(d)[:60]
        c = c[(d[c] < 75.0) & (d[c] > 0.5)]
        if len(c) == 0:
            continue
        free = c[~_blocked(np.repeat(Q[k][None], len(c), 0), L[c], R)]
        if len(free):
            t = ends[k][2]
            K.walk([Q[k], L[free[0]]], hw=min(1.1, 0.4 + 0.25 * t ** 0.5), w=min(0.9, 0.52 + 0.22 * t ** 0.5), wander=0.4, step=5.0)
            L = np.vstack([L, Q[k]])
            joined += 1
    print(f'[yards] {len(K.Y)} yards lived in, {joined} of {len(ends)} gates joined to the lanes, {len(K.foot)} lengths of path')


# ───────────────────────────────────────────────────────────── all of it
FOOT = []


def build(C):
    """Every yard; returns the kit (its footprints are read by fc.site after the people are placed)."""
    K = Kit(C)
    K.smoke = []
    twelve(K)
    five_lodgings(K)
    doors_along_the_wall(K)
    east(K)
    west(K)
    K.foot0 = [f for f in K.foot if min(max(Y.x0 - f[1], f[1] - Y.x1, Y.y0 - f[2], f[2] - Y.y1) for Y in K.Y) > 0]       # (paths laid outside the yards)
    late = list(K.smoke)
    K.smoke = []
    live(K)
    K.finish()
    # (none along the north wall: from the hill, against the dark of the walls there, a thread of smoke was a mauve smear across the picture)
    K.smoke = [p for p in K.smoke if p[1] < 345.0]
    # late fires: the great kitchen, the dowagers' and the heir's cooks, the guards along the west wall; and the stoves of the rooms
    dressing.plumes('Palace_smoke', late + [(-318, 30, 7.0), (206, -186, 6.5), (-352, 148, 5.6), (-352, -62, 5.6), (176, 344, 6.0)], C, seed=8)
    dressing.plumes('Stove_smoke', K.smoke, C, scale=(0.34, 0.6), seed=9)
    FOOT[:] = K.foot
    print(f'[yards] halls {K.n}, trees {sum(len(v) for v in K.T.values())}, lamps {len(K.lamps)}')
    return K
