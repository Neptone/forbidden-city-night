"""Site layout of the late-Ming (1627-1644) Forbidden City and its southern approach.
Metres, palace centre = origin, +y north, z = 0 at courtyard level.

Ming names: 皇極殿 (Qing 太和殿, rebuilt 1627), 中極殿 (中和殿), 建極殿 (保和殿),
皇極門 (太和門), 玄武門 (神武門), 承天門 (天安門), 大明門, 萬歲山 (景山).
"""
import zlib
import math
import numpy as np
import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon
from .core import MB, box, boxz, cyl, lathe, sweep, prism, xform, coll, T, rng, instance, quat_z, grid
from . import parts, hall, roof as roofm, mats, dressing, banks as bankm, sculpt, ornament
from .hall import Hall

# key y-coordinates
Y = dict(
    zhengyang=-1965, daming=-1835, qianbu0=-1810, qianbu1=-1232, tianjie=-1205,
    chengtian=-1110, wai_jinshui=-1150, duan=-866, wu=-489, wu_front=-576,
    jinshui=-362, huangji_men=-299, huangji=-99, zhongji=-45, jianji=1, santai_s=-139, santai_n=33,
    qianqing_men=96, qianqing=161, jiaotai=201, kunning=241, kunning_men=281, qinan=352, xuanwu=480,
    wansui=800,
)
WALL_X, WALL_Y = 376.5, 480.5     # outer faces of the palace wall
WALL_H = 10.0

_world = {}


def M_mat(names):
    return [mats.mat(n) for n in names]


# ───────────────────────────────────────────────────────────── generic pieces
def red_wall(mb, p0, p1, h=6.5, t=1.4, coping=True, base=0.9, z=0.0, snow=True):
    """Courtyard wall: red plaster on a grey brick base, under a little two-sided roof of glazed
    tiles carrying tonight's snow (slots: 0 red, 1 base, 2 coping, 'snow' last)."""
    k0 = len(mb.V)
    parts.beam(mb, p0, p1, z, z + base, t + 0.1, 1)
    parts.beam(mb, p0, p1, z + base, z + h, t, 0)
    parts.from_top(mb, k0, 0, z + h)
    if coping:
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([u[1], -u[0]])
        a = p0 - u * 0.3
        b = p1 + u * 0.3
        w = t / 2 + 0.45
        V = np.array([(*(a + n * w), z + h + 0.05), (*(b + n * w), z + h + 0.05), (*(b - n * w), z + h + 0.05), (*(a - n * w), z + h + 0.05),
                      (*a, z + h + 0.75), (*b, z + h + 0.75)], float)
        F = [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5), (3, 2, 1, 0)]
        UV = []
        for f in F:
            for i in f:
                v = V[i]
                UV.append((np.dot(v[:2] - a, u) * 3.0, v[2] * 3.0))
        if snow:                             # (the slopes in the snow's own material, bare: below the pillow's edge its rolls of tile show)
            mb.add(V, F[2:], UV=UV[8:], mat=2)
            bare = [(float(np.dot(V[i][:2] - a, u)), 3.0 if q == 0 else -3.0) for q in (0, 1) for i in F[q]]
            mb.add(V, F[:2], UV=bare, mat=SNOW_SLOT)
            _coping_snow(mb, a, b, u, n, w, z + h)
        else:
            mb.add(V, F, UV=UV, mat=2)
        parts.beam(mb, p0, p1, z + h + 0.68, z + h + 0.95, 0.3, 2)


def _coping_snow(mb, a, b, u, n, w, zt):
    """Tonight's snow along a wall's coping: a pillow over the ridge and down both slopes to a hand
    short of the eave, its lower edge wandering and let go in places, so the glazed tiles show."""
    L = float(np.linalg.norm(b - a))
    k = max(2, min(400, int(L / 1.6)))
    s = np.linspace(0.02, L - 0.02, k)
    seed = int(abs(a[0]) * 7 + abs(a[1]) * 13 + L * 3) % 99991
    r = rng(seed)
    e = np.empty((2, k))
    for q in range(2):                                      # how far down each slope it reaches (1 = the eave)
        x = r.normal(0, 1, k + 8)
        x = np.convolve(x, np.ones(5) / 5, 'same')[4:4 + k]
        e[q] = np.clip(0.84 + 0.16 * x, 0.55, 0.97)
        e[q][r.random(k) < 0.03] = 0.34
    P = np.zeros((k, 7, 3))
    for i, si in enumerate(s):
        c = a + u * si
        ep, em = e[0][i], e[1][i]
        for j, (f, lift) in enumerate(((ep, 0.03), (ep * 0.8, 0.13), (0.2, 0.16), (0.0, 0.29), (-0.2, 0.16), (-em * 0.8, 0.13), (-em, 0.03))):
            q = c + n * (w * f)
            zz = zt + 0.05 + 0.7 * (1 - abs(f)) + lift
            P[i, j] = (q[0], q[1], zz)
    from .core import grid
    V = P.reshape(-1, 3)
    F = [(i * 7 + j, (i + 1) * 7 + j, (i + 1) * 7 + j + 1, i * 7 + j + 1) for i in range(k - 1) for j in range(6)]
    # (wound to face up whichever way the wall runs)
    A, B_, D = V[F[0][0]], V[F[0][1]], V[F[0][3]]
    if np.cross(B_ - A, D - A)[2] < 0:
        F = [tuple(reversed(f)) for f in F]
    # (u: metres along the wall, every wall from another start; v: where on the slopes, 0 the ridge and 1 the eave, negative on
    # the second slope - the material lets the snow go in slides, from somewhere up the slope down to the eave)
    f_ = np.zeros((k, 7))
    f_[:, 0], f_[:, 1], f_[:, 2], f_[:, 3], f_[:, 4], f_[:, 5], f_[:, 6] = e[0], e[0] * 0.8, 0.2, 0.0, -0.2, -e[1] * 0.8, -e[1]
    uv = np.stack([np.repeat(s[:, None], 7, 1) + 0.26 * (seed % 9973), f_], -1).reshape(-1, 2)
    mb.add(V, F, UV=uv[np.array(F).ravel()], mat=SNOW_SLOT, smooth=True)


def tiled_coping(mb, p0, p1, h, t):
    """The little roof on a wall that the camera comes close to (slots: roof.roof_mats): rolls and eave tiles one by one on two courses
    of moulded brick, a ridge of three courses, and tonight's snow as a slab that has slid off here and there."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    M = T(*((p0 + p1) / 2), 0.0, math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    for z0, z1, p in ((h - 0.15, h - 0.05, 0.09), (h - 0.05, h + 0.07, 0.2)):
        boxz(mb, -L / 2 - p / 2, -t / 2 - p, z0, L / 2 + p / 2, t / 2 + p, z1, mat=roofm.S_RIDGE, M=M)
    R = roofm.Roof('yingshan', L / 2 + 0.12, t / 2 + 0.42, h + 0.1, 0.3, s0=0.7, slopes=(0.78, 0.86, 0.95), scale=0.72, beasts=0)
    R.at(M).slides = 0.09
    R._surface(mb, M)
    R._ribs(mb, M)
    R.snow(mb, M)
    z, e = float(R.ztop) - 0.09, L / 2 + 0.14
    half = [(0.15, 0.0), (0.15, 0.08), (0.1, 0.1), (0.1, 0.2), (0.135, 0.215), (0.135, 0.255), (0.08, 0.27), (0.062, 0.315), (0.0, 0.34)]
    sweep(mb, half + [(-s, u) for s, u in half[-2::-1]], [(-e, 0.0, z), (e, 0.0, z)], mat=roofm.S_RIDGE, caps=True, M=M)
    # the ridge carries its own white back, blown off in places
    r = rng(int(abs(p0[0]) * 71 + abs(p0[1]) * 13 + L * 37) % 99991)
    x = np.linspace(-e, e, max(8, int(2 * e / 0.09)))

    def wave(lo, hi):
        return sum(np.sin(x * 2 * math.pi / r.uniform(lo, hi) + r.uniform(0, 6.3)) for _ in range(3)) / 3
    k = 0.055 + 0.022 * wave(0.5, 2.0) + 0.02 * wave(2.0, 8.0)
    for _ in range(r.poisson(2 * e / 7.0)):
        k = k * np.clip((np.abs(x - r.uniform(-e, e)) - r.uniform(0.1, 0.55)) / 0.14, 0.0, 1.0)
    k[0] = k[-1] = 0.0
    q = np.linspace(0, math.pi, 9)
    P = np.empty((len(x), 9, 3))
    P[..., 0] = x[:, None]
    P[..., 1] = (0.1 + 0.02 * wave(0.4, 1.6))[:, None] * np.clip(k / 0.03, 0.3, 1.0)[:, None] * np.cos(q)[None]
    P[..., 2] = z + 0.318 + (k[:, None] + 0.02) * np.sin(q)[None] ** 0.6 - 0.03 * (k < 0.008)[:, None]
    grid(mb, xform(P.reshape(-1, 3), M).reshape(P.shape), mat=roofm.S_BLANKET, UV=np.broadcast_to((0.5, 0.4), P.shape[:2] + (2,)), smooth=True)


# the snow on the copings has its own slot in every mesh that holds walls (see wall_mats)
SNOW_SLOT = 6


def wall_mats(extra=(), tile='y'):
    """Slots: 0 red plaster, 1 brick base, 2 coping, then up to three of the caller's own, 6 snow."""
    names = ['wall_red', 'wall_base', 'ridge_y' if tile == 'y' else 'ridge_green'] + list(extra)
    names += ['pave'] * (SNOW_SLOT - len(names)) + ['coping_snow' if tile == 'y' else 'coping_snow_green']
    return M_mat(names)


def wall_loop(mb, pts, h=6.5, t=1.4, closed=True, gaps=()):
    """pts polyline; gaps: list of (segment_index, s0, s1) metres to leave open (gates)."""
    P = [np.array(p, float) for p in pts]
    n = len(P)
    segs = range(n) if closed else range(n - 1)
    for i in segs:
        a, b = P[i], P[(i + 1) % n]
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        cuts = sorted([(g[1], g[2]) for g in gaps if g[0] == i])
        s = 0.0
        for c0, c1 in cuts + [(L, L)]:
            if c0 - s > 0.5:
                red_wall(mb, a + u * s, a + u * c0, h, t)
            s = c1


def paving(mb, x0, y0, x1, y1, z=0.0, mat=0):
    V = np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], float)
    mb.add(V, [(0, 1, 2, 3)], UV=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], mat=mat)


def swept_way(mb, x0, y0, x1, y1, z, mat=1, lie=0.014, slope=0.32):
    """The way on the axis, a finger above the ground, its margins sloping down under it: with an edge of its own it drew a black line
    through the snow that lies over both."""
    X_ = (x0, x0 + slope, x1 - slope, x1)
    Z_ = (z - lie, z, z, z - lie)
    V = np.array([(x, y, h) for y in (y0, y1) for x, h in zip(X_, Z_)], float)
    F = [(i, i + 1, i + 5, i + 4) for i in range(3)]
    mb.add(V, F, UV=[(V[k][0], V[k][1]) for f in F for k in f], mat=mat)


def simple_platform(mb, cx, cy, hx, hy, h, mat_side=0, mat_top=1, xumi=True, base=None):
    """base: the slot of 'marble_base', where the sides are to be carved."""
    poly = parts.rect(cx, cy, hx, hy)
    if xumi and h > 0.6:
        parts.poly_profile(mb, poly, parts.XUMI, 0, h, mat_side if base is None else base, scale_o=min(h, 2.0), span=None if base is None else _span(h))
    else:
        parts.poly_profile(mb, poly, [(0, 0), (0, 1)], 0, h, mat_side)
    parts.poly_cap(mb, poly, h, mat_top)
    return poly


def _span(h):
    """How long one knot of ribbons is on a carved base h high: under each span of the rail on the great terrace, shorter on lower ones."""
    return max(0.62, 1.55 * h / 2.71)


# ───────────────────────────────────────────────────────────── hall presets (Ming)
def _end_blinds(C, y, xs, z0, z1):
    """Blinds let down in the last bay of either side gallery, against the wind.  (Open, the moonlit snow of the terrace behind stood in the dark of the
    porch as a hard white square.)"""
    mb = MB()
    for k, (x0, x1) in enumerate(xs):
        r = rng(300 + k)
        nx, nz = 26, 18
        U, V = np.meshgrid(np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, nz + 1))
        low = 1.0 - V
        belly = low * (0.05 * np.sin(U * 9.0 + r.uniform(0, 6)) + 0.035 * np.sin(U * 21.0 + r.uniform(0, 6))) + 0.09 * np.sin(np.pi * V) * (0.4 + 0.6 * U)
        P = np.stack([x0 + (x1 - x0) * U, y + belly, z0 + (z1 - z0) * V], -1).reshape(-1, 3)
        F = np.array([(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(nz) for i in range(nx)])
        uv = np.c_[(U * (x1 - x0)).ravel(), (V * (z1 - z0)).ravel()]
        mb.add(P, F, UV=uv[F.ravel()], mat=0, smooth=True, col=((x1 - x0) / 10.0, (z1 - z0) / 10.0, 0.0, 1.0))
        for z, q in ((z1 + 0.05, 0.075), (z0 - 0.02, 0.045)):                # what it rolls up on, and the lath that weighs it down
            sweep(mb, [(q * math.cos(a), q * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)], [(x0 - 0.05, y, z), (x1 + 0.05, y, z)], mat=1, smooth=True)
    mb.obj('Huangji_blinds', M_mat(['blind', 'wood_dark']), C)


def huangji_dian(C):
    """皇極殿 (1627 rebuild; 9 bays + 斜廊, 重檐庑殿) on the 三台."""
    _end_blinds(C, Y['huangji'] + 17.75, [(-29.98, -25.22), (25.22, 29.98)], 8.13 + 0.35, 8.13 + 7.15)      # (their head behind the beam: a hand below it, the snow outside was a white bar)
    return Hall('Huangji_Dian', 0, Y['huangji'], 8.13, bw=[5.6, 6.6, 7.0, 7.0, 8.4, 7.0, 7.0, 6.6, 5.6], bd=[5.6, 8.0, 8.4, 8.0, 5.6],
                ch=7.8, roof='wudian', double=True, gallery='around', dg=(3, 0.12), dg2=(3, 0.135), ove=2.4, ove2=2.9, carved=True,
                plaque='huangji_dian', beasts=9, push=1.6, glow=0.1, tm=(1.05, 1.5), steps='fb', back_doors=True, back_n=3, slopes=(0.5, 0.65, 0.8, 0.95, 1.1)).build(C)


# the lanterns of the 皇極殿's porch.  (As the camera comes to rest on it, the lanterns of two of its bays would hang about the head of the lamp post before it.)
# Two strides from the doors the deep ones throw a pool each, the one in the middle, out at the eave, lights the columns and the steps.
HUANGJI_LAMPS = dict(back=True, level=0.7, inside=True, reach=1.9, share=(0.24, 0.2), own={6: ('gongdeng', 'b', True), 7: None, 8: ('gongdeng', 'c', False)}, even=True, seed=1, match=1)


def build_halls(C):
    H = {}
    H['huangji'] = huangji_dian(C)
    # ---------------- 中極殿: square, single-eave pyramid with gilt finial
    H['zhongji'] = Hall('Zhongji_Dian', 0, Y['zhongji'], 8.13, bw=[4.2, 5.0, 5.4, 5.0, 4.2], bd=[4.2, 5.0, 5.4, 5.0, 4.2], ch=6.6,
                        roof='zanjian', gallery='around', dg=(2, 0.1), ove=2.2, plaque='zhongji_dian', beasts=7, finial=True, tm=(1.05, 1.5), steps='FBs',
                        glow=0.08, doors=5, back_doors=True, back_n=1, side_doors=1, slopes=(0.42, 0.58, 0.8, 1.06, 1.36)).build(C)
    # ---------------- 建極殿: 9 bays, 重檐歇山
    H['jianji'] = Hall('Jianji_Dian', 0, Y['jianji'], 8.13, bw=[4.6, 5.2, 5.6, 5.8, 7.2, 5.8, 5.6, 5.2, 4.6], bd=[4.6, 5.4, 5.6, 5.4, 4.6],
                       ch=7.0, roof='xieshan', double=True, gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.6,
                       plaque='jianji_dian', beasts=9, glow=0.1, tm=(1.05, 1.5), steps='Fb', back_doors=True, back_n=3, slopes=(0.5, 0.65, 0.8, 0.95, 1.05)).build(C)
    # ---------------- 皇極門: 9 x 4, 重檐歇山, on 须弥座 3.44 m
    H['huangji_men'] = Hall('Huangji_Men', 0, Y['huangji_men'], 3.44, bw=[5.0, 5.8, 6.2, 6.4, 8.0, 6.4, 6.2, 5.8, 5.0], bd=[5.2, 5.8, 5.8, 5.2],
                            ch=7.0, roof='xieshan', double=True, gallery='frontback', gate=True, doors=3, dg=(2, 0.11), dg2=(3, 0.12),
                            ove=2.2, ove2=2.6, plaque='huangji_men', beasts=7, glow=0.0, slopes=(0.5, 0.65, 0.8, 0.95, 1.05)).build(C)
    # flanking gates of 皇極門 (弘政門 / 宣治門)
    for sx, nm in ((1, 'Hongzheng_Men'), (-1, 'Xuanzhi_Men')):
        H[nm] = Hall(nm, sx * 72, Y['huangji_men'], 1.5, bw=[4.0, 4.6, 4.0], bd=[3.6, 3.6], ch=5.0, roof='xieshan', gallery='frontback',
                     gate=True, doors=1, dg=(2, 0.08), ove=1.4, beasts=5, glow=0.0).build(C)
    # ---------------- 乾清門: 5 bays 单檐歇山 on 1.5 m 须弥座
    H['qianqing_men'] = Hall('Qianqing_Men', 0, Y['qianqing_men'], 1.5, bw=[4.6, 5.2, 6.0, 5.2, 4.6], bd=[4.8, 4.8, 4.8], ch=6.2,
                             roof='xieshan', gallery='frontback', gate=True, doors=3, dg=(2, 0.1), ove=2.0, plaque='qianqing_men',
                             beasts=7, glow=0.0).build(C)
    # ---------------- 乾清宮: 9 bays 重檐庑殿 on white platform 2.6 m
    H['qianqing'] = Hall('Qianqing_Gong', 0, Y['qianqing'], 2.9, bw=[4.2, 4.8, 5.2, 5.4, 6.4, 5.4, 5.2, 4.8, 4.2], bd=[4.2, 5.6, 5.8, 5.6, 4.2],
                         ch=6.8, roof='wudian', double=True, gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.6,
                         plaque='qianqing_gong', beasts=9, push=1.2, glow=0.6, doors=5, slopes=(0.5, 0.65, 0.8, 0.95, 1.1)).build(C)
    # ---------------- 交泰殿: small square 单檐攒尖
    H['jiaotai'] = Hall('Jiaotai_Dian', 0, Y['jiaotai'], 2.9, bw=[3.6, 4.4, 3.6], bd=[3.6, 4.4, 3.6], ch=5.4, roof='zanjian', gallery='none',
                        dg=(2, 0.09), ove=1.8, plaque='jiaotai_dian', beasts=7, finial=True, glow=0.35, doors=3).build(C)
    # ---------------- 坤寧宮 (Ming form: 9 bays, central door) 重檐庑殿
    H['kunning'] = Hall('Kunning_Gong', 0, Y['kunning'], 2.9, bw=[4.0, 4.6, 5.0, 5.2, 6.0, 5.2, 5.0, 4.6, 4.0], bd=[4.0, 5.2, 5.4, 5.2, 4.0],
                        ch=6.4, roof='wudian', double=True, gallery='around', dg=(2, 0.1), dg2=(3, 0.11), ove=2.0, ove2=2.4,
                        plaque='kunning_gong', beasts=9, push=1.0, glow=0.55, doors=5).build(C)
    H['kunning_men'] = Hall('Kunning_Men', 0, Y['kunning_men'], 0.9, bw=[4.2, 5.4, 4.2], bd=[4.0, 4.0], ch=5.2, roof='xieshan', gallery='frontback',
                            gate=True, doors=1, dg=(2, 0.08), ove=1.6, plaque='kunning_men', beasts=5, glow=0.0).build(C)
    # ---------------- 欽安殿 (garden): 5 x 3 重檐盝顶 on platform with railings
    H['qinan'] = Hall('Qinan_Dian', 0, Y['qinan'], 1.6, bw=[4.2, 4.8, 5.6, 4.8, 4.2], bd=[4.2, 5.0, 4.2], ch=6.0, roof='luding', double=True,
                      gallery='around', dg=(2, 0.09), dg2=(2, 0.1), ove=1.8, ove2=2.1, plaque='qinan_dian', beasts=7, glow=0.3, top_t=0.72, finial=True).build(C)
    # ---------------- 文樓 / 武樓 (文昭閣 / 武成閣): two-storey look, 重檐歇山, facing the courtyard
    H['wenlou'] = Hall('Wen_Lou', 112, -205, 1.5, bw=[4.2, 4.6, 4.8, 5.2, 4.8, 4.6, 4.2], bd=[4.2, 4.6, 4.2], ch=7.2, roof='xieshan', rz=-math.pi / 2,
                       double=True, gallery='around', dg=(2, 0.09), dg2=(2, 0.1), ove=1.8, plaque='wenzhao_ge', beasts=7, glow=0.1).build(C)
    H['wulou'] = Hall('Wu_Lou', -112, -205, 1.5, bw=[4.2, 4.6, 4.8, 5.2, 4.8, 4.6, 4.2], bd=[4.2, 4.6, 4.2], ch=7.2, roof='xieshan', rz=math.pi / 2,
                      double=True, gallery='around', dg=(2, 0.09), dg2=(2, 0.1), ove=1.8, plaque='wucheng_ge', beasts=7, glow=0.1).build(C)
    # ---------------- 會極門 / 歸極門 (east/west gates of the 午門 courtyard)
    H['huiji_men'] = Hall('Huiji_Men', 86, -392, 1.2, bw=[4.4, 5.2, 4.4], bd=[4.4, 4.4], ch=5.6, roof='xieshan', rz=-math.pi / 2, gallery='frontback',
                          gate=True, doors=3, dg=(2, 0.09), ove=1.8, plaque='huiji_men', beasts=7, glow=0.0).build(C)
    H['guiji_men'] = Hall('Guiji_Men', -86, -392, 1.2, bw=[4.4, 5.2, 4.4], bd=[4.4, 4.4], ch=5.6, roof='xieshan', rz=math.pi / 2, gallery='frontback',
                          gate=True, doors=3, dg=(2, 0.09), ove=1.8, plaque='guiji_men', beasts=7, glow=0.0).build(C)
    # ---------------- 景運門 / 隆宗門 on the 乾清門 transverse courtyard
    H['jingyun_men'] = Hall('Jingyun_Men', 118, Y['qianqing_men'] - 4, 1.0, bw=[4.0, 5.0, 4.0], bd=[4.0, 4.0], ch=5.0, roof='xieshan', rz=-math.pi / 2,
                            gallery='frontback', gate=True, doors=1, dg=(2, 0.08), ove=1.5, plaque='jingyun_men', beasts=5, glow=0.0).build(C)
    H['longzong_men'] = Hall('Longzong_Men', -118, Y['qianqing_men'] - 4, 1.0, bw=[4.0, 5.0, 4.0], bd=[4.0, 4.0], ch=5.0, roof='xieshan', rz=math.pi / 2,
                             gallery='frontback', gate=True, doors=1, dg=(2, 0.08), ove=1.5, plaque='longzong_men', beasts=5, glow=0.0).build(C)
    # ---------------- 文華殿 / 武英殿 (single-eave 歇山 halls in walled compounds)
    H['wenhua'] = Hall('Wenhua_Dian', 222, -297, 1.6, bw=[4.4, 5.0, 6.0, 5.0, 4.4], bd=[4.4, 5.2, 4.4], ch=6.0, roof='xieshan', gallery='front',
                       dg=(2, 0.09), ove=1.8, plaque='wenhua_dian', beasts=7, glow=0.12).build(C)
    H['wuying'] = Hall('Wuying_Dian', -222, -297, 1.6, bw=[4.4, 5.0, 6.0, 5.0, 4.4], bd=[4.4, 5.2, 4.4], ch=6.0, roof='xieshan', gallery='front',
                       dg=(2, 0.09), ove=1.8, plaque='wuying_dian', beasts=7, glow=0.12).build(C)
    return H


def corridors(C):
    """廊庑: long single-eave galleries enclosing the main courtyards (open toward the courtyard)."""
    out = []

    def run(name, x, y0, y1, facing, depth=8.0, bay=4.2, z=0.0, tile='y', base=0.9):
        n = max(3, int(round(abs(y1 - y0) / bay)))
        bw = [abs(y1 - y0) / n] * n
        rz = -math.pi / 2 if facing == 'west' else math.pi / 2  # facing: direction of the open front (front = local -y)
        h = Hall(name, x, (y0 + y1) / 2, z, rz=rz, bw=bw, bd=[depth / 2, depth / 2], ch=4.4, roof='xuanshan', gallery='front', dg=None,
                 ove=1.3, doors=0, beasts=0, glow=0.05, tile=tile, paint='xuanzi', s0=0.36, slopes=(0.5, 0.6, 0.72), tm=(base, 1.0), steps='')
        return h.build(C)

    def runx(name, y, x0, x1, facing, depth=8.0, bay=4.2, z=0.0, base=0.9):
        n = max(3, int(round(abs(x1 - x0) / bay)))
        bw = [abs(x1 - x0) / n] * n
        rz = 0.0 if facing == 'south' else math.pi
        h = Hall(name, (x0 + x1) / 2, y, z, rz=rz, bw=bw, bd=[depth / 2, depth / 2], ch=4.4, roof='xuanshan', gallery='front', dg=None,
                 ove=1.3, doors=0, beasts=0, glow=0.05, paint='xuanzi', s0=0.36, slopes=(0.5, 0.6, 0.72), tm=(base, 1.0), steps='')
        return h.build(C)
    # the gallery court of the three great halls: east & west galleries from corner tower to corner
    # tower, broken by 文樓/武樓
    for sx, side in ((1, 'east'), (-1, 'west')):
        facing = 'west' if sx > 0 else 'east'
        out.append(run(f'Lang_HJ_{side}_s', sx * 116, -284.6, -222.6, facing))
        out.append(run(f'Lang_HJ_{side}_n', sx * 116, -187.4, 15.6, facing))
        # 午門 courtyard galleries
        out.append(run(f'Lang_WM_{side}_s', sx * 90, -466, -404, facing))
        out.append(run(f'Lang_WM_{side}_n', sx * 90, -380, -312, facing))
        # 乾清宮 courtyard galleries
        # (broken by 日精門 / 月華門, see ming.inner_court)
        out.append(run(f'Lang_QQ_{side}_s', sx * 66, 109.6, 118.6, facing, depth=7.0, bay=4.5))
        out.append(run(f'Lang_QQ_{side}', sx * 66, 133.4, Y['kunning_men'] - 8, facing, depth=7.0, bay=3.8))
    # gallery between 皇極門 flank gates and courtyard corners (south side of 皇極殿 courtyard, east/west of the gate)
    for sx in (1, -1):
        out.append(runx(f'Lang_HJM_{sx}', Y['huangji_men'] + 6, sx * 82, sx * 106.4, 'north'))
    return out


# ───────────────────────────────────────────────────────────── 三台
def santai(C):
    mb = MB()
    # 土-shaped plan (half, x>=0), CCW for the full polygon
    half = [(0, Y['santai_s']), (65, Y['santai_s']), (65, -60), (46, -60), (46, -24), (56, -24), (56, Y['santai_n']), (0, Y['santai_n'])]
    full = half[:-1] + [(-x, y) for (x, y) in reversed(half[1:-1])]
    full = [p for p in full]
    poly0 = np.array(full[:len(full)])
    # ensure CCW
    area = 0.5 * np.sum(poly0[:, 0] * np.roll(poly0[:, 1], -1) - np.roll(poly0[:, 0], -1) * poly0[:, 1])
    if area < 0:
        poly0 = poly0[::-1]
    th = 8.13 / 3
    run, rise = 0.34, 0.15
    L = max(1, int(round(th / rise))) * run          # horizontal run of one tier's flight (6.1 m)
    # stair groups (centre x, width, 御路 width, direction of descent).  A flight is longer than
    # the 4.2 m setback between tiers, so the flights cascade outward: each lands on a
    # projecting landing (平台) built in front of the tier below, as at the real 三台.
    groups = [(0.0, 15.0, 5.0, -1), (-31.0, 8.0, 0.0, -1), (31.0, 8.0, 0.0, -1), (0.0, 15.0, 6.0, 1)]
    gaps = []
    for (cx, wd, yl, dirn) in groups:
        ext = wd / 2 + 0.175                              # 垂带 centre line
        ys = Y['santai_s'] if dirn < 0 else Y['santai_n']
        gaps.append((cx - ext, cx + ext, ys - 40, ys + 14.5) if dirn < 0 else (cx - ext, cx + ext, ys - 14.5, ys + 40))
    from . import ming
    gaps += ming.rail_gaps()
    rails = []
    sb = MB()
    for k in range(3):
        poly = parts.offset_poly(poly0, -4.2 * k)
        z0 = th * k
        parts.poly_profile(mb, poly, parts.XUMI, z0, th, 4, scale_o=2.3, span=1.55)     # deep enough to draw shadow lines
        parts.poly_cap(mb, poly, z0 + th, 1)
        rp = parts.offset_poly(poly, -0.35)
        rails += parts.railing(f'Santai_rail_{k}', rp, z0 + th, C, spacing=1.55, gaps=gaps)
        parts.snow_lip(sb, poly, z0 + th, gaps=gaps, seed=k)
    rb = MB()
    for (cx, wd, yl, dirn) in groups:
        ys = Y['santai_s'] if dirn < 0 else Y['santai_n']
        edges = [ys - dirn * 4.2 * k for k in range(3)]
        ext = wd / 2 + 0.35
        ystart = edges[2]
        pts = [(edges[2] - dirn * 0.35, th * 3)]
        for k in (2, 1, 0):
            zt, zb = th * (k + 1), th * k
            yfoot = ystart + dirn * L
            # the way up to the great hall is swept, a lane on either side of the 御路; on the side flights the snow lies
            parts.flight(mb, sb, cx, ystart, zb, zt, wd, direction=dirn, run=run, rise=rise, yulu=yl, lane=1.75 if yl else None, mat=0, yulu_mat=3, riser_mat=2,
                         tread_mat=5)
            pts += [(ystart, zt), (yfoot, zb)] if k < 2 else [(yfoot, zb)]
            if k > 0:
                yland = yfoot + dirn * 2.6
                # landing on tier k-1: from its edge out to 2.6 m beyond the foot of this flight
                ya, yb = sorted((edges[k - 1] - dirn * 0.5, yland))
                lp = parts.rect(cx, (ya + yb) / 2, ext, (yb - ya) / 2)
                parts.poly_profile(mb, lp, parts.XUMI, th * (k - 1), th, 4, scale_o=1.2, span=1.55)
                parts.poly_cap(mb, lp, zb, 1)
                ystart = yland
        for sx in (-1, 1):
            parts.stair_rail(rb, cx + sx * (wd / 2 + 0.175), pts, snow_mat=1)
    rb.obj('Santai_stair_rails', [mats.mat('marble_rail'), mats.mat('snow')], C)
    sb.obj('Santai_snow', [mats.mat('snow')], C)
    ob = mb.obj('Santai', M_mat(['marble', 'pave', 'marble_riser', 'yulu', 'marble_base', 'marble_tread']), C)
    return ob


# ───────────────────────────────────────────────────────────── platforms for halls/gates
def hall_platforms(C, H):
    mb, sb = MB(), MB()
    st = dict(mat=0, yulu_mat=3, riser_mat=2, tread_mat=5)
    # 皇極門 须弥座 platform with stairs (3 south + 3 north)
    simple_platform(mb, 0, Y['huangji_men'], 36, 16.5, 3.44, 0, 1, base=4)
    parts.railing('HJM_rail', parts.offset_poly(parts.rect(0, Y['huangji_men'], 36, 16.5), -0.3), 3.44, C, spacing=1.5,
                  gaps=[(-6.675, 6.675, -400, 400), (-21.675, -15.325, -400, 400), (15.325, 21.675, -400, 400)])
    for d, ye in ((-1, Y['huangji_men'] - 16.5), (1, Y['huangji_men'] + 16.5)):
        parts.flight(mb, sb, 0, ye, 0, 3.44, 13, direction=d, yulu=4.0, run=0.34, lane=1.4, **st)
        for sx in (-1, 1):
            parts.flight(mb, sb, sx * 18.5, ye, 0, 3.44, 6, direction=d, run=0.34, **st)
    # flank gates
    for sx in (1, -1):
        simple_platform(mb, sx * 72, Y['huangji_men'], 10, 6.5, 1.5, 0, 1, base=4)
        for d in (-1, 1):
            parts.flight(mb, sb, sx * 72, Y['huangji_men'] + d * 6.5, 0, 1.5, 6, direction=d, **st)
    # 乾清門 platform + stairs + 丹陛 raised walkway to 乾清宮
    simple_platform(mb, 0, Y['qianqing_men'], 18, 9.5, 1.5, 0, 1, base=4)
    parts.railing('QQM_rail', parts.offset_poly(parts.rect(0, Y['qianqing_men'], 18, 9.5), -0.3), 1.5, C,
                  gaps=[(-6.175, 6.175, -400, Y['qianqing_men']), (-5.8, 5.8, Y['qianqing_men'], 400)])
    parts.flight(mb, sb, 0, Y['qianqing_men'] - 9.5, 0, 1.5, 12, direction=-1, yulu=3.5, lane=1.3, **st)
    # 后三宫 shared platform (乾清宮 / 交泰殿 / 坤寧宮 sit on one I-shaped platform in the Ming layout)
    poly = [(-32, 140), (32, 140), (32, 178), (12, 178), (12, 222), (30, 222), (30, 258), (-30, 258), (-30, 222), (-12, 222), (-12, 178), (-32, 178)]
    parts.poly_profile(mb, poly, parts.XUMI, 0, 2.9, 4, scale_o=1.6, span=_span(2.9))
    parts.poly_cap(mb, poly, 2.9, 1)
    parts.railing('HSG_rail', parts.offset_poly(np.array(poly, float), -0.3), 2.9, C, gaps=[(-5.8, 5.8, 100, 145), (-5.175, 5.175, 250, 300)])
    # 丹陛橋 from 乾清門 to the platform
    boxz(mb, -6, Y['qianqing_men'] + 9.5, 0, 6, 140, 1.5, mat=0)
    V = np.array([(-6, 128, 1.5), (6, 128, 1.5), (6, 140, 2.9), (-6, 140, 2.9)])
    mb.add(V, [(0, 1, 2, 3)], mat=1)
    parts.railing('Danbi_rail_w', [(-5.8, Y['qianqing_men'] + 10), (-5.8, 127)], 1.5, C, closed=False, chishou=False)
    parts.railing('Danbi_rail_e', [(5.8, Y['qianqing_men'] + 10), (5.8, 127)], 1.5, C, closed=False, chishou=False)
    parts.flight(mb, sb, 0, 258, 0, 2.9, 10, direction=1, lane=1.6, **st)
    # 坤寧門 platform
    simple_platform(mb, 0, Y['kunning_men'], 10, 6, 0.9, 0, 1, xumi=False)
    # 欽安殿 platform with railings
    simple_platform(mb, 0, Y['qinan'], 17, 11, 1.6, 0, 1, base=4)
    parts.railing('QA_rail', parts.offset_poly(parts.rect(0, Y['qinan'], 17, 11), -0.3), 1.6, C, gaps=[(-3.175, 3.175, 0, 330)])
    parts.flight(mb, sb, 0, Y['qinan'] - 11, 0, 1.6, 6, direction=-1, **st)
    # 文樓 / 武樓 platforms
    for sx in (1, -1):
        simple_platform(mb, sx * 112, -205, 10, 20, 1.5, 0, 1, base=4)
        simple_platform(mb, sx * 86, -392, 7, 9, 1.2, 0, 1, xumi=False)
        simple_platform(mb, sx * 118, Y['qianqing_men'] - 4, 6.5, 8, 1.0, 0, 1, xumi=False)
    # balustrades down the 垂带 of the main stairs, ending in 抱鼓石 drum stones
    rb = MB()

    def flight_rails(cx, wd, ye, z1, d, inset=0.3, run=0.32, rise=0.15):
        Lf = max(1, int(round(z1 / rise))) * run
        for sx in (-1, 1):
            parts.stair_rail(rb, cx + sx * (wd / 2 + 0.175), [(ye - d * inset, z1), (ye + d * Lf, 0.0)], snow_mat=1)
    for d, ye in ((-1, Y['huangji_men'] - 16.5), (1, Y['huangji_men'] + 16.5)):
        flight_rails(0, 13, ye, 3.44, d, run=0.34)
        for sx in (-1, 1):
            flight_rails(sx * 18.5, 6, ye, 3.44, d, run=0.34)
    flight_rails(0, 12, Y['qianqing_men'] - 9.5, 1.5, -1)
    flight_rails(0, 10, 258, 2.9, 1)
    flight_rails(0, 6, Y['qinan'] - 11, 1.6, -1)
    for sx in (-1, 1):            # 丹陛 ramp up to the 后三宫 platform
        parts.stair_rail(rb, sx * 5.8, [(127.0, 1.5), (140.3, 2.9)], drum=False, snow_mat=1, last_post=False)
    rb.obj('Platform_stair_rails', [mats.mat('marble_rail'), mats.mat('snow')], C)
    sb.obj('Platform_snow', [mats.mat('snow')], C)
    mb.obj('Platforms', M_mat(['marble', 'pave', 'marble_riser', 'yulu', 'marble_base', 'marble_tread']), C)


# ───────────────────────────────────────────────────────────── palace walls, gates, corner towers
def palace_wall(C):
    """紫禁城 wall: 9.9 m high, 8.6 m thick at the foot and 6.7 at the top, faced on both sides in
    grey city brick (only the gate platforms are plastered red); battlements toward the moat, a low
    tile-capped parapet toward the palace, a paved walk between."""
    mb = MB()
    hb, ht = 8.6 / 2, 6.66 / 2  # half thickness base/top
    X, Yw = WALL_X - hb, WALL_Y - hb                                         # centreline
    Xe, Ye = WALL_X - BASTION - 10.6, WALL_Y - BASTION - 10.6                # where the runs meet the corner bastions

    def seg(p0, p1, gaps):
        """A run of wall broken by gates: gaps in metres from its middle."""
        p0, p1 = np.array(p0, float), np.array(p1, float)
        L = np.linalg.norm(p1 - p0)
        u = (p1 - p0) / L
        s = 0
        for g0, g1 in sorted((g0 + L / 2, g1 + L / 2) for (g0, g1) in gaps) + [(L, L)]:
            if g0 - s > 1:
                _wall_piece(mb, p0 + u * s, p0 + u * g0, hb, ht)
            s = g1
    seg((-Xe, -Yw), (Xe, -Yw), [(-63, 63)])                                  # south: 午門 platform
    seg((X, -Ye), (X, Ye), [(-335 - 20, -335 + 20)])                         # east: 東華門
    seg((Xe, Yw), (-Xe, Yw), [(-22, 22)])                                    # north: 玄武門
    seg((-X, Ye), (-X, -Ye), [(335 - 20, 335 + 20)])                         # west: 西華門
    for sx in (-1, 1):
        for sy in (-1, 1):
            _bastion(mb, sx, sy, ht)
    mb.obj('Palace_Wall', M_mat(['city_brick', 'brick_gray', 'ridge_y', 'pave', 'snow_cap', 'stone_gray']), C)


def _wall_piece(mb, a, b, hb, ht, H=WALL_H):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    u = d / L
    n = np.array([u[1], -u[0]])
    # orientation: outward normal points away from the palace centre
    mid = (a + b) / 2
    if np.dot(n, mid) < 0:
        n = -n

    V = np.array([(*(a + n * hb), 0), (*(b + n * hb), 0), (*(b + n * ht), H), (*(a + n * ht), H),
                  (*(a - n * hb), 0), (*(b - n * hb), 0), (*(b - n * ht), H), (*(a - n * ht), H)], float)
    F = [(0, 1, 2, 3), (5, 4, 7, 6), (3, 2, 6, 7), (4, 0, 3, 7), (1, 5, 6, 2)]
    if np.cross(np.r_[u, 0], np.r_[n, 0])[2] > 0:
        F = [tuple(reversed(f)) for f in F]
    k0 = len(mb.V)
    for k, f in enumerate(F):
        mb.add(V, [f], UV=[((V[i][0] + V[i][1]) if k < 2 else V[i][0], V[i][2] if k != 2 else V[i][1]) for i in f], mat=3 if k == 2 else 0)
    # dressed stone footing, and two courses stepping out under the parapets (拔檐) for a shadow line
    for sg in (1, -1):
        _edge_box(mb, a, u, n, 0, L, sg * (hb - 0.4), sg * (hb + 0.12), 0.0, 0.42, 5)
        _edge_box(mb, a, u, n, 0, L, sg * (hb - 0.4), sg * (hb + 0.02), 0.42, 0.84, 5)
        _edge_box(mb, a, u, n, 0, L, sg * (ht - 0.5), sg * (ht + 0.16), H - 0.26, H - 0.13, 0)
        _edge_box(mb, a, u, n, 0, L, sg * (ht - 0.5), sg * (ht + 0.28), H - 0.13, H, 0)
    r = rng(int(abs(a[0]) + 3 * abs(a[1])))
    _battlement(mb, a + n * ht, b + n * ht, n, H, r)
    _low_parapet(mb, a - n * ht, b - n * ht, -n, H)
    parts.from_top(mb, k0, 0, H)


def _edge_box(mb, a, u, n, s0, s1, d0, d1, z0, z1, mat):
    """Box from s0..s1 metres along an edge and d0..d1 metres outward from it (edges run with the axes)."""
    p, q = a + u * s0 + n * d0, a + u * s1 + n * d1
    boxz(mb, min(p[0], q[0]), min(p[1], q[1]), z0, max(p[0], q[0]), max(p[1], q[1]), z1, mat=mat)


def _battlement(mb, a, b, n, H, r):
    """垛口 along the outer edge a-b: a breast wall and merlons, each with a brick cap and a loaf of
    tonight's snow; snow lies in the gaps between them too."""
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    _edge_box(mb, a, u, n, 0, L, -0.62, 0.0, H, H + 0.95, 0)
    k = max(1, int(L / 2.05))
    p_ = L / k
    for i in range(k):
        s0, s1 = (i + 0.14) * p_, (i + 0.86) * p_
        _edge_box(mb, a, u, n, s0, s1, -0.62, 0.0, H + 0.95, H + 1.82, 0)
        _edge_box(mb, a, u, n, s0 - 0.04, s1 + 0.04, -0.68, 0.06, H + 1.82, H + 1.92, 1)
        t = r.uniform(0.07, 0.15)
        _snow_loaf(mb, a, u, n, s0, s1, -0.64, 0.02, H + 1.92, t, 4)
        _snow_loaf(mb, a, u, n, s1 + 0.02, s1 + 0.28 * p_ - 0.02, -0.58, -0.04, H + 0.95, t * r.uniform(0.6, 1.2), 4)


def _low_parapet(mb, a, b, n, H):
    """宇牆 along the inner edge a-b: a low brick wall roofed with yellow tile, snow along it."""
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    _edge_box(mb, a, u, n, 0, L, -0.5, 0.0, H, H + 0.95, 0)
    ph, zc = 0.45, H + 0.95
    _edge_box(mb, a, u, n, 0, L, -0.68, 0.18, zc, zc + 0.09, 2)
    c0, c1 = a - n * 0.25, b - n * 0.25
    V = np.array([(*(c0 + n * ph), zc + 0.09), (*(c1 + n * ph), zc + 0.09), (*(c1 - n * ph), zc + 0.09), (*(c0 - n * ph), zc + 0.09),
                  (*c0, zc + 0.36), (*c1, zc + 0.36)], float)
    F = [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5)]
    if np.cross(V[1] - V[0], V[5] - V[0])[2] < 0:
        F = [tuple(reversed(f)) for f in F]
    mb.add(V, F, mat=2)
    _snow_loaf(mb, a, u, n, 0.0, L, -0.58, 0.08, zc + 0.2, 0.26, 4, step=2.4)


BASTION = 10.9          # the corner towers stand this far in from the outer faces of the wall


def _bastion(mb, sx, sy, ht, H=WALL_H):
    """The square brick 城台 under a corner tower, a little proud of the two walls that meet there."""
    cx, cy = sx * (WALL_X - BASTION), sy * (WALL_Y - BASTION)
    h1, h0 = 10.65, 11.6                                     # half side at the top, at the foot
    k0 = len(mb.V)
    V = np.array([(cx + ax * h, cy + ay * h, z) for (h, z) in ((h0, 0.0), (h1, H)) for (ax, ay) in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)
    for (i, j) in ((0, 1), (1, 2), (2, 3), (3, 0)):
        f = (i, j, 4 + j, 4 + i)
        mb.add(V, [f], UV=[(V[q][0] if i in (0, 2) else V[q][1], V[q][2]) for q in f], mat=0)
    mb.add(V, [(4, 5, 6, 7)], mat=3)
    for (z0, z1, o) in ((0.0, 0.42, h0 + 0.12), (0.42, 0.84, h0 + 0.02)):
        boxz(mb, cx - o, cy - o, z0, cx + o, cy + o, z1, mat=5)
    for (z0, z1, o) in ((H - 0.26, H - 0.13, h1 + 0.16), (H - 0.13, H - 0.004, h1 + 0.28)):
        boxz(mb, cx - o, cy - o, z0, cx + o, cy + o, z1, mat=0)
    r = rng(5 + sx + 3 * sy)
    P = lambda ax, ay: np.array([cx + sx * ax * h1, cy + sy * ay * h1])                                # noqa: E731
    _battlement(mb, P(1, -1), P(1, 1), np.array([sx, 0.0]), H, r)
    _battlement(mb, P(-1, 1), P(1, 1), np.array([0.0, sy]), H, r)
    # inner edges, open where the walks along the two walls come in
    wx, wy = abs(cx) + h1 - (WALL_X - 4.3 - ht), abs(cy) + h1 - (WALL_Y - 4.3 - ht)                    # to the walks' inner edges
    _low_parapet(mb, P(-1, -1), P(-1, 1 - (wy + 0.3) / h1), np.array([-sx, 0.0]), H)
    _low_parapet(mb, P(-1, -1), P(1 - (wx + 0.3) / h1, -1), np.array([0.0, -sy]), H)
    parts.from_top(mb, k0, 0, H)


def _snow_loaf(mb, a, u, n, s0, s1, d0, d1, z, t, mat, step=0.6):
    """A rounded loaf of snow t thick on a flat top: s0..s1 metres along, d0..d1 metres across."""
    k = max(2, int((s1 - s0) / step) + 1)
    s = np.linspace(s0, s1, k)
    prof = [(0.02, -0.01), (0.1, 0.62), (0.3, 0.95), (0.55, 1.0), (0.8, 0.86), (0.98, -0.01)]
    m = len(prof)
    V = []
    for i, si in enumerate(s):
        e = 0.55 if i in (0, k - 1) else 1.0
        w = 1.0 + 0.14 * math.sin(si * 1.7 + d0) + 0.1 * math.sin(si * 0.61 + 2.0)
        c = a + u * si
        for (f, h) in prof:
            q = c + n * (d0 + (d1 - d0) * f)
            V.append((q[0], q[1], z + t * h * e * w))
    V = np.array(V, float)
    F = [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(k - 1) for j in range(m - 1)]
    F += [tuple(range(m)), tuple((k - 1) * m + j for j in range(m - 1, -1, -1))]
    if np.cross(V[F[2][1]] - V[F[2][0]], V[F[2][3]] - V[F[2][0]])[2] < 0:
        F = [tuple(reversed(f)) for f in F]
    mb.add(V, F, mat=mat, smooth=True)


def gate_tower(C, name, x, y, rz, plat, tower, arches, plaque=None, plat_mat='wall_red', parapet=True, door_at=0.5, balcony=True):
    """Platform with arched tunnels + tower hall on top. plat=(hx,hy,h).  balcony: a marble railing round the foot of the tower."""
    hx, hy, h = plat
    mb = MB()
    M = T(x, y, 0, rz)
    parts.gate_platform(mb, hx, hy, h, arches, 0, 1, 2, batter=0.03 * h, M=M, parapet=parapet, mat_cap=3, door_at=door_at, mat_door=4,
                        mat_base=5, mat_snow=6, mat_vault=7)
    mb.obj(name + '_platform', M_mat([plat_mat, 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow', 'brick_vault']), C)
    t = dict(tower)
    t.setdefault('plaque', plaque)
    hh = Hall(name + '_tower', x, y, h + 0.5, rz=rz, **t).build(C)
    # tower base platform (low)
    mb2 = MB()
    xs, ys = hh.xs, hh.ys
    simple_platform(mb2, 0, 0, xs[-1] + 1.6, ys[-1] + 1.6, 0.5, 0, 1, xumi=False)
    ob = mb2.obj(name + '_tplat', M_mat(['marble', 'pave']), C)
    ob.matrix_world = T(x, y, h, rz)
    if balcony:
        parts.railing(name + '_balc', parts.offset_poly(parts.rect(0, 0, xs[-1] + 1.4, ys[-1] + 1.4), 0), h + 0.5, C, M=T(x, y, 0, rz), scale=0.9, snow=False,
                      chishou=False, gaps=[(-4, 4, -100, -ys[-1] - 0.5)])
    return hh


def wumen(C):
    """午門: U-shaped 墩台 12 m; main tower 9x5 重檐庑殿; four 阙亭 重檐攒尖; 雁翅樓 along the arms."""
    mb = MB()
    h = 12.0
    yc = -489.0
    # central block x ±63, y -506.5..-471.5 with three arches
    # 外方内圓: square-headed on the south face, arched behind the doors
    parts.gate_platform(mb, 63, 17.5, h, [(0, 6.0, 7.0), (-13, 5.0, 6.0), (13, 5.0, 6.0)], 0, 1, 2, batter=0.35, M=T(0, yc, 0), parapet=True, mat_cap=3,
                        square_front=True, door_at=0.22, mat_door=4, mat_base=5, mat_snow=6, mat_vault=7)
    # arms: in the inner face of each, close to the corner, the 左掖門 and the 右掖門, by which the court went in and out (their
    # passages turn north inside the platform; "three openings are seen, there are five")
    for sx in (-1, 1):
        parts.gate_platform(mb, 35, 12.5, h, [(-sx * 28.6, 4.6, 5.2)], 0, 1, 2, batter=0.35, M=T(sx * 50.5, -541.5, 0, -sx * math.pi / 2), parapet=True, mat_cap=3,
                            square_front=True, door_at=0.03, mat_door=4, mat_base=5, mat_snow=6, blind=True, mat_vault=7)
    mb.obj('Wumen_platform', M_mat(['wall_red', 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow', 'brick_vault']), C)
    hh = Hall('Wumen_tower', 0, yc, h + 0.5, bw=[5.2, 5.8, 6.4, 6.8, 7.6, 6.8, 6.4, 5.8, 5.2], bd=[4.4, 5.2, 5.6, 5.2, 4.4], ch=7.2, roof='wudian',
              double=True, gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.7, plaque='wu_men', beasts=9, push=1.4, glow=0.06,
              doors=5, slopes=(0.5, 0.65, 0.8, 0.95, 1.1)).build(C)
    mb2 = MB()
    simple_platform(mb2, 0, yc, 31, 14.5, 0.5, 0, 1, xumi=False)
    for sx in (-1, 1):
        for yy in (-516.0, -566.0):
            Hall(f'Wumen_que_{sx}_{int(-yy)}', sx * 50.5, yy, h + 0.5, bw=[3.6, 4.0, 3.6], bd=[3.6, 4.0, 3.6], ch=5.6, roof='zanjian', double=True,
                 gallery='around', dg=(2, 0.08), dg2=(2, 0.09), ove=1.6, finial=True, beasts=7, glow=0.1).build(C)
            simple_platform(mb2, sx * 50.5, yy, 7.5, 7.5, 0.5, 0, 1, xumi=False)
        # 雁翅樓 along the arm between the 阙亭 (13 bays, 单檐庑殿 hip, facing inward)
        Hall(f'Wumen_yanchi_{sx}', sx * 50.5, -541.0, h + 0.5, rz=(-math.pi / 2 if sx > 0 else math.pi / 2), bw=[2.9] * 13, bd=[3.6, 3.6, 3.6],
             ch=4.8, roof='wudian', gallery='front', dg=(2, 0.07), ove=1.4, beasts=5, glow=0.1, doors=13, push=0.5).build(C)
        simple_platform(mb2, sx * 50.5, -541.0, 7.0, 20.0, 0.5, 0, 1, xumi=False)
        # connecting galleries from the main tower to the north 阙亭
        Hall(f'Wumen_link_{sx}', sx * 39.0, -502.0, h + 0.5, bw=[2.6] * 6, bd=[3.2, 3.2], ch=4.4, roof='xuanshan', gallery='frontback', dg=None,
             ove=1.2, beasts=0, glow=0.04, doors=0, paint='xuanzi').build(C)
    mb2.obj('Wumen_tplats', M_mat(['marble', 'pave']), C)
    return hh


def corner_tower(C, x, y, rz):
    """角樓: cross-ridged three-eave tower on the wall corner (simplified composition)."""
    z = WALL_H
    nm = f'Jiaolou_{int(np.sign(x))}_{int(np.sign(y))}'
    core = Hall(nm + '_core', x, y, z, rz=rz, bw=[3.2, 4.6, 3.2], bd=[3.2, 4.6, 3.2], ch=4.6, roof='xieshan', double=True, gallery='around',
                dg=(2, 0.07), dg2=(2, 0.08), ove=1.4, beasts=7, glow=0.0, doors=3).build(C)
    # cross ridge: a second 歇山 roof rotated 90° at the same height
    r = core.info['roof']
    rb = MB()
    r2 = roofm.Roof('xieshan', r.A, r.B, r.z0, r.ove, scale=r.sc, beasts=7)
    r2.at(T(x, y, z, rz + math.pi / 2)).build(rb, M=None)
    ob = rb.obj(nm + '_cross', roofm.roof_mats('y'), C)
    ob.matrix_world = T(x, y, z, rz + math.pi / 2)
    # four 抱厦 porches facing outward/sideways
    for k in range(4):
        a = rz + k * math.pi / 2
        dx, dy = -math.sin(a) * 8.2, -math.cos(a) * 8.2
        Hall(f'{nm}_baosha{k}', x + dx * 0.0 + math.sin(a) * 0 + (dx), y + dy, z, rz=a + 0.0, bw=[2.6, 3.8, 2.6], bd=[2.8], ch=3.8,
             roof='xieshan', gallery='none', dg=(2, 0.06), ove=1.2, beasts=5, glow=0.0, doors=1).build(C)
    # a pair of lanterns under each porch eave: the corner towers stay findable from afar at night
    LP = []
    for k in range(4):
        a = rz + k * math.pi / 2
        ux, uy = -math.sin(a), -math.cos(a)
        sx_, sy_ = math.cos(a), -math.sin(a)
        for sd in (-1, 1):
            LP.append((x + ux * 9.9 + sx_ * sd * 2.0, y + uy * 9.9 + sy_ * sd * 2.0, z + 4.1))
    dressing.hang(nm + '_lan', np.array(LP), C, 'gongdeng', 'red', 0.8, seed=61, power=30.0)
    return core


# ───────────────────────────────────────────────────────────── inner Golden Water River + bridges
def _inner_river():
    """Centreline and width of the 內金水河 before the 皇極門, bowed toward the south."""
    xs = np.linspace(-92, 92, 60)
    return xs, -340 - 30 * (1 - (xs / 92) ** 2), 12.0


def _culvert(mb, x, y0, y1, bed, face, mat=0, dark=2):
    """The end of a cut channel at x: a stone wall with a low arched mouth, barred, where the river goes underground."""
    V = np.array([(x, y0, bed), (x, y1, bed), (x, y1, 0.0), (x, y0, 0.0)], float)
    parts._quad(mb, V, (face, 0, 0), mat)
    c, w = (y0 + y1) / 2, 0.3 * (y1 - y0)
    a = np.linspace(0, math.pi, 13)
    P = [(x + face * 0.03, c - w * math.cos(t), bed + 0.75 + min(w, -bed - 1.1) * math.sin(t)) for t in a]
    P = [(x + face * 0.03, c - w, bed)] + P + [(x + face * 0.03, c + w, bed)]
    mb.add(P, [tuple(range(len(P)))[::(-1 if face > 0 else 1)]], mat=dark)


def jinshui_inner(C):
    mb = MB()
    xs, yc, w = _inner_river()
    depth = 3.2
    # channel: walls + ice
    L = np.stack([xs, yc + w / 2], 1)
    R = np.stack([xs, yc - w / 2], 1)
    for side, line in ((1, L), (-1, R)):
        for a, b in zip(line[:-1], line[1:]):
            parts.beam(mb, a, b, -depth, -0.32, 0.6, 5)
            parts.beam(mb, a, b, -0.32, 0.0, 0.72, 0)           # (a marble edge under the balustrade)
    # ice surface
    V = []
    for (x, y) in zip(xs, yc):
        V += [(x, y - w / 2 + 0.3, -depth + 0.6), (x, y + w / 2 - 0.3, -depth + 0.6)]
    V = np.array(V)
    n = len(xs)
    F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n - 1)]
    mb.add(V, F, UV=[(V[j][0], 1.0 if j % 2 else -1.0) for f in F for j in f], mat=1)
    # marble railings along both banks with gaps at bridges
    # five bridges: the emperor's in the middle is the widest, the longest and the highest, and they grow less to either side
    bridges = [0.0, -12.6, 12.6, -23.6, 23.6]
    bw = [8.2, 5.6, 5.6, 4.6, 4.6]
    size = [(w + 9.5, 2.5), (w + 6.5, 1.8), (w + 6.5, 1.8), (w + 4.5, 1.35), (w + 4.5, 1.35)]           # (length, rise)
    gaps = [(bx - wd / 2 - 0.6, bx + wd / 2 + 0.6, -500, -200) for bx, wd in zip(bridges, bw)]
    for side in (1, -1):
        pts = [(x, y + side * (w / 2 + 0.3)) for x, y in zip(xs[::3], yc[::3])]
        parts.railing(f'JS_rail_{side}', pts, 0.0, C, closed=False, chishou=False, gaps=gaps, scale=0.85)
    # arched bridges
    for bx, wd, (span, rise) in zip(bridges, bw, size):
        y0 = -340 - 30 * (1 - (bx / 92) ** 2)
        _bridge(mb, C, bx, y0, wd, span, rise, f'JSB_{int(bx)}', -depth + 0.6, [(0.0, 7.0, -depth + 0.7)], way=6.0 if bx == 0 else 0.0)
    for sx in (-1, 1):
        _culvert(mb, sx * 92.0, yc[0] - w / 2, yc[0] + w / 2, -depth + 0.6, -sx)
    mb.obj('Jinshui_inner', M_mat(['marble', 'stream_ice', 'black', 'imperial_path', 'marble', 'stream_stone']), C)


def _bridge(mb, C, x, y, wd, span, rise, name, bed, arches, way=0.0):
    """Marble bridge along y: a humped deck carried over the river on one arch or three, [(offset, width, springing z)], its
    balustrades rising and falling with it.  way: width of the swept imperial way laid over the deck (material 3)."""
    from .core import grid
    half = span / 2

    def deck(q):
        return rise * np.cos(np.clip(np.abs(q) / half, 0, 1) * math.pi / 2) ** 0.8
    ys = [np.linspace(-half, half, 19)] + [c - w / 2 * np.cos(np.linspace(0, math.pi, 17)) for (c, w, _) in arches]
    ys = np.unique(np.round(np.concatenate(ys), 4))

    def low(q, m):
        """Underside at q, for the strip whose middle is m."""
        for (c, w, sp) in arches:
            if abs(m - c) < w / 2:
                return sp + math.sqrt(max(0.0, (w / 2) ** 2 - (q - c) ** 2))
        return bed
    for sx in (-1, 1):
        X = x + sx * wd / 2
        for a, b in zip(ys[:-1], ys[1:]):
            m = (a + b) / 2
            parts._quad(mb, [(X, y + a, low(a, m)), (X, y + b, low(b, m)), (X, y + b, float(deck(b))), (X, y + a, float(deck(a)))], (sx, 0, 0), 0)
        for (c, w, sp) in arches:                               # voussoirs standing a little proud
            t = np.linspace(0, math.pi, 17)
            R = np.array([[(X + sx * 0.05, y + c - r_ * math.cos(q), sp + r_ * math.sin(q)) for r_ in (w / 2 - 0.02, w / 2 + 0.34)] for q in t])
            grid(mb, R, mat=0, flip=(sx > 0))
            for r_, fl in ((1, sx > 0), (0, sx < 0)):
                E = np.stack([R[:, r_], R[:, r_] - np.array([sx * 0.08, 0, 0])], 1)
                grid(mb, E, mat=0, flip=fl)
    for (c, w, sp) in arches:                                   # vault, and the piers it springs from
        t = np.linspace(0, math.pi, 17)
        P = np.array([[(x + sx * wd / 2, y + c - w / 2 * math.cos(q), sp + w / 2 * math.sin(q)) for sx in (-1, 1)] for q in t])
        grid(mb, P, mat=0, smooth=True)
        for e in (-1, 1):
            parts._quad(mb, [(x - wd / 2, y + c + e * w / 2, bed), (x + wd / 2, y + c + e * w / 2, bed), (x + wd / 2, y + c + e * w / 2, sp), (x - wd / 2, y + c + e * w / 2, sp)],
                        (0, -e, 0), 0)
    yd = np.linspace(-half, half, 19)
    grid(mb, np.array([[(x - wd / 2, y + q, float(deck(q))), (x + wd / 2, y + q, float(deck(q)))] for q in yd]), mat=0, smooth=True)
    if way > 0:
        G = np.array([[(x - way / 2, y + q, float(deck(q)) + 0.03), (x + way / 2, y + q, float(deck(q)) + 0.03)] for q in yd])
        mb.add(G.reshape(-1, 3), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(yd) - 1)], UV=[(G.reshape(-1, 3)[k][0], G.reshape(-1, 3)[k][1])
               for i in range(len(yd) - 1) for k in (2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)], mat=3)
    rb = MB()
    for sx in (-1, 1):
        q = np.linspace(-half, half, 9)
        parts.stair_rail(rb, x + sx * (wd / 2 - 0.17), [(y + v, float(deck(v))) for v in q], s=0.85, first_post=True, snow_mat=1)
    rb.obj(f'{name}_rail', M_mat(['marble', 'snow_cap']), C)


# ───────────────────────────────────────────────────────────── southern approach
def south_axis(C):
    H = {}
    # 端門: like 承天門 (9 x 5, 重檐歇山) on a 12 m red platform with 5 arches
    H['duan'] = gate_tower(C, 'Duan_Men', 0, Y['duan'], 0.0, (60, 15, 12.0),
                           dict(bw=[4.6, 5.4, 5.8, 6.2, 8.0, 6.2, 5.8, 5.4, 4.6], bd=[4.4, 5.2, 5.6, 5.2, 4.4], ch=6.8, roof='xieshan', double=True,
                                gallery='around', dg=(2, 0.1), dg2=(3, 0.11), ove=2.0, ove2=2.5, beasts=9, glow=0.1, doors=5),
                           [(0, 6.0, 7.0), (-14, 5.0, 6.0), (14, 5.0, 6.0), (-27, 4.2, 5.0), (27, 4.2, 5.0)], plaque='duan_men', door_at=0.25)
    # 承天門 as rebuilt in 1465, after the fire of 1457 (it burnt again in 1644; what stands is the 天安門 of 1651):
    # 面闊九間、進深五間, 重檐歇山, on a 13 m platform with 5 arches
    H['chengtian'] = gate_tower(C, 'Chengtian_Men', 0, Y['chengtian'], 0.0, (60, 20, 13.0),
                                dict(bw=[4.8, 5.8, 6.2, 6.4, 8.5, 6.4, 6.2, 5.8, 4.8], bd=[4.8, 5.4, 5.8, 5.4, 4.8], ch=7.0, roof='xieshan',
                                     double=True, gallery='around', dg=(2, 0.1), dg2=(3, 0.11), ove=2.1, ove2=2.6, beasts=9, glow=0.12, doors=5),
                                [(0, 6.5, 7.5), (-14, 5.5, 6.5), (14, 5.5, 6.5), (-27, 4.5, 5.5), (27, 4.5, 5.5)], plaque='chengtian_men', door_at=0.2)
    # 大明門: single-storey three-arch gate, 单檐歇山 (brick, red)
    mb = MB()
    parts.gate_platform(mb, 20, 9, 9.0, [(0, 5.0, 4.6), (-11, 4.2, 4.0), (11, 4.2, 4.0)], 0, 1, 2, batter=0.2, M=T(0, Y['daming'], 0),
                        parapet=False, door_at=0.3, mat_door=3, mat_base=4, mat_vault=5)
    mb.obj('Daming_body', M_mat(['wall_red', 'brick_gray', 'pave', 'gate_door', 'marble', 'brick_vault']), C)
    rb = MB()
    roofm.Roof('xieshan', 23.0, 12.0, 9.4, 2.0, scale=0.9, beasts=7).build(rb, M=T(0, Y['daming'], 0))
    rb.obj('Daming_roof', roofm.roof_mats('y'), C)
    mbp = MB()
    # plaque board on 大明門
    from .hall import body_mats
    V = np.array([(-1.6, Y['daming'] - 9.24, 5.9), (1.6, Y['daming'] - 9.24, 5.9), (1.6, Y['daming'] - 9.5, 8.6), (-1.6, Y['daming'] - 9.5, 8.6)])
    mbp.add(V, [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=0)
    mbp.obj('Daming_plaque', [mats.plaque_mat('daming_men')], C)
    # 長安左門 / 長安右門 at the ends of the T crossbar
    for sx, nm in ((1, 'Changan_Zuo'), (-1, 'Changan_You')):
        mb = MB()
        parts.gate_platform(mb, 16, 7, 8.0, [(0, 4.6, 4.2), (-9, 3.8, 3.6), (9, 3.8, 3.6)], 0, 1, 2, batter=0.2, M=T(sx * 232, Y['tianjie'], math.pi / 2),
                            parapet=False, door_at=0.5, mat_door=3, mat_base=4, mat_vault=5)
        mb.obj(nm + '_body', M_mat(['wall_red', 'brick_gray', 'pave', 'gate_door', 'marble', 'brick_vault']), C)
        rb = MB()
        roofm.Roof('xieshan', 18.5, 9.5, 8.4, 1.8, scale=0.8, beasts=5).build(rb, M=T(sx * 232, Y['tianjie'], 0, math.pi / 2))
        rb.obj(nm + '_roof', roofm.roof_mats('y'), C)
    # 千步廊: two long galleries flanking the imperial way
    for sx in (1, -1):
        n = 72
        L = Y['qianbu1'] - Y['qianbu0']
        H[f'qianbu_{sx}'] = Hall(f'Qianbulang_{sx}', sx * 42, (Y['qianbu0'] + Y['qianbu1']) / 2, 0.0, rz=(-math.pi / 2 if sx > 0 else math.pi / 2),
                                 bw=[L / n] * n, bd=[3.4, 3.4], ch=4.0, roof='xuanshan', gallery='front', dg=None, ove=1.2, doors=0, beasts=0, tm=(0.6, 0.8), steps='',
                                 glow=0.03, paint='xuanzi', s0=0.36, slopes=(0.5, 0.6, 0.7), lod=1).build(C)
    # T-square red walls
    mb = MB()
    # (the river and its seven bridges lie inside the crossbar, which reaches north to the wall of the imperial city, in which
    # the 承天門 itself stands; the 長安左門 and 長安右門 close its two ends)
    for sx in (-1, 1):
        wall_loop(mb, [(sx * 52, Y['daming'] + 9), (sx * 52, Y['tianjie'] - 22), (sx * 232, Y['tianjie'] - 22), (sx * 232, Y['tianjie'] - 15.8)], h=6.0, closed=False)
        wall_loop(mb, [(sx * 232, Y['tianjie'] + 15.8), (sx * 232, Y['chengtian']), (sx * 59.5, Y['chengtian'])], h=6.0, closed=False)
    # 端門 courtyard walls and 午門 approach (朝房 galleries along both sides)
    wall_loop(mb, [(-60, Y['chengtian'] + 20), (-60, Y['duan'] - 15)], h=7.0, closed=False)
    wall_loop(mb, [(60, Y['chengtian'] + 20), (60, Y['duan'] - 15)], h=7.0, closed=False)
    for sx in (-1, 1):                              # broken by 闕左門 / 闕右門 (ming.que_gates)
        wall_loop(mb, [(sx * 60, Y['duan'] + 15), (sx * 60, -597.6)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 60, -582.4), (sx * 60, -578)], h=7.0, closed=False)
    mb.obj('South_walls', wall_mats(), C)
    for sx in (1, -1):
        H[f'chaofang_{sx}'] = Hall(f'Chaofang_{sx}', sx * 54, (Y['duan'] + 15 - 599) / 2, 0.0, rz=(-math.pi / 2 if sx > 0 else math.pi / 2),
                                   bw=[3.6] * 69, bd=[3.0, 3.0], ch=3.8, roof='xuanshan', gallery='front', dg=None, ove=1.1, doors=0, beasts=0, tm=(0.5, 0.8), steps='',
                                   glow=0.05, paint='xuanzi', s0=0.36, slopes=(0.5, 0.6, 0.7), tile='y', lod=1).build(C)
    # outer Golden Water River with 5 + 2 bridges and 華表 / lions
    mb = MB()
    xs = np.linspace(-232, 232, 80)
    yc = np.full_like(xs, Y['wai_jinshui'])
    w = 14.0
    for side in (1, -1):
        for a, b in zip(xs[:-1], xs[1:]):
            parts.beam(mb, (a, Y['wai_jinshui'] + side * w / 2), (b, Y['wai_jinshui'] + side * w / 2), -3.0, -0.32, 0.6, 5)
            parts.beam(mb, (a, Y['wai_jinshui'] + side * w / 2), (b, Y['wai_jinshui'] + side * w / 2), -0.32, 0.0, 0.72, 0)
    V = [(x, Y['wai_jinshui'] + e * (w / 2 - 0.3), -2.4) for x in xs for e in (-1, 1)]
    F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(xs) - 1)]
    mb.add(V, F, UV=[(V[j][0], 1.0 if j % 2 else -1.0) for f in F for j in f], mat=1)
    # seven bridges: the emperor's in the middle, two and two for the court either side of it, and one farther out on
    # either hand for the offices
    bxs = [0, -11.6, 11.6, -22, 22, -74, 74]
    bws = [8.6, 6.0, 6.0, 5.0, 5.0, 5.0, 5.0]
    size = [(w + 9.5, 2.5), (w + 7, 2.0), (w + 7, 2.0), (w + 5, 1.6), (w + 5, 1.6), (w + 4, 1.4), (w + 4, 1.4)]
    for bx, bw_, (span, rise) in zip(bxs, bws, size):
        _bridge(mb, C, bx, Y['wai_jinshui'], bw_, span, rise, f'WJB_{int(bx)}', -2.4, [(0.0, 5.0, -1.7), (-4.9, 3.6, -1.6), (4.9, 3.6, -1.6)], way=6.4 if bx == 0 else 0.0)
    for sx in (-1, 1):
        _culvert(mb, sx * 232.0, Y['wai_jinshui'] - w / 2, Y['wai_jinshui'] + w / 2, -2.4, -sx)
    gaps = [(bx - wd / 2 - 0.6, bx + wd / 2 + 0.6, -5000, 5000) for bx, wd in zip(bxs, bws)]
    for side in (1, -1):
        parts.railing(f'WJ_rail_{side}', [(-232, Y['wai_jinshui'] + side * (w / 2 + 0.3)), (232, Y['wai_jinshui'] + side * (w / 2 + 0.3))], 0.0, C,
                      closed=False, chishou=False, gaps=gaps, scale=0.85)
    mb.obj('Jinshui_outer', M_mat(['marble', 'stream_ice', 'black', 'imperial_path', 'marble', 'stream_stone']), C)
    dressing.objects('Huabiao_S', 'huabiao', [(-34, Y['chengtian'] - 62, 0), (34, Y['chengtian'] - 62, 0)], 0.0, C)
    dressing.objects('Huabiao_N', 'huabiao', [(-34, Y['chengtian'] + 40, 0), (34, Y['chengtian'] + 40, 0)], math.pi, C)
    sculpt.lions('Lions_CT', 'stone_lion', 16.0, Y['chengtian'] - 52, C)
    return H


# ───────────────────────────────────────────────────────────── 正陽門 and the city's wall
# As surveyed: the south wall of the inner city 11.6 m high, 19.5 m thick at its foot and 15.5 m at the top; its merlons 1.9 m high and 1.5 m wide,
# half a metre and more between them; a bastion (墩臺) every hundred and some metres.  The 甕城 of the 正陽門: 108 m from north to south, 85 m across,
# square where it meets the wall, its two outer corners rounded; in either flank a gate under a small tower (閘樓: one eave, grey tile with a green
# glazed border, two rows of six arrow windows) - the common people's way, the great arch under the 箭樓 being the emperor's.  Within, against the
# wall, the chapels of 關帝 (west) and 觀音 (east).
CITY_WALL = dict(H=11.6, hb=9.75, ht=7.75)
WARD = dict(X=36.5, H=11.4, hb=7.5, ht=6.0, r=8.0, L=108.0)
WARD_GATE = Y['zhengyang'] - 16.0 - 41.0                  # where its two side gates stand
FRONT_ARROW = Y['zhengyang'] - 16.0 - WARD['L'] + 14.0    # the middle of the 箭樓


def _beside(P, d):
    """The polyline P (k, 2) moved d metres to its own right, corners mitred."""
    P = np.asarray(P, float)
    u = np.diff(P, axis=0)
    u /= np.linalg.norm(u, axis=1)[:, None]
    n = np.c_[u[:, 1], -u[:, 0]]
    m = np.vstack([n[:1], (n[:-1] + n[1:]) / 2, n[-1:]])
    return P + m / (m ** 2).sum(1)[:, None] * d


def _along_edge(mb, a, b, n):
    """(length, direction, bar): bar(s0, s1, d0, d1, z0, z1, mat) lays a block s0..s1 metres along the edge a-b (it may run any way) and d0..d1
    metres out over it, n being outward."""
    a, b, n = np.asarray(a, float), np.asarray(b, float), np.asarray(n, float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    g = 1.0 if u[0] * n[1] - u[1] * n[0] > 0 else -1.0
    M = T(a[0], a[1], 0.0, math.atan2(u[1], u[0]))

    def bar(s0, s1, d0, d1, z0, z1, m=0):
        boxz(mb, s0, min(g * d0, g * d1), z0, s1, max(g * d0, g * d1), z1, mat=m, M=M)
    return L, u, bar


def _crenels(mb, a, b, n, H, r, fine=True):
    """垛口 of brick along the edge a-b: a breast wall, merlons with a capping course, tonight's snow on each and in the gaps between them."""
    L, u, bar = _along_edge(mb, a, b, n)
    a, n = np.asarray(a, float), np.asarray(n, float)
    bar(0, L, -0.72, 0.0, H, H + 0.95)
    k = max(1, int(round(L / 2.15)))
    p_ = L / k
    for i in range(k):
        s0, s1 = (i + 0.15) * p_, (i + 0.85) * p_
        t = r.uniform(0.07, 0.15)
        bar(s0, s1, -0.72, 0.0, H + 0.95, H + 1.82)
        if fine:
            bar(s0 - 0.04, s1 + 0.04, -0.77, 0.05, H + 1.82, H + 1.9)
            _snow_loaf(mb, a, u, n, s0, s1, -0.74, 0.02, H + 1.9, t, 2)
            _snow_loaf(mb, a, u, n, s1 + 0.02, s1 + 0.3 * p_ - 0.02, -0.66, -0.05, H + 0.95, t * r.uniform(0.6, 1.2), 2)
        else:
            bar(s0, s1, -0.72, 0.0, H + 1.82, H + 1.9 + 0.7 * t, 2)


def _brick_parapet(mb, a, b, n, H):
    """女牆 along the inner edge a-b: breast high, a course laid over it, the snow lying all along."""
    L, u, bar = _along_edge(mb, a, b, n)
    bar(0, L, -0.5, 0.0, H, H + 1.1)
    bar(0, L, -0.56, 0.06, H + 1.1, H + 1.2)
    _snow_loaf(mb, np.asarray(a, float), u, np.asarray(n, float), 0.0, L, -0.55, 0.05, H + 1.2, 0.17, 2, step=2.4)


def _town_wall(mb, P, H, hb, ht, r, breaks=(), fine=lambda q: True):
    """A city wall H high along the polyline P (its middle line), hb and ht half as thick at its foot and at its top: battlements on the right hand
    of whoever walks along P, a parapet on the left.  breaks: stretches (metres along a straight P) where a bastion stands out and the battlements
    go round it.  fine(point): is it near enough for modelled snow?  Slots: 0 brick, 1 paving that carries tonight's snow, 2 loose snow."""
    P = np.asarray(P, float)
    k = len(P)
    rows = [np.c_[_beside(P, d), np.full(k, z)] for d, z in ((hb, 0.0), (ht, H), (-ht, H), (-hb, 0.0))]
    for j, m in ((0, 0), (1, 1), (2, 0)):
        mb.add(np.vstack([rows[j], rows[j + 1]]), [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)], mat=m)
    for i in (0, k - 1):
        mb.add(np.array([q[i] for q in rows]), [(0, 1, 2, 3) if i else (3, 2, 1, 0)], mat=0)
    for E, sg in ((rows[1][:, :2], 1.0), (rows[2][:, :2], -1.0)):
        for i in range(k - 1):
            a, b = E[i], E[i + 1]
            L = float(np.linalg.norm(b - a))
            u = (b - a) / L
            n = sg * np.array([u[1], -u[0]])
            cut = [(0.0, 0.0)] + sorted(breaks if sg > 0 else ()) + [(L, L)]
            for (_, s0), (s1, _) in zip(cut[:-1], cut[1:]):
                if s1 - s0 < 0.4:
                    continue
                if sg < 0:
                    _brick_parapet(mb, a + u * s0, a + u * s1, n, H)
                    continue
                m = max(1, int((s1 - s0) / 60.0))         # (sixty metres at a time: the far ones carry a plain slab of snow)
                for q0, q1 in zip(np.linspace(s0, s1, m + 1)[:-1], np.linspace(s0, s1, m + 1)[1:]):
                    _crenels(mb, a + u * q0, a + u * q1, n, H, r, fine=fine(a + u * (q0 + q1) / 2))


def _mound(mb, cx, ye, H, r, w=10.0, d=17.0, b=2.0, fine=True):
    """墩臺, one of the bastions, as high as the wall whose outer edge runs at y = ye and standing d metres out to the south of it."""
    foot = [(cx - w - b, ye), (cx - w - b, ye - d - b), (cx + w + b, ye - d - b), (cx + w + b, ye)]
    top = [(cx - w, ye), (cx - w, ye - d), (cx + w, ye - d), (cx + w, ye)]
    V = [(*p, 0.0) for p in foot] + [(*p, H) for p in top]
    mb.add(V, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6)], mat=0)
    mb.add([(*p, H) for p in top], [(0, 1, 2, 3)], mat=1)
    _crenels(mb, (cx - w, ye), (cx - w, ye - d + 0.72), (-1, 0), H, r, fine)
    _crenels(mb, (cx - w, ye - d), (cx + w, ye - d), (0, -1), H, r, fine)
    _crenels(mb, (cx + w, ye), (cx + w, ye - d + 0.72), (1, 0), H, r, fine)


def _balcony(C, name, x, y, z, hx, hy):
    """平座: the deck that runs round an upper storey, its edge boarded, and a red railing of posts, rails and panels (z: its floor)."""
    mb = MB()
    M = T(x, y, z)
    for (o, z0, z1, m) in ((0.0, -0.18, 0.0, 0), (-0.1, -0.5, -0.18, 1), (-0.22, -1.0, -0.5, 0)):
        boxz(mb, -hx - o, -hy - o, z0, hx + o, hy + o, z1, mat=m, M=M)
    for (a, b) in (((-hx, -hy), (hx, -hy)), ((hx, -hy), (hx, hy)), ((hx, hy), (-hx, hy)), ((-hx, hy), (-hx, -hy))):
        a, b = np.array(a, float), np.array(b, float)
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L
        Q = M @ T(a[0], a[1], 0.0, math.atan2(u[1], u[0]))
        k = int(round(L / 1.75))
        for i in range(k):
            s = i * L / k
            boxz(mb, s - 0.07, 0.03, 0.0, s + 0.07, 0.17, 1.12, mat=0, M=Q)
            boxz(mb, s - 0.09, 0.01, 1.12, s + 0.09, 0.19, 1.2, mat=1, M=Q)
            boxz(mb, s + 0.09, 0.085, 0.14, s + L / k - 0.09, 0.115, 0.56, mat=1, M=Q)
        for z0, z1, w in ((0.94, 1.03, 0.05), (0.56, 0.64, 0.04), (0.06, 0.14, 0.04)):
            boxz(mb, 0.0, 0.1 - w, z0, L, 0.1 + w, z1, mat=0, M=Q)
    mb.obj(name, M_mat(['verm', 'paint']), C)


def _arrow_tower(C, yj, H):
    """箭樓: a keep of brick on the outer wall of the 甕城, four rows of arrow windows, thirteen in a row in front and four at either end (ninety-two with
    those of the annexe behind), two eaves of grey tile with a green glazed border."""
    mb = MB()
    zl, zu = H + 11.6, H + 15.2                            # the wall plate under the lower eave, and under the upper
    boxz(mb, -30.0, yj - 10.0, H, 30.0, yj + 3.4, zl + 0.4, mat=0)
    boxz(mb, -29.0, yj - 9.2, zl, 29.0, yj + 2.6, zu + 0.6, mat=0)
    boxz(mb, -21.0, yj + 3.0, H, 21.0, yj + 9.4, zl - 1.6, mat=0)
    for row, z in enumerate((H + 1.5, H + 4.8, H + 8.1, zl + 1.3)):
        o = 1.0 if row == 3 else 0.0
        for i in range(13):
            boxz(mb, (i - 6) * 4.4 - 0.5, yj - 10.06 + 0.8 * o, z, (i - 6) * 4.4 + 0.5, yj - 9.9 + 0.8 * o, z + 1.25, mat=2)
        for sx in (-1, 1):
            for i in range(4):
                yw = yj - 8.4 + i * 3.25
                boxz(mb, sx * (29.9 - o), yw - 0.5, z, sx * (30.06 - o), yw + 0.5, z + 1.25, mat=2)
            if row in (0, 1):
                for i in range(2):
                    boxz(mb, sx * 20.9, yj + 5.0 + i * 2.6, z, sx * 21.06, yj + 5.9 + i * 2.6, z + 1.25, mat=2)
    mb.obj('Jianlou_body', M_mat(['brick_gray', 'pave', 'black']), C)
    yc = yj - 3.3
    rb = MB()
    for kind, A, B, z0, y_, kw in (('skirt', 32.4, 9.1, zl, yc, dict(skirt_t=3.1 / 9.1, slopes=(0.5, 0.58, 0.62), beasts=5)), ('xieshan', 31.6, 8.4, zu, yc, dict(beasts=7)),
                                   ('xieshan', 23.0, 5.2, zl - 2.4, yj + 6.2, dict(beasts=3))):
        roofm.Roof(kind, A, B, z0, 2.0, scale=0.85, **kw).build(rb, M=T(0, y_, 0))
    rb.obj('Jianlou_roof', roofm.roof_mats('trim'), C)


def _sluice_tower(C, name, x, y, H, side):
    """閘樓 over a side gate of the 甕城 (side: +1 on the east): arrow windows outward, a door and two windows to the court."""
    M = T(x, y, 0.0, side * math.pi / 2)                   # (its front, local -y, looks out: +x on the east)
    mb = MB()
    boxz(mb, -5.6, -2.9, H, 5.6, 2.9, H + 6.4, mat=0, M=M)
    for z in (H + 1.5, H + 4.0):
        for i in range(6):
            boxz(mb, (i - 2.5) * 1.75 - 0.4, -2.96, z, (i - 2.5) * 1.75 + 0.4, -2.8, z + 1.1, mat=2, M=M)
    boxz(mb, -0.95, 2.8, H, 0.95, 2.97, H + 2.7, mat=3, M=M)
    for sx in (-1, 1):
        boxz(mb, sx * 3.3 - 0.75, 2.8, H + 1.2, sx * 3.3 + 0.75, 2.96, H + 2.6, mat=3, M=M)
    mb.obj(name, M_mat(['brick_gray', 'pave', 'black', 'verm']), C)
    rb = MB()
    roofm.Roof('xieshan', 7.2, 4.5, H + 6.0, 1.6, scale=0.7, beasts=3).build(rb, M=M)
    rb.obj(name + '_roof', roofm.roof_mats('trim'), C)


def _chapel(mb, r, cx, y0, W, D, big):
    """A temple's yard against the city wall, its gate to the south: hall, side rooms, a wall round them."""
    from .city import S_PAVE, house, gate_lanterns, _wall, _tint
    y1 = y0 + D

    def add(f, *a, lit=0.5, **kw):
        k0 = len(mb.V)
        f(mb, *a, **kw)
        _tint(mb, k0, (lit, 0.0, 0, 1))
    for (xa, ya, xb, yb) in ((-W / 2, y0, -2.6, y0 + 0.6), (2.6, y0, W / 2, y0 + 0.6), (-W / 2, y0, -W / 2 + 0.6, y1), (W / 2 - 0.6, y0, W / 2, y1), (-W / 2, y1 - 0.6, W / 2, y1)):
        add(_wall, cx + xa, ya, cx + xb, yb, 2.7)
    add(mb.add.__func__, [(cx - W / 2 + 0.6, y0 + 0.6, 0.02), (cx + W / 2 - 0.6, y0 + 0.6, 0.02), (cx + W / 2 - 0.6, y1 - 0.6, 0.02), (cx - W / 2 + 0.6, y1 - 0.6, 0.02)],
        [(0, 1, 2, 3)], mat=S_PAVE)
    add(house, cx, y0 + 1.6, 5.4, 4.2, 3.5, win=False, rise=2.2, ov=0.8, lit=0.03)
    add(gate_lanterns, cx, y0 - 0.5, 0.0, z=2.9, sep=2.6, lit=0.95)
    add(house, cx, y1 - 6.0, 11.0 * big, 7.6 * big, 4.3 * big, rise=3.1 * big, ov=1.1, z=0.5, bays=3, lit=0.95)
    for sx in (-1, 1):
        add(house, cx + sx * (W / 2 - 2.6), y0 + 0.42 * D, 7.0, 3.6, 2.9, -sx * math.pi / 2, lit=0.6 if r.random() < 0.6 else 0.03)


def front_lamps(L):
    """Lanterns at the 正陽門: under the eaves of both storeys, in the three passages, on posts before the great gate and inside the two side gates."""
    y = Y['zhengyang']
    # (a lamp to every other bay, each a pool on the red doors behind it: hung from end to end at twice the strength the whole storey was a strip of neon)
    eave_lanterns(_world['front_gate'], L, back=True, color='red', scale=1.05, level=0.4, even=True, seed=6, own={1: None, 3: None})
    eave_lanterns(_world['front_gate_up'], L, back=True, color='red', scale=0.85, level=0.26, every=2, seed=5)
    dressing.door_lanterns('Zhengyang_door_lan', [(0.0, y - 8.9, 7.0), (0.0, y + 8.9, 7.0)], L, 1.1, 0.7, seed=38, power=95.0, gain=0.9)
    dressing.lamp_posts('Zhengyang_door', [(-6.6, y - 20.4, 0.0), (6.4, y - 20.6, 0.0)], 0.0, L, seed=37, scale=0.85, power=[84.0, 66.0], pale=True)
    dressing.lamp_posts('Ward_door', [(sx * (WARD['X'] - 11.6), WARD_GATE + q, 0.0) for sx in (-1, 1) for q in (-4.4, 4.6)], [-math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2], L,
                        seed=39, scale=0.8, power=[58.0, 40.0, 34.0, 62.0], pale=True)
    dressing.door_lanterns('Ward_door_lan', [(sx * WARD['X'], WARD_GATE, 5.6) for sx in (-1, 1)], L, 0.85, 0.6, seed=43, power=[52.0, 44.0], gain=0.7)
    dressing.hang('Ward_tower_lan', np.array([(sx * (WARD['X'] - 3.5), WARD_GATE - 1.6 * sx, WARD['H'] + 3.4) for sx in (-1, 1)]), L, 'gongdeng', 'red', 0.7, seed=44, power=[20.0, 26.0])


def zhengyang(C):
    """正陽門: the gate and its two-storeyed tower, the 甕城 before it with the 箭樓 and the two side gates, and the inner city's south wall."""
    from .city import house, _tint
    y = Y['zhengyang']
    r = rng(1439)
    HP = 13.0
    # the tower: seven bays by three and a gallery round them, two storeys under three eaves (三滴水)
    low = gate_tower(C, 'Zhengyang_Men', 0, y, 0.0, (50, 16, HP),
                     dict(bw=[2.3, 4.6, 5.0, 5.6, 6.5, 5.6, 5.0, 4.6, 2.3], bd=[2.3, 5.1, 6.0, 5.1, 2.3], ch=5.7, double='storey', gallery='around', dg=(1, 0.12), ove=1.7,
                          beasts=5, glow=0.1, doors=3, tile='trim'), [(0, 6.0, 7.0)], plat_mat='rampart', parapet=False, balcony=False, door_at=0.29)       # (its doors where one coming up to it sees them)
    _world['front_gate'] = low
    zf = HP + 0.5 + low.info['z_w'] + 1.15                 # the floor of the upper storey
    _balcony(C, 'Zhengyang_Men_balcony', 0, y, zf, 19.9, 9.0)
    _world['front_gate_up'] = Hall('Zhengyang_Men_upper', 0, y, zf, bw=[1.9, 3.5, 4.8, 5.5, 6.3, 5.5, 4.8, 3.5, 1.9], bd=[1.9, 3.9, 5.0, 3.9, 1.9], ch=4.7, roof='xieshan', double=True,
                                   gallery='around', dg=(1, 0.11), dg2=(2, 0.12), ove=1.6, ove2=2.2, beasts=7, glow=0.08, doors=5, tile='trim', plaque='zhengyang_men').build(C)
    mb = MB()
    S = ['rampart', 'pave', 'snow_cap', 'black', 'gate_door', 'marble', 'brick_vault']
    W, B = CITY_WALL, WARD
    # its platform: battlements to the south, a parapet on the other sides, steps down to the walk of the wall
    _crenels(mb, (-50, y - 16), (50, y - 16), (0, -1), HP, r)
    _brick_parapet(mb, (50, y + 16), (-50, y + 16), (0, 1), HP)
    for sx in (-1, 1):
        _brick_parapet(mb, (sx * 50, y - 15.2), (sx * 50, y - 2.2), (sx, 0), HP)
        _brick_parapet(mb, (sx * 50, y + 2.2), (sx * 50, y + 15.4), (sx, 0), HP)
        for j in range(4):
            boxz(mb, sx * (50.4 + 0.36 * j), y - 2.0, W['H'], sx * (50.4 + 0.36 * (j + 1)), y + 2.0, HP - (HP - W['H']) * (j + 1) / 5, mat=1)
    # the wall, east and west, a bastion every hundred and thirty metres or so
    near = lambda q: abs(q[0]) < 460
    huts = []
    ye = y - W['ht']
    for sx in (-1, 1):
        xs, x = [], 50.0 + r.uniform(58, 72)
        while x < 3240:
            xs.append(sx * x)
            x += r.uniform(120, 142)
        x0 = 50.0 if sx > 0 else -3300.0
        _town_wall(mb, [(x0, y), (x0 + 3250.0, y)], W['H'], W['hb'], W['ht'], r, breaks=[(q - 10.0 - x0, q + 10.0 - x0) for q in xs], fine=near)
        for q in xs:
            _mound(mb, q, ye, W['H'], r, fine=near((q, 0)))
            if abs(q) < 1500:
                huts.append((q + r.uniform(-2, 2), ye - 5.0))
    # the 甕城: down either flank to its gate, on past it, round the corner to the platform of the 箭樓
    yj, yg, X, R = FRONT_ARROW, WARD_GATE, B['X'], B['r']
    ys = yj - 14.0 + B['hb']
    th = np.linspace(0.0, math.radians(67.0), 9)
    bend = np.c_[-X + R - R * np.cos(th), ys + R - R * np.sin(th)]
    west = [np.array([(-X, y - 15.9), (-X, yg + 10.9)]), np.vstack([[(-X, yg - 10.9)], bend])]
    for P in west + [np.array(p)[::-1] * (-1, 1) for p in west]:
        _town_wall(mb, P, B['H'], B['hb'], B['ht'], r)
    for sx in (-1, 1):
        parts.gate_platform(mb, 11.0, 6.9, B['H'], [(0, 5.4, 5.4)], 0, 0, 1, batter=0.5, M=T(sx * X, yg, 0, sx * math.pi / 2), parapet=False, door_at=0.3, mat_door=4, mat_base=5, mat_vault=6)
        _crenels(mb, (sx * (X + 6.9), yg - 11.0), (sx * (X + 6.9), yg + 11.0), (sx, 0), B['H'], r)
        _brick_parapet(mb, (sx * (X - 6.9), yg - 11.0), (sx * (X - 6.9), yg + 11.0), (-sx, 0), B['H'])
        _sluice_tower(C, f'Zhalou_{"e" if sx > 0 else "w"}', sx * X, yg, B['H'], sx)
    HA = 12.6
    parts.gate_platform(mb, 34.0, 14.0, HA, [(0, 5.6, 6.2)], 0, 0, 1, batter=0.6, M=T(0, yj, 0), parapet=False, door_at=0.4, mat_door=4, mat_base=5, mat_vault=6)
    _crenels(mb, (-34, yj - 14), (34, yj - 14), (0, -1), HA, r)
    _brick_parapet(mb, (-34, yj + 14), (34, yj + 14), (0, 1), HA)
    for sx in (-1, 1):
        _crenels(mb, (sx * 34, yj - 13.28), (sx * 34, yj + 13.5), (sx, 0), HA, r)
    mb.obj('Zhengyang_wall', M_mat(S), C)
    _arrow_tower(C, yj, HA)
    # watch huts on the bastions, a lamp still burning in some; the two chapels
    hb = MB()
    for (x, y_) in huts:
        k0 = len(hb.V)
        house(hb, x, y_, r.uniform(6.6, 8.4), 4.4, 2.8, math.pi, z=W['H'], rise=1.9)
        _tint(hb, k0, (0.9 if r.random() < 0.45 else 0.03, 0.0, 0, 1))
    _chapel(hb, r, -20.2, y - 47.0, 16.0, 30.4, 1.0)
    _chapel(hb, r, 19.8, y - 42.5, 15.0, 25.9, 0.86)
    hb.obj('Zhengyang_huts', [mats.mat(m) for m in ('house_wall', 'tile_town', 'ridge_gray', 'window_town', 'wood_dark', 'pave', 'lantern_town', 'pool_town')], C)


# ───────────────────────────────────────────────────────────── 太廟 / 社稷壇
def taimiao(C):
    cx, cy = 240.0, -800.0
    mb = MB()
    wall_loop(mb, [(100, -1085), (380, -1085), (380, -585), (100, -585)], h=7.0, gaps=[(3, 230, 250)])
    wall_loop(mb, [(170, -905), (310, -905), (310, -645), (170, -645)], h=6.0, gaps=[(0, 62, 78)])
    mb.obj('Taimiao_walls', wall_mats(), C)
    mb, sb = MB(), MB()
    poly = parts.rect(cx, cy, 44, 22)
    for k in range(3):
        p = parts.offset_poly(np.array(poly, float), -3.0 * k)
        parts.poly_profile(mb, p, parts.XUMI, 1.1 * k, 1.1, 4, scale_o=1.0, span=_span(1.1))
        parts.poly_cap(mb, p, 1.1 * (k + 1), 1)
    for k in range(3):
        parts.flight(mb, sb, cx, cy - 22 + 3.0 * k, 1.1 * k, 1.1 * (k + 1), 10, direction=-1, yulu=3.0, mat=0, yulu_mat=3, riser_mat=2, tread_mat=5)
    simple_platform(mb, cx, -740, 34, 14, 1.8, 0, 1, base=4)
    simple_platform(mb, cx, -690, 34, 14, 1.8, 0, 1, base=4)
    simple_platform(mb, cx, -878, 18, 8, 1.4, 0, 1, base=4)
    mb.obj('Taimiao_plat', M_mat(['marble', 'pave', 'marble_riser', 'yulu', 'marble_base', 'marble_tread']), C)
    sb.obj('Taimiao_snow', [mats.mat('snow')], C)
    Hall('Taimiao_Qian', cx, cy, 3.3, bw=[4.6, 5.0, 5.4, 5.8, 7.2, 5.8, 5.4, 5.0, 4.6], bd=[4.6, 5.6, 6.0, 5.6, 4.6], ch=7.4, roof='wudian', double=True,
         gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.6, plaque='taimiao', beasts=9, push=1.2, glow=0.05,
         slopes=(0.5, 0.65, 0.8, 0.95, 1.05)).build(C)
    for yy, nm in ((-740, 'Zhong'), (-690, 'Hou')):
        Hall(f'Taimiao_{nm}', cx, yy, 1.8, bw=[4.2, 4.6, 5.0, 5.6, 5.0, 4.6, 4.2], bd=[4.4, 5.6, 4.4], ch=6.4, roof='wudian', gallery='front',
             dg=(2, 0.1), ove=2.0, beasts=7, glow=0.04).build(C)
    Hall('Taimiao_Jimen', cx, -878, 1.4, bw=[4.2, 4.6, 5.4, 4.6, 4.2], bd=[4.2, 4.2], ch=5.6, roof='xieshan', gallery='frontback', gate=True,
         doors=3, dg=(2, 0.09), ove=1.8, beasts=7, glow=0.0).build(C)
    # ancient cypress groves
    r = rng(7)
    P = []
    for gx in np.arange(112, 372, 13.0):
        for gy in np.arange(-1075, -595, 13.0):
            if 165 < gx < 315 and -910 < gy < -640:
                continue
            P.append((gx + r.normal(0, 2), gy + r.normal(0, 2), 0))
    dressing.trees('Taimiao_cypress', P, 'cypress', C, seed=1)


def shejitan(C):
    cx, cy = -240.0, -820.0
    mb = MB()
    wall_loop(mb, [(-380, -1085), (-100, -1085), (-100, -585), (-380, -585)], h=7.0, gaps=[(2, 130, 150)])
    mb.obj('Sheji_walls', wall_mats(), C)
    mb = MB()
    # 壝墙: low square wall with glazed tile tops in four colours (approx.: red wall, coloured coping)
    for k in range(3):
        s = 8.0 - 1.8 * k
        boxz(mb, cx - s, cy - s, 0.5 * k, cx + s, cy + s, 0.5 * (k + 1), mat=0)
    # five-coloured soil top
    cols = [(0, 0, 2), (0, 1, 3), (1, 0, 4), (0, -1, 5), (-1, 0, 6)]
    s = 4.4 / 2
    for (dx, dy, m) in cols:
        boxz(mb, cx + dx * s * 0.0 - s + dx * 0, cy - s, 1.5, cx + s, cy + s, 1.52, mat=2)
    ob = mb.obj('Sheji_altar', M_mat(['marble', 'pave', 'ground']), C)
    mb = MB()
    s = 31.0
    for (a, b) in [((cx - s, cy - s), (cx + s, cy - s)), ((cx + s, cy - s), (cx + s, cy + s)), ((cx + s, cy + s), (cx - s, cy + s)), ((cx - s, cy + s), (cx - s, cy - s))]:
        a, b = np.array(a), np.array(b)
        mid = (a + b) / 2
        u = (b - a) / np.linalg.norm(b - a)
        red_wall(mb, a, mid - u * 3, h=1.6, t=0.7)
        red_wall(mb, mid + u * 3, b, h=1.6, t=0.7)
    mb.obj('Sheji_wei', wall_mats(), C)
    mb = MB()
    simple_platform(mb, cx, -735, 24, 12, 1.2, 0, 1)
    mb.obj('Sheji_plat', M_mat(['marble', 'pave']), C)
    Hall('Sheji_Baidian', cx, -735, 1.2, bw=[4.6, 5.0, 5.8, 5.0, 4.6], bd=[4.6, 5.4, 4.6], ch=6.6, roof='xieshan', gallery='around',
         dg=(2, 0.1), ove=2.0, beasts=7, glow=0.04).build(C)
    r = rng(9)
    P = []
    for gx in np.arange(-372, -108, 13.0):
        for gy in np.arange(-1075, -595, 13.0):
            if -285 < gx < -195 and -865 < gy < -715:
                continue
            if -270 < gx < -210 and -760 < gy < -700:
                continue
            P.append((gx + r.normal(0, 2), gy + r.normal(0, 2), 0))
    dressing.trees('Sheji_cypress', P, 'cypress', C, seed=2)


# ───────────────────────────────────────────────────────────── palace compounds (fill)
def palace_fill(C):
    """The palace quarters beside the axis (fc.yards), and the dividing walls between them and it."""
    from . import yards
    yards.build(C)
    # inner dividing walls with lanes (長街)
    mb = MB()
    for sx in (1, -1):
        wall_loop(mb, [(sx * 66, Y['qianqing_men'] + 6), (sx * 66, 290)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 120, -470), (sx * 120, -304)], h=7.0, closed=False, gaps=[(0, 72, 84)])
        wall_loop(mb, [(sx * 122, -284), (sx * 122, 15)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 122, 35), (sx * 122, 84)], h=7.0, closed=False)
    # courtyard south/north walls of 后三宫 and garden
    wall_loop(mb, [(-66, 290), (66, 290)], h=6.0, closed=False, gaps=[(0, 60, 72)])
    wall_loop(mb, [(-66, 440), (66, 440)], h=6.0, closed=False, gaps=[(0, 60, 72)])
    wall_loop(mb, [(-66, 290), (-66, 440)], h=6.0, closed=False)
    wall_loop(mb, [(66, 290), (66, 440)], h=6.0, closed=False)
    # 乾清門 courtyard walls connecting to galleries
    cb = MB()
    for sx in (-1, 1):
        # (shot 9 climbs past these: tile by tile as far as the galleries)
        a, b, c = ((sx * x, Y['qianqing_men'] + 6) for x in (10, 66, 118))
        red_wall(mb, a, b, 7.0, 1.4, coping=False)
        tiled_coping(cb, a, b, 7.0, 1.4)
        red_wall(mb, b, c, 7.0, 1.4)
    cb.obj('Inner_copings', roofm.roof_mats('y'), C)
    # 皇極門 line walls
    wall_loop(mb, [(-106.5, Y['huangji_men']), (-82, Y['huangji_men'])], h=7.0, closed=False)
    wall_loop(mb, [(82, Y['huangji_men']), (106.5, Y['huangji_men'])], h=7.0, closed=False)
    mb.obj('Inner_walls', wall_mats(), C)


# ───────────────────────────────────────────────────────────── garden (宮後苑)
TIANYI = 327.0            # the gate of the hall in the garden (y)
QA_COURT = (22.0, 371.0)  # its wall: half its width, and the y of its north side


def tianyi(C):
    """天一之門 and the low wall round 欽安殿, both of 1535 (嘉靖十四年): a gate of rubbed grey brick with one arch, a yellow roof
    on glazed brackets, on either side a screen of glazed tile running into the wall; small doors in the side walls lead out to
    the garden.  Sizes are fitted to the ground between the walks."""
    y, hx, hy, h = TIANYI, 3.6, 1.55, 4.55
    wx, y1 = QA_COURT
    BRICK, STONE, GREEN, YELLOW, RED, DOOR, WOOD, SNOW = range(8)
    mb = MB()
    M = T(0, y, 0)
    arch = (0.0, 2.6, 2.3)
    r = arch[1] / 2
    for sy in (-1, 1):
        parts.face_with_arches(mb, -hx, hx, sy * hy, 0, h, [arch], BRICK, outward=sy, M=M)
    for sx in (-1, 1):
        V = xform(np.array([(sx * hx, -hy, 0), (sx * hx, hy, 0), (sx * hx, hy, h), (sx * hx, -hy, h)], float), M)
        mb.add(V, [(0, 1, 2, 3) if sx > 0 else (3, 2, 1, 0)], UV=[(-hy, 0), (hy, 0), (hy, h), (-hy, h)] if sx > 0 else [(-hy, h), (hy, h), (hy, 0), (-hy, 0)], mat=BRICK)
    parts.gate_tunnel(mb, 0.0, arch[1], arch[2], hy, 0.0, h, BRICK, M=M)
    # its stone foot, broken at the opening, and a stone sill.  (It stands a finger proud of the passage as well: flush with its walls, the two
    # faces lay in one plane and the foot of the jamb was black)
    for z0, z1, p in ((0.0, 0.16, 0.13), (0.16, 0.26, 0.08), (0.26, 0.6, 0.04), (0.6, 0.7, 0.08), (0.7, 0.82, 0.12)):
        for sx in (-1, 1):
            a, b = sorted((sx * (r - 0.02), sx * (hx + p)))
            boxz(mb, a, -hy - p, z0, b, hy + p, z1, mat=STONE, M=M)
    boxz(mb, -r, -0.35, 0.0, r, 0.35, 0.07, mat=STONE, M=M)
    # a raised brick band round the arch, front and back
    t = np.linspace(0, math.pi, 21)
    rb_ = r + 0.105                                                         # (close to the edge of the opening: a hand's breadth away it left a dark joint)
    band = [(-rb_, 0.82)] + [(-rb_ * math.cos(q), arch[2] + rb_ * math.sin(q)) for q in t] + [(rb_, 0.82)]
    for sy in (-1, 1):
        sweep(mb, [(-0.1, -0.03), (0.1, -0.03), (0.1, 0.03), (-0.1, 0.03)], np.array([(x, sy * (hy + 0.02), z) for x, z in band]), up=(0, 1, 0), mat=BRICK, caps=True, M=M)
    # the two leaves are thrown wide open, back against the north face of the gate.  (At a right angle to it one of them stood in the opening
    # as one came up to it, a red plank)
    crown = arch[2] + r
    rim = [(0.0, 0.0), (1.0, 0.0), (1.0, arch[2])] + [(math.cos(q), arch[2] + r * math.sin(q)) for q in np.linspace(0, math.pi / 2, 9)[1:]]     # (u from the meeting edge to the hinge, z)
    tri = tessellate_polygon([[Vector((u, z, 0)) for u, z in rim]])
    for sx in (-1, 1):
        for side in (0, 1):
            V = np.array([(sx * (r + 0.05 + (1 - u) * r), hy + 0.1 + 0.08 * side, 0.09 + z * 0.97) for u, z in rim])
            F = []
            for a_, b_, c_ in tri:
                ny_ = np.cross(V[b_] - V[a_], V[c_] - V[a_])[1]
                F.append((a_, b_, c_) if ny_ * (1 if side else -1) > 0 else (a_, c_, b_))
            mb.add(xform(V, M), F, UV=[(1.0 - rim[k][0], rim[k][1] / crown) for f in F for k in f], mat=DOOR)
    # the cornice of glazed tile, the brackets on it, the roof
    dgs, dk = 2, 0.05
    hd, pd = parts.dougong_height(dgs, dk), parts.dougong_proj(dgs, dk)
    for z0, z1, p, m_ in ((h - 0.02, h + 0.14, 0.07, GREEN), (h + 0.14, h + 0.24, 0.13, YELLOW)):
        boxz(mb, -hx - p, -hy - p, z0, hx + p, hy + p, z1, mat=m_, M=M)
    zd = h + 0.24
    boxz(mb, -hx + 0.02, -hy + 0.02, zd, hx - 0.02, hy - 0.02, zd + hd + 0.25, mat=GREEN, M=M)
    parts.dougong_ring('Tianyi_dg', [-hx, -hx / 3, hx / 3, hx], [-hy, hy], zd, dgs, dk, M, C)
    rb = MB()
    roofm.Roof('xieshan', hx + pd, hy + pd, zd + hd, 0.72, scale=0.55, beasts=3).build(rb, M=M)
    rb.obj('Tianyi_roof', roofm.roof_mats('y'), C)
    pb = MB()
    boxz(pb, -0.95, -hy - 0.17, h - 0.62, 0.95, -hy - 0.06, h - 0.06, mat=1, M=M)
    V = np.array([(-0.86, -hy - 0.175, h - 0.55), (0.86, -hy - 0.175, h - 0.55), (0.86, -hy - 0.175, h - 0.13), (-0.86, -hy - 0.175, h - 0.13)])
    pb.add(xform(V, M), [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=0)
    pb.obj('Tianyi_plaque', [mats.plaque_mat('tianyi_men'), mats.mat('gold')], C)
    # the screens: red ground in a glazed frame, a flower of glazed tile in the middle and a spandrel in each corner
    sw, sh, st = 4.6, 3.75, 0.5
    for sx in (-1, 1):
        xc = sx * (hx + sw / 2)
        for z0, z1, p in ((0.0, 0.16, 0.12), (0.16, 0.26, 0.07), (0.26, 0.56, 0.03), (0.56, 0.72, 0.09)):
            boxz(mb, xc - sw / 2, -st - p, z0, xc + sw / 2, st + p, z1, mat=STONE, M=M)
        boxz(mb, xc - sw / 2, -st, 0.72, xc + sw / 2, st, sh, mat=RED, M=M)
        for sy in (-1, 1):
            for (x0, z0, x1, z1) in ((xc - sw / 2, 0.72, xc - sw / 2 + 0.34, sh), (xc + sw / 2 - 0.34, 0.72, xc + sw / 2, sh), (xc - sw / 2, sh - 0.34, xc + sw / 2, sh)):
                ya, yb = sorted((sy * (st - 0.02), sy * (st + 0.05)))
                boxz(mb, x0, ya, z0, x1, yb, z1, mat=GREEN, M=M)
            for (x0, z0, x1, z1) in ((xc - sw / 2 + 0.34, 0.72, xc - sw / 2 + 0.43, sh - 0.43), (xc + sw / 2 - 0.43, 0.72, xc + sw / 2 - 0.34, sh - 0.43), (xc - sw / 2 + 0.34, sh - 0.43, xc + sw / 2 - 0.34, sh - 0.34)):
                ya, yb = sorted((sy * (st - 0.02), sy * (st + 0.09)))
                boxz(mb, x0, ya, z0, x1, yb, z1, mat=YELLOW, M=M)
            zc = (0.72 + sh - 0.43) / 2
            # (a bunch of peonies in relief and a spray of them in every corner; rows of round bosses here were daisies laid in pebbles)
            face = Matrix(((-sy, 0, 0, xc), (0, 0, sy, sy * st), (0, 1, 0, zc), (0, 0, 0, 1)))
            rf = rng(61 + 7 * sx + sy)
            ornament.spray(mb, M @ face, 1.2, 0.98, (YELLOW, YELLOW, GREEN), rf)
            for ex in (-1, 1):
                for ez in (-1, 1):
                    ornament.corner_spray(mb, M @ face @ T(ex * (sw / 2 - 0.43), ez * (sh - 0.43 - 0.72) / 2, 0) @ Matrix.Diagonal((-ex, -ez, 1.0, 1.0)), 0.74, (YELLOW, YELLOW, GREEN), rf)
    # the wall, two doors in its sides
    wb, cb = MB(), MB()

    def wall(p, q, h, t, base=0.75):
        red_wall(wb, p, q, h=h, t=t, base=base, coping=False)
        tiled_coping(cb, p, q, h, t)
    for sx in (-1, 1):
        wall((sx * (hx + 0.3), y), (sx * (hx + sw), y), sh, 0.94, 0.02)
        wall((sx * (hx + sw), y), (sx * wx, y), 3.1, 0.8)
        for a, b in ((y, 349.0), (351.4, y1)):
            wall((sx * wx, a), (sx * wx, b), 3.1, 0.8)
        boxz(wb, sx * wx - 0.4, 349.0, 2.35, sx * wx + 0.4, 351.4, 3.12, mat=0)
        for u in (349.0, 351.2):
            boxz(mb, sx * wx - 0.46, u, 0, sx * wx + 0.46, u + 0.2, 2.35, mat=WOOD)
        boxz(mb, sx * wx - 0.05, 349.2, 0.06, sx * wx + 0.05, 351.2, 2.35, mat=WOOD)
    wall((-wx, y1), (wx, y1), 3.1, 0.8)
    wb.obj('Tianyi_walls', wall_mats(), C)
    cb.obj('Tianyi_copings', roofm.roof_mats('y'), C)
    mb.obj('Tianyi_gate', M_mat(['brick_rubbed', 'marble', 'ridge_green', 'ridge_y', 'wall_red', 'gate_door', 'verm', 'snow']), C)


def garden(C):
    """宮後苑, the garden behind the last palace: beds of old cypresses and junipers in a paved court, four
    pavilions, the 堆秀山 rockery of 1583, and the walks swept through tonight's snow."""
    from .yards import Kit
    r = rng(21)
    K = Kit(C)
    K.r = r
    # 堆秀山: a crag of piled lake stone, thirteen metres to the terrace of its pavilion
    sculpt.crag('Duixiu_rock', 38, 420, C)
    mb = MB()
    boxz(mb, 38 - 3.4, 420 - 3.4, 8.6, 38 + 3.4, 420 + 3.4, 11.4, mat=0)
    mb.obj('Duixiu_terrace', [mats.mat('stone_gray')], C)
    parts.railing('Yujing_rail', parts.rect(38, 420, 3.1, 3.1), 11.4, C, scale=0.75, chishou=False)
    Hall('Yujing_Ting', 38, 420, 11.5, bw=[3.0], bd=[3.0], ch=2.8, roof='zanjian', gallery='none', dg=None, ove=0.9, finial=True, beasts=3,
         glow=0.4, doors=1).build(C)
    # pavilions (浮碧亭 / 澄瑞亭 style) — square pavilions on platforms
    for sx in (1, -1):
        Hall(f'Garden_ting_{sx}', sx * 40, 330, 0.8, bw=[2.4, 3.6, 2.4], bd=[2.4, 3.6, 2.4], ch=3.6, roof='xieshan', gallery='around', dg=(1, 0.06),
             ove=1.2, beasts=5, glow=0.3, doors=3).build(C)
        Hall(f'Garden_ting2_{sx}', sx * 42, 380, 0.6, bw=[5.0], bd=[5.0], ch=3.4, roof='zanjian', gallery='none', dg=(1, 0.06), ove=1.1,
             finial=True, beasts=3, glow=0.2, doors=1).build(C)
    # the beds between the walks: (x0, y0, x1, y1), mirrored; trees stand in them and nowhere else
    beds = [(5, 296, 27, 321), (31, 296, 56, 320), (5, 330, 19, 338.5), (27, 342, 56, 371), (27, 389, 56, 405), (6, 392, 21, 409), (6, 415, 21, 434)]
    tianyi(C)
    # where the film's camera walks, and what it looks at, no tree may stand; a pair of lake stones by the way up to the gate, others in the beds
    from .shots import shot_eval, SHOTS
    walk = np.array([shot_eval(next(s_ for s_ in SHOTS if s_[0].startswith('S10')), u)[0] for u in np.linspace(0, 1, 15)])
    stones = [(-6.9, 319.0, 0.25), (6.9, 318.8, -0.2)]
    mb = MB()
    for sx in (-1, 1):
        for (x0, y0, x1, y1) in beds:
            if sx > 0 and x0 == 27 and y0 == 389:
                y1 = 403
            a, b = sorted((sx * x0, sx * x1))
            for (p, q) in (((a, y0), (b, y0 + 0.24)), ((a, y1 - 0.24), (b, y1)), ((a, y0 + 0.24), (a + 0.24, y1 - 0.24)), ((b - 0.24, y0 + 0.24), (b, y1 - 0.24))):   # their stone kerbs
                boxz(mb, p[0], p[1], 0, q[0], q[1], 0.3, mat=0)
                along = q[0] - p[0] > q[1] - p[1]
                boxz(mb, p[0] - 0.02, p[1] - (0.02 if along else -0.02), 0.3, q[0] + 0.02, q[1] + (0.02 if along else -0.02), 0.38, mat=1)
            P = []
            n = max(2, int((b - a) * (y1 - y0) / 62.0))
            for _ in range(n * 14):
                if len(P) >= n:
                    break
                x, y = r.uniform(a + 1.6, b - 1.6), r.uniform(y0 + 1.6, y1 - 1.6)
                free = np.hypot(walk[:, 0] - x, walk[:, 1] - y).min() > 4.2 and not (abs(x) < 13.2 and 315 < y < 340) and all(math.dist((x, y), p[:2]) > 3.0 for p in stones)
                if free and all(math.dist((x, y), p) > 4.6 for p in P) and math.dist((x, y), (sx * 40, 330)) > 8.5 and math.dist((x, y), (sx * 42, 380)) > 7:
                    P.append((x, y))
                    kind = str(r.choice(['cypress', 'juniper', 'pine', 'bare'], p=[0.4, 0.27, 0.12, 0.21]))
                    k = float({'cypress': r.uniform(0.6, 1.12), 'juniper': r.uniform(0.5, 1.05), 'pine': r.uniform(0.5, 0.85), 'bare': r.uniform(0.38, 0.7)}[kind])
                    K.T[kind].append((x, y, k))
            for _ in range(12 if r.random() < 0.6 else 0):                     # a standing stone in a bed, clear of its trees
                x, y = r.uniform(a + 3, b - 3), r.uniform(y0 + 2.5, y1 - 2.5)
                if all(math.dist((x, y), p) > 2.6 for p in P) and all(math.dist((x, y), p[:2]) > 6 for p in stones) and np.hypot(walk[:, 0] - x, walk[:, 1] - y).min() > 3.0:
                    stones.append((x, y, r.normal(0, 0.5)))
                    break
    mb.obj('Garden_kerbs', [mats.mat('stone_gray'), mats.mat('snow_cap')], C)
    # in the beds round the gate and the hall no slim junipers, but old trees from the time of the palace's building
    old = [t for t in K.T['juniper'] if t[1] < 372.0]
    K.T['juniper'] = [t for t in K.T['juniper'] if t[1] >= 372.0]
    # (their crowns are wide: one that stood five metres off reached over the camera's way.  Whichever comes near it is a smaller one)
    room = lambda x, y: (float(np.hypot(walk[:, 0] - x, walk[:, 1] - y).min()) - 1.4) / 6.6                           # noqa: E731
    K.T['ancient'] = [(x, y, max(0.5, min(0.74 + 0.3 * (k - 0.5) / 0.55, room(x, y)))) for (x, y, k) in old]
    stones = np.array(stones)
    sculpt.lake_stones('Lake_stones', np.c_[stones[:, :2], np.zeros(len(stones))], stones[:, 2], C)
    # the walks, swept for the evening
    for sx in (-1, 1):
        K.way([(sx * 3.4, 323.4), (sx * 57, 323.4)], 1.1)
        K.way([(sx * 24, 340), (sx * 24, 410)], 1.1)
        K.way([(sx * 21, 374.5), (sx * 57, 374.5)], 0.8)
        K.way([(sx * 3.5, 412), (sx * 24, 412), (sx * 24, 436), (sx * 5, 438)], 1.0)
        K.way([(sx * 29, 298), (sx * 29, 323)], 0.8)
        K.walk([(sx * 24, 324), (sx * 24, 374), (sx * 25, 411), (sx * 5, 438)], hw=0.4, w=0.36)
        K.walk([(sx * 40, 337), (sx * 41, 323)], hw=0.35, w=0.3)
    mb = MB()
    paving(mb, -66, 290, 66, 440, 0.02, 0)
    mb.obj('Garden_ground', [mats.mat('ground')], C)
    K.finish()
    _world['garden_foot'] = K.foot


# ───────────────────────────────────────────────────────────── 萬歲山, moat, ground, lakes
def terrain(C):
    mb = MB()
    # 萬歲山: five summits along an E-W ridge
    nx, ny = 160, 80
    xs = np.linspace(-300, 300, nx)
    ys = np.linspace(Y['wansui'] - 150, Y['wansui'] + 150, ny)
    X, Yg = np.meshgrid(xs, ys, indexing='ij')
    Z = np.zeros_like(X)
    peaks = [(0, 46.0, 46), (-72, 34.0, 40), (72, 33.0, 40), (-138, 24.0, 36), (136, 23.0, 36)]
    for px, ph, pr in peaks:
        d = np.hypot((X - px) / (pr * 1.6), (Yg - Y['wansui']) / pr)
        Z = np.maximum(Z, ph * np.exp(-d ** 2 * 1.2))
    ridge = 21.0 * np.exp(-((Yg - Y['wansui']) / 50) ** 2) * np.clip(1 - np.abs(X) / 230, 0, 1)
    Z = np.maximum(Z, ridge)
    r = rng(5)
    from .tex import fbm
    n = fbm(nx, ny, 3, 4, 4)
    Z *= 0.9 + 0.2 * n
    P = np.stack([X, Yg, Z], -1)
    from .core import grid
    grid(mb, P, mat=0, smooth=True)
    _world['hill'] = (xs, ys, Z)
    mb.obj('Wansui_Shan', [mats.mat('ground')], C)
    # trees on the hill (pines / cypress / bare)
    P = []
    for i in range(1400):
        x = r.uniform(-280, 280)
        y = r.uniform(Y['wansui'] - 140, Y['wansui'] + 140)
        z = hill_height(x, y)
        if z > 2.0:
            P.append((x, y, z - 0.3))
    P = np.array(P)
    k = r.random(len(P))
    dressing.trees('Hill_pine', P[k < 0.5], 'pine', C, seed=6, scale=(0.7, 1.1))
    dressing.trees('Hill_cypress', P[(k >= 0.5) & (k < 0.75)], 'cypress', C, seed=7, scale=(0.6, 1.0))
    dressing.trees('Hill_bare', P[k >= 0.75], 'bare', C, seed=8, scale=(0.8, 1.3))
    # the 萬歲山 enclosure: red wall with the 萬歲門 on the axis, the 北上門 facing the
    # 玄武門 across the moat, and the groves at the foot of the hill
    mb = MB()
    wall_loop(mb, [(-300, 620), (300, 620), (300, 1160), (-300, 1160)], h=6.0, gaps=[(0, 292, 308)])
    # between the two a closed yard: the 北上門 in the middle of its south wall, the 北上東門 and 北上西門 in its ends
    # (前有萬歲山門，再南曰北上門，左曰北上東門，右曰北上西門 - 酌中志 卷十七; how far apart they stood is fitted, from the
    # rows of fifty bays that flanked the gate under the Qing)
    X1 = 178.0
    for sx in (-1, 1):
        wall_loop(mb, [(sx * 12, 572), (sx * X1, 572), (sx * X1, 619.4)], h=5.5, closed=False, gaps=[(1, 17.6, 30.4)])
    mb.obj('Wansui_walls', wall_mats(), C)
    NG = _world['north_gates'] = {}
    NG['beishang'] = Hall('Beishang_Men', 0, 572, 0.0, bw=[4.2, 4.6, 5.6, 4.6, 4.2], bd=[4.2, 4.2], ch=5.4, roof='xieshan', gallery='frontback',
                          gate=True, doors=3, dg=(2, 0.08), ove=1.7, beasts=5, glow=0.0, tm=(0.9, 1.2), steps='fb').build(C)
    NG['wansui_men'] = Hall('Wansui_Men', 0, 620, 0.0, bw=[4.2, 5.4, 4.2], bd=[4.0, 4.0], ch=5.0, roof='xieshan', gallery='frontback',
                            gate=True, doors=1, dg=(2, 0.08), ove=1.6, beasts=5, glow=0.0, tm=(0.9, 1.2), steps='fb').build(C)
    for sx, nm in ((1, 'Dong'), (-1, 'Xi')):
        NG['beishang_' + nm.lower()] = Hall(f'Beishang_{nm}_Men', sx * X1, 596, 0.0, rz=sx * math.pi / 2, bw=[3.4, 4.6, 3.4], bd=[3.3, 3.3], ch=4.6,
                                            roof='xieshan', gallery='frontback', gate=True, doors=1, dg=(2, 0.07), ove=1.4, beasts=3, glow=0.0,
                                            tm=(0.6, 0.9), steps='fb').build(C)
    G = []
    for i in range(900):
        x = r.uniform(-290, 290)
        y = r.uniform(628, 700)
        if abs(x) < 14:
            continue
        G.append((x, y, hill_height(x, y)))
    for i in range(260):
        x = r.uniform(-300, 300)
        y = r.uniform(582, 612)
        if abs(x) < X1 + 12:                               # (the yard itself is kept clear: horses were mustered here)
            continue
        G.append((x, y, 0.0))
    G = np.array(G)
    k = r.random(len(G))
    dressing.trees('Foot_pine', G[k < 0.45], 'pine', C, seed=16, scale=(0.75, 1.15))
    dressing.trees('Foot_cypress', G[(k >= 0.45) & (k < 0.7)], 'cypress', C, seed=17, scale=(0.7, 1.05))
    dressing.trees('Foot_bare', G[k >= 0.7], 'bare', C, seed=18, scale=(0.8, 1.3))
    distant_hills(C)


def distant_hills(C):
    """西山 and the 燕山 front range low on the W, NW and N horizon (20-45 km): one ridge under the moon, its foot lost in the haze.  (With foothills before it
    and more mountains behind, each a little paler than the last, all that was left at this distance was a smeared band.)"""
    from .core import grid
    az = np.radians(np.linspace(200.0, 420.0, 1100))            # from SSW through W and N to ENE
    a = np.degrees(az) % 360
    west = np.exp(-((((a - 285 + 180) % 360) - 180) / 45.0) ** 2)
    north = np.exp(-((((a - 354 + 180) % 360) - 180) / 32.0) ** 2)
    fade = np.clip((np.degrees(az) - 200) / 25.0, 0, 1) * np.clip((420 - np.degrees(az)) / 40.0, 0, 1)      # (they run out in the plain to the north-east)

    def along(n_ctrl, seed_, sharp=False):
        """A line over the azimuth through n_ctrl points at uneven distances: swells between 0 and 1, or (sharp) the folds of a slope, -1 to 1: spurs that
        come down from the crest and the gullies between them."""
        rr = rng(seed_)
        xs_ = np.r_[0.0, np.cumsum(rr.uniform(0.35, 1.65, n_ctrl - 1))]
        q = np.interp(az, az[0] + (az[-1] - az[0]) * xs_ / xs_[-1], np.arange(n_ctrl))
        i = np.minimum(q.astype(int), n_ctrl - 2)
        f = q - i
        if sharp:
            v = np.where(np.arange(n_ctrl) % 2 == 0, 1.0, -1.0) * rr.uniform(0.3, 1.0, n_ctrl)
        else:
            v = rr.random(n_ctrl)
            f = f * f * (3 - 2 * f)
        return v[i] * (1 - f) + v[i + 1] * f

    def peaks(n_ctrl, seed_):
        """The same between 0 and 1, but broken: summits and saddles with straight slopes between them, no two alike."""
        rr = rng(seed_)
        xs_ = np.r_[0.0, np.cumsum(rr.uniform(0.25, 1.9, n_ctrl - 1))]
        v = np.where(np.arange(n_ctrl) % 2 == 0, rr.uniform(0.45, 1.0, n_ctrl), rr.uniform(0.0, 0.6, n_ctrl))
        return np.interp(az, az[0] + (az[-1] - az[0]) * xs_ / xs_[-1], v)

    # one long line that rises and sinks at uneven distances, broken into summits and saddles of every size.  (Folded into crests all of a kind it ran
    # along the horizon like a row of little waves; smoothed to a few long swells it was one great breaker on the left and a lid on the right)
    mb = MB()
    dist = 21000 + 24000 * north + 6000 * (1 - west)
    high = 120 + 620 * west + 1150 * north                      # (西山 five to six hundred metres, 軍都山 to the north of it a thousand and more)
    for sd, kd, kh, deep, relief in ((1644, 1.0, 1.1, 4000.0, 0.8),):
        ridge = 0.3 * along(9, sd + 1) + 0.38 * peaks(41, sd + 2) + 0.2 * peaks(103, sd + 3) + 0.08 * peaks(250, sd + 4) + 0.04 * peaks(520, sd + 5)
        f1, f2, f3 = along(84, sd + 7, True), along(231, sd + 8, True), along(520, sd + 9, True)
        f1, f2 = f1 * (0.25 + 0.75 * along(23, sd + 10)), f2 * (0.25 + 0.75 * along(31, sd + 11))      # (deeply cut here, smooth there)
        hgt = kh * high * (0.22 + 1.05 * ridge) * fade * (1.0 + 0.055 * f1 + 0.03 * f2 + 0.012 * f3) + 5.0      # (the crest dips where a gully begins)
        # (a spur comes down aslant, this one to the left and the next to the right: straight down they were a curtain hung along the horizon)
        lean = [math.radians(w_) * (2.0 * along(n_, sd + s_) - 1.0) for w_, n_, s_ in ((3.0, 37, 12), (1.3, 90, 13), (0.6, 190, 14))]
        ks = np.linspace(0, 1, 24)
        P = np.zeros((len(az), len(ks), 3))
        for j, k in enumerate(ks):                              # profile: crest at k=1, the foot spread toward the plain
            g1, g2, g3 = (np.interp(az + s_ * (1 - k), az, f_) for s_, f_ in zip(lean, (f1, f2, f3)))
            d = kd * dist - deep * (1 - k) * (0.6 + 0.4 * west) - relief * fade * (1 - k) ** 0.6 * (850 * g1 + 300 * g2 * (1.25 - k) + 110 * g3 * (1.25 - k))
            P[:, j, 0] = np.sin(az) * d
            P[:, j, 1] = np.cos(az) * d
            P[:, j, 2] = hgt * (k ** 1.4) - 2.0
        grid(mb, P, mat=0, smooth=True, flip=True)
        P2 = P[:, ::-1, :].copy()                               # back slope
        for j, k in enumerate(ks[::-1]):
            d = kd * dist + 5000 * (1 - k)
            P2[:, j, 0] = np.sin(az) * d
            P2[:, j, 1] = np.cos(az) * d
        grid(mb, P2, mat=0, smooth=True, flip=True)
    mb.obj('Distant_hills', [mats.mat('far_hills')], C)


def hill_height(x, y):
    if 'hill' not in _world:
        return 0.0
    xs, ys, Z = _world['hill']
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    j = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
    fx = (x - xs[i]) / (xs[i + 1] - xs[i])
    fy = (y - ys[j]) / (ys[j + 1] - ys[j])
    fx, fy = np.clip(fx, 0, 1), np.clip(fy, 0, 1)
    return float(Z[i, j] * (1 - fx) * (1 - fy) + Z[i + 1, j] * fx * (1 - fy) + Z[i, j + 1] * (1 - fx) * fy + Z[i + 1, j + 1] * fx * fy)


# stone bridges over the moat, before the north, east and west gates: (cx, cy, yaw, width)
MOAT_Z = -4.4          # the ice: the moat lies well down between its stone banks
MOAT_BRIDGES = [('N', 0.0, WALL_Y + 46.0, math.pi / 2, 25.0), ('E', WALL_X + 46.0, -335.0, 0.0, 13.0), ('W', -WALL_X - 46.0, -335.0, 0.0, 13.0)]


def moat_bridges(C):
    """The way out of each side gate: a level stone bridge of three arches across the 52 m moat, its
    breast walls capped with stone and carrying tonight's snow."""
    zi, L = MOAT_Z, 52.0
    for (k, cx, cy, rz, W) in MOAT_BRIDGES:
        mb = MB()
        M = T(cx, cy, zi, rz)
        ar = [(-14.6, 5.2, 1.3), (0.0, 5.6, 1.2), (14.6, 5.2, 1.3)]
        h = -zi + 0.02
        for sy in (-1, 1):
            parts.face_with_arches(mb, -L / 2 - 0.3, L / 2 + 0.3, sy * W / 2, 0.0, h, ar, 0, outward=sy, M=M)
        for (ax, w, hs) in ar:
            parts.arch_tunnel(mb, ax, w, hs, -W / 2, W / 2, 0.0, 0, M=M)
            for sy in (-1, 1):                              # a ring of voussoirs standing a little proud
                r0, r1 = w / 2, w / 2 + 0.42
                A = np.linspace(0, math.pi, 15)
                V = [(ax + r_ * math.cos(t), sy * (W / 2 + o), hs + r_ * math.sin(t)) for o in (0.0, 0.07) for r_ in (r0, r1) for t in A]
                n = len(A)
                F = []
                for i in range(n - 1):
                    q = [(2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i), (n + i, n + i + 1, 3 * n + i + 1, 3 * n + i), (i, i + 1, 2 * n + i + 1, 2 * n + i)]
                    F += q
                V = np.array(V)
                F = [f if np.dot(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]), (V[list(f)].mean(0) - np.array([ax, 0, hs])) * [1, 0.05 if j % 3 else 9, 1]) > 0
                     else tuple(reversed(f)) for j, f in enumerate(F)]
                mb.add(xform(V, M), F, mat=1)
        # deck, and the breast walls with their copings and snow
        V = np.array([(-L / 2 - 0.3, -W / 2, h), (L / 2 + 0.3, -W / 2, h), (L / 2 + 0.3, W / 2, h), (-L / 2 - 0.3, W / 2, h)], float)
        mb.add(xform(V, M), [(0, 1, 2, 3)], mat=2)
        for sy in (-1, 1):
            y0, y1 = sorted((sy * (W / 2 + 0.12), sy * (W / 2 - 0.42)))
            boxz(mb, -L / 2 - 1.4, y0 - 0.06, h - 0.12, L / 2 + 1.4, y1 + 0.06, h + 0.16, mat=1, M=M)
            boxz(mb, -L / 2 - 1.2, y0 + 0.06, h + 0.16, L / 2 + 1.2, y1 - 0.06, h + 0.86, mat=1, M=M)
            boxz(mb, -L / 2 - 1.3, y0 - 0.04, h + 0.86, L / 2 + 1.3, y1 + 0.04, h + 1.02, mat=1, M=M)
            for x in np.linspace(-L / 2 - 1.2, L / 2 + 1.2, 9):           # posts
                boxz(mb, x - 0.2, y0 - 0.05, h, x + 0.2, y1 + 0.05, h + 1.24, mat=1, M=M)
            q = MB()
            _snow_loaf(q, np.array([-L / 2 - 1.3, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0, L + 2.6, y0 - 0.02, y1 + 0.02, h + 1.02, 0.17, 3)
            mb.extend(q, M)
        mb.obj(f'Moat_bridge_{k}', M_mat(['stone_gray', 'stone_plinth', 'pave', 'snow_cap']), C)


def _cut(rects, hole):
    """Rectangles (x0, y0, x1, y1) with a rectangular hole taken out of them."""
    hx0, hy0, hx1, hy1 = hole
    out = []
    for (x0, y0, x1, y1) in rects:
        if hx1 <= x0 or hx0 >= x1 or hy1 <= y0 or hy0 >= y1:
            out.append((x0, y0, x1, y1))
            continue
        if y0 < hy0:
            out.append((x0, y0, x1, hy0))
        if hy1 < y1:
            out.append((x0, hy1, x1, y1))
        a, b = max(y0, hy0), min(y1, hy1)
        if x0 < hx0:
            out.append((x0, a, hx0, b))
        if hx1 < x1:
            out.append((hx1, a, x1, b))
    return out


def moat_and_ground(C):
    moat_bridges(C)
    mb = MB()
    river = (-232.0, Y['wai_jinshui'] - 7.3, 232.0, Y['wai_jinshui'] + 7.3)          # the 外金水河, an open cut
    # moat (筒子河): 52 m wide, 20 m outside the wall, frozen
    o0, o1 = 20.0, 72.0
    X, Yw = WALL_X, WALL_Y
    outer = parts.rect(0, 0, X + o1, Yw + o1)
    inner = parts.rect(0, 0, X + o0, Yw + o0)
    # ice: four strips
    z = MOAT_Z
    # the south moat stops at the outer faces of the 午門 arms (x ±63): the forecourt between
    # the arms is dry, paved ground
    WA = 63.0
    for (x0, y0, x1, y1) in [(-X - o1, -Yw - o1, -WA, -Yw - o0), (WA, -Yw - o1, X + o1, -Yw - o0), (-X - o1, Yw + o0, X + o1, Yw + o1),
                             (-X - o1, -Yw - o0, -X - o0, Yw + o0), (X + o0, -Yw - o0, X + o1, Yw + o0)]:
        paving(mb, x0, y0, x1, y1, z, 1)
    # banks: vertical stone walls (open polylines, broken at the 午門)
    zb, hb = z - 0.5, 0.5 - z
    banks = [[(-WA, -Yw - o0), (-X - o0, -Yw - o0), (-X - o0, Yw + o0), (X + o0, Yw + o0), (X + o0, -Yw - o0), (WA, -Yw - o0)],
             [(WA, -Yw - o1), (X + o1, -Yw - o1), (X + o1, Yw + o1), (-X - o1, Yw + o1), (-X - o1, -Yw - o1), (-WA, -Yw - o1)],
             [(-WA, -Yw - o1), (-WA, -Yw - o0)], [(WA, -Yw - o0), (WA, -Yw - o1)]]
    mid = np.array([X + (o0 + o1) / 2, Yw + (o0 + o1) / 2])          # the moat's centreline, as a box
    for pl in banks:
        for (ax, ay), (bx, by) in zip(pl[:-1], pl[1:]):
            # one face only, turned toward the ice (two back to back shaded each other black)
            V = np.array([(ax, ay, zb), (bx, by, zb), (bx, by, zb + hb), (ax, ay, zb + hb)], float)
            c = V.mean(0)
            if ax == bx and abs(ax) > WA + 1:
                want = np.array([math.copysign(1.0, ax) * math.copysign(1.0, mid[0] - abs(ax)), 0.0])
            elif ax == bx:
                want = np.array([math.copysign(1.0, ax), 0.0])
            else:
                want = np.array([0.0, math.copysign(1.0, ay) * math.copysign(1.0, mid[1] - abs(ay))])
            nrm = np.cross(V[1] - V[0], V[2] - V[0])
            mb.add(V, [(0, 1, 2, 3)] if nrm[0] * want[0] + nrm[1] * want[1] > 0 else [(3, 2, 1, 0)], mat=4)
    # low parapets along both banks (a waist-high wall on the city side, a kerb on the palace
    # side), their copings carrying a line of snow: from any height the moat reads as a sunken
    # channel between two white-edged walls, not a road
    def broken(pl):
        """The runs of a bank, left open where a bridge lands."""
        for (ax, ay), (bx, by) in zip(pl[:-1], pl[1:]):
            gap = None
            for (_, cx, cy, _, W) in MOAT_BRIDGES:
                w = W / 2 + 0.3
                if ay == by and cx == 0.0 and ay * cy > 0 and abs(ay - cy) < 30 and min(ax, bx) < cx < max(ax, bx):
                    gap = (cx - w, cx + w, 0)
                elif ax == bx and cx != 0.0 and ax * cx > 0 and abs(ax - cx) < 30 and min(ay, by) < cy < max(ay, by):
                    gap = (cy - w, cy + w, 1)
            if gap is None:
                yield (ax, ay), (bx, by)
            elif gap[2] == 0:
                lo, hi = (gap[0], gap[1]) if ax < bx else (gap[1], gap[0])
                yield (ax, ay), (lo, ay)
                yield (hi, by), (bx, by)
            else:
                lo, hi = (gap[0], gap[1]) if ay < by else (gap[1], gap[0])
                yield (ax, ay), (ax, lo)
                yield (bx, hi), (bx, by)
    for bi, (pl, hp, t_) in enumerate(((banks[0], 0.55, 0.45), (banks[1], 0.95, 0.55))):
        for (ax, ay), (bx, by) in broken(pl):
            if ay == by:                                   # an east-west run
                ny_ = (-1.0 if ay > 0 else 1.0) * (1 if bi == 0 else -1)
                x0, x1 = sorted((ax, bx))
                y0, y1 = sorted((ay, ay + ny_ * t_))
            else:                                          # a north-south run
                nx_ = (-1.0 if ax > 0 else 1.0) * (1 if bi == 0 else -1)
                x0, x1 = sorted((ax, ax + nx_ * t_))
                y0, y1 = sorted((ay, by))
            boxz(mb, x0, y0, -0.1, x1, y1, hp, mat=2)
            boxz(mb, x0 + 0.04, y0 + 0.04, hp, x1 - 0.04, y1 - 0.04, hp + 0.07, mat=3)
    # ground: big plane with a hole is complex — use pieces around the moat + inside walls
    big = 40000.0                       # out to the fogged horizon
    from . import xiyuan
    xw, ys_, yn = xiyuan.RECT                              # (the park west of the moat, with its lakes cut out: fc/xiyuan.py)
    for (x0, y0, x1, y1) in [(-big, -big, -WA, ys_), (-big, ys_, xw, yn), (-X - o1, ys_, -WA, -Yw - o1), (WA, -big, big, -Yw - o1),
                             (-WA, -big, WA, -578.5), (-X - o1, Yw + o1, big, yn), (-big, yn, big, big), (X + o1, -Yw - o1, big, Yw + o1)]:
        for q in _cut([(x0, y0, x1, y1)], river):
            paving(mb, *q, 0.0, 0)
    # strip between wall and moat
    for (x0, y0, x1, y1) in [(-X - o0, -Yw - o0, -WA, -Yw), (WA, -Yw - o0, X + o0, -Yw), (-X - o0, Yw, X + o0, Yw + o0),
                             (-X - o0, -Yw, -X, Yw), (X, -Yw, X + o0, Yw)]:
        paving(mb, x0, y0, x1, y1, 0.0, 0)
    mb.obj('Ground_outer', M_mat(['ground', 'ice', 'stone_gray', 'snow_cap', 'bank_stone']), C)
    # inside the palace: paved courtyards everywhere (one big quad), imperial path on axis
    mb = MB()
    rx, ry, rw = _inner_river()
    ya, yb = -384.0, -326.0
    for q in _cut([(-X, -Yw, X, Yw)], (-92.0, ya, 92.0, yb)):
        paving(mb, *q, 0.0, 0)
    e = rw / 2 + 0.3 * np.sqrt(1 + np.gradient(ry, rx) ** 2)                 # to the outer edge of its kerbs
    for lo, hi in ((np.full_like(rx, ya), ry - e), (ry + e, np.full_like(rx, yb))):
        V = np.stack([np.c_[rx, lo, 0 * rx], np.c_[rx, hi, 0 * rx]], 1).reshape(-1, 3)
        F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(rx) - 1)]
        mb.add(V, F, UV=[(V[k][0], V[k][1]) for f in F for k in f], mat=0)
    # 御路 along the axis, swept from step to step (over the river it lies on the bridge)
    loose = []
    for k, (y0, y1) in enumerate([(-471, Y['huangji_men'] - 24.4), (Y['huangji_men'] + 24.4, Y['santai_s'] - 13.3),
                                  (Y['santai_n'] + 13.3, Y['qianqing_men'] - 12.8), (290, 335)]):
        for q in _cut([(-3.2, y0, 3.2, y1)], (-4.0, -378.0, 4.0, -362.0)):
            swept_way(mb, *q, 0.036 if y0 == 290 else 0.01)               # (the garden's own ground lies at 0.02: under it the way that had been swept was gone)
        bankm.bank(mb, 3.06, y0, y1, 0.0, 2, seed=k, skip=[(-381, -359)], lumps=loose, close=BANKS_CLOSE, crumbs=BANKS_NEAR)
    bankm.crisp(mb.obj('Ground_palace', M_mat(['pave', 'imperial_path', 'snow_bank']), C))
    # southern approach paving
    mb = MB()
    paving(mb, -WA, -578.5, WA, -WALL_Y, 0.02, 0)          # 午門 forecourt between the arms
    paving(mb, -60, Y['duan'] + 15, 60, -578.5, 0.02, 0)
    paving(mb, -60, Y['duan'] - 15, 60, Y['chengtian'] + 20, 0.02, 0)
    for r_ in ((-232, Y['tianjie'] - 22, 232, Y['chengtian'] - 20), (-232, Y['chengtian'] - 20, -60, Y['chengtian']), (60, Y['chengtian'] - 20, 232, Y['chengtian'])):
        for q in _cut([r_], river):
            paving(mb, *q, 0.02, 0)
    paving(mb, -52, Y['daming'] + 9, 52, Y['tianjie'] - 22, 0.02, 0)
    for k, (y0, y1) in enumerate([(-WALL_Y, Y['duan'] + 15), (Y['duan'] - 15, Y['chengtian'] + 20), (Y['chengtian'] - 20, Y['daming'] + 9)]):
        for q in _cut([(-3.6, y0, 3.6, y1)], (-4.0, Y['wai_jinshui'] - 9.0, 4.0, Y['wai_jinshui'] + 9.0)):
            swept_way(mb, *q, 0.03)
        bankm.bank(mb, 3.44, y0, y1, 0.02, 2, seed=10 + k, skip=[(Y['wai_jinshui'] - 10, Y['wai_jinshui'] + 10), (-641, -615), (Y['daming'] + 145.5, Y['daming'] + 148.5)], lumps=loose, close=BANKS_CLOSE, crumbs=BANKS_NEAR)
    bankm.crisp(mb.obj('Ground_south', M_mat(['pave', 'imperial_path', 'snow_bank']), C))
    print('[banks] clods', bankm.clods('Clods', loose, C))
    # 西苑: the three lakes, their islands, bridges and shores
    lakes = xiyuan.ground(None, C, -X - o1)
    _world['lakes'] = lakes
    xiyuan.build(C, lakes)


# stretches of the axis (y) along which a camera comes down near the ground: their snow banks are seen close
BANKS_CLOSE = [(Y['daming'] + 70, Y['daming'] + 200), (-842, -640), (-600, -492), (-286, -150), (289, 326)]
BANKS_NEAR = [(Y['daming'] + 78, Y['daming'] + 150), (-772, -664), (-600, -556), (-192, -152), (290, 316)]     # and where it passes within a few paces of them


def _wobbly(poly, seg=20.0, amp=0.13, seed=0):
    """Break a straight-edged polygon into a natural shoreline: each edge subdivided, pushed in
    and out by a few smooth bumps (zero at the corners) and a little noise."""
    r = rng(seed)
    P = np.asarray(poly, float)
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        L = float(np.linalg.norm(b - a))
        n = max(2, int(L / seg))
        nrm = np.array([-(b - a)[1], (b - a)[0]]) / L
        ph = r.uniform(0, 2 * math.pi, 3)
        f = r.uniform(0.8, 1.6, 3)
        for k in range(n):
            t = k / n
            d = math.sin(math.pi * t) * (0.6 * math.sin(2 * math.pi * f[0] * t + ph[0]) + 0.3 * math.sin(2 * math.pi * 3.1 * f[1] * t + ph[1])
                                         + 0.12 * math.sin(2 * math.pi * 7.3 * f[2] * t + ph[2]) + r.normal(0, 0.05))
            q = a + (b - a) * t + nrm * d * amp * min(L, 420.0)
            out.append((float(q[0]), float(q[1])))
    return out


def corner_towers(C):
    for sx in (1, -1):
        for sy in (1, -1):
            corner_tower(C, sx * (WALL_X - BASTION), sy * (WALL_Y - BASTION), 0.0 if sy < 0 else math.pi)


def side_gates(C):
    out = {}
    out['donghua'] = gate_tower(C, 'Donghua_Men', WALL_X - 4.3, -335, math.pi / 2, (20, 9, 10.0),
                                dict(bw=[3.8, 4.4, 5.2, 4.4, 3.8], bd=[3.6, 4.4, 3.6], ch=5.4, roof='wudian', double=True, gallery='around',
                                     dg=(2, 0.08), dg2=(2, 0.09), ove=1.6, beasts=7, glow=0.08, doors=3),
                                [(0, 5.0, 6.0)], plaque='donghua_men', door_at=0.2)
    out['xihua'] = gate_tower(C, 'Xihua_Men', -WALL_X + 4.3, -335, -math.pi / 2, (20, 9, 10.0),
                              dict(bw=[3.8, 4.4, 5.2, 4.4, 3.8], bd=[3.6, 4.4, 3.6], ch=5.4, roof='wudian', double=True, gallery='around',
                                   dg=(2, 0.08), dg2=(2, 0.09), ove=1.6, beasts=7, glow=0.08, doors=3),
                              [(0, 5.0, 6.0)], plaque='xihua_men', door_at=0.2)
    out['xuanwu'] = gate_tower(C, 'Xuanwu_Men', 0, WALL_Y - 4.3, math.pi, (22, 9, 10.0),
                               dict(bw=[4.4, 5.2, 5.6, 6.2, 5.6, 5.2, 4.4], bd=[4.2, 5.4, 4.2], ch=6.9, roof='wudian', double=True, gallery='around',
                                    dg=(2, 0.1), dg2=(3, 0.11), ove=2.0, ove2=2.4, beasts=7, glow=0.08, doors=3,
                                    slopes=(0.5, 0.65, 0.8, 0.95, 1.1)),
                               [(0, 5.2, 6.0), (-10, 4.2, 5.0), (10, 4.2, 5.0)], plaque='xuanwu_men', door_at=0.17)
    return out


# ───────────────────────────────────────────────────────────── city (hutongs)
def city(C, seed=17):
    """Inner city: courtyard compounds in hutong blocks + the Imperial City wall (see city.py)."""
    from . import city as citym
    from . import xiyuan, yamen
    I = citym.IMPERIAL
    lakes = _world.get('lakes', [])
    zones = [(-WALL_X - 95, WALL_X + 95, -WALL_Y - 95, WALL_Y + 95),       # palace + moat
             (-405, 405, -1115, -555), (-75, 75, -2010, -1100), (-265, 265, -1245, -1100),  # southern imperial zone
             (-330, 330, 550, 1175),                                       # 萬歲山
             (-3400, 3400, -2060, -1925),                                  # inner-city south wall + moat
             (-80, 80, -2200, -1900),                                      # 正陽門 / 箭樓
             (-70, 70, I['y1'] + 760, I['y1'] + 850),                      # 鼓樓
             (I['x1'] - 14, I['x1'] + 14, I['y0'], I['y1']), (I['x0'] - 14, I['x0'] + 14, I['y0'], I['y1']),
             (I['x0'], I['x1'], I['y1'] - 14, I['y1'] + 14), (I['x0'], -244, I['y0'] - 14, I['y0'] + 14), (244, I['x1'], I['y0'] - 14, I['y0'] + 14)]
    citym.imperial_wall(C)
    citym.drum_tower(C)
    more = yamen.build(C)
    P = citym.build(C, zones + xiyuan.ZONES + [yamen.ZONE, yamen.HANLIN, yamen.LANE], lakes, seed=seed, more=more)
    _world['houses'] = P
    return P


def eave_lanterns(h, L, back=False, kind='gongdeng', color='red', scale=None, every=1, seed=0, level=1.0, inside=False, own={}, reach=None, share=(0.24, 0.42), even=False, match=0):
    """The lanterns of a porch, one to a bay or two; what the arguments mean is written where they are given (festival).
    even: the bays on one side of the middle hung as those on the other.  match: 1, all at one height; 2, all of one kind and size as well and in one row,
    a bigger one before the middle door (a palace hangs its lanterns by the set: of mixed kinds at chance heights they were a shop's)."""
    I = h.info
    if level > 0.4 and h.name + '_body' in bpy.data.objects:
        bpy.data.objects[h.name + '_body']['porch'] = 0.05 * level          # what little of it reaches the coffers (mats.m_ceiling)
    xs, ys = I['xs'], I['ys']
    sc = scale if scale else float(np.clip(I['ch'] / 6.0, 0.8, 1.4))
    zb = I['zbb'] - 0.9 * sc
    groups = {}
    rr = rng(seed + len(h.name))
    nb = len(xs) - 1
    for side in ((-1, 1) if back else (-1,)):
        y_eave, y_deep = (ys[0] - 1.1, (ys[0] + ys[1]) / 2) if side < 0 else (ys[-1] + 1.1, (ys[-1] + ys[-2]) / 2)
        if reach:
            y_deep = (ys[1] if side < 0 else ys[-2]) + side * reach
        if h.s['gate']:                                      # (a gate's doors stand on its middle line, two bays in)
            y_deep = I['door_y'] + side * min(3.0, abs((ys[0] if side < 0 else ys[-1]) - I['door_y']) - 0.6)
        k = int(rr.integers(0, every))
        for i, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
            if every > 1:
                if i < k:
                    continue
                k = i + every + int(rr.integers(-1, 2))
            centre = abs(i - (nb - 1) / 2) < 1.6
            if even:
                rr = rng(9000 + 100 * seed + 10 * len(h.name) + (1000 if side > 0 else 0) + int(round(2 * abs(i - (nb - 1) / 2))))
            if not centre and every == 1 and rr.random() < 0.22:
                continue                                     # not every bay is hung
            # the central bays carry big palace lanterns, the rest smaller ones of mixed kinds; and no
            # two candles burn alike: the middle door has new ones, farther out some are half gone and a few gutter at the stub,
            # so that the light on the front falls away to the dark at its ends
            out = abs(i - (nb - 1) / 2)
            burn = ('a' if out < 0.6 else 'b' if out < 1.6 else str(rr.choice(['a', 'b', 'c', 'd'], p=[0.12, 0.33, 0.37, 0.18] if out < 2.6 else [0.08, 0.22, 0.4, 0.3])))
            if every > 1 and burn == 'a':
                burn = 'c'                                   # (one fresh candle among the few of a long dark gallery burnt a white hole in the snow before it)
            if centre:
                key = ('gongdeng', color, round(sc * 1.18, 2), burn)
            else:
                key = (kind if rr.random() < 0.7 else ('shadeng' if kind == 'gongdeng' else 'gongdeng'), color, round(sc * rr.choice([0.85, 0.95]), 2), burn)
            if match == 2:
                key = (kind, color, round(sc * (1.18 if out < 0.6 else 0.95), 2), burn)
            deep = out > 0.6 if inside == 'all' or inside and match == 2 else inside and int(round(out)) % 2 == 1
            yy = y_deep if deep else y_eave
            key += (deep, side)
            drop = rr.uniform(-0.12, 0.2) * sc * (match == 0) + (0.85 * sc if out < 0.6 else 0.0)          # (the middle one well below the name board)
            hand = i if i in own or not even else nb - 1 - i
            if side < 0 and hand in own:
                rr.random()
                if own[hand]:
                    kd, burn, deep = own[hand]
                    groups.setdefault((kd, color, round(sc * 0.95, 2), burn, deep, side), []).append(((a + b) / 2, y_deep if deep else y_eave, zb - drop))
                continue
            if every == 1 and not centre and match < 2 and rr.random() < 0.3:
                # a pair hung either side of the bay's middle
                for f in (0.36, 0.64):
                    groups.setdefault(key, []).append((a + (b - a) * f, yy, zb - drop))
            else:
                groups.setdefault(key, []).append(((a + b) / 2, yy, zb - drop))
    for gi, ((kd, col, s_, burn, deep, side), pts) in enumerate(sorted(groups.items())):
        P = xform(np.array(pts), h.M)
        power, gain = {'a': (44.0, 0.45), 'b': (31.0, 0.1), 'c': (19.0, -0.25), 'd': (9.0, -0.55)}[burn]
        if kd == 'shadeng':                    # (a round gauze lantern's skin is farther from its candle)
            gain = 0.35 + 0.8 * gain           # (but burnt out it is a white ball: its ribs and its colour are to be seen)
        if inside:
            power, gain = power * share[0 if deep else 1], gain + (1.0 if kd == 'gongdeng' else 0.15)
        if side > 0:                           # the lamps of the north porches lead the eye up the axis from the hill (S11)
            power *= 1.5
        # the lanterns themselves are the brightest thing under the eaves; what they throw on the doors
        # behind is a pool each, with the dark between them
        dressing.hang(f'{h.name}_lan{"" if gi == 0 else "_" + str(gi)}', P, L, kd, col, s_, seed=(sum(map(ord, h.name)) + gi) % 1000, yaw=h.rz,
                      power=power * s_ ** 2 * level * (1.35 if s_ == round(sc * 1.18, 2) else 1.0), gain=gain)


def side_lanterns(h, L, power, seed=17):
    """Two lanterns in each of the galleries down the sides of a great hall.  (With none there its ends were black holes, from the court and from the air.)"""
    I = h.info
    xs, ys = I['xs'], I['ys']
    sc = 0.95 * float(np.clip(I['ch'] / 6.0, 0.8, 1.4))
    P = [(sx * (abs(xs[0]) + abs(xs[1])) / 2, (ys[i] + ys[i + 1]) / 2, I['zbb'] - 0.95 * sc) for sx in (-1, 1) for i in (1, len(ys) - 3)]
    dressing.hang(h.name + '_lan_side', xform(np.array(P), h.M), L, 'gongdeng', 'red', sc, seed=seed, yaw=h.rz + math.pi / 2, power=np.asarray(power) * 0.4, gain=0.6)


def wall_lamps(L):
    # palace lanterns on dragon-armed posts stand close under the red walls of the 午門 and the 承天門, between the openings:
    # each throws a small hot pool on the plaster at its own height and on the snow at its foot, dying half-way up the
    # wall, and no two burn alike.  The lantern itself is the brightest thing there, and of pale silk: a red one is lost on the red wall.
    # (Those of the 午門 are what lights its wall: strong about the middle door, gone half-way up and along the wings)
    # (and none so strong that the foot of the wall burns out)
    for nm, yw, w, posts in (('Wumen', -506.5, 66.0, ((-18.3, 0.9), (-6.1, 0.75), (5.9, 1.0), (17.7, 0.6))),
                          ('Chengtian', Y['chengtian'] - 20.4, 50.0, ((-33.0, 0.24), (-20.4, 0.5), (-7.2, 1.0), (7.0, 0.62), (20.7, 0.0), (32.6, 0.38)))):      # (0: burnt out, and nobody has come yet to put in a new candle)
        k = np.array([q[1] for q in posts])
        off = 3.15 if nm == 'Wumen' else 3.1                 # (nearer, each burnt a disc into the plaster and left the wall dark between)
        dressing.lamp_posts(nm + '_door', [(x, yw - off - 0.12 * math.sin(3 * x), 0.0) for x, _ in posts], 0.0, L, seed=41, scale=0.8, power=w * k, gain=np.where(k > 0, (0.8 if nm == 'Wumen' else 1.2) + 1.2 * k, -1.0), pale=True,
                            shade=None if nm == 'Wumen' else (0.2, 0.6, 0.12))          # (before the 承天門 the lamps, not the wall, are what one sees first: six equal flames of plaster were stage lighting)


def festival(C, H, gates):
    """Lantern Festival dressing along the axis and on the buildings."""
    L = coll('Lanterns', C)
    from .core import xform as xf
    # 1. palace lanterns under the front eaves of halls (one per bay) — and back eaves of main halls
    # level: how brightly a building is lit - the great halls of the axis lead, the gates follow, the
    # side buildings keep a watchman's light
    # inside: every other one hangs in the depth of the porch (廊下) and not under the eave (簷下).  Seven metres from the doors a
    # row of lanterns lights them evenly from end to end; at three each throws a pool of its own, with the columns dark before it.
    # 'all': all but the middle one.  One rule for every building of the axis: a lantern hangs before a wall, and that wall is lit
    # own: bays of the front hung by hand, {bay: None or (kind, candle, deep)}
    # reach: how far before the doors the deep ones hang (else in the middle of the porch); share: what light a deep one and one at the eave give
    for k in ('huangji', 'zhongji', 'jianji', 'huangji_men', 'qianqing_men', 'qianqing', 'jiaotai', 'kunning', 'kunning_men', 'qinan',
              'wenlou', 'wulou', 'huiji_men', 'guiji_men', 'jingyun_men', 'longzong_men', 'wenhua', 'wuying', 'zhongzuo', 'zhongyou',
              'houzuo', 'houyou', 'yuntai', 'rijing', 'yuehua', 'quezuo', 'queyou', 'wenhua_men', 'wuying_men'):
        if k in H:
            # (the 乾清宮 no stronger than this, or the lacquer of its doors goes from vermilion to salmon)
            lv = {'qianqing': 0.8, 'huangji_men': 1.3, 'qianqing_men': 1.2, 'jianji': 1.1, 'kunning': 0.8, 'zhongji': 0.9, 'jiaotai': 0.5}.get(k, 0.32)
            # (the halls of the axis are hung on both faces: from the hill in the north they are seen one over another)
            if k == 'huangji':
                eave_lanterns(H[k], L, **HUANGJI_LAMPS)
                side_lanterns(H[k], L, power=[26.0, 13.0, 19.0, 24.0])
                continue
            # (every other bay of the 皇極門 dark: with a lamp in each its front was one red strip from end to end)
            eave_lanterns(H[k], L, **(dict(even=True, own={0: None, 1: ('gongdeng', 'b', True), 2: None, 3: ('gongdeng', 'c', True)}, match=1) if k == 'huangji_men' else dict(even=True, match=2)),
                          back=k in ('zhongji', 'jianji', 'huangji_men', 'qianqing', 'jiaotai', 'kunning', 'kunning_men', 'qinan'),
                          level=lv, every=1 if lv > 0.4 else 2, inside={'qianqing': True, 'kunning': True, 'jianji': 'all', 'zhongji': 'all', 'huangji_men': 'all', 'qianqing_men': 'all'}.get(k, False))
    for k, g in gates.items():
        lv = {'wumen': 0.62, 'chengtian': 0.68, 'duan': 0.5}.get(k, 0.22)      # 玄武 / 東華 / 西華: a few lamps for the guard
        # (every other one in the depth of the gallery, and here and there a bay without: under one even row at the eave the whole front was a lit screen)
        # (and what hangs left of the middle door hangs right of it too: nothing on this axis is lopsided)
        eave_lanterns(g, L, back=lv > 0.3, kind='shadeng', color='red', level=lv, every=1 if lv > 0.3 else 3, inside=lv > 0.3, even=lv > 0.3, match=1, seed={'wumen': 4, 'chengtian': 6, 'duan': 4}.get(k, 0),
                      own={'wumen': {1: None}, 'chengtian': {2: None}, 'duan': {1: None}}.get(k, {}))
    # the city's own front gate, open late on the festival's nights: the women of the town came out to touch the studs of its doors (帝京景物略 2)
    if 'front_gate' in _world:
        front_lamps(L)
    # the 千步廊 and the 朝房 galleries: palace lanterns under the eaves every few bays
    for k in ('qianbu_1', 'qianbu_-1', 'chaofang_1', 'chaofang_-1'):
        if k in H:
            eave_lanterns(H[k], L, kind='gongdeng', color='red', scale=0.85, every=3, seed=len(k) * 7 + (1 if '-' in k else 0), level=1.6)
    # the gates beyond the moat, where the palace's people come and go all night
    for k, g in _world.get('north_gates', {}).items():
        eave_lanterns(g, L, back=True, kind='shadeng', color='red', level=0.4 if k == 'beishang' else 0.3)
    # 2. festival lantern masts (燈杆) and silk-dressed lantern racks (彩架) - sparse, irregular, at the
    #    approaches: plain timber masts on clamp stones, two strings of gauze lanterns from the
    #    crossbar (the tiered lantern trees read from the air as a line of pylons)
    r = rng(71)
    tian = [(-27, Y['duan'] + 58, 0), (28, Y['duan'] + 64, 0), (-33, -738, 0), (32, -744, 0), (-42, -403, 0), (43.5, -400, 0)]          # (the last where the fifth shot, coming to rest, has it in the picture from its foot up)
    dressing.masts('Dengshu', tian, L, seed=72, h=9.5)
    # and in the great court before the 皇極殿 four 天燈 - a tall mast each with one big palace
    # lantern hoisted to the crossbar and a silk streamer, as the court set up for the New Year -
    # so the festival carries on through the 皇極門 and the court is not a dark, empty field
    # (the north-west one a little outside the flight of steps behind it, as the camera comes to rest, and far enough off that its foot is
    # in the picture: before the steps, mast, silk and steps were one tangle)
    court = [(-31.0, -268.0, 0.0), (30.0, -271.0, 0.0), (-36.0, -166.0, 0.0), (31.5, -174.0, 0.0)]
    dressing.tiandeng('Tiandeng', court, L, seed=76)
    rack_pts = []
    # a festival archway of three bays spans the avenue, square to it: the tall middle bay over the 御路, a lower one
    # over the walking lane on either side - the lantern bearers of the 千步廊 go in under the west one
    # (people.populate); the others stand in pairs beside the way
    ya = Y['daming'] + 147.0
    from . import caifang
    caifang.build('Racks_arch', [(0.0, ya, 0.0)], L, L, [(-11.2, -4.35, 6.4), (-4.35, 4.35, 8.7), (4.35, 11.2, 6.4)])
    for (y, x) in ((Y['daming'] + 404, 11.5), (Y['chengtian'] + 52, 13.0), (Y['duan'] - 40, 12.5), (-454, 14.0)):
        for sx in (-1, 1):
            # front (local -y) turned toward the axis and the approach, so from the way its lanterns read one by one, never edge-on
            rack_pts.append((sx * x, y + r.uniform(-3, 3), -sx * math.pi / 4 + r.uniform(-0.12, 0.12)))
    caifang.build('Racks', rack_pts, L, L, [(-3.2, 3.2, 5.4)], seed=73)
    # 3. 三台: at the head of the central stairs and by the porch, palace lanterns on dragon-armed posts,
    #    two and two, each with a small pool of its own on the swept deck
    dressing.lamp_posts('Santai', [(-7.4, Y['huangji'] - 20.9, 8.13), (7.4, Y['huangji'] - 20.9, 8.13)], [math.pi / 2, -math.pi / 2], L, seed=74, scale=0.8)
    # and in the first court lanterns on stands along the swept way, from the 午門 to the bridges and on to the gate, between the
    # men of the guard: set down for the night, no two burning alike, a few of them guttering
    r = rng(75)
    ys = [-441.0, -427.6, -413.2, -399.4, -385.2, -342.6, -329.0]
    way = np.array([(sx * (5.6 + r.normal(0, 0.12)), y + r.normal(0, 0.5) + 0.8 * sx, 0.0) for y in ys for sx in (-1, 1)])
    burn = np.clip(r.lognormal(-0.2, 0.6, len(way)), 0.18, 1.9)
    dressing.standing('Way_lamp', way, [math.pi / 2 if x > 0 else -math.pi / 2 for x in way[:, 0]], L, seed=76, power=np.round(12.0 * burn, 1),
                      gain=0.4 + 0.5 * (burn - 1.0))              # (at twice the strength the snow under them outshone the lanterns: a row of round white discs)
    # 4. a lantern hung in the mouth of every gate passage, before the shut doors: it is seen, and
    #    it lights the vermilion leaves, their gilt studs and the jambs (well above the knockers, which
    #    would burn out beside it)
    dressing.door_lanterns('Wumen_door_lan', [(0, -503.6, 10.0), (-13, -503.6, 8.5), (13, -503.6, 8.5), (-38.35, -512.9, 7.4), (38.35, -512.9, 7.4)], L, 1.1, 0.9, seed=43,
                           power=[105.0, 68.0, 46.0, 9.0, 13.0], gain=[0.9, 0.5, 0.2, 0.2, 0.4])
    for (nm, yf, arches, drop, power) in (
            ('Duan', Y['duan'] - 11.8, [(0, 10.0), (-14, 8.5), (14, 8.5), (-27, 7.1), (27, 7.1)], 0.8, 70.0),
            ('Chengtian', Y['chengtian'] - 16.2, [(0, 10.75), (-14, 9.25), (14, 9.25), (-27, 7.75), (27, 7.75)], 0.9, 108.0),           # (its arches are what glows at the far end of the avenue; any brighter, their vaults were ovals of gold leaf)
            ('Daming', Y['daming'] - 7.2, [(0, 7.1), (-11, 6.1), (11, 6.1)], 0.5, 46.0),
            ('Xuanwu', WALL_Y - 4.3 + 8.3, [(0, 8.6), (-10, 7.1), (10, 7.1)], 0.7, 46.0)):
        k = np.array([1.0, 0.4, 0.62, 0.3, 0.16])[:len(arches)]           # (the middle one is trimmed first)
        dressing.door_lanterns(f'{nm}_door_lan', [(cx, yf, zc) for (cx, zc) in arches], L, 0.95, drop, seed=len(nm) + 40, power=0.6 * power * k, gain=0.1 + 0.8 * k)
    for sx, nm in ((1, 'Donghua'), (-1, 'Xihua')):
        dressing.door_lanterns(f'{nm}_door_lan', [(sx * (WALL_X - 4.3 + 8.3), -335.0, 8.5)], L, 0.95, 0.8, seed=47 + sx, power=46.0)
    # in the garden: a pair of posts where the walk opens before the hall
    dressing.lamp_posts('Garden_lamp', [(-4.9, Y['qinan'] - 14.2, 0), (4.9, Y['qinan'] - 14.2, 0)], [math.pi / 2, -math.pi / 2], L, seed=48, scale=0.8)
    # and the gate before it: a lantern in the arch, one on either side of it
    # (three candles, no floodlight: the pale rubbed brick takes the light readily)
    dressing.door_lanterns('Tianyi_door_lan', [(0.0, TIANYI - 0.5, 3.6)], L, 0.6, 0.3, seed=49, power=11.0)
    dressing.hang('Tianyi_door_side', [(sx * 2.35, TIANYI - 2.05, 2.35) for sx in (-1, 1)], L, 'gongdeng', 'red', 0.62, 50, yaw=0.0, power=[8.0, 10.5])
    # the watch's lamp posts before the side and north gates
    dressing.lamp_posts('Xuanwu_door', [(-5.0, WALL_Y + 6.4, 0), (5.2, WALL_Y + 6.2, 0)], 0.0, L, seed=44, scale=0.8)
    dressing.lamp_posts('North_bridge', [(-11.0, 555.5, 0), (11.2, 555.8, 0), (-6.6, 583.0, 0), (6.8, 583.4, 0)], [math.pi, math.pi, 0.0, 0.0], L, seed=46, scale=0.8)
    dressing.lamp_posts('Side_door', [(sx * (WALL_X + 6.4), -335.0 + dy, 0) for sx in (-1, 1) for dy in (-5.0, 5.0)],
                        [-sx * math.pi / 2 for sx in (-1, 1) for _ in (0, 1)], L, seed=45, scale=0.8)
    wall_lamps(L)
    # and by the doors in the two wings, where the court goes in and out.  The moon lies on the western wing, plum on the red plaster; it needs
    # the stronger lamps, or the one wing is violet and the other orange
    side = [(-1, -518.4, 1.0), (-1, -533.5, 0.7), (1, -518.2, 0.42), (1, -534.0, 0.22)]
    k = np.array([q[2] for q in side])
    dressing.lamp_posts('Wumen_side_door', [(sx * 34.75, y, 0.0) for sx, y, _ in side], [-sx * math.pi / 2 for sx, _, _ in side], L, seed=48, scale=0.8, power=84.0 * k, gain=0.8 + 1.2 * k, pale=True)
    # (no lanterns on the 午門 parapets: arms fixed to the wall read as modern sconces; the wall
    # is lit from the forecourt by the dragon-post lanterns and the 鳌山)
    # (the 長安左門 and 長安右門, at the ends of the 天街: without lamps their snowy roofs hung in the dark by themselves)
    for sx, nm in ((1, 'Changan_Zuo'), (-1, 'Changan_You')):
        dressing.door_lanterns(f'{nm}_door_lan', [(sx * 232 - sx * 4.4, Y['tianjie'] + dy, 7.0 if dy == 0 else 6.1) for dy in (-9.0, 0.0, 9.0)], L, 0.95, 0.5, seed=50 + sx, power=40.0)
        dressing.door_lanterns(f'{nm}_door_out', [(sx * 232 + sx * 4.4, Y['tianjie'] + dy, 7.0 if dy == 0 else 6.1) for dy in (-9.0, 0.0, 9.0)], L, 0.95, 0.5, seed=60 + sx, power=40.0)
    # 棋盤街, the market between the city's front gate and the 大明門
    from . import yamen
    yamen.market(C, L)
    # 6. the 鰲山 in the 午門 forecourt, astride the way
    from . import aoshan
    aoshan.build('Aoshan', 0, -628, L)
    # 7. lantern market street east of 東華門 (燈市), and lit hutong lanes
    P = []
    r = rng(33)
    for x in np.arange(WALL_X + 80, WALL_X + 1200, 3.2):
        for side in (-1, 1):
            if r.random() < 0.15:
                continue
            for row in range(1 + int(r.random() < 0.45)):
                P.append((x + r.normal(0, 0.5), -335 + side * (8.5 - row * 1.4) + r.normal(0, 0.3), 4.2 - row * 0.9 + r.normal(0, 0.25)))
    P = np.array(P)
    cols = r.choice(['red', 'red', 'red', 'yellow', 'yellow', 'white', 'green'], len(P))
    for c in ('red', 'yellow', 'white', 'green'):
        dressing.hang(f'Dengshi_{c}', P[cols == c], L, 'shadeng', c, 0.75, seed=zlib.crc32(c.encode()) % 99, power=40.0)
    return L


BRAZIERS = [(-7.2, -702.4), (8.5, -703.5), (-30.0, -687.0), (30.5, -684.5), (-7.4, -515.5), (8.1, -514.2)]       # (people.populate puts men about them)


# where people have come over the swept way with snow under their boots, wherever a camera passes low over it: y, from which side, how many
CROSSINGS = [(Y['daming'] + 99.0, 1, 2), (Y['daming'] + 126.5, -1, 3), (Y['daming'] + 133.0, 1, 2), (Y['daming'] + 146.0, 1, 4), (Y['daming'] + 161.0, -1, 3),
             (-757.0, 1, 2), (-741.0, -1, 3), (-713.0, 1, 3), (-699.0, -1, 4), (-684.0, 1, 3), (-668.0, -1, 3),
             (-593.0, 1, 2), (-581.0, -1, 3), (-566.0, 1, 2), (-538.0, -1, 3), (-516.0, 1, 4),
             (-345.0, -1, 2), (-331.0, 1, 3), (-186.0, 1, 2), (-176.0, -1, 2), (-158.5, 1, 3)]


def build_all(parent=None, lod='full'):
    hall.reset()
    root = coll('ForbiddenCity', parent)
    C_main = coll('Axis', root)
    H = build_halls(C_main)
    corridors(coll('Corridors', root))
    santai(C_main)
    hall_platforms(C_main, H)
    jinshui_inner(C_main)
    Cw = coll('Walls', root)
    palace_wall(Cw)
    H['wumen'] = wumen(coll('Wumen', root))
    corner_towers(coll('Corner', root))
    gates = side_gates(coll('Gates', root))
    S = south_axis(coll('South', root))
    zhengyang(coll('Zhengyang', root))
    taimiao(coll('Taimiao', root))
    shejitan(coll('Sheji', root))
    palace_fill(coll('Fill', root))
    garden(coll('Garden', root))
    terrain(coll('Terrain', root))
    moat_and_ground(coll('Ground', root))
    if lod == 'full':
        city(coll('City', root))
    from . import ming
    ming.build(root, H)
    gates.update({'duan': S['duan'], 'chengtian': S['chengtian'], 'wumen': H['wumen']})
    H.update({k: v for k, v in S.items() if k.startswith(('qianbu_', 'chaofang_'))})
    festival(root, H, gates)
    from . import people
    people.populate(root, Y)
    from . import yards, yamen, tracks
    rk = np.random.default_rng(57)
    for k_, z_ in enumerate((0.0315, 0.0115)):
        tracks.marks(f'Marks_{k_}', [([(s_ * 3.5, y_ + rk.normal(0, 0.8)), (0.0, y_ + rk.normal(0, 1.2)), (-s_ * 3.5, y_ + rk.normal(0, 2.2))], n_) for (y_, s_, n_) in CROSSINGS if (y_ < -490) == (k_ == 0)],
                     coll('Marks', root), seed=31 + k_, z=z_)
    people.FOOTFALL.extend(ming.footpaths() + yards.FOOT + yamen.FOOT + _world.get('garden_foot', []))
    # charcoal braziers in the 午門 forecourt, south of the 鳌山 crowd (after populate: their trodden
    # rings go into the footfall list it resets)
    dressing.braziers('Braziers', BRAZIERS, coll('Festival_fire', root), power=[25.0, 27.0, 24.0, 24.0, 125.0, 125.0])          # (below the lantern mountain, which is the light of that court: brighter, the bare snow round them outshone it and the faces beside them were masks; those before the gate light the foot of its wall)
    # bronze vats and incense burners in the main courtyards
    dressing.vats('Vats', [(-48, -150, 0), (48, -150, 0), (-30, 130, 0), (30, 130, 0), (-50, -280, 0), (50, -280, 0), (-23.5, Y['qianqing_men'] - 6.5, 0), (23.5, Y['qianqing_men'] - 6.5, 0)], C_main)
    dressing.objects('Incense', 'incense', [(-20, Y['huangji'] - 27.5, 8.13), (20, Y['huangji'] - 27.5, 8.13)], 0.0, C_main)
    sculpt.lions('Lions_HJM', 'bronze_lion', 12.0, Y['huangji_men'] - 24, C_main, scale=1.12)
    sculpt.lions('Lions_QQM', 'gilt_lion', 14.0, Y['qianqing_men'] - 14, C_main, scale=0.68)                 # 「乾清門外左右金獅二」
    return root, H
