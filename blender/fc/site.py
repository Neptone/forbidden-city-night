"""Site layout of the late-Ming (1627-1644) Forbidden City and its southern approach.
Metres, palace centre = origin, +y north, z = 0 at courtyard level.

Ming names: 皇極殿 (Qing 太和殿, rebuilt 1627), 中極殿 (中和殿), 建極殿 (保和殿),
皇極門 (太和門), 玄武門 (神武門), 承天門 (天安門), 大明門, 萬歲山 (景山).
"""
import zlib
import math
import numpy as np
import bpy
from .core import MB, box, boxz, cyl, lathe, sweep, prism, xform, coll, T, rng, instance, quat_z
from . import parts, hall, roof as roofm, mats, dressing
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
def red_wall(mb, p0, p1, h=6.5, t=1.4, coping=True, base=0.9, z=0.0):
    """Courtyard wall: red plaster, grey base, yellow-tiled coping (slots: 0 red, 1 base, 2 coping)."""
    parts.beam(mb, p0, p1, z, z + base, t + 0.1, 1)
    parts.beam(mb, p0, p1, z + base, z + h, t, 0)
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
        mb.add(V, F, UV=UV, mat=2)
        parts.beam(mb, p0, p1, z + h + 0.68, z + h + 0.95, 0.3, 2)


def wall_mats():
    return M_mat(['wall_red', 'wall_base', 'ridge_y'])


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


def snow_banks(mb, hw, y0, y1, z, mat, seed=0, skip=()):
    """Snow shovelled off the swept imperial way, heaped in low berms along both kerbs, broken
    where carts and feet crossed (each berm a separate tapered heap - no ribbon): cut square at
    the kerb by the shovel, a flat facet for every stroke of the blade; its crown a heap of
    thrown clods softened by the night's snow; slumping away from the path."""
    from .core import grid
    r = rng(seed)
    lo, hi = min(y0, y1), max(y0, y1)
    n = max(int((hi - lo) / 0.15), 2)
    ys = np.linspace(lo, hi, n)
    ph = r.uniform(0, 10, 4)
    us = np.linspace(0, 1, 17)
    # profile across a berm: a near-vertical face where the shovel cut it at the kerb, a lumpy
    # crown of thrown clods, then a long slump away from the path
    prof = np.where(us < 0.1, (us / 0.1) ** 0.45, 1.0) * (1 - (np.clip(us - 0.1, 0, None) / 0.9) ** 1.8)
    cut = np.clip(1 - us / 0.16, 0, 1)                           # (how much of the stroke facet each column takes)
    for sx in (-1, 1):
        keep = np.ones(n, bool)
        for (a, b) in skip:
            keep &= ~((ys > a) & (ys < b))
        keep &= (np.sin(ys / 11.0 + ph[2] + 2 * sx) + 0.7 * np.sin(ys / 3.7 + ph[1] * sx) + r.uniform(-0.3, 0.3, n)) > -1.5
        # height and spread wander smoothly along the berm (no per-row noise: that read as coral)
        q = r.uniform(0, 2 * np.pi, 6)
        amp = (0.26 + 0.09 * np.sin(ys / 6.0 + ph[0] + sx) + 0.05 * np.sin(ys / 1.9 + ph[1])) * \
            (1 + 0.2 * np.sin(ys / 2.3 + q[0]) + 0.1 * np.sin(ys / 0.95 + q[1]))
        wid = 1.05 + 0.35 * np.sin(ys / 5.0 + ph[3] + sx) + 0.1 * np.sin(ys / 1.7 + q[2])
        # the strokes of the blade along the kerb, each 0.3-0.45 m: its cut set a little in or out
        # of the line and skewed a little, so the face is a row of flat facets with small steps
        edges = lo - 0.4 + np.cumsum(r.uniform(0.3, 0.45, int((hi - lo) / 0.3) + 4))
        sid = np.searchsorted(edges, ys)
        mid = np.r_[lo - 0.2, 0.5 * (edges[1:] + edges[:-1]), hi + 0.2][np.clip(sid, 0, len(edges))]
        f_off = r.uniform(-0.045, 0.045, len(edges) + 1)[np.clip(sid, 0, len(edges))] + \
            r.uniform(-0.14, 0.14, len(edges) + 1)[np.clip(sid, 0, len(edges))] * (ys - mid)
        runs, cur = [], []
        for k in range(n):
            if keep[k]:
                cur.append(k)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 23:                                        # (no stubs: they read as lumps)
                continue
            m_ = len(run)
            taper = np.sin(np.linspace(0, np.pi, m_)) ** 0.6          # each heap rises and falls away
            P = np.zeros((m_, len(us), 3))
            for a, k in enumerate(run):
                x0 = sx * (hw + 0.04 + f_off[k] * cut)
                xs = x0 + sx * us * wid[k] * (0.55 + 0.45 * taper[a])
                yy = ys[k]
                lump = 0.55 * np.sin(yy / 0.85 + q[3] + 2.6 * us) * np.sin(yy / 0.53 + q[4] - 1.9 * us) + \
                    0.45 * np.sin(yy / 1.6 + q[5] + 4.1 * us)
                hgt = amp[k] * taper[a] * prof * (1 + 0.16 * lump * np.clip((us - 0.06) / 0.1, 0, 1))
                P[a, :, 0] = xs
                P[a, :, 1] = yy + 0.03 * np.sin(yy / 1.3 + q[0] + 3 * us)
                P[a, :, 2] = z + hgt - 0.02
            # clods thrown off the shovel onto the crown and down the slump: squarish lumps a hand
            # or two across, rounded by the night's snow, the bigger ones near the kerb
            yr0, yr1 = ys[run[0]], ys[run[-1]]
            K = int((yr1 - yr0) * 5.5)
            cyy = r.uniform(yr0, yr1, K)
            cu = r.uniform(0.12, 0.85, K) ** 1.2
            cr = r.uniform(0.09, 0.24, K) * (1.15 - 0.4 * cu)
            ch = cr * r.uniform(0.35, 0.75, K)
            ca = r.uniform(0, np.pi, K)
            for kk in range(K):
                a0 = max(0, int(np.searchsorted(ys[run], cyy[kk] - cr[kk] * 1.3)))
                a1 = min(m_, int(np.searchsorted(ys[run], cyy[kk] + cr[kk] * 1.3)) + 1)
                if a1 <= a0:
                    continue
                blk = P[a0:a1]
                ac = min(max(int(np.searchsorted(ys[run], cyy[kk])), 0), m_ - 1)
                xc = P[ac, 0, 0] + sx * cu[kk] * abs(P[ac, -1, 0] - P[ac, 0, 0])
                dx_, dy_ = blk[..., 0] - xc, blk[..., 1] - cyy[kk]
                c_, s_ = math.cos(ca[kk]), math.sin(ca[kk])
                ex, ey = np.abs(c_ * dx_ + s_ * dy_) / cr[kk], np.abs(-s_ * dx_ + c_ * dy_) / cr[kk]
                d4 = (ex ** 3 + ey ** 3) ** (1 / 3)
                tp = taper[a0:a1, None]
                blk[..., 2] += ch[kk] * tp * np.clip(1 - d4 ** 2, 0, 1) ** 0.6
            grid(mb, P, mat=mat, smooth=True, flip=(sx > 0))


def simple_platform(mb, cx, cy, hx, hy, h, mat_side=0, mat_top=1, xumi=True):
    poly = parts.rect(cx, cy, hx, hy)
    if xumi and h > 0.6:
        parts.poly_profile(mb, poly, parts.XUMI, 0, h, mat_side, scale_o=min(h, 2.0))
    else:
        parts.poly_profile(mb, poly, [(0, 0), (0, 1)], 0, h, mat_side)
    parts.poly_cap(mb, poly, h, mat_top)
    return poly


def stair(mb, cx, cy_edge, z0, z1, width, direction=-1, yulu=0.0, mat=0, rot=0.0, pivot=(0, 0)):
    M = None
    if rot:
        M = T(pivot[0], pivot[1], 0, rot) @ T(-pivot[0], -pivot[1], 0)
    return parts.stairs(mb, cx, cy_edge, z0, z1, width, direction=direction, yulu=yulu, mat=mat, yulu_mat=mat, M=M)


# ───────────────────────────────────────────────────────────── hall presets (Ming)
def build_halls(C):
    H = {}
    # ---------------- 皇極殿 (1627 rebuild; 9 bays + 斜廊, 重檐庑殿) on the 三台
    H['huangji'] = Hall('Huangji_Dian', 0, Y['huangji'], 8.13, bw=[5.6, 6.6, 7.0, 7.0, 8.4, 7.0, 7.0, 6.6, 5.6], bd=[5.6, 8.0, 8.4, 8.0, 5.6],
                        ch=7.8, roof='wudian', double=True, gallery='around', dg=(3, 0.12), dg2=(3, 0.135), ove=2.4, ove2=2.9,
                        plaque='huangji_dian', beasts=9, push=1.6, glow=0.1, tm=(1.05, 1.5), steps='f', slopes=(0.5, 0.65, 0.8, 0.95, 1.1)).build(C)
    # ---------------- 中極殿: square, single-eave pyramid with gilt finial
    H['zhongji'] = Hall('Zhongji_Dian', 0, Y['zhongji'], 8.13, bw=[4.2, 5.0, 5.4, 5.0, 4.2], bd=[4.2, 5.0, 5.4, 5.0, 4.2], ch=6.6,
                        roof='zanjian', gallery='around', dg=(2, 0.1), ove=2.2, plaque='zhongji_dian', beasts=7, finial=True, tm=(1.05, 1.5), steps='',
                        glow=0.08, doors=5, slopes=(0.42, 0.58, 0.8, 1.06, 1.36)).build(C)
    # ---------------- 建極殿: 9 bays, 重檐歇山
    H['jianji'] = Hall('Jianji_Dian', 0, Y['jianji'], 8.13, bw=[4.6, 5.2, 5.6, 5.8, 7.2, 5.8, 5.6, 5.2, 4.6], bd=[4.6, 5.4, 5.6, 5.4, 4.6],
                       ch=7.0, roof='xieshan', double=True, gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.6,
                       plaque='jianji_dian', beasts=9, glow=0.1, tm=(1.05, 1.5), steps='b', slopes=(0.5, 0.65, 0.8, 0.95, 1.05)).build(C)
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
                      gallery='around', dg=(2, 0.09), dg2=(2, 0.1), ove=1.8, ove2=2.1, plaque='qinan_dian', beasts=7, glow=0.3, top_t=0.72).build(C)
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
    for k in range(3):
        poly = parts.offset_poly(poly0, -4.2 * k)
        z0 = th * k
        parts.poly_profile(mb, poly, parts.XUMI, z0, th, 0, scale_o=2.3)     # deep enough to draw shadow lines
        parts.poly_cap(mb, poly, z0 + th, 1)
        rp = parts.offset_poly(poly, -0.35)
        rails += parts.railing(f'Santai_rail_{k}', rp, z0 + th, C, spacing=1.55, gaps=gaps)
    rb = MB()
    for (cx, wd, yl, dirn) in groups:
        ys = Y['santai_s'] if dirn < 0 else Y['santai_n']
        edges = [ys - dirn * 4.2 * k for k in range(3)]
        ext = wd / 2 + 0.35
        ystart = edges[2]
        pts = [(edges[2] - dirn * 0.35, th * 3)]
        for k in (2, 1, 0):
            zt, zb = th * (k + 1), th * k
            parts.stairs(mb, cx, ystart, zb, zt, wd, direction=dirn, yulu=yl, mat=0, yulu_mat=3, riser_mat=2, run_per_step=run, rise=rise)
            yfoot = ystart + dirn * L
            pts += [(ystart, zt), (yfoot, zb)] if k < 2 else [(yfoot, zb)]
            if k > 0:
                yland = yfoot + dirn * 1.6
                # landing on tier k-1: from its edge out to 1.6 m beyond the foot of this flight
                ya, yb = sorted((edges[k - 1] - dirn * 0.5, yland))
                lp = parts.rect(cx, (ya + yb) / 2, ext, (yb - ya) / 2)
                parts.poly_profile(mb, lp, parts.XUMI, th * (k - 1), th, 0, scale_o=1.2)
                parts.poly_cap(mb, lp, zb, 1)
                ystart = yland
        for sx in (-1, 1):
            parts.stair_rail(rb, cx + sx * (wd / 2 + 0.175), pts)
    rb.obj('Santai_stair_rails', [mats.mat('marble')], C)
    ob = mb.obj('Santai', M_mat(['marble', 'pave', 'marble_riser', 'yulu']), C)
    return ob


# ───────────────────────────────────────────────────────────── platforms for halls/gates
def hall_platforms(C, H):
    mb = MB()
    # 皇極門 须弥座 platform with stairs (3 south + 3 north)
    simple_platform(mb, 0, Y['huangji_men'], 36, 16.5, 3.44, 0, 1)
    parts.railing('HJM_rail', parts.offset_poly(parts.rect(0, Y['huangji_men'], 36, 16.5), -0.3), 3.44, C, spacing=1.5,
                  gaps=[(-6.675, 6.675, -400, 400), (-21.675, -15.325, -400, 400), (15.325, 21.675, -400, 400)])
    for d, ye in ((-1, Y['huangji_men'] - 16.5), (1, Y['huangji_men'] + 16.5)):
        parts.stairs(mb, 0, ye, 0, 3.44, 13, direction=d, yulu=4.0, mat=0, yulu_mat=3, riser_mat=2, run_per_step=0.34)
        for sx in (-1, 1):
            parts.stairs(mb, sx * 18.5, ye, 0, 3.44, 6, direction=d, mat=0, riser_mat=2, run_per_step=0.34)
    # flank gates
    for sx in (1, -1):
        simple_platform(mb, sx * 72, Y['huangji_men'], 10, 6.5, 1.5, 0, 1)
        for d in (-1, 1):
            parts.stairs(mb, sx * 72, Y['huangji_men'] + d * 6.5, 0, 1.5, 6, direction=d, mat=0, riser_mat=2)
    # 乾清門 platform + stairs + 丹陛 raised walkway to 乾清宮
    simple_platform(mb, 0, Y['qianqing_men'], 18, 9.5, 1.5, 0, 1)
    parts.railing('QQM_rail', parts.offset_poly(parts.rect(0, Y['qianqing_men'], 18, 9.5), -0.3), 1.5, C,
                  gaps=[(-6.175, 6.175, -400, Y['qianqing_men']), (-5.8, 5.8, Y['qianqing_men'], 400)])
    parts.stairs(mb, 0, Y['qianqing_men'] - 9.5, 0, 1.5, 12, direction=-1, yulu=3.5, mat=0, yulu_mat=3, riser_mat=2)
    # 后三宫 shared platform (乾清宮 / 交泰殿 / 坤寧宮 sit on one I-shaped platform in the Ming layout)
    poly = [(-32, 140), (32, 140), (32, 178), (12, 178), (12, 222), (30, 222), (30, 258), (-30, 258), (-30, 222), (-12, 222), (-12, 178), (-32, 178)]
    parts.poly_profile(mb, poly, parts.XUMI, 0, 2.9, 0, scale_o=1.6)
    parts.poly_cap(mb, poly, 2.9, 1)
    parts.railing('HSG_rail', parts.offset_poly(np.array(poly, float), -0.3), 2.9, C, gaps=[(-5.8, 5.8, 100, 145), (-5.175, 5.175, 250, 300)])
    # 丹陛橋 from 乾清門 to the platform
    boxz(mb, -6, Y['qianqing_men'] + 9.5, 0, 6, 140, 1.5, mat=0)
    V = np.array([(-6, 128, 1.5), (6, 128, 1.5), (6, 140, 2.9), (-6, 140, 2.9)])
    mb.add(V, [(0, 1, 2, 3)], mat=1)
    parts.railing('Danbi_rail_w', [(-5.8, Y['qianqing_men'] + 10), (-5.8, 127)], 1.5, C, closed=False, chishou=False)
    parts.railing('Danbi_rail_e', [(5.8, Y['qianqing_men'] + 10), (5.8, 127)], 1.5, C, closed=False, chishou=False)
    parts.stairs(mb, 0, 258, 0, 2.9, 10, direction=1, mat=0, riser_mat=2)
    # 坤寧門 platform
    simple_platform(mb, 0, Y['kunning_men'], 10, 6, 0.9, 0, 1, xumi=False)
    # 欽安殿 platform with railings
    simple_platform(mb, 0, Y['qinan'], 17, 11, 1.6, 0, 1)
    parts.railing('QA_rail', parts.offset_poly(parts.rect(0, Y['qinan'], 17, 11), -0.3), 1.6, C, gaps=[(-3.175, 3.175, 0, 330)])
    parts.stairs(mb, 0, Y['qinan'] - 11, 0, 1.6, 6, direction=-1, mat=0, riser_mat=2)
    # 文樓 / 武樓 platforms
    for sx in (1, -1):
        simple_platform(mb, sx * 112, -205, 10, 20, 1.5, 0, 1)
        simple_platform(mb, sx * 86, -392, 7, 9, 1.2, 0, 1, xumi=False)
        simple_platform(mb, sx * 118, Y['qianqing_men'] - 4, 6.5, 8, 1.0, 0, 1, xumi=False)
    # balustrades down the 垂带 of the main stairs, ending in 抱鼓石 drum stones
    rb = MB()

    def flight_rails(cx, wd, ye, z1, d, inset=0.3, run=0.32, rise=0.15):
        Lf = max(1, int(round(z1 / rise))) * run
        for sx in (-1, 1):
            parts.stair_rail(rb, cx + sx * (wd / 2 + 0.175), [(ye - d * inset, z1), (ye + d * Lf, 0.0)])
    for d, ye in ((-1, Y['huangji_men'] - 16.5), (1, Y['huangji_men'] + 16.5)):
        flight_rails(0, 13, ye, 3.44, d, run=0.34)
        for sx in (-1, 1):
            flight_rails(sx * 18.5, 6, ye, 3.44, d, run=0.34)
    flight_rails(0, 12, Y['qianqing_men'] - 9.5, 1.5, -1)
    flight_rails(0, 10, 258, 2.9, 1)
    flight_rails(0, 6, Y['qinan'] - 11, 1.6, -1)
    for sx in (-1, 1):            # 丹陛 ramp up to the 后三宫 platform
        parts.stair_rail(rb, sx * 5.8, [(127.0, 1.5), (140.3, 2.9)], drum=False)
    rb.obj('Platform_stair_rails', [mats.mat('marble')], C)
    mb.obj('Platforms', M_mat(['marble', 'pave', 'marble_riser', 'yulu']), C)


# ───────────────────────────────────────────────────────────── palace walls, gates, corner towers
def palace_wall(C):
    """紫禁城 wall: 10 m, battered, red; crenellated outer parapet; inner parapet."""
    mb = MB()
    hb, ht = 8.6 / 2, 6.66 / 2  # half thickness base/top
    X, Yw = WALL_X - hb, WALL_Y - hb  # centreline
    # loops with gate gaps: south (午門), north (玄武門), east (東華門), west (西華門)
    def seg(p0, p1, gaps):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        L = np.linalg.norm(p1 - p0)
        u = (p1 - p0) / L
        s = 0
        for g0, g1 in sorted(gaps) + [(L, L)]:
            if g0 - s > 1:
                _wall_piece(mb, p0 + u * s, p0 + u * g0, hb, ht)
            s = g1
    # south wall: gap for 午門 platform (x ±63)
    seg((-X, -Yw), (X, -Yw), [(X - 63, X + 63)])
    seg((X, -Yw), (X, Yw), [(Yw - 335 - 14, Yw - 335 + 14)])  # 東華門 at y=-335
    seg((X, Yw), (-X, Yw), [(X - 22, X + 22)])  # 玄武門 x ±22
    seg((-X, Yw), (-X, -Yw), [(Yw + 335 - 14, Yw + 335 + 14)])
    mb.obj('Palace_Wall', M_mat(['wall_red', 'brick_gray', 'ridge_y', 'pave']), C)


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
    UV = []
    for f in F:
        for i in f:
            v = V[i]
            UV.append((np.dot(v[:2] - a, u), v[2]))
    mb.add(V, F, UV=UV, mat=0)
    # walkway top paving
    # outer crenellated parapet (垛口)
    o0 = a + n * (ht - 0.3)
    o1 = b + n * (ht - 0.3)
    parts.beam(mb, o0, o1, H, H + 1.0, 0.6, 0)
    k = int(L / 4.0)
    for i in range(k):
        s0 = (i + 0.2) / k * L
        s1 = (i + 0.75) / k * L
        parts.beam(mb, o0 + u * s0, o0 + u * s1, H + 1.0, H + 1.9, 0.6, 0)
        parts.beam(mb, o0 + u * s0 - u * 0.05, o0 + u * s1 + u * 0.05, H + 1.9, H + 2.05, 0.75, 1)
    # inner parapet (宇墙)
    i0 = a - n * (ht - 0.25)
    i1 = b - n * (ht - 0.25)
    parts.beam(mb, i0, i1, H, H + 1.1, 0.5, 0)
    parts.beam(mb, i0, i1, H + 1.1, H + 1.25, 0.65, 1)


def gate_tower(C, name, x, y, rz, plat, tower, arches, plaque=None, plat_mat='wall_red', parapet=True):
    """Platform with arched tunnels + tower hall on top. plat=(hx,hy,h)."""
    hx, hy, h = plat
    mb = MB()
    M = T(x, y, 0, rz)
    parts.gate_platform(mb, hx, hy, h, arches, 0, 1, 2, batter=0.03 * h, M=M, parapet=parapet, mat_cap=3, door_at=0.5, mat_door=4,
                        mat_base=5, mat_snow=6)
    mb.obj(name + '_platform', M_mat([plat_mat, 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow']), C)
    t = dict(tower)
    t.setdefault('plaque', plaque)
    hh = Hall(name + '_tower', x, y, h + 0.5, rz=rz, **t).build(C)
    # tower base platform (low)
    mb2 = MB()
    xs, ys = hh.xs, hh.ys
    simple_platform(mb2, 0, 0, xs[-1] + 1.6, ys[-1] + 1.6, 0.5, 0, 1, xumi=False)
    ob = mb2.obj(name + '_tplat', M_mat(['marble', 'pave']), C)
    ob.matrix_world = T(x, y, h, rz)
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
                        square_front=True, door_at=0.4, mat_door=4, mat_base=5, mat_snow=6)
    # arms
    for sx in (-1, 1):
        cx = sx * 50.5
        parts.gate_platform(mb, 12.5, 35, h, [], 0, 1, 2, batter=0.35, M=T(cx, -541.5, 0), parapet=True, mat_cap=3, mat_base=5, mat_snow=6)
    mb.obj('Wumen_platform', M_mat(['wall_red', 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow']), C)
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
    r2.build(rb, M=None)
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
def jinshui_inner(C):
    mb = MB()
    xs = np.linspace(-92, 92, 60)
    yc = -340 - 30 * (1 - (xs / 92) ** 2)  # bow toward the south
    w = 12.0
    depth = 3.2
    # channel: walls + ice
    L = np.stack([xs, yc + w / 2], 1)
    R = np.stack([xs, yc - w / 2], 1)
    for side, line in ((1, L), (-1, R)):
        for a, b in zip(line[:-1], line[1:]):
            parts.beam(mb, a, b, -depth, 0.0, 0.6, 0)
    # ice surface
    V = []
    for (x, y) in zip(xs, yc):
        V += [(x, y - w / 2 + 0.3, -depth + 0.6), (x, y + w / 2 - 0.3, -depth + 0.6)]
    V = np.array(V)
    n = len(xs)
    F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n - 1)]
    mb.add(V, F, UV=[(V[j][0], V[j][1]) for f in F for j in f], mat=1)
    # marble railings along both banks with gaps at bridges
    bridges = [0.0, -12.0, 12.0, -23.0, 23.0]
    bw = [7.0, 5.0, 5.0, 4.0, 4.0]
    gaps = [(bx - wd / 2 - 0.6, bx + wd / 2 + 0.6, -500, -200) for bx, wd in zip(bridges, bw)]
    for side in (1, -1):
        pts = [(x, y + side * (w / 2 + 0.3)) for x, y in zip(xs[::3], yc[::3])]
        parts.railing(f'JS_rail_{side}', pts, 0.0, C, closed=False, chishou=False, gaps=gaps, scale=0.85)
    # arched bridges
    for bx, wd in zip(bridges, bw):
        y0 = -340 - 30 * (1 - (bx / 92) ** 2)
        _bridge(mb, C, bx, y0, wd, w + 4.0, 1.4, f'JSB_{int(bx)}')
    mb.obj('Jinshui_inner', M_mat(['marble', 'ice']), C)


def _bridge(mb, C, x, y, wd, span, rise, name, M=None, rail=True):
    """Single-arch marble bridge along y."""
    ys = np.linspace(-span / 2, span / 2, 17)
    zs = rise * np.cos(ys / (span / 2) * math.pi / 2) ** 0.8
    top = [(x - wd / 2, y + yy, z) for yy, z in zip(ys, zs)]
    for sx in (-1, 1):
        pts = np.array([(x + sx * wd / 2, y + yy, z) for yy, z in zip(ys, zs)])
        bot = pts.copy()
        bot[:, 2] = np.minimum(zs - 0.7 - 1.6 * np.cos(ys / (span / 2) * math.pi / 2), -0.5)
        P = np.stack([pts, bot], 1)
        from .core import grid
        grid(mb, P, mat=0, smooth=False, flip=(sx < 0))
    # deck
    D = np.array([[(x - wd / 2, y + yy, z), (x + wd / 2, y + yy, z)] for yy, z in zip(ys, zs)])
    from .core import grid
    grid(mb, D, mat=0, smooth=True)
    if rail:
        for sx in (-1, 1):
            pts = [(x + sx * (wd / 2 - 0.15), y + yy) for yy in ys[::4]]
            # railings follow the arch: place posts with z from the deck
            for i, yy in enumerate(ys[::4]):
                pass
            parts.railing(f'{name}_rail{sx}', [(x + sx * (wd / 2 - 0.15), y - span / 2), (x + sx * (wd / 2 - 0.15), y + span / 2)],
                          float(rise * 0.55), C, closed=False, chishou=False, scale=0.85, spacing=1.8)


# ───────────────────────────────────────────────────────────── southern approach
def south_axis(C):
    H = {}
    # 端門: like 承天門 (9 x 5, 重檐歇山) on a 12 m red platform with 5 arches
    H['duan'] = gate_tower(C, 'Duan_Men', 0, Y['duan'], 0.0, (60, 15, 12.0),
                           dict(bw=[4.6, 5.4, 5.8, 6.2, 8.0, 6.2, 5.8, 5.4, 4.6], bd=[4.4, 5.2, 5.6, 5.2, 4.4], ch=6.8, roof='xieshan', double=True,
                                gallery='around', dg=(2, 0.1), dg2=(3, 0.11), ove=2.0, ove2=2.5, beasts=9, glow=0.1, doors=5),
                           [(0, 6.0, 7.0), (-14, 5.0, 6.0), (14, 5.0, 6.0), (-27, 4.2, 5.0), (27, 4.2, 5.0)], plaque='duan_men')
    # 承天門 as rebuilt by 蒯祥 in 1465 (burnt 1644; the nine-bay 天安門 is the Qing rebuild of 1651):
    # 面闊五間、進深三間, 重檐歇山, on a 13 m platform with 5 arches
    H['chengtian'] = gate_tower(C, 'Chengtian_Men', 0, Y['chengtian'], 0.0, (60, 20, 13.0),
                                dict(bw=[7.4, 8.2, 9.4, 8.2, 7.4], bd=[6.2, 7.6, 6.2], ch=7.8, roof='xieshan',
                                     double=True, gallery='around', dg=(2, 0.11), dg2=(3, 0.12), ove=2.2, ove2=2.7, beasts=9, glow=0.12, doors=5),
                                [(0, 6.5, 7.5), (-14, 5.5, 6.5), (14, 5.5, 6.5), (-27, 4.5, 5.5), (27, 4.5, 5.5)], plaque='chengtian_men')
    # 大明門: single-storey three-arch gate, 单檐歇山 (brick, red)
    mb = MB()
    parts.gate_platform(mb, 20, 9, 9.0, [(0, 5.0, 4.6), (-11, 4.2, 4.0), (11, 4.2, 4.0)], 0, 1, 2, batter=0.2, M=T(0, Y['daming'], 0),
                        parapet=False, door_at=0.5, mat_door=3, mat_base=4)
    mb.obj('Daming_body', M_mat(['wall_red', 'brick_gray', 'pave', 'gate_door', 'marble']), C)
    rb = MB()
    roofm.Roof('xieshan', 23.0, 12.0, 9.4, 2.0, scale=0.9, beasts=7).build(rb, M=T(0, Y['daming'], 0))
    rb.obj('Daming_roof', roofm.roof_mats('y'), C)
    mbp = MB()
    # plaque board on 大明門
    from .hall import body_mats
    V = np.array([(-1.6, Y['daming'] - 9.3, 5.9), (1.6, Y['daming'] - 9.3, 5.9), (1.6, Y['daming'] - 9.2, 8.6), (-1.6, Y['daming'] - 9.2, 8.6)])
    mbp.add(V, [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=0)
    mbp.obj('Daming_plaque', [mats.plaque_mat('daming_men')], C)
    # 長安左門 / 長安右門 at the ends of the T crossbar
    for sx, nm in ((1, 'Changan_Zuo'), (-1, 'Changan_You')):
        mb = MB()
        parts.gate_platform(mb, 16, 7, 8.0, [(0, 4.6, 4.2), (-9, 3.8, 3.6), (9, 3.8, 3.6)], 0, 1, 2, batter=0.2, M=T(sx * 232, Y['tianjie'], math.pi / 2),
                            parapet=False, door_at=0.5, mat_door=3, mat_base=4)
        mb.obj(nm + '_body', M_mat(['wall_red', 'brick_gray', 'pave', 'gate_door', 'marble']), C)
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
    wall_loop(mb, [(-52, Y['daming'] + 9), (-52, Y['tianjie'] - 22), (-232, Y['tianjie'] - 22), (-232, Y['tianjie'] + 22),
                   (-60, Y['tianjie'] + 22), (-60, Y['chengtian'] - 20)], h=6.0, closed=False)
    wall_loop(mb, [(52, Y['daming'] + 9), (52, Y['tianjie'] - 22), (232, Y['tianjie'] - 22), (232, Y['tianjie'] + 22),
                   (60, Y['tianjie'] + 22), (60, Y['chengtian'] - 20)], h=6.0, closed=False)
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
            parts.beam(mb, (a, Y['wai_jinshui'] + side * w / 2), (b, Y['wai_jinshui'] + side * w / 2), -3.0, 0.0, 0.6, 0)
    paving(mb, -232, Y['wai_jinshui'] - w / 2 + 0.3, 232, Y['wai_jinshui'] + w / 2 - 0.3, -2.4, 1)
    bxs = [0, -11, 11, -21, 21, -60, 60]
    bws = [7.5, 6.0, 6.0, 5.0, 5.0, 5.0, 5.0]
    for bx, bw_ in zip(bxs, bws):
        _bridge(mb, C, bx, Y['wai_jinshui'], bw_, w + 4, 1.5, f'WJB_{bx}')
    gaps = [(bx - wd / 2 - 0.6, bx + wd / 2 + 0.6, -5000, 5000) for bx, wd in zip(bxs, bws)]
    for side in (1, -1):
        parts.railing(f'WJ_rail_{side}', [(-232, Y['wai_jinshui'] + side * (w / 2 + 0.3)), (232, Y['wai_jinshui'] + side * (w / 2 + 0.3))], 0.0, C,
                      closed=False, chishou=False, gaps=gaps, scale=0.85)
    mb.obj('Jinshui_outer', M_mat(['marble', 'ice']), C)
    dressing.objects('Huabiao_S', 'huabiao', [(-34, Y['chengtian'] - 62, 0), (34, Y['chengtian'] - 62, 0)], 0.0, C)
    dressing.objects('Huabiao_N', 'huabiao', [(-34, Y['chengtian'] + 40, 0), (34, Y['chengtian'] + 40, 0)], math.pi, C)
    dressing.objects('Lions_CT', 'lion_stone', [(-16, Y['chengtian'] - 52, 0), (16, Y['chengtian'] - 52, 0)], [-math.pi / 2, -math.pi / 2], C)
    return H


def zhengyang(C):
    """正陽門 city gate with 箭樓 and 甕城, and the inner-city south wall."""
    y = Y['zhengyang']
    gate_tower(C, 'Zhengyang_Men', 0, y, 0.0, (50, 16, 13.0),
               dict(bw=[4.6, 5.6, 6.0, 7.0, 6.0, 5.6, 4.6], bd=[4.6, 6.0, 4.6], ch=7.0, roof='xieshan', double=True, gallery='around',
                    dg=(2, 0.1), dg2=(2, 0.11), ove=2.0, ove2=2.4, beasts=7, glow=0.1, doors=3, tile='g' if False else 'y'),
               [(0, 6.0, 7.0)], plaque='zhengyang_men', plat_mat='brick_gray')
    mb = MB()
    # 箭樓 fortress block with arrow windows
    yj = y - 118
    boxz(mb, -40, yj - 14, 0, 40, yj + 14, 13.0, mat=0)
    boxz(mb, -31, yj - 10, 13.0, 31, yj + 10, 26.0, mat=0)
    for row in range(4):
        for i in range(12):
            boxz(mb, -28 + i * 5.1, yj - 10.08, 14.0 + row * 3.0, -27.0 + i * 5.1, yj - 9.9, 15.2 + row * 3.0, mat=2)
    # 甕城 walls
    wall_pts = [(-50, y - 16), (-70, y - 60), (-50, yj - 14), (50, yj - 14), (70, y - 60), (50, y - 16)]
    for a, b in zip(wall_pts[:-1], wall_pts[1:]):
        _wall_piece_gray(mb, a, b)
    # inner-city south wall east and west
    _wall_piece_gray(mb, (-50, y), (-3300, y), H=12.0)
    _wall_piece_gray(mb, (50, y), (3300, y), H=12.0)
    mb.obj('Zhengyang_misc', M_mat(['brick_gray', 'pave', 'black']), C)
    rb = MB()
    roofm.Roof('xieshan', 33.0, 12.0, 27.5, 1.8, scale=0.9, beasts=7).build(rb, M=T(0, yj, 0))
    rb.obj('Jianlou_roof', roofm.roof_mats('gray'), C)


def _wall_piece_gray(mb, a, b, H=11.0, hb=7.0, ht=5.5):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    L = np.linalg.norm(d)
    u = d / L
    n = np.array([u[1], -u[0]])
    V = np.array([(*(a + n * hb), 0), (*(b + n * hb), 0), (*(b + n * ht), H), (*(a + n * ht), H),
                  (*(a - n * hb), 0), (*(b - n * hb), 0), (*(b - n * ht), H), (*(a - n * ht), H)], float)
    F = [(0, 1, 2, 3), (5, 4, 7, 6), (3, 2, 6, 7), (4, 0, 3, 7), (1, 5, 6, 2)]
    UV = [(np.dot(V[i][:2] - a, u), V[i][2]) for f in F for i in f]
    mb.add(V, F, UV=UV, mat=0)
    o0, o1 = a + n * (ht - 0.3), b + n * (ht - 0.3)
    parts.beam(mb, o0, o1, H, H + 1.0, 0.6, 0)
    k = int(L / 4.5)
    for i in range(k):
        s0, s1 = (i + 0.2) / k * L, (i + 0.72) / k * L
        parts.beam(mb, o0 + u * s0, o0 + u * s1, H + 1.0, H + 1.9, 0.6, 0)


# ───────────────────────────────────────────────────────────── 太廟 / 社稷壇
def taimiao(C):
    cx, cy = 240.0, -800.0
    mb = MB()
    wall_loop(mb, [(100, -1085), (380, -1085), (380, -585), (100, -585)], h=7.0, gaps=[(3, 230, 250)])
    wall_loop(mb, [(170, -905), (310, -905), (310, -645), (170, -645)], h=6.0, gaps=[(0, 62, 78)])
    mb.obj('Taimiao_walls', wall_mats(), C)
    mb = MB()
    poly = parts.rect(cx, cy, 44, 22)
    for k in range(3):
        p = parts.offset_poly(np.array(poly, float), -3.0 * k)
        parts.poly_profile(mb, p, parts.XUMI, 1.1 * k, 1.1, 0, scale_o=1.0)
        parts.poly_cap(mb, p, 1.1 * (k + 1), 1)
    for k in range(3):
        parts.stairs(mb, cx, cy - 22 + 3.0 * k, 1.1 * k, 1.1 * (k + 1), 10, direction=-1, yulu=3.0, mat=0, yulu_mat=3, riser_mat=2)
    simple_platform(mb, cx, -740, 34, 14, 1.8, 0, 1)
    simple_platform(mb, cx, -690, 34, 14, 1.8, 0, 1)
    simple_platform(mb, cx, -878, 18, 8, 1.4, 0, 1)
    mb.obj('Taimiao_plat', M_mat(['marble', 'pave', 'marble_riser', 'yulu']), C)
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
def compound(C, name, cx, cy, w, d, front='south', hall_bays=5, side_halls=True, rear=True, glow=0.6, seed=0, tile='y'):
    """Generic walled courtyard palace: gate, front hall, rear hall, side halls."""
    mb = MB()
    hx, hy = w / 2, d / 2
    rz = 0.0 if front == 'south' else math.pi
    sgn = 1 if front == 'south' else -1
    pts = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
    seg_idx = 0 if front == 'south' else 2
    wall_loop(mb, pts, h=5.5, t=1.2, gaps=[(seg_idx, hx - 4, hx + 4)])
    paving(mb, cx - hx + 1, cy - hy + 1, cx + hx - 1, cy + hy - 1, 0.02, 3)
    mb.obj(name + '_walls', wall_mats() + [mats.mat('pave')], C)
    r = rng(seed)
    bay = 3.6 + r.uniform(-0.2, 0.3)
    bws = [bay] * hall_bays
    bws[hall_bays // 2] += 0.8
    Hall(name + '_gate', cx, cy - sgn * (hy - 2.5), 0.6, rz=rz, bw=[3.0, 4.0, 3.0], bd=[2.8, 2.8], ch=4.0, roof='xuanshan', gallery='frontback',
         gate=True, doors=1, dg=None, ove=1.1, beasts=3, glow=0.0, paint='xuanzi', tile=tile).build(C)
    Hall(name + '_front', cx, cy - sgn * d * 0.08, 0.9, rz=rz, bw=bws, bd=[3.6, 4.6, 3.6], ch=4.8, roof='xieshan', gallery='front', dg=(1, 0.07),
         ove=1.5, beasts=5, glow=glow * r.uniform(0.4, 1.2), doors=3, tile=tile).build(C)
    if rear:
        Hall(name + '_rear', cx, cy + sgn * (hy - 9), 0.6, rz=rz, bw=bws, bd=[3.4, 4.2, 3.4], ch=4.4, roof='yingshan' if r.random() < 0.5 else 'xuanshan',
             gallery='front', dg=None, ove=1.2, beasts=3, glow=glow * r.uniform(0.3, 1.2), doors=3, paint='xuanzi', tile=tile).build(C)
    if side_halls:
        for sx in (-1, 1):
            Hall(name + f'_side{sx}', cx + sx * (hx - 7), cy - sgn * d * 0.2, 0.5, rz=(-sx * math.pi / 2), bw=[3.4] * 3, bd=[3.0, 3.6], ch=4.0,
                 roof='xuanshan', gallery='front', dg=None, ove=1.1, beasts=0, glow=glow * r.uniform(0.2, 1.0), doors=1, paint='xuanzi', tile=tile).build(C)


def palace_fill(C):
    """東西六宮 and other courtyard compounds; inner dividing walls."""
    k = 0
    # 東六宮 / 西六宮: 2 columns x 3 rows of ~50 m courtyards
    for sx in (1, -1):
        for col in range(2):
            for row in range(3):
                cx = sx * (100 + col * 56)
                cy = 160 + row * 62
                compound(C, f'Liugong_{sx}_{col}_{row}', cx, cy, 50, 54, seed=k % 3, glow=0.45)   # three patterns, shared
                k += 1
    # 乾東/西五所 (north of six palaces)
    for sx in (1, -1):
        for i in range(5):
            compound(C, f'Wusuo_{sx}_{i}', sx * (90 + i * 24), 395, 22, 40, rear=False, side_halls=False, seed=50 + i % 2, glow=0.25)
    # outer bands (慈慶宮, 慈寧宮, 內閣, 司禮監, storehouses...): dense low-poly courtyards (city.py)
    from . import city as citym
    citym.palace_fill(C)
    # inner dividing walls with lanes (長街)
    mb = MB()
    for sx in (1, -1):
        wall_loop(mb, [(sx * 66, Y['qianqing_men'] + 6), (sx * 66, 290)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 228, -460), (sx * 228, -354)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 228, -237), (sx * 228, 460)], h=7.0, closed=False, gaps=[(0, 357, 373)])
        wall_loop(mb, [(sx * 120, -470), (sx * 120, -304)], h=7.0, closed=False, gaps=[(0, 72, 84)])
        wall_loop(mb, [(sx * 122, -284), (sx * 122, 15)], h=7.0, closed=False)
        wall_loop(mb, [(sx * 122, 35), (sx * 122, 84)], h=7.0, closed=False)
    # courtyard south/north walls of 后三宫 and garden
    wall_loop(mb, [(-66, 290), (66, 290)], h=6.0, closed=False, gaps=[(0, 60, 72)])
    wall_loop(mb, [(-66, 440), (66, 440)], h=6.0, closed=False, gaps=[(0, 60, 72)])
    wall_loop(mb, [(-66, 290), (-66, 440)], h=6.0, closed=False)
    wall_loop(mb, [(66, 290), (66, 440)], h=6.0, closed=False)
    # 乾清門 courtyard walls connecting to galleries
    wall_loop(mb, [(-118, Y['qianqing_men'] + 6), (-10, Y['qianqing_men'] + 6)], h=7.0, closed=False)
    wall_loop(mb, [(10, Y['qianqing_men'] + 6), (118, Y['qianqing_men'] + 6)], h=7.0, closed=False)
    # 皇極門 line walls
    wall_loop(mb, [(-106.5, Y['huangji_men']), (-82, Y['huangji_men'])], h=7.0, closed=False)
    wall_loop(mb, [(82, Y['huangji_men']), (106.5, Y['huangji_men'])], h=7.0, closed=False)
    mb.obj('Inner_walls', wall_mats(), C)


# ───────────────────────────────────────────────────────────── garden (宮後苑)
def garden(C):
    mb = MB()
    # 堆秀山 rockery (Wanli 1583) at the north-east, with a small pavilion
    r = rng(21)
    for i in range(40):
        c = (r.uniform(20, 55), r.uniform(405, 432), r.uniform(0, 9))
        dressing._blob(mb, c, (r.uniform(2, 5), r.uniform(2, 4), r.uniform(2, 4)), r, mat=0, n=10)
    mb.obj('Duixiu_rock', [mats.mat('rock')], C)
    Hall('Yujing_Ting', 38, 420, 11.5, bw=[3.0], bd=[3.0], ch=2.8, roof='zanjian', gallery='none', dg=None, ove=0.9, finial=True, beasts=3,
         glow=0.4, doors=1).build(C)
    # pavilions (浮碧亭 / 澄瑞亭 style) — square pavilions on platforms
    for sx in (1, -1):
        Hall(f'Garden_ting_{sx}', sx * 40, 330, 0.8, bw=[2.4, 3.6, 2.4], bd=[2.4, 3.6, 2.4], ch=3.6, roof='xieshan', gallery='around', dg=(1, 0.06),
             ove=1.2, beasts=5, glow=0.3, doors=3).build(C)
        Hall(f'Garden_ting2_{sx}', sx * 42, 380, 0.6, bw=[5.0], bd=[5.0], ch=3.4, roof='zanjian', gallery='none', dg=(1, 0.06), ove=1.1,
             finial=True, beasts=3, glow=0.2, doors=1).build(C)
    # ancient cypress & pines
    P = []
    for x in np.arange(-58, 60, 9.0):
        for y in np.arange(298, 436, 9.0):
            if abs(x) < 20 and 335 < y < 368:
                continue
            if abs(x) < 4:
                continue
            if r.random() < 0.55:
                P.append((x + r.normal(0, 1.5), y + r.normal(0, 1.5), 0))
    P = np.array(P)
    sel = r.random(len(P)) < 0.6
    dressing.trees('Garden_cypress', P[sel], 'cypress', C, seed=3, scale=(0.6, 0.95))
    dressing.trees('Garden_pine', P[~sel], 'pine', C, seed=4, scale=(0.6, 0.9))
    # pebble paths: paving
    mb = MB()
    paving(mb, -66, 290, 66, 440, 0.02, 0)
    mb.obj('Garden_ground', [mats.mat('ground')], C)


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
    wall_loop(mb, [(-300, 620), (300, 620), (300, 960), (-300, 960)], h=6.0, gaps=[(0, 292, 308)])
    wall_loop(mb, [(-70, 572), (-12, 572)], h=5.5, closed=False)
    wall_loop(mb, [(12, 572), (70, 572)], h=5.5, closed=False)
    mb.obj('Wansui_walls', wall_mats(), C)
    Hall('Beishang_Men', 0, 572, 0.9, bw=[4.2, 4.6, 5.6, 4.6, 4.2], bd=[4.2, 4.2], ch=5.4, roof='xieshan', gallery='frontback',
         gate=True, doors=3, dg=(2, 0.08), ove=1.7, beasts=5, glow=0.0).build(C)
    Hall('Wansui_Men', 0, 620, 0.9, bw=[4.2, 5.4, 4.2], bd=[4.0, 4.0], ch=5.0, roof='xieshan', gallery='frontback',
         gate=True, doors=1, dg=(2, 0.08), ove=1.6, beasts=5, glow=0.0).build(C)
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
        if abs(x) < 80:
            continue
        G.append((x, y, 0.0))
    G = np.array(G)
    k = r.random(len(G))
    dressing.trees('Foot_pine', G[k < 0.45], 'pine', C, seed=16, scale=(0.75, 1.15))
    dressing.trees('Foot_cypress', G[(k >= 0.45) & (k < 0.7)], 'cypress', C, seed=17, scale=(0.7, 1.05))
    dressing.trees('Foot_bare', G[k >= 0.7], 'bare', C, seed=18, scale=(0.8, 1.3))
    distant_hills(C)
    moat_bounce(C)


def distant_hills(C):
    """西山 and the 燕山 front range: a dark ridge line low on the W, NW and N horizon (20-45 km),
    just enough to break the ruler-straight horizon through the haze."""
    from .core import grid
    r = rng(1644)
    az = np.radians(np.linspace(200.0, 420.0, 400))            # from SSW through W and N to ENE
    ph = r.uniform(0, 2 * math.pi, 6)
    a = np.degrees(az) % 360
    west = np.exp(-((((a - 285 + 180) % 360) - 180) / 45.0) ** 2)
    north = np.exp(-((((a - 10 + 180) % 360) - 180) / 40.0) ** 2)
    dist = 21000 + 24000 * north + 6000 * (1 - west)
    # an irregular ridge line: value noise in several octaves, folded so the crests are sharp and
    # the saddles round (no regular sine waves)
    def vnoise(n_ctrl, seed_):
        rr = rng(seed_)
        xs_ = np.linspace(az[0], az[-1], n_ctrl)
        return np.interp(az, xs_, rr.random(n_ctrl))
    ridge = 0.0
    for (nc, amp_, sd) in ((9, 0.5, 1), (23, 0.26, 2), (61, 0.14, 3), (157, 0.07, 4)):
        v = vnoise(nc, 1644 + sd)
        ridge = ridge + amp_ * (1 - np.abs(2 * v - 1)) ** 1.5
    hgt = (160 + 560 * west + 260 * north) * (0.35 + ridge)
    fade = np.clip((a - 200) / 25.0, 0, 1) * np.clip((420 - np.degrees(az)) / 25.0, 0, 1)
    hgt = hgt * fade + 5.0
    ks = np.linspace(0, 1, 6)
    P = np.zeros((len(az), len(ks), 3))
    for j, k in enumerate(ks):                                 # profile: crest at k=0, foot spreading outward/inward
        d = dist - 4000 * (1 - k) * (0.6 + 0.4 * west)
        P[:, j, 0] = np.sin(az) * d
        P[:, j, 1] = np.cos(az) * d
        P[:, j, 2] = hgt * (k ** 1.4) - 2.0
    mb = MB()
    grid(mb, P, mat=0, smooth=True, flip=True)
    P2 = P[:, ::-1, :].copy()                                  # back slope
    for j, k in enumerate(ks[::-1]):
        d = dist + 5000 * (1 - k)
        P2[:, j, 0] = np.sin(az) * d
        P2[:, j, 1] = np.cos(az) * d
    grid(mb, P2, mat=0, smooth=True, flip=True)
    mb.obj('Distant_hills', [mats.mat('black')], C)


def moat_bounce(C):
    """Moonlit ice and snow on the moat throw a faint cool light back onto the shaded north and west
    faces of the palace wall (a stand-in for the bounce the path tracer under-samples at night)."""
    X, Yw = WALL_X, WALL_Y
    for nm, loc, rot, size in (('N', (0, Yw + 28.0, 1.5), (-math.pi / 2, 0, 0), (2 * X + 100, 9.0)),
                               ('W', (-X - 28.0, 0, 1.5), (0, -math.pi / 2, 0), (9.0, 2 * Yw + 100))):
        ld = bpy.data.lights.new('Moat_bounce_' + nm, 'AREA')
        ld.shape = 'RECTANGLE'
        ld.size, ld.size_y = size
        ld.energy = 9000.0
        ld.color = (0.62, 0.74, 1.0)
        ob = bpy.data.objects.new('Moat_bounce_' + nm, ld)
        ob.location = loc
        ob.rotation_euler = rot
        for attr in ('visible_camera', 'visible_glossy', 'visible_transmission'):
            try:
                setattr(ob, attr, False)
            except Exception:
                pass
        C.objects.link(ob)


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


def moat_and_ground(C):
    mb = MB()
    # moat (筒子河): 52 m wide, 20 m outside the wall, frozen
    o0, o1 = 20.0, 72.0
    X, Yw = WALL_X, WALL_Y
    outer = parts.rect(0, 0, X + o1, Yw + o1)
    inner = parts.rect(0, 0, X + o0, Yw + o0)
    # ice: four strips
    z = -3.2
    # the south moat stops at the outer faces of the 午門 arms (x ±63): the forecourt between
    # the arms is dry, paved ground
    WA = 63.0
    for (x0, y0, x1, y1) in [(-X - o1, -Yw - o1, -WA, -Yw - o0), (WA, -Yw - o1, X + o1, -Yw - o0), (-X - o1, Yw + o0, X + o1, Yw + o1),
                             (-X - o1, -Yw - o0, -X - o0, Yw + o0), (X + o0, -Yw - o0, X + o1, Yw + o0)]:
        paving(mb, x0, y0, x1, y1, z, 1)
    # banks: vertical stone walls (open polylines, broken at the 午門)
    zb, hb = z - 0.5, 3.7
    banks = [[(-WA, -Yw - o0), (-X - o0, -Yw - o0), (-X - o0, Yw + o0), (X + o0, Yw + o0), (X + o0, -Yw - o0), (WA, -Yw - o0)],
             [(WA, -Yw - o1), (X + o1, -Yw - o1), (X + o1, Yw + o1), (-X - o1, Yw + o1), (-X - o1, -Yw - o1), (-WA, -Yw - o1)],
             [(-WA, -Yw - o1), (-WA, -Yw - o0)], [(WA, -Yw - o0), (WA, -Yw - o1)]]
    for pl in banks:
        for (ax, ay), (bx, by) in zip(pl[:-1], pl[1:]):
            V = np.array([(ax, ay, zb), (bx, by, zb), (bx, by, zb + hb), (ax, ay, zb + hb)], float)
            mb.add(V, [(0, 1, 2, 3), (3, 2, 1, 0)], mat=2)
    # low parapets along both banks (a waist-high wall on the city side, a kerb on the palace
    # side), their copings carrying a line of snow: from any height the moat reads as a sunken
    # channel between two white-edged walls, not a road
    for bi, (pl, hp, t_) in enumerate(((banks[0], 0.55, 0.45), (banks[1], 0.95, 0.55))):
        for (ax, ay), (bx, by) in zip(pl[:-1], pl[1:]):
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
    for (x0, y0, x1, y1) in [(-big, -big, -WA, -Yw - o1), (WA, -big, big, -Yw - o1), (-WA, -big, WA, -578.5),
                             (-big, Yw + o1, big, big), (-big, -Yw - o1, -X - o1, Yw + o1), (X + o1, -Yw - o1, big, Yw + o1)]:
        paving(mb, x0, y0, x1, y1, 0.0, 0)
    # strip between wall and moat
    for (x0, y0, x1, y1) in [(-X - o0, -Yw - o0, -WA, -Yw), (WA, -Yw - o0, X + o0, -Yw), (-X - o0, Yw, X + o0, Yw + o0),
                             (-X - o0, -Yw, -X, Yw), (X, -Yw, X + o0, Yw)]:
        paving(mb, x0, y0, x1, y1, 0.0, 0)
    mb.obj('Ground_outer', M_mat(['ground', 'ice', 'stone_gray', 'snow']), C)
    # inside the palace: paved courtyards everywhere (one big quad), imperial path on axis
    mb = MB()
    paving(mb, -X, -Yw, X, Yw, 0.0, 0)
    # 御路 along the axis
    for k, (y0, y1) in enumerate([(-471, Y['huangji_men'] - 16.5), (Y['huangji_men'] + 16.5, Y['santai_s'] - 22),
                                  (Y['santai_n'] + 22, Y['qianqing_men'] - 9.5), (290, 335)]):
        paving(mb, -3.2, y0, 3.2, y1, 0.03, 1)
        snow_banks(mb, 3.2, y0, y1, 0.03, 2, seed=k, skip=[(-381, -359)])
    mb.obj('Ground_palace', M_mat(['pave', 'imperial_path', 'snow']), C)
    # southern approach paving
    mb = MB()
    paving(mb, -WA, -578.5, WA, -WALL_Y, 0.02, 0)          # 午門 forecourt between the arms
    paving(mb, -60, -578, 60, Y['duan'] + 15, 0.02, 0)
    paving(mb, -60, Y['duan'] - 15, 60, Y['chengtian'] + 20, 0.02, 0)
    paving(mb, -232, Y['tianjie'] - 22, 232, Y['chengtian'] - 20, 0.02, 0)
    paving(mb, -52, Y['daming'] + 9, 52, Y['tianjie'] - 22, 0.02, 0)
    for k, (y0, y1) in enumerate([(-WALL_Y, Y['duan'] + 15), (Y['duan'] - 15, Y['chengtian'] + 20), (Y['chengtian'] - 20, Y['daming'] + 9)]):
        paving(mb, -3.6, y0, 3.6, y1, 0.04, 1)
        snow_banks(mb, 3.6, y0, y1, 0.04, 2, seed=10 + k, skip=[(Y['wai_jinshui'] - 10, Y['wai_jinshui'] + 10), (-650, -606)])
    mb.obj('Ground_south', M_mat(['pave', 'imperial_path', 'snow']), C)
    # 西苑 lakes (frozen): 北海/中海/南海 as rough polygons
    mb = MB()
    lakes = [[(-560, 200), (-700, 120), (-820, 300), (-860, 700), (-760, 1250), (-620, 1300), (-560, 900), (-600, 500)],
             [(-560, -500), (-720, -520), (-800, -200), (-760, 120), (-640, 160), (-580, -100)],
             [(-560, -980), (-760, -960), (-800, -700), (-700, -560), (-580, -600)]]
    # natural shores, not ruler lines: every edge broken into bays and points
    lakes = [_wobbly(lk, seed=31 + i) for i, lk in enumerate(lakes)]
    for lk in lakes:
        parts.poly_cap(mb, lk, -1.2, 0)
        parts.poly_profile(mb, lk, [(0, 0), (0, 1)], -1.6, 1.6, 1)
    mb.obj('Xiyuan_lakes', M_mat(['ice', 'stone_gray']), C)
    _world['lakes'] = lakes
    # islands: the 瓊華島 in the north lake (a wooded hill) and the 南臺 in the south lake
    r = rng(33)
    im = MB()
    TP = []
    for (cx, cy, rad, hh, nt) in ((-680, 360, 62.0, 26.0, 160), (-690, -790, 30.0, 5.0, 40)):
        nr_, na_ = 14, 48
        ph = r.uniform(0, 6.28, 3)
        V = []
        for i in range(nr_):
            t = i / (nr_ - 1)
            for j in range(na_):
                a = 2 * math.pi * j / na_
                rr = rad * (1 + 0.16 * math.sin(3 * a + ph[0]) + 0.08 * math.sin(7 * a + ph[1])) * t
                z = -1.2 + (hh + 1.2) * (1 - t ** 2) ** 1.3 * (1 + 0.1 * math.sin(5 * a + ph[2]))
                V.append((cx + rr * math.cos(a), cy + rr * math.sin(a), z))
        F = [(i * na_ + j, i * na_ + (j + 1) % na_, (i + 1) * na_ + (j + 1) % na_, (i + 1) * na_ + j) for i in range(nr_ - 1) for j in range(na_)]
        im.add(np.array(V, float), F, mat=0, smooth=True)
        for _ in range(nt):
            a, t = r.uniform(0, 2 * math.pi), math.sqrt(r.uniform(0.0, 0.8))
            rr = rad * t * (1 + 0.16 * math.sin(3 * a + ph[0]) + 0.08 * math.sin(7 * a + ph[1]))
            z = -1.2 + (hh + 1.2) * (1 - t ** 2) ** 1.3 * (1 + 0.1 * math.sin(5 * a + ph[2]))
            TP.append((cx + rr * math.cos(a), cy + rr * math.sin(a), z - 0.3))
    im.obj('Xiyuan_islands', [mats.mat('ground')], C)
    TP = np.array(TP)
    k = r.random(len(TP))
    dressing.trees('Island_pine', TP[k < 0.55], 'pine', C, seed=34, scale=(0.7, 1.1))
    dressing.trees('Island_bare', TP[k >= 0.55], 'bare', C, seed=35, scale=(0.8, 1.2))
    # bare willows leaning over the shores
    from . import city as citym
    W = []
    for lk in lakes:
        P_ = np.asarray(lk, float)
        for i in range(len(P_)):
            a_, b_ = P_[i], P_[(i + 1) % len(P_)]
            L_ = float(np.linalg.norm(b_ - a_))
            for t in np.arange(0.0, L_, 16.0):
                if r.random() < 0.55:
                    q = a_ + (b_ - a_) * (t / L_)
                    nrm = np.array([-(b_ - a_)[1], (b_ - a_)[0]]) / L_
                    dd = r.uniform(3, 9)
                    w_ = q + nrm * dd
                    if citym._in_poly(w_[0], w_[1], lk):          # on the bank, never out on the ice
                        w_ = q - nrm * dd
                    if not any(citym._in_poly(w_[0], w_[1], lk2) for lk2 in lakes):
                        W.append((w_[0], w_[1], 0.0))
    dressing.trees('Lake_willows', np.array(W), 'bare', C, seed=36, scale=(0.9, 1.3))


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
            corner_tower(C, sx * (WALL_X - 6), sy * (WALL_Y - 6), 0.0 if sy < 0 else math.pi)


def side_gates(C):
    out = {}
    out['donghua'] = gate_tower(C, 'Donghua_Men', WALL_X - 4.3, -335, math.pi / 2, (20, 9, 10.0),
                                dict(bw=[3.8, 4.4, 5.2, 4.4, 3.8], bd=[3.6, 4.4, 3.6], ch=5.4, roof='wudian', double=True, gallery='around',
                                     dg=(2, 0.08), dg2=(2, 0.09), ove=1.6, beasts=7, glow=0.08, doors=3),
                                [(0, 5.0, 6.0)], plaque='donghua_men')
    out['xihua'] = gate_tower(C, 'Xihua_Men', -WALL_X + 4.3, -335, -math.pi / 2, (20, 9, 10.0),
                              dict(bw=[3.8, 4.4, 5.2, 4.4, 3.8], bd=[3.6, 4.4, 3.6], ch=5.4, roof='wudian', double=True, gallery='around',
                                   dg=(2, 0.08), dg2=(2, 0.09), ove=1.6, beasts=7, glow=0.08, doors=3),
                              [(0, 5.0, 6.0)], plaque='xihua_men')
    out['xuanwu'] = gate_tower(C, 'Xuanwu_Men', 0, WALL_Y - 4.3, math.pi, (22, 9, 10.0),
                               dict(bw=[4.4, 5.2, 5.6, 6.2, 5.6, 5.2, 4.4], bd=[4.2, 5.4, 4.2], ch=6.9, roof='wudian', double=True, gallery='around',
                                    dg=(2, 0.1), dg2=(3, 0.11), ove=2.0, ove2=2.4, beasts=7, glow=0.08, doors=3,
                                    slopes=(0.5, 0.65, 0.8, 0.95, 1.1)),
                               [(0, 5.2, 6.0), (-10, 4.2, 5.0), (10, 4.2, 5.0)], plaque='xuanwu_men')
    return out


# ───────────────────────────────────────────────────────────── city (hutongs)
def city(C, seed=17):
    """Inner city: courtyard compounds in hutong blocks + the Imperial City wall (see city.py)."""
    from . import city as citym
    lakes = _world.get('lakes', [])
    zones = [(-WALL_X - 95, WALL_X + 95, -WALL_Y - 95, WALL_Y + 95),       # palace + moat
             (-405, 405, -1115, -555), (-75, 75, -2010, -1100), (-265, 265, -1245, -1145),  # southern imperial zone
             (-330, 330, 550, 990),                                        # 萬歲山
             (-905, -515, -1005, 1355),                                    # 西苑
             (-3400, 3400, -2060, -1925),                                  # inner-city south wall + moat
             (-80, 80, -2200, -1900),                                      # 正陽門 / 箭樓
             (citym.IMPERIAL['x1'] - 14, citym.IMPERIAL['x1'] + 14, -1110, 1560), (citym.IMPERIAL['x0'] - 14, citym.IMPERIAL['x0'] + 14, -1110, 1560),
             (-1500, 850, citym.IMPERIAL['y1'] - 14, citym.IMPERIAL['y1'] + 14), (-1500, -244, -1124, -1096), (244, 850, -1124, -1096)]
    citym.imperial_wall(C)
    P = citym.build(C, zones, lakes, seed=seed)
    _world['houses'] = P
    return P


def festival(C, H, gates):
    """Lantern Festival dressing along the axis and on the buildings."""
    L = coll('Lanterns', C)
    from .core import xform as xf
    # 1. palace lanterns under the front eaves of halls (one per bay) — and back eaves of main halls
    # level: how brightly a building is lit - the great halls of the axis lead, the gates follow, the
    # side buildings keep a watchman's light
    def eave_lanterns(h, back=False, kind='gongdeng', color='red', scale=None, every=1, seed=0, level=1.0):
        I = h.info
        xs, ys = I['xs'], I['ys']
        sc = scale if scale else float(np.clip(I['ch'] / 6.0, 0.8, 1.4))
        zb = I['zbb'] - 0.9 * sc
        groups = {}
        rr = rng(seed + len(h.name))
        nb = len(xs) - 1
        for side in ((-1, 1) if back else (-1,)):
            yy = ys[0] - 1.1 if side < 0 else ys[-1] + 1.1
            k = int(rr.integers(0, every))
            for i, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
                if every > 1:
                    if i < k:
                        continue
                    k = i + every + int(rr.integers(-1, 2))
                centre = abs(i - (nb - 1) / 2) < 1.6
                if not centre and every == 1 and rr.random() < 0.22:
                    continue                                     # not every bay is hung
                # the central bays carry big palace lanterns, the rest smaller ones of mixed kinds
                if centre:
                    key = ('gongdeng', color, round(sc * 1.18, 2))
                else:
                    key = (kind if rr.random() < 0.7 else ('shadeng' if kind == 'gongdeng' else 'gongdeng'), color, round(sc * rr.choice([0.85, 0.95]), 2))
                drop = rr.uniform(-0.12, 0.2) * sc
                if every == 1 and not centre and rr.random() < 0.3:
                    # a pair hung either side of the bay's middle
                    for f in (0.36, 0.64):
                        groups.setdefault(key, []).append((a + (b - a) * f, yy, zb - drop))
                else:
                    groups.setdefault(key, []).append(((a + b) / 2, yy, zb - drop))
        for gi, ((kd, col, s_), pts) in enumerate(sorted(groups.items())):
            P = xf(np.array(pts), h.M)
            dressing.hang(f'{h.name}_lan{"" if gi == 0 else "_" + str(gi)}', P, L, kd, col, s_, seed=(sum(map(ord, h.name)) + gi) % 1000, yaw=h.rz,
                          # the big lanterns over the middle bays carry the light, the rest are small
                          # candles: the front reads from its centre outward, not as one lit wall
                          power=90.0 * s_ ** 2 * level * (0.8 if s_ == round(sc * 1.18, 2) else 0.22))
    for k in ('huangji', 'zhongji', 'jianji', 'huangji_men', 'qianqing_men', 'qianqing', 'jiaotai', 'kunning', 'kunning_men', 'qinan',
              'wenlou', 'wulou', 'huiji_men', 'guiji_men', 'jingyun_men', 'longzong_men', 'wenhua', 'wuying', 'zhongzuo', 'zhongyou',
              'houzuo', 'houyou', 'yuntai', 'rijing', 'yuehua', 'quezuo', 'queyou', 'wenhua_men', 'wuying_men'):
        if k in H:
            lv = {'huangji': 1.0, 'qianqing': 0.9, 'huangji_men': 0.8, 'qianqing_men': 0.7, 'jianji': 0.6, 'kunning': 0.5, 'zhongji': 0.5, 'jiaotai': 0.5}.get(k, 0.32)
            eave_lanterns(H[k], back=k in ('huangji', 'qianqing', 'huangji_men'), level=lv, every=1 if lv > 0.4 else 2)
    for k, g in gates.items():
        lv = {'wumen': 0.45, 'chengtian': 0.5, 'duan': 0.4}.get(k, 0.22)      # 玄武 / 東華 / 西華: a few lamps for the guard
        eave_lanterns(g, back=lv > 0.3, kind='shadeng', color='red', level=lv, every=1 if lv > 0.3 else 3)
    # the 千步廊 and the 朝房 galleries: palace lanterns under the eaves every few bays
    for k in ('qianbu_1', 'qianbu_-1', 'chaofang_1', 'chaofang_-1'):
        if k in H:
            eave_lanterns(H[k], kind='gongdeng', color='red', scale=0.85, every=4, seed=len(k) * 7 + (1 if '-' in k else 0))
    # 2. festival lantern masts (燈杆) and silk-dressed lantern racks (彩架) - sparse, irregular, at the
    #    approaches: plain timber masts on clamp stones, two strings of gauze lanterns from the
    #    crossbar (the tiered lantern trees read from the air as a line of pylons)
    r = rng(71)
    tian = [(-27, Y['duan'] + 58, 0), (28, Y['duan'] + 64, 0), (-33, -738, 0), (32, -744, 0), (-40, -421, 0), (41, -417, 0)]
    dressing.masts('Dengshu', tian, L, seed=72, h=11.0, n=3, scale=0.85)
    # and in the great court before the 皇極殿 four 天燈 - a tall mast each with one big palace
    # lantern hoisted to the crossbar and a silk streamer, as the court set up for the New Year -
    # so the festival carries on through the 皇極門 and the court is not a dark, empty field
    court = [(-31.0, -268.0, 0.0), (30.0, -271.0, 0.0), (-30.0, -177.0, 0.0), (31.5, -174.0, 0.0)]
    dressing.tiandeng('Tiandeng', court, L, seed=76, h=14.0, scale=1.5)
    rack_pts, rack_yaw = [], []
    for (y, x) in ((Y['daming'] + 140, 11.0), (Y['daming'] + 404, 11.5), (Y['chengtian'] + 52, 13.0), (Y['duan'] - 40, 12.5),
                   (-454, 14.0)):
        for sx in (-1, 1):
            rack_pts.append((sx * x, y + r.uniform(-3, 3), 0.0))
            rack_yaw.append(-sx * math.pi / 4)              # front (local -y) turned toward the axis and the approach,
                                                            # so from the way its lanterns read one by one, never edge-on
    dressing.racks('Racks', rack_pts, rack_yaw, L, seed=73, w=7.0, h=6.0, n=4)
    # 3. 三台: two lantern stands at the head of the central stairs (top tier) instead of a row of dots
    st = [(-11.2, Y['santai_s'] + 10.2, 8.13), (11.6, Y['santai_s'] + 9.8, 8.13)]
    dressing.racks('Santai_stand', st, [0.0, 0.0], L, seed=74, w=2.6, h=3.6, n=1, scale=0.95)
    # 4. torchlight deep in every gate passage, before and behind the doors (the guards' lamps,
    #    out of sight round the passage walls), so the vermilion leaves and their gilt studs glow
    #    dimly instead of reading as dark holes; the far gates only faintly
    for (yd, arches, power) in ((-492.5, [(0, 6.0), (-13, 5.0), (13, 5.0)], 10.0),
                                (Y['duan'], [(0, 6.0), (-14, 5.0), (14, 5.0), (-27, 4.2), (27, 4.2)], 22.0),
                                (Y['chengtian'], [(0, 6.5), (-14, 5.5), (14, 5.5), (-27, 4.5), (27, 4.5)], 12.0),
                                (Y['daming'], [(0, 5.0), (-11, 4.2), (11, 4.2)], 10.0)):
        GP = []
        for (cx, w) in arches:
            for sy in (-1, 1):
                for sx in (-1, 1):
                    GP.append((cx + sx * (w / 2 - 0.45), yd + sy * 3.2, 1.9))
        dressing.light_rig(f'Gate_passage_torch_{int(-yd)}', GP, L, (1.0, 0.5, 0.2), power)
    # the 午門's doors are lit from outside by palace lanterns on dragon-armed posts standing out
    # on the snow before each opening (not fixed to the wall): warm pools on the ground before the
    # doors, the leaves and their gilt studs catching the light from a few metres away
    WP = [(ax + sx * (w / 2 + 2.1), -511.0 + 0.4 * sx * (1 if ax <= 0 else -1), 0.0) for (ax, w) in ((0, 6.0), (-13, 5.0), (13, 5.0))
          for sx in (-1, 1)]
    dressing.lamp_posts('Wumen_door', WP, math.pi, L, seed=41, scale=0.8)
    # (no lanterns on the 午門 parapets: arms fixed to the wall read as modern sconces; the wall
    # is lit from the forecourt by the dragon-post lanterns and the 鳌山)
    # 6. 鳌山 in the 午門 forecourt (south part), facing north toward the tower
    dressing.aoshan('Aoshan', 0, -628, L, w=40, d=16, h=21)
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
    people.FOOTFALL.extend(ming.footpaths())
    # charcoal braziers in the 午門 forecourt, south of the 鳌山 crowd (after populate: their trodden
    # rings go into the footfall list it resets)
    dressing.braziers('Braziers', [(-8.0, -706.0), (8.5, -703.5), (-30.0, -687.0), (30.5, -684.5), (-7.4, -515.5), (8.1, -514.2)],
                      coll('Festival_fire', root))
    # bronze vats and incense burners in the main courtyards
    dressing.objects('Vats', 'vat', [(-48, -150, 0), (48, -150, 0), (-30, 130, 0), (30, 130, 0), (-50, -280, 0), (50, -280, 0)], 0.0, C_main)
    dressing.objects('Incense', 'incense', [(-20, Y['huangji'] - 24, 8.13), (20, Y['huangji'] - 24, 8.13)], 0.0, C_main)
    dressing.objects('Lions_HJM', 'lion', [(-12, Y['huangji_men'] - 24, 0), (12, Y['huangji_men'] - 24, 0)], [-math.pi / 2, -math.pi / 2], C_main)
    dressing.objects('Lions_QQM', 'lion', [(-14, Y['qianqing_men'] - 14, 0), (14, Y['qianqing_men'] - 14, 0)], [-math.pi / 2, -math.pi / 2], C_main)
    return root, H
