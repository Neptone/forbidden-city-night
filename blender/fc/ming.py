"""The Ming palace that is no longer there: buildings that burned in 1644 or were done away with by the
Qing, set out after the walk through the palace in 劉若愚's 《酌中志》 (卷十七 大內規制紀略, written c. 1629-41).
The author served in the palace from 1601, so the three great halls he describes can only be those
finished in 1627 - the ones in this model.  RESEARCH.md quotes the passage behind each component and
says how sure it is.

  halls_court    斜廊 from 皇極殿 down to 中左門 / 中右門, 後左門 / 後右門, 雲臺門 on the terrace behind
                 建極殿, the 穿堂 either side of 中極殿, the corner towers (崇樓) of the gallery court
  inner_court    日精門 / 月華門, 昭仁殿 / 弘德殿, the 穿堂 either side of 交泰殿
  side_palaces   文華殿 and 武英殿 each in a walled court of its own, front and rear halls joined
  que_gates      闕左門 / 闕右門 beside the 午門 forecourt
  guard_huts     紅鋪三十六處, the guard huts between the wall and the moat
  footpaths      where the snow is trodden between all these
"""
import math
import bpy
import numpy as np
from .core import MB, box, boxz, cyl, lathe, coll, T, rng
from . import parts, mats, dressing, roof as roofm
from .hall import Hall
from .site import Y, WALL_X, WALL_Y, wall_loop, wall_mats, paving, M_mat

TOP = 8.13                        # floor of the three-tier terrace
GALLERY = dict(roof='xuanshan', dg=None, beasts=0, glow=0.0, paint='xuanzi', s0=0.36, slopes=(0.5, 0.6, 0.72))


# ───────────────────────────────────────────────────────────── pieces
def covered_way(C, name, x0, x1, y, z, n, depth=6.4, ch=4.0, drop=0.0, tm=None):
    """複廊: a covered way open on both sides of a red spine wall, running east-west from x0 (the
    building it leaves) out to x1, `drop` metres lower at the far end.  z: floor level at x0."""
    L = abs(x1 - x0)
    return Hall(name, (x0 + x1) / 2, y, z - drop / 2, rz=0.0 if x1 > x0 else math.pi, bw=[L / n] * n, bd=[depth / 2] * 2, ch=ch,
                gallery='frontback', gate=True, doors=-2, ove=1.2, shear=-drop / L, ends=False, tm=tm, steps='', **GALLERY).build(C)


def joined_way(C, name, y0, y1, z, n, depth=6.4, ch=4.0, ove=1.0, glow=0.04):
    """穿堂: the closed passage that joins two halls on the axis, lattice windows down both sides."""
    L = y1 - y0
    return Hall(name, 0, (y0 + y1) / 2, z, rz=math.pi / 2, bw=[L / n] * n, bd=[depth / 2] * 2, ch=ch, gallery='none', back_doors=True,
                doors=1, ove=ove, ends=False, **dict(GALLERY, glow=glow)).build(C)


def gate_hall(C, name, x, y, rz=0.0, plaque=None, bw=(4.2, 5.0, 4.2), bd=(4.0, 4.0), ch=5.2, tm=(1.0, 1.3), doors=3, dg=(2, 0.082),
              z=0.0, ove=1.6, beasts=5, steps='fb'):
    return Hall(name, x, y, z, rz=rz, bw=list(bw), bd=list(bd), ch=ch, roof='xieshan', gallery='frontback', gate=True, doors=doors, dg=dg,
                ove=ove, plaque=plaque, beasts=beasts, glow=0.0, tm=tm, steps=steps).build(C)


def _ramp(mb, xa, xb, y, hw, za, zb, foot=0.0, side=0, top=1, kerb=2):
    """The masonry a sloping gallery climbs on: slab-faced flanks, brick floor, a marble kerb."""
    for sy in (-1, 1):
        yy = y + sy * hw
        parts._quad(mb, [(xa, yy, foot), (xb, yy, foot), (xb, yy, zb), (xa, yy, za)], (0, sy, 0), side,
                    UV=[(xa, foot), (xb, foot), (xb, zb), (xa, za)])
        for (o0, o1, dz) in ((0.0, 0.34, 0.03),):
            ya, yb = yy + sy * 0.05 - sy * o0, yy - sy * o1
            for pts, want in (([(xa, ya, za + dz), (xb, ya, zb + dz), (xb, yb, zb + dz), (xa, yb, za + dz)], (0, 0, 1)),
                              ([(xa, ya, za - 0.2), (xb, ya, zb - 0.2), (xb, ya, zb + dz), (xa, ya, za + dz)], (0, sy, 0))):
                parts._quad(mb, pts, want, kerb, UV=[(p[0], p[1] + p[2]) for p in pts])
    parts._quad(mb, [(xa, y - hw, za), (xb, y - hw, zb), (xb, y + hw, zb), (xa, y + hw, za)], (0, 0, 1), top,
                UV=[(xa, y - hw), (xb, y - hw), (xb, y + hw), (xa, y + hw)])
    for x, z_, d in ((xa, za, -1 if xb > xa else 1), (xb, zb, 1 if xb > xa else -1)):
        parts._quad(mb, [(x, y - hw, foot), (x, y + hw, foot), (x, y + hw, z_), (x, y - hw, z_)], (d, 0, 0), side,
                    UV=[(y - hw, foot), (y + hw, foot), (y + hw, z_), (y - hw, z_)])


# ───────────────────────────────────────────────────────────── the court of the three great halls
HALL_LINE = Y['huangji'] + 3.0    # 中左門 - 皇極殿 - 中右門
REAR_LINE = 25.0                  # 後左門 - 雲臺門 - 後右門
SIDE_X = 116.0                    # centre line of the east and west galleries


def rail_gaps():
    """Openings in the terrace balustrades where the sloping galleries cross them."""
    return [(min(a, b), max(a, b), HALL_LINE - 3.75, HALL_LINE + 3.75) for a, b in ((52.0, 66.0), (-66.0, -52.0))]


def halls_court(C):
    H = {}
    C = coll('Halls_court', C)
    mb = MB()
    for sx, e in ((1, 'e'), (-1, 'w')):
        # 斜廊: level along the terrace from the side of the great hall, then down over the edge of
        # its three tiers to the gate, on a stone ramp
        covered_way(C, f'Xielang_top_{e}', sx * 32.2, sx * 56.6, HALL_LINE, TOP + 0.3, 6)
        boxz(mb, min(sx * 31.95, sx * 56.6), HALL_LINE - 3.6, TOP - 0.02, max(sx * 31.95, sx * 56.6), HALL_LINE + 3.6, TOP + 0.3, mat=2)
        covered_way(C, f'Xielang_{e}', sx * 56.7, sx * 84.2, HALL_LINE, TOP - 0.12, 7, drop=TOP - 1.12)
        _ramp(mb, sx * 56.5, sx * 84.6, HALL_LINE, 3.6, TOP - 0.1, 0.96)
        H['zhongzuo' if sx > 0 else 'zhongyou'] = gate_hall(C, 'Zhongzuo_Men' if sx > 0 else 'Zhongyou_Men', sx * 91.8, HALL_LINE,
                                                            plaque='zhongzuo_men' if sx > 0 else 'zhongyou_men')
        covered_way(C, f'Lang_ZZ_{e}', sx * 99.2, sx * 111.4, HALL_LINE, 0.0, 3, tm=(0.75, 0.9))
        # the rear line: 後左門 / 後右門, where the emperor received his ministers (平臺召對)
        covered_way(C, f'Lang_HZ1_{e}', sx * 56.2, sx * 80.4, REAR_LINE, 0.0, 6, tm=(0.75, 0.9))
        H['houzuo' if sx > 0 else 'houyou'] = gate_hall(C, 'Houzuo_Men' if sx > 0 else 'Houyou_Men', sx * 88.0, REAR_LINE,
                                                        plaque='houzuo_men' if sx > 0 else 'houyou_men')
        covered_way(C, f'Lang_HZ2_{e}', sx * 95.6, sx * 107.8, REAR_LINE, 0.0, 3, tm=(0.75, 0.9))
        # 崇樓: the towers at the four corners of the gallery court
        for yc, q in ((Y['huangji_men'] + 5.0, 's'), (REAR_LINE, 'n')):
            Hall(f'Chonglou_{e}{q}', sx * SIDE_X, yc, 0.0, rz=-sx * math.pi / 2, bw=[2.3, 3.5, 4.0, 3.5, 2.3], bd=[2.3, 3.5, 4.0, 3.5, 2.3],
                 ch=5.6, roof='xieshan', double=True, gallery='around', dg=(2, 0.08), dg2=(2, 0.085), ove=1.6, ove2=1.8, beasts=5,
                 doors=1, glow=0.0, tm=(1.2, 1.3), steps='f').build(C)
    mb.obj('Xielang_bases', M_mat(['stone_gray', 'pave', 'marble']), C)
    # 雲臺門, "perched above the three rings of white balustrades, facing the 乾清門"
    H['yuntai'] = gate_hall(C, 'Yuntai_Men', 0.0, 21.1, plaque='yuntai_men', bw=(3.7, 4.8, 3.7), bd=(2.1, 2.1), ch=4.5, dg=(1, 0.08), ove=1.2,
                            z=TOP, tm=(0.3, 0.5), steps='')
    # 穿堂 joining the three halls ("南北連屬穿堂")
    joined_way(C, 'Chuantang_s', -79.7, -58.4, TOP + 0.3, 5, depth=6.6, ch=4.1)
    joined_way(C, 'Chuantang_n', -31.6, -13.3, TOP + 0.3, 5, depth=6.6, ch=4.1)
    return H


# ───────────────────────────────────────────────────────────── 乾清宮 court
QQ_GATE = 126.0                   # 日精門 / 月華門


def inner_court(C):
    H = {}
    C = coll('Inner_court', C)
    for sx, e in ((1, 'e'), (-1, 'w')):
        rz = -sx * math.pi / 2
        H['rijing' if sx > 0 else 'yuehua'] = gate_hall(C, 'Rijing_Men' if sx > 0 else 'Yuehua_Men', sx * 66.0, QQ_GATE, rz=rz,
                                                        plaque='rijing_men' if sx > 0 else 'yuehua_men', bw=(3.7, 4.6, 3.7), bd=(3.6, 3.6),
                                                        ch=5.0, tm=(0.9, 1.0), dg=(2, 0.076), ove=1.5)
        # 殿東西有廊: a gallery from the palace out to the side galleries, 昭仁殿 / 弘德殿 behind it
        Hall(f'Lang_QQF_{e}', sx * 47.6, 150.0, 0.0, bw=[4.05] * 7, bd=[3.0, 3.0], ch=3.9, gallery='front', ove=1.2, doors=0, tm=(0.75, 0.9),
             steps='', **dict(GALLERY, glow=0.05)).build(C)
        H['zhaoren' if sx > 0 else 'hongde'] = \
            Hall('Zhaoren_Dian' if sx > 0 else 'Hongde_Dian', sx * 45.0, 167.0, 0.0, bw=[4.2, 5.0, 4.2], bd=[2.6, 5.0, 2.6], ch=4.9, roof='xieshan',
                 gallery='front', dg=(1, 0.08), ove=1.5, plaque='zhaoren_dian' if sx > 0 else 'hongde_dian', beasts=5, glow=0.5, doors=1,
                 tm=(0.9, 1.1)).build(C)
    # 穿堂 either side of 交泰殿 ("再北則穿堂。居中圓殿曰交泰殿")
    for q, yc in (('s', 184.5), ('n', 217.9)):
        joined_way(C, f'Chuantang_qq_{q}', yc - 10.5, yc + 10.5, 2.92, 5, depth=5.0, ch=3.2, ove=0.8, glow=0.25)
    return H


# ───────────────────────────────────────────────────────────── 文華殿 / 武英殿
SIDE_PALACE = dict(x=222.0, hw=29.0, y0=-331.0, y1=-238.0, hall=-297.0)


def side_palaces(C):
    """文華殿 (east) and 武英殿 (west): a walled court each, its gate on the lane from the 東華門 /
    西華門, the front hall joined by a passage to the rear hall (工字殿), small rooms at the sides."""
    H = {}
    S = SIDE_PALACE
    for sx, e in ((1, 'Wenhua'), (-1, 'Wuying')):
        D = coll(e + '_court', C)
        cx = sx * S['x']
        mb = MB()
        wall_loop(mb, [(cx - S['hw'], S['y0']), (cx + S['hw'], S['y0']), (cx + S['hw'], S['y1']), (cx - S['hw'], S['y1'])], h=6.0, t=1.2,
                  gaps=[(0, S['hw'] - 6.4, S['hw'] + 6.4)])
        paving(mb, cx - S['hw'] + 0.6, S['y0'] + 0.6, cx + S['hw'] - 0.6, S['y1'] - 0.6, 0.02, 3)
        # one low terrace under both halls and the passage between them
        poly = [(cx - 16, -306.5), (cx + 16, -306.5), (cx + 16, -287.5), (cx + 4.5, -287.5), (cx + 4.5, -270.0), (cx + 15, -270.0), (cx + 15, -251.5),
                (cx - 15, -251.5), (cx - 15, -270.0), (cx - 4.5, -270.0), (cx - 4.5, -287.5), (cx - 16, -287.5)]
        parts.poly_profile(mb, poly, parts.XUMI, 0, 1.6, 4, scale_o=1.6)
        parts.poly_cap(mb, poly, 1.6, 3)
        sb = MB()
        parts.flight(mb, sb, cx, -306.5, 0, 1.6, 9.0, direction=-1, mat=4, riser_mat=5, tread_mat=6)
        sb.obj(e + '_snow', [mats.mat('snow')], D)
        mb.obj(e + '_walls', wall_mats(['pave', 'marble', 'marble_riser', 'marble_tread']), D)
        H[e.lower() + '_men'] = gate_hall(D, e + '_Men', cx, S['y0'] + 1.0, plaque=e.lower() + '_men', bw=(3.9, 4.8, 3.9), bd=(3.4, 3.4), ch=4.8,
                                          tm=(0.8, 1.1), dg=(1, 0.08), ove=1.4)
        Hall(e + '_passage', cx, -278.7, 1.6, rz=math.pi / 2, bw=[3.5] * 5, bd=[2.6, 2.6], ch=3.6, gallery='none', back_doors=True, doors=1, ove=0.9,
             ends=False, **dict(GALLERY, glow=0.1)).build(D)
        Hall(e + '_rear', cx, -260.7, 1.6, bw=[4.2, 4.8, 5.6, 4.8, 4.2], bd=[4.2, 5.0, 4.2], ch=5.4, roof='xieshan', gallery='front', dg=(2, 0.08),
             ove=1.6, beasts=5, glow=0.12).build(D)
        for k, (dx, yy) in enumerate(((-22.6, -292.0), (22.6, -292.0), (-22.6, -262.0), (22.6, -262.0))):
            Hall(f'{e}_room_{k}', cx + dx, yy, 0.0, rz=math.pi / 2 if dx < 0 else -math.pi / 2, bw=[3.5] * 5, bd=[2.2, 4.2], ch=3.9, gallery='front',
                 ove=1.1, doors=1, tm=(0.6, 0.8), **dict(GALLERY, glow=0.08 if k % 3 else 0.35)).build(D)
    return H


# ───────────────────────────────────────────────────────────── 闕左門 / 闕右門
QUE_Y = -590.0


def que_gates(C):
    H = {}
    for sx, k in ((1, 'quezuo'), (-1, 'queyou')):
        H[k] = gate_hall(C, 'Quezuo_Men' if sx > 0 else 'Queyou_Men', sx * 58.5, QUE_Y, rz=-sx * math.pi / 2, plaque=k + '_men', bw=(4.4, 5.2, 4.4),
                         bd=(3.8, 3.8), ch=5.4, tm=(0.9, 1.2))
    return H


# ───────────────────────────────────────────────────────────── 紅鋪
HUT_X, HUT_Y = WALL_X + 12.6, WALL_Y + 12.6


def hut_places():
    """36 huts (x, y, yaw): 8 along the north bank, 6 along the south, 11 on either side, kept clear
    of the gates; each looks out over the moat."""
    P = [(sx * x, HUT_Y, math.pi) for x in (62.0, 142.0, 224.0, 306.0) for sx in (-1, 1)]
    P += [(sx * x, -HUT_Y, 0.0) for x in (112.0, 204.0, 298.0) for sx in (-1, 1)]
    P += [(sx * HUT_X, y, sx * math.pi / 2) for y in (-440, -392, -272, -190, -106, -22, 62, 146, 230, 314, 400) for sx in (-1, 1)]
    return P


def guard_huts(C):
    C = coll('Hongpu', C)
    P = hut_places()
    r = rng(36)
    for i, (x, y, rz) in enumerate(P):
        Hall(f'Hongpu_{i:02d}', x, y, 0.0, rz=rz, bw=[3.0, 3.4, 3.0], bd=[4.6], ch=3.1, roof='yingshan', gallery='none', dg=None, ove=0.8, doors=1,
             beasts=0, tile='gray', glow=float(r.uniform(0.35, 0.8)), paint='xuanzi', s0=0.36, slopes=(0.5, 0.6), tm=(0.35, 0.6), steps='f',
             lod=1).build(C)
    # a lantern by each door
    L = np.array([(x + 1.9 * math.cos(rz) + 2.9 * math.sin(rz), y + 1.9 * math.sin(rz) - 2.9 * math.cos(rz), 2.9) for (x, y, rz) in P])
    # (a candle end: at twice that the plinth under it was a white-hot bar, seen from the hill)
    dressing.hang('Hongpu_lan', L, C, 'shadeng', 'red', 0.7, seed=37, power=5.0, gain=-0.2)
    return P


# ───────────────────────────────────────────────────────────── trodden snow
def footpaths():
    """Where people have crossed the fresh snow by the evening: [('line', x0, y0, x1, y1, halfwidth, w)].
    Between the gates and the halls, along the galleries, down the long lanes (長街) beside the six
    palaces, and round the outside of the wall where the watch walks its bells (每更官軍提銅鈴巡之)."""
    r = rng(17)
    out = []

    def way(P, hw=0.8, w=0.42, wander=0.6, step=3.5, loose=0.0):
        """loose: how far (m) the points between the two ends may lie from where they are written - in an open court nobody
        keeps to a line, and no path is the mirror image of another."""
        hw, w = 0.86 * hw, min(0.9, 1.4 * w)                                  # (some hundreds pass along these between dusk and the last bell)
        wander, loose = 0.42 * wander, 0.35 * loose                           # (and they are going somewhere: from door to door by the straight way, near enough)
        P = np.asarray(P, float)
        if loose:
            P[1:-1] += np.clip(r.normal(0, loose, (len(P) - 2, 2)), -1.8 * loose, 1.8 * loose)
        # nobody turns a corner on his heel, ...
        q = [P[0]]
        for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
            la, lc = np.linalg.norm(b - a), np.linalg.norm(c - b)
            d = min(0.4 * la, 0.4 * lc, 5.0)
            e, f = b + (a - b) * d / la, b + (c - b) * d / lc
            q += [e, (e + 2 * b + f) / 4, f]
        q = np.array(q + [P[-1]])
        # ... and a line of feet strays slowly from side to side, over a dozen metres or more; it does not zigzag
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
        m = max(2, int(round(s[-1] / 24.0)) + 1)
        off = r.normal(0, 1.1 * wander, m)
        off[0] = off[-1] = 0.0
        u = t / s[-1] * (m - 1)
        i = np.minimum(u.astype(int), m - 2)
        v = (1 - np.cos(math.pi * (u - i))) / 2
        off = off[i] * (1 - v) + off[i + 1] * v
        x, y = np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])
        g = np.stack([np.gradient(x), np.gradient(y)], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
        q = np.stack([x - g[:, 1] * off, y + g[:, 0] * off], 1)
        for a, b in zip(q[:-1], q[1:]):
            out.append(('line', float(a[0]), float(a[1]), float(b[0]), float(b[1]), hw, w))
    for sx in (-1, 1):
        # the square before the 承天門: up from the 千步廊 and in from the 長安左門 / 長安右門, over the side bridges to the side openings
        way([(sx * 8.4, -1252), (sx * 9.0, -1205), (sx * 10.9, -1170), (sx * 11.6, -1159), (sx * 11.6, -1141), (sx * 13.6, -1131)], 1.3, 0.55, 0.35)
        way([(sx * 222, -1205), (sx * 150, -1199), (sx * 78, -1188), (sx * 34, -1171), (sx * 22.2, -1160), (sx * 22.0, -1141), (sx * 15.2, -1132)], 1.4, 0.55, 0.6)
        way([(sx * 218, -1198), (sx * 120, -1176), (sx * 74.5, -1160), (sx * 74.0, -1141), (sx * 66, -1132), (sx * 30, -1132.5)], 0.8, 0.42, 0.6)
        way([(sx * 9.0, -1205), (sx * 40, -1192), (sx * 78, -1188)], 0.7, 0.36, 0.8)
        # the avenue: along the front of either gallery, where the clerks go from door to door, and slantwise over from the one to the other.  (From over the
        # front gate the shadow of the east gallery lay on it like a slab cut with a ruler)
        way([(sx * 31.4, -1803), (sx * 30.6, -1742), (sx * 31.6, -1650), (sx * 30.4, -1548), (sx * 31.4, -1440), (sx * 30.6, -1330), (sx * 27.0, -1262), (sx * 12.0, -1240)], 0.75, 0.42, 1.0)
        way([(sx * 13.0, -1806), (sx * 17.5, -1778), (sx * 25.0, -1748), (sx * 30.2, -1722)], 0.8, 0.44, 0.8)
        if sx > 0:
            for y, dy, k in ((-1771, 15, 0.42), (-1689, -23, 0.36), (-1601, 17, 0.4), (-1516, -15, 0.34), (-1423, 21, 0.38), (-1337, -13, 0.36)):
                way([(-31, y - 0.5 * dy), (-13, y - 0.24 * dy), (11, y + 0.2 * dy), (31, y + 0.5 * dy)], 0.55, k, 0.9, loose=1.6)
        # 午門 side openings - side bridges - 皇極門 flank gates; and across to 會極門 / 歸極門
        # (broad and loose, a score of men each in a line of his own: beaten to one even band, from over the gate these were two cracks in a plate)
        way([(sx * 13, -469), (sx * 16, -430), (sx * 21, -388), (sx * 23.6, -370), (sx * 23.6, -354), (sx * 21, -322)], 1.5, 0.49)
        way([(sx * 16, -432), (sx * 48, -402), (sx * 79, -392)], 1.5, 0.36)
        way([(sx * 22, -345), (sx * 50, -322), (sx * 72, -309)], 1.4, 0.36)
        # 會極門 - 文華門 - 東華門, and the mirror in the west
        way([(sx * 93, -392), (sx * 112, -388), (sx * 128, -368), (sx * 150, -342), (sx * 190, -340), (sx * 222, -339), (sx * 300, -337), (sx * 362, -335)], 1.1, 0.5)
        way([(sx * 222, -339), (sx * 222, -331)], 1.0, 0.45)
        # inside 文華殿 and 武英殿: from the gate to the steps, off to the rooms at either side, and round to the rear hall
        cx = sx * 222.0
        way([(cx, -325.5), (cx + 0.8, -318), (cx + 0.2, -310.5)], 1.2, 0.55, 0.3)
        for e in (-1, 1):
            way([(cx + e * 0.6, -322.5), (cx + e * 9.0, -315.5), (cx + e * 17.0, -304.0), (cx + e * 18.6, -292.0)], 0.75, 0.5 if e > 0 else 0.42, 0.35)
            way([(cx + e * 18.4, -293.5), (cx + e * 18.2, -278.0), (cx + e * 18.8, -262.5)], 0.6, 0.45, 0.3)
            way([(cx + e * 18.2, -280.0), (cx + e * 11.0, -279.0), (cx + e * 6.4, -278.4)], 0.5, 0.36, 0.3)
        way([(cx + 18.6, -263), (cx + 17.6, -249.0), (cx + 3.0, -246.5), (cx - 16.8, -248.0)], 0.5, 0.3, 0.3)
        # across the great court: from the flank gates to the side stairs of the terrace, and what branches off to the
        # galleries (a crossing square to the axis would read as a ruled line from the gate)
        if sx > 0:
            # (few and plain: seen from the air a court full of wandering lines is a cracked plate)
            way([(18.5, -273), (22.5, -240), (27.0, -196), (31.6, -155)], 1.35, 0.48, 0.9, loose=1.5)
            way([(27, -190), (56, -152), (90, -106)], 1.2, 0.33, 0.7, loose=2.0)
        else:
            way([(-18.5, -273), (-20, -240), (-27.5, -200), (-30.4, -155)], 1.45, 0.49, 1.0, loose=1.5)
            way([(-25, -213), (-58, -164), (-92, -106)], 1.2, 0.33, 0.8, loose=2.0)
            # (the watch on its round: from the foot of the west stairs along the terrace to the men by the great steps, and slantwise back to the way)
            way([(-61, -158.5), (-44, -157.6), (-30.8, -156.2), (-20, -157.8), (-9.2, -157.4)], 0.8, 0.4, 0.5)
            way([(-30.6, -156.0), (-22, -165.0), (-12.5, -181.0), (-6.6, -201.0)], 1.0, 0.38, 0.6, loose=1.0)
            way([(-36, -166.0), (-33.4, -160.5), (-30.6, -156.0)], 0.6, 0.4, 0.4)
        # round the great halls on the terrace: from the porch down the side of each and off by the north stairs
        way([(sx * 24, -114), (sx * 38, -108), (sx * 37.5, -72), (sx * 28, -54), (sx * 27.5, -8), (sx * 31, 16), (sx * 9, 21.5)], 0.7, 0.42, 0.5)
        # along the front of the porch, from the head of the side stairs to the swept apron, and the guards' beat
        way([(sx * 31, -129.6), (sx * 23.0, -126.0), (sx * 10.5, -122.8), (sx * 6.0, -121.9)], 0.62, 0.42, 0.35)
        way([(sx * 24, -121.6), (sx * 15, -122.3), (sx * 8.6, -121.4)], 0.4, 0.3, 0.2)
        # the great court: flank gate - 文樓 - 中左門, along the gallery, and on to the rear gates
        way([(sx * 72, -289), (sx * 78, -262), (sx * 94, -226), (sx * 97, -190), (sx * 93, -120), (sx * 92, -104)], 0.8, 0.42, loose=2.0)
        way([(sx * 107.5, -282), (sx * 107.0, -228)], 0.6, 0.34)
        way([(sx * 107.0, -182), (sx * 107.5, -104)], 0.6, 0.34)
        way([(sx * 91, -88), (sx * 90, -40), (sx * 88, 17)], 0.8, 0.42, loose=1.5)
        way([(sx * 88, 33), (sx * 70, 62), (sx * 16, 80)], 0.8, 0.45, loose=2.0)
        way([(sx * 16, 80), (sx * 60, 90), (sx * 111, 92)], 0.9, 0.48)
        way([(sx * 125, 97), (sx * 160, 98), (sx * 187, 101)], 0.8, 0.4)
        # the long lanes either side of the six palaces
        way([(sx * 72.0, 108), (sx * 72.0, 340), (sx * 72.0, 372)], 0.7, 0.45, 0.25)
        way([(sx * 128.0, 118), (sx * 128.0, 340), (sx * 128.0, 372)], 0.6, 0.4, 0.25)
        way([(sx * 187.0, 104), (sx * 187.0, 372)], 0.6, 0.36, 0.3)
        for yy in (131.0, 191.0, 253.0, 315.0):
            way([(sx * 72, yy), (sx * 128, yy), (sx * 187, yy)], 0.5, 0.32, 0.25)
        way([(sx * 72, 372), (sx * 130, 373), (sx * 205, 373)], 0.6, 0.38, 0.4)
        # the long lanes of the outer quarters: past the heir's palace and up the 狗兒灣 to the north
        # gate; in the west from the 仁智殿 up past the dowagers' palace
        way([(301, -330), (301, -30), (231, -14), (230, 100), (230, 440)] if sx > 0 else [(-223, -232), (-223, -104), (-227, 8), (-227, 440)], 0.7, 0.4, 0.4)
        # inner court: 日精門 - the foot of the 丹陛
        way([(sx * 61, QQ_GATE), (sx * 36, QQ_GATE + 2), (sx * 9, QQ_GATE + 4)], 0.7, 0.42)
        # the watch along the foot of the wall, inside, and round the huts outside
        way([(30, 447), (200, 447), (321, 446), (325, 437.5), (365, 437.5), (365, 200), (365, -100), (365, -310)] if sx > 0 else
            [(-30, 447), (-200, 447), (-330, 447), (-343, 440), (-343, 200), (-343, -100), (-343, -328)], 0.6, 0.38, 0.3)
        way([(sx * 26, WALL_Y + 6.2), (sx * 200, WALL_Y + 6.4), (sx * (WALL_X + 6.4), WALL_Y + 6.4), (sx * (WALL_X + 6.4), 0),
             (sx * (WALL_X + 6.4), -312)], 0.8, 0.5, 0.35)
        way([(sx * (WALL_X + 6.4), -358), (sx * (WALL_X + 6.4), -WALL_Y - 6.4), (sx * 200, -WALL_Y - 6.4), (sx * 70, -WALL_Y - 6.4)], 0.8, 0.5, 0.35)
    # and everybody else, one here and two there: from any door of a court to any other, each by his own line and none of them straight, so that trails
    # part and cross and fall in with one another (an errand to the lamp masts, the vats, the men on guard; the way back with the wind behind)
    q = rng(53)

    def errands(places, n, near=26.0, bow=0.14):
        places = np.asarray(places, float)
        done = 0
        while done < n:
            a, b = places[q.choice(len(places), 2, replace=False)]
            d = b - a
            L = float(np.hypot(*d))
            if L < near:
                continue
            side = np.array([-d[1], d[0]]) / L
            t = np.array([0.0, q.uniform(0.2, 0.38), q.uniform(0.55, 0.8), 1.0])
            off = np.r_[0.0, q.normal(0, bow, 2) * min(L, 60.0), 0.0]
            P = a + d * t[:, None] + side * off[:, None]
            P[[0, -1]] += q.normal(0, 0.9, (2, 2))
            way(P, q.uniform(0.3, 0.75), q.uniform(0.17, 0.215), 0.9)                        # (loose snow: one to four of them, every step a print of its own)
            done += 1
    errands([(-72, -290), (72, -290), (-18, -274), (18, -274), (-31, -157), (31, -157), (-93, -226), (93, -226), (-92, -106), (92, -106), (-104, -190), (104, -190), (-21, -172), (21, -170),
             (-9, -200), (9, -214), (-50, -161), (50, -161)], 30)                                             # the great court
    errands([(-13, -468), (13, -468), (-38, -470), (38, -470), (-79, -392), (79, -392), (-21, -323), (21, -323), (-70, -312), (70, -312), (-24, -372), (24, -372), (-60, -430), (60, -430),
             (-9, -420), (9, -440)], 22)                                                                      # before the 皇極門
    errands([(-16, 80), (16, 80), (-88, 34), (88, 34), (-60, 90), (60, 90), (-110, 92), (110, 92), (-30, 42), (30, 42), (-12, 48), (12, 48)], 14)      # before the 乾清門
    errands([(-24, -114), (24, -114), (-37, -90), (37, -90), (-28, -52), (28, -52), (-30, 14), (30, 14), (-10, 22), (10, 22)], 8, near=20.0)         # up on the terrace
    errands([(-9, -1204), (9, -1204), (-60, -1190), (60, -1190), (-22, -1161), (22, -1161), (-74, -1161), (74, -1161), (-150, -1198), (150, -1198), (-30, -1132), (30, -1132)], 16)   # before the 承天門
    # on the raised walk before the 乾清宮 and its terrace, beside what has been swept: to the lamps on the rail, to the corners, back to the doors
    errands([(-3.9, 108), (3.9, 109), (-4.4, 119), (4.3, 118), (-4.2, 126), (4.4, 126.5), (-3.6, 113), (3.7, 114)], 7, near=5.0, bow=0.05)
    errands([(-27, 142.5), (27, 142.5), (-18, 144.8), (18, 144.6), (-3.2, 141.5), (3.1, 141.6), (-11, 141.8), (12, 142.0), (-29, 152), (29, 153)], 12, near=8.0, bow=0.08)
    # out by the 玄武門, over its bridge, through the 北上門 to the 萬歲門 and the hill; along the outer bank
    # (the 玄武門 is the household's own door: a broad beaten road over the bridge, that frays into tracks at either end)
    way([(-1.2, 491), (-2.0, 507), (-1.1, 530), (-1.6, 552), (-0.4, 564)], 2.3, 0.64, 0.25)
    way([(2.4, 491), (3.1, 507), (2.2, 530), (2.6, 552), (1.0, 564)], 1.6, 0.6, 0.3)
    way([(-9.6, 491), (-6.8, 505), (-6.0, 535), (-3.0, 560)], 0.8, 0.42, 0.4)
    way([(9.8, 491), (7.4, 506), (6.9, 540), (3.4, 561)], 0.8, 0.42, 0.4)
    way([(-0.8, 580), (-1.4, 598), (0.0, 612)], 1.9, 0.62, 0.3)
    for sx in (-1, 1):                                      # and across the yard to the two end gates, and the streets beyond them
        way([(sx * 1.6, 580), (sx * 16.0, 591), (sx * 60.0, 596.5), (sx * 168.0, 596.2)], 1.5, 0.58, 0.45)
        way([(sx * 2.0, 612), (sx * 24.0, 603), (sx * 90.0, 598.5)], 0.7, 0.4, 0.5)
        way([(sx * 188.0, 596), (sx * 240.0, 594), (sx * 330.0, 590)], 1.5, 0.55, 0.6)
        way([(sx * 188.0, 595), (sx * 205.0, 578), (sx * 214.0, 562)], 0.9, 0.45, 0.4)
    for sx in (-1, 1):
        way([(sx * 5, 565), (sx * 34, 562.5), (sx * 130, 561), (sx * 330, 561)], 0.8, 0.45, 0.5)
        way([(sx * 15, 495), (sx * 9, 503), (sx * 3.4, 512)], 0.7, 0.42, 0.3)
    way([(0.0, 628), (2.5, 676), (-3.0, 735), (5.0, 772)], 1.0, 0.5, 0.8)
    for (x, y, rz) in hut_places():                         # from every hut to the beat behind it
        s, c = math.sin(rz), math.cos(rz)
        ax, ay = x + 3.6 * s, y - 3.6 * c                   # before the door
        out.append(('spot', ax, ay, 1.4, 0.6))
        out.append(('line', ax, ay, ax + 6.0 * c, ay + 6.0 * s, 0.5, 0.45))
        out.append(('line', ax + 6.0 * c, ay + 6.0 * s, x + 6.0 * c - 6.3 * s, y + 6.0 * s + 6.3 * c, 0.5, 0.45))
    return out


def raised_way(C, dy=0.0, flat=False):
    """The raised walk from the 乾清門 to the 乾清宮, swept this evening for the lantern archway that stands on it: a lane of the old slabs down the middle and
    up the slope to the terrace, as far as the bare floor of the porch, with the snow of it thrown up on either side but where the archway stands and the
    men go to and fro who look after its lamps.  dy, flat: for a test on level ground."""
    from . import banks, site
    mb, L = MB(), []
    for y0, y1 in ((105.6, 128.0), (128.0, 140.0), (140.0, 147.9)):
        site.swept_way(mb, -1.85, y0, 1.85, y1, 0.012)
    banks.bank(mb, 1.72, 105.6, 147.6, 0.0, 2, seed=31, skip=[(121.0, 126.6)], lumps=L, height=0.85, close=[(105.6, 147.6)])
    ob = mb.obj('Raised_way_swept', [mats.mat(n) for n in ('pave', 'walk_path', 'snow_bank')], C)
    up = lambda y: 0.0 * y if flat else np.interp(y, (128.0, 140.0), (1.5, 2.9))      # noqa: E731  (level to the foot of the slope, level again on the terrace)
    V = np.empty(3 * len(ob.data.vertices), np.float32)
    ob.data.vertices.foreach_get('co', V)
    V = V.reshape(-1, 3)
    V[:, 2] += up(V[:, 1])
    V[:, 1] += dy
    ob.data.vertices.foreach_set('co', V.ravel())
    ob.data.update()
    banks.crisp(ob)
    L = np.array(L, float)
    L[:, 2] += up(L[:, 1])
    L[:, 1] += dy
    banks.clods('Clods_walk', L, C, seed=9)
    return ob


def build(root, H):
    """Everything above; the new halls and gates join H (so the festival hangs its lanterns there)."""
    C = coll('Ming', root)
    H.update(halls_court(C))
    H.update(inner_court(C))
    H.update(side_palaces(C))
    H.update(que_gates(C))
    guard_huts(C)
    from . import caifang                            # 七層牌坊燈, the seven-row lantern stand before the 乾清宮
    caifang.stand('Paifang', 0.0, 124.8, 1.5, coll('Festival_arch', C))
    raised_way(coll('Festival_arch', C))
    return C
