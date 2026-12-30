"""The offices of the state on either hand of the 千步廊, and the market before the 大明門 (S01 looks down on both).

East of the avenue, all facing west (明英宗實錄, 1442, in 日下舊聞考 62): 宗人府, 吏部, 戶部, 禮部 from north to south, and in a
second row behind them 兵部, 工部, 鴻臚寺, 欽天監, 太醫院.  Outside the 長安左門 the 翰林院, facing north, between the
鑾駕庫 and the bridge over the 玉河 (日下舊聞考 64).  West of it, facing east: the five military commissions, 太常寺 south of the
後府 and 通政使司 south of that (the same); the order of the rest there is general knowledge, and the sizes are ours.

Plan of an office after the 禮部's own record: a front gate, a middle gate, galleries round the court, the great hall with
an office beside it, a rear hall between guest rooms, kitchens and stores behind; the bureaus in small courts on both flanks."""
import math
import numpy as np
from .core import MB, boxz, lathe, rng, T, proto_coll, instance, quat_z
from . import mats, courts
from .city import S_WALL, S_RIDGE, S_WOOD, S_PAVE, office_house, gate_lanterns, proto_tree_lite, _wall, _yard, _tint, worn_ways, _pool, _number, GATE

X_WALL = 52.0                                             # the avenue's own walls
STREET = (54.0, 74.0)                                     # 戶部街: between them and the first row
ROW1 = (74.0, 212.0)
BACK = (212.0, 226.0)                                     # 兵部街
ROW2 = (226.0, 340.0)
Y_N, Y_S = -1230.0, -1846.0                               # the 天街's south wall, the street before the 大明門
ZONE = (-352.0, 352.0, -1852.0, -1222.0)
HANLIN = (356.0, 436.0, -1318.0, -1232.0)

# (name, share of the row, how grand, how many bureaus a side)
EAST1 = [('宗人府', 0.9, 0.9, 3), ('吏部', 1.0, 1.0, 4), ('戶部', 1.25, 1.05, 6), ('禮部', 1.05, 1.0, 4)]
EAST2 = [('兵部', 1.15, 1.0, 4), ('工部', 1.1, 1.0, 4), ('鴻臚寺', 0.75, 0.8, 2), ('欽天監', 0.7, 0.8, 2), ('太醫院', 0.7, 0.8, 2)]
WEST1 = [('中府', 1.0, 1.0, 3), ('左府', 1.0, 0.95, 3), ('右府', 1.0, 0.95, 3), ('前府', 1.0, 0.95, 3)]
WEST2 = [('後府', 1.0, 0.95, 3), ('太常寺', 1.0, 0.95, 3), ('通政使司', 0.8, 0.85, 2), ('錦衣衛', 1.2, 0.95, 5)]


OLD = []                                                  # the old trees of the two streets behind the avenue's walls: x, y, z, size
WARM = []                                                 # the rooms of the last office where somebody sits up (local x, y, z of the ridge): each has its stove


def office(mb, r, W, D, grand, bureaus, green, bare, lanes, night=0.0, poles=False):
    """One office on W (along the street) x D, its front (local -y) on the street."""
    WARM.clear()

    def add(cx, cy, w, d, h, rz=0.0, lit=0.0, z=0.0, rise=None, **kw):
        k0 = len(mb.V)
        rise = rise or d * r.uniform(0.26, 0.31)
        office_house(mb, cx, cy, w, d, h, rz, rise=rise, z=z, **kw)
        _tint(mb, k0, (lit if lit else r.random() * 0.9 + 0.05, 0.0, math.hypot(d / 2 + kw.get('ov', 0.85), rise) / 20.0, 1))
        if lit > 0.25:
            WARM.append((cx, cy, z + h + 0.24 * d))

    def plain(f, *a, **kw):
        k0 = len(mb.V)
        f(mb, *a, **kw)
        _tint(mb, k0, (0.5, 0, 0, 1))
    y0, y1 = -D / 2, D / 2
    plain(_yard, W, D, 0.8, 3.6)
    # the front gate, three bays deep in the wall, with the porters' rooms either side and a pair of big lanterns
    add(0.0, y0 + 3.6, 16.5 * grand, 9.4, 5.6, ov=1.2, win=False, rise=3.6)
    k0 = len(mb.V)
    gate_lanterns(mb, 0.0, y0 - 0.7, 0.0, z=3.5, sep=5.2)
    _tint(mb, k0, (0.85, 0, 0, 1))
    for sx in (-1, 1):
        a = 8.9 * grand
        L = (W / 2 - 1.0 - a) * r.uniform(0.62, 0.96)
        add(sx * (a + L / 2), y0 + 3.2, L, 5.0, 3.4, math.pi, lit=0.35 if r.random() < 0.5 else 0.03)
    # the middle of the plot, one court behind another
    c = 26.5 * grand                                      # half its width
    ym = y0 + r.uniform(24.0, 28.0)
    yh = y1 - r.uniform(43.0, 47.0)
    for sx in (-1, 1):
        plain(_wall, sx * c - 0.3, y0 + 9.0, sx * c + 0.3, y1 - 0.8, 3.2)
        plain(_wall, min(sx * 9.6, sx * c), ym - 0.3, max(sx * 9.6, sx * c), ym + 0.3, 3.2)
    add(0.0, ym, 22.0 * grand, 8.8, 5.3, ov=1.2, win=False, rise=3.3)
    add(-c + 4.2, (y0 + 9 + ym) / 2 + 1.0, ym - y0 - 14.0, 5.2, 3.4, math.pi / 2, lit=0.03)
    # galleries down both sides of the great court (周廡), and the great hall on its platform with a terrace before it
    L = yh - ym - 15.0
    for sx in (-1, 1):
        add(sx * (c - 4.0), ym + 7.5 + L / 2, L, 5.8, 3.8, -sx * math.pi / 2, lit=night if r.random() < 0.6 else 0.02)
    hw = 33.0 * grand                                     # (it stands head and shoulders above everything else within the walls)
    plain(boxz, -hw / 2 - 1.8, yh - 10.4, 0.0, hw / 2 + 1.8, yh + 9.2, 1.4, mat=S_PAVE)
    plain(boxz, -9.5, yh - 16.0, 0.0, 9.5, yh - 10.4, 1.2, mat=S_PAVE)
    add(0.0, yh, hw, 16.4, 6.7, ov=1.9, rise=6.3, z=1.4, lit=0.02, bays=5 if grand < 1.02 else 7)
    add(hw / 2 + 5.4, yh + 1.0, 7.0, 8.0, 3.8, lit=max(night, 0.02), bays=2, ridge_ends=False)       # 司務廳
    add(-hw / 2 - 5.0, yh + 1.0, 6.2, 7.2, 3.6, lit=0.02, bays=2, ridge_ends=False)
    # the rear hall between its guest rooms; kitchens and stores along the back
    yr = yh + 25.0
    add(0.0, yr, 24.0 * grand, 11.0, 5.4, ov=1.4, rise=4.0, z=0.6, lit=night, bays=5)
    for sx in (-1, 1):
        add(sx * (c - 3.7), yh + 17.5, 13.0, 5.4, 3.5, -sx * math.pi / 2, lit=0.4 * night)
    add(r.uniform(-2, 2), y1 - 4.2, 2 * c - r.uniform(5, 14), 5.6, 3.4, 0.0, lit=0.03)
    # the bureaus: courts of three ranges in a row down each flank, no two quite alike
    rooms = []
    for sx in (-1, 1):
        a, b = c + 0.6, W / 2 - 0.8
        w = b - a
        cuts = np.linspace(y0 + 9.5, y1 - 1.0, bureaus + 1)
        cuts[1:-1] += r.uniform(-3.0, 3.0, bureaus - 1)
        for j, (ya, yb) in enumerate(zip(cuts[:-1], cuts[1:])):
            d, x = yb - ya, sx * (a + b) / 2
            on = night if r.random() < 0.3 else 0.02
            if j:
                plain(_wall, x - w / 2, ya - 0.25, x + w / 2, ya + 0.25, 2.8)
            if d < 15:
                add(x, yb - 4.0, w - r.uniform(2, 6), 5.6, 3.6, lit=on)
                continue
            rooms.append((sx, x, w, ya, yb, 'room'))
            if r.random() < 0.24:                         # no bureau here but open ground: a stack-yard, a kitchen garden, old trees round a shed
                rooms[-1] = (sx, x, w, ya, yb, 'open')
                add(x + r.uniform(-0.25, 0.25) * w, yb - 3.4, r.uniform(7.0, 11.0), 4.8, 2.9, lit=0.02, ridge_ends=False)
                for _ in range(int(r.integers(2, 6))):
                    (green if r.random() < 0.25 else bare).append((x + r.uniform(-0.42, 0.42) * w, ya + r.uniform(0.12, 0.7) * d))
                continue
            add(x + r.uniform(-1, 1), yb - 4.4, min(w - 1.5, r.choice([14.0, 17.5, 21.0, 25.0])), r.uniform(6.2, 7.4), r.uniform(3.8, 4.3), lit=on)
            for q in (-1, 1):
                l_ = (d - 11.0) * r.uniform(0.55, 0.95)
                if l_ > 5.5 and w > 22 and r.random() < 0.82:
                    add(x + q * (w / 2 - 3.1), ya + 1.6 + (d - 11.0) / 2, l_, r.uniform(4.6, 5.4), 3.3, -q * math.pi / 2, lit=on * float(r.random() < 0.5))
            for _ in range(int(r.choice([0, 1, 2], p=[0.25, 0.5, 0.25]))):
                bare.append((x + r.uniform(-0.3, 0.3) * w, ya + r.uniform(0.22, 0.6) * d))
            lanes.append((sx * c * 0.8, ya + d * 0.35, x, ya + d * 0.35 + r.uniform(-1, 1), 0.6))
    # old cypresses in pairs before the hall, and the way people walk
    n = int(r.integers(2, 5))
    for sx in (-1, 1):                                    # (and 槐 that have grown over the roofs, in the forecourt and behind the great hall)
        for (v, p) in (((y0 + 9 + ym) / 2 + 2.0, 0.7), (yh + 14.0, 0.6)):
            if r.random() < p:
                bare.append((sx * r.uniform(6.0, c - 8.0), v + r.normal(0, 1.5)))
    for k in range(n):
        for sx in (-1, 1):
            if r.random() < 0.85:
                green.append((sx * (10.5 + r.normal(0, 0.5)), ym + 12.0 + k * (L - 6.0) / max(n, 1) + r.normal(0, 0.8)))
    lanes += [(0.0, y0 - 6.0, r.uniform(-0.6, 0.6), yh - 15.0, 1.5), (hw / 2 + 4.6, yh - 4.0, 1.5, yh - 19.0, 0.7), (c - 7.4, ym + 6.0, c - 7.4, yh - 9.0, 0.6),
              (-c + 7.4, ym + 9.0, -c + 7.4, yh - 9.0, 0.6)]
    for (wx, wy, _) in WARM:                              # and one who sits up late has been to the gate and back
        if 3.0 < abs(wx) < c - 2.0:
            lanes.append((wx * 0.92, wy, 0.0, wy - r.uniform(3.0, 9.0), 0.45))
    # swept ways and all that stands and lies about  (with dice of its own: the plan stays as it is)
    courts.office_courts(mb, np.random.default_rng(int(W * 977 + D * 131 + 7 * bureaus)), W, y0, y1, c, ym, yh, yr, hw, rooms, night, poles)


def hanlin(mb, r, W, D, green, bare, lanes):
    """翰林院: small, its gate to the north; three courts of modest halls and a garden with a well and a pavilion."""
    def add(cx, cy, w, d, h, rz=0.0, lit=0.0, **kw):
        k0 = len(mb.V)
        rise = d * r.uniform(0.27, 0.31)
        office_house(mb, cx, cy, w, d, h, rz, rise=rise, **kw)
        _tint(mb, k0, (lit or 0.02, 0.0, math.hypot(d / 2 + kw.get('ov', 0.85), rise) / 20.0, 1))
    k0 = len(mb.V)
    _yard(mb, W, D, 0.7, 3.2)
    _tint(mb, k0, (0.5, 0, 0, 1))
    y0 = -D / 2
    add(0, y0 + 2.8, 9.5, 6.4, 4.3, win=False)
    k0 = len(mb.V)
    gate_lanterns(mb, 0.0, y0 - 0.6, 0.0, z=3.1, sep=3.6)
    _tint(mb, k0, (0.7, 0, 0, 1))
    for (y, w, d, h, lit) in ((y0 + 19, 11.0, 6.0, 4.0, 0.0), (y0 + 42, 17.5, 9.6, 4.8, 0.6), (y0 + 64, 15.0, 8.2, 4.4, 0.0)):
        add(0, y, w, d, h, lit=lit, win=h > 4.1, ov=1.0)
        for sx in (-1, 1):
            add(sx * 17.0, y - 9.0, 12.0, 5.4, 3.5, -sx * math.pi / 2, lit=0.5 if r.random() < 0.3 else 0.0)
    for _ in range(9):
        (green if r.random() < 0.4 else bare).append((r.choice([-1, 1]) * r.uniform(23, W / 2 - 3), r.uniform(-0.42, 0.45) * D))
    lanes.append((0, y0 - 5, 0, y0 + 60, 1.1))


def build(C, trees_c=None):
    """All of them.  Returns dict(green, bare: where trees stand; smoke)."""
    r = rng(1442)
    mb = MB()
    out = dict(green=[], bare=[], smoke=[])
    lanes, stoves = [], []
    OLD.clear()

    def put(sub, cx, cy, rz, g, b, ln):
        mb.extend(sub, T(cx, cy, 0.0, rz))
        c, s = math.cos(rz), math.sin(rz)
        at = lambda x, y: (cx + x * c - y * s, cy + x * s + y * c)
        out['green'] += [(*at(*p), 0.0) for p in g]
        out['bare'] += [(*at(*p), 0.0) for p in b]
        lanes.extend((*at(q[0], q[1]), *at(q[2], q[3]), q[4]) for q in ln)
    for rows, sx in (((EAST1, EAST2), 1), ((WEST1, WEST2), -1)):
        for row, (xa, xb) in zip(rows, (ROW1, ROW2)):
            share = np.array([q[1] for q in row])
            gap = 7.0
            edge = Y_N - np.r_[0.0, np.cumsum(share / share.sum() * (Y_N - Y_S - gap * (len(row) - 1)))]
            for i, (nm, _, grand, bureaus) in enumerate(row):
                yb, ya = edge[i] - gap * i, edge[i + 1] - gap * i
                D = (xb - xa) - r.uniform(0.0, 7.0)
                sub, g, b, ln = MB(), [], [], []
                office(sub, r, yb - ya, D, grand, bureaus, g, b, ln, night=0.75 if r.random() < 0.6 else 0.1, poles=nm in ('中府', '左府', '右府', '前府', '後府', '錦衣衛', '兵部'))
                put(sub, sx * (xa + D / 2), (ya + yb) / 2, -sx * math.pi / 2, g, b, ln)
                stoves += [(sx * (xa + D / 2 + q[1]), (ya + yb) / 2 - sx * q[0], q[2]) for q in WARM]
                out['smoke'].append((sx * (xa + D - 5.0), (ya + yb) / 2 + r.uniform(-12, 12), 5.6))
                if i:                                     # the lane between two offices, with a tree or two
                    y = yb + gap / 2
                    lanes.append((sx * xa, y, sx * xb, y, 1.3))
        for x, w in ((sum(STREET) / 2, 5.0), (sum(BACK) / 2, 3.6), (346.0, 2.6)):
            lanes.append((sx * x, Y_S - 4.0, sx * x, Y_N + 2.0, w))
        for y in np.arange(Y_S + 20.0, Y_N - 20.0, 23.0):  # 槐 along the street under the avenue's wall
            if r.random() < 0.72:
                out['bare'].append((sx * (57.0 + r.normal(0, 0.5)), y + r.normal(0, 4.0), 0.0))
        # and among them the old ones, older than the ministries: half as high again as the avenue's wall and gallery together.  With the moon low behind them
        # their crowns lie on the avenue's snow (the ridge of the gallery alone ruled a line down it a quarter of a mile long)
        q = rng(1420 + sx)
        for y in np.arange(Y_S + 9.0, Y_N - 14.0, 15.5):
            if q.random() < 0.78:
                OLD.append((sx * (57.6 + q.normal(0, 0.8)), y + q.normal(0, 4.5), 0.0, q.uniform(1.62, 2.35)))
    sub, g, b, ln = MB(), [], [], []
    hanlin(sub, r, HANLIN[1] - HANLIN[0], HANLIN[3] - HANLIN[2], g, b, ln)
    put(sub, (HANLIN[0] + HANLIN[1]) / 2, (HANLIN[2] + HANLIN[3]) / 2, math.pi, g, b, ln)
    mb.obj('Ministries', [mats.mat(m) for m in ('house_wall', 'tile_office', 'ridge_office', 'window_office', 'wood_dark', 'pave', 'lantern_town', 'pool_town', 'snow', 'cope_office', 'wall_office', 'swept_office')], C)
    # the streets are strips of worn snow; in the courts, empty for the ten days' holiday but for the porters, the paths go on the snow map (street_ways)
    worn_ways(C, 'Ministry_ways', [q for q in lanes if q[4] > 1.6], [], [], z=0.03)
    COURTS[:] = [q for q in lanes if q[4] <= 1.6]
    from . import dressing                                 # a thin thread of smoke from most of the rooms where a lamp still burns
    r_ = rng(1443)
    stoves = np.array([q for q in stoves if r_.random() < 0.7])
    dressing.plumes('Ministry_smoke', stoves + np.c_[r_.normal(0, 0.8, len(stoves)), r_.normal(0, 1.5, len(stoves)), np.zeros(len(stoves))], C, scale=(0.42, 0.9), seed=33)
    old = np.array(OLD)
    for v in range(3):
        q = old[v::3]
        instance(f'Ministry_old_trees_{v}', proto_tree_lite(v), q[:, :3], quat_z(r_.uniform(0, 6.28, len(q))), q[:, 3], C)
    print('[yamen] stoves', len(stoves))
    print(f'[yamen] 18 offices, {len(mb.V)} parts, trees {len(out["green"])} + {len(out["bare"])}')
    return out


# ─────────────────────────────────────────────────────────── the market before the 大明門
def m_awning(name):
    """Reed mats and patched cloth over a stall (Col: its colour), most of the snow knocked off it, and the lamps beneath shining
    through: seen from the air a night market is its lit roofs."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 2.2, 4, 0.65)
    col = b.mixc(1.0, b.attr('Col'), b.mixc(n, (0.55, 0.55, 0.55), (1.25, 1.2, 1.15)), 'MULTIPLY')
    keep = b.maprange(b.math('ADD', b.noise(pos, 0.55, 4, 0.62), b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 0.35)), 0.44, 0.55, 0.0, 1.0)
    # (nearly half of each roof has snow on it again, and over the poles beneath the mats lie in dark folds: all bare and lit through
    # alike the stalls were flat orange cards)
    x_ = b.sep(b.coord('Object'))[0]
    fold = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('MULTIPLY_ADD', x_, 1 / 1.05, 0.5)), 0.5)), 0.0, 0.16, 0.45, 1.0, 'SMOOTHSTEP')
    cloth = col
    col, rough, _ = mats._fresh(b, col, 0.85, up=(0.55, 0.8), scale=0.06, sheltered=False, extra=keep)
    # light through the weave: strongest over the lamp at the front, none in the back wall or through what snow is left
    obj = b.sep(b.coord('Object'))
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    near = b.math('MULTIPLY', b.maprange(obj[1], -2.0, 1.4, 1.0, 0.22), b.maprange(b.sep(b.geom('Normal'))[2], 0.3, 0.7, 0.12, 1.0))
    # (no two alike: here three lamps under it, there one, burning low)
    near = b.math('MULTIPLY', b.math('MULTIPLY', near, b.maprange(b.math('POWER', rnd, 1.7), 0.0, 1.0, 0.1, 1.4)), b.maprange(obj[2], 1.75, 1.95, 0.0, 1.0))
    near = b.math('MULTIPLY', near, fold)
    thin = b.mixc(1.0, b.mixc(0.35, cloth, (0.2, 0.15, 0.09)), (1.0, 0.46, 0.15), 'MULTIPLY')
    b.out(b.principled(base=col, rough=rough, emit=thin, emit_s=b.math('MULTIPLY', b.math('MULTIPLY', near, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', keep, 0.85))), AWNING_GLOW)))
    return m


AWNING_GLOW = 3.4


mats.m_awning = m_awning


CLOTHS = ((0.24, 0.17, 0.095, 1), (0.3, 0.2, 0.08, 1), (0.035, 0.07, 0.15, 1), (0.22, 0.03, 0.02, 1), (0.32, 0.26, 0.18, 1), (0.16, 0.12, 0.08, 1))
NSTALL = 16


def _stall(k):
    """One stall some four metres wide, open to local -y: poles, whatever its owner had for a roof, a counter with goods.  By turns the roof is a reed mat
    falling to the back, a mat over a ridge pole, a cloth tied to four poles of different heights with a belly of snow in it, or two mats of two colours one
    under the other; none is level, square or whole.  (Sixteen boxes with flat lids, set in ruled rows, were a container yard.)"""
    from .core import grid
    r = rng(300 + k)
    mb = MB()
    form = ('lean', 'ridge', 'two', 'sail', 'lean', 'two', 'lean', 'ridge')[k % 8]
    w, d, hf, hb = r.uniform(2.7, 5.4), r.uniform(2.1, 3.3), r.uniform(2.35, 2.95), r.uniform(1.75, 2.2)
    col, col2 = np.array(CLOTHS[k % len(CLOTHS)]), np.array(CLOTHS[(3 * k + 1) % len(CLOTHS)])
    lop, sag = r.uniform(-0.3, 0.3), r.uniform(0.1, 0.2)
    top = {}
    for sx in (-1, 1):
        for (y, h) in ((-d / 2, hf), (d / 2, hb)):
            h = h + lop * sx * 0.5 + (r.uniform(-0.3, 0.35) if form == 'sail' else 0.0)
            top[(sx, y > 0)] = h
            lean = r.normal(0, 0.05, 2)
            e = 0.04
            V = [(sx * w / 2 + p * e + lean[0] * q, y + o * e + lean[1] * q, q) for q in (0.0, h + 0.12) for p, o in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            mb.add(V, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], mat=1)

    def mat(x0, x1, y0, y1, z, c, nu=13, nv=9):
        """A mat or cloth over x0..x1, y0..y1 at height z(u, v), its edges uneven, the front one hanging down a little."""
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij')
        edge = (np.minimum(u, 1 - u) < 0.01) | (np.minimum(v, 1 - v) < 0.01)
        x = x0 + (x1 - x0) * u + r.normal(0, 0.05, u.shape) * edge
        y = y0 + (y1 - y0) * v + (r.normal(0, 0.06, u.shape) + 0.09 * np.sin(9.0 * u + k)) * edge
        zz = z(u, v) + r.normal(0, 0.016, u.shape) - 0.05 * np.abs(np.sin(u * math.pi * max(2, round((x1 - x0) / 1.05)))) ** 0.7
        zz = zz - np.where(v < 0.01, r.uniform(0.06, 0.24, u.shape), 0.0) - np.where(v > 0.99, r.uniform(0.0, 0.14, u.shape), 0.0)
        tone = np.ones((nu, nv, 4))
        tone[..., :3] = c[:3] * (1 + 0.25 * np.sin(5.0 * u + 3 * v + k)[..., None])
        grid(mb, np.stack([x, y, zz], -1), mat=0, smooth=True, vcol=tone)
    o, y0, y1 = r.uniform(0.25, 0.6), -d / 2 - r.uniform(0.4, 0.95), d / 2 + r.uniform(0.15, 0.4)
    lean_ = lambda u, v: hf + 0.12 + (hb - hf) * v + lop * (u - 0.5) - sag * np.sin(np.pi * v) - 0.07 * np.sin(np.pi * u)                      # noqa: E731
    if form == 'lean':
        mat(-w / 2 - o, w / 2 + o, y0, y1, lean_, col)
        if k % 4 == 0:                                    # a patch thrown over where it leaked
            q = r.uniform(-0.3, 0.1) * w
            mat(q, q + 0.45 * w, y0 + 0.3 * d, y1 - 0.1, lambda u, v: lean_((q + 0.45 * w * u + w / 2 + o) / (w + 2 * o), 0.25 + 0.7 * v) + 0.05, col2, 7, 6)
    elif form == 'ridge':
        hr = hf + r.uniform(0.35, 0.65)
        mat(-w / 2 - o, w / 2 + o, y0, y1, lambda u, v: np.interp(v, (0, 0.5, 1), (hf - 0.12, hr, hb)) + lop * (u - 0.5) - 0.12 * np.sin(2 * np.pi * np.abs(v - 0.5)) - 0.12 * np.sin(np.pi * u) * (np.abs(v - 0.5) < 0.2), col, 13, 11)
        boxz(mb, -w / 2 - o - 0.2, (y0 + y1) / 2 - 0.035, hr - 0.16, w / 2 + o + 0.2, (y0 + y1) / 2 + 0.035, hr - 0.09, mat=1)
    elif form == 'sail':
        c4 = [top[(-1, False)], top[(1, False)], top[(-1, True)], top[(1, True)]]
        mat(-w / 2 - 0.12, w / 2 + 0.12, -d / 2 - 0.12, d / 2 + 0.12, lambda u, v: (c4[0] * (1 - u) + c4[1] * u) * (1 - v) + (c4[2] * (1 - u) + c4[3] * u) * v - 0.42 * np.sin(np.pi * u) * np.sin(np.pi * v), col)
    else:
        q = r.uniform(-0.12, 0.12) * w
        mat(-w / 2 - o, q + 0.3, y0, y1, lean_, col, 9)
        mat(q - 0.1, w / 2 + o, y0 + r.uniform(0.2, 0.5), y1, lambda u, v: lean_(0.5 + 0.5 * u, v) - 0.34, col2, 9)
    # the back, if it has one: mats hung from the rear pole, short of the ground, one side drawn away
    if k % 5 != 2:
        for i in range(2):
            if r.random() < 0.8:
                xa, xb = (-w / 2, r.uniform(-0.1, 0.0) * w) if i == 0 else (r.uniform(0.02, 0.14) * w, w / 2)
                n = 8
                x = np.linspace(xa, xb, n)
                y = d / 2 + 0.05 * np.sin(np.linspace(0, 9, n) + k)
                lo = r.uniform(0.15, 0.7) + r.normal(0, 0.06, n)
                V = np.concatenate([np.c_[x, y + 0.1 * (q_ < 0.5), lo + (hb - 0.05 - lo) * q_] for q_ in (0.0, 0.5, 1.0)])
                c = np.tile(np.array([*(col2 if i else col)[:3] * 0.75, 1.0]), (3 * n, 1))
                F = np.array([(j * n + p, j * n + p + 1, (j + 1) * n + p + 1, (j + 1) * n + p) for j in range(2) for p in range(n - 1)])
                mb.add(V, F, mat=0, smooth=True, col=c[F.ravel()])
    if k % 3 == 1:
        boxz(mb, -w / 2 - 0.02, -d * 0.1, 0.4, -w / 2 + 0.02, d / 2, hb - 0.1, mat=0, col=(*col[:3] * 0.7, 1))
    # counter, or a couple of trestles, and what is sold off it
    boxz(mb, -w * 0.42, -d / 2 + 0.1, 0.62, w * 0.42, -d / 2 + 0.85, 0.7, mat=1)
    boxz(mb, -w * 0.42, -d / 2 + 0.1, 0.05, w * 0.42, -d / 2 + 0.13, 0.62, mat=0, col=(0.1, 0.03, 0.02, 1) if k % 2 else (0.03, 0.045, 0.09, 1))
    for _ in range(18):
        x, y, q = r.uniform(-w * 0.38, w * 0.38), -d / 2 + r.uniform(0.2, 0.75), r.uniform(0.07, 0.2)
        tint = np.array([(1, 0.8, 0.55), (1, 0.25, 0.15), (0.5, 0.7, 0.45), (1, 1, 0.9)][int(r.integers(0, 4))]) * r.uniform(0.08, 0.4)
        boxz(mb, x - q, y - q * 0.6, 0.7, x + q, y + q * 0.6, 0.7 + r.uniform(0.06, 0.3), mat=0, col=(*tint, 1))
    for _ in range(5):                                    # sacks and tubs, behind it and beside it
        x, y, q = r.choice([-1, 1]) * r.uniform(0.2, 0.62) * w, r.uniform(-0.5, 0.45) * d, r.uniform(0.18, 0.32)
        lathe(mb, [(0.0, 0.0), (q, 0.0), (1.12 * q, 0.6 * q), (0.9 * q, 1.5 * q), (0.0, 1.62 * q)], n=8, c=(x, y, 0.0), mat=1 if r.random() < 0.5 else 0, col=(0.2, 0.15, 0.09, 1), smooth=True)
    return mb.obj(f'proto_stall_{k}', [mats.mat('awning'), mats.mat('wood_dark')], proto_coll()), w, d, hf


def _parasol(k):
    """A hawker's great umbrella of oiled paper on a pole stuck in a tub, a yoke's two baskets under it."""
    r = rng(360 + k)
    mb = MB()
    R, h, n = r.uniform(1.05, 1.5), r.uniform(2.15, 2.6), 14
    col = np.array(((0.34, 0.2, 0.07), (0.26, 0.04, 0.025), (0.3, 0.24, 0.13), (0.05, 0.08, 0.15))[k % 4])
    v = np.linspace(0, 2 * math.pi, n, endpoint=False)
    t = r.uniform(0.04, 0.16)
    a = r.uniform(0, 6.3)
    V = [(0.0, 0.0, h + 0.42)]
    for q, z in ((0.35, 0.3), (0.72, 0.12), (1.0, -0.06), (1.0, -0.17)):
        V += [(R * q * math.cos(p), R * q * math.sin(p), h + z - (0.05 if i % 2 and q == 1.0 else 0.0) + t * R * q * math.cos(p - a)) for i, p in enumerate(v)]
    F = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [(1 + j * n + i, 1 + (j + 1) * n + i, 1 + (j + 1) * n + (i + 1) % n, 1 + j * n + (i + 1) % n) for j in range(3) for i in range(n)]
    c = np.ones((len(V), 4))
    c[:, :3] = col
    mb.add(np.array(V), F, mat=0, smooth=True, col=np.concatenate([c[list(f_)] for f_ in F]))
    boxz(mb, -0.03, -0.03, 0.0, 0.03, 0.03, h + 0.4, mat=1)
    for sx in (-1, 1):
        lathe(mb, [(0.0, 0.0), (0.24, 0.0), (0.33, 0.34), (0.3, 0.42), (0.0, 0.46)], n=9, c=(sx * r.uniform(0.5, 0.8), r.uniform(-0.3, 0.3), 0.0), mat=0, col=(0.22, 0.15, 0.07, 1), smooth=True)
    return mb.obj(f'proto_parasol_{k}', [mats.mat('awning'), mats.mat('wood_dark')], proto_coll())


SPILL = 14.0                               # (W to a stretch of thirteen paces, before the levels of fc.look)


def m_market_slush(name):
    """What three thousand pairs of boots have made of the snow between the stalls by eight in the evening: brown-grey slush, wet, with the yellow earth coming
    through and paler ridges where nobody has set a foot.  Col.r = how trodden (0: nothing of it)."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.geom('Position')
    n, f = b.noise(pos, 0.42, 5, 0.65), b.noise(pos, 3.4, 4, 0.7)
    e = b.sep(b.attr('Col'))[0]
    k = b.math('ADD', e, b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 1.1), b.math('MULTIPLY', b.math('SUBTRACT', f, 0.5), 0.6)))
    w = b.math('MULTIPLY', b.maprange(k, 0.28, 0.62, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(e, 0.01, 0.13, 0.0, 1.0, 'SMOOTHSTEP'))      # (nothing at all where Col.r is 0: the sheet has no rim)
    from . import env
    w = env.veil(b, w, smoke=False)                  # (or the air before it is counted twice, over the whole of the sheet)
    col = b.mixc(f, (0.1, 0.084, 0.066), (0.33, 0.305, 0.275))
    col = b.mixc(b.maprange(n, 0.56, 0.7, 0.0, 0.7), col, (0.088, 0.072, 0.054))
    wet = b.maprange(b.noise(pos, 0.8, 4, 0.6), 0.5, 0.64, 0.0, 1.0)
    rough = b.mixf(b.math('MULTIPLY', w, wet), 0.85, 0.34)
    b.out(b.principled(base=col, rough=rough, normal=b.bump(f, 0.6, 0.05), alpha=w))                # (where nobody has trodden, the square's own snow shows)
    return m


mats.m_market_slush = m_market_slush


def _slush(C, ys, r):
    """The ground of the market: a sheet over its lanes and the ways across them."""
    from .core import grid
    mb = MB()
    for sx in (-1, 1):
        x, y = np.meshgrid(np.arange(7.0, 80.1, 0.9), np.arange(-1944.0, -1851.9, 0.9), indexing='ij')
        lanes = np.zeros_like(x)
        for y0 in (ys[0], ys[2], ys[4]):                  # between two rows that face one another; a little of it goes in between the stalls
            u = np.abs(y - y0 - 5.8)
            lanes = np.maximum(lanes, np.clip((6.4 - u) / 3.4, 0, 1))
        for (y0, h) in ((-1857.2, 4.6), (-1938.3, 3.0)):
            lanes = np.maximum(lanes, 0.8 * np.clip((h + 1.4 - np.abs(y - y0)) / 2.4, 0, 1))
        for x0 in (r.uniform(24, 30), r.uniform(42, 52)):
            lanes = np.maximum(lanes, 0.56 * np.clip((3.6 - np.abs(x - x0 - 2.4 * np.sin(y / 7.0) - 0.9 * np.sin(y / 2.6))) / 3.0, 0, 1))
        lanes = np.maximum(lanes, 0.2 + 0.09 * np.sin(x / 5.3) * np.sin(y / 4.1))                       # (nowhere on this square has nobody been)
        lanes *= np.clip((x - 7.0) / 3.0, 0, 1) * np.clip((75.5 + 3.0 * np.sin(y / 5.0) - x) / 16.0, 0, 1) * np.clip((y + 1944.0) / 2.5, 0, 1) * np.clip((-1852.0 - y) / 2.5, 0, 1)
        c = np.ones((*x.shape, 4))
        c[..., 0] = lanes
        P = np.stack([sx * x, y, np.full_like(x, 0.03)], -1)
        grid(mb, P if sx > 0 else P[::-1], mat=0, smooth=True, vcol=c if sx > 0 else c[::-1])
    mb.obj('Market_slush', [mats.mat('market_slush')], C)


FOOT = []          # where the market has trodden the snow (joined to fc.people.FOOTFALL once the people are placed)


COURTS = []        # the paths in the ministries' courts, (x0, y0, x1, y1, half width), from build()


def street_ways():
    """Where the town has trodden the snow round the square since morning (into FOOT): the wide street east and west of it, the lane at the foot of the city's
    wall and the doors along both, the mouths of the ministries' streets, the yard of the 甕城 from its side gates to the great one, and the watch's track
    up on the wall."""
    from . import city, site
    r = rng(1370)

    def way(P, hw, w):
        P, hw = np.asarray(P, float), hw * r.uniform(0.88, 1.12)              # (of one width from end to end: where the width changes the painter lays one end over the other)
        for a, b in zip(P[:-1], P[1:]):
            FOOT.append(('line', *a, *b, hw, w))
    xs = np.arange(64.0, 452.0, 8.0)
    for sx in (-1, 1):
        # no street is trodden in one line: people and carts go round one another, and their tracks part and meet again
        for (y0, amp, wave, hw, w) in ((-1864.6, 1.9, 41.0, 2.3, 0.74), (-1861.2, 2.3, 27.0, 1.5, 0.7), (-1867.4, 1.8, 33.0, 1.2, 0.68), (-1858.0, 1.4, 46.0, 1.0, 0.56), (-1870.4, 1.2, 31.0, 0.9, 0.5),
                                       (-1941.3, 1.1, 38.0, 1.8, 0.74), (-1944.4, 1.4, 26.0, 1.0, 0.68), (-1947.6, 1.1, 35.0, 0.8, 0.45)):
            q = xs + r.uniform(0.0, 22.0)
            way(np.c_[sx * q, y0 + amp * np.sin(q / wave * 1.6 + r.uniform(0, 6.3)) + 0.4 * amp * np.sin(q / wave * 4.1 + r.uniform(0, 6.3))], hw, w)
        for (y0, amp, wave) in ((-1865.8, 1.5, 47.0), (-1860.4, 1.9, 58.0), (-1942.4, 0.9, 52.0)):        # carts: two ruts side by side
            y = y0 + amp * np.sin(xs / wave * 1.6 + r.uniform(0, 6.3)) + 0.3 * amp * np.sin(xs / wave * 5.0 + r.uniform(0, 6.3))
            for side in (-0.9, 0.9):
                way(np.c_[sx * xs, y + side], 0.42, 0.86)
        for x, hw in ((sum(STREET) / 2, 2.6), (sum(BACK) / 2, 2.2), (346.0, 1.6)):
            way([(sx * (x - 9.0), -1862.0), (sx * (x - 1.5), -1855.0), (sx * x, Y_S)], 0.7 * hw, 0.7)
            way([(sx * (x + 11.0), -1862.5), (sx * (x + 1.5), -1855.0), (sx * x, Y_S)], 0.5 * hw, 0.55)
    for (x0, y0, x1, y1, hw) in COURTS:
        a, d = np.array((x0, y0), float), np.array((x1 - x0, y1 - y0), float)
        L = float(np.linalg.norm(d))
        s = np.array([-d[1], d[0]]) / max(L, 1e-6)
        k = max(2, int(L / 11.0) + 1)
        off = np.cumsum(r.normal(0, 0.45, k)) * np.sin(np.linspace(0, math.pi, k))
        t = np.linspace(0, 1, k)
        way(a + d * t[:, None] + s * off[:, None], max(0.45, 0.72 * hw), 0.64 if hw > 1.2 else 0.52)
        if hw > 1.2 and L > 40:                            # beside the way to the hall a second, thinner one that has lost it here and there
            way(a + d * t[:, None] + s * (off + r.choice([-1, 1]) * (1.4 + 0.9 * np.sin(t * 5.0 + x0)))[:, None], 0.45, 0.45)
    for (x, y, yaw) in city.DOORS:                        # from their doors to the middle of the street before them
        d = np.array([math.sin(yaw), -math.cos(yaw)])
        s = np.array([-d[1], d[0]]) * r.choice([-1, 1])
        far = r.uniform(8.0, 14.0)
        way([(x, y), np.array([x, y]) + d * 0.45 * far + s * r.uniform(0, 1.5), np.array([x, y]) + d * far + s * r.uniform(3.0, 7.0)], 0.7, 0.62)
    X, g, y = site.WARD['X'] - site.WARD['hb'], site.WARD_GATE, site.Y['zhengyang'] - 16.5
    for sx in (-1, 1):
        way([(sx * (X + 1.0), g), (sx * 17.0, g + 3.0), (sx * 7.0, g + 12.0), (sx * 2.6, g + 28.0), (sx * 1.6, y)], 2.0, 0.86)
        way([(sx * (X + 1.0), g + 1.2), (sx * 20.0, g + 7.0), (sx * 9.0, g + 21.0), (sx * 3.6, y)], 0.8, 0.5)
        way([(sx * 13.0, g + 5.0), (sx * 19.0, g + 8.6)], 1.2, 0.75)       # to the chapel's gate
        way([(sx * (X + 14.0), g), (sx * (X + 27.0), g - 9.0), (sx * (X + 33.0), g - 34.0), (sx * (X + 20.0), g - 70.0)], 2.0, 0.84)
        for off, hw, w in ((0.0, 1.0, 0.68), (-1.9, 0.5, 0.5)):               # out of the side gate and off along the outside of the wall, clear of its bastions
            u = np.arange(140.0, 452.0, 24.0)
            way(np.r_[[(sx * (X + 16.0), g + 0.6), (sx * (X + 34.0), g + 5.0 + off), (sx * (X + 62.0), g + 11.0 + off)], np.c_[sx * u, g + 15.0 + off + 1.6 * np.sin(u / 23.0 + sx + off)]], hw, w)
        way([(sx * 54.0, site.Y['zhengyang'] + 2.0), (sx * 230.0, site.Y['zhengyang'] + 2.6), (sx * 440.0, site.Y['zhengyang'] + 1.4)], 0.5, 0.52)


def market(C, L):
    """棋盤街, the square between the 正陽門 and the 大明門: rows of stalls on either hand of the imperial way, under lanterns, on the
    festival's nights full of people until late; and lanterns set out on poles along the street that runs east and west of it."""
    FOOT.clear()
    from . import dressing, people, figures
    from .core import instance, quat_z
    r = rng(1368)
    protos = [_stall(k) for k in range(NSTALL)]
    S, lamp, goods, items, steam, high, poles = [], [], [], [], [], [], MB()
    ys = [-1927.0, -1915.5, -1903.0, -1891.5, -1879.0, -1867.5]
    for j, y0 in enumerate(ys):
        up = j % 2                                        # two and two rows face one another across a lane; between the pairs their backs
        for sx in (-1, 1):
            x = 12.5 + r.uniform(0, 6)
            end, ph, am = r.uniform(52, 71), r.uniform(0, 6.3), r.uniform(0.8, 1.9)       # no row is straight or as long as the next
            while x < end:
                y = y0 + am * math.sin(0.075 * x + ph) + 0.5 * math.sin(0.31 * x + 2 * ph)
                if r.random() < 0.2:
                    x += r.uniform(3.0, 8.0)
                    continue
                k = int(r.integers(0, len(protos)))
                _, w, d, hf = protos[k]
                cx, cy = sx * (x + w / 2), y + r.normal(0, 0.75)
                yaw = (0.0 if up else math.pi) + float(np.clip(r.normal(0, 0.17), -0.4, 0.4))
                S.append((k, cx, cy, yaw))
                f = np.array([math.sin(yaw), -math.cos(yaw)])
                s = np.array([math.cos(yaw), math.sin(yaw)])
                p = np.array([cx, cy]) + f * (d / 2 + 0.25) + s * r.uniform(-0.3, 0.3) * w
                lamp.append((*p, hf + 0.02))
                if r.random() < 0.42:                     # a pole lashed to the corner of the stall, a string of lanterns down it: this is what one sees over the heads of the crowd
                    e = np.array([cx, cy]) + f * (d / 2 + 0.1) + s * r.choice([-0.5, 0.5]) * w
                    top = r.uniform(4.6, 6.2)
                    boxz(poles, e[0] - 0.035, e[1] - 0.035, 0.0, e[0] + 0.035, e[1] + 0.035, top + 0.15)
                    g = e + f * 0.42
                    boxz(poles, min(e[0], g[0]) - 0.025, min(e[1], g[1]) - 0.025, top, max(e[0], g[0]) + 0.025, max(e[1], g[1]) + 0.025, top + 0.05)
                    for q in range(int(r.integers(1, 4))):
                        high.append((*g, top - 0.02 - 0.72 * q, float(q == 0)))
                if k % 8 in (1, 6):                       # a seller of lanterns: his wares hang in two rows across the front
                    for q in np.linspace(-0.42, 0.42, 6):
                        for zz in (hf - 0.02, hf - 0.62):
                            if r.random() < 0.85:
                                g = np.array([cx, cy]) + f * (d / 2 - 0.05 + r.normal(0, 0.05)) + s * q * w
                                goods.append((*g, zz))
                elif k % 8 in (3, 4, 5):                   # a cook-stall: its pots stand out before the counter, and their steam goes up past the edge of the mats
                    e = np.array([cx, cy]) + f * (d / 2 + 0.95) + s * r.choice([-0.4, 0.4]) * w
                    steam.append((*e, 1.0))
                # the seller, and whoever has stopped before his stall
                q = np.array([cx, cy]) - f * 0.35 + s * r.uniform(-0.25, 0.25) * w
                items.append((figures.townsman(int(r.integers(0, 3))), q[0], q[1], 0.0, yaw + r.normal(0, 0.3), int(r.random() < 0.5)))
                for _ in range(int(r.choice([0, 1, 2, 4, 6], p=[0.05, 0.14, 0.29, 0.3, 0.22]))):
                    q = np.array([cx, cy]) + f * (d / 2 + r.uniform(0.75, 2.6)) + s * r.uniform(-0.55, 0.55) * w
                    items.append((figures.townsman(int(r.integers(0, 6))), q[0], q[1], 0.0, yaw + math.pi + r.normal(0, 0.5), int(r.random() < 0.5)))
                x += w + r.uniform(0.3, 1.4)
            FOOT.append(('line', sx * 10.0, y0 + (-4.6 if up else 4.6), sx * 70.0, y0 + (-4.6 if up else 4.6), 3.4, 0.95))
    # along either edge of the emperor's way too, between the market's two halves, poles with a string of lanterns each, up to the 大明門
    for sx in (-1, 1):
        y = -1937.0 + r.uniform(0, 3)
        while y < -1853.0:
            e = np.array([sx * (8.4 + r.normal(0, 0.25)), y])
            top = r.uniform(3.9, 5.4)
            boxz(poles, e[0] - 0.035, e[1] - 0.035, 0.0, e[0] + 0.035, e[1] + 0.035, top + 0.15)
            boxz(poles, min(e[0], e[0] - sx * 0.42) - 0.025, e[1] - 0.025, top, max(e[0], e[0] - sx * 0.42) + 0.025, e[1] + 0.025, top + 0.05)
            for q in range(int(r.integers(1, 4))):
                high.append((e[0] - sx * 0.42, e[1], top - 0.02 - 0.72 * q, float(q == 0)))
            y += r.uniform(6.5, 11.5)
    # hawkers who have no stall: set down anywhere in the lanes and by the way, a lantern on a stick beside them, a few folk round each
    shade = []
    for i_ in range(84):
        x, y = r.choice([-1, 1]) * r.uniform(7, 66), ys[int(r.choice([0, 2, 4]))] + 5.8 + r.normal(0, 2.0)
        if r.random() < 0.3:
            x, y = r.choice([-1, 1]) * r.uniform(5.5, 74), r.choice([-1856.0, -1941.0]) + r.normal(0, 2.5)
        a = r.uniform(0, 2 * math.pi)
        lamp.append((x + 0.8 * math.cos(a), y + 0.8 * math.sin(a), 1.95 + r.normal(0, 0.12)))
        if i_ % 2:
            shade.append((x - 0.5 * math.sin(a), y + 0.5 * math.cos(a), a))
        n = int(r.integers(2, 7))
        items.append((figures.townsman(int(r.integers(0, 3))), x, y, 0.0, a, 0))
        for q in np.linspace(-1.5, 1.5, n) + r.normal(0, 0.12, n):
            c_, s_ = math.sin(a + q), -math.cos(a + q)
            items.append((figures.townsman(int(r.integers(0, 6))), x + c_ * 1.45, y + s_ * 1.45, 0.0, a + q + math.pi + r.normal(0, 0.3), int(r.random() < 0.5)))
    # people in twos, threes and longer strings between the rows and across the square: women in white silk in files of their own
    # (nearly four thousand in all, most of them in the lanes under the lamps: with fewer, from over the gate, it was a row of lit sheds with
    # nobody there and the crowd out in the dark)
    for _ in range(1050):
        sx = r.choice([-1, 1])
        lane = r.random() < 0.87
        x, y = (sx * r.uniform(9, 68), ys[int(r.choice([0, 2, 4]))] + 5.8 + float(np.clip(r.normal(0, 1.7), -3.3, 3.3))) if lane else (r.uniform(-9, 9) if r.random() < 0.6 else sx * r.uniform(9, 70), r.uniform(-1938, -1851))
        a = r.choice([-1, 1]) * math.pi / 2 if lane else r.choice([0.0, math.pi]) + r.normal(0, 0.4)
        n = int(r.choice([1, 2, 3, 4, 7], p=[0.16, 0.36, 0.26, 0.12, 0.1]))
        women = n > 3 or r.random() < 0.2
        h = np.array([math.sin(a), -math.cos(a)])
        for i in range(n):
            q = np.array([x, y]) - h * (i // 2) * 0.95 + np.array([h[1], -h[0]]) * ((i % 2) - 0.5) * 0.75 + r.normal(0, 0.1, 2)
            items.append((figures.townsman(3 + int(r.integers(0, 3)), women), q[0], q[1], 0.0, a + r.normal(0, 0.15), int(r.random() < 0.5)))
    for (x0, x1, w_) in ((-9.0, 9.0, 0.9),):
        for x in np.linspace(x0 + 2, x1 - 2, 4):
            FOOT.append(('line', x, -1945.0, x + r.normal(0, 1.5), -1846.0, 1.9, w_))
    FOOT.extend([('line', -76.0, -1857.5, 76.0, -1857.0, 4.0, 0.9), ('line', -72.0, -1938.0, 72.0, -1938.5, 2.5, 0.8)])
    street_ways()
    _slush(C, ys, rng(1370))
    shade = np.array(shade)
    for k in range(5):
        q = shade[k::5]
        instance(f'Market_parasol_{k}', _parasol(k), np.c_[q[:, :2], np.zeros(len(q))], quat_z(q[:, 2]), r.uniform(0.85, 1.2, len(q)), C)
    for k, (ob, *_) in enumerate(protos):
        q = np.array([s[1:] for s in S if s[0] == k])
        if len(q):
            instance(f'Market_stall_{k}', ob, np.c_[q[:, :2], np.zeros(len(q))], quat_z(q[:, 2]), np.c_[r.uniform(0.86, 1.14, len(q)), r.uniform(0.86, 1.14, len(q)), r.uniform(0.9, 1.1, len(q))], C)
    people._place(C, 'Townspeople', items, r)
    lamp, goods = np.array(lamp), np.array(goods)
    c = r.choice(['red', 'yellow', 'white'], len(lamp), p=[0.55, 0.3, 0.15])
    # (here three wicks and there one; and one stall in five is packing up: with a like lamp under every awning the square was one orange smear)
    rb = rng(1369)
    burn = np.clip(rb.lognormal(-0.25, 0.65, len(lamp)), 0.18, 2.1) * np.where(rb.random(len(lamp)) < 0.2, 0.12, 1.0)
    for col in ('red', 'yellow', 'white'):
        dressing.hang(f'Market_lamp_{col}', lamp[c == col], L, 'shadeng', col, 0.55, seed=len(col), power=[float(v) for v in 42.0 * burn[c == col]],
                      gain=[float(v) for v in np.clip(1.2 + 0.55 * np.log2(burn[c == col]), -0.6, 1.7)])
    c = r.choice(['red', 'yellow', 'white', 'green'], len(goods), p=[0.4, 0.25, 0.2, 0.15])
    for col in ('red', 'yellow', 'white', 'green'):
        dressing.hang(f'Market_goods_{col}', goods[c == col], L, 'shadeng' if col != 'white' else 'gongdeng', col, 0.36, seed=len(col) + 9, power=0.0, gain=0.3)
    high = np.array(high)
    poles.obj('Market_poles', [mats.mat('wood_dark')], C)
    c = r.choice(['red', 'yellow'], len(high), p=[0.7, 0.3])
    for col in ('red', 'yellow'):
        for lead in (0.0, 1.0):                           # (one candle's light for each string)
            q = (c == col) & (high[:, 3] == lead)
            dressing.hang(f'Market_high_{col}_{int(lead)}', high[q, :3], L, 'shadeng', col, 0.6, seed=len(col) + 40 + int(lead), power=30.0 * lead, gain=1.0)
    # what all of these together throw on the slush of the lanes, and a little of it out between the stalls behind.  (The lamps hang under the awnings and
    # light the goods: with those alone the snow a pace from them lay as cold and clean as in an empty square)
    from .aoshan import _wash
    rs = rng(1371)
    for i, (y0, wide, much) in enumerate([(ys[0] + 5.8, 6.5, 1.0), (ys[2] + 5.8, 6.5, 1.0), (ys[4] + 5.8, 6.5, 1.0), (ys[1] + 6.2, 4.0, 0.42), (ys[3] + 6.2, 4.0, 0.42),
                                          (ys[5] + 5.0, 6.0, 0.4), (ys[0] - 5.0, 6.0, 0.4)]):
        for sx in (-1, 1):
            for j, x in enumerate(np.linspace(19.0, 66.0, 4)):
                _wash(f'Market_spill_{i}_{sx}_{j}', L, (sx * (x + rs.normal(0, 1.5)), y0 + rs.normal(0, 0.4), 3.7), (0.0, 0.0, rs.normal(0, 0.05)), 13.0, wide,
                      SPILL * much * float(rs.uniform(0.45, 1.5)), (1.0, 0.5, 0.17), spread=160.0)
    if steam:                                             # the breath of the cook-stalls, white over the lamps
        steam = np.array(steam)
        dressing.plumes('Market_steam', np.vstack([steam, steam[::2] + r.normal(0, 0.5, steam[::2].shape) * (1, 1, 0)]), C, scale=(0.26, 0.6), seed=31, lit=0.9)
    # 東江米巷 and 西江米巷: lanterns in clusters on poles before the houses, no higher than a man can reach to light them,
    # thinning out away from the square
    P, posts = [], MB()
    for sx in (-1, 1):
        x = 80.0
        while x < 900.0:
            for _ in range(int(r.choice([1, 2, 3], p=[0.45, 0.35, 0.2]))):
                south = r.random() < 0.6
                y, z = (LANE[2] + 1.1 if south else LANE[3] - 0.9) + r.normal(0, 0.2), 2.55 + r.normal(0, 0.1)
                P.append((sx * x, y, z))
                yp = y - 0.55 if south else y + 0.55            # the pole stands on the houses' side, its arm over the street
                boxz(posts, sx * x - 0.05, yp - 0.05, 0.0, sx * x + 0.05, yp + 0.05, z + 0.3)
                boxz(posts, sx * x - 0.03, min(y, yp) - 0.06, z, sx * x + 0.03, max(y, yp) + 0.06, z + 0.06)
                x += r.uniform(3.2, 5.2)
            x += r.exponential(9.0 + x * 0.035) + 3.0
    P = np.array(P)
    posts.obj('Market_street_poles', [mats.mat('wood_dark')], C)
    c = r.choice(['red', 'yellow'], len(P), p=[0.7, 0.3])
    for col in ('red', 'yellow'):
        dressing.hang(f'Market_street_{col}', P[c == col], L, 'shadeng', col, 0.75, seed=17 + len(col), power=13.0, gain=1.5)      # (on snow in full moonlight a stronger candle only makes a white patch)
    print(f'[market] stalls {len(S)}, people {len(items)}, lanterns {len(lamp)} + {len(high)} on poles + {len(goods)} for sale + {len(P)} in the street')


LANE = (-1200.0, 1200.0, -1874.0, -1852.0)                # 江米巷, east and west of the square
