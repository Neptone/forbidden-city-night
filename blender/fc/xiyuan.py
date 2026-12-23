"""西苑, the palace's western park: three frozen lakes (太液池), the island hill 瓊華島, the round fort 團城
and the marble bridges between them.

The lakes lie where they lie today, which is where the Ming dug and banked them.  What stood round them
in the last winter of the dynasty follows 劉若愚 《酌中志》 卷十七: the hall on top of the island had fallen
down in 1579 and "only its rock base is left"; the round hall in its brick fort, "walled like a city, with
battlements", had lost its old pine in 1632; the Jade River bridge crossed the lake on arches with a
timber bay in the middle, an archway at either end; on the north shore the five dragon pavilions of 1602;
on the west the great round hall 大光明殿; north of the palace moat the Taoist 大高玄殿.  "In winter the ice
takes sledges: a board with a folding chair or a straw mat on it, one man pulling in front with a rope;
he can take two or three, and goes over the ice as if flying."

It is seen from the air only, from seven hundred metres and more, and drawn for that."""
import math
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from .core import MB, boxz, cyl, lathe, rng, T, instance, quat_z, proto_coll
from . import mats, parts, dressing, city  # noqa: F401  (city: its tile materials)
from .mats import NB, new_mat
from .yards import Kit, Yard, rooms

# shorelines, anticlockwise from the bridge: the north and middle lakes are one water under it
NORTH_MID = [(-735, 528), (-738, 620), (-690, 652), (-590, 655), (-505, 690), (-470, 780), (-462, 900), (-448, 1060), (-420, 1240), (-432, 1430),
             (-500, 1545), (-640, 1560), (-790, 1520), (-900, 1470), (-975, 1360), (-1005, 1180), (-1012, 980), (-990, 800), (-950, 650), (-893, 528),
             (-955, 430), (-1000, 250), (-985, 40), (-955, -180), (-925, -400), (-810, -440), (-715, -400), (-645, -200), (-604, 40), (-615, 230), (-655, 400)]
SOUTH = [(-1000, -598), (-1080, -615), (-1160, -680), (-1215, -800), (-1195, -940), (-1110, -1035), (-980, -1070), (-850, -1058), (-740, -1000), (-690, -880),
         (-700, -740), (-770, -640), (-880, -604)]
RECT = (-1700.0, -1400.0, 1900.0)                            # x0, y0, y1 of the ground laid here, holes and all (see fc.site)
ISLE, FORT, NANTAI = (-614.0, 846.0), (-690.0, 585.0), (-962.0, -765.0)
# kept clear of the city's yards: (x0, x1, y0, y1)
ZONES = [(-645, -524, -620, 530), (-480, -381, 640, 1585), (-760, -625, 520, 665), (-446, -332, 584, 884), (-925, -780, 1535, 1705), (-1284, -1156, 232, 402),
         (-1060, -985, 10, 110)]


# ───────────────────────────────────────────────────────────── materials
def m_ice_lake(name):
    """The lakes under tonight's snow: a white sheet combed by the north-west wind, long leads of dark ice
    swept bare in the open middle, a film of snow still smoking across them."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    al = b.math('MULTIPLY', b.math('SUBTRACT', s[0], s[1]), 0.7071)
    ac = b.math('MULTIPLY', b.math('ADD', s[0], s[1]), 0.7071)

    def comb(ka, kc, w, octaves=4):
        return b.noise(b.comb(b.math('MULTIPLY', al, ka), b.math('MULTIPLY', ac, kc), w), 1.0, octaves, 0.62)
    big, mid, fine = comb(0.0042, 0.0125, 0.0), comb(0.02, 0.085, 3.1), b.noise(pos, 0.9, 3, 0.55)
    v = b.math('ADD', big, b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', mid, 0.5), 0.55), b.math('MULTIPLY', b.math('SUBTRACT', fine, 0.5), 0.1)))
    bare = b.maprange(v, 0.5, 0.62, 0.0, 1.0, 'SMOOTHSTEP')
    film = b.maprange(comb(0.05, 0.3, 7.7), 0.38, 0.62, 0.5, 0.96)
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'DISTANCE_TO_EDGE'
    b.set(vor.inputs['Vector'], pos)
    vor.inputs['Scale'].default_value = 0.035
    crack = b.maprange(vor.outputs['Distance'], 0.0, 0.012, 0.5, 0.0)
    ice = b.mixc(crack, b.mixc(fine, (0.04, 0.058, 0.08), (0.095, 0.125, 0.16)), (0.42, 0.46, 0.5))
    k = b.math('MULTIPLY', b.maprange(comb(0.012, 0.05, 1.3), 0.3, 0.7, 0.82, 1.0), b.maprange(fine, 0.2, 0.8, 0.94, 1.0))
    w = b.math('MULTIPLY', bare, film)
    col = b.mixc(w, b.mixc(1.0, mats.SNOW['col'], b.comb(k, k, k), 'MULTIPLY'), ice)
    b.out(b.principled(base=col, rough=b.mixf(w, 0.88, 0.22), spec=b.mixf(w, 0.3, 0.5), normal=b.bump(b.math('SUBTRACT', mid, b.math('MULTIPLY', w, 0.4)), 0.35, 0.25)))
    return m


def m_sled_way(name):
    """Where the ice sledges run: snow worn through to grey ice.  Col.r = 1 in the middle, 0 at the edges."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 0.6, 4, 0.65)
    e = b.sep(b.attr('Col'))[0]
    w = b.maprange(b.math('ADD', e, b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 1.1)), 0.35, 0.75, 0.0, 0.8, 'SMOOTHSTEP')
    b.out(b.principled(base=b.mixc(w, mats.SNOW['col'], (0.12, 0.15, 0.185)), rough=b.mixf(w, 0.88, 0.3)))
    return m


for _f in (m_ice_lake, m_sled_way):
    setattr(mats, _f.__name__, _f)


# ───────────────────────────────────────────────────────────── shapes
def shores():
    from .site import _wobbly
    return [_wobbly(NORTH_MID, seed=31, amp=0.05), _wobbly(SOUTH, seed=32, amp=0.07)]


def shore_gap(x, y, lakes):
    """Distance to the nearest shore, negative on the ice."""
    from .city import _in_poly
    d = min(float(np.min(_seg_dist(np.array((x, y), float), np.asarray(lk, float)))) for lk in lakes)
    return -d if any(_in_poly(x, y, lk) for lk in lakes) else d


def _seg_dist(p, P):
    Q = np.roll(P, -1, 0)
    d = Q - P
    t = np.clip(((p - P) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return np.hypot(*(P + d * t[:, None] - p).T)


def _flat(mb, loops, z, mat):
    """A level sheet with holes: the first loop is its edge, the rest are cut out of it."""
    pts = [p for lp in loops for p in lp]
    tris = tessellate_polygon([[Vector((x, y, 0.0)) for (x, y) in lp] for lp in loops])
    V = np.array([(x, y, z) for (x, y) in pts], float)
    F = [(a, b, c) if np.cross(V[b] - V[a], V[c] - V[a])[2] > 0 else (a, c, b) for (a, b, c) in tris]
    mb.add(V, F, UV=[(V[i][0], V[i][1]) for f in F for i in f], mat=mat)


class Mound:
    """An island: a wobbling outline and a height that can be asked for."""

    def __init__(s, c, rx, ry, h, seed, top=0.0, rim=0.25):
        s.c, s.rx, s.ry, s.h, s.top, s.rim = c, rx, ry, h, top, rim
        s.ph = rng(seed).uniform(0, 2 * math.pi, 6)

    def edge(s, a):
        p = s.ph
        return 1 + 0.07 * math.sin(2 * a + p[0]) + 0.05 * math.sin(3 * a + p[1]) + 0.03 * math.sin(7 * a + p[2])

    def z(s, t, a):
        p = s.ph
        u = min(max((t - s.top) / (1 - s.top), 0.0), 1.0)
        k = (1 - u ** 1.55) ** 1.35
        return s.rim + s.h * k * (1 + (0.22 * math.sin(4 * a + p[3] + 3 * u) + 0.14 * math.sin(9 * a + p[4] - 4 * u)) * 4 * u * (1 - u) * 0.8)

    def at(s, t, a):
        e = s.edge(a)
        return (s.c[0] + s.rx * t * e * math.cos(a), s.c[1] + s.ry * t * e * math.sin(a), s.z(t, a))

    def build(s, name, C, nr=22, na=96):
        mb = MB()
        V = [s.at(0.0, 0.0)] + [s.at(i / nr, 2 * math.pi * j / na) for i in range(1, nr + 1) for j in range(na)]
        F = [(0, 1 + j, 1 + (j + 1) % na) for j in range(na)]
        F += [(1 + i * na + j, 1 + (i + 1) * na + j, 1 + (i + 1) * na + (j + 1) % na, 1 + i * na + (j + 1) % na) for i in range(nr - 1) for j in range(na)]
        mb.add(np.array(V), F, mat=0, smooth=True)
        rim = [s.at(1.0, 2 * math.pi * j / na)[:2] for j in range(na)]
        parts.poly_profile(mb, rim, [(0, 0), (0, 1)], -1.7, 1.7 + s.rim, 1)
        mb.obj(name, [mats.mat('ground'), mats.mat('stone_gray')], C)


def marble_bridge(K, name, p0, p1, W, n, w, h, timber=False, ramp=11.0):
    """A level marble bridge from p0 to p1 on n arches of span w, its deck h above the ice, sloping down to
    the bank at each end; `timber`: the middle bay is planked."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    M = T(*((p0 + p1) / 2), -1.2, math.atan2(*(p1 - p0)[::-1]))
    mb = MB()
    pitch = min((L - 6.0) / n, w * 1.75)
    ar = [((i - (n - 1) / 2) * pitch, w, max(h - 0.55 - w / 2, 0.05)) for i in range(n)]
    for sy in (-1, 1):
        parts.face_with_arches(mb, -L / 2, L / 2, sy * W / 2, -0.4, h, [(a, b, c + 0.4) for (a, b, c) in ar], 0, outward=sy, M=M)
        boxz(mb, -L / 2, min(sy * W / 2, sy * (W / 2 + 0.14)), h - 0.3, L / 2, max(sy * W / 2, sy * (W / 2 + 0.14)), h - 0.05, mat=0, M=M)
        for e in (-1, 1):                                    # the slopes' cheeks
            x0, x1 = e * L / 2, e * (L / 2 + ramp)
            V = np.array([(x0, sy * W / 2, h), (x1, sy * W / 2, 1.2), (x0, sy * W / 2, 0.8)], float)
            f = (0, 1, 2)
            if np.cross(V[1] - V[0], V[2] - V[0])[1] * sy < 0:
                f = (2, 1, 0)
            mb.add(V, [f], mat=0, M=M)
    for (a, b, c) in ar:
        parts.arch_tunnel(mb, a, b, c + 0.4, -W / 2, W / 2, -0.4, 0, M=M)
    hw = W / 2 - 0.35
    P = [(-L / 2 - ramp, 1.21), (-L / 2, h), (L / 2, h), (L / 2 + ramp, 1.21)]
    for (xa, za), (xb, zb) in zip(P[:-1], P[1:]):
        mb.add([(xa, -hw - 0.35, za), (xb, -hw - 0.35, zb), (xb, hw + 0.35, zb), (xa, hw + 0.35, za)], [(0, 1, 2, 3)], mat=1, M=M)
    if timber:
        boxz(mb, -2.6, -W / 2 - 0.2, h + 0.01, 2.6, W / 2 + 0.2, h + 0.12, mat=2, M=M)
        for sy in (-1, 1):
            for z in (0.5, 1.0):
                boxz(mb, -2.6, sy * (W / 2 - 0.1) - 0.06, h + z, 2.6, sy * (W / 2 - 0.1) + 0.06, h + z + 0.1, mat=3, M=M)
            for x in np.linspace(-2.5, 2.5, 5):
                boxz(mb, x - 0.07, sy * (W / 2 - 0.1) - 0.07, h, x + 0.07, sy * (W / 2 - 0.1) + 0.07, h + 1.2, mat=3, M=M)
    mb.obj(name, [mats.mat(m) for m in ('marble', 'pave', 'wood_dark', 'verm')], K.C)
    c, k = (p1 - p0) / L
    for sy in (-1, 1):
        o = np.array([-k, c]) * sy * (W / 2 - 0.12)
        mid = (p0 + p1) / 2
        u = np.array([c, k])
        runs = [(-L / 2, -2.7), (2.7, L / 2)] if timber else [(-L / 2, L / 2)]
        for j, (a, b) in enumerate(runs):
            parts.railing(f'{name}_rail_{sy}_{j}', [tuple(mid + u * a + o), tuple(mid + u * b + o)], h - 1.2, K.C, closed=False, chishou=False)


def _hip(mb, w, d, z, h, mat, col, M=None, top=0.42, lip=0.22):
    """A small hipped roof, its slopes hollowed a little."""
    lv = [(1.0, 1.0, 0.0), (0.66 + 0.34 * top, 0.62, 0.34), (top, 0.06, 1.0)]
    V = [(sx * w / 2 * a, sy * d / 2 * b, z + h * c) for (a, b, c) in lv for (sx, sy) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F = [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for i in range(2) for j in range(4)] + [(8, 9, 10, 11)]
    UV = [(V[i][0] if j % 2 == 0 else V[i][1], V[i][2]) for n, f in enumerate(F) for j in [n % 4] for i in f]
    mb.add(V, F, UV=UV, mat=mat, M=M, col=col)
    boxz(mb, -w / 2, -d / 2, z - lip, w / 2, d / 2, z, mat=4, M=M, col=col)


def proto_paifang():
    """A painted archway of three bays on marble clamp stones, each bay under its own little roof."""
    mb = MB()
    c = (0.5, 0.5, 0.0, 1.0)
    for x, h in ((-6.4, 5.6), (-2.6, 7.4), (2.6, 7.4), (6.4, 5.6)):
        cyl(mb, (x, 0, 0), 0.27, h, n=10, mat=0)
        boxz(mb, x - 0.42, -1.1, 0, x + 0.42, 1.1, 1.5, mat=1)
    blue, green, gold = (0.02, 0.06, 0.16, 1), (0.02, 0.1, 0.07, 1), (0.42, 0.26, 0.07, 1)
    for x0, x1, z in ((-6.4, -2.6, 4.2), (-2.6, 2.6, 5.6), (2.6, 6.4, 4.2)):
        boxz(mb, x0, -0.2, z, x1, 0.2, z + 0.5, mat=2, col=blue)
        boxz(mb, x0, -0.12, z + 0.5, x1, 0.12, z + 1.05, mat=2, col=green if x0 != -2.6 else gold)
        boxz(mb, x0, -0.22, z + 1.05, x1, 0.22, z + 1.5, mat=2, col=blue)
        w = x1 - x0
        boxz(mb, x0 + 0.1, -0.55, z + 1.5, x1 - 0.1, 0.55, z + 2.05, mat=2, col=green)
        _hip(mb, w + 1.5, 2.7, z + 2.05 + (0 if w < 5 else 0.05), 1.35, 3, c, M=T((x0 + x1) / 2, 0, 0))
    return mb.obj('proto_paifang', [mats.mat(m) for m in ('verm', 'marble', 'vcol', 'tile_town', 'wood_dark')], proto_coll())


def round_hall(mb, x, y, z, r, tiers=2, base=1.6):
    """A round hall under a round roof of one, two or three eaves (matching _FORT's slots)."""
    lathe(mb, [(0.0, z + base), (r * 1.55, z + base), (r * 1.55, z + base - 0.15), (r * 1.5, z)], n=48, c=(x, y, 0), mat=6, smooth=False)
    zz, rr = z + base, r
    for i in range(tiers):
        last = i == tiers - 1
        hd = 4.8 * r / 9 if i == 0 else 1.9 * r / 9 + 0.4
        lathe(mb, [(rr, zz), (rr, zz + hd)], n=36, c=(x, y, 0), mat=5)
        if i == 0:
            for a in np.linspace(0, 2 * math.pi, 13)[:-1]:
                cyl(mb, (x + rr * 1.16 * math.cos(a), y + rr * 1.16 * math.sin(a), zz), 0.24, hd, n=8, mat=5)
        zz += hd
        eave = rr * 1.16 + 1.9
        if last:
            p = [(eave, zz - 0.35), (rr * 0.86, zz + rr * 0.22), (rr * 0.45, zz + rr * 0.62), (0.32, zz + rr * 1.25), (0.0, zz + rr * 1.27)]
        else:
            nr = rr * 0.78
            p = [(eave, zz - 0.35), ((eave + nr) / 2, zz + (eave - nr) * 0.2), (nr, zz + (eave - nr) * 0.52)]
        lathe(mb, p, n=48, c=(x, y, 0), mat=4, col=(0.5, 0.55, 0, 1))
        lathe(mb, [(eave - 0.05, zz - 0.36), (rr, zz - 0.05)], n=48, c=(x, y, 0), mat=7)
        if last:
            lathe(mb, [(0.34, p[-2][1]), (0.6, p[-2][1] + 0.5), (0.55, p[-2][1] + 1.1), (0.2, p[-2][1] + 1.6), (0.0, p[-2][1] + 1.9)], n=12, c=(x, y, 0), mat=8)
        else:
            zz, rr = p[-1][1] - 0.1, rr * 0.78


_FORT = ['city_brick', 'brick_gray', 'pave', 'snow_cap', 'tile_town', 'verm', 'marble', 'wood_dark', 'gold']


def fort(K, mb):
    """團城: the round brick fort at the bridge head, its battlements and the round hall within."""
    cx, cy = FORT
    R, h = 38.0, 4.9
    lathe(mb, [(R + 0.5, 0.0), (R + 0.42, 0.9), (R + 0.36, 0.92), (R, h)], n=96, c=(cx, cy, 0), mat=0, smooth=False)
    _flat(mb, [[(cx + R * math.cos(a), cy + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 97)[:-1]]], h, 2)
    n = 150
    for i in range(n):
        a = 2 * math.pi * i / n
        M = T(cx + (R - 0.28) * math.cos(a), cy + (R - 0.28) * math.sin(a), h, a + math.pi / 2)
        boxz(mb, -0.8, -0.24, 0, 0.8, 0.24, 0.75, mat=1, M=M)
        boxz(mb, -0.5, -0.24, 0.75, 0.5, 0.24, 1.5, mat=1, M=M)
        boxz(mb, -0.54, -0.28, 1.5, 0.54, 0.28, 1.62, mat=3, M=M)
    round_hall(mb, cx, cy, h, 9.0, tiers=2)
    K.hall('rear', 7, cx, cy + 25, 0.0, z=h, glow=0.3)
    for sx in (-1, 1):
        K.hall('side', 5, cx + sx * 25.5, cy + 2, sx * -math.pi / 2, z=h)
        K.hall('gate', 3, cx + sx * 21, cy - 31, 0.0, z=0.0)            # at the foot of the stairs up
    P = [(cx + q * math.cos(a), cy + q * math.sin(a), h) for (q, a) in ((17, -1.0), (19, -2.0), (30, -0.55), (31, -2.55), (18, 0.7), (18, 2.4), (32, -1.3), (32, -1.8))]
    dressing.trees('Fort_pine', np.array(P), 'cypress', K.C, seed=5, scale=(0.6, 0.95))


# ───────────────────────────────────────────────────────────── the park
def ground(mb_mats, C, x_east):
    """The ground west of the moat, with the lakes cut out of it, and the ice in them."""
    from .site import paving
    x0, y0, y1 = RECT
    lakes = shores()
    mb = MB()
    _flat(mb, [[(x0, y0), (x_east, y0), (x_east, y1), (x0, y1)]] + lakes, 0.0, 0)
    for lk in lakes:
        parts.poly_cap(mb, lk, -1.2, 1)
        parts.poly_profile(mb, lk, [(0, 0), (0, 1)], -1.7, 1.7, 2)
    mb.obj('Xiyuan_ground', [mats.mat(m) for m in ('ground', 'ice_lake', 'stone_gray')], C)
    return lakes


def sled_ways(C):
    """The runs the sledges have worn across the ice, landing to landing."""
    r = rng(77)
    mb = MB()
    runs = [[(-650, -190), (-760, -60), (-880, 40), (-978, 130)],                                          # 西苑門 to the west bank: the crown prince's way in 1542
            [(-712, 505), (-720, 380), (-760, 180), (-790, -60), (-800, -300), (-812, -430)],
            [(-905, 565), (-900, 700), (-850, 860), (-835, 1100), (-832, 1300), (-822, 1470)],                # up past the island to the five pavilions
            [(-470, 905), (-505, 1010), (-600, 1130), (-720, 1300), (-810, 1465)],
            [(-752, 560), (-770, 700), (-775, 860), (-720, 990), (-610, 1010), (-505, 975)],
            [(-900, 620), (-960, 900), (-955, 1150), (-880, 1390)],
            [(-880, -608), (-870, -720), (-860, -880), (-930, -990), (-1080, -960), (-1130, -800), (-1080, -660)], [(-1000, -605), (-985, -680)]]
    for q in runs:
        P = np.array(q, float)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        t = np.linspace(0, s[-1], max(4, int(s[-1] / 12)))
        X = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
        for _ in range(6):
            X[1:-1] = (X[:-2] + 2 * X[1:-1] + X[2:]) / 4
        for o in range(int(r.integers(2, 4))):                                                                # two or three sledges abreast, never quite in one line
            Y = X + np.interp(t, np.linspace(0, s[-1], 7), r.normal(0, 4.5, 7))[:, None] * np.array([0.7, 0.7])
            d = np.gradient(Y, axis=0)
            nrm = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
            hw = r.uniform(1.0, 1.9)
            V = np.concatenate([np.c_[Y + nrm * hw * k, np.full(len(Y), -1.19 + 0.002 * o)] for k in (-1.4, 0.0, 1.4)])
            m = len(Y)
            F = [(i + j * m, i + 1 + j * m, i + 1 + (j + 1) * m, i + (j + 1) * m) for j in range(2) for i in range(m - 1)]
            if np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][3]] - V[F[0][0]])[2] < 0:
                F = [f[::-1] for f in F]
            e = np.zeros((3 * m, 4), np.float32)
            e[:, 3] = 1
            e[m:2 * m, 0] = np.where((np.arange(m) > 0) & (np.arange(m) < m - 1), 1.0, 0.3)
            mb.add(V, F, col=e[np.array(F).ravel()])
    mb.obj('Sled_ways', [mats.mat('sled_way')], C)


def sledges(K):
    """The sledges themselves, drawn up at the landings with a lantern on a stick."""
    r = K.r
    for (x, y, n) in ((-655, -186, 4), (-716, 498, 3), (-478, 912, 3), (-806, 1452, 5), (-968, 118, 2), (-874, -622, 3)):
        for i in range(n):
            a = r.uniform(0, 2 * math.pi)
            M = T(x + r.uniform(-9, 9), y + r.uniform(-7, 7), -1.2, a)
            for sy in (-0.5, 0.5):
                boxz(K.X, -1.2, sy - 0.05, 0.0, 1.2, sy + 0.05, 0.22, mat=0, M=M)
            boxz(K.X, -1.1, -0.62, 0.22, 1.05, 0.62, 0.3, mat=0, M=M)
            boxz(K.X, -0.85, -0.5, 0.3, 0.3, 0.5, 0.42, mat=5 if i % 2 else 2, M=M)
            if i % 2 == 0:
                boxz(K.X, 0.93, 0.5, 0.3, 0.98, 0.55, 2.1, mat=0, M=M)
                K.lamps.append((*(M @ Vector((1.0, 0.5, 0.0)))[:2], 0.85))


def build(C, lakes):
    K = Kit(C)
    K.r = rng(1602)
    r = K.r
    F = MB()
    green, bare = [], []

    # ── the island: the rock base of the fallen hall on top, three halls on a terrace half way down
    hill = Mound(ISLE, 104.0, 112.0, 30.0, 3, top=0.16)
    hill.build('Qionghua_dao', C)
    ix, iy = ISLE
    boxz(F, ix - 23, iy - 12, 27.5, ix + 23, iy + 12, 31.4, mat=6)
    boxz(F, ix - 17, iy - 8, 31.4, ix + 15, iy + 9, 32.1, mat=1)
    for _ in range(46):                                                       # what is left of it, under the snow
        x, y = ix + r.uniform(-26, 26), iy + r.uniform(-15, 15)
        M = T(x, y, 31.3 if abs(x - ix) < 22 and abs(y - iy) < 11 else 29.5, r.uniform(0, 3.14))
        w, d, h = r.uniform(0.5, 2.6), r.uniform(0.5, 1.3), r.uniform(0.5, 1.5)
        boxz(F, -w, -d, 0, w, d, h, mat=1, M=M)
        boxz(F, -w, -d, h, w, d, h + 0.14, mat=3, M=M)
    boxz(F, ix - 34, iy - 106, -1.0, ix + 34, iy - 78, 8.0, mat=1)
    _flat(F, [[(ix - 34, iy - 106), (ix + 34, iy - 106), (ix + 34, iy - 78), (ix - 34, iy - 78)]], 8.02, 2)
    K.hall('main', 5, ix, iy - 91, 0.0, z=8.0, glow=0.35)
    for sx in (-1, 1):
        K.hall('rear', 3, ix + sx * 23, iy - 92, 0.0, z=8.0)
    T_ = {'pine': [], 'cypress': [], 'bare': []}
    for _ in range(560):
        a, t = r.uniform(0, 2 * math.pi), math.sqrt(r.uniform(0.03, 0.97))
        x, y, z = hill.at(t, a)
        if (abs(x - ix) < 37 and iy - 110 < y < iy - 76) or (abs(x - ix) < 27 and abs(y - iy) < 16):
            continue
        T_[r.choice(['pine', 'cypress', 'bare'], p=[0.34, 0.28, 0.38])].append((x, y, z - 0.3))
    for k, P in T_.items():
        dressing.trees(f'Isle_{k}', np.array(P), k, C, seed=34, scale=(0.6, 1.25))
    # ── the round fort and the bridges
    fort(K, F)
    marble_bridge(K, 'Yuhe_qiao', (-745, 536), (-884, 536), 9.4, 9, 7.2, 3.7, timber=True)
    marble_bridge(K, 'Taiye_qiao', (-672, 652), (-640, 738), 7.0, 3, 6.4, 3.4, ramp=6.0)
    marble_bridge(K, 'Zhishan_qiao', (-514, 884), (-460, 898), 6.0, 3, 5.4, 3.2, ramp=8.0)
    gates = [((-726, 536), math.pi / 2), ((-903, 536), math.pi / 2), ((-675, 641), 0.35), ((-634, 747), 0.35), ((-816, 1590 - 34), 0.0), ((-428, 612), math.pi / 2),
             ((-352, 612), math.pi / 2)]
    instance('Paifang', proto_paifang(), np.array([(x, y, 0.0) for (x, y), _ in gates]), quat_z(np.array([a for _, a in gates])), np.ones(len(gates)), C)
    # ── the five dragon pavilions, linked by causeways in a shallow bow, and the 嘉樂殿 behind them
    d, n = np.array([-0.911, -0.414]), np.array([0.414, -0.911])
    c0 = np.array([-835.0, 1500.0]) + n * 20
    P = [c0 + d * k * 25.0 - n * 2.4 * k * k for k in (-2, -1, 0, 1, 2)]
    th = math.atan2(n[0], -n[1])
    for k, p in enumerate(P):
        h = 8.6 if k == 2 else 7.0
        boxz(F, -h, -h, -1.7, h, h, 0.7, mat=6, M=T(*p, 0.0, th))
        K.hall('tower' if k == 2 else 'ting', 3, *p, th, tile='green', z=0.7, glow=0.3 if k == 2 else 0.0)
    for a, b in list(zip(P[:-1], P[1:])) + [(P[2], P[2] - n * 30)]:
        L = float(np.linalg.norm(b - a))
        boxz(F, -L / 2, -1.4, -1.6, L / 2, 1.4, 0.4, mat=6, M=T(*((a + b) / 2), 0.0, math.atan2(*(b - a)[::-1])))
    Y = Yard(K, -905, 1562, -795, 1690, 'S', 'green', h=5.0, gate='gate', wall='y')
    Y.put('grand', 5, 0, 62, tile='y')
    Y.pair('side', 7, 36)
    Y.put('main', 5, 0, 104, tile='y')
    Y.pair('side', 5, 92)
    # ── east bank: boathouses for the dragon boats, a landing with two pavilions, the 陟山門, and south of
    #    the bridge the pepper garden 椒園, where the drafts of the Veritable Records were burnt
    K.hall('store', 9, -402, 1345, -math.pi / 2)
    K.hall('main', 3, -406, 1130, -math.pi / 2)
    for sy in (-1, 1):
        K.hall('ting', 3, -424, 1130 + sy * 24, -math.pi / 2, tile='green')
    K.hall('gate', 3, -385, 905, math.pi / 2)
    for a, b in (((-385, 640), (-385, 900)), ((-385, 910), (-385, 1585)), ((-528, -600), (-528, -260)), ((-528, -240), (-528, 500)), ((-528, 500), (-628, 500))):
        K.wall(a, b, 'y', 5.0, 1.2)
    K.hall('gate5', 5, -528, -250, math.pi / 2, glow=0.4)
    K.lamps += [(-525.5, -255, 3.6), (-525.5, -245, 3.6)]
    Y = Yard(K, -622, 288, -534, 392, 'S', 'y', h=4.6, gate='gate')
    round_hall(F, *Y.pt(0, 50), 0.0, 6.6, tiers=2, base=1.2)
    Y.pair('side', 5, 46, tile='green')
    Y.put('rear', 5, 0, 92, tile='green')
    Y.grove('pine', -34, 8, 34, 30, 9, (0.6, 1.1), 7.0)
    Y.grove('bare', -34, 66, 34, 84, 8, (0.7, 1.1), 7.0)
    boxz(F, -7.5, -7.5, -1.7, 7.5, 7.5, 0.6, mat=6, M=T(-672, 205))
    K.hall('ting', 3, -672, 205, -math.pi / 2, z=0.6)
    boxz(F, -12, -1.2, -1.6, 24, 1.2, 0.3, mat=6, M=T(-656, 205))
    K.hall('store', 9, -558, 470, math.pi)                                                                      # "south of the bridge there are boathouses too"
    # ── west bank: 紫光閣, and the 大光明殿, a round hall of three eaves on a marble terrace
    boxz(F, -1040, 40, 0, -1004, 80, 3.2, mat=6)
    K.hall('double', 5, -1022, 60, math.pi / 2, tile='green', z=3.2)
    Y = Yard(K, -1276, 240, -1164, 394, 'S', 'y', h=5.6, t=1.2, gate='gate5')
    x, y = Y.pt(0, 74)
    lathe(F, [(0.0, 3.0), (24.0, 3.0), (24.0, 2.7), (23.4, 1.6), (27.0, 1.6), (27.0, 0.0)], n=64, c=(x, y, 0), mat=6, smooth=False)
    round_hall(F, x, y, 3.0, 12.5, tiers=3, base=1.0)
    Y.pair('side', 9, 60)
    Y.put('grand', 5, 0, 134, tile='green')
    Y.grove('cypress', -48, 14, -34, 128, 8, (0.7, 1.1), 8.0)
    Y.grove('cypress', 34, 14, 48, 128, 8, (0.7, 1.1), 8.0)
    # ── 南臺 in the south lake: a low wooded island with the 昭和殿 on it
    isle = Mound(NANTAI, 58.0, 74.0, 4.0, 9, top=0.62)
    isle.build('Nantai', C)
    nx, ny = NANTAI
    K.hall('main', 5, nx, ny + 6, 0.0, tile='green', z=4.2, glow=0.3)
    K.hall('rear', 7, nx, ny + 38, 0.0, z=4.0)
    for sx in (-1, 1):
        K.hall('side', 5, nx + sx * 22, ny - 14, sx * -math.pi / 2, tile='green', z=4.0)
    K.hall('ting', 3, nx, ny - 62, 0.0, tile='green', z=1.2)
    marble_bridge(K, 'Nantai_qiao', (nx + 4, ny + 76), (nx + 10, -603), 6.0, 5, 5.4, 3.2, ramp=8.0)
    P = []
    for _ in range(190):
        a, t = r.uniform(0, 2 * math.pi), math.sqrt(r.uniform(0.05, 0.94))
        x, y, z = isle.at(t, a)
        if (abs(x - nx) < 28 and -34 < y - ny < 48) or math.dist((x, y), (nx, ny - 62)) < 9:
            continue
        P.append((x, y, z - 0.2))
    P = np.array(P)
    k = r.random(len(P))
    dressing.trees('Nantai_pine', P[k < 0.4], 'pine', C, seed=36, scale=(0.6, 1.1))
    dressing.trees('Nantai_bare', P[k >= 0.4], 'bare', C, seed=37, scale=(0.7, 1.2))
    # ── 大高玄殿, facing the palace moat: two archways and two pavilions before its gate
    Y = Yard(K, -438, 640, -342, 876, 'S', 'y', h=6.0, t=1.3, gate='gate5', lit=0.3, lamp=True)
    for sx in (-1, 1):
        K.hall('tower', 5, -390 + sx * 24, 618, 0.0, tile='y')
    Y.across(40, 'gate')
    boxz(F, *Y.pt(-24, 82), 0.0, *Y.pt(24, 118), 1.6, mat=6)
    x, y = Y.pt(0, 101)
    K.hall('double_hip', 5, x, y, 0.0, z=1.6, glow=0.35)
    Y.pair('side', 9, 92, tile='green')
    Y.put('grand', 5, 0, 156)
    Y.put('tower', 5, 0, 200)
    Y.pair('side', 5, 178, tile='green')
    for sx in (-1, 1):
        Y.grove('cypress', sx * 14 - 8, 50, sx * 14 + 8, 74, 4, (0.7, 1.1), 7.0)
    Y.way([(0, 3), (0, 80)], 1.4)
    # ── behind 萬歲山: the 壽皇殿 of 1602 and its orchard
    Y = Yard(K, 46, 1032, 146, 1142, 'S', 'y', h=5.2, gate='gate')
    Y.put('grand', 5, 0, 66)
    Y.pair('side', 7, 36)
    Y.put('rear', 7, 0, 100, tile='green')
    Y = Yard(K, 164, 1040, 226, 1130, 'S', 'green', h=4.6, gate='gate', wall='y')
    Y.put('main', 5, 0, 54)
    Y.pair('side', 5, 28)
    K.hall('tower', 5, 258, 1090, 0.0, tile='green')
    for x in np.arange(-280, 30, 13.0):                                        # 北果園
        for y in np.arange(1010, 1150, 12.0):
            if r.random() < 0.82 and not (-14 < x < 14):
                K.T['bare'].append((x + r.normal(0, 0.9), y + r.normal(0, 0.9), r.uniform(0.45, 0.7)))
    # ── the shores: willows in clumps with open bank between, and behind them the gardens' trees
    for lk in lakes:
        P = np.asarray(lk, float)
        s = 0.0
        ph = r.uniform(0, 6.28, 3)
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = float(np.linalg.norm(b - a))
            nrm = np.array([(b - a)[1], -(b - a)[0]]) / max(L, 1e-6)
            for t in np.arange(0.0, L, 3.0):
                q = s + t
                dens = 0.5 + 0.5 * math.sin(q / 37.0 + ph[0]) + 0.5 * math.sin(q / 91.0 + ph[1]) + 0.3 * math.sin(q / 13.0 + ph[2])
                if r.random() < 0.42 * max(0.0, dens):
                    w = a + (b - a) * t / L + nrm * r.uniform(2.0, 7.0)
                    if 1.2 < shore_gap(*w, lakes) and not (-760 < w[0] < -628 and 520 < w[1] < 660) and not (-960 < w[0] < -880 and 522 < w[1] < 550):
                        bare.append((*w, 0.0))
            s += L
    for (x0, x1, y0, y1, m) in ((-640, -532, -590, 280, 330), (-640, -532, 400, 495, 26), (-470, -390, 650, 1580, 230), (-1060, -900, 560, 1560, 260), (-1080, -940, -560, 520, 240)):
        for _ in range(m):
            x, y = r.uniform(x0, x1), r.uniform(y0, y1)
            g = shore_gap(x, y, lakes)
            if g < 7 or g > 62 or 1300 < y < 1390 or 1085 < y < 1175 or (y > 28 and y < 92 and x < -990) or (x > -560 and abs(y + 250) < 14) or math.sin(x / 31.0) * math.cos(y / 47.0) + r.normal(0, 0.5) < 0.0:
                continue
            (green if r.random() < 0.55 else bare).append((x, y, 0.0))
    G = np.array(green)
    k = r.random(len(G))
    dressing.trees('Xiyuan_pine', G[k < 0.5], 'pine', C, seed=41, scale=(0.65, 1.15))
    dressing.trees('Xiyuan_cypress', G[k >= 0.5], 'cypress', C, seed=42, scale=(0.6, 1.1))
    dressing.trees('Xiyuan_willow', np.array(bare), 'bare', C, seed=43, scale=(0.8, 1.45))
    sled_ways(C)
    sledges(K)
    F.obj('Xiyuan_stone', [mats.mat(m) for m in _FORT], C)
    K.finish()
    print(f'[xiyuan] halls {K.n}, trees {len(green)} + {len(bare)}')
