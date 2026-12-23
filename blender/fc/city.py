"""The inner city around the palace in 1644: courtyard compounds (四合院) packed into
hutong blocks, the Imperial City wall (皇城) with its three side gates, and red
gate lanterns hung for the Lantern Festival.

Everything here is seen from a distance (aerial shots, the view from 萬歲山), so
the compounds are low-poly prototypes (~600 verts) instanced many thousands of
times.  Window and lantern glow is shader-only (no light sampling) to keep renders fast.
"""
import math
import numpy as np
import bpy
from .core import MB, boxz, coll, rng, instance, quat_z, proto_coll, T
from . import mats, parts
from .mats import NB, new_mat

# material slots of every house prototype
S_WALL, S_ROOF, S_RIDGE, S_WIN, S_WOOD, S_PAVE, S_LAN = range(7)


def city_mats():
    return [mats.mat(n) for n in ('house_wall', 'tile_city', 'ridge_gray', 'window_city', 'wood_dark', 'pave', 'lantern_city')]


# ─────────────────────────────────────────────────────────── materials
def m_tile_city(name):
    """Distant grey tile roofs: rib pattern from UV (u along the ridge, metres),
    per-compound tone variation from the instancer random."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    rib = b.math('ABSOLUTE', b.math('SINE', b.math('MULTIPLY', uv[0], 2 * math.pi / 0.24)))
    rnd = b.attr('wrnd', 'INSTANCER', 'Fac')
    n = b.noise(b.coord('Object'), 0.35, 4, 0.6)
    tone = b.math('ADD', b.math('MULTIPLY', rnd, 0.35), b.math('MULTIPLY', n, 0.65))
    col = b.mixc(tone, (0.040, 0.042, 0.046), (0.085, 0.086, 0.088))
    col = b.mixc(b.math('MULTIPLY', rib, 0.25), col, (0.11, 0.11, 0.11))
    nrm = b.bump(rib, 0.35, 0.02)
    # lingering snow in the tile channels and in patches, varying from roof to roof
    cov = b.maprange(rnd, 0.0, 1.0, 0.25, 0.75)
    ch = b.math('SUBTRACT', 1.0, rib)
    col, rough, _ = mats._fresh(b, col, 0.8, up=(0.3, 0.55), scale=0.06, sheltered=False,
                                extra=b.math('MAXIMUM', b.maprange(ch, 0.15, 0.45, 0.0, 1.0), b.math('MULTIPLY', cov, 0.6)))
    b.out(b.principled(base=col, rough=rough, normal=nrm))
    return m


def m_window_city(name):
    """Paper windows of the compounds: ~45 % lit by oil lamps, brightness varies per window."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    cell = b.vmath('FLOOR', b.vmath('MULTIPLY', pos, (0.45, 0.45, 0.45)))
    rnd = b.attr('wrnd', 'INSTANCER', 'Fac')
    nd = b.N.new('ShaderNodeTexWhiteNoise')
    nd.noise_dimensions = '4D'
    b.link(cell, nd.inputs['Vector'])
    b.link(b.math('MULTIPLY', rnd, 97.0), nd.inputs['W'])
    v = nd.outputs['Value']
    c = nd.outputs['Color']
    # most households are dark (lamp oil was dear); whole compounds stay unlit
    # an oil lamp behind paper: few windows, dim, the glow diffused across the whole paper pane
    lit = b.math('MULTIPLY', b.math('GREATER_THAN', v, 0.8), b.math('GREATER_THAN', rnd, 0.3))       # festival night: many up late
    lvl = b.maprange(b.sep(c)[0], 0, 1, 0.25, 1.0)
    # (dim: a lamp behind paper glows, it does not shine like an electric window)
    s = b.math('MULTIPLY', b.math('MULTIPLY', lit, lvl), 0.24)
    warm = b.mixc(b.sep(c)[1], (1.0, 0.4, 0.13), (1.0, 0.5, 0.2))
    e = b.n('ShaderNodeEmission')
    b.link(warm, e.inputs['Color'])
    b.link(s, e.inputs['Strength'])
    dark = b.principled(base=(0.05, 0.035, 0.025), rough=0.7)
    mx = b.n('ShaderNodeAddShader')
    b.link(dark.outputs[0], mx.inputs[0])
    b.link(e.outputs[0], mx.inputs[1])
    b.out(mx)
    m.cycles.emission_sampling = 'NONE'
    return m


def m_lantern_city(name):
    """Small red gate lanterns seen from afar: emission only."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.attr('wrnd', 'INSTANCER', 'Fac')
    # each lantern its own: about half the gates lit, brightness and colour varying (red silk, amber gauze)
    nd = b.N.new('ShaderNodeTexWhiteNoise')
    nd.noise_dimensions = '4D'
    b.link(b.vmath('FLOOR', b.vmath('MULTIPLY', b.coord('Object'), (1.3, 1.3, 1.3))), nd.inputs['Vector'])
    b.link(b.math('MULTIPLY', rnd, 53.0), nd.inputs['W'])
    v = nd.outputs['Value']
    c2 = b.sep(nd.outputs['Color'])
    lit = b.math('GREATER_THAN', v, 0.3)                    # the Lantern Festival: most gates hang one out
    e = b.n('ShaderNodeEmission')
    b.link(b.mixc(b.math('GREATER_THAN', c2[1], 0.72), (1.0, 0.22, 0.05), (1.0, 0.45, 0.12)), e.inputs['Color'])
    # (bright enough that from the air, through the haze, the city glitters with them)
    b.link(b.math('MULTIPLY', lit, b.maprange(c2[0], 0, 1, 12.0, 36.0)), e.inputs['Strength'])
    b.out(e)
    m.cycles.emission_sampling = 'NONE'
    return m


for _f in (m_tile_city, m_window_city, m_lantern_city):
    setattr(mats, _f.__name__, _f)


# ─────────────────────────────────────────────────────────── geometry
def house(mb, cx, cy, w, d, h, rz=0.0, ov=0.55, rise=None, win=True, bays=None, ridge_ends=True, z=0.0):
    """Single-storey 硬山 house, front facing local -y.  ~110 verts."""
    M = T(cx, cy, z, rz)
    r = rise if rise is not None else 0.42 * d / 2 * 1.25
    hw = w / 2
    # body: pentagon prism (walls + gables)
    prof = [(-d / 2, 0.0), (d / 2, 0.0), (d / 2, h), (0.0, h + r * 0.94), (-d / 2, h)]
    V = [(x, y, z) for x in (-hw, hw) for (y, z) in prof]
    F = [(0, 4, 3, 2, 1), (5, 6, 7, 8, 9), (1, 2, 7, 6)]
    mb.add(V, F, mat=S_WALL, M=M)
    mb.add([(-hw, -d / 2, 0), (hw, -d / 2, 0), (hw, -d / 2, h), (-hw, -d / 2, h)], [(0, 1, 2, 3)], mat=S_WOOD, M=M)
    # roof slopes: concave profile eave -> ridge
    ts = np.array([0.0, 0.3, 0.62, 1.0])
    ze = h - ov * 0.32
    zr = h + r
    ys = -d / 2 - ov + ts * (d / 2 + ov)
    zs = ze + (zr - ze) * ts ** 1.45
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(zs)))]
    xo = hw + 0.28
    for side in (-1, 1):
        V, UV = [], []
        for i in range(len(ts)):
            for x in (-xo, xo):
                V.append((x, side * ys[i], zs[i]))
        F = []
        for i in range(len(ts) - 1):
            a = 2 * i
            F.append((a, a + 1, a + 3, a + 2) if side < 0 else (a + 1, a, a + 2, a + 3))
        for f in F:
            for k in f:
                UV.append((V[k][0], arc[k // 2]))
        mb.add(V, F, UV=UV, mat=S_ROOF, M=M)
        # fascia strip under the eave
        mb.add([(-xo, side * ys[0], ze - 0.2), (xo, side * ys[0], ze - 0.2), (xo, side * ys[0], ze), (-xo, side * ys[0], ze)],
               [(0, 1, 2, 3) if side < 0 else (1, 0, 3, 2)], mat=S_WOOD, M=M)
    # ridge with raised ends (清水脊)
    boxz(mb, -xo - 0.1, -0.2, zr - 0.15, xo + 0.1, 0.2, zr + 0.32, mat=S_RIDGE, M=M)
    if ridge_ends:
        for sx in (-1, 1):
            boxz(mb, sx * (xo - 0.25) - 0.35, -0.18, zr + 0.2, sx * (xo - 0.25) + 0.35, 0.18, zr + 0.62, mat=S_RIDGE, M=M)
    # front: columns + paper windows / door per bay
    if win:
        nb = bays or max(1, int(round(w / 3.3)) | 1)
        bw = w / nb
        y = -d / 2 - 0.05
        for i in range(nb):
            x0 = -hw + i * bw + 0.16
            x1 = -hw + (i + 1) * bw - 0.16
            z0 = 0.15 if i == nb // 2 else 0.85
            mb.add([(x0, y, z0), (x1, y, z0), (x1, y, h - 0.45), (x0, y, h - 0.45)], [(0, 1, 2, 3)], mat=S_WIN, M=M)


def gate_lanterns(mb, cx, cy, rz, z=2.6, sep=1.3):
    """Pair of small red lanterns hanging at a compound gate (front local -y)."""
    M = T(cx, cy, 0.0, rz)
    for sx in (-1, 1):
        prof = [(0.0, z - 0.32), (0.16, z - 0.26), (0.22, z - 0.12), (0.22, z + 0.02), (0.16, z + 0.14), (0.0, z + 0.2)]
        from .core import lathe
        lathe(mb, prof, n=6, c=(sx * sep / 2, -0.6, 0.0), mat=S_LAN, M=M, smooth=False)


def compound_mb(W, D, seed=0):
    """One 四合院 on a W (E-W) x D (N-S) plot, origin at the plot centre, main house north."""
    r = rng(seed)
    mb = MB()
    hh = r.uniform(0.92, 1.12)
    two = D > 50
    # perimeter wall with tile coping
    t = 0.45
    for (x0, y0, x1, y1) in [(-W / 2, -D / 2, W / 2, -D / 2 + t), (-W / 2, D / 2 - t, W / 2, D / 2),
                             (-W / 2, -D / 2, -W / 2 + t, D / 2), (W / 2 - t, -D / 2, W / 2, D / 2)]:
        boxz(mb, x0, y0, 0, x1, y1, 2.5, mat=S_WALL)
        boxz(mb, x0 - 0.12, y0 - 0.12, 2.5, x1 + 0.12, y1 + 0.12, 2.75, mat=S_RIDGE)
    # courtyard paving
    mb.add([(-W / 2 + t, -D / 2 + t, 0.02), (W / 2 - t, -D / 2 + t, 0.02), (W / 2 - t, D / 2 - t, 0.02), (-W / 2 + t, D / 2 - t, 0.02)],
           [(0, 1, 2, 3)], mat=S_PAVE)
    # main house (正房) + 耳房
    mw = min(W - 6.5, 16.5 if W > 30 else 12.0)
    md = r.uniform(6.6, 7.8)
    mh = 3.7 * hh
    my = D / 2 - 0.6 - md / 2
    house(mb, 0, my, mw, md, mh, 0.0)
    if W - mw > 9:
        ew = min((W - mw) / 2 - 1.0, 4.5)
        for sx in (-1, 1):
            house(mb, sx * (mw / 2 + ew / 2 + 0.1), my + 0.6, ew, md - 1.4, mh * 0.82, 0.0, bays=1, ridge_ends=False)
    # side houses (厢房), rear-half courtyard
    c0 = -D / 2 + (D * 0.42 if two else 0.0)
    cy = (c0 + my - md / 2) / 2 + (0.0 if two else -1.5)
    sl = min((my - md / 2) - c0 - 7.0, 12.5)
    sd = r.uniform(4.8, 5.6)
    if sl > 5.0:
        sides = (-1, 1) if W >= 21 else (1,)
        for sx in sides:
            house(mb, sx * (W / 2 - 0.5 - sd / 2), cy, sl, sd, 3.3 * hh, -sx * math.pi / 2)
    # south house (倒座房) facing the courtyard, gate in the SE corner
    gw = 3.6
    bw_ = W - gw - 1.4
    house(mb, -W / 2 + 0.5 + bw_ / 2, -D / 2 + 0.5 + 2.5, bw_, 5.0, 3.2 * hh, math.pi, win=True)
    house(mb, W / 2 - 0.5 - gw / 2, -D / 2 + 0.5 + 2.6, gw, 5.2, 3.6 * hh, 0.0, win=False, ridge_ends=False)
    gate_lanterns(mb, W / 2 - 0.5 - gw / 2, -D / 2 + 0.5 + 2.6 - 2.6, 0.0)
    if two:
        # middle wall with 垂花门
        ym = c0
        boxz(mb, -W / 2, ym - t / 2, 0, -1.6, ym + t / 2, 2.6, mat=S_WALL)
        boxz(mb, 1.6, ym - t / 2, 0, W / 2, ym + t / 2, 2.6, mat=S_WALL)
        house(mb, 0, ym, 3.2, 3.0, 3.4, 0.0, win=False, ridge_ends=False)
    return mb


def compound_protos(seed=3):
    """Variants: (W, D) plots of commoner and official compounds."""
    sizes = [(17, 34), (20, 34), (23, 34), (26, 34), (29, 34), (33, 34), (38, 34), (24, 34), (30, 70), (44, 70)]
    out = []
    ml = city_mats()
    for k, (W, D) in enumerate(sizes):
        mb = compound_mb(W, D, seed * 31 + k)
        ob = mb.obj(f'proto_court_{k}', ml, proto_coll())
        out.append((ob, W, D))
    return out


# ─────────────────────────────────────────────────────────── layout
IMPERIAL = dict(x0=-1500.0, x1=850.0, y0=-1110.0, y1=1560.0)   # 皇城 (approximate)
AVENUES_X = [(-2400, 30), (-1600, 32), (-1000, 18), (0, 0), (850, 22), (1600, 32), (2400, 30)]
AVENUES_Y = [(-1205, 40), (-330, 22), (420, 16), (1560, 30), (2300, 24)]


def _in_zones(x, y, zones):
    for (x0, x1, y0, y1) in zones:
        if x0 < x < x1 and y0 < y < y1:
            return True
    return False


def _in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def layout(zones, lakes, extent=(-2600, 2600, -2700, 2800), seed=17, lane=7.0, depth=34.0):
    """Hutong blocks: E-W lanes every 2*depth+lane, plots of varying width along them."""
    r = rng(seed)
    P, K = [], []
    pitch = 2 * depth + lane
    y = extent[2]
    while y < extent[3]:
        for row in (0, 1):
            yc = y + lane / 2 + depth / 2 + row * depth
            # skip rows crossing an E-W avenue
            if any(abs(yc - ay) < depth / 2 + aw / 2 for ay, aw in AVENUES_Y if aw > 0):
                continue
            x = extent[0] + r.uniform(0, 20)
            while x < extent[1]:
                k = int(r.choice(10, p=[0.11, 0.13, 0.14, 0.13, 0.11, 0.09, 0.06, 0.13, 0.06, 0.04]))
                Wk = [17, 20, 23, 26, 29, 33, 38, 24, 30, 44][k]
                Dk = [34, 34, 34, 34, 34, 34, 34, 34, 70, 70][k]
                if Dk > 40 and row == 1:
                    k = 4
                    Wk, Dk = 29, 34
                xc = x + Wk / 2
                ycc = yc + (depth / 2 if Dk > 40 else 0.0)
                x += Wk + r.uniform(0.0, 1.5)
                # N-S avenues and lanes
                hit = False
                for ax, aw in AVENUES_X:
                    if aw and abs(xc - ax) < Wk / 2 + aw / 2:
                        hit = True
                        break
                if hit or (abs(((xc + 2600) % 310) - 155) > 150):
                    continue
                if _in_zones(xc, ycc, zones):
                    continue
                if any(_in_poly(xc, ycc, lk) for lk in lakes):
                    continue
                if r.random() < 0.035:      # open plots / ruins / markets
                    continue
                P.append((xc, ycc, 0.0))
                K.append(k)
        y += pitch
    return np.array(P), np.array(K)


def imperial_wall(C, gaps_extra=()):
    """皇城 wall: red, yellow-tiled coping, 6 m; gates at 東安門, 西安門, 北安門."""
    from .site import red_wall, wall_mats
    I = IMPERIAL
    mb = MB()
    gw = 26.0
    # (start, end, gaps along the run)
    runs = [((I['x1'], I['y0']), (I['x1'], I['y1']), [(-330.0, gw)]),          # east: 東安門 at y -330
            ((I['x0'], I['y0']), (I['x0'], I['y1']), [(420.0, gw)]),           # west: 西安門 at y 420
            ((I['x0'], I['y1']), (I['x1'], I['y1']), [(0.0, gw)]),             # north: 北安門
            ((I['x0'], I['y0']), (-232.0 - 12, I['y0']), []),                  # south-west to 長安右門 enclosure
            ((232.0 + 12, I['y0']), (I['x1'], I['y0']), [])]
    for (a, b, gaps) in runs:
        a = np.array(a, float)
        b = np.array(b, float)
        horiz = abs(b[1] - a[1]) < 1
        lo = a[0] if horiz else a[1]
        hi = b[0] if horiz else b[1]
        cuts = [lo]
        for (gc, w) in gaps:
            cuts += [gc - w / 2, gc + w / 2]
        cuts.append(hi)
        for i in range(0, len(cuts), 2):
            s0, s1 = cuts[i], cuts[i + 1]
            p0 = (s0, a[1]) if horiz else (a[0], s0)
            p1 = (s1, a[1]) if horiz else (a[0], s1)
            red_wall(mb, p0, p1, h=6.0, t=1.8)
    mb.obj('Imperial_wall', wall_mats(), C)
    # gate halls (simple 5-bay 单檐歇山 gates with three doors)
    from .hall import Hall
    for nm, x, y, rz in (('Donganmen', I['x1'], -330.0, math.pi / 2), ('Xianmen', I['x0'], 420.0, -math.pi / 2),
                         ('Beianmen', 0.0, I['y1'], math.pi)):
        Hall(nm, x, y, 0.6, rz, bw=[4.2, 5.0, 5.6, 5.0, 4.2], bd=[4.6, 4.6], ch=5.6, roof='xieshan', gallery='none',
             gate=True, doors=3, dg=(2, 0.08), ove=1.7, beasts=5, glow=0.0).build(C)


def proto_tree_lite(seed=0):
    """Low-poly bare winter tree (槐/枣) for courtyards seen from afar (~250 verts)."""
    from .core import sweep
    r = rng(900 + seed)
    mb = MB()

    def branch(p, d, L, rad, depth):
        pts = [np.array(p, float)]
        dd = np.array(d, float)
        for i in range(2):
            dd = dd + r.normal(0, 0.2, 3)
            dd[2] += 0.08
            dd /= np.linalg.norm(dd)
            pts.append(pts[-1] + dd * L / 2)
        prof = [(rad * math.cos(a), rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5)[:-1]]
        sweep(mb, prof, np.array(pts), up=(1, 0.3, 0.2), mat=0, caps=False)
        if depth == 0:
            return
        for j in range(3 if depth > 1 else 4):
            nd = dd + r.normal(0, 0.7, 3)
            nd[2] = abs(nd[2]) + 0.35
            nd /= np.linalg.norm(nd)
            branch(pts[-1] if j == 0 else pts[1], nd, L * r.uniform(0.55, 0.75), rad * 0.55, depth - 1)
    branch((0, 0, 0), (0, 0, 1), 3.6, 0.22, 2)
    return mb.obj(f'proto_tree_lite_{seed}', [mats.mat('bark')], proto_coll())


def proto_street_lantern():
    from .core import lathe
    mb = MB()
    lathe(mb, [(0.0, -0.32), (0.16, -0.26), (0.22, -0.12), (0.22, 0.02), (0.16, 0.14), (0.0, 0.2)], n=6, mat=S_LAN, smooth=False)
    return mb.obj('proto_street_lantern', city_mats(), proto_coll())


def build(C, zones, lakes, seed=17):
    protos = compound_protos()
    P, K = layout(zones, lakes, seed=seed)
    r = rng(seed + 5)
    n = len(P)
    rot = np.zeros(n)  # all compounds face south (main house on the north side)
    for k, (ob, W, D) in enumerate(protos):
        sel = K == k
        if not sel.any():
            continue
        m = sel.sum()
        # break the copy-paste look: mirrored plans, slightly varied depth and building heights
        S = np.c_[r.choice([-1.0, 1.0], m), r.uniform(0.95, 1.0, m), r.uniform(0.82, 1.22, m)]
        instance(f'City_court_{k}', ob, P[sel], quat_z(rot[sel]), S, C, attrs={'wrnd': r.random(m)})
    print(f'[city] compounds {n}')
    # old Beijing from the air is half trees: a big bare 槐 or 榆 in most courtyards, a second
    # one in many, overtopping the roofs
    sel = r.random(n) < 0.72
    T_ = P[sel] + np.c_[r.uniform(-5, 5, sel.sum()), r.uniform(-4, 4, sel.sum()), np.zeros(sel.sum())]
    sel2 = r.random(n) < 0.38
    T_ = np.vstack([T_, P[sel2] + np.c_[r.uniform(-9, 9, sel2.sum()), r.uniform(-8, 8, sel2.sum()), np.zeros(sel2.sum())]])
    grp = r.integers(0, 3, len(T_))
    for v in range(3):
        g = grp == v
        instance(f'City_trees_{v}', proto_tree_lite(v), T_[g], quat_z(r.uniform(0, 2 * math.pi, g.sum())),
                 r.uniform(1.3, 2.3, g.sum()), C)
    # festival lanterns along the main avenues: irregular clusters at shop fronts and
    # crossings (not continuous lines, which read as modern street lighting)
    L = []

    def strip(p0, p1, off, step=6.0):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        n_ = int(np.linalg.norm(p1 - p0) / step)
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        nrm = np.array([-d[1], d[0]])
        ph = r.uniform(0, 10)
        for i in range(n_):
            t = i * step
            busy = math.sin(t / 37.0 + ph) + 0.8 * math.sin(t / 13.0 + 2 * ph)
            if busy < 0.75 or r.random() < 0.35:
                continue
            for side in (-1, 1):
                if r.random() < 0.6:
                    q = p0 + d * (t + r.uniform(-2, 2)) + nrm * side * (off + r.uniform(-1.5, 1.5))
                    L.append((q[0], q[1], r.uniform(3.4, 5.0)))
    # (avenue lantern strips removed: from the air any line of lights reads as a modern ring road;
    #  the city's light now comes only from lit windows and gate lanterns, clustered by compound)
    print(f'[city] trees {len(T_)}')
    return P


# ─────────────────────────────────────────────────────────── palace fill (low-poly)
def palace_mats():
    return [mats.mat(n) for n in ('wall_red', 'tile_palace', 'ridge_y', 'window_city', 'verm', 'pave', 'lantern_city')]


def palace_compound_mb(W, D, seed=0):
    """Walled palace courtyard (宮院): gate, main hall on a platform, rear hall, side halls."""
    r = rng(seed)
    mb = MB()
    t = 1.1
    gh = 3.5
    for (x0, y0, x1, y1) in [(-W / 2, D / 2 - t, W / 2, D / 2), (-W / 2, -D / 2, -W / 2 + t, D / 2), (W / 2 - t, -D / 2, W / 2, D / 2),
                             (-W / 2, -D / 2, -gh, -D / 2 + t), (gh, -D / 2, W / 2, -D / 2 + t)]:
        boxz(mb, x0, y0, 0, x1, y1, 5.0, mat=S_WALL)
        boxz(mb, x0 - 0.3, y0 - 0.3, 5.0, x1 + 0.3, y1 + 0.3, 5.5, mat=S_RIDGE)
    mb.add([(-W / 2 + t, -D / 2 + t, 0.03), (W / 2 - t, -D / 2 + t, 0.03), (W / 2 - t, D / 2 - t, 0.03), (-W / 2 + t, D / 2 - t, 0.03)],
           [(0, 1, 2, 3)], mat=S_PAVE)
    # gate house straddling the south wall
    house(mb, 0, -D / 2 + 0.6, 2 * gh + 2.0, 6.0, 4.6, 0.0, win=False, ridge_ends=False)
    gate_lanterns(mb, 0, -D / 2 + 0.6 - 3.0, 0.0, z=3.4, sep=3.0)
    # main hall on a stone platform: every yard laid out a little differently
    mw = min(W - 12.0, 25.0) * r.uniform(0.75, 1.0)
    md = min(10.5, D * 0.24) * r.uniform(0.85, 1.05)
    my = D * r.uniform(0.0, 0.14)
    bays = int(r.choice([3, 5, 5, 7]))
    boxz(mb, -mw / 2 - 1.6, my - md / 2 - 2.4, 0, mw / 2 + 1.6, my + md / 2 + 1.2, r.uniform(0.6, 1.2), mat=S_PAVE)
    house(mb, 0, my, mw, md, 5.2 * r.uniform(0.9, 1.12), 0.0, ov=0.9, rise=md * r.uniform(0.3, 0.4), z=1.0, bays=bays)
    # rear hall (sometimes a pair of smaller ones)
    rl = (W - 2 * t - 3.0) * r.uniform(0.55, 1.0)
    if r.random() < 0.3:
        for sx in (-1, 1):
            house(mb, sx * (W / 4), D / 2 - t - 4.2, rl * 0.45, 7.0, 4.0, 0.0, z=0.3)
    else:
        house(mb, r.uniform(-1, 1) * (W - 2 * t - 3.0 - rl) / 2, D / 2 - t - 4.2, rl, 7.6, 4.2 * r.uniform(0.9, 1.1), 0.0, z=0.3)
    # side halls (配殿), not in every yard
    sl = min(D * 0.3, 14.0) * r.uniform(0.7, 1.0)
    for sx in (-1, 1):
        if r.random() < 0.8:
            house(mb, sx * (W / 2 - t - 3.4), my - md / 2 - 3.0 - sl / 2, sl, 6.2, 3.9, -sx * math.pi / 2, z=0.3)
    if r.random() < 0.3:                        # a small shrine or well-house in the front yard
        house(mb, r.uniform(-W / 5, W / 5), my - md / 2 - r.uniform(5.0, 8.0), 4.2, 4.0, 3.2, 0.0, z=0.3, bays=1)
    return mb


PALACE_SIZES = [(34, 40), (40, 48), (46, 56), (34, 48), (40, 40), (46, 48)] * 2      # two layouts of each size


def palace_protos(seed=7):
    ml = palace_mats()
    out = []
    for k, (W, D) in enumerate(PALACE_SIZES):
        ob = palace_compound_mb(W, D, seed + 31 * k).obj(f'proto_pal_{k}', ml, proto_coll())
        out.append(ob)
    # long duty-room rows (值房 / 庫房)
    for k, L in enumerate((30.0, 60.0)):
        mb = MB()
        house(mb, 0, 0, L, 6.4, 3.6, 0.0, bays=int(L / 3.6) | 1)
        out.append(mb.obj(f'proto_duty_{k}', ml, proto_coll()))
    return out


# fill rectangles inside the palace walls (east side, mirrored to the west): (x0, x1, y0, y1)
# (clear of the 文華殿 / 武英殿 courts at x 193..251, y -331..-238, and of the lane before their gates)
PALACE_ZONES = [(240, 366, -462, -354), (258, 366, -318, -234), (240, 366, -230, 462),
                (128, 222, -462, -354), (128, 188, -330, -234), (128, 222, -230, 58), (72, 222, 418, 462)]
PALACE_STRIPS = [(190, 222, 122, 372)]   # narrow: duty rows only


def _pack(r, x0, x1, y0, y1, lane=6.0):
    """Rows of compounds packed into a rectangle, as the yards grew up over two centuries: uneven
    lanes and gaps, the odd yard left open as a garden or drill ground, some entered from the
    north.  Returns [(k, cx, cy, yaw)], k None for an open yard."""
    out = []
    y = y0
    while True:
        rem = y1 - y
        ds = [D for (_, D) in PALACE_SIZES if D <= rem]
        if not ds:
            break
        D = int(r.choice(sorted(set(ds))[-2:]))
        x = x0 + r.uniform(0.0, 4.0)
        while True:
            ks = [k for k, (W, Dk) in enumerate(PALACE_SIZES) if Dk == D and W <= x1 - x]
            if not ks:
                break
            k = int(r.choice(ks))
            W = PALACE_SIZES[k][0]
            yaw = math.pi if r.random() < 0.2 else 0.0
            out.append((None if r.random() < 0.12 else k, x + W / 2 + r.uniform(-0.8, 0.8), y + D / 2 + r.uniform(-1.5, 1.5), yaw))
            x += W + r.uniform(3.5, 9.0)
        y += D + lane * r.uniform(0.8, 1.6)
    return out


def palace_fill(C, seed=23):
    protos = palace_protos()
    r = rng(seed)
    P = {i: [] for i in range(len(protos))}
    Q = {i: [] for i in range(len(protos))}
    gardens = []
    for sx in (1, -1):
        for (x0, x1, y0, y1) in PALACE_ZONES:
            for (k, cx, cy, yaw) in _pack(r, x0, x1, y0, y1):
                if k is None:
                    gardens.append((sx * cx, cy))
                    continue
                P[k].append((sx * cx, cy, 0.0))
                Q[k].append(yaw)
        for (x0, x1, y0, y1) in PALACE_STRIPS:
            y = y0
            while y + 30 <= y1:
                L = 60.0 if y + 60 <= y1 else 30.0
                k = len(PALACE_SIZES) + (1 if L > 40 else 0)
                P[k].append((sx * (x0 + x1) / 2, y + L / 2, 0.0))
                Q[k].append(math.pi / 2 * sx * -1)
                y += L + 6.0
    # roof colour by rank: yellow for the palaces, green for the princes' lodgings (南三所 type),
    # grey for service yards, storehouses and duty rooms
    def recolour(ob, roof):
        o2 = ob.copy()
        o2.data = ob.data.copy()
        o2.name = ob.name + '_' + roof
        for i, m_ in enumerate(o2.data.materials):
            if m_ and m_.name == 'tile_palace':
                o2.data.materials[i] = mats.mat('tile_palace_green' if roof == 'tile_green' else roof)
            elif m_ and m_.name == 'ridge_y':
                o2.data.materials[i] = mats.mat('ridge_gray' if roof == 'tile_city' else 'ridge_green')
        proto_coll().objects.link(o2)
        return o2
    variants = {}
    n = 0
    tree_pts = []
    for k, ob in enumerate(protos):
        if not P[k]:
            continue
        Pk, Qk = np.array(P[k]), np.array(Q[k])
        duty = k >= len(PALACE_SIZES)
        roof = r.choice(['tile_palace', 'tile_city', 'tile_green'], len(Pk), p=([0.35, 0.65, 0.0] if duty else [0.55, 0.3, 0.15]))
        for rf in ('tile_palace', 'tile_city', 'tile_green'):
            sel = roof == rf
            if not sel.any():
                continue
            o = ob if rf == 'tile_palace' else variants.setdefault((k, rf), recolour(ob, rf))
            m = int(sel.sum())
            S = np.c_[np.where(r.random(m) < 0.45, -1.0, 1.0), r.uniform(0.94, 1.0, m), r.uniform(0.88, 1.16, m)]   # some mirrored
            instance(f'Palace_fill_{k}_{rf}', o, Pk[sel], quat_z(Qk[sel]), S, C, attrs={'wrnd': r.random(m)})
            n += m
        if not duty:                              # old pines / cypresses in some courtyards
            for p in Pk:
                if r.random() < 0.45:
                    W, D = PALACE_SIZES[k]
                    for _ in range(int(r.integers(1, 4))):
                        tree_pts.append((p[0] + r.uniform(-W * 0.3, W * 0.3), p[1] - D * r.uniform(0.18, 0.32), 0.0))
    for (gx, gy) in gardens:                      # open yards: a few old trees
        for _ in range(int(r.integers(3, 8))):
            tree_pts.append((gx + r.uniform(-14, 14), gy + r.uniform(-16, 16), 0.0))
    if tree_pts:
        from . import dressing
        T_ = np.array(tree_pts)
        kind = r.random(len(T_))
        dressing.trees('Palace_fill_pines', T_[kind < 0.5], 'pine', C, seed=81, scale=(0.6, 0.85))
        dressing.trees('Palace_fill_cypress', T_[kind >= 0.5], 'cypress', C, seed=82, scale=(0.55, 0.8))
    print(f'[palace_fill] compounds {n}, court trees {len(tree_pts)}')
