"""The inner city around the palace in 1644: courtyard compounds (四合院) packed into
hutong blocks, the Imperial City wall (皇城) with its three side gates, and red
gate lanterns hung for the Lantern Festival.

Everything here is seen from a distance (aerial shots, the view from 萬歲山).  The city beyond
the Imperial City wall is some forty low-poly plots instanced many thousands of times, in blocks
that each keep their own lanes; inside that wall, where the palace's storehouses, workshops,
offices and temples stood in big walled yards, every yard is its own.  Window and lantern glow is
shader-only (no light sampling) to keep renders fast.
"""
import math
import numpy as np
import bpy
from .core import MB, boxz, coll, rng, instance, quat_z, proto_coll, T
from . import mats
from .mats import NB, new_mat

# material slots of every house prototype
S_WALL, S_ROOF, S_RIDGE, S_WIN, S_WOOD, S_PAVE, S_LAN, S_POOL = range(8)


def city_mats():
    from . import courts                                  # noqa: F401  (its material)
    return [mats.mat(n) for n in ('house_wall', 'tile_city', 'ridge_gray', 'window_city', 'wood_dark', 'pave', 'lantern_city', 'pool_city', 'snow', 'cope_office', 'wall_office', 'swept_office')]


# Every window and every gate's pair of lanterns has a number, and so has the snow it lights: the whole part of UV.x.  The shader
# draws lots by the number, so a window is lit or dark together with the ground before it (in the rest of UV, where on the pane or
# the ground we are).
_NUM = [0]


def _number():
    _NUM[0] = (_NUM[0] * 61 + 17) % 251
    return _NUM[0]


def _pool(mb, x0, x1, y0, y1, z, num, M=None):
    """The ground a lamp lights: from y0 at its foot out to y1 (y1 < y0)."""
    z += 0.0002 * num                                     # (neighbours overlap: at one height they would shade each other black)
    mb.add([(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)], [(0, 1, 2, 3)],
           UV=[(num + 0.02, 0), (num + 0.02, 1), (num + 0.98, 1), (num + 0.98, 0)], mat=S_POOL, M=M)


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


def _lot(b, w=None):
    """(two numbers drawn for this window or lantern, where on it we are): see _number."""
    uv = b.sep(b.coord('UV'))
    num = b.math('FLOOR', uv[0])
    nd = b.N.new('ShaderNodeTexWhiteNoise')
    nd.noise_dimensions = '4D'
    b.link(b.comb(num, b.math('MULTIPLY', num, 0.37), 0.0), nd.inputs['Vector'])
    if w is not None:
        b.link(b.math('MULTIPLY', w, 97.0), nd.inputs['W'])
    return nd.outputs['Value'], b.sep(nd.outputs['Color']), b.math('SUBTRACT', uv[0], num), uv[1]


def _pane(b, c, u, v):
    """An oil lamp behind paper: it stands low and to one side, and the pane pales away from it; the lattice crosses it."""
    du = b.math('SUBTRACT', u, b.maprange(c[2], 0, 1, 0.22, 0.78))
    dv = b.math('SUBTRACT', v, 0.36)
    r2 = b.math('ADD', b.math('MULTIPLY', b.math('MULTIPLY', du, du), 7.0), b.math('MULTIPLY', b.math('MULTIPLY', dv, dv), 5.0))
    glow = b.math('MULTIPLY_ADD', b.math('EXPONENT', b.math('MULTIPLY', r2, -1.0)), 0.85, 0.15)
    bar = b.math('MAXIMUM', *(b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('MULTIPLY', q, k)), 0.5)), 0.38, 0.44, 0.0, 0.7) for q, k in ((u, 7.0), (v, 6.0))))
    return b.math('MULTIPLY', glow, b.math('SUBTRACT', 1.0, bar))


def _on_snow(m, s, col=(1.0, 0.6, 0.28)):
    """Add lamplight to a ground material: the light it has thrown on the snow, s strong."""
    b = NB(m.node_tree, clear=False)
    bs = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bs.inputs['Emission Color'].default_value = (*col, 1.0)
    b.link(s(b), bs.inputs['Emission Strength'])
    m.cycles.emission_sampling = 'NONE'
    return m


def _spill(b, u, v):
    """What comes through a window or a door: widening as it goes out, gone in three metres."""
    side = b.math('DIVIDE', b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5)), b.math('MULTIPLY_ADD', v, 0.2, 0.3))
    return b.math('MULTIPLY', b.maprange(side, 0.35, 1.0, 1.0, 0.0, 'SMOOTHSTEP'), b.math('MULTIPLY', b.math('EXPONENT', b.math('MULTIPLY', v, -2.2)), b.maprange(v, 0.5, 1.0, 1.0, 0.0, 'SMOOTHSTEP')))


def _round(b, u, v):
    """The pool under a pair of gate lanterns, on the lane."""
    du, dv = b.math('MULTIPLY', b.math('SUBTRACT', u, 0.5), 2.0), b.math('MULTIPLY_ADD', v, 1.25, -0.25)
    r = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', du, du), b.math('MULTIPLY', dv, dv)))
    return b.math('POWER', b.maprange(r, 0.0, 1.0, 1.0, 0.0), 2.0)


def _city_lit(b, v, rnd):
    # most households are dark (lamp oil was dear); whole compounds stay unlit; but on festival night many are up late
    return b.math('MULTIPLY', b.math('GREATER_THAN', v, 0.76), b.math('GREATER_THAN', rnd, 0.28))


def m_window_city(name):
    """Paper windows of the compounds: about one in six lit by an oil lamp, each as bright as its lamp."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.attr('wrnd', 'INSTANCER', 'Fac')
    v, c, x, y = _lot(b, rnd)
    # (dim: a lamp behind paper glows, it does not shine like an electric window)
    s = b.math('MULTIPLY', b.math('MULTIPLY', _city_lit(b, v, rnd), b.maprange(c[0], 0, 1, 0.3, 1.0)), b.math('MULTIPLY', _pane(b, c, x, y), 0.46))
    e = b.n('ShaderNodeEmission')
    b.link(b.mixc(c[1], (1.0, 0.42, 0.14), (1.0, 0.54, 0.24)), e.inputs['Color'])
    b.link(s, e.inputs['Strength'])
    dark = b.principled(base=(0.05, 0.035, 0.025), rough=0.7)
    mx = b.n('ShaderNodeAddShader')
    b.link(dark.outputs[0], mx.inputs[0])
    b.link(e.outputs[0], mx.inputs[1])
    b.out(mx)
    m.cycles.emission_sampling = 'NONE'
    return m


GATE = 200                                                # numbers from here on are gates


def m_lantern_city(name):
    """Small red gate lanterns seen from afar: emission only."""
    m = new_mat(name)
    b = NB(m.node_tree)
    v, c, _, _ = _lot(b, b.attr('wrnd', 'INSTANCER', 'Fac'))
    e = b.n('ShaderNodeEmission')
    # brightness and colour vary (gauze and paper over a candle, here and there red silk); the Lantern Festival: most gates hang a pair out.
    # (Three in four red, and as bright again, they were the rear lamps of parked cars)
    b.link(b.mixc(b.math('GREATER_THAN', c[1], 0.8), b.mixc(c[1], (1.0, 0.44, 0.13), (1.0, 0.54, 0.22)), (1.0, 0.31, 0.08)), e.inputs['Color'])
    b.link(b.math('MULTIPLY', b.math('GREATER_THAN', v, 0.34), b.maprange(c[0], 0, 1, 2.6, 8.0)), e.inputs['Strength'])
    b.out(e)
    m.cycles.emission_sampling = 'NONE'
    return m


def m_pool_city(name):
    """The snow before those windows and gates."""
    def s(b):
        rnd = b.attr('wrnd', 'INSTANCER', 'Fac')
        v, c, x, y = _lot(b, rnd)
        gate = b.math('GREATER_THAN', b.math('FLOOR', b.sep(b.coord('UV'))[0]), GATE - 0.5)
        win = b.math('MULTIPLY', b.math('MULTIPLY', _city_lit(b, v, rnd), b.maprange(c[0], 0, 1, 0.3, 1.0)), b.math('MULTIPLY', _spill(b, x, y), 0.2))
        lan = b.math('MULTIPLY', b.math('MULTIPLY', b.math('GREATER_THAN', v, 0.34), b.maprange(c[0], 0, 1, 0.45, 1.0)), b.math('MULTIPLY', _round(b, x, y), 0.55))
        return b.mixf(gate, win, lan)
    return _on_snow(mats.m_pave(name), s)


for _f in (m_tile_city, m_window_city, m_lantern_city, m_pool_city):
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
            num = _number() % GATE
            mb.add([(x0, y, z0), (x1, y, z0), (x1, y, h - 0.45), (x0, y, h - 0.45)], [(0, 1, 2, 3)],
                   UV=[(num + 0.02, 0), (num + 0.98, 0), (num + 0.98, 1), (num + 0.02, 1)], mat=S_WIN, M=M)
            _pool(mb, x0 - 0.4, x1 + 0.4, y - 0.02, y - 3.0, 0.03, num, M=M)


def gate_lanterns(mb, cx, cy, rz, z=2.6, sep=1.3):
    """Pair of small red lanterns hanging at a compound gate (front local -y), and the pool of light under them on the lane."""
    M = T(cx, cy, 0.0, rz)
    num, k0 = GATE + _number() % 50, len(mb.UV)
    for sx in (-1, 1):
        # (a foot across.  Half as large again and red they were the tail-lights of a car from the air)
        # (nor do two of them ever hang at one height; at one gate in five a single one is out)
        if sx > 0 and num % 5 == 2:
            continue
        q, z1 = (1.0, z) if sx < 0 else (0.8 + 0.07 * (num % 4), z - 0.24 + 0.09 * (num % 6))
        prof = [(0.0, z1 - 0.24 * q), (0.11 * q, z1 - 0.2 * q), (0.155 * q, z1 - 0.09 * q), (0.155 * q, z1 + 0.02 * q), (0.11 * q, z1 + 0.12 * q), (0.0, z1 + 0.16 * q)]
        from .core import lathe
        lathe(mb, prof, n=6, c=(sx * sep / 2, -0.6, 0.0), mat=S_LAN, M=M, smooth=False)
    for k in range(k0, len(mb.UV)):
        mb.UV[k] = np.full_like(mb.UV[k], 0.5) + np.array((num, 0.0), np.float32)
    _pool(mb, -2.9, 2.9, 0.12, -3.9, 0.0, num, M=M)


def _wall(mb, x0, y0, x1, y1, h=2.5, mat=S_WALL):
    boxz(mb, x0, y0, 0, x1, y1, h, mat=mat)
    # its coping: a little roof of tile, a hand over the wall on either side
    along = abs(x1 - x0) >= abs(y1 - y0)
    m, t = ((y0 + y1) / 2, abs(y1 - y0) / 2) if along else ((x0 + x1) / 2, abs(x1 - x0) / 2)
    prof = [(m - t - 0.2, h - 0.04), (m - t - 0.2, h + 0.08), (m - 0.09, h + 0.4), (m + 0.09, h + 0.4), (m + t + 0.2, h + 0.08), (m + t + 0.2, h - 0.04)]
    ends = (min(x0, x1) - 0.1, max(x0, x1) + 0.1) if along else (min(y0, y1) - 0.1, max(y0, y1) + 0.1)
    V = [(e, p, z) if along else (p, e, z) for e in ends for (p, z) in prof]
    F = [tuple(range(5, -1, -1)), tuple(range(6, 12))] + [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)]
    mb.add(V, [f[::-1] for f in F] if along else F, mat=S_RIDGE)


def _yard(mb, W, D, t=0.45, h=2.5):
    for (x0, y0, x1, y1) in [(-W / 2, -D / 2, W / 2, -D / 2 + t), (-W / 2, D / 2 - t, W / 2, D / 2),
                             (-W / 2, -D / 2, -W / 2 + t, D / 2), (W / 2 - t, -D / 2, W / 2, D / 2)]:
        _wall(mb, x0, y0, x1, y1, h)
    mb.add([(-W / 2 + t, -D / 2 + t, 0.02), (W / 2 - t, -D / 2 + t, 0.02), (W / 2 - t, D / 2 - t, 0.02), (-W / 2 + t, D / 2 - t, 0.02)],
           [(0, 1, 2, 3)], mat=S_PAVE)


def compound_mb(W, D, seed=0):
    """One house on a W (E-W) x D (N-S) plot, origin at the plot centre: some full 四合院, more of them
    three-sided or two, built on, half let, let go - after the plague of 1643 many stood empty."""
    r = rng(seed)
    mb = MB()
    hh = r.uniform(0.9, 1.15)
    two = D > 50
    t = 0.45
    _yard(mb, W, D, t, r.uniform(2.1, 2.8))
    # main house (正房) + 耳房, not always in the middle of its plot
    md = r.uniform(5.8, 7.8)
    mh = 3.7 * hh
    mw = min(W - 1.4, r.choice([9.6, 12.4, 16.2, 16.8, 20.0], p=[0.2, 0.3, 0.25, 0.15, 0.1]))
    my = D / 2 - 0.6 - md / 2 - (r.uniform(0.0, 3.0) if r.random() < 0.35 else 0.0)
    mx = 0.0 if W - mw < 4 or r.random() < 0.6 else r.uniform(-0.5, 0.5) * (W - mw - 1.4)
    house(mb, mx, my, mw, md, mh, 0.0, rise=md * r.uniform(0.24, 0.32))
    for sx in (-1, 1):
        room = W / 2 - 0.5 - (sx * mx + mw / 2)
        if room > 3.0 and r.random() < 0.7:
            ew = min(room - 0.2, r.uniform(3.0, 5.5))
            house(mb, mx + sx * (mw / 2 + ew / 2 + 0.1), my + r.uniform(0.2, 0.9), ew, md - r.uniform(1.0, 1.9), mh * r.uniform(0.72, 0.88), 0.0, bays=1, ridge_ends=False)
    # side houses (厢房): both, one, or a mere shed
    c0 = -D / 2 + (D * r.uniform(0.38, 0.46) if two else 0.0)
    sd = r.uniform(4.2, 5.6)
    for sx in (-1, 1):
        if W < 19 and sx < 0 or r.random() < 0.2:
            continue
        sl = min((my - md / 2) - c0 - 7.0, r.uniform(6.5, 13.5))
        if sl > 4.0:
            cy = (c0 + my - md / 2) / 2 + (0.0 if two else -1.5) + r.uniform(-1.5, 1.5)
            house(mb, sx * (W / 2 - 0.5 - sd / 2), cy, sl, sd, r.uniform(2.8, 3.4) * hh, -sx * math.pi / 2, ridge_ends=r.random() < 0.6)
    # the row by the lane (倒座房) and the gate, at the south-east corner or thereabouts
    gw = 3.4
    gx = W / 2 - 0.5 - gw / 2 - (0.0 if r.random() < 0.7 else r.uniform(0.0, W * 0.4))
    if r.random() < 0.8:
        bw_ = gx - gw / 2 + W / 2 - 0.9
        if bw_ > 5:
            n = bw_ if r.random() < 0.6 else bw_ * r.uniform(0.45, 0.8)
            house(mb, -W / 2 + 0.5 + n / 2, -D / 2 + 0.5 + 2.4, n, r.uniform(4.2, 5.2), r.uniform(2.9, 3.3) * hh, math.pi, win=True)
    house(mb, gx, -D / 2 + 0.5 + 2.6, gw, 5.2, 3.5 * hh, 0.0, win=False, ridge_ends=False)
    gate_lanterns(mb, gx, -D / 2 + 0.5, 0.0)
    mb.door = (gx, -D / 2)
    if two:
        # middle wall with 垂花门, and what stands in the front court
        boxz(mb, -W / 2, c0 - t / 2, 0, -1.6, c0 + t / 2, 2.6, mat=S_WALL)
        boxz(mb, 1.6, c0 - t / 2, 0, W / 2, c0 + t / 2, 2.6, mat=S_WALL)
        house(mb, 0, c0, 3.2, 3.0, 3.4, 0.0, win=False, ridge_ends=False)
        if W > 26 and r.random() < 0.8:
            house(mb, r.uniform(-2, 2), c0 - 8.5, min(W - 8, 15.0), 6.0, 3.6, 0.0)
        elif r.random() < 0.6:
            house(mb, W / 2 - 3.2, c0 - 9.0, 9.0, 4.6, 3.1, -math.pi / 2)
    if r.random() < 0.35:                                    # a lean-to
        house(mb, r.uniform(-0.3, 0.3) * W, r.uniform(-0.15, 0.1) * D, r.uniform(3.0, 5.0), 2.6, 2.3, r.choice([0.0, math.pi / 2]), win=False, ridge_ends=False, rise=0.6)
    from . import courts
    y_ = c0 + 2.2 if two else -D / 2 + 6.0
    courts.house_court(mb, np.random.default_rng(5200 + seed), W, my - y_, (0.0 if two else gx, y_), (mx, my - md / 2 - 0.9), -1)
    if two:
        courts.house_court(mb, np.random.default_rng(5900 + seed), W, c0 + D / 2, (gx, -D / 2 + 6.0), (0.0, c0 - 2.2), -1)
    return mb


def temple_mb(W, D, seed=0):
    """A neighbourhood temple: gate, two halls on the axis under larger roofs, side ranges."""
    r = rng(seed)
    mb = MB()
    _yard(mb, W, D, 0.6, 3.2)
    house(mb, 0, -D / 2 + 2.6, 9.0, 5.0, 4.0, 0.0, win=False)
    gate_lanterns(mb, 0, -D / 2 + 0.2, 0.0, z=3.0, sep=2.4)
    mb.door = (0.0, -D / 2)
    boxz(mb, -9.5, -5.5, 0, 9.5, 7.0, 0.7, mat=S_PAVE)
    house(mb, 0, 1.0, 16.5, 10.5, 5.2, 0.0, ov=1.1, rise=4.0, z=0.7)
    house(mb, 0, D / 2 - 5.6, min(W - 4, 20.0), 8.6, 4.6, 0.0, ov=0.9, rise=3.2)
    for sx in (-1, 1):
        house(mb, sx * (W / 2 - 3.6), -D * 0.22, D * 0.24, 5.0, 3.4, -sx * math.pi / 2)
        house(mb, sx * (W / 2 - 3.6), D * 0.14, D * 0.26, 5.0, 3.4, -sx * math.pi / 2)
    return mb


SIZES = [(16, 34), (18, 34), (20, 34), (23, 34), (26, 34), (29, 34), (33, 34), (38, 34)]
NVAR, NBIG = 4, 5                                          # four plans of each width; five deep plots, a temple


def compound_protos(seed=3):
    """The plots the city is built of: [(object, width, depth)]."""
    out = []
    ml = city_mats()
    big = [(27, 70), (31, 70), (36, 70), (44, 70)]
    for k, (W, D) in enumerate([sz for sz in SIZES for _ in range(NVAR)] + big):
        mb = compound_mb(W, D, seed * 31 + k)
        out.append((mb.obj(f'proto_court_{k}', ml, proto_coll()), W, D))
        out[-1][0]['door'] = mb.door
    mb = temple_mb(42, 70, 9)
    out.append((mb.obj('proto_court_temple', ml, proto_coll()), 42, 70))
    out[-1][0]['door'] = mb.door
    return out


# ─────────────────────────────────────────────────────────── layout
# 皇城, about 2.4 by 2.9 km: from the 承天門 line north to the 北安門, 地安門's place, 1.3 km beyond the
# palace's north gate and 0.8 km short of the drum tower
IMPERIAL = dict(x0=-1500.0, x1=850.0, y0=-1110.0, y1=1800.0)
AVENUES_X = [(-2400, 30), (-1600, 32), (0, 28), (892, 22), (1700, 24), (2230, 32)]
AVENUES_Y = [(-1205, 40), (-330, 22), (420, 16), (1842, 30), (2560, 26)]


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


def shop_lanterns(C, name, streets, zones, lakes, seed=91, near=(-1500.0, 1500.0, -1960.0, 900.0)):
    """Festival night in the town: along the streets [(x0, y0, x1, y1, half width)] the shops have lanterns out, each house what it can
    afford, for a stretch of a dozen fronts or so, and then for a while nobody has.  (An even string of lights on both sides of a
    street was a modern ring road; without any the festival ended at the market square.)"""
    r = rng(seed)
    mb = MB()
    n = 0
    for (x0, y0, x1, y1, hw) in streets:
        a, d = np.array((x0, y0), float), np.array((x1 - x0, y1 - y0), float)
        L = float(np.linalg.norm(d))
        if L < 40:
            continue
        d /= L
        nrm = np.array([-d[1], d[0]])
        for side in (-1.0, 1.0):
            u = -side * nrm                                    # (out from the shop front, into the street)
            rz = math.atan2(u[0], -u[1])
            t = r.uniform(-60.0, 50.0)
            while t < L:
                end = t + r.uniform(18.0, 95.0)
                while t < end:
                    t += r.uniform(5.5, 15.0)
                    p = a + d * t + nrm * side * (hw - r.uniform(0.0, 0.7))
                    if not (0 < t < L and near[0] < p[0] < near[1] and near[2] < p[1] < near[3]):
                        continue
                    if _in_zones(*p, zones) or any(_in_poly(*p, lk) for lk in lakes) or r.random() < 0.12:
                        continue
                    gate_lanterns(mb, p[0], p[1], rz + r.normal(0, 0.05), z=r.uniform(2.5, 3.7), sep=r.uniform(0.7, 2.1))
                    n += 1
                t += r.exponential(55.0) + 14.0
    mb.obj(name, city_mats(), C)
    print(f'[city] {n} shops with lanterns out')


def _streets(r, a, b, avenues, lo, hi):
    """Street lines between a and b: the avenues, and lesser streets lo..hi metres apart between them."""
    A = sorted([(x, w) for (x, w) in avenues if w > 0 and a < x < b])
    out, prev = [(a, 0.0)], a
    for x, w in A + [(b, 0.0)]:
        n = max(1, int(round((x - prev) / r.uniform(lo, hi))))
        cuts = np.linspace(prev, x, n + 1)[1:-1]
        out += [(float(c + r.uniform(-0.16, 0.16) * (x - prev) / n), float(r.uniform(6.0, 11.0))) for c in cuts]
        out.append((x, w))
        prev = x
    return out


DOORS = []                                            # the gates of the houses along the foot of the city wall: (x, y, yaw), filled by build()


def layout(zones, lakes, extent=(-2600, 2600, -2700, 2800), seed=17):
    """Blocks between the streets, and in each block its own lanes: no two blocks start their rows at
    the same line, keep the same depth of plot, or lie quite as square as the next.
    Returns (points, kind, yaw, depth scale, lanes [(x0, y0, x1, y1, half width)])."""
    r = rng(seed)
    P, K, A, S = [], [], [], []
    lanes = []
    xs = _streets(r, extent[0], extent[1], AVENUES_X, 210, 340)
    ys = _streets(r, extent[2], extent[3], AVENUES_Y, 330, 560)
    nw = len(SIZES)
    lanes += [(x, extent[2], x, extent[3], w * 0.27) for (x, w) in xs if w > 0] + [(extent[0], y, extent[1], y, w * 0.27) for (y, w) in ys if w > 0]
    for (xa, wa), (xb, wb) in zip(xs[:-1], xs[1:]):
        for (ya, va), (yb, vb) in zip(ys[:-1], ys[1:]):
            x0, x1, y0, y1 = xa + wa / 2, xb - wb / 2, ya + va / 2, yb - vb / 2
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            yaw = 0.0 if r.random() < 0.6 else math.radians(r.normal(0, 1.8))
            c, s_ = math.cos(yaw), math.sin(yaw)
            y = y0 + r.uniform(0.0, 9.0)
            back = r.random() < 0.5                         # rows stand back to back between lanes
            while y < y1 - 20:
                d = float(r.choice([27.0, 30.0, 33.0, 36.0, 40.0], p=[0.2, 0.25, 0.25, 0.2, 0.1]))
                deep = not back and r.random() < 0.12 and y + 70 < y1
                if deep:
                    d = 70.0
                if y + d > y1 + 6:
                    break
                x = x0 + r.uniform(0.0, 7.0)
                while True:
                    if deep:
                        k = nw * NVAR + int(r.integers(0, NBIG))
                        w = (27, 31, 36, 44, 42)[k - nw * NVAR]
                    else:
                        i = int(r.choice(nw, p=[0.17, 0.17, 0.16, 0.15, 0.13, 0.1, 0.07, 0.05]))
                        k = i * NVAR + int(r.integers(0, NVAR))
                        w = SIZES[i][0]
                    if x + w > x1:
                        break
                    px, py = x + w / 2 - cx, y + d / 2 - cy
                    qx, qy = cx + px * c - py * s_, cy + px * s_ + py * c
                    x += w + (0.0 if r.random() < 0.7 else r.uniform(0.5, 6.0))
                    if r.random() < 0.045 or _in_zones(qx, qy, zones) or any(_in_poly(qx, qy, lk) for lk in lakes):
                        continue                            # open plots, ruins, markets
                    P.append((qx, qy, 0.0))
                    K.append(k)
                    A.append(yaw)
                    S.append(d / (70.0 if deep else 34.0))
                y += d
                if not back:
                    g = r.uniform(4.5, 8.5)
                    if y + g < y1:
                        q = [(cx + px * c - (y + g / 2 - cy) * s_, cy + px * s_ + (y + g / 2 - cy) * c) for px in (x0 - cx - 2, x1 - cx + 2)]
                        lanes.append((*q[0], *q[1], g * 0.3))
                    y += g
                back = not back
    return np.array(P), np.array(K), np.array(A), np.array(S), lanes


def imperial_wall(C, gaps_extra=()):
    """皇城 wall: red, yellow-tiled coping, 6 m; gates at 東安門, 西安門, 北安門."""
    from .site import red_wall, wall_mats
    I = IMPERIAL
    mb = MB()
    gw = 26.0
    # (start, end, gaps along the run)
    runs = [((I['x1'], I['y0']), (I['x1'], I['y1']), [(-330.0, gw)]),          # east: 東安門 at y -330
            ((I['x0'], I['y0']), (I['x0'], I['y1']), [(420.0, gw)]),           # west: 西安門 at y 420, in line with the bridge
            ((I['x0'], I['y1']), (I['x1'], I['y1']), [(0.0, gw)]),             # north: 北安門
            ((I['x0'], I['y0']), (-232.6, I['y0']), []),                       # south: on from the square before the 承天門
            ((232.6, I['y0']), (I['x1'], I['y0']), [])]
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


def drum_tower(C):
    """鼓樓, at the north end of the axis: a hall of two storeys on a masonry base, 46 m to its ridge.  (The
    bell tower behind it had burnt early in the dynasty and was not rebuilt until 1745, so it is left out.)"""
    from .site import gate_tower
    gate_tower(C, 'Gulou', 0.0, IMPERIAL['y1'] + 805.0, 0.0, (25.0, 13.5, 15.5),
               dict(bw=[3.4, 7.0, 7.6, 8.8, 7.6, 7.0, 3.4], bd=[3.0, 6.4, 7.0, 6.4, 3.0], ch=7.4, roof='xieshan', double=True, gallery='around', tile='green', dg=(2, 0.09),
                    dg2=(3, 0.085), ove=2.2, beasts=7, tm=(0.8, 1.4), lod=1), [(0.0, 5.6, 4.4), (-13.0, 4.6, 3.6), (13.0, 4.6, 3.6)])


def m_town_way(name):
    """Lanes and streets by the evening of a snowfall: trodden and wheeled grey-brown along the middle,
    white at the walls.  Col.r = 1 in the middle, 0 at the edges."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n, f = b.noise(pos, 0.07, 4, 0.6), b.noise(pos, 0.9, 4, 0.65)
    e = b.sep(b.attr('Col'))[0]
    w = b.maprange(b.math('ADD', e, b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 1.0), b.math('MULTIPLY', b.math('SUBTRACT', f, 0.5), 0.8))), 0.3, 0.9, 0.0, 0.85, 'SMOOTHSTEP')
    # (where nobody has trodden, the street's own snow shows: with snow of its own the strip was a shade lighter than the ground, and ended in a ruled line)
    from . import env
    w = env.veil(b, b.math('MULTIPLY', w, b.maprange(e, 0.01, 0.2, 0.0, 1.0, 'SMOOTHSTEP')), smoke=False)
    b.out(b.principled(base=b.mixc(f, (0.17, 0.165, 0.165), (0.36, 0.36, 0.375)), rough=0.85, alpha=w))
    return m


mats.m_town_way = m_town_way


def worn_ways(C, name, lanes, zones, lakes, z=0.012, step=16.0):
    """Strips of trodden snow along the lanes [(x0, y0, x1, y1, half width)], left out where `zones` or the
    lakes have the ground."""
    mb = MB()
    n = 0
    for (x0, y0, x1, y1, hw) in lanes:
        a, d = np.array((x0, y0), float), np.array((x1 - x0, y1 - y0), float)
        L = float(np.linalg.norm(d))
        if L < 6 or hw <= 0:
            continue
        k = max(1, int(L / step))
        nrm = np.array([-d[1], d[0]]) / L * hw
        Q = a + d * np.linspace(0, 1, k + 1)[:, None]
        mid = (Q[:-1] + Q[1:]) / 2
        ok = [not _in_zones(x, y, zones) and not any(_in_poly(x, y, lk) for lk in lakes) for (x, y) in mid]
        if not any(ok):
            continue
        V = np.concatenate([np.c_[Q + nrm * o, np.full(k + 1, z + 0.004 * (n % 5))] for o in (-1.5, 0.0, 1.5)])
        m = k + 1
        F = [(i + j * m, i + 1 + j * m, i + 1 + (j + 1) * m, i + (j + 1) * m) for i in range(k) if ok[i] for j in range(2)]
        c = np.zeros((3 * m, 4), np.float32)
        c[:, 3] = 1
        c[m:2 * m, 0] = 1
        mb.add(V, F, col=c[np.array(F).ravel()])
        n += 1
    mb.obj(name, [mats.mat('town_way')], C)


def proto_tree_lite(seed=0):
    """A bare winter tree (槐/枣) for courtyards seen from afar: a short trunk and a broad crown of boughs, branches and twigs down to a
    finger's thickness (some 280 of them; with a tenth of that, from the air, it was a stick with three arms)."""
    from .core import sweep
    r = rng(900 + seed)
    mb = MB()
    wide = (1.0, 0.72, 1.2)[seed % 3]

    def branch(p, d, L, rad, depth):
        k = 3 if depth > 1 else 2
        pts = [np.array(p, float)]
        dd = np.array(d, float)
        for i in range(k):
            dd = dd + r.normal(0, 0.1 if depth == 4 else 0.2, 3)
            dd[2] += 0.05
            dd /= np.linalg.norm(dd)
            pts.append(pts[-1] + dd * L / k)
        n = 6 if depth == 4 else 4 if depth == 3 else 3
        prof = [(rad * math.cos(a), rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n + 1)[:-1]]
        sweep(mb, prof, np.array(pts), up=(1, 0.3, 0.2), mat=0, caps=False)
        if depth == 0:
            return
        turn = r.uniform(0, 2 * math.pi)
        for j in range(3 if depth == 1 else 4):
            # (each its own way round the bough, the one at its end going on much as the bough went)
            side = np.cross(dd, (0.31, 0.2, 0.93))
            side /= np.linalg.norm(side)
            a = turn + j * 2.4 + r.normal(0, 0.3)
            side = side * math.cos(a) + np.cross(dd, side) * math.sin(a)
            lean = (0.3 if j == 0 else r.uniform(0.6, 1.05)) * wide
            nd = dd * math.cos(lean) + side * math.sin(lean)
            nd[2] += 0.16
            nd /= np.linalg.norm(nd)
            branch(pts[-1] if j == 0 else pts[k - 1 - (j > 2)], nd, L * r.uniform(0.58, 0.8), rad * 0.56, depth - 1)
    branch((0, 0, 0), (0, 0, 1), 2.7, 0.2, 4)
    return mb.obj(f'proto_tree_lite_{seed}', [mats.mat('bark')], proto_coll())


def proto_street_lantern():
    from .core import lathe
    mb = MB()
    lathe(mb, [(0.0, -0.25), (0.12, -0.2), (0.165, -0.09), (0.165, 0.02), (0.12, 0.12), (0.0, 0.16)], n=6, mat=S_LAN, smooth=False)
    return mb.obj('proto_street_lantern', city_mats(), proto_coll())


def build(C, zones, lakes, seed=17, more=None):
    """more: dict(green, bare, smoke) of points where others want trees and smoke of these kinds."""
    from . import dressing
    I = IMPERIAL
    G = imperial_city(C, zones, lakes)
    for k, q in (more or {}).items():
        G[k] = list(G[k]) + list(q)
    G['green'], G['bare'] = (np.array(G[k], float).reshape(-1, 3) for k in ('green', 'bare'))
    protos = compound_protos()
    DOORS.clear()
    P, K, A, D, lanes = layout(zones + [(I['x0'], I['x1'], I['y0'], I['y1'])], lakes, seed=seed)
    worn_ways(C, 'City_lanes', lanes, zones + [(I['x0'], I['x1'], I['y0'], I['y1'])], lakes)
    # (the streets proper, not the lanes between the rows of houses; and those that run past the ministries)
    from . import yamen
    town = [(x0, y0, x1, y1, hw / 0.56) for (x0, y0, x1, y1, hw) in lanes if hw > 1.6 and (x0 == x1 or y0 == y1)]
    shop_lanterns(C, 'City_shops', town, zones + [(I['x0'], I['x1'], I['y0'], I['y1'])], lakes)
    shop_lanterns(C, 'Ministry_lanterns', [(sx * x, yamen.Y_S, sx * x, yamen.Y_N, w) for sx in (-1, 1) for x, w in ((sum(yamen.BACK) / 2, 6.2), (346.0, 5.2))], [], lakes, seed=92)
    r = rng(seed + 5)
    n = len(P)
    for k, (ob, W, _) in enumerate(protos):
        sel = K == k
        if not sel.any():
            continue
        m = int(sel.sum())
        # (mirrored plans, depth by the row, heights a little apart)
        S = np.c_[r.choice([-1.0, 1.0], m), D[sel], r.uniform(0.8, 1.25, m)]
        instance(f'City_court_{k}', ob, P[sel], quat_z(A[sel]), S, C, attrs={'wrnd': r.random(m)})
        if ob.get('door'):
            gx, gy = ob['door']
            for (x, y, _), a, (mx, my, _) in zip(P[sel], A[sel], S):
                if abs(x) < 440 and -1955 < y < -1860:
                    lx, ly = gx * mx, gy * my
                    DOORS.append((float(x + lx * math.cos(a) - ly * math.sin(a)), float(y + lx * math.sin(a) + ly * math.cos(a)), float(a)))
    print(f'[city] compounds {n}')
    # old Beijing from the air is half trees: a big bare 槐 or 榆 in most courtyards, a second
    # one in many, overtopping the roofs
    sel = r.random(n) < 0.6
    T_ = P[sel] + np.c_[r.uniform(-7, 7, sel.sum()), r.uniform(-8, 8, sel.sum()), np.zeros(sel.sum())]
    sel2 = r.random(n) < 0.32
    T_ = np.vstack([T_, P[sel2] + np.c_[r.uniform(-9, 9, sel2.sum()), r.uniform(-14, 14, sel2.sum()), np.zeros(sel2.sum())], G['bare']])
    grp = r.integers(0, 3, len(T_))
    for v in range(3):
        g = grp == v
        instance(f'City_trees_{v}', proto_tree_lite(v), T_[g], quat_z(r.uniform(0, 2 * math.pi, g.sum())),
                 r.uniform(0.9, 1.6, g.sum()) ** 1.7, C)
    # every heated bed has its flue, and on a still night the smoke of the city stands over it: thick where we look over it
    q = P[(np.abs(P[:, 0]) < 1900) & (P[:, 1] > -2700)]
    w = np.where((np.abs(q[:, 0]) < 1000) & (q[:, 1] < -850), 5.0, 1.0)
    q = q[r.choice(len(q), 420, replace=False, p=w / w.sum())]
    dressing.plumes('City_smoke', q + np.c_[r.uniform(-5, 5, len(q)), r.uniform(-3, 9, len(q)), r.uniform(4.4, 5.6, len(q))], C, scale=(0.5, 1.15), seed=12)
    # (and thin threads of it from kitchens banked down for the night, just under us as the film opens)
    q = P[(np.abs(P[:, 0]) < 720) & (P[:, 1] > -1990) & (P[:, 1] < -1150)]
    q = q[r.choice(len(q), min(len(q), 54), replace=False)]
    dressing.plumes('City_smoke_near', q + np.c_[r.uniform(-5, 5, len(q)), r.uniform(-3, 9, len(q)), r.uniform(4.4, 5.6, len(q))], C, scale=(0.34, 0.75), seed=14)
    dressing.plumes('Imperial_smoke', np.array(G['smoke']), C, scale=(0.6, 1.1), seed=13)
    # dark evergreens mark the temples
    te = P[K == len(protos) - 1]
    if len(te):
        q = np.repeat(te, 4, 0) + np.c_[r.uniform(-15, 15, 4 * len(te)), r.uniform(-27, 6, 4 * len(te)), np.zeros(4 * len(te))]
        G['green'] = np.vstack([G['green'], q])
    green = np.asarray(G['green'], float).reshape(-1, 3)      # (in the offices' courts trees as old as the offices)
    old = np.arange(len(green)) % 2 == 0
    dressing.trees('City_cypress', green[~old], 'cypress', C, seed=83, scale=(0.6, 1.1))
    dressing.trees('City_ancient', green[old], 'ancient', C, seed=84, scale=(0.62, 0.95))
    # (avenue lantern strips removed: from the air any line of lights reads as a modern ring road;
    #  the city's light now comes only from lit windows and gate lanterns, clustered by compound)
    print(f'[city] trees {len(T_)} + {len(G["green"])}')
    return P


# ─────────────────────────────────────────────────────────── the Imperial City
def m_tile_town(name):
    """Grey tile roofs of the Imperial City's offices and stores, each roof its own (Col.r tone, Col.g
    green glaze on a temple's or a store's)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    rib = b.math('ABSOLUTE', b.math('SINE', b.math('MULTIPLY', uv[0], 2 * math.pi / 0.27)))
    cr, cg, _ = b.sep(b.attr('Col'))[:3]
    pos = b.geom('Position')
    n = b.noise(pos, 0.35, 4, 0.6)
    col = b.mixc(b.math('ADD', b.math('MULTIPLY', cr, 0.4), b.math('MULTIPLY', n, 0.6)), (0.040, 0.042, 0.046), (0.09, 0.091, 0.093))
    col = b.mixc(cg, col, b.mixc(n, (0.04, 0.12, 0.055), (0.08, 0.22, 0.1)))
    # what the wind and the hearths have taken off this roof
    # (it slides and thaws down the slope, channel by channel, from the ridge or up from the eave: with patches as wide as they were high these roofs had
    # clouds on them)
    run = b.noise(b.comb(b.math('MULTIPLY', b.math('FLOOR', b.math('DIVIDE', uv[0], 0.135)), 0.43), b.math('MULTIPLY', uv[1], 0.16), b.math('MULTIPLY', cr, 31.0)), 1.0, 3, 0.6)
    k = b.math('ADD', b.math('ADD', b.noise(b.comb(b.math('MULTIPLY', uv[0], 0.15), b.math('MULTIPLY', uv[1], 0.09), b.math('MULTIPLY', cr, 17.0)), 1.0, 3, 0.55), b.math('MULTIPLY', b.math('SUBTRACT', run, 0.5), 0.55)),
               b.math('MULTIPLY', b.math('SUBTRACT', cr, 0.5), 0.4))
    lost = b.maprange(k, 0.5, 0.6, 0.0, 1.0)
    keep = b.math('MAXIMUM', b.math('MULTIPLY', b.maprange(rib, 0.35, 0.75, 0.9, 0.0), b.maprange(k, 0.6, 0.74, 1.0, 0.15)), b.math('SUBTRACT', 1.0, lost))
    col, rough, _ = mats._fresh(b, col, 0.8, up=(0.3, 0.55), scale=0.06, sheltered=False, extra=keep)
    b.out(b.principled(base=col, rough=rough, normal=b.bump(rib, 0.35, 0.02)))
    return m


def _town_lit(b):
    """(how bright this window's lamp burns, or 0; lots; where on it we are): Col.r is the share of the building's windows that are lit."""
    pos = b.geom('Position')
    v, c, x, y = _lot(b, b.white(b.vmath('FLOOR', b.vmath('MULTIPLY', pos, (0.004, 0.004, 0.0)))))
    lit = b.math('GREATER_THAN', b.math('MULTIPLY', b.sep(b.attr('Col'))[0], 0.75), v)
    return b.math('MULTIPLY', lit, b.maprange(c[0], 0.0, 1.0, 0.35, 1.0)), c, x, y


def m_window_town(name):
    """Paper windows of the same: here and there one lit (Col.r)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    lit, c, x, y = _town_lit(b)
    s = b.math('MULTIPLY', lit, b.math('MULTIPLY', _pane(b, c, x, y), 0.62))
    b.out(b.principled(base=(0.05, 0.035, 0.025), rough=0.7, emit=(1.0, 0.48, 0.18), emit_s=s))
    m.cycles.emission_sampling = 'NONE'
    return m


def m_lantern_town(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    e = b.n('ShaderNodeEmission')
    e.inputs['Color'].default_value = (1.0, 0.42, 0.12, 1)
    b.link(b.math('MULTIPLY', b.sep(b.attr('Col'))[0], 11.0), e.inputs['Strength'])
    b.out(e)
    m.cycles.emission_sampling = 'NONE'
    return m


def m_pool_town(name):
    def s(b):
        lit, c, x, y = _town_lit(b)
        gate = b.math('GREATER_THAN', b.math('FLOOR', b.sep(b.coord('UV'))[0]), GATE - 0.5)
        return b.mixf(gate, b.math('MULTIPLY', lit, b.math('MULTIPLY', _spill(b, x, y), 0.17)), b.math('MULTIPLY', b.sep(b.attr('Col'))[0], b.math('MULTIPLY', _round(b, x, y), 0.55)))
    return _on_snow(mats.m_pave(name), s)


for _f in (m_tile_town, m_window_town, m_lantern_town, m_pool_town):
    setattr(mats, _f.__name__, _f)


S_SNOW, S_COPE, S_BRICK = 8, 9, 10                       # (only the offices' own list of materials has these)


def office_house(mb, cx, cy, w, d, h, rz=0.0, ov=0.85, rise=None, win=True, bays=None, ridge_ends=True, z=0.0):
    """A house of an office of the state, as one sees it from the city wall two hundred metres off: brick gables with their pale barge course, a porch or at least
    a row of posts under a deep eave, a brick sill with four lattice leaves to a bay above it, a slope that sags, bordered by its ridges, and tonight's snow lying
    on all that as thick as a hand, broken off at the eave here and there.  (With a pentagon for a body and two flat planes for a roof they were boxes with
    lids.)  Some 500 vertices."""
    r = np.random.default_rng(int(abs(cx * 131.7 + cy * 17.31 + w * 911.0 + d * 77.0)) % (2 ** 31))
    M = T(cx, cy, z, rz)
    rs = rise if rise is not None else 0.42 * d / 2 * 1.25
    hw, big = w / 2, d > 7.6
    xo = hw + 0.14
    ze, zr = h - ov * 0.32, h + rs
    run = d / 2 + ov
    roof = lambda y: ze + (zr - ze) * np.clip((run - np.abs(y)) / run, 0, 1) ** 1.45                                  # noqa: E731
    wall = lambda pts, part, want=S_BRICK, uvx=0.0: mb.add(pts, [tuple(range(len(pts)))], UV=[(uvx + part, p[2]) for p in pts], mat=want, M=M)       # noqa: E731
    # the platform it stands on, a step high, the snow on its edge
    boxz(mb, -hw - 0.35, -d / 2 - 0.62 * ov, 0.0, hw + 0.35, d / 2 + 0.3, 0.42 if big else 0.24, mat=S_PAVE, M=M)
    # gables, from post to back wall, and the barge course that follows the slope
    ys = np.linspace(-d / 2, d / 2, 9)
    for sx in (-1, 1):
        top = [(sx * hw, float(y), float(roof(y) - 0.1)) for y in ys]
        P = [(sx * hw, -d / 2, 0.0)] + top + [(sx * hw, d / 2, 0.0)]
        wall(P if sx < 0 else P[::-1], 1.0)
        x = sx * (hw + 0.07)
        yb = np.linspace(-run + 0.25, run - 0.25, 11)
        B = [(x, float(y), float(roof(y) - 0.03)) for y in yb] + [(x, float(y), float(roof(y) - (0.42 if big else 0.32))) for y in yb]
        F = [(i, i + 1, i + 12, i + 11) if sx < 0 else (i + 1, i, i + 11, i + 12) for i in range(10)]
        mb.add(B, F, mat=S_COPE, M=M)
    # back wall under its own corbelled course
    wall([(hw, d / 2, 0.0), (-hw, d / 2, 0.0), (-hw, d / 2, float(roof(d / 2) - 0.08)), (hw, d / 2, float(roof(d / 2) - 0.08))], 0.0)
    boxz(mb, -hw, d / 2, h - 0.5, hw, d / 2 + 0.12, h - 0.14, mat=S_COPE, M=M)
    # the front: a wall of wood behind posts
    nb = bays or max(1, int(round(w / 3.3)) | 1)
    bw = w / nb
    py = -d / 2 + (min(1.5, 0.17 * d) if big else 0.2)
    zt = float(roof(py)) - 0.12
    mb.add([(-hw, py, 0), (hw, py, 0), (hw, py, zt), (-hw, py, zt)], [(0, 1, 2, 3)], mat=S_WOOD, M=M)
    pw = 0.17 if big else 0.13
    for i in range(nb + 1):
        x = -hw + i * bw + (pw if i == 0 else -pw if i == nb else 0.0)
        boxz(mb, x - pw, -d / 2 - pw, 0.0, x + pw, -d / 2 + pw, h - 0.12, mat=S_WOOD, M=M)
    boxz(mb, -hw, -d / 2 - 0.09, h - (0.62 if big else 0.46), hw, -d / 2 + 0.09, h - 0.12, mat=S_WOOD, M=M)
    if win:
        for i in range(nb):
            door = i == nb // 2
            x0, x1 = -hw + i * bw + 0.2, -hw + (i + 1) * bw - 0.2
            z1 = (h - 0.62) if not big else (h - 0.5)
            zs = 0.95
            if not door:
                boxz(mb, x0, py - 0.12, 0.0, x1, py - 0.004, zs, mat=S_BRICK, M=M)
            num = _number() % GATE
            v0 = -(zs - 0.25) / (z1 - zs) if door else 0.0                                                        # (below 0: the closed panels of a door)
            y = py - 0.05
            mb.add([(x0, y, 0.25 if door else zs), (x1, y, 0.25 if door else zs), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)],
                   UV=[(num + 0.02, v0), (num + 0.98, v0), (num + 0.98, 1), (num + 0.02, 1)], mat=S_WIN, M=M)
            _pool(mb, x0 - 0.4, x1 + 0.4, -d / 2 - 0.62 * ov - 0.02, -d / 2 - 0.62 * ov - 3.0, 0.03, num, M=M)
    # the slopes
    ts = np.array([0.0, 0.14, 0.32, 0.54, 0.77, 1.0])
    yy = run * (1 - ts)
    zz = ze + (zr - ze) * ts ** 1.45
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(yy), np.diff(zz)))]
    lens = int(max(1, round(2 * xo / 5.0)))
    xs = np.linspace(-xo, xo, lens + 1)
    sag = 0.05 * np.sin(np.linspace(0, math.pi, lens + 1)) + np.r_[0, r.normal(0, 0.022, max(lens - 1, 0)), 0][:lens + 1]
    for side in (-1, 1):
        V = np.array([(x, side * yy[i], zz[i] - sag[k]) for i in range(len(ts)) for k, x in enumerate(xs)])
        n = lens + 1
        F, UV = [], []
        for i in range(len(ts) - 1):
            for k in range(lens):
                a = i * n + k
                f = (a, a + 1, a + 1 + n, a + n) if side < 0 else (a + 1, a, a + n, a + n + 1)
                F.append(f)
                UV += [(V[q][0] + (500.0 if side > 0 else 0.0), arc[q // n]) for q in f]
        mb.add(V, F, UV=UV, mat=S_ROOF, M=M)
        mb.add([(-xo, side * yy[0], ze - 0.17), (xo, side * yy[0], ze - 0.17), (xo, side * yy[0], ze), (-xo, side * yy[0], ze)],
               [(0, 1, 2, 3) if side < 0 else (1, 0, 3, 2)], mat=S_WOOD, M=M)
        # the layer's edge at the eave, a hand thick and rounded, in lengths; where one is missing it has dropped
        x, slope = -xo + 0.1, math.hypot(1.0, 0.45)
        ey, ez = 0.45 / slope, 1.0 / slope
        while x < xo - 0.5:
            L = min(float(r.uniform(0.9, 3.6)), xo - 0.08 - x)
            if r.random() < 0.78 and L > 0.4:
                th = float(r.uniform(0.1, 0.2)) * (1.15 if big else 1.0)
                S = []
                for q, g in ((0.0, 0.35), (min(0.25, 0.2 * L), 1.0), (0.5 * L, float(r.uniform(0.8, 1.15))), (L - min(0.25, 0.2 * L), 1.0), (L, 0.35)):
                    for (o, u) in ((-0.55, 0.012), (-0.22, 0.9), (0.03, 0.96), (0.11, 0.4), (0.06, -0.25)):
                        S.append((x + q, side * (yy[0] + o * g * (1 if o > 0 else 1.0)), ze - 0.45 * o + th * u * g))
                F = [((a := i * 5 + k), a + 5, a + 6, a + 1) if side > 0 else ((a := i * 5 + k), a + 1, a + 6, a + 5) for i in range(4) for k in range(4)]
                mb.add(S, F, mat=S_SNOW, smooth=True, M=M)
            x += L + float(r.choice([0.02, r.uniform(0.2, 0.9)], p=[0.6, 0.4]))
    # the ridge, higher on the halls, its ends turned up; and the ridges that run down along the gables
    rh, rw = (0.62, 0.2) if d > 10 else (0.46, 0.17) if big else (0.34, 0.15)
    boxz(mb, -xo, -rw - 0.05, zr - 0.2, xo, rw + 0.05, zr + 0.4 * rh, mat=S_RIDGE, M=M)
    boxz(mb, -xo + 0.05, -rw + 0.03, zr + 0.4 * rh, xo - 0.05, rw - 0.03, zr + rh, mat=S_RIDGE, M=M)
    x = -xo + 0.5
    while x < xo - 0.6:                                      # (snow on it, blown off for a stretch here and there)
        L = min(float(r.uniform(1.2, 4.5)), xo - 0.5 - x)
        if r.random() < 0.8:
            t = float(r.uniform(0.07, 0.16))
            S = [(x + q, y, zr + rh + (0.0 if abs(y) > 0.1 else t * g)) for q, g in ((0.0, 0.3), (0.3 * L, 1.0), (0.75 * L, 0.85), (L, 0.25)) for y in (-rw - 0.02, 0.0, rw + 0.02)]
            mb.add(S, [((a := i * 3 + k), a + 3, a + 4, a + 1) for i in range(3) for k in range(2)], mat=S_SNOW, smooth=True, M=M)
        x += L + float(r.uniform(0.05, 0.8))
    if ridge_ends:
        for sx in (-1, 1):
            a, t = (0.85, 1.05) if d > 10 else (0.6, 0.62) if big else (0.55, 0.42)
            P = [(xo - a, zr + 0.3 * rh), (xo + 0.06, zr - 0.1), (xo + 0.16, zr + rh + 0.55 * t), (xo - 0.02, zr + rh + t), (xo - 0.3 * a, zr + rh + 0.5 * t), (xo - a, zr + rh)]
            V = [(sx * px, sy * 0.8 * rw, pz) for sy in (-1, 1) for (px, pz) in P]
            F = [tuple(range(6)), tuple(range(11, 5, -1))] + [(i, 6 + i, 6 + (i + 1) % 6, (i + 1) % 6) for i in range(6)]
            mb.add(V, F if sx < 0 else [f[::-1] for f in F], mat=S_RIDGE, M=M)
    gh, gw = (0.36, 0.14) if big else (0.17, 0.11)
    tt = np.array([0.05 if not big else 0.14, 0.3, 0.55, 0.8, 1.0])
    gy, gz = run * (1 - tt), ze + (zr - ze) * tt ** 1.45
    for side in (-1, 1):
        for sx in (-1, 1):
            xa, xb = sx * (xo - 2 * gw), sx * xo
            V = [(px, side * gy[i], gz[i] + pz) for i in range(5) for (px, pz) in ((xa, -0.05), (xa, gh), (xb, gh), (xb, -0.05))]
            F = [((a := i * 4 + k), a + 4, a + 5, a + 1) for i in range(4) for k in range(3)] + [(0, 1, 2, 3)]
            mb.add(V, F if sx * side > 0 else [f[::-1] for f in F], mat=S_RIDGE, M=M)
            if big:                                          # the beast at its foot
                boxz(mb, min(xa, xb) + 0.02, side * gy[0] - 0.22, gz[0], max(xa, xb) - 0.02, side * gy[0] + 0.2, gz[0] + gh + 0.34, mat=S_RIDGE, M=M)


def m_wall_office(name):
    """Brick of the offices' houses: a base course laid dry and dark, above it older brick washed grey, stained from the eaves down.  UV: which part it is, and
    how high above the floor (m)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    part, up = b.sep(b.coord('UV'))[:2]
    pos = b.geom('Position')
    n, n2 = b.noise(pos, 0.55, 5, 0.62), b.noise(b.vmath('MULTIPLY', pos, (3.2, 3.2, 0.35)), 1.0, 4, 0.6)
    col = b.mixc(n, (0.2, 0.192, 0.178), (0.315, 0.302, 0.282))
    low = b.maprange(b.math('ADD', up, b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 0.12)), 1.12, 1.18, 1.0, 0.0)
    col = b.mixc(b.math('MULTIPLY', low, 0.7), col, (0.125, 0.12, 0.114))
    col = b.mixc(b.math('MULTIPLY', b.maprange(n2, 0.52, 0.74, 0.0, 0.55), b.math('SUBTRACT', 1.0, low)), col, (0.115, 0.11, 0.104))
    # and drift frozen to its foot
    col = b.mixc(b.maprange(b.math('SUBTRACT', up, b.math('MULTIPLY', b.noise(pos, 0.9, 3, 0.6), 0.5)), -0.02, 0.1, 0.85, 0.0), col, (0.62, 0.64, 0.68))
    b.out(b.principled(base=col, rough=0.88))
    return m


def m_ridge_office(name):
    """Ridges of grey tile, tonight's snow along their tops."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    up = b.sep(b.geom('Normal'))[2]
    on = b.maprange(b.math('ADD', up, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 1.3, 4, 0.6), 0.5), 0.9)), 0.55, 0.75, 0.0, 1.0)
    col = b.mixc(b.noise(pos, 1.1, 4, 0.6), (0.05, 0.05, 0.053), (0.1, 0.1, 0.103))
    b.out(b.principled(base=b.mixc(on, col, (0.7, 0.72, 0.76)), rough=0.8))
    return m


def m_cope_office(name):
    """The barge course and the corbels: fine square brick, rubbed paler than the wall."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    col = b.mixc(b.noise(pos, 1.6, 4, 0.62), (0.2, 0.194, 0.182), (0.31, 0.3, 0.283))
    b.out(b.principled(base=col, rough=0.85))
    return m


def m_tile_office(name):
    """The offices' roofs of grey tile under tonight's snow.  Col.r: this roof's own number; Col.b: how long its slope is (20 m = 1); UV: metres along the eave (+500
    on the back) and up the slope.  The layer has slid off at the eave as broad as a bay or two, lies in swells over the slope, thin where a room below is heated
    and along the ridge, and there the rows of tile come through it."""
    m = new_mat(name)
    b = NB(m.node_tree)
    M_ = b.math
    uv = b.sep(b.coord('UV'))
    u, v = uv[0], uv[1]
    cr, cg, cb = b.sep(b.attr('Col'))[:3]
    pos = b.geom('Position')
    seed = M_('MULTIPLY', cr, 57.0)
    row = M_('FLOOR', M_('DIVIDE', u, 0.27))
    rib = M_('ABSOLUTE', M_('SINE', M_('MULTIPLY', u, math.pi / 0.27)))                     # 0 on the crest of a row, 1 in the channel
    n = b.noise(pos, 0.35, 4, 0.6)
    tile = b.mixc(M_('ADD', M_('MULTIPLY', cr, 0.4), M_('MULTIPLY', n, 0.6)), (0.036, 0.037, 0.04), (0.085, 0.086, 0.088))
    tile = b.mixc(cg, tile, b.mixc(n, (0.04, 0.12, 0.055), (0.08, 0.22, 0.1)))
    tile = b.mixc(1.0, tile, b.comb(*[b.maprange(rib, 0.0, 1.0, 1.35, 0.6)] * 3), 'MULTIPLY')
    # where it has dropped from the eave: broken off straight across the rows, at a height of its own for every length
    step = b.white(b.comb(M_('FLOOR', M_('ADD', M_('MULTIPLY', u, 0.62), M_('MULTIPLY', b.noise(b.comb(u, seed, 0.0), 0.8, 2, 0.5), 1.6))), seed, 3.0))
    broad = b.noise(b.comb(M_('MULTIPLY', u, 0.13), seed, 1.0), 1.0, 2, 0.5)
    gone = M_('MULTIPLY', M_('MULTIPLY', b.maprange(broad, 0.47, 0.66, 0.0, 3.4), b.maprange(cb, 0.2, 0.5, 1.0, 1.7)), M_('ADD', 0.45, M_('MULTIPLY', step, 0.75)))
    lost = b.maprange(M_('SUBTRACT', M_('ADD', v, M_('MULTIPLY', M_('SUBTRACT', b.white(row), 0.5), 0.14)), gone), 0.0, 0.05, 1.0, 0.0)
    # how deep it lies (0..1)
    swell = b.noise(b.comb(M_('MULTIPLY', u, 0.23), M_('MULTIPLY', v, 0.36), seed), 1.0, 4, 0.58)
    ridge = b.maprange(M_('SUBTRACT', M_('MULTIPLY', cb, 20.0), v), 0.0, 2.6, 1.0, 0.0)
    deep = M_('ADD', M_('ADD', 0.66, M_('MULTIPLY', M_('SUBTRACT', swell, 0.5), 1.3)), M_('ADD', M_('MULTIPLY', ridge, -0.3), M_('ADD', b.maprange(cr, 0.25, 1.0, 0.12, -0.3), b.maprange(cb, 0.3, 0.5, 0.0, -0.2))))
    thin = b.maprange(deep, 0.12, 0.62, 1.0, 0.0, 'SMOOTHSTEP')
    # the crests of the rows come through first, in runs
    runs = b.noise(b.comb(M_('MULTIPLY', row, 0.61), M_('MULTIPLY', v, 0.5), seed), 1.0, 3, 0.6)
    # (never whole patches of it: laid bare in the channels as well, a roof was spotted like a cow)
    bare = b.maprange(M_('SUBTRACT', M_('ADD', M_('MULTIPLY', thin, 0.95), M_('MULTIPLY', M_('SUBTRACT', runs, 0.5), 1.1)), M_('MULTIPLY', rib, 1.25)), 0.05, 0.3, 0.0, 0.92)
    held = M_('MULTIPLY', b.maprange(rib, 0.72, 0.95, 0.0, 0.8), b.maprange(runs, 0.36, 0.55, 0.0, 1.0))       # (what stays in the channels where the slab has gone)
    keep = b.mixf(lost, M_('SUBTRACT', 1.0, bare), held)
    k = M_('MULTIPLY', b.maprange(swell, 0.3, 0.7, 0.86, 1.0), b.mixf(thin, b.maprange(rib, 0.0, 0.7, 0.8, 1.0), b.maprange(rib, 0.0, 0.7, 0.62, 1.0)))
    snow = b.mixc(1.0, mats.SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    h = M_('ADD', M_('MULTIPLY', M_('SUBTRACT', 1.0, lost), M_('ADD', 0.1, M_('MULTIPLY', M_('SUBTRACT', swell, 0.5), 0.32))), M_('MULTIPLY', M_('SUBTRACT', 1.0, rib), b.mixf(thin, 0.012, 0.045)))
    b.out(b.principled(base=b.mixc(keep, tile, snow), rough=b.mixf(keep, 0.7, 0.9), normal=b.bump(h, 0.9, 1.0)))
    return m


def m_window_office(name):
    """Their windows: four leaves of lattice and paper to a bay and a transom over them; a door has closed panels below.  A lamp behind some (Col.r)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    M_ = b.math
    lit, c, x, y = _town_lit(b)
    leaf = M_('MULTIPLY', x, 4.0)
    f = M_('FRACT', leaf)
    edge = M_('MINIMUM', f, M_('SUBTRACT', 1.0, f))                                            # (a leaf is some 75 cm broad)
    paper = b.maprange(edge, 0.085, 0.115, 0.0, 1.0)
    high = M_('MAXIMUM', M_('MULTIPLY', b.maprange(y, 0.05, 0.075, 0.0, 1.0), b.maprange(y, 0.72, 0.745, 1.0, 0.0)), M_('MULTIPLY', b.maprange(y, 0.8, 0.825, 0.0, 1.0), b.maprange(y, 0.94, 0.965, 1.0, 0.0)))
    bars = M_('MAXIMUM', *(b.maprange(M_('ABSOLUTE', M_('SUBTRACT', M_('FRACT', M_('MULTIPLY', q, k_)), 0.5)), 0.32, 0.4, 0.0, 0.55) for q, k_ in ((leaf, 5.0), (y, 13.0))))
    own = b.white(b.comb(M_('FLOOR', leaf), M_('MULTIPLY', c[0], 91.0), M_('FLOOR', M_('MULTIPLY', y, 1.3))))
    p = M_('MULTIPLY', M_('MULTIPLY', paper, high), M_('MULTIPLY', M_('SUBTRACT', 1.0, bars), b.maprange(own, 0.0, 1.0, 0.62, 1.1)))
    # the lamp stands low and to one side, and the leaves pale away from it
    du, dv = M_('SUBTRACT', x, b.maprange(c[2], 0, 1, 0.2, 0.8)), M_('SUBTRACT', y, 0.3)
    glow = M_('MULTIPLY_ADD', M_('EXPONENT', M_('MULTIPLY', M_('ADD', M_('MULTIPLY', M_('MULTIPLY', du, du), 6.0), M_('MULTIPLY', M_('MULTIPLY', dv, dv), 3.2)), -1.0)), 0.9, 0.12)
    s = M_('MULTIPLY', lit, M_('MULTIPLY', M_('MULTIPLY', glow, p), 1.05))
    base = b.mixc(p, (0.055, 0.02, 0.014), (0.16, 0.145, 0.115))
    b.out(b.principled(base=base, rough=0.75, emit=(1.0, 0.5, 0.2), emit_s=s))
    m.cycles.emission_sampling = 'NONE'
    return m


for _f in (m_wall_office, m_ridge_office, m_cope_office, m_tile_office, m_window_office):
    setattr(mats, _f.__name__, _f)


def _tint(mb, k0, col):
    """Give everything added since chunk k0 one vertex colour."""
    for i in range(k0, len(mb.V)):
        mb.C[i] = np.tile(np.asarray(col, np.float32), (len(mb.L[i]), 1))
    mb.has_col = True


def _split(r, x0, y0, x1, y1, area, lanes=None):
    """Cut a block into yards, the way they were granted: unevenly.  The lanes left between them are
    added to `lanes`."""
    w, h = x1 - x0, y1 - y0
    if w * h < area * r.uniform(0.6, 1.9) and max(w, h) < 2.6 * min(w, h) or min(w, h) < 34:
        return [(x0, y0, x1, y1)]
    q, g = r.uniform(0.34, 0.66), float(r.choice([0.4, 5.0, 7.0], p=[0.3, 0.4, 0.3])) / 2
    if w > h * r.uniform(0.8, 1.2):
        m = x0 + w * q
        if lanes is not None and g > 1:
            lanes.append((m, y0 - 3, m, y1 + 3, g * 0.55))
        return _split(r, x0, y0, m - g, y1, area, lanes) + _split(r, m + g, y0, x1, y1, area, lanes)
    m = y0 + h * q
    if lanes is not None and g > 1:
        lanes.append((x0 - 3, m, x1 + 3, m, g * 0.55))
    return _split(r, x0, y0, x1, m - g, area, lanes) + _split(r, x0, m + g, x1, y1, area, lanes)


def _yard_plan(mb, r, W, D, kind, green, bare):
    """What stands in one of the Imperial City's yards.  Local plan as in compound_mb."""
    def add(cx, cy, w, d, h, rz=0.0, lit=0.0, glaze=0.0, **kw):
        k0 = len(mb.V)
        house(mb, cx, cy, w, d, h, rz, rise=d * r.uniform(0.24, 0.32), **kw)
        _tint(mb, k0, (r.random() if not lit else lit, glaze, 0, 1))
    lit = 0.5 if r.random() < 0.2 else 0.04
    k0 = len(mb.V)
    _yard(mb, W, D, 0.8, r.uniform(2.8, 3.8))
    _tint(mb, k0, (0.5, 0, 0, 1))
    gx = r.uniform(-0.3, 0.3) * W if r.random() < 0.4 else 0.0
    add(gx, -D / 2 + 1.6, r.uniform(5, 9), 4.8, 3.9, win=False)
    if r.random() < 0.5:
        k0 = len(mb.V)
        gate_lanterns(mb, gx, -D / 2 - 0.6, 0.0, z=3.0, sep=2.6)
        _tint(mb, k0, (r.uniform(0.4, 1.0), 0, 0, 1))
    if kind == 'stores':                                     # long ranges, one behind another or side by side
        gl = 0.8 if r.random() < 0.25 else 0.0
        if W > D * r.uniform(0.7, 1.3):
            y = -D / 2 + 13.0
            while y < D / 2 - 6:
                L = (W - 5.0) * r.uniform(0.6, 1.0)
                add(r.uniform(-0.5, 0.5) * (W - 5 - L), y + 3.5, L, r.uniform(6.2, 7.8), r.uniform(3.9, 4.8), math.pi * float(r.random() < 0.3), glaze=gl)
                y += r.uniform(12.0, 19.0)
        else:
            x = -W / 2 + 6.0
            while x < W / 2 - 4:
                L = (D - 13.0) * r.uniform(0.55, 1.0)
                add(x, D / 2 - 2.5 - L / 2 - r.uniform(0, 0.5) * (D - 13 - L), L, r.uniform(6.2, 7.6), r.uniform(3.9, 4.8), -math.pi / 2 * r.choice([-1, 1]), glaze=gl)
                x += r.uniform(12.0, 17.0)
    elif kind == 'office':                                   # courts on an axis with side ranges
        y = -D / 2 + 6.0
        while D / 2 - y > 17.0:
            step = min(D / 2 - y, r.uniform(20.0, 32.0))
            last = D / 2 - y - step < 17.0
            step = D / 2 - y if last else step
            w = min(W - 6.0, r.choice([15.0, 19.0, 24.0]))
            d = r.uniform(7.0, 10.0)
            add(gx * 0.6, y + step - d / 2 - 1.0, w, d, r.uniform(4.0, 4.9), lit=lit)
            for sx in (-1, 1):
                L = (step - d - 5.0) * r.uniform(0.6, 0.95)
                if L > 6 and r.random() < 0.85:
                    add(sx * (W / 2 - 4.0), y + (step - d) / 2, L, r.uniform(4.8, 5.8), 3.5, -sx * math.pi / 2, lit=lit * float(r.random() < 0.5))
            y += step
    elif kind == 'works':                                    # sheds round the walls, heaps in the middle
        for sx in (-1, 1):
            L = (D - 12.0) * r.uniform(0.4, 0.95)
            add(sx * (W / 2 - 4.2), r.uniform(-0.2, 0.2) * (D - 8 - L), L, 5.6, 3.3, -sx * math.pi / 2, win=r.random() < 0.6)
        add(r.uniform(-0.1, 0.1) * W, D / 2 - 5.2, (W - 16) * r.uniform(0.6, 1.0), 6.6, 3.8, lit=lit)
        k0 = len(mb.V)
        for _ in range(int(r.integers(3, 10))):
            x, y = r.uniform(-0.28, 0.28) * W, r.uniform(-0.32, 0.25) * D
            L, w, h = r.uniform(2.5, 8.0), r.uniform(1.6, 3.2), r.uniform(1.0, 2.6)
            M = T(x, y, 0.0, r.choice([0.0, math.pi / 2]) + r.normal(0, 0.05))
            boxz(mb, -L / 2, -w / 2, 0, L / 2, w / 2, h, mat=S_WOOD, M=M)
            boxz(mb, -L / 2 - 0.05, -w / 2 - 0.05, h, L / 2 + 0.05, w / 2 + 0.05, h + 0.2, mat=S_PAVE, M=M)
        _tint(mb, k0, (0.5, 0, 0, 1))
    elif kind == 'temple':
        gl = 1.0 if r.random() < 0.6 else 0.0
        y1 = D / 2 - 7.0
        add(0, y1, min(W - 6, 23.0), 9.5, 4.8, glaze=gl)
        if D > 58:
            add(0, y1 - r.uniform(23, 30), min(W - 12, 20.0), 12.0, 5.6, glaze=gl, lit=0.5, ov=1.2)
        for sx in (-1, 1):
            add(sx * (W / 2 - 4.0), -D * 0.1, D * 0.34, 5.2, 3.5, -sx * math.pi / 2)
        for _ in range(int(r.integers(4, 11))):
            green.append((r.uniform(-0.36, 0.36) * W, r.uniform(-0.42, 0.05) * D))
    elif kind == 'houses':                                   # let out in lodgings
        x = -W / 2 + 1.0
        while x < W / 2 - 14:
            w = min(r.uniform(15, 25), W / 2 - 1.0 - x)
            y = -D / 2 + 8.0
            while y < D / 2 - 14:
                d = min(r.uniform(20, 30), D / 2 - 1.0 - y)
                add(x + w / 2, y + d - 3.8, w - 2.5, 6.2, r.uniform(3.2, 3.8), lit=lit * float(r.random() < 0.5))
                if r.random() < 0.8:
                    add(x + w - 3.2, y + d * 0.42, d * r.uniform(0.35, 0.5), 4.6, 3.1, -math.pi / 2)
                if r.random() < 0.5:
                    add(x + 3.2, y + d * 0.42, d * r.uniform(0.3, 0.5), 4.6, 3.1, math.pi / 2)
                y += d + r.uniform(0, 2)
            x += w
    else:                                                    # an orchard or garden, a room or two in it
        add(r.uniform(-0.25, 0.25) * W, D / 2 - 5.0, 13.0, 6.4, 3.7)
        for _ in range(int(W * D / 190)):
            (green if r.random() < 0.18 else bare).append((r.uniform(-0.45, 0.45) * W, r.uniform(-0.42, 0.3) * D))
    if kind in ('office', 'houses', 'stores'):
        for _ in range(int(r.integers(0, 4))):
            bare.append((r.uniform(-0.4, 0.4) * W, r.uniform(-0.35, 0.4) * D))


def imperial_city(C, zones, lakes):
    """Within the Imperial City wall, round the moat: the storehouses, workshops, stables, offices and
    temples of the twenty-four directorates, in big walled yards of every size, with orchards between."""
    from .xiyuan import shore_gap
    r = rng(1420)
    I = IMPERIAL
    mb = MB()
    green, bare, lanes, smoke = [], [], [], []
    n = 0
    X0, X1 = I['x0'] + 8, I['x1'] - 8
    # four bands, each with its own streets: south of the moat, beside the palace, beside the hill, and
    # north of it either side of the street to the 北安門: ([(y, width)], [(x, width)])
    bands = [([(I['y0'] + 8, 0.0), (-955, 8.0), (-790, 9.0), (-577, 9.0)], [(X0, 0.0), (-1246, 9.0), (-640, 0.0), (-405, 8.0), (0, 0.0), (405, 8.0), (628, 9.0), (X1, 0.0)]),
             ([(-577, 9.0), (-335, 14.0), (-60, 8.0), (180, 9.0), (420, 13.0), (577, 9.0)], [(X0, 0.0), (-1262, 9.0), (-1050, 7.0), (-524, 7.0), (-474, 9.0), (0, 0.0), (474, 9.0), (655, 9.0), (X1, 0.0)]),
             ([(577, 9.0), (770, 8.0), (975, 9.0), (1175, 9.0)], [(X0, 0.0), (-1270, 9.0), (-1062, 7.0), (-381, 0.0), (-330, 9.0), (0, 0.0), (330, 9.0), (520, 8.0), (690, 9.0), (X1, 0.0)]),
             ([(1175, 9.0), (1340, 8.0), (1490, 9.0), (1660, 8.0), (I['y1'] - 8, 0.0)], [(X0, 0.0), (-1262, 9.0), (-1055, 7.0), (-780, 8.0), (-560, 8.0), (-381, 9.0), (-185, 8.0), (0, 22.0), (190, 8.0), (400, 9.0),
                                                                                         (640, 8.0), (X1, 0.0)])]
    for ys, xs in bands:
        lanes += [(xs[0][0], y, xs[-1][0], y, w * 0.28) for (y, w) in ys if w > 0]
        lanes += [(x, ys[0][0], x, ys[-1][0], w * 0.28) for (x, w) in xs if w > 0]
        for (xa, wa), (xb, wb) in zip(xs[:-1], xs[1:]):
            for (ya, va), (yb, vb) in zip(ys[:-1], ys[1:]):
                for (x0, y0, x1, y1) in _split(r, xa + wa / 2, ya + va / 2, xb - wb / 2, yb - vb / 2, 3900, lanes):
                    W, D = x1 - x0, y1 - y0
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    pts = [(cx, cy)] + [(cx + a * W / 2, cy + b * D / 2) for a in (-1, 0, 1) for b in (-1, 0, 1)]
                    if any(_in_zones(px, py, zones) for (px, py) in pts):
                        continue
                    if cx < -300 and min(shore_gap(px, py, lakes) for (px, py) in pts) < 34:
                        # the park's own ground, along the water: trees
                        for _ in range(int(W * D / 230)):
                            q = (r.uniform(x0, x1), r.uniform(y0, y1))
                            if shore_gap(*q, lakes) > 8:
                                (green if r.random() < 0.5 else bare).append((*q, 0.0))
                        continue
                    if W < 18 or D < 24:
                        continue
                    kind = str(r.choice(['stores', 'office', 'works', 'temple', 'houses', 'garden'], p=[0.26, 0.24, 0.14, 0.07, 0.18, 0.11]))
                    sub, g_, b_ = MB(), [], []
                    _yard_plan(sub, r, W - 0.8, D - 0.8, kind, g_, b_)
                    yaw = math.pi if r.random() < 0.18 else 0.0
                    mb.extend(sub, T(cx, cy, 0.0, yaw))
                    sg = -1.0 if yaw else 1.0
                    green += [(cx + sg * x, cy + sg * y, 0.0) for (x, y) in g_]
                    bare += [(cx + sg * x, cy + sg * y, 0.0) for (x, y) in b_]
                    if kind in ('houses', 'works', 'office') and r.random() < 0.3:
                        smoke.append((cx + r.uniform(-0.3, 0.3) * W, cy + r.uniform(0.1, 0.35) * D, 5.6))
                    n += 1
    mb.obj('Imperial_yards', [mats.mat(m) for m in ('house_wall', 'tile_town', 'ridge_gray', 'window_town', 'wood_dark', 'pave', 'lantern_town', 'pool_town')], C)
    worn_ways(C, 'Imperial_lanes', lanes, zones, lakes)
    print(f'[imperial city] yards {n}, trees {len(green)} + {len(bare)}')
    return dict(green=np.array(green).reshape(-1, 3), bare=np.array(bare).reshape(-1, 3), smoke=smoke)
