"""People for scale and life on the Lantern Festival night of 1644 (崇禎十七年正月):
officials in 常服 (round-collar robe, 乌纱帽 with side wings, 补子 rank badge, holding a 笏)
watching the 鳌山, 大漢將軍 guards with halberds at the gate openings, and eunuchs
carrying lanterns on poles walking along the imperial way.

Figures are low-poly (~400 verts) prototypes, front = local -y.  Crowds are instanced
with a per-figure 'pcol' attribute that picks the robe colour by rank (緋 red for the
upper ranks, 青 blue for the middle, 綠 green for the lower); the processions are real
objects with keyframed walks and a point light in each lantern."""
import math
import numpy as np
import bpy
from mathutils import Matrix
from .core import MB, lathe, sweep, box, cyl, coll, instance, quat_z, proto_coll, rng
from . import mats
from .mats import NB, new_mat

S_ROBE, S_SKIN, S_HAT, S_GOLD, S_WOOD, S_LAN = range(6)


# ─────────────────────────────────────────────────────────── materials
def m_robe(name):
    """Silk robe: colour by instancer 'pcol' (rank colours), faint woven sheen."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.attr('pcol', 'INSTANCER', 'Fac')
    col = b.ramp(rnd, [(0.0, (0.46, 0.045, 0.035)), (0.3, (0.40, 0.05, 0.04)), (0.45, (0.065, 0.11, 0.27)),
                       (0.7, (0.06, 0.12, 0.25)), (0.78, (0.06, 0.17, 0.085)), (0.9, (0.05, 0.15, 0.08)),
                       (0.93, (0.03, 0.03, 0.036))])
    n = b.noise(b.coord('Object'), 9.0, 3, 0.5)
    col = b.mixc(b.math('MULTIPLY', n, 0.18), col, (0.0, 0.0, 0.0))
    p = b.principled(base=col, rough=0.5)
    try:
        p.inputs['Sheen Weight'].default_value = 0.6
        p.inputs['Sheen Roughness'].default_value = 0.35
    except KeyError:
        pass
    b.out(p)
    return m


def m_robe_dark(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    # 內使 曳撒 in deep indigo silk: dark, but with a sheen that picks up the lantern above
    n = b.noise(b.coord('Object'), 7.0, 3, 0.5)
    p = b.principled(base=b.mixc(n, (0.035, 0.045, 0.10), (0.06, 0.07, 0.15)), rough=0.5)
    try:
        p.inputs['Sheen Weight'].default_value = 0.7
        p.inputs['Sheen Roughness'].default_value = 0.3
    except KeyError:
        pass
    b.out(p)
    return m


def m_skin(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.42, 0.25, 0.16), rough=0.55))
    return m


def m_hat_black(name):
    """乌纱 black gauze lacquer: dark with a soft sheen that catches lantern light."""
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.012, 0.012, 0.014), rough=0.32))
    return m


def m_armor(name):
    """Gilt lamellar armour of the 大漢將軍 (dulled gold)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.coord('Object'), 30.0, 3, 0.6)
    b.out(b.principled(base=b.mixc(n, (0.55, 0.36, 0.12), (0.30, 0.18, 0.06)), metal=1.0, rough=0.4))
    return m


for _f in (m_robe, m_robe_dark, m_skin, m_hat_black, m_armor):
    setattr(mats, _f.__name__, _f)


def _mats(robe='robe'):
    return [mats.mat(robe), mats.mat('skin'), mats.mat('hat_black'), mats.mat('gold'), mats.mat('wood_dark'), mats.mat('lantern_silk')]


SQ = Matrix.Diagonal((1.0, 0.74, 1.0, 1.0))      # flatten lathe bodies front-to-back


def _body(mb, h=1.0, waist=0.2, hem=0.27):
    """Long robe hanging from the shoulders: the shoulders (not the hem) are the widest part, so
    the figure reads as a person in a gown rather than a chess pawn.  Boots peep out at the hem."""
    s = h
    sh = waist + 0.04
    prof = [(0.0, 0.03), (hem, 0.03), (hem - 0.005, 0.12), (hem - 0.025, 0.45), (waist + 0.02, 0.8), (waist, 1.0),
            (waist + 0.015, 1.18), (sh, 1.3), (sh - 0.012, 1.36), (sh - 0.05, 1.41), (0.12, 1.445), (0.07, 1.47), (0.0, 1.475)]
    lathe(mb, [(r * s, z * s) for r, z in prof], n=14, mat=S_ROBE, M=SQ)
    for sx in (-1, 1):                                                   # black boots under the hem
        _blob(mb, (sx * 0.09 * s, -0.1 * s, 0.035 * s), (0.055 * s, 0.13 * s, 0.045 * s), S_HAT)
    cyl(mb, (0, 0, 1.44 * s), 0.05 * s, 0.09 * s, n=8, mat=S_SKIN)
    lathe(mb, [(0.0, 1.5), (0.07, 1.51), (0.1, 1.56), (0.1, 1.62), (0.085, 1.68), (0.05, 1.71), (0.0, 1.72)],
          n=10, mat=S_SKIN)


def _sleeves(mb, clasp=True):
    """Wide Ming sleeves (琵琶袖): the arm tube plus the big sleeve bag that hangs below it.
    clasp: hands joined in front of the chest; otherwise arms hanging at the sides."""
    prof = [(0.08 * math.cos(a), 0.08 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    bag = [(0.0, 0.0), (0.06, 0.02), (0.105, 0.1), (0.11, 0.22), (0.085, 0.31), (0.0, 0.33)]
    for sx in (-1, 1):
        if clasp:
            path = np.array([(sx * 0.21, 0.0, 1.36), (sx * 0.27, -0.04, 1.16), (sx * 0.17, -0.2, 1.06), (sx * 0.05, -0.24, 1.07)])
            M = Matrix.Translation((sx * 0.17, -0.15, 0.76)) @ Matrix.Rotation(sx * 0.12, 4, 'Y') @ Matrix.Diagonal((0.85, 1.35, 1.0, 1.0))
        else:
            path = np.array([(sx * 0.21, 0.0, 1.36), (sx * 0.28, -0.02, 1.12), (sx * 0.27, -0.06, 0.86)])
            M = Matrix.Translation((sx * 0.29, -0.05, 0.56)) @ Matrix.Diagonal((0.75, 1.3, 1.0, 1.0))
        sweep(mb, prof, path, up=(0, 0, 1), mat=S_ROBE, caps=True, smooth=True)
        lathe(mb, bag, n=10, mat=S_ROBE, M=M)


def _blob(mb, c, r, mat, n=8):
    prof = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 6)]
    lathe(mb, prof, n=n, mat=mat, M=Matrix.Translation(c) @ Matrix.Diagonal((r[0], r[1], r[2], 1.0)))


def _wusha(mb):
    """乌纱帽: low front crown, raised round back crown, and two short oval wings (展角) set on
    the back of the cap, tilted a little upward (Ming 常服 form, not the long Song 直脚)."""
    lathe(mb, [(0.0, 1.66), (0.105, 1.66), (0.11, 1.71), (0.1, 1.74), (0.0, 1.745)], n=10, mat=S_HAT)
    lathe(mb, [(0.0, 1.70), (0.085, 1.70), (0.09, 1.79), (0.07, 1.82), (0.0, 1.83)], n=10, mat=S_HAT,
          M=Matrix.Translation((0, 0.05, 0)))
    for sx in (-1, 1):
        M = Matrix.Translation((sx * 0.2, 0.1, 1.775)) @ Matrix.Rotation(sx * 0.18, 4, 'Y') @ Matrix.Diagonal((0.095, 0.012, 0.055, 1.0))
        lathe(mb, [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 6)], n=10, mat=S_HAT,
              M=M @ Matrix.Rotation(math.pi / 2, 4, 'X'))


_PROTOS = {}


def proto_official(variant=0):
    """Official in 常服.  variant 0: holding the 笏 tablet before the chest; 1: hands joined in
    the sleeves, head a little bowed; 2: arms hanging at the sides."""
    key = ('official', variant)
    if key in _PROTOS:
        return _PROTOS[key]
    mb = MB()
    _body(mb)
    _sleeves(mb, variant not in (2,))
    _wusha(mb)
    box(mb, (0, -0.158, 1.2), (0.22, 0.012, 0.22), mat=S_GOLD)            # 补子 rank badge
    if variant == 0:
        box(mb, (0, -0.30, 1.25), (0.065, 0.014, 0.34), mat=S_WOOD,
            M=Matrix.Translation((0, -0.30, 1.1)) @ Matrix.Rotation(0.35, 4, 'X') @ Matrix.Translation((0, 0.30, -1.1)))  # 笏
    lathe(mb, [(0.0, 0.96), (0.225, 0.96), (0.225, 1.0), (0.0, 1.0)], n=12, mat=S_GOLD, M=SQ)  # 革帶
    ob = mb.obj(f'proto_official_{variant}', _mats('robe'), proto_coll())
    if variant in (1, 3):                  # bow (1) or raise (3) the head and hat about the neck
        me = ob.data
        co = np.zeros(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        top = co[:, 2] > 1.46
        a = 0.22 if variant == 1 else -0.32
        y, z = co[top, 1], co[top, 2] - 1.44
        co[top, 1] = y * math.cos(a) - z * math.sin(a)
        co[top, 2] = y * math.sin(a) + z * math.cos(a) + 1.44
        me.vertices.foreach_set('co', co.ravel())
        me.update()
    _PROTOS[key] = ob
    return ob


def proto_eunuch():
    """Palace eunuch (内使) in a plain dark robe and the rounded 内使帽 cap, hands in sleeves."""
    if 'eunuch' in _PROTOS:
        return _PROTOS['eunuch']
    mb = MB()
    _body(mb, 0.97)
    _sleeves(mb, True)
    lathe(mb, [(0.0, 1.62), (0.108, 1.62), (0.112, 1.68), (0.105, 1.75), (0.08, 1.8), (0.0, 1.82)], n=12, mat=S_HAT)
    box(mb, (0, 0.1, 1.67), (0.16, 0.02, 0.1), mat=S_HAT)                   # back flap
    lathe(mb, [(0.0, 0.95), (0.215, 0.95), (0.215, 0.985), (0.0, 0.985)], n=12, mat=S_WOOD, M=SQ)
    ob = mb.obj('proto_eunuch', _mats('robe'), proto_coll())
    _PROTOS['eunuch'] = ob
    return ob


def proto_guard():
    """大漢將軍: gilt armour over a red robe, peaked helmet with a tassel, halberd (戟)."""
    mb = MB()
    _body(mb, 1.04, waist=0.23, hem=0.3)
    lathe(mb, [(0.0, 0.85), (0.27, 0.85), (0.25, 1.0), (0.27, 1.2), (0.29, 1.38), (0.18, 1.47), (0.0, 1.48)], n=12, mat=S_GOLD, M=SQ)
    _sleeves(mb, False)
    lathe(mb, [(0.0, 1.63), (0.13, 1.63), (0.125, 1.72), (0.09, 1.8), (0.03, 1.86), (0.012, 2.0), (0.0, 2.02)], n=10, mat=S_GOLD)
    lathe(mb, [(0.0, 1.98), (0.035, 2.0), (0.02, 2.1), (0.0, 2.12)], n=6, mat=S_ROBE)
    cyl(mb, (0.33, -0.08, 0.0), 0.02, 2.75, n=6, mat=S_WOOD)
    box(mb, (0.33, -0.08, 2.86), (0.03, 0.03, 0.26), mat=S_GOLD)
    box(mb, (0.33, -0.17, 2.62), (0.015, 0.16, 0.09), mat=S_GOLD)
    box(mb, (0.33, -0.08, 2.48), (0.05, 0.05, 0.07), mat=S_ROBE)
    return mb.obj('proto_guard', _mats('robe'), proto_coll())


LANTERN_OFFSET = (0.04, -1.32, 1.74)


def mesh_bearer():
    """Eunuch lantern bearer (挑燈): dark robe, 内使帽 with a brim and back flap, both hands on a
    bamboo pole raised forward; the gauze lantern hangs from its tip above and ahead of the head,
    so its light falls on the bearer's face and shoulders (mesh for real, animated objects)."""
    mb = MB()
    _body(mb, 1.0, waist=0.19, hem=0.25)
    prof = [(0.07 * math.cos(a), 0.07 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    sweep(mb, prof, np.array([(0.21, 0.0, 1.36), (0.25, -0.12, 1.18), (0.1, -0.3, 1.2)]), mat=S_ROBE, caps=True, smooth=True)
    sweep(mb, prof, np.array([(-0.21, 0.0, 1.36), (-0.2, -0.16, 1.3), (0.02, -0.4, 1.38)]), mat=S_ROBE, caps=True, smooth=True)
    # cap: rounded crown, a narrow brim and the back flap
    lathe(mb, [(0.0, 1.62), (0.112, 1.62), (0.118, 1.69), (0.108, 1.76), (0.08, 1.81), (0.0, 1.83)], n=12, mat=S_HAT)
    lathe(mb, [(0.105, 1.63), (0.15, 1.635), (0.15, 1.655), (0.105, 1.66)], n=12, mat=S_HAT)
    box(mb, (0, 0.11, 1.66), (0.17, 0.02, 0.12), mat=S_HAT)
    # pole: from the low hand, through the high hand, up and forward to the tip
    tip = np.array([0.04, -1.36, 2.2])
    pole = np.array([(0.08, -0.22, 1.05), (0.06, -0.42, 1.32), (0.05, -0.9, 1.88), tuple(tip)])
    sweep(mb, [(0.014 * math.cos(a), 0.014 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5)[:-1]], pole, mat=S_WOOD, caps=True)
    # cord, lantern (ribbed gauze body, lacquered rims) and tassel
    c = np.array(LANTERN_OFFSET)
    cyl(mb, (c[0], c[1], c[2] + 0.2), 0.005, tip[2] - c[2] - 0.2, n=4, mat=S_WOOD)
    lathe(mb, [(0.0, -0.23), (0.1, -0.22), (0.18, -0.13), (0.2, 0.0), (0.18, 0.13), (0.1, 0.22), (0.0, 0.23)],
          n=14, c=tuple(c), mat=S_LAN)
    for dz in (-0.205, 0.195):
        cyl(mb, (c[0], c[1], c[2] + dz), 0.1, 0.03, n=10, mat=S_GOLD)
    cyl(mb, (c[0], c[1], c[2] - 0.5), 0.03, 0.3, n=6, mat=S_ROBE, r2=0.012)
    return mb.obj('proto_bearer', [mats.mat('robe_dark'), mats.mat('skin'), mats.mat('hat_black'), mats.mat('gold'),
                                   mats.mat('wood_dark'), mats.mat('lantern_silk')], proto_coll())




# ─────────────────────────────────────────────────────────── placement
def _tilted(yaw, tx, ty):
    """Quaternions (wxyz): a small lean (tx about x, ty about y) then the yaw about z."""
    def q(ax, ang):
        o = np.zeros((len(ang), 4))
        o[:, 0] = np.cos(ang / 2)
        o[:, ax] = np.sin(ang / 2)
        return o

    def mul(a, b):
        w1, x1, y1, z1 = a.T
        w2, x2, y2, z2 = b.T
        return np.c_[w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    yaw = np.asarray(yaw, float)
    return mul(q(3, yaw), mul(q(1, np.asarray(tx, float)), q(2, np.asarray(ty, float))))


def _face(P, target):
    """Yaw so the figure's front (-y) faces target."""
    d = np.asarray(target, float)[None, :2] - np.asarray(P, float)[:, :2]
    return np.arctan2(d[:, 1], d[:, 0]) + math.pi / 2


def crowd(C, name, P, target, seed, kind='official'):
    """Instanced crowd facing `target`: mixed poses, girth and height, some turned to talk."""
    r = rng(seed)
    P = np.asarray(P, float)
    n = len(P)
    yaw = _face(P, target) + r.normal(0, 0.22, n)
    for i in np.where(r.random(n) < 0.1)[0]:           # pairs talking to a neighbour
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        d[i] = 1e9
        yaw[i] = _face(P[i:i + 1], P[int(np.argmin(d))])[0] + r.normal(0, 0.2)
    g = r.uniform(0.9, 1.12, n)
    S = np.c_[g, g * r.uniform(0.92, 1.08, n), r.uniform(0.9, 1.08, n)]
    Q = _tilted(yaw, r.normal(0, 0.035, n), r.normal(0, 0.03, n))
    if kind == 'eunuch':
        pc = r.choice([0.55, 0.9, 0.95], n) + r.uniform(-0.03, 0.03, n)
        instance(name, proto_eunuch(), P, Q, S, C, attrs={'pcol': pc})
        return
    pc = r.choice([0.1, 0.1, 0.55, 0.55, 0.55, 0.85, 0.85], n) + r.uniform(-0.05, 0.05, n)
    var = r.choice(4, n, p=[0.35, 0.2, 0.15, 0.3])
    for v in range(4):
        sel = var == v
        if sel.any():
            instance(f'{name}_{v}', proto_official(v), P[sel], Q[sel], S[sel], C, attrs={'pcol': pc[sel]})


def guards(C, name, P, yaw):
    P = np.asarray(P, float)
    instance(name, proto_guard(), P, quat_z(np.asarray(yaw, float)), None, C, attrs={'pcol': np.full(len(P), 0.05)})


def block(x0, x1, y0, y1, dx, dy, r, jitter=0.45, keep=1.0):
    """Officials stand in ranks (班) by grade, but loosely: wavy rows, uneven gaps."""
    pts = []
    ph = r.uniform(0, 2 * math.pi)
    for x in np.arange(x0, x1 + 1e-6, dx):
        wob = 0.6 * math.sin(0.35 * x + ph)
        for y in np.arange(y0, y1 + 1e-6, dy):
            if r.random() < keep and math.sin(0.5 * x + 0.8 * y + ph) + r.random() > -0.2:
                pts.append((x + 0.4 * math.sin(0.3 * y + 2 * ph) + r.normal(0, jitter), y + wob + r.normal(0, jitter), 0.0))
    return pts


def procession(C, L, name, start, heading, n, frames, speed=1.05, spacing=3.2, files=(-1.6, 1.6), z=0.0, power=26.0, seed=0):
    """Two files of lantern bearers walking from `start` along `heading` (radians, 0 = +y)
    over the frame range; each lantern carries a small warm point light."""
    from . import dressing
    proto = mesh_bearer()
    r = rng(seed)
    f0, f1 = frames
    d = np.array([-math.sin(heading), math.cos(heading), 0.0])
    side = np.array([d[1], -d[0], 0.0])
    yaw = heading
    out = []
    for i in range(n):
        for fx in files:
            ob = bpy.data.objects.new(f'{name}_{i}_{"L" if fx < 0 else "R"}', proto.data)
            C.objects.link(ob)
            ob.rotation_euler = (0, 0, yaw)
            p0 = np.array(start, float) + d * (-i * spacing + r.normal(0, 0.7)) + side * (fx + r.normal(0, 0.16))
            p0[2] = z
            sp = speed * r.uniform(0.97, 1.03)
            for f in sorted({1, f0, f1}):       # stand still until f0, then walk
                ob.location = tuple(p0 + d * sp * max(f - f0, 0) / 24.0)
                ob.keyframe_insert('location', frame=f)
            if ob.animation_data and ob.animation_data.action:
                for fc in _fcurves(ob.animation_data.action):
                    for k in fc.keyframe_points:
                        k.interpolation = 'LINEAR'
            lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
            lt.energy = power * r.uniform(0.85, 1.15)
            lt.color = dressing.LIGHT_COLORS['red']
            lt.shadow_soft_size = 0.0
            lo = bpy.data.objects.new(ob.name + '_L', lt)
            L.objects.link(lo)
            lo.parent = ob
            lo.location = LANTERN_OFFSET
            lo['base_energy'] = lt.energy
            out.append(ob)
    return out


def _fcurves(action):
    try:
        return list(action.fcurves)
    except AttributeError:
        fcs = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    fcs += list(bag.fcurves)
        return fcs


def populate(root, Y):
    """All people in the scene."""
    C = coll('People', root)
    L = coll('People_lights', root)
    r = rng(1644)
    # 1. officials watching the 鳌山 (0,-628): flanking blocks and a block to the south, axis kept clear
    P = []
    for sx in (-1, 1):
        P += [(sx * x, y, z) for (x, y, z) in block(30, 44, -652, -606, 2.3, 2.1, r, keep=0.8)]    # 朝房 fronts at x ±49
        P += [(sx * x, y, z) for (x, y, z) in block(11.5, 26, -700, -668, 2.2, 2.0, r, keep=0.75)]  # lamp posts at x ±9
    crowd(C, 'Officials_aoshan', P, (0, -628), 11)
    # eunuch attendants tending the 鳌山 lanterns, in loose knots along its foot
    E = []
    for cx_, cy_ in ((-8, -652.5), (7.5, -652), (-17.5, -647.5), (17, -648), (-27, -633), (27, -632), (-26.5, -621), (26.5, -620)):
        for _ in range(r.integers(2, 5)):
            E.append((cx_ + r.normal(0, 1.2), cy_ + r.normal(0, 0.8), 0.0))
    crowd(C, 'Eunuchs_aoshan', E, (0, -628), 12, kind='eunuch')
    # 2. guards flanking the gate openings: 午門 (south face y -506.5), 端門 (-881/-851), 承天門 (-1130)
    G, Gy = [], []
    for (yf, arches, facing) in ((-508.2, [(0, 6.0), (-13, 5.0), (13, 5.0)], math.pi),
                                 (-882.8, [(0, 6.0), (-14, 5.0), (14, 5.0)], math.pi),
                                 (-849.2, [(0, 6.0), (-14, 5.0), (14, 5.0)], 0.0),
                                 (-1131.8, [(0, 6.5), (-14, 5.5), (14, 5.5)], math.pi)):
        for (ax, w) in arches:
            for sx in (-1, 1):
                G.append((ax + sx * (w / 2 + 0.9), yf, 0.0))
                Gy.append(facing + math.pi)
    # 大漢將軍 lining the imperial way before 皇極門 (front face -315.5, stairs to ~ -323)
    way = [(sx * 7.5, y, 0.0) for y in np.arange(-440, -330, 9.0) if not -378 < y < -346 for sx in (-1, 1)]
    G += way
    Gy += [math.pi / 2 if x < 0 else 1.5 * math.pi for (x, _, _) in way]      # facing the imperial way
    guards(C, 'Guards', G, Gy)
    # 3. lantern processions: north along the 千步廊 street (shot S02), and across the
    #    乾清宮 courtyard (shot S09)
    # beside the 御路 (the axial way itself is the emperor's), on its west side
    procession(C, L, 'Bearers_qianbu', (-7.2, Y['daming'] + 150, 0.0), 0.0, 8, (1, 4500), speed=1.0, files=(-1.3, 1.3), power=62.0, seed=3)
    procession(C, L, 'Bearers_qianqing', (0, Y['qianqing_men'] + 16, 0.0), 0.0, 4, (3217, 4500), speed=0.9,
               files=(-1.4, 1.4), z=1.5, power=55.0, seed=4)
    print(f'[people] officials {len(P)}, guards {len(G)}')
    return C
