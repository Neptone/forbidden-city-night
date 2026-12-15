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
    col = b.ramp(rnd, [(0.0, (0.30, 0.035, 0.03)), (0.45, (0.05, 0.075, 0.16)), (0.78, (0.04, 0.10, 0.06)),
                       (0.93, (0.025, 0.025, 0.03))])
    n = b.noise(b.coord('Object'), 9.0, 3, 0.5)
    col = b.mixc(b.math('MULTIPLY', n, 0.35), col, (0.0, 0.0, 0.0))
    p = b.principled(base=col, rough=0.55)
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
    b.out(b.principled(base=(0.03, 0.032, 0.045), rough=0.6))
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


def _body(mb, h=1.0, waist=0.2, hem=0.31):
    s = h
    prof = [(0.0, 0.0), (hem, 0.0), (hem - 0.01, 0.15), (hem - 0.05, 0.6), (waist, 0.98), (waist + 0.01, 1.22),
            (waist + 0.025, 1.34), (0.17, 1.42), (0.07, 1.47), (0.0, 1.475)]
    lathe(mb, [(r * s, z * s) for r, z in prof], n=12, mat=S_ROBE, M=SQ)
    cyl(mb, (0, 0, 1.44 * s), 0.05 * s, 0.09 * s, n=8, mat=S_SKIN)
    lathe(mb, [(0.0, 1.5), (0.07, 1.51), (0.1, 1.56), (0.1, 1.62), (0.085, 1.68), (0.05, 1.71), (0.0, 1.72)],
          n=10, mat=S_SKIN)


def _sleeves(mb, clasp=True):
    """Wide Ming sleeves; hands clasped in front of the chest (holding a 笏) or hanging."""
    prof = [(0.075 * math.cos(a), 0.075 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    for sx in (-1, 1):
        if clasp:
            path = np.array([(sx * 0.21, 0.0, 1.36), (sx * 0.27, -0.04, 1.16), (sx * 0.17, -0.2, 1.06), (sx * 0.05, -0.24, 1.07)])
        else:
            path = np.array([(sx * 0.21, 0.0, 1.36), (sx * 0.28, -0.02, 1.12), (sx * 0.27, -0.06, 0.86)])
        sweep(mb, prof, path, up=(0, 0, 1), mat=S_ROBE, caps=True, smooth=True)


def _wusha(mb):
    """乌纱帽: low front crown, raised round back crown, two oval wings (展角) at the sides."""
    lathe(mb, [(0.0, 1.66), (0.105, 1.66), (0.11, 1.71), (0.1, 1.74), (0.0, 1.745)], n=10, mat=S_HAT)
    lathe(mb, [(0.0, 1.70), (0.085, 1.70), (0.09, 1.79), (0.07, 1.82), (0.0, 1.83)], n=10, mat=S_HAT,
          M=Matrix.Translation((0, 0.05, 0)))
    for sx in (-1, 1):
        box(mb, (sx * 0.21, 0.07, 1.76), (0.2, 0.012, 0.06), mat=S_HAT)


def proto_official():
    mb = MB()
    _body(mb)
    _sleeves(mb, True)
    _wusha(mb)
    box(mb, (0, -0.158, 1.2), (0.22, 0.012, 0.22), mat=S_GOLD)            # 补子 rank badge
    box(mb, (0, -0.30, 1.25), (0.065, 0.014, 0.34), mat=S_WOOD,
        M=Matrix.Translation((0, -0.30, 1.1)) @ Matrix.Rotation(0.35, 4, 'X') @ Matrix.Translation((0, 0.30, -1.1)))  # 笏
    lathe(mb, [(0.0, 0.96), (0.225, 0.96), (0.225, 1.0), (0.0, 1.0)], n=12, mat=S_GOLD, M=SQ)  # 革帶
    return mb.obj('proto_official', _mats('robe'), proto_coll())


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


def mesh_bearer():
    """Eunuch in a dark robe and round cap holding a pole lantern forward (mesh for real objects)."""
    mb = MB()
    _body(mb, 1.0, waist=0.19, hem=0.29)
    prof = [(0.07 * math.cos(a), 0.07 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    sweep(mb, prof, np.array([(0.21, 0.0, 1.36), (0.25, -0.12, 1.16), (0.12, -0.28, 1.1)]), mat=S_ROBE, caps=True, smooth=True)
    sweep(mb, prof, np.array([(-0.21, 0.0, 1.36), (-0.24, -0.1, 1.14), (-0.06, -0.3, 1.12)]), mat=S_ROBE, caps=True, smooth=True)
    lathe(mb, [(0.0, 1.66), (0.11, 1.66), (0.115, 1.74), (0.08, 1.8), (0.0, 1.81)], n=10, mat=S_HAT)
    pole = np.array([(0.06, -0.3, 1.1), (0.06, -0.62, 1.62), (0.06, -0.95, 1.92)])
    sweep(mb, [(0.012 * math.cos(a), 0.012 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5)[:-1]], pole, mat=S_WOOD, caps=True)
    # lantern hanging from the pole tip
    cyl(mb, (0.06, -0.95, 1.6), 0.005, 0.32, n=4, mat=S_WOOD)
    lathe(mb, [(0.0, -0.17), (0.07, -0.16), (0.13, -0.08), (0.145, 0.0), (0.13, 0.08), (0.07, 0.16), (0.0, 0.17)],
          n=10, c=(0.06, -0.95, 1.42), mat=S_LAN)
    return mb.obj('proto_bearer', [mats.mat('robe_dark'), mats.mat('skin'), mats.mat('hat_black'), mats.mat('gold'),
                                   mats.mat('wood_dark'), mats.mat('lantern_silk')], proto_coll())


LANTERN_OFFSET = (0.06, -0.95, 1.42)


# ─────────────────────────────────────────────────────────── placement
def _face(P, target):
    """Yaw so the figure's front (-y) faces target."""
    d = np.asarray(target, float)[None, :2] - np.asarray(P, float)[:, :2]
    return np.arctan2(d[:, 1], d[:, 0]) + math.pi / 2


def crowd(C, name, P, target, seed):
    r = rng(seed)
    P = np.asarray(P, float)
    yaw = _face(P, target) + r.normal(0, 0.18, len(P))
    pc = r.choice([0.1, 0.1, 0.55, 0.55, 0.55, 0.85, 0.85], len(P)) + r.uniform(-0.05, 0.05, len(P))
    instance(name, proto_official(), P, quat_z(yaw), r.uniform(0.95, 1.05, len(P)), C, attrs={'pcol': pc})


def guards(C, name, P, yaw):
    P = np.asarray(P, float)
    instance(name, proto_guard(), P, quat_z(np.asarray(yaw, float)), None, C, attrs={'pcol': np.full(len(P), 0.05)})


def block(x0, x1, y0, y1, dx, dy, r, jitter=0.35, keep=1.0):
    pts = []
    for x in np.arange(x0, x1 + 1e-6, dx):
        for y in np.arange(y0, y1 + 1e-6, dy):
            if r.random() < keep:
                pts.append((x + r.normal(0, jitter), y + r.normal(0, jitter), 0.0))
    return pts


def procession(C, L, name, start, heading, n, frames, speed=1.05, spacing=3.2, files=(-1.6, 1.6), z=0.0, power=14.0, seed=0):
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
            p0 = np.array(start, float) + d * (-i * spacing + r.normal(0, 0.25)) + side * (fx + r.normal(0, 0.08))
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
    procession(C, L, 'Bearers_qianbu', (0, Y['daming'] + 225, 0.0), 0.0, 8, (1, 4500), speed=1.0, seed=3)
    procession(C, L, 'Bearers_qianqing', (0, Y['qianqing_men'] + 16, 0.0), 0.0, 4, (3217, 4500), speed=0.9,
               files=(-1.4, 1.4), z=1.5, seed=4)
    print(f'[people] officials {len(P)}, guards {len(G)}')
    return C
