"""Festival dressing: palace lanterns (宫灯), gauze lanterns (纱灯), lantern poles
(天灯杆), the lantern mountain (鳌山), trees, bronze vats, lions, sundial etc."""
import zlib
import math
import numpy as np
import bpy
from mathutils import Matrix, Vector
from .core import MB, box, boxz, cyl, lathe, sweep, prism, grid, xform, instance, proto_coll, quat_z, T, rng, coll
from . import mats, parts

_protos = {}


def _p(key, fn):
    if key not in _protos:
        _protos[key] = fn()
    return _protos[key]


# ─────────────────────────────────────────────────────────── lanterns
def proto_gongdeng(color='red'):
    """宮燈, the hexagonal palace lantern: painted silk in six rosewood frames with fretwork above and below, a
    flared gilt canopy whose six dragon-headed arms carry long tassels, a moulded foot with a tassel under it.
    Body 0.62 m tall at scale 1, origin at the hook (top), hangs down."""
    def make():
        mb = MB()
        r, n = 0.33, 6
        zt, zb = -0.36, -0.98                                 # head and foot of the silk
        a = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / 6
        C6 = [(math.cos(q), math.sin(q)) for q in a]
        R6 = Matrix.Rotation(math.pi / 6, 4, 'Z')

        def bar(p0, p1, w, h, mat):
            sweep(mb, [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], [p0, p1], mat=mat, caps=True)
        for i in range(n):
            (c0, s0), (c1, s1) = C6[i], C6[(i + 1) % n]
            p0, p1 = (r * 0.965 * c0, r * 0.965 * s0), (r * 0.965 * c1, r * 0.965 * s1)
            u0, u1 = (i % 3) / 3 + 0.004, (i % 3 + 1) / 3 - 0.004
            mb.add([(p0[0], p0[1], zb), (p1[0], p1[1], zb), (p1[0], p1[1], zt), (p0[0], p0[1], zt)], [(0, 1, 2, 3)],
                   UV=[(u0, 0), (u1, 0), (u1, 1), (u0, 1)], mat=0)
            q0, q1 = np.array([r * c0, r * s0]), np.array([r * c1, r * s1])
            for z, h in ((zt + 0.012, 0.034), (zt - 0.085, 0.014), (zb - 0.012, 0.034), (zb + 0.075, 0.014)):      # rails
                bar((*q0, z), (*q1, z), 0.026, h, 3)
            for z0, z1 in ((zt - 0.08, zt), (zb, zb + 0.07)):                       # fretwork: a run of little posts and crosses
                for k in range(1, 6):
                    q = q0 + (q1 - q0) * k / 6
                    bar((*q, z0), (*q, z1), 0.009, 0.009, 1)
                qa, qb = q0 + (q1 - q0) * 0.06, q0 + (q1 - q0) * 0.94
                bar((*qa, (z0 + z1) / 2), (*qb, (z0 + z1) / 2), 0.009, 0.009, 1)
            for e, d in ((q0, q1 - q0), (q1, q0 - q1)):                             # carved spandrels in the upper corners
                g = d / np.linalg.norm(d)
                V = [(*(e + g * x), zt - 0.092 - y) for x, y in ((0.012, 0.0), (0.105, 0.0), (0.085, 0.02), (0.05, 0.026), (0.034, 0.05), (0.012, 0.09))]
                mb.add(V, [tuple(range(6)), tuple(range(5, -1, -1))], mat=1)
            cyl(mb, (r * 1.01 * c0, r * 1.01 * s0, zb - 0.03), 0.017, zt - zb + 0.06, n=8, mat=3)                       # corner post
            for z in (zt - 0.1, zb + 0.09):
                lathe(mb, [(0.017, -0.012), (0.025, 0.0), (0.017, 0.012)], n=8, c=(r * 1.01 * c0, r * 1.01 * s0, z), mat=1)
        # canopy: an eave of gilt leaves, a waist, a bud where the cord is made fast
        lathe(mb, [(r * 1.0, zt + 0.03), (r * 1.17, zt + 0.045), (r * 1.22, zt + 0.07), (r * 1.08, zt + 0.09), (r * 0.74, zt + 0.135), (r * 0.46, zt + 0.2),
                   (r * 0.3, zt + 0.235)], n=6, mat=1, M=R6, smooth=False)
        lathe(mb, [(0.1, zt + 0.23), (0.125, zt + 0.25), (0.085, zt + 0.275), (0.05, zt + 0.285), (0.06, zt + 0.31), (0.03, zt + 0.345), (0.0, zt + 0.36)], n=12, mat=1)
        for i in range(n):
            c0, s0 = C6[i]
            pts = [(rr * c0, rr * s0, zt + z) for rr, z in ((r * 0.98, 0.075), (r * 1.24, 0.07), (r * 1.46, 0.1), (r * 1.56, 0.15))]
            sweep(mb, [(-0.011, -0.013), (0.011, -0.013), (0.011, 0.013), (-0.011, 0.013)], pts, mat=1, caps=True)
            tx, ty = r * 1.58 * c0, r * 1.58 * s0
            lathe(mb, [(0.0, -0.03), (0.022, -0.02), (0.027, 0.0), (0.02, 0.022), (0.0, 0.034)], n=8, c=(tx, ty, zt + 0.155), mat=1)       # the dragon's head
            for k in (-1, 1):
                bar((tx, ty, zt + 0.17), (tx - 0.03 * c0 - k * 0.018 * s0, ty - 0.03 * s0 + k * 0.018 * c0, zt + 0.205), 0.006, 0.006, 1)     # and horns
            # cord, bead, knot, bead, tassel
            zc = zt + 0.13
            cyl(mb, (tx, ty, zc - 0.17), 0.0035, 0.17, n=5, mat=2)
            lathe(mb, [(0.0, -0.016), (0.016, 0.0), (0.0, 0.016)], n=8, c=(tx, ty, zc - 0.1), mat=1)
            box(mb, (0, 0, 0), (0.034, 0.008, 0.034), mat=2, M=T(tx, ty, zc - 0.16, a[i]) @ Matrix.Rotation(math.pi / 4, 4, 'Y'))
            lathe(mb, [(0.0, 0.012), (0.012, 0.004), (0.013, -0.016), (0.009, -0.026), (0.017, -0.06), (0.021, -0.3), (0.0, -0.302)], n=8, c=(tx, ty, zc - 0.19), mat=2)
        # foot
        lathe(mb, [(0.0, zb - 0.02), (r * 1.0, zb - 0.028), (r * 1.15, zb - 0.04), (r * 1.17, zb - 0.062), (r * 0.98, zb - 0.085), (r * 0.66, zb - 0.105),
                   (r * 0.5, zb - 0.14), (0.05, zb - 0.165), (0.0, zb - 0.17)][::-1], n=6, mat=1, M=R6, smooth=False)
        lathe(mb, [(0.0, -0.03), (0.03, 0.0), (0.0, 0.03)], n=10, c=(0, 0, zb - 0.2), mat=1)
        box(mb, (0, 0, 0), (0.06, 0.012, 0.06), mat=2, M=T(0, 0, zb - 0.265) @ Matrix.Rotation(math.pi / 4, 4, 'Y'))
        lathe(mb, [(0.0, 0.02), (0.022, 0.008), (0.024, -0.03), (0.016, -0.045), (0.03, -0.1), (0.037, -0.4), (0.0, -0.403)], n=10, c=(0, 0, zb - 0.32), mat=2)
        cyl(mb, (0, 0, 0.0), 0.008, 1.4, n=5, mat=2)                                   # the line it hangs by
        skin = 'lantern_panel' if color == 'panel' else 'palace_silk'
        return mb.obj('proto_gongdeng_' + color, [mats.mat(skin), mats.mat('lantern_cap'), mats.mat('lantern_tassel'), mats.mat('lantern_wood')], proto_coll())
    return _p(('gongdeng', color), make)


def proto_shadeng(color='red'):
    """Round red gauze lantern (纱灯/红灯笼), ~0.85 m body; origin at hook."""
    def make():
        mb = MB()
        prof = [(0.12, -0.16), (0.28, -0.22), (0.38, -0.33), (0.42, -0.5), (0.38, -0.67), (0.28, -0.78), (0.12, -0.84)]
        lathe(mb, prof, n=20, mat=0)
        # fix UVs: lathe gives (arc-length, profile length); normalise v so the shader's vertical falloff works
        cyl(mb, (0, 0, -0.2), 0.14, 0.06, n=12, mat=1)
        cyl(mb, (0, 0, -0.86), 0.14, 0.06, n=12, mat=1)
        cyl(mb, (0, 0, -0.16), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.3), 0.045, 0.44, n=8, mat=2, r2=0.015)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_shadeng_' + color, [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('shadeng', color), make)


def proto_lotus(color='white'):
    """莲花灯: a lotus lantern - a glowing bowl wrapped in two rings of petals; origin at the hook."""
    def make():
        mb = MB()
        lathe(mb, [(0.0, -0.62), (0.16, -0.6), (0.27, -0.52), (0.33, -0.4), (0.33, -0.3)], n=16, mat=0)
        for ring, (r0, r1, z0, z1, k) in enumerate(((0.2, 0.44, -0.6, -0.28, 8), (0.16, 0.36, -0.5, -0.16, 8))):
            for i in range(k):
                a = 2 * math.pi * (i + 0.5 * ring) / k
                ca, sa = math.cos(a), math.sin(a)
                tx, ty = -sa, ca
                hw = 0.11 if ring == 0 else 0.09
                V = [(r0 * ca - hw * 0.5 * tx, r0 * sa - hw * 0.5 * ty, z0), (r0 * ca + hw * 0.5 * tx, r0 * sa + hw * 0.5 * ty, z0),
                     ((r1 - 0.05) * ca + hw * tx, (r1 - 0.05) * sa + hw * ty, (z0 + z1) / 2),
                     (r1 * ca, r1 * sa, z1),
                     ((r1 - 0.05) * ca - hw * tx, (r1 - 0.05) * sa - hw * ty, (z0 + z1) / 2)]
                mb.add(V, [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0)], UV=[(0.3, 0), (0.7, 0), (1, 0.5), (0.5, 1), (0, 0.5)] * 2, mat=0)
        cyl(mb, (0, 0, -0.32), 0.012, 1.56, n=5, mat=2)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_lotus_' + color, [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('lotus', color), make)


def proto_tong(color='red'):
    """筒灯: tall cylindrical gauze lantern with lacquered end rims and a tassel; origin at the hook."""
    def make():
        mb = MB()
        lathe(mb, [(0.0, -0.18), (0.2, -0.2), (0.22, -0.3), (0.22, -1.0), (0.2, -1.1), (0.0, -1.12)], n=14, mat=0)
        for z in (-0.22, -1.08):
            cyl(mb, (0, 0, z - 0.03), 0.235, 0.06, n=14, mat=1)
        cyl(mb, (0, 0, -0.16), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.62), 0.045, 0.5, n=8, mat=2, r2=0.015)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_tong_' + color, [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('tong', color), make)


def _skin(color):
    return mats.mat({'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color])


def proto_ball(color='red'):
    """绣球灯: a silk ball on gilt meridian ribs with a long tassel; origin at the hook."""
    def make():
        mb = MB()
        prof = [(0.3 * math.sin(t), -0.5 - 0.3 * math.cos(t)) for t in np.linspace(math.pi - 0.18, 0.18, 10)]
        lathe(mb, prof, n=18, mat=0)
        ring = [(0.014 * math.cos(t), 0.014 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 5)[:-1]]
        for i in range(6):
            a = i * math.pi / 3
            arc = np.array([(0.305 * math.sin(t) * math.cos(a), 0.305 * math.sin(t) * math.sin(a), -0.5 - 0.305 * math.cos(t))
                            for t in np.linspace(0.2, math.pi - 0.2, 9)])
            sweep(mb, ring, arc, mat=1)
        cyl(mb, (0, 0, -0.24), 0.09, 0.05, n=12, mat=1)
        cyl(mb, (0, 0, -0.81), 0.09, 0.05, n=12, mat=1)
        cyl(mb, (0, 0, -0.2), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.3), 0.045, 0.46, n=8, mat=2, r2=0.015)
        return mb.obj('proto_ball_' + color, [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('ball', color), make)


def proto_gourd(color='red'):
    """葫芦灯: a gourd-shaped gauze lantern under a gilt stem cap; origin at the hook."""
    def make():
        mb = MB()
        prof = [(0.03, -0.99), (0.14, -0.96), (0.26, -0.88), (0.3, -0.76), (0.27, -0.64), (0.17, -0.54), (0.1, -0.47),
                (0.13, -0.41), (0.155, -0.32), (0.12, -0.23), (0.05, -0.19)]
        lathe(mb, prof, n=16, mat=0)
        cyl(mb, (0, 0, -0.23), 0.06, 0.07, n=10, mat=1)
        cyl(mb, (0, 0, -0.495), 0.11, 0.035, n=12, mat=1)
        cyl(mb, (0, 0, -0.2), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.45), 0.04, 0.46, n=8, mat=2, r2=0.014)
        return mb.obj('proto_gourd_' + color, [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('gourd', color), make)


def proto_fish(color='red'):
    """鱼灯: a carp lantern slung level on its cord - a laterally flattened silk body, forked tail and
    dorsal fin; origin at the hook, head toward +x."""
    def make():
        mb = MB()
        prof = [(0.0, -0.42), (0.05, -0.37), (0.13, -0.24), (0.185, -0.07), (0.2, 0.07), (0.165, 0.2), (0.1, 0.3), (0.03, 0.36), (0.0, 0.37)]
        M = Matrix.Translation((0, 0, -0.45)) @ Matrix.Diagonal((1.0, 0.72, 1.0, 1.0)) @ Matrix.Rotation(math.pi / 2, 4, 'Y')
        lathe(mb, prof, n=14, mat=0, M=M)
        fins = ([(-0.36, -0.45), (-0.7, -0.2), (-0.6, -0.45), (-0.7, -0.72)],         # forked tail
                [(-0.14, -0.28), (0.14, -0.27), (-0.08, -0.13)],                       # dorsal fin
                [(0.06, -0.6), (0.2, -0.62), (0.02, -0.72)])                           # pectoral fin
        for poly in fins:
            V = [(px, 0.0, pz) for px, pz in poly]
            k = len(V)
            UV = [(0.5 + px, pz + 1.0) for px, pz in poly]
            mb.add(V, [tuple(range(k)), tuple(reversed(range(k)))], UV=UV + UV[::-1], mat=0)
        for sy in (-1, 1):
            cyl(mb, (0.24, sy * 0.115, -0.4), 0.035, 0.02, n=8, mat=1, M=None)                # gilt eyes
        cyl(mb, (0, 0, -0.27), 0.012, 1.4, n=5, mat=2)
        cyl(mb, (0, 0, -1.08), 0.035, 0.36, n=8, mat=2, r2=0.012)
        return mb.obj('proto_fish_' + color, [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('fish', color), make)


LANTERN_KINDS = {'gongdeng': proto_gongdeng, 'shadeng': proto_shadeng, 'lotus': proto_lotus, 'tong': proto_tong,
                 'ball': proto_ball, 'gourd': proto_gourd, 'fish': proto_fish}


LIGHT_COLORS = {'red': (1.0, 0.53, 0.145), 'yellow': (1.0, 0.58, 0.26), 'white': (1.0, 0.64, 0.34), 'green': (0.55, 0.9, 0.48), 'panel': (1.0, 0.52, 0.24)}
LIGHT_SCALE = 1.0  # global multiplier (set by build for engine/exposure)


def light_rig(name, P, coll_, color=(1.0, 0.4, 0.18), power=120.0, radius=0.25):
    """Point lights at P via vertex instancing (one light datablock, many instances)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 0 or power <= 0:
        return None
    me = bpy.data.meshes.new(name + '_pts')
    me.vertices.add(len(P))
    me.vertices.foreach_set('co', P.astype(np.float32).ravel())
    par = bpy.data.objects.new(name + '_rig', me)
    coll_.objects.link(par)
    par.instance_type = 'VERTS'
    L = bpy.data.lights.new(name + '_L', 'POINT')
    L.energy = power * LIGHT_SCALE
    L.color = color
    # zero radius: Cycles tests every BSDF ray against all sphere lights (O(n) MIS loop) —
    # with ~1200 lantern lights that tripled render time.  Point lights are not intersectable.
    L.shadow_soft_size = 0.0
    try:
        L.use_soft_falloff = True
    except Exception:
        pass
    lo = bpy.data.objects.new(name + '_L', L)
    coll_.objects.link(lo)
    lo.parent = par
    return par


def only_lights(rig, names):
    """Let a light rig fall only on the named objects (light linking)."""
    if rig is None:
        return
    rx = bpy.data.collections.new(rig.name + '_rx')
    for n in names:
        ob = bpy.data.objects.get(n)
        if ob:
            rx.objects.link(ob)
    for c in rig.children:
        if c.type == 'LIGHT':
            c.light_linking.receiver_collection = rx


def hang(name, P, coll_, kind='gongdeng', color='red', scale=1.0, seed=0, yaw=None, power=None, gain=0.0):
    """Instance hanging lanterns at hook points P (n,3) and light them (gain: extra brightness of
    the silk, for the lantern mountain's crowded, hotter lamps)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 0:
        return None
    r = rng(seed)
    proto = LANTERN_KINDS[kind](color)
    ang = r.uniform(0, math.pi, len(P)) if yaw is None else np.full(len(P), yaw)
    S = np.full(len(P), scale) * r.uniform(0.95, 1.05, len(P))
    ob = instance(name, proto, P, quat_z(ang), S, coll_, attrs={'lan_rnd': r.random(len(P)), 'lan_gain': np.full(len(P), gain)})
    if power is None:
        power = 90.0 * scale ** 2
    centre = P + np.array([0, 0, -0.68 if kind == 'gongdeng' else -0.5]) * scale
    light_rig(name, centre, coll_, LIGHT_COLORS.get(color, (1, 0.4, 0.18)), power, 0.22 * scale)
    return ob


def door_lanterns(name, P, coll_, scale=0.95, drop=1.6, seed=0, power=60.0, color='red'):
    """Palace lanterns hung on a long cord from the crown of a gate passage: P = (x, y, crown z)."""
    P = np.asarray(P, float).reshape(-1, 3)
    mb = MB()
    for (x, y, z) in P:
        cyl(mb, (x, y, z - drop - 0.05), 0.014, drop + 0.05, n=5, mat=0)
        cyl(mb, (x, y, z - 0.05), 0.07, 0.05, n=8, mat=0)
    mb.obj(name + '_cords', [mats.mat('wood_dark')], coll_)
    return hang(name, P - np.array([0, 0, drop + 1.4 * scale]), coll_, 'gongdeng', color, scale, seed, yaw=0.0, power=power)


def proto_lamp_post():
    """Lantern pole (燈杆) of the imperial way: carved stone drum base, red-lacquered pole
    with gilt bands and a lotus-bud finial, and a gilt dragon-head arm (龍頭挑) toward +y
    whose mouth holds the lantern cord at (0, 1.0, 3.38)."""
    def make():
        mb = MB()
        boxz(mb, -0.42, -0.42, 0, 0.42, 0.42, 0.12, mat=1)
        lathe(mb, [(0.0, 0.12), (0.30, 0.12), (0.36, 0.22), (0.37, 0.34), (0.33, 0.46), (0.22, 0.52), (0.0, 0.53)], n=14, mat=1)
        cyl(mb, (0, 0, 0.5), 0.075, 3.4, n=10, mat=0, r2=0.065)
        for zb in (0.62, 3.05, 3.72):
            cyl(mb, (0, 0, zb), 0.085, 0.07, n=10, mat=2)
        lathe(mb, [(0.0, 3.9), (0.07, 3.9), (0.11, 3.98), (0.09, 4.08), (0.04, 4.16), (0.0, 4.2)], n=10, mat=2)
        # 龍頭挑: the arm is the dragon's neck, rising from a gilt cloud on the pole, scaled and crested, and
        # bending over at the end to a head that holds the lantern's cord in its jaws
        t = np.linspace(0, 1, 9)
        arm = [(0.0, 0.03 + 0.72 * q, 3.36 + 0.36 * math.sin(math.pi * (0.12 + 0.62 * q))) for q in t]
        for i in range(len(arm) - 1):
            (x0, y0, z0), (x1, y1, z1) = arm[i], arm[i + 1]
            rr = 0.072 - 0.022 * t[i]
            sweep(mb, [(rr * 0.8 * math.cos(q), rr * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 10, endpoint=False)], [(x0, y0, z0), (x1, y1 + 0.01, z1)], mat=2,
                  caps=False, smooth=True)
            lathe(mb, [(rr * 0.98, -0.012), (rr * 1.12, 0.0), (rr * 0.98, 0.012)], n=10, mat=2,
                  M=Matrix.Translation((x1, y1, z1)) @ Vector((x1 - x0, y1 - y0, z1 - z0)).to_track_quat('Z', 'X').to_matrix().to_4x4())
            mz = rr + 0.045                                                            # a fin of the crest
            mb.add([(-0.008, y0, z0 + rr * 0.9), (0.008, y0, z0 + rr * 0.9), (0.008, y1, z1 + rr * 0.85), (-0.008, y1, z1 + rr * 0.85), (0.0, y0 - 0.01, z0 + mz)],
                   [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], mat=2)
        parts.dragon_head(mb, T(0, 0.79, 3.6) @ Matrix.Rotation(-0.42, 4, 'X') @ Matrix.Scale(0.165, 4), 2, gape=0.3)
        # the clouds it springs from, wrapped round the pole, and a cloud-scroll brace under the neck
        for (x, y, z, w) in ((0.0, 0.05, 3.33, 0.15), (0.085, 0.03, 3.28, 0.1), (-0.085, 0.03, 3.28, 0.1), (0.06, 0.0, 3.4, 0.09), (-0.06, 0.0, 3.4, 0.09),
                             (0.0, -0.075, 3.35, 0.1), (0.045, 0.1, 3.23, 0.075), (-0.045, 0.1, 3.23, 0.075), (0.0, -0.06, 3.26, 0.085)):
            parts._ball(mb, (x, y, z), (w, w, w * 0.62), 2)
        parts._loft(mb, [(0.06, 2.95, 0.026, 0.085), (0.13, 2.99, 0.03, 0.075), (0.2, 3.07, 0.027, 0.085), (0.28, 3.2, 0.024, 0.11), (0.35, 3.36, 0.022, 0.12), (0.41, 3.52, 0.018, 0.09)],
                    2, n=10)
        for (y, z, w) in ((0.17, 2.93, 0.05), (0.3, 3.1, 0.042), (0.1, 3.08, 0.04)):
            parts._ball(mb, (0, y, z), (0.034, w, w), 2, n=10, m=6)
        return mb.obj('proto_lamppost', [mats.mat('verm'), mats.mat('stone_gray'), mats.mat('gold')], proto_coll())
    return _p('lamppost', make)


def lamp_posts(name, P, yaw, coll_, color='red', seed=3, scale=0.72):
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_posts', proto_lamp_post(), P, quat_z(yaw), None, coll_)
    # the lantern's cord (1.4 m x scale above its hook) ends at the arm
    hz = 3.38 - 1.4 * scale
    hooks = P + np.stack([-np.sin(yaw) * 1.0, np.cos(yaw) * 1.0, np.full(len(P), hz)], 1)
    # (a candle's pool on the snow, not a floodlight: brighter, it turned the guards beside it pink)
    return hang(name + '_lan', hooks, coll_, 'gongdeng', color, scale, seed, yaw=yaw, power=42.0)


def proto_pole():
    """天灯杆: tall lantern pole with a small canopy at the top."""
    def make():
        mb = MB()
        boxz(mb, -0.7, -0.7, 0, 0.7, 0.7, 0.15, mat=1)
        lathe(mb, [(0.0, 0.15), (0.5, 0.15), (0.6, 0.35), (0.58, 0.6), (0.4, 0.75), (0.0, 0.76)], n=14, mat=1)
        cyl(mb, (0, 0, 0.7), 0.16, 12.8, n=10, mat=0, r2=0.1)
        # canopy (small roof) at top
        lathe(mb, [(0.9, 12.6), (0.7, 12.9), (0.3, 13.25), (0.05, 13.5)], n=8, mat=2)
        cyl(mb, (0, 0, 13.4), 0.05, 0.6, n=6, mat=3)
        return mb.obj('proto_pole', [mats.mat('verm'), mats.mat('stone_gray'), mats.mat('ridge_y'), mats.mat('gold')], proto_coll())
    return _p('pole', make)


def lantern_poles(name, P, coll_, seed=5):
    P = np.asarray(P, float).reshape(-1, 3)
    instance(name + '_poles', proto_pole(), P, None, None, coll_)
    return hang(name + '_lan', P + np.array([0, 0, 12.5]), coll_, 'shadeng', 'red', 1.5, seed, power=500.0)


def proto_mast(h=11.0):
    """灯杆: a tall timber lantern mast held upright by a pair of clamping stones (夾杆石),
    iron hoops, a crossbar (橫擔) at the top with a gilt finial; lantern strings hang from
    the crossbar ends at (±1.15, 0, h - 0.55)."""
    def make():
        mb = MB()
        boxz(mb, -0.75, -0.62, 0, 0.75, 0.62, 0.14, mat=1)
        for sx in (-1, 1):                                   # the two clamp stones either side of the foot
            x0, x1 = sorted((sx * 0.15, sx * 0.42))
            boxz(mb, x0, -0.36, 0.14, x1, 0.36, 1.35, mat=1)
            boxz(mb, x0 + 0.03, -0.3, 1.35, x1 - 0.03, 0.3, 1.45, mat=1)
            lathe(mb, [(0.0, 0.0), (1.0, 0.0), (1.05, 0.35), (0.8, 0.8), (0.0, 1.0)], n=8, mat=4,
                  M=T((x0 + x1) / 2, 0, 1.45) @ Matrix.Rotation(math.pi / 8, 4, 'Z') @ Matrix.Diagonal((0.15, 0.33, 0.07, 1.0)))
        cyl(mb, (0, 0, 0.14), 0.16, h - 0.1, n=10, mat=0, r2=0.095)
        for zb in (0.5, 1.05, h * 0.55, h - 0.9):             # iron hoops
            cyl(mb, (0, 0, zb), 0.175 - 0.07 * zb / h, 0.06, n=10, mat=2)
        box(mb, (0, 0, h - 0.55), (2.6, 0.11, 0.13), mat=0)                     # crossbar
        for sx in (-1, 1):
            sweep(mb, [(-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04)],
                  [(sx * 0.1, 0, h - 1.4), (sx * 0.45, 0, h - 0.95), (sx * 0.8, 0, h - 0.62)], mat=0, caps=True)  # braces
            cyl(mb, (sx * 1.3, 0, h - 0.62), 0.06, 0.14, n=8, mat=3)                # gilt end caps
        lathe(mb, [(0.0, h), (0.1, h), (0.14, h + 0.1), (0.1, h + 0.24), (0.04, h + 0.34), (0.0, h + 0.4)], n=10, mat=3)
        return mb.obj(f'proto_mast_{int(h)}', [mats.mat('wood_dark'), mats.mat('stone_gray'), mats.mat('black'), mats.mat('gold'),
                                               mats.mat('snow')], proto_coll())
    return _p(('mast', round(h, 1)), make)


def masts(name, P, coll_, seed=5, h=11.0, n=3, scale=0.85, color='red', yaw=None):
    """Lantern masts: each carries two strings of n gauze lanterns hoisted to the crossbar.
    One light per string (at its middle lantern), so the masts are cheap to render."""
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    yaw = r.uniform(-0.25, 0.25, len(P)) if yaw is None else np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_masts', proto_mast(h), P, quat_z(yaw), None, coll_)
    hooks, mids = [], []
    for p, a in zip(P, yaw):
        for sx in (-1, 1):
            ex = p + np.array([sx * 1.15 * math.cos(a), sx * 1.15 * math.sin(a), 0.0])
            sag = r.uniform(0, 0.25)
            for i in range(n):
                hooks.append(ex + np.array([0, 0, h - 0.6 - 1.24 * scale - sag - i * 1.75 * scale]))
            mids.append(ex + np.array([0, 0, h - 0.6 - 1.24 * scale - sag - (n - 1) / 2 * 1.75 * scale - 0.5 * scale]))
    hooks = np.array(hooks)
    proto = proto_shadeng(color)
    ang = r.uniform(0, math.pi, len(hooks))
    S = np.full(len(hooks), scale) * r.uniform(0.94, 1.06, len(hooks))
    instance(name + '_lan', proto, hooks, quat_z(ang), S, coll_, attrs={'lan_rnd': r.random(len(hooks))})
    light_rig(name + '_lan', np.array(mids), coll_, LIGHT_COLORS.get(color, (1, 0.4, 0.18)), 90.0 * scale ** 2 * n * 0.8, 0.3)
    return len(hooks)


def streamer(mb, x, y, z, w, L, yaw, r, col=(0.4, 0.235, 0.05), edge=(0.2, 0.024, 0.016), mat=0, wood=1, nu=15, nv=52):
    """幡: a length of silk hung from a small turned rod at (x, y, z), facing yaw: flat where it is sewn to
    the rod, falling into deep soft folds, swung a little by the night air, cut in three tails with tassels."""
    c, s_ = math.cos(yaw), math.sin(yaw)

    def W(p, q, dz):                                     # (along the rod, out of its face, up)
        return np.stack([x + p * c - q * s_, y + p * s_ + q * c, z + dz], -1)
    cyl(mb, (0, 0, -(w / 2 + 0.1)), 0.022, w + 0.2, n=8, mat=wood, M=T(x, y, z, yaw) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
    for sx in (-1, 1):
        lathe(mb, [(0.0, -0.05), (0.04, -0.03), (0.045, 0.01), (0.02, 0.045), (0.0, 0.05)], n=8, mat=wood,
              M=T(x + sx * (w / 2 + 0.12) * c, y + sx * (w / 2 + 0.12) * s_, z, yaw) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
    f = r.uniform(0, 2 * math.pi, 6)
    u, t = np.linspace(0, 1, nu), np.linspace(0, 1, nv)
    U, V = np.meshgrid(u, t, indexing='ij')
    amp = 0.012 + 0.105 * V ** 0.75
    fold = amp * (np.sin(2 * math.pi * (1.35 * U + 0.32 * V) + f[0]) + 0.5 * np.sin(2 * math.pi * (2.7 * U - 0.55 * V) + f[1]) +
                  0.2 * np.sin(2 * math.pi * (5.1 * U + 1.3 * V) + f[2]))
    # the cloth keeps its width, so where it folds it draws in
    half = w / 2 * (1 - 1.35 * amp / 0.117 * 0.3)
    sway = 0.5 * V ** 1.8 * math.sin(f[3]) * 0.7 + 0.16 * V * np.sin(4.2 * V + f[4])
    swing = 0.24 * V ** 1.6 * math.cos(f[5]) + 0.07 * V * np.sin(6.0 * V + f[2])
    twist = 0.55 * V * np.sin(2.3 * V + f[1])
    p, q = (U - 0.5) * 2 * half, fold
    P = W(p * np.cos(twist) - q * np.sin(twist) + swing, p * np.sin(twist) + q * np.cos(twist) + sway, -L * V)
    # three tails: the hem cut up between the points
    hem = np.abs(((U * 3) % 1.0) - 0.5) * 2
    P[..., 2] += np.where(V > 0.9, (V - 0.9) / 0.1, 0.0) * 0.32 * hem ** 1.4
    band = (np.minimum(U, 1 - U) < 0.085) | (V < 0.02) | ((V > 0.86) & (V < 0.875)) | ((V > 0.045) & (V < 0.058))
    C = np.ones((nu, nv, 4))
    C[..., :3] = np.where(band[..., None], np.array(edge), np.array(col))
    grid(mb, P, mat=mat, UV=np.stack([U * w, V * L], -1), smooth=True, vcol=C)
    for k in range(3):                                   # a silk tassel under each tail
        i = min(int((k + 0.5) / 3 * (nu - 1) + 0.5), nu - 1)
        e = P[i, -1]
        lathe(mb, [(0.0, 0.02), (0.022, 0.0), (0.028, -0.03), (0.016, -0.045), (0.034, -0.2), (0.0, -0.21)], n=7, c=tuple(e), mat=mat,
              col=(*edge, 1.0))


def tiandeng(name, P, coll_, seed=5, h=14.0, scale=1.35, low=6.3):
    """天燈: a tall mast with a palace lantern let down on its line to `low` metres above the court, two small
    gauze lanterns above it on the same line, and from the other arm a long silk streamer (幡).  The lantern
    hangs low, so each throws a small deep-amber pool about the foot of its mast, not a floodlight."""
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    yaw = r.uniform(-0.5, 0.5, len(P)) + np.where(P[:, 0] < 0, 0.0, math.pi)
    instance(name + '_masts', proto_mast(h), P, quat_z(yaw), None, coll_)
    big, small, bm = [], [], MB()
    for i, (p, a) in enumerate(zip(P, yaw)):
        c, s_ = math.cos(a), math.sin(a)
        e = p + np.array([1.15 * c, 1.15 * s_, 0.0])
        top = low + r.uniform(-0.5, 0.5)
        big.append(e + np.array([0, 0, top]))
        z0 = p[2] + h - 0.62
        cyl(bm, (e[0], e[1], p[2] + top + 1.3 * scale), 0.009, z0 - (p[2] + top + 1.3 * scale), n=5, mat=1)              # the hoisting line
        for k in range(2):
            small.append(e + np.array([0, 0, top + 1.3 * scale + 1.0 + 1.25 * k]))
        bx, by = p[0] - 1.15 * c, p[1] - 1.15 * s_
        w = 0.66
        for sx in (-1, 1):                                                                                          # two cords to the rod
            q0, q1 = np.array([bx, by, z0]), np.array([bx + sx * w / 2 * c, by + sx * w / 2 * s_, z0 - 0.55])
            sweep(bm, [(-0.006, -0.006), (0.006, -0.006), (0.006, 0.006), (-0.006, 0.006)], [tuple(q0), tuple(q1)], mat=1)
        streamer(bm, bx, by, z0 - 0.56, w, 5.4 + r.uniform(-0.4, 0.5), a + r.uniform(-0.4, 0.4), r,
                 col=(0.4, 0.235, 0.05) if i % 2 == 0 else (0.29, 0.034, 0.022), edge=(0.2, 0.024, 0.016) if i % 2 == 0 else (0.36, 0.22, 0.06))
    bm.obj(name + '_banners', [mats.mat('streamer_silk'), mats.mat('wood_dark')], coll_)
    hang(name + '_lan_s', np.array(small), coll_, 'shadeng', 'red', 0.62, seed + 1, power=14.0)
    return hang(name + '_lan', np.array(big), coll_, 'gongdeng', 'red', scale, seed, power=205.0)


def proto_lantern_tree(h=10.5):
    """燈樹: a lantern tree - a lacquered mast on clamp stones carrying tiers of radiating arms
    with gilt dragon-head tips (lanterns hang from them), crowned by a gilt finial and pennant.
    Arm tips are listed in LANTERN_TREE_TIERS (z, n, reach)."""
    def make():
        mb = MB()
        boxz(mb, -0.8, -0.8, 0, 0.8, 0.8, 0.16, mat=1)
        lathe(mb, [(0.0, 0.16), (0.55, 0.16), (0.6, 0.3), (0.5, 0.48), (0.32, 0.6), (0.0, 0.62)], n=16, mat=1)
        cyl(mb, (0, 0, 0.6), 0.17, h - 0.6, n=12, mat=0, r2=0.1)
        for zb in (0.75, 1.6):
            cyl(mb, (0, 0, zb), 0.185, 0.08, n=12, mat=3)
        for ti, (z, n, reach) in enumerate(LANTERN_TREE_TIERS):
            cyl(mb, (0, 0, z - 0.12), 0.21 - 0.02 * ti, 0.24, n=12, mat=3)              # gilt collar
            for k in range(n):
                a = 2 * math.pi * (k + 0.5 * (ti % 2)) / n
                c, s_ = math.cos(a), math.sin(a)
                pts = [(0.15 * c, 0.15 * s_, z), (reach * 0.55 * c, reach * 0.55 * s_, z + 0.08), (reach * c, reach * s_, z + 0.32)]
                sweep(mb, [(-0.045, -0.05), (0.045, -0.05), (0.045, 0.05), (-0.045, 0.05)], pts, mat=0, caps=True)
                # dragon-head tip: a gilt knob with an upturned snout
                lathe(mb, [(0.0, -0.1), (0.08, -0.06), (0.1, 0.04), (0.06, 0.12), (0.0, 0.16)], n=8, c=(reach * c, reach * s_, z + 0.32), mat=3)
                sweep(mb, [(-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02)],
                      [(reach * c, reach * s_, z + 0.3), ((reach + 0.16) * c, (reach + 0.16) * s_, z + 0.38)], mat=3, caps=True)
        lathe(mb, [(0.0, h), (0.12, h), (0.17, h + 0.15), (0.12, h + 0.35), (0.05, h + 0.5), (0.0, h + 0.6)], n=12, mat=3)
        # a small triangular pennant (旗) on the finial
        mb.add(np.array([(0.02, 0, h + 0.1), (0.02, 0, h + 0.55), (0.75, 0.05, h + 0.28)], float), [(0, 1, 2), (2, 1, 0)], mat=2)
        return mb.obj(f'proto_lantern_tree_{int(h)}', [mats.mat('verm'), mats.mat('stone_gray'), mats.mat('banner_silk'), mats.mat('gold')], proto_coll())
    return _p(('ltree', round(h, 1)), make)


LANTERN_TREE_TIERS = ((4.6, 6, 1.75), (6.7, 5, 1.4), (8.6, 4, 1.05))


def lantern_trees(name, P, coll_, seed=5, h=10.5):
    """燈樹 at P: gauze lanterns of mixed colours hang from every arm tip; a big palace lantern
    hangs under the lowest collar on the side facing the axis."""
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    yaw = r.uniform(0, 2 * math.pi, len(P))
    instance(name + '_trees', proto_lantern_tree(h), P, quat_z(yaw), None, coll_)
    hooks = {}
    for p, a0 in zip(P, yaw):
        for ti, (z, n, reach) in enumerate(LANTERN_TREE_TIERS):
            sc = (0.78, 0.68, 0.58)[ti]
            for k in range(n):
                a = a0 + 2 * math.pi * (k + 0.5 * (ti % 2)) / n
                col = r.choice(['red', 'red', 'yellow', 'yellow', 'white', 'green'])
                tip = p + np.array([(reach + 0.1) * math.cos(a), (reach + 0.1) * math.sin(a), z + 0.3 - 0.55 * sc])
                hooks.setdefault((col, sc), []).append(tip)
    n_ = 0
    for (col, sc), pts in sorted(hooks.items()):
        hang(f'{name}_{col}_{int(sc * 100)}', np.array(pts), coll_, 'shadeng', col, sc, seed + n_, power=9.0)
        n_ += 1
    return len(P)


GOLD_P = (0.6, 0.4, 0.11, 1.0)
BLUE_P = (0.04, 0.1, 0.23, 1.0)
GREEN_P = (0.03, 0.14, 0.085, 1.0)
RED_P = (0.32, 0.035, 0.022, 1.0)


def _painted_beam(mb, z, L, hgt, dep, mat):
    """A beam painted in the 旋子 manner seen on Ming gates: gilt-edged blue-green end bands
    (箍頭), blue transition panels (找頭) and a long green centre panel (枋心) framed in gold."""
    segs = []
    e = min(0.32, L * 0.06)
    for w_, c in ((0.03, GOLD_P), (e, GREEN_P), (0.03, GOLD_P), (e * 0.6, BLUE_P), (0.03, GOLD_P), ((L - 2 * (0.09 + e * 1.6)) * 0.22, BLUE_P),
                  (0.035, GOLD_P)):
        segs.append((w_, c))
    mid = L - 2 * sum(w_ for w_, _ in segs)
    seq = segs + [(mid, GREEN_P)] + segs[::-1]
    x = -L / 2
    for w_, c in seq:
        box(mb, (x + w_ / 2, 0, z), (w_, dep, hgt), mat=mat, col=c)
        x += w_
    # gilt fillets along the top and bottom edges of the front and back faces
    for sz in (-1, 1):
        box(mb, (0, 0, z + sz * (hgt / 2 - 0.012)), (L + 0.004, dep + 0.006, 0.024), mat=mat, col=GOLD_P)


def proto_rack(w=6.0, h=5.4):
    """彩架: a festival lantern frame of the kind set up for 元宵 - two red-lacquered posts gripped
    by tall carved stone clamps (夾杆石), a double beam painted
    blue-green with gilt borders, carved cloud brackets (雀替) under its ends, and an embroidered
    silk valance with a scalloped hem and streamers falling beside the posts.  A little glazed
    roof (separate proto) caps every frame."""
    def make():
        mb = MB()
        hw = w / 2
        big = w >= 4.0
        cl = 1.35 if big else 0.8                                     # clamp height
        for sx in (-1, 1):
            x = sx * (hw - 0.3)
            boxz(mb, x - 0.42, -0.46, 0, x + 0.42, 0.46, 0.1, mat=1)
            for sy in (-1, 1):                                       # 夾杆石: two marble cheeks either side of the post,
                # each cut like a stele - a moulded foot, a sunk panel in a raised frame, rounded crown
                box(mb, (x, sy * 0.25, 0.1 + cl / 2), (0.5, 0.2, cl), mat=1)
                box(mb, (x, sy * 0.25, 0.1 + 0.09), (0.6, 0.3, 0.18), mat=1)
                box(mb, (x, sy * 0.25, 0.1 + 0.2), (0.55, 0.25, 0.05), mat=1)
                for ex in (-1, 1):
                    box(mb, (x + ex * 0.205, sy * 0.362, 0.1 + cl * 0.55), (0.07, 0.03, cl * 0.7), mat=1)
                for ez in (0.2, 0.42, 0.9):
                    box(mb, (x, sy * 0.362, 0.1 + cl * ez), (0.48, 0.03, 0.07), mat=1)
                lathe(mb, [(0.0, 0.0), (0.28, 0.0), (0.25, 0.07), (0.15, 0.13), (0.0, 0.16)], n=10, mat=1,
                      M=T(x, sy * 0.25, 0.1 + cl) @ Matrix.Diagonal((0.88, 0.38, 1.0, 1.0)))
                # the night's snow on each crown (the frame overhead does not keep it off)
                lathe(mb, [(0.27, 0.02), (0.29, 0.05), (0.26, 0.11), (0.15, 0.19), (0.0, 0.215)], n=10, mat=5,
                      M=T(x, sy * 0.25, 0.1 + cl) @ Matrix.Diagonal((0.88, 0.4, 1.0, 1.0)))
                box(mb, (x, sy * 0.25, 0.1 + cl * 0.3), (0.52, 0.22, 0.045), mat=4, col=(0.05, 0.05, 0.055, 1.0))   # iron band
            cyl(mb, (x, 0, 0.1), 0.15 if big else 0.1, h - 0.1, n=12, mat=0, r2=0.13 if big else 0.09)
            for zb in (0.1 + cl + 0.12, h - 1.05):
                cyl(mb, (x, 0, zb), 0.13 if big else 0.1, 0.05, n=12, mat=4, col=GOLD_P)
            # 雀替: a carved, painted cloud bracket under each beam end
            k = 0.9 if big else 0.55
            V, F = [], []
            prof = [(0.0, 0.0), (0.0, -0.34 * k), (0.22 * k, -0.3 * k), (0.42 * k, -0.2 * k), (0.62 * k, -0.12 * k), (0.8 * k, -0.04 * k),
                    (0.86 * k, 0.0)]
            for dy in (-0.06, 0.06):
                V += [(x - sx * (0.1 + px), dy, h - 0.55 * (1 if big else 0.6) + pz) for px, pz in prof]
            n = len(prof)
            F = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
            mb.add(V, F, mat=4, col=BLUE_P)
        bh = 0.36 if big else 0.22
        _painted_beam(mb, h - 0.2, w, bh, 0.24 if big else 0.16, 4)
        if big:
            _painted_beam(mb, h - 0.86, w - 0.6, 0.24, 0.16, 4)
            box(mb, (0, 0, h - 0.56), (w - 0.6, 0.08, 0.3), mat=0)        # 墊板 between the beams
            # a gilt-framed 橫匾 hung on the board's front: 與民同樂, "joy shared with the people"
            pw, ph_, zc, yp = 1.9, 0.66, h - 0.56, -0.2
            box(mb, (0, yp + 0.045, zc), (pw + 0.08, 0.07, ph_ + 0.08), mat=3)
            mb.add([(-pw / 2, yp, zc - ph_ / 2), (pw / 2, yp, zc - ph_ / 2), (pw / 2, yp, zc + ph_ / 2), (-pw / 2, yp, zc + ph_ / 2)],
                   [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=6)
        else:
            # the small stands carry the same board, hung close under their single beam
            pw, ph_ = min(1.3, w - 1.1), 0.46
            zc, yp = h - 0.2 - bh / 2 - ph_ / 2 - 0.03, -0.15
            box(mb, (0, yp + 0.04, zc), (pw + 0.07, 0.06, ph_ + 0.07), mat=3)
            mb.add([(-pw / 2, yp, zc - ph_ / 2), (pw / 2, yp, zc - ph_ / 2), (pw / 2, yp, zc + ph_ / 2), (-pw / 2, yp, zc + ph_ / 2)],
                   [(0, 1, 2, 3)], UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=6)
        # silk valance with a scalloped hem, hung on the front of the lower beam
        zt = h - (1.0 if big else 0.33)
        dv = 0.42 if big else 0.26
        nseg = 48
        t = np.linspace(0, 1, nseg + 1)
        xs = -(hw - 0.42) + (w - 0.84) * t
        lobes = max(3, int(round((w - 0.84) / 0.9)))
        zb_ = zt - dv + 0.1 * dv * np.abs(np.sin(math.pi * lobes * t)) ** 0.6 - 0.05 * dv * np.sin(math.pi * t)
        yv = -0.14 if big else -0.1
        V = [(x, yv, zt) for x in xs] + [(x, yv - 0.02 * math.sin(7 * math.pi * tt), z) for x, z, tt in zip(xs, zb_, t)]
        F = [(i, i + 1, nseg + 2 + i, nseg + 1 + i) for i in range(nseg)]
        uvv = [(tt, 1.0) for tt in t] + [(tt, 0.0) for tt in t]
        mb.add(V, F, UV=[uvv[i] for f in F for i in f], mat=2)
        # silk streamers falling beside the posts: soft folds across, a slow twist and sway along,
        # narrowing to a swallow-tail point
        for sx in (-1, 1):
            for j_, off in enumerate((0.32, 0.5) if big else (0.24,)):
                x = sx * (hw - 0.3 - off)
                L_ = (1.7 if big else 0.9) * (1.0 if off < 0.4 else 0.8)
                wd = 0.14 if big else 0.1
                ns, nw = 18, 6
                V, F, UVs = [], [], []
                for i in range(ns + 1):
                    t_ = i / ns
                    z = zt - L_ * t_
                    sway = 0.13 * math.sin(t_ * 2.6 + sx + j_) * t_ + 0.04 * math.sin(t_ * 7.0 + j_) * t_
                    tw = 0.95 * math.sin(t_ * 3.1 + j_ * 1.7 + sx)
                    half = wd / 2 * (1.0 - 0.25 * t_)
                    for k in range(nw + 1):
                        u = k / nw
                        xx = (u - 0.5) * 2 * half
                        fold = 0.032 * math.sin(u * math.pi * 2 + t_ * 4.0) + 0.012 * math.sin(u * math.pi * 5 - t_ * 9.0)
                        tail = 0.12 * L_ * abs(u - 0.5) * 2 if i == ns else 0.0          # swallow-tail cut
                        V.append((x + sway + xx * math.cos(tw), yv - 0.02 + xx * math.sin(tw) + fold, z + tail))
                for i in range(ns):
                    for k in range(nw):
                        a_ = i * (nw + 1) + k
                        F.append((a_, a_ + 1, a_ + nw + 2, a_ + nw + 1))
                        UVs += [(k / nw, 1 - i / ns), ((k + 1) / nw, 1 - i / ns), ((k + 1) / nw, 1 - (i + 1) / ns), (k / nw, 1 - (i + 1) / ns)]
                mb.add(V, F, UV=UVs, mat=2, smooth=True)
        return mb.obj(f'proto_rack_{int(w * 10)}', [mats.mat('verm'), mats.mat('marble'), mats.mat('banner_silk'), mats.mat('gold'),
                                                    mats.mat('vcol'), mats.mat('snow'), mats.plaque_mat('rack_yumin')], proto_coll())
    return _p(('rack', round(w, 2), round(h, 2)), make)


def proto_rack_roof(w=6.0, h=5.4):
    """The little glazed gable roof capping a festival archway (彩坊)."""
    def make():
        from .roof import Roof, roof_mats
        rb = MB()
        # a small roof needs a small ridge: the default ridge height (>= 0.32 m) and its 正吻 (2.6x)
        # would tower over a 3 m frame like beige slabs
        Roof('xuanshan', w / 2 + 0.2, 0.55, 0.0, 0.5, scale=0.24, beasts=0, ridge_h=0.1 if w >= 4.0 else 0.075).build(
            rb, M=T(0, 0, h + 0.14))
        return rb.obj(f'proto_rackroof_{int(w * 10)}', roof_mats('y'), proto_coll())
    return _p(('rackroof', round(w, 2), round(h, 2)), make)


def racks(name, P, yaw, coll_, seed=9, w=6.0, h=5.4, n=3, kind='gongdeng', color='red', scale=0.78):
    """Lantern racks at P (n,3) facing yaw (local -y is the front); n lanterns hang from the beam.
    Full-size racks are festival archways (彩坊) with a little tiled roof."""
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    ra = instance(name + '_racks', proto_rack(w, h), P, quat_z(yaw), None, coll_)
    rr = instance(name + '_rackroofs', proto_rack_roof(w, h), P, quat_z(yaw), None, coll_)
    for ob_ in (ra, rr):
        if ob_ is not None:
            # the moon is low: a 6 m frame throws its shadow 12 m across the lantern-lit snow,
            # where it reads as a dark stain rather than a shadow
            ob_.visible_shadow = False
    hooks, hy, small = [], [], []
    cord = 1.4 if kind == 'gongdeng' else 1.24
    xs = np.linspace(-(w / 2 - 1.1), w / 2 - 1.1, n) if n > 1 else np.zeros(1)
    r = rng(seed + 5)
    for p, a in zip(P, yaw):
        c, s_ = math.cos(a), math.sin(a)
        for i, x in enumerate(xs):
            dz = 0.25 * (i % 2)                                       # staggered
            hk = p + np.array([x * c, x * s_, h - 0.18 - cord * scale - dz])
            hooks.append(hk)
            hy.append(a)
            if w >= 4.0:
                # 串燈: a string of small round gauze lanterns hanging on below the big one
                for k in range(1 + int(r.random() < 0.6)):
                    small.append(hk + np.array([0.0, 0.0, -(1.05 + 0.62 * k) * scale]))
    ob = hang(name + '_lan', np.array(hooks), coll_, kind, color, scale, seed, yaw=None, power=20.0)
    if small:
        hang(name + '_lan_s', np.array(small), coll_, 'shadeng', color, scale * 0.55, seed + 1, power=7.0)
    return ob


def proto_bracket():
    """挑杆: a short timber arm over a parapet; the lantern cord hangs from its tip at (0, -1.0, 0.32)."""
    def make():
        mb = MB()
        box(mb, (0, 0.25, 0.1), (0.22, 0.22, 0.2), mat=1)
        sweep(mb, [(-0.045, -0.05), (0.045, -0.05), (0.045, 0.05), (-0.045, 0.05)],
              [(0, 0.3, 0.2), (0, -0.2, 0.32), (0, -0.7, 0.38), (0, -1.04, 0.36)], mat=0, caps=True)
        cyl(mb, (0, -1.04, 0.3), 0.055, 0.12, n=8, mat=2)
        return mb.obj('proto_bracket', [mats.mat('wood_dark'), mats.mat('stone_gray'), mats.mat('gold')], proto_coll())
    return _p('bracket', make)


def bracket_lanterns(name, P, yaw, coll_, seed=11, scale=1.0, color='red', power=None):
    """Big palace lanterns hung over a parapet face from bracket arms at parapet-top points P."""
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_arms', proto_bracket(), P, quat_z(yaw), None, coll_)
    tips = P + np.stack([np.sin(yaw) * 1.0, -np.cos(yaw) * 1.0, np.full(len(P), 0.3 - 1.4 * scale)], 1)
    return hang(name + '_lan', tips, coll_, 'gongdeng', color, scale, seed, power=110.0 * scale ** 2 if power is None else power)


# ─────────────────────────────────────────────────────────── trees
def proto_cypress(seed=0):
    """Ancient cypress (古柏): twisted trunk, crooked limbs and dense lumpy clumps of scale-leaf
    sprays, each clump a fuzzy shell of needle tufts whose upper faces hold the snow."""
    def make():
        r = rng(100 + seed)
        mb = MB()
        h = 14.0
        zs = np.linspace(0, h * 0.75, 12)
        wob = np.cumsum(r.normal(0, 0.15, (12, 2)), 0)
        path = np.c_[wob, zs]
        prof = [(0.45 * math.cos(a), 0.45 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        from .core import sweep as sw
        sw(mb, prof, path, up=(1, 0, 0), mat=1, caps=False, smooth=True)
        lean = r.normal(0, 1.2, 2)                       # crowns grow lopsided toward the light
        for i in range(30):
            z = r.uniform(h * 0.3, h * 1.0)
            rad = (1.0 - (z / h) ** 1.4) * 4.2 + 0.9
            a = r.uniform(0, 2 * math.pi)
            d = r.uniform(0.3, 1.0) * rad * 0.85
            c = np.array((wob[-1][0] + d * math.cos(a) + lean[0] * z / h, wob[-1][1] + d * math.sin(a) + lean[1] * z / h, z))
            s = r.choice([r.uniform(0.6, 1.1), r.uniform(1.2, 2.2)], p=[0.4, 0.6]) * (1.15 - z / h * 0.45)
            _clump(mb, c, (s * r.uniform(1.0, 1.35), s, s * r.uniform(0.5, 0.85)), r, mat=0)
            # crooked limb from the trunk into the clump
            iz = min(11, int(np.clip(z - 1.2, 0, h * 0.75) / (h * 0.75) * 11))
            p0 = np.r_[wob[iz], zs[iz]]
            mid = (p0 + c) / 2 + np.r_[r.normal(0, 0.3, 2), 0.3]
            sw(mb, [(0.11, 0), (0, 0.11), (-0.11, 0), (0, -0.11)], np.array([p0, mid, c - (0, 0, s * 0.3)]), up=(0, 0, 1), mat=1, smooth=True)
        return mb.obj(f'proto_cypress_{seed}', [mats.mat('foliage'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('cypress', seed), make)


def proto_juniper(seed=0):
    """Juniper (檜柏): a tall dark flame of a tree, its sprays pressed close and climbing, the snow only
    dabbed on their shoulders."""
    def make():
        r = rng(150 + seed)
        mb = MB()
        h = 13.0
        from .core import sweep as sw
        zs = np.linspace(0, h * 0.9, 9)
        wob = np.cumsum(r.normal(0, 0.07, (9, 2)), 0)
        sw(mb, [(0.3 * math.cos(a), 0.3 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8)[:-1]], np.c_[wob, zs], up=(1, 0, 0), mat=1, caps=False, smooth=True)
        fat, z0 = r.uniform(1.25, 1.9), r.uniform(1.6, 3.2)
        n = 46
        for i in range(n):
            t = (i + r.uniform(0, 1)) / n                                    # foot of the crown to its tip
            z = z0 + (h - z0) * t
            R = fat * (1 - t) ** 0.75 * min(1.0, 0.55 + 2.4 * t) + 0.12
            a = i * 2.4 + r.normal(0, 0.4)
            iz = min(8, int(z / (h * 0.9) * 8))
            c = (wob[iz][0] + R * 0.62 * math.cos(a), wob[iz][1] + R * 0.62 * math.sin(a), z)
            k = R * r.uniform(0.42, 0.7) + 0.16
            _clump(mb, c, (k, k, k * r.uniform(1.3, 1.9)), r, mat=0, load=0.55)
        return mb.obj(f'proto_juniper_{seed}', [mats.mat('foliage'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('juniper', seed), make)


def proto_pine(seed=0):
    """Pine (油松) with flat layered crowns: each layer a lobed, domed plate of needle tufts on
    radiating branchlets, snow lodged on its upper face, the needles' tips showing green."""
    def make():
        r = rng(200 + seed)
        mb = MB()
        h = 12.0
        zs = np.linspace(0, h * 0.85, 10)
        wob = np.cumsum(r.normal(0, 0.25, (10, 2)), 0)
        path = np.c_[wob, zs]
        prof = [(0.35 * math.cos(a), 0.35 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8)[:-1]]
        from .core import sweep as sw
        sw(mb, prof, path, up=(1, 0, 0), mat=1, caps=False, smooth=True)
        for i in range(13):
            z = r.uniform(h * 0.45, h * 1.0)
            a = r.uniform(0, 2 * math.pi)
            d = r.uniform(0.5, 3.3)
            c = np.array((wob[-1][0] + d * math.cos(a), wob[-1][1] + d * math.sin(a), z))
            s = r.uniform(1.6, 2.7)
            _pine_layer(mb, c, s * 1.25, s * r.uniform(0.95, 1.3), s * 0.42, r, mat=0)
            # limb from the trunk, then branchlets radiating under the layer
            sw(mb, [(0.09, 0), (0, 0.09), (-0.09, 0), (0, -0.09)], np.array([(wob[-1][0] * 0.7, wob[-1][1] * 0.7, z - 1.0), c - (0, 0, 0.15)]),
               up=(0, 0, 1), mat=1, smooth=True)
            for j in range(4):
                b_ = r.uniform(0, 2 * math.pi)
                tip = c + (math.cos(b_) * s * 0.9, math.sin(b_) * s * 0.9, -s * 0.12)
                sw(mb, [(0.04, 0), (0, 0.04), (-0.04, 0), (0, -0.04)], np.array([c - (0, 0, 0.15), (c + tip) / 2 + (0, 0, 0.05), tip]),
                   up=(0, 0, 1), mat=1)
        return mb.obj(f'proto_pine_{seed}', [mats.mat('pine'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('pine', seed), make)


def _tufts(mb, C, R, N, snow, tone, r, mat=0, k=13, inner=(0.13, 0.24), droop=0.25):
    """Needle tufts as spiky stars (alternating long / short radii) in the planes normal to N,
    centres raised and tips drooping. Per-corner colour carries (snow exposure, tone, radial 0..1)."""
    C = np.asarray(C, float)
    m = len(C)
    if m == 0:
        return
    R = np.asarray(R, float)
    N = np.asarray(N, float)
    N = N / np.linalg.norm(N, axis=1, keepdims=True)
    ref = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    A = np.cross(N, ref)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B = np.cross(N, A)
    j = np.arange(2 * k)
    th = r.uniform(0, 2 * np.pi, (m, 1)) + j[None, :] * np.pi / k + r.normal(0, 0.14, (m, 2 * k))
    rad = np.where((j % 2 == 0)[None, :], r.uniform(0.6, 1.2, (m, 2 * k)), r.uniform(inner[0], inner[1], (m, 2 * k))) * R[:, None]
    P = C[:, None, :] + (np.cos(th)[..., None] * A[:, None, :] + np.sin(th)[..., None] * B[:, None, :]) * rad[..., None]
    # tips droop, and alternate needles spring up or down out of the plane so a tuft is a bristle,
    # not a flat star
    jit = np.where((j % 4 == 0)[None, :], 1.0, np.where((j % 4 == 2)[None, :], -1.0, 0.0)) * r.uniform(0.1, 0.35, (m, 2 * k))
    P -= N[:, None, :] * (((rad / R[:, None]) ** 2 * droop - jit) * R[:, None])[..., None]
    ctr = C + N * (R * 0.12)[:, None]
    V = np.concatenate([ctr[:, None, :], P], 1).reshape(-1, 3)
    nv = 2 * k + 1
    base = (np.arange(m) * nv)[:, None]
    F = np.stack([np.broadcast_to(base, (m, 2 * k)), base + 1 + j[None, :], base + 1 + (j[None, :] + 1) % (2 * k)], -1).reshape(-1, 3)
    radial = np.concatenate([np.zeros((m, 1)), rad / (1.2 * R[:, None])], 1).ravel()
    vcol = np.stack([np.repeat(snow, nv), np.repeat(tone, nv), radial, np.ones(m * nv)], -1).astype(np.float32)
    mb.add(V, F, mat=mat, smooth=True, col=vcol[F.ravel()])


def _snow_load(mb, c, sx, sy, sz, r, mat=2, reach=(0.6, 1.0), lift=0.07, flat=False):
    """Snow lodged on a crown: a lumpy pillow over the top of the clump, its rim wandering in and
    out so that sprays of needles stand through and past it.  flat: a pine's plate rather than a
    round clump."""
    nu, nv = 6, 18
    v = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    ph = r.uniform(0, 2 * math.pi, 4)
    rim = 0.5 * (reach[0] + reach[1]) + 0.5 * (reach[1] - reach[0]) * (0.55 * np.sin(3 * v + ph[0]) + 0.3 * np.sin(5 * v + ph[1]) + 0.3 * np.sin(8 * v + ph[2]))
    V = [(c[0], c[1], c[2] + sz * (0.5 if flat else 1.0) + lift)]
    for i in range(1, nu + 1):
        q = i / nu
        rho = q * rim * (1 + r.normal(0, 0.035, nv))
        lump = 0.55 * lift * np.sin(4 * v + 9 * q + ph[3]) + r.normal(0, 0.28 * lift, nv)
        if flat:
            z = sz * 0.5 * (1 - np.clip(rho, 0, 1.25) ** 2)
            x, y = np.cos(v) * rho * sx, np.sin(v) * rho * sy
        else:
            a = rho * 1.25                                           # angle down from the crown of the clump
            z = sz * np.cos(a)
            x, y = np.cos(v) * np.sin(a) * sx, np.sin(v) * np.sin(a) * sy
        th = lift * math.sqrt(max(0.0, 1 - q ** 3)) - (0.09 if i == nu else 0.0)
        V += list(zip(c[0] + x, c[1] + y, c[2] + z + th + lump * (1 - q) + (0 if i < nu else -0.02)))
    F = [(0, 1 + j, 1 + (j + 1) % nv) for j in range(nv)]
    F += [(1 + (i - 1) * nv + j, 1 + i * nv + j, 1 + i * nv + (j + 1) % nv, 1 + (i - 1) * nv + (j + 1) % nv) for i in range(1, nu) for j in range(nv)]
    mb.add(np.array(V, float), F, mat=mat, smooth=True, col=(1.0, 1.0, 1.0, 1.0))


def _pine_layer(mb, c, sx, sy, t, r, mat=0):
    """One flat crown layer of a pine: tufts packed in a lobed, domed plate of radii (sx, sy) and
    thickness t; the uppermost hold snow, the rim ones lean out and down so the edge is ragged."""
    n = int(np.clip(math.pi * sx * sy * 19.0, 90, 640))
    ph = r.uniform(0, 2 * np.pi, 3)
    u = r.uniform(0, 2 * np.pi, n)
    lob = 1 + 0.2 * np.sin(3 * u + ph[0]) + 0.12 * np.sin(5 * u + ph[1]) + 0.08 * np.sin(2 * u + ph[2])
    rho = np.sqrt(r.uniform(0, 1, n)) * lob
    x = c[0] + np.cos(u) * rho * sx
    y = c[1] + np.sin(u) * rho * sy
    top = c[2] + t * 0.5 * (1 - np.clip(rho, 0, 1.25) ** 2)
    depth = t * np.clip(np.abs(r.normal(0, 0.42, n)), 0, 1)
    z = top - depth
    out = np.c_[np.cos(u), np.sin(u), np.zeros(n)]
    lean = np.clip(rho, 0, 1.3) ** 1.5 * 1.2
    N = np.c_[np.zeros((n, 2)), np.ones(n)] + out * lean[:, None] + r.normal(0, 0.3, (n, 3))
    under = depth > t * 0.65
    N[under, 2] = -np.abs(N[under, 2])
    R = r.uniform(0.16, 0.34, n)
    snow = np.clip(1.25 - depth / (0.38 * t), 0, 1) * (r.uniform(0, 1, n) > 0.07) * np.clip(1.45 - rho, 0, 1)
    _tufts(mb, np.c_[x, y, z], R, N, snow, r.uniform(0, 1, n), r, mat=mat)
    _snow_load(mb, c, sx, sy, t, r, reach=(0.3, 0.8), lift=0.1, flat=True)
    for _ in range(3):                                               # and pillows out along the boughs
        a = r.uniform(0, 2 * math.pi)
        q = r.uniform(0.45, 0.85)
        k = r.uniform(0.16, 0.3)
        _snow_load(mb, (c[0] + math.cos(a) * q * sx, c[1] + math.sin(a) * q * sy, c[2] + t * 0.5 * (1 - q * q) - 0.02), sx * k, sy * k, 0.1, r,
                   reach=(0.6, 1.0), lift=0.11, flat=True)


def _clump(mb, c, s, r, mat=0, load=1.0):
    """A lumpy cypress clump: tufts on (and just inside) an ellipsoid shell made knobbly by a few
    random bulges, facing outward; those on the upper shell hold snow."""
    s = np.asarray(s, float)
    area = 4 * np.pi * (s[0] * s[1] + s[0] * s[2] + s[1] * s[2]) / 3
    n = int(np.clip(area * 12.0, 80, 540))
    d = r.normal(0, 1, (n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    bul = r.normal(0, 1, (6, 3))
    bul /= np.linalg.norm(bul, axis=1, keepdims=True)
    lump = 1 + 0.45 * (np.clip(d @ bul.T, 0, 1) ** 4).sum(1) - 0.15
    shell = np.sqrt(r.uniform(0.55, 1.0, n)) * lump
    P = c + d * s * shell[:, None]
    N = d / s
    N = N / np.linalg.norm(N, axis=1, keepdims=True) + r.normal(0, 0.38, (n, 3))
    nz = N[:, 2] / np.linalg.norm(N, axis=1)
    # (from above as from below a cypress stays a dark tree: snow on the crown of each clump, needles
    # standing through it and dark all round it)
    snow = np.clip((nz - 0.3) / 0.5, 0, 1) * (r.uniform(0, 1, n) > 0.35) * np.clip((shell - 0.55) / 0.3, 0, 1) * load
    _tufts(mb, P, r.uniform(0.15, 0.3, n), N, snow, r.uniform(0, 1, n), r, mat=mat, k=15, inner=(0.18, 0.3), droop=0.16)
    if r.random() < 0.85 * load + 0.1:
        _snow_load(mb, c, s[0] * 0.95, s[1] * 0.95, s[2] * 0.95, r, reach=(0.16 * load + 0.04, 0.62 * load + 0.08), lift=0.1)
    for _ in range(2 if load > 0.8 else 1):                          # lodged lower down, on the sprays that lean out
        a = r.uniform(0, 2 * math.pi)
        e = r.uniform(0.15, 0.6)
        q = c + s * (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
        k = r.uniform(0.15, 0.3)
        _snow_load(mb, q, s[0] * k, s[1] * k, 0.1, r, reach=(0.6, 1.0), lift=0.08, flat=True)


def proto_bare(seed=0):
    """Bare winter deciduous tree (槐/柳) — recursive branches."""
    def make():
        r = rng(300 + seed)
        mb = MB()
        segs = []

        def branch(p, d, L, rad, depth):
            n = 4
            pts = [np.array(p, float)]
            dd = np.array(d, float)
            for i in range(n):
                dd = dd + r.normal(0, 0.18, 3)
                dd[2] += 0.05
                dd /= np.linalg.norm(dd)
                pts.append(pts[-1] + dd * L / n)
            segs.append((np.array(pts), rad))
            if depth == 0:
                return
            k = 2 if depth > 1 else 3
            for j in range(k):
                t = r.uniform(0.5, 1.0)
                i = int(t * n)
                q = pts[i]
                nd = dd + r.normal(0, 0.6, 3)
                nd[2] = abs(nd[2]) + 0.25
                nd /= np.linalg.norm(nd)
                branch(q, nd, L * r.uniform(0.55, 0.75), rad * 0.6, depth - 1)
        branch((0, 0, 0), (0, 0, 1), 6.0, 0.32, 4)
        from .core import sweep as sw
        for pts, rad in segs:
            k = 6 if rad > 0.08 else 4
            prof = [(rad * math.cos(a), rad * math.sin(a)) for a in np.linspace(0, 2 * math.pi, k + 1)[:-1]]
            sw(mb, prof, pts, up=(1, 0.3, 0.2), mat=0, smooth=True)
        return mb.obj(f'proto_bare_{seed}', [mats.mat('bark')], proto_coll())
    return _p(('bare', seed), make)


def _pad(mb, c, s, r, mat=0, k=None):
    """Foliage pad built from many small irregular tufts packed into the ellipsoid (c, s), denser
    toward its top, so the silhouette is ragged like needle clusters (not a smooth boulder)."""
    if k is None:
        k = int(np.clip(4.5 * s[0] * s[1] / max(0.35, min(s[0], s[1])), 8, 26))
    for _ in range(k):
        while True:
            q = r.uniform(-1, 1, 3)
            if q @ q < 1:
                break
        q[2] = abs(q[2]) ** 0.7 * np.sign(q[2] + 0.3)
        rr = r.uniform(0.35, 0.65) * min(1.0, 0.55 + 0.25 * (s[0] + s[1]) / 2)
        cc = (c[0] + q[0] * s[0] * 0.85, c[1] + q[1] * s[1] * 0.85, c[2] + q[2] * s[2] * 0.7)
        _blob(mb, cc, (rr * r.uniform(1.0, 1.5), rr * r.uniform(1.0, 1.5), rr * r.uniform(0.45, 0.7)), r, mat=mat, n=8)


def _blob(mb, c, s, r, mat=0, n=10):
    """Noisy ellipsoid clump."""
    u = np.linspace(0, math.pi, n // 2 + 1)
    v = np.linspace(0, 2 * math.pi, n, endpoint=False)
    U, Vv = np.meshgrid(u, v, indexing='ij')
    X = np.sin(U) * np.cos(Vv)
    Y = np.sin(U) * np.sin(Vv)
    Z = np.cos(U)
    k = 1 + r.normal(0, 0.18, X.shape)
    k[0, :] = k[0, 0]
    k[-1, :] = k[-1, 0]
    P = np.stack([c[0] + X * s[0] * k, c[1] + Y * s[1] * k, c[2] + Z * s[2] * k], -1)
    nu, nv = P.shape[:2]
    V = P.reshape(-1, 3)
    F = []
    for i in range(nu - 1):
        for j in range(nv):
            j1 = (j + 1) % nv
            F.append((i * nv + j, i * nv + j1, (i + 1) * nv + j1, (i + 1) * nv + j))
    mb.add(V, F, mat=mat, smooth=True)


def boulder(mb, c, s, r, mat=0, n=14, cuts=9):
    """A broken rock: a lump with its sides split off along flat faces, set down at any angle."""
    u, v = np.linspace(0, math.pi, n // 2 + 1), np.linspace(0, 2 * math.pi, n, endpoint=False)
    U, W = np.meshgrid(u, v, indexing='ij')
    P = np.stack([np.sin(U) * np.cos(W), np.sin(U) * np.sin(W), np.cos(U)], -1).reshape(-1, 3)
    for _ in range(cuts):
        d = r.normal(0, 1, 3)
        d /= np.linalg.norm(d)
        k = r.uniform(0.42, 0.88)
        over = P @ d - k
        P = P - np.maximum(over, 0)[:, None] * d
    P = P * (1 + r.normal(0, 0.025, (len(P), 1)))
    a = r.uniform(0, 2 * math.pi)
    P = P * np.asarray(s, float)
    P = np.c_[P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a), P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a), P[:, 2]] + np.asarray(c, float)
    nu = n // 2 + 1
    F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(nu - 1) for j in range(n)]
    mb.add(P, F, mat=mat, smooth=False)


def trees(name, P, kind, coll_, seed=0, scale=(0.8, 1.2), variants=3):
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    out = []
    groups = r.integers(0, variants, len(P))
    for v in range(variants):
        sel = groups == v
        if not sel.any():
            continue
        proto = {'cypress': proto_cypress, 'juniper': proto_juniper, 'pine': proto_pine, 'bare': proto_bare}[kind](v)
        S = r.uniform(*scale, sel.sum())
        out.append(instance(f'{name}_{v}', proto, P[sel], quat_z(r.uniform(0, 2 * math.pi, sel.sum())), S, coll_))
    return out


# ─────────────────────────────────────────────────────────── courtyard furniture
def proto_vat():
    """Bronze water vat (铜缸) on a stone base."""
    def make():
        mb = MB()
        # carved stone base (in winter a charcoal fire was kept in it to stop the water freezing)
        boxz(mb, -0.95, -0.95, 0, 0.95, 0.95, 0.08, mat=1)
        boxz(mb, -0.85, -0.85, 0.08, 0.85, 0.85, 0.36, mat=1)
        boxz(mb, -0.92, -0.92, 0.36, 0.92, 0.92, 0.44, mat=1)
        # the round-bellied vat, its rolled lip and a cast band below it
        lathe(mb, [(0.0, 0.44), (0.62, 0.44), (0.9, 0.56), (1.08, 0.78), (1.17, 1.02), (1.16, 1.3), (1.08, 1.52), (1.02, 1.62), (1.08, 1.68),
                   (1.1, 1.73), (1.04, 1.76), (0.98, 1.72)], n=36, mat=0)
        ring = np.array([(1.13 * math.cos(t), 1.13 * math.sin(t), 1.42) for t in np.linspace(0, 2 * math.pi, 49)])
        sweep(mb, [(0.022 * math.cos(t), 0.022 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], ring, mat=0)
        # 鋪首銜環: beast masks with hanging rings on either side
        for sx in (-1, 1):
            lathe(mb, [(0.0, -0.13), (0.11, -0.1), (0.14, 0.0), (0.11, 0.1), (0.0, 0.13)], n=12, mat=0,
                  M=T(sx * 1.14, 0, 1.2) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
            loop = np.array([(sx * 1.22, 0.13 * math.cos(t), 1.04 + 0.13 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)])
            sweep(mb, [(0.025 * math.cos(t), 0.025 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], loop, up=(1, 0, 0), mat=0)
        # winter lid of boards with the night's snow lying on it, slumped a little over the lip
        lathe(mb, [(0.0, 1.74), (1.06, 1.74), (1.07, 1.79), (0.0, 1.79)], n=36, mat=2)
        lathe(mb, [(1.09, 1.76), (1.1, 1.8), (1.02, 1.86), (0.8, 1.92), (0.45, 1.96), (0.0, 1.97)], n=36, mat=3)
        return mb.obj('proto_vat', [mats.mat('bronze'), mats.mat('marble'), mats.mat('wood_dark'), mats.mat('snow')], proto_coll())
    return _p('vat', make)


def proto_lion(material='bronze'):
    """Guardian lion on a plinth (simplified seated silhouette); bronze inside, stone at the outer gates."""
    def make():
        mb = MB()
        boxz(mb, -1.0, -0.7, 0, 1.0, 0.7, 1.4, mat=1)
        boxz(mb, -1.1, -0.8, 1.4, 1.1, 0.8, 1.6, mat=1)
        # body
        sil = [(-0.8, 0), (0.7, 0), (0.75, 0.5), (0.55, 1.0), (0.7, 1.5), (0.6, 2.0), (0.3, 2.25), (-0.1, 2.15), (-0.2, 1.7), (-0.75, 1.2), (-0.85, 0.5)]
        from .core import tess
        V = []
        t = 0.75
        for s in (-t, t):
            for a, b in sil:
                V.append((a, s, 1.6 + b))
        V = np.array(V)
        n = len(sil)
        tris = tess(sil)
        F = [(q[2], q[1], q[0]) for q in tris] + [(n + q[0], n + q[1], n + q[2]) for q in tris]
        F += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        mb.add(V, F, mat=0, smooth=False)
        lathe(mb, [(0.45, 3.3), (0.55, 3.55), (0.5, 3.85), (0.3, 4.0), (0.0, 4.05)], c=(0.4, 0, 0), n=12, mat=0)
        return mb.obj('proto_lion_' + material, [mats.mat(material), mats.mat('marble')], proto_coll())
    return _p(('lion', material), make)


def proto_huabiao():
    """华表 (Ming, 承天門 type, ~10 m): octagonal 須彌座 inside a square marble railing with
    corner posts, a stout octagonal shaft (Ø 1 m) wound by a carved dragon (蟠龍) among cloud
    knobs, a curved cloud plate (雲板) piercing the shaft below the top, the round double-lotus
    dew disc (承露盤) and a crouching 犼 on top looking out (local -y)."""
    def make():
        from .core import tess
        mb = MB()
        r = rng(77)
        # railing enclosure (6 x 6 m): posts with lotus caps, rails, low panels
        hw = 2.9
        for cx in (-hw, 0.0, hw):
            for cy in (-hw, 0.0, hw):
                if cx == 0.0 and cy == 0.0:
                    continue
                boxz(mb, cx - 0.12, cy - 0.12, 0.25, cx + 0.12, cy + 0.12, 1.35, mat=0)
                lathe(mb, [(0.0, 1.35), (0.12, 1.35), (0.14, 1.45), (0.1, 1.58), (0.0, 1.66)], n=8, c=(cx, cy, 0), mat=0)
        boxz(mb, -hw - 0.3, -hw - 0.3, 0, hw + 0.3, hw + 0.3, 0.25, mat=0)
        for (a, b) in (((-hw, -hw), (hw, -hw)), ((hw, -hw), (hw, hw)), ((hw, hw), (-hw, hw)), ((-hw, hw), (-hw, -hw))):
            ax, ay = a
            bx, by = b
            for z0, z1, t in ((0.25, 0.42, 0.2), (0.42, 0.98, 0.1), (1.05, 1.16, 0.13)):
                boxz(mb, min(ax, bx) - t / 2, min(ay, by) - t / 2, z0, max(ax, bx) + t / 2, max(ay, by) + t / 2, z1, mat=0)
        # octagonal 須彌座 (lotus-moulded base)
        lathe(mb, [(0.0, 0.25), (1.45, 0.25), (1.45, 0.48), (1.3, 0.58), (1.12, 0.7), (1.0, 0.75), (1.0, 1.25), (1.12, 1.32),
                   (1.28, 1.45), (1.38, 1.6), (1.38, 1.72), (0.0, 1.72)], n=8, mat=0)
        # shaft
        z0s, z1s, R = 1.72, 9.35, 0.5
        cyl(mb, (0, 0, z0s), R, z1s - z0s, n=8, mat=0, r2=0.46)
        # coiling dragon: a tapering tube winding 2.2 turns up the shaft, head near the top
        t = np.linspace(0, 1, 90)
        ang = -math.pi / 2 + t * 2.2 * 2 * math.pi
        zz = z0s + 0.5 + t * (z1s - z0s - 1.7)
        rad = (R - 0.04 * t) + 0.02
        path = np.c_[rad * np.cos(ang), rad * np.sin(ang), zz]
        th = 0.15 - 0.07 * t
        for k in range(len(t) - 1):
            seg = path[k:k + 2]
            w_ = th[k]
            sweep(mb, [(-w_, -w_ * 0.8), (w_, -w_ * 0.8), (w_, w_ * 0.8), (-w_, w_ * 0.8)], seg, mat=0, caps=False)
        hd = path[-1]
        box(mb, (hd[0] * 1.05, hd[1] * 1.05, hd[2] + 0.12), (0.26, 0.26, 0.34), mat=0)
        # cloud knobs scattered on the shaft between the coils
        for k in range(34):
            a = r.uniform(0, 2 * math.pi)
            z = r.uniform(z0s + 0.4, z1s - 1.2)
            c = (R * 0.98 * math.cos(a), R * 0.98 * math.sin(a), z)
            _blob(mb, c, (0.11, 0.11, 0.08), r, mat=0, n=6)
        # cloud plate: a scrolled cloud outline, 2.1 m wide, piercing the shaft, slightly raked
        # (a billowing cloud swept up at both ends like wings - not a straight crossbar)
        xs = np.linspace(-1.05, 1.05, 29)
        top = [(x, 0.4 + 0.12 * math.cos(6.5 * x) + 0.34 * abs(x) ** 1.6) for x in xs]
        bot = [(x, -0.26 + 0.09 * math.cos(5.5 * x + 1) + 0.36 * abs(x) ** 1.8) for x in xs[::-1]]
        poly = top + bot
        tris = tess(poly)
        zc = z1s - 1.25
        for yy, flip in ((-0.07, True), (0.07, False)):
            V = [(x, yy, zc + z) for x, z in poly]
            F = [(q[2], q[1], q[0]) if flip else tuple(q) for q in tris]
            mb.add(V, F, mat=0)
        n = len(poly)
        V = [(x, -0.07, zc + z) for x, z in poly] + [(x, 0.07, zc + z) for x, z in poly]
        mb.add(V, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat=0)
        for sx in (-1, 1):                                    # curled scroll ends
            lathe(mb, [(0.0, -0.09), (0.2, -0.09), (0.24, 0.0), (0.2, 0.09), (0.0, 0.09)], n=10,
                  M=Matrix.Translation((sx * 1.05, 0, zc + 0.62)) @ Matrix.Rotation(math.pi / 2, 4, 'X'), mat=0)
        # 承露盤: double lotus disc
        lathe(mb, [(0.44, z1s), (0.62, z1s + 0.06), (0.78, z1s + 0.16), (0.84, z1s + 0.26), (0.78, z1s + 0.34),
                   (0.84, z1s + 0.42), (0.78, z1s + 0.52), (0.6, z1s + 0.58), (0.0, z1s + 0.58)], n=16, mat=0)
        # 犼: a crouching beast on its haunches, looking out along -y
        zb = z1s + 0.58
        sil = [(0.36, 0.0), (-0.38, 0.0), (-0.42, 0.18), (-0.3, 0.42), (-0.32, 0.66), (-0.22, 0.86), (-0.02, 0.94), (0.12, 0.8),
               (0.16, 0.56), (0.32, 0.38), (0.4, 0.16)]
        tr = tess(sil)
        for xx, flip in ((-0.2, True), (0.2, False)):
            V = [(xx, a, zb + b) for a, b in sil]
            mb.add(V, [(q[2], q[1], q[0]) if flip else tuple(q) for q in tr], mat=0)
        m = len(sil)
        V = [(-0.2, a, zb + b) for a, b in sil] + [(0.2, a, zb + b) for a, b in sil]
        mb.add(V, [(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)], mat=0)
        _blob(mb, (0, -0.2, zb + 0.98), (0.17, 0.2, 0.16), r, mat=0, n=8)     # head
        _blob(mb, (0, -0.36, zb + 0.94), (0.09, 0.1, 0.08), r, mat=0, n=6)    # snout
        for sx in (-1, 1):
            box(mb, (sx * 0.12, -0.3, zb + 0.18), (0.1, 0.14, 0.36), mat=0)    # forelegs
        return mb.obj('proto_huabiao', [mats.mat('marble')], proto_coll())
    return _p('huabiao', make)


def proto_incense():
    """Bronze tripod incense burner (鼎) on a marble base."""
    def make():
        mb = MB()
        # marble pedestal with a moulded top
        boxz(mb, -0.8, -0.8, 0, 0.8, 0.8, 0.75, mat=1)
        boxz(mb, -0.88, -0.88, 0.75, 0.88, 0.88, 0.9, mat=1)
        # three splayed legs ending in hooves (蹄足)
        for k in range(3):
            a = math.radians(90 + 120 * k)
            c, s_ = math.cos(a), math.sin(a)
            sweep(mb, [(0.075 * math.cos(t), 0.075 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8)[:-1]],
                  np.array([(0.36 * c, 0.36 * s_, 1.42), (0.44 * c, 0.44 * s_, 1.12), (0.5 * c, 0.5 * s_, 0.95)]), mat=0, caps=True)
            lathe(mb, [(0.0, 0.9), (0.11, 0.9), (0.1, 0.98), (0.07, 1.02), (0.0, 1.03)], c=(0.5 * c, 0.5 * s_, 0), n=8, mat=0)
        # round belly, everted lip
        lathe(mb, [(0.0, 1.32), (0.3, 1.34), (0.55, 1.48), (0.66, 1.7), (0.62, 1.92), (0.56, 2.0), (0.6, 2.04), (0.66, 2.08),
                   (0.6, 2.1)], n=24, mat=0)
        # two upright loop handles (立耳) on the rim
        for sx in (-1, 1):
            loop = [(sx * 0.5, 0.0, 2.06), (sx * 0.52, 0.0, 2.3), (sx * 0.62, 0.0, 2.42), (sx * 0.76, 0.0, 2.36), (sx * 0.74, 0.0, 2.1)]
            sweep(mb, [(0.045 * math.cos(t), 0.06 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], np.array(loop),
                  up=(0, 1, 0), mat=0, caps=True)
        # domed lid in two tiers with a lion knob (a fat pearl on a stem)
        lathe(mb, [(0.6, 2.1), (0.58, 2.18), (0.48, 2.3), (0.34, 2.36), (0.3, 2.42), (0.24, 2.5), (0.12, 2.54), (0.0, 2.55)], n=24, mat=0)
        lathe(mb, [(0.0, 2.54), (0.06, 2.56), (0.05, 2.62), (0.12, 2.68), (0.13, 2.78), (0.08, 2.86), (0.0, 2.88)], n=12, mat=0)
        # the night's snow: a cap on the lid round the knob, a tuft on the knob, pads on the lips
        lathe(mb, [(0.59, 2.16), (0.55, 2.26), (0.46, 2.35), (0.35, 2.41), (0.3, 2.47), (0.22, 2.56), (0.12, 2.61), (0.0, 2.62)], n=24, mat=2)
        lathe(mb, [(0.125, 2.8), (0.11, 2.86), (0.06, 2.9), (0.0, 2.91)], n=12, mat=2)
        return mb.obj('proto_incense', [mats.mat('bronze'), mats.mat('marble'), mats.mat('snow')], proto_coll())
    return _p('incense', make)


def proto_brazier():
    """火盆: a charcoal brazier - a heavy cast-bronze basin with a thick rolled lip on a squat
    three-legged stand with lion-paw feet and a deep apron, heaped above the rim with glowing
    charcoal, small low flames licking over it.  Set out in the forecourt on a festival night
    so the officials waiting on the 鳌山 could warm their hands."""
    def make():
        mb = MB()
        r = rng(77)
        hexp = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]]
        # stand: three thick cabriole legs ending in paws, a deep apron ring and a stretcher
        for k in range(3):
            a = math.radians(30 + 120 * k)
            c, s_ = math.cos(a), math.sin(a)
            path = np.array([(0.34 * c, 0.34 * s_, 0.6), (0.43 * c, 0.43 * s_, 0.44), (0.47 * c, 0.47 * s_, 0.24),
                             (0.43 * c, 0.43 * s_, 0.1), (0.45 * c, 0.45 * s_, 0.05)])
            for i in range(len(path) - 1):
                rr0, rr1 = (0.075, 0.068, 0.06, 0.055)[i], (0.068, 0.06, 0.055, 0.06)[i]
                d = path[i + 1] - path[i]
                L = float(np.linalg.norm(d))
                cyl(mb, tuple(path[i]), rr0, L, n=8, mat=0, r2=rr1, M=_seg_M(path[i], d))
            # paw: a squat bun with three toes
            lathe(mb, [(0.0, 0.0), (0.1, 0.0), (0.105, 0.035), (0.075, 0.08), (0.0, 0.09)], c=(0.46 * c, 0.46 * s_, 0), n=10, mat=0)
            # mask boss where the leg meets the apron
            lathe(mb, [(0.0, -0.06), (0.07, -0.04), (0.085, 0.0), (0.07, 0.04), (0.0, 0.06)], n=10, mat=0,
                  M=T(0.4 * c, 0.4 * s_, 0.58) @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
        # apron: a thick band the basin sits in
        lathe(mb, [(0.36, 0.5), (0.47, 0.5), (0.5, 0.54), (0.5, 0.62), (0.47, 0.66), (0.36, 0.66)], n=32, mat=0)
        ring = np.array([(0.43 * math.cos(t), 0.43 * math.sin(t), 0.2) for t in np.linspace(0, 2 * math.pi, 25)])
        sweep(mb, [(0.032 * x, 0.032 * y) for x, y in hexp], ring, mat=0)
        # basin: a heavy belly, thick rolled lip, and the inner wall down to the coals
        lathe(mb, [(0.0, 0.6), (0.24, 0.61), (0.42, 0.66), (0.55, 0.75), (0.62, 0.86), (0.66, 0.92), (0.71, 0.94), (0.75, 0.965),
                   (0.74, 1.0), (0.69, 1.01), (0.64, 0.985), (0.6, 0.95), (0.57, 0.9)], n=36, mat=0)
        # cast bands on the belly
        for zb, rb in ((0.72, 0.51), (0.8, 0.585)):
            ring = np.array([(rb * math.cos(t), rb * math.sin(t), zb) for t in np.linspace(0, 2 * math.pi, 37)])
            sweep(mb, [(0.014 * x, 0.014 * y) for x, y in hexp], ring, mat=0)
        # two ring handles hanging from lion masks
        for sx in (-1, 1):
            lathe(mb, [(0.0, -0.07), (0.06, -0.05), (0.075, 0.0), (0.06, 0.05), (0.0, 0.07)], n=10, mat=0,
                  M=Matrix.Translation((sx * 0.6, 0, 0.84)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
            loop = np.array([(sx * 0.66, 0.1 * math.cos(t), 0.76 + 0.1 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)])
            sweep(mb, [(0.018 * x, 0.018 * y) for x, y in hexp], loop, up=(1, 0, 0), mat=0)
        # charcoal heaped above the rim, crusted with lumps
        top = 1.1
        lathe(mb, [(0.6, 0.93), (0.55, 0.99), (0.44, 1.04), (0.28, 1.08), (0.12, top - 0.005), (0.0, top)], n=36, mat=1)
        for _ in range(110):
            rr = 0.58 * math.sqrt(r.random())
            a = r.uniform(0, 2 * math.pi)
            z = top - 0.16 * (rr / 0.58) ** 1.7
            q = r.uniform(0.035, 0.085)
            lathe(mb, [(0.0, -0.5 * q), (q * 0.9, -0.3 * q), (q, 0.15 * q), (q * 0.6, 0.55 * q), (0.0, 0.6 * q)], n=5, mat=1, smooth=False,
                  M=Matrix.Translation((rr * math.cos(a), rr * math.sin(a), z)) @ Matrix.Rotation(r.uniform(0, 6.3), 4, 'Z')
                  @ Matrix.Rotation(r.uniform(-0.6, 0.6), 4, 'X') @ Matrix.Diagonal((1.0, r.uniform(0.6, 1.0), r.uniform(0.6, 1.0), 1.0)))
        # flames: a clump of tongues over the hottest middle of the heap, tall enough to read as
        # fire from across the court (a freshly fed charcoal fire flares half a metre)
        for k in range(11):
            rr = 0.3 * math.sqrt(r.random())
            a = r.uniform(0, 2 * math.pi)
            hk = r.uniform(0.22, 0.5) * (1.0 - 1.6 * rr)
            wk = r.uniform(0.07, 0.12)
            M = (Matrix.Translation((rr * math.cos(a), rr * math.sin(a), top - 0.05 - 0.1 * rr)) @ Matrix.Rotation(r.uniform(-0.25, 0.25), 4, 'X')
                 @ Matrix.Rotation(r.uniform(-0.2, 0.25), 4, 'Y') @ Matrix.Diagonal((wk, wk * r.uniform(0.6, 1.0), hk, 1.0)))
            lathe(mb, [(0.0, 0.0), (0.8, 0.06), (1.0, 0.2), (0.85, 0.4), (0.5, 0.66), (0.18, 0.88), (0.0, 1.0)], n=10, mat=2, M=M)
        return mb.obj('proto_brazier', [mats.mat('bronze'), mats.mat('brazier_coal'), mats.mat('brazier_flame')], proto_coll())
    return _p('brazier', make)


def _seg_M(p0, d):
    """Rotation taking +z to direction d about the point p0 (for cyl segments)."""
    v = Vector(d).normalized()
    q = Vector((0, 0, 1)).rotation_difference(v)
    return T(*p0) @ q.to_matrix().to_4x4() @ T(*(-np.asarray(p0)))


def proto_brazier_smoke():
    """A faint plume of charcoal smoke rising from a brazier and drifting south-east on the
    night air: a soft-edged leaning shell, seen by the camera only."""
    def make():
        mb = MB()
        prof = [(0.0, 1.02), (0.16, 1.05), (0.24, 1.4), (0.36, 2.2), (0.55, 3.2), (0.8, 4.4), (1.05, 5.6), (0.0, 5.8)]
        Msh = Matrix(((1, 0, 0.22, 0), (0, 1, -0.3, 0), (0, 0, 1, 0), (0, 0, 0, 1)))   # drift
        lathe(mb, prof, n=20, mat=0, M=Msh)
        return mb.obj('proto_brazier_smoke', [mats.mat('brazier_smoke')], proto_coll())
    return _p('brazier_smoke', make)


def braziers(name, XY, coll_, power=120.0):
    """Charcoal braziers at XY [(x, y)], each with its fire light, a smoke plume and a ring of
    trodden, half-melted snow where people have stood round it."""
    from . import people
    XY = np.asarray(XY, float).reshape(-1, 2)
    C = coll(name, coll_)
    r = rng(78)
    P = np.c_[XY, np.zeros(len(XY))]
    instance(name + '_set', proto_brazier(), P, quat_z(r.uniform(0, 2 * math.pi, len(P))), None, C)
    sm = instance(name + '_smoke', proto_brazier_smoke(), P, None, r.uniform(0.85, 1.15, len(P)), C)
    camera_only(sm)
    camera_only(proto_brazier_smoke())
    L = bpy.data.lights.new(name + '_fire', 'POINT')
    L.energy = power * LIGHT_SCALE
    L.color = (1.0, 0.4, 0.12)
    L.shadow_soft_size = 0.3
    for i, (x, y) in enumerate(XY):
        lo = bpy.data.objects.new(f'{name}_fire_{i}', L)
        C.objects.link(lo)
        lo.location = (x, y, 1.75)
        people.FOOTFALL.append(('spot', float(x), float(y), 2.3, 0.95))
    return C


def proto_plume(v=0):
    """Kitchen and chimney smoke on a still, freezing night: it climbs, cools, bends over at one level and
    trails away downwind (to the south-east), widening until it is lost.  Unit: about 60 m long, 11 m high."""
    def make():
        r = rng(640 + v)
        n, k = 34, 14
        t = np.linspace(0, 1, n)
        rise = 11.0 * (1 - np.exp(-5.2 * t)) + 1.4 * t
        run = 58.0 * t ** 1.55
        w = np.cumsum(r.normal(0, 0.22, n)) * t
        a = math.radians(-42 + r.uniform(-7, 7))                      # downwind
        P = np.c_[run * math.cos(a) - w * math.sin(a), run * math.sin(a) + w * math.cos(a), rise + 0.35 * np.sin(9 * t + v) * t]
        R = 0.34 + 0.5 * t ** 0.5 + 4.4 * t ** 1.35
        d = np.gradient(P, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        A = np.cross(d, (0.3, 0.9, 0.2))
        A /= np.linalg.norm(A, axis=1)[:, None]
        B = np.cross(d, A)
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        squash = np.interp(t, (0, 0.3, 1), (1.0, 0.8, 0.42))          # under the cold air's lid it spreads flat
        V = P[:, None] + (np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None]) * R[:, None, None]
        V[..., 2] = P[:, None, 2] + (V[..., 2] - P[:, None, 2]) * squash[:, None]
        F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
        UV = [(0.0, t[q // k]) for f in F for q in f]
        mb = MB()
        mb.add(V.reshape(-1, 3), F, UV=UV, mat=0, smooth=True)
        return mb.obj(f'proto_plume_{v}', [mats.mat('plume')], proto_coll())
    return _p(('plume', v), make)


def plumes(name, P, coll_, scale=(0.8, 1.25), seed=8):
    """Smoke trailing from each point P (x, y, z of the louvre or chimney)."""
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    g = r.integers(0, 3, len(P))
    for v in range(3):
        if (g == v).any():
            m = int((g == v).sum())
            camera_only(instance(f'{name}_{v}', proto_plume(v), P[g == v], quat_z(r.normal(0, 0.12, m)), r.uniform(*scale, m), coll_))
            camera_only(proto_plume(v))


def camera_only(ob):
    for a in ('visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter'):
        try:
            setattr(ob, a, False)
        except Exception:
            pass


def objects(name, kind, P, yaw, coll_, scale=None):
    fn = {'vat': proto_vat, 'lion': proto_lion, 'lion_stone': lambda: proto_lion('stone_gray'), 'huabiao': proto_huabiao,
          'incense': proto_incense}[kind]
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    return instance(name, fn(), P, quat_z(yaw), scale, coll_)


# ─────────────────────────────────────────────────────────── 鳌山 lantern mountain
def _tiers(H):
    return max(3, int(H / 2.6))


def _tier_z(k, a, ph, ns):
    """Height fraction where tier k begins at azimuth a: the ledges tilt and wander round the peak
    (never a level ring), as the strata of a painted crag do."""
    if k <= 0:
        return 0.0
    if k >= ns:
        return 1.0
    return (k + 0.24 * math.sin(2 * a + 1.3 * k + ph) + 0.1 * math.sin(5 * a + 2.1 * k + 2 * ph)) / ns


def _tier_r(R, k, a, ph, ns):
    ts = min(k / ns, 1.0)
    base = R * (1 - 0.42 * ts) * max(1 - ts ** 6, 0.0) ** 0.32
    ridges = 1 + 0.2 * math.sin(3 * a + ph) + 0.1 * math.sin(7 * a + 2 * ph) + 0.06 * math.sin(13 * a + 3 * ph)
    tier = 1 + 0.08 * math.sin(2 * a + 1.7 * k + ph) + 0.05 * math.sin(5 * a + 2.9 * k + ph) + 0.09 * math.sin(1.31 * k * k + 2.1 * ph)
    return base * ridges * tier + 0.2


CLIFF = 0.7      # fraction of each tier that is sheer cliff; the rest is the sloping ledge above it


def _crag(R, H, t, a, ph):
    """Radius of a 鳌山 peak at height fraction t and azimuth a: a pillar-like karst peak as in
    青绿山水 painting, built up in tiers - sheer cliff faces ~2.6 m high, each stepping back at a
    tilted ledge, every tier set a little askew - fluted by vertical ridges and gullies (皴)."""
    ns = _tiers(H)
    k = 0
    while k < ns - 1 and t >= _tier_z(k + 1, a, ph, ns):
        k += 1
    z0_, z1_ = _tier_z(k, a, ph, ns), _tier_z(k + 1, a, ph, ns)
    f = (t - z0_) / max(z1_ - z0_, 1e-6)
    r0 = _tier_r(R, k, a, ph, ns)
    if f < CLIFF:
        return r0 * (1 - 0.12 * f / CLIFF)
    q = (f - CLIFF) / (1 - CLIFF)
    return r0 * 0.88 * (1 - q) + _tier_r(R, k + 1, a, ph, ns) * q


def _peak(mb, cx, cy, R, H, r, mat=0, nr=26, nl=15, lean=0.0, ph=0.0, z0=0.0, jitter=0.03):
    """Craggy peak (timber frame dressed in painted silk): one row of vertices at the foot and the
    head of every cliff, so each cliff and each ledge is a single hard-edged facet - one silk panel
    on its frame.  The two rows of a cliff share their jitter, so cliff faces stay sheer planes.
    Each facet carries UVs 0..1 (its panel) and a corner colour (panel random, height, ledge)."""
    ns = _tiers(H)
    rows = []
    for k in range(ns):
        for f in (0.0, CLIFF):
            rows.append((k, f))
    J = 1 + jitter * (r.random((ns, nr)) - 0.5)
    Z = r.random((ns, nr))
    V = []
    for (k, f) in rows:
        for j in range(nr):
            a = 2 * math.pi * (j + 0.5 * (k % 2)) / nr
            dz_ = _tier_z(k + 1, a, ph, ns) - _tier_z(k, a, ph, ns)
            tz = _tier_z(k, a, ph, ns) + f * dz_
            rad = _crag(R, H, min(tz + 1e-4, 1.0), a, ph) * J[k, j]
            if f > 0:
                tz += dz_ * 0.22 * (Z[k, j] - 0.5)          # the cliff heads break unevenly: no two panels alike
            V.append((cx + rad * math.cos(a) + lean * tz * H * 0.1, cy + rad * math.sin(a) * 0.8, z0 + H * tz))
    nl_ = len(rows) - 1
    V.append((cx + lean * H * 0.1, cy, z0 + H + 0.4))
    F, UV, COL = [], [], []
    for i in range(nl_):
        ledge = float(i % 2)
        for j in range(nr):
            a0 = i * nr + j
            a1 = i * nr + (j + 1) % nr
            F.append((a0, a1, a1 + nr, a0 + nr))
            UV += [(0, 0), (1, 0), (1, 1), (0, 1)]
            c = (r.random(), i / max(nl_, 1), ledge, 1.0)
            COL += [c] * 4
    top = len(V) - 1
    for j in range(nr):
        F.append((nl_ * nr + j, nl_ * nr + (j + 1) % nr, top))
        UV += [(0, 0), (1, 0), (0.5, 1)]
        COL += [(r.random(), 1.0, 0.0, 1.0)] * 3
    mb.add(V, F, UV=UV, mat=mat, smooth=False, col=np.array(COL, np.float32))   # flat facets: hard-edged rock planes (斧劈皴)
    return J


def _jit(J, k, a):
    """The panel jitter of tier k of a peak at azimuth a (between its two framing vertices)."""
    ns, nr = J.shape
    k = min(k, ns - 1)
    t = (a % (2 * math.pi)) * nr / (2 * math.pi) - 0.5 * (k % 2)
    j0 = int(math.floor(t))
    f = t - j0
    return J[k, j0 % nr] * (1 - f) + J[k, (j0 + 1) % nr] * f


def _ellipsoid(mb, c, sc, mat, n=14, M=None):
    prof = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 9)]
    Mx = Matrix.Translation(c) @ Matrix.Diagonal((sc[0], sc[1], sc[2], 1.0))
    lathe(mb, prof, n=n, mat=mat, M=(M @ Mx) if M is not None else Mx)


AOSHAN_HS = 8.0     # height of the 鳌 shell dome above its rim (a carapace, not a stage)
AOSHAN_VRIM = [20.0]  # arc length (m) from the crown of the shell to its rim, set by _turtle
AOSHAN_HP = 0.42    # profile exponent: < 0.5 rises steeply at the rim like a carapace


def _shell_h(px_, py_, x, y, a, bb, hs=AOSHAN_HS):
    rr2 = ((px_ - x) / a) ** 2 + ((py_ - y) / bb) ** 2
    return 0.55 + hs * max(1 - rr2, 0.0) ** AOSHAN_HP if rr2 < 1 else 0.0


AOSHAN_LAY = {}       # carapace layout shared by the shell mesh and its material (set by _turtle)


def _scute_layout(L_rim, VR):
    """Scutes of the 鳌's carapace: a ring of marginal plates round the rim (Nm of them, a nuchal
    plate at the front centre), a ring of big costal plates above them (one over every two
    marginals, a seam on the centre line) and the vertebral plates under the mountain."""
    Nm = 2 * max(6, int(round(L_rim / 8.8)))
    return dict(L=float(L_rim), VR=float(VR), Nm=Nm, Nc=Nm // 2, MH=3.0, CH=7.0)


def _scute_e(u, v, rr, lay):
    """numpy twin of the material's scute field: distance (m, on the surface) from a point at u (m
    round the rim from the front centre), v (m of arc down from the crown), on the ring of relative
    radius rr, to the nearest seam."""
    L, Nm, Nc, MH, CH = lay['L'], lay['Nm'], lay['Nc'], lay['MH'], lay['CH']
    vr = lay['VR'] - v
    un = u / L
    fm = np.mod(un * Nm + 0.5, 1.0)
    fc_ = np.mod(un * Nc, 1.0)
    fv = np.mod(un * Nc + 0.5, 1.0)
    em = np.minimum(np.minimum(fm, 1 - fm) * (L / Nm) * rr, np.minimum(vr, MH - vr))
    ec = np.minimum(np.minimum(fc_, 1 - fc_) * (L / Nc) * rr, np.minimum(vr - MH, MH + CH - vr))
    ev = np.minimum(np.minimum(fv, 1 - fv) * (L / Nc) * rr, vr - MH - CH)
    return np.where(vr < MH, em, np.where(vr < MH + CH, ec, ev))


def _turtle(name, x, y, a, bb, C, r, hs=AOSHAN_HS):
    """The 鳌 carrying the mountain: a lantern-skin carapace (domed jade-silk scutes with gilt
    borders and growth rings, lit from inside), front flippers, and a dragon-turtle head on a
    raised neck toward -y (the approach)."""
    mb = MB()
    prof = lambda q: 0.55 + hs * np.maximum(1 - q ** 2, 0.0) ** AOSHAN_HP
    Rm = 0.5 * (a + bb)
    # rings spaced evenly in arc down the dome, points spaced evenly in arc round each ring, so
    # the scutes keep their true size on the steep rim and on the narrow front alike
    qf = np.linspace(0.0, 1.0, 2001)
    sf = np.r_[0.0, np.cumsum(np.hypot(np.diff(qf) * Rm, np.diff(prof(qf))))]
    VR = float(sf[-1])
    nr = max(24, int(VR / 0.25))
    vk = np.linspace(0.0, VR, nr)
    rho = np.interp(vk, sf, qf)
    ph = np.linspace(0.0, 2 * math.pi, 4001)
    th_ = ph - math.pi / 2                                       # phase 0 at the front centre (-y)
    ds = np.hypot(a * np.sin(th_), bb * np.cos(th_))
    sl = np.r_[0.0, np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(ph))]
    L_rim = float(sl[-1])
    lay = _scute_layout(L_rim, VR)
    AOSHAN_LAY.clear()
    AOSHAN_LAY.update(lay)
    AOSHAN_VRIM[0] = VR
    nt = int(L_rim / 0.25) // 4 * 4
    un = np.arange(nt) / nt
    th = np.interp(un * L_rim, sl, th_)
    fm = np.mod(un * lay['Nm'] + 0.5, 1.0)
    RR, TH = np.meshgrid(rho, th, indexing='ij')
    UN = np.broadcast_to(un, RR.shape)
    # each marginal plate bulges a little at the rim, so the edge of the shell is scalloped
    sc = 1 + 0.012 * (1 - np.cos(2 * math.pi * fm))[None, :] * np.clip((RR - 0.85) / 0.15, 0, 1) ** 2
    P = np.stack([x + a * RR * sc * np.cos(TH), y + bb * RR * sc * np.sin(TH), prof(RR)], -1)
    # domed scutes: every plate swells to a broad crown and sinks into a groove at its seams
    E = _scute_e(UN * L_rim, vk[:, None] + 0 * UN, RR, lay)
    dk = np.gradient(P, axis=0)
    dj = (np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)) * 0.5
    Nn = np.cross(dj, dk)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-9)
    out_ = np.stack([P[..., 0] - x, P[..., 1] - y, np.full(P.shape[:2], 1.0)], -1)   # outward and up
    Nn[np.einsum('ijk,ijk->ij', Nn, out_) < 0] *= -1
    t_ = np.clip(E / 1.7, 0, 1)
    disp = 0.42 * t_ * t_ * (3 - 2 * t_) - 0.07 * (1 - np.clip(E / 0.13, 0, 1))
    disp *= np.clip(vk / 2.0, 0, 1)[:, None]                     # (none at the crown, under the mountain)
    P = P + Nn * disp[..., None]
    V = P.reshape(-1, 3).tolist()
    F, UV, COL = [], [], []
    for i in range(nr - 1):
        for j in range(nt):
            j1 = (j + 1) % nt
            F.append((i * nt + j, i * nt + j1, (i + 1) * nt + j1, (i + 1) * nt + j))
            u0, u1 = un[j] * L_rim, (un[j] + 1.0 / nt) * L_rim
            UV += [(u0, vk[i]), (u1, vk[i]), (u1, vk[i + 1]), (u0, vk[i + 1])]
            COL += [(rho[i], 0, 0, 1), (rho[i], 0, 0, 1), (rho[i + 1], 0, 0, 1), (rho[i + 1], 0, 0, 1)]
    base = len(V)
    for j in range(nt):                                          # skirt down to the paving
        V.append((x + a * 1.02 * math.cos(th[j]), y + bb * 1.02 * math.sin(th[j]), 0.0))
    o = (nr - 1) * nt
    vs = VR + 0.6
    for j in range(nt):
        j1 = (j + 1) % nt
        F.append((o + j, o + j1, base + j1, base + j))
        u0, u1 = un[j] * L_rim, (un[j] + 1.0 / nt) * L_rim
        UV += [(u0, VR), (u1, VR), (u1, vs), (u0, vs)]
        COL += [(1, 0, 0, 1)] * 4
    mb.add(V, F, UV=UV, mat=0, smooth=True, col=COL)
    yf = y - bb
    # neck rising from under the shell, head looking out and a little up
    path = np.array([(x, yf + 4.5, 1.6), (x, yf + 1.4, 2.6), (x, yf - 1.6, 3.5), (x, yf - 3.9, 4.0)])
    for k in range(len(path) - 1):
        rad = (2.0 - 0.28 * k) * 1.45
        ring = [(rad * math.cos(t), rad * 0.85 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
        sweep(mb, ring, path[k:k + 2], up=(0, 0, 1), mat=2, caps=False, smooth=True)
    # the head is built at its old size and then enlarged about the end of the neck, so it reads
    # as the beast carrying the mountain from across the forecourt
    HEAD_K, pivot = 1.65, np.array((x, yf - 3.9, 4.0))
    k_head = len(mb.V)
    hx, hy, hz = x, yf - 6.0, 4.5
    _ellipsoid(mb, (hx, hy, hz), (1.85, 3.0, 1.45), 2)                # skull
    _ellipsoid(mb, (hx, hy - 2.7, hz + 0.05), (1.25, 1.55, 0.8), 2)   # upper snout
    _ellipsoid(mb, (hx, hy - 3.95, hz + 0.25), (0.95, 0.55, 0.55), 2) # flared nose pad
    # jaws thrown open: the lower jaw dropped and thrust forward, a red mouth and tongue inside
    Mj = Matrix.Translation((hx, hy - 1.0, hz - 0.95)) @ Matrix.Rotation(0.3, 4, 'X')
    _ellipsoid(mb, (0, -1.5, 0), (1.15, 2.2, 0.4), 2, M=Mj)
    _ellipsoid(mb, (hx, hy - 2.3, hz - 0.5), (0.95, 1.7, 0.42), 5)
    _ellipsoid(mb, (hx, hy - 2.9, hz - 0.78), (0.42, 1.0, 0.14), 5)
    cone = [(0.0, 0.0), (0.12, 0.0), (0.1, 0.25), (0.05, 0.6), (0.0, 1.0)]
    flip = []
    for sx in (-1, 1):
        for (fx, fy, fz, L_, dn) in ((0.72, -3.7, -0.3, 0.75, True), (0.42, -4.0, -0.22, 0.45, True), (0.82, -3.35, -1.35, 0.6, False)):
            Mf = Matrix.Translation((hx + sx * fx, hy + fy, hz + fz)) @ Matrix.Rotation(math.pi if dn else 0.0, 4, 'X') @ \
                Matrix.Diagonal((1.0, 1.0, L_, 1.0))
            lathe(mb, cone, n=7, mat=4, M=Mf)                                                 # fangs
        # angry brows: heavy gilt ridges sloping down to the nose, over bulging eyes (separate objects)
        Mb_ = Matrix.Translation((hx + sx * 1.05, hy - 1.3, hz + 1.25)) @ Matrix.Rotation(-sx * 0.5, 4, 'Y') @ Matrix.Rotation(0.25, 4, 'X')
        _ellipsoid(mb, (0, 0, 0), (0.85, 0.55, 0.22), 2, n=10, M=Mb_)
        _ellipsoid(mb, (hx + sx * 0.62, hy - 4.05, hz + 0.42), (0.2, 0.16, 0.15), 5)       # nostrils
        # branching antlers sweeping back
        sweep(mb, [(0.17 * math.cos(t), 0.17 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]],
              np.array([(hx + sx * 0.8, hy + 0.3, hz + 1.2), (hx + sx * 1.2, hy + 1.4, hz + 2.2), (hx + sx * 1.4, hy + 2.7, hz + 2.7),
                        (hx + sx * 1.3, hy + 3.7, hz + 2.75)]), mat=1, caps=True)
        sweep(mb, [(0.11 * math.cos(t), 0.11 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6)[:-1]],
              np.array([(hx + sx * 1.25, hy + 1.6, hz + 2.3), (hx + sx * 1.8, hy + 1.9, hz + 2.9), (hx + sx * 1.95, hy + 2.4, hz + 3.3)]),
              mat=1, caps=True)
        # long whiskers curling out from the snout
        sweep(mb, [(0.07 * math.cos(t), 0.07 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 5)[:-1]],
              np.array([(hx + sx * 1.0, hy - 3.6, hz + 0.1), (hx + sx * 2.0, hy - 3.9, hz - 0.2), (hx + sx * 2.8, hy - 3.4, hz - 0.8),
                        (hx + sx * 3.1, hy - 2.6, hz - 1.0)]), mat=2, caps=True)
        # front flippers, splayed on the paving
        Mf = Matrix.Translation((x + sx * a * 0.55, yf + 0.8, 0.75)) @ Matrix.Rotation(sx * 0.62, 4, 'Z') @ Matrix.Rotation(-0.12, 4, 'X')
        flip.append(Mf)
    # flame-like mane: broad tapering gilt spikes fanned back along the head and neck
    def spike(base_, tip_, r0, flat, mat):
        d_ = np.asarray(tip_, float) - np.asarray(base_, float)
        L_ = float(np.linalg.norm(d_))
        q_ = Vector(d_ / L_).to_track_quat('Z', 'Y').to_matrix().to_4x4()
        lathe(mb, [(0.0, 0.0), (r0, 0.0), (r0 * 0.8, 0.3 * L_), (r0 * 0.35, 0.7 * L_), (0.0, L_)], n=8, mat=mat,
              M=Matrix.Translation(tuple(base_)) @ q_ @ Matrix.Diagonal((1.0, flat, 1.0, 1.0)))
    for k in range(9):
        t = (k - 4) / 4.0
        base_ = np.array((hx + t * 1.5, hy + 1.4 + abs(t) * 0.4, hz + 1.0 - abs(t) * 0.5))
        spike(base_, base_ + np.array((t * 1.3, 2.3, 1.4 - abs(t) * 0.9)), 0.42, 0.35, 1)
    # (no beard: scaled with the head its strands reached the paving and read as spindly legs)
    def head_xf(p_):
        return tuple(pivot + (np.asarray(p_, float) - pivot) * HEAD_K)
    for i_ in range(k_head, len(mb.V)):
        mb.V[i_] = (pivot + (mb.V[i_].astype(np.float64) - pivot) * HEAD_K).astype(np.float32)
    for Mf in flip:                                   # thick, short flippers pressed into the snow, built after the scaling
        _ellipsoid(mb, (0, 0, 0), (2.2, 4.0, 1.15), 2, M=Matrix.Translation((0, 0, -0.3)) @ Mf)
        for cx in (-1.25, -0.42, 0.42, 1.25):                # four gilt claws gripping the paving
            Mc = Mf @ Matrix.Translation((cx, -3.55 + 0.3 * abs(cx), -0.55)) @ Matrix.Rotation(math.pi / 2 + 0.4, 4, 'X')
            lathe(mb, [(0.0, 0.0), (0.26, 0.0), (0.2, 0.4), (0.09, 0.8), (0.0, 1.05)], n=8, mat=1, M=Mc)
    # bulging eyes: each its own object, gazing out and down the approach (local -y)
    em = MB()
    _ellipsoid(em, (0, 0, 0), (0.5, 0.5, 0.5), 0, n=18)
    eye_me = em.mesh(name + '_eye')
    eye_me.materials.append(mats.mat('aoshan_eye'))
    for sx in (-1, 1):
        eo = bpy.data.objects.new(f'{name}_eye_{sx}', eye_me)
        C.objects.link(eo)
        eo.location = head_xf((hx + sx * 1.22, hy - 1.5, hz + 0.72))
        eo.rotation_euler = (-0.15, 0.0, sx * 0.46)
        eo.scale = (0.82,) * 3                     # (set deep under the brows: no goggling cartoon stare)
    mb.obj(name + '_turtle', [mats.mat('turtle_lantern'), mats.mat('gold'), mats.mat('turtle'), mats.mat('window_warm'),
                              mats.mat('marble'), mats.mat('verm')], C)
    hang(name + '_mouth_pearl', [head_xf((hx, hy - 2.9, hz - 0.15))], C, 'shadeng', 'white', 0.62 * HEAD_K, 93, power=60.0)
    # fire in the open jaws, lighting the fangs, the tongue and the underside of the snout
    light_rig(name + '_mouth_fire', np.array([head_xf((hx, hy - 2.2, hz - 0.45))]), C, (1.0, 0.38, 0.1), 220.0)


def aoshan(name, x, y, coll_, w=44.0, d=18.0, h=24.0, seed=11):
    """Ming Lantern-Festival 鳌山灯 (after 《明宪宗元宵行乐图》: 结彩为山, 叠灯万盏): craggy peaks of
    青绿山水 painted silk on timber frames, standing on a giant lantern turtle and built up in strata
    of lanterns of many shapes - gauze, palace, lotus, tube, ball, gourd and carp lanterns - hung from
    poles that follow the ledges; little pines in the gullies, lattice pavilions and immortals."""
    C = coll(name, coll_)
    r = rng(seed)
    mb = MB()
    a_, b_ = w / 2 + 3.0, d / 2 + 4.0
    _turtle(name, x, y, a_, b_, C, r)
    z0 = 1.6
    # peaks: (dx, dy, base radius, height)
    # an asymmetric massif, not a pyramid: the summit off the axis to the west, a tall eastern
    # peak, a low western shoulder, lesser peaks stepping down unevenly
    peaks = [(-2.5, 1.5, 7.4, h * 0.96), (-13.0, 0.5, 5.4, h * 0.56), (11.5, 1.0, 6.0, h * 0.8), (-18.8, 0.0, 3.6, h * 0.34),
             (18.4, 0.5, 3.8, h * 0.47), (-7.0, -4.0, 3.9, h * 0.28), (6.0, -3.5, 4.1, h * 0.4)]
    phs = r.uniform(0, 2 * math.pi, len(peaks))
    # slender rock spires (as in the painted 鳌山: 奇峰) in the saddles between the peaks, so the
    # skyline is jagged rather than a row of cones
    spires = [(-8.0, 3.5, 2.4, h * 0.64), (4.5, 4.0, 2.2, h * 0.86), (-17.5, 2.5, 2.0, h * 0.44), (16.5, 3.0, 2.1, h * 0.62),
              (-3.6, -2.0, 1.8, h * 0.42), (2.6, -1.5, 1.7, h * 0.5)]
    allp = peaks + spires
    phs = np.r_[phs, r.uniform(0, 2 * math.pi, len(spires))]
    Js = []
    for (dx, dy, R, H), ph in zip(allp, phs):
        Js.append(_peak(mb, x + dx, y + dy, R, H, r, mat=0, nr=max(8, int(1.1 * R + 5)), ph=ph, z0=z0, jitter=0.2))
    # 叠灯: a row of full-size lanterns hung before each cliff, from poles along the ledge above;
    # the gullies left to pines and painted rock, the side-on edges bare (no lanterns against the sky)
    lan_pts, lan_out, lan_cols, rows_, pine_pts = [], [], [], [], []
    for pi_, ((dx, dy, R, H), ph) in enumerate(zip(allp, phs)):
        ns = _tiers(H)
        for k in range(ns):
            if (k + 0.4) / ns * H > H - 1.4:
                break
            n = max(3, int(2 * math.pi * _crag(R, H, (k + 0.4) / ns, 0.0, ph) / r.uniform(0.82, 1.05)))
            seg_ = []
            # two or three strings of lamps down every cliff (叠灯), each on its own pole
            fr = (0.56, 0.2) if r.random() < 0.55 else (0.72, 0.42, 0.1)
            for j in range(n * len(fr)):
                row, jj = divmod(j, n)
                a = (jj + 0.5 * (k % 2) + 0.5 * (row % 2)) / n * 2 * math.pi + r.uniform(-0.06, 0.06)
                ca, sa = math.cos(a), math.sin(a)
                if row > 0 and jj == 0:
                    if len(seg_) > 1:
                        rows_.append(seg_)
                    seg_ = []
                # hung partway up this tier's cliff, wherever the tilted ledge puts it at this azimuth
                tz0, tz1 = _tier_z(k, a, ph, ns), _tier_z(k + 1, a, ph, ns)
                zz = (tz0 + fr[row] * CLIFF * (tz1 - tz0)) * H + r.uniform(-0.12, 0.12)
                rad = _crag(R, H, zz / H, a, ph) * _jit(Js[pi_], k, a)
                gully = math.sin(3 * a + ph) < -0.55
                if gully or abs(ca) > 0.86 or (sa > 0.35 and r.random() < 0.5):
                    if len(seg_) > 1:
                        rows_.append(seg_)
                    seg_ = []
                    if gully and zz < H - 2.0 and r.random() < 0.3:
                        pine_pts.append((x + dx + (rad - 0.25) * ca, y + dy + (rad - 0.25) * sa * 0.8, z0 + zz + 0.5))
                    continue
                px = x + dx + (rad + 0.45) * ca
                py = y + dy + (rad + 0.45) * sa * 0.8
                if z0 + zz < _shell_h(px, py, x, y, a_, b_) + 0.8:
                    continue
                lan_pts.append((px, py, z0 + zz))
                o_ = np.array((ca, sa * 0.8))
                lan_out.append(o_ / np.linalg.norm(o_))
                seg_.append((x + dx + (rad + 0.5) * ca, y + dy + (rad + 0.5) * sa * 0.8, z0 + zz + 0.75))
                cr = r.random()
                lan_cols.append('red' if cr < 0.48 else 'yellow' if cr < 0.8 else 'white' if cr < 0.95 else 'green')
            if len(seg_) > 1:
                rows_.append(seg_)
    # pavilions: summit, the two flanking peaks and the outer shoulders - open 格扇 pavilions lit
    # from inside, red columns and railings, a palace lantern under each eave corner
    from .roof import Roof, roof_mats
    rb = MB()
    lb = MB()
    pav = [(x + dx_, y + dy_, z0 + H_ + 0.4 * k_, k_) for (dx_, dy_, _, H_), k_ in zip(peaks[:5], (1.0, 0.6, 0.75, 0.45, 0.55))]
    corner = []
    for (px_, py_, pz, k) in pav:
        hw_ = 2.2 * k
        boxz(mb, px_ - hw_, py_ - hw_, pz - 0.6 * k, px_ + hw_, py_ + hw_, pz, mat=2)
        for sx in (-1, 1):
            for sy in (-1, 1):
                cyl(mb, (px_ + sx * 1.6 * k, py_ + sy * 1.6 * k, pz), 0.15 * k, 3.0 * k, n=8, mat=3)
        s_, zb_, zt_ = 1.5 * k, pz + 0.12 * k, pz + 2.5 * k
        nl = 4 if k > 0.8 else 3
        for (ux, uy, nx, ny) in ((1, 0, 0, -1), (0, 1, 1, 0), (-1, 0, 0, 1), (0, -1, -1, 0)):
            cx_, cy_ = px_ + nx * s_, py_ + ny * s_
            V = [(cx_ - ux * s_, cy_ - uy * s_, zb_), (cx_ + ux * s_, cy_ + uy * s_, zb_), (cx_ + ux * s_, cy_ + uy * s_, zt_), (cx_ - ux * s_, cy_ - uy * s_, zt_)]
            lb.add(V, [(0, 1, 2, 3)], UV=[(0, 0), (nl, 0), (nl, 1), (0, 1)], mat=0)
            # lintel and sill, then the railing round the platform edge
            boxz(mb, min(V[0][0], V[1][0]) - 0.06 * k * abs(uy), min(V[0][1], V[1][1]) - 0.06 * k * abs(ux), zt_,
                 max(V[0][0], V[1][0]) + 0.06 * k * abs(uy), max(V[0][1], V[1][1]) + 0.06 * k * abs(ux), zt_ + 0.3 * k, mat=3)
            ex, ey = px_ + nx * (hw_ - 0.1 * k), py_ + ny * (hw_ - 0.1 * k)
            boxz(mb, ex - ux * hw_ - 0.05 * k * abs(nx), ey - uy * hw_ - 0.05 * k * abs(ny), pz + 0.62 * k,
                 ex + ux * hw_ + 0.05 * k * abs(nx), ey + uy * hw_ + 0.05 * k * abs(ny), pz + 0.7 * k, mat=3)
            for q in np.linspace(-1, 1, 9 if k > 0.8 else 7):
                cyl(mb, (ex + ux * hw_ * q, ey + uy * hw_ * q, pz), 0.035 * k, 0.66 * k, n=5, mat=3)
            corner.append((px_ + (nx - ny) * 2.55 * k, py_ + (ny + nx) * 2.55 * k, pz + 3.15 * k))
        Roof('zanjian', 2.7 * k, 2.7 * k, 0.0, 0.8, scale=0.4 * k, finial=True, beasts=0).build(rb, M=T(px_, py_, pz + 3.2 * k))
    rb.obj(name + '_pavroof', roof_mats('y'), C)
    lob = lb.obj(name + '_pavlattice', [mats.mat('leaf_door')], C)
    lob['glow'] = 2.6
    hang(name + '_pav_corner', np.array(corner), C, 'gongdeng', 'red', 0.4, seed + 21, power=6.0)
    # a lamp inside every pavilion: the lattice glows and its columns stand dark against it
    light_rig(name + '_pav_in', np.array([(px_, py_, pz + 1.4 * k) for (px_, py_, pz, k) in pav]), C, (1.0, 0.5, 0.22), 30.0)
    ob_ = mb.obj(name + '_mass', [mats.mat('aoshan_silk'), mats.mat('aoshan_pine'), mats.mat('paint'), mats.mat('verm')], C)
    ob_['glow'] = 0.35
    P = np.array(lan_pts)
    O = np.array(lan_out)
    cols = np.array(lan_cols)
    # (big enough to read as lanterns of different kinds from the far side of the forecourt,
    # not as a string of points of light)
    sizes = (0.62, 0.82, 1.08)
    size = r.choice(sizes, len(P), p=[0.4, 0.4, 0.2])
    kinds = list(LANTERN_KINDS)
    kd_p = {'shadeng': 0.35, 'gongdeng': 0.2, 'lotus': 0.12, 'tong': 0.1, 'ball': 0.1, 'gourd': 0.07, 'fish': 0.06}
    kind = r.choice(kinds, len(P), p=[kd_p[k_] for k_ in kinds])
    n_ = 0
    for kd in kinds:
        for c in ('red', 'yellow', 'white', 'green'):
            for sz in sizes:
                sel = (cols == c) & (size == sz) & (kind == kd)
                if sel.any():
                    hang(f'{name}_lan_{kd}_{c}_{int(sz * 100)}', P[sel] + np.array([0, 0, 0.75]), C, kd,
                         ('red' if (kd == 'gongdeng' and c == 'green') else c), sz, seed + zlib.crc32((c + kd).encode()) % 100 + int(sz * 10), power=0.0,
                         gain=1.3)
                    n_ += int(sel.sum())
    # the lanterns hang from red-lacquered beams that follow the strata, carried on posts standing
    # on the ledge below: the mountain is a built frame, and the lamps visibly hang from something
    pm_ = MB()
    ring8 = [(0.1 * math.cos(t_), 0.085 * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 9)[:-1]]
    for seg_ in rows_:
        sweep(pm_, ring8, np.array(seg_), mat=0, caps=True)
        for q in seg_[::2]:
            cyl(pm_, (q[0], q[1], q[2] - 2.1), 0.07, 2.1, n=6, mat=0)
    pm_.obj(name + '_poles', [mats.mat('verm')], C)
    # big feature lanterns on the lower ledges
    low = np.where((P[:, 2] < h * 0.45) & (O[:, 1] < 0.2))[0]
    big = r.choice(low, min(12, len(low)), replace=False)
    hang(f'{name}_lan_big', P[big] + np.c_[O[big] * 0.7, np.full(len(big), 1.7)], C, 'gongdeng', 'red', 1.1, seed + 7, power=0.0, gain=2.0)
    # little pines lodged in the gullies (as in the painting), dark against the lanterns
    pine_pts = np.array(pine_pts)
    pv = r.integers(0, 3, len(pine_pts))
    for v in range(3):
        sel = pv == v
        if sel.any():
            instance(f'{name}_pines_{v}', proto_pine(v), pine_pts[sel], quat_z(r.uniform(0, 2 * math.pi, int(sel.sum()))),
                     r.uniform(0.15, 0.24, int(sel.sum())), C)
    # immortals (仙人) on the ledges: painted figures, larger than life, facing out
    from .figures import official
    imm, iyaw = [], []
    for k in range(200):
        if len(imm) >= 26:
            break
        pi_ = int(r.choice(len(peaks), p=np.array([3, 2, 2, 1, 1, 1, 1]) / 11))
        dx, dy, R, H = peaks[pi_]
        ph = phs[pi_]
        a = -math.pi / 2 + r.uniform(-1.3, 1.3) + (math.pi if r.random() < 0.3 else 0.0)
        ns = _tiers(H)
        k = int(r.integers(max(0, int(0.15 * ns)), max(1, int(0.7 * ns))))
        if k >= ns - 1:
            continue
        # standing on the ledge between this tier's cliff head and the next cliff's foot
        tz0, tz1 = _tier_z(k, a, ph, ns), _tier_z(k + 1, a, ph, ns)
        r_head = _tier_r(R, k, a, ph, ns) * 0.88 * _jit(Js[pi_], k, a)
        r_foot = _tier_r(R, k + 1, a, ph, ns) * _jit(Js[pi_], k + 1, a)
        rad = 0.5 * (r_head + r_foot)
        t = tz0 + CLIFF * (tz1 - tz0) + 0.5 * (1 - CLIFF) * (tz1 - tz0)
        p_ = (x + dx + rad * math.cos(a), y + dy + rad * math.sin(a) * 0.8, z0 + t * H - 0.05)
        if p_[2] < _shell_h(p_[0], p_[1], x, y, a_, b_) + 0.2:
            continue
        imm.append(p_)
        iyaw.append(a + math.pi / 2)
    imm = np.array(imm)
    var = r.integers(0, 3, len(imm))
    for v in range(3):
        sel = var == v
        if sel.any():
            instance(f'{name}_immortals_{v}', official(('gong', 'behind', 'point')[v]), imm[sel], quat_z(np.array(iyaw)[sel]), np.full(int(sel.sum()), 1.35), C,
                     attrs={'pcol': r.choice([0.1, 0.3, 0.55, 0.7, 0.85], int(sel.sum()))})
    _aoshan_extras(name, x, y, w, d, h, C, r)
    # light: the candle in every other lantern, so each warms its own patch of the painted cliff
    # behind it and the silk between stays dark
    lit = r.random(len(P)) < 0.45
    LP = P[lit] + np.c_[O[lit] * 0.05, 0.75 - 0.62 * size[lit]]
    light_rig(f'{name}_lights', LP, C, (1.0, 0.44, 0.17), 9.0)       # (dim enough that the 青绿 painting keeps its colour)
    print('[aoshan] lanterns', n_, 'lights', int(lit.sum()), 'pines', len(pine_pts))
    # festoons: lantern strings draped between the peaks across the front
    pts = []
    for k in range(1, 3):
        zz = z0 + 3.4 + k * 3.4
        ww = w * (0.95 - k * 0.2)
        for t in np.linspace(-0.5, 0.5, 11):
            pts.append((x + t * ww, y - d * 0.5 - 0.6 + k * 1.2, zz + 0.9 - 1.0 * math.cos(t * math.pi * 5) ** 2))
    hang(name + '_festoon', np.array(pts), C, 'shadeng', 'red', 0.62, seed + 1, power=10.0)
    # the lantern mountain floods the plaza: broad soft area lights on each face (camera-invisible)
    # (kept in proportion to the mountain's own glow, so the snow it lights never outshines it)
    # The south face stands clear of the shell's rim, tipped 26 degrees down so its spill lies on the
    # snow in front and the ranks flanking it - the warm footprint of ten thousand candles against
    # the blue moonlit plaza; kept compact (the densest lanterns at the mountain's heart) so the
    # watching officials throw readable shadows toward the approach.  The north face washes the
    # 午门 across the forecourt.
    rx = bpy.data.collections.new(name + '_wash_rx')
    for on in [name + '_turtle'] + [f'{name}_eye_{sx}' for sx in (-1, 1)]:
        rx.objects.link(bpy.data.objects[on])
    for co in rx.collection_objects:
        co.light_linking.link_state = 'EXCLUDE'
    for side, loc, rot, sz, power in (('S', (x, y - b_ - 2.5, h * 0.4), (-math.pi / 2 + 0.45, 0, 0), (w * 0.42, h * 0.28), 30000.0),
                                      ('N', (x, y + d / 2 + 1.5, h * 0.34), (math.pi / 2 - 0.08, 0, 0), (w * 0.85, h * 0.55), 32000.0),
                                      ('E', (x + a_ + 0.5, y, h * 0.28), (0, -math.pi / 2 + 0.35, 0), (h * 0.5, d * 1.1), 6500.0),
                                      ('W', (x - a_ - 0.5, y, h * 0.28), (0, math.pi / 2 - 0.35, 0), (h * 0.5, d * 1.1), 6500.0)):
        L = bpy.data.lights.new(f'{name}_wash_{side}', 'AREA')
        L.shape = 'RECTANGLE'
        L.size, L.size_y = sz
        L.energy = power
        L.color = (1.0, 0.56, 0.3)
        lo = bpy.data.objects.new(f'{name}_wash_{side}', L)
        C.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = rot
        lo.visible_camera = False
        lo.visible_glossy = False
        # (flagged off the 鳌 itself: a few metres from the light, its head and shell blew out to a
        # cream cut-out; the beast keeps its own glow, the mouth fire, the moon and the crag lamps)
        lo.light_linking.receiver_collection = rx
    return C


def m_turtle_lantern(name):
    """鳌 shell: a lantern of deep jade silk stretched over the carapace frame - marginal, costal
    and vertebral scutes laid out as on a tortoise (AOSHAN_LAY, shared with the domed mesh), each
    inked dark at its seam, edged with a gilt border, its growth rings inked toward its crown and
    the candle glow pooled in its middle.
    Mesh: UV = (m round the rim from the front centre, m of arc down from the crown); Col.r = the
    ring's relative radius."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.geom('Position')
    uvs = b.sep(b.coord('UV'))
    lay = AOSHAN_LAY or _scute_layout(110.0, 20.0)
    L, Nm, Nc, MH, CH = lay['L'], lay['Nm'], lay['Nc'], lay['MH'], lay['CH']
    rr = b.sep(b.attr('Col'))[0]
    vr = b.math('SUBTRACT', lay['VR'], uvs[1])
    un = b.math('DIVIDE', uvs[0], L)

    def plates(n, off, w):
        f = b.math('FRACT', b.math('ADD', b.math('MULTIPLY', un, n), off))
        lat = b.math('MULTIPLY', b.math('MINIMUM', f, b.math('SUBTRACT', 1.0, f)), b.math('MULTIPLY', rr, w))
        return lat, b.math('FLOOR', b.math('ADD', b.math('MULTIPLY', un, n), off))
    lm, im = plates(Nm, 0.5, L / Nm)
    lc, ic = plates(Nc, 0.0, L / Nc)
    lv, iv = plates(Nc, 0.5, L / Nc)
    e_m = b.math('MINIMUM', lm, b.math('MINIMUM', vr, b.math('SUBTRACT', MH, vr)))
    e_c = b.math('MINIMUM', lc, b.math('MINIMUM', b.math('SUBTRACT', vr, MH), b.math('SUBTRACT', MH + CH, vr)))
    e_v = b.math('MINIMUM', lv, b.math('SUBTRACT', vr, MH + CH))
    row_m = b.math('LESS_THAN', vr, MH)
    row_c = b.math('LESS_THAN', vr, MH + CH)
    e_ = b.math('MAXIMUM', b.mixf(row_m, b.mixf(row_c, e_v, e_c), e_m), 0.0)       # metres from the seam
    rnd = b.white(b.mixf(row_m, b.mixf(row_c, b.math('ADD', iv, 300.0), b.math('ADD', ic, 200.0)), b.math('ADD', im, 100.0)))
    seam = b.maprange(e_, 0.0, 0.13, 1.0, 0.0)
    gilt = b.math('MULTIPLY', b.maprange(e_, 0.15, 0.18, 0.0, 1.0), b.maprange(e_, 0.25, 0.28, 1.0, 0.0))
    # growth rings: three fine inked lines following each scute's outline toward its crown
    gr = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('DIVIDE', e_, 0.46)), 0.5))
    ring = b.math('MULTIPLY', b.maprange(gr, 0.41, 0.47, 0.0, 1.0), b.maprange(e_, 0.62, 0.75, 0.0, 1.0))
    ring = b.math('MULTIPLY', ring, b.maprange(e_, 1.7, 1.9, 1.0, 0.0))
    dome = b.maprange(e_, 0.0, 1.7, 0.0, 1.0, 'SMOOTHSTEP')                 # (the swelling itself is in the mesh)
    n = b.noise(pos, 1.1, 4, 0.6)
    nf = b.maprange(n, 0.3, 0.7, 0, 1)
    # each plate shaded from a deep green at its seams to a paler, yellower jade on its crown (the
    # areola of a real scute), so it reads as a rounded plate of the shell and not a pane of glass
    body = b.mixc(b.maprange(e_, 0.2, 1.5, 0.0, 1.0, 'SMOOTHSTEP'), b.mixc(nf, (0.010, 0.045, 0.032), (0.02, 0.07, 0.05)),
                  b.mixc(nf, (0.07, 0.16, 0.075), (0.11, 0.2, 0.09)))
    body = b.mixc(1.0, body, b.comb(*([b.maprange(rnd, 0, 1, 0.75, 1.2)] * 3)), 'MULTIPLY')
    col = b.mixc(b.math('MULTIPLY', ring, 0.7), body, (0.006, 0.02, 0.016))
    col = b.mixc(seam, col, (0.008, 0.01, 0.008))
    col = b.mixc(gilt, col, (0.62, 0.43, 0.15))
    # snow lodged on the upper, flatter scutes, drifted into the seams, gone from the steep rim
    nz = b.sep(b.geom('Normal'))[2]
    sn = b.math('MULTIPLY', b.maprange(nz, 0.55, 0.85, 0.0, 1.0), b.maprange(b.noise(pos, 0.6, 3, 0.6), 0.3, 0.55, 0.0, 1.0))
    sn = b.math('MAXIMUM', sn, b.math('MULTIPLY', seam, b.maprange(nz, 0.4, 0.7, 0.0, 1.0)))
    col = b.mixc(sn, col, (0.62, 0.66, 0.72))
    gilt = b.math('MULTIPLY', gilt, b.math('SUBTRACT', 1.0, sn))
    relief = b.math('SUBTRACT', b.math('ADD', b.math('MULTIPLY', gilt, 0.6), b.math('MULTIPLY', dome, 0.3)), b.math('MULTIPLY', ring, 0.35))
    # opaque lacquer over the silk-and-timber carapace: a deep sheen that catches the lanterns and
    # the moon on every scute's crown (no glow from inside - lit from within it read as a glasshouse)
    lac = b.math('MULTIPLY', b.math('SUBTRACT', 1.0, sn), b.math('SUBTRACT', 1.0, gilt))
    bs = b.principled(base=col, metal=b.math('MULTIPLY', gilt, 0.85), rough=b.mixf(gilt, b.mixf(sn, 0.55, 0.78), 0.36), sheen=0.02,
                      coat=b.math('MULTIPLY', lac, 0.3), coat_rough=0.35, normal=b.bump(relief, 0.6, 0.03))
    b.out(bs)
    return m


def m_aoshan_eye(name):
    """The 鳌's bulging eye: a gilt ball, a fiery amber iris glowing from the candle within, and a
    black lacquered pupil, gazing along local -y."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    o = b.vmath('NORMALIZE', b.coord('Object'))
    g = b.math('MULTIPLY', b.sep(o)[1], -1.0)
    pupil = b.maprange(g, 0.9, 0.915, 0.0, 1.0)
    iris = b.maprange(g, 0.76, 0.79, 0.0, 1.0)
    # a deep amber eye in a dark lacquered socket, a darker ring at the rim of the iris; kept well
    # below white so the filmic curve leaves it amber instead of blowing it out to a googly white
    limb = b.maprange(g, 0.79, 0.83, 0.45, 1.0)
    col = b.mixc(iris, (0.04, 0.014, 0.006), (0.42, 0.15, 0.015))
    col = b.mixc(1.0, col, b.comb(limb, limb, limb), 'MULTIPLY')
    col = b.mixc(pupil, col, (0.004, 0.003, 0.003))
    bs = b.principled(base=col, rough=b.mixf(pupil, 0.3, 0.1), coat=0.6)
    e = b.n('ShaderNodeEmission', Color=(1.0, 0.3, 0.02))
    b.link(b.math('MULTIPLY', b.math('MULTIPLY', iris, b.math('SUBTRACT', 1.0, pupil)), b.maprange(g, 0.79, 0.9, 0.06, 0.3)), e.inputs['Strength'])
    add = b.n('ShaderNodeAddShader')
    b.link(bs.outputs[0], add.inputs[0])
    b.link(e.outputs[0], add.inputs[1])
    b.out(add.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    return m


def m_haze_glow(name):
    """Camera-only glow shell: the lantern light scattered by the cold night haze around the
    鳌山 (a cheap stand-in for a volume).  Strongest where the line of sight crosses most haze."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    lw = b.n('ShaderNodeLayerWeight', Blend=0.5)
    cen = b.math('POWER', b.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.2)
    e = b.n('ShaderNodeEmission', Color=(1.0, 0.46, 0.18))
    b.link(b.math('MULTIPLY', cen, 0.07), e.inputs['Strength'])
    tr = b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1))
    add = b.n('ShaderNodeAddShader')
    b.link(tr.outputs[0], add.inputs[0])
    b.link(e.outputs[0], add.inputs[1])
    b.out(add.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    try:
        m.blend_method = 'BLEND'
    except Exception:
        pass
    return m


def m_turtle(name):
    """The 鳌 head and neck, a lantern like the rest: scales of painted silk - gold, vermilion and
    a little malachite - stretched over a bamboo frame and lit from within, each scale glowing
    hottest in its middle, the frame dark and gilt along the seams."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.geom('Position')
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'DISTANCE_TO_EDGE'
    b.set(vor.inputs['Vector'], pos)
    vor.inputs['Scale'].default_value = 0.8
    dist = vor.outputs['Distance']
    vc = b.N.new('ShaderNodeTexVoronoi')
    b.set(vc.inputs['Vector'], pos)
    vc.inputs['Scale'].default_value = 0.8
    crnd = b.sep(vc.outputs['Color'])[0]
    seam = b.maprange(dist, 0.0, 0.045, 1.0, 0.0)
    swell = b.maprange(dist, 0.0, 0.25, 0.0, 1.0, 'SMOOTHSTEP')
    n = b.noise(pos, 3.0, 3, 0.5)
    # mostly gilt silk, a scale of vermilion here and there and very rarely green: one creature,
    # not a patchwork
    silk = b.ramp(crnd, [(0.0, (1.0, 0.62, 0.16)), (0.8, (1.0, 0.6, 0.15)), (0.81, (1.0, 0.24, 0.06)), (0.96, (1.0, 0.24, 0.06)),
                         (0.97, (0.36, 0.8, 0.3)), (1.0, (0.36, 0.8, 0.3))])
    gold = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.42, 0.24, 0.06), (0.66, 0.42, 0.12))
    col = b.mixc(seam, b.vmath('MULTIPLY', silk, (0.2, 0.2, 0.2)), gold)
    # tonight's snow on the crown of the head, the brows and the flippers
    nz = b.sep(b.geom('Normal'))[2]
    sn = b.math('MULTIPLY', b.maprange(nz, 0.6, 0.85, 0.0, 1.0), b.maprange(b.noise(pos, 1.2, 3, 0.6), 0.32, 0.5, 0.0, 1.0))
    col = b.mixc(sn, col, (0.62, 0.66, 0.72))
    seam = b.math('MULTIPLY', seam, b.math('SUBTRACT', 1.0, sn))
    bs = b.principled(base=col, metal=b.math('MULTIPLY', seam, 0.9), rough=b.mixf(seam, b.mixf(sn, 0.45, 0.75), 0.4),
                      coat=b.math('MULTIPLY', b.math('SUBTRACT', 1.0, sn), 0.4), coat_rough=0.25, normal=b.bump(swell, 0.45, 0.05))
    # big painted scales glowing softly through the silk, the candle showing only as a broad warm
    # swell in each - a lit figure, not a net of little lights
    hot = b.maprange(dist, 0.02, 0.45, 0.35, 1.0, 'SMOOTHSTEP')
    e = b.n('ShaderNodeEmission')
    b.link(b.mixc(b.math('MULTIPLY', hot, 0.2), silk, (1.0, 0.78, 0.4)), e.inputs['Color'])
    # (kept low: brighter, the tone curve bleached the head to a flat cream cut-out; this way the
    # moon and the mountain's light model its form and the candle only warms each scale)
    b.link(b.math('MULTIPLY', b.math('MULTIPLY', b.math('MULTIPLY', hot, b.math('SUBTRACT', 1.0, seam)), b.math('SUBTRACT', 1.0, sn)),
                  b.maprange(n, 0.2, 0.8, 0.06, 0.15)), e.inputs['Strength'])
    add = b.n('ShaderNodeAddShader')
    b.link(bs.outputs[0], add.inputs[0])
    b.link(e.outputs[0], add.inputs[1])
    b.out(add.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    return m


def m_banner_silk(name):
    """幡 silk banners: thin, translucent, lit through by the lanterns behind."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    col = b.mixc(b.math('GREATER_THAN', rnd, 0.5), (0.55, 0.05, 0.03), (0.75, 0.48, 0.06))
    p = b.principled(base=col, rough=0.5)
    tr = b.n('ShaderNodeBsdfTranslucent')
    b.link(col, tr.inputs['Color'])
    mx = b.n('ShaderNodeMixShader', 0.45)
    b.link(p.outputs[0], mx.inputs[1])
    b.link(tr.outputs[0], mx.inputs[2])
    b.out(mx.outputs[0])
    return m


def m_streamer_silk(name):
    """Figured silk of the streamers: colour from the mesh, a cloud damask woven in the same colour that
    shows only as a change of sheen, a little light let through."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    col = b.attr('Col')
    pos = b.geom('Position')
    # damask: rows of small cloud roundels, half a step over in every other row
    v = b.math('DIVIDE', uv[1], 0.3)
    u = b.math('ADD', b.math('DIVIDE', uv[0], 0.22), b.math('MULTIPLY', b.math('MODULO', b.math('FLOOR', v), 2.0), 0.5))
    du, dv = b.math('SUBTRACT', b.math('FRACT', u), 0.5), b.math('SUBTRACT', b.math('FRACT', v), 0.5)
    rad = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', du, du), b.math('MULTIPLY', dv, dv)))
    lobes = b.math('MULTIPLY', b.math('SINE', b.math('MULTIPLY', b.math('ARCTAN2', dv, du), 5.0)), 0.05)
    fig = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('ADD', rad, lobes), 0.27)), 0.06, 0.09, 1.0, 0.0)
    k = b.math('MULTIPLY', b.maprange(b.noise(pos, 1.3, 3, 0.6), 0.3, 0.7, 0.8, 1.08), b.mixf(fig, 1.0, 1.22))
    c = b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY')
    p = b.principled(base=c, rough=b.mixf(fig, 0.62, 0.42), normal=b.bump(b.noise(pos, 9.0, 3, 0.55), 0.12, 0.02))
    for nm, v_ in (('Sheen Weight', 0.35), ('Sheen Roughness', 0.35)):
        if nm in p.inputs:
            p.inputs[nm].default_value = v_
    tr = b.n('ShaderNodeBsdfTranslucent')
    b.link(c, tr.inputs['Color'])
    mx = b.n('ShaderNodeMixShader', 0.3)
    b.link(p.outputs[0], mx.inputs[1])
    b.link(tr.outputs[0], mx.inputs[2])
    b.out(mx.outputs[0])
    return m


def m_brazier_coal(name):
    """Charcoal: black crust split by cracks of orange fire, hottest at the top of the heap."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.coord('Object')
    n1 = b.noise(pos, 26.0, 4.0, 0.62)
    n2 = b.noise(pos, 7.0, 2.0, 0.5)
    crack = b.maprange(b.math('ADD', n1, b.math('MULTIPLY', b.math('SUBTRACT', n2, 0.5), 0.5)), 0.46, 0.64, 0.0, 1.0)
    crack = b.math('POWER', crack, 1.6)
    z = b.sep(pos)[2]
    heat = b.maprange(z, 0.93, 1.1, 0.3, 1.0)
    glow = b.math('MULTIPLY', crack, heat)
    ecol = b.mixc(glow, (0.9, 0.06, 0.005), (1.0, 0.3, 0.04))
    ash = b.maprange(n2, 0.58, 0.78, 0.0, 0.5)
    base = b.mixc(ash, (0.004, 0.0035, 0.003), (0.022, 0.02, 0.019))
    es = b.math('ADD', b.math('MULTIPLY', glow, 3.0), b.math('MULTIPLY', b.math('MULTIPLY', heat, b.maprange(n2, 0.3, 0.6, 1.0, 0.1)), 0.06))
    # the crust is near-black anyway; shading it as emission + a faint sheen keeps the fire
    # light hanging over the heap from washing the coals out to a lit brown mound
    e = b.n('ShaderNodeEmission')
    b.link(b.mixc(b.math('MINIMUM', glow, 1.0), base, ecol), e.inputs['Color'])
    b.link(b.math('ADD', es, 0.004), e.inputs['Strength'])
    gl = b.n('ShaderNodeBsdfGlossy', Roughness=0.5, Color=(0.004, 0.0037, 0.0035))
    ad = b.n('ShaderNodeAddShader')
    b.link(e.outputs[0], ad.inputs[0])
    b.link(gl.outputs[0], ad.inputs[1])
    b.out(ad.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    return m


def m_brazier_flame(name):
    """Charcoal flame: a yellow-white root fading through orange to a thin red tip; soft at the edges
    and lets shadow rays through (the fire light sits inside it)."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    z = b.sep(b.coord('Object'))[2]
    t = b.maprange(z, 1.0, 1.55, 0.0, 1.0)
    col = b.mixc(b.maprange(t, 0.0, 0.55, 0.0, 1.0), (1.0, 0.5, 0.13), (1.0, 0.22, 0.03))
    col = b.mixc(b.maprange(t, 0.55, 1.0, 0.0, 1.0), col, (0.9, 0.12, 0.02))
    lw = b.n('ShaderNodeLayerWeight', Blend=0.35)
    core = b.math('POWER', b.math('SUBTRACT', 1.0, lw.outputs['Facing']), 1.6)
    lick = b.maprange(b.noise(b.coord('Object'), 9.0, 2.0, 0.5, dist=1.2), 0.38, 0.62, 0.15, 1.0)
    dens = b.math('MULTIPLY', b.math('MULTIPLY', core, lick), b.maprange(t, 0.0, 1.0, 1.0, 0.1))
    e = b.n('ShaderNodeEmission')
    b.link(col, e.inputs['Color'])
    b.link(b.math('MULTIPLY', dens, 3.2), e.inputs['Strength'])
    tr = b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1))
    lp = b.n('ShaderNodeLightPath')
    fac = b.math('MULTIPLY', b.math('SUBTRACT', 1.0, lp.outputs['Is Shadow Ray']), b.math('MINIMUM', b.math('MULTIPLY', dens, 1.1), 1.0))
    mix = b.n('ShaderNodeMixShader')
    b.link(fac, mix.inputs[0])
    b.link(tr.outputs[0], mix.inputs[1])
    b.link(e.outputs[0], mix.inputs[2])
    b.out(mix.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    try:
        m.blend_method = 'BLEND'
    except Exception:
        pass
    return m


def m_brazier_smoke(name):
    """Thin charcoal smoke: grey wisps, densest along the plume's core and fading as it rises
    and spreads, warmed from below by the fire."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.coord('Object')
    z = b.sep(pos)[2]
    t = b.maprange(z, 1.05, 5.8, 0.0, 1.0)
    sq = b.n('ShaderNodeVectorMath', props={'operation': 'MULTIPLY'})
    b.link(pos, sq.inputs[0])
    sq.inputs[1].default_value = (1.0, 1.0, 0.45)
    n = b.noise(sq.outputs[0], 1.6, 3.0, 0.62, dist=0.6)
    wisp = b.maprange(n, 0.4, 0.7, 0.05, 1.0)
    lw = b.n('ShaderNodeLayerWeight', Blend=0.4)
    core = b.math('POWER', b.math('SUBTRACT', 1.0, lw.outputs['Facing']), 2.2)
    fade = b.math('POWER', b.math('SUBTRACT', 1.0, t), 1.4)
    dens = b.math('MULTIPLY', b.math('MULTIPLY', core, wisp), b.math('MULTIPLY', fade, b.maprange(t, 0.0, 0.05, 0.0, 0.3)))
    warm = b.math('POWER', b.maprange(z, 1.05, 2.4, 1.0, 0.0), 2.0)
    bs = b.principled(base=(0.3, 0.3, 0.3), rough=1.0, emit=(1.0, 0.36, 0.09), emit_s=b.math('MULTIPLY', warm, 0.22))
    tr = b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1))
    mix = b.n('ShaderNodeMixShader')
    b.link(dens, mix.inputs[0])
    b.link(tr.outputs[0], mix.inputs[1])
    b.link(bs.outputs[0], mix.inputs[2])
    b.out(mix.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    try:
        m.blend_method = 'BLEND'
    except Exception:
        pass
    return m


def m_plume(name):
    """Wood smoke in moonlight, thickest over the flue; soft at its edges, torn into rolls and gaps."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    t = b.sep(b.coord('UV'))[1]
    pos = b.coord('Object')
    n = b.noise(b.vmath('MULTIPLY', pos, (0.3, 0.3, 0.55)), 1.0, 5, 0.62, dist=0.8)
    lw = b.n('ShaderNodeLayerWeight', Blend=0.5)
    core = b.math('POWER', b.math('SUBTRACT', 1.0, lw.outputs['Facing']), 1.2)
    torn = b.maprange(n, b.maprange(t, 0.0, 1.0, 0.18, 0.42), b.maprange(t, 0.0, 1.0, 0.5, 0.68), 0.0, 1.0, 'SMOOTHSTEP')
    fade = b.math('MULTIPLY', b.math('POWER', b.math('SUBTRACT', 1.0, t), 1.5), b.maprange(t, 0.0, 0.03, 0.4, 1.0))
    dens = b.math('MULTIPLY', b.math('MULTIPLY', core, torn), b.math('MULTIPLY', fade, 0.85))
    bs = b.n('ShaderNodeBsdfDiffuse', Color=(0.55, 0.56, 0.58, 1))
    # smoke lights through: as bright on the side away from the moon
    tl = b.n('ShaderNodeBsdfTranslucent', Color=(0.55, 0.56, 0.58, 1))
    mx = b.n('ShaderNodeMixShader', Fac=0.5)
    b.link(bs.outputs[0], mx.inputs[1])
    b.link(tl.outputs[0], mx.inputs[2])
    out = b.n('ShaderNodeMixShader')
    b.link(dens, out.inputs[0])
    b.link(b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1, 1)).outputs[0], out.inputs[1])
    b.link(mx.outputs[0], out.inputs[2])
    b.out(out.outputs[0])
    m.blend_method = 'BLEND'
    return m


for _f in (m_plume, m_haze_glow, m_turtle, m_banner_silk, m_streamer_silk, m_turtle_lantern, m_aoshan_eye, m_brazier_coal, m_brazier_flame, m_brazier_smoke):
    setattr(mats, _f.__name__, _f)


def _aoshan_extras(name, x, y, w, d, h, C, r):
    """The 鳌 head at the foot of the mountain, a dragon lantern held up on poles along the
    front of the base, silk banners at the corners, and the haze glow shell."""
    from mathutils import Matrix
    a_, b_ = w / 2 + 3.0, d / 2 + 4.0

    def shell_z(px_, py_):
        return _shell_h(px_, py_, x, y, a_, b_)
    yf = y + d / 2 + 1.5                               # north side, toward the 午門 tower
    # dragon lantern (龍燈) on poles along the north flank, head toward +x and a pearl ahead
    t = np.linspace(0, 1, 34)
    px = x - w * 0.42 + t * w * 0.8
    pz = 5.6 + 0.8 * np.sin(t * math.pi * 3.2)
    py = yf + 0.6 + 0.4 * np.sin(t * math.pi * 2.1 + 0.6)
    seg = np.stack([px, py, pz], 1)
    hang(name + '_dragon', seg + np.array([0, 0, 0.45]), C, 'shadeng', 'yellow', 0.85, 91, power=0.0)
    pm = MB()
    for i in range(0, len(seg), 3):
        zb = shell_z(seg[i, 0], seg[i, 1])
        cyl(pm, (seg[i, 0], seg[i, 1], zb), 0.04, seg[i, 2] - zb - 0.2, n=5, mat=0)
    hx, hy, hz = seg[-1] + np.array([1.1, 0, 0.3])
    lathe(pm, [(0.0, 0.0), (0.45, 0.1), (0.62, 0.6), (0.55, 1.2), (0.3, 1.6), (0.0, 1.7)], n=12, mat=1,
          M=Matrix.Translation((hx - 0.6, hy, hz)) @ Matrix.Rotation(-math.pi / 2, 4, 'Y'))
    zb = shell_z(hx, hy)
    cyl(pm, (hx, hy, zb), 0.05, hz - zb, n=5, mat=0)
    pm.obj(name + '_dragon_poles', [mats.mat('wood_dark'), mats.mat('verm')], C)
    hang(name + '_pearl', [(hx + 2.2, hy - 0.4, hz + 0.9)], C, 'shadeng', 'white', 0.75, 92, power=40.0)
    # silk banners (幡) on poles at the four corners of the base
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx, by = x + sx * (w / 2 + 0.8), y + sy * (d / 2 + 0.6)
            bm = MB()
            cyl(bm, (bx, by, 0), 0.08, 10.5, n=8, mat=0)
            boxz(bm, bx - 0.7, by - 0.04, 10.0, bx + 0.7, by + 0.04, 10.12, mat=0)
            zs = np.linspace(10.0, 4.6, 9)
            V, F = [], []
            for k_, zz in enumerate(zs):
                off = 0.12 * math.sin(k_ * 0.9 + sx)
                V += [(bx - 0.55, by + off, zz), (bx + 0.55, by + off, zz)]
            for k_ in range(len(zs) - 1):
                F.append((2 * k_, 2 * k_ + 1, 2 * k_ + 3, 2 * k_ + 2))
            bm.add(np.array(V, float), F, mat=1, smooth=True)
            bm.obj(f'{name}_banner_{sx}_{sy}', [mats.mat('verm'), mats.mat('banner_silk')], C)
    # haze glow shell (camera rays only): the candlelight of ten thousand lanterns hanging in the
    # frosty air round the mountain - seen from the plaza as a warm bloom the peaks stand in
    hm = MB()
    lathe(hm, [(0.0, -1.0), (0.5, -0.87), (0.8, -0.6), (0.97, -0.25), (1.0, 0.0), (0.97, 0.25), (0.8, 0.6), (0.5, 0.87), (0.0, 1.0)],
          n=32, mat=0, M=Matrix.Translation((x, y, h * 0.42)) @ Matrix.Diagonal((w * 0.75, d * 1.6, h * 0.9, 1.0)))
    ob = hm.obj(name + '_haze', [mats.mat('haze_glow')], C)
    for attr in ('visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter'):
        setattr(ob, attr, False)
