"""Festival dressing: palace lanterns (宫灯), gauze lanterns (纱灯), lantern poles
(天灯杆), trees, bronze vats, lions, sundial etc."""
import zlib
import math
import numpy as np
import bpy
from mathutils import Matrix, Vector
from .core import MB, box, boxz, cyl, lathe, sweep, prism, grid, xform, instance, proto_coll, quat_z, T, rng, coll
from . import env, mats, parts

_protos = {}
CORD = [1.4]                    # the line above a lantern's hook, in metres at scale 1 (hang() can ask for a shorter one)


def _cs():
    return '' if CORD[0] == 1.4 else f'_c{int(round(CORD[0] * 100))}'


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
        cyl(mb, (0, 0, 0.0), 0.008, CORD[0], n=5, mat=2)                                   # the line it hangs by
        skin = 'lantern_panel' if color == 'panel' else 'palace_silk'
        return mb.obj('proto_gongdeng_' + color + _cs(), [mats.mat(skin), mats.mat('lantern_cap'), mats.mat('lantern_tassel'), mats.mat('lantern_wood')], proto_coll())
    return _p(('gongdeng', color, CORD[0]), make)


def proto_shadeng(color='red'):
    """Round red gauze lantern (纱灯/红灯笼), ~0.85 m body; origin at hook."""
    def make():
        mb = MB()
        prof = [(0.12, -0.16), (0.28, -0.22), (0.38, -0.33), (0.42, -0.5), (0.38, -0.67), (0.28, -0.78), (0.12, -0.84)]
        lathe(mb, prof, n=24, mat=0)
        for i in range(12):                                                 # its ribs of split bamboo stand out a little under the gauze
            q = 2 * math.pi * (i + 0.5) / 12
            sweep(mb, [(-0.004, -0.003), (0.004, -0.003), (0.004, 0.003), (-0.004, 0.003)], [((r_ + 0.002) * math.cos(q), (r_ + 0.002) * math.sin(q), z_) for r_, z_ in prof], mat=1)
        for z in (-0.2, -0.86):                                             # turned rings of dark lacquer, a gilt bead on each
            lathe(mb, [(0.0, z), (0.15, z), (0.165, z + 0.012), (0.165, z + 0.03), (0.13, z + 0.06), (0.0, z + 0.062)], n=16, mat=1)
        for sx in (-1, 1):                                                  # the bail it hangs by
            sweep(mb, [(-0.006, -0.006), (0.006, -0.006), (0.006, 0.006), (-0.006, 0.006)], [(sx * 0.14, 0.0, -0.15), (sx * 0.12, 0.0, -0.07), (sx * 0.05, 0.0, -0.015), (0.0, 0.0, 0.0)], mat=1)
        cyl(mb, (0, 0, 0.0), 0.012, CORD[0] - 0.16, n=5, mat=2)
        cyl(mb, (0, 0, -1.3), 0.045, 0.44, n=8, mat=2, r2=0.015)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_shadeng_' + color + _cs(), [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('shadeng', color, CORD[0]), make)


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
        cyl(mb, (0, 0, -0.32), 0.012, CORD[0] + 0.16, n=5, mat=2)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_lotus_' + color + _cs(), [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('lotus', color, CORD[0]), make)


def proto_tong(color='red'):
    """筒灯: tall cylindrical gauze lantern with lacquered end rims and a tassel; origin at the hook."""
    def make():
        mb = MB()
        lathe(mb, [(0.0, -0.18), (0.2, -0.2), (0.22, -0.3), (0.22, -1.0), (0.2, -1.1), (0.0, -1.12)], n=14, mat=0)
        for z in (-0.22, -1.08):
            cyl(mb, (0, 0, z - 0.03), 0.235, 0.06, n=14, mat=1)
        cyl(mb, (0, 0, -0.16), 0.012, CORD[0], n=5, mat=2)
        cyl(mb, (0, 0, -1.62), 0.045, 0.5, n=8, mat=2, r2=0.015)
        mname = {'red': 'lantern_silk', 'yellow': 'lantern_yellow', 'white': 'lantern_white', 'green': 'lantern_green'}[color]
        return mb.obj('proto_tong_' + color + _cs(), [mats.mat(mname), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('tong', color, CORD[0]), make)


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
        cyl(mb, (0, 0, -0.2), 0.012, CORD[0], n=5, mat=2)
        cyl(mb, (0, 0, -1.3), 0.045, 0.46, n=8, mat=2, r2=0.015)
        return mb.obj('proto_ball_' + color + _cs(), [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('ball', color, CORD[0]), make)


def proto_gourd(color='red'):
    """葫芦灯: a gourd-shaped gauze lantern under a gilt stem cap; origin at the hook."""
    def make():
        mb = MB()
        prof = [(0.03, -0.99), (0.14, -0.96), (0.26, -0.88), (0.3, -0.76), (0.27, -0.64), (0.17, -0.54), (0.1, -0.47),
                (0.13, -0.41), (0.155, -0.32), (0.12, -0.23), (0.05, -0.19)]
        lathe(mb, prof, n=16, mat=0)
        cyl(mb, (0, 0, -0.23), 0.06, 0.07, n=10, mat=1)
        cyl(mb, (0, 0, -0.495), 0.11, 0.035, n=12, mat=1)
        cyl(mb, (0, 0, -0.2), 0.012, CORD[0], n=5, mat=2)
        cyl(mb, (0, 0, -1.45), 0.04, 0.46, n=8, mat=2, r2=0.014)
        return mb.obj('proto_gourd_' + color + _cs(), [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('gourd', color, CORD[0]), make)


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
        cyl(mb, (0, 0, -0.27), 0.012, CORD[0], n=5, mat=2)
        cyl(mb, (0, 0, -1.08), 0.035, 0.36, n=8, mat=2, r2=0.012)
        return mb.obj('proto_fish_' + color + _cs(), [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('fish', color, CORD[0]), make)


def proto_huagai(color='red'):
    """華蓋燈: a drum lantern under a silk canopy with a pleated valance and hanging ribbons; origin at the hook."""
    def make():
        mb = MB()
        lathe(mb, [(0.0, -0.08), (0.1, -0.1), (0.3, -0.17), (0.43, -0.25)], n=20, mat=0)
        a = np.linspace(0, 2 * math.pi, 61)
        for (z0, z1, r0, amp) in ((-0.25, -0.39, 0.43, 0.018),):
            G = np.stack([np.stack([(r0 + amp * k * np.sin(15 * a)) * np.cos(a), (r0 + amp * k * np.sin(15 * a)) * np.sin(a), np.full(61, z0 + (z1 - z0) * k)], 1) for k in (0.0, 0.5, 1.0)], 1)
            grid(mb, G, mat=0, smooth=True)
        lathe(mb, [(0.0, -0.36), (0.19, -0.38), (0.21, -0.45), (0.21, -0.9), (0.19, -0.97), (0.0, -0.98)], n=16, mat=0)
        for z in (-0.41, -0.95):
            cyl(mb, (0, 0, z - 0.025), 0.222, 0.05, n=16, mat=1)
        cyl(mb, (0, 0, -0.14), 0.05, 0.1, n=10, mat=1)
        for i in range(6):
            q = math.pi / 3 * i
            c, s_ = math.cos(q), math.sin(q)
            V = [(0.435 * c - s_ * w, 0.435 * s_ + c * w, z) for z in (-0.36, -0.55, -0.74) for w in (-0.022, 0.022)]
            mb.add(V, [(0, 1, 3, 2), (2, 3, 5, 4)], mat=2)
        cyl(mb, (0, 0, -0.12), 0.012, CORD[0], n=5, mat=2)
        cyl(mb, (0, 0, -1.42), 0.045, 0.46, n=8, mat=2, r2=0.015)
        return mb.obj('proto_huagai_' + color + _cs(), [_skin(color), mats.mat('lantern_cap'), mats.mat('lantern_tassel')], proto_coll())
    return _p(('huagai', color, CORD[0]), make)


LANTERN_KINDS = {'huagai': proto_huagai, 'gongdeng': proto_gongdeng, 'shadeng': proto_shadeng, 'lotus': proto_lotus, 'tong': proto_tong,
                 'ball': proto_ball, 'gourd': proto_gourd, 'fish': proto_fish}


LIGHT_COLORS = {'red': (1.0, 0.53, 0.145), 'yellow': (1.0, 0.58, 0.26), 'white': (1.0, 0.64, 0.34), 'green': (0.55, 0.9, 0.48), 'panel': (1.0, 0.52, 0.24)}
LIGHT_SCALE = 1.0  # global multiplier (set by build for engine/exposure)


def light_rig(name, P, coll_, color=(1.0, 0.4, 0.18), power=120.0, radius=0.25, frame=0, shade=None):
    """Point lights at P via vertex instancing (one light datablock, many instances).  frame: the corners of the lantern about them."""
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
    # the glowing silk is the source, not the wick: shadows sharp at the foot of what throws them and soft farther off.  (Found only by
    # sampling it: a lamp with a size that every ray also has to be tested against tripled the render time, there being thousands)
    L.shadow_soft_size = radius
    unmet(L)
    try:
        L.use_soft_falloff = True
    except Exception:
        pass
    if frame:
        framed(L, frame, *(shade or ((0.22, 0.8) if 'Tiandeng' in name or 'Dengshu' in name else ())))            # (high on a mast: one soft pool under it, not yellow scraps between the shadows of its frame)
    lo = bpy.data.objects.new(name + '_L', L)
    coll_.objects.link(lo)
    lo.parent = par
    return par


def framed(L, n=6, dark=0.62, under=0.4, lid=1.0):
    """The lantern's own shadow: the n posts of its frame stand between the candle and the world, and its floor under it.  lid: what share of its
    light gets past the roof over it.  (On the wall behind a post it is this that ends the pool a few feet over the lantern: without it six fans of
    light stood on the wall from its foot to its coping, as before a grand hotel.  Drawn
    into the light itself, by direction: the frame's mesh, a hand from a source as wide as the silk, threw nothing but blots.)"""
    try:
        L.use_nodes = True
    except Exception:
        pass
    nt = L.node_tree
    nt.nodes.clear()
    N = nt.nodes

    def m(op, a, b=0.0, c=0.0):
        q = N.new('ShaderNodeMath')
        q.operation = op
        for i, v in enumerate((a, b, c)):
            if hasattr(v, 'node'):
                nt.links.new(v, q.inputs[i])
            else:
                q.inputs[i].default_value = v
        return q.outputs[0]

    def ramp(v, a, b, lo, hi):
        q = N.new('ShaderNodeMapRange')
        q.interpolation_type = 'SMOOTHSTEP'
        nt.links.new(v, q.inputs['Value'])
        for k, w in (('From Min', a), ('From Max', b), ('To Min', lo), ('To Max', hi)):
            q.inputs[k].default_value = w
        return q.outputs[0]
    s = N.new('ShaderNodeSeparateXYZ')
    nt.links.new(N.new('ShaderNodeTexCoord').outputs['Normal'], s.inputs[0])
    turn = m('FRACT', m('ADD', m('MULTIPLY', m('ARCTAN2', s.outputs[1], s.outputs[0]), n / (2 * math.pi)), n + 0.25))
    off = m('MULTIPLY', m('ABSOLUTE', m('SUBTRACT', turn, 0.5)), 360.0 / n)                 # degrees from the nearest post
    post = ramp(off, 1.6, 5.6, 1.0 - dark, 1.0)
    out, em = N.new('ShaderNodeOutputLight'), N.new('ShaderNodeEmission')
    k = m('MULTIPLY', post, ramp(s.outputs[2], -0.94, -0.76, under, 1.0))
    if lid < 1.0:
        k = m('MULTIPLY', k, ramp(s.outputs[2], 0.15, 0.78, 1.0, lid))
    nt.links.new(k, em.inputs['Strength'])
    nt.links.new(em.outputs[0], out.inputs[0])


def unmet(L):
    """No ray is asked whether it happens to run into this lamp."""
    try:
        L.cycles.use_multiple_importance_sampling = False
    except AttributeError:
        pass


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


def hang(name, P, coll_, kind='gongdeng', color='red', scale=1.0, seed=0, yaw=None, power=None, gain=0.0, cord=None, pale=None, shade=None):
    """Instance hanging lanterns at hook points P (n,3) and light them (gain: extra brightness of
    the silk, for the lantern mountain's crowded, hotter lamps: one number, or one for each; pale: all of undyed silk)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) == 0:
        return None
    r = rng(seed)
    was = CORD[0]
    CORD[0] = was if cord is None else cord
    proto = LANTERN_KINDS[kind](color)
    CORD[0] = was
    ang = r.uniform(0, math.pi, len(P)) if yaw is None else np.full(len(P), yaw)
    S = np.full(len(P), scale) * r.uniform(0.95, 1.05, len(P))
    ob = instance(name, proto, P, quat_z(ang), S, coll_, attrs={'lan_rnd': r.random(len(P)), 'lan_gain': np.broadcast_to(np.asarray(gain, float), (len(P),)).copy(),
                                                                      **({'lan_pale': np.full(len(P), 1.0)} if pale else {})})
    ob.visible_shadow = False                    # (its candle is a light inside it: the frame and the next lantern threw dark blots on the doors)
    if power is None:
        power = 90.0 * scale ** 2
    centre = P + np.array([0, 0, -0.68 if kind == 'gongdeng' else -0.5]) * scale
    pw = np.broadcast_to(np.asarray(power, float), (len(P),))          # (one candle for all, or each his own)
    for i, w in enumerate(np.unique(pw)):
        light_rig(name if i == 0 else f'{name}_{i}', centre[pw == w], coll_, LIGHT_COLORS.get(color, (1, 0.4, 0.18)), float(w), 0.22 * scale,
                  frame=6 if kind in ('gongdeng', 'huagai') else 0, shade=shade)
    return ob


def door_lanterns(name, P, coll_, scale=0.95, drop=1.6, seed=0, power=60.0, color='red', gain=0.0):
    """Palace lanterns hung on a long cord from the crown of a gate passage: P = (x, y, crown z).  power, gain: one for all, or a list."""
    P = np.asarray(P, float).reshape(-1, 3)
    mb = MB()
    for (x, y, z) in P:
        # (a gilt chain from a boss in the crown: a dark cord was lost against the leaves, and the lantern floated)
        cyl(mb, (x, y, z - drop - 0.05), 0.026, drop + 0.05, n=6, mat=0)
        for k in range(int(drop / 0.24)):
            parts._ball(mb, (x, y, z - 0.18 - 0.24 * k), (0.05, 0.05, 0.075), 0, n=8, m=5)
        cyl(mb, (x, y, z - 0.09), 0.17, 0.09, n=14, mat=0)
    mb.obj(name + '_cords', [mats.mat('gold')], coll_)
    return hang(name, P - np.array([0, 0, drop + 1.4 * scale]), coll_, 'gongdeng', color, scale, seed, yaw=0.0, power=power, gain=gain)


def proto_lamp_post():
    """Lantern pole (燈杆) of the imperial way: carved stone drum base, red-lacquered pole
    with gilt bands and a lotus-bud finial, and a gilt dragon-head arm (龍頭挑) toward +y
    whose mouth holds the lantern cord at (0, 1.0, 3.38)."""
    def make():
        mb = MB()
        # its stone: a drum on a stepped plinth, lotus petals turned down over the foot, a row of studs under the
        # rim, and what is left of the snow on top
        boxz(mb, -0.42, -0.42, 0, 0.42, 0.42, 0.085, mat=1)
        boxz(mb, -0.39, -0.39, 0.085, 0.39, 0.39, 0.12, mat=1)
        lathe(mb, [(0.0, 0.12), (0.352, 0.12), (0.355, 0.15), (0.325, 0.165), (0.318, 0.18), (0.342, 0.24), (0.354, 0.31), (0.352, 0.37), (0.338, 0.42), (0.316, 0.45),
                   (0.314, 0.46), (0.33, 0.47), (0.334, 0.5), (0.318, 0.522), (0.24, 0.54), (0.0, 0.545)], n=30, mat=1)
        for k in range(12):
            M = Matrix.Rotation(k * math.pi / 6, 4, 'Z')
            parts._loft(mb, [(0.312, 0.176, 0.03, 0.012), (0.335, 0.2, 0.062, 0.016), (0.352, 0.245, 0.082, 0.02), (0.36, 0.295, 0.076, 0.02), (0.362, 0.335, 0.046, 0.016),
                             (0.358, 0.362, 0.012, 0.008)], 1, M=M, n=8, square=2.0)
        for k in range(24):
            q = (k + 0.5) * math.pi / 12
            parts._ball(mb, (0.342 * math.cos(q), 0.342 * math.sin(q), 0.415), (0.017, 0.017, 0.017), 1, n=7, m=4)
        lathe(mb, [(0.1, 0.54), (0.13, 0.562), (0.2, 0.574), (0.27, 0.567), (0.312, 0.543), (0.32, 0.52)], n=22, mat=3)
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
        parts._loft(mb, [(0.06, 2.95, 0.026, 0.085), (0.13, 2.99, 0.03, 0.075), (0.2, 3.07, 0.027, 0.085), (0.28, 3.2, 0.024, 0.11), (0.35, 3.36, 0.022, 0.12), (0.41, 3.52, 0.02, 0.1), (0.455, 3.665, 0.03, 0.12)],
                    2, n=10)
        for (y, z, w) in ((0.17, 2.93, 0.05), (0.3, 3.1, 0.042), (0.1, 3.08, 0.04)):
            parts._ball(mb, (0, y, z), (0.034, w, w), 2, n=10, m=6)
        # a gilt chain from its jaws, five links (a thin dark cord a metre long was lost against the doors, and the lantern hung from nothing)
        for k in range(5):
            q = np.linspace(0, 2 * math.pi, 11)
            zc, turned = 3.375 - 0.028 - 0.052 * k, k % 2 == 1
            ring = [(0.021 * math.cos(a) * (not turned), 1.0 + 0.021 * math.cos(a) * turned, zc + 0.036 * math.sin(a)) for a in q]
            sweep(mb, [(0.008 * math.cos(a), 0.008 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5, endpoint=False)], ring, up=(0, 1, 0) if not turned else (1, 0, 0), mat=2, caps=False, smooth=True)
        return mb.obj('proto_lamppost', [mats.mat('verm'), mats.mat('stone_gray'), mats.mat('gilt_bronze'), mats.mat('snow')], proto_coll())
    return _p('lamppost', make)


def lamp_posts(name, P, yaw, coll_, color='red', seed=3, scale=0.72, power=42.0, gain=0.0, pale=None, shade=None):
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_posts', proto_lamp_post(), P, quat_z(yaw), None, coll_)
    hz = 3.38 - 0.27                                          # (close under the arm, on the chain that belongs to it)
    hooks = P + np.stack([-np.sin(yaw) * 1.0, np.cos(yaw) * 1.0, np.full(len(P), hz)], 1)
    # (a candle's pool on the snow, not a floodlight: brighter, it turned the guards beside it pink)
    return hang(name + '_lan', hooks, coll_, 'gongdeng', color, scale, seed, yaw=yaw, power=power, gain=gain, pale=pale, cord=0.03, shade=shade)


def proto_lantern_stand():
    """挑燈架: a lantern stand such as is carried out and set down for one night - two crossed feet with scrolled toes, a
    lacquered post braced by four carved spandrels, its head bent over like a crook toward +y; the cord hangs at (0, 0.36, 1.66)."""
    def make():
        mb = MB()
        for a in (0.0, math.pi / 2):
            M = Matrix.Rotation(a, 4, 'Z')
            boxz(mb, -0.36, -0.035, 0.03, 0.36, 0.035, 0.1, mat=0, M=M)
            for sx in (-1, 1):
                parts._ball(mb, (sx * 0.36, 0.0, 0.05), (0.055, 0.045, 0.055), 0, M=M, n=8, m=6)
                V = [(sx * 0.03, y, 0.1) for y in (-0.014, 0.014)] + [(sx * 0.24, y, 0.1) for y in (-0.014, 0.014)] + [(sx * 0.11, y, 0.19) for y in (-0.014, 0.014)] + [(sx * 0.03, y, 0.42) for y in (-0.014, 0.014)]
                mb.add([tuple(M @ Vector(v)) for v in V], [(0, 2, 4, 6), (7, 5, 3, 1), (2, 3, 5, 4), (4, 5, 7, 6), (6, 7, 1, 0)], mat=0)
        cyl(mb, (0, 0, 0.06), 0.03, 1.5, n=8, mat=0, r2=0.024)
        for z in (0.44, 0.98, 1.5):
            lathe(mb, [(0.03, z - 0.02), (0.042, z), (0.03, z + 0.02)], n=8, mat=1)
        t = np.linspace(0, 1, 9)
        arc = [(0.0, 0.18 - 0.18 * math.cos(math.pi * q), 1.56 + 0.2 * math.sin(math.pi * q) + 0.1 * q) for q in t]
        for p, q in zip(arc[:-1], arc[1:]):
            sweep(mb, [(0.02 * math.cos(a), 0.02 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7, endpoint=False)], [p, q], mat=0, caps=False, smooth=True)
        parts._ball(mb, (0.0, 0.36, 1.665), (0.034, 0.05, 0.034), 1, n=8, m=6)
        lathe(mb, [(0.03, 0.1), (0.12, 0.112), (0.2, 0.104), (0.24, 0.09)], n=12, mat=2)              # (the night's snow on its feet)
        return mb.obj('proto_lantern_stand', [mats.mat('verm'), mats.mat('gilt_bronze'), mats.mat('snow')], proto_coll())
    return _p('lantern_stand', make)


def standing(name, P, yaw, coll_, color='red', seed=3, scale=0.62, power=20.0, gain=0.0):
    """Palace lanterns on stands on the ground, chest-high; yaw: which way the crook is bent (0: north).  power, gain: one for all, or a list."""
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_stands', proto_lantern_stand(), P, quat_z(yaw), None, coll_)
    hooks = P + np.stack([-np.sin(yaw) * 0.36, np.cos(yaw) * 0.36, np.full(len(P), 1.66 - 0.1 * scale)], 1)
    return hang(name + '_lan', hooks, coll_, 'gongdeng', color, scale, seed, yaw=yaw, power=power, gain=gain, cord=0.1)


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


def proto_mast(h=11.0, one=False):
    """灯杆: a tall timber lantern mast held upright by a pair of clamping stones (夾杆石),
    iron hoops, a crossbar (橫擔) at the top with a gilt finial; lantern strings hang from
    the crossbar ends at (±1.15, 0, h - 0.55).  one: an arm to one side (+x) only."""
    def make():
        mb = MB()
        for (hx, hy, z0, z1) in ((0.86, 0.72, 0.0, 0.1), (0.8, 0.66, 0.1, 0.13), (0.7, 0.56, 0.13, 0.2), (0.76, 0.62, 0.2, 0.28)):
            boxz(mb, -hx, -hy, z0, hx, hy, z1, mat=1)          # the base slab, moulded
        boxz(mb, -0.74, -0.6, 0.281, 0.74, 0.6, 0.31, mat=4)
        up = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))      # drawn in (y, z), its thickness along x
        a = np.linspace(0, math.pi, 13)

        def stone(hw, zf, zs, rise):                         # a slab with sloping shoulders and a round head
            top = [(hw * math.copysign(abs(math.cos(t)) ** 0.8, math.cos(t)), zs + rise * math.sin(t) ** 0.9) for t in a]
            return [(-hw, zf), (hw, zf)] + top
        for sx in (-1, 1):                                   # the two clamp stones either side of the foot
            x0, x1 = sorted((sx * 0.155, sx * 0.44))
            prism(mb, stone(0.37, 0.28, 1.28, 0.3), x0, x1, mat=1, M=up)
            xo = sx * 0.44
            q0, q1 = sorted((xo, xo + sx * 0.018))
            prism(mb, stone(0.29, 0.68, 1.22, 0.24), q0, q1, mat=1, M=up)                                  # raised panel on the outer face
            q0, q1 = sorted((xo, xo + sx * 0.034))
            prism(mb, stone(0.16, 0.8, 1.14, 0.16), q0, q1, mat=1, M=up)
            for i in range(5):                               # a row of upturned lotus petals round its foot
                yy = (i - 2) * 0.148
                lathe(mb, [(0.0, 0.0), (0.5, 0.1), (0.62, 0.45), (0.45, 0.8), (0.0, 1.0)], n=6, mat=1, M=T(xo, yy, 0.31) @ Matrix.Diagonal((0.055, 0.12, 0.2, 1.0)))
            boxz(mb, x0 - 0.02, -0.4, 0.53, x1 + 0.02, 0.4, 0.58, mat=1)
            cap = [(0.31 * math.copysign(abs(math.cos(t)) ** 0.8, math.cos(t)), 1.4 + 0.24 * math.sin(t) ** 0.9) for t in a]
            prism(mb, [(-0.31, 1.36), (0.31, 1.36)] + cap, x0 + 0.02, x1 - 0.02, mat=4, M=up)
        for zb in (0.72, 1.12):                              # iron bands round the pair
            for (cx, cy, wx, wy) in ((0, -0.385, 0.94, 0.03), (0, 0.385, 0.94, 0.03), (-0.485, 0, 0.03, 0.8), (0.485, 0, 0.03, 0.8)):
                box(mb, (cx, cy, zb), (wx, wy, 0.055), mat=2)
        cyl(mb, (0, 0, 0.28), 0.155, h - 0.24, n=12, mat=0, r2=0.095)
        for zb in (1.75, h * 0.55, h - 0.9):             # iron hoops
            cyl(mb, (0, 0, zb), 0.175 - 0.07 * zb / h, 0.06, n=10, mat=2)
        box(mb, (0.525, 0, h - 0.55) if one else (0, 0, h - 0.55), (1.55, 0.11, 0.13) if one else (2.6, 0.11, 0.13), mat=0)                     # crossbar
        for sx in (1,) if one else (-1, 1):
            sweep(mb, [(-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04)],
                  [(sx * 0.1, 0, h - 1.4), (sx * 0.45, 0, h - 0.95), (sx * 0.8, 0, h - 0.62)], mat=0, caps=True)  # braces
            cyl(mb, (sx * 1.3, 0, h - 0.62), 0.06, 0.14, n=8, mat=3)                # gilt end caps
        lathe(mb, [(0.0, h), (0.1, h), (0.14, h + 0.1), (0.1, h + 0.24), (0.04, h + 0.34), (0.0, h + 0.4)], n=10, mat=3)
        return mb.obj(f'proto_mast_{int(h)}{"_one" if one else ""}', [mats.mat('wood_dark'), mats.mat('stone_gray'), mats.mat('black'), mats.mat('gold'),
                                               mats.mat('snow')], proto_coll())
    return _p(('mast', round(h, 1), one), make)


FEET = []          # where the masts stand: somebody walks out to each of them to light it (people.lamplighters)


def masts(name, P, coll_, seed=5, h=10.0, scale=0.9, yaw=None, power=95.0, low=3.9):
    """Lantern masts, the smaller kin of the 天燈: one line over the arm, and on it whatever the people of the lantern shop had -
    a palace lantern low down, where it lights the snow, and above it three smaller ones, each of its own kind and size, at
    unequal heights.  (Two strings of three like globes from a crossbar are a boulevard lamp.)"""
    P = np.asarray(P, float).reshape(-1, 3)
    FEET.extend((float(p[0]), float(p[1])) for p in P)
    r = rng(seed)
    yaw = r.uniform(-0.6, 0.6, len(P)) + np.where(P[:, 0] < 0, 0.0, math.pi) if yaw is None else np.broadcast_to(np.asarray(yaw, float), (len(P),))
    instance(name + '_masts', proto_mast(h, one=True), P, quat_z(yaw), None, coll_)
    kinds = ('shadeng', 'gourd', 'ball', 'lotus', 'tong')
    size = dict(shadeng=0.62, gourd=0.74, ball=0.7, lotus=0.78, tong=0.66)
    big, small, bm, n = [], {}, MB(), 0
    rope = [(-0.008, -0.008), (0.008, -0.008), (0.008, 0.008), (-0.008, 0.008)]
    for i, (p, a) in enumerate(zip(P, yaw)):
        c, s_ = math.cos(a), math.sin(a)
        z0 = h - 0.62
        e = p + np.array([1.15 * c, 1.15 * s_, 0.0])
        lee = np.array([0.05, -0.04, 0.0]) * r.uniform(0.5, 1.4)
        at = lambda z: e + lee * (z0 - z) + np.array([0, 0, z])
        z = low + r.uniform(-0.4, 0.5) + 1.3 * scale
        big.append(at(z - 1.3 * scale))
        for k in range(3 if i % 3 else 2):
            kd = kinds[int(r.integers(0, len(kinds)))]
            q = size[kd] * r.uniform(0.8, 1.2)
            z += r.uniform(0.16, 0.75) + 0.95 * q
            if z > z0 - 0.35:
                break
            small.setdefault((kd, ('red', 'white', 'red')[(i + k) % 3], round(q, 2)), []).append(at(z))
            n += 1
        sweep(bm, rope, [tuple(at(low + 1.2 * scale)), tuple(at(z0))], mat=1)
        t = np.linspace(0, 1, 12)
        a0, a1 = e + np.array([-0.06 * c, -0.06 * s_, z0]), p + np.array([0.1 * c, 0.1 * s_, 1.45])
        belly = np.sin(math.pi * t ** 1.5) * r.uniform(0.25, 0.45)
        sweep(bm, rope, [tuple(a0 * (1 - u) + a1 * u + np.array([c, s_, 0]) * (q + 0.4 * (1.0 - u) * u) + lee * 3 * q) for u, q in zip(t, belly)], mat=1)
        for k in range(3):
            lathe(bm, [(0.12 + 0.012 * k, -0.015), (0.137 + 0.012 * k, 0.0), (0.12 + 0.012 * k, 0.015)], n=12, c=(p[0], p[1], p[2] + 1.42 - 0.033 * k), mat=1)
    bm.obj(name + '_lines', [mats.mat('streamer_silk'), mats.mat('wood_dark')], coll_)
    for g, ((kd, col, q), at_) in enumerate(sorted(small.items())):
        hang(f'{name}_lan_s{g}', np.array(at_), coll_, kd, col if (kd, col) != ('gourd', 'white') else 'red', q, seed + 1 + g, power=9.0)
    hang(name + '_lan', np.array(big), coll_, 'gongdeng', 'red', scale, seed, power=power)
    return n + len(big)


def streamer(mb, x, y, z, w, L, yaw, r, col=(0.4, 0.235, 0.05), edge=(0.2, 0.024, 0.016), mat=0, wood=1, nu=15, nv=52, deep=1.0):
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
                  0.2 * np.sin(2 * math.pi * (5.1 * U + 1.3 * V) + f[2])) * deep
    # the cloth keeps its width, so where it folds it draws in
    half = w / 2 * (1 - 1.35 * amp / 0.117 * 0.3)
    # never quite still: what wind there is comes from the north-west, bellies it out and carries its foot off to the south-east, as it
    # does with the lanterns on the same mast; the foot turns a little on itself
    along, out = 0.72 * c - 0.69 * s_, -0.72 * s_ - 0.69 * c
    # (edgewise it can only lean as a whole: bent in its own plane it was a strip of card)
    sway = out * (0.4 + 0.2 * abs(math.sin(f[3]))) * V ** 1.5 + 0.16 * V * np.sin(4.6 * V + f[4])
    swing = along * (0.2 + 0.12 * abs(math.cos(f[5]))) * V + 0.03 * V * np.sin(5.2 * V + f[2])
    twist = 1.1 * V ** 1.2 * np.sin(2.6 * V + f[1])
    p, q = (U - 0.5) * 2 * half, fold
    P = W(p * np.cos(twist) - q * np.sin(twist) + swing, p * np.sin(twist) + q * np.cos(twist) + sway, -L * V)
    # three tails: the hem cut up between the points
    hem = np.abs(((U * 3) % 1.0) - 0.5) * 2
    P[..., 2] += np.where(V > 0.9, (V - 0.9) / 0.1, 0.0) * 0.32 * hem ** 1.4
    band = (np.minimum(U, 1 - U) < 0.056 / w) | (V < 0.02) | ((V > 0.86) & (V < 0.875)) | ((V > 0.045) & (V < 0.058))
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
    FEET.extend((float(p[0]), float(p[1])) for p in P)
    r = rng(seed)
    yaw = r.uniform(-0.5, 0.5, len(P)) + np.where(P[:, 0] < 0, 0.0, math.pi)
    instance(name + '_masts', proto_mast(h), P, quat_z(yaw), None, coll_)
    big, small, bm = [], [], MB()
    for i, (p, a) in enumerate(zip(P, yaw)):
        c, s_ = math.cos(a), math.sin(a)
        e = p + np.array([1.15 * c, 1.15 * s_, 0.0])
        top = low + r.uniform(-0.5, 0.5)
        z0 = p[2] + h - 0.62
        # the breath of the north-west wind leans the whole string a little; the free end of the line runs slack from the arm to a
        # cleat on the mast
        lee = np.array([0.045, -0.035, 0.0]) * r.uniform(0.6, 1.4)                                                       # (metres to a metre of line)
        at = lambda z: e + lee * (z0 - p[2] - z) + np.array([0, 0, z])
        big.append(at(top))
        rope = [(-0.009, -0.009), (0.009, -0.009), (0.009, 0.009), (-0.009, 0.009)]
        sweep(bm, rope, [tuple(at(top + 1.3 * scale)), tuple(at(z0 - p[2]))], mat=1)                                     # the hoisting line
        t = np.linspace(0, 1, 13)
        a0, a1 = e + np.array([-0.07 * c, -0.07 * s_, h - 0.62]), p + np.array([0.11 * c, 0.11 * s_, 1.45])
        belly = np.sin(math.pi * t ** 1.5) * r.uniform(0.32, 0.5)
        sweep(bm, rope, [tuple(a0 * (1 - u) + a1 * u + np.array([c, s_, 0]) * (q + 0.45 * (1.0 - u) * u) + lee * 4 * q) for u, q in zip(t, belly)], mat=1)
        for k in range(3):                                                                                              # what is left of it, coiled on the cleat
            lathe(bm, [(0.125 + 0.012 * k, -0.016), (0.143 + 0.012 * k, 0.0), (0.125 + 0.012 * k, 0.016)], n=12, c=(p[0], p[1], p[2] + 1.42 - 0.035 * k), mat=1)
        for k in range(2):
            small.append(at(top + 1.3 * scale + 1.0 + 1.25 * k))
        bx, by = p[0] - 1.15 * c, p[1] - 1.15 * s_
        w = 1.12
        for sx in (-1, 1):                                                                                          # two cords to the rod
            q0, q1 = np.array([bx, by, z0]), np.array([bx + sx * w / 2 * c, by + sx * w / 2 * s_, z0 - 0.55])
            sweep(bm, [(-0.006, -0.006), (0.006, -0.006), (0.006, 0.006), (-0.006, 0.006)], [tuple(q0), tuple(q1)], mat=1)
        # (wide soft silk of one dye, its border only a shade darker: narrow, with a border of another colour, it was warning tape)
        streamer(bm, bx, by, z0 - 0.56, w, 5.2 + r.uniform(-0.4, 0.5), a + r.uniform(-0.4, 0.4), r, nu=31, deep=1.9,
                 col=(0.27, 0.032, 0.021) if i % 2 == 0 else (0.33, 0.2, 0.052), edge=(0.165, 0.02, 0.015) if i % 2 == 0 else (0.24, 0.135, 0.034))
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


def racks(name, P, yaw, coll_, seed=9, w=6.0, h=5.4, n=3, kind='gongdeng', color='red', scale=0.78, strings=True):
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
            if w >= 4.0 and strings:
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
        from .core import sweep as sw
        _trunk(mb, path, 0.45, r)
        lean = r.normal(0, 1.2, 2)                       # crowns grow lopsided toward the light
        for i in range(30):
            z = r.uniform(h * 0.3, h * 1.0)
            rad = (1.0 - (z / h) ** 1.4) * 4.2 + 0.9
            a = r.uniform(0, 2 * math.pi)
            d = r.uniform(0.3, 1.0) * rad * 0.85
            c = np.array((wob[-1][0] + d * math.cos(a) + lean[0] * z / h, wob[-1][1] + d * math.sin(a) + lean[1] * z / h, z))
            s = r.choice([r.uniform(0.6, 1.1), r.uniform(1.2, 2.2)], p=[0.4, 0.6]) * (1.15 - z / h * 0.45)
            wide, flat = s * r.uniform(1.0, 1.35), s * r.uniform(0.5, 0.85)
            c[2] = max(z, 3.7 + 1.3 * flat)                                  # (the lowest sprays a good way over a man's head: they are old trees)
            _clump(mb, c, (wide, s, flat), r, mat=0)
            # crooked limb from the trunk into the clump
            iz = min(11, int(np.clip(z - 1.2, 0, h * 0.75) / (h * 0.75) * 11))
            p0 = np.r_[wob[iz], zs[iz]]
            mid = (p0 + c) / 2 + np.r_[r.normal(0, 0.3, 2), 0.3]
            sw(mb, [(0.11, 0), (0, 0.11), (-0.11, 0), (0, -0.11)], np.array([p0, mid, c - (0, 0, s * 0.3)]), up=(0, 0, 1), mat=1, smooth=True)
        return mb.obj(f'proto_cypress_{seed}', [mats.mat('foliage'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('cypress', seed), make)


def proto_juniper(seed=0):
    """Juniper (檜柏): a tall dark flame of a tree, its sprays pressed close and climbing, the snow lying
    on the shoulder of each."""
    def make():
        r = rng(150 + seed)
        mb = MB()
        h = 13.0
        from .core import sweep as sw
        zs = np.linspace(0, h * 0.9, 9)
        wob = np.cumsum(r.normal(0, 0.07, (9, 2)), 0)
        _trunk(mb, np.c_[wob, zs], 0.3, r)
        fat, z0 = r.uniform(1.25, 1.9), r.uniform(2.3, 3.5)
        n = 46
        for i in range(n):
            t = (i + r.uniform(0, 1)) / n                                    # foot of the crown to its tip
            z = z0 + (h - z0) * t
            R = fat * (1 - t) ** 0.75 * min(1.0, 0.55 + 2.4 * t) + 0.12
            a = i * 2.4 + r.normal(0, 0.4)
            iz = min(8, int(z / (h * 0.9) * 8))
            c = (wob[iz][0] + R * 0.62 * math.cos(a), wob[iz][1] + R * 0.62 * math.sin(a), z)
            k = R * r.uniform(0.42, 0.7) + 0.16
            _clump(mb, c, (k, k, k * r.uniform(1.3, 1.9)), r, mat=0, load=0.95)
        # the clumps hide each other's crowns, and what the snow finds to lie on is the ends of the sprays all round the tree: a hundred little
        # shelves of it, bowed under their load, thickest where the crown is broad (without them the tallest tree of the garden had none)
        n = 260
        t = 0.98 * r.random(n) ** 1.1
        R = fat * (1 - t) ** 0.75 * np.minimum(1.0, 0.55 + 2.4 * t) + 0.12
        a, z = r.uniform(0, 2 * math.pi, n), z0 + (h - z0) * t
        o = np.stack([np.interp(z, zs, wob[:, 0]), np.interp(z, zs, wob[:, 1])], 1)
        u = np.linspace(0.0, 1.0, 6)
        rho = (R * r.uniform(0.72, 0.95, n))[:, None] + ((0.16 + 0.24 * R) * r.uniform(0.8, 1.3, n))[:, None] * u
        az = a[:, None] + np.cumsum(r.normal(0, 0.05, (n, 6)), 1)
        S = np.stack([o[:, :1] + rho * np.cos(az), o[:, 1:] + rho * np.sin(az), z[:, None] - r.uniform(0.05, 0.26, n)[:, None] * u ** 1.6 + 0.09], -1)
        W = r.uniform(0.13, 0.36, n) * (0.6 + 0.3 * R)
        _loaves(mb, S, W, W * r.uniform(0.5, 0.9, n), r, mat=2, rag=0.26)
        return mb.obj(f'proto_juniper_{seed}', [mats.mat('foliage'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('juniper', seed), make)


def _limb(mb, P, R, r, n=8, mat=1, rib=0.12):
    """A limb of an old tree along P (k, 3), R thick (radius, from its root to its end), its bark in ribs that wind about it."""
    from .core import frames
    P = np.asarray(P, float)
    _, S, Up = frames(P, (0.31, 0.17, 0.94))
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    k = np.arange(len(P))[:, None]
    q = np.asarray(R, float)[:, None] * (1 + rib * np.cos(2 * a + r.uniform(0, 6.28) + 0.5 * k) + 0.6 * rib * np.cos(3 * a + r.uniform(0, 6.28) - 0.7 * k) + r.normal(0, 0.3 * rib, (len(P), n)))
    V = P[:, None] + S[:, None] * (q * np.cos(a))[..., None] + Up[:, None] * (q * np.sin(a))[..., None]
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(P) - 1) for j in range(n)]
    mb.add(V.reshape(-1, 3), F + [tuple(range((len(P) - 1) * n, len(P) * n))], mat=mat, smooth=True)


def proto_ancient(seed=0):
    """古柏, one of the garden's oldest cypresses, planted when the palace was built and gnarled already in 1644: a trunk as thick as a man's arms can
    clasp, wound like a rope and leaning, bare to twice a man's height; there it breaks up into crooked limbs, one of the leaders dead these many years and
    bleached, its antlers standing out of the crown; and the green only in clouds at the ends of the limbs, the sky between them.  (The juniper that stood
    here, close and pointed, was taken for a Christmas tree.)"""
    def make():
        r = rng(1701 + 13 * seed)
        mb = MB()
        h = (12.0, 13.2, 10.6)[seed % 3]
        fork = h * r.uniform(0.44, 0.52)
        zs = np.linspace(0, fork, 13)
        a0, hand = r.uniform(0, 2 * math.pi), r.choice([-1, 1])
        lean = np.array([math.cos(a0 + 2.0), math.sin(a0 + 2.0)]) * r.uniform(0.09, 0.17)
        q = a0 + hand * 0.8 * zs
        bend = np.c_[np.cos(q), np.sin(q)] * (0.055 * zs)[:, None] + lean * zs[:, None] + np.outer(np.sin(zs / fork * math.pi), (-lean[1], lean[0])) * 1.6
        P = np.c_[bend - bend[0], zs]
        _trunk(mb, P, 0.52, r)
        away = math.atan2(lean[1], lean[0])                                                  # (its crown hangs to the side it leans to)
        spines, wide, green = [], [], []

        def crook(p, d, L, up, kink, n):
            pts, d = [np.asarray(p, float)], np.asarray(d, float)
            for _ in range(n - 1):
                d = d / np.linalg.norm(d) + r.normal(0, kink, 3) * (1.0, 1.0, 0.7) + (0.0, 0.0, up)
                d /= np.linalg.norm(d)
                pts.append(pts[-1] + d * L / (n - 1) * r.uniform(0.7, 1.3))
            return np.array(pts)

        def at(Q, g):
            f = g * (len(Q) - 1)
            i = min(int(f), len(Q) - 2)
            return Q[i] + (Q[i + 1] - Q[i]) * (f - i), (Q[i + 1] - Q[i]) / np.linalg.norm(Q[i + 1] - Q[i])

        def bough(p, d, L, R0, up, live=True, nsub=5, big=1.0):
            Q = crook(p, d, L, up, 0.3, 9)
            R = R0 * (1 - np.linspace(0, 1, 9) ** 1.2 * (0.78 if live else 0.6))
            _limb(mb, Q, R, r)
            spines.append(Q[1:7] + (0, 0, 1) * R[1:7, None])
            wide.append(R0 * 1.5)
            for j in range(nsub):
                g = 0.34 + 0.66 * (j + r.uniform(0.2, 0.9)) / nsub if live else r.uniform(0.25, 0.95)
                p1, t = at(Q, min(g, 0.99))
                s = np.cross(t, (0, 0, 1.0))
                s /= max(np.linalg.norm(s), 1e-6)
                e = t * r.uniform(0.35, 0.9) + s * (1 if j % 2 else -1) * r.uniform(0.6, 1.1) + (0, 0, r.uniform(0.0, 0.5))
                l = L * r.uniform(0.2, 0.4) * (1.15 - 0.5 * g) + 0.3
                B = crook(p1, e, l, 0.06, 0.28, 6)
                r1 = R0 * (0.42 if live else 0.3) * (1.1 - 0.6 * g)
                _limb(mb, B, r1 * np.linspace(1, 0.3, 6), r, n=6)
                if live:
                    spines.append(B + (0, 0, 1) * (r1 * np.linspace(1, 0.3, 6))[:, None])
                    wide.append(r1 * 1.8)
                    green.append((B[-1], big * r.uniform(0.5, 0.95) * (1.1 - 0.35 * g)))
                    if r.random() < 0.55:
                        green.append((B[3] + r.normal(0, 0.18, 3), big * r.uniform(0.34, 0.6)))
                else:                                                                        # the snags of a dead one fork once more
                    for _ in range(2):
                        p2, t2 = at(B, r.uniform(0.3, 0.9))
                        _limb(mb, crook(p2, t2 + r.normal(0, 0.7, 3), 0.4 * l, 0.1, 0.25, 4), r1 * np.linspace(0.45, 0.12, 4), r, n=5)
            if live:
                green.append((Q[-1], big * r.uniform(0.6, 1.0)))

        top, rt = P[-1], 0.3
        # the leaders: two alive, one dead and broken
        for j in range(3):
            az = away + (0.0, 2.2, -2.0)[j] + r.normal(0, 0.3)
            out = (0.5, 0.7, 0.35)[j]
            d = (math.cos(az) * out, math.sin(az) * out, 1.0)
            if j < 2:
                bough(top - (0, 0, 0.25), d, (h - fork) * (1.05, 0.85)[j] * 1.1, rt * (0.85, 0.72)[j], 0.05, nsub=8, big=1.12)
            else:
                bough(top - (0, 0, 0.35), d, (h - fork) * 1.02, rt * 0.62, 0.06, live=False, nsub=7)
        # limbs off the trunk, more and longer on the leaning side, the lowest twice a man's height up
        nl = 6
        for j in range(nl):
            z = fork * (0.56 + 0.4 * (j + r.uniform(0.0, 0.8)) / nl)
            az = away + (j * 2.4 + r.normal(0, 0.35))
            k = 1.0 + 0.35 * math.cos(az - away)
            c = np.array([np.interp(z, zs, P[:, 0]), np.interp(z, zs, P[:, 1]), z])
            bough(c, (math.cos(az), math.sin(az), r.uniform(0.1, 0.5)), k * r.uniform(2.2, 3.3), 0.15 * r.uniform(0.8, 1.15), 0.06, nsub=5)
        for _ in range(3):                                                                   # stubs where limbs have come off
            z, az = fork * r.uniform(0.3, 0.7), r.uniform(0, 6.28)
            c = np.array([np.interp(z, zs, P[:, 0]), np.interp(z, zs, P[:, 1]), z])
            _limb(mb, crook(c, (math.cos(az), math.sin(az), 0.35), r.uniform(0.6, 1.0), 0.1, 0.12, 4), np.linspace(0.13, 0.07, 4), r)
        for c, s in green:                                                                   # clouds of it, each flat and ragged, wider than high
            c = np.array(c)
            f = s * r.uniform(0.42, 0.66)
            c[2] = max(c[2], 3.4 + f)
            _clump(mb, c, (s * r.uniform(0.95, 1.35), s, f), r, mat=0, pads=True)
        spines = np.array([np.array([np.interp(np.linspace(0, 1, 6), np.linspace(0, 1, len(S)), S[:, k]) for k in range(3)]).T for S in spines])
        wide = np.array(wide)
        sg = np.diff(spines, axis=1)
        flat = (np.abs(sg[..., 2]) / np.maximum(np.linalg.norm(sg, axis=2), 1e-6)).max(1) < 0.76          # (nothing lies on one that climbs anywhere: over a steep length the loaf stood up like a sheet of card)
        _loaves(mb, spines[flat], wide[flat], wide[flat] * 0.55, r)
        return mb.obj(f'proto_ancient_{seed}', [mats.mat('foliage'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('ancient', seed), make)


def proto_pine(seed=0):
    """Pine (油松): a bent trunk and limbs going round it in storeys, each limb a flat fan of branchlets set with needle tufts and
    bowed under what lies on it.  The snow follows the branchlets in long loaves: from above a tree is storeys of white fingers with
    the dark between them, from below dark boughs edged with white.
    Three habits: 0 an old one, broad and flat-headed; 1 a young one, still pointed; 2 a tall one, bare for half its height."""
    def make():
        r = rng(200 + seed)
        mb = MB()
        from .core import sweep as sw
        kind = seed % 3
        h, z0, n = ((10.5, 3.6, 21), (10.0, 1.7, 30), (14.5, 7.0, 19))[kind]
        m = 13
        zs = np.linspace(-0.4, h * 0.95, m)
        wob = np.cumsum(r.normal(0, (0.3, 0.07, 0.17)[kind], (m, 2)), 0)
        wob -= wob[0]
        trunk = np.c_[wob, zs]
        for a_, b_, q in ((0, 5, 0.33), (4, 9, 0.24), (8, m, 0.13)):
            sw(mb, [(q * math.cos(t), q * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 8)[:-1]], trunk[a_:b_], up=(1, 0, 0), mat=1, smooth=True)
        C, R, N, SN, spines, wide = [], [], [], [], [], []
        for i in range(n):
            t = (i + r.uniform(0.1, 0.9)) / n
            if kind == 0:                                            # gathered into four or five storeys
                t = 0.72 * t + 0.28 * (math.floor(t * 4.6) + 0.55) / 4.6
            z = z0 + (h - z0) * min(t, 0.99)
            L = (3.9 * (1 - 0.5 * t ** 2.2), 3.0 * (1 - t) ** 0.85 + 0.45, 3.1 * math.sin(math.pi * (0.3 + 0.55 * t)))[kind] * r.uniform(0.72, 1.12)
            az = i * 2.4 + r.normal(0, 0.35)
            rise, sag = (r.uniform(0.05, 0.32), r.uniform(0.2, 0.36)) if t < 0.85 else (r.uniform(0.25, 0.55), r.uniform(0.2, 0.35))
            u = np.linspace(0, 1, 8)
            root = np.array([np.interp(z, zs, wob[:, 0]), np.interp(z, zs, wob[:, 1]), z])
            bend = az + np.cumsum(r.normal(0, 0.07, 8))
            step = np.c_[np.cos(bend), np.sin(bend)] * L / 7.0
            xy = root[:2] + np.r_[np.zeros((1, 2)), np.cumsum(step[1:], 0)]
            limb = np.c_[xy, z + L * (rise * u - sag * u ** 2)]
            for a_, b_, q in ((0, 4, 0.085), (3, 8, 0.045)):
                sw(mb, [(q, 0), (0, q), (-q, 0), (0, -q)], limb[a_:b_], up=(0, 0, 1), mat=1, smooth=True)
            nb = int(4 + 2.6 * L)
            twigs = [(limb[2:], 0.75)]                               # the end of the limb itself, then the branchlets either side of it
            for j in range(nb):
                g = 0.2 + 0.78 * (j + r.uniform(0.2, 0.8)) / nb
                p = np.array([np.interp(g, u, limb[:, k]) for k in range(3)])
                d = az + (1 if j % 2 else -1) * (1.12 - 0.6 * g) + r.normal(0, 0.14)
                l = L * 0.44 * (1 - 0.6 * g) * min(1.0, 0.45 + 2.2 * g) * r.uniform(0.75, 1.25) + 0.22
                v = np.linspace(0, 1, 6)
                d = d + np.cumsum(r.normal(0, 0.08, 6))
                twigs.append((np.c_[p[0] + np.cos(d) * v * l, p[1] + np.sin(d) * v * l, p[2] + l * (0.05 * v - 0.2 * v ** 2)], 1.0))
            for q, k in twigs:
                l = float(np.linalg.norm(q[-1] - q[0]))
                nt = int(max(4, l / 0.105))
                g = np.r_[r.uniform(0.08, 1.0, nt), 1.02]
                f = np.clip(g, 0, 1) * (len(q) - 1)
                k0 = np.minimum(f.astype(int), len(q) - 2)
                p = q[k0] + (q[k0 + 1] - q[k0]) * (f - k0)[:, None]
                d = q[-1] - q[0]
                d = d / max(1e-6, np.linalg.norm(d))
                s_ = np.array((-d[1], d[0], 0.0))
                off = r.normal(0, 0.085, len(g)) * (1.15 - 0.6 * g)
                sw(mb, [(0.013, 0.0), (-0.0065, 0.0112), (-0.0065, -0.0112)], q[::1 if len(q) < 5 else 2] if len(q) != 6 else q[[0, 2, 5]], up=(0, 0, 1), mat=1, smooth=True)
                low = r.uniform(0, 1, len(g)) < 0.3                  # some hang below, in the dark
                p = p + s_ * off[:, None] + np.c_[np.zeros((len(g), 2)), np.where(low, r.uniform(-0.2, -0.05, len(g)), r.uniform(-0.02, 0.07, len(g)))]
                C.append(p)
                R.append(r.uniform(0.15, 0.29, len(g)))
                N.append((0, 0, 1.0) + d * (0.25 + 0.75 * g)[:, None] + s_ * (off * 3.0)[:, None] + r.normal(0, 0.28, (len(g), 3)))
                SN.append(np.where(low, 0.0, (r.uniform(0, 1, len(g)) > 0.3) * r.uniform(0.6, 1.0, len(g))))
                # its load: one loaf, or two with a gap where some has slipped off
                cut = [(r.uniform(0.0, 0.2), r.uniform(0.8, 0.98))]
                if l > 0.8 and r.random() < 0.35:
                    e = r.uniform(0.35, 0.65)
                    cut = [(cut[0][0], e - 0.07), (e + 0.07, cut[0][1])]
                for e0, e1 in cut:
                    f = np.linspace(e0, e1, 7) * (len(q) - 1)
                    k0 = np.minimum(f.astype(int), len(q) - 2)
                    spines.append(q[k0] + (q[k0 + 1] - q[k0]) * (f - k0)[:, None] + (0, 0, 0.05))
                    wide.append(r.uniform(0.2, 0.38) * k * min(1.0, 0.55 + 0.45 * l))
        C, R, N, SN = np.concatenate(C), np.concatenate(R), np.concatenate(N), np.concatenate(SN)
        _tufts(mb, C, R, N, SN, r.uniform(0, 1, len(C)), r, mat=0, k=27, inner=(0.1, 0.2), brush=1.0)
        wide = np.array(wide)
        _loaves(mb, spines, wide, wide * r.uniform(0.34, 0.52, len(wide)), r)
        return mb.obj(f'proto_pine_{seed}', [mats.mat('pine'), mats.mat('bark'), mats.mat('snow')], proto_coll())
    return _p(('pine', seed), make)


def _tufts(mb, C, R, N, snow, tone, r, mat=0, k=13, inner=(0.13, 0.24), droop=0.25, brush=0.0):
    """Needle tufts as spiky stars (alternating long / short radii) in the planes normal to N,
    centres raised and tips drooping. Per-corner colour carries (snow exposure, tone, radial 0..1).
    brush: 0..1, how far the needles stand out of that plane, each at its own angle: near the lens a flat one is a star, not a tuft."""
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
    if brush:
        up = np.where((j % 2 == 0)[None, :], r.uniform(-0.3, 1.15, (m, 2 * k)) * brush, 0.0)          # (its angle over the plane)
        P = C[:, None, :] + (P - C[:, None, :]) * np.cos(up)[..., None] + N[:, None, :] * (np.sin(up) * rad)[..., None]
        jit = 0.0
    P -= N[:, None, :] * (((rad / R[:, None]) ** 2 * droop - jit) * R[:, None])[..., None]
    ctr = C + N * (R * 0.12)[:, None]
    V = np.concatenate([ctr[:, None, :], P], 1).reshape(-1, 3)
    nv = 2 * k + 1
    base = (np.arange(m) * nv)[:, None]
    F = np.stack([np.broadcast_to(base, (m, 2 * k)), base + 1 + j[None, :], base + 1 + (j[None, :] + 1) % (2 * k)], -1).reshape(-1, 3)
    radial = np.concatenate([np.zeros((m, 1)), rad / (1.2 * R[:, None])], 1).ravel()
    vcol = np.stack([np.repeat(snow, nv), np.repeat(tone, nv), radial, np.ones(m * nv)], -1).astype(np.float32)
    mb.add(V, F, mat=mat, smooth=True, col=vcol[F.ravel()])


def _fronds(mb, C, L, N, snow, tone, r, mat=0, twigs=15, droop=0.22):
    """Sprays of cypress: from each point C a twig L long, going the way of N and up, with side twigs set by turns to its left and right, shorter
    and shorter toward its end - a feather, bowed at the tip, each turned its own way about its stalk.  Corner colours as in _tufts.  (Drawn
    as stars of needles, close to the lens the old cypresses had the leaves of a maple.)"""
    C, L = np.asarray(C, float), np.asarray(L, float)
    m = len(C)
    if m == 0:
        return
    N = np.asarray(N, float)
    D = N / np.linalg.norm(N, axis=1, keepdims=True) + (0.0, 0.0, 0.5) + r.normal(0, 0.22, (m, 3))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    S = np.cross(D, r.normal(0, 1, (m, 3)))
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
    W = np.cross(D, S)
    # the side twigs, and last the stalk itself with what grows close along it
    j = np.arange(twigs)
    u = np.clip(0.1 + 0.8 * (j[None, :] + r.uniform(-0.3, 0.3, (m, twigs))) / (twigs - 1), 0.05, 0.93)
    sg = np.where((j[None, :] + r.integers(0, 2, (m, 1))) % 2 == 0, 1.0, -1.0)
    phi = r.uniform(0.62, 0.98, (m, twigs)) * sg
    ln = L[:, None] * (0.44 * (1 - u) ** 0.7 + 0.1) * r.uniform(0.78, 1.2, (m, twigs))
    u, phi = np.c_[u, np.full(m, 0.0)], np.c_[phi, r.normal(0, 0.06, m)]
    ln, half = np.c_[ln, L * 1.04], np.c_[ln * r.uniform(0.045, 0.08, (m, twigs)), L * 0.03]
    out = np.c_[r.normal(0, 0.24, (m, twigs)), np.zeros(m)]
    c, s = np.cos(phi)[..., None], np.sin(phi)[..., None]
    T, Q = c * D[:, None] + s * S[:, None] + out[..., None] * W[:, None], -s * D[:, None] + c * S[:, None]
    Q = Q + r.normal(0, 0.35, (m, twigs + 1, 1)) * W[:, None]
    B = C[:, None] + D[:, None] * (L[:, None] * u)[..., None]
    M, E = B + T * (0.42 * ln)[..., None], B + T * ln[..., None]
    V = np.stack([B, M + Q * half[..., None], E, M - Q * half[..., None]], 2)                          # sprays, twigs, corners
    far = np.stack([u, u + 0.42 * ln / L[:, None], u + ln / L[:, None], u + 0.42 * ln / L[:, None]], 2)       # how far out along the spray
    V[..., 2] -= droop * L[:, None, None] * np.clip(far, 0, 1.3) ** 2
    n = m * (twigs + 1)
    F = (np.arange(n)[:, None] * 4 + np.arange(4)[None, :])
    vcol = np.stack([np.repeat(snow, 4 * (twigs + 1)), np.repeat(tone, 4 * (twigs + 1)), np.clip(far, 0, 1).ravel(), np.ones(4 * n)], -1).astype(np.float32)
    mb.add(V.reshape(-1, 3), F, mat=mat, smooth=True, col=vcol)


def _loaves(mb, S, W, H, r, mat=2, sec=8, rag=0.2):
    """Snow lying along twigs: over each spine S[i] (k points) a long soft loaf, W[i] wide and H[i] high at its thickest, its
    two edges wandering each on its own, round at both ends and a little below.  (Open below and cut off square it was a broken plaster cast.)"""
    S = np.asarray(S, float)
    if len(S) == 0:
        return
    m, k0 = S.shape[:2]
    k = max(7, k0 + 2)                                              # stations along it, closest where it rounds off
    u = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, k))
    i = np.minimum((u * (k0 - 1)).astype(int), k0 - 2)
    f = (u * (k0 - 1) - i)[None, :, None]
    S = S[:, i] * (1 - f) + S[:, i + 1] * f
    side = np.cross(np.gradient(S, axis=1), (0.0, 0.0, 1.0))
    side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-6)
    prof = np.clip(1 - (2 * u - 1) ** 2, 0, 1) ** 0.42
    prof[0], prof[-1] = 0.04, 0.04
    W, H = (np.broadcast_to(np.asarray(v, float), (m,))[:, None] * prof for v in (W, H))

    def lim(q):                                                     # (it swells and narrows softly from station to station)
        g = r.normal(0, 1, (m, k + 2))
        return np.clip(1 + 1.6 * rag * (0.25 * g[:, :-2] + 0.5 * g[:, 1:-1] + 0.25 * g[:, 2:]), 0.5, 1.6) * q
    a = np.arange(sec) * 2 * np.pi / sec
    ca, sa = np.cos(a), np.sin(a)
    rise = np.where(sa > 0, np.abs(sa) ** 0.8, 0.45 * sa)
    half = np.where(ca[None, None, :] >= 0, lim(0.5 * W)[:, :, None], lim(0.5 * W)[:, :, None]) * (1 + r.normal(0, 0.05, (m, k, sec)))
    P = S[:, :, None, :] + side[:, :, None, :] * (half * ca)[..., None]
    P[..., 2] += lim(H)[:, :, None] * rise * (1 + r.normal(0, 0.07, (m, k, sec))) - 0.012
    n = k * sec
    j, q = np.meshgrid(np.arange(k - 1), np.arange(sec), indexing='ij')
    q1 = (q + 1) % sec
    f = np.stack([j * sec + q, (j + 1) * sec + q, (j + 1) * sec + q1, j * sec + q1], -1).reshape(-1, 4)
    F = (f[None] + (np.arange(m) * n)[:, None, None]).reshape(-1, 4)
    mb.add(P.reshape(-1, 3), F, mat=mat, smooth=True, col=(1.0, 1.0, 1.0, 1.0))


def _trunk(mb, path, rad, r, mat=1):
    """The trunk of an old cypress: ribs and hollows between them winding up it, wide at the foot where they run out into the roots, slimmer toward
    its head.  (Round and even all the way it was a length of pipe.)"""
    P = np.asarray(path, float)
    q = np.linspace(0, 1, 2 * len(P))
    P = np.stack([np.interp(q, np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)], 1)
    zf = np.r_[0.0, 0.18, 0.45, 0.9]
    P = np.vstack([[np.interp(z, P[:, 2], P[:, 0]), np.interp(z, P[:, 2], P[:, 1]), z] for z in zf if z < P[-1, 2]] + [P[P[:, 2] > 1.2]])
    m, n = len(P), 20
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ph, tw = r.uniform(0, 2 * math.pi, 3), r.uniform(0.1, 0.22) * r.choice([-1, 1])
    z = P[:, 2:3] - P[0, 2]
    w = a[None, :] + tw * z
    foot = np.exp(-z / 0.4)
    R = rad * (1.0 - 0.42 * z / max(z.max(), 1e-6) + 0.34 * foot) * (1 + (0.09 + 0.1 * foot) * np.cos(3 * w + ph[0]) + 0.075 * np.cos(5 * w + ph[1] - 0.2 * z) + 0.05 * np.cos(8 * w + ph[2] + 0.3 * z))
    V = np.stack([P[:, :1] + R * np.cos(a), P[:, 1:2] + R * np.sin(a), np.repeat(P[:, 2:3], n, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing='ij')
    j1 = (j + 1) % n
    mb.add(V, np.stack([i * n + j, i * n + j1, (i + 1) * n + j1, (i + 1) * n + j], -1).reshape(-1, 4), mat=mat, smooth=True)


def _snow_sprays(mb, c, s, r, load=1.0, mat=2):
    """What a clump of sprays has caught: long dabs running out from its crown and down over its shoulders, each on a spray of
    its own, the needles dark between them."""
    n = int(np.clip((5 + 16 * s[0] * s[1]) * (0.4 + 0.6 * load), 5, 44))
    q0 = r.uniform(0.0, 0.62, n) * load ** 0.5
    az0 = np.arange(n) * 2.4 + r.normal(0, 0.35, n)
    ln = r.uniform(0.16, 0.46, n) * (0.55 + 0.45 * load)
    # (none in one piece: what one spray holds lies in two to four lumps with the needles up between them, or has half slipped off;
    # whole, a long dab hangs over the clump's shoulder like a limb of wax)
    parts_ = r.integers(2, 5, n)
    who = np.repeat(np.arange(n), parts_)
    k_ = np.concatenate([np.arange(p_) for p_ in parts_])
    keep = r.random(len(who)) < 0.86
    who, k_ = who[keep], k_[keep]
    f0 = (k_ + r.uniform(0.0, 0.18, len(who))) / parts_[who]
    f1 = (k_ + r.uniform(0.72, 1.02, len(who))) / parts_[who]
    q0, n = q0[who] + ln[who] * f0, len(who)
    q = q0[:, None] + (ln[who] * (f1 - f0))[:, None] * np.linspace(0, 1, 6)
    az = (az0[who] + r.normal(0, 0.05, n))[:, None] + np.cumsum(r.normal(0, 0.06, (n, 6)), 1)
    th = np.minimum(q * 1.35, 1.45)
    P = np.stack([c[0] + np.cos(az) * np.sin(th) * s[0], c[1] + np.sin(az) * np.sin(th) * s[1], c[2] + np.cos(th) * s[2] + r.uniform(-0.02, 0.07, (n, 1))], -1)
    W = r.uniform(0.1, 0.27, n) * min(1.0, 0.5 + 0.4 * max(s[0], s[1])) * (1.1 - 0.4 * np.minimum(q0, 1.2))
    _loaves(mb, P, W, W * r.uniform(0.45, 0.8, n), r, mat=mat, rag=0.24)


def _snow_load(mb, c, sx, sy, sz, r, mat=2, reach=(0.6, 1.0), lift=0.07, flat=False):
    """Snow lodged on a crown: a lumpy pillow over the top of the clump, its rim wandering in and
    out so that sprays of needles stand through and past it.  flat: a pine's plate rather than a
    round clump.  A big load is laid as a scatter of smaller lumps with the needles showing between them:
    in one piece it read from below as a plate balanced on the branch."""
    if max(sx, sy) * reach[1] > 0.5:
        n = int(np.clip(sx * sy * reach[1] ** 2 * 11.0, 5, 24))
        for i in range(n):
            a, rho = r.uniform(0, 2 * math.pi), math.sqrt((i + r.random()) / n) * (0.35 * reach[0] + 0.65 * reach[1])
            if flat:
                x, y, z = math.cos(a) * rho * sx, math.sin(a) * rho * sy, sz * 0.5 * (1 - rho * rho) + lift * 0.3
            else:
                t = rho * 1.25
                x, y, z = math.cos(a) * math.sin(t) * sx, math.sin(a) * math.sin(t) * sy, sz * math.cos(t) + lift * 0.3
            k = r.uniform(0.14, 0.4) * (1.15 - 0.5 * rho)
            _snow_load(mb, (c[0] + x, c[1] + y, c[2] + z), k * r.uniform(0.9, 1.6), k, 0.28 * k, r, mat=mat, reach=(0.3, 1.1), lift=0.24 * k, flat=True)
        return
    nu, nv = (6, 18) if max(sx, sy) > 0.4 else (4, 13)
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
        th = lift * math.sqrt(max(0.0, 1 - q ** 3)) - (min(0.09, 0.16 * max(sx, sy)) if i == nu else 0.0)
        V += list(zip(c[0] + x, c[1] + y, c[2] + z + th + lump * (1 - q) + (0 if i < nu else -min(0.02, 0.05 * sx))))
    F = [(0, 1 + j, 1 + (j + 1) % nv) for j in range(nv)]
    F += [(1 + (i - 1) * nv + j, 1 + i * nv + j, 1 + i * nv + (j + 1) % nv, 1 + (i - 1) * nv + (j + 1) % nv) for i in range(1, nu) for j in range(nv)]
    mb.add(np.array(V, float), F, mat=mat, smooth=True, col=(1.0, 1.0, 1.0, 1.0))


def _pads(mb, c, s, r, mat=2):
    """What lies on a cloud of an old cypress.  Its needles stand so close that the snow does not fall through: it has built one flat pad over the top
    of the cloud, a hand thick, its rim ragged and hanging down a little, and a smaller one or two on the shoulders below.  (In lumps, each on a tip
    of its own, it was popcorn.)"""
    nv = 46
    v = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    big = max(s[0], s[1])
    for k in range(1 + (int(r.integers(2, 6)) if big > 0.5 else 1)):
        if k == 0:
            x0, y0, R = r.normal(0, 0.12), r.normal(0, 0.12), r.uniform(0.46, 0.7)
        else:
            a, off = r.uniform(0, 2 * math.pi), r.uniform(0.66, 0.9)
            x0, y0, R = math.cos(a) * off, math.sin(a) * off, r.uniform(0.2, 0.36)
        ph = r.uniform(0, 2 * math.pi, 5)
        rim = R * (1 + 0.2 * np.sin(2 * v + ph[0]) + 0.17 * np.sin(3 * v + ph[1]) + 0.12 * np.sin(5 * v + ph[2]) + 0.12 * np.sin(9 * v + ph[3]) + 0.1 * np.sin(14 * v + ph[4]) + r.normal(0, 0.1, nv))
        # (two fingers thick, sunk into the needles, their tips standing through it: a hand thick and smooth, it was the cap of a mushroom)
        T = r.uniform(0.03, 0.058) * min(1.0, 0.55 + 0.5 * big) * (1.0 if k == 0 else 0.8)
        V = []
        for q, up in ((0.0, 1.0), (0.3, 1.02), (0.58, 1.0), (0.8, 0.94), (0.93, 0.72), (1.0, 0.24), (0.985, -0.5)):
            x, y = x0 + q * rim * np.cos(v), y0 + q * rim * np.sin(v)
            z = s[2] * np.sqrt(np.clip(1.0 - 0.9 * (x * x + y * y), 0.05, 1.0))
            swell = 0.4 * T * np.sin(3.1 * x / max(R, 0.3) + ph[4]) * np.sin(2.7 * y / max(R, 0.3) + ph[0]) * (up > 0.5)
            V.append(np.c_[c[0] + x * s[0], c[1] + y * s[1], c[2] + z - 0.012 + T * up + swell + r.normal(0, 0.09 * T, nv)])
        nr = len(V)
        i = np.arange(nr - 1)[:, None] * nv + np.arange(nv)[None, :]
        j = np.arange(nr - 1)[:, None] * nv + (np.arange(nv)[None, :] + 1) % nv
        F = np.stack([i, i + nv, j + nv, j], -1).reshape(-1, 4)
        mb.add(np.concatenate(V), F, mat=mat, smooth=True)


def _clump(mb, c, s, r, mat=0, load=1.0, pads=False):
    """A lumpy cypress clump: sprays on (and just inside) an ellipsoid shell made knobbly by a few
    random bulges, facing outward; those on the upper shell hold snow."""
    s = np.asarray(s, float)
    r = rng(int(r.integers(1 << 31)))                    # (its own dice: however many sprays it has, the tree keeps its shape)
    area = 4 * np.pi * (s[0] * s[1] + s[0] * s[2] + s[1] * s[2]) / 3
    n = int(np.clip(area * 24.0, 140, 1000))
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
    L = r.uniform(0.28, 0.56, n) * np.clip(0.4 + 0.55 * s.mean(), 0.6, 1.0)          # (shorter on a slender tree)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    _fronds(mb, P - N * (0.4 * L)[:, None], L, N, snow, r.uniform(0, 1, n), r, mat=mat)
    if r.random() < 0.85 * load + 0.1:
        (_pads(mb, c, s, r) if pads else _snow_sprays(mb, c, s, r, load))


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


def cobble(mb, c, s, r, mat=0, n=14):
    """A field stone, worn round by the plough and the frost: one lump, a side or two flatter than the rest."""
    u, v = np.linspace(0, math.pi, n // 2 + 2), np.linspace(0, 2 * math.pi, n, endpoint=False)
    U, W = np.meshgrid(u, v, indexing='ij')
    P = np.stack([np.sin(U) * np.cos(W), np.sin(U) * np.sin(W), np.cos(U)], -1).reshape(-1, 3)
    P = np.sign(P) * np.abs(P) ** r.uniform(0.72, 0.92)               # (nearer a loaf than a ball)
    for _ in range(3):
        d = r.normal(0, 1, 3)
        d /= np.linalg.norm(d)
        over = P @ d - r.uniform(0.72, 0.95)
        P = P - np.maximum(over, 0)[:, None] * d * 0.9
    w = r.normal(0, 1, (4, 3)) * 2.2
    P = P * (1 + 0.035 * np.sin(P @ w.T + r.uniform(0, 6.28, 4)).sum(1))[:, None]
    M = np.array(Matrix.Rotation(r.normal(0, 0.3), 3, 'X') @ Matrix.Rotation(r.normal(0, 0.3), 3, 'Y'))
    a = r.uniform(0, 2 * math.pi)
    P = (P * np.asarray(s, float)) @ M.T
    P = np.c_[P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a), P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a), P[:, 2]] + np.asarray(c, float)
    m = len(u)
    mb.add(P, [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m - 1) for j in range(n)], mat=mat, smooth=True)


def trees(name, P, kind, coll_, seed=0, scale=(0.8, 1.2), variants=3):
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    out = []
    groups = r.integers(0, variants, len(P))
    for v in range(variants):
        sel = groups == v
        if not sel.any():
            continue
        proto = {'cypress': proto_cypress, 'ancient': proto_ancient, 'juniper': proto_juniper, 'pine': proto_pine, 'bare': proto_bare}[kind](v)
        S = r.uniform(*scale, sel.sum())
        out.append(instance(f'{name}_{v}', proto, P[sel], quat_z(r.uniform(0, 2 * math.pi, sel.sum())), S, coll_))
    return out


# ─────────────────────────────────────────────────────────── courtyard furniture
def proto_vat():
    """Bronze water vat (銅缸) on a stone base.  All winter an iron basket of charcoal stood in each and was fed every day:
    「凡遇冬寒，宮中各銅缸木桶，該內官添水湊安鐵芻其中，每日添炭，以防冰凍、備火災，候春融則止」 (酌中志).  Half the lid is
    laid back on the other and the coals show over the lip, to the south."""
    def make():
        mb = MB()
        # carved stone base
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
        # winter lid of boards in two halves, one laid askew on the other, the night's snow lying on both
        r = rng(31)
        for z, turn, R in ((1.745, 0.0, 1.06), (1.80, 0.13, 1.03)):
            a = np.linspace(0.02, math.pi - 0.02, 26)
            ring = np.c_[R * np.cos(a), R * np.sin(a) + 0.04]
            c, k = math.cos(turn), math.sin(turn)
            ring = np.c_[ring[:, 0] * c - ring[:, 1] * k, ring[:, 0] * k + ring[:, 1] * c]
            n = len(ring)
            V = np.vstack([np.c_[ring, np.full(n, z)], np.c_[ring, np.full(n, z + 0.05)]])
            mb.add(V, [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat=2)
        u, v = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(0, 1, 15), indexing='ij')
        x = 1.0 * np.sin(u * math.pi / 2 * 0.985)
        y = v * np.sqrt(1.0 - x * x)
        d = np.minimum(y, 1.0 - np.hypot(x, y)) + 0.012 * np.sin(9 * x + 2.0) * np.sin(7 * y)
        h = 0.15 * (1 - np.exp(-np.clip(d, 0, None) / 0.075)) * (1 + 0.16 * np.sin(4.1 * x + 1.0) * np.sin(3.3 * y + 0.5))
        c, k = math.cos(0.13), math.sin(0.13)
        grid(mb, np.stack([x * c - (y + 0.05) * k, x * k + (y + 0.05) * c, 1.845 + h], -1), mat=3, smooth=True)
        # the water, skinned with ice against the bronze, the basket and its coals
        lathe(mb, [(0.0, 1.52), (1.08, 1.52)], n=36, mat=4)
        q = np.array([0.0, -0.40, 0.0])
        for z in (1.60, 1.84):
            ring = np.array([(q[0] + 0.34 * math.cos(t), q[1] + 0.34 * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 25)])
            sweep(mb, [(0.012 * math.cos(t), 0.012 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6)[:-1]], ring, mat=5)
        for t in np.linspace(0, 2 * math.pi, 19)[:-1]:
            cyl(mb, (q[0] + 0.34 * math.cos(t), q[1] + 0.34 * math.sin(t), 1.40), 0.010, 0.46, n=5, mat=5)
        lathe(mb, [(0.0, 1.50), (0.31, 1.52), (0.325, 1.80), (0.24, 1.87), (0.12, 1.91), (0.0, 1.92)], n=20, mat=6, c=tuple(q))
        for _ in range(46):
            rr, a, w = 0.29 * math.sqrt(r.random()), r.uniform(0, 2 * math.pi), r.uniform(0.03, 0.065)
            lathe(mb, [(0.0, -0.5 * w), (w * 0.9, -0.3 * w), (w, 0.15 * w), (w * 0.6, 0.55 * w), (0.0, 0.6 * w)], n=5, mat=6, smooth=False,
                  M=Matrix.Translation((q[0] + rr * math.cos(a), q[1] + rr * math.sin(a), 1.92 - 0.10 * (rr / 0.29) ** 1.7)) @ Matrix.Rotation(r.uniform(0, 6.3), 4, 'Z') @ Matrix.Rotation(r.uniform(-0.6, 0.6), 4, 'X'))
        return mb.obj('proto_vat', [mats.mat('bronze'), mats.mat('marble'), mats.mat('wood_dark'), mats.mat('snow'), mats.mat('water'), mats.mat('black'), mats.mat('brazier_coal')], proto_coll())
    return _p('vat', make)


def vats(name, P, coll_, power=2.4):
    """Water vats at P (x, y, z), the glow of the coals on lid, lip and the snow before each."""
    P = np.asarray(P, float).reshape(-1, 3)
    instance(name, proto_vat(), P, quat_z(np.zeros(len(P))), None, coll_)
    L = bpy.data.lights.new(name + '_fire', 'POINT')
    L.energy = power * LIGHT_SCALE
    L.color = (1.0, 0.36, 0.10)
    L.shadow_soft_size = 0.16
    unmet(L)
    for i, (x, y, z) in enumerate(P):
        lo = bpy.data.objects.new(f'{name}_fire_{i}', L)
        coll_.objects.link(lo)
        lo.location = (x, y - 0.42, z + 2.12)


def lotus(mb, r0, r1, z0, z1, n, turn=0.0, mat=0):
    """仰覆蓮: a ring of n lotus petals in relief, their roots at radius r0, height z0, their curling tips at r1, z1; a second row
    shows between their tips."""
    nu, nv = 12, 11
    for back in (1, 0):
        u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
        w = np.sqrt(np.clip(1 - (2 * np.clip(v, 0.42, 1) - 0.84) ** 2 / 1.3456, 0, 1)) * (1.03 - 0.2 * back)       # its half width, of the pitch's
        bulge = 0.26 * (1 - u ** 2) ** 0.6 * np.sin(math.pi * np.clip(0.1 + 0.9 * v, 0, 1)) ** 0.7
        r = r0 + (r1 - r0) * (v ** 0.8 - 0.1 * back * v) + (bulge * (1 - 0.45 * back) + 0.18 * v ** 6 - 0.03 * back) * abs(z1 - z0)
        z = z0 + (z1 - z0) * (v * 0.98 + 0.05 * back * v)
        for k in range(n):
            a = 2 * math.pi * (k + turn + 0.5 * back + 0.5 * u * w) / n
            grid(mb, np.stack([r * np.cos(a), r * np.sin(a), z], -1), mat=mat, smooth=True, flip=z1 > z0)


def proto_huabiao():
    """華表 of the 承天門, 9.6 m: an octagonal 須彌座 inside a square balustrade whose corner posts carry small lions (objects() sets
    them), a round shaft 0.98 m thick with a dragon wound about it among clouds - cut in relief, tex.shaft_relief - the cloud
    board through it below the top, a double-lotus dew dish, and the 犼 on it (objects() again) looking out (local -y)."""
    def make():
        from PIL import Image
        from . import ornament, parts
        mb = MB()
        r = rng(77)
        # the balustrade, two spans a side, its corner posts flat on top for the lions
        hw = 1.95
        boxz(mb, -hw - 0.32, -hw - 0.32, 0, hw + 0.32, hw + 0.32, 0.16, mat=0)
        boxz(mb, -hw - 0.2, -hw - 0.2, 0.16, hw + 0.2, hw + 0.2, 0.3, mat=0)
        post, panel = parts._carved_post(0.9), parts._carved_panel(0.9, nom=hw)
        for k in range(4):
            M = T(0, 0, 0.3, k * math.pi / 2)
            mb.extend(post, M @ T(0.0, -hw, 0.0))
            box(mb, (-hw, -hw, 0.5), (0.24, 0.24, 1.0), M=M)
            box(mb, (-hw, -hw, 1.03), (0.3, 0.3, 0.07), M=M)
            for f in (-0.09, 0.09):
                box(mb, (-hw + f, -hw, 0.52), (0.03, 0.265, 0.74), M=M)
                box(mb, (-hw, -hw + f, 0.52), (0.265, 0.03, 0.74), M=M)
            for x in (-hw / 2, hw / 2):
                mb.extend(panel, M @ T(x, -hw, 0.0) @ Matrix.Diagonal((hw - 0.22, 1.0, 1.0, 1.0)))
        # octagonal 須彌座: plinth, waist cut back between two rows of lotus petals
        z0 = 0.3
        lathe(mb, [(0.0, z0), (1.3, z0), (1.3, z0 + 0.2), (1.24, z0 + 0.24), (1.1, z0 + 0.4), (0.99, z0 + 0.45), (0.99, z0 + 0.8), (1.09, z0 + 0.85), (1.22, z0 + 0.99), (1.27, z0 + 1.04),
                   (1.27, z0 + 1.2), (0.0, z0 + 1.2)], n=8, mat=0, smooth=False)
        lotus(mb, 1.0, 1.24, z0 + 0.42, z0 + 0.24, 24)
        lotus(mb, 1.0, 1.23, z0 + 0.83, z0 + 1.02, 24)
        # shaft
        zs, zt, R0 = z0 + 1.2, 8.02, 0.485
        lathe(mb, [(0.0, zs), (0.62, zs), (0.64, zs + 0.05), (0.58, zs + 0.13), (0.5, zs + 0.17), (0.0, zs + 0.17)], n=40, mat=0)
        nz, na = 470, 176
        with Image.open(mats.T('shaft_rel.png')) as im:
            Q = np.asarray(im.split()[0].resize((na, nz), Image.BOX), float)[::-1] / 255.0
        Q = np.hstack([Q, Q[:, :1]])
        t, a = (np.arange(nz) + 0.5) / nz, 2 * math.pi * (np.arange(na + 1) + 0.5) / na
        A, Tt = np.meshgrid(a, t)
        rr = R0 - 0.045 * Tt + 0.1 * (Q - 0.12) * np.clip(30 * Tt * (1 - Tt), 0, 1)
        P = np.stack([rr * np.cos(A), rr * np.sin(A), zs + 0.12 + (zt - zs - 0.12) * Tt], -1)
        grid(mb, P, mat=0, smooth=True, flip=True, UV=np.stack([50.0 + A / (2 * math.pi), Tt], -1))
        # 雲板: one cloud board through the shaft, long to the one side and short to the other, rolled clouds along its top
        c, l_ = ornament.curl, ornament.line
        O = [(-0.5, -0.1), (-0.72, 0.0), (-0.86, 0.12), (-1.0, 0.14), (-1.09, 0.27), (-1.02, 0.41), (-0.86, 0.42), (-0.84, 0.42), (-0.86, 0.56), (-0.74, 0.67), (-0.6, 0.62), (-0.57, 0.6), (-0.46, 0.7), (-0.3, 0.68),
             (0.3, 0.7), (0.47, 0.74), (0.6, 0.64), (0.61, 0.63), (0.72, 0.8), (0.92, 0.8), (1.0, 0.66), (1.0, 0.65), (1.13, 0.76), (1.3, 0.7), (1.34, 0.55), (1.34, 0.54), (1.48, 0.58), (1.6, 0.47), (1.57, 0.33),
             (1.42, 0.27), (1.26, 0.3), (1.13, 0.2), (0.96, 0.16), (0.76, 0.02), (0.5, -0.1), (0.3, -0.16), (-0.3, -0.16)]
        D = [c((-0.96, 0.29), 0.11, 0.05, 0.022, 1.6, 0.4), c((-0.73, 0.53), 0.12, 0.05, 0.022, 1.6, 2.2), c((-0.44, 0.55), 0.12, 0.05, 0.022, 1.6, 1.0, -1), c((0.46, 0.58), 0.13, 0.05, 0.022, 1.6, 2.0),
             c((0.82, 0.64), 0.14, 0.05, 0.024, 1.7, 0.3, -1), c((1.18, 0.6), 0.13, 0.05, 0.022, 1.6, 2.4), c((1.47, 0.44), 0.11, 0.05, 0.02, 1.6, 0.9, -1),
             l_([(-0.92, 0.17), (-0.7, 0.2), (-0.5, 0.3), (0.0, 0.32), (0.55, 0.3), (0.8, 0.36), (1.0, 0.46), (1.3, 0.42)], 0.026, 0.045),
             l_([(-0.74, 0.07), (-0.5, 0.1), (0.0, 0.12), (0.6, 0.1), (0.9, 0.23), (1.2, 0.3)], 0.026, 0.045), l_([(-0.5, -0.04), (0.0, -0.06), (0.5, -0.04), (0.78, 0.1)], 0.024, 0.04)]
        ornament.place(mb, ornament.relief(O, D, 0.03, 0.12, 0.13, 0.05), (0.0, 0.0, zt - 1.02), (1.0, 0.0), 1.0, 0)
        # 承露盤: a dish of two rows of lotus petals
        lathe(mb, [(0.0, zt), (0.46, zt), (0.48, zt + 0.05), (0.6, zt + 0.24), (0.62, zt + 0.27), (0.6, zt + 0.3), (0.52, zt + 0.5), (0.5, zt + 0.52), (0.0, zt + 0.52)], n=40, mat=0)
        lotus(mb, 0.47, 0.7, zt + 0.03, zt + 0.26, 18)
        lotus(mb, 0.49, 0.7, zt + 0.52, zt + 0.29, 18, turn=0.5)
        # snow on the dish and the board, blown half away
        for (x0, x1, z) in ((-1.0, -0.62, 0.42), (0.62, 1.3, 0.72)):
            x = np.linspace(x0, x1, 12)
            top = np.interp(x, [-1.0, -0.86, -0.74, -0.62, 0.62, 0.82, 1.0, 1.16, 1.3], [0.42, 0.5, 0.665, 0.63, 0.66, 0.8, 0.67, 0.75, 0.7])
            y = np.linspace(-1, 1, 7)
            h = 0.05 * np.sin(np.pi * np.linspace(0.08, 0.92, 12))[:, None] * np.sqrt(1 - 0.96 * y[None] ** 2) * r.uniform(0.7, 1.1, (12, 1))
            grid(mb, np.stack([np.repeat(x[:, None], 7, 1), 0.075 * y[None] * np.ones((12, 1)), zt - 1.02 + top[:, None] + h - 0.02], -1), mat=1, smooth=True)
        return mb.obj('proto_huabiao', [mats.mat('marble_shaft'), mats.mat('snow')], proto_coll())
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


BRAZIER_LOW = 0.72                    # how much lower the brazier stands than the numbers of its parts
# the flames over the coals (heaped to 0.79 m): place, foot, radius and height of each
FLAMES = [(x, y, 1.1 * BRAZIER_LOW - 0.1 - 0.13 * math.hypot(x, y), R, H) for x, y, R, H in
          ((0.02, -0.02, 0.31, 0.5), (-0.2, 0.1, 0.22, 0.33), (0.21, -0.13, 0.22, 0.37), (0.06, 0.25, 0.18, 0.27), (-0.1, -0.28, 0.18, 0.28), (0.36, 0.16, 0.11, 0.16),
           (-0.38, -0.08, 0.1, 0.16), (0.25, -0.35, 0.09, 0.15), (-0.29, 0.29, 0.09, 0.14))]


def proto_brazier():
    """火盆: a charcoal brazier - a heavy cast-bronze basin with a thick rolled lip on a squat
    three-legged stand with lion-paw feet and a deep apron, heaped above the rim with glowing
    charcoal, small low flames licking over it.  Set out in the forecourt on a festival night
    so the officials waiting before the 鰲山 could warm their hands."""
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
        # it stands low, the rim at mid-thigh: hands are held out over it, not laid on it
        for q in mb.V:
            q[:, 2] *= BRAZIER_LOW
        top *= BRAZIER_LOW
        # flames: one fire in the middle, smaller ones round it, licks among the coals.  Each is an upright tube, and what is seen
        # in it is drawn by its material along the line of sight (see m_brazier_flame).  UV: a number of its own, 0..1 up it
        n = 22
        th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        for k, (x, y, z0, R, H) in enumerate(FLAMES):
            V = np.concatenate([np.stack([x + R * np.cos(th), y + R * np.sin(th), np.full(n, z0 + q * H)], 1) for q in (0.0, 1.0)])
            F = [(q, (q + 1) % n, n + (q + 1) % n, n + q) for q in range(n)]
            mb.add(V, F, UV=[(k + 0.5, float(v >= n)) for f_ in F for v in f_], mat=2, smooth=True)
        return mb.obj('proto_brazier', [mats.mat('brazier_iron'), mats.mat('brazier_coal'), mats.mat('brazier_flame')], proto_coll())
    return _p('brazier', make)


def _seg_M(p0, d):
    """Rotation taking +z to direction d about the point p0 (for cyl segments)."""
    v = Vector(d).normalized()
    q = Vector((0, 0, 1)).rotation_difference(v)
    return T(*p0) @ q.to_matrix().to_4x4() @ T(*(-np.asarray(p0)))


def proto_brazier_smoke():
    """A thin plume of charcoal smoke rising from a brazier and leaning south-east on the night air: a tube like the plumes of
    the chimneys (UV, fc_axis: see there), seen by the camera only."""
    def make():
        n, k = 22, 16
        t = np.linspace(0, 1, n)
        z = 1.2 + 5.4 * t
        P = np.c_[0.2 * (z - 0.95) + 0.16 * np.sin(5 * t + 1) * t, -0.27 * (z - 0.95) + 0.14 * np.sin(6 * t) * t, z]
        R = 0.13 + 0.75 * t ** 0.8
        d = np.gradient(P, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        A = np.cross(d, (0.0, 1.0, 0.1))
        A /= np.linalg.norm(A, axis=1)[:, None]
        B = np.cross(d, A)
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        V = P[:, None] + (np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None]) * R[:, None, None]
        F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
        u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) / (0.5 * (R[1:] + R[:-1])))]
        mb = MB()
        mb.add(V.reshape(-1, 3), F, UV=[(u[q // k], t[q // k]) for f in F for q in f], mat=0, smooth=True)
        ob = mb.obj('proto_brazier_smoke', [mats.mat('brazier_smoke')], proto_coll())
        ax = ob.data.attributes.new('fc_axis', 'FLOAT_VECTOR', 'POINT')
        ax.data.foreach_set('vector', np.repeat(d, k, 0).astype(np.float32).ravel())
        return ob
    return _p('brazier_smoke', make)


FIRE_ON_MEN = 0.75      # how much more of a brazier's fire falls on the people about it than on the snow (which else is bleached while they stay blue)


def braziers(name, XY, coll_, power=52.0):
    """Charcoal braziers at XY [(x, y)], each with its fire light, a smoke plume and a ring of
    trodden, half-melted snow where people have stood round it."""
    from . import people
    XY = np.asarray(XY, float).reshape(-1, 2)
    C = coll(name, coll_)
    men = bpy.data.collections.get('People')
    r = rng(78)
    P = np.c_[XY, np.zeros(len(XY))]
    power = np.broadcast_to(np.asarray(power, float), (len(XY),))
    yaw = r.uniform(0, 2 * math.pi, len(P))
    fires = instance(name + '_set', proto_brazier(), P, quat_z(yaw), None, C)
    fires['fc_fires'] = [float(v) for q in np.c_[P, yaw] for v in q]                # (for whoever draws the flames)
    sm = instance(name + '_smoke', proto_brazier_smoke(), P, None, r.uniform(0.85, 1.15, len(P)), C)
    camera_only(sm)
    camera_only(proto_brazier_smoke())
    # A fire is a body of light half a man high.  Its glowing heart, level with the rim, lights hands, chests and chins from below
    # and does not reach the ground near by; the tips of the flames look over the rim and lay a ring of light on the snow a step away.
    Ls = {}
    for w in np.unique(power):
        for q, (share, size, col) in enumerate(((0.75, 0.24, (1.0, 0.36, 0.1)), (0.85, 0.2, (1.0, 0.42, 0.13)))):
            L = Ls[w, q] = bpy.data.lights.new(name + '_fire', 'POINT')
            L.energy = share * w * LIGHT_SCALE
            L.color = col
            L.shadow_soft_size = size
            unmet(L)
            near_softened(L, 1.0)
    for i, (x, y) in enumerate(XY):
        for q, z in enumerate((1.14, 1.52)):
            lo = bpy.data.objects.new(f'{name}_fire_{i}{"ab"[q]}', Ls[power[i], q])
            C.objects.link(lo)
            lo.location = (x + 0.03, y - 0.04, z)
            if men:                                     # and the same again, unsoftened, for those who stand round it alone
                people.for_people(lo, men, C, (FIRE_ON_MEN, 0.6 * FIRE_ON_MEN)[q], near=lambda L: near_softened(L, 0.5), col=(1.0, 0.34, 0.09))
        people.FOOTFALL.append(('spot', float(x), float(y), 2.3, 0.95))
        people.MELTED.append((float(x), float(y), 1.9))
    return C


def near_softened(L, s=1.5):
    """The fire is as wide as the men about it are far from it, and they are not lit as by a point: strength that falls with
    the square of the distance only from about a metre on (d² / (s + d²)), or hands and faces close by are bleached while the
    snow three steps off gets nothing."""
    try:
        L.use_nodes = True
    except Exception:
        pass
    nt = L.node_tree
    nt.nodes.clear()
    out, em, fo = (nt.nodes.new(t) for t in ('ShaderNodeOutputLight', 'ShaderNodeEmission', 'ShaderNodeLightFalloff'))
    fo.inputs['Strength'].default_value, fo.inputs['Smooth'].default_value = 1.0, s
    nt.links.new(fo.outputs['Quadratic'], em.inputs['Strength'])
    nt.links.new(em.outputs[0], out.inputs[0])


NPLUME = 6


def proto_plume(v=0):
    """Kitchen and chimney smoke on a still, freezing night: a thin column that stands almost straight over the flue, comes to rest under the lid of colder air,
    at a height of its own for every hearth, and there leans over and spreads into a flat, thin veil a little south of east.  (All of one shape, thick and
    bent from the start, they were one white comma stamped over the town.)  Unit: 20 to 50 m long.  UV: length along it in units of its own radius, and from
    0 at the flue to 1 at the end; `fc_axis`: the way it runs."""
    def make():
        r = rng(640 + v)
        n, k = 40, 12
        t = np.linspace(0, 1, n)
        # (height of the lid, how far it drifts, how upright it starts, how wide the veil)
        H, L, up, wide = ((10.0, 36.0, 2.3, 5.2), (14.5, 20.0, 2.9, 3.6), (7.0, 48.0, 1.9, 6.4), (17.0, 13.0, 2.6, 3.0), (12.0, 42.0, 2.6, 5.8), (5.5, 27.0, 1.7, 4.2))[v]
        rise = H * (1 - np.exp(-3.2 * t)) / (1 - math.exp(-3.2)) + 0.05 * L * t ** 2
        run = L * t ** up + 0.07 * H * t
        w = np.cumsum(r.normal(0, 0.2, n)) * t
        a = math.radians(-14 + r.uniform(-16, 16))                    # downwind
        P = np.c_[run * math.cos(a) - w * math.sin(a), run * math.sin(a) + w * math.cos(a), rise + 0.3 * np.sin(8 * t + v) * t]
        P[:, :2] += np.c_[np.sin(5.0 * t + v), np.cos(4.0 * t + 2 * v)] * (0.35 * t * (1 - t))[:, None] * 4
        R = 0.5 + 4.6 * t ** 0.72 + 1.6 * wide * np.clip((t - 0.2) / 0.8, 0, 1) ** 1.3           # (slim all the way up it was a white hair, or a piece of bent wire)
        d = np.gradient(P, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        A = np.cross(d, (0.3, 0.9, 0.2))
        A /= np.linalg.norm(A, axis=1)[:, None]
        B = np.cross(d, A)
        th = np.linspace(0, 2 * math.pi, k, endpoint=False)
        squash = np.interp(t, (0, 0.35, 0.7, 1), (1.0, 0.85, 0.4, 0.22))          # under the cold air's lid it spreads flat
        V = P[:, None] + (np.cos(th)[None, :, None] * A[:, None] + np.sin(th)[None, :, None] * B[:, None]) * R[:, None, None]
        V[..., 2] = P[:, None, 2] + (V[..., 2] - P[:, None, 2]) * squash[:, None]
        F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
        step = np.linalg.norm(np.diff(P, axis=0), axis=1)
        u = np.r_[0.0, np.cumsum(step / (0.5 * (R[1:] + R[:-1])))]
        UV = [(u[q // k], t[q // k]) for f in F for q in f]
        mb = MB()
        mb.add(V.reshape(-1, 3), F, UV=UV, mat=0, smooth=True)
        ob = mb.obj(f'proto_plume_{v}', [mats.mat('plume')], proto_coll())
        ax = ob.data.attributes.new('fc_axis', 'FLOAT_VECTOR', 'POINT')
        ax.data.foreach_set('vector', np.repeat(d, k, 0).astype(np.float32).ravel())
        return ob
    return _p(('plume', v), make)


def plumes(name, P, coll_, scale=(0.8, 1.25), seed=8, lit=0.0):
    """Smoke trailing from each point P (x, y, z of the louvre or chimney).  lit: how strongly lamps standing at its foot shine into it."""
    P = np.asarray(P, float).reshape(-1, 3)
    r = rng(seed)
    g = np.arange(len(P)) % NPLUME
    r.shuffle(g)
    for v in range(NPLUME):
        if (g == v).any():
            m = int((g == v).sum())
            camera_only(instance(f'{name}_{v}', proto_plume(v), P[g == v], quat_z(r.normal(0, 0.2, m)), r.uniform(*scale, m), coll_,
                                 attrs={'lit': lit * r.uniform(0.6, 1.3, m)} if lit else None))
            camera_only(proto_plume(v))


def camera_only(ob):
    for a in ('visible_shadow', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter'):
        try:
            setattr(ob, a, False)
        except Exception:
            pass


def objects(name, kind, P, yaw, coll_, scale=None):
    fn = {'huabiao': proto_huabiao, 'incense': proto_incense}[kind]
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))
    if kind == 'huabiao':
        # the beasts on it, of the same stone: the 犼 on the dish, a small lion on each corner post of the balustrade
        from . import sculpt
        lion = _p(('lion', 'plain'), lambda: sculpt.lion('proto_lion_plain', 'marble_shaft', True, proto_coll(), base=0.0))
        Q, A, S = [], [], []
        for p, a in zip(P, yaw):
            c, s = math.cos(a), math.sin(a)
            for (x, y, z, k) in ((0.0, 0.0, 8.5, 0.5), *((sx * 1.95, sy * 1.95, 1.36, 0.215) for sx in (-1, 1) for sy in (-1, 1))):
                Q.append(p + np.array([x * c - y * s, x * s + y * c, z]))
                A.append(a - math.pi / 2)
                S.append(k)
        instance(name + '_beasts', lion, np.array(Q), quat_z(np.array(A)), np.array(S), coll_)
    return instance(name, fn(), P, quat_z(yaw), scale, coll_)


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
    heat = b.maprange(z, 0.93 * BRAZIER_LOW, 1.1 * BRAZIER_LOW, 0.3, 1.0)
    glow = b.math('MULTIPLY', crack, heat)
    ecol = b.mixc(b.math('POWER', glow, 1.5), (0.95, 0.075, 0.002), (1.0, 0.42, 0.03))
    ash = b.maprange(n2, 0.58, 0.78, 0.0, 0.5)
    base = b.mixc(ash, (0.004, 0.0035, 0.003), (0.022, 0.02, 0.019))
    es = b.math('ADD', b.math('MULTIPLY', glow, 1.25), b.math('MULTIPLY', b.math('MULTIPLY', heat, b.maprange(n2, 0.3, 0.6, 1.0, 0.1)), 0.06))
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


def m_brazier_iron(name):
    """The basin: old bronze black with years of soot, ash on what lies flat; it glints only where hands and ladles have rubbed it."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    pos = b.coord('Object')
    n = b.noise(pos, 5.0, 5, 0.62)
    col = b.mixc(b.maprange(n, 0.35, 0.65, 0.0, 1.0), (0.0065, 0.0042, 0.0026), (0.017, 0.0095, 0.005))
    ash = b.math('MULTIPLY', b.maprange(b.sep(b.geom('Normal'))[2], 0.5, 0.9, 0.0, 0.5), b.maprange(b.noise(pos, 14.0, 4, 0.65), 0.45, 0.6, 0.0, 1.0))
    col = b.mixc(ash, col, (0.04, 0.034, 0.029))
    p = b.principled(base=col, metal=0.0, rough=b.maprange(n, 0.3, 0.7, 0.5, 0.8), normal=b.bump(n, 0.25, 0.01))
    p.inputs['Specular IOR Level'].default_value = 0.22
    # where the coals lie against the wall of it the bronze itself is at a dull red heat
    x_, y_, z_ = b.sep(pos)
    near = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', x_, x_), b.math('MULTIPLY', y_, y_)))
    hot = b.math('MULTIPLY', b.maprange(near, 0.575, 0.66, 1.0, 0.0), b.maprange(z_, 0.86 * BRAZIER_LOW, 0.92 * BRAZIER_LOW, 0.0, 1.0))
    b.set(p.inputs['Emission Color'], (1.0, 0.13, 0.008, 1.0))
    b.link(b.math('MULTIPLY', hot, b.maprange(n, 0.35, 0.65, 0.15, 0.6)), p.inputs['Emission Strength'])
    b.out(p)
    return m


def m_brazier_flame(name):
    """Fire over charcoal, drawn like the smoke by where the line of sight passes its axis (s, from -1 at one edge to 1 at the
    other): it licks from side to side, the more the higher, tears into tongues, and is yellow only in the thick of it.
    (Kept dim enough to hold its colour: brighter, the film's own response pales it, and it turns to scraps of cream-coloured
    paper.)  It lets shadow rays through: the fire's light sits inside it."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    t = uv[1]
    seed = b.math('ADD', b.math('MULTIPLY', uv[0], 7.31), b.math('MULTIPLY', b.n('ShaderNodeObjectInfo').outputs['Random'], 61.0))
    side = b.vmath('NORMALIZE', b.vmath('CROSS_PRODUCT', (0.0, 0.0, 1.0), b.geom('Incoming')))
    s = b.vmath('DOT_PRODUCT', b.geom('Normal'), side, out=1)
    now = mats.frame_value(b, 0.1)
    up = b.math('SUBTRACT', b.math('MULTIPLY', t, 2.1), now)
    lick = b.math('SUBTRACT', b.noise(b.comb(b.math('MULTIPLY', s, 0.7), up, seed), 1.0, 2, 0.5), 0.5)
    q = b.math('ADD', s, b.math('MULTIPLY', lick, b.maprange(t, 0.05, 1.0, 0.15, 2.1)))
    n = b.noise(b.comb(b.math('MULTIPLY', q, 2.7), b.math('SUBTRACT', b.math('MULTIPLY', t, 1.9), b.math('MULTIPLY', now, 1.25)), b.math('ADD', seed, 9.0)), 1.0, 3, 0.55)
    mid = b.math('SUBTRACT', 1.0, b.math('DIVIDE', b.math('ABSOLUTE', q), b.maprange(t, 0.0, 1.0, 0.8, 0.24)))
    c = b.math('ADD', mid, b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), b.maprange(t, 0.0, 0.45, 0.9, 3.3)))
    c = b.math('SUBTRACT', c, b.math('MULTIPLY', b.math('POWER', t, 2.0), 1.05))
    rim = b.math('SUBTRACT', 1.0, b.math('POWER', b.math('ABSOLUTE', s), 6.0))
    dens = b.math('MULTIPLY', b.math('MULTIPLY', b.maprange(c, 0.0, 1.2, 0.0, 1.0, 'SMOOTHSTEP'), rim), b.maprange(t, 0.0, 0.1, 0.25, 1.0))
    dens = b.math('MULTIPLY', b.math('MULTIPLY', dens, b.maprange(t, 0.8, 1.0, 1.0, 0.0)), b.math('MULTIPLY', b.math('SUBTRACT', 1.0, b.geom('Backfacing')), 1.6))
    heat = b.math('SUBTRACT', b.maprange(c, 0.1, 1.05, 0.0, 1.0), b.math('MULTIPLY', t, 0.3))
    col = b.mixc(b.maprange(heat, 0.0, 0.42, 0.0, 1.0), (0.8, 0.07, 0.003), (1.0, 0.255, 0.01))
    col = b.mixc(b.maprange(heat, 0.42, 0.9, 0.0, 1.0), col, (1.0, 0.53, 0.05))
    # (in its heart, low over the coals, it is yellow going to white and hides what is behind it: orange all through, it was a cut-out
    # barely brighter than the snow beside it)
    core = b.maprange(b.math('SUBTRACT', heat, b.math('MULTIPLY', t, 0.35)), 0.38, 0.8, 0.0, 1.0, 'SMOOTHSTEP')
    col = b.mixc(core, col, (1.0, 0.8, 0.3))
    e = b.n('ShaderNodeEmission')
    b.link(col, e.inputs['Color'])
    b.link(b.math('ADD', b.maprange(heat, 0.0, 0.9, 0.42, 1.25), b.math('MULTIPLY', core, 3.2)), e.inputs['Strength'])
    tr = b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1))
    lp = b.n('ShaderNodeLightPath')
    # (render_film.py puts them out, and render/fires.py draws them: a fire is another one in every frame, and most frames are made from
    # key frames a second apart)
    lit = b.n('ShaderNodeValue')
    lit.name = 'flames_on'
    lit.outputs[0].default_value = 1.0
    fac = b.math('MULTIPLY', b.math('MULTIPLY', b.math('SUBTRACT', 1.0, lp.outputs['Is Shadow Ray']), lit.outputs[0]), b.math('MULTIPLY', dens, b.maprange(core, 0.0, 1.0, 0.62, 0.74)))
    mix = b.n('ShaderNodeMixShader')
    b.link(env.veil(b, fac, smoke=False), mix.inputs[0])
    b.link(tr.outputs[0], mix.inputs[1])
    b.link(e.outputs[0], mix.inputs[2])
    b.out(mix.outputs[0])
    m.cycles.emission_sampling = 'NONE'
    try:
        m.blend_method = 'BLEND'
    except Exception:
        pass
    return m


def _smoke_line(b, u, t, tear=(0.12, 0.4, 0.48, 0.72), grow=0.16, die=1.15, most=0.8):
    """How dense a plume is along the line of sight: (density, its billows).

    The mesh is a tube, but it is the place of the line of sight in it that is drawn: s, from -1 at one edge of the plume to 1 at
    the other, whichever side it is seen from, and only once, on the near wall.  u: length along it in units of its own radius,
    t: from 0 at the flue to 1 at its end; tear: where the billows begin and are full, at the flue and far on."""
    seed = b.math('MULTIPLY', b.n('ShaderNodeObjectInfo').outputs['Random'], 61.0)
    way = b.n('ShaderNodeVectorTransform', props={'vector_type': 'VECTOR', 'convert_from': 'OBJECT', 'convert_to': 'WORLD'})
    b.link(b.attr('fc_axis', out='Vector'), way.inputs[0])
    side = b.vmath('NORMALIZE', b.vmath('CROSS_PRODUCT', way.outputs[0], b.geom('Incoming')))
    s = b.vmath('DOT_PRODUCT', b.geom('Normal'), side, out=1)
    # it climbs and drifts away, by a third of its own radius in a second: what is seen of it wanders along the plume, its shape stays.  (No
    # faster: from one key frame of the film to the next a billow must not have got farther than it is long)
    at, u = u, b.math('SUBTRACT', u, mats.frame_value(b, 0.015))
    # it swings from side to side as it goes, and each edge swells and thins in rolls of its own
    swing = b.math('MULTIPLY', b.math('SUBTRACT', b.noise(b.comb(b.math('MULTIPLY', u, 0.34), 0.0, seed), 1.0, 2, 0.5), 0.5), b.maprange(t, 0.0, 0.3, 0.3, 1.1))
    q = b.math('ADD', s, swing)
    lump = b.noise(b.comb(b.math('MULTIPLY', u, 1.15), b.math('MULTIPLY', b.math('SIGN', q), 7.3), seed), 1.0, 3, 0.6)
    width = b.maprange(lump, 0.3, 0.7, 0.42, 0.98)
    body = b.maprange(b.math('DIVIDE', b.math('ABSOLUTE', q), width), 0.25, 1.05, 1.0, 0.0, 'SMOOTHSTEP')
    # billows: about as long as wide near the flue, drawn out along the drift
    # (drawn out about the place where it is, not about its beginning: u runs on for as long as the film)
    long = b.math('ADD', b.math('MULTIPLY', at, b.maprange(t, 0.1, 0.8, 1.0, 0.42)), b.math('SUBTRACT', u, at))
    roll = b.noise(b.comb(long, b.math('MULTIPLY', q, 1.15), seed), 1.45, 5, 0.6, dist=0.55)
    torn = b.maprange(roll, b.maprange(t, 0.0, 0.8, tear[0], tear[1]), b.maprange(t, 0.0, 0.8, tear[2], tear[3]), 0.0, 1.0, 'SMOOTHSTEP')
    rim = b.math('SUBTRACT', 1.0, b.math('POWER', b.math('ABSOLUTE', s), 5.0))
    fade = b.math('MULTIPLY', b.math('POWER', b.math('SUBTRACT', 1.0, t), die), b.maprange(t, 0.0, grow, 0.0, 1.0, 'SMOOTHSTEP'))
    dens = b.math('MULTIPLY', b.math('MULTIPLY', b.math('MULTIPLY', body, torn), rim), b.math('MULTIPLY', fade, most))
    return b.math('MULTIPLY', dens, b.math('SUBTRACT', 1.0, b.geom('Backfacing'))), roll


SMOKE_LIT = (1.0, 1.12, 1.36)          # moonlit smoke as an eye used to the lanterns sees it (the grade leaves it alone: it counts as a thing that shines by itself)


def _smoke_out(b, dens, roll, fire=None, shade=((0.22, 0.225, 0.235), (0.48, 0.485, 0.5))):
    """Close a smoke material.  Smoke scatters light whichever way it comes and has no dark side: a sheet turned full to the moon,
    wherever that stands, lit both by what falls on it and by what comes through.  That light is worked out here and given off,
    not gathered: what scatters some light and lets the rest pass is one or the other by chance in every sample a path tracer
    takes, and with three samples to a point the smoke stood sprinkled with dark specks before the sky, others in every frame.
    fire: how much of a fire's glow it holds."""
    tone = b.maprange(roll, 0.3, 0.72, 0.0, 1.0)
    power = b.n('ShaderNodeGroup', props={'node_tree': env.moon_group()}).outputs['Power']
    lit = b.n('ShaderNodeEmission', Color=b.mixc(1.0, b.mixc(tone, *shade), SMOKE_LIT, 'MULTIPLY'))
    b.set(lit.inputs['Strength'], power)
    mx = lit
    if fire is not None:
        glow = b.n('ShaderNodeEmission', Color=(1.0, 0.4, 0.09, 1.0))
        b.set(glow.inputs['Strength'], fire)
        mx = b.n('ShaderNodeAddShader')
        b.link(lit.outputs[0], mx.inputs[0])
        b.link(glow.outputs[0], mx.inputs[1])
    out = b.n('ShaderNodeMixShader')
    b.link(env.veil(b, dens), out.inputs[0])
    b.link(b.n('ShaderNodeBsdfTransparent', Color=(1, 1, 1, 1)).outputs[0], out.inputs[1])
    b.link(mx.outputs[0], out.inputs[2])
    b.out(out.outputs[0])


def m_brazier_smoke(name):
    """Thin charcoal smoke: a grey breath above the fire, soon torn and gone, with a glimmer of the coals in its foot (lit close
    over the flames it hung there as a rag)."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    dens, roll = _smoke_line(b, uv[0], uv[1], tear=(0.26, 0.4, 0.74, 0.94), grow=0.3, die=1.2, most=0.3)
    _smoke_out(b, dens, roll, fire=b.math('MULTIPLY', b.math('POWER', b.maprange(uv[1], 0.05, 0.6, 1.0, 0.0), 2.0), 0.09), shade=((0.36, 0.365, 0.375), (0.62, 0.625, 0.64)))
    m.blend_method = 'BLEND'
    return m


def m_plume(name):
    """Wood smoke in moonlight: billows across the width of the plume, close-packed over the flue, drawn out and torn further on."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    # (white with the frost it carries: as grey as the brazier's it was lost against the snow and the roofs; but thin and torn,
    # for a dense one drew a white stroke with a sharp edge across the town)
    dens, roll = _smoke_line(b, uv[0], uv[1], tear=(0.2, 0.42, 0.66, 0.86), grow=0.05, die=1.1, most=0.4)
    lit = b.math('MULTIPLY', b.attr('lit', 'INSTANCER', 'Fac'), b.math('POWER', b.maprange(uv[1], 0.0, 0.5, 1.0, 0.0), 1.6))
    _smoke_out(b, dens, roll, fire=b.math('MULTIPLY', lit, b.maprange(roll, 0.3, 0.72, 0.5, 1.0)), shade=((0.5, 0.51, 0.53), (0.86, 0.87, 0.89)))
    m.blend_method = 'BLEND'
    return m


for _f in (m_plume, m_banner_silk, m_streamer_silk, m_brazier_coal, m_brazier_iron, m_brazier_flame, m_brazier_smoke):
    setattr(mats, _f.__name__, _f)


