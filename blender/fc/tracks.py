"""Boot prints: real dents in the snow wherever people have walked or stood.

The courts are flat planes whose snow is shading only, and prints painted on a plane read as dots.
Here every step is a small mesh - a sole pressed through the layer, with the snow it pushed up
round it - instanced along every path in fc.people.FOOTFALL, left and right alternating, one line
per walker.  Men who walk during a shot leave their prints as they go: each of their prints knows
the frame it was made on ('t_on') and is not there before it.

Where many stood the prints fall one over another and the crust goes to pieces: there the ground is laid with pieces of
churned snow (_churn); a way many have taken is a beaten track, laid length to length so that it runs on unbroken (_strip).
Single prints only stray out from their edges.

Placed by fc.snowmap.bake, which knows the ground height and where the sky (and so the snow) is
open: none on swept paving, stairs, wall tops or under the eaves."""
import math
import os
import numpy as np
import bpy
from .core import MB, grid, coll, proto_coll, rng, quat_z
from . import mats
from .mats import NB, new_mat

NVAR = 10
STEP = 0.55                   # metres between one boot and the next at an easy walk
LOOSE = 0.31                 # trodden no more than this, the snow is loose, and every print in it is modelled by itself
PIECES = False                # lay modelled pieces of churned and beaten snow over the ground.  (Since the ground itself is printed where many have
#                               gone, mats._footprints, they lie half under it, and nothing of them shows but thin black outlines)
BEATEN = 0.62                 # from this weight on a track is beaten: no single print can be made out down its middle


def m_snow_print(name):
    """The snow of the courts, packed grey and smooth at the bottom of each print."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c, rough, sm = mats._fresh(b, (0.3, 0.3, 0.3), 0.6, up=(-0.9, -0.5), scale=0.06, trample=True)
    deep, level = b.sep(b.attr('Col'))[:2]
    # The court is a plane with nothing below it, so a print stands on it as a hole in a low swell.  The swell must not show (a
    # low lamp picked out every rim, and they read as pebbles): its slopes are lit as if they lay level, the walls of the hole half so
    lie = b.vmath('NORMALIZE', b.mixc(level, b.geom('Normal'), (0.0, 0.0, 1.0)))
    # (a hole some 10 cm deep in truth: less sky reaches its floor, and what does has gone through snow and is bluer.  Any
    # darker than this and a track across a white court is a smear of soot)
    # (and from the air, where a print is a few points across, only a little lighter: at a fifth less than the snow round it a day's coming and
    # going could not be seen from the gate, and the great courts were blank sheets)
    dist = b.N.new('ShaderNodeCameraData').outputs['View Distance']
    k = b.mixf(deep, 1.0, b.mixf(b.maprange(dist, 40.0, 105.0, 0.0, 1.0), 0.6, 0.66))
    # (on snow already packed grey by hundreds the prints are shallow, and their floors no bluer than the rest)
    pk = mats._packed(b)
    k = b.mixf(b.math('MULTIPLY', pk, 0.12), k, 1.0)
    dp = b.math('MULTIPLY', deep, b.math('SUBTRACT', 1.0, pk))
    c = b.mixc(1.0, c, b.comb(b.math('MULTIPLY', k, b.mixf(dp, 1.0, 0.94)), k, b.math('MULTIPLY', k, b.mixf(dp, 1.0, 1.07))), 'MULTIPLY')
    rough = b.mixf(deep, rough, 0.8)
    cw, cn = mats._sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    b.out(b.principled(base=c, rough=rough, normal=mats._snow_normal(b, sm, None, trample=False, base=lie), coat=cw, coat_rough=mats.GLINT, **kw))
    return m


mats.m_snow_print = m_snow_print              # (found by mats.mat('snow_print') like the others)


def _value_noise(x, y, r, cell):
    """Smooth random field sampled at x, y (cell size in metres), -1..1."""
    n = 24
    g = r.uniform(-1, 1, (n, n))
    u, v = np.mod(x / cell, n - 1), np.mod(y / cell, n - 1)
    i, j = u.astype(int), v.astype(int)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    a = g[i, j] * (1 - fu) + g[i + 1, j] * fu
    b = g[i, j + 1] * (1 - fu) + g[i + 1, j + 1] * fu
    return a * (1 - fv) + b * fv


def _proto(k):
    """One print, toes toward +y: a broad flat-soled court boot (皂靴) 0.29 m long, pressed to the
    paving, a broken rim of snow standing round it and a few crumbs kicked out ahead."""
    name = f'P_print_{k}'
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return ob
    r = rng(700 + k)
    nx, ny = 49, 63
    x, y = np.meshgrid(np.linspace(-0.33, 0.33, nx), np.linspace(-0.42, 0.44, ny), indexing='ij')
    # the sole: two overlapping rounds, waisted between ball and heel
    def ell(cx, cy, a, b):
        q = np.hypot((x - cx) / a, (y - cy) / b)
        return (q - 1.0) * min(a, b)
    d1, d2 = ell(0.004, 0.05, 0.056, 0.1), ell(-0.002, -0.08, 0.045, 0.066)
    s = 0.018                                                                   # (smooth union)
    h_ = np.clip(0.5 + 0.5 * (d2 - d1) / s, 0, 1)
    d = d2 * (1 - h_) + d1 * h_ - s * h_ * (1 - h_)
    d = d + 0.0035 * _value_noise(x + 3, y + 3, r, 0.05)
    n1, n2 = _value_noise(x + 7, y + 7, r, 0.05), _value_noise(x + 7, y + 7, r, 0.022)
    # the boot cannot go below the paving, so the snow round it stands up instead: a soft swell a
    # hand's breadth wide and two centimetres high at the lip, sloping away to nothing - from
    # standing height a hollow pressed into a level crust
    wall = np.clip((d + 0.016) / 0.03, 0, 1)
    wall = wall * wall * (3 - 2 * wall)
    out = np.clip(d - 0.01, 0, None)
    reach = 0.2 * (1 + 0.18 * n1)
    fall = np.clip(1 - out / reach, 0, 1)
    fall = fall * fall * (3 - 2 * fall)
    lip = 0.018 * (1 + 0.18 * n1 + 0.1 * math.sin(k)) * fall + 0.004 * np.exp(-(out / 0.03) ** 2) * (1 + 0.8 * n1)
    z = 0.002 + 0.0015 * n2 + (lip + 0.0012 * n2) * wall
    # a few crumbs dragged out ahead of the toe
    kick = np.exp(-((x - 0.01) / 0.045) ** 2 - ((y - 0.2) / 0.05) ** 2) * np.clip(0.2 + n2, 0, 1)
    z = z + 0.009 * kick
    if k % 4 == 1:                                            # a tired foot: the toe trails a groove toward the next step
        z = z + 0.0075 * np.exp(-((np.abs(x - 0.006 * np.sin(y * 14 + k)) - 0.034) / 0.014) ** 2) * np.clip((y - 0.15) / 0.05, 0, 1) * np.clip((0.42 - y) / 0.12, 0, 1) * (0.7 + 0.6 * n1)
    z = np.where(d < 0, z, z - 0.0035 * np.clip(out / 0.08, 0, 1))            # (its edge slips under the crust at a grazing angle)
    deep = np.clip((0.012 - d) / 0.03, 0, 1)
    level = np.where(d > 0.012, 1.0, 0.5 * np.clip((d + 0.03) / 0.03, 0, 1) + 0.5 * np.clip(d / 0.012, 0, 1))
    P = np.stack([x, y, z], -1)
    col = np.stack([deep, level, deep, np.ones_like(deep)], -1)
    mb = MB()
    grid(mb, P, UV=np.stack([x, y], -1), vcol=col)
    return mb.obj(name, [mats.mat('snow_print')], proto_coll())


NCHURN = 7


def _soft(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def _blur(z, n=1):
    """Snow has no corners: the height field smoothed over its neighbours n times."""
    for _ in range(n):
        for ax in (0, 1):
            p = np.pad(z, [(1, 1) if q == ax else (0, 0) for q in (0, 1)], mode='edge')
            z = (0.5 * p + 0.25 * np.roll(p, 1, ax) + 0.25 * np.roll(p, -1, ax))[tuple(slice(1, -1) if q == ax else slice(None) for q in (0, 1))]
    return z


def _press(z, deep, d, floor, rim, tilt=0.0):
    """A boot set down on snow of height z: a shallow trough with walls as wide as a hand, a low swell round it."""
    w = _soft((d + 0.022) / 0.046)
    z = np.where(w < 1, np.minimum(z, floor + tilt) * (1 - w) + (z + rim) * w, z + rim)
    return z, np.maximum(deep * np.clip(w + 0.62, 0, 1), 1 - w)


def _sole(x, y, cx, cy, a):
    """Signed distance (m) to a boot sole at (cx, cy), toes along angle a from +y."""
    c, s_ = math.cos(a), math.sin(a)
    u, v = (x - cx) * c + (y - cy) * s_, -(x - cx) * s_ + (y - cy) * c
    d1 = (np.hypot((u - 0.004) / 0.056, (v - 0.05) / 0.1) - 1.0) * 0.056
    d2 = (np.hypot((u + 0.002) / 0.045, (v + 0.08) / 0.066) - 1.0) * 0.045
    h_ = np.clip(0.5 + 0.5 * (d2 - d1) / 0.018, 0, 1)
    return d2 * (1 - h_) + d1 * h_ - 0.018 * h_ * (1 - h_)


def _churn(k):
    """Two square metres that a party has stood and shuffled about on: print over print, soft and shallow, what is left of the
    snow between them pressed to low rounded ridges, the floor packed; its rim runs out under the untouched snow.  (All of it lies
    within a finger's height: the lamps stand low, and the shadow of anything higher makes rubble of it.)"""
    name = f'P_churn_{k}'
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return ob
    r = rng(760 + k)
    n = 88
    x, y = np.meshgrid(np.linspace(-0.95, 0.95, n), np.linspace(-0.95, 0.95, n), indexing='ij')
    n1, n2, n3 = _value_noise(x + 7, y + 7, r, 0.4), _value_noise(x + 7, y + 7, r, 0.14), _value_noise(x + 7, y + 7, r, 0.05)
    rho = np.hypot(x, y * r.uniform(1.0, 1.25)) + 0.12 * n1
    m = _soft((0.86 - rho) / 0.4)
    # (where they stood longest it is trodden nearly flat)
    mid = np.clip((0.62 - rho) / 0.45, 0, 1)
    z = m * (0.018 + 0.006 * n1) * (1 - 0.4 * mid) + 0.0035 * n2 * m
    deep = np.zeros_like(z)
    heads = r.uniform(0, 2 * math.pi, 5)                          # (they stood mostly facing a few ways)
    for i in range(58):
        q, a = 0.84 * r.random() ** 0.62, r.uniform(0, 2 * math.pi)
        d = _sole(x, y, q * math.cos(a), q * math.sin(a), heads[int(r.integers(0, 5))] + r.normal(0, 0.35)) + 0.004 * n3
        floor = 0.003 + 0.011 * r.random() ** 1.5                        # some went in less deep, on snow already packed
        rim = 0.0028 * (1 - 0.4 * mid) * np.exp(-(np.clip(d - 0.02, 0, None) / 0.04) ** 2) * (1 + 0.5 * n2) * np.clip(m * 2, 0, 1)
        z, deep = _press(z, deep, d, floor, rim)
    z = _blur(np.minimum(z, 0.034) + 0.0012 * n3 * np.clip(m * 1.6, 0, 1) * (1 - deep), 1)
    z = np.where(rho > 0.84, z - 0.004 - 0.05 * np.clip(rho - 0.84, 0, 1), z)
    deep = np.clip(0.55 * _blur(deep, 1) * np.clip(m * 2.2, 0, 1) + 0.18 * m + 0.16 * mid, 0, 1)
    level = np.clip(1.0 - 1.1 * m, 0.42, 1.0)                     # (the rim of the trodden patch must not show as a step)
    mb = MB()
    grid(mb, np.stack([x, y, z], -1), UV=np.stack([x, y], -1), vcol=np.stack([deep, level, deep, np.ones_like(deep)], -1))
    return mb.obj(name, [mats.mat('snow_print')], proto_coll())


NSTRIP = 8                    # lengths of beaten track: the first half of them lightly walked, the others trodden to pieces
SPAN = 1.8                    # metres of track each length covers (it is longer: its ends run in under its neighbours')


def _strip(k):
    """A length of a beaten track, along +y: the prints of a few men there and back, one over another down the middle, the
    crust standing between them and along the sides."""
    name = f'P_strip_{k}'
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return ob
    r = rng(820 + k)
    heavy = k >= NSTRIP // 2
    x, y = np.meshgrid(np.linspace(-0.8, 0.8, 70), np.linspace(-1.3, 1.3, 118), indexing='ij')
    n1, n2, n3 = _value_noise(x + 7, y + 7, r, 0.42), _value_noise(x + 7, y + 7, r, 0.14), _value_noise(x + 7, y + 7, r, 0.05)
    rho = np.abs(x + 0.05 * math.sin(k) * np.cos(y * 2.4)) + 0.12 * n1
    end = _soft((1.26 - np.abs(y) + 0.08 * n1) / 0.36)
    m = _soft(((0.68 if heavy else 0.58) - rho) / 0.36) * end
    mid = _soft((0.36 - rho) / 0.3) * end * (1.0 if heavy else 0.35)
    z = m * (0.018 + 0.006 * n1) * (1 - 0.45 * mid) + 0.0035 * n2 * m
    deep = np.zeros_like(z)
    for _ in range(8 if heavy else 4):
        off, way = r.normal(0, 0.19 if heavy else 0.17), float(r.choice([0.0, math.pi]))
        step, q = r.uniform(0.5, 0.6), r.uniform(0, 0.55)
        foot = float(r.choice([-1.0, 1.0]))
        while q < 2.6:
            d = _sole(x, y, off + foot * r.uniform(0.07, 0.1) + r.normal(0, 0.025), q - 1.3, way + foot * r.uniform(0.04, 0.2) + r.normal(0, 0.09)) + 0.004 * n3
            floor = 0.003 + 0.01 * r.random() ** 1.5
            rim = 0.003 * (1 - 0.4 * mid) * np.exp(-(np.clip(d - 0.02, 0, None) / 0.04) ** 2) * (1 + 0.5 * n2) * np.clip(m * 2, 0, 1)
            z, deep = _press(z, deep, d, floor, rim)
            q, foot = q + step * (1 + r.normal(0, 0.09)), -foot
    deep = deep * np.clip(end * 3, 0, 1)
    z = _blur(np.minimum(z, 0.034) + 0.0012 * n3 * np.clip(m * 1.6, 0, 1) * (1 - deep), 1)
    edge = np.clip((0.12 - m) / 0.12, 0, 1)                      # (sides and ends slip under the untouched snow)
    z = z - 0.006 * edge - 0.05 * np.clip(rho - 0.74, 0, 1) - 0.05 * np.clip(np.abs(y) - 1.2, 0, 1)
    deep = np.clip(0.55 * _blur(deep, 1) * np.clip(m * 2.4, 0, 1) + 0.16 * m + 0.16 * mid, 0, 1)
    level = np.clip(1.0 - 1.1 * m, 0.42, 1.0)
    mb = MB()
    grid(mb, np.stack([x, y, z], -1), UV=np.stack([x, y], -1), vcol=np.stack([deep, level, deep, np.ones_like(deep)], -1))
    return mb.obj(name, [mats.mat('snow_print')], proto_coll())


def churned(r):
    """Where to lay them: (x, y) for every place a party stood, and (x, y, yaw, how much walked) for every length of beaten track."""
    from . import people, snowmap as sm
    own = set(people.WALKED)
    out, way = [], []
    for f in people.FOOTFALL:
        if f in own:
            continue
        if f[0] == 'spot':
            _, x, y, rad, w = f
            if w < 0.5:
                continue
            n = max(1, int(round(math.pi * rad * rad * w * 1.15)))
            a, q = r.uniform(0, 2 * math.pi, n), rad * 0.85 * np.sqrt(r.random(n))
            out.append(np.c_[x + q * np.cos(a), y + q * np.sin(a)])
        else:
            _, xa, ya, xb, yb, hw, w = f
            L = math.hypot(xb - xa, yb - ya)
            if w < BEATEN or hw < 0.5 or L < 0.5:
                continue
            # a beaten track is unbroken: length upon length along it, as many abreast as it is wide
            m, wide = max(1, int(math.ceil(L / SPAN))), max(1, int(round((hw - 0.1) / 0.55)))
            ux, uy = (xb - xa) / L, (yb - ya) / L
            for o in (np.linspace(-1, 1, wide) * (hw - 0.5) if wide > 1 else (0.0,)):
                t = (np.arange(m) + (0.5 if wide == 1 else r.uniform(0.3, 0.7))) * L / m
                off = o + r.normal(0, 0.05, m)
                way.append(np.c_[xa + ux * t - uy * off, ya + uy * t + ux * off, np.full(m, math.atan2(-ux, uy)) + r.normal(0, 0.05, m), np.full(m, w)])
    out = np.concatenate(out) if out else np.zeros((0, 2))
    way = np.concatenate(way) if way else np.zeros((0, 4))
    return sm.wander(out), np.c_[sm.wander(way[:, :2], turn=way[:, 2]), way[:, 3]]


def _timed_group(proto):
    """As core.instancer_group, but a print is only there from its frame 't_on' on."""
    from .core import instancer_group
    gname = 'FC_Timed_' + proto.name
    ng = bpy.data.node_groups.get(gname)
    if ng:
        return ng
    ng = instancer_group(proto).copy()
    ng.name = gname
    N, L = ng.nodes, ng.links
    iop = next(n for n in N if n.bl_idname == 'GeometryNodeInstanceOnPoints')
    t_on = N.new('GeometryNodeInputNamedAttribute')
    t_on.data_type = 'FLOAT'
    t_on.inputs['Name'].default_value = 't_on'
    now = N.new('GeometryNodeInputSceneTime')
    cmp_ = N.new('FunctionNodeCompare')
    cmp_.data_type = 'FLOAT'
    cmp_.operation = 'LESS_EQUAL'
    L.new(t_on.outputs['Attribute'], cmp_.inputs[0])
    L.new(now.outputs['Frame'], cmp_.inputs[1])
    L.new(cmp_.outputs[0], iop.inputs['Selection'])
    return ng


def _growing_group(proto):
    """As core.instancer_group, for a beaten track that comes into being under the feet of those who walk it during the film: between
    the frame 't_on', when the first of them comes by, and 't_off', when the last has gone, it rises out of the untouched snow."""
    from .core import instancer_group
    gname = 'FC_Grow_' + proto.name
    ng = bpy.data.node_groups.get(gname)
    if ng:
        return ng
    ng = instancer_group(proto).copy()
    ng.name = gname
    N, L = ng.nodes, ng.links
    iop = next(n for n in N if n.bl_idname == 'GeometryNodeInstanceOnPoints')
    scl = iop.inputs['Scale'].links[0].from_socket
    now = N.new('GeometryNodeInputSceneTime')
    ends = []
    for q in ('t_on', 't_off'):
        a = N.new('GeometryNodeInputNamedAttribute')
        a.data_type = 'FLOAT'
        a.inputs['Name'].default_value = q
        ends.append(a.outputs['Attribute'])
    grown = N.new('ShaderNodeMapRange')
    L.new(now.outputs['Frame'], grown.inputs[0])
    L.new(ends[0], grown.inputs[1])
    L.new(ends[1], grown.inputs[2])
    v = N.new('ShaderNodeCombineXYZ')
    v.inputs[0].default_value = v.inputs[1].default_value = 1.0
    L.new(grown.outputs[0], v.inputs[2])
    mul = N.new('ShaderNodeVectorMath')
    mul.operation = 'MULTIPLY'
    L.new(scl, mul.inputs[0])
    L.new(v.outputs[0], mul.inputs[1])
    L.new(mul.outputs[0], iop.inputs['Scale'])
    return ng


def runs():
    """The tracks of FOOTFALL that are still to be printed, lengths that join put together: [(points (k, 2), half-width, weight)]."""
    from . import people
    own = set(people.WALKED)
    out, last = [], None
    for f in people.FOOTFALL:
        if f[0] != 'line' or f in own:
            last = None
            continue
        if last is not None and last[3:5] == f[1:3] and last[5:] == f[5:]:
            out[-1][0].append(f[3:5])
        else:
            out.append(([f[1:3], f[3:5]], f[5], f[6]))
        last = f
    return [(np.array(P, float), hw, w) for P, hw, w in out]


def along(P, off, r, step=STEP, amp=0.1, home=False, back=False):
    """Prints of one walker along the points P, `off` metres to the side (a number, or what it is s metres along): (x, y, yaw, depth) rows.  His stride lengthens and
    shortens, now and then he stops and shifts his feet; and the older his line, the more the last flurry has filled it.
    home: he ends on the last point, whatever his place in the party was on the way.  back: he walked from the end to the beginning."""
    P = np.asarray(P, float)
    d = np.hypot(*np.diff(P, axis=0).T)
    P = P[np.r_[True, d > 1e-3]]
    if len(P) < 2:
        return np.zeros((0, 4))
    # nobody turns on his heel at a point: the line is drawn round its corners
    for _ in range(2 if len(P) > 2 else 0):
        q = np.empty((2 * len(P) - 2, 2))
        q[0::2], q[1::2] = 0.78 * P[:-1] + 0.22 * P[1:], 0.22 * P[:-1] + 0.78 * P[1:]
        P = np.vstack([P[:1], q, P[-1:]])
    if back:
        P = P[::-1]
    t = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    L = t[-1]
    if L < 0.3:
        return np.zeros((0, 4))
    n = int(L / step * 1.4) + 3
    s = r.uniform(0, step) + np.cumsum(step * (1 + 0.14 * np.sin(np.arange(n) * r.uniform(0.12, 0.3) + r.uniform(0, 6.28)) + r.normal(0, 0.07, n)))
    s = s[s < L]
    if not len(s):
        return np.zeros((0, 4))
    foot = np.where((np.arange(len(s)) + r.integers(0, 2)) % 2 == 0, 1.0, -1.0)
    lat = (off(L - s if back else s) if callable(off) else off) + amp * np.sin(s * r.uniform(0.35, 0.7) + r.uniform(0, 6.28))
    if callable(off) and back:                                       # (his left is the others' right)
        lat = -lat
    if home:
        lat = lat * np.clip((L - s) / 3.0, 0, 1)
    lat = lat + foot * r.uniform(0.07, 0.11) + r.normal(0, 0.02, len(s))
    i = np.clip(np.searchsorted(t, s) - 1, 0, len(t) - 2)
    u = np.diff(P, axis=0)[i] / np.diff(t)[i][:, None]
    xy = P[i] + u * (s - t[i])[:, None] + np.stack([-u[:, 1], u[:, 0]], 1) * lat[:, None]
    # +y of the print looks along the walk; the toes turn out a little
    yaw = np.arctan2(-u[:, 0], u[:, 1]) + foot * r.uniform(0.05, 0.2) + r.normal(0, 0.07, len(s))
    age = float(r.choice([1.0, 0.78, 0.52, 0.36], p=[0.35, 0.25, 0.22, 0.18]))
    Q = np.c_[xy, yaw, age * r.uniform(0.85, 1.12, len(s))][r.random(len(s)) > 0.03]
    if len(Q) > 8 and r.random() < 0.3:
        i = int(r.integers(2, len(Q) - 2))
        m = int(r.integers(3, 7))
        Q = np.vstack([Q, np.c_[Q[i, 0] + r.normal(0, 0.24, m), Q[i, 1] + r.normal(0, 0.24, m), Q[i, 2] + r.normal(0, 0.9, m), np.full(m, age)]])
    return Q


NMARK = 6


def _mark(k, v=0):
    """What a boot that comes out of the snow leaves on swept stone: a sole of trodden snow a few millimetres thick, nearly whole at the first
    step (k = 0) and only a scrap or two of it by the sixth.  v: two of each kind."""
    name = f'P_mark_{k}{"ab"[v]}'
    ob = bpy.data.objects.get(name)
    if ob is not None:
        return ob
    r = rng(910 + k + 40 * v)
    nx, ny = 31, 61
    x, y = np.meshgrid(np.linspace(-0.075, 0.075, nx), np.linspace(-0.16, 0.17, ny), indexing='ij')
    d = _sole(x, y, 0.0, 0.0, 0.0) + 0.005 * _value_noise(x + 3, y + 3, r, 0.04)
    n = 0.55 * _value_noise(x + 7, y + 7, r, 0.055) + 0.45 * _value_noise(x + 11, y + 5, r, 0.017)
    # (it stays longest under the edge of the sole and the heel, where the weight pressed it)
    on = n + 0.35 * np.exp(-((d + 0.014) / 0.012) ** 2) - (-0.3, -0.14, -0.02, 0.1, 0.22, 0.34)[k]                       # (never quite whole: even the first of them were insoles cut from white paper)
    z = 0.0015 + 0.006 * _soft(on * 1.8) * _soft(-d / 0.02) * (1 + 0.5 * n)
    keep = (d < 0.004) & (on > 0)
    f = keep[:-1, :-1] & keep[1:, :-1] & keep[1:, 1:] & keep[:-1, 1:]
    i, j = np.nonzero(f)
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    F = np.stack([i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1], 1)
    used, F = np.unique(F, return_inverse=True)
    mb = MB()
    mb.add([tuple(v) for v in V[used]], [tuple(int(a) for a in q) for q in F.reshape(-1, 4)], mat=0, smooth=True)
    return mb.obj(name, [mats.mat('snow_mark')], proto_coll())


def _m_snow_mark(name):
    """Snow off a boot: pressed to a thin cake, half wet, greyer than what lies about."""
    m = mats.new_mat(name)
    b = mats.NB(m.node_tree)
    n = b.noise(b.geom('Position'), 9.0, 3, 0.6)
    c = b.mixc(b.maprange(n, 0.35, 0.65, 0.0, 1.0), (0.34, 0.345, 0.355), (0.56, 0.57, 0.585))
    b.out(b.principled(base=c, rough=0.72))
    return m


mats.m_snow_mark = _m_snow_mark


def marks(name, ways, C, seed=31, z=0.034):
    """Boot marks of snow on a swept way, for everybody who has crossed it: ways = [(points across, how many went)].  Every line starts
    whole at its first point and is gone a dozen steps on."""
    from .core import instance
    r = rng(seed)
    by = [[] for _ in range(2 * NMARK)]
    for P, n in ways:
        for _ in range(n):
            q = along(np.asarray(P, float), r.normal(0, 0.7), r, step=r.uniform(0.5, 0.62), back=bool(r.random() < 0.4))
            wet = r.uniform(0.6, 1.5)                               # (how much of it had balled under his heels)
            foot = r.uniform(0.86, 1.08)
            for i, (x, y, a, _) in enumerate(q):
                k = int(i / (1.8 * wet) + r.uniform(0, 1.6))
                if k < NMARK and r.random() > 0.12:                 # (and here and there one that left nothing)
                    by[2 * k + int(r.random() < 0.5)].append((x + r.normal(0, 0.035), y + r.normal(0, 0.035), z, a + r.normal(0, 0.12), foot))
    n = 0
    for k, Q in enumerate(by):
        if Q:
            Q = np.array(Q)
            S = np.c_[r.choice([-1.0, 1.0], len(Q)) * Q[:, 4] * r.uniform(0.9, 1.1, len(Q)), Q[:, 4] * r.uniform(0.9, 1.06, len(Q)), r.uniform(0.6, 1.2, len(Q))]
            instance(f'{name}_{k}', _mark(k // 2, k % 2), Q[:, :3], quat_z(Q[:, 3]), S, C)
            n += len(Q)
    return n


def footfall_prints(r):
    """Prints for everything in FOOTFALL that is not already printed man by man."""
    from . import people
    out = []
    for P, hw, w in runs():
        # (every walker keeps his own line from one end to the other: laid length by length, the prints were a grey smear)
        beaten = w >= BEATEN and hw >= 0.5
        n = int(np.clip(round((9.0 if beaten else 24.0) * w * hw + r.uniform(-0.5, 0.5)), 1, 26))
        t = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        for _ in range(n):
            # (most of them within the way, but every third where the snow was still whole beside it)
            off = r.normal(0, (0.55 if n > 1 else 0.2) * hw) if not beaten and r.random() < 0.7 else r.normal(0, 1.5 * hw)
            Q = P
            if n > 2 and t[-1] > 25 and r.random() < 0.35:              # one who joined the others or left them on the way
                a, b_ = sorted(r.uniform(0, t[-1], 2))
                a, b_ = (0.0, max(b_, 8.0)) if r.random() < 0.5 else (min(a, t[-1] - 8.0), t[-1])
                k = np.unique(np.r_[a, t[(t > a) & (t < b_)], b_])
                Q = np.stack([np.interp(k, t, P[:, 0]), np.interp(k, t, P[:, 1])], 1)
            out.append(along(Q, off, r, step=r.uniform(0.5, 0.6), back=r.random() > 0.6))
    own = set(people.WALKED)
    for f in people.FOOTFALL:
        if f[0] == 'spot' and f not in own:
            _, x, y, rad, w = f
            n = int(min(math.pi * rad * rad * w * (0.9 if w >= 0.5 else 1.5), 260))
            a, q = r.uniform(0, 2 * math.pi, n), rad * np.sqrt(r.random(n) * (0.75 if w >= 0.5 else 1.0) + (0.25 if w >= 0.5 else 0.0)) * (1.25 if w >= 0.5 else 1.05)
            out.append(np.c_[x + q * np.cos(a), y + q * np.sin(a), r.uniform(0, 2 * math.pi, n), r.uniform(0.6, 1.1, n)])
    if not out:
        return np.zeros((0, 4))
    from . import snowmap as sm
    P = np.concatenate(out)
    P[:, :2] = sm.wander(P[:, :2])
    return P


RELIEF = 34.0                 # so far from a camera that passes low over it (m) the snow trodden by many is modelled, print by print
EYE = 7.0                     # low: no higher than this


def m_snow_trodden(name):
    """Snow trodden by many, near the camera.  Every print is there in the mesh, with its own shadow; the material only tells what is what:
    the loose snow pushed up between the prints is white, their floors are packed, greyer and a little blue, with a boot's dirt in them."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c, rough, sm = mats._fresh(b, (0.3, 0.3, 0.3), 0.6, up=(-0.9, -0.5), scale=0.06, trample=False)
    deep, level, dirt = b.sep(b.attr('Col'))[:3]
    lie = b.vmath('NORMALIZE', b.mixc(level, b.geom('Normal'), (0.0, 0.0, 1.0)))
    pos = b.geom('Position')
    fine = b.maprange(b.noise(pos, 9.0, 4, 0.65), 0.3, 0.7, 0.7, 1.25)
    k = b.mixf(b.math('MINIMUM', b.math('MULTIPLY', deep, fine), 1.0), 1.0, 0.66)
    c = b.mixc(1.0, c, b.comb(b.math('MULTIPLY', k, b.mixf(deep, 1.0, 0.95)), k, b.math('MULTIPLY', k, b.mixf(deep, 1.0, 1.05))), 'MULTIPLY')
    c = b.mixc(b.math('MULTIPLY', dirt, b.maprange(b.noise(pos, 3.1, 4, 0.7), 0.42, 0.62, 0.0, 0.5)), c, (0.19, 0.165, 0.14))
    rough = b.mixf(deep, rough, 0.72)
    cw, cn = mats._sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    b.out(b.principled(base=c, rough=rough, normal=mats._snow_normal(b, sm, None, trample=False, base=lie), coat=cw, coat_rough=mats.GLINT, **kw))
    return m


mats.m_snow_trodden = m_snow_trodden


def eyes_of_the_film(step=6):
    """Every camera of the film that looks on the ground from close by: (x, y, z, the way it looks, half the angle it takes in)."""
    from . import shots
    out = []
    P = shots.camera_path()
    for f in sorted(P)[::step]:
        M = P[f]
        o, d = [M[k][3] for k in range(3)], [-M[k][2] for k in range(3)]
        out.append((*o, math.atan2(d[1], d[0]), math.atan(18.0 / M[3]) + 0.07))
    return out


def relief(H, G, B, eyes=None):
    """The trodden snow round the places from which the film looks at it from a man's height or little more: the same prints that the ground has
    painted on it (mats._footprints, tex.trodden_texture), pressed into a layer of snow that lies on it.  Painted, their edges run together, seen
    flat along the ground, into the ripples of a beach.  H, G, B: height, open sky and footfall as in place(); call it after snowmap.steps()."""
    from PIL import Image
    from . import tex, snowmap as sm
    t_ = __import__('time').time()
    Image.MAX_IMAGE_PIXELS = None
    r = rng(41)
    h_, w_ = H.shape
    xs, ys = sm.X0 + (np.arange(w_) + 0.5) * sm.RES, sm.Y0 + (np.arange(h_) + 0.5) * sm.RES
    D = np.full(H.shape, 1e3, np.float32)
    for (ex, ey, ez, a, half) in eyes_of_the_film() if eyes is None else eyes:
        i, j = int((ex - sm.X0) / sm.RES), int((ey - sm.Y0) / sm.RES)
        if not (0 <= i < w_ and 0 <= j < h_) or ez - min(H[j, i], ez - 1.0) > EYE:
            continue
        i0, i1 = np.searchsorted(xs, (ex - RELIEF, ex + RELIEF))
        j0, j1 = np.searchsorted(ys, (ey - RELIEF, ey + RELIEF))
        gx, gy = np.meshgrid(xs[i0:i1] - ex, ys[j0:j1] - ey)
        d = np.hypot(gx, gy)
        see = (d < RELIEF) & (np.abs((np.arctan2(gy, gx) - a + math.pi) % (2 * math.pi) - math.pi) < half + 0.8 / np.maximum(d, 0.8))
        D[j0:j1, i0:i1] = np.where(see, np.minimum(D[j0:j1, i0:i1], d), D[j0:j1, i0:i1])
    level = sm._dmax(H) + sm._dmax(-H)
    good = (level < 0.06) & (G > 0.55) & (np.abs(xs)[None, :] > 4.9) & (H > -2.0)
    fine = np.asarray(Image.open(sm.path(sm.STEPS)))[::-1]                                    # (0.1 m a cell)
    maps = [np.asarray(Image.open(os.path.join(tex.CACHE, 'tread_hgt.png')).convert('RGB').resize((n, n), Image.BOX), np.float32)[::-1] / 255.0 for n in (256, 128)]
    TREAD, DEEP = mats.TREAD, mats.DEEP
    c_, q_ = math.cos(0.61) / (TREAD * 1.07), math.sin(0.61) / (TREAD * 1.07)
    seeds = [int(v) for v in r.integers(0, 2 ** 31, 5)]

    def lin(M, u, v):
        """M read between its cells (u to the right, v upward, in cells)"""
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = (u - i)[..., None] if M.ndim == 3 else u - i, (v - j)[..., None] if M.ndim == 3 else v - j
        if M.ndim == 3:                                                                       # (a picture that repeats)
            n = M.shape[0]
            i0, i1, j0, j1 = i % n, (i + 1) % n, j % n, (j + 1) % n
        else:
            i0, j0 = np.clip(i, 0, M.shape[1] - 1), np.clip(j, 0, M.shape[0] - 1)
            i1, j1 = np.clip(i + 1, 0, M.shape[1] - 1), np.clip(j + 1, 0, M.shape[0] - 1)
        return (M[j0, i0] * (1 - fu) + M[j0, i1] * fu) * (1 - fv) + (M[j1, i0] * (1 - fu) + M[j1, i1] * fu) * fv

    def square(P, k, u, v):
        n = P.shape[0]
        return lin(P, u * n - 0.5, v * n - 0.5)
    C = coll('Prints')
    SIDE, n_f, n_v, n_o = 8.0, 0, 0, 0
    k = int(round(SIDE / sm.RES))
    for bj in range(0, h_ - k + 1, k):
        if not (D[bj:bj + k] < RELIEF).any():
            continue
        for bi in range(0, w_ - k + 1, k):
            box = (slice(bj, bj + k), slice(bi, bi + k))
            if not ((D[box] < RELIEF) & good[box] & (B[box] > 0.16)).any():
                continue
            near = float(D[box].min())
            st = 0.025 if near < 9.0 else 0.05
            n = int(round(SIDE / st))
            X, Y = np.meshgrid(sm.X0 + bi * sm.RES + np.arange(n + 1) * st, sm.Y0 + bj * sm.RES + np.arange(n + 1) * st)
            u, v = (X - sm.X0) / sm.RES - 0.5, (Y - sm.Y0) / sm.RES - 0.5
            # how much it has been trodden there: the steps on the roads one by one, elsewhere the coarse map; in clumps where a few have gone
            if sm.SX0 < X[0, 0] and X[0, -1] < sm.SX1 and sm.SY0 < Y[0, 0] and Y[-1, 0] < sm.SY1:
                fu, fv = (X - sm.SX0) / sm.SRES - 0.5, (Y - sm.SY0) / sm.SRES - 0.5
                t = sum(lin(fine, fu + a, fv + b_) for a, b_ in ((0, 0), (1.4, 0), (-1.4, 0), (0, 1.4), (0, -1.4))) / (5 * 255.0)
            else:
                t = lin(B, u, v)
            rag = np.clip((_value_noise(X, Y, rng(seeds[0]), 0.8) + 0.6 * _value_noise(X, Y, rng(seeds[1]), 0.33) + 0.62) / 0.9, 0.2, 1.0)
            t = t * (rag + (1 - rag) * np.clip((t - 0.5) / 0.3, 0, 1)) * (0.9 + 0.12 * _value_noise(X, Y, rng(seeds[2]), 3.7))
            gone = 3.0 * np.clip((t - 0.25) / 0.4, 0, 1)
            ok = lin((good & (D < RELIEF)).astype(np.float32), u, v)
            ok = np.clip((ok - 0.55) / 0.4, 0, 1) * np.clip((RELIEF - lin(np.minimum(D, 60.0), u, v)) / 6.0, 0, 1)
            sh = [np.clip(1 - np.abs(gone - 1), 0, 1), np.clip(1 - np.abs(gone - 2), 0, 1), np.clip(gone - 2, 0, 1)]
            on = (sh[0] + sh[1] + sh[2]) * ok
            if on.max() < 0.03:
                continue
            P = maps[0 if st < 0.04 else 1]
            turned = np.clip((_value_noise(X, Y, rng(seeds[3]), 2.6) + 0.06) / 0.12, 0, 1)
            hh = np.zeros(X.shape)
            for w1, U_, V_ in ((1 - turned, X / TREAD + 500.0, Y / TREAD + 500.0), (turned, X * c_ + Y * q_ + 500.37, -X * q_ + Y * c_ + 500.11)):
                if w1.max() > 0:
                    q = square(P, k, U_, V_)
                    hh += w1 * (q[..., 0] * sh[0] + q[..., 1] * sh[1] + q[..., 2] * sh[2])
            s_ = np.maximum(sh[0] + sh[1] + sh[2], 1e-6)
            rel = hh / s_                                                                     # 0.8: snow that no boot has touched
            pk = np.clip((t - 0.52) / 0.12, 0, 1)                                             # trodden down hard
            swell = 0.016 * _value_noise(X, Y, rng(seeds[4]), 1.3) * on
            # (it can only lie on the ground, not in it: so the layer is made no thicker than it must, and the deepest prints go down to its floor)
            z = np.maximum((DEEP * rel * (1 - 0.3 * pk) - 0.024) * on + swell * (1 - 0.6 * pk), 0.004)
            # (and its rim dives under the ground: lying on it, be it but 4 mm high, it had a slit below it that a low camera saw as a dark line drawn round every patch)
            rim = np.clip(on / 0.5, 0, 1)
            rim = rim * rim * (3 - 2 * rim)
            z = z * rim - 0.007 * (1 - rim)
            z = z + lin(H, u, v)
            Fq = on[:-1, :-1] + on[1:, :-1] + on[:-1, 1:] + on[1:, 1:] > 0.01
            jj, ii = np.nonzero(Fq)
            a = jj * (n + 1) + ii
            F = np.stack([a, a + 1, a + n + 2, a + n + 1], 1)
            used, F = np.unique(F, return_inverse=True)
            F = F.reshape(-1, 4)
            V = np.stack([X, Y, z], -1).reshape(-1, 3)[used]
            deep = np.clip((0.7 - rel) / 0.42, 0, 1)
            col = np.stack([deep, np.clip(1 - 1.4 * on, 0, 1), np.clip((t - 0.4) / 0.4, 0, 1) * (0.35 + 0.65 * deep), np.ones_like(deep)], -1).reshape(-1, 4)[used]
            me = bpy.data.meshes.new(f'Trodden_{bj // k}_{bi // k}')
            me.from_pydata(V, (), F)
            me.shade_smooth()
            me.materials.append(mats.mat('snow_trodden'))
            ca = me.color_attributes.new('Col', 'BYTE_COLOR', 'POINT')
            ca.data.foreach_set('color', col.astype(np.float32).ravel())
            ob = bpy.data.objects.new(me.name, me)
            C.objects.link(ob)
            n_f, n_v, n_o = n_f + len(F), n_v + len(V), n_o + 1
    print(f'[tracks] trodden snow near the camera: {n_f:,} faces in {n_o} pieces, {__import__("time").time() - t_:.1f}s')
    return n_f


def place(H, G, B=None):
    """Lay the prints on the ground: H top-surface height map (m), G open-sky map, B how much it has been trodden (see fc.snowmap)."""
    from . import people, snowmap as sm
    r = rng(23)
    A = footfall_prints(r)
    A = np.c_[A, np.full(len(A), -1e6)]
    if people.PRINTS:
        own = np.concatenate([q if q.shape[1] == 5 else np.c_[q, np.ones(len(q))] for q in people.PRINTS])     # (x, y, yaw, frame, depth)
        A = np.concatenate([A, own[:, [0, 1, 2, 4, 3]]])
    h_, w_ = H.shape
    i = np.floor((A[:, 0] - sm.X0) / sm.RES).astype(int)
    j = np.floor((A[:, 1] - sm.Y0) / sm.RES).astype(int)
    ok = (i > 0) & (i < w_ - 1) & (j > 0) & (j < h_ - 1)
    A, i, j = A[ok], i[ok], j[ok]
    level = sm._dmax(H) + sm._dmax(-H)                      # height range over 3x3 cells
    ok = (level[j, i] < 0.06) & (G[j, i] > 0.55) & (H[j, i] > -2.0)
    # (not on the swept way of the axis; on the raised walk before the 乾清宮 that is a narrow lane, and no snow has been swept from the terrace beyond it but there)
    raised = (A[:, 1] > 105.8) & (A[:, 1] < 147.0) & (H[j, i] > 1.2)
    ok &= np.abs(A[:, 0]) > np.where(raised, 2.75, 4.7)
    # (each stands in a low swell of snow that hides the ground about it.  In loose snow that is as it should be; on a beaten road, thousands of
    # them one over the other covered it with grey felt: there the ground itself is printed, mats._footprints)
    trod = sm.trample(w_, h_) if B is None else B
    ok &= trod[j, i] < np.where(A[:, 4] > 1.0, LOOSE + 0.08, LOOSE)
    A, i, j = A[ok], i[ok], j[ok]
    z = H[j, i] - 0.001
    C = coll('Prints')
    var = r.integers(0, NVAR, len(A))
    S = np.c_[r.choice([-1.0, 1.0], len(A)) * r.uniform(0.92, 1.1, len(A)), r.uniform(0.92, 1.08, len(A)), A[:, 3] * r.uniform(0.85, 1.2, len(A))]
    timed = A[:, 4] > 1.0
    from .core import instance
    n = 0
    for k in range(NVAR):
        for tm in (False, True):
            q = (var == k) & (timed == tm)
            if not q.any():
                continue
            pr = _proto(k)
            ob = instance(f'Prints_{k}{"_t" if tm else ""}', pr, np.c_[A[q, :2], z[q]], quat_z(A[q, 2]), S[q], C,
                          attrs={'t_on': A[q, 4]} if tm else None)
            if tm:
                ob.modifiers['inst'].node_group = _timed_group(pr)
            n += int(q.sum())
    B, W = churned(r)
    wide = sm._dmax(level)                                   # (two square metres need more level ground than one boot)

    def lie(Q, reach):
        i = np.floor((Q[:, 0] - sm.X0) / sm.RES).astype(int)
        j = np.floor((Q[:, 1] - sm.Y0) / sm.RES).astype(int)
        ok = (i > 2) & (i < w_ - 3) & (j > 2) & (j < h_ - 3)
        Q, i, j = Q[ok], i[ok], j[ok]
        ok = (wide[j, i] < 0.06) & (G[j, i] > 0.6) & (np.abs(Q[:, 0]) > reach) & (H[j, i] > -2.0)
        return Q[ok], H[j[ok], i[ok]] - 0.001 + r.uniform(-0.003, 0.003, int(ok.sum()))
    if not PIECES:
        B, W = B[:0], W[:0]
    B, zb = lie(B, 5.5)
    var = r.integers(0, NCHURN, len(B))
    for k in range(NCHURN):
        q = var == k
        if q.any():
            m = int(q.sum())
            S = np.c_[r.choice([-1.0, 1.0], m) * r.uniform(0.85, 1.15, m), r.uniform(0.85, 1.15, m), r.uniform(0.8, 1.2, m)]
            instance(f'Churned_{k}', _churn(k), np.c_[B[q], zb[q]], quat_z(r.uniform(0, 2 * math.pi, m)), S, C)
    W, zw = lie(W, 5.2)
    half = NSTRIP // 2
    var = r.integers(0, half, len(W)) + half * (r.random(len(W)) < np.interp(W[:, 3], (BEATEN, 0.76), (0.15, 0.95)))
    for k in range(NSTRIP):
        q = var == k
        if q.any():
            m = int(q.sum())
            S = np.c_[r.choice([-1.0, 1.0], m) * r.uniform(0.92, 1.1, m), r.uniform(1.0, 1.08, m), r.uniform(0.85, 1.15, m)]
            instance(f'Beaten_{k}', _strip(k), np.c_[W[q, :2], zw[q]], quat_z(W[q, 2] + math.pi * r.integers(0, 2, m)), S, C)
    # ways beaten during the film, by a long train of people walking through a shot
    grow = []
    for (xa, ya, xb, yb, hw, ta, tb, lag) in people.GROWING:
        L_ = math.hypot(xb - xa, yb - ya)
        m, wide_ = max(1, int(math.ceil(L_ / SPAN))), max(1, int(round((hw - 0.1) / 0.55)))
        ux, uy = (xb - xa) / L_, (yb - ya) / L_
        for o in (np.linspace(-1, 1, wide_) * (hw - 0.5) if wide_ > 1 else (0.0,)):
            q = (np.arange(m) + r.uniform(0.3, 0.7)) / m
            off = o + r.normal(0, 0.06, m)
            on = ta + (tb - ta) * q
            grow.append(np.c_[xa + ux * L_ * q - uy * off, ya + uy * L_ * q + ux * off, np.full(m, math.atan2(-ux, uy)) + r.normal(0, 0.06, m), np.ones(m), on, on + lag])
    grow = np.concatenate(grow) if grow else np.zeros((0, 6))
    grow, zg = lie(grow, 5.2)
    var = r.integers(half, NSTRIP, len(grow))
    for k in range(half, NSTRIP):
        q = var == k
        if q.any():
            m = int(q.sum())
            S = np.c_[r.choice([-1.0, 1.0], m) * r.uniform(0.92, 1.1, m), r.uniform(1.0, 1.08, m), r.uniform(0.9, 1.2, m)]
            ob = instance(f'Growing_{k}', _strip(k), np.c_[grow[q, :2], zg[q]], quat_z(grow[q, 2] + math.pi * r.integers(0, 2, m)), S, C,
                          attrs={'t_on': grow[q, 4], 't_off': grow[q, 5]})
            ob.modifiers['inst'].node_group = _growing_group(_strip(k))
    print(f'[tracks] {n} boot prints, {int(timed.sum())} made during the film; {len(B)} pieces of churned snow, {len(W)} lengths of beaten track, {len(grow)} beaten while we look')
    return n
