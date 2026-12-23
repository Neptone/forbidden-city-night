"""Boot prints: real dents in the snow wherever people have walked or stood.

The courts are flat planes whose snow is shading only, and prints painted on a plane read as dots.
Here every step is a small mesh - a sole pressed through the layer, with the snow it pushed up
round it - instanced along every path in fc.people.FOOTFALL, left and right alternating, one line
per walker.  Men who walk during a shot leave their prints as they go: each of their prints knows
the frame it was made on ('t_on') and is not there before it.

Placed by fc.snowmap.bake, which knows the ground height and where the sky (and so the snow) is
open: none on swept paving, stairs, wall tops or under the eaves."""
import math
import numpy as np
import bpy
from .core import MB, grid, coll, proto_coll, rng, quat_z
from . import mats
from .mats import NB, new_mat

NVAR = 10
STEP = 0.55                   # metres between one boot and the next at an easy walk


def m_snow_print(name):
    """The snow of the courts, packed grey and smooth at the bottom of each print."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c, rough, sm = mats._fresh(b, (0.3, 0.3, 0.3), 0.6, up=(-0.9, -0.5), scale=0.06, trample=True)
    deep = b.sep(b.attr('Col'))[0]
    # (a hole some 10 cm deep in truth: little sky reaches its floor)
    k = b.mixf(deep, 1.0, 0.52)
    c = b.mixc(1.0, c, b.comb(k, k, b.math('MULTIPLY', k, 1.03)), 'MULTIPLY')
    rough = b.mixf(deep, rough, 0.5)
    cw, cn = mats._sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    b.out(b.principled(base=c, rough=rough, normal=mats._snow_normal(b, sm, None, trample=False), coat=cw, coat_rough=0.03, **kw))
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
    wall = np.clip((d + 0.014) / 0.024, 0, 1)
    wall = wall * wall * (3 - 2 * wall)
    out = np.clip(d - 0.01, 0, None)
    reach = 0.2 * (1 + 0.18 * n1)
    fall = np.clip(1 - out / reach, 0, 1)
    fall = fall * fall * (3 - 2 * fall)
    lip = 0.021 * (1 + 0.18 * n1 + 0.1 * math.sin(k)) * fall + 0.006 * np.exp(-(out / 0.03) ** 2) * (1 + 0.8 * n1)
    z = 0.002 + 0.0015 * n2 + (lip + 0.0012 * n2) * wall
    # a few crumbs dragged out ahead of the toe
    kick = np.exp(-((x - 0.01) / 0.045) ** 2 - ((y - 0.2) / 0.05) ** 2) * np.clip(0.2 + n2, 0, 1)
    z = z + 0.009 * kick
    z = np.where(d < 0, z, z - 0.0035 * np.clip(out / 0.08, 0, 1))            # (its edge slips under the crust at a grazing angle)
    deep = np.clip(-d / 0.02, 0, 1)
    P = np.stack([x, y, z], -1)
    col = np.stack([deep, deep, deep, np.ones_like(deep)], -1)
    mb = MB()
    grid(mb, P, UV=np.stack([x, y], -1), vcol=col)
    return mb.obj(name, [mats.mat('snow_print')], proto_coll())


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


def walker(xa, ya, xb, yb, off, r, step=STEP, amp=0.1):
    """Prints of one walker from a to b, `off` metres to the side: (x, y, yaw) rows."""
    L = math.hypot(xb - xa, yb - ya)
    if L < 0.3:
        return np.zeros((0, 3))
    ux, uy = (xb - xa) / L, (yb - ya) / L
    s = np.arange(r.uniform(0, step), L, step)
    s = s + r.normal(0, 0.03, len(s))
    foot = np.where((np.arange(len(s)) + r.integers(0, 2)) % 2 == 0, 1.0, -1.0)
    lat = off + amp * np.sin(s * r.uniform(0.35, 0.7) + r.uniform(0, 6.28)) + foot * 0.085 + r.normal(0, 0.018, len(s))
    x, y = xa + ux * s - uy * lat, ya + uy * s + ux * lat
    # +y of the print looks along the walk; the toes turn out a little
    yaw = math.atan2(-ux, uy) + foot * r.uniform(0.05, 0.2) + r.normal(0, 0.05, len(s))
    keep = r.random(len(s)) > 0.03
    return np.c_[x, y, yaw][keep]


def footfall_prints(r):
    """Prints for everything in FOOTFALL that is not already printed man by man."""
    from . import people
    own = set(people.WALKED)
    out = []
    for f in people.FOOTFALL:
        if f in own:
            continue
        if f[0] == 'line':
            _, xa, ya, xb, yb, hw, w = f
            n = int(np.clip(round(5.0 * w * hw + r.uniform(-0.3, 0.3)), 1, 8))
            for _ in range(n):
                off = r.normal(0, (0.5 if n > 1 else 0.2) * hw)
                a, b_ = ((xa, ya), (xb, yb)) if r.random() < 0.6 else ((xb, yb), (xa, ya))
                out.append(walker(*a, *b_, off, r, step=r.uniform(0.5, 0.6)))
        else:
            _, x, y, rad, w = f
            n = int(min(math.pi * rad * rad * w * 1.5, 260))
            a, q = r.uniform(0, 2 * math.pi, n), rad * np.sqrt(r.random(n)) * 1.05
            out.append(np.c_[x + q * np.cos(a), y + q * np.sin(a), r.uniform(0, 2 * math.pi, n)])
    return np.concatenate(out) if out else np.zeros((0, 3))


def place(H, G):
    """Lay the prints on the ground: H top-surface height map (m), G open-sky map (see fc.snowmap)."""
    from . import people, snowmap as sm
    r = rng(23)
    A = footfall_prints(r)
    A = np.c_[A, np.full(len(A), -1e6)]
    if people.PRINTS:
        A = np.concatenate([A, np.concatenate(people.PRINTS)])
    h_, w_ = H.shape
    i = np.floor((A[:, 0] - sm.X0) / sm.RES).astype(int)
    j = np.floor((A[:, 1] - sm.Y0) / sm.RES).astype(int)
    ok = (i > 0) & (i < w_ - 1) & (j > 0) & (j < h_ - 1)
    A, i, j = A[ok], i[ok], j[ok]
    level = sm._dmax(H) + sm._dmax(-H)                      # height range over 3x3 cells
    ok = (level[j, i] < 0.06) & (G[j, i] > 0.55) & (np.abs(A[:, 0]) > 4.7) & (H[j, i] > -2.0)
    A, i, j = A[ok], i[ok], j[ok]
    z = H[j, i] - 0.001
    C = coll('Prints')
    var = r.integers(0, NVAR, len(A))
    S = np.c_[r.choice([-1.0, 1.0], len(A)) * r.uniform(0.92, 1.1, len(A)), r.uniform(0.92, 1.08, len(A)), r.uniform(0.75, 1.25, len(A))]
    timed = A[:, 3] > 1.0
    from .core import instance
    n = 0
    for k in range(NVAR):
        for tm in (False, True):
            q = (var == k) & (timed == tm)
            if not q.any():
                continue
            pr = _proto(k)
            ob = instance(f'Prints_{k}{"_t" if tm else ""}', pr, np.c_[A[q, :2], z[q]], quat_z(A[q, 2]), S[q], C,
                          attrs={'t_on': A[q, 3]} if tm else None)
            if tm:
                ob.modifiers['inst'].node_group = _timed_group(pr)
            n += int(q.sum())
    print(f'[tracks] {n} boot prints, {int(timed.sum())} made during the film')
    return n
