"""What a shot can see.

The whole city is one scene, but a camera in a courtyard sees a small part of it.  Before a shot is rendered, everything that
can make no difference to it is taken out of the scene in memory (never out of the file), which saves most of the memory and
much of the time of each frame.  An object stays when

  - some point of it is in the view of a sampled frame of the shot, with no wall, terrace or roof in the way;
  - or it stands within BOUNCE metres of something that is, so that it may throw light or a reflection there;
  - or its moon shadow can fall there;
  - or it is within NEAR metres of the camera, or moves.

Lamps stay as far from what is seen as their light carries (_reach), and roofs too far off for their tiles to show are given a light mesh.
Whatever else is so far off that the camera cannot make out its detail is thinned to what it can (coarsen), more so what is there for its
shadow alone; of the drifts and the ground, one sheet from end to end of the palace, the squares stay that may be seen (sheets), and of the
clouds of small copies, some 220,000 boot prints above all, those that can be seen as such (sparse).

    from fc import cull
    cull.for_shot('S06_huangji_plaza')         # or cull.for_camera(az, el): the present camera, the moon in that direction
"""
import math
import os
import pickle
import re
import sys
import time
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

NEAR, BOUNCE, REACH = 40.0, 14.0, 110.0
GROUND = -6.0                                   # the lowest thing a shadow falls on (the ice of the moat)
CELL = 4.0                                      # the map of what is seen: X -1400..1400, Y -3200..2400
X0, Y0, NX, NY = -1400.0, -3200.0, 700, 1400
ALWAYS = ('MoonDisc', 'Distant_hills')
WALLS = True                                    # False: walls hide nothing (to check the sight lines against)
THIN = True                                     # False: everything keeps its full detail, however far off
FINE = 1920                          # detail is kept as for a picture this wide and no wider (at 4K, 16 GB would not hold more; with more memory, raise it)


def moon(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def _co(me):
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', v)
    return v.reshape(-1, 3)


def _proto(ob):
    for m in ob.modifiers:
        if m.type == 'NODES' and m.node_group:
            for n in m.node_group.nodes:
                if n.type == 'OBJECT_INFO' and n.inputs['Object'].default_value:
                    return n.inputs['Object'].default_value


def _shown():
    """The objects a render shows: not the originals that copies are made from, which stand in a hidden collection."""
    hid = {o.name for c in bpy.data.collections if c.hide_render for o in c.all_objects}
    return [o for o in bpy.context.scene.objects if o.name not in hid and not o.hide_render]


def _shared(fn, items):
    """[fn(x) for x in items], the work shared out among as many processes as there are processors.  Each is a copy of this one, and
    they only read: the scene is not there twice."""
    items = list(items)
    jobs = min(len(os.sched_getaffinity(0)), 16, len(items) // 4 + 1) if sys.platform.startswith('linux') else 1
    kids = []
    for j in range(1, jobs):
        r, w = os.pipe()
        pid = os.fork()
        if not pid:
            ok = 1
            try:
                os.close(r)
                with os.fdopen(w, 'wb') as fh:
                    fh.write(pickle.dumps([fn(x) for x in items[j::jobs]]))
                ok = 0
            finally:
                os._exit(ok)
        os.close(w)
        kids.append((pid, r))
    out = [None] * len(items)
    out[::jobs] = [fn(x) for x in items[::jobs]]
    for j, (pid, r) in enumerate(kids, 1):
        with os.fdopen(r, 'rb') as fh:
            data = fh.read()
        good = os.waitpid(pid, 0)[1] == 0
        out[j::jobs] = pickle.loads(data) if good else [fn(x) for x in items[j::jobs]]
    return out


def _moves(ob):
    while ob:
        if ob.animation_data and ob.animation_data.action and 'fc_alive' not in ob:          # (fc.people.alive: they only sway where they stand)
            return True
        ob = ob.parent
    return False


def _clear(m, known={}):
    if m is None or not m.node_tree:
        return False
    if m.name not in known:
        known[m.name] = any(n.type == 'BSDF_TRANSPARENT' for n in m.node_tree.nodes)
    return known[m.name]


def _areas(P, vi, ls, lt):
    """Area of each polygon (Newell, by the diagonals for quads and triangles; many-sided ones by a fan, which is right for the flat)."""
    a = np.zeros(len(ls), np.float32)
    k = lt <= 4
    q = ls[k]
    v3 = np.where(lt[k] == 4, 3, 2)
    a[k] = 0.5 * np.linalg.norm(np.cross(P[vi[q + 2]] - P[vi[q]], P[vi[q + v3]] - P[vi[q + 1]]), axis=1)
    for j in np.nonzero(~k)[0]:
        R = P[vi[ls[j]:ls[j] + lt[j]]]
        a[j] = 0.5 * np.linalg.norm(np.cross(R - R[0], np.roll(R, -1, 0) - R[0]).sum(0))
    return a


class Things:
    """Everything with a surface: name, world box, and points to look for it by."""

    def __init__(self, seed=3):
        r = np.random.default_rng(seed)
        self.names, self.pts, lo, hi, self.size, self.moves = [], [], [], [], [], []
        for ob in _shown():
            me = ob.data
            if ob.type != 'MESH' or not len(me.vertices):
                continue
            proto = _proto(ob)
            if proto is None and not len(me.polygons):              # (the points of a lamp rig)
                continue
            M = np.array(ob.matrix_world)
            P = _co(me)
            grow = 0.0
            if proto is not None:                                   # a cloud of copies: the foot, middle and top of each
                B = np.array(proto.bound_box, float)
                s = np.ones(len(P), np.float32)
                if 'scl' in me.attributes:
                    q = np.empty(len(P) * 3, np.float32)
                    me.attributes['scl'].data.foreach_get('vector', q)
                    s = np.abs(q.reshape(-1, 3)).max(1)
                grow = float(s.max()) * float(np.linalg.norm(B, axis=1).max())
                up = np.array([0, 0, 1.0])
                P = np.concatenate([P, P + up * (s * B[:, 2].max())[:, None], P + up * (s * B[:, 2].mean())[:, None]])
            P = P @ M[:3, :3].T + M[:3, 3]
            a, b = P.min(0) - grow, P.max(0) + grow
            size = float(np.linalg.norm(b - a))
            k = 500 if size < 40 else 2500 if size < 160 else 9000
            if len(P) > k:                                          # its highest points, which show over a wall, and a scatter of others
                top = np.argpartition(-P[:, 2], 60)[:60]
                P = np.concatenate([P[top], P[r.choice(len(P), k, replace=False)]])
            self.names.append(ob.name)
            self.pts.append(P.astype(np.float32))
            lo.append(a)
            hi.append(b)
            self.size.append(size)
            self.moves.append(_moves(ob))
        self.lo, self.hi, self.moves = np.array(lo), np.array(hi), np.array(self.moves)


def occluders(min_area=1.2):
    """A search tree of every large opaque face that stands still."""
    V, F, base = [], [], 0
    for ob in _shown():
        me = ob.data
        if ob.type != 'MESH' or not len(me.polygons) or _proto(ob) or _moves(ob) or ob.name in ALWAYS or any(_clear(m) for m in me.materials):
            continue
        n, B = len(me.polygons), np.array(ob.bound_box, float)
        e = np.sort(B.max(0) - B.min(0))
        if n > 3000 and e[2] * e[1] / n < 0.1:                      # tiles, drifts, carving: all small faces
            continue
        ls = np.empty(n, np.int32)
        me.polygons.foreach_get('loop_start', ls)
        lt = np.diff(np.append(ls, len(me.loops))).astype(np.int32)
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', vi)
        P = _co(me)
        pick = np.nonzero(_areas(P, vi, ls, lt) > min_area)[0]
        if not len(pick):
            continue
        run = np.repeat(ls[pick] - np.concatenate([[0], np.cumsum(lt[pick])[:-1]]), lt[pick]) + np.arange(lt[pick].sum())
        used, new = np.unique(vi[run], return_inverse=True)
        M = np.array(ob.matrix_world)
        V.append(P[used] @ M[:3, :3].T + M[:3, 3])
        new = (new + base).tolist()
        c = np.concatenate([[0], np.cumsum(lt[pick])]).tolist()
        F += [new[i:j] for i, j in zip(c[:-1], c[1:])]
        base += len(used)
    return BVHTree.FromPolygons(np.concatenate(V).tolist(), F)


def _view(cam, aspect):
    M, lens = cam
    M = np.asarray(M, float)
    tx = 18.0 / lens
    return M[:3, :3], M[:3, 3], tx, tx / aspect


def _inside(P, R, t, tx, ty, slack=1.03):
    q = (P - t) @ R
    d = -q[..., 2]
    return (d > 0.05) & (np.abs(q[..., 0]) < slack * tx * d) & (np.abs(q[..., 1]) < slack * ty * d)


def _cells(x, y):
    return np.clip(((np.asarray(y) - Y0) / CELL).astype(int), 0, NY - 1), np.clip(((np.asarray(x) - X0) / CELL).astype(int), 0, NX - 1)


def _ground_seen(tree, cams, aspect, nx=160, ny=90):
    """The map cells on which some ray of the camera lands."""
    def one(cam):
        S = np.zeros((NY, NX), bool)
        R, t, tx, ty = _view(cam, aspect)
        D = np.stack(np.broadcast_arrays(np.linspace(-1, 1, nx)[:, None] * tx, np.linspace(-1, 1, ny)[None] * ty, -1.0), -1) @ R.T
        D /= np.linalg.norm(D, axis=-1, keepdims=True)
        r = np.where(D[..., 2] < -1e-4, -t[2] / np.minimum(D[..., 2], -1e-9), 1e9)      # (the snow at ground level is too fine a mesh to be in the tree)
        o, clear = Vector(t), np.ones((nx, ny), bool)
        for i in range(nx):
            for j in range(ny):
                hit = tree.ray_cast(o, Vector(D[i, j]), min(r[i, j], 3000.0))
                if hit[0] is not None:
                    r[i, j], clear[i, j] = hit[3], False
        ok, P = r <= 3000.0, (t + D * r[..., None])[..., :2]
        S[_cells(*P[ok].T)] = True
        both = (ok & clear)[:, 1:] & (ok & clear)[:, :-1]                               # two rays one above the other both on open ground: all between is seen
        A, B = P[:, :-1][both], P[:, 1:][both]
        n = np.ceil(np.log2(np.linalg.norm(B - A, axis=1) / CELL + 2)).astype(int)
        for k in np.unique(n):
            f = np.linspace(0, 1, 2 ** k)[:, None, None]
            Q = A[n == k] * (1 - f) + B[n == k] * f
            S[_cells(Q[..., 0], Q[..., 1])] = True
        return S
    return np.any(_shared(one, cams), 0)


def seen(cams, moon_dir, aspect=16 / 9, things=None, tree=None):
    """(things, which of them matter, the map of what is seen) for cameras [(matrix_world, lens mm), ...]."""
    T = things or Things()
    tree = tree or occluders()
    n = len(T.names)
    keep = np.zeros(n, bool)
    V = [_view(c, aspect) for c in cams]
    C = np.array([v[1] for v in V])
    c, h = 0.5 * (T.lo + T.hi), 0.5 * (T.hi - T.lo)
    near = np.min([np.linalg.norm(np.maximum(np.abs(c - q) - h, 0), axis=1) for q in C], 0)
    # 1. in sight
    def in_sight(i):
        if T.names[i] in ALWAYS or near[i] < NEAR:
            return True
        P = T.pts[i]
        if T.moves[i]:                                                  # someone walking: anywhere near the view will do
            return any(_inside(P + d, *v).any() for v in V for d in ((0, 0, 0), (20, 0, 0), (-20, 0, 0), (0, 20, 0), (0, -20, 0)))
        r = np.random.default_rng(i)
        for v in V:
            k = np.nonzero(_inside(P, *v))[0]
            if not len(k):
                continue
            m = 60 if T.size[i] < 40 else 240 if T.size[i] < 160 else 900
            if not WALLS:
                return True
            if len(k) > m + 20:                                         # (the first sixty are the highest)
                k = np.concatenate([k[:20], r.choice(k[20:], m, replace=False)])
            o = Vector(v[1])
            for p in P[k]:
                d = Vector(p) - o
                L = d.length
                if tree.ray_cast(o, d, L - 0.4 - 0.002 * L)[0] is None:
                    return True
        return False
    keep[:] = _shared(in_sight, range(n))
    # 2. what stands round the ground that is seen, or can throw its shadow there
    S = _ground_seen(tree, cams, aspect)
    for i in np.nonzero(keep & (np.array(T.size) < 160))[0]:
        (j0, j1), (i0, i1) = _cells(*zip(T.lo[i][:2], T.hi[i][:2]))
        S[j0:j1 + 1, i0:i1 + 1] = True
    A = np.zeros((NY + 1, NX + 1), np.int64)
    A[1:, 1:] = np.cumsum(np.cumsum(S, 0), 1)

    def near_seen(lo, hi, g):
        (j0, j1), (i0, i1) = _cells((lo[..., 0] - g, hi[..., 0] + g), (lo[..., 1] - g, hi[..., 1] + g))
        return A[j1 + 1, i1 + 1] - A[j0, i1 + 1] - A[j1 + 1, i0] + A[j0, i0] > 0
    sight = keep.copy()
    keep |= near_seen(T.lo, T.hi, BOUNCE)
    m = np.asarray(moon_dir, float)
    run = np.clip(T.hi[:, 2] - GROUND, 0, None) / max(m[2], 0.05)
    for s in np.linspace(0, 1, 24):
        d = -m[None, :2] * (run * s)[:, None]
        keep |= near_seen(T.lo[:, :2] + d, T.hi[:, :2] + d, 2.0)
    return T, keep, near_seen, sight


def camera_path(first, last, step=12):
    """The film camera at every `step` frames of a shot (read from its curves: to go to each frame would move the whole crowd along)."""
    from . import shots
    path, P = shots.baked_path(), []
    for f in list(range(first, last, step)) + [last]:
        *M, lens = path[f]
        P.append((np.array([*M, [0.0, 0.0, 0.0, 1.0]]), lens))
    return P


def _reach(ob):
    """How far a lamp's light still counts beside the moon's, metres."""
    return float(np.clip(1.2 * math.sqrt(max(ob.data.energy, 0.0)), 14.0, 1.4 * REACH))


class Lit:
    """Whether a camera sees anything that a lamp lights: the lamp itself, or the floor, the walls and the air about it."""

    def __init__(self, tree, cams, aspect):
        self.tree, self.V = tree, [_view(c, aspect) for c in cams]
        a = np.linspace(0, 2 * math.pi, 9)[:-1]
        self.ring = np.stack([np.cos(a), np.sin(a), np.zeros(8)], 1)

    def __call__(self, p, g):
        down = self.tree.ray_cast(Vector(p), Vector((0, 0, -1)), 40.0)
        foot = np.array([p[0], p[1], (down[0].z if down[0] is not None else min(0.0, p[2])) + 0.15])
        Q = [p[None], p[None] + (0, 0, 1.5)]
        for q, rr in ((foot, (0.0, 0.15, 0.4, 0.8)), (np.array([p[0], p[1], 0.5 * (p[2] + foot[2])]), (0.15, 0.45)), (p, (0.12, 0.35))):
            Q += [q + self.ring * g * f for f in rr] if rr else []
        Q = np.concatenate(Q)
        for v in self.V:
            o = Vector(v[1])
            for q in Q[_inside(Q, *v, slack=1.1)]:
                d = Vector(q) - o
                L = d.length
                if L < 6.0 or self.tree.ray_cast(o, d, L - 0.5 - 0.004 * L)[0] is None:
                    return True
        return False


def strip(T, keep, near_seen, lit=None):
    """Take the rest out of the scene, the lamps whose light falls where nobody sees it, and all the data nothing uses any more."""
    O = bpy.data.objects
    gone = [O[nm] for nm, k in zip(T.names, keep) if not k]
    names, single = {o.name for o in gone}, []
    for ob in _shown():
        if ob.type == 'LIGHT' and ob.data.type != 'SUN':
            if ob.parent and ob.parent.name in names:
                gone.append(ob)
            elif not (ob.parent and (_moves(ob) or not len(ob.parent.data.polygons))):
                p = np.array(ob.matrix_world.translation)
                if near_seen(p, p, _reach(ob)):
                    single.append((ob, p, _reach(ob)))
                else:
                    gone.append(ob)
        elif ob.type == 'MESH' and not len(ob.data.polygons) and _proto(ob) is None and len(ob.data.vertices):      # a rig: lamps on points
            P = _co(ob.data) + np.array(ob.matrix_world.translation)
            g = max([_reach(c) for c in ob.children if c.type == 'LIGHT'] or [REACH])
            ok = near_seen(P, P, g)
            if lit:
                ok[ok] = _shared(lambda p: lit(p, g), P[ok].astype(float))
            if not ok.any():
                gone += [ob] + list(ob.children)
            elif not ok.all():                                           # only the lamps of it that light something in the picture
                me = bpy.data.meshes.new(ob.data.name)
                me.vertices.add(int(ok.sum()))
                me.vertices.foreach_set('co', _co(ob.data)[ok].ravel())
                ob.data = me
    if lit:
        gone += [ob for (ob, _, _), k in zip(single, _shared(lambda x: lit(x[1], x[2]), single)) if not k]
    n = len({o.name for o in gone})
    bpy.data.batch_remove(list({o.name: o for o in gone}.values()))
    for _ in range(3):                                                  # node groups, then the originals they copied, then their meshes
        bpy.data.batch_remove([g for g in bpy.data.node_groups if g.users == 0])
        used = {q.inputs['Object'].default_value.name for g in bpy.data.node_groups if g.type == 'GEOMETRY' for q in g.nodes
                if q.type == 'OBJECT_INFO' and q.inputs['Object'].default_value}
        shown = {o.name for o in _shown()}
        bpy.data.batch_remove([o for o in bpy.data.objects if o.name not in used and o.name not in shown])
        bpy.data.batch_remove([m for m in bpy.data.meshes if m.users == 0])
    return n


def lighten(cams, width, pitch=0.33, limit=2.0):
    """Put the light mesh on every roof whose rolls of tile stay under `limit` pixels all through the shot."""
    n = 0
    C, f = np.array([np.asarray(M)[:3, 3] for M, _ in cams]), width * max(l for _, l in cams) / 36.0
    for ob in _shown():
        if 'far' in ob:
            W = np.array(ob.bound_box, float) @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
            lo, hi = W.min(0), W.max(0)
            d = np.linalg.norm(np.maximum(np.maximum(lo - C, C - hi), 0), axis=1).min()
            if pitch * f < limit * d and d > 180.0:
                ob.data = ob['far']
                n += 1
            del ob['far']                                       # (or let go of it, so that strip() can drop it)
    return n


FIELD = {'FLOAT_VECTOR': ('vector', 3), 'FLOAT2': ('vector', 2), 'FLOAT': ('value', 1), 'INT': ('value', 1), 'BOOLEAN': ('value', 1), 'INT8': ('value', 1),
         'BYTE_COLOR': ('color_srgb', 4), 'FLOAT_COLOR': ('color', 4), 'QUATERNION': ('value', 4)}


BROAD = 20.0                                                                    # square metres: a face larger than this keeps its corners where they are


def _clustered(me, cell, only=None):
    """A copy of a mesh in which all that lies in one cell of a grid is drawn together into one point, without the faces that
    vanish by it and without doubles; walking men keep the poses of their stride.  None where little would be won.
    cell: the grid's width in metres, or one for every point (a large thing, of which one end is near and the other far: no seam
    opens between two widths, for the points are drawn together and the faces between them stay).  only: which faces are wanted at all."""
    n, m, l = len(me.vertices), len(me.polygons), len(me.loops)
    keys = list(me.shape_keys.key_blocks) if me.shape_keys else []
    P = np.empty(n * 3, np.float32)
    (keys[0].data if keys else me.vertices).foreach_get('co', P)
    P = P.reshape(-1, 3)
    cv, ls, lt = np.empty(l, np.int32), np.empty(m, np.int32), np.empty(m, np.int32)
    me.loops.foreach_get('vertex_index', cv)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    own = np.zeros(n, bool) if np.ndim(cell) == 0 else cell <= 0.0       # (0: these points stay by themselves, as they are)
    cell = np.minimum(np.where(own, 1.0, cell) if np.ndim(cell) else cell, 0.1 * float(np.ptp(P, 0).max()))        # (however far off, ten cells are left to the longest side)
    g = np.floor((P - P.min(0)).astype(np.float64) / (cell[:, None] if np.ndim(cell) else cell)).astype(np.int64)
    d = g.max(0) + 1
    key = (g[:, 0] * d[1] + g[:, 1]) * d[2] + g[:, 2]
    if np.ndim(cell):
        key += np.unique(cell, return_inverse=True)[1].ravel() * (int(key.max()) + 1)
    # faces of many sides keep all their points: a wall with an arch in it must not fold over itself.  And so do broad flat ones, which are few: the
    # emperor's way south of the palace is one slab half a mile long, a finger above the paving; its far corners, drawn together with their neighbours,
    # sank into it, and seen from the city gate the way that had been swept ended in the middle of the avenue
    area = np.empty(m, np.float32)
    me.polygons.foreach_get('area', area)
    big = (lt > 4) | (area > BROAD)
    if big.any():
        own[cv[np.repeat(big, lt)]] = True
    if own.any():
        key[own] = key.max() + 1 + np.arange(own.sum())
    _, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    c, face = inv.ravel()[cv], np.repeat(np.arange(m), lt)
    prev = np.arange(l) - 1
    prev[ls] = ls + lt - 1
    keep = c != c[prev]
    left = np.bincount(face[keep], minlength=m)
    ok = left >= 3
    q = np.nonzero((lt == 4) & (left == 4))[0]
    ok[q[(c[ls[q]] == c[ls[q] + 2]) | (c[ls[q] + 1] == c[ls[q] + 3])]] = False
    # of faces that have come to lie on one another the highest stays: the snow, not what it lies on
    x = (c.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
    s = np.concatenate([np.zeros(1, np.uint64), np.cumsum(np.where(keep, x ^ (x >> np.uint64(32)), np.uint64(0)))])
    i = np.nonzero(ok)[0]
    if not len(i):
        return None
    h, z = (s[ls + lt] - s[ls])[i], P[cv[ls[i]], 2] + P[cv[ls[i] + 1], 2] + P[cv[ls[i] + 2], 2]
    o = np.lexsort((-z, h))
    ok[:] = False
    ok[i[o[np.r_[True, h[o][1:] != h[o][:-1]]]]] = True
    if only is not None:
        ok &= only
        ok[i[0]] |= not ok.any()                    # (nothing of it wanted: one face, for a mesh without any is no mesh)
    if ok.sum() > (0.7 if only is None else 0.95) * m:
        return None
    ck = keep & ok[face]
    used = np.zeros(len(cnt), bool)
    used[c[ck]] = True
    mean = lambda A: np.stack([np.bincount(inv.ravel(), A[:, k], len(cnt)) for k in range(3)], 1)[used] / cnt[used, None]
    new = bpy.data.meshes.new(me.name)
    new.vertices.add(int(used.sum()))
    new.vertices.foreach_set('co', mean(P).astype(np.float32).ravel())
    new.loops.add(int(ck.sum()))
    new.loops.foreach_set('vertex_index', (np.cumsum(used) - 1)[c[ck]].astype(np.int32))
    new.polygons.add(int(ok.sum()))
    new.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(left[ok])[:-1]].astype(np.int32))
    for f, t in (('material_index', np.int32), ('use_smooth', bool)):
        a = np.empty(m, t)
        me.polygons.foreach_get(f, a)
        new.polygons.foreach_set(f, a[ok])
    for a in me.attributes:
        if a.name.startswith('.') or a.name in ('position', 'material_index', 'sharp_face') or a.data_type not in FIELD:
            continue
        sel = {'CORNER': ck, 'FACE': ok, 'POINT': first[used]}.get(a.domain)
        if sel is not None:
            f, k = FIELD[a.data_type]
            v = np.empty(len(a.data) * k, {'INT': np.int32, 'INT8': np.int32, 'BOOLEAN': bool}.get(a.data_type, np.float32))
            a.data.foreach_get(f, v)
            new.attributes.new(a.name, a.data_type, a.domain).data.foreach_set(f, v.reshape(-1, k)[sel].ravel())
    for t in me.materials:
        new.materials.append(t)
    new.update(calc_edges=True)
    poses = []
    for k in keys:
        co = np.empty(n * 3, np.float32)
        k.data.foreach_get('co', co)
        poses.append((k.name, mean(co.reshape(-1, 3)).astype(np.float32)))
    return new, poses


# what one looks through: drawn together it changes its colour (the doors' red lattice went, and left the lit paper and the gilding: a hall of brass)
TREES = r'cypress|ancient|juniper|pine|tree|twig|bough|hill'
PIERCED = TREES + r'|_(door|win|top)_\d+$'
# (people carry the lantern's silk among their materials, whether they hold one or not: for its sake every one of them, a mile off too, was
# kept to the last fold, a hundred thousand triangles each)
FIGURES = r'proto_(official|towns|eunuch|guard|bearer|walker)'


def sheets(cams, aspect, tree, tile=16.0):
    """{mesh: which of its faces may be seen} for the sheets that lie over the whole palace in one piece, some millions of triangles in every
    shot.  The drifts are looked for square by square; of the ground goes only what lies outside every view: a hole in it would show."""
    V, out = [_view(c, aspect) for c in cams], {}
    for ob in _shown():
        me = ob.data
        if ob.type != 'MESH' or not re.match(r'Snow_drifts|Ground_', ob.name) or me.users != 1 or len(me.polygons) < 20000 or _proto(ob):
            continue
        M, drift = np.array(ob.matrix_world), ob.name.startswith('Snow_drifts')
        P = _co(me) @ M[:3, :3].T + M[:3, 3]
        g = np.floor((P[:, :2] - P[:, :2].min(0)) / tile).astype(int) + 2                       # (two empty rows all round)
        W, H = g.max(0) + 3
        key = g[:, 1] * W + g[:, 0]
        order = np.argsort(key, kind='stable')
        u, at = np.unique(key[order], return_index=True)
        parts = np.split(order, at[1:])

        def one(k):
            r, q = np.random.default_rng(k), parts[k]
            p = P[q if len(q) <= 400 else r.choice(q, 400, replace=False)] + (0, 0, 0.1)
            for v in V:
                i = np.nonzero(_inside(p, *v, slack=1.06))[0]
                if not len(i):
                    continue
                if not drift or np.linalg.norm(p[i[0]] - v[1]) < 80.0:
                    return True
                o = Vector(v[1])
                for a in p[i if len(i) <= 14 else r.choice(i, 14, replace=False)]:
                    d = Vector(a) - o
                    if tree.ray_cast(o, d, 0.997 * d.length - 0.5)[0] is None:
                        return True
            return False
        S = np.zeros((H, W), bool)
        S.ravel()[u[np.array(_shared(one, range(len(parts))), bool)]] = True
        for _ in range(1 if drift else 2):                                                      # and the squares round these
            S = np.any([np.roll(S, (dj, di), (0, 1)) for dj in (-1, 0, 1) for di in (-1, 0, 1)], 0)
        cv, ls = np.empty(len(me.loops), np.int32), np.empty(len(me.polygons), np.int32)
        me.loops.foreach_get('vertex_index', cv)
        me.polygons.foreach_get('loop_start', ls)
        size = np.maximum.reduceat(P[cv, :2], ls) - np.minimum.reduceat(P[cv, :2], ls)
        out[me.name] = np.logical_or.reduceat(S.ravel()[key][cv], ls) | (size.max(1) > 0.5 * tile)      # (a large face may be seen though none of its corners is)
    return out


def coarsen(cams, width, px=0.4, least=1500, unseen=(), dim=2.5, wide=60.0, only={}):
    """Thin every mesh whose detail is smaller than `px` pixels wherever the shot shows it.  Trees are left as they are: their leaves
    would go; so are the carved doors.  unseen: the names of things that are in the scene for their shadow or their light alone, no camera
    looks at them: `dim` pixels will do for those.  A thing that stands still and is more than `wide` metres across is thinned place by
    place, each by its own distance: the snow drifts, the ground, long walls and roofs.  only: see sheets().  Returns (meshes thinned,
    millions of triangles before, after)."""
    f = width * max(l for _, l in cams) / 36.0
    C = np.array([np.asarray(M)[:3, 3] for M, _ in cams])
    D, G = {}, {}                                           # mesh -> the largest cell that can be allowed; or one for every point of it
    shown = set()                                           # the meshes a camera looks at

    def near(P, slack):
        d = np.inf
        for q in C:
            d = min(d, float(np.min(np.linalg.norm(P - q, axis=1) - slack)))
        return max(d, 0.0)

    def allow(me, cell):
        D[me.name] = min(D.get(me.name, np.inf), cell)
        if ob.name not in unseen:
            shown.add(me.name)
    for ob in _shown():
        if ob.type != 'MESH' or not len(ob.data.vertices):
            continue
        M, proto, me = np.array(ob.matrix_world), _proto(ob), ob.data
        if proto is None:
            W = np.array(ob.bound_box, float) @ M[:3, :3].T + M[:3, 3]
            lo, hi = W.min(0), W.max(0)
            d = np.linalg.norm(np.maximum(np.maximum(lo - C, C - hi), 0), axis=1).min() - (25.0 if _moves(ob) else 0.0)
            p_, k = dim if ob.name in unseen else px, max(np.linalg.norm(M[:3, :3], axis=0).max(), 1e-6)
            allow(me, p_ * max(d, 0.0) / f / k)
            if np.max((hi - lo)[:2]) > wide and len(me.polygons) > 8 * least and me.users == 1 and not me.shape_keys and not _moves(ob):
                P, dv = _co(me) @ M[:3, :3].T + M[:3, 3], np.full(len(me.vertices), np.inf)
                for q in C.astype(np.float32):
                    dv = np.minimum(dv, np.linalg.norm(P - q, axis=1))
                G[me.name] = p_ * dv / f / k
            continue
        s = np.ones(1)
        if 'scl' in me.attributes:
            q = np.empty(len(me.vertices) * 3, np.float32)
            me.attributes['scl'].data.foreach_get('vector', q)
            s = np.abs(q)
        size = float(s.max()) * float(np.linalg.norm(np.array(proto.bound_box, float), axis=1).max())
        d, k = near(_co(me) @ M[:3, :3].T + M[:3, 3], size), float(s.max())
        while proto is not None:                            # (copies made of copies stand no farther off than this)
            if proto.type == 'MESH':
                allow(proto.data, (dim if ob.name in unseen else px) * d / f / max(k, 1e-6))
            proto = _proto(proto)
            d = max(d - 30.0, 0.0)
    users = {}
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            users.setdefault(ob.data.name, []).append(ob)
    n, before, after = 0, 0, 0
    for nm, cell in D.items():
        me = bpy.data.meshes[nm]
        if len(me.polygons) < least or cell < 0.004 and nm not in G or re.search(TREES, nm, re.I):
            continue
        if nm in shown and (re.search(PIERCED, nm, re.I) or not re.match(FIGURES, nm) and any(_clear(t) for t in me.materials)):
            continue
        if nm in G:
            cell = np.where(G[nm] < 0.004, 0.0, 0.004 * 2 ** (np.floor(2 * np.log2(np.maximum(G[nm], 0.004) / 0.004)) / 2))
        else:
            cell = 0.004 * 2 ** (math.floor(2 * math.log2(cell / 0.004)) / 2)                # (in steps, so that men of one kind stay alike)
        got = _clustered(me, cell, only.get(nm))
        if got is None:
            continue
        new, poses = got
        n, before, after = n + 1, before + len(me.loops) - 2 * len(me.polygons), after + len(new.loops) - 2 * len(new.polygons)
        ad = me.shape_keys.animation_data if me.shape_keys else None
        act, slot, was = (ad.action, ad.action_slot, me.shape_keys) if ad else (None, None, None)
        for ob in users[nm]:
            ob.data = new
        for k, co in poses:
            kb = users[nm][0].shape_key_add(name=k, from_mix=False)
            kb.data.foreach_set('co', co.ravel())
            kb.value = was.key_blocks[k].value if was else 0.0
        if act:
            an = new.shape_keys.animation_data_create()
            an.action = act
            an.action_slot = slot
        bpy.data.meshes.remove(me)
    return n, before / 1e6, after / 1e6


def few_kinds(cams, far=90.0):
    """Of the three trees of a kind one will do for a shot that never comes near any of them: every copy is turned and sized its own way.
    (Their leaves cannot be thinned, and the originals weigh half a million points apiece.)  Returns how many originals were let go."""
    C, K = np.array([np.asarray(M)[:3, 3] for M, _ in cams]), {}
    for ob in _shown():
        proto = _proto(ob) if ob.type == 'MESH' else None
        kind = re.match(r'(proto_(?:cypress|juniper|ancient|pine)\w*?)_\d+$', proto.name) if proto else None
        if kind and len(ob.data.vertices):
            M = np.array(ob.matrix_world)
            P = _co(ob.data) @ M[:3, :3].T + M[:3, 3]
            d = min(float(np.min(np.linalg.norm(P - q, axis=1))) for q in C)
            K.setdefault(kind.group(1), []).append((d, ob, proto))
    n = 0
    for q in K.values():
        names = {p.name for _, _, p in q}
        if len(names) < 2 or min(d for d, _, _ in q) < far:
            continue
        one = min((p for _, _, p in q), key=lambda p: (len(p.data.vertices), p.name))
        group = next(m.node_group for _, ob, p in q if p == one for m in ob.modifiers if m.type == 'NODES' and m.node_group)
        for _, ob, p in q:
            for m in ob.modifiers:
                if m.type == 'NODES' and m.node_group and p != one:
                    m.node_group = group
        n += len(names) - 1
    return n


FLAT = r'^(Trodden|Prints|Churned|Beaten|Marks)_'                                 # what lies on the ground no higher than a hand: its shadow falls on itself
SMALL = r'^(Prints|Churned|Beaten|Marks|\w*Clods|\w*crumbs)(_|$)'                # clouds of copies of small, dull things


def sparse(cams, width, near_seen=None, px=0.8, least=200):
    """Take single copies out of the clouds of small things that lie about everywhere (boot prints, clods, ...): those outside the view all
    through the shot, those on ground that no ray of the camera reaches (near_seen: see seen()), and those smaller than `px` pixels.
    Nobody misses their shadows, which are as small.  Returns (copies there were, copies left)."""
    f = width * max(l for _, l in cams) / 36.0
    n0 = n1 = 0
    r = bpy.context.scene.render
    V = [_view(c, r.resolution_x / r.resolution_y) for c in cams]
    for ob in _shown():
        proto = _proto(ob) if ob.type == 'MESH' else None
        if proto is None or len(ob.data.vertices) < least or not re.search(SMALL, ob.name, re.I) or _moves(ob):
            continue
        me, M = ob.data, np.array(ob.matrix_world)
        P = _co(me) @ M[:3, :3].T + M[:3, 3]
        s = np.ones(len(P))
        if 'scl' in me.attributes:
            q = np.empty(len(P) * 3, np.float32)
            me.attributes['scl'].data.foreach_get('vector', q)
            s = np.abs(q.reshape(-1, 3)).max(1)
        B = np.array(proto.bound_box, float)
        g, h = s * np.linalg.norm(B[:, :2], axis=1).max(), s * np.ptp(B[:, 2])
        ok = np.zeros(len(P), bool)
        for R, t, tx, ty in V:
            q = (P - t) @ R
            d = -q[:, 2]
            far = np.maximum(np.linalg.norm(q, axis=1), 0.5)
            m = 1.5 + g + h
            on = (d > -m) & (np.abs(q[:, 0]) < tx * np.maximum(d, 0) * 1.03 + m) & (np.abs(q[:, 1]) < ty * np.maximum(d, 0) * 1.03 + m)
            tall = (2 * g * np.abs(t[2] - P[:, 2]) + h * np.hypot(q[:, 0], q[:, 2])) / far              # (how high it stands in the picture, seen as aslant as it is)
            ok |= on & ((np.minimum(2 * g, tall) * f / far > px) | (far < 12.0))
        if near_seen is not None:
            low = P[:, 2] < 1.0                                         # (the map is of the ground; what lies on a roof or a terrace is judged by its place in the view)
            ok &= near_seen(P, P, 4.0) | ~low
        n0, n1 = n0 + len(P), n1 + int(ok.sum())
        if ok.all():
            continue
        if not ok.any():
            ob.hide_render = True
            continue
        new = bpy.data.meshes.new(me.name)
        new.vertices.add(int(ok.sum()))
        new.vertices.foreach_set('co', _co(me)[ok].ravel())
        for a in me.attributes:
            if a.name == 'position' or a.domain != 'POINT' or a.data_type not in FIELD:
                continue
            fld, k = FIELD[a.data_type]
            v = np.empty(len(P) * k, {'INT': np.int32, 'INT8': np.int32, 'BOOLEAN': bool}.get(a.data_type, np.float32))
            a.data.foreach_get(fld, v)
            new.attributes.new(a.name, a.data_type, 'POINT').data.foreach_set(fld, v.reshape(-1, k)[ok].ravel())
        ob.data = new
    return n0, n1


def _fit(cams, az, el):
    t = time.time()
    r = bpy.context.scene.render
    bpy.context.view_layer.update()
    n0, v0 = len(bpy.data.objects), sum(len(m.vertices) for m in bpy.data.meshes)
    tree, asp = occluders(), r.resolution_x / r.resolution_y
    T, keep, near_seen, sight = seen(cams, moon(az, el), asp, tree=tree)
    keep &= sight | ~np.array([bool(re.match(FLAT, nm)) for nm in T.names]) | near_seen(T.lo, T.hi, 4.0)
    unseen = {nm for nm, k, s in zip(T.names, keep, sight) if k and not s}
    lit = Lit(tree, cams, asp) if WALLS else None
    width = min(r.resolution_x * r.resolution_percentage / 100, FINE)
    far = lighten(cams, width)
    if THIN:
        few_kinds(cams)                                     # (before strip(), which lets go of what nothing is copied from any more)
    strip(T, keep, near_seen, lit)
    c0, c1 = sparse(cams, width, near_seen) if THIN else (0, 0)
    n1, t0, t1 = coarsen(cams, width, unseen=unseen, only=sheets(cams, asp, tree) if WALLS else {}) if THIN else (0, 0, 0)
    lamps = sum(len(o.parent.data.vertices) if o.parent and o.parent.instance_type == 'VERTS' else 1 for o in bpy.data.objects if o.type == 'LIGHT')
    print(f'[cull] {n0} objects -> {len(bpy.data.objects)}, {v0 / 1e6:.1f} M vertices -> {sum(len(m.vertices) for m in bpy.data.meshes) / 1e6:.1f} M '
          f'({int(sight.sum())} in sight, {int(keep.sum() - sight.sum())} for their shadow or light, {far} roofs by their light mesh, {n1} meshes thinned from {t0:.1f} to {t1:.1f} M triangles; {c1} of {c0} small copies; {lamps} lamps) in {time.time() - t:.0f}s', flush=True)


def for_shot(name, step=12):
    """Strip the scene for one shot of the film."""
    from . import shots
    first, n = next((f, n) for (s, f, n) in shots.shot_frames() if s == name)
    _fit(camera_path(first, first + n - 1, step), *shots.sky_of(name)[:2])


def for_camera(az, el):
    """Strip the scene for the present camera and the moon at (az, el): a still."""
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    _fit([(np.array(sc.camera.matrix_world), sc.camera.data.lens)], az, el)
