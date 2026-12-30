"""Geometry core: fast mesh building, primitives, instancing.

All dimensions are metres. Blender axes: +X east, +Y north, +Z up.
"""
import math
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.geometry import tessellate_polygon

# ─────────────────────────────────────────────────────────────── collections
def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def proto_coll():
    """Hidden collection that holds instancing prototypes."""
    c = coll('_protos')
    c.hide_render = True
    c.hide_viewport = True
    return c


# ─────────────────────────────────────────────────────────────── transforms
def xform(V, M):
    """Apply a 4x4 (mathutils Matrix or ndarray) to (n,3) points."""
    if M is None:
        return V
    A = np.array(M, dtype=np.float64)
    return (V @ A[:3, :3].T + A[:3, 3]).astype(np.float32)


def T(x=0.0, y=0.0, z=0.0, rz=0.0, s=1.0):
    """Translation + rotation about Z (radians) + uniform scale."""
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, 'Z') @ Matrix.Scale(s, 4)


def quat_from_axes(xa, za):
    """Quaternion (w,x,y,z) arrays for frames with local X->xa and local Z->za (both (n,3))."""
    xa = xa / np.linalg.norm(xa, axis=1, keepdims=True)
    ya = np.cross(za, xa)
    ya /= np.linalg.norm(ya, axis=1, keepdims=True)
    za = np.cross(xa, ya)
    m00, m01, m02 = xa[:, 0], ya[:, 0], za[:, 0]
    m10, m11, m12 = xa[:, 1], ya[:, 1], za[:, 1]
    m20, m21, m22 = xa[:, 2], ya[:, 2], za[:, 2]
    tr = m00 + m11 + m22
    q = np.zeros((len(xa), 4))
    s = np.sqrt(np.maximum(tr + 1.0, 1e-12)) * 2
    c0 = tr > 0
    q[c0, 0] = 0.25 * s[c0]
    q[c0, 1] = (m21 - m12)[c0] / s[c0]
    q[c0, 2] = (m02 - m20)[c0] / s[c0]
    q[c0, 3] = (m10 - m01)[c0] / s[c0]
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12)) * 2
    q[c1, 0] = (m21 - m12)[c1] / s1[c1]
    q[c1, 1] = 0.25 * s1[c1]
    q[c1, 2] = (m01 + m10)[c1] / s1[c1]
    q[c1, 3] = (m02 + m20)[c1] / s1[c1]
    c2 = (~c0) & (~c1) & (m11 > m22)
    s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12)) * 2
    q[c2, 0] = (m02 - m20)[c2] / s2[c2]
    q[c2, 1] = (m01 + m10)[c2] / s2[c2]
    q[c2, 2] = 0.25 * s2[c2]
    q[c2, 3] = (m12 + m21)[c2] / s2[c2]
    c3 = (~c0) & (~c1) & (~c2)
    s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12)) * 2
    q[c3, 0] = (m10 - m01)[c3] / s3[c3]
    q[c3, 1] = (m02 + m20)[c3] / s3[c3]
    q[c3, 2] = (m12 + m21)[c3] / s3[c3]
    q[c3, 3] = 0.25 * s3[c3]
    return q


def quat_z(angles):
    a = np.asarray(angles, dtype=np.float64) * 0.5
    q = np.zeros((len(a), 4))
    q[:, 0] = np.cos(a)
    q[:, 3] = np.sin(a)
    return q


# ─────────────────────────────────────────────────────────────── mesh builder
class MB:
    """Accumulates polygons (any size) with per-loop UVs, material index and
    optional per-loop colour, then creates one Blender mesh quickly."""

    def __init__(self):
        self.V, self.L, self.S, self.UV, self.M, self.SM, self.C = [], [], [], [], [], [], []
        self.n = 0
        self.has_col = False
        self.dep = {}                                 # (which part: a number for each of its points) stored as the attribute 'dep', 1 for all others

    def add(self, V, F, UV=None, mat=0, smooth=False, col=None, M=None, uvscale=1.0, dep=None):
        V = np.asarray(V, dtype=np.float32).reshape(-1, 3)
        if M is not None:
            V = xform(V, M)
        if isinstance(F, np.ndarray) and F.ndim == 2:
            loops = F.astype(np.int32).ravel()
            sizes = np.full(len(F), F.shape[1], np.int32)
        else:
            sizes = np.fromiter((len(f) for f in F), np.int32, len(F))
            loops = np.fromiter((i for f in F for i in f), np.int32, int(sizes.sum()))
        if len(sizes) == 0:
            return
        if UV is None:
            UV = uv_box(V, loops, sizes) * uvscale
        UV = np.asarray(UV, dtype=np.float32).reshape(-1, 2)
        assert len(UV) == len(loops), (len(UV), len(loops))
        if dep is not None:
            assert len(dep) == len(V), (len(dep), len(V))
            self.dep[len(self.V)] = np.asarray(dep, np.float32)
        self.V.append(V)
        self.L.append(loops + self.n)
        self.S.append(sizes)
        self.UV.append(UV)
        self.M.append(np.full(len(sizes), mat, np.int32))
        self.SM.append(np.full(len(sizes), bool(smooth)))
        if col is not None:
            self.has_col = True
            c = np.asarray(col, dtype=np.float32)
            if c.ndim == 1:
                c = np.tile(c[:4] if len(c) == 4 else np.r_[c, 1.0], (len(loops), 1))
            self.C.append(c.reshape(len(loops), 4))
        else:
            self.C.append(None)
        self.n += len(V)

    def extend(self, other, M=None):
        for V, L, S, UV, Mi, SM, C in zip(other.V, other.L, other.S, other.UV, other.M, other.SM, other.C):
            base = min(L) if len(L) else 0
            # other's loops are already offset within other; re-offset to self
            pass
        # simple path: rebuild via arrays
        if other.n == 0:
            return
        V = np.concatenate(other.V)
        if M is not None:
            V = xform(V, M)
        L = np.concatenate(other.L) + self.n
        if other.dep:
            self.dep[len(self.V)] = other.depths()
        self.V.append(V)
        self.L.append(L)
        self.S.append(np.concatenate(other.S))
        self.UV.append(np.concatenate(other.UV))
        self.M.append(np.concatenate(other.M))
        self.SM.append(np.concatenate(other.SM))
        if other.has_col:
            self.has_col = True
            cs = [c if c is not None else np.ones((len(l), 4), np.float32) for c, l in zip(other.C, other.L)]
            self.C.append(np.concatenate(cs))
        else:
            self.C.append(None)
        self.n += len(V)

    def empty(self):
        return self.n == 0

    def depths(self):
        return np.concatenate([self.dep.get(i, np.ones(len(V), np.float32)) for i, V in enumerate(self.V)])

    def mesh(self, name):
        V = np.concatenate(self.V)
        L = np.concatenate(self.L)
        S = np.concatenate(self.S)
        UV = np.concatenate(self.UV)
        Mi = np.concatenate(self.M)
        SM = np.concatenate(self.SM)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set('co', V.ravel())
        me.loops.add(len(L))
        me.loops.foreach_set('vertex_index', L)
        starts = np.zeros(len(S), np.int32)
        starts[1:] = np.cumsum(S)[:-1]
        me.polygons.add(len(S))
        me.polygons.foreach_set('loop_start', starts)
        uvl = me.uv_layers.new(name='UVMap')
        uvl.data.foreach_set('uv', UV.ravel())
        me.polygons.foreach_set('material_index', Mi)
        me.polygons.foreach_set('use_smooth', SM)
        if self.has_col:
            cols = []
            for c, l in zip(self.C, self.L):
                cols.append(c if c is not None else np.ones((len(l), 4), np.float32))
            c = np.concatenate(cols)
            # (a byte a channel: as floats, the colours of the whole palace took well over a gigabyte)
            ca = me.color_attributes.new('Col', 'BYTE_COLOR' if c.min() >= 0.0 and c.max() <= 1.0 else 'FLOAT_COLOR', 'CORNER')
            ca.data.foreach_set('color', c.ravel())
        if self.dep:
            me.attributes.new('dep', 'FLOAT', 'POINT').data.foreach_set('value', self.depths())
        me.update(calc_edges=True)
        return me

    def obj(self, name, mats, collection, loc=(0, 0, 0)):
        if self.n == 0:
            return None
        me = self.mesh(name)
        for m in mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        ob.location = loc
        collection.objects.link(ob)
        return ob


def uv_box(V, loops, sizes):
    """Per-loop box-projected UVs in metres (dominant-axis projection per face)."""
    starts = np.zeros(len(sizes), np.int64)
    starts[1:] = np.cumsum(sizes)[:-1]
    P = V[loops]
    # face normal from first three loops (Newell would be safer; fine for our quads/tris)
    a = P[starts]
    b = P[starts + 1]
    c = P[starts + np.maximum(sizes - 1, 2)]
    n = np.abs(np.cross(b - a, c - a))
    ax = np.argmax(n, axis=1)
    axf = np.repeat(ax, sizes)
    uv = np.empty((len(loops), 2), np.float32)
    m0 = axf == 0
    m1 = axf == 1
    m2 = axf == 2
    uv[m0] = P[m0][:, [1, 2]]
    uv[m1] = P[m1][:, [0, 2]]
    uv[m2] = P[m2][:, [0, 1]]
    return uv


# ─────────────────────────────────────────────────────────────── primitives
_BOXF = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5)], np.int32)


def box(mb, c, s, mat=0, M=None, col=None, uvscale=1.0):
    """Axis-aligned box centred at c with full size s (then optional transform M)."""
    cx, cy, cz = c
    hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
    V = np.array([(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
                  (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz), (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz)], np.float32)
    if M is not None:
        V = xform(V, M)
    mb.add(V, _BOXF, mat=mat, col=col, uvscale=uvscale)


def boxz(mb, x0, y0, z0, x1, y1, z1, mat=0, M=None, col=None):
    box(mb, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), mat, M, col)


def cyl(mb, c, r, h, n=12, mat=0, r2=None, caps=True, M=None, smooth=True, col=None):
    """Vertical cylinder/frustum: base centre c=(x,y,z0), height h."""
    r2 = r if r2 is None else r2
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    x, y, z = c
    V = np.concatenate([np.c_[x + r * ca, y + r * sa, np.full(n, z)], np.c_[x + r2 * ca, y + r2 * sa, np.full(n, z + h)]]).astype(np.float32)
    if M is not None:
        V = xform(V, M)
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    circ = 2 * math.pi * max(r, r2)
    UV = []
    for i in range(n):
        u0, u1 = circ * i / n, circ * (i + 1) / n
        UV += [(u0, 0), (u1, 0), (u1, h), (u0, h)]
    mb.add(V, F, UV=UV, mat=mat, smooth=smooth, col=col)
    if caps:
        Vc = V
        mb.add(Vc, [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))], mat=mat, col=col)


def lathe(mb, prof, n=16, c=(0, 0, 0), mat=0, M=None, smooth=True, col=None, close_top=False):
    """Revolve profile [(r,z),...] (bottom->top) around Z at c."""
    prof = np.asarray(prof, np.float64)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    rings = []
    for r, z in prof:
        rings.append(np.c_[c[0] + r * ca, c[1] + r * sa, np.full(n, c[2] + z)])
    V = np.concatenate(rings).astype(np.float32)
    if M is not None:
        V = xform(V, M)
    F = []
    UV = []
    seg = np.r_[0, np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))]
    circ = 2 * math.pi * max(prof[:, 0].max(), 1e-3)
    for j in range(len(prof) - 1):
        for i in range(n):
            i1 = (i + 1) % n
            F.append((j * n + i, j * n + i1, (j + 1) * n + i1, (j + 1) * n + i))
            u0, u1 = circ * i / n, circ * (i + 1) / n
            UV += [(u0, seg[j]), (u1, seg[j]), (u1, seg[j + 1]), (u0, seg[j + 1])]
    mb.add(V, F, UV=UV, mat=mat, smooth=smooth, col=col)
    if close_top and prof[-1, 0] > 1e-4:
        k = len(prof) - 1
        mb.add(V, [tuple(range(k * n, k * n + n))], mat=mat, col=col)


def frames(path, up=(0, 0, 1)):
    """Tangent / side / up frames along a polyline (n,3)."""
    P = np.asarray(path, np.float64)
    Tn = np.zeros_like(P)
    Tn[1:-1] = P[2:] - P[:-2]
    Tn[0] = P[1] - P[0]
    Tn[-1] = P[-1] - P[-2]
    Tn /= np.maximum(np.linalg.norm(Tn, axis=1, keepdims=True), 1e-9)
    U = np.broadcast_to(np.asarray(up, np.float64), P.shape)
    S = np.cross(Tn, U)
    bad = np.linalg.norm(S, axis=1) < 1e-6
    if bad.any():
        S[bad] = np.cross(Tn[bad], np.array([1.0, 0, 0]))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    Up = np.cross(S, Tn)
    return Tn, S, Up


def sweep(mb, prof, path, up=(0, 0, 1), mat=0, closed=True, caps=False, smooth=False, col=None, M=None):
    """Sweep 2D profile [(side,up),...] along path. Profile is closed by default."""
    prof = np.asarray(prof, np.float64)
    P = np.asarray(path, np.float64)
    Tn, S, Up = frames(P, up)
    np_, nr = len(prof), len(P)
    V = (P[:, None, :] + S[:, None, :] * prof[None, :, 0:1] + Up[:, None, :] * prof[None, :, 1:2]).reshape(-1, 3)
    if M is not None:
        V = xform(V.astype(np.float32), M)
    plen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    pr = np.r_[prof, prof[:1]] if closed else prof
    ulen = np.r_[0, np.cumsum(np.hypot(np.diff(pr[:, 0]), np.diff(pr[:, 1])))]
    F, UV = [], []
    kmax = np_ if closed else np_ - 1
    for j in range(nr - 1):
        for k in range(kmax):
            k1 = (k + 1) % np_
            F.append((j * np_ + k, j * np_ + k1, (j + 1) * np_ + k1, (j + 1) * np_ + k))
            UV += [(ulen[k], plen[j]), (ulen[k + 1], plen[j]), (ulen[k + 1], plen[j + 1]), (ulen[k], plen[j + 1])]
    mb.add(V, F, UV=UV, mat=mat, smooth=smooth, col=col)
    if caps and closed:
        mb.add(V, [tuple(range(np_ - 1, -1, -1)), tuple(range((nr - 1) * np_, nr * np_))], mat=mat, col=col)


def tess(poly2d):
    """Triangulate a simple 2D polygon (list of (x,y)), returns triangles of indices."""
    pts = [Vector((p[0], p[1], 0.0)) for p in poly2d]
    return tessellate_polygon([pts])


def prism(mb, poly2d, z0, z1, mat=0, M=None, caps=True, col=None, sides=True):
    """Extrude a CCW 2D polygon from z0 to z1."""
    n = len(poly2d)
    P = np.asarray(poly2d, np.float64)
    V = np.concatenate([np.c_[P, np.full(n, z0)], np.c_[P, np.full(n, z1)]]).astype(np.float32)
    if M is not None:
        V = xform(V, M)
    if sides:
        F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        mb.add(V, F, mat=mat, col=col)
    if caps:
        tris = tess(poly2d)
        F = [(t[2], t[1], t[0]) for t in tris] + [(n + t[0], n + t[1], n + t[2]) for t in tris]
        mb.add(V, F, mat=mat, col=col)


def grid(mb, P, mat=0, UV=None, smooth=True, col=None, flip=False, vcol=None):
    """Quad grid from points P (nu,nv,3). UV optional (nu,nv,2); vcol optional per-vertex
    colours (nu,nv,4) for the mesh's Col attribute."""
    nu, nv = P.shape[0], P.shape[1]
    V = P.reshape(-1, 3)
    i = np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]
    i = i.ravel()
    F = np.stack([i, i + nv, i + nv + 1, i + 1], 1) if not flip else np.stack([i, i + 1, i + nv + 1, i + nv], 1)
    if UV is not None:
        uv = UV.reshape(-1, 2)[F.ravel()]
    else:
        uv = None
    if vcol is not None:
        col = np.asarray(vcol, np.float32).reshape(-1, 4)[F.ravel()]
    mb.add(V, F, UV=uv, mat=mat, smooth=smooth, col=col)


# ─────────────────────────────────────────────────────────────── instancing
def instancer_group(proto):
    """Geometry-nodes group instancing `proto` on points using 'rot' / 'scl' attributes."""
    gname = 'FC_Inst_' + proto.name
    ng = bpy.data.node_groups.get(gname)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(gname, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    gi = N.new('NodeGroupInput')
    go = N.new('NodeGroupOutput')
    oi = N.new('GeometryNodeObjectInfo')
    oi.transform_space = 'ORIGINAL'
    oi.inputs['As Instance'].default_value = True
    oi.inputs['Object'].default_value = proto
    iop = N.new('GeometryNodeInstanceOnPoints')
    rot = N.new('GeometryNodeInputNamedAttribute')
    rot.data_type = 'QUATERNION'
    rot.inputs['Name'].default_value = 'rot'
    scl = N.new('GeometryNodeInputNamedAttribute')
    scl.data_type = 'FLOAT_VECTOR'
    scl.inputs['Name'].default_value = 'scl'
    L = ng.links
    L.new(gi.outputs[0], iop.inputs['Points'])
    L.new(oi.outputs['Geometry'], iop.inputs['Instance'])
    L.new(rot.outputs['Attribute'], iop.inputs['Rotation'])
    L.new(scl.outputs['Attribute'], iop.inputs['Scale'])
    L.new(iop.outputs['Instances'], go.inputs[0])
    return ng


def instance(name, proto, P, Q=None, S=None, collection=None, attrs=None):
    """Create a point-cloud mesh object that instances `proto` at points P
    with quaternions Q (n,4 wxyz) and scales S (n,3 or n) via geometry nodes.
    attrs: optional {name: (n,) float array} stored as point attributes (readable
    in shaders through an INSTANCER attribute node)."""
    P = np.asarray(P, np.float32).reshape(-1, 3)
    n = len(P)
    if n == 0:
        return None
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set('co', P.ravel())
    if Q is None:
        Q = np.tile([1.0, 0, 0, 0], (n, 1))
    a = me.attributes.new('rot', 'QUATERNION', 'POINT')
    a.data.foreach_set('value', np.asarray(Q, np.float32).ravel())
    if S is None:
        S = np.ones((n, 3), np.float32)
    S = np.asarray(S, np.float32)
    if S.ndim == 1:
        S = np.repeat(S[:, None], 3, 1)
    b = me.attributes.new('scl', 'FLOAT_VECTOR', 'POINT')
    b.data.foreach_set('vector', S.ravel())
    for k, v in (attrs or {}).items():
        c = me.attributes.new(k, 'FLOAT', 'POINT')
        c.data.foreach_set('value', np.asarray(v, np.float32).ravel())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    mod = ob.modifiers.new('inst', 'NODES')
    mod.node_group = instancer_group(proto)
    return ob


def slim_meshes():
    """Last thing before saving: drop the texture coordinates and colours no material of a mesh reads, and the
    editor's selection flags.  Returns the megabytes given back."""
    seen = {}

    def uses(tree):
        if tree not in seen:
            s = seen[tree] = set()
            for n in tree.nodes:
                if n.type == 'GROUP' and n.node_tree:
                    s |= uses(n.node_tree)
                elif (n.type == 'TEX_COORD' and n.outputs['UV'].is_linked) or n.type in ('UVMAP', 'NORMAL_MAP', 'TANGENT') or \
                        (n.type == 'TEX_IMAGE' and not n.inputs['Vector'].is_linked):
                    s.add('UVMap')
                elif n.type == 'ATTRIBUTE':
                    s.add(n.attribute_name)
                elif n.type == 'VERTEX_COLOR':
                    s.add(n.layer_name or 'Col')
        return seen[tree]
    freed = 0
    for me in bpy.data.meshes:
        need = set()
        for m in me.materials:
            if m and m.node_tree:
                need |= uses(m.node_tree)
        for (nm, size) in (('UVMap', 8), ('Col', 4)):
            if nm in me.attributes and nm not in need and len(me.materials):
                freed += len(me.loops) * size
                me.attributes.remove(me.attributes[nm])
        for nm in ('.select_vert', '.select_edge', '.select_poly'):
            a = me.attributes.get(nm)
            if a:
                freed += len(a.data)
                me.attributes.remove(a)
    return freed / 1e6


def proto_from_mb(name, mb, mats):
    """Build a hidden prototype object from a mesh builder."""
    return mb.obj(name, mats, proto_coll())


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


RNG = np.random.default_rng(1644)


def rng(seed):
    return np.random.default_rng(seed)
