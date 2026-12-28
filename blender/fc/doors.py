"""隔扇: the lattice doors of the great hall as joiner's work, for the one porch the camera comes close to (shot 7).
A leaf is a frame of stiles and rails with gilt beads and copper plates, a pierced field of 三交六椀菱花 (one upright and two
slanting bars through every crossing, each crossing carved into a flower of six petals, round holes between the flowers),
carved boards below it - a dragon coiled in clouds on the 裙板, scrolls on the 絛環板 - and paper pasted on the inside.

  leaf(kind, w, h, turn)     the mesh of one leaf ('door', 'win' or 'top'): x 0..w, its foot at z 0, its front toward -y
  hang(name, places, C, M)   every leaf in its place, as copies of a few meshes; places: (kind, x0, x1, y, z0, z1, lit)
Per-corner colour: r = gilt, g = dirt in the hollows, b = paper.
"""
import math
import numpy as np
import bpy
from PIL import Image, ImageFilter
from . import core, dragon, mats, tex
from .core import MB, instance, rng

FRONT = 0.03                       # the lattice and the boards lie this far behind the face of the frame
DEEP = 0.05                        # the lattice is this deep, and the paper is pasted on its back
HOLE = 0.225                       # radius of the round holes, in sides of the lattice's triangles


# ---------------------------------------------------------------- the pierced field
def _crossing():
    """One crossing of the lattice for triangles of side 1, its upright along z: front points (x, z, relief in metres), gilt, faces; and the walls of
    the holes round it.  Six petals lie along the six arms of the bars and meet the neighbours' half way; between them the holes bite in."""
    D = 1 / math.sqrt(3)
    half = math.degrees(math.atan2(D / 2 - HOLE, 0.5))                         # (the bar at its narrowest, seen from the crossing)
    sec = np.radians([-30.0, -22.0, -14.0, -half, 0.0, half, 14.0, 22.0])
    A = np.concatenate([math.radians(90 + 60 * m) + sec for m in range(6)])
    dev = np.abs(np.tile(sec, 6))
    phi = math.radians(30) - dev
    q = HOLE ** 2 - (D * np.sin(phi)) ** 2
    R = np.where(dev > math.radians(half) - 1e-6, D * np.cos(phi) - np.sqrt(np.maximum(q, 0)), 0.5 / np.cos(dev))
    n = len(A)
    across = 1 - (dev / math.radians(30)) ** 2                                 # 1 on the ridge of a petal, 0 in the groove between two
    rings = [(np.full(n, 0.045), np.full(n, 0.0115), 1.0), (np.full(n, 0.082), np.full(n, 0.004), 1.0), (np.full(n, 0.108), np.full(n, -0.001), 0.0)]
    # (the boss is gilt, and a line along the ridge of every petal; the petals are red lacquer.  Gilt all over, the porch was a wall of brass)
    for t, k, g in ((0.3, 0.8, 0.75), (0.62, 1.0, 0.6), (0.86, 0.72, 0.15), (1.0, 0.36, 0.0)):
        rings.append((0.108 + (R - 0.108) * t, 0.0095 * k * across - 0.0015, g * (dev < 1e-6)))
    P, G = [(0.0, 0.0, 0.013)], [1.0]
    for r, h, g in rings:
        P += list(zip(r * np.cos(A), r * np.sin(A), h))
        G += list(np.broadcast_to(g, n))
    P, G = np.array(P), np.array(G)
    i = np.arange(n)
    j = (i + 1) % n
    F3 = np.stack([np.zeros(n, int), 1 + i, 1 + j], 1)
    F4 = np.concatenate([np.stack([1 + a * n + i, 1 + (a + 1) * n + i, 1 + (a + 1) * n + j, 1 + a * n + j], 1) for a in range(len(rings) - 1)])
    rim = 1 + (len(rings) - 1) * n
    on = dev > math.radians(half) - 1e-6
    w = np.nonzero(on & on[j])[0]                                              # steps of the outline that follow a hole
    w = w[(dev[w] + dev[j[w]]) > 2.05 * math.radians(half)]
    return P, G, F3, F4, rim + w, rim + j[w]


def lattice(mb, x0, x1, z0, z1, y, mat=0, side=0.165):
    """The field x0..x1, z0..z1 pierced through, its face at y (facing -y) and DEEP thick.  Triangles of about `side`, fitted to the field."""
    P, G, F3, F4, wa, wb = _crossing()
    k = max(2, int(round((x1 - x0) / (side * math.sqrt(3) / 2))))
    if k % 2:                                                                  # (an even number of spaces: both edges alike)
        k += 1 if (x1 - x0) / (k + 1) > 0.9 * side * math.sqrt(3) / 2 else -1
    n = max(1, int(round((z1 - z0) / side)))
    sx, sz = (x1 - x0) / k / (math.sqrt(3) / 2), (z1 - z0) / n
    N = np.array([(x0 + (x1 - x0) * i / k, z0 + sz * (j + 0.5 * (i % 2))) for i in range(k + 1) for j in range(n + (0 if i % 2 else 1))])
    m, c = len(N), len(P)
    V = np.empty((m, c, 3), np.float32)
    V[..., 0] = N[:, None, 0] + P[None, :, 0] * sx
    V[..., 1] = y - P[None, :, 2]
    V[..., 2] = N[:, None, 1] + P[None, :, 1] * sz
    off = (np.arange(m) * c)[:, None, None]
    dirt = np.clip(1.0 - (P[:, 2] + 0.0015) / 0.0085, 0.0, 1.0)
    C = np.stack([G, dirt, np.zeros(c), np.ones(c)], 1)
    for F in (F3, F4):
        mb.add(V.reshape(-1, 3), (F[None] + off).reshape(-1, F.shape[1]), UV=np.zeros((m * F.size, 2)), mat=mat, smooth=True, col=np.tile(C[F.ravel()], (m, 1)))
    a, b = V[:, wa], V[:, wb]
    W = np.stack([a, a, b, b], 2)                                              # (m, walls, 4 corners, xyz)
    W[:, :, 1:3, 1] = y + DEEP
    q = np.arange(m * len(wa) * 4).reshape(-1, 4)
    cw = np.tile(np.array([(0, 0.35, 0, 1), (0, 1, 0, 1), (0, 1, 0, 1), (0, 0.35, 0, 1)], np.float32), (len(q), 1))
    mb.add(W.reshape(-1, 3), q, UV=np.zeros((q.size, 2)), mat=mat, smooth=False, col=cw)
    V = np.array([(x0, y + DEEP, z0), (x1, y + DEEP, z0), (x1, y + DEEP, z1), (x0, y + DEEP, z1)])
    mb.add(V, [(0, 1, 2, 3)], UV=[(p[0], p[2]) for p in V], mat=mat, col=np.array([0, 0, 1, 1.0]))


# ---------------------------------------------------------------- the carved boards
_RELIEF = {}


def relief(kind, nx, nz, seed=0):
    """Height (0..1) and gilt (0..1) of a carved board on a grid of nz x nx, the first row at the top."""
    key = (kind, nx, nz, seed)
    if key in _RELIEF:
        return _RELIEF[key]
    S = 4
    pt = tex._Paint(nx * 2, nz * 2, S // 2, (0, 0, 0))
    U = nx / nz
    r = rng(400 + seed)
    G, D = dragon.GOLD, (0, 0, 0)
    low = tex._Paint(nx * 2, nz * 2, S // 2, (0, 0, 0))
    if kind == 'qun':                                                          # clouds over the whole board, and the dragon coiled on them
        for u, v, R, sd in ((0.12, 0.1, 0.062, 1), (U - 0.12, 0.1, 0.062, -1), (0.12, 0.9, 0.062, 1), (U - 0.12, 0.9, 0.062, -1), (U * 0.5, 0.055, 0.05, 1), (U * 0.5, 0.945, 0.05, -1),
                            (0.07, 0.36, 0.045, 1), (U - 0.07, 0.36, 0.045, -1), (0.07, 0.66, 0.045, 1), (U - 0.07, 0.66, 0.045, -1)):
            dragon.cloud(low, u, v, R, sd=sd, gold=G)
        cu, cv, R = U / 2, 0.5, min(U, 1.0) * 0.45
        turn = math.radians((96, 250)[seed % 2])
        a = np.linspace(turn, turn + math.radians(322), 36)
        rr = R * np.interp(np.linspace(0, 1, 36), [0, 0.35, 0.8, 1], [0.7, 0.74, 0.56, 0.3])
        h = np.array([math.cos(a[-1]), math.sin(a[-1])])
        dragon.draw(pt, np.stack([cu + rr * np.cos(a), cv + rr * np.sin(a)], 1), R * 0.15, seed=seed, up=h, head=1.12, legs=((0.24, 1, 0.2), (0.5, 1, 0.5), (0.62, -1, 0.4)))
        dragon.pearl(pt, cu - R * 0.16 * math.cos(turn - 1.68), cv + R * 0.02, R * 0.11)
    else:                                                                      # 絛環板: a flower between two scrolls of cloud
        for j in range(8):
            t = 2 * math.pi * j / 8
            pt.disc(U / 2 + 0.24 * math.cos(t), 0.5 + 0.24 * math.sin(t), 0.15, D, True)
            pt.disc(U / 2 + 0.24 * math.cos(t), 0.5 + 0.24 * math.sin(t), 0.12, G, True)
        pt.disc(U / 2, 0.5, 0.17, D, True)
        pt.disc(U / 2, 0.5, 0.14, dragon.PALE, True)
        for sx in (-1, 1):
            for q, R in ((0.2, 0.15), (0.36, 0.12)):
                dragon.cloud(low, U / 2 + sx * U * q, 0.5 + 0.1 * (-1) ** int(q > 0.3), R, sd=sx, gold=G)

    def heights(p, round_):
        """Rounded over: every stroke of the drawing swells from its outline, and the lines drawn on it are cut in."""
        c, g = p.to_np()
        lum = c.mean(-1) / 170.0
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), 'L')
        swell = np.zeros(g.shape)
        for i in range(round_):
            swell += np.asarray(im, float) / 255.0 / round_
            im = im.filter(ImageFilter.MinFilter(5))
        swell = np.sqrt(np.clip(swell, 0, 1))
        cut = np.asarray(Image.fromarray(np.clip(lum * 255, 0, 255).astype(np.uint8), 'L').filter(ImageFilter.GaussianBlur(1.6)), float) / 255.0
        return (g > 60) * (0.25 + 0.75 * swell) * (0.45 + 0.55 * np.clip(cut, 0, 1)), g / 255.0
    h, g = heights(pt, 9 if kind == 'qun' else 7)
    hl, gl = heights(low, 7)
    near = np.asarray(Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8), 'L').filter(ImageFilter.MaxFilter(7)), float) / 255.0
    hl, gl = hl * (1 - near), gl * (1 - near)                                  # (the clouds stop short of the dragon: a dark line round him)
    H, Gd = np.maximum(h, 0.5 * hl), np.maximum(g, gl)
    H, Gd = (np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), 'L').resize((nx, nz), Image.BOX), float) / 255.0 for a in (H, Gd))
    _RELIEF[key] = H, Gd
    return H, Gd


def board(mb, kind, x0, x1, z0, z1, y, mat, seed, turn, step=0.0085, high=0.024):
    """A carved board standing in x0..x1, z0..z1, its ground at y; turn: mirrored, as the leaves of a pair are."""
    nx, nz = max(8, int((x1 - x0) / step)), max(6, int((z1 - z0) / step))
    H, G = relief(kind, nx, nz, seed)
    if turn:
        H, G = H[:, ::-1], G[:, ::-1]
    X, Z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z1, z0, nz))
    ed = np.minimum.reduce([X - x0, x1 - X, Z - z0, z1 - Z])                   # a flat margin with a gilt line round it
    line = np.exp(-((ed - 0.03) / 0.006) ** 2)
    H, G = np.where(ed < 0.045, 0.0, H), np.where(ed < 0.045, 0.0, G)
    P = np.stack([X, y - high * H - 0.004 * line, Z], -1)
    blur = np.asarray(Image.fromarray((np.clip(H, 0, 1) * 255).astype(np.uint8), 'L').filter(ImageFilter.GaussianBlur(3)), float) / 255.0
    dirt = np.clip((blur - H) * 2.6 + 0.12 * (H < 0.05), 0, 1)
    vc = np.stack([np.clip(np.maximum(G * (H > 0.12), line), 0, 1), dirt, np.zeros_like(H), np.ones_like(H)], -1)
    core.grid(mb, P, mat, smooth=True, vcol=vc, UV=np.zeros((*X.shape, 2)))


# ---------------------------------------------------------------- the frame
def member(mb, x0, x1, z0, z1, mat, depth=0.1, c=0.011, gilt=(0, 0, 0, 0)):
    """A stile or rail with its arrises planed off; gilt: which of the bevels (left, right, foot, head) carry the gold bead."""
    A = np.array([(x0, c, z0), (x1, c, z0), (x1, c, z1), (x0, c, z1)], float)                                       # outer edge of the bevel
    B = np.array([(x0 + c, 0, z0 + c), (x1 - c, 0, z0 + c), (x1 - c, 0, z1 - c), (x0 + c, 0, z1 - c)], float)
    K = A + (0, depth - c, 0)
    red, gold = np.array([0, 0.1, 0, 1.0]), np.array([1.0, 0.15, 0, 1.0])
    mb.add(B, [(0, 1, 2, 3)], UV=np.zeros((4, 2)), mat=mat, col=red)
    for i, side in enumerate((2, 1, 3, 0)):                                    # (foot, right, head, left)
        j = (i + 1) % 4
        mb.add(np.array([A[i], A[j], B[j], B[i]]), [(0, 1, 2, 3)], UV=np.zeros((4, 2)), mat=mat, col=gold if gilt[side] else red)
        mb.add(np.array([K[i], K[j], A[j], A[i]]), [(0, 1, 2, 3)], UV=np.zeros((4, 2)), mat=mat, col=np.array([0, 0.7, 0, 1.0]))


def plate(mb, x0, x1, z0, z1, mat):
    """看葉: a gilt copper plate nailed over a joint, chased with a line."""
    for d, t in ((0.0, 0.004), (0.009, 0.0065)):
        V = np.array([(x0 + d, -t, z0 + d), (x1 - d, -t, z0 + d), (x1 - d, -t, z1 - d), (x0 + d, -t, z1 - d)], float)
        K = V + (0, t, 0)
        mb.add(V, [(0, 1, 2, 3)], UV=np.zeros((4, 2)), mat=mat, col=np.array([1.0, 0.0 if d else 0.5, 0, 1]))
        for i in range(4):
            j = (i + 1) % 4
            mb.add(np.array([K[i], K[j], V[j], V[i]]), [(0, 1, 2, 3)], UV=np.zeros((4, 2)), mat=mat, col=np.array([1.0, 0.2, 0, 1]))


ZONES = {'door': (('rail', 0.03), ('lat', 0.55), ('rail', 0.021), ('tao', 0.052), ('rail', 0.021), ('qun', 0.215), ('rail', 0.021), ('tao', 0.046), ('rail', 0.044)),
         'win': (('rail', 0.045), ('lat', 0.70), ('rail', 0.035), ('tao', 0.17), ('rail', 0.05)),
         'top': (('rail', 0.07), ('lat', 0.86), ('rail', 0.07))}


def leaf(kind, w, h, seed=0, turn=False, mat=0):
    """One leaf as a mesh builder.  seed: which way the dragon coils; turn: its mirror image."""
    mb = MB()
    fw = min(0.09, 0.085 * w)
    z = h
    tot = sum(q for _, q in ZONES[kind])
    joints = []
    for what, q in ZONES[kind]:
        z1, z = z, z - q / tot * h
        z0 = max(z, 0.0)
        a, b = fw, w - fw
        if what == 'rail':
            member(mb, a - 0.012, b + 0.012, z0, z1, mat, gilt=(0, 0, z0 > 0.01, z1 < h - 0.01))
            joints.append((z0, z1))
        elif what == 'lat':
            lattice(mb, a - 0.004, b + 0.004, z0 - 0.004, z1 + 0.004, FRONT, mat)
        else:
            board(mb, what, a, b, z0, z1, FRONT + 0.012, mat, seed, turn, high=0.027 if what == 'qun' else 0.017)
    member(mb, 0.004, fw, 0.0, h, mat, depth=0.11, gilt=(0, 1, 0, 0))
    member(mb, w - fw, w - 0.004, 0.0, h, mat, depth=0.11, gilt=(1, 0, 0, 0))
    if kind != 'top':
        for z0, z1 in joints[1:-1] if kind == 'door' else joints[1:2]:
            for x in (0.014, w - fw + 0.01):
                plate(mb, x, x + fw - 0.024, z0 - 0.13, z1 + 0.13, mat)
    return mb


def hang(name, places, C, M):
    """Every leaf in its place.  places: (kind, x0, x1, y, z0, z1, lit) in the hall's own measure, y the plane of the leaves' faces, lit: how much lamplight
    from within falls on the paper; M: the hall's placing."""
    protos = core.proto_coll()
    made, want = {}, {}
    r = rng(sum(map(ord, name)))
    for i, (kind, x0, x1, y, z0, z1, lit) in enumerate(places):
        w, h = x1 - x0, z1 - z0
        key = (kind, round(w, 2), round(h, 2), i // 2 % 2 if kind == 'door' else 0, bool(i % 2) and kind == 'door')
        if key not in made:
            me = leaf(kind, w, h, key[3], key[4]).mesh(f'{name}_{kind}_{len(made)}')
            me.materials.append(mats.mat('geshan'))
            ob = bpy.data.objects.new(me.name, me)
            protos.objects.link(ob)
            made[key] = ob
        # no leaf hangs quite true: a finger's breadth in or out, a hair turned on its pins
        want.setdefault(key, []).append((x0, y + r.uniform(-0.006, 0.006), z0, math.radians(r.normal(0, 0.45)), lit, r.random()))
    print(f'[doors] {len(places)} leaves from {len(made)} patterns, {sum(len(o.data.loops) - 2 * len(o.data.polygons) for o in made.values()) / 1e6:.1f} million triangles')
    out = []
    rz = math.atan2(M[1][0], M[0][0])
    for i, (key, L) in enumerate(want.items()):
        L = np.array(L)
        out.append(instance(f'{name}_{i}', made[key], core.xform(L[:, :3], M), core.quat_z(L[:, 3] + rz), None, C, attrs={'lit': L[:, 4], 'leaf': L[:, 5]}))
    return out
