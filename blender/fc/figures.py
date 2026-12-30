"""The people themselves: heads, hands, hats, belts and boots put on the draped robes of fc.cloth.

Dress follows 《酌中志》 卷十九 (內臣佩服紀略) and 卷二十 (the festivals of the year), written by a eunuch of the
Chongzhen court.  From the eleventh month officials wear 暖耳: a hoop of black silk round the hat with marten
over the ears.  (The whole fur hat cover, 帽套 or 雲字披肩, is left out: from behind it is taken for hair.)
Ordinary eunuchs wear a dark blue 貼裏 without badge and the 平巾, a black gauze cap with no back crown and a
strip of gauze "over a foot long" hanging behind; they may not wear fur, only a small tight neck wrap of felt
(圍脖); and "in rain or snow they tie the robe up with a flat woven band, eight or nine inches clear of the
ground".  Those who attend the emperor wear red with a badge - on the fifteenth of the first month a badge of
lanterns (燈景補子) - and the tall 官帽.

Local frame of a figure: front -y, up +z, standing at the origin; its left hand is at +x."""
import math
import numpy as np
from mathutils import Matrix, Vector
from .core import MB, lathe, sweep, box, cyl, grid, proto_coll, rng
from . import mats, cloth

S_ROBE, S_SKIN, S_HAT, S_GOLD, S_WOOD, S_LAN, S_BUZI, S_CLOAK, S_LIN, S_SASH, S_FUR, S_GAUZE, S_BAND, S_HEMP, S_FIT = range(15)      # (S_FIT: gilt fittings, of those whose own gold is plates)
FRONT_UV, BACK_UV = 50.0, 60.0                          # robes carry their pattern coordinates as UVs, x shifted by these
EYE = 1.612                                             # height at which the face is painted (m_skin)


def slots(robe='robe', gold='gold'):
    from . import people                                    # (registers the cloth and skin materials)
    assert people
    return [mats.mat(robe), mats.mat('skin'), mats.mat('hat_black'), mats.mat(gold), mats.mat('wood_dark'), mats.mat('lantern_silk'),
            mats.mat('buzi'), mats.mat('cloak'), mats.mat('linen'), mats.mat('sash'), mats.mat('fur'), mats.mat('hat_gauze'), mats.mat('band'), mats.mat('hemp')]


def _M(R, t, s=1.0):
    M = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = float(R[i][j]) * s
        M[i][3] = float(t[i])
    return M


TURN = [0.0]                                            # how far heads are turned on their necks, radians to the man's left (see turned)


def _skull(J, up=0.0, s=1.0):
    """Where the head sits on a posed body, and how it is held."""
    c, q = math.cos(TURN[0]), math.sin(TURN[0])
    return _M(np.array([[c, -q, 0.0], [q, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(J['Rh'], float), np.asarray(J['head'], float) + (0.0, 0.0, up), s)


def turned(ob, a):
    """The points of the figure ob, one of these prototypes, with the head turned by a and all the rest as it was: (n, 3)."""
    global _PROTOS
    kind, *args = next(k for k, o in _PROTOS.items() if o is ob)
    kept, _PROTOS, TURN[0] = _PROTOS, {}, a
    try:
        return {'off': official, 'guard': guard, 'boy': boy, 'eun': eunuch, 'town': townsman, 'father': father}[kind](*args)
    finally:
        _PROTOS, TURN[0] = kept, 0.0


def _frame(u, up):
    """Rotation whose z axis is u and whose x axis lies toward `up`."""
    u = cloth._unit(u)
    x = np.asarray(up, float) - u * float(np.dot(up, u))
    x = cloth._unit(x)
    return np.stack([x, np.cross(u, x), u], 1)


class Fig:
    """A mesh under construction that remembers, for every vertex, where it was on the unposed figure
    (attribute 'rest': faces are painted and armour plates laid out in that frame)."""

    def __init__(self):
        self.mb = MB()
        self.rest = []
        self.n = 0

    def mark(self, rest=(0.0, 0.0, 0.0)):
        """Give everything added since the last mark its rest position: one point, or an array."""
        k = self.mb.n - self.n
        if k:
            a = np.asarray(rest, np.float32)
            self.rest.append(np.tile(a, (k, 1)) if a.ndim == 1 else a)
            assert len(self.rest[-1]) == k
        self.n = self.mb.n

    def obj(self, name, ms):
        self.mark()
        if TURN[0]:                                     # (only the points are wanted)
            return self.co()
        ob = self.mb.obj(name, ms, proto_coll())
        a = ob.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', np.concatenate(self.rest).astype(np.float32).ravel())
        return ob

    def co(self):
        return np.concatenate(self.mb.V)


# ─────────────────────────────────────────────────────────── heads and hands
def _g(x, z, x0, z0, sx, sz):
    return np.exp(-((x - x0) / sx) ** 2 - ((z - z0) / sz) ** 2)


def head(f, M, seed=0, gaunt=0.0, jowl=0.0):
    """A modelled head, eyes at the local origin's height, front -y: brow, sockets, nose, lips, chin, ears.
    gaunt hollows the cheeks (old men), jowl fills out the jaw (stout ones)."""
    r = rng(5000 + seed)
    nz, na = 40, 56
    t = np.linspace(-1, 1, nz)
    z = -0.0015 + 0.1165 * np.sin(t * math.pi / 2 * 0.98) / math.sin(math.pi / 2 * 0.98)
    kz = [-0.118, -0.11, -0.098, -0.08, -0.055, -0.03, 0.0, 0.04, 0.075, 0.1, 0.115]
    w = np.interp(z, kz, [0.0, 0.03, 0.044, 0.0565, 0.0665, 0.0725, 0.0745, 0.0735, 0.064, 0.042, 0.0]) * (1 + 0.1 * jowl * np.clip(-z / 0.08, 0, 1))
    fr = np.interp(z, kz, [-0.045, -0.071, -0.081, -0.086, -0.0885, -0.0905, -0.0935, -0.092, -0.076, -0.046, 0.0])
    bk = np.interp(z, kz, [-0.03, -0.012, 0.01, 0.036, 0.062, 0.085, 0.098, 0.1, 0.087, 0.056, 0.0])
    u = np.linspace(-1, 1, na, endpoint=False)
    th = -math.pi / 2 + math.pi * (0.55 * u + 0.45 * u ** 3)
    c, s = np.cos(th), np.sin(th)
    X = w[:, None] * np.sign(c) * np.abs(c) ** (2 / 2.25)
    mid, half = (fr + bk) / 2, (bk - fr) / 2
    Y = mid[:, None] + half[:, None] * np.sign(s) * np.abs(s) ** (2 / 2.15)
    Z = np.repeat(z[:, None], na, 1)
    nose = r.uniform(0.85, 1.2)
    ax = np.abs(X)
    d = (-0.007 * nose * _g(X, Z, 0, 0.004, 0.0085, 0.018) - 0.0175 * nose * _g(X, Z, 0, -0.022, 0.0098, 0.0165) - 0.008 * nose * _g(X, Z, 0, -0.0305, 0.0092, 0.0085)
         - 0.0065 * _g(ax, Z, 0.0128, -0.032, 0.0062, 0.0065) + 0.0075 * _g(ax, Z, 0.031, 0.001, 0.0165, 0.0105) - 0.0035 * _g(ax, Z, 0.031, -0.001, 0.0125, 0.0055)
         - 0.0045 * _g(ax, Z, 0.027, 0.0185, 0.021, 0.0075) - 0.0055 * _g(ax, Z, 0.046, -0.021, 0.019, 0.017) + 0.008 * gaunt * _g(ax, Z, 0.045, -0.052, 0.016, 0.02)
         - 0.0062 * _g(X, Z, 0, -0.0525, 0.0215, 0.0056) - 0.0056 * _g(X, Z, 0, -0.0645, 0.018, 0.0056) + 0.0028 * _g(X, Z, 0, -0.0585, 0.021, 0.0022)
         + 0.0035 * _g(X, Z, 0, -0.0775, 0.018, 0.0062) - 0.0085 * _g(X, Z, 0, -0.094, 0.0185, 0.0145) + 0.002 * _g(ax, Z, 0.027, -0.044, 0.006, 0.017))
    Y = Y + d * (s < 0.25) * np.clip((0.25 - s) / 0.4, 0, 1)
    P = np.stack([X, Y, Z], -1)
    P = np.concatenate([P, P[:, :1]], 1)
    grid(f.mb, P, mat=S_SKIN, smooth=True, flip=True)
    V = [P.reshape(-1, 3)]
    for sx in (-1, 1):                                       # ears
        e = MB()
        lathe(e, [(math.sin(q), -math.cos(q)) for q in np.linspace(0, math.pi, 7)], n=10,
              M=Matrix.Translation((sx * 0.076, 0.012, -0.012)) @ Matrix.Rotation(sx * 0.35, 4, 'Z') @ Matrix.Diagonal((0.0085, 0.019, 0.032, 1.0)))
        f.mb.extend(e)
        f.mb.M[-1][:] = S_SKIN
        V.append(np.concatenate(e.V))
    lo = np.concatenate(V)
    # move the parts just added into place
    A = np.array(M)
    for k in (-1, -2, -3):
        f.mb.V[k] = (f.mb.V[k] @ A[:3, :3].T + A[:3, 3]).astype(np.float32)
    f.mark(lo + (0.0, 0.0, EYE))


BLACK_HAIR, GREY = (0.0, 0.05, 1.66), None


def beard(f, M, kind=1, seed=0, white=False):
    """Whiskers as thin tapering locks.  1: moustache and a chin tuft; 2: the long five-lock beard of a senior
    official; 3: moustache only."""
    r = rng(5200 + seed)
    mat = S_LIN if white else S_SKIN
    L = []
    for sx in (-1, 1):
        L.append(([(sx * 0.004, -0.108, -0.045), (sx * 0.018, -0.106, -0.049), (sx * 0.031, -0.098, -0.06), (sx * 0.036, -0.094, -0.078 - 0.02 * (kind == 2))], 0.006))
    if kind in (1, 2):
        n, ln = (5, 0.055) if kind == 1 else (9, 0.15)
        for i in range(n):
            x = 0.022 * (2 * i / (n - 1) - 1)
            q = ln * (1 - 0.35 * abs(x) / 0.022) * r.uniform(0.85, 1.15)
            y = -0.095 + 0.25 * abs(x)
            L.append(([(x * 0.8, y, -0.088), (x * 1.1, y - 0.012, -0.11), (x * 1.0 + r.normal(0, 0.003), y - 0.012, -0.11 - q * 0.55),
                       (x * 0.6 + r.normal(0, 0.006), y - 0.004 + r.normal(0, 0.004), -0.11 - q)], 0.008))
    if kind == 2:
        for sx in (-1, 1):
            q = 0.12 * r.uniform(0.9, 1.1)
            L.append(([(sx * 0.066, -0.03, -0.045), (sx * 0.067, -0.045, -0.08), (sx * 0.055, -0.06, -0.08 - q * 0.6), (sx * 0.045, -0.062, -0.08 - q)], 0.008))
    for P, w in L:
        P = cloth_curve(P, 9)
        k = np.linspace(0, 1, 9)
        ww = w * (1 - k ** 1.5 * 0.92)
        T = np.gradient(P, axis=0)
        S = np.cross(T, np.array([0.0, -1.0, 0.3]))
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        G = np.stack([P - S * ww[:, None], P + np.array([0, -0.004, 0]) * (1 - k)[:, None], P + S * ww[:, None]], 1)
        A = np.array(M)
        grid(f.mb, G @ A[:3, :3].T + A[:3, 3], mat=mat, smooth=True)
    f.mark((0.0, 0.05, 1.66))


def cloth_curve(P, n):
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, len(P) - 1 - 1e-9, n)
    i = t.astype(int)
    f = (t - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def _add(mb, V, F, mat, M=None, smooth=True):
    V = np.asarray(V, float)
    if M is not None:
        A = np.array(M)
        V = V @ A[:3, :3].T + A[:3, 3]
    mb.add(V, F, mat=mat, smooth=smooth)


def hand(f, wrist, u, thumb, kind='grip', side=1.0):
    """A hand at `wrist`, fingers along u, the thumb toward `thumb`.  kind: point, open, grip or mitt (a
    loose half-closed hand).  side +1 for a left hand, -1 for a right."""
    R = _frame(u, thumb)                                     # x: thumb side, z: fingers, y: back or palm
    pal = side                                               # which way along y the palm faces
    M = _M(R, wrist)
    V, F = cloth._capsule((0.0, 0.0, 0.028), (0.002, 0.0, 0.062), 0.03, 0.034, n=10, m=3)
    V = V * np.array([1.12, 0.52, 1.0])
    _add(f.mb, V, F, S_SKIN, M)
    curl = {'point': (0.05, 1.35, 1.4, 1.45), 'open': (0.12, 0.16, 0.22, 0.3), 'grip': (1.25, 1.3, 1.3, 1.35), 'mitt': (0.5, 0.6, 0.65, 0.75)}[kind]
    for i, (x, ln) in enumerate(((0.026, 0.066), (0.009, 0.074), (-0.009, 0.07), (-0.026, 0.056))):
        p = np.array([x, 0.0, 0.09])
        a = 0.0
        for seg, k in ((0.45, 0.6), (0.32, 1.0), (0.23, 0.7)):
            a += curl[i] * k
            q = p + ln * seg * np.array([0.0, pal * math.sin(a), math.cos(a)])
            V, F = cloth._capsule(p, q, 0.0088, 0.0078, n=7, m=2)
            _add(f.mb, V, F, S_SKIN, M)
            p = q
    p = np.array([0.03, pal * 0.008, 0.03])
    for dx, dz, dy in ((0.02, 0.026, 0.012), (0.006 if kind in ('grip', 'point') else 0.014, 0.026, 0.02 if kind in ('grip', 'point') else 0.006)):
        q = p + np.array([dx, pal * dy, dz])
        V, F = cloth._capsule(p, q, 0.0105, 0.009, n=7, m=2)
        _add(f.mb, V, F, S_SKIN, M)
        p = q
    f.mark((9.0, 9.0, 9.0))


# ─────────────────────────────────────────────────────────── hats, collars, belts, boots
def _shell(mb, secs, mat, M, n=28, square=2.3, cap=(True, True)):
    """Skin over horizontal sections (z, half-width, y front, y back)."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    cx, sy = np.sign(c) * np.abs(c) ** (2 / square), np.sign(s) * np.abs(s) ** (2 / square)
    R = [np.stack([w * cx, (y0 + y1) / 2 + (y1 - y0) / 2 * sy, np.full(n, z)], 1) for (z, w, y0, y1) in secs]
    V = np.concatenate([R[0].mean(0)[None]] + R + [R[-1].mean(0)[None]])
    F = cloth._tube_faces(n, len(R))
    if not cap[0]:
        F = F[n:]
    if not cap[1]:
        F = F[:-n]
    _add(mb, V, F, mat, M)


def wusha(f, M, fur=0, wings=True):
    """烏紗帽: black gauze on a woven frame - a low round front, the tall back crown (後山), and two paddle-shaped
    wings a hand long.  fur: with the 暖耳, a silk hoop with marten flaps over the ears."""
    mb = f.mb
    _shell(mb, [(0.036, 0.0795, -0.1, 0.104), (0.06, 0.0835, -0.104, 0.108), (0.083, 0.083, -0.1, 0.108), (0.1, 0.077, -0.086, 0.106), (0.111, 0.062, -0.06, 0.1), (0.115, 0.03, -0.02, 0.08)],
           S_HAT, M)
    _shell(mb, [(0.09, 0.07, -0.022, 0.106), (0.13, 0.0725, -0.024, 0.11), (0.165, 0.071, -0.02, 0.108), (0.19, 0.063, -0.008, 0.1), (0.204, 0.045, 0.01, 0.086), (0.209, 0.02, 0.028, 0.068)],
           S_HAT, M)
    if wings:
        for sx in (-1, 1):
            W = M @ Matrix.Translation((sx * 0.062, 0.106, 0.128)) @ Matrix.Rotation(-sx * 0.1, 4, 'Y') @ Matrix.Rotation(sx * 0.16, 4, 'Z')
            x = np.r_[-0.3, -0.15, np.linspace(0, 1, 15)]              # (from inside the crown: begun at its own root, a wing stood in the air a thumb's length off the hat)
            hw = np.interp(x, [0, 0.12, 0.3, 0.6, 0.82, 0.94, 1.0], [0.0045, 0.012, 0.022, 0.029, 0.027, 0.017, 0.003])
            top = np.stack([sx * 0.172 * x, 0.012 * np.sin(math.pi * x), hw], 1)
            bot = top * np.array([1, 1, -1])
            for off in (-0.0025, 0.0025):
                G = np.stack([top + (0, off, 0), (top + bot) / 2 + (0, off * 2.2, 0), bot + (0, off, 0)], 1)
                A = np.array(W)
                grid(mb, G @ A[:3, :3].T + A[:3, 3], mat=S_HAT, smooth=True, flip=(off > 0) == (sx > 0))
    f.mark((0.0, 0.0, 2.0))
    if fur:
        _shell(mb, [(0.03, 0.084, -0.106, 0.11), (0.033, 0.0875, -0.109, 0.113), (0.09, 0.0875, -0.106, 0.113), (0.094, 0.084, -0.1, 0.11)], S_HAT, M, cap=(False, False))
        _flaps(mb, M, -0.078, 0.05)
    f.mark((0.0, 0.0, 2.0))


def _hairs(mb, P, n, ln, seed=0, lay=0.62, w=0.0016, mat=S_FUR):
    """Guard hairs standing off a surface given as a grid of points (its outside to the right of rows x columns):
    they break the outline, which is what makes fur read as fur."""
    r = rng(5600 + seed)
    i, j = r.integers(0, P.shape[0] - 1, n), r.integers(0, P.shape[1] - 1, n)
    a, b = r.random(n)[:, None], r.random(n)[:, None]
    p00, p10, p01, p11 = P[i, j], P[i + 1, j], P[i, j + 1], P[i + 1, j + 1]
    B = p00 * (1 - a) * (1 - b) + p10 * a * (1 - b) + p01 * (1 - a) * b + p11 * a * b
    N = np.cross(p10 - p00 + p11 - p01, p01 - p00 + p11 - p10)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    c = P.reshape(-1, 3).mean(0)
    N *= np.sign(np.einsum('ij,ij->i', N, B - c))[:, None]
    D = N * (1 - lay) + np.array([0, 0, -lay]) + r.normal(0, 0.17, (n, 3))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    L = ln * r.uniform(0.55, 1.25, n)[:, None]
    S = np.cross(D, N)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    mid = B + D * L * 0.55
    tip = B + D * L + np.array([0, 0, -0.12]) * L
    V = np.stack([B - S * w, B + S * w, mid - S * w * 0.8, mid + S * w * 0.8, tip - S * w * 0.12, tip + S * w * 0.12], 1).reshape(-1, 3)
    k = np.arange(n)[:, None] * 6
    mb.add(V, np.concatenate([k + [0, 1, 3, 2], k + [2, 3, 5, 4]]), mat=mat, smooth=True)


def _flaps(mb, M, low, high, hairs=700):
    """The marten pieces of the 暖耳, one over each ear: "rectangular, like a little shoulder cape" - cut square, dense and
    short in the hair, bound along their edge with black silk, their upper end under the hoop."""
    A = np.array(M)
    put = lambda P: P @ A[:3, :3].T + A[:3, 3]
    skull = lambda y: np.interp(y, [-0.06, 0.0, 0.05, 0.1], [0.073, 0.083, 0.078, 0.052])
    U, V = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 13), indexing='ij')
    round_ = 1 - 0.13 * np.clip(1 - V / 0.22, 0, 1) ** 2                                # the lower corners, rounded off
    Y = 0.013 + (0.116 + 0.008 * V) * (U - 0.5) * round_
    Z = low + (high - low) * V - 0.012 * (U - 0.5) * (1 - V)
    edge = np.minimum(1.0, 5.0 * np.minimum(np.minimum(U, 1 - U), V) + 0.25) ** 0.6
    thick = 0.014 * edge * (1 - np.clip((V - 0.68) / 0.22, 0, 1))
    for sx in (-1, 1):
        inner = np.stack([sx * (skull(Y) + 0.0035), Y, Z], -1)
        outer = np.stack([sx * (skull(Y) + 0.0045 + thick), Y, Z], -1)
        grid(mb, put(inner), mat=S_FUR, smooth=True, flip=sx > 0)
        Q = put(outer)
        grid(mb, Q, mat=S_FUR, smooth=True, flip=sx < 0)
        _hairs(mb, Q[:, :10], hairs, 0.0095, seed=3 + sx, lay=0.74, w=0.0009)
        mid = put((inner + outer) / 2)
        rim = np.concatenate([mid[0, 9::-1], mid[1:-1, 0], mid[-1, :10]])                 # down the front, along below, up the back
        a = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        sweep(mb, [(0.0034 * math.cos(t), 0.0034 * math.sin(t)) for t in a], rim, mat=S_HAT, smooth=True)


def pingjin(f, M, sway=0.0, tuck=0.0):
    """平巾: the cap of ordinary eunuchs - "made like the official hat but without the back crown", with a breadth
    of gauze "over a foot long" hanging behind.  tuck: how much of that is stuffed into the wrap out of the wind."""
    _shell(f.mb, [(0.034, 0.08, -0.101, 0.105), (0.052, 0.0835, -0.105, 0.108), (0.074, 0.083, -0.102, 0.108), (0.092, 0.078, -0.09, 0.106), (0.106, 0.066, -0.066, 0.099),
                  (0.114, 0.047, -0.037, 0.082), (0.117, 0.022, -0.006, 0.05)], S_HAT, M, square=2.35)
    _shell(f.mb, [(0.03, 0.0825, -0.104, 0.108), (0.032, 0.0865, -0.109, 0.112), (0.05, 0.0865, -0.11, 0.112), (0.052, 0.083, -0.106, 0.109)], S_HAT, M, cap=(False, False))
    # a flat panel as broad as the cap, sewn under the band behind; it falls clear of the nape and lies on the back, a crease down its middle where it is
    # folded when it is put away, its foot swinging out a little.  (Narrower than the neck it was taken for a plait of hair, which no one wore before 1644)
    t = np.linspace(0, 1, 20)[:, None]
    x = np.linspace(-1, 1, 9)[None, :]
    ln = 0.34 * (1 - 0.6 * tuck)
    G = np.zeros((20, 9, 3))
    G[..., 0] = np.interp(t, [0, 0.25, 1], [0.072, 0.082, 0.098]) * x + (0.016 + 0.035 * sway) * t ** 2
    G[..., 1] = (np.interp(t, [0, 0.1, 0.28, 0.5, 0.75, 1], [0.109, 0.121, 0.13, 0.14, 0.158, 0.176]) - 0.034 * x ** 2 * (1 - t) ** 1.5 - 0.008 * np.exp(-(x / 0.16) ** 2) * t
                 + 0.008 * np.sin(3.0 * x + 4.0 * t + 2.0 * sway) * t)
    G[..., 2] = 0.046 - ln * t
    A = np.array(M)
    UV = np.stack(np.broadcast_arrays(0.5 + 0.5 * x, t * ln / 0.34), -1)
    grid(f.mb, G @ A[:3, :3].T + A[:3, 3], mat=S_GAUZE, UV=UV, smooth=True)
    f.mark((0.0, 0.0, 2.0))


def yuanmao(f, M):
    """圓帽: "besides the official hat and the 平巾 the palace eunuchs wear a round cap, in winter of gauze or ramie"."""
    # (a stiff turned-up brim as broad as two fingers standing off the head all round, and above it a crown a hand high with its knob.  As close to the skull
    # as it was, a man seen from behind had a bare head of cropped hair)
    _shell(f.mb, [(0.012, 0.083, -0.105, 0.109), (0.014, 0.0945, -0.118, 0.122), (0.03, 0.0985, -0.1225, 0.1265), (0.052, 0.0975, -0.121, 0.1255), (0.057, 0.0935, -0.116, 0.1205), (0.052, 0.087, -0.109, 0.113), (0.062, 0.0845, -0.106, 0.11),
                  (0.09, 0.0805, -0.099, 0.105), (0.114, 0.071, -0.086, 0.095), (0.133, 0.055, -0.064, 0.079), (0.145, 0.034, -0.036, 0.055), (0.15, 0.0165, -0.011, 0.0325), (0.1515, 0.0105, 0.0005, 0.0215), (0.161, 0.0125, -0.0015, 0.0235),
                  (0.169, 0.0065, 0.0045, 0.0175)],
           S_HAT, M, square=2.05)
    f.mark((0.0, 0.0, 2.0))


def fengmao(f, M, seed=0):
    """風帽, the hood of travellers in the snow scenes of Ming painters: the cloth of the cloak drawn over the head, open
    round the face with an edge of fur, its skirt lying on the shoulders.  (The memoir's own rain hat has a brim three
    inches wide; on these cloaks it read as a hat of the wrong century.)"""
    r = rng(5700 + seed)
    kz = [-0.262, -0.235, -0.18, -0.12, -0.04, 0.04, 0.09, 0.128, 0.153, 0.168, 0.176]
    hw = [0.2, 0.178, 0.127, 0.1, 0.0985, 0.1005, 0.094, 0.077, 0.052, 0.026, 0.004]
    y0 = [-0.15, -0.146, -0.132, -0.121, -0.122, -0.12, -0.107, -0.075, -0.034, 0.008, 0.038]
    y1 = [0.2, 0.18, 0.142, 0.124, 0.131, 0.133, 0.127, 0.114, 0.098, 0.08, 0.05]
    nz, na = 34, 64
    z = np.interp(np.linspace(0, 1, nz), np.linspace(0, 1, len(kz)), kz)
    a = np.linspace(0, 2 * math.pi, na + 1)
    W, F0, B0 = (np.interp(z, kz, q)[:, None] for q in (hw, y0, y1))
    c, s_ = np.cos(a)[None], np.sin(a)[None]
    fold = 1 + np.interp(z, [-0.26, -0.15, -0.05], [0.07, 0.025, 0.0])[:, None] * np.cos(7 * a + r.uniform(0, 6))[None] + 0.012 * np.sin(3 * a[None] + 25 * z[:, None])
    X = W * fold * np.sign(c) * np.abs(c) ** (2 / 2.2)
    Y = (F0 + B0) / 2 + (B0 - F0) / 2 * fold * np.sign(s_) * np.abs(s_) ** (2 / 2.2)
    G = np.stack([X, Y, np.repeat(z[:, None], na + 1, 1)], -1)
    zc, ex, ez = -0.012, 0.0665, 0.087                        # the opening for the face
    A = np.array(M)
    V = (G @ A[:3, :3].T + A[:3, 3]).reshape(-1, 3)
    F = []
    for i in range(nz - 1):
        for j in range(na):
            q = (G[i, j] + G[i + 1, j + 1]) / 2
            if q[1] > 0 or (q[0] / ex) ** 2 + ((q[2] - zc) / ez) ** 2 > 1:
                k = i * (na + 1) + j
                F.append((k, k + 1, k + na + 2, k + na + 1))
    f.mb.add(V, F, mat=S_CLOAK, smooth=True)
    # the fur round it
    t = np.linspace(0, 2 * math.pi, 41)
    x, zz = ex * np.cos(t), zc + ez * np.sin(t)
    wx, fy, by = np.interp(zz, kz, hw), np.interp(zz, kz, y0), np.interp(zz, kz, y1)
    yy = (fy + by) / 2 - (by - fy) / 2 * np.maximum(1 - (np.abs(x) / wx) ** 2.2, 0) ** (1 / 2.2)
    P = np.stack([x, yy - 0.002, zz], 1)
    q = np.linspace(0, 2 * math.pi, 9)
    N = np.stack([np.cos(t), np.zeros(41), np.sin(t)], 1)
    E = P[:, None] + 0.0155 * (np.cos(q)[None, :, None] * N[:, None] + np.sin(q)[None, :, None] * np.array([0, -1.0, 0])[None, None])
    E = E @ A[:3, :3].T + A[:3, 3]
    grid(f.mb, E, mat=S_FUR, smooth=True)
    _hairs(f.mb, E, 900, 0.017, seed=9 + seed, lay=0.3)
    f.mark((0.0, 0.0, 2.0))


def guanmao(f, M):
    """官帽, the "steel-fork hat" (剛叉帽) of eunuchs of rank: a round front and behind it a raised plate whose
    corners turn out."""
    _shell(f.mb, [(0.034, 0.08, -0.101, 0.105), (0.06, 0.084, -0.106, 0.109), (0.1, 0.083, -0.103, 0.109), (0.14, 0.074, -0.086, 0.1), (0.166, 0.054, -0.055, 0.084), (0.175, 0.02, -0.01, 0.05)],
           S_HAT, M)
    P = MB()
    V = [(-0.088, 0, 0.0), (0.088, 0, 0.0), (0.094, 0, 0.14), (0.125, 0, 0.2), (0.07, 0, 0.176), (0.0, 0, 0.19), (-0.07, 0, 0.176), (-0.125, 0, 0.2), (-0.094, 0, 0.14)]
    V = [(x, y + 0.008 * k - 0.35 * x * x, z) for k in (-1, 1) for (x, y, z) in V]
    n = 9
    P.add(V, [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat=S_HAT)
    f.mb.extend(P, M=M @ Matrix.Translation((0, 0.106, 0.05)) @ Matrix.Rotation(-0.12, 4, 'X'))
    f.mark((0.0, 0.0, 2.0))


def collar(f, J, kind='robe'):
    """Round the neck: the white inner collar, and over it fur (風領) or the eunuchs' felt wrap (圍脖)."""
    Rn = J['spine'](0.52)[1]
    M = _M(Rn, J['neck'])
    cyl(f.mb, (0, -0.002, -0.05), 0.052, 0.14, n=16, mat=S_SKIN, caps=False, M=M)
    f.mark((9.0, 9.0, 9.0))
    _shell(f.mb, [(-0.055, 0.09, -0.098, 0.08), (-0.03, 0.079, -0.087, 0.072), (-0.004, 0.0705, -0.077, 0.067), (0.008, 0.067, -0.072, 0.0655), (0.01, 0.063, -0.068, 0.062)], S_ROBE, M, cap=(False, False))
    f.mark((0.0, 0.0, 1.4))
    _shell(f.mb, [(-0.01, 0.066, -0.071, 0.064), (0.012, 0.0615, -0.066, 0.061), (0.022, 0.0585, -0.062, 0.06), (0.024, 0.0545, -0.057, 0.056)], S_LIN, M, cap=(False, False))
    if kind in ('fur', 'wrap'):
        R, r, m = (0.088, 0.036, S_FUR) if kind == 'fur' else (0.071, 0.023, S_SASH)
        a, b = np.meshgrid(np.linspace(0, 2 * math.pi, 29), np.linspace(0, 2 * math.pi, 11), indexing='ij')
        wob = 1 + 0.06 * np.sin(5 * a + 1.0) + 0.05 * np.sin(9 * a)
        P = np.stack([(R + r * wob * np.cos(b)) * np.cos(a), (R + r * wob * np.cos(b)) * 0.98 * np.sin(a) - 0.004, (1.25 if kind == 'fur' else 1.7) * r * np.sin(b) + 0.012 + 0.018 * np.sin(a)], -1)
        A = np.array(M)
        grid(f.mb, P @ A[:3, :3].T + A[:3, 3], mat=m, smooth=True)
        if kind == 'fur':
            _hairs(f.mb, P @ A[:3, :3].T + A[:3, 3], 900, 0.024, seed=9, lay=0.3)
    f.mark()


def belt(f, p, spec):
    """革帶: a stiff leather belt faced with plaques of horn, silver or gilt by rank (m_belt_plate), standing off the robe."""
    w, d, z, tilt = spec
    J = cloth.joints(p)
    q, R = J['spine'](z - 0.925)
    M = _M(R, q)
    n = 44
    a = np.linspace(0, 2 * math.pi, n + 1)
    pr = [(0.004, -0.019), (0.015, -0.019), (0.017, 0.0), (0.015, 0.019), (0.004, 0.019)]
    G = np.stack([np.stack([(w + dr) * np.cos(a), (d + dr) * np.sin(a), tilt * np.sin(a) + dz], 1) for dr, dz in pr], 1)
    A = np.array(M)
    grid(f.mb, G @ A[:3, :3].T + A[:3, 3], mat=S_HAT, smooth=True, flip=True)
    for i in range(20):
        t = 2 * math.pi * (i + 0.5) / 20
        X = M @ Matrix.Translation(((w + 0.018) * math.cos(t), (d + 0.018) * math.sin(t), tilt * math.sin(t))) @ Matrix.Rotation(math.atan2(math.sin(t) / d, math.cos(t) / w), 4, 'Z')
        # (cut like a stone, with sloping sides: as flat bright squares they were a string of little lamps)
        w_, h_ = (0.017, 0.0135) if i % 3 else (0.0125, 0.0135)
        V = [(0.0, a_ * w_, b_ * h_) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [(0.0065, a_ * w_ * 0.6, b_ * h_ * 0.55) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f.mb.add(V, [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat=S_GOLD, M=X)
    f.mark()


def tie(f, p, spec, seed=0, V=None, at=-1.2):
    """扁辮: the flat woven band, "three or four inches wide", that ties the robe up out of the snow; its ends hang.
    at: where round the waist it is knotted (-pi/2 before the belly, pi/2 behind); V: the draped robe, for the ends to lie on."""
    w, d, z, tilt = spec
    q, R = cloth.joints(p)['spine'](z - 0.925)
    M = _M(R, q)
    a = np.linspace(0, 2 * math.pi, 57)
    A = np.array(M)
    L = None if V is None else (np.asarray(V, float) - q) @ R
    if L is not None:
        La, Lr = np.arctan2(L[:, 1], L[:, 0]), np.hypot(L[:, 0], L[:, 1])
    for k, (dz, dr) in enumerate(((-0.02, 0.003), (0.022, 0.008))):                       # wound twice
        pr = [(dr - 0.016, -0.034), (dr, -0.032), (dr + 0.004, 0.0), (dr, 0.032), (dr - 0.016, 0.034)]
        wob = 0.007 * np.sin(2 * a + k * 1.7 + seed)
        G = np.stack([np.stack([(w + e) * np.cos(a), (d + e) * np.sin(a), dz + h + wob], 1) for e, h in pr], 1)
        UV = np.stack(np.broadcast_arrays((a * 0.2)[:, None], np.linspace(0, 0.064, 5)[None]), -1)
        grid(f.mb, G @ A[:3, :3].T + A[:3, 3], mat=S_BAND, UV=UV, smooth=True, flip=True)
    c, s_ = math.cos(at), math.sin(at)
    out = np.array([c, s_, 0.0])
    r0 = 1.0 / math.hypot(c / w, s_ / d)
    lathe(f.mb, [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 7)], n=10, mat=S_BAND,
          M=M @ Matrix.Translation(tuple(out * (r0 + 0.016))) @ Matrix.Rotation(at - math.pi / 2, 4, 'Z') @ Matrix.Diagonal((0.036, 0.02, 0.036, 1.0)))
    n = 13
    for j, (da, ln) in enumerate(((-0.13, 0.46), (0.12, 0.37))):
        t = np.linspace(0, 1, n)
        zz = -0.025 - ln * t
        rr = np.full(n, r0 + 0.02)
        if L is not None:
            for i in range(n):
                on = (np.abs(np.angle(np.exp(1j * (La - at - da)))) < 0.16) & (np.abs(L[:, 2] - zz[i]) < 0.04)
                rr[i] = max(rr[max(i - 1, 0)] - 0.01 if i else 0.0, (Lr[on].max() + 0.012) if on.any() else rr[max(i - 1, 0)])
            rr[1:-1] = (rr[:-2] + 2 * rr[1:-1] + rr[2:]) / 4
        else:
            rr = rr + 0.05 * t ** 1.3
        sd = np.array([-s_, c, 0.0])
        G = np.zeros((n, 5, 3))
        for k in range(5):
            u = (k - 2) / 2
            G[:, k] = (np.array([math.cos(at + da), math.sin(at + da), 0.0])[None] * (rr + 0.004 * np.cos(u * 2.5))[:, None]
                       + sd[None] * (u * 0.034 + (0.012 * np.sin(3 * t + j + seed) + 0.02 * (j - 0.5)) * t)[:, None] + np.array([0, 0, 1.0])[None] * zz[:, None])
        UV = np.stack(np.broadcast_arrays((ln * t)[:, None], np.linspace(0, 0.064, 5)[None]), -1)
        grid(f.mb, G @ A[:3, :3].T + A[:3, 3], mat=S_BAND, UV=UV, smooth=True)
    f.mark()


def boots(f, p, J, tall=0.3, sole=True, full=False):
    ball = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 8)]
    for s in 'LR':
        Rf = cloth._rot(2, p['turn' + s]) @ cloth._rot(0, p['foot' + s][3])
        an = J['an' + s]
        M = _M(Rf, an) @ Matrix.Translation((0, -0.05, -0.095))
        lathe(f.mb, ball, n=14, mat=S_HAT, M=M @ Matrix.Translation((0, -0.035, 0.06)) @ Matrix.Diagonal((0.05, 0.13, 0.046, 1.0)))
        lathe(f.mb, ball, n=14, mat=S_HAT, M=M @ Matrix.Translation((0, 0.045, 0.075)) @ Matrix.Diagonal((0.052, 0.064, 0.07, 1.0)))
        lathe(f.mb, ball, n=14, mat=S_LIN if sole else S_HAT, M=M @ Matrix.Translation((0, -0.012, 0.018)) @ Matrix.Diagonal((0.05, 0.143, 0.02, 1.0)))
        u = cloth._unit(J['kn' + s] - an)
        R = _frame(u, (1.0, 0.0, 0.0))
        if not full:
            lathe(f.mb, [(0.05, -0.03), (0.053, 0.05), (0.06, tall * 0.6), (0.069, tall), (0.063, tall + 0.004)], n=16, mat=S_HAT, M=_M(R, an))
            continue
        # soft wide boots, and over them padded breeches of undyed hemp, seen where the skirt is tucked up
        lathe(f.mb, [(0.053, -0.03), (0.057, 0.03), (0.0555, 0.075), (0.064, tall * 0.5), (0.0655, tall * 0.62), (0.0765, tall), (0.07, tall + 0.004)], n=18, mat=S_HAT, M=_M(R, an))
        L = float(np.linalg.norm(J['kn' + s] - an))
        lathe(f.mb, [(0.064, tall - 0.02), (0.079, tall + 0.015), (0.0835, tall + 0.05), (0.081, L), (0.06, L + 0.055)], n=16, mat=S_HEMP, M=_M(R, an))
        v = J['hp' + s] - J['kn' + s]
        lathe(f.mb, [(0.05, -0.05), (0.08, -0.015), (0.0835, 0.06), (0.09, 0.2), (0.098, float(np.linalg.norm(v)))], n=16, mat=S_HEMP, M=_M(_frame(v, (1.0, 0.0, 0.0)), J['kn' + s]))
    f.mark()


def gown(f, V, F, pat, mat=S_ROBE):
    """The draped robe, with its pattern coordinates for UVs, a corded edge at the neck, and the inner sleeve."""
    F = np.asarray(F)
    m = len(F)
    half = m // 2 if m % 8 else None
    k = 1
    while (m // k) % 2 == 0 and m // k > 9000:
        k *= 4
    side = np.tile(np.repeat([0, 1], m // k // 2), k)
    off = np.where(side == 0, FRONT_UV, BACK_UV)
    uv = pat[F][..., :2].copy()
    uv[..., 0] += off[:, None]
    f.mb.add(V, F, UV=uv.reshape(-1, 2), mat=mat, smooth=True)
    f.mark()
    # the neck's edge
    E = np.sort(np.concatenate([F[:, [a, (a + 1) % 4]] for a in range(4)]), 1)
    U, cnt = np.unique(E, axis=0, return_counts=True)
    U = U[cnt == 1]
    nb = {}
    for a, b in U:
        if pat[a, 1] > 1.36 and pat[b, 1] > 1.36 and abs(pat[a, 0]) < 0.12 and abs(pat[b, 0]) < 0.12:
            nb.setdefault(int(a), []).append(int(b))
            nb.setdefault(int(b), []).append(int(a))
    if nb:
        st = next(iter(nb))
        loop, prev = [st], None
        while True:
            nx = [q for q in nb[loop[-1]] if q != prev]
            if not nx or nx[0] == st or len(loop) > len(nb):
                break
            prev = loop[-1]
            loop.append(nx[0])
        L = V[loop + [loop[0]]]
        c = L.mean(0)
        b = np.linspace(0, 2 * math.pi, 7)
        out = L - c
        out[:, 2] = 0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        G = L[:, None, :] + 0.0075 * np.cos(b)[None, :, None] * out[:, None, :] + 0.0115 * np.sin(b)[None, :, None] * np.array([0.0, 0.0, 1.0])
        grid(f.mb, G, mat=mat, smooth=True)
        f.mark()


# ─────────────────────────────────────────────────────────── whole figures
def _dressed(name, fine, phase=None):
    """The robe of a figure and the pose it was draped on."""
    fig = cloth.FIGURES[name]
    d = cloth.figure(name, 0 if phase is not None else fine)
    p = fig['pose']
    V, F, pat = d['V'], d['F'], d['pat']
    if fig.get('walk'):
        k = 0 if phase is None else phase
        p = cloth.gait(p, k / cloth.PHASES)
        if phase is not None:
            V = d['walk'][phase]
    return fig, d, p, V, F, pat


def _hem(V, was, to, waist=0.9):
    """Take a robe up (or let it down): everything below the waist drawn out so that the hem hangs at height `to`."""
    V = np.array(V, float)
    lo = V[:, 2] < waist
    V[lo, 2] = waist - (waist - V[lo, 2]) * (waist - to) / (waist - was)
    return V


_PROTOS = {}

# pose: (hat trim, whiskers, white-haired, hands shown: (side, kind, thumb direction))
LOOKS = {
    'gong': (1, 2, False, ()), 'cold': (1, 1, False, ()), 'point': (1, 3, False, (('R', 'point', (0.0, -0.3, 1.0)),)), 'behind': (0, 2, False, (('R', 'mitt', (1.0, 0.0, 0.3)),)),
    'talk': (1, 1, False, (('L', 'open', (-0.6, 0.4, 0.6)),)), 'beard': (0, 2, False, (('R', 'mitt', (0.4, 0.3, 1.0)),)), 'old': (1, 2, True, (('R', 'grip', (0.0, 0.0, 1.0)),)),
    'gaze': (0, 3, False, (('L', 'mitt', (0.0, -1.0, 0.0)), ('R', 'mitt', (0.0, -1.0, 0.0)))), 'ear': (1, 1, False, ()), 'stout': (1, 2, False, ()),
    'cloaked': (1, 1, False, ()), 'cloaked2': (1, 0, False, ()), 'walk': (0, 1, False, ()),
    'shade': (1, 1, False, (('R', 'open', (0.0, 1.0, -0.3)),)), 'yi': (0, 2, False, ()), 'crane': (1, 3, False, (('L', 'grip', (0.0, 0.0, 1.0)),)), 'arm': (0, 1, False, (('L', 'open', (0.0, -1.0, 0.3)),)),
    'wide': (1, 2, False, (('L', 'open', (0.0, 0.4, 1.0)), ('R', 'open', (0.0, 0.4, 1.0)))), 'belt': (0, 2, False, (('L', 'grip', (0.0, 0.0, 1.0)), ('R', 'grip', (0.0, 0.0, 1.0)))),
    'stoop': (1, 1, False, (('R', 'open', (0.6, 0.0, 1.0)),)),
    'warm': (1, 2, False, (('L', 'open', (-1.0, 0.0, 0.1)), ('R', 'open', (1.0, 0.0, 0.1)))), 'warm2': (1, 2, False, (('R', 'open', (1.0, 0.0, 0.1)),))}


def official(name, look=0):
    """An official in 常服 in one of the poses of LOOKS.  look 1: another face, another hat trim; 2: an old man, white-haired;
    3: a hood over the hat."""
    key = ('off', name, look)
    if key in _PROTOS:
        return _PROTOS[key]
    fur, bd, white, hands = LOOKS[name]
    if look in (1, 3):
        fur, bd = 1 - fur, {0: 1, 1: 3, 2: 1, 3: 2}[bd]
    elif look == 2:
        bd, white = 2, True
    fig, d, p, V, F, pat = _dressed(name, 1)
    sd = sum(map(ord, name)) + 17 * look
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=sd, gaunt=1.0 if white else 0.2 * (sd % 4), jowl=1.0 if name == 'stout' else 0.0)
    if bd:
        beard(f, M, bd, seed=sd, white=white)
    if look == 3 or (name, look) in (('cloaked', 1), ('cloaked2', 0)):      # hooded against the snow
        fengmao(f, M, seed=look)
    else:
        wusha(f, M, fur)
    collar(f, J, 'fur' if (sd % 3 == 0 or 'Vc' in d) else 'robe')
    boots(f, p, J)
    if fig['belt'] and 'Vc' not in d:
        belt(f, p, fig['belt'])
    for s, kind, th in hands:
        hand(f, J['wr' + s], J['wr' + s] - J['el' + s], th, kind, 1.0 if s == 'L' else -1.0)
    if name == 'old':
        h = J['wrR'] + cloth._unit(J['wrR'] - J['elR']) * 0.075
        P = cloth_curve([(h[0] - 0.02, h[1] - 0.05, 0.0), (h[0] - 0.012, h[1] - 0.02, h[2] * 0.5), h, h + (0.0, 0.02, 0.16), h + (0.02, 0.05, 0.22), h + (0.05, 0.05, 0.2)], 16)
        sweep(f.mb, [(0.013 * math.cos(q), 0.013 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 8)[:-1]], P, mat=S_WOOD, caps=True, smooth=True)
        f.mark()
    if 'Vc' in d:
        f.mb.add(d['Vc'], np.asarray(d['Fc']), mat=S_CLOAK, smooth=True)
        f.mark((0.0, 0.0, 0.5))
    ob = f.obj(f'proto_official_{name}_{look}', slots('robe', 'belt_plate'))
    _PROTOS[key] = ob
    return ob


def _short(V, p, to=0.55):
    """The coat of a man who works for his living ends at the knee, over breeches (短褐): the robe taken up, and in at the hem."""
    V = _hem(V, float(V[:, 2].min()), to)
    c = cloth.joints(p)['pel'][:2]
    V[:, :2] = c + (V[:, :2] - c) * np.interp(V[:, 2], [to, 0.92], [0.74, 1.0])[:, None]
    return V


def _upright(J):
    """The joints with the knees all but straight: under a gown nobody saw how they were bent, under a short coat its wearer was about to sit down."""
    J = dict(J)
    for s in 'LR':
        a, h = np.asarray(J['an' + s], float), np.asarray(J['hp' + s], float)
        k = np.asarray(J['kn' + s], float)
        on = a + (h - a) * float(np.dot(k - a, h - a) / np.dot(h - a, h - a))
        J['kn' + s] = on + 0.35 * (k - on)
    return J


def townsman(v=0, woman=False):
    """Somebody out in the streets on the festival's nights, for the crowd seen from the air: a plain padded robe, a round cap
    or a hood; a woman's hair in a knot.  Half the men wear short coats: in gowns to the ground, all of them, a crowd was a set of ninepins."""
    key = ('town', v, woman)
    if key in _PROTOS:
        return _PROTOS[key]
    name = ('cold', 'talk', 'stout', 'walk', 'gaze', 'ear', 'point', 'crane', 'shade', 'wide')[v % 10]
    short = not woman and v % 10 in (1, 3, 5, 6, 8)
    fig, d, p, V, F, pat = _dressed(name, 1)
    if short:
        V = _short(V, p)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=200 + v)
    if woman:
        _shell(f.mb, [(0.03, 0.082, -0.1, 0.108), (0.06, 0.084, -0.1, 0.112), (0.095, 0.07, -0.08, 0.1), (0.12, 0.045, -0.035, 0.075), (0.135, 0.04, 0.0, 0.07), (0.17, 0.034, 0.005, 0.06), (0.185, 0.01, 0.02, 0.045)], S_HAT, M, square=2.05)
        f.mark((0.0, 0.0, 2.0))
    elif v % 3 == 2:
        fengmao(f, M, seed=v)
    else:
        yuanmao(f, M)
    collar(f, J, 'robe')
    boots(f, p, _upright(J) if short else J, **(dict(tall=0.24, full=True) if short else {}))
    if v % 10 > 5:
        for s, kind, th in LOOKS[name][3]:
            hand(f, J['wr' + s], J['wr' + s] - J['el' + s], th, kind, 1.0 if s == 'L' else -1.0)
    ob = f.obj(f'proto_towns{"woman" if woman else "man"}_{v}', slots('robe_plain'))
    _PROTOS[key] = ob
    return ob


def _astride(f, v, seat=(0.0, 0.135, 1.5)):
    """A child of four or five astride the shoulders of the figure f: jacket and breeches padded round, hair in two knots or a hood.  v: 0 one arm out, showing
    something; 1 both hands on the cap in front; 2 a little lantern of its own on a stick.  Returns where that lantern hangs."""
    at = lambda x, y, z: np.array([seat[0] + x, seat[1] + y, seat[2] + z])
    tube = lambda p, q, a, b, mat, n=12, m=3: _add(f.mb, *cloth._capsule(p, q, a, b, n=n, m=m), mat)
    coat, legs = ((S_BAND, S_HEMP), (S_LIN, S_SASH), (S_BAND, S_SASH))[v % 3]
    tube(at(0.0, 0.0, 0.03), at(0.0, -0.03, 0.26), 0.13, 0.1, coat, 18, 5)
    reach = {0: {1: ((0.2, -0.14, 0.33), (0.235, -0.32, 0.47))}, 2: {-1: ((-0.21, -0.12, 0.25), (-0.23, -0.29, 0.35))}}.get(v, {})
    for s in (-1, 1):
        tube(at(0.07 * s, 0.0, 0.0), at(0.142 * s, -0.2, -0.035), 0.068, 0.057, legs)
        tube(at(0.142 * s, -0.2, -0.035), at(0.085 * s, -0.31, -0.3), 0.055, 0.041, legs)
        tube(at(0.085 * s, -0.31, -0.31), at(0.1 * s, -0.405, -0.33), 0.037, 0.03, S_HAT, 10)
        el, wr = (at(*q) for q in reach.get(s, ((0.19 * s, -0.12, 0.13), (0.07 * s, -0.235, 0.205))))
        tube(at(0.1 * s, -0.02, 0.235), el, 0.052, 0.047, coat)
        tube(el, wr, 0.047, 0.043, coat)
        tube(wr, wr + cloth._unit(wr - el) * 0.07, 0.027, 0.019, S_SKIN, 8, 2)
    f.mark((9.0, 9.0, 9.0))
    M = _M(cloth._rot(2, 0.18 * (1 - v)) @ cloth._rot(0, -0.24), at(0.0, -0.055, 0.43), 0.9)
    head(f, M, seed=310 + v, jowl=1.0)
    if v == 1:
        fengmao(f, M, seed=5)
    else:
        _shell(f.mb, [(0.03, 0.082, -0.1, 0.108), (0.06, 0.084, -0.1, 0.112), (0.095, 0.07, -0.08, 0.1), (0.12, 0.045, -0.035, 0.075), (0.13, 0.012, 0.0, 0.03)], S_HAT, M, square=2.0)
        for s in (-1, 1):
            _add(f.mb, *cloth._capsule((0.05 * s, 0.02, 0.1), (0.082 * s, 0.026, 0.135), 0.034, 0.026, n=10, m=3), S_HAT, M)
        f.mark((0.0, 0.0, 2.0))
    if v != 2:
        return None
    wr, tip = at(-0.235, -0.31, 0.36), at(-0.3, -0.72, 0.62)
    P = np.array([wr - (tip - wr) * 0.25, wr, wr * 0.5 + tip * 0.5 + (0.0, 0.0, 0.02), tip])
    sweep(f.mb, [(0.008 * math.cos(q), 0.008 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 7)[:-1]], P, mat=S_WOOD, caps=True)
    c = tip - (0.0, 0.0, 0.2)
    cyl(f.mb, (c[0], c[1], c[2] + 0.08), 0.004, 0.12, n=4, mat=S_WOOD)
    lantern(f.mb, c, 0.095, 0.19)
    f.mark()
    return c


def father(v=0):
    """A man of the town with his child on his shoulders (v as in _astride): from up there one sees over all the hats.  Its feet are in his hands."""
    key = ('father', v)
    if key in _PROTOS:
        return _PROTOS[key]
    fig, d, p, V, F, pat = _dressed('gong', 1)
    if v != 1:
        V = _short(V, p)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=230 + v)
    if v == 1:
        beard(f, M, 1, seed=v)
    yuanmao(f, M)
    collar(f, J, 'robe')
    boots(f, p, _upright(J) if v != 1 else J, **(dict(tall=0.24, full=True) if v != 1 else {}))
    for s in 'LR':
        hand(f, J['wr' + s], J['wr' + s] - J['el' + s], (0.0, -0.2, 1.0), 'grip', 1.0 if s == 'L' else -1.0)
    c = _astride(f, v)
    ob = f.obj(f'proto_townsman_dad{v}', slots('robe_plain'))
    if TURN[0]:
        return ob
    if c is not None:                                       # (as in bearer: where the candle stands, for the silk's glow)
        n = len(ob.data.vertices)
        ob.data.attributes.new('lan_off', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.tile(c + (0.0, 0.0, 0.61), n).astype(np.float32))
        ob.data.attributes.new('lan_dim', 'FLOAT', 'POINT').data.foreach_set('value', np.full(n, 0.4, np.float32))
    _PROTOS[key] = ob
    return ob


def eunuch(name='eunuch', rank=0):
    """A palace eunuch waiting, reaching up to a lantern, or carrying a covered dish.  rank 1: red, in the 官帽."""
    key = ('eun', name, rank)
    if key in _PROTOS:
        return _PROTOS[key]
    fig, d, p, V, F, pat = _dressed(name, 1)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=70 + len(name) + 9 * rank)
    (guanmao if rank else yuanmao if name == 'reach' else pingjin)(f, M)
    collar(f, J, 'wrap')
    boots(f, p, J, tall=0.32, full=True)
    tie(f, p, fig['belt'], seed=len(name), V=V)
    if name in ('reach', 'tray'):
        for s in 'LR':
            hand(f, J['wr' + s], J['wr' + s] - J['el' + s], (0.0, 0.0, 1.0) if name == 'reach' else (1.0 if s == 'L' else -1.0, 0.0, 0.2), 'grip' if name == 'reach' else 'open', 1.0 if s == 'L' else -1.0)
    if name == 'reach':
        a, b = (J[k] + cloth._unit(J[k] - J[e]) * 0.075 for k, e in (('wrL', 'elL'), ('wrR', 'elR')))
        u = cloth._unit(b - a + np.array([0, -0.05, 0.25]))
        P = np.array([a - u * 0.5, a, b, b + u * 1.0])
        sweep(f.mb, [(0.012 * math.cos(q), 0.012 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 7)[:-1]], P, mat=S_WOOD, caps=True)
        f.mark()
    elif name == 'tray':
        c = (J['wrL'] + J['wrR']) / 2 + np.array([0.0, -0.09, 0.05])
        lathe(f.mb, [(0.0, 0.0), (0.17, 0.0), (0.19, 0.02), (0.19, 0.07), (0.175, 0.075), (0.175, 0.1), (0.13, 0.14), (0.05, 0.155), (0.02, 0.18), (0.0, 0.185)], n=22, c=tuple(c), mat=S_WOOD)
        for z in (0.022, 0.07, 0.1):
            lathe(f.mb, [(0.18, z - 0.003), (0.192, z), (0.18, z + 0.003)], n=22, c=tuple(c), mat=S_GOLD)
        f.mark()
    ob = f.obj(f'proto_eunuch_{name}_{rank}', slots('robe_dark'))
    _PROTOS[key] = ob
    return ob


def boy(v=0):
    """One of the small boys brought up in the palace service, ten or eleven years old, out to see the lanterns with the men."""
    key = ('boy', v)
    if key in _PROTOS:
        return _PROTOS[key]
    fig, d, p, V, F, pat = _dressed('boy2' if v else 'boy', 0)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J, 0.015, 1.17)                       # (a child's head is large for his body)
    head(f, M, seed=90 + v)
    (yuanmao if v else pingjin)(f, M)
    collar(f, J, 'wrap')
    boots(f, p, J, tall=0.32, full=True)
    tie(f, p, fig['belt'], seed=5 + v, V=V)
    if not v:
        hand(f, J['wrL'], J['wrL'] - J['elL'], (0.0, -0.3, 1.0), 'point', 1.0)
    ob = f.obj(f'proto_eunuch_boy_{v * 2}', slots('robe_dark'))
    if TURN[0]:
        return 0.765 * ob
    ob.data.transform(Matrix.Scale(0.765, 4))
    _PROTOS[key] = ob
    return ob


def guard(v=0):
    """大漢將軍 at a gate: gilt helmet and lamellar coat over a red robe with narrow sleeves, the right hand on a
    tall halberd, the left on the hilt of his sabre.  v=1: the same man in a heavy cloak with a fur collar, the armour showing
    only where it falls open, leaning a little on his pole."""
    key = ('guard', v)
    if key in _PROTOS:
        return _PROTOS[key]
    fig, d, p, V, F, pat = _dressed('guard_cloak' if v else 'guard', 1)
    f = Fig()
    # (belted in at the waist, wide at the shoulder, plates to below the knee and the robe to the calf: as broad at the belt as
    # at the breast and cut off above the knee, he was a barrel on two sticks)
    prof = [(0.44, 0.252, 0.226), (0.56, 0.247, 0.221), (0.72, 0.238, 0.21), (0.88, 0.22, 0.19), (0.985, 0.194, 0.165), (1.02, 0.19, 0.16), (1.12, 0.2, 0.167), (1.24, 0.219, 0.175), (1.33, 0.219, 0.168),
            (1.4, 0.187, 0.146), (1.44, 0.132, 0.112), (1.455, 0.1, 0.095)]
    J = cloth.joints(p)
    zz, ww, dd = np.array(prof).T
    # his weight is on one leg: the coat follows the hip out and the back over it
    spine = np.array([J['spine'](h)[0] for h in np.linspace(0.0, 0.5, 6)])
    foot = 0.5 * J['pel'] + 0.25 * (J['anL'] + J['anR'])
    cz, cx, cy = np.r_[0.3, spine[:, 2]], np.r_[foot[0], spine[:, 0]], np.r_[foot[1], spine[:, 1]]
    mid = lambda z: np.stack([np.interp(z, cz, cx), np.interp(z, cz, cy)], -1)
    # the robe under the coat stays under it, and the sleeves that cross it lie on the plates
    V = _hem(V, 0.34, 0.235)
    V[:, :2] -= mid(V[:, 2])
    V[:, :2] *= np.interp(V[:, 2], [0.2, 0.45, 0.95], [0.78, 0.82, 1.0])[:, None]
    rho = np.hypot(V[:, 0] / np.interp(V[:, 2], zz, ww), V[:, 1] / np.interp(V[:, 2], zz, dd)) + 1e-6
    inside = np.clip((V[:, 2] - 0.37) / 0.05, 0, 1) * np.clip((1.45 - V[:, 2]) / 0.03, 0, 1)
    body = np.abs(pat[:, 0]) < 0.27
    k = np.where(body, np.minimum(1.0, 0.86 / rho), np.where(rho < 1.07, 1.07 / rho, 1.0))
    if v:
        k = np.where(body, k, 1.0)
    V[:, :2] *= (1 + (k - 1) * inside)[:, None]
    V[:, :2] += mid(V[:, 2])
    gown(f, V, F, pat)
    boots(f, p, J, tall=0.28)
    mb = f.mb
    ms = MB()

    def rest_of(b, M):
        """Add part b and keep its own coordinates for the plates."""
        lo = np.concatenate(b.V)
        mb.extend(b, M=M)
        f.mark(lo)
    # the coat: cuirass, and a split skirt of plates to the knee
    b = MB()
    n = 44
    a = np.linspace(0, 2 * math.pi, n + 1)
    G = np.zeros((len(prof), n + 1, 3))
    for i, (z, w, dd) in enumerate(prof):
        k = 1 + (0.02 * np.sin(5 * a) if z < 0.95 else 0.0)
        slit = 0.05 * np.exp(-((np.abs(a - 1.5 * math.pi)) / 0.07) ** 2) * np.clip((0.95 - z) * 4, 0, 1)
        G[i] = np.stack([(w - slit) * k * np.cos(a), (dd - slit) * k * np.sin(a), np.full(n + 1, z)], 1)
    off = np.concatenate([mid(zz), np.zeros((len(prof), 1))], 1)[:, None]
    lining = G * np.array([0.965, 0.965, 1.0]) + off
    G = G + off
    grid(b, G, mat=S_GOLD, smooth=True, flip=True)
    grid(b, lining, mat=S_SASH, smooth=True)
    rest_of(b, None)
    # bound at the hem, up the slit and at the neck with red silk; one small domed plate (護心鏡) on the breast
    cord = [(0.0085 * math.cos(q), 0.0085 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 7)[:-1]]
    b = MB()
    sweep(b, cord, np.vstack([G[0], G[0][:1]]), mat=S_SASH, smooth=True, caps=False)
    sweep(b, cord, np.vstack([G[-2], G[-2][:1]]), mat=S_SASH, smooth=True, caps=False)
    i0 = int(round(0.75 * n))
    for di in (-1, 1):
        sweep(b, cord, np.array([G[i][i0 + di] + (0.0, -0.001, 0.0) for i in range(5)]), mat=S_SASH, smooth=True)
    mb.extend(b)
    f.mark((0.0, 0.0, 0.5))
    R = _frame((0.0, -0.99, 0.12), (0.0, 0.0, 1.0))
    lathe(mb, [(0.0, 0.03), (0.018, 0.028), (0.034, 0.021), (0.045, 0.009), (0.049, 0.004), (0.053, 0.009), (0.06, 0.009), (0.064, 0.0), (0.064, -0.014)], n=26, mat=S_FIT, M=_M(R, np.array([*(mid(1.215) - (0.0, 0.18)), 1.215])))
    f.mark()
    b = MB()
    lathe(b, [(0.0, 0.983), (0.207, 0.983), (0.216, 1.008), (0.207, 1.036), (0.0, 1.036)], n=30, mat=S_SASH, M=Matrix.Translation((*mid(1.01), 0.0)) @ Matrix.Diagonal((1.0, 0.84, 1.0, 1.0)))
    rest_of(b, None)
    for s in '' if v else 'LR':                                # 披膊: plates down the upper arm
        u = J['el' + s] - J['sh' + s]
        R = _frame(-u, (1.0 if s == 'L' else -1.0, 0.0, 0.3))
        b = MB()
        lathe(b, [(0.099, -0.225), (0.102, -0.2), (0.1, -0.1), (0.098, -0.02), (0.084, 0.045), (0.05, 0.08), (0.0, 0.09)], n=22, mat=S_GOLD, M=Matrix.Diagonal((1.0, 1.1, 1.0, 1.0)))
        lathe(b, [(0.095, -0.222), (0.092, -0.1), (0.086, 0.0)], n=22, mat=S_SASH)
        lathe(b, [(0.097, -0.232), (0.105, -0.23), (0.108, -0.222), (0.104, -0.214), (0.097, -0.214)], n=22, mat=S_SASH, M=Matrix.Diagonal((1.0, 1.1, 1.0, 1.0)))
        rest_of(b, _M(R, J['sh' + s] + np.array([0, 0, 0.012])))
    M = _skull(J)
    head(f, M, seed=33)
    beard(f, M, 1, seed=33)
    b = MB()
    _shell(b, [(0.03, 0.09, -0.112, 0.112), (0.055, 0.09, -0.11, 0.112), (0.085, 0.083, -0.099, 0.104), (0.115, 0.069, -0.08, 0.087), (0.14, 0.049, -0.055, 0.062),
               (0.158, 0.022, -0.022, 0.028), (0.24, 0.007, -0.004, 0.011)], S_GOLD, Matrix.Identity(4), square=2.0)
    a = np.linspace(-math.pi / 2 + 0.86, 1.5 * math.pi - 0.86, 26)                            # 頓項, the neck guard: hanging close from the rim, open at the face, spreading only on the shoulders
    ng = np.array([[(r_ * math.cos(q) * 0.88, r_ * math.sin(q), z_) for r_, z_ in ((0.158, -0.172), (0.138, -0.14), (0.119, -0.085), (0.11, -0.02), (0.108, 0.034))] for q in a])
    grid(b, ng, mat=S_GOLD, smooth=True, flip=True)
    grid(b, ng * np.array([0.95, 0.95, 1.0]), mat=S_SASH, smooth=True)
    rest_of(b, M)
    # the rim of the helmet stands out over it all round, with a small peak over the brow; a rib from front to back
    b = MB()
    q = np.linspace(0, 2 * math.pi, 41)
    peak = 0.022 * np.exp(-((np.angle(np.exp(1j * (q + math.pi / 2)))) / 0.55) ** 2)
    sweep(b, [(-0.006, -0.013), (0.007, -0.01), (0.009, 0.0), (0.006, 0.011), (-0.006, 0.013)], np.stack([0.1 * np.cos(q), 0.121 * np.sin(q) - peak, 0.034 - 0.35 * peak], 1), mat=S_FIT, smooth=True, caps=False)
    q = np.linspace(0.12, math.pi - 0.12, 17)
    sweep(b, cord, np.stack([0 * q, 0.112 * np.cos(q), 0.045 + 0.112 * np.sin(q) ** 0.9], 1), up=(1, 0, 0), mat=S_FIT, smooth=True)
    mb.extend(b, M=M)
    f.mark(np.concatenate(b.V))
    lathe(mb, [(0.0, 0.19), (0.03, 0.205), (0.05, 0.255), (0.046, 0.31), (0.024, 0.36), (0.0, 0.385)], n=10, mat=S_SASH, M=M)                 # red plume
    f.mark()
    hand(f, J['wrR'], J['wrR'] - J['elR'], (0.0, 0.0, 1.0), 'grip', -1.0)
    h = J['wrR'] + cloth._unit(J['wrR'] - J['elR']) * 0.075
    hx, hy = float(h[0]), float(h[1]) - 0.02
    cyl(mb, (hx, hy, 0.0), 0.017, 2.62, n=10, mat=S_WOOD)
    lathe(mb, [(0.0, 0.0), (0.024, 0.02), (0.026, 0.08), (0.014, 0.11), (0.034, 0.19), (0.026, 0.3), (0.0, 0.46)], n=8, c=(hx, hy, 2.6), mat=S_GOLD, M=None)
    cres = [(0.02, -0.02), (0.1, -0.055), (0.175, -0.02), (0.215, 0.09), (0.17, 0.05), (0.11, 0.025), (0.02, 0.045)]
    for sg in (-1, 1):
        mb.add([(hx + sg * 0.004, hy - x, 2.7 + z) for x, z in cres], [tuple(range(len(cres)))[::sg]], mat=S_GOLD)
    box(mb, (hx, hy + 0.06, 2.71), (0.008, 0.1, 0.03), mat=S_GOLD)
    lathe(mb, [(0.0, 0.0), (0.03, 0.02), (0.046, 0.07), (0.042, 0.12), (0.022, 0.16), (0.0, 0.17)], n=12, c=(hx, hy, 2.44), mat=S_SASH)
    f.mark()
    if not v:
        # 腰刀 at the left hip, his palm on its pommel: black scabbard with gilt fittings, hung from the belt by two straps
        hand(f, J['wrL'], (-0.12, -0.75, -0.62), (-1.0, 0.1, 0.25), 'mitt', 1.0)
        A, B, C_ = np.array([0.267, -0.145, 0.872]), np.array([0.287, 0.06, 0.812]), np.array([0.317, 0.72, 0.54])
        oval = lambda w, h: [(w * math.cos(q), h * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 11)[:-1]]
        t = np.linspace(0, 1, 9)[:, None]
        sweep(mb, oval(0.011, 0.016), A + (B - A) * t, mat=S_SASH, smooth=True, caps=True)
        sweep(mb, oval(0.0125, 0.021), B + (C_ - B) * t + np.array([0, 0, 0.03]) * np.sin(math.pi * t), mat=S_WOOD, smooth=True, caps=True)
        R = _frame(B - A, (0.0, 0.3, 1.0))
        lathe(mb, [(0.0, -0.005), (0.034, -0.004), (0.036, 0.0), (0.034, 0.004), (0.0, 0.005)], n=16, mat=S_FIT, M=_M(R, B))
        lathe(mb, [(0.0, -0.022), (0.016, -0.018), (0.021, 0.0), (0.017, 0.012), (0.0, 0.014)], n=14, mat=S_FIT, M=_M(R, A))
        for q, w in ((0.03, 0.028), (0.27, 0.02), (0.55, 0.02), (0.975, 0.05)):
            c0 = B + (C_ - B) * q + np.array([0, 0, 0.03]) * math.sin(math.pi * q)
            R = _frame(C_ - B, (0.0, 0.3, 1.0))
            lathe(mb, [(0.0145, -w / 2), (0.0165, -w / 2), (0.0165, w / 2), (0.0145, w / 2)], n=12, mat=S_FIT, M=_M(R, c0) @ Matrix.Diagonal((1.45, 0.9, 1.0, 1.0)))
            if q in (0.27, 0.55):
                top = np.array([0.255, 0.05 + 0.12 * (q > 0.5), 1.01])
                sweep(mb, [(-0.002, -0.008), (0.002, -0.008), (0.002, 0.008), (-0.002, 0.008)], np.array([c0 + (0, 0, 0.018), (c0 + top) / 2 + (0.02, 0, -0.01), top]), mat=S_WOOD, smooth=False)
        f.mark()
    if v:
        collar(f, J, 'fur')
        mb.add(d['Vc'], np.asarray(d['Fc']), mat=S_CLOAK, smooth=True)
        f.mark((0.0, 0.0, 0.5))
    ob = f.obj(f'proto_guard_{v}', slots('robe', 'armor') + [mats.mat('gold')])
    _PROTOS[key] = ob
    return ob


# ─────────────────────────────────────────────────────────── lantern bearers
# lantern centre (bearer-local) for each pole: how high and how far ahead the bamboo reaches, and how much
# it bends.  The pole is angled out to one side, so the lantern hangs clear of the head in every view.
# how each man of the lantern party carries his: where the lantern hangs, how the pole bows; the draped figure walking and
# standing; how much of the cap's gauze is tucked away, whether he has fur over his ears; the lantern's size
POLES = {0: ((0.55, -0.85, 2.45), 0.10), 1: ((0.66, -1.1, 2.2), 0.16), 2: ((0.46, -0.72, 2.7), 0.06), 3: ((0.72, -1.0, 2.32), 0.2),
         4: ((-0.3, -0.93, 0.93), 0.02), 5: ((-0.21, 0.92, 2.02), 0.07), 6: ((0.3, -0.66, 2.56), 0.09), 7: ((-0.36, -1.24, 1.42), 0.05)}
BODY = {4: ('low_w', 'low_s'), 5: ('shoulder_w', 'shoulder_s'), 6: ('upright_w', 'upright_s'), 7: ('before_w', 'before_s')}
CAP = {0: (0.0, 0), 1: (None, 0), 2: (None, 0), 3: (0.1, 1), 4: (0.45, 1), 5: (None, 0), 6: (None, 0), 7: (0.0, 0)}         # how far the gauze is tucked away (None: a round cap), fur over the ears (of those in the emperor's red alone: the others may not wear it)
SIZE = {4: (0.15, 0.33), 7: (0.165, 0.37)}
FORM = {1: 'quince', 3: 'tube', 4: 'tube', 5: 'quince', 6: 'tube'}


def lantern_pos(v=0):
    return POLES[v][0]


def lantern(mb, c, rad=0.2, hgt=0.44, form='melon'):
    """西瓜燈, the melon lantern: gauze pasted over sixteen split-bamboo ribs that bow from one small wooden ring to the
    other, a tassel below."""
    c = np.asarray(c, float)
    h2 = hgt / 2
    nr, nl = 16, 64
    s_ = np.sin(np.linspace(-0.5, 0.5, 17) * math.pi * 0.93)
    s_ = s_ / s_[-1] * 0.94
    # (a hundred bearers and one and the same globe on every pole: some carry a tall one drawn over straight splints, 筒燈, some one shaped like a quince)
    prof = np.stack([{'melon': lambda s: rad * (1 - np.abs(s) ** 2.35) ** 0.52,
                      'tube': lambda s: 0.76 * rad * (1 - np.abs(s) ** 9.0) ** 0.36,
                      'quince': lambda s: 1.02 * rad * (1 - np.abs(s) ** 2.2) ** 0.55 * (1.0 + 0.2 * s - 0.1 * s * s)}[form](s_), h2 * s_], 1)
    a = np.linspace(0, 2 * math.pi, nl, endpoint=False)
    lobe = 1.0 - 0.032 * np.abs(np.sin(a * nr / 2)) ** 0.7          # the gauze is drawn in a little between ribs
    nj = len(prof)
    V = np.stack([c[0] + prof[:, :1] * lobe * np.cos(a), c[1] + prof[:, :1] * lobe * np.sin(a), c[2] + np.repeat(prof[:, 1:], nl, 1)], -1).reshape(-1, 3)
    F, UV = [], []
    for j in range(nj - 1):
        for i in range(nl):
            i1 = (i + 1) % nl
            F.append((j * nl + i, j * nl + i1, (j + 1) * nl + i1, (j + 1) * nl + i))
            # (u: no rib lines from the silk material itself, the ribs here are real)
            UV += [(0.0, j / nj)] * 2 + [(0.0, (j + 1) / nj)] * 2
    mb.add(V.astype(np.float32), F, UV=UV, mat=S_LAN, smooth=True)
    for i in range(nr):
        t = 2 * math.pi * i / nr
        P = np.array([(c[0] + r_ * 1.004 * math.cos(t), c[1] + r_ * 1.004 * math.sin(t), c[2] + z_) for r_, z_ in prof[::2]])
        sweep(mb, [(0.0032 * math.cos(q), 0.0032 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 5)[:-1]], P, mat=S_WOOD, smooth=True)
    r1 = float(prof[-1][0])
    for z0, z1 in ((-h2 * 1.0, -h2 * 0.9), (h2 * 0.9, h2 * 1.03)):
        cyl(mb, (c[0], c[1], c[2] + z0), r1 * 1.05, z1 - z0, n=24, mat=S_WOOD)
        cyl(mb, (c[0], c[1], c[2] + (z0 if z0 < 0 else z1) - 0.004), r1 * 1.1, 0.008, n=24, mat=S_GOLD)
    cyl(mb, (c[0], c[1], c[2] + h2 * 1.03), 0.006, 0.05, n=6, mat=S_WOOD)
    cyl(mb, (c[0], c[1], c[2] - h2 - 0.06), 0.018, 0.05, n=8, mat=S_GOLD)
    cyl(mb, (c[0], c[1], c[2] - h2 - 0.3), 0.024, 0.24, n=8, mat=S_SASH, r2=0.013)


def _bearer(v, rank, name, phase):
    """One pose of a man with a lantern on a pole; the same vertices in the same order for every pose."""
    fig, d, p, V, F, pat = _dressed(name, 0, phase)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=40 + v)
    ph = 0.0 if phase is None else 2 * math.pi * phase / cloth.PHASES
    if rank:
        guanmao(f, M)
    elif CAP[v][0] is None:
        yuanmao(f, M)
    else:
        pingjin(f, M, sway=0.0 if phase is None else math.sin(ph) * (1 - CAP[v][0]), tuck=CAP[v][0])
    if rank and CAP[v][1]:
        _flaps(f.mb, M, -0.062, 0.05, hairs=200)
        f.mark((0.0, 0.0, 2.0))
    collar(f, J, 'wrap')
    boots(f, p, J, tall=0.32, full=True)
    tie(f, p, fig['belt'], seed=v, V=V, at=(1.95, 2.35, 1.15, 0.7, -0.35, 2.2, 0.35, 2.75)[v])
    hi, lo = (J[k] + cloth._unit(J[k] - J[e]) * 0.07 for k, e in (('wrL', 'elL'), ('wrR', 'elR')))
    c, bend = POLES[v]
    c = np.array(c)
    rad, hgt = SIZE.get(v, (0.2, 0.44))
    grips = (('L', hi), ('R', lo))
    if v == 4:                                                # a short stick in the right hand, the left up his sleeve
        cord, hi = 0.1, lo + np.array([0.0, -0.12, 0.03])
        tip = np.array([c[0], c[1], c[2] + hgt / 2 + cord])
        grips = grips[1:]
    elif v == 5:                                              # over the right shoulder: that hand is the upper one
        cord, hi, lo = 0.14, lo, hi
        tip = np.array([c[0], c[1], c[2] + hgt / 2 + cord])
        grips = (('L', lo), ('R', hi))
    elif v == 7:                                              # held out before him in the right hand, the butt of it along his forearm
        cord = 0.15
        tip = np.array([c[0], c[1], c[2] + hgt / 2 + cord])
        hi = lo + cloth._unit(tip - lo) * 0.12
        grips = grips[1:]
    else:
        cord = 0.32 + 0.1 * (v % 6)
        tip = np.array([c[0], c[1] - 0.04, c[2] + 0.2 + cord])
    u = cloth._unit(tip - lo)
    for s, h in grips:
        hand(f, J['wr' + s], J['wr' + s] - J['el' + s], u, 'grip', 1.0 if s == 'L' else -1.0)
    # the bamboo: butt below the lower hand, through both hands, then arching over to the tip
    t = np.linspace(0, 1, 7)
    base = hi[None, :] * (1 - t[:, None]) + tip[None, :] * t[:, None]
    base[:, 2] += bend * np.sin(math.pi * t) * 0.7 - bend * t ** 2 * 0.25                # a slight bow under the lantern's weight
    pole = np.vstack([lo + (lo - hi) * {4: 0.8, 7: 2.7}.get(v, 0.5), lo, base])
    sweep(f.mb, [(0.02 * math.cos(a), 0.02 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8)[:-1]], pole, mat=S_WOOD, caps=True)
    cyl(f.mb, (c[0], c[1] - (0.02 if v < 4 or v == 6 else 0.0), c[2] + hgt / 2 - 0.02), 0.005, float(pole[-1][2]) - c[2] - hgt / 2 + 0.02, n=4, mat=S_WOOD)
    lantern(f.mb, c, rad, hgt, FORM.get(v, 'melon'))
    f.mark()
    return f


def bearer(v=0, rank=0):
    """挑燈: a eunuch with a lantern on a bamboo pole.  At rest he stands; the shape keys w0..w7 are the poses of one
    walking cycle (left heel down at w0), each a moment of the cloth simulation."""
    key = ('bearer', v, rank)
    if key in _PROTOS:
        return _PROTOS[key]
    walk, stand = BODY.get(v, ('bearer', 'holder'))
    f = _bearer(v, rank, stand, None)
    ob = f.obj(f'proto_bearer_{v}_{rank}', slots('robe_dark'))
    ob.shape_key_add(name='Basis')
    for k in range(cloth.PHASES):
        co = _bearer(v, rank, walk, k).co()
        assert len(co) == len(ob.data.vertices), (len(co), len(ob.data.vertices))
        kb = ob.shape_key_add(name=f'w{k}', from_mix=False)
        kb.data.foreach_set('co', co.astype(np.float32).ravel())
        kb.value = 0.0                                      # (5.x adds keys switched on)
    # where the candle stands in this mesh, for the silk's glow (m_lantern_silk reads 'lan_off')
    flame = np.array(POLES[v][0], float) + (0.0, 0.0, -0.05)
    n = len(ob.data.vertices)
    off = ob.data.attributes.new('lan_off', 'FLOAT_VECTOR', 'POINT')
    off.data.foreach_set('vector', np.tile(flame - (0.0, 0.0, -0.66), n).astype(np.float32))
    dim = ob.data.attributes.new('lan_dim', 'FLOAT', 'POINT')       # a carried lantern's smaller candle
    dim.data.foreach_set('value', np.full(n, 0.4, np.float32))
    _PROTOS[key] = ob
    return ob


def _walker(look, name, phase):
    """One pose of an official on foot, his hands in his sleeves."""
    fig, d, p, V, F, pat = _dressed(name, 0, phase)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J)
    head(f, M, seed=60 + look, gaunt=0.3 * look)
    beard(f, M, (1, 2, 3)[look], seed=60 + look)
    wusha(f, M, (2, 1, 2)[look])
    collar(f, J, 'fur' if look == 1 else 'robe')
    boots(f, p, J)
    belt(f, p, fig['belt'])
    return f


def walker(look=0):
    """An official walking: like `bearer`, a standing man with the poses w0..w7 of a stride."""
    key = ('walker', look)
    if key in _PROTOS:
        return _PROTOS[key]
    # (at rest: the moment of the stride when his feet pass each other.  A standing pose of another robe has other vertices)
    ob = _walker(look, 'walk', 2).obj(f'proto_walker_{look}', slots('robe'))
    ob.shape_key_add(name='Basis')
    for k in range(cloth.PHASES):
        co = _walker(look, 'walk', k).co()
        assert len(co) == len(ob.data.vertices), (len(co), len(ob.data.vertices))
        kb = ob.shape_key_add(name=f'w{k}', from_mix=False)
        kb.data.foreach_set('co', co.astype(np.float32).ravel())
        kb.value = 0.0                                      # (5.x adds keys switched on)
    _PROTOS[key] = ob
    return ob


def _bow(P, n=40):
    """A smooth line through the points P."""
    P = np.asarray(P, float)
    Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]
    t = np.linspace(0, 1, max(2, n // (len(P) - 1)), endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:])]
    return np.r_[np.concatenate(out), P[-1:]]


# pose, whiskers, white hair, what he holds: the marks by which the Eight Immortals are known
# (曹國舅, 何仙姑, 張果老, 藍采和, 呂洞賓, 鐵拐李, 韓湘子, 鍾離權)
IMMORTALS = (('gong', 2, False, 'tablet'), ('wide', 0, False, 'lotus'), ('old', 2, True, 'drum'), ('arm', 0, False, 'basket'),
             ('point', 1, False, 'sword'), ('crane', 3, False, 'gourd'), ('yi', 0, False, 'flute'), ('stout', 2, False, 'fan'))


def _mark_of(f, J, what):
    """The thing an immortal is known by, bigger than life: it is to be read from the far end of the court."""
    mb, L, R = f.mb, np.array(J['wrL'], float), np.array(J['wrR'], float)
    mid = (L + R) / 2
    stick = lambda p, q, r, mat: sweep(mb, [(r * math.cos(t), r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], np.array([p, q], float), up=(0.3, 0.9, 0.2), mat=mat, caps=True, smooth=True)
    ball = lambda c, r, mat, k=1.0: lathe(mb, [(r * math.sin(t), -r * k * math.cos(t)) for t in np.linspace(0, math.pi, 7)], n=10, c=tuple(c), mat=mat)
    if what == 'tablet':
        box(mb, tuple(mid + (0.0, -0.075, 0.2)), (0.075, 0.012, 0.46), mat=S_LIN)
    elif what == 'lotus':
        P = _bow([R + (0.02, -0.03, -0.42), R + (0.0, -0.05, 0.0), R + (-0.1, -0.04, 0.34), R + (-0.04, -0.03, 0.62)], 18)
        sweep(mb, [(0.012 * math.cos(t), 0.012 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6)[:-1]], P, up=(0, 1, 0), mat=S_WOOD, smooth=True)
        # the open flower: three rings of pointed petals about a yellow heart, white at the root and rose at the tip; and a leaf like a plate lower on the stalk
        f.mark()
        c = P[-1] + (0.0, 0.0, -0.02)
        for (n, out, up_, w, ph) in ((9, 0.25, 0.1, 0.075, 0.0), (8, 0.19, 0.2, 0.07, 0.35), (6, 0.1, 0.25, 0.06, 0.1)):
            for k in range(n):
                a = 2 * math.pi * k / n + ph
                er, et = np.array((math.sin(a), -math.cos(a), 0.0)), np.array((math.cos(a), math.sin(a), 0.0))
                X, tint = [], []
                for t in (0.0, 0.22, 0.45, 0.68, 0.87, 1.0):
                    r_, z_ = out * (0.25 * t + 0.75 * t ** 1.8), up_ * (1.6 * t - 0.6 * t * t)                       # (they rise first and lean out with the tip)
                    ww = w * math.sin(math.pi * min(1.0, 0.1 + 0.9 * t) ** 0.85) * (1.0 if t < 1.0 else 0.0)
                    for s_ in (-1.0, 0.0, 1.0):
                        X.append(c + er * (r_ + 0.02 * abs(s_) * t) + et * (ww * s_) + (0.0, 0.0, z_ + 0.018 * abs(s_)))
                        tint.append((0.15 + 0.85 * t ** 1.5, 0.0, 0.0))
                mb.add(np.array(X), [(3 * i + j, 3 * i + j + 1, 3 * i + j + 4, 3 * i + j + 3) for i in range(5) for j in range(2)], mat=S_LIN, smooth=True)
                f.mark(np.array(tint))
        ball(c + (0.0, 0.0, 0.07), 0.05, S_GOLD, 0.8)
        lathe(mb, [(0.0, 0.0), (0.09, 0.02), (0.17, 0.055), (0.21, 0.05)], n=16, c=tuple(P[7] + (0.06, -0.02, 0.0)), mat=S_WOOD)
        f.mark()
    elif what == 'gourd':
        x, y = R[0] - 0.02, R[1] - 0.04
        stick((x, y, 0.0), (x, y, 2.12), 0.021, S_WOOD)
        for (dz, r_) in ((-0.2, 0.105), (-0.05, 0.066), (0.02, 0.02)):
            ball((x - 0.11, y - 0.02, 1.98 + dz), r_, S_GOLD, 1.05)
        stick((x, y, 2.05), (x - 0.11, y - 0.02, 2.02), 0.01, S_BUZI)
    elif what == 'basket':
        c = L + (0.05, -0.02, -0.4)
        lathe(mb, [(0.09, -0.11), (0.15, -0.02), (0.18, 0.06), (0.165, 0.06), (0.0, 0.0)], n=14, c=tuple(c), mat=S_HEMP)
        a = np.linspace(0, math.pi, 13)
        sweep(mb, [(0.012 * math.cos(t), 0.012 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6)[:-1]], np.c_[c[0] + 0.17 * np.cos(a), np.full(13, c[1]), c[2] + 0.05 + 0.34 * np.sin(a)], up=(0, 1, 0), mat=S_HEMP, smooth=True)
        for i in range(9):
            q = i * 2.4
            ball(c + (0.12 * math.sqrt(i / 9) * math.cos(q), 0.12 * math.sqrt(i / 9) * math.sin(q), 0.11 + 0.05 * (i % 3)), 0.062, (S_BUZI, S_LIN, S_GOLD)[i % 3])
    elif what == 'sword':
        hilt, tip = np.array([-0.3, 0.2, 1.88]), np.array([0.3, 0.24, 0.92])
        u = (tip - hilt) / np.linalg.norm(tip - hilt)
        sweep(mb, [(-0.034, -0.01), (0.034, -0.01), (0.034, 0.01), (-0.034, 0.01)], np.array([hilt + u * 0.2, tip]), up=(0, 1, 0), mat=S_WOOD, caps=True)
        stick(hilt, hilt + u * 0.19, 0.02, S_GOLD)
        box(mb, tuple(hilt + u * 0.19), (0.13, 0.03, 0.045), mat=S_GOLD)
        ball(hilt - u * 0.02, 0.035, S_GOLD)
        sweep(mb, [(-0.03, 0.0), (0.03, 0.0), (0.03, 0.006), (-0.03, 0.006)], _bow([hilt, hilt + (-0.09, -0.02, -0.08), hilt + (-0.1, -0.02, -0.24), hilt + (-0.14, -0.02, -0.4)], 12), up=(0, 1, 0), mat=S_BUZI)
    elif what == 'fan':
        c = L + (0.24, -0.06, 0.13)                                                  # (held off to one side: in front of the chin it hid his face)
        stick(L + (-0.03, -0.05, -0.05), c, 0.013, S_WOOD)
        a = np.linspace(0, 2 * math.pi, 29)[:-1]
        rim = np.c_[c[0] + 0.2 * np.sin(a) * (1 - 0.18 * np.cos(a)), np.full(28, c[1]), c[2] + 0.04 + 0.22 * np.cos(a)]
        mb.add(np.r_[[c], rim], [(0, k + 1, (k + 1) % 28 + 1) for k in range(28)], mat=S_LIN)
        sweep(mb, [(0.012 * math.cos(t), 0.012 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 6)[:-1]], np.r_[rim, rim[:1]], up=(0, 1, 0), mat=S_GOLD, smooth=True)
    elif what == 'flute':
        stick(mid + (-0.17, -0.1, 0.1), mid + (0.56, -0.12, 0.16), 0.02, S_GOLD)
        sweep(mb, [(-0.02, 0.0), (0.02, 0.0), (0.02, 0.006), (-0.02, 0.006)], _bow([mid + (0.5, -0.12, 0.15), mid + (0.53, -0.12, 0.0), mid + (0.5, -0.12, -0.2)], 8), up=(0, 1, 0), mat=S_BUZI)
    else:                                                                            # 漁鼓: a bamboo pipe as long as an arm with a skin over one end, and its two long clappers
        a, b = mid + (-0.3, -0.09, -0.3), mid + (0.3, -0.12, 0.52)
        stick(a, b, 0.046, S_HEMP)
        u = (b - a) / np.linalg.norm(b - a)
        stick(a - u * 0.012, a + u * 0.03, 0.053, S_LIN)
        stick(b - u * 0.03, b + u * 0.012, 0.053, S_GOLD)
        for dx in (0.05, 0.085):
            sweep(mb, [(-0.02, -0.004), (0.02, -0.004), (0.02, 0.004), (-0.02, 0.004)], np.array([b + (dx, -0.02, 0.1), b + (dx + 0.02, -0.05, -0.62)]), up=(0, 1, 0), mat=S_GOLD, caps=True)


def immortal(v=0, back=0):
    """神仙: a life-size image of painted silk and paper for the lantern mountain - the draped robes in bright colours, a head a fifth larger than a man's,
    its face painted white and pink and lit from within, hair in a topknot under a gilt crown, a long scarf that floats round the shoulders.
    back: what stands behind the head and lets the face be seen from afar before all that light - 1 the shining glory of the higher deities,
    2 a board cut and painted as a bank of clouds, 3 a dark round glory with a gilt rim."""
    key = ('imm', v, back)
    if key in _PROTOS:
        return _PROTOS[key]
    name, bd, white, what = IMMORTALS[v]
    fig, d, p, V, F, pat = _dressed(name, 0)
    f = Fig()
    gown(f, V, F, pat)
    J = cloth.joints(p)
    M = _skull(J, up=0.03, s=1.2)
    head(f, M, seed=300 + v, gaunt=0.6 if white else 0.0, jowl=float(v == 7))
    if bd:
        beard(f, M, bd, seed=300 + v, white=white)
    if v == 0:                                                                       # the emperor's kinsman, in the cap of an official
        wusha(f, M, 0)
    else:
        _shell(f.mb, [(0.03, 0.079, -0.094, 0.104), (0.06, 0.08, -0.092, 0.107), (0.09, 0.07, -0.07, 0.1), (0.112, 0.045, -0.035, 0.075), (0.12, 0.02, 0.0, 0.05)], S_HAT, M)
        knots_ = ((0.0, 0.15, 1.0),) if v not in (1, 3) else ((-0.055, 0.13, 0.95), (0.055, 0.13, 0.95), (0.0, 0.17, 1.0))       # (the maiden's hair and the boy's in two buns)
        for (kx, kz, ks) in knots_:
            lathe(f.mb, [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 7)], n=10, mat=S_HAT, M=M @ Matrix.Translation((kx, 0.02, kz)) @ Matrix.Diagonal((0.042 * ks, 0.042 * ks, 0.05 * ks, 1.0)))
        lathe(f.mb, [(0.05, 0.0), (0.058, 0.02), (0.05, 0.05), (0.056, 0.085), (0.03, 0.06)], n=10, mat=S_GOLD, M=M @ Matrix.Translation((0, 0.0, 0.1)))
    f.mark((0.0, 0.0, 2.0))
    collar(f, J, 'robe')
    boots(f, p, J)
    if fig['belt']:
        tie(f, p, fig['belt'], seed=v)
    for s, kind, th in LOOKS[name][3]:
        hand(f, J['wr' + s], J['wr' + s] - J['el' + s], th, kind, 1.0 if s == 'L' else -1.0)
    _mark_of(f, J, what)
    c = np.array(M @ Vector((0.0, 0.0, 0.02)))
    if v not in (2, 5):                                                              # 飄帶
        L, R = np.array(J['wrL'], float), np.array(J['wrR'], float)
        # over the arms, up behind the shoulders and in a bow over the head; or down from the shoulders and off the arms; or blown up on one side only.
        # (With the bow over every head they all seemed to raise their arms)
        up = lambda W, k: [W + (0.36 * k, 0.03, -0.86), W + (0.44 * k, 0.05, -0.6), W + (0.24 * k, 0.03, -0.3), W + (0.13 * k, 0.05, -0.02),  # noqa: E731
                           np.array([c[0] + 0.5 * k, c[1] + 0.13, c[2] - 0.34]), np.array([c[0] + 0.56 * k, c[1] + 0.2, c[2] + 0.06])]
        down = lambda W, k: [W + (0.34 * k, 0.02, -0.94), W + (0.2 * k, 0.05, -0.62), W + (0.17 * k, 0.03, -0.28), W + (0.09 * k, 0.05, -0.02),  # noqa: E731
                             np.array([c[0] + 0.3 * k, c[1] + 0.13, c[2] - 0.44]), np.array([c[0] + 0.17 * k, c[1] + 0.17, c[2] - 0.3])]
        if v in (1, 6):
            Q = up(L, 1.0) + [np.array([c[0], c[1] + 0.24, c[2] + 0.53])] + up(R, -1.0)[::-1]
        elif v in (3, 4):
            Q = up(L, 1.0) + [np.array([c[0] + 0.3, c[1] + 0.2, c[2] + 0.27]), np.array([c[0] + 0.02, c[1] + 0.2, c[2] - 0.12])] + down(R, -1.0)[::-1]
        else:
            Q = down(L, 1.0) + [np.array([c[0], c[1] + 0.18, c[2] - 0.36])] + down(R, -1.0)[::-1]
        P = _bow(Q, 78)
        sweep(f.mb, [(-0.058, 0.0), (0.058, 0.0), (0.058, 0.006), (-0.058, 0.006)], P, up=(0, 1, 0), mat=S_SASH, smooth=False)
    f.mark()
    if back:
        n, y = 64, c[1] + 0.17
        q = np.array((0.0, 0.3, 0.52, 0.7, 0.78, 0.86, 0.93, 1.0))
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        if back == 2:                                                                # (a bank of cloud, scalloped, wider than high)
            Rr = 0.5 * (1.0 + 0.13 * np.abs(np.sin(a * 3.5)) + 0.05 * np.sin(a * 2 + v))
            cx, cz, kx = c[0], c[2] - 0.12, 1.12
        else:
            Rr, cx, cz, kx = np.full(n, 0.42 if back == 1 else 0.33), c[0], c[2] + 0.02, 1.0
        X = np.array([(cx + kx * u * r_ * math.sin(t), y + 0.02 * u, cz + u * r_ * math.cos(t)) for u in q for r_, t in zip(Rr, a)])
        f.mb.add(X, [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(q) - 1) for k in range(n)], mat=S_CLOAK)
        f.mark(np.array([(u, back / 4.0, t / (2 * math.pi)) for u in q for t in a]))
        rim = X[-n:]
        sweep(f.mb, [(0.013 * math.cos(t), 0.013 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 7)[:-1]], np.r_[rim, rim[:1]], up=(0, 1, 0), mat=S_GOLD, smooth=True)
        f.mark()
    ms = slots('puppet')
    for k, nm in ((S_SKIN, 'puppet_face'), (S_CLOAK, 'puppet_glory'), (S_SASH, 'puppet_scarf'), (S_LIN, 'puppet_white')):
        ms[k] = mats.mat(nm)
    ob = f.obj(f'proto_immortal_{v}_{back}', ms)
    _PROTOS[key] = ob
    return ob
