"""Sculpture in the round: solids blended in a field of signed distances on a grid, added to and cut from piece by piece with soft
joins as a modeller works clay, then skinned (surface nets).  With it the guardian lions: seated on their haunches on a carved
base, the male (east) with a ball under his right paw, the female (west) with a cub under her left; mane in rows of snail curls,
bell and tassels at the breast, tail curling up the back - and the evening's snow lying on whatever of them faces the sky.
Of the pair before the 乾清門 the memoir says 「乾清門外左右金獅二」: two golden lions, left and right."""
import math
import numpy as np
from . import mats
from .core import MB, boxz, grid, lathe
from .mats import NB, new_mat


class Clay:
    """A block of field `lo`..`hi` (m) in cells of `vox`.  Negative inside."""

    def __init__(self, lo, hi, vox):
        self.lo, self.vox = np.asarray(lo, float), float(vox)
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / vox).astype(int) + 1
        self.ax = [self.lo[k] + np.arange(self.n[k]) * vox for k in range(3)]
        self.F = np.full(self.n, 1.0, np.float32)

    def _view(self, lo, hi, pad):
        i0 = np.clip(np.floor((np.asarray(lo) - pad - self.lo) / self.vox).astype(int), 0, self.n)
        i1 = np.clip(np.ceil((np.asarray(hi) + pad - self.lo) / self.vox).astype(int) + 1, 0, self.n)
        s = tuple(slice(int(a), int(b)) for a, b in zip(i0, i1))
        G = np.meshgrid(*[self.ax[k][s[k]] for k in range(3)], indexing='ij', sparse=True)
        return s, G

    def add(self, sd, k=0.04, cut=False):
        """Join a solid to the clay (or, cut=True, take it away), blending over k metres."""
        f, lo, hi = sd
        s, G = self._view(lo, hi, 2.5 * k + 3 * self.vox)
        if any(q.stop <= q.start for q in s):
            return self
        a, b = self.F[s], f(*G).astype(np.float32)
        if cut:
            h = np.clip(0.5 - 0.5 * (a + b) / k, 0, 1)
            self.F[s] = a * (1 - h) - b * h + k * h * (1 - h)
        else:
            h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
            self.F[s] = a * (1 - h) + b * h - k * h * (1 - h)
        return self

    def cut(self, sd, k=0.015):
        return self.add(sd, k, cut=True)

    def carve(self, f, lo, hi):
        """Move the surface out (positive) or in by f(x, y, z) metres within a box."""
        s, G = self._view(lo, hi, 0.0)
        self.F[s] -= f(*G).astype(np.float32)
        return self

    def at(self, P):
        """The field at points P (n, 3), trilinear."""
        q = np.clip((np.asarray(P, float) - self.lo) / self.vox, 0, self.n - 1.001)
        i = q.astype(int)
        t = q - i
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                    out = out + w * self.F[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
        return out

    def grad(self, P):
        e = self.vox
        g = np.stack([self.at(P + np.eye(3)[k] * e) - self.at(P - np.eye(3)[k] * e) for k in range(3)], -1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def cast(self, C, D, far, near=0.0):
        """From points C along unit directions D: the outermost place the surface is met within `far` metres (nan if never)."""
        C, D = np.broadcast_to(np.asarray(C, float), np.shape(D)), np.asarray(D, float)
        t = np.arange(far, near, -self.vox * 0.7)
        inside = np.stack([self.at(C + D * q) < 0 for q in t])
        hit = inside.any(0)
        q = np.where(hit, t[inside.argmax(0)], np.nan)
        return C + D * q[:, None]

    def skin(self):
        """(V, F, cavity): quads round the zero level; cavity 0..1 in the hollows, for the grime that gathers there."""
        F = self.F
        n0, n1, n2 = F.shape
        S = F < 0
        c = [S[a:n0 - 1 + a, b:n1 - 1 + b, d:n2 - 1 + d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]
        any_, all_ = c[0].copy(), c[0].copy()
        for q in c[1:]:
            any_ |= q
            all_ &= q
        I = np.argwhere(any_ & ~all_)
        idx = np.full((n0 - 1, n1 - 1, n2 - 1), -1, np.int32)
        idx[tuple(I.T)] = np.arange(len(I))
        P, W = np.zeros((len(I), 3)), np.zeros(len(I))
        corner = np.array([(a, b, d) for a in (0, 1) for b in (0, 1) for d in (0, 1)])
        val = np.stack([F[tuple((I + q).T)] for q in corner], 1)
        for a in range(8):
            for b in range(a + 1, 8):
                if np.abs(corner[a] - corner[b]).sum() != 1:
                    continue
                m = (val[:, a] < 0) != (val[:, b] < 0)
                t = val[m, a] / (val[m, a] - val[m, b])
                P[m] += corner[a] + (corner[b] - corner[a]) * t[:, None]
                W[m] += 1
        V = self.lo + (I + P / W[:, None]) * self.vox
        Q = []
        for ax in range(3):
            u, v = [(1, 2), (2, 0), (0, 1)][ax]
            e = [slice(None)] * 3
            e1 = [slice(None)] * 3
            e[ax], e1[ax] = slice(0, -1), slice(1, None)
            A, B = S[tuple(e)], S[tuple(e1)]
            K = np.argwhere(A != B)
            K = K[(K[:, u] > 0) & (K[:, v] > 0) & (K[:, u] < self.n[u] - 1) & (K[:, v] < self.n[v] - 1)]
            du, dv = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
            q = np.stack([idx[tuple((K - du - dv).T)], idx[tuple((K - dv).T)], idx[tuple(K.T)], idx[tuple((K - du).T)]], 1)
            out = A[tuple(K.T)]                                     # solid on the low side: the face looks up the axis
            q[~out] = q[~out][:, ::-1]
            Q.append(q)
        Q = np.concatenate(Q)
        Q = Q[(Q >= 0).all(1)]
        g = np.clip(F, -4 * self.vox, 4 * self.vox)
        for ax in range(3):
            w = np.array([1, 4, 6, 4, 1], np.float32) / 16
            g = sum(w[k] * np.roll(g, k - 2, ax) for k in range(5))
        i = np.clip(np.round((V - self.lo) / self.vox).astype(int), 0, self.n - 1)
        cav = np.clip(-(g[tuple(i.T)] - F[tuple(i.T)]) / (0.55 * self.vox), -1, 1) * 0.5 + 0.5
        return V, Q, cav

    def whole(self):
        """Take away what the cutting has left hanging in the air: everything not joined to the lowest layer of the solid."""
        S = self.F < 0
        k = int(np.argmax(S.any((0, 1))))
        G = np.zeros_like(S)
        G[:, :, k:k + 3] = S[:, :, k:k + 3]
        while True:
            H = G.copy()
            for ax in range(3):
                H |= np.roll(G, 1, ax) | np.roll(G, -1, ax)
            H &= S
            if (H == G).all():
                break
            G = H
        # (and well clear of nothing: a trace of what was taken away gathered snow, little balls of it in the air)
        far, near = S & ~G, G.copy()
        for A, n in ((far, 3), (near, 2)):
            for _ in range(n):
                for ax in range(3):
                    A |= np.roll(A, 1, ax) | np.roll(A, -1, ax)
        self.F = np.where(S & ~G, 4 * self.vox, np.where(far & ~near, np.maximum(self.F, 3 * self.vox), self.F)).astype(np.float32)
        return self

    def snow(self, t, eps=0.35):
        """What a fall of `t` metres leaves on it: the solid moved up by t, wherever nothing is overhead, less the solid itself."""
        k = max(1, int(round(t / self.vox)))
        F = self.F
        up = np.full_like(F, 1.0)
        up[:, :, k:] = F[:, :, :-k]
        roof = np.minimum.accumulate(F[:, :, ::-1], 2)[:, :, ::-1]               # the nearest to solid anywhere above this cell
        over = np.full_like(F, 1.0)
        over[:, :, :-1] = roof[:, :, 1:]
        cov = np.clip(0.5 - over / (2.5 * self.vox), 0, 1)                       # (1: something stands over it)
        for ax in (0, 1):
            cov = (np.roll(cov, 1, ax) + 2 * cov + np.roll(cov, -1, ax)) / 4
        c = Clay.__new__(Clay)
        c.lo, c.vox, c.n, c.ax = self.lo, self.vox, self.n, self.ax
        S = up + eps * self.vox + cov * 2.2 * t
        # deeper here, thinner there
        x, y = np.meshgrid(self.ax[0], self.ax[1], indexing='ij')
        w = 0.5 * np.sin(9.1 * x + 1.3 * np.sin(6.3 * y)) * np.sin(8.3 * y + 1.1 * np.sin(5.1 * x + 1.0)) + 0.3 * np.sin(23.0 * x + 7.0 * y) * np.sin(19.0 * y - 5.0 * x + 2.0)
        S = S + 0.22 * t * w[:, :, None]
        S = np.minimum(S, 6 * self.vox)
        for _ in range(3):
            for ax in range(3):
                S = (np.roll(S, 1, ax) + 2 * S + np.roll(S, -1, ax)) / 4
        # (its edge is drawn a little within the solid, so that it lies on it and leaves no gap)
        c.F = np.maximum(S, -(F + 1.2 * self.vox)).astype(np.float32)
        for ax in range(3):
            c.F = (np.roll(c.F, 1, ax) + 2 * c.F + np.roll(c.F, -1, ax)) / 4
        return c


# ── solids: each (distance function, low corner, high corner)
def ell(c, r, yaw=0.0, pitch=0.0):
    """Ellipsoid; pitch tips its x axis up (rad), yaw turns it round z."""
    c, r = np.asarray(c, float), np.asarray(r, float)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    X, Y_, Z = (cy * cp, sy * cp, sp), (-sy, cy, 0.0), (-cy * sp, -sy * sp, cp)

    def f(x, y, z):
        x, y, z = x - c[0], y - c[1], z - c[2]
        a, b, d = (x * X[0] + y * X[1] + z * X[2]) / r[0], (x * Y_[0] + y * Y_[1]) / r[1], (x * Z[0] + y * Z[1] + z * Z[2]) / r[2]
        k0 = np.sqrt(a * a + b * b + d * d)
        k1 = np.sqrt((a / r[0]) ** 2 + (b / r[1]) ** 2 + (d / r[2]) ** 2)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-6)
    m = r.max()
    e = np.array([m, m, m]) if yaw or pitch else r
    return f, c - e, c + e


def tube(P, R):
    """A limb: through points P with radii R, round ended."""
    P = np.asarray(P, float)
    R = np.broadcast_to(np.asarray(R, float), (len(P),))

    def f(x, y, z):
        d = 1e9
        for a, b, ra, rb in zip(P[:-1], P[1:], R[:-1], R[1:]):
            v = b - a
            t = np.clip(((x - a[0]) * v[0] + (y - a[1]) * v[1] + (z - a[2]) * v[2]) / max(float(v @ v), 1e-9), 0, 1)
            d = np.minimum(d, np.sqrt((x - a[0] - t * v[0]) ** 2 + (y - a[1] - t * v[1]) ** 2 + (z - a[2] - t * v[2]) ** 2) - (ra + (rb - ra) * t))
        return d
    m = R.max()
    return f, P.min(0) - m, P.max(0) + m


def brick(c, h, rnd=0.02, yaw=0.0):
    """Box of half size h with rounded edges."""
    c, h = np.asarray(c, float), np.asarray(h, float)
    cy, sy = math.cos(yaw), math.sin(yaw)

    def f(x, y, z):
        x, y = x - c[0], y - c[1]
        q = [np.abs(x * cy + y * sy) - h[0] + rnd, np.abs(-x * sy + y * cy) - h[1] + rnd, np.abs(z - c[2]) - h[2] + rnd]
        o = np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q))
        return o + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - rnd
    m = float(np.hypot(h[0], h[1])) if yaw else 0.0
    e = np.array([max(h[0], m), max(h[1], m), h[2]])
    return f, c - e, c + e


def curve(P, n=14):
    """Points along a smooth (Catmull-Rom) curve through P."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        a, b, c, d = Q[i - 1:i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [P[-1:]])


def snail(clay, p, nrm, r, hand=1, depth=0.23):
    """A lock of the mane: a round boss with a spiral cut into it."""
    p, nrm = np.asarray(p, float), np.asarray(nrm, float)
    u = np.cross(nrm, (0.0, 0.0, 1.0))
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 0.1 else np.array([1.0, 0, 0])
    v = np.cross(nrm, u)
    c = p - nrm * r * 0.18

    def f(x, y, z):
        x, y, z = x - c[0], y - c[1], z - c[2]
        a, b, h = x * u[0] + y * u[1] + z * u[2], x * v[0] + y * v[1] + z * v[2], x * nrm[0] + y * nrm[1] + z * nrm[2]
        d = np.sqrt(x * x + y * y + z * z)
        rho, th = np.sqrt(a * a + b * b), np.arctan2(b, a)
        g = 0.5 - 0.5 * np.cos(hand * th + 2 * math.pi * rho / (0.66 * r))
        return d - r + depth * r * g ** 1.3 * np.clip(rho / (0.2 * r), 0, 1) * np.clip(h / (0.3 * r) + 0.3, 0, 1)
    clay.add((f, c - r, c + r), 0.008)


# ───────────────────────────────────────────────────────────── the lion
def lion_clay(male=True, vox=0.0135):
    """The beast alone, 2.3 m from the top of its base to its crown, facing +x; the raised paw and the turn of its head are to
    its right for the male and to its left for the female (toward the way between the two)."""
    q = -1.0 if male else 1.0                                       # the side of the raised paw
    K = Clay((-1.24, -0.90, -0.04), (1.24, 0.90, 2.44), vox)
    # haunches, back, breast
    K.add(ell((-0.48, 0, 0.44), (0.43, 0.45, 0.42)), 0.05)
    K.add(tube(curve([(-0.52, 0, 0.55), (-0.30, 0, 0.98), (0.02, 0, 1.30), (0.20, 0, 1.52)]), np.linspace(0.40, 0.37, 43)), 0.10)
    K.add(ell((0.27, 0, 1.10), (0.30, 0.37, 0.44), pitch=0.12), 0.10)
    K.add(ell((0.12, 0, 0.72), (0.30, 0.31, 0.40)), 0.10)
    for s in (-1, 1):
        K.add(ell((-0.30, s * 0.42, 0.43), (0.43, 0.20, 0.37), pitch=0.35), 0.07)               # thigh
        K.add(tube([(-0.02, s * 0.50, 0.34), (-0.20, s * 0.53, 0.14), (0.10, s * 0.54, 0.105)], (0.17, 0.12, 0.115)), 0.05)
        _paw(K, (0.20, s * 0.55, 0.0), 0.92)
        K.add(ell((0.24, s * 0.33, 1.06), (0.21, 0.18, 0.31), pitch=-0.25), 0.08)               # shoulder
        if s == q:
            continue
        K.add(tube(curve([(0.30, s * 0.37, 1.02), (0.36, s * 0.39, 0.66), (0.46, s * 0.37, 0.36), (0.54, s * 0.36, 0.13)]), np.interp(np.arange(43), (0, 14, 28, 42), (0.175, 0.145, 0.120, 0.125))), 0.05)
        _paw(K, (0.60, s * 0.36, 0.0), 1.0)
    # the raised paw, on a ball or a cub
    if male:
        c, R = np.array([0.66, q * 0.37, 0.235]), 0.235

        def ball(x, y, z):
            x, y, z = x - c[0], y - c[1], z - c[2]
            d = np.sqrt(x * x + y * y + z * z)
            # (an embroidered ball: ribbons crossing it, a rosette in each field)
            th, ph = np.arctan2(y, x), np.arcsin(np.clip(z / np.maximum(d, 1e-6), -1, 1))
            net = np.minimum(np.abs(np.sin(2 * th)) * np.cos(ph), np.abs(np.sin(2 * ph)))
            return d - R + 0.011 * np.clip((net - 0.18) / 0.12, 0, 1) - 0.010 * np.clip(np.cos(6 * np.arctan2(np.sin(2 * ph), np.sin(4 * th))), 0, 1) * np.clip((net - 0.5) / 0.2, 0, 1)
        K.add((ball, c - R, c + R), 0.012)
        top = (c[0] - 0.02, c[1], 2 * R - 0.02)
    else:
        y0 = q * 0.37
        # a cub on its back under the paw, biting at the foot
        K.add(ell((0.56, y0, 0.15), (0.24, 0.135, 0.145), yaw=-0.25 * q), 0.03)
        K.add(ell((0.80, y0 - 0.05 * q, 0.19), (0.125, 0.12, 0.12)), 0.03)
        K.add(ell((0.90, y0 - 0.06 * q, 0.19), (0.055, 0.07, 0.05)), 0.02)
        for e in (-1, 1):
            K.add(tube([(0.62, y0 + e * 0.12, 0.2), (0.70, y0 + e * 0.13, 0.34)], (0.05, 0.036)), 0.02)
            K.add(tube([(0.40, y0 + e * 0.11, 0.15), (0.36, y0 + e * 0.15, 0.30)], (0.06, 0.038)), 0.02)
            K.add(ell((0.76, y0 - 0.05 * q + e * 0.10, 0.27), (0.03, 0.03, 0.045)), 0.012)
        top = (0.60, y0, 0.33)
    K.add(tube(curve([(0.30, q * 0.36, 1.02), (0.47, q * 0.40, 0.80), (0.54, q * 0.39, 0.62), (top[0] - 0.03, top[1], top[2] + 0.11)]), np.interp(np.arange(43), (0, 14, 28, 42), (0.175, 0.150, 0.125, 0.115))), 0.05)
    _paw(K, (top[0] + 0.02, top[1], top[2]), 0.95)
    # neck and head; the head turned toward the way
    K.add(tube([(0.10, 0, 1.36), (0.30, 0, 1.70)], (0.40, 0.38)), 0.08)
    yaw = q * 0.30
    cy, sy = math.cos(yaw), math.sin(yaw)

    def H(p):
        x, y, z = p[0] - 0.26, p[1], p[2]
        return np.array([0.26 + x * cy - y * sy, x * sy + y * cy, z])
    K.add(ell(H((0.31, 0, 1.83)), (0.40, 0.42, 0.40), yaw=yaw), 0.06)
    K.add(brick(H((0.34, 0, 1.79)), (0.29, 0.365, 0.29), 0.20, yaw=yaw), 0.05)                  # (a square, heavy head)
    K.add(brick(H((0.62, 0, 1.675)), (0.17, 0.285, 0.135), 0.105, yaw=yaw), 0.06)               # muzzle, short and broad
    for s in (-1, 1):
        K.add(ell(H((0.735, s * 0.150, 1.665)), (0.115, 0.155, 0.095), yaw=yaw), 0.025)         # flews
        K.add(ell(H((0.50, s * 0.31, 1.62)), (0.17, 0.115, 0.16), yaw=yaw), 0.05)               # cheeks
    K.add(tube([H((0.50, 0, 2.05)), H((0.66, 0, 1.93)), H((0.79, 0, 1.835))], (0.15, 0.115, 0.095)), 0.04)
    K.add(ell(H((0.815, 0, 1.805)), (0.075, 0.120, 0.075), yaw=yaw), 0.02)                      # nose, flat, its wings spread
    for s in (-1, 1):
        K.add(ell(H((0.795, s * 0.125, 1.790)), (0.060, 0.062, 0.056)), 0.012)
        K.cut(ell(H((0.872, s * 0.082, 1.762)), (0.036, 0.036, 0.022), yaw=yaw), 0.008)
        # folds from the nose to the corner of the mouth
        K.add(tube([H(p) for p in curve([(0.74, s * 0.185, 1.825), (0.70, s * 0.285, 1.76), (0.60, s * 0.345, 1.64), (0.55, s * 0.335, 1.53)], 5)], np.linspace(0.030, 0.022, 16)), 0.014)
    # open mouth: the lower jaw hangs, teeth show
    K.cut(brick(H((0.70, 0, 1.530)), (0.25, 0.245, 0.058), 0.050, yaw=yaw), 0.025)
    K.add(ell(H((0.55, 0, 1.415)), (0.225, 0.255, 0.082), yaw=yaw, pitch=-0.10), 0.03)
    K.add(tube([H(p) for p in curve([(0.50, -0.235, 1.465), (0.68, -0.165, 1.455), (0.755, 0.0, 1.450), (0.68, 0.165, 1.455), (0.50, 0.235, 1.465)], 6)], 0.034), 0.012)     # lower lip
    K.add(ell(H((0.60, 0, 1.478)), (0.150, 0.110, 0.034), yaw=yaw), 0.015)                      # tongue
    for s in (-1, 1):
        K.add(tube([H((0.775, s * 0.165, 1.60)), H((0.785, s * 0.168, 1.500))], (0.030, 0.011)), 0.006)
        K.add(tube([H((0.705, s * 0.175, 1.46)), H((0.715, s * 0.178, 1.545))], (0.026, 0.010)), 0.006)
        for k in range(3):
            K.add(brick(H((0.815 - 0.007 * k, s * (0.024 + 0.046 * k), 1.580)), (0.013, 0.020, 0.026), 0.008, yaw=yaw), 0.005)
        # eyes: bulging, lidded, drilled pupils; brows like flames, curling up at the ends
        K.add(ell(H((0.590, s * 0.215, 1.905)), (0.105, 0.118, 0.095), yaw=yaw), 0.02)
        K.cut(ell(H((0.700, s * 0.228, 1.900)), (0.050, 0.086, 0.058), yaw=yaw), 0.008)
        K.add(ell(H((0.648, s * 0.226, 1.902)), (0.066, 0.070, 0.056)), 0.004)
        K.cut(ell(H((0.718, s * 0.232, 1.896)), (0.022, 0.021, 0.021)), 0.004)
        K.add(tube([H(p) for p in curve([(0.72, s * 0.050, 1.975), (0.69, s * 0.18, 2.045), (0.58, s * 0.32, 2.040), (0.49, s * 0.385, 1.985), (0.46, s * 0.43, 2.05)], 6)], np.interp(np.arange(25), (0, 8, 24), (0.046, 0.060, 0.022))), 0.016)
        # ears laid down and back
        K.add(ell(H((0.36, s * 0.440, 1.915)), (0.120, 0.050, 0.080), yaw=yaw + s * 0.35, pitch=-0.6), 0.02)
        K.cut(ell(H((0.385, s * 0.490, 1.910)), (0.080, 0.026, 0.045), yaw=yaw + s * 0.35, pitch=-0.6), 0.012)
    # beard in locks under the chin
    for (y0, w) in ((-0.135, 0.040), (-0.05, 0.050), (0.05, 0.050), (0.135, 0.040)):
        K.add(tube([H(p) for p in curve([(0.62 - abs(y0) * 0.5, y0, 1.385), (0.585 - abs(y0) * 0.4, y0 * 1.2, 1.29), (0.62 - abs(y0) * 0.4, y0 * 1.35, 1.205)], 6)], np.linspace(w, w * 0.4, 13)), 0.012)
    _mane(K, H, yaw, q)
    # collar with its bell, tassels at the shoulders
    a = np.linspace(-2.25, 2.25, 47)
    C = np.array([0.16, 0.0, 1.30])
    D = np.stack([np.cos(a) * 0.96, np.sin(a), -0.30 * np.cos(a) + 0.02], -1)
    D /= np.linalg.norm(D, axis=1)[:, None]
    P = K.cast(C, D, 0.8)
    P = P[~np.isnan(P[:, 0])]
    P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    K.add(tube(P + (P - C) * 0.012, 0.038), 0.010)
    m = P[len(P) // 2]
    K.add(ell(m + (0.045, 0, -0.105), (0.088, 0.088, 0.088)), 0.008)
    K.cut(brick(m + np.array([0.11, 0, -0.145]), (0.05, 0.055, 0.008), 0.004), 0.004)
    for i in (10, -11):
        p = P[i]
        n = (p - C) * (1, 1, 0) / np.linalg.norm((p - C)[:2])
        K.add(ell(p + n * 0.03 + (0, 0, -0.035), (0.05, 0.05, 0.05)), 0.008)
        for w in (-0.022, 0.0, 0.022):
            t_ = np.array([-n[1], n[0], 0.0])
            K.add(tube([p + n * 0.035 + t_ * w * 0.6 + (0, 0, -0.07), p + n * 0.03 + t_ * w * 1.6 + (0, 0, -0.24)], (0.017, 0.022)), 0.005)
    # the spine in beads, and the tail: a tall flame-shaped lock laid up the back with a curl at either side
    a = np.linspace(0.0, 1.0, 15)
    B = np.c_[-0.10 - 0.72 * a, np.zeros(15), 1.75 - 1.05 * a]
    for p in K.cast(B, np.tile(np.array([-0.78, 0.0, 0.62]), (15, 1)), 0.7):
        if not np.isnan(p[0]):
            K.add(ell(p, (0.045, 0.038, 0.045)), 0.016)
    K.add(tube(curve([(-0.86, 0, 0.12), (-1.00, 0, 0.36), (-0.97, 0, 0.66), (-0.84, 0, 0.92), (-0.80, 0, 1.12)]), np.interp(np.arange(57), (0, 20, 40, 56), (0.09, 0.125, 0.085, 0.02))), 0.025)
    for s in (-1, 1):
        K.add(tube(curve([(-0.92, s * 0.04, 0.22), (-0.96, s * 0.17, 0.44), (-0.88, s * 0.24, 0.66), (-0.80, s * 0.17, 0.80)]), np.interp(np.arange(43), (0, 20, 42), (0.07, 0.075, 0.02))), 0.02)
        snail(K, (-0.955, s * 0.20, 0.34), (-0.88, s * 0.45, 0.1), 0.095, hand=s)
        # tufts on the elbows, a whorl on each haunch
        for (z, x, r) in ((0.86, 0.10, 0.055), (0.73, 0.14, 0.048), (0.62, 0.20, 0.040)):
            K.add(tube(curve([(x + 0.12, s * 0.45, z + 0.02), (x - 0.02, s * 0.50, z), (x - 0.13, s * 0.48, z + 0.07)], 5), np.linspace(r, 0.012, 11)), 0.014)
        c = np.array([-0.30, s * 0.60, 0.50])
        K.carve(lambda x, y, z, c=c, s=s: 0.010 * np.cos(s * np.arctan2(z - c[2], x - c[0]) * 2 + 2 * math.pi * np.hypot(x - c[0], z - c[2]) / 0.085) *
                np.clip(1.25 - np.hypot(x - c[0], z - c[2]) / 0.17, 0, 1) * np.clip(np.hypot(x - c[0], z - c[2]) / 0.04, 0, 1), c - (0.22, 0.14, 0.22), c + (0.22, 0.14, 0.22))
    return K


def _paw(K, p, k):
    """A foot flat on the ground at p, four round toes with their claws."""
    p = np.asarray(p, float)
    K.add(ell(p + (0.02 * k, 0, 0.085 * k), (0.19 * k, 0.150 * k, 0.095 * k)), 0.04)
    for i in range(4):
        y = (i - 1.5) * 0.076 * k
        x = (0.155 - 0.018 * abs(i - 1.5)) * k
        K.add(ell(p + (x, y, 0.066 * k), (0.082 * k, 0.041 * k, 0.066 * k)), 0.009)
        K.add(tube([p + (x + 0.066 * k, y, 0.052 * k), p + (x + 0.092 * k, y, 0.012 * k)], (0.021 * k, 0.008 * k)), 0.006)


def _mane(K, H, yaw, q):
    """Snail curls in rows, laid like tiles from the brow over the crown and down to the shoulders."""
    c0 = H((0.24, 0, 1.76))
    f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    r = 0.088
    P = []
    base = Clay.__new__(Clay)                                       # (cast on the bare head, not on the curls already there)
    base.lo, base.vox, base.n, base.ax, base.F = K.lo, K.vox, K.n, K.ax, K.F.copy()
    s_, up = np.array([-f[1], f[0], 0.0]), np.array([0.0, 0.0, 1.0])
    # a row along the jaw from ear to chin, both sides
    for y0, x, z in ((0.47, 0.34, 1.72), (0.45, 0.40, 1.57), (0.40, 0.45, 1.43), (0.29, 0.50, 1.33)):
        for e in (-1, 1):
            o = H((0.24, 0.0, 1.62))
            d = H((x, e * y0, z)) - o
            p = base.cast(o, (d / np.linalg.norm(d))[None], 0.62)[0]
            if not np.isnan(p[0]):
                P.append(p)
    for row, al in enumerate(np.radians(np.arange(57, 186, 20.5))):
        n = max(1, int(round(2 * math.pi * math.sin(al) * 0.45 / (1.72 * r))))
        ph = (np.arange(n) + 0.5 * (row % 2)) / n * 2 * math.pi
        D = math.cos(al) * f + math.sin(al) * (np.cos(ph)[:, None] * up + np.sin(ph)[:, None] * s_)
        for p in base.cast(c0, D, 0.75):
            if np.isnan(p[0]) or p[2] < 1.40:
                continue
            # (none on the face: they start right over the brows, and beside it behind the ears)
            fwd = float((p - c0) @ f)
            if fwd > 0.02 and p[2] < 2.045:
                continue
            P.append(p)
    # over the neck and shoulders: rings round the leaning axis of the neck, open at the breast
    a0, a1 = np.array([0.24, 0.0, 1.52]), np.array([-0.12, 0.0, 1.08])
    for row, t in enumerate((0.0, 0.36, 0.72, 1.05)):
        c = a0 + (a1 - a0) * t
        ax = (a1 - a0) / np.linalg.norm(a1 - a0)
        e = np.cross(ax, (0.0, 1.0, 0.0))
        n = 17
        for ph in (np.arange(n) + 0.5 * (row % 2)) / n * 2 * math.pi:
            d = math.cos(ph) * e + math.sin(ph) * np.array([0.0, 1.0, 0.0])
            p = base.cast(c, d[None], 0.8)[0]
            if np.isnan(p[0]) or p[0] > 0.30 - 0.10 * t or p[2] < 0.95:
                continue
            P.append(p)
    P = np.array(P)
    keep = []
    for i in range(len(P)):
        if all(np.linalg.norm(P[i] - P[j]) > 1.42 * r for j in keep):
            keep.append(i)
    P = P[keep]
    for p, n in zip(P, base.grad(P)):
        snail(K, p, n, r, hand=1 if p[1] > 0 else -1)


# ───────────────────────────────────────────────────────────── the base, the materials, the object
def _tiers(mb, prof, hx, hy, mat):
    """A block with a moulded profile [(inset, z), ...], bottom to top, mitred at the corners."""
    V = np.concatenate([[(sx * (hx - i), sy * (hy - i), z) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for i, z in prof])
    F = [(4 * j + a, 4 * j + (a + 1) % 4, 4 * j + 4 + (a + 1) % 4, 4 * j + 4 + a) for j in range(len(prof) - 1) for a in range(4)]
    F.append(tuple(range(4 * len(prof) - 4, 4 * len(prof))))
    mb.add(V, F, mat=mat)


def _base(mb, hx, hy, h, mat, cloth):
    """須彌座: foot, fillets, waist, a brocade cloth (material slot `cloth`, no scroll-work on it) laid over it corner-wise."""
    plain = (0.47, 0.47, 0.47, 1.0)
    k = h / 1.45
    prof = [(0.0, 0.0), (0.0, 0.17), (0.035, 0.20), (0.035, 0.36), (0.06, 0.385), (0.085, 0.43), (0.135, 0.48), (0.15, 0.50), (0.15, 0.80),
            (0.135, 0.82), (0.085, 0.87), (0.06, 0.92), (0.035, 0.945), (0.035, 1.13), (0.02, 1.145), (0.02, 1.27), (0.05, 1.29), (0.05, 1.45)]
    _tiers(mb, [(i, z * k) for i, z in prof], hx, hy, mat)
    # corner posts in the waist, cut like bamboo joints
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z0, z1, w in ((0.50, 0.80, 0.040), (0.50, 0.54, 0.052), (0.635, 0.665, 0.052), (0.76, 0.80, 0.052)):
                boxz(mb, sx * (hx - 0.155) - w, sy * (hy - 0.155) - w, z0 * k, sx * (hx - 0.155) + w, sy * (hy - 0.155) + w, z1 * k, mat=mat)
    sides = ((1, 0, hy, hx), (-1, 0, hy, hx), (0, 1, hx, hy), (0, -1, hx, hy))
    # lotus petals on the coves, turned down over the foot and up under the top
    for (nx, ny, half, off) in sides:
        n = max(3, int(round(2 * (half - 0.10) / 0.185)))
        w = 2 * (half - 0.10) / n
        for (za, zb, ia, ib) in ((0.50, 0.385, 0.150, 0.045), (0.80, 0.930, 0.150, 0.045)):
            u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 6), indexing='ij')
            wide = np.sqrt(np.clip(1 - np.clip((v - 0.35) / 0.65, 0, 1) ** 2.2, 0, 1))
            bul = 0.022 * (1 - u * u) * np.sin(math.pi * np.clip(v * 0.9 + 0.1, 0, 1)) + 0.012 * v
            for i in range(n):
                a = -half + 0.10 + (i + 0.5) * w + u * wide * w * 0.48
                o = off - (ia + (ib - ia) * v ** 1.4) + bul + 0.004
                P = np.stack([nx * o - ny * a, ny * o + nx * a, (za + (zb - za) * v) * k], -1)
                grid(mb, P, mat=mat, smooth=True, flip=zb < za)
    # a brocade cloth laid over it corner-wise: its points hang down the middle of each side, a tassel at the tip
    for (nx, ny, half, off) in sides:
        w = half * 0.70

        def at(a, z, t):
            o = off - 0.02 + t
            return (nx * o - ny * a, ny * o + nx * a, z * k)
        for (g, t, d) in ((1.0, 0.014, 0.0), (0.84, 0.024, 0.030), (0.76, 0.014, 0.045)):
            tri = [(-w * g, 1.272 - d), (w * g, 1.272 - d), (0.0, 1.272 - d - 0.44 * g)]
            q, i = np.array([at(a, z, t) for a, z in tri]), np.array([at(a, z, -0.07) for a, z in tri])
            mb.add(np.vstack([q, i]), [(0, 2, 1), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)], mat=cloth, col=plain)
        c, R = at(0.0, 1.130, 0.022), 0.072
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ring = [np.array([at(R * r_ * (1 + 0.10 * math.cos(6 * t_) * (r_ > 0.6)) * math.cos(t_), 1.130 + R * r_ * (1 + 0.10 * math.cos(6 * t_) * (r_ > 0.6)) * math.sin(t_) / k, h_) for t_ in a]) for r_, h_ in ((1.0, 0.014), (0.9, 0.030), (0.55, 0.020), (0.4, 0.034))]
        V = np.vstack(ring + [np.array([c]) + (0.014 * nx, 0.014 * ny, 0)])
        F = [(24 * j + i, 24 * j + (i + 1) % 24, 24 * j + 24 + (i + 1) % 24, 24 * j + 24 + i) for j in range(3) for i in range(24)] + [(72 + i, 72 + (i + 1) % 24, 96) for i in range(24)]
        mb.add(V, F, mat=cloth, smooth=True, col=plain)
        lathe(mb, [(0.0, 0.0), (0.020, 0.01), (0.026, 0.10), (0.014, 0.13), (0.022, 0.15), (0.0, 0.17)], n=8, c=at(0.0, (1.272 - 0.44) - 0.14 / k, 0.012), mat=cloth, col=plain)


def m_lion_base(name):
    """The base in the lion's own stone, a scroll of grass (捲草) cut into its two flat courses."""
    m = new_mat(name)
    b = NB(m.node_tree)
    p, g = b.coord('Object'), b.sep(b.coord('Normal'))          # (the object's own axes: the lions are turned)
    s = b.sep(p)
    u = b.mixf(b.math('GREATER_THAN', b.math('ABSOLUTE', g[0]), 0.7), s[0], s[1])
    L_, h = 0.36, None
    for zc in (0.28, 1.045):
        v = b.math('SUBTRACT', s[2], zc)
        i = b.math('FLOOR', b.math('DIVIDE', u, L_ / 2))
        sg = b.math('SUBTRACT', 1.0, b.math('MULTIPLY', 2.0, b.math('FLOORED_MODULO', i, 2.0)))
        du = b.math('SUBTRACT', u, b.math('MULTIPLY', b.math('ADD', i, 0.5), L_ / 2))
        dv = b.math('ADD', v, b.math('MULTIPLY', sg, 0.006))
        rho = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', du, du), b.math('MULTIPLY', dv, dv)))
        th = b.math('ARCTAN2', dv, du)
        curl = b.math('COSINE', b.math('ADD', b.math('MULTIPLY', th, sg), b.math('MULTIPLY', rho, 2 * math.pi / 0.036)))
        curl = b.math('MULTIPLY', b.maprange(curl, -0.2, 0.7, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(rho, 0.056, 0.064, 1.0, 0.0))
        vine = b.math('ABSOLUTE', b.math('SUBTRACT', v, b.math('MULTIPLY', 0.058, b.math('SINE', b.math('MULTIPLY', u, 2 * math.pi / L_)))))
        q = b.math('MULTIPLY', b.math('MAXIMUM', curl, b.maprange(vine, 0.007, 0.014, 1.0, 0.0)), b.maprange(b.math('ABSOLUTE', v), 0.072, 0.076, 1.0, 0.0))
        rim = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('ABSOLUTE', v), 0.0785)), 0.003, 0.006, 1.0, 0.0)
        q = b.math('MAXIMUM', q, rim)
        h = q if h is None else b.math('MAXIMUM', h, q)
    flat = b.math('MULTIPLY', b.maprange(b.math('ABSOLUTE', g[2]), 0.2, 0.3, 1.0, 0.0),
                  b.math('MAXIMUM', b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', s[2], 0.28)), 0.080, 0.082, 1.0, 0.0), b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', s[2], 1.045)), 0.080, 0.082, 1.0, 0.0)))
    h = b.mixf(flat, 1.0, h)
    n = b.noise(p, 2.2, 6, 0.62)
    # (as pale as the 華表 beside it, which is of the same quarry: two stops darker it was cast iron)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.66, 0.622, 0.54), (0.49, 0.46, 0.395))
    run = b.noise(b.vmath('MULTIPLY', p, (9.0, 9.0, 0.6)), 1.0, 4, 0.6)
    c = b.mixc(b.maprange(run, 0.50, 0.74, 0.0, 0.5), c, (0.22, 0.2, 0.165))
    c = b.mixc(b.math('MULTIPLY', b.math('SUBTRACT', 1.0, h), 0.72), c, (0.15, 0.136, 0.112))
    c = b.mixc(b.maprange(b.math('ADD', s[2], b.math('MULTIPLY', n, 0.25)), 0.12, 0.42, 0.6, 0.0), c, (0.19, 0.175, 0.145))
    b.out(b.principled(base=c, rough=0.72, normal=b.bump(h, 0.7, 0.012, normal=b.bump(b.noise(p, 34, 5, 0.65), 0.25, 0.006))))
    return m


def m_stone_lion(name):
    """White marble three hundred winters old in the smoke of a city: grey, blackened in the hollows and where the rain runs,
    clean on whatever hands have rubbed."""
    m = new_mat(name)
    b = NB(m.node_tree)
    p = b.coord('Object')
    cav = b.sep(b.attr('Col'))[0]
    n = b.noise(p, 2.2, 6, 0.62)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.7, 0.66, 0.575), (0.52, 0.488, 0.42))
    run = b.noise(b.vmath('MULTIPLY', p, (9.0, 9.0, 0.7)), 1.0, 4, 0.6)
    c = b.mixc(b.maprange(run, 0.50, 0.72, 0.0, 0.5), c, (0.24, 0.218, 0.18))
    # rain keeps the upper sides pale; under chin, belly and paws the soot stays
    nz = b.sep(b.coord('Normal'))[2]
    c = b.mixc(b.math('MULTIPLY', b.maprange(b.math('ADD', nz, b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 1.2)), 0.05, -0.55, 0.0, 0.7), b.maprange(b.sep(p)[2], 1.45, 1.6, 0.4, 1.0)), c, (0.165, 0.15, 0.124))
    c = b.mixc(b.maprange(cav, 0.50, 0.74, 0.0, 0.88), c, (0.105, 0.095, 0.078))
    c = b.mixc(b.maprange(cav, 0.44, 0.15, 0.0, 0.5), c, (0.8, 0.755, 0.655))
    # lichen in small grey-green crusts
    c = b.mixc(b.maprange(b.noise(p, 11.0, 5, 0.7), 0.66, 0.72, 0.0, 0.5), c, (0.20, 0.205, 0.165))
    b.out(b.principled(base=c, rough=0.72, normal=b.bump(b.noise(p, 34, 5, 0.65), 0.25, 0.006)))
    return m


def m_gilt_lion(name):
    """Fire-gilt bronze: gold on everything that stands out, worn to dark metal in streaks, tarnish in the hollows."""
    m = new_mat(name)
    b = NB(m.node_tree)
    p = b.coord('Object')
    cav = b.sep(b.attr('Col'))[0]
    n = b.noise(p, 3.0, 6, 0.65)
    c = b.mixc(b.maprange(n, 0.35, 0.65, 0, 1), (0.93, 0.62, 0.24), (0.72, 0.43, 0.15))
    worn = b.math('MAXIMUM', b.maprange(b.noise(b.vmath('MULTIPLY', p, (1.0, 1.0, 0.4)), 5.0, 5, 0.68), 0.60, 0.68, 0.0, 0.8), b.maprange(cav, 0.55, 0.85, 0.0, 0.92))
    c = b.mixc(worn, c, (0.085, 0.055, 0.03))
    b.out(b.principled(base=c, metal=b.maprange(worn, 0.0, 1.0, 1.0, 0.75), rough=b.math('ADD', b.maprange(n, 0.2, 0.8, 0.26, 0.44), b.math('MULTIPLY', worn, 0.2)),
                       normal=b.bump(b.noise(p, 26, 4, 0.6), 0.12, 0.006)))
    return m


def m_bronze_lion(name):
    """Old bronze: brown-black, green in the hollows, bright where it is touched."""
    m = new_mat(name)
    b = NB(m.node_tree)
    p = b.coord('Object')
    cav = b.sep(b.attr('Col'))[0]
    n = b.noise(p, 2.6, 6, 0.65)
    c = b.mixc(b.maprange(n, 0.35, 0.7, 0, 1), (0.20, 0.125, 0.06), (0.10, 0.075, 0.045))
    ver = b.math('MAXIMUM', b.maprange(cav, 0.55, 0.85, 0.0, 0.85), b.maprange(b.noise(b.vmath('MULTIPLY', p, (1.0, 1.0, 0.35)), 4.0, 5, 0.66), 0.58, 0.70, 0.0, 0.6))
    c = b.mixc(ver, c, (0.045, 0.075, 0.058))
    c = b.mixc(b.maprange(cav, 0.44, 0.16, 0.0, 0.6), c, (0.42, 0.27, 0.12))
    b.out(b.principled(base=c, metal=b.maprange(ver, 0.0, 1.0, 0.92, 0.35), rough=b.math('ADD', b.maprange(n, 0.2, 0.8, 0.32, 0.5), b.math('MULTIPLY', ver, 0.25)),
                       normal=b.bump(b.noise(p, 26, 4, 0.6), 0.12, 0.006)))
    return m


for _f in (m_stone_lion, m_gilt_lion, m_bronze_lion, m_lion_base):
    setattr(mats, _f.__name__, _f)

_CLAY = {}


def lion(name, material, male, C, scale=1.0, base=1.45):
    """The beast on its base with tonight's snow (facing +x, the ground at 0; for a smaller pair scale the whole).
    base 0: the beast alone."""
    if (male, 'raw') not in _CLAY:
        _CLAY[male, 'raw'] = lion_clay(male)
    if not base:
        K = _CLAY[male, 'raw']
        mb = MB()
        V, Q, cav = K.skin()
        mb.add(V * scale, Q, mat=0, smooth=True)
        if mats.SNOW['on']:
            V, Q, _ = K.snow(0.055).skin()
            mb.add(V * scale, Q, mat=1, smooth=True)
        return mb.obj(name, [mats.mat(material), mats.mat('snow')], C)
    if male not in _CLAY:
        K = _CLAY[male, 'raw']
        # the top of the base under it, so that the snow lies round its feet
        T = Clay.__new__(Clay)
        T.lo, T.vox, T.n, T.ax, T.F = K.lo, K.vox, K.n, K.ax, K.F.copy()
        T.add(brick((0.0, 0.0, -0.04), (1.185, 0.845, 0.045), 0.012), 0.01)
        _CLAY[male] = (K.skin(), T.snow(0.055).skin())
    (V, Q, cav), (Vs, Qs, _) = _CLAY[male]
    mb = MB()
    _base(mb, 1.24 * scale, 0.90 * scale, base, 1, 3)
    z = np.array([0.0, 0.0, base])
    col = np.stack([cav, cav, cav, np.ones_like(cav)], -1).astype(np.float32)
    mb.add(V * scale + z, Q, mat=0, smooth=True, col=col[Q.ravel()])
    if mats.SNOW['on']:
        mb.add(Vs * scale + z, Qs, mat=2, smooth=True, col=(1.0, 1.0, 1.0, 1.0))
    return mb.obj(name, [mats.mat(material), mats.mat('lion_base'), mats.mat('snow'), mats.mat('stone_lion')], C)


def lions(name, material, x, y, C, z=0.0, scale=1.0):
    """The pair either side of the way at x = 0, looking south: he to the east, she to the west."""
    from .core import instance, quat_z, proto_coll
    from .dressing import _p
    for male in (True, False):
        k = f"{material}_{'m' if male else 'f'}"
        ob = _p(('lion', k), lambda: lion('proto_' + k, material, male, proto_coll()))
        instance(f"{name}_{'m' if male else 'f'}", ob, np.array([[x if male else -x, y, z]]), quat_z(np.array([-math.pi / 2])), np.array([scale]), C)


# ── lake stones
def lake_stone_clay(seed=0, vox=0.022):
    """A lake stone (太湖石) stood on end: slender, furrowed, eaten through and through by the water; heavier above than below."""
    from .core import rng
    r = rng(640 + seed)
    h = (2.45, 2.0, 2.9)[seed % 3]
    K = Clay((-1.2, -0.75, -0.3), (1.2, 0.75, h + 0.42), vox)
    n = 12
    cx = np.cumsum(r.normal(0, 0.12, n))
    cx = cx - np.linspace(cx[0], cx[-1], n) * 0.7 - cx[0] * 0.3
    zc = 0.1 + (h - 0.32) * np.linspace(0, 1, n)
    at = lambda z: float(np.interp(z, zc, cx))  # noqa: E731
    for i in range(n):
        t = i / (n - 1)
        w = (0.27 + 0.27 * math.sin(math.pi * (0.12 + 0.72 * t)) + 0.1 * (t > 0.55)) * r.uniform(0.8, 1.25)
        K.add(ell((cx[i], r.normal(0, 0.05), zc[i]), (w, w * r.uniform(0.5, 0.68), 0.2 * r.uniform(0.9, 1.5)), yaw=r.normal(0, 0.35), pitch=r.normal(0, 0.4)), 0.1)
    # horns and ears that curl off it
    for j in range(8):
        z = r.uniform(0.25, 1.0) * (h - 0.3)
        s = 1 if j % 2 else -1
        a = np.array([at(z) + s * 0.3, r.normal(0, 0.1), z])
        K.add(tube(curve([a, a + (s * r.uniform(0.1, 0.24), r.normal(0, 0.06), r.uniform(0.02, 0.2)), a + (s * r.uniform(0.12, 0.34), r.normal(0, 0.1), r.uniform(0.2, 0.42))], 4),
                   np.linspace(r.uniform(0.13, 0.19), r.uniform(0.04, 0.07), 9)), 0.09)
    # holes right through it, large and small, and hollows that did not get so far
    for j in range(13):
        z = r.uniform(0.14, 0.95) * (h - 0.15)
        q = r.uniform(0.05, 0.09) if j > 4 else r.uniform(0.09, 0.16)
        K.cut(ell((at(z) + r.uniform(-0.36, 0.36), 0.0, z), (q, 1.0, q * r.uniform(1.0, 2.0)), yaw=r.normal(0, 0.4)), 0.07)
    for j in range(44):
        z, s = r.uniform(0.05, 1.0) * h, 1 if j % 2 else -1
        q = r.uniform(0.06, 0.15)
        K.cut(ell((at(z) + r.uniform(-0.5, 0.5), s * r.uniform(0.2, 0.36), z), (q, q * 0.9, q * r.uniform(1.0, 2.2)), yaw=r.normal(0, 0.4)), 0.05)
    ph = r.uniform(0, 6.28, 4)
    K.carve(lambda x, y, z: 0.013 * np.sin(17 * x + 2.2 * np.sin(2.9 * z + ph[0]) + ph[1]) * np.sin(13 * y + 1.7 * np.sin(4.1 * z + ph[2]) + ph[3])
            + 0.01 * np.sin(31 * x + 9 * y + 2.0 * np.sin(9 * z)) * np.sin(23 * z + 7 * x), (-1.2, -0.75, -0.1), (1.2, 0.75, h + 0.4))
    # its skin is all cups that the waves have ground out of it, side by side, with a sharp rim between one and the next
    # (smooth from hole to hole it was blown up out of plastic)
    a, b, c = _grain(r, 0.27, 1.7), _grain(r, 0.125, 1.5), _grain(r, 0.06, 1.2)

    def skin(x, y, z):                                       # (the grain turned askew and bent, or its cells stand in rows)
        w = 0.05 * np.sin(6.1 * z + 3.0 * x) + 0.04 * np.sin(9.7 * x - 7.3 * y)
        p, q, s = 0.8 * x + 0.36 * y + 0.48 * z + w, -0.6 * x + 0.48 * y + 0.64 * z - 0.7 * w, -0.8 * y + 0.6 * z + 0.5 * w
        return 0.045 * a(p, q, s) + 0.048 * np.clip(0.42 - np.abs(b(p, q, s)), 0.0, 0.42) / 0.42 - 0.02 + 0.01 * c(p, q, s)
    K.carve(skin, (-1.2, -0.75, -0.1), (1.2, 0.75, h + 0.4))
    return K.whole()


def chunk(c, r, rg, n=7, yaw=0.0):
    """A quarried or split stone: a few flat faces about c, its half sizes r, the top one not quite level."""
    c, r = np.asarray(c, float), np.asarray(r, float)
    N, D = [], []
    for i in range(n):
        a, t = yaw + 2 * math.pi * (i + rg.uniform(-0.3, 0.3)) / n, rg.normal(0.05, 0.2)
        N.append((math.cos(a) * math.cos(t), math.sin(a) * math.cos(t), math.sin(t)))
        D.append(rg.uniform(0.74, 1.0))
    for s_, w in ((1.0, 0.24), (-1.0, 0.1)):
        a, t = rg.uniform(0, 6.28), abs(rg.normal(0, w))
        N.append((math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), s_ * math.cos(t)))
        D.append(rg.uniform(0.85, 1.0))
    k = float(r.min())

    def f(x, y, z):
        q = ((x - c[0]) / r[0], (y - c[1]) / r[1], (z - c[2]) / r[2])
        d = -1e9
        for m, e in zip(N, D):
            d = np.maximum(d, m[0] * q[0] + m[1] * q[1] + m[2] * q[2] - e)
        return d * k
    return f, c - r * 1.35, c + r * 1.35


def _grain(r, size, tall=1.0):
    """Smooth random values, -1 to 1, that change over `size` metres (`tall` times as much upward)."""
    A = r.uniform(-1, 1, (64, 64, 64)).astype(np.float32)

    def f(x, y, z):
        out = 0.0
        P = [np.asarray(c, np.float32) / s + 32.0 for c, s in ((x, size), (y, size), (z, size * tall))]
        I = [np.floor(p).astype(int) for p in P]
        W = [(p - i) for p, i in zip(P, I)]
        W = [w * w * w * (w * (w * 6 - 15) + 10) for w in W]
        for c in range(8):
            d = [(c >> k) & 1 for k in range(3)]
            w = 1.0
            for k in range(3):
                w = w * (W[k] if d[k] else 1 - W[k])
            out = out + w * A[(I[0] + d[0]) % 64, (I[1] + d[1]) % 64, (I[2] + d[2]) % 64]
        return out
    return f


def crag_clay(rx=15.0, ry=9.0, h=10.6, seed=5, vox=0.16):
    """An artificial hill of lake stone (堆秀山): stones laid and wedged on one another till they are one steep mass, in broken storeys
    with ledges between, cleft from top to bottom, a flat place on its crown."""
    from .core import rng
    r = rng(730 + seed)
    K = Clay((-rx - 2.4, -ry - 2.4, -0.5), (rx + 2.4, ry + 2.4, h + 4.0), vox)
    m = 6
    for k in range(m):                                           # the core, storey on storey, that no gap goes through
        q, z = 0.9 - 0.52 * (k / (m - 1)) ** 0.8, h * k / m
        K.add(ell((0.0, 0.0, z), (q * rx, q * ry, h / m * 1.05)), 0.4)
    for k in range(m):
        t = k / (m - 1)
        q, z = 0.97 - 0.53 * t ** 0.85, h * k / m
        n = int(34 - 17 * t)
        ph = r.uniform(0, 6.28)
        for i in range(n):
            a = ph + 2 * math.pi * (i + r.uniform(-0.35, 0.35)) / n
            e = q * r.uniform(0.86, 1.05)
            hz = h / m * r.uniform(0.45, 1.15) * (1.5 if r.random() < 0.16 else 1.0)
            w = r.uniform(0.9, 2.1) * (1.08 - 0.25 * t)
            K.add(chunk((e * rx * math.cos(a), e * ry * math.sin(a), z + 0.75 * hz), (w, w * r.uniform(0.6, 0.95), hz), r, n=int(r.integers(5, 9)), yaw=r.uniform(0, 6.28)),
                  r.uniform(0.05, 0.16))
            if r.random() < 0.55:                                # and a smaller one wedged beside it
                e2, a2 = e * r.uniform(0.96, 1.06), a + r.normal(0, 0.08)
                K.add(chunk((e2 * rx * math.cos(a2), e2 * ry * math.sin(a2), z + r.uniform(0.0, 1.6) * hz), (0.5 * w, 0.42 * w, 0.4 * hz), r, n=6, yaw=r.uniform(0, 6.28)), 0.05)
    # clefts where the rain runs, and hollows the water ate
    for i in range(70):
        a, z = r.uniform(0, 6.28), r.uniform(0.05, 0.85) * h
        e = r.uniform(0.7, 1.05) * (0.97 - 0.53 * z / h)
        K.cut(ell((e * rx * math.cos(a), e * ry * math.sin(a), z), (r.uniform(0.8, 1.6), r.uniform(0.1, 0.24), r.uniform(0.7, 2.4)),
                  yaw=a + r.normal(0, 0.3), pitch=r.normal(0, 0.25)), 0.1)
    ph = r.uniform(0, 6.28, 6)
    # (furrows run down the stone, wandering; crossed waves of one length were the dimples of a golf ball)
    K.carve(lambda x, y, z: 0.045 * np.sin(2.3 * x + 1.9 * y + 2.6 * np.sin(0.7 * z + ph[0]) + 1.8 * np.sin(0.9 * x - 1.3 * y + ph[1]))
            + 0.03 * np.sin(5.1 * y - 3.4 * x + 2.1 * np.sin(1.3 * z + ph[2]) + 1.5 * np.sin(2.2 * x + ph[3])),
            (-rx - 2.2, -ry - 2.2, 0.0), (rx + 2.2, ry + 2.2, h + 3.6))
    # the stone itself: no face of it is flat.  Swells and hollows as tall as a man, sharp-edged cups the water ate, and a rough skin
    a, b, c = _grain(r, 1.15, 1.7), _grain(r, 0.62, 1.5), _grain(r, 0.36)
    K.carve(lambda x, y, z: 0.32 * a(x, y, z) + 0.24 * np.clip(0.34 - np.abs(b(x, y, z)), 0.0, 0.34) / 0.34 - 0.08 + 0.06 * c(x, y, z),
            (-rx - 2.2, -ry - 2.2, 0.0), (rx + 2.2, ry + 2.2, h + 3.6))
    return K.whole()


def crag(name, x, y, C, **kw):
    """One of them at (x, y), with the night's snow on its ledges."""
    K = crag_clay(**kw)
    at, mb = np.array([x, y, 0.0]), MB()
    V, Q, cav = K.skin()
    mb.add(V + at, Q, mat=0, smooth=True, col=np.stack([cav, cav, cav, np.ones_like(cav)], -1).astype(np.float32)[Q.ravel()])
    if mats.SNOW['on']:
        V, Q, _ = K.snow(0.34).skin()
        mb.add(V + at, Q, mat=1, smooth=True, col=(1.0, 1.0, 1.0, 1.0))
    return mb.obj(name, [mats.mat('crag_stone'), mats.mat('snow')], C)


def _settled(V, Q, K, least=60):
    """Of a layer of snow (points V, quads Q) only the pieces that lie on the solid K, and none smaller than a hand."""
    Q = np.asarray(Q)
    p = np.arange(len(V))
    while True:
        m, q = p[Q].min(1), p.copy()
        for k in range(Q.shape[1]):
            np.minimum.at(q, Q[:, k], m)
        q = q[q]
        if (q == p).all():
            break
        p = q
    n, d = np.bincount(p, minlength=len(V)), np.full(len(V), 1e9)
    np.minimum.at(d, p, K.at(V))
    good = (n >= least) & (d < 0.3 * K.vox)
    Q = Q[good[p[Q[:, 0]]]]
    u, Q = np.unique(Q, return_inverse=True)
    return V[u], Q.reshape(-1, 4)


def lake_stones(name, P, yaw, C, seed=0, scale=1.0):
    """Lake stones on carved white marble bases at P (n, 3), the broad side to yaw; tonight's snow on their shoulders and round
    their feet."""
    from .core import instance, quat_z, proto_coll
    from .dressing import _p
    P = np.asarray(P, float).reshape(-1, 3)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(P),))

    def make(v):
        def f():
            K = lake_stone_clay(v)
            hx, hy, h = 0.98, 0.66, 0.66
            T = Clay.__new__(Clay)
            T.lo, T.vox, T.n, T.ax, T.F = K.lo, K.vox, K.n, K.ax, K.F.copy()
            T.add(brick((0.0, 0.0, -0.14), (hx - 0.05, hy - 0.05, 0.14), 0.012), 0.01)
            mb = MB()
            k = h / 1.45
            _tiers(mb, [(i, z * k) for i, z in ((0.0, 0.0), (0.0, 0.19), (0.04, 0.22), (0.04, 0.38), (0.07, 0.42), (0.13, 0.5), (0.145, 0.52), (0.145, 0.82), (0.13, 0.84), (0.07, 0.93),
                                                (0.04, 0.96), (0.04, 1.14), (0.0, 1.17), (0.0, 1.42), (0.012, 1.45))], hx, hy, 1)
            V, Q, cav = K.skin()
            z = np.array([0.0, 0.0, h])
            mb.add(V + z, Q, mat=0, smooth=True, col=np.stack([cav, cav, cav, np.ones_like(cav)], -1).astype(np.float32)[Q.ravel()])
            if mats.SNOW['on']:
                V, Q, _ = T.snow(0.13).skin()
                V, Q = _settled(V, Q, T)
                mb.add(V + z, Q, mat=2, smooth=True, col=(1.0, 1.0, 1.0, 1.0))
            return mb.obj(f'proto_lake_stone_{v}', [mats.mat('lake_stone'), mats.mat('marble'), mats.mat('snow')], proto_coll())
        return f
    for v in range(3):
        sel = (np.arange(len(P)) + seed) % 3 == v
        if sel.any():
            instance(f'{name}_{v}', _p(('lake_stone', v), make(v)), P[sel], quat_z(yaw[sel]), np.full(int(sel.sum()), float(scale)), C)
