"""The flames in the braziers, drawn for every frame of the film.

A flame is another one in every frame, and most frames are made from key frames a second apart (inbetween.py): mixed from two of
them it would not flicker but melt.  So render_film.py --keys puts the flames out (their light stays) and writes down where the
braziers stand, and here they are drawn into the finished frames: the same tubes of fire as in the scene, seen along the same lines of
sight, by the same recipe (fc/dressing.py: FLAMES, m_brazier_flame), behind whatever stands before them.  And their light on what is
round about them, which is in the key frames, is made to waver with them."""
from math import floor, sqrt

import cv2
import numpy as np
from numba import njit

import warp
from keyframes import camera

F = np.float32
fast = njit(nogil=True, cache=True, fastmath={'contract', 'arcp', 'nsz', 'reassoc'})

SPEED = 0.1                         # how far the fire has climbed from one frame to the next (its material: now)
GAIN = np.array([1.65, 1.8, 5.2], F)         # what the exposure and the grade of the film make of its colours (linear light, red green blue; measured)
GLOW = 0.05                         # how much of it the lens spreads round about
WAVER = 0.09                        # how much the light of the fire on the things about it comes and goes


@fast
def _hash(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 1440662683) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return n ^ (n >> 16)


@fast
def _grad(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (-u if h & 1 else u) + (-v if h & 2 else v)


@fast
def _noise(x, y, z, octaves, rough):
    """Perlin's noise, `octaves` of it on top of one another, 0..1: what Blender's node gives, but for the numbers it starts from."""
    tot, amp, most = 0.0, 1.0, 0.0
    for _ in range(octaves):
        i, j, k = int(floor(x)), int(floor(y)), int(floor(z))
        a, b, c = x - i, y - j, z - k
        u, v, w = a * a * a * (a * (a * 6 - 15) + 10), b * b * b * (b * (b * 6 - 15) + 10), c * c * c * (c * (c * 6 - 15) + 10)
        n = 0.0
        for dk in (0, 1):
            for dj in (0, 1):
                g0, g1 = _grad(_hash(i, j + dj, k + dk), a, b - dj, c - dk), _grad(_hash(i + 1, j + dj, k + dk), a - 1, b - dj, c - dk)
                n += (g0 + u * (g1 - g0)) * (v if dj else 1 - v) * (w if dk else 1 - w)
        tot, most = tot + 0.982 * amp * n, most + amp
        amp, x, y, z = amp * rough, 2 * x, 2 * y, 2 * z
    return 0.5 * tot / most + 0.5


@fast
def _map(v, a, b, c, d):
    t = (v - a) / (b - a)
    return c + (d - c) * min(max(t, 0.0), 1.0)


@fast
def _fire(s, t, seed, now):
    """The fire where the line of sight passes its axis at s (-1..1, the edges of the tube), t of its height up: cover, red, green, blue."""
    lick = _noise(s * 0.7, 2.1 * t - now, seed, 3, 0.5) - 0.5
    q = s + lick * _map(t, 0.05, 1.0, 0.15, 2.1)
    n = _noise(q * 2.7, 1.9 * t - 1.25 * now, seed + 9.0, 4, 0.55)
    c = 1 - abs(q) / _map(t, 0.0, 1.0, 0.8, 0.24) + (n - 0.5) * _map(t, 0.0, 0.45, 0.9, 3.3) - 1.05 * t * t
    if c <= 0:
        return 0.0, 0.0, 0.0, 0.0
    d = min(c / 1.2, 1.0)                                          # (it has no edge: with a quicker one it was cut out of paper)
    d = d * d * (3 - 2 * d) * (1 - s ** 6) * _map(t, 0.0, 0.1, 0.25, 1.0) * _map(t, 0.8, 1.0, 1.0, 0.0) * 1.6
    h = _map(c, 0.1, 1.05, 0.0, 1.0) - 0.3 * t
    a, b = _map(h, 0.0, 0.42, 0.0, 1.0), _map(h, 0.42, 0.9, 0.0, 1.0)
    k = _map(h - 0.35 * t, 0.38, 0.8, 0.0, 1.0)                  # (its heart, low over the coals: yellow going to white)
    k = k * k * (3 - 2 * k)
    e = _map(h, 0.0, 0.9, 0.42, 1.25) + 3.2 * k
    r, g, bl = 0.8 + 0.2 * a, 0.07 + 0.185 * a, 0.003 + 0.007 * a
    r, g, bl = r + (1.0 - r) * b, g + (0.53 - g) * b, bl + (0.05 - bl) * b
    return min((0.62 + 0.12 * k) * d, 1.0), e * (r + (1.0 - r) * k), e * (g + (0.8 - g) * k), e * (bl + (0.3 - bl) * k)


@fast
def draw(front, x0, y0, W, H, R, C, f, tubes, now, out, near):
    """Lay the tubes of fire (x, y, foot, radius, height, seed; the farthest first) on `out` (light times cover in blue, green, red, and
    cover), the part of the picture (W x H) that begins at (x0, y0), wherever nothing nearer stands (front: the nearness of what is seen there).
    near: takes the nearness of the fire."""
    h, w = front.shape
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    for i in range(len(tubes)):
        ax, ay, z0, rad, hgt, seed = tubes[i]
        dx, dy = ax - C[0], ay - C[1]
        for v in range(h):
            for u in range(w):
                X, Y = (u + x0 - cx) / f, (cy - v - y0) / f
                # the line of sight in the world, for one metre ahead
                p = R[0, 0] * X + R[0, 1] * Y - R[0, 2]
                q = R[1, 0] * X + R[1, 1] * Y - R[1, 2]
                k = p * p + q * q
                m = p * dx + q * dy
                side = p * dy - q * dx
                g = rad * rad * k - side * side
                if g <= 0 or m <= 0:
                    continue
                d = (m - sqrt(g)) / k                       # (how far ahead it meets the near wall of the tube)
                if d <= 0.3 or front[v, u] * d > 1.0:
                    continue
                t = (C[2] + d * (R[2, 0] * X + R[2, 1] * Y - R[2, 2]) - z0) / hgt
                if t <= 0 or t >= 1:
                    continue
                a, r, gr, b = _fire(side / (rad * sqrt(k)), t, seed, now)
                if a > 0:
                    out[v, u, 0] = out[v, u, 0] * (1 - a) + a * b
                    out[v, u, 1] = out[v, u, 1] * (1 - a) + a * gr
                    out[v, u, 2] = out[v, u, 2] * (1 - a) + a * r
                    out[v, u, 3] = out[v, u, 3] * (1 - a) + a
                    if a > 0.15:
                        near[v, u] = 1.0 / d


@fast
def spot(lay, front, x, y, s, near, r, g, b):
    """One speck of light (red, green, blue in its middle) of width s at (x, y), unless something stands before it there."""
    h, w = front.shape
    m = int(3 * s) + 1
    for v in range(max(int(y) - m, 0), min(int(y) + m + 2, h)):
        for u in range(max(int(x) - m, 0), min(int(x) + m + 2, w)):
            if front[v, u] <= near:
                k = F(np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * s * s)))
                lay[v, u, 0] += k * b
                lay[v, u, 1] += k * g
                lay[v, u, 2] += k * r


@fast
def light(im, lay, most, linear, srgb):
    """The light behind the display values im (Khronos PBR Neutral, sRGB; see warp.shade), covered as far as lay[..., 3] says and with lay[..., :3] added."""
    h, w = lay.shape[:2]
    for v in range(h):
        for u in range(w):
            a = lay[v, u, 3]
            if a < F(0.0005) and lay[v, u, 2] < F(0.0005):
                continue
            r0, r1, r2 = warp._open(warp._at(linear, im[v, u, 0]), warp._at(linear, im[v, u, 1]), warp._at(linear, im[v, u, 2]), most)
            k = F(1.0) - a
            r0, r1, r2 = warp._close(r0 * k + lay[v, u, 0], r1 * k + lay[v, u, 1], r2 * k + lay[v, u, 2])
            im[v, u, 0] = warp._at(srgb, F(sqrt(max(r0, F(0.0)))))
            im[v, u, 1] = warp._at(srgb, F(sqrt(max(r1, F(0.0)))))
            im[v, u, 2] = warp._at(srgb, F(sqrt(max(r2, F(0.0)))))


@fast
def waver(im, near, R, C, f, fires, by, linear, k):
    """How much brighter or darker (k) each pixel becomes when the light of the fires (x, y, z) changes by the shares `by`: only what
    is near one and lit warm by it."""
    H, W = near.shape
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    for i in range(len(fires)):
        # the part of the picture within five metres of it
        px, py, pz = fires[i, 0] - C[0], fires[i, 1] - C[1], fires[i, 2] - C[2]
        far = -(R[0, 2] * px + R[1, 2] * py + R[2, 2] * pz)
        if far < -4.0:
            continue
        u0, u1, v0, v1 = 0, W, 0, H
        if far > 6.0:
            x, y = (R[0, 0] * px + R[1, 0] * py + R[2, 0] * pz) / far * f + cx, cy - (R[0, 1] * px + R[1, 1] * py + R[2, 1] * pz) / far * f
            g = 5.0 / (far - 5.0) * f
            u0, u1, v0, v1 = max(int(x - g), 0), min(int(x + g) + 1, W), max(int(y - g), 0), min(int(y + g) + 1, H)
        for v in range(v0, v1):
            for u in range(u0, u1):
                w = near[v, u]
                if w <= 0:
                    continue
                X, Y, d = (u - cx) / f, (cy - v) / f, 1.0 / w
                a = C[0] + d * (R[0, 0] * X + R[0, 1] * Y - R[0, 2]) - fires[i, 0]
                b = C[1] + d * (R[1, 0] * X + R[1, 1] * Y - R[1, 2]) - fires[i, 1]
                c = C[2] + d * (R[2, 0] * X + R[2, 1] * Y - R[2, 2]) - fires[i, 2]
                q = a * a + b * b + c * c
                if q > 25.0:
                    continue
                r, bl = warp._at(linear, im[v, u, 2]), warp._at(linear, im[v, u, 0])
                warm = min(max((r - bl) / (r + bl + F(1e-4)) * 1.6, 0.0), 1.0)          # (moonlight does not waver)
                k[v, u] += F(by[i] * warm * (1 - q / 25.0) / (1 + 0.12 * q))


class Fires:
    """The braziers of one shot.  at: x, y, z of the foot and the turn of each; flames: x, y, foot, radius and height of those in each."""

    def __init__(self, at, flames):
        self.at = np.asarray(at, float).reshape(-1, 4)
        T = []
        for n, (x, y, z, a) in enumerate(self.at):
            c, s = np.cos(a), np.sin(a)
            T.append(np.array([(x + c * q[0] - s * q[1], y + s * q[0] + c * q[1], z + q[2], q[3], q[4], 7.31 * (k + 0.5) + 61.0 * ((0.37 + 0.618 * n) % 1.0)) for k, q in enumerate(flames)]))
        self.tubes = np.array(T).reshape(-1, len(flames), 6)

    def sparks(self, n, f):
        """The sparks over fire n at frame f: (where each is, how bright it still is).  They come singly and now and then a few at once, are carried
        up in a curl with the heat, away over the men's heads with the wind, and are out in a second or two."""
        out = []
        for j in range(18):
            r = np.random.default_rng((77, n, j))
            life, every, since = r.uniform(18, 44), r.uniform(60, 190), r.uniform(0, 190)
            turn, age = divmod(f + since, every)
            if age > life:
                continue
            r = np.random.default_rng((78, n, j, int(turn)))
            t, a = age / life, r.uniform(0, 2 * np.pi)
            h = r.uniform(0.7, 1.9) * (1 - (1 - t) ** 1.5)
            q = r.uniform(0.0, 0.3)
            curl = r.uniform(0.02, 0.11) * (0.3 + t)
            w = a + r.choice((-1, 1)) * r.uniform(3.0, 8.0) * t
            p = self.at[n, :3] + (q * np.cos(a) + curl * np.cos(w) + 0.16 * h * t, q * np.sin(a) + curl * np.sin(w) - 0.2 * h * t, 1.0 + h)
            out.append((p, (1 - t) ** 1.2 * (0.75 + 0.25 * np.sin(1.7 * age + a))))
        return out

    def glimmer(self, f):
        """How far the light of each fire is from its mean at frame f, -1..1: quick and uneven."""
        return np.array([2.6 * (_noise(0.21 * f, 7.7 * n, 3.3, 3, 0.6) - 0.5) for n in range(len(self.at))])

    def __call__(self, im, near, cam, f):
        """Draw them on the picture im (blue, green, red; as seen on a display), whose nearness is `near`, for the camera `cam` at frame f.
        Returns the nearness of the flames, 0 where there are none."""
        H, W = near.shape
        R, C, fo = camera(cam, W)
        q = (self.at[:, :3] + (0.0, 0.0, 1.0) - C) @ R
        on = -q[:, 2] > 1.0
        out = np.zeros((1, 1), F)
        if not on.any():
            return out
        k = np.ones((H, W), F)
        waver(im, near, R, C, fo, self.at[on, :3] + (0.0, 0.0, 0.95), WAVER * self.glimmer(f)[on], warp.LINEAR, k)
        warp.shade(im, k, F(0.9995), warp.LINEAR, warp.SRGB)
        for i in sorted(np.nonzero(on)[0], key=lambda i: q[i, 2]):                    # the farthest first
            far = -q[i, 2]
            x, y, g = q[i, 0] / far * fo + (W - 1) / 2, (H - 1) / 2 - q[i, 1] / far * fo, fo / far
            if 0.7 * g < 0.6:                              # (a spark: the glow on the coals does for it)
                continue
            pad = int(0.8 * g) + 2                         # (room for its glow)
            x0, x1, y0, y1 = max(int(x - 0.6 * g) - pad, 0), min(int(x + 0.6 * g) + pad, W), max(int(y - 0.6 * g) - pad, 0), min(int(y + 0.5 * g) + pad, H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            T = self.tubes[i]
            T = T[np.argsort(-np.hypot(T[:, 0] - C[0], T[:, 1] - C[1]))]
            lay, his = np.zeros((y1 - y0, x1 - x0, 4), F), np.zeros((y1 - y0, x1 - x0), F)
            draw(near[y0:y1, x0:x1], x0, y0, W, H, R, C, float(fo), T, SPEED * f, lay, his)
            lay = cv2.GaussianBlur(lay, (0, 0), 0.6)
            lay[..., :3] *= GAIN[::-1]
            for back in (0.0, 0.12, 0.24, 0.36, 0.48):                             # (as long as the shutter is open)
                for p, still in self.sparks(i, f - 0.24 + back):
                    e = (p - C) @ R
                    d = -e[2]
                    if d > 0.5:
                        s = max(0.0035 * fo / d, 0.5)
                        k = 0.2 * still * min(1.0, (0.0035 * fo / d / 0.5) ** 2)
                        spot(lay, near[y0:y1, x0:x1], float(e[0] / d * fo + (W - 1) / 2 - x0), float((H - 1) / 2 - e[1] / d * fo - y0), float(s), float(1.0 / d), 9.0 * k, 3.6 * k, 0.7 * k)
            # what the lens spreads of it: a small bright rim and a wide faint one
            for s, share in ((0.05, 0.6), (0.22, 0.4)):
                lay[..., :3] += cv2.GaussianBlur(lay[..., :3], (0, 0), max(s * g, 0.8)) * F(GLOW * share)
            light(im[y0:y1, x0:x1], lay, F(0.985), warp.LINEAR, warp.SRGB)         # (what has burnt out to white says little about how bright it is)
            if out.shape != near.shape:
                out = np.zeros((H, W), F)
            np.maximum(out[y0:y1, x0:x1], his, out=out[y0:y1, x0:x1])
        return out
