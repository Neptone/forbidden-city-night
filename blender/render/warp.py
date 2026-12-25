"""The loops of inbetween.py that go over every pixel, compiled (numba): carrying the depth of a key frame to another moment,
fetching its colours from there, mixing what several key frames show, and smearing it all along its way.  A 4K picture has eight
million pixels, and each of them is looked up some thirty times for every frame of the film."""
from math import floor, sqrt

import numpy as np
from numba import njit

F = np.float32
fast = njit(nogil=True, cache=True, fastmath={'contract', 'arcp', 'nsz', 'reassoc'})


def pose(a, b):
    """From camera a to camera b (keyframes.camera): turn, shift and the two focal lengths, for the loops below."""
    (Ra, Ca, fa), (Rb, Cb, fb) = a, b
    return (Rb.T @ Ra).astype(F), (Rb.T @ (Ca - Cb)).astype(F), F(fa), F(fb)


@fast
def _goes(M, t, fa, fb, cx, cy, u, v, w):
    """Where a point of nearness w on pixel (u, v) of camera a is seen by camera b, and how much farther off (0 or less: behind it)."""
    X, Y = (u - cx) / fa, (cy - v) / fa
    s = -(M[2, 0] * X + M[2, 1] * Y - M[2, 2] + w * t[2])
    d = F(1.0) / (s if s > F(0.02) else F(1.0))
    x = fb * (M[0, 0] * X + M[0, 1] * Y - M[0, 2] + w * t[0]) * d + cx
    y = cy - fb * (M[1, 0] * X + M[1, 1] * Y - M[1, 2] + w * t[1]) * d
    return x, y, s


@fast
def _cubic(x):
    """The four weights of a cubic (a = -0.75, OpenCV's) at fraction x."""
    a = F(-0.75)
    y = x + F(1.0)
    z = F(1.0) - x
    w0 = ((a * y - F(5.0) * a) * y + F(8.0) * a) * y - F(4.0) * a
    w1 = ((a + F(2.0)) * x - (a + F(3.0))) * x * x + F(1.0)
    w2 = ((a + F(2.0)) * z - (a + F(3.0))) * z * z + F(1.0)
    return w0, w1, w2, F(1.0) - w0 - w1 - w2


@fast
def splat(w, free, M, t, fa, fb):
    """The nearness of the pixels `free` of camera a as camera b sees it: for each of its pixels the nearest thing that falls on it, -1
    where there is none.  Hairline cracks, where a surface is stretched, are closed."""
    H, W = w.shape
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    out = np.full((H, W), F(-1.0), np.float32)
    for v in range(H):
        for u in range(W):
            if not free[v, u]:
                continue
            k = w[v, u]
            x, y, s = _goes(M, t, fa, fb, cx, cy, F(u), F(v), k)
            if s <= F(0.02) or not (x > F(-1.0) and x < W and y > F(-1.0) and y < H):
                continue
            k = k / s
            i, j = int(floor(x)), int(floor(y))
            for q in (j, j + 1):
                if q < 0 or q >= H:
                    continue
                for p in (i, i + 1):
                    if p >= 0 and p < W and out[q, p] < k:
                        out[q, p] = k
    _cracks(out)
    return out


@fast
def _cracks(out):
    """Twice: a gap (-1) with six known pixels or more round it takes their mean."""
    H, W = out.shape
    for _ in range(2):
        n = 0
        for v in range(H):
            for u in range(W):
                n += out[v, u] < 0
        if n == 0:
            return
        at, val, m = np.empty(n, np.int64), np.empty(n, np.float32), 0
        for v in range(H):
            for u in range(W):
                if out[v, u] >= 0:
                    continue
                k, tot = 0, F(0.0)
                for dv in (-1, 0, 1):
                    q = min(max(v + dv, 0), H - 1)
                    for du in (-1, 0, 1):
                        a = out[q, min(max(u + du, 0), W - 1)]
                        if a >= 0:
                            k += 1
                            tot += a
                if k > 5:
                    at[m], val[m] = v * W + u, tot / k
                    m += 1
        for i in range(m):
            out[at[i] // W, at[i] % W] = val[i]


@fast
def fetch(im, sure, own, near, M, t, fa, fb):
    """The picture that goes with splat()'s nearness: every pixel looked up where the key frame shows it.  (M, t, ...: from the new
    camera to the key frame's.)  Returns the picture, how far each pixel is to be trusted, and (own given) how far it lies in the
    part of the key frame that is rendered more often.  What lies outside the key frame becomes -1 in `near`."""
    H, W = near.shape
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    out, trust = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    part = np.zeros((H, W) if own is not None else (1, 1), np.float32)
    for v in range(H):
        for u in range(W):
            k = near[v, u]
            if k < 0:
                continue
            x, y, s = _goes(M, t, fa, fb, cx, cy, F(u), F(v), k)
            if s <= F(0.02) or not (x > F(-0.6) and x < W - F(0.4) and y > F(-0.6) and y < H - F(0.4)):
                near[v, u] = F(-1.0)
                continue
            i, j = int(floor(x)), int(floor(y))
            fx, fy = x - F(i), y - F(j)
            c0, c1, c2 = F(0.0), F(0.0), F(0.0)
            if i >= 1 and j >= 1 and i < W - 2 and j < H - 2:
                X, Y = _cubic(fx), _cubic(fy)
                for q in range(4):
                    r0, r1, r2 = F(0.0), F(0.0), F(0.0)
                    for p in range(4):
                        g = X[p]
                        r0 += g * im[j + q - 1, i + p - 1, 0]
                        r1 += g * im[j + q - 1, i + p - 1, 1]
                        r2 += g * im[j + q - 1, i + p - 1, 2]
                    c0 += Y[q] * r0
                    c1 += Y[q] * r1
                    c2 += Y[q] * r2
            else:
                X, Y = _cubic(fx), _cubic(fy)
                for q in range(4):
                    b = min(max(j + q - 1, 0), H - 1)
                    for p in range(4):
                        a, g = min(max(i + p - 1, 0), W - 1), X[p] * Y[q]
                        c0 += g * im[b, a, 0]
                        c1 += g * im[b, a, 1]
                        c2 += g * im[b, a, 2]
            out[v, u, 0] = min(max(c0, F(0.0)), F(1.0))
            out[v, u, 1] = min(max(c1, F(0.0)), F(1.0))
            out[v, u, 2] = min(max(c2, F(0.0)), F(1.0))
            g = F(0.03) + F(0.97) * _flat(sure, x, y)
            if own is not None:
                part[v, u] = _flat(own, x, y)
                g *= part[v, u]
            trust[v, u] = g
    return out, trust, part


@fast
def _flat(a, x, y):
    """a at (x, y), linear between its pixels, going on beyond its border as it is there."""
    H, W = a.shape
    i, j = int(floor(x)), int(floor(y))
    fx, fy = x - F(i), y - F(j)
    i0, i1, j0, j1 = min(max(i, 0), W - 1), min(max(i + 1, 0), W - 1), min(max(j, 0), H - 1), min(max(j + 1, 0), H - 1)
    return (F(1) - fy) * ((F(1) - fx) * a[j0, i0] + fx * a[j0, i1]) + fy * ((F(1) - fx) * a[j1, i0] + fx * a[j1, i1])


@fast
def settle(na, nb, look, M, t, fa, fb):
    """Where key frame A shows something nearer than B does in one place, A is right if B could not have seen it (it lay outside B's
    picture, or behind something): then B knows nothing there.  look: nearness of B's own picture (1e6: it cannot say); M...: from
    the new camera to B's."""
    H, W = na.shape
    BH, BW = look.shape
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    for v in range(H):
        for u in range(W):
            a, b = na[v, u], nb[v, u]
            if a < 0 or b < 0 or a <= F(1.06) * b + F(1e-6):
                continue
            x, y, s = _goes(M, t, fa, fb, cx, cy, F(u), F(v), a)
            i, j = int(floor(x + F(0.5))), int(floor(y + F(0.5)))
            there = look[j, i] if i >= 0 and i < BW and j >= 0 and j < BH else F(1e6)
            if not there < F(0.94) * a / max(s, F(1e-3)):
                nb[v, u] = F(-1.0)


@fast
def borrow(ia, na, ta, ib, nb, tb, ic, nc, tc):
    """What neither A nor B knows, from C.  How many pixels are still missing?"""
    H, W = na.shape
    left = 0
    for v in range(H):
        for u in range(W):
            if na[v, u] < 0 and nb[v, u] < 0:
                if nc[v, u] < 0:
                    left += 1
                    continue
                for c in range(3):
                    ia[v, u, c] = ib[v, u, c] = ic[v, u, c]
                na[v, u] = nb[v, u] = nc[v, u]
                ta[v, u] = tb[v, u] = tc[v, u]
    return left


@fast
def apart(ia, na, ib, nb):
    """Both pictures made whole, each with what only the other knows; how much they differ, and where A and where B knows (0 or 1)."""
    H, W = na.shape
    d, ka, kb = np.empty((H, W), np.float32), np.empty((H, W), np.uint8), np.empty((H, W), np.uint8)
    for v in range(H):
        for u in range(W):
            a, b = na[v, u] >= 0, nb[v, u] >= 0
            ka[v, u], kb[v, u] = a, b
            m = F(0.0)
            for c in range(3):
                if not a:
                    ia[v, u, c] = ib[v, u, c]
                elif not b:
                    ib[v, u, c] = ia[v, u, c]
                m = max(m, abs(ia[v, u, c] - ib[v, u, c]))
            d[v, u] = m
    return d, ka, kb


@fast
def _smooth(a, lo, hi):
    t = min(max((a - lo) / (hi - lo), F(0.0)), F(1.0))
    return t * t * (F(3.0) - F(2.0) * t)


@fast
def mix(ia, na, pa, ib, nb, pb, dif, ic, pc, idd, pd):
    """The pictures A and B by their weights pa, pb, and C and D by theirs (they only calm the noise, and may not bring anything of their
    own: nothing outside what A and B show round about, and nothing where these differ).  Returns the picture and its nearness."""
    H, W = na.shape
    out, near = np.empty((H, W, 3), np.float32), np.empty((H, W), np.float32)
    C, D = ic.shape[0] > 1, idd.shape[0] > 1
    for v in range(H):
        for u in range(W):
            near[v, u] = max(na[v, u], nb[v, u], F(0.0))
            a, b = pa[v, u], pb[v, u]
            tot = a + b
            q = F(1.0) - _smooth(dif[v, u], F(0.03), F(0.1)) if C or D else F(0.0)
            c = q * pc[v, u] if C else F(0.0)
            d = q * pd[v, u] if D else F(0.0)
            for k in range(3):
                x = ia[v, u, k] * a + ib[v, u, k] * b
                if c + d > F(1e-5):
                    lo, hi = F(9.0), F(-9.0)
                    for j in range(max(v - 1, 0), min(v + 2, H)):
                        for i in range(max(u - 1, 0), min(u + 2, W)):
                            y, z = ia[j, i, k], ib[j, i, k]
                            lo, hi = min(lo, y, z), max(hi, y, z)
                    if c > 0:
                        x += c * min(max(ic[v, u, k], lo), hi)
                    if d > 0:
                        x += d * min(max(idd[v, u, k], lo), hi)
                out[v, u, k] = x / (tot + (c + d if c + d > F(1e-5) else F(0.0)))
    return out, near


@fast
def way(near, M, t, fa, fb, k):
    """How far each pixel moves (x, y) from one frame to the next, times k."""
    H, W = near.shape
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    out = np.zeros((H, W, 2), np.float32)
    for v in range(H):
        for u in range(W):
            x, y, s = _goes(M, t, fa, fb, cx, cy, F(u), F(v), near[v, u])
            if s > F(0.02):
                out[v, u, 0], out[v, u, 1] = (x - F(u)) * k, (y - F(v)) * k
    return out


@fast
def smear(im, m, most):
    """The picture im, every pixel smeared along its way m (at most `most` pixels long), as light adds up on film."""
    H, W = m.shape[:2]
    out = np.empty((H, W, 3), np.float32)
    for v in range(H):
        for u in range(W):
            mx, my = m[v, u, 0], m[v, u, 1]
            size = F(sqrt(mx * mx + my * my))
            if size < F(0.4):                                   # (below a pixel there is nothing to smear, only sharpness to lose)
                out[v, u, 0], out[v, u, 1], out[v, u, 2] = im[v, u, 0], im[v, u, 1], im[v, u, 2]
                continue
            if size > most:
                mx, my, size = mx * most / size, my * most / size, most
            n = max(int(size / F(1.5)) + 1, 2)
            c0, c1, c2 = F(0.0), F(0.0), F(0.0)
            for i in range(n):
                t = (F(i) + F(0.5)) / F(n) - F(0.5)
                x, y = F(u) + t * mx, F(v) + t * my
                a, b = int(floor(x)), int(floor(y))
                fx, fy = x - F(a), y - F(b)
                a0, a1, b0, b1 = min(max(a, 0), W - 1), min(max(a + 1, 0), W - 1), min(max(b, 0), H - 1), min(max(b + 1, 0), H - 1)
                g0, g1, g2, g3 = (F(1) - fx) * (F(1) - fy), fx * (F(1) - fy), (F(1) - fx) * fy, fx * fy
                c0 += g0 * im[b0, a0, 0] ** 2 + g1 * im[b0, a1, 0] ** 2 + g2 * im[b1, a0, 0] ** 2 + g3 * im[b1, a1, 0] ** 2
                c1 += g0 * im[b0, a0, 1] ** 2 + g1 * im[b0, a1, 1] ** 2 + g2 * im[b1, a0, 1] ** 2 + g3 * im[b1, a1, 1] ** 2
                c2 += g0 * im[b0, a0, 2] ** 2 + g1 * im[b0, a1, 2] ** 2 + g2 * im[b1, a0, 2] ** 2 + g3 * im[b1, a1, 2] ** 2
            k = _smooth(size, F(0.4), F(1.2))
            for c, s in ((0, c0), (1, c1), (2, c2)):
                q = im[v, u, c] ** 2
                out[v, u, c] = sqrt(min(max(q + (s / F(n) - q) * k, F(0.0)), F(1.0)))
    return out
