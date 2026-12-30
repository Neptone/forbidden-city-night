"""The loops of inbetween.py that go over every pixel, compiled (numba): carrying the depth of a key frame to another moment,
fetching its colours from there, mixing what several key frames show, cutting out the people who walk and setting them where they
have got to, and smearing it all along its way.  A 4K picture has eight million pixels, and each of them is looked up some thirty
times for every frame of the film.  Pictures of key frames are kept in sixteen bits, everything else in 32-bit floats."""
from math import exp, floor, sqrt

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


TOUCH = 1.06             # two things this much nearer and farther are two


@fast
def _between(out, veil, x0, y0, k0, x1, y1, k1, least, most):
    """What lies between two neighbouring pixels of a key frame, at (x0, y0) and (x1, y1) now.  On one surface that has come nearer, more of it: drawn
    into `out`.  Between two things that have come apart, nothing farther than the farther of them: drawn into `veil`."""
    lo, hi = min(k0, k1), max(k0, k1)
    d = max(abs(x1 - x0), abs(y1 - y0))
    if lo <= F(0.0) or not d > F(1.5):
        return
    H, W = veil.shape
    n = int(d) + 1
    if hi <= F(TOUCH) * lo:
        if d < F(12.0):
            for i in range(1, n):
                q = F(i) / F(n)
                a, b, k = int(floor(x0 + q * (x1 - x0))), int(floor(y0 + q * (y1 - y0))), k0 + q * (k1 - k0)
                for j in (b, b + 1):
                    if j >= 0 and j < H:
                        for p in (a, a + 1):
                            if p >= 0 and p < W and out[j, p] < k:
                                out[j, p] = k
    elif d > least and d < most:
        for i in range(1, n):
            q = F(i) / F(n)
            a, b = int(floor(x0 + q * (x1 - x0))), int(floor(y0 + q * (y1 - y0)))
            for j in (b, b + 1):
                if j >= 0 and j < H:
                    for p in (a, a + 1):
                        if p >= 0 and p < W and veil[j, p] < lo:
                            veil[j, p] = lo


@fast
def _row(w, free, v, cx, cy, M, t, fa, fb, x, y, k):
    """_goes for a whole row; k becomes the nearness there, -1 behind the camera and where the row is not free."""
    Y = (cy - v) / fa
    for u in range(len(w)):
        X, n = (F(u) - cx) / fa, w[u]
        s = -(M[2, 0] * X + M[2, 1] * Y - M[2, 2] + n * t[2])
        ok = free[u] and s > F(0.02)
        d = F(1.0) / (s if s > F(0.02) else F(1.0))
        x[u] = fb * (M[0, 0] * X + M[0, 1] * Y - M[0, 2] + n * t[0]) * d + cx
        y[u] = cy - fb * (M[1, 0] * X + M[1, 1] * Y - M[1, 2] + n * t[1]) * d
        k[u] = n * d if ok else F(-1.0)


@fast
def splat(w, free, M, t, fa, fb):
    """The nearness of the pixels `free` of camera a as camera b sees it: for each of its pixels the nearest thing that falls on it, -1
    where there is none.  Hairline cracks, where a surface is stretched, are closed.  And where two things that touch in the picture of
    camera a have come apart, nothing that lies behind both of them shows in between: a has not seen what is there.  (Between an eave and
    the beam under it there is more of the beam, not the snow beyond the house.)  Such a place becomes -1 - the nearness of the farther one."""
    H, W = w.shape
    out, veil = np.full((H, W), F(-1.0), np.float32), np.zeros((H, W), np.float32)
    least, most, wide = F(W) / F(640.0), F(W) / F(3.0), F(1.5)
    x, y, k = np.zeros(W, np.float32), np.zeros(W, np.float32), np.zeros(W, np.float32)
    px, py, pk = np.zeros(W, np.float32), np.zeros(W, np.float32), np.full(W, F(-1.0), np.float32)       # the row above
    for v in range(H):
        _row(w[v], free[v], F(v), F((W - 1) * 0.5), F((H - 1) * 0.5), M, t, fa, fb, x, y, k)
        for u in range(1, W):
            if (abs(x[u] - x[u - 1]) > wide or abs(y[u] - y[u - 1]) > wide) and k[u] > 0 and k[u - 1] > 0:
                _between(out, veil, x[u - 1], y[u - 1], k[u - 1], x[u], y[u], k[u], least, most)
        for u in range(W):
            if (abs(x[u] - px[u]) > wide or abs(y[u] - py[u]) > wide) and k[u] > 0 and pk[u] > 0:
                _between(out, veil, px[u], py[u], pk[u], x[u], y[u], k[u], least, most)
        for u in range(W):
            a, b, c = x[u], y[u], k[u]
            if c < 0 or not (a > F(-1.0) and a < W and b > F(-1.0) and b < H):
                continue
            i, j = int(floor(a)), int(floor(b))
            for q in (j, j + 1):
                if q < 0 or q >= H:
                    continue
                for p in (i, i + 1):
                    if p >= 0 and p < W and out[q, p] < c:
                        out[q, p] = c
        x, y, k, px, py, pk = px, py, pk, x, y, k
    for v in range(H):
        for u in range(W):
            if veil[v, u] > F(TOUCH) * out[v, u]:
                out[v, u] = F(-1.0) - veil[v, u]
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
    cx, cy, one = F((W - 1) * 0.5), F((H - 1) * 0.5), F(1.0 / 65535.0)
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
                        r0 += g * F(im[j + q - 1, i + p - 1, 0])
                        r1 += g * F(im[j + q - 1, i + p - 1, 1])
                        r2 += g * F(im[j + q - 1, i + p - 1, 2])
                    c0 += Y[q] * r0
                    c1 += Y[q] * r1
                    c2 += Y[q] * r2
            else:
                X, Y = _cubic(fx), _cubic(fy)
                for q in range(4):
                    b = min(max(j + q - 1, 0), H - 1)
                    for p in range(4):
                        a, g = min(max(i + p - 1, 0), W - 1), X[p] * Y[q]
                        c0 += g * F(im[b, a, 0])
                        c1 += g * F(im[b, a, 1])
                        c2 += g * F(im[b, a, 2])
            out[v, u, 0] = min(max(c0 * one, F(0.0)), F(1.0))
            out[v, u, 1] = min(max(c1 * one, F(0.0)), F(1.0))
            out[v, u, 2] = min(max(c2 * one, F(0.0)), F(1.0))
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
    picture, or behind something): then B knows nothing there.  So it is where A has not seen what lies between two things, but knows that
    it must be something near (see splat).  look: nearness of B's own picture (1e6: it cannot say); M...: from the new camera to B's."""
    H, W = na.shape
    BH, BW = look.shape
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    for v in range(H):
        for u in range(W):
            a, b = na[v, u], nb[v, u]
            if a < F(-1.0):
                a = F(-1.0) - a
            if a < 0 or b < 0 or a <= F(TOUCH) * b + F(1e-6):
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
def _light(im, x, y):
    """The light at a place between the pixels (display values, squared)."""
    H, W = im.shape[:2]
    a, b = int(floor(x)), int(floor(y))
    fx, fy = x - F(a), y - F(b)
    a0, a1, b0, b1 = min(max(a, 0), W - 1), min(max(a + 1, 0), W - 1), min(max(b, 0), H - 1), min(max(b + 1, 0), H - 1)
    g0, g1, g2, g3 = (F(1) - fx) * (F(1) - fy), fx * (F(1) - fy), (F(1) - fx) * fy, fx * fy
    return (g0 * im[b0, a0, 0] ** 2 + g1 * im[b0, a1, 0] ** 2 + g2 * im[b1, a0, 0] ** 2 + g3 * im[b1, a1, 0] ** 2,
            g0 * im[b0, a0, 1] ** 2 + g1 * im[b0, a1, 1] ** 2 + g2 * im[b1, a0, 1] ** 2 + g3 * im[b1, a1, 1] ** 2,
            g0 * im[b0, a0, 2] ** 2 + g1 * im[b0, a1, 2] ** 2 + g2 * im[b1, a0, 2] ** 2 + g3 * im[b1, a1, 2] ** 2)


@fast
def _tilt(p, q, r):
    """How fast q changes, between its neighbours p and r two pixels off: the lesser of the two (one of them may lie on something else)."""
    a, b = (q - p) * F(0.5), (r - q) * F(0.5)
    if a * b <= 0:
        return F(0.0)
    return a if abs(a) < abs(b) else b


@fast
def _long(x, y, most):
    """The way (x, y), no longer than most, and its length."""
    s = F(sqrt(x * x + y * y))
    return (x * most / s, y * most / s, most) if s > most else (x, y, s)


@fast
def smear(im, m, d, near, most):
    """The picture im, every pixel smeared along its way m (at most `most` pixels long), as light adds up on film.  d is the way of the
    nearest thing round about: where that is another one, it lies before the pixel for as long as it takes to sweep over it, and for the
    rest of the time what is behind it stands there as it is."""
    H, W = near.shape
    out = np.empty((H, W, 3), np.float32)
    for v in range(H):
        for u in range(W):
            mx, my, size = _long(m[v, u, 0], m[v, u, 1], most)
            dx, dy, far = _long(d[v, u, 0], d[v, u, 1], most)
            other = far >= F(0.4) and abs(dx - mx) + abs(dy - my) > F(1.0)
            if size < F(0.4) and not other:                     # (below a pixel there is nothing to smear, only sharpness to lose)
                out[v, u, 0], out[v, u, 1], out[v, u, 2] = im[v, u, 0], im[v, u, 1], im[v, u, 2]
                continue
            c0, c1, c2, cover = F(0.0), F(0.0), F(0.0), F(0.0)
            z, zx, zy = near[v, u], F(0.0), F(0.0)
            if other:
                # (one's own surface goes on as a plane: seen from anywhere, the nearness of a plane runs straight across the picture)
                zx, zy = _tilt(near[v, max(u - 2, 0)], z, near[v, min(u + 2, W - 1)]), _tilt(near[max(v - 2, 0), u], z, near[min(v + 2, H - 1), u])
                n = max(int(far / F(1.5)) + 1, 2)
                step = far / F(n)
                for i in range(n):
                    t = (F(i) + F(0.5)) / F(n) - F(0.5)
                    x, y = F(u) + t * dx, F(v) + t * dy
                    a, b = int(floor(x + F(0.5))), int(floor(y + F(0.5)))
                    if a < 0 or b < 0 or a >= W or b >= H or near[b, a] <= (z + zx * F(a - u) + zy * F(b - v)) * F(1.03) + F(1e-5):
                        continue
                    s = min(F(sqrt(m[b, a, 0] ** 2 + m[b, a, 1] ** 2)), most)
                    g = min(max(F(0.5) * s - abs(t) * far + F(0.5), F(0.0)), F(1.0)) * step / max(s, step)
                    if g > 0:
                        l0, l1, l2 = _light(im, x, y)
                        c0, c1, c2, cover = c0 + g * l0, c1 + g * l1, c2 + g * l2, cover + g
                if cover > F(1.0):
                    c0, c1, c2, cover = c0 / cover, c1 / cover, c2 / cover, F(1.0)
            q0, q1, q2 = im[v, u, 0] ** 2, im[v, u, 1] ** 2, im[v, u, 2] ** 2
            if size >= F(0.4) and cover < F(1.0):
                n, k = max(int(size / F(1.5)) + 1, 2), 0
                s0, s1, s2 = F(0.0), F(0.0), F(0.0)
                for i in range(n):
                    t = (F(i) + F(0.5)) / F(n) - F(0.5)
                    x, y = F(u) + t * mx, F(v) + t * my
                    if other:
                        a, b = min(max(int(floor(x + F(0.5))), 0), W - 1), min(max(int(floor(y + F(0.5))), 0), H - 1)
                        if near[b, a] > (z + zx * F(a - u) + zy * F(b - v)) * F(1.03) + F(1e-5):
                            continue
                    l0, l1, l2 = _light(im, x, y)
                    s0, s1, s2, k = s0 + l0, s1 + l1, s2 + l2, k + 1
                if k > 0:
                    e = _smooth(size, F(0.4), F(1.2))
                    q0, q1, q2 = q0 + (s0 / F(k) - q0) * e, q1 + (s1 / F(k) - q1) * e, q2 + (s2 / F(k) - q2) * e
            r = F(1.0) - cover
            out[v, u, 0] = sqrt(min(max(c0 + r * q0, F(0.0)), F(1.0)))
            out[v, u, 1] = sqrt(min(max(c1 + r * q1, F(0.0)), F(1.0)))
            out[v, u, 2] = sqrt(min(max(c2 + r * q2, F(0.0)), F(1.0)))
    return out


# ──────────────────────────────────────────────── filling in
@fast
def halve(im, c):
    """Half the size: im times its weight c, and c itself, each averaged over two by two pixels."""
    H, W = c.shape
    out = np.zeros(((H + 1) // 2, (W + 1) // 2, 4), np.float32)
    for v in range(H):
        for u in range(W):
            k = F(0.25) * c[v, u]
            if k > 0:
                out[v >> 1, u >> 1, 0] += k * im[v, u, 0]
                out[v >> 1, u >> 1, 1] += k * im[v, u, 1]
                out[v >> 1, u >> 1, 2] += k * im[v, u, 2]
                out[v >> 1, u >> 1, 3] += k
    return out


# ──────────────────────────────────────────────── the dark corners
def _curve():
    x = np.linspace(0, 1, 4098)
    off = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    on = np.where(x * x <= 0.0031308, 12.92 * x * x, 1.055 * np.maximum(x, 1e-9) ** (2 / 2.4) - 0.055)       # (by the root of the light)
    return off.astype(F), on.astype(F)


LINEAR, SRGB = _curve()


@fast
def _at(t, x):
    x = min(max(x, F(0.0)), F(1.0)) * F(4096.0)
    i = int(x)
    return t[i] + (x - F(i)) * (t[i + 1] - t[i])


@fast
def _open(r0, r1, r2, most):
    """The light behind three linear display values (Khronos PBR Neutral, undone)."""
    p1 = min(max(max(r0, r1, r2), F(1e-6)), most)
    if p1 > F(0.76):
        p = F(0.0576) / (F(1.0) - p1) + F(0.52)
        w = F(1.0) - F(1.0) / (F(0.15) * (p - p1) + F(1.0))
        # what is that bright has gone as pale as w; where a pixel is purer than that, sharpening has pushed it up there, and its light is less
        x = max(min(r0, r1, r2), F(0.0)) / p1
        if x < w:
            w, p = x, p1 + x / (F(1.0) - x) / F(0.15)
        q = p / p1 / (F(1.0) - w)
        r0, r1, r2 = max(r0 - p1 * w, F(0.0)) * q, max(r1 - p1 * w, F(0.0)) * q, max(r2 - p1 * w, F(0.0)) * q
    x = min(r0, r1, r2)
    d = (F(sqrt(max(x, F(0.0)) / F(6.25))) if x < F(0.04) else x + F(0.04)) - x
    return r0 + d, r1 + d, r2 + d


@fast
def _close(r0, r1, r2):
    """Khronos PBR Neutral: light to linear display values."""
    x = min(r0, r1, r2)
    d = x - F(6.25) * x * x if x < F(0.08) else F(0.04)
    r0, r1, r2 = r0 - d, r1 - d, r2 - d
    p = max(r0, r1, r2)
    if p > F(0.76):
        p1 = F(1.0) - F(0.0576) / (p - F(0.52))
        w = F(1.0) - F(1.0) / (F(0.15) * (p - p1) + F(1.0))
        q, w = p1 / p * (F(1.0) - w), p1 * w
        r0, r1, r2 = r0 * q + w, r1 * q + w, r2 * q + w
    return r0, r1, r2


@fast
def shade(im, k, most, linear, srgb):
    """The light behind the display values im (sRGB) times k, in place, wherever k is not one."""
    H, W = k.shape
    for v in range(H):
        for u in range(W):
            g = k[v, u]
            if abs(g - F(1.0)) < F(0.0015):
                continue
            r0, r1, r2 = _open(_at(linear, im[v, u, 0]), _at(linear, im[v, u, 1]), _at(linear, im[v, u, 2]), most)
            r0, r1, r2 = _close(r0 * g, r1 * g, r2 * g)
            im[v, u, 0] = _at(srgb, F(sqrt(max(r0, F(0.0)))))
            im[v, u, 1] = _at(srgb, F(sqrt(max(r1, F(0.0)))))
            im[v, u, 2] = _at(srgb, F(sqrt(max(r2, F(0.0)))))


@fast
def edges(im, fine, k):
    """How strong the edges of the picture im + k fine are: the spread of its second differences (every third row says enough)."""
    H, W = im.shape[:2]
    n, s1, s2 = 0, 0.0, 0.0
    for v in range(1, H - 1, 3):
        for u in range(1, W - 1):
            d = F(0.0)
            for c, g in ((0, F(0.114)), (1, F(0.587)), (2, F(0.299))):
                d += g * (im[v - 1, u, c] + im[v + 1, u, c] + im[v, u - 1, c] + im[v, u + 1, c] - F(4.0) * im[v, u, c]
                          + k * (fine[v - 1, u, c] + fine[v + 1, u, c] + fine[v, u - 1, c] + fine[v, u + 1, c] - F(4.0) * fine[v, u, c]))
            n, s1, s2 = n + 1, s1 + d, s2 + d * d
    return sqrt(max(s2 / n - (s1 / n) ** 2, 0.0))


# ──────────────────────────────────────────────── the people
@fast
def figures(who, a, rest, w):
    """The people cut out of a key frame (who they are, how far they cover each pixel, which point of them it shows, how near).  For each
    of their pixels the one inside them that it goes with (its index, -1: none), inside meaning nothing but the one man all round and no
    jump from one part of him to another; and which pixels lie beside such a jump."""
    H, W = who.shape
    idx, rim = np.full((H, W), -1, np.int32), np.zeros((H, W), np.bool_)
    for v in range(H):
        for u in range(W):
            if who[v, u] > 0 and a[v, u] > F(0.97):
                idx[v, u] = v * W + u
    for v in range(H):
        for u in range(W):
            size = F(0.03) + F(0.003) / max(w[v, u], F(1e-4))                # what counts as a jump, in metres: more, the farther off
            for q, p in ((v + 1, u), (v, u + 1)):
                if q >= H or p >= W:
                    continue
                far = max(abs(rest[v, u, 0] - rest[q, p, 0]), abs(rest[v, u, 1] - rest[q, p, 1]), abs(rest[v, u, 2] - rest[q, p, 2]))
                if who[v, u] == who[q, p] and not far > size:
                    continue
                idx[v, u] = idx[q, p] = -1
                if who[v, u] > 0 and who[q, p] > 0:
                    rim[v, u] = rim[q, p] = True
    for step in range(5):
        if step == 4:                                          # thin things - a pole, a cord - have no inside: they go by themselves
            for v in range(H):
                for u in range(W):
                    if idx[v, u] < 0 and who[v, u] > 0 and a[v, u] > F(0.02):
                        idx[v, u] = v * W + u
        for dv, du in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            _spread(idx, who, a, dv, du)
    return idx, rim


@fast
def _spread(idx, who, a, dv, du):
    """Every pixel of a man that goes with none yet, with that of its neighbour's at (-dv, -du)."""
    H, W = idx.shape
    for q in range(H):
        v = H - 1 - q if dv > 0 else q                          # (each neighbour is asked before its own turn comes)
        if v - dv < 0 or v - dv >= H:
            continue
        for p in range(W):
            u = W - 1 - p if du > 0 else p
            if u - du < 0 or u - du >= W or idx[v, u] >= 0 or not a[v, u] > F(0.02):
                continue
            n = idx[v - dv, u - du]
            if n >= 0 and (who[v, u] == 0 or who[n // W, n % W] == who[v, u]):
                idx[v, u] = n


@fast
def poses(r, keys, mid, move, cell):
    """How far every pose of a stride takes the points r of a body at rest, from what it does to the points of the mesh round about, which
    lie sorted in cells: (points, poses, xyz) in tenths of a millimetre."""
    N, K = len(r), move.shape[1]
    out, js, acc = np.zeros((N, K, 3), np.int16), np.empty(256, np.int64), np.empty((K, 3), np.float64)
    m, c0, c1, c2, best = 0, -10 ** 9, 0, 0, 0
    for i in range(N):
        q0, q1, q2 = int(floor(r[i, 0] / cell)), int(floor(r[i, 1] / cell)), int(floor(r[i, 2] / cell))
        if q0 != c0 or q1 != c1 or q2 != c2:
            m, c0, c1, c2 = 0, q0, q1, q2
            for d0 in (-1, 0, 1):
                for d1 in (-1, 0, 1):
                    k = ((q0 + d0 + 4096) << 26) + ((q1 + d1 + 4096) << 13) + q2 + 4095
                    j = np.searchsorted(keys, k)
                    while j < len(keys) and keys[j] <= k + 2:
                        js[m] = j
                        m, j = m + 1, j + 1
            if m == 0:                                          # in the middle of a large face: the nearest point there is
                low = 1e9
                for j in range(len(mid)):
                    d = (r[i, 0] - mid[j, 0]) ** 2 + (r[i, 1] - mid[j, 1]) ** 2 + (r[i, 2] - mid[j, 2]) ** 2
                    if d < low:
                        low, best = d, j
        if m == 0:
            for k in range(K):
                for c in range(3):
                    out[i, k, c] = int(round(1e4 * min(max(move[best, k, c], F(-3.2)), F(3.2))))
            continue
        low = 1e9
        for q in range(m):
            j = js[q]
            low = min(low, (r[i, 0] - mid[j, 0]) ** 2 + (r[i, 1] - mid[j, 1]) ** 2 + (r[i, 2] - mid[j, 2]) ** 2)
        tot = 0.0
        acc[:] = 0.0
        for q in range(m):                                      # (the nearest points say most: a robe and what is worn under it do not move alike)
            j = js[q]
            d = (r[i, 0] - mid[j, 0]) ** 2 + (r[i, 1] - mid[j, 1]) ** 2 + (r[i, 2] - mid[j, 2]) ** 2 - low
            if d > 4e-4:
                continue
            g = exp(-d / (2 * 0.006 ** 2))
            tot += g
            for k in range(K):
                for c in range(3):
                    acc[k, c] += g * move[j, k, c]
        for k in range(K):
            for c in range(3):
                out[i, k, c] = int(round(1e4 * min(max(acc[k, c] / tot, -3.2), 3.2)))
    return out


@fast
def goes(u, v, w, who, rest, moves, ga, Ma, gb, Mb, turn, M, t, fa, fb, W, H):
    """The walkers' pixels (u, v, nearness w) of a key frame seen at another moment: x, y, nearness (-1: behind the camera).  ga, Ma, gb, Mb:
    how much of every pose and which matrix each walker has then and now; turn: from the world to the camera of that moment."""
    n, K = len(u), moves.shape[1]
    X, Y, near = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    cx, cy = F((W - 1) * 0.5), F((H - 1) * 0.5)
    for i in range(n):
        j = who[i]
        a0 = b0 = float(rest[i, 0])
        a1 = b1 = float(rest[i, 1])
        a2 = b2 = float(rest[i, 2])
        for k in range(K):
            g, h = 1e-4 * ga[j, k], 1e-4 * gb[j, k]
            a0, a1, a2 = a0 + g * moves[i, k, 0], a1 + g * moves[i, k, 1], a2 + g * moves[i, k, 2]
            b0, b1, b2 = b0 + h * moves[i, k, 0], b1 + h * moves[i, k, 1], b2 + h * moves[i, k, 2]
        A, B = Ma[j], Mb[j]
        d0 = B[0, 0] * b0 + B[0, 1] * b1 + B[0, 2] * b2 + B[0, 3] - (A[0, 0] * a0 + A[0, 1] * a1 + A[0, 2] * a2 + A[0, 3])
        d1 = B[1, 0] * b0 + B[1, 1] * b1 + B[1, 2] * b2 + B[1, 3] - (A[1, 0] * a0 + A[1, 1] * a1 + A[1, 2] * a2 + A[1, 3])
        d2 = B[2, 0] * b0 + B[2, 1] * b1 + B[2, 2] * b2 + B[2, 3] - (A[2, 0] * a0 + A[2, 1] * a1 + A[2, 2] * a2 + A[2, 3])
        s0 = t[0] + F(turn[0, 0] * d0 + turn[0, 1] * d1 + turn[0, 2] * d2)
        s1 = t[1] + F(turn[1, 0] * d0 + turn[1, 1] * d1 + turn[1, 2] * d2)
        s2 = t[2] + F(turn[2, 0] * d0 + turn[2, 1] * d1 + turn[2, 2] * d2)
        x, y, k_ = (F(u[i]) - cx) / fa, (cy - F(v[i])) / fa, w[i]
        s = -(M[2, 0] * x + M[2, 1] * y - M[2, 2] + k_ * s2)
        if not s > F(0.02):
            X[i], Y[i], near[i] = F(-9.0), F(-9.0), F(-1.0)
            continue
        X[i] = fb * (M[0, 0] * x + M[0, 1] * y - M[0, 2] + k_ * s0) / s + cx
        Y[i] = cy - fb * (M[1, 0] * x + M[1, 1] * y - M[1, 2] + k_ * s1) / s
        near[i] = k_ / s
    return X, Y, near


@fast
def shown(x, y, w, who, rest, scale, f, all_, index, x0, y0, who2, rest2):
    """Which of these points of walkers another key frame shows too (all_: how near everything in it is; index: which of its own points of
    walkers, who2 and rest2, lies on a pixel, from (x0, y0) on; scale: the walkers' size).  Where it shows a walker it must be the same one,
    and the same place on him: his arm hides his body too."""
    H, W = all_.shape
    n, out = len(x), np.zeros(len(x), np.uint8)
    for i in range(n):
        if not w[i] > 0:
            continue
        a, b = int(floor(x[i] + F(0.5))), int(floor(y[i] + F(0.5)))
        if a < 0 or a >= W or b < 0 or b >= H or not all_[b, a] < w[i] / max(F(1.0) - F(0.03) * w[i] - F(2.0) / f, F(0.5)):
            continue
        p, q = a - x0, b - y0
        if p >= 0 and q >= 0 and p < index.shape[1] and q < index.shape[0] and index[q, p] >= 0:
            j, m = index[q, p], who[i]
            if who2[j] != m:
                continue
            d = sqrt(((rest2[j, 0] - rest[i, 0]) * scale[m, 0]) ** 2 + ((rest2[j, 1] - rest[i, 1]) * scale[m, 1]) ** 2 + ((rest2[j, 2] - rest[i, 2]) * scale[m, 2]) ** 2)
            if not d < 0.05 + 4.0 / f / max(w[i], F(1e-4)):
                continue
        out[i] = 1
    return out


@fast
def extent(x, y, w, W, H):
    """The part (x0, y0, x1, y1) of the picture that these points fall in; x1 = 0: none does."""
    a, b, c, d = W, H, 0, 0
    for i in range(len(x)):
        if w[i] > 0 and x[i] > F(-1.0) and x[i] < W and y[i] > F(-1.0) and y[i] < H:
            p, q = int(floor(x[i])), int(floor(y[i]))
            a, b, c, d = min(a, p), min(b, q), max(c, p + 2), max(d, q + 2)
    return max(a, 0), max(b, 0), min(c, W), min(d, H)


@fast
def lay(x, y, w, u, v, see, x1, y1, ahead, box, x0, y0):
    """The walkers' points laid out in the part `box` of the picture, the nearest on top: how near, which place (mx, my) of their cut-out
    (whose corner lies at x0, y0) is to be looked up, which other key frames show it too (bits), and its way to the next frame."""
    a, b, c, d = box
    H, W = d - b, c - a
    near, src = np.zeros((H, W), np.float32), np.full((H, W), -1, np.int32)
    for i in range(len(x)):
        k = w[i]
        if not (k > 0 and x[i] > F(-1.0) and y[i] > F(-1.0)):
            continue
        p, q = int(floor(x[i])) - a, int(floor(y[i])) - b
        for n in (q, q + 1):
            if n < 0 or n >= H:
                continue
            for m in (p, p + 1):
                if m >= 0 and m < W and near[n, m] < k:
                    near[n, m], src[n, m] = k, i
    mx, my, seen, way = np.full((H, W), F(-9.0), np.float32), np.full((H, W), F(-9.0), np.float32), np.zeros((H, W), np.uint8), np.zeros((H, W, 2), np.float32)
    for q in range(H):
        for p in range(W):
            i = src[q, p]
            if i >= 0:
                mx[q, p], my[q, p], seen[q, p] = F(p + a - x0) - (x[i] - F(u[i])), F(q + b - y0) - (y[i] - F(v[i])), see[i]
                way[q, p, 0], way[q, p, 1] = (x1[i] - x[i]) * ahead, (y1[i] - y[i]) * ahead
                continue
            n, bits, sx, sy, sw = 0, 255, F(0.0), F(0.0), F(0.0)              # cracks, where he comes nearer or turns
            for j in range(max(q - 1, 0), min(q + 2, H)):
                for o in range(max(p - 1, 0), min(p + 2, W)):
                    i = src[j, o]
                    if i >= 0:
                        n, bits = n + 1, bits & see[i]
                        sx, sy, sw = sx + x[i] - F(u[i]), sy + y[i] - F(v[i]), sw + w[i]
            if n > 4:
                near[q, p], seen[q, p] = sw / n, bits
                mx[q, p], my[q, p] = F(p + a - x0) - sx / n, F(q + b - y0) - sy / n
    return near, mx, my, seen, way
