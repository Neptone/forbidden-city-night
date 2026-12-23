"""The five-clawed dragon as the palace painters and carvers drew it, with the clouds and the pearl that go with it.
Everything here draws on a canvas object with poly(pts, colour, gold), line(pts, width, colour, gold) and
disc(u, v, r, colour, gold) (fc.tex._Paint), v pointing down.

  draw(pt, path, r0)      a dragon whose spine follows `path` from tail to head; r0: half its girth
  cloud(pt, u, v, R)      a 如意 cloud with its trailing tail, shaded in three steps
  pearl(pt, u, v, R)      the pearl in its flames
"""
import math
import numpy as np

GOLD, DEEP, PALE = (222, 170, 74), (112, 70, 22), (250, 222, 148)
WHITE, INK, RED, PINK = (238, 232, 214), (20, 14, 14), (158, 30, 20), (214, 112, 88)
CLOUDS = [((150, 40, 30), (206, 104, 84)), ((30, 98, 74), (104, 166, 134)), ((196, 190, 172), (240, 236, 222)), ((176, 112, 40), (228, 180, 104)),
          ((60, 88, 150), (140, 166, 206))]


def catmull(ctrl, n=80):
    """Smooth path through control points (Catmull-Rom), resampled to n evenly spaced points."""
    C = np.asarray(ctrl, float)
    C = np.vstack([C[0] * 2 - C[1], C, C[-1] * 2 - C[-2]])
    out = []
    for i in range(1, len(C) - 2):
        p0, p1, p2, p3 = C[i - 1], C[i], C[i + 1], C[i + 2]
        for t in np.linspace(0, 1, 24, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(C[-2])
    P = np.array(out)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, P[:, 0]), np.interp(si, s, P[:, 1])], 1)


def ribbon(pt, ctrl, w0, w1, col=GOLD, edge=DEEP, ew=0.0, belly=0.0, n=22, gold=True, smooth=True):
    """A tapering stroke of the brush through `ctrl`, half-width w0 -> w1, fuller by `belly` in the middle,
    with an outline `ew` wide."""
    P = catmull(ctrl, n) if smooth else np.asarray(ctrl, float)
    n = len(P)
    t = np.linspace(0, 1, n)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    s = np.stack([d[:, 1], -d[:, 0]], 1)
    w = w0 * (1 - t) + w1 * t + belly * np.sin(math.pi * t)
    for extra, c in ((ew, edge), (0.0, col)) if ew > 0 else ((0.0, col),):
        q = (w + extra)[:, None]
        pt.poly(np.vstack([P + s * q, (P - s * q)[::-1]]), c, gold)
        for e in (0, -1):                                                 # round ends
            pt.disc(*P[e], w[e] + extra, c, gold)
    return P


def _blob(pt, pts, col, edge=DEEP, ew=0.0, gold=True, n=54):
    """A smooth closed shape through pts."""
    C = np.asarray(pts, float)
    m = len(C)
    P = catmull(np.vstack([C[-2:], C, C[:2]]), (m + 3) * 9)
    # (drop the run-in and run-out so the outline closes on itself)
    k0 = int(np.argmin(np.linalg.norm(P[: len(P) // 3] - C[0], axis=1)))
    k1 = len(P) - 1 - int(np.argmin(np.linalg.norm(P[::-1][: len(P) // 3] - C[0], axis=1)))
    P = P[k0:k1 + 1]
    if ew > 0:
        d = np.gradient(P, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
        s = np.stack([d[:, 1], -d[:, 0]], 1)
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        pt.poly(P + s * (ew if area > 0 else -ew), edge, gold)
    pt.poly(P, col, gold)


def _leg(pt, p, a, s, r0, lean, near=True):
    """A bent leg from the body at p: a forward, s outward; lean > 0 strides forward."""
    G, D, L = (GOLD, DEEP, PALE) if near else ((186, 136, 56), DEEP, (222, 182, 104))
    ew = 0.13 * r0
    knee = p + s * r0 * 1.75 + a * r0 * (0.35 + 1.25 * lean)
    wrist = knee + s * r0 * 0.95 + a * r0 * (-0.75 + 1.5 * lean)
    # flames streaming back from the elbow
    for k, (l, h) in enumerate(((2.9, 0.75), (2.3, 0.15), (1.7, 1.25))):
        ribbon(pt, [knee, knee - a * r0 * l * 0.4 + s * r0 * (h * 0.7 - 0.15), knee - a * r0 * l * 0.75 + s * r0 * (h * 0.35),
                    knee - a * r0 * l + s * r0 * (h + 0.35)], 0.24 * r0, 0.02 * r0, L if k == 1 else G, D, 0.07 * r0)
    ribbon(pt, [p, p + s * r0 * 0.95 + a * r0 * (0.35 + 0.5 * lean), knee], 0.72 * r0, 0.4 * r0, G, D, ew, belly=0.1 * r0)
    d = wrist - knee
    d = d / (np.linalg.norm(d) + 1e-9)
    # five claws like the spokes of a wheel, the talons hooked
    for ang in (-2.0, -1.05, -0.35, 0.35, 1.1):
        c, sn = math.cos(ang), math.sin(ang)
        e = np.array([d[0] * c - d[1] * sn, d[0] * sn + d[1] * c])
        f = np.array([-e[1], e[0]]) * (1 if ang > 0 else -1)
        q = wrist + e * r0 * 0.3
        ribbon(pt, [q, q + e * r0 * 0.5 + f * r0 * 0.08, q + e * r0 * 0.92 - f * r0 * 0.02], 0.19 * r0, 0.12 * r0, G, D, 0.06 * r0, n=9)
        q2 = q + e * r0 * 0.88
        ribbon(pt, [q2, q2 + e * r0 * 0.3 - f * r0 * 0.05, q2 + e * r0 * 0.5 - f * r0 * 0.3], 0.13 * r0, 0.01 * r0, WHITE, D, 0.045 * r0, n=9)
    ribbon(pt, [knee, (knee + wrist) / 2 + a * r0 * 0.08, wrist], 0.42 * r0, 0.27 * r0, G, D, ew)
    pt.disc(*wrist, 0.4 * r0, D, True)
    pt.disc(*wrist, 0.31 * r0, G, True)
    pt.disc(*(knee + s * r0 * 0.02), 0.27 * r0, L, True)
    for f in (0.3, 0.52, 0.74):                                           # scales on the thigh
        q = p + (knee - p) * f
        pt.line([q - a * r0 * 0.3 + s * r0 * 0.12, q + s * r0 * 0.3, q + a * r0 * 0.3 + s * r0 * 0.12], 0.075 * r0, D, True)


def _head(pt, p, a, s, h):
    """The head in profile, looking along a, s toward its crown; h: one unit of the drawing."""
    def L(pts):
        return [p + a * x * h + s * y * h for x, y in pts]
    ew = 0.13 * h
    # mane: long locks lifted by the wind
    for k, (y0, ln, up) in enumerate(((-0.75, 2.2, -0.9), (-0.35, 2.9, -0.35), (0.05, 3.3, 0.15), (0.45, 3.1, 0.75), (0.8, 2.6, 1.3))):
        ribbon(pt, L([(-0.2, y0 * 0.7), (-0.9 - 0.2 * ln * 0.3, y0 + up * 0.45 + 0.1), (-0.2 - ln * 0.65, y0 + up * 0.5 - 0.12), (-0.3 - ln, y0 + up + 0.35)]),
               0.3 * h, 0.02 * h, PALE if k % 2 else GOLD, DEEP, 0.08 * h)
    # antlers
    for dx, dy, c in ((0.38, -0.12, (188, 138, 58)), (0.0, 0.0, GOLD)):
        ribbon(pt, L([(0.05 + dx, 1.1 + dy), (-0.55 + dx, 1.85 + dy), (-1.4 + dx, 2.25 + dy), (-2.25 + dx, 2.1 + dy)]), 0.19 * h, 0.05 * h, c, DEEP, 0.08 * h)
        ribbon(pt, L([(-0.75 + dx, 2.0 + dy), (-0.85 + dx, 2.5 + dy), (-1.3 + dx, 2.95 + dy)]), 0.14 * h, 0.03 * h, c, DEEP, 0.08 * h)
    # beard and the throat's fringe
    for k, (x, ln) in enumerate(((1.55, 1.0), (1.15, 1.35), (0.7, 1.5), (0.2, 1.3), (-0.3, 1.0))):
        ribbon(pt, L([(x, -0.75), (x - 0.12, -0.75 - 0.4 * ln), (x - 0.5, -0.75 - 0.72 * ln), (x - 0.75, -0.7 - ln)]), 0.17 * h, 0.01 * h,
               PALE if k % 2 else GOLD, DEEP, 0.06 * h)
    # lower jaw, the open mouth, tongue, teeth
    _blob(pt, L([(-0.7, -0.35), (0.35, -0.05), (0.9, -0.34), (1.5, -0.5), (1.98, -0.42), (2.12, -0.62), (1.75, -0.88), (0.9, -0.98), (0.0, -0.98), (-0.7, -0.85)]),
          GOLD, DEEP, ew)
    pt.poly(L([(0.3, -0.08), (0.8, 0.18), (1.5, 0.36), (2.15, 0.48), (1.98, -0.4), (1.5, -0.5), (0.9, -0.34)]), RED)
    ribbon(pt, L([(0.7, -0.15), (1.3, -0.08), (1.8, 0.05), (2.25, -0.1), (2.5, 0.08)]), 0.13 * h, 0.03 * h, PINK, INK, 0.035 * h, gold=False)
    for (x, y, dy, w) in ((1.98, 0.5, -0.42, 0.11), (1.45, 0.37, -0.24, 0.08), (1.05, 0.26, -0.2, 0.07), (1.82, -0.46, 0.34, 0.09), (1.35, -0.46, 0.2, 0.07)):
        pt.poly(L([(x - w, y), (x + w, y), (x, y + dy)]), WHITE)
    # skull: a bossed brow, a long muzzle turned up at a bulbous nose
    _blob(pt, L([(-0.95, 0.1), (-0.75, 0.85), (-0.1, 1.24), (0.5, 1.12), (0.92, 0.84), (1.45, 0.84), (1.95, 1.18), (2.42, 1.1), (2.6, 0.72), (2.3, 0.46),
                 (1.5, 0.34), (0.8, 0.16), (0.3, -0.12), (-0.2, -0.62), (-0.8, -0.55)]), GOLD, DEEP, ew)
    pt.line(L([(1.0, 0.72), (1.45, 0.7), (1.9, 0.86)]), 0.07 * h, DEEP, True)
    pt.disc(*L([(2.12, 0.86)])[0], 0.17 * h, PALE, True)
    pt.disc(*L([(2.2, 0.8)])[0], 0.085 * h, INK)
    pt.line(L([(-0.15, -0.35), (0.1, 0.1), (0.02, 0.5)]), 0.07 * h, DEEP, True)                            # the cheek
    _blob(pt, L([(-0.35, 0.72), (-0.75, 1.3), (-1.2, 1.42), (-1.0, 0.85)]), PALE, DEEP, 0.07 * h)         # ear
    # eye under a flaming brow
    pt.disc(*L([(0.62, 0.66)])[0], 0.27 * h, DEEP, True)
    pt.disc(*L([(0.62, 0.66)])[0], 0.21 * h, WHITE)
    pt.disc(*L([(0.7, 0.66)])[0], 0.12 * h, INK)
    for (x1, y1, x2, y2) in ((0.45, 1.3, -0.1, 1.7), (0.75, 1.3, 0.5, 1.85), (1.0, 1.15, 1.05, 1.65)):
        ribbon(pt, L([(0.6, 0.93), (x1, y1), (x2, y2)]), 0.13 * h, 0.01 * h, PALE, DEEP, 0.05 * h, n=10)
    # whiskers
    ribbon(pt, L([(2.3, 0.95), (3.0, 1.25), (3.35, 1.95), (2.95, 2.6), (2.35, 2.55)]), 0.085 * h, 0.015 * h, GOLD, DEEP, 0.05 * h)
    ribbon(pt, L([(2.35, 0.55), (3.1, 0.3), (3.5, -0.45), (3.15, -1.2), (2.6, -1.3)]), 0.08 * h, 0.015 * h, GOLD, DEEP, 0.05 * h)


def draw(pt, path, r0, seed=0, head=1.0, legs=((0.33, -1, 0.1), (0.42, 1, 0.75), (0.7, 1, 0.15), (0.78, -1, 0.85)), up=None):
    """A gilt dragon along `path` (tail -> head).  legs: (place along the spine, side 1 = back / -1 = belly, stride)."""
    P = catmull(np.asarray(path, float)[:: max(1, len(path) // 24)] if len(path) > 40 else path, 120)
    n = len(P)
    t = np.linspace(0, 1, n)
    tan = np.gradient(P, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None] + 1e-12
    nor = np.stack([tan[:, 1], -tan[:, 0]], 1)
    if (nor[:, 1].mean() > 0) if up is None else (float(np.dot(nor[-1], up)) < 0):
        nor = -nor                                                        # the crest is on the upper side
    r = r0 * np.interp(t, [0, 0.05, 0.22, 0.48, 0.74, 0.88, 1.0], [0.1, 0.22, 0.56, 0.95, 1.0, 0.76, 0.66])
    step = max(1, int(round(0.52 * r0 / (np.linalg.norm(P[1] - P[0]) + 1e-9))))
    # tail: a tuft of flames
    a0, s0 = -tan[0], nor[0]
    for k, (ang, ln) in enumerate(((-0.95, 2.2), (-0.5, 3.1), (0.0, 3.7), (0.5, 3.1), (0.95, 2.2))):
        e = a0 * math.cos(ang) + s0 * math.sin(ang)
        f = -a0 * math.sin(ang) + s0 * math.cos(ang)
        ribbon(pt, [P[0], P[0] + e * r0 * ln * 0.4 + f * r0 * 0.3, P[0] + e * r0 * ln * 0.7 - f * r0 * 0.12, P[0] + e * r0 * ln + f * r0 * 0.35], 0.26 * r0, 0.015 * r0,
               PALE if k % 2 else GOLD, DEEP, 0.08 * r0)
    for (tl, side, lean) in legs:                                         # the far pair first
        if side > 0:
            i = int(tl * (n - 1))
            _leg(pt, P[i], tan[i], nor[i] * 0.85, r0 * 0.9, lean, near=False)
    # crest: a comb of back-swept fins
    for i in range(3, n - 4, max(1, int(round(step * 1.1)))):
        p, a, s = P[i], tan[i], nor[i]
        for ew, c in ((0.13, DEEP), (0.0, PALE)):
            q = 1 + ew
            pt.poly([p + s * r[i] * 0.6 + a * r[i] * 0.62 * q, p + s * r[i] * (1.5 + ew) - a * r[i] * 0.05, p + s * r[i] * (2.0 + 1.6 * ew) - a * r[i] * (0.85 + ew),
                     p + s * r[i] * 0.6 - a * r[i] * 0.55 * q], c, True)
    for i in range(n):
        pt.disc(*P[i], r[i] * 1.2 + 0.03 * r0, DEEP, True)
    for i in range(n):
        pt.disc(*P[i], r[i], GOLD, True)
    for i in range(n):                                                    # light along the back, the pale belly
        pt.disc(*(P[i] + nor[i] * r[i] * 0.3), r[i] * 0.44, (236, 190, 98), True)
    for i in range(n):
        pt.disc(*(P[i] - nor[i] * r[i] * 0.66), r[i] * 0.33, PALE, True)
    for i in range(2, n - 2, max(1, int(round(step * 0.55)))):            # belly plates
        p, s, a = P[i], nor[i], tan[i]
        pt.line([p - s * r[i] * 0.36, p - s * r[i] * 0.72 - a * r[i] * 0.07, p - s * r[i] * 1.0], max(0.055 * r[i], 0.0011), DEEP, True)
    for j, i in enumerate(range(3, n - 4, max(1, int(round(step * 0.8))))):    # scales: rows of small arcs, each over the gap before
        p, a, s = P[i], tan[i], nor[i]
        for q in ((-0.18, 0.24, 0.66) if j % 2 else (0.03, 0.45, 0.85)):
            c = p + s * r[i] * q
            pt.line([c + s * r[i] * 0.21 + a * r[i] * 0.12, c + s * r[i] * 0.12 - a * r[i] * 0.2, c - s * r[i] * 0.12 - a * r[i] * 0.2,
                     c - s * r[i] * 0.21 + a * r[i] * 0.12], max(0.06 * r[i], 0.0011), DEEP, True)
    for (tl, side, lean) in legs:
        if side < 0:
            i = int(tl * (n - 1))
            _leg(pt, P[i], tan[i], -nor[i], r0, lean)
    # a flame band from each shoulder
    for tl in (0.36, 0.72):
        i = int(tl * (n - 1))
        p, a, s = P[i], tan[i], nor[i]
        for ln, y in ((3.6, 1.2), (2.6, 1.9)):
            ribbon(pt, [p + s * r[i] * 0.9, p + s * r0 * (y + 0.5) - a * r0 * ln * 0.35, p + s * r0 * (y + 0.1) - a * r0 * ln * 0.7, p + s * r0 * (y + 0.8) - a * r0 * ln],
                   0.2 * r0, 0.015 * r0, GOLD, DEEP, 0.06 * r0)
    _head(pt, P[-1] + tan[-1] * r0 * 0.25, tan[-1], nor[-1], r0 * 1.02 * head)


def cloud(pt, u, v, R, k=0, sd=1, gold=None, tail=True):
    """A 如意 cloud: three scrolled lobes and a tail drawn out behind (sd: which way it trails)."""
    dk, lt = CLOUDS[k % len(CLOUDS)] if gold is None else (gold, PALE)
    g = gold is not None
    md = tuple((a + b) // 2 for a, b in zip(dk, lt))
    if tail:
        for (y, ln, w) in ((0.28, 3.6, 0.26), (0.02, 2.6, 0.2)):
            ribbon(pt, [(u, v + R * y), (u + sd * R * ln * 0.45, v + R * (y + 0.22)), (u + sd * R * ln * 0.75, v + R * (y - 0.05)), (u + sd * R * ln, v + R * (y + 0.12))],
                   w * R, 0.03 * R, md, WHITE if not g else DEEP, 0.07 * R, gold=g)
    lob = ((-0.78, 0.16, 0.56), (0.78, 0.16, 0.56), (0.0, -0.3, 0.72))
    for q, c in ((1.16, WHITE if not g else DEEP), (1.0, lt), (0.74, md), (0.45, dk)):
        for (du, dv, rr) in lob:
            pt.disc(u + du * R, v + dv * R, rr * R * q, c, g)
    for (du, dv, rr) in lob:                                              # the scroll in each lobe
        a = np.linspace(0.4, 5.2, 14)
        rad = rr * R * np.linspace(0.5, 0.1, 14)
        pt.line(np.stack([u + du * R + rad * np.cos(a), v + dv * R + rad * np.sin(a)], 1), 0.085 * R, lt if not g else DEEP, g)


def pearl(pt, u, v, R):
    """火焰寶珠: the pearl, banded in light, in a crown of flames."""
    for k, (ang, ln) in enumerate(((-2.5, 1.7), (-2.05, 2.5), (-1.57, 3.1), (-1.09, 2.5), (-0.64, 1.7), (0.4, 1.4), (2.74, 1.4))):
        e, f = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
        c = np.array([u, v])
        ribbon(pt, [c + e * R * 0.8, c + e * R * (0.8 + ln * 0.4) + f * R * 0.26, c + e * R * (0.8 + ln * 0.75) - f * R * 0.16, c + e * R * (0.8 + ln) + f * R * 0.12],
               0.36 * R, 0.02 * R, GOLD if k % 2 == 0 else PALE, DEEP, 0.09 * R)
    pt.disc(u, v, R * 1.2, DEEP, True)
    pt.disc(u, v, R * 1.05, GOLD, True)
    pt.disc(u, v, R * 0.84, RED)
    pt.disc(u, v, R * 0.6, PINK)
    pt.disc(u, v, R * 0.34, WHITE)
