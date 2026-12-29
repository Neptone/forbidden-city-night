"""Clothes cut and hung as cloth.

A Ming robe is cut flat: front and back are two T-shaped sheets, body and sleeves in one, folded over
the shoulders and sewn up the sides.  Here the same pattern is laid round a jointed body standing with
arms outstretched, the body moves into its pose (or walks) and the cloth falls on it, simulated - so the
folds, the bunched sleeves and the swing of a hem are those of a real garment and no two poses hang alike.

The simulations are slow (half a minute each) and are kept in cache/cloth/<name>.npz; `figure(name)`
returns one, running it first in a process of its own if it is missing.  `python fc/cloth.py a b c`
runs the named ones, `python fc/cloth.py all` every figure (four at a time)."""
import math
import os
import subprocess
import sys
import zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(HERE), 'cache', 'cloth')

VERSION = 6
FPS = 24
CYCLE = 24                                  # frames in a walking cycle (two steps)
PHASES = 8                                  # poses kept of it


def _s(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _rot(ax, a):
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][ax]
    M = np.eye(3)
    M[i, i] = M[j, j] = c
    M[i, j], M[j, i] = -s, s
    return M


def _unit(v):
    return np.asarray(v, float) / max(np.linalg.norm(v), 1e-9)


def ik(S, W, hint, l1, l2):
    """Two-bone chain from S toward W, the middle joint bent toward `hint`: (joint, end)."""
    S, W = np.asarray(S, float), np.asarray(W, float)
    d = W - S
    u = _unit(d)
    L = min(max(np.linalg.norm(d), abs(l1 - l2) + 0.02), (l1 + l2) * 0.997)
    a = (l1 ** 2 - l2 ** 2 + L ** 2) / (2 * L)
    h = math.sqrt(max(l1 ** 2 - a ** 2, 0.0))
    n = _unit(np.asarray(hint, float) - u * float(np.dot(hint, u)))
    return S + u * a + n * h, S + u * L


# ─────────────────────────────────────────────────────────── the body
# Front is -y, up +z; the figure's left hand is at +x ('L'), its right at -x ('R').  Metres, for a man of
# about 1.68 m in padded winter underclothes.
UPPER, FORE, THIGH, SHIN = 0.285, 0.26, 0.425, 0.425
TPOSE = dict(handL=(0.74, 0.0, 1.38), handR=(-0.74, 0.0, 1.38), elbL=(0.0, 1.0, -0.4), elbR=(0.0, 1.0, -0.4))
STAND = dict(lean=0.03, side=0.0, twist=0.0, hip=(0.0, 0.0, 0.0), head=(0.0, 0.0, 0.0), girth=1.0,
             handL=(0.3, -0.06, 0.8), handR=(-0.3, -0.06, 0.8), elbL=(0.6, 1.0, 0.0), elbR=(-0.6, 1.0, 0.0),
             footL=(0.105, 0.0, 0.0, 0.0), footR=(-0.105, 0.0, 0.0, 0.0), turnL=0.25, turnR=-0.25)


def joints(p):
    """Joint positions and frames for a pose."""
    J = {}
    pel = np.array([0.0, 0.0, 0.925]) + np.asarray(p['hip'], float)
    yaw = p.get('hipyaw', 0.0)
    J['pel'] = pel

    def spine(h):
        """Point and frame at height h above the pelvis along the bent back."""
        n = 12
        q, R = pel.copy(), _rot(2, yaw)
        for k in range(n):
            t = _s((k + 0.5) / n * h / 0.5)
            R = _rot(2, yaw + (p['twist'] - yaw) * t) @ _rot(1, p['side'] * t) @ _rot(0, p['lean'] * t)
            q = q + R @ np.array([0.0, 0.0, h / n])
        return q, R
    J['spine'] = spine
    ch, Rc = spine(0.44)
    J['chest'], J['Rc'] = ch, Rc
    for s, k in (('L', 1.0), ('R', -1.0)):
        J['sh' + s] = ch + Rc @ np.array([k * 0.168, 0.01, p.get('shrug', 0.0) - 0.022])
        hp = pel + _rot(2, yaw) @ np.array([k * 0.09, 0.0, -0.03])
        fx, fy, fz, fp = p['foot' + s]
        an = np.array([fx, fy + 0.03, fz + 0.095])
        # the ankle rides up as the heel comes off the ground
        an += np.array([0.0, 0.12 * (1 - math.cos(fp)), 0.13 * max(0.0, math.sin(fp))])
        kn, an = ik(hp, an, (0.25 * k, -1.0, 0.0), THIGH, SHIN)
        J['hp' + s], J['kn' + s], J['an' + s] = hp, kn, an
        el, wr = ik(J['sh' + s], p['hand' + s], p['elb' + s], UPPER, FORE)
        J['el' + s], J['wr' + s] = el, wr
    nk, Rn = spine(0.52)
    hy, hp_, hr = p['head']
    Rh = Rc @ _rot(2, hy) @ _rot(1, hr) @ _rot(0, hp_)
    J['neck'], J['Rh'] = nk, Rh
    J['head'] = nk + Rn @ np.array([0.0, -0.012, 0.045]) + Rh @ np.array([0.0, -0.014, 0.115])
    return J


def _capsule(p0, p1, r0, r1, n=12, m=4):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = _unit(p1 - p0)
    ref = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = _unit(np.cross(u, ref))
    b = np.cross(u, a)
    ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.cos(ph)[:, None] * a + np.sin(ph)[:, None] * b
    V = [(p0 - u * r0)[None]]
    for k in range(1, m + 1):
        t = math.pi / 2 * k / m
        V.append(p0 - u * r0 * math.cos(t) + ring * r0 * math.sin(t))
    for k in range(m, 0, -1):
        t = math.pi / 2 * k / m
        V.append(p1 + u * r1 * math.cos(t) + ring * r1 * math.sin(t))
    V.append((p1 + u * r1)[None])
    return np.concatenate(V), _tube_faces(n, 2 * m)


def _tube_faces(n, rings):
    F = [(0, 1 + (i + 1) % n, 1 + i) for i in range(n)]
    for k in range(rings - 1):
        o = 1 + k * n
        F += [(o + i, o + (i + 1) % n, o + n + (i + 1) % n, o + n + i) for i in range(n)]
    o = 1 + (rings - 1) * n
    F += [(o + i, o + (i + 1) % n, o + n) for i in range(n)]
    return F


TORSO = [(-0.13, 0.17, 0.135), (-0.04, 0.183, 0.145), (0.06, 0.18, 0.145), (0.16, 0.172, 0.142), (0.26, 0.178, 0.142), (0.35, 0.183, 0.138),
         (0.405, 0.18, 0.122), (0.44, 0.155, 0.104), (0.472, 0.112, 0.086), (0.5, 0.074, 0.07), (0.525, 0.058, 0.06), (0.58, 0.055, 0.057)]


def body(p):
    """The mannequin in pose p: (V, F), the same faces for every pose."""
    J = joints(p)
    g = p['girth']
    parts = []
    n = 22
    ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
    R = []
    for h, w, d in TORSO:
        q, Rs = J['spine'](h)
        gw = 1 + (g - 1) * max(0.0, 1 - h / 0.5)
        belly = -0.35 * (g - 1) * math.exp(-((h - 0.1) / 0.16) ** 2)
        E = np.stack([w * gw * np.cos(ph), d * gw * np.sin(ph) + belly * np.clip(-np.sin(ph), 0, 1), np.zeros(n)], 1)
        R.append(q + E @ Rs.T)
    parts.append((np.concatenate([R[0].mean(0)[None]] + R + [R[-1].mean(0)[None]]), _tube_faces(n, len(R))))
    for s in 'LR':
        k = 1.0 if s == 'L' else -1.0
        parts.append(_capsule(J['sh' + s], J['el' + s], 0.062, 0.052))
        parts.append(_capsule(J['el' + s], J['wr' + s], 0.053, 0.042))
        parts.append(_capsule(J['wr' + s], J['wr' + s] + _unit(J['wr' + s] - J['el' + s]) * 0.1, 0.04, 0.03))
        parts.append(_capsule(J['hp' + s], J['kn' + s], 0.1 * g ** 0.5, 0.075))
        parts.append(_capsule(J['kn' + s], J['an' + s], 0.075, 0.058))
        fx, fy, fz, fp = p['foot' + s]
        Rf = _rot(2, p['turn' + s]) @ _rot(0, fp)
        an = J['an' + s]
        parts.append(_capsule(an + Rf @ np.array([0, 0.04, -0.04]), an + Rf @ np.array([0, -0.15, -0.045]), 0.052, 0.045))
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v)
        F += [tuple(i + o for i in t) for t in f]
        o += len(v)
    return np.concatenate(V), F


def blend(p, t):
    """Arms from outstretched (t=0) to where pose p wants them (t=1), swinging about the shoulder."""
    q = dict(p)
    for s, k in (('L', 1.0), ('R', -1.0)):
        S = joints(p)['sh' + s]
        a, b = np.asarray(TPOSE['hand' + s], float) - S, np.asarray(p['hand' + s], float) - S
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        # by way of a point out to the side and a little to the front, so the arm never swings through the body
        ua, ub = _unit(a), _unit(b)
        w = math.acos(max(-1.0, min(1.0, float(np.dot(ua, ub)))))
        u = ua if w < 1e-3 else (math.sin((1 - t) * w) * ua + math.sin(t * w) * ub) / math.sin(w)
        u = _unit(u + np.array([0.25 * k, -0.35, 0.0]) * math.sin(math.pi * t) * 0.6)
        q['hand' + s] = tuple(S + u * (la + (lb - la) * t))
        q['elb' + s] = tuple(np.asarray(TPOSE['elb' + s], float) * (1 - t) + np.asarray(p['elb' + s], float) * t)
    return q


def gait(p, ph, amp=1.0):
    """Pose p walking on the spot (as on a treadmill, forward = -y) at phase ph of the cycle; the left heel
    strikes at 0, the right at 0.5.  amp 0..1: from standing still to a full stride."""
    q = dict(p)
    A = p.get('stride', 0.3) * amp
    for s, k, o in (('L', 1.0, 0.0), ('R', -1.0, 0.5)):
        f = (ph + o) % 1.0
        x = k * 0.085
        if f < 0.6:                                             # on the ground, carried back at the walking speed
            t = f / 0.6
            y, z = -A + 2 * A * t, 0.0
            pit = -0.28 * _s(1 - t / 0.18) + 0.62 * _s((t - 0.62) / 0.38)
        else:                                                   # swung forward
            t = (f - 0.6) / 0.4
            y, z = A - 2 * A * _s(t), 0.06 * math.sin(math.pi * min(1.0, t * 1.15)) if t < 0.87 else 0.0
            pit = 0.62 - 0.9 * _s(t / 0.9)
        q['foot' + s] = (x, y, z * amp, pit * amp)
    c = 4 * math.pi * ph
    q['hip'] = (p['hip'][0] + amp * 0.018 * math.sin(2 * math.pi * (ph + 0.03)), p['hip'][1], p['hip'][2] - amp * (0.022 + 0.016 * math.cos(c - 0.3)))
    q['hipyaw'] = -0.09 * amp * math.cos(2 * math.pi * ph)
    q['twist'] = p['twist'] + 0.05 * amp * math.cos(2 * math.pi * ph)
    for s, k in (('L', 1.0), ('R', -1.0)):
        sw = amp * p.get('swing', 0.0) * math.cos(2 * math.pi * ph) * k
        hx, hy, hz = p['hand' + s]
        q['hand' + s] = (hx, hy + sw, hz - amp * 0.012 * math.cos(c) + 0.25 * abs(sw))
    return q


# ─────────────────────────────────────────────────────────── the patterns
def robe(hem=0.43, z0=0.14, chest=0.275, cuff=0.98, bag=0.48, wrist=0.25, nz=48, na=16, nx=30, ks=32, neck=0.08, skirt=None, tuck=None, line=None):
    """The flat pattern of a round-collared robe with 琵琶袖 sleeves, laid round the outstretched body.
    hem: half the width of the skirt at its edge; bag: greatest depth of the sleeve; wrist: depth of its
    mouth; cuff: how far out the sleeve reaches (well past the hand: 袖長過手).  line: widen steadily from the breast down to the hem
    (a full robe that hangs in folds), with this much of the hem's width reached at knee and hip.
    skirt: a 貼裏 instead - from the waist seam (height, half its width) down a skirt of many pleats, `hem` half its width at the
    edge; the rows below it are laid out already pleated, four columns to a pleat.  tuck: (0 front / 1 back, where between the side
    seams, -1 to 1) of the corner of the skirt that is tucked into the band.
    Returns V, F, pat (x, z on the pattern, 0 front / 1 back) and the vertices to be held: at either wrist, L and R; with a
    skirt also W, the waist, as (vertex, side, u), and T, the corner tucked up."""
    ztop, zarm = 1.475, 1.135
    if skirt:
        zw, ww = skirt
        nu = int(round((zarm - zw) / 0.026))
        zs = np.concatenate([np.linspace(z0, zw, nz - nu, endpoint=False), np.linspace(zw, zarm, nu, endpoint=False), np.linspace(zarm, ztop, na + 1)])
        iw = nz - nu
    else:
        zs = np.concatenate([np.linspace(z0, zarm, nz, endpoint=False), np.linspace(zarm, ztop, na + 1)])
    ia, iN = nz, nz + na

    def hw(z):
        if skirt:
            return ww + (hem - ww) * (zw - z) / (zw - z0) if z < zw else np.interp(z, [zw, zarm, ztop], [ww, chest, chest - 0.01])
        if line:
            return np.interp(z, [z0, 0.45, 0.8, 1.0, zarm, ztop], [hem, hem * line, hem * (line - 0.2), (chest + hem * (line - 0.2)) / 2 - 0.012, chest, chest - 0.01])
        return np.interp(z, [z0, 0.45, 0.8, 1.0, zarm, ztop], [hem, hem * 0.88, hem * 0.76, 0.318 if hem > 0.4 else 0.3, chest, chest - 0.01])

    def low(x):                                                 # lower edge of the sleeve
        t = (x - chest) / (cuff - chest)
        d = np.interp(t, [0, 0.2, 0.45, 0.68, 0.85, 0.95, 1.0], [ztop - zarm, 0.8 * bag + 0.05, bag * 0.98, bag, bag * 0.86, 0.5 * (bag + wrist), wrist])
        return ztop - d
    V, pat, idx = [], [], {}

    def put(key, x, y, z, side):
        idx[key] = len(V)
        V.append((x, y, z))
        pat.append((x, z, side))
    F = []
    for side, sg in ((0, -1.0), (1, 1.0)):
        for i, z in enumerate(zs):
            w = float(hw(z))
            for j in range(nx + 1):
                u = -1 + 2 * j / nx
                x = u * w
                seam = (j in (0, nx) and i <= ia) or (i == iN and abs(x) >= neck)
                if side and seam:
                    idx[(1, i, j)] = idx[(0, i, j)]
                    continue
                tz = max(0.0, (z - 1.15) / (ztop - 1.15))
                dp = 0.215 * math.sqrt(max(0.0, 1 - abs(u) ** 2.4)) * math.sqrt(max(0.0, 1 - tz ** 2.2))
                if i > ia:                                      # toward the armhole it opens into the sleeve
                    zc, hh = (zarm + ztop) / 2, (ztop - zarm) / 2
                    dp = max(dp, 0.105 * math.sqrt(max(0.0, 1 - ((z - zc) / hh) ** 2)) * min(1.0, abs(u) * 1.4))
                zz = z
                if abs(x) < neck:                               # the round neckline, cut lower in front
                    c = math.sqrt(1 - (x / neck) ** 2)
                    zz = z - (0.05 if side == 0 else 0.015) * c * max(0.0, (z - 1.3) / (ztop - 1.3)) ** 2
                    if i == iN:
                        dp = 0.092 * c
                    elif i > iN - 5:
                        dp = max(dp, 0.095 * c)
                y = 0.0 if seam else sg * dp
                if skirt and z < zw + 0.08:
                    # round the legs in an ever wider oval, the cloth that is too much for it standing in pleats
                    t = (zw - z) / (zw - z0)
                    W, D = np.interp(t, [0, 1], [ww * 0.98, 0.4]), np.interp(t, [0, 1], [0.2, 0.34])
                    cell, step = 2 * w / nx, math.pi * (W + D) / 2 / nx
                    a = math.sqrt(max(cell ** 2 - step ** 2, 0.0)) * (0.0, 1.0, 0.0, -1.0)[(j + side * nx) % 4]
                    th = u * math.pi / 2
                    k = _s((zw + 0.08 - z) / 0.08)
                    x_, y_ = (W + a) * math.sin(th), sg * (D + a) * math.cos(th) * (0.0 if seam else 1.0)
                    put((side, i, j), x + (x_ - x) * k, y + (y_ - y) * k, z, side)
                    pat[-1] = (x, z, side)
                    continue
                put((side, i, j), x, y, zz if not seam else z, side)
        for i in range(iN):
            for j in range(nx):
                q = [idx[(side, i, j)], idx[(side, i, j + 1)], idx[(side, i + 1, j + 1)], idx[(side, i + 1, j)]]
                F.append(tuple(q if side == 0 else q[::-1]))
        for k_, (jj, d) in enumerate(((nx, 1.0), (0, -1.0))):   # sleeves grow out of the body's edge
            for i in range(ia, iN + 1):
                idx[(side, 's', k_, i, 0)] = idx[(side, i, jj)]
                for k in range(1, ks + 1):
                    x = chest + (cuff - chest) * k / ks
                    lo = float(low(x))
                    v = (i - ia) / (iN - ia)
                    z = lo + (ztop - lo) * v
                    if side and i in (ia, iN):
                        idx[(1, 's', k_, i, k)] = idx[(0, 's', k_, i, k)]
                        continue
                    y = sg * 0.1 * math.sqrt(max(0.0, 1 - (2 * v - 1) ** 2))
                    put((side, 's', k_, i, k), d * x, y, z, side)
            for i in range(ia, iN):
                for k in range(ks):
                    q = [idx[(side, 's', k_, i, k)], idx[(side, 's', k_, i, k + 1)], idx[(side, 's', k_, i + 1, k + 1)], idx[(side, 's', k_, i + 1, k)]]
                    if (side == 0) != (d > 0):
                        q = q[::-1]
                    F.append(tuple(q))
    V = np.array(V, float)
    held = {}
    for k_, s in ((0, 'L'), (1, 'R')):
        k = ks - 3
        held[s] = sorted({idx[(side, 's', k_, i, k)] for side in (0, 1) for i in range(iN - 4, iN + 1)})
    if skirt:
        held['W'] = sorted({idx[(side, iw, j)]: (side, -1 + 2 * j / nx, (0.0, 1.0, 0.0, -1.0)[(j + side * nx) % 4]) for side in (0, 1) for j in range(nx + 1)}.items())
        if tuck:
            j0 = int(round((tuck[1] + 1) / 2 * nx))
            held['T'] = [idx[(tuck[0], i, j)] for i in range(2) for j in range(j0 - 3, j0 + 4)]
    return V, F, np.array(pat, float), held


def girded(p, spec, V, held, t=1.0, tuck=None):
    """Where the waist of a skirt belongs in pose p: gathered under the band `spec` (t 0..1: from where the pattern has it to
    there); and the corner of the skirt that is tucked into the band."""
    w, d, z, tilt = spec
    q, R = joints(p)['spine'](z - 0.925)
    out = {}
    for k, (side, u, c) in held['W']:
        th = u * math.pi / 2
        x, y = (w - 0.018 + 0.003 * c) * math.sin(th), (1.0 if side else -1.0) * (d - 0.018 + 0.003 * c) * math.cos(th)
        out[k] = V[k] + (q + R @ np.array([x, y, tilt * y / d]) - V[k]) * _s(t / 0.62)
    if tuck and held.get('T'):
        T = V[held['T']]
        th, sg = tuck[1] * math.pi / 2, 1.0 if tuck[0] else -1.0
        n = np.array([math.sin(th), sg * math.cos(th), 0.0])
        c = q + R @ np.array([(w + 0.02) * n[0], (d + 0.02) * n[1], 0.012])
        m = T.mean(0)
        e = _s((t - 0.25) / 0.75)
        for k, v in zip(held['T'], T):
            out[k] = v + (c + (v - m) * np.array([0.35, 0.35, 0.35]) - v) * e + n * 0.3 * math.sin(math.pi * e)
    return out


def cuffs(p, V, held):
    """Where the held vertices of each sleeve belong in pose p: round the hand, `cuffL/R` metres past its end."""
    J = joints(p)
    out = {}
    for s, k in (('L', 1.0), ('R', -1.0)):
        u = _unit(J['wr' + s] - J['el' + s])
        ref = np.array([0.0, 0.35, -1.0])
        d = _unit(ref - u * float(ref @ u))
        t = np.cross(u, d) * k
        c = J['wr' + s] + u * (0.13 + p.get('cuff' + s, 0.05))
        Q = V[held[s]]
        q0 = np.array([Q[:, 0].mean(), 0.0, 1.40])
        o = Q - q0
        out[s] = c + (o[:, 0] * k)[:, None] * u - o[:, 2][:, None] * d - o[:, 1][:, None] * t * -1.0
    return out


def cloak(z0=0.42, flare=0.8, nz=36, nu=132, folds=12, deep=0.1):
    """A winter cloak (斗篷): three quarters of a circle of heavy cloth gathered to the neck, open in front.  It is laid out in
    the folds it will hang in - a dozen, no two alike, that begin under the shoulders and deepen to the hem: a smooth cone of
    cloth stays a cone, and he who wears it a chessman."""
    V, pat = [], []
    a = np.linspace(-math.pi / 2 + 0.16, 1.5 * math.pi - 0.16, nu + 1)
    u = np.linspace(0, 1, nu + 1)
    bend = folds * u + 0.55 * np.sin(2 * math.pi * 2 * u + 0.7) + 0.3 * np.sin(2 * math.pi * 5 * u + 2.1)
    wave = np.sin(2 * math.pi * bend) * (0.75 + 0.35 * np.sin(2 * math.pi * 3 * u + 1.3))
    for i in range(nz + 1):
        t = i / nz                                              # collar to hem along a cone well clear of the body
        r = 0.095 + (flare - 0.095) * t ** 0.72
        z = 1.5 - (1.5 - z0 + 0.12) * t ** 1.12
        w = deep * _s((t - 0.16) / 0.6)
        for q, k in zip(a, wave):
            V.append(((r + w * k) * math.cos(q), 0.92 * (r + w * k) * math.sin(q), z))
            pat.append((q, 1 - t, 2))
    w = nu + 1
    F = [(i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1) for i in range(nz) for j in range(nu)]
    return np.array(V, float), F, np.array(pat, float)


def hoop(p, w, d, z, tilt, r=0.013, n=44, m=6, tall=2.4):
    """The belt: a stiff ring round the waist, following the lean of the back."""
    J = joints(p)
    q, R = J['spine'](z - 0.925)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    b = np.linspace(0, 2 * math.pi, m, endpoint=False)
    A, B = np.meshgrid(a, b, indexing='ij')
    P = np.stack([(w + r * np.cos(B)) * np.cos(A), (d + r * np.cos(B)) * np.sin(A), tall * r * np.sin(B) + tilt * np.sin(A)], -1).reshape(-1, 3)
    F = [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(n) for j in range(m)]
    return q + P @ R.T, F


# ─────────────────────────────────────────────────────────── the wardrobe
def _p(**k):
    q = dict(STAND)
    q.update(k)
    return q


def _girdle(p, mw, md, z, tilt=0.0):
    """A belt's ring (half-width, half-depth, height, dip in front) `mw`, `md` clear of the body at that height."""
    h, g = z - 0.925, p['girth']
    w, d = np.interp(h, [t[0] for t in TORSO], [t[1] for t in TORSO]), np.interp(h, [t[0] for t in TORSO], [t[2] for t in TORSO])
    gw = 1 + (g - 1) * max(0.0, 1 - h / 0.5)
    return round(float(w * gw + mw), 4), round(float(d * gw + 0.35 * (g - 1) * math.exp(-((h - 0.1) / 0.16) ** 2) + md), 4), z, tilt


# officials: a full robe down to the instep, of a heavy but limp silk that falls in deep folds from under a loose stiff belt
# (cut narrow and stopping at the shin it was a smooth cone on two boots)
# (and a hand's breadth clear of the snow, so that the boots are seen: touching it, the men were set down on it like chessmen)
FULL = dict(hem=0.58, z0=0.115, line=0.84, nx=40, nz=56)
OFF = dict(kind='robe', cut=FULL, cloth=dict(bend=0.5), hold=58, belt=(0.045, 0.04, 0.985, 0.03))
# 貼裏 of the palace eunuchs: wide sleeves, a skirt of twenty-seven deep pleats, the top pulled up through a broad woven band and
# falling over it, so that the hem swings "eight or nine inches" clear of the snow
SKIRT = dict(z0=0.2, hem=0.76, skirt=(0.93, 0.27))
EUN = dict(kind='robe', cut=dict(SKIRT, chest=0.268, cuff=0.88, bag=0.43, wrist=0.2, nz=38, nx=54), belt=(0.034, 0.032, 0.985, 0.0))


def eun(_like=EUN, **k):
    """The cut of EUN with some of its measures changed."""
    return dict(_like, cut=dict(_like['cut'], **k))


FIGURES = {
    # hands joined in the sleeves before the breast
    'gong': dict(OFF, pose=_p(handL=(0.045, -0.27, 1.13), handR=(-0.045, -0.27, 1.13), elbL=(1.0, 0.25, -0.5), elbR=(-1.0, 0.25, -0.5), head=(0.0, -0.05, 0.0))),
    # huddled against the cold, hands deep in the sleeves low before the belly, weight on one leg
    'cold': dict(OFF, pose=_p(handL=(0.0, -0.27, 1.0), handR=(0.02, -0.31, 0.99), elbL=(1.0, 0.5, -0.4), elbR=(-1.0, 0.5, -0.4), lean=0.2, shrug=0.042, side=0.05,
                              hip=(0.035, 0.02, -0.012), head=(0.15, 0.16, 0.06), footL=(0.1, -0.02, 0, 0), footR=(-0.15, -0.1, 0, 0), turnR=-0.5)),
    # an arm flung up, showing his neighbours something high on the lantern mountain
    'point': dict(OFF, pose=_p(cuffR=-0.17, handR=(-0.3, -0.42, 1.62), handL=(0.08, -0.24, 1.03), elbR=(-0.8, 0.0, -0.8), elbL=(1.0, 0.4, -0.4), side=0.05, twist=0.18, lean=-0.03,
                               head=(0.05, -0.3, 0.0), footL=(0.12, 0.08, 0, 0), footR=(-0.11, -0.12, 0, 0))),
    # hands clasped behind the back, head thrown back to look up
    'behind': dict(OFF, pose=_p(handL=(0.0, 0.22, 0.93), handR=(0.03, 0.25, 0.93), elbL=(1.0, 0.6, 0.0), elbR=(-1.0, 0.6, 0.0), lean=-0.06, head=(-0.15, -0.34, 0.0), girth=1.16,
                                footL=(0.13, -0.03, 0, 0), footR=(-0.13, 0.02, 0, 0), turnL=0.4, turnR=-0.4)),
    # turned to a neighbour, one hand held out as he makes his point
    'talk': dict(OFF, pose=_p(cuffL=-0.1, handL=(0.24, -0.36, 1.16), handR=(-0.08, -0.22, 1.03), elbL=(0.9, 0.2, -0.7), elbR=(-1.0, 0.4, -0.4), twist=0.3, lean=0.05, side=-0.03,
                              head=(0.35, 0.02, -0.06), hip=(-0.03, 0.0, 0.0), footL=(0.14, -0.08, 0, 0), footR=(-0.09, 0.03, 0, 0))),
    # stroking his beard, the other hand under the elbow
    'beard': dict(OFF, pose=_p(cuffR=-0.13, handR=(-0.03, -0.24, 1.38), handL=(-0.06, -0.24, 1.08), elbR=(-0.7, -0.3, -0.9), elbL=(1.0, 0.2, -0.5), head=(-0.2, -0.12, 0.05), lean=0.0,
                               hip=(-0.03, 0.0, -0.005), footL=(0.15, -0.09, 0, 0), footR=(-0.09, 0.02, 0, 0), turnL=0.5)),
    # an old minister bowed over his staff
    'old': dict(OFF, pose=_p(cuffR=-0.1, handR=(-0.2, -0.42, 1.02), handL=(0.04, -0.3, 0.98), elbR=(-0.9, 0.5, -0.5), elbL=(1.0, 0.4, -0.4), lean=0.42, head=(0.1, -0.32, 0.0), hip=(0.0, 0.05, -0.035),
                             girth=1.12, footL=(0.12, 0.02, 0, 0), footR=(-0.12, -0.06, 0, 0))),
    # arms hanging, looking up
    'gaze': dict(OFF, pose=_p(cuffL=-0.02, cuffR=-0.02, handL=(0.27, -0.1, 0.83), handR=(-0.28, -0.04, 0.82), head=(0.2, -0.3, 0.05), side=-0.04, hip=(-0.035, 0.0, -0.01), footL=(0.15, -0.1, 0, 0),
                              footR=(-0.08, 0.02, 0, 0), turnL=0.55)),
    # leaning over to speak in someone's ear, a sleeve raised to the mouth
    'ear': dict(OFF, pose=_p(handL=(0.12, -0.2, 1.42), handR=(-0.06, -0.24, 1.02), elbL=(0.9, -0.2, -0.8), elbR=(-1.0, 0.4, -0.4), side=0.17, lean=0.1, head=(0.5, 0.05, 0.12),
                             hip=(-0.04, 0.0, -0.01), footL=(0.13, 0.0, 0, 0), footR=(-0.1, 0.06, 0, 0))),
    # at a brazier: leaning over it with both hands spread to the coals, and one who gives it a hand at a time
    # (both well bent, the seat pushed back and the shoulders up about the ears: upright, with an arm out, they were dolls set round a dish)
    'warm': dict(OFF, pose=_p(cuffL=-0.15, cuffR=-0.15, handL=(0.13, -0.66, 1.02), handR=(-0.09, -0.6, 1.07), elbL=(0.8, 0.5, -0.6), elbR=(-0.8, 0.5, -0.6), lean=0.56, shrug=0.05, side=0.04,
                              hip=(0.02, 0.12, -0.05), head=(0.05, -0.16, 0.05), footL=(0.12, -0.13, 0, 0), footR=(-0.13, 0.1, 0, 0), turnL=0.3)),
    'warm2': dict(OFF, pose=_p(cuffR=-0.15, handR=(-0.13, -0.63, 1.03), handL=(0.06, -0.36, 0.97), elbR=(-0.8, 0.4, -0.6), elbL=(1.0, 0.4, -0.4), lean=0.44, shrug=0.05, twist=0.16, side=0.07,
                               head=(-0.42, -0.1, -0.06), hip=(0.05, 0.09, -0.04), footL=(0.1, 0.05, 0, 0), footR=(-0.14, -0.17, 0, 0), turnR=-0.4)),
    # stout, sleeves folded over the belly
    'stout': dict(OFF, cut=dict(FULL, hem=0.66),
                  pose=_p(girth=1.34, handL=(0.05, -0.34, 1.05), handR=(-0.05, -0.33, 1.06), elbL=(1.0, 0.4, -0.4), elbR=(-1.0, 0.4, -0.4), lean=-0.05, head=(0.0, -0.18, 0.0),
                          footL=(0.13, -0.03, 0, 0), footR=(-0.13, 0.0, 0, 0), turnL=0.45, turnR=-0.45)),
    # a hand over the eyes against the glare, looking for something high up
    'shade': dict(OFF, pose=_p(cuffR=-0.14, handR=(-0.17, -0.235, 1.585), handL=(0.07, -0.25, 1.02), elbR=(-1.0, 0.0, -0.35), elbL=(1.0, 0.4, -0.4), head=(-0.12, -0.3, 0.03), lean=-0.02, side=-0.04, twist=-0.12,
                               hip=(-0.035, 0.0, -0.01), footL=(0.15, -0.08, 0, 0), footR=(-0.09, 0.03, 0, 0), turnL=0.5)),
    # 作揖: joined sleeves raised before the face, bowing to someone he has just met
    'yi': dict(OFF, pose=_p(handL=(0.045, -0.44, 1.31), handR=(-0.045, -0.44, 1.31), elbL=(1.0, 0.0, -0.5), elbR=(-1.0, 0.0, -0.5), lean=0.4, head=(0.0, 0.1, 0.0), hip=(0.0, 0.06, -0.01),
                            footL=(0.09, -0.02, 0, 0), footR=(-0.09, 0.0, 0, 0))),
    # pressing forward to see, his weight on the front foot, the skirt of his robe held up out of the snow
    'crane': dict(OFF, pose=_p(cuffL=-0.12, handL=(0.2, -0.3, 0.86), handR=(-0.04, -0.3, 1.1), elbL=(1.0, 0.5, -0.2), elbR=(-1.0, 0.4, -0.4), lean=0.27, twist=0.1, head=(0.12, -0.56, 0.0), hip=(0.0, -0.05, -0.03),
                               footL=(0.1, -0.24, 0, 0), footR=(-0.12, 0.17, 0, 0), turnR=-0.45)),
    # an arm laid about the shoulders of the man on his left, his head bent toward him
    'arm': dict(OFF, pose=_p(cuffL=-0.13, handL=(0.55, -0.02, 1.34), handR=(-0.06, -0.26, 1.04), elbL=(0.4, 0.9, -0.2), elbR=(-1.0, 0.4, -0.4), side=0.09, lean=0.02, head=(0.42, -0.16, 0.1), hip=(-0.03, 0.0, -0.01),
                             footL=(0.13, 0.0, 0, 0), footR=(-0.11, 0.05, 0, 0))),
    # both arms flung wide: as big as that
    'wide': dict(OFF, pose=_p(cuffL=-0.14, cuffR=-0.14, handL=(0.47, -0.38, 1.27), handR=(-0.45, -0.42, 1.2), elbL=(0.5, 0.6, -0.8), elbR=(-0.5, 0.6, -0.8), lean=-0.05, twist=0.15, head=(0.2, -0.24, 0.0),
                              footL=(0.13, -0.05, 0, 0), footR=(-0.12, 0.06, 0, 0), turnL=0.4)),
    # at his ease, both hands on the belt, elbows out
    'belt': dict(OFF, pose=_p(cuffL=-0.12, cuffR=-0.12, handL=(0.14, -0.27, 0.98), handR=(-0.14, -0.27, 0.98), elbL=(1.0, 0.35, 0.0), elbR=(-1.0, 0.35, 0.0), lean=-0.08, girth=1.14, head=(0.18, -0.3, 0.0),
                              footL=(0.15, -0.06, 0, 0), footR=(-0.13, 0.03, 0, 0), turnL=0.5, turnR=-0.4)),
    # stooping to someone smaller, one hand held out to show him where to look
    'stoop': dict(OFF, pose=_p(cuffR=-0.13, handR=(-0.2, -0.6, 1.02), handL=(0.1, -0.34, 0.82), elbR=(-0.8, 0.3, -0.7), elbL=(1.0, 0.4, -0.2), lean=0.62, head=(-0.15, -0.3, -0.05), hip=(0.0, 0.12, -0.06),
                               footL=(0.11, -0.12, 0, 0), footR=(-0.12, 0.05, 0, 0))),
    # wrapped in cloaks
    'cloaked': dict(kind='robe', cut={}, belt=None, cloak={}, pose=_p(handL=(0.03, -0.24, 1.06), handR=(-0.03, -0.24, 1.06), elbL=(0.7, 0.5, -0.5), elbR=(-0.7, 0.5, -0.5), lean=0.05,
                                                                    head=(-0.1, -0.12, 0.0))),
    'cloaked2': dict(kind='robe', cut={}, belt=None, cloak=dict(z0=0.38, folds=10), pose=_p(handL=(0.12, -0.24, 1.1), handR=(-0.05, -0.24, 1.0), elbL=(0.7, 0.5, -0.5), elbR=(-0.7, 0.5, -0.5), lean=0.1,
                                                                                side=0.05, head=(0.3, 0.05, 0.05), hip=(0.03, 0.0, 0.0), footR=(-0.14, -0.08, 0, 0))),
    # officials coming down from the gate, sleeves joined
    'walk': dict(OFF, cut=dict(FULL, hem=0.56, z0=0.09, nx=34, nz=50), walk=True, pose=_p(handL=(0.05, -0.26, 1.06), handR=(-0.05, -0.26, 1.06), elbL=(1.0, 0.3, -0.5), elbR=(-1.0, 0.3, -0.5), lean=0.07)),
    # palace eunuchs: waiting, reaching up to trim a lantern, carrying a covered tray, and walking with the lantern poles
    'eunuch': dict(EUN, pose=_p(handL=(0.0, -0.24, 1.08), handR=(0.02, -0.27, 1.06), elbL=(1.0, 0.4, -0.4), elbR=(-1.0, 0.4, -0.4), lean=0.09, head=(0.0, 0.14, 0.0))),
    'reach': dict(EUN, pose=_p(cuffL=-0.12, cuffR=-0.12, handR=(-0.16, -0.3, 1.86), handL=(0.1, -0.33, 1.62), elbR=(-1.0, -0.2, -0.3), elbL=(1.0, -0.2, -0.4), lean=-0.05, head=(0.0, -0.42, 0.0),
                              footL=(0.1, -0.12, 0, 0), footR=(-0.12, 0.1, 0, 0))),
    'tray': dict(EUN, pose=_p(cuffL=-0.12, cuffR=-0.12, handL=(0.17, -0.36, 1.12), handR=(-0.17, -0.36, 1.12), elbL=(0.8, 0.5, -0.6), elbR=(-0.8, 0.5, -0.6), lean=0.0)),
    'bearer': dict(eun(tuck=(1, -0.66)), walk=True, pose=_p(cuffL=-0.12, cuffR=-0.12, handL=(0.17, -0.33, 1.42), handR=(0.03, -0.27, 1.08), elbL=(1.0, 0.1, -0.5), elbR=(-1.0, 0.4, -0.5), lean=0.05, twist=0.12)),
    # the same man standing with his pole
    'holder': dict(eun(tuck=(1, -0.66)), pose=_p(cuffL=-0.12, cuffR=-0.12, handL=(0.17, -0.33, 1.42), handR=(0.03, -0.27, 1.08), elbL=(1.0, 0.1, -0.5), elbR=(-1.0, 0.4, -0.5), lean=0.03, twist=0.1, head=(0.1, -0.15, 0.0),
                               footL=(0.1, -0.05, 0, 0), footR=(-0.13, 0.04, 0, 0))),
}
# others of the lantern party.  One carries his lantern low on a short stick, the other hand up his sleeve, hunched against the
# cold and turned to the man beside him; one, stouter, has his pole over the shoulder, the lantern swaying behind him
_low = dict(cuffR=-0.12, handR=(-0.25, -0.33, 1.0), handL=(0.03, -0.25, 1.08), elbR=(-1.0, 0.5, -0.3), elbL=(1.0, 0.4, -0.4))
_sho = dict(cuffL=-0.12, cuffR=-0.12, handR=(-0.15, -0.31, 1.24), handL=(-0.05, -0.36, 1.04), elbR=(-1.0, 0.3, -0.5), elbL=(0.9, 0.1, -0.6))
FIGURES['low_w'] = dict(eun(z0=0.17, hem=0.7), walk=True, pose=_p(**_low, lean=0.12, shrug=0.02, head=(0.38, 0.1, 0.04), stride=0.27))
FIGURES['low_s'] = dict(eun(z0=0.17, hem=0.7), pose=_p(**_low, lean=0.09, shrug=0.02, side=0.04, hip=(0.03, 0.0, -0.01), head=(0.3, 0.1, 0.05), footL=(0.1, 0.0, 0, 0),
                                                                          footR=(-0.15, -0.09, 0, 0), turnR=-0.5))
FIGURES['shoulder_w'] = dict(eun(z0=0.24, hem=0.8, chest=0.29, skirt=(0.93, 0.3), tuck=(0, 0.6)), walk=True, pose=_p(**_sho, girth=1.16, lean=0.07, head=(-0.22, 0.02, -0.05), stride=0.32))
FIGURES['shoulder_s'] = dict(eun(z0=0.24, hem=0.8, chest=0.29, skirt=(0.93, 0.3), tuck=(0, 0.6)), pose=_p(**_sho, girth=1.16, lean=-0.02, head=(-0.3, -0.12, 0.0), footL=(0.14, -0.05, 0, 0),
                                                                                         footR=(-0.12, 0.03, 0, 0), turnL=0.4, turnR=-0.3))

# one with the butt of his pole against his belly, both elbows in, stepping out; one who holds his out before him in one hand to light the ground, the
# other arm swinging
_upright = dict(cuffL=-0.12, cuffR=-0.12, handL=(0.1, -0.33, 1.24), handR=(0.03, -0.25, 0.99), elbL=(0.7, 0.55, -0.6), elbR=(-0.8, 0.5, -0.5))
_before = dict(cuffR=-0.12, handR=(-0.2, -0.37, 1.16), handL=(0.3, -0.08, 0.86), elbR=(-0.8, 0.5, -0.5), elbL=(0.8, 0.6, -0.1))
FIGURES['upright_w'] = dict(eun(z0=0.16, hem=0.74, chest=0.283), walk=True, pose=_p(**_upright, girth=1.12, lean=-0.02, head=(-0.24, -0.08, 0.03), stride=0.34))
FIGURES['upright_s'] = dict(eun(z0=0.16, hem=0.74, chest=0.283), pose=_p(**_upright, girth=1.12, lean=-0.04, head=(-0.2, -0.12, 0.0), footL=(0.13, -0.04, 0, 0), footR=(-0.11, 0.05, 0, 0), turnL=0.35))
FIGURES['before_w'] = dict(eun(z0=0.26, hem=0.72, tuck=(0, 0.6)), walk=True, pose=_p(**_before, lean=0.1, head=(0.16, 0.16, -0.03), stride=0.3))
FIGURES['before_s'] = dict(eun(z0=0.26, hem=0.72, tuck=(0, 0.6)), pose=_p(**_before, lean=0.05, side=-0.03, head=(0.3, 0.06, 0.0), footL=(0.12, 0.03, 0, 0), footR=(-0.12, -0.06, 0, 0)))


# the boys of the palace, in their first years of service: one points, one stands with his mouth open
FIGURES['boy'] = dict(eun(z0=0.24, hem=0.7), pose=_p(cuffL=-0.12, handL=(0.24, -0.4, 1.66), handR=(-0.2, -0.16, 0.95), elbL=(0.9, 0.0, -0.6), elbR=(-1.0, 0.5, -0.2), lean=-0.05, side=-0.06, head=(0.1, -0.42, 0.0),
                                                      footL=(0.12, -0.12, 0, 0), footR=(-0.1, 0.1, 0, 0)))
FIGURES['boy2'] = dict(eun(z0=0.24, hem=0.7), pose=_p(handL=(0.03, -0.24, 1.14), handR=(-0.02, -0.27, 1.12), elbL=(1.0, 0.3, -0.5), elbR=(-1.0, 0.3, -0.5), shrug=0.03, lean=-0.06, head=(-0.1, -0.44, 0.04),
                                                       hip=(0.03, 0.0, -0.01), footR=(-0.14, -0.06, 0, 0)))
FIGURES['guard'] = dict(kind='robe', cut=dict(hem=0.4, z0=0.34, chest=0.255, cuff=0.76, bag=0.3, wrist=0.13, nz=40), belt=(0.03, 0.025, 1.0, 0.0),
                        pose=_p(cuffL=-0.12, cuffR=-0.12, handR=(-0.29, -0.27, 1.17), handL=(0.255, -0.07, 0.94), elbR=(-0.55, 0.8, -0.5), elbL=(0.3, 1.0, 0.0), lean=-0.03, side=0.03,
                                hip=(0.038, 0.0, -0.012), head=(-0.18, 0.03, 0.03), footL=(0.11, 0.02, 0, 0), footR=(-0.17, -0.12, 0, 0), turnL=0.25, turnR=-0.5))
# the same man deep in a winter night's watch: a heavy cloak over the armour, the pole held before him, his weight on one leg
FIGURES['guard_cloak'] = dict(kind='robe', cut=dict(hem=0.4, z0=0.34, chest=0.255, cuff=0.76, bag=0.3, wrist=0.13, nz=40), belt=(0.03, 0.025, 1.0, 0.0), cloak=dict(z0=0.36, flare=0.57, folds=11),
                              pose=_p(cuffL=-0.12, cuffR=-0.12, handR=(-0.16, -0.42, 1.27), handL=(0.05, -0.25, 1.05), elbR=(-0.8, 0.2, -0.75), elbL=(0.8, 0.4, -0.5), lean=0.09, side=0.1, shrug=0.02,
                                      hip=(0.075, 0.015, -0.02), hipyaw=-0.14, twist=0.12, head=(0.3, 0.1, 0.09), footL=(0.115, 0.03, 0, 0), footR=(-0.235, -0.2, 0, 0), turnL=0.3, turnR=-0.8))
for _f in FIGURES.values():
    if _f['belt']:
        _f['belt'] = _girdle(_f['pose'], *_f['belt'])


# ─────────────────────────────────────────────────────────── the simulation
def _mesh(bpy, name, V, F):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], F)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _animate(ob, keys, frames):
    """Shape keys holding the successive positions, each full on at its own frame."""
    ob.shape_key_add(name='Basis')
    KB = []
    for i, V in enumerate(keys):
        k = ob.shape_key_add(name=f'k{i}', from_mix=False)
        k.data.foreach_set('co', np.asarray(V, np.float32).ravel())
        KB.append(k)
    for i, k in enumerate(KB):
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(KB):
                k.value = 1.0 if j == i else 0.0
                k.keyframe_insert('value', frame=frames[j])
    act = ob.data.shape_keys.animation_data.action
    try:
        cs = list(act.fcurves)
    except AttributeError:
        cs = [c for ly in act.layers for st in ly.strips for bg in st.channelbags for c in bg.fcurves]
    for c in cs:
        for q in c.keyframe_points:
            q.interpolation = 'LINEAR'


def _collider(ob, friction=18.0, thick=0.008):
    ob.modifiers.new('col', 'COLLISION')
    ob.collision.thickness_outer = thick
    ob.collision.cloth_friction = friction
    ob.collision.damping = 0.3


def _cloth(bpy, ob, frames, mass=0.32, bend=2.6, self_col=True, pins=None):
    if pins is not None:
        g = ob.vertex_groups.new(name='pin')
        g.add([int(i) for i in pins], 1.0, 'REPLACE')
    m = ob.modifiers.new('cloth', 'CLOTH')
    s = m.settings
    s.quality = 7
    s.mass = mass
    s.tension_stiffness = s.compression_stiffness = 28
    s.shear_stiffness = 14
    s.bending_stiffness = bend
    s.tension_damping = s.compression_damping = 9
    s.shear_damping = 7
    s.bending_damping = 0.6
    s.air_damping = 1.2
    if pins is not None:
        s.vertex_group_mass = 'pin'
    c = m.collision_settings
    c.collision_quality = 3
    c.distance_min = 0.007
    c.use_self_collision = self_col
    c.self_distance_min = 0.006
    c.self_friction = 6
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames


def relax(V, F, k=2, lam=0.45):
    """Smooth out creases no bigger than a mesh cell, holding the open edges."""
    E = np.concatenate([np.asarray(F)[:, [a, (a + 1) % 4]] for a in range(4)])
    Es = np.sort(E, 1)
    U, cnt = np.unique(Es, axis=0, return_counts=True)
    n = len(V)
    deg = np.bincount(U.ravel(), minlength=n).astype(float)
    rim = np.zeros(n, bool)
    rim[U[cnt == 1].ravel()] = True
    R = U[cnt == 1]
    dr = np.maximum(np.bincount(R.ravel(), minlength=n).astype(float), 1)
    V = np.asarray(V, float).copy()
    for _ in range(k):
        for w in (lam, -lam * 0.94):                          # (there and back: smooths without shrinking)
            A, B = np.zeros_like(V), np.zeros_like(V)
            for c in range(3):
                A[:, c] = np.bincount(U[:, 0], V[U[:, 1], c], n) + np.bincount(U[:, 1], V[U[:, 0], c], n)
                B[:, c] = np.bincount(R[:, 0], V[R[:, 1], c], n) + np.bincount(R[:, 1], V[R[:, 0], c], n)
            T = np.where(rim[:, None], B / dr[:, None], A / np.maximum(deg, 1)[:, None])
            V += w * (T - V)
    return V


def refine(V, F, pat=None):
    """One Catmull-Clark step: (V, F, pat) with four faces for every one."""
    V, F = np.asarray(V, float), np.asarray(F)
    n, m = len(V), len(F)
    E = np.sort(np.concatenate([F[:, [a, (a + 1) % 4]] for a in range(4)]), 1)
    U, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(4, m)
    fp = V[F].mean(1)
    mid = V[U].mean(1)
    fs = np.zeros((len(U), 3))
    for a in range(4):
        np.add.at(fs, inv[a], fp)
    rim = cnt == 1
    ep = np.where(rim[:, None], mid, (mid * 2 + fs / np.maximum(cnt, 1)[:, None] * 2) / 4)
    val = np.bincount(U.ravel(), minlength=n).astype(float)
    Q, R = np.zeros((n, 3)), np.zeros((n, 3))
    nf = np.bincount(F.ravel(), minlength=n).astype(float)
    for a in range(4):
        np.add.at(Q, F[:, a], fp)
    np.add.at(R, U[:, 0], mid)
    np.add.at(R, U[:, 1], mid)
    v = np.maximum(val, 1)[:, None]
    vp = (Q / np.maximum(nf, 1)[:, None] + 2 * R / v + (v - 3) * V) / v
    B, bn = np.zeros((n, 3)), np.zeros(n)
    for a in (0, 1):
        np.add.at(B, U[rim, a], V[U[rim, 1 - a]])
        np.add.at(bn, U[rim, a], 1.0)
    on = bn > 0
    vp[on] = 0.75 * V[on] + 0.25 * B[on] / bn[on][:, None]
    G = np.concatenate([np.stack([F[:, a], n + inv[a], np.full(m, n + len(U)) + np.arange(m), n + inv[(a + 3) % 4]], 1) for a in range(4)])
    out = np.concatenate([vp, ep, fp])
    if pat is None:
        return out, G
    pat = np.asarray(pat, float)
    return out, G, np.concatenate([pat, pat[U].mean(1), pat[F].mean(1)])


def _read(bpy, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = ob.evaluated_get(dg).to_mesh()
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    ob.evaluated_get(dg).to_mesh_clear()
    return co.reshape(-1, 3).copy()


def run(name):
    """Simulate one figure and keep it."""
    import bpy
    fig = FIGURES[name]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    p = fig['pose']
    walk = fig.get('walk', False)
    T_, HOLD = 30, fig.get('hold', 34)                      # (time to hang still: caught while it still swings, a skirt stands out like a bell)
    fr = [1] + [1 + int(round(T_ * k / 10)) for k in range(1, 11)]
    keys = [body(blend(gait(p, 0.0, 0.0) if walk else p, _s(k / 10)))[0] for k in range(11)]
    end = T_ + 1 + HOLD
    if walk:
        base = T_ + 13                                      # stands a moment, then walks three turns of the cycle
        fr, keys = fr + [base], keys + [keys[-1]]
        def step(c):
            t = (c + 1) * 2 / CYCLE
            return gait(p, t % 1.0, _s(t / 0.8))
        for c in range(3 * CYCLE // 2):
            fr.append(base + 2 * (c + 1))
            keys.append(body(step(c))[0])
        end = base + 3 * CYCLE
    V0, F0 = body(p)
    man = _mesh(bpy, 'man', keys[0], F0)
    _animate(man, keys, fr)
    _collider(man)
    skirt, tall = fig['cut'].get('skirt'), 4.0 if fig['cut'].get('skirt') else 2.4
    if fig['belt']:
        w, d, z, tilt = fig['belt']
        ks = [hoop(p, w * f, d * f, z, tilt, tall=tall) for f in np.interp(np.linspace(0, 1, 8), [0, 1], [2.3 if skirt else 1.95, 1.0])]
        bf = [1] + [int(8 + 26 * k / 6) for k in range(7)]
        bk = [ks[0][0]] + [k[0] for k in ks[1:]]
        bk[1] = ks[0][0]
        belt = _mesh(bpy, 'belt', bk[0], ks[0][1])
        if walk:
            for c in range(3 * CYCLE // 2 + 1):
                bf.append(base + 2 * c)
                bk.append(hoop(step(c - 1), w, d, z, tilt, tall=tall)[0])
        _animate(belt, bk, bf)
        _collider(belt, friction=30.0, thick=0.006)
    V, F, pat, held = robe(**fig['cut'])
    ob = _mesh(bpy, 'robe', V, F)
    # the sleeves' mouths go where the hands go
    poses = [blend(gait(p, 0.0, 0.0) if walk else p, _s(k / 10)) for k in range(11)]
    if walk:
        poses += [poses[-1]] + [step(c) for c in range(3 * CYCLE // 2)]
    rk = []
    for i, q in enumerate(poses):
        W, c = V.copy(), cuffs(q, V, held)
        for s in 'LR':
            W[held[s]] += (c[s] - W[held[s]]) * _s(i / 5)
        if skirt:
            for k, v in girded(q, fig['belt'], V, held, min(i / 10, 1.0), fig['cut'].get('tuck')).items():
                W[k] = v
        rk.append(W)
    _animate(ob, rk, fr)
    pins = held['L'] + held['R'] + [k for k, _ in held.get('W', [])] + held.get('T', [])
    _cloth(bpy, ob, end, pins=pins, **fig.get('cloth', {}))
    out, shots = None, []
    take = {base + 2 * CYCLE + int(round(CYCLE * k / PHASES)): k for k in range(PHASES)} if walk else {}
    for f in range(1, end + 1):
        sc.frame_set(f)
        if f in take:
            shots.append(_read(bpy, ob))
    out = _read(bpy, ob)
    data = dict(V=out, F=np.array(F, np.int32), pat=pat.astype(np.float32))
    if walk:
        data['walk'] = np.array(shots)
        data['V'] = shots[0]
    if fig.get('cloak') is not None:
        ob.modifiers.clear()
        ob.shape_key_clear()
        ob.data.vertices.foreach_set('co', out.ravel())
        ob.data.update()
        _collider(ob, friction=12.0, thick=0.012)
        for f in (1,):
            sc.frame_set(f)
        man.shape_key_clear()
        man.data.vertices.foreach_set('co', V0.astype(np.float32).ravel())
        Vc, Fc, pc = cloak(**fig['cloak'])
        J = joints(p)
        nk, Rn = J['spine'](0.5)
        cv = _mesh(bpy, 'cloak', Vc + (nk - np.array([0, 0, 1.44])) * np.array([1, 1, 0]), Fc)
        _cloth(bpy, cv, 60, mass=0.45, bend=0.9, self_col=False, pins=range(len([q for q in pc if q[1] == 1.0])))
        cv.modifiers['cloth'].settings.compression_stiffness = 14          # (soft enough to fall in: held out by its own stiffness it was a bell)
        for f in range(1, 61):
            sc.frame_set(f)
        data.update(Vc=_read(bpy, cv), Fc=np.array(Fc, np.int32), patc=pc.astype(np.float32))
    data['stamp'] = stamp(name)
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, name + '.npz'), **data)
    return data


def stamp(name):
    """Changes with the figure's entry and with VERSION (raise it when the bodies, patterns or cloth change)."""
    return zlib.crc32(f'{VERSION} {FIGURES[name]!r}'.encode()) & 0x7fffffff


def ready(name):
    f = os.path.join(CACHE, name + '.npz')
    if not os.path.exists(f):
        return False
    with np.load(f) as d:
        return int(d['stamp']) == stamp(name)


def prepare(names=None, jobs=4):
    """Run whatever is missing, `jobs` simulations at a time, each in its own process."""
    todo = [n for n in (names or FIGURES) if not ready(n)]
    procs = []
    while todo or procs:
        while todo and len(procs) < jobs:
            n = todo.pop(0)
            procs.append((n, subprocess.Popen([sys.executable, os.path.abspath(__file__), n], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)))
        n, q = procs.pop(0)
        if q.wait() != 0:
            raise RuntimeError(f'cloth simulation of {n!r} failed (exit {q.returncode})')
        print(f'[cloth] {n}')


def hung(o, by=0.24, top=1.2):
    """A winter cloak is heavy: it falls from the shoulders and closes round the legs, where the simulated one stood off them like a
    hooped skirt.  Drawn in toward the middle of the figure the more the lower, robe and cloak alike, so that neither comes
    through the other; and what is drawn in goes into folds."""
    c0 = np.median(o['Vc'][o['Vc'][:, 2] > 1.25][:, :2], 0)
    c1 = np.median(o['Vc'][o['Vc'][:, 2] < 0.6][:, :2], 0)
    for k in ('V', 'Vc'):
        V = o[k].copy()
        t = np.clip((top - V[:, 2]) / (top - 0.12), 0, 1)
        t = t * t * (3 - 2 * t)
        c = c0 + (c1 - c0) * t[:, None]
        d = V[:, :2] - c
        s = 1 - by * t
        if k == 'Vc':
            a = np.arctan2(d[:, 1], d[:, 0])
            s = s * (1 + 0.05 * t * (np.sin(9 * a + 1.3 * V[:, 2]) + 0.6 * np.sin(17 * a + 2.0)))
        V[:, :2] = c + d * s[:, None]
        o[k] = V


def figure(name, fine=0):
    """The draped figure: V, F, pat (and Vc, Fc, patc for a cloak; walk = the poses of a stride)."""
    if not ready(name):
        prepare([name])
    with np.load(os.path.join(CACHE, name + '.npz')) as d:
        o = {k: d[k] for k in d.files}
    o['V'] = relax(o['V'], o['F'])
    if 'walk' in o:
        o['walk'] = np.array([relax(w, o['F']) for w in o['walk']])
    if 'Vc' in o:
        o['Vc'] = relax(o['Vc'], o['Fc'], 1)
        hung(o, 0.24 if name.startswith('cloaked') else 0.06)                # (a guard's lies over armour, which keeps its shape)
    for _ in range(fine):
        o['V'], o['F'], o['pat'] = refine(o['V'], o['F'], o['pat'])
        if 'Vc' in o:
            o['Vc'], o['Fc'], o['patc'] = refine(o['Vc'], o['Fc'], o['patc'])
    return o


if __name__ == '__main__':
    import time
    names = sys.argv[1:]
    if names == ['all']:
        prepare()
    else:
        for nm in names:
            t0 = time.time()
            d = run(nm)
            print(f'[cloth] {nm}: {len(d["V"])} vertices, {time.time() - t0:.1f}s, z {d["V"][:, 2].min():.3f}..{d["V"][:, 2].max():.3f}')
