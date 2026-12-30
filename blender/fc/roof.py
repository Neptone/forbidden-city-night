"""Chinese roof generator: 庑殿 / 歇山 / 攒尖 / 盝顶 / 悬山 / 硬山 and 重檐 skirts.

Local frame: x along the front, y toward the back (front eave at y=-B), z up.
The roof eave tip outline is the rectangle |x|<=A, |y|<=B at height z0 (before
corner lift).  Material slots in the MeshBuilder:
  0 pan 板瓦 surface   1 rib 筒瓦      2 ridge/ornament   3 eave underside (rafters)
  4 red boards         5 painted vcol  6 gold             7 山花 gable
"""
import copy
import math
import numpy as np
from .core import MB, sweep, prism, lathe, box, cyl, xform
from . import ornament

S_PAN, S_RIB, S_RIDGE, S_UNDER, S_RED, S_VCOL, S_GOLD, S_SHANHUA, S_DRIP, S_SNOW, S_BLANKET, S_ICE = range(12)

GREEN = (0.04, 0.19, 0.12, 1)
BLUE = (0.045, 0.10, 0.29, 1)
GOLDC = (0.55, 0.38, 0.12, 1)
REDC = (0.30, 0.03, 0.02, 1)


def make_profile(run, ove, s0=0.32, slopes=(0.5, 0.65, 0.75, 0.9)):
    """Height above the eave tip as a function of horizontal distance d from the tip
    (举架: slopes steepen toward the ridge). Returns callable z(d)."""
    n = len(slopes)
    step = max(run - ove, 1e-3) / n
    ds = [0.0, ove] + [ove + step * (i + 1) for i in range(n)]
    zs = [0.0, s0 * ove]
    for s in slopes:
        zs.append(zs[-1] + s * step)
    dd = np.linspace(0, run, 512)
    zz = np.interp(dd, ds, zs)
    sl = np.gradient(zz, dd)
    k = max(1, int(0.35 * step / (run / 511)))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    sls = np.convolve(np.pad(sl, (k, k), mode='edge'), ker, mode='valid')
    z2 = np.concatenate([[0], np.cumsum(0.5 * (sls[1:] + sls[:-1]) * np.diff(dd))])
    z2 *= zs[-1] / z2[-1]
    return lambda d: np.interp(d, dd, z2), zs[-1]


class Roof:
    def __init__(self, kind, A, B, z0, ove, s0=0.32, slopes=(0.5, 0.65, 0.75, 0.9), push=0.0,
                 xg=None, tb=0.45, gov=0.6, skirt_t=None, top_t=0.8, lift=None, flare=None, Lc=None,
                 pitch=None, scale=1.0, under=None, ridge_h=None, beasts=5, finial=False, ridge=True, lod=0):
        self.kind, self.A, self.B, self.z0, self.ove = kind, A, B, z0, ove
        self.sc = scale
        m = min(A, B)
        self.Lc = Lc if Lc is not None else 0.42 * min(m, 14.0)
        self.lift = lift if lift is not None else (0.0 if kind in ('xuanshan', 'yingshan') else 0.055 * min(m, 18) + 0.12)
        self.flare = flare if flare is not None else (0.0 if kind in ('xuanshan', 'yingshan') else 0.04 * min(m, 18) + 0.08)
        self.pitch = pitch if pitch is not None else 0.33 * scale
        self.rr = 0.085 * scale
        self.under = under if under is not None else 0.42 * scale
        self.beasts = beasts
        self.finial = finial
        self.has_ridge = ridge
        self.lod = lod                  # 1: coarse rolls, no eave caps (long galleries only ever seen from afar); 2: see far()
        self.sculpt = lod == 0 and scale >= 0.55        # modelled ridge ornaments (else cut-out silhouettes)
        if kind in ('xuanshan', 'yingshan'):
            R = A
        elif kind == 'zanjian':
            R = 0.0
        else:
            R = min(A - B + push, A - 0.05)
        self.R = max(R, 0.0)
        self.tb = tb
        if kind == 'xieshan':
            self.xg = xg if xg is not None else max(A - B * 0.62, 0.35 * A)
            # lower hips reach the gable base at t=tb
            self.R = A - (A - self.xg) / tb
            self.gov = gov
        self.zf, self.H = make_profile(B, ove, s0, slopes)
        self.t_end = 1.0
        if kind == 'skirt':
            self.t_end = skirt_t
        if kind == 'luding':
            self.t_end = top_t
        self.ztop = z0 + self.zf(self.t_end * B)
        self.ridge_h = ridge_h if ridge_h is not None else float(np.clip(0.08 * B, 0.32, 1.75))
        self.turn, self.spot = 0.0, None
        self.shelter = 0.0              # how far (m, in plan) an upper eave covers this roof, measured down from its top edge
        self.slides = 0.0               # how often (per metre) the snow has slid off for a stride or two (the copings of walls)

    def far(self):
        """The same roof for a shot in which its rolls of tile are less than two pixels wide."""
        q = copy.copy(self)
        q.lod, q.sculpt = 2, False
        return q

    def at(self, M):
        """Where the roof stands in the world: which of its faces look into the wind or toward the sun, and a seed of its own
        for what each has lost of its snow."""
        self.turn, self.spot = math.atan2(M[1][0], M[0][0]), (float(M[0][3]), float(M[1][3]))
        return self

    # ───────────────────────────── geometry functions
    def hipx(self, t):
        return self.A - t * (self.A - self.R)

    def z(self, t):
        return self.z0 + self.zf(np.asarray(t) * self.B)

    def deform(self, P):
        """Corner lift (起翘) and flare (出翘)."""
        if self.lift == 0 and self.flare == 0:
            return P
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        e = np.clip((np.abs(x) - (self.A - self.Lc)) / self.Lc, 0, 1)
        f = np.clip((np.abs(y) - (self.B - self.Lc)) / self.Lc, 0, 1)
        w = np.minimum(e, f)
        w = w * w * (3 - 2 * w)
        w2 = w ** 1.8
        out = P.copy()
        out[..., 2] = z + self.lift * w2
        out[..., 0] = x + np.sign(x) * self.flare * w2
        out[..., 1] = y + np.sign(y) * self.flare * w2
        return out

    def plan(self, face, u, t):
        """Plan point on a face. face: 0 front(-y) 1 back(+y) 2 left(-x) 3 right(+x)."""
        u = np.asarray(u, float)
        t = np.asarray(t, float)
        u, t = np.broadcast_arrays(u, t)
        B = self.B
        if face in (0, 1):
            x = u
            y = (-1 if face == 0 else 1) * B * (1 - t)
        else:
            y = u
            x = (-1 if face == 2 else 1) * self.hipx(t)
        return np.stack([x, y, self.z(t)], -1)

    def P(self, face, u, t):
        return self.deform(self.plan(face, u, t))

    def frame(self, face, u, t, eps=0.01):
        P0 = self.P(face, u, t)
        Pu = (self.P(face, u + eps, t) - self.P(face, u - eps, t))
        Pt = (self.P(face, u, t + eps / self.B) - self.P(face, u, np.maximum(t - eps / self.B, 0)))
        N = np.cross(Pu, Pt)
        if face in (1, 2):
            N = -N
        N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
        Pu /= np.linalg.norm(Pu, axis=-1, keepdims=True) + 1e-12
        Pt /= np.linalg.norm(Pt, axis=-1, keepdims=True) + 1e-12
        return P0, Pu, Pt, N

    # ───────────────────────────── face extents in u for given t
    def u_half(self, face, t, upper=False):
        if self.kind in ('xuanshan', 'yingshan'):
            return np.full_like(np.asarray(t, float), self.A) if face in (0, 1) else None
        if face in (0, 1):
            if self.kind == 'xieshan' and upper:
                return np.full_like(np.asarray(t, float), self.xg + self.gov)
            return self.hipx(t)
        return self.B * (1 - np.asarray(t, float))

    def faces(self):
        """List of (face, t0, t1, upper) patches."""
        k = self.kind
        if k in ('xuanshan', 'yingshan'):
            return [(0, 0, 1, False), (1, 0, 1, False)]
        if k == 'xieshan':
            return [(0, 0, self.tb, False), (1, 0, self.tb, False), (2, 0, self.tb, False), (3, 0, self.tb, False),
                    (0, self.tb, 1, True), (1, self.tb, 1, True)]
        te = self.t_end if k in ('skirt', 'luding') else (0.985 if k == 'zanjian' else 1.0)
        return [(f, 0, te, False) for f in range(4)]

    # ───────────────────────────── build
    def build(self, mb, M=None, snow=True):
        if M is not None and self.spot is None:
            self.at(M)
        self._surface(mb, M)
        self._ribs(mb, M)
        self._eave(mb, M)
        if snow:
            self.snow(mb, M)
        if self.has_ridge:
            self._ridges(mb, M)
        return self

    def _surface(self, mb, M):
        for face, t0, t1, upper in self.faces():
            nt = max(6, int((t1 - t0) * self.B / 0.9) + 4)
            ts = t0 + (t1 - t0) * (1 - np.cos(np.linspace(0, math.pi / 2, nt))) if False else np.linspace(t0, t1, nt)
            span = 2 * float(self.u_half(face, t0, upper))
            ns = max(6, int(span / 1.2))
            s = np.linspace(-1, 1, ns + 1)
            s = np.sign(s) * (1 - (1 - np.abs(s)) ** 1.0)
            # densify toward ends for lift curvature
            q = 1 - np.linspace(0, 1, 9) ** 2 * (self.Lc / max(span / 2, 1e-3))
            s = np.unique(np.round(np.concatenate([s, q, -q]), 6))
            s = s[(s >= -1) & (s <= 1)]
            U = s[None, :] * self.u_half(face, ts, upper)[:, None]
            Tm = np.repeat(ts[:, None], len(s), 1)
            Pp = self.P(face, U, Tm)
            # sink the pan surface slightly so ribs sit proud
            Pp[..., 2] -= 0.02 * self.sc
            uv = np.stack([U, Tm * self.B], -1)
            from .core import grid
            flip = face in (0, 3)
            grid(mb, Pp if M is None else xform(Pp.reshape(-1, 3), M).reshape(Pp.shape), mat=S_PAN, UV=uv, smooth=True, flip=not flip)
        if self.kind == 'luding':
            hx = float(self.hipx(self.t_end))
            hy = self.B * (1 - self.t_end)
            zt = float(self.z(self.t_end))
            V = np.array([(-hx, -hy, zt), (hx, -hy, zt), (hx, hy, zt), (-hx, hy, zt)])
            mb.add(xform(V, M) if M is not None else V, [(0, 1, 2, 3)], mat=S_PAN)
        if self.kind == 'xieshan':
            self._gables(mb, M)
        if self.kind in ('xuanshan', 'yingshan'):
            self._gables_simple(mb, M)

    def _gables(self, mb, M):
        """山花 triangles + 博风 boards for 歇山."""
        tb = self.tb
        ts = np.linspace(tb, 1, 14)
        for sx in (-1, 1):
            xg = sx * (self.xg - 0.15 * self.sc)
            yb = self.B * (1 - ts)
            zz = self.z(ts)
            pts = [(-yy, z) for yy, z in zip(yb, zz)] + [(yy, z) for yy, z in zip(yb[::-1][1:], zz[::-1][1:])]
            pts = np.array(pts)
            zb = float(self.z(tb))
            poly = [(p[0], p[1]) for p in pts]
            # triangulate fan from bottom centre
            V = [(xg, 0.0, zb)] + [(xg, p[0], p[1] - 0.05) for p in poly]
            F = [(0, i, i + 1) if sx > 0 else (0, i + 1, i) for i in range(1, len(V) - 1)]
            ymin, ymax = -self.B * (1 - tb), self.B * (1 - tb)
            zmax = float(self.z(1.0))
            UV = []
            for f in F:
                for i in f:
                    v = V[i]
                    UV.append(((v[1] - ymin) / (ymax - ymin), (v[2] - zb) / max(zmax - zb, 1e-3)))
            Va = np.array(V)
            mb.add(xform(Va, M) if M is not None else Va, F, UV=UV, mat=S_SHANHUA)
            # 博风板 along the gable slopes, flush with the upper roof edge
            xe = sx * (self.xg + self.gov)
            for sy in (-1, 1):
                yy = sy * self.B * (1 - ts)
                top = np.stack([np.full_like(ts, xe), yy, self.z(ts) - 0.02], -1)
                h = 0.75 * self.sc + 0.0 * ts
                bot = top.copy()
                bot[:, 2] -= h
                P = np.stack([top, bot], 1)
                from .core import grid
                Pg = P if M is None else xform(P.reshape(-1, 3), M).reshape(P.shape)
                grid(mb, Pg, mat=S_RED, smooth=False, flip=(sx * sy > 0))
            # underside soffit of the gable overhang
            yy = self.B * (1 - ts)
            for sy in (-1, 1):
                a = np.stack([np.full_like(ts, sx * self.xg), sy * yy, self.z(ts) - 0.3 * self.sc], -1)
                b = np.stack([np.full_like(ts, xe), sy * yy, self.z(ts) - 0.3 * self.sc], -1)
                P = np.stack([a, b], 1)
                from .core import grid
                Pg = P if M is None else xform(P.reshape(-1, 3), M).reshape(P.shape)
                grid(mb, Pg, mat=S_UNDER, smooth=False, flip=(sx * sy < 0))

    def _gables_simple(self, mb, M):
        ts = np.linspace(0, 1, 16)
        for sx in (-1, 1):
            xe = sx * self.A
            for sy in (-1, 1):
                yy = sy * self.B * (1 - ts)
                top = np.stack([np.full_like(ts, xe), yy, self.z(ts) - 0.01], -1)
                bot = top.copy()
                bot[:, 2] -= 0.5 * self.sc
                P = np.stack([top, bot], 1)
                from .core import grid
                Pg = P if M is None else xform(P.reshape(-1, 3), M).reshape(P.shape)
                grid(mb, Pg, mat=S_RED if self.kind == 'xuanshan' else S_RIDGE, smooth=False, flip=(sx * sy > 0))

    def _rib_ranges(self):
        """Yield (face, u, t0, t1) for every 筒瓦 row."""
        p = self.pitch
        k = self.kind
        out = []
        for face, t0, t1, upper in self.faces():
            umax = float(self.u_half(face, t0, upper))
            n = int(umax / p)
            for i in range(-n, n + 1):
                u = i * p
                if face in (0, 1):
                    if k in ('xuanshan', 'yingshan'):
                        te = t1
                    elif k == 'xieshan' and upper:
                        if abs(u) <= self.xg - 0.01:
                            continue  # covered by the continuous lower+upper rib below
                        te = t1
                    elif k == 'xieshan':
                        if abs(u) <= self.xg:
                            out.append((face, u, 0.0, 1.0, i))
                            continue
                        te = min(t1, (self.A - abs(u)) / max(self.A - self.R, 1e-6))
                    else:
                        te = min(t1, (self.A - abs(u)) / max(self.A - self.R, 1e-6)) if self.A - self.R > 1e-6 else t1
                else:
                    te = min(t1, 1 - abs(u) / self.B)
                if te - t0 < 0.02:
                    continue
                out.append((face, u, t0, te - 0.004, i))
        return out

    def _ribs(self, mb, M):
        r = self.rr
        nprof = 7 - 3 * (self.lod > 0) - (self.lod > 1)
        th = np.linspace(0, math.pi, nprof)
        Vs, Fs, UVs = [], [], []
        base = 0
        cap_V, cap_F = [], []
        drip = []
        for face, u, t0, t1, idx in self._rib_ranges():
            L = (t1 - t0) * self.B
            ns = max(3, int(L / (4.0 if self.lod > 1 else 2.4)) + 2) if self.lod else max(4, int(L / 1.0) + 3)          # (a metre of these slopes strays a millimetre or two from straight)
            ts = np.linspace(t0, t1, ns)
            P0, Pu, Pt, N = self.frame(face, np.full(ns, u), ts)
            side = Pu
            ring = P0[:, None, :] + N[:, None, :] * (r * 0.25 + r * np.sin(th)[None, :, None]) + side[:, None, :] * (r * np.cos(th)[None, :, None])
            V = ring.reshape(-1, 3)
            F = []
            for j in range(ns - 1):
                for q in range(nprof - 1):
                    a = j * nprof + q
                    F.append((a, a + 1, a + nprof + 1, a + nprof) if face in (0, 3) else (a, a + nprof, a + nprof + 1, a + 1))
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=1))])
            UV = []
            for f in F:
                for vi in f:
                    j, q = divmod(vi, nprof)
                    UV.append((idx * 10 + q / (nprof - 1) + face * 1000, along[j]))      # u: rib id, profile 0..1 across (crest 0.5)
            Vs.append(V)
            Fs.append(np.array(F) + base)
            UVs.append(np.array(UV))
            base += len(V)
            # eave end caps (勾头) only for ribs that start at the eave
            if t0 == 0.0 and not self.lod:
                c = P0[0] + N[0] * r * 0.6
                dvec = -Pt[0]
                nc = 10
                a = np.linspace(0, 2 * math.pi, nc, endpoint=False)
                ring2 = c[None, :] + (np.cos(a)[:, None] * side[0][None, :] + np.sin(a)[:, None] * N[0][None, :]) * r * 1.15 + dvec * 0.03
                cap_V.append(np.vstack([ring2, c + dvec * 0.05]))
                # 滴水 between this rib and the next (to +u)
                if face in (0, 3):
                    pass
                drip.append((face, u))
        if Vs:
            V = np.concatenate(Vs)
            F = np.concatenate(Fs)
            UV = np.concatenate(UVs)
            mb.add(xform(V, M) if M is not None else V, F, UV=UV, mat=S_RIB, smooth=True)
        # caps
        for cv in cap_V:
            nc = len(cv) - 1
            F = [(nc, (i + 1) % nc, i) for i in range(nc)]
            mb.add(xform(cv, M) if M is not None else cv, F, mat=S_RIB)
        # 滴水 drip tiles: pointed plates between ribs hanging over the eave
        p = self.pitch
        for face, u in drip:
            um = u + p / 2
            if face in (0, 1) and abs(um) > float(self.hipx(0)) - p:
                continue
            if face in (2, 3) and abs(um) > self.B - p:
                continue
            P0, Pu, Pt, N = self.frame(face, np.array([um]), np.array([0.0]))
            c = P0[0]
            out = -Pt[0]
            w = p * 0.42
            hgt = 0.16 * self.sc
            dn = np.array([0, 0, -1.0])
            pts = [c - Pu[0] * w, c + Pu[0] * w, c + Pu[0] * w + dn * hgt * 0.6 + out * 0.03,
                   c + dn * hgt + out * 0.05, c - Pu[0] * w + dn * hgt * 0.6 + out * 0.03]
            pts = np.array(pts) + out * 0.04
            F = [(0, 1, 2, 3, 4)] if face in (0, 3) else [(4, 3, 2, 1, 0)]
            mb.add(xform(pts, M) if M is not None else pts, F, mat=S_DRIP)

    # ───────────────────────────── tonight's snow
    def snow(self, mb, M=None):
        """Everything the evening's fall has left on the roof, and nothing of the roof itself: the halls of a pair share one
        set of tiles, but no two carry their snow alike."""
        from . import mats
        if not mats.SNOW['on']:
            return
        for face in ((0, 1) if self.kind in ('xuanshan', 'yingshan') else range(4)):
            pl = self._lie(face)
            if pl is not None:
                self._slab(mb, M, face, pl)
                self._lip(mb, M, face, pl)
                self._rests(mb, M, face, pl)
        self._icicles(mb, M)

    def _lie(self, face):
        """How the snow lies on one face: for every half pitch of the tiles (a roll, a channel, a roll ...) up to where the slope
        is still covered.  It lay a hand deep all over.  Then the north-west wind scoured the slopes that face it, from the ridge
        down; an upper eave had kept the strip below it bare from the start; and over a room with a fire in it the layer has sunk.
        Everywhere it is the round backs of the rolls that come through first.  So the blanket ends in a soft edge, broken into
        lengths of three to a dozen rows that step a hand or two up and down, and above it the rolls stand out amber with the
        channels between them still white, less and less toward the ridge."""
        k, B, p = self.kind, self.B, self.pitch
        t1 = self.tb if (k == 'xieshan' and face in (2, 3)) else {'skirt': self.t_end, 'luding': self.t_end, 'zanjian': 0.985}.get(k, 1.0)
        uh = float(self.u_half(face, 0.0))
        half = p * (1.5 if self.lod else 0.5)                       # (seen only from the air: every third half pitch, still roll and channel by turns)
        n = int(uh * 0.996 / half)
        if n < 2 or t1 * B < 0.2:
            return None
        kk = np.arange(-n, n + 1)
        U = kk * half
        U[0], U[-1] = -uh * 0.996, uh * 0.996
        sx, sy = self.spot or (0.0, 0.0)
        rg = np.random.default_rng(int(abs(self.A * 1009.0 + self.z0 * 7919.0 + face * 104729.0 + uh * 62.0 + sx * 13.7 + sy * 3.1)) % (2 ** 31))
        own = np.random.default_rng(int(abs(sx * 137.0 + sy * 31.0) + 7) % (2 ** 31))                # (what is the same on all sides of a house)
        a = {0: -math.pi / 2, 1: math.pi / 2, 2: math.pi, 3: 0.0}[face] + self.turn
        lee, south = 0.6 * math.cos(a) - 0.8 * math.sin(a), -math.sin(a)          # (+1: turned away from the north-west wind)
        run, small = t1 * B, min(1.0, max(self.sc, 0.3) * 1.3)
        depth = (rg.uniform(0.05, 0.085) + 0.03 * max(lee, 0.0)) * small

        def wave(am, lo_, hi_):                                     # a wandering line (m), its features lo_..hi_ metres long
            w = rg.uniform(2 * math.pi / hi_, 2 * math.pi / lo_, 4)
            return am * sum(np.sin(U * q + rg.uniform(0, 6.28)) for q in w) / 2.2

        def steps(am, lo_, hi_):                                    # a broken one: lengths of lo_..hi_ metres, each at a height of its own
            at = np.cumsum(rg.uniform(lo_, hi_, int(2 * uh / lo_) + 3)) - uh - hi_
            return am * np.clip(rg.normal(0, 1, len(at) + 1), -1.8, 1.8)[np.searchsorted(at, U)]
        cosy = float(np.clip((run - 1.6) / 3.4, 0.3, 1.0))           # (a low roof between walls: the wind hardly got at it, and what it bared is narrow)
        soft = rg.uniform(0.4, 0.75) * small * cosy                 # over how long a stretch the layer thins out
        q, whole, strip = rg.random(), False, 99.0                  # strip: how far beyond the edge the channels are still white (m)
        # (the short slopes at the ends are cut to a wedge by their hips: a bare corner above a ragged edge there does not look like
        # wind at all but like a scrap of torn paper.  They keep their snow, up to the ridge tiles all round)
        ends = face in (2, 3) and k not in ('xuanshan', 'yingshan') and uh < 24.0
        if self.shelter > 0.4 and not ends:
            # (behind the building the snow drifted in under the upper eave; the wind that blew against its front kept a gutter clear there)
            edge = run - self.shelter * (rg.uniform(0.08, 0.3) if lee > 0 else rg.uniform(0.25, 0.6)) + wave(0.09 * self.shelter, 5.0, 26.0) + steps(0.05 * small, 0.8, 4.0)
            strip = rg.uniform(0.15, 0.4) * small
        elif ends:
            edge, whole = np.full(len(U), run + 9.0), True
        elif q < (0.88 if lee > 0.3 else 0.08) + 0.5 * (1 - cosy) or run < 1.2:
            # whole to the ridge: that is how it lies on every slope turned away from the wind.  (When most of the others were scoured too,
            # one saw the same comb of bare rolls under each ridge of the palace)
            edge, whole = np.full(len(U), run + 9.0), True
        elif q < 0.93:
            edge = run * (1 - rg.uniform(0.04, 0.11)) + wave(min(0.045 * run, 0.45), 6.0, 45.0) + steps(0.08 * small, 0.6, 2.6) + steps(0.009 * run, 3.0, 11.0)
        else:                                                       # scoured from a broad band under the ridge
            edge = run * (1 - rg.uniform(0.12, 0.24) * (0.4 + 0.6 * cosy)) + wave(min(0.06 * run, 0.7), 6.0, 50.0) + steps(0.1 * small, 0.6, 3.0) + steps(0.014 * run, 2.5, 12.0)
        if own.random() < 0.2 and 1.5 < run < 9.0 and self.shelter <= 0.4 and self.sc < 0.7:
            # a room with a fire in it (never a gate or a great hall): over that room, and no farther along the roof, little is left but in the channels
            uc, wd = own.uniform(-0.75, 0.75) * uh, own.uniform(2.0, 5.0)
            dip = np.clip((np.abs(U - uc) + wave(0.35, 1.5, 6.0) - wd) / 1.6, 0.0, 1.0)
            low = run * own.uniform(0.25, 0.6) + steps(0.16 * small, 0.6, 2.4)
            edge, whole = np.where(dip < 1.0, np.minimum(np.minimum(edge, run), low + (run - low) * dip * dip * (3 - 2 * dip) + 9.0 * (dip >= 1.0)), edge), False
        # At the eave most of the layer ends a hand behind the round tile ends, cut off steep, and the ends stand out in a row below it; what
        # reached farther has dropped.  Only for some metres at a time does it still curl over them.  (Hanging over them all along, in soft
        # scallops, it was the hem of a cloth laid on the house.)
        # (nor broken off from step to step all along: that was torn cardboard.  Nearly half of an eave carries its rounded lip)
        lo = np.clip(0.1 * small + wave(0.04 * small, 2.5, 13.0) + steps(0.016 * small, 0.5, 2.8), 0.03 * small, 0.3 * small)
        lo = np.where(wave(1.0, 7.0, 30.0) > (0.05 if lee > 0 else 0.22), 0.0, lo)
        # and here and there a slab has gone, over the warm rooms above all: broad, broken off straight across, with the rows bare below it
        # (none on the short slopes at the ends: one bare scrap beside the corner shone there like a splinter of brass)
        for _ in range(rg.poisson(0.0 if ends else uh / (13.0 if lee > 0 else 22.0)) if run > 1.5 else 0):
            wd, uc, up_ = rg.uniform(0.35, 1.7) * small, rg.uniform(-uh, uh), min(rg.uniform(0.25, 1.15) * small, 0.3 * run)
            inside = np.abs(U - uc + wave(0.05, 0.4, 1.2)) < wd
            # (broken off in an uneven bow, higher in the middle than at its ends: ruled straight across it looked sawn out)
            q_ = np.clip((U - uc) / wd, -1, 1)
            line = up_ * (1.0 - 0.3 * np.abs(q_) ** 2.5 + 0.18 * q_ * rg.choice([-1, 1])) + wave(0.13 * up_, 0.7, 3.2) + steps(0.02 * small, 0.3, 0.9)
            lo = np.where(inside, np.maximum(lo, np.maximum(line, 0.12 * up_)), lo)
        slid, rests = np.zeros(len(U), bool), []
        if run > 3.4 and not ends and self.shelter <= 0.4 and k != 'skirt':
            # On the long slopes of the halls the glaze lets go of it by the ton: the layer tears across the slope, along a line of long bows, and all
            # that lay below runs off between two rows of tiles.  Straight flanks with a step or two in them, a slab's thickness of snow standing over
            # the bare gold, and at the eave the blocks that did not go over.  (A bow drawn from eave to eave cut the rows aslant: that was a saw.)
            # No two halls alike: a chute a few rows wide and far up the slope, a bay, or a long low strip along the eave; many a slope has none.
            big = np.random.default_rng(int(abs(self.A * 77.0 + self.z0 * 311.0 + face * 1931.0 + sx * 5.3 + sy * 1.7)) % (2 ** 31))
            wv = lambda am, l0, l1: am * sum(np.sin(U * q + big.uniform(0, 6.28)) for q in big.uniform(2 * math.pi / l1, 2 * math.pi / l0, 3)) / 2.0  # noqa: E731
            for j in range(int(big.choice([0, 1, 1, 2, 2, 3])) + int(uh / 27.0)):
                form = big.random()
                if form < 0.36:
                    wd, up_ = big.uniform(1.35, 2.3), run * big.uniform(0.26, 0.6)
                    up_ = min(up_, 2.5 * wd)                         # (narrower and taller, with the thick edge of the snow on either side, it was the mark of a claw)
                elif form < 0.74:
                    wd, up_ = big.uniform(1.7, 4.4) * (1.2 if uh > 22 else 1.0), run * big.uniform(0.13, 0.4)
                else:
                    wd, up_ = min(big.uniform(4.5, 10.0), 0.4 * uh), min(run * big.uniform(0.05, 0.12), 1.15)
                uc = big.uniform(-0.88, 0.88) * uh
                if abs(uc) < wd + 3.5:                               # (not beside the name board in the middle, on hall after hall)
                    uc = math.copysign(min(wd + 3.5 + big.uniform(0.0, 0.4) * uh, 0.9 * uh), uc)
                q_ = (U - uc) / wd
                at_ = np.cumsum(big.uniform(0.9, 3.6, int(2 * uh / 0.9) + 3)) - uh - 4.0                # where one bow of the tear meets the next
                i_ = np.clip(np.searchsorted(at_, U), 1, len(at_) - 1)
                s_ = 2 * (U - at_[i_ - 1]) / (at_[i_] - at_[i_ - 1]) - 1
                bow, off = big.uniform(0.05, 0.2, len(at_))[i_], big.normal(0, 0.07, len(at_))[i_]
                line = up_ * (1.0 - 0.14 * np.clip(q_, -1, 1) ** 2 + 0.12 * q_ * big.choice([-1, 1])) + (bow * (1 - s_ * s_) + off * (1 - s_ ** 4)) * min(1.0, up_) + wv(0.05 * min(up_, 3.0), 2.0, 7.0)
                rim = (wd - np.abs(U - uc)) / self.pitch                                                # rows in from the flank
                for z_ in (-1, 1):                                  # the flank steps in by a row or two on the way up
                    here = (U - uc) * z_ > 0
                    line = np.where(here & (rim < big.uniform(0.6, 1.6)), line * big.uniform(0.3, 0.6), np.where(here & (rim < big.uniform(1.8, 4.0)), line * big.uniform(0.68, 0.94), line))
                hit = (np.abs(q_) < 1.0) & (line > lo + 0.1)
                lo, slid = np.where(hit, line, lo), slid | hit
                if up_ > 0.5 and hit.any():
                    for _ in range(int(big.integers(1, 4 + int(wd)))):                                  # what caught on the tile ends: (u, how far up, half its width, half its length, height)
                        rests.append((uc + big.uniform(-0.85, 0.85) * wd, big.uniform(0.02, 0.3), big.uniform(0.25, 1.1) * min(1.0, wd), big.uniform(0.18, 0.42), big.uniform(0.09, 0.2)))
                    for _ in range(int(big.integers(0, 3 + int(wd * 0.7)))):                            # and a block or two that stuck on the way
                        rests.append((uc + big.uniform(-0.8, 0.8) * wd, big.uniform(0.15, 0.85) * up_, big.uniform(0.1, 0.35), big.uniform(0.1, 0.3), big.uniform(0.05, 0.13)))
        for _ in range(rg.poisson(self.slides * 2 * uh) if self.slides else 0):              # (from somewhere up the slope, now and then from the ridge)
            wd, uc = rg.uniform(0.2, 1.0) ** 1.4, rg.uniform(-uh, uh)
            lo = np.where(np.abs(U - uc + wave(0.05, 0.4, 1.2)) < wd, np.maximum(lo, rg.uniform(0.3, 1.15) * run + steps(0.05, 0.25, 0.8)), lo)
        # the hips: the snow runs in under the ridge tiles there
        if face in (0, 1):
            th = np.full(len(U), run)
            if k not in ('xuanshan', 'yingshan') and self.A - self.R > 1e-6:
                th = np.minimum(th, np.where((np.abs(U) <= self.xg) if k == 'xieshan' else False, run, (self.A - np.abs(U)) / (self.A - self.R) * B))
        else:
            th = np.minimum(run, B - np.abs(U))
        th = np.maximum(th, 0.0)
        left = []                                                   # what the wind left of the layer above that edge: loaves across a few rolls (u, d, half their size each way)
        if not whole and self.shelter <= 0.4:
            open_ = float(np.median(np.clip(th - edge, 0, None)))
            for _ in range(rg.poisson(0.035 * uh * open_)):
                i = int(rg.integers(0, len(U)))
                if th[i] - edge[i] > 0.7:
                    left.append((U[i], edge[i] + rg.uniform(0.25, 1.0) * (th[i] - edge[i]), rg.uniform(0.25, 1.3) * small, rg.uniform(0.2, 0.75) * small))
        # (no tears across the slab: from any distance a tear a hand wide, crossing rolls and channels by turns, is a string of black beads)
        return dict(U=U, lo=np.minimum(lo, th), th=th, edge=edge, whole=whole, strip=strip, soft=soft, depth=depth, slid=slid, chan=kk % 2 != 0, ph=rg.uniform(0, 6.28, 3), left=left, rests=rests,
                    way=rg.uniform(0, 6.28, (len(U), 2)), uh=uh, run=run)

    def _slab(self, mb, M, face, pl):
        """The layer itself, a slab with thickness.  All its rows run along the slope at the same place on neighbouring rolls and
        channels (rows that ended each where its own snow did made needles of the triangles between them); how much lies there is
        in their height alone."""
        r, B, small = self.rr, self.B, min(1.0, self.sc * 1.5)
        U, lo, th, edge, w, run, chan = pl['U'], pl['lo'], pl['th'], pl['edge'], pl['soft'], pl['run'], pl['chan']
        up = np.minimum(edge, th)
        gone = up - lo < 0.22 * small
        k = np.clip((up - lo) / 1.1, 0.0, 1.0)[:, None]
        b_off, fall = np.array([0.0, 0.006, 0.035, 0.13, 0.38]), np.array([1.6, 1.0, 0.6, 0.25, 0.0])
        hb = np.where((lo > 0)[:, None], np.array([0.0, 0.84, 0.97, 1.0, 1.0]), 1.0)
        ni = max(2, int(run / 0.75))
        if self.lod:                                                # (the edges' profile in three points, the field in long steps)
            b_off, fall, hb, ni = b_off[[0, 1, 4]], fall[[0, 2, 4]], hb[:, [0, 1, 4]], max(1, int(run / 1.8))
        a, b_ = lo[:, None] + b_off[-1] * k, np.maximum(np.minimum(edge - fall[0] * w, th)[:, None], lo[:, None] + b_off[-1] * k)
        rows = [lo[:, None] + b_off * k, a + (b_ - a) * np.linspace(0, 1, ni + 2)[1:-1]]
        if pl['whole']:
            rows.append(th[:, None])
        else:
            far = np.minimum(th, edge + pl['strip'])[:, None]
            first = np.minimum((edge + 0.12 * small)[:, None], far)
            nb = max(1, int(float((far - first).max()) / (2.0 if self.lod else 0.4)))
            rows += [edge[:, None] - fall * w, first + (far - first) * np.linspace(0, 1, nb + 1)]
        D = np.clip(np.concatenate(rows, 1), lo[:, None], np.maximum(th, lo)[:, None])                   # metres up the slope
        Um = np.repeat(U[:, None], D.shape[1], 1)
        wob = self._wob(pl, Um, D)
        dp = pl['depth']
        # (toward the ridge there is less of it and the rolls stand out; on the lower half the slope it has settled into a swell or two)
        thin = np.clip(D / max(run, 1.0), 0.0, 1.0)
        thick = 1.55 * r + dp * (1 + wob) * (1.16 - 0.6 * thin ** 2) + np.where(chan, -0.24, 0.24)[:, None] * r * np.exp(-dp / 0.09) * (0.7 + 1.5 * thin ** 2)
        h = np.interp((edge[:, None] - D) / w, [0.0, 0.25, 0.6, 1.0, 1.6], [0.0, 0.42, 0.72, 0.91, 1.0])
        if not pl['whole']:
            # what the channels hold beyond the edge: never quite as high as the rolls beside them, here and there almost nothing
            ph = pl['way']
            hold = 0.72 + 0.3 * np.sin(1.3 * D + ph[:, :1]) * np.sin(0.47 * D + ph[:, 1:]) - 0.3 * np.clip((D - edge[:, None]) / max(run, 1.0), 0, 1)
            end = np.clip((edge + pl['strip'] - D.T).T / 0.15, 0.0, 1.0) if pl['strip'] < 90 else 1.0
            hold = np.where(chan[:, None], np.clip((hold + 0.3) * r / thick, 0.0, 1.0) * end, 0.0)
            h = np.maximum(h, hold)
            for uc, dc, wu, wd in pl['left']:
                q = np.sqrt(((Um - uc) / wu) ** 2 + ((D - dc) / wd) ** 2) + 0.16 * np.sin(5.0 * Um / wu + 3.0 * D + uc)
                h = np.maximum(h, np.where(D > edge[:, None], 0.86 * np.clip((1.12 - q) / 0.3, 0.0, 1.0) ** 0.6, 0.0))
        # (where a slab has gone its neighbour stands with a proud, square edge, and thicker for a metre: the layer had begun to creep down to it)
        thick = thick + np.where(pl['slid'], 0.42 * (dp + r), 0.0)[:, None] * np.exp(-np.clip(D - lo[:, None], 0.0, None) / 0.65)
        h[:, :hb.shape[1]] *= np.where(pl['slid'][:, None], np.interp(b_off, [0.0, 0.006, 0.035, 0.38], [0.0, 1.22, 1.34, 1.12])[None, :], hb)
        h[gone & (pl['strip'] < 90)] = 0.0
        P0, Pu, Pt, N = self.frame(face, Um, D / B)
        Pp = P0 + N * (-0.3 * r + h * thick)[..., None]
        # u in rib pitches (a roll's crest at every whole number) for the blanket's ribbing
        uv = np.stack([Um / self.pitch, D], -1)
        nu, nv = D.shape
        i = np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]
        some = np.maximum(np.maximum(h[:-1, :-1], h[1:, :-1]), np.maximum(h[:-1, 1:], h[1:, 1:])) > 0.02
        i = i[some & (np.maximum(D[:-1, 1:] - D[:-1, :-1], D[1:, 1:] - D[1:, :-1]) > 1e-4)]
        if not len(i):
            return
        F = np.stack([i, i + nv, i + nv + 1, i + 1], 1) if face not in (1, 2) else np.stack([i, i + 1, i + nv + 1, i + nv], 1)
        used, F = np.unique(F, return_inverse=True)
        F = F.reshape(-1, 4)
        V = Pp.reshape(-1, 3)[used]
        mb.add(V if M is None else xform(V, M), F, UV=uv.reshape(-1, 2)[used][F.ravel()], mat=S_BLANKET, smooth=True)

    def _rests(self, mb, M, face, pl):
        """The blocks of a slab that has run off which stayed behind: caught on the round tile ends, or stuck on the way down."""
        ns, nr = 13, 4
        a = np.linspace(0, 2 * math.pi, ns, endpoint=False)
        g = np.concatenate([np.zeros((1, 2))] + [np.c_[np.cos(a), np.sin(a)] * q for q in (0.45, 0.8, 1.0)])
        hgt = np.r_[1.0, np.repeat([0.97, 0.72, -0.2], ns)]
        F = [(0, 1 + i, 1 + (i + 1) % ns) for i in range(ns)]
        F += [(1 + j * ns + i, 1 + (j + 1) * ns + i, 1 + (j + 1) * ns + (i + 1) % ns, 1 + j * ns + (i + 1) % ns) for j in range(nr - 2) for i in range(ns)]
        if face in (1, 2):
            F = [f[::-1] for f in F]
        for n_, (u, d, wu, wd, h) in enumerate(pl['rests']):
            u = float(np.clip(u, -0.97 * pl['uh'] + wu, 0.97 * pl['uh'] - wu))
            r_ = 1 + 0.16 * np.sin(np.r_[0.0, np.tile(a, nr - 1)] * 2 + 1.7 * n_) + 0.1 * np.sin(np.r_[0.0, np.tile(a, nr - 1)] * 5 + 2.9 * n_)
            uu, dd = u + g[:, 0] * wu * r_, np.maximum(d + wd * 0.6 + g[:, 1] * wd * r_, -0.06)
            P0, Pu, Pt, N = self.frame(face, uu, np.clip(dd, 0.0, None) / self.B)
            V = P0 - Pt * np.clip(-dd, 0.0, None)[:, None] + N * (self.rr * 0.9 + h * hgt * (1 + 0.18 * np.sin(uu * 9.0 + n_) * np.sin(dd * 11.0)))[:, None]
            uv = np.stack([uu / self.pitch, dd], -1)
            mb.add(V if M is None else xform(V, M), F, UV=uv[np.fromiter((q for f in F for q in f), np.int64)], mat=S_BLANKET, smooth=True)

    def _wob(self, pl, U, D):
        """The blanket is a little deeper here and thinner there (a share of its depth)."""
        ph = pl['ph']
        # (gently: under a moon that only grazes the slope every swell of it throws a scalloped shadow)
        return 0.1 * np.sin(U * 0.43 + ph[0]) * np.sin(D * 0.61 + ph[1]) + 0.045 * np.sin(U * 2.9 - D * 1.7 + ph[2]) + 0.1 * np.sin(U * 0.13 + D * 0.2 + ph[1])

    def _lip(self, mb, M, face, pl):
        """The edge of the snow at the eave, curling a hand's breadth over the round tile ends in a soft cornice wherever it
        has not broken away."""
        sc, uh = self.sc, pl['uh']
        prof = np.array([(-0.34, 0.5), (-0.24, 0.93), (-0.1, 1.0), (0.0, 1.0), (0.07, 0.9), (0.115, 0.66), (0.128, 0.36), (0.105, 0.05),
                         (0.03, -0.12), (-0.08, -0.05)])
        if self.lod:
            prof = prof[[0, 1, 4, 6, 8]]
        po, pn = prof[:, 0] * sc, prof[:, 1]
        npf = len(prof)
        on = (pl['lo'] <= 0) & (np.abs(pl['U']) <= uh * 0.995)
        on[0] = on[-1] = False
        e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        ph = pl['ph']
        for i0, i1 in zip(e[::2], e[1::2]):
            u0, u1 = pl['U'][i0], pl['U'][i1 - 1]
            if u1 - u0 < 0.25 * min(1.0, sc * 1.5):
                continue
            n = max(4, int((u1 - u0) / (0.7 if self.lod else 0.28)))
            U = np.linspace(u0, u1, n)
            P0, Pu, Pt, N = self.frame(face, U, np.zeros(n))
            out = -Pt
            # (as high as the blanket is there, so that the two run into each other without a seam)
            k = self.rr * 1.25 + pl['depth'] * (1 + self._wob(pl, U, 0.0)) + 0.006 * sc * (1 + np.sin(U * 4.3 + ph[1]) + 0.6 * np.sin(U * 11.0 + ph[2]))
            ko = 1 + (0.45 * np.sin(U * 2.3 + ph[1]) + 0.25 * np.sin(U * 0.7 + ph[2]))[:, None] * (prof[None, :, 0] > 0)
            # (for a metre or three at a time it has slid out over the edge, and hangs)
            slid = min(1.0, sc) * 0.2 * np.clip(np.sin(U * 0.83 + ph[0] * 3) + 0.6 * np.sin(U * 2.1 + ph[1] * 2) - 0.45, 0.0, 1.0)[:, None] * np.clip(prof[None, :, 0] / 0.115, 0.0, 1.0)
            ring = P0[:, None, :] + out[:, None, :] * (po[None, :] * ko + slid)[..., None] + N[:, None, :] * (pn[None, :] * k[:, None])[..., None]
            ring[..., 2] -= 0.55 * slid
            V = ring.reshape(-1, 3)
            i = (np.arange(n - 1)[:, None] * npf + np.arange(npf - 1)[None, :]).ravel()
            F = [tuple(f) for f in (np.stack([i, i + npf, i + npf + 1, i + 1], 1) if face in (0, 3) else np.stack([i, i + 1, i + npf + 1, i + npf], 1)).tolist()]
            for j, rev in ((0, face in (0, 3)), (n - 1, face not in (0, 3))):                 # end caps
                cap = list(range(j * npf, j * npf + npf))
                F.append(tuple(cap[::-1] if rev else cap))
            uv = np.stack([np.repeat(U, npf) / self.pitch, np.tile(-po, n)], -1)
            mb.add(xform(V, M) if M is not None else V, F, UV=uv[np.fromiter((q for f in F for q in f), np.int64)], mat=S_BLANKET, smooth=True)

    def _icicles(self, mb, M):
        """A sparse fringe of icicles under the south eaves of the larger roofs: snow from earlier
        falls thawed on the sunny slopes by day and froze again at the drip line each dusk.  Mostly
        short, a few a forearm long; none near the corners, where the hips carry the melt away."""
        from . import mats
        if not mats.SNOW['on'] or self.lod or self.sc < 0.5:
            return
        c_, s_ = math.cos(self.turn), math.sin(self.turn)
        R = np.array([(c_, -s_, 0.0), (s_, c_, 0.0), (0.0, 0.0, 1.0)])
        sx, sy = self.spot or (0.0, 0.0)
        seed = int(abs(self.A * 1009.0 + self.B * 37.0 + self.z0 * 11.0 + sx * 13.7 + sy * 3.1)) % (2 ** 31)
        r = np.random.default_rng(seed)
        sc = self.sc
        V, F = [], []
        ang = np.linspace(0, 2 * math.pi, 7)[:-1]
        ca, sa = np.cos(ang), np.sin(ang)
        for face, t0, t1, upper in self.faces():
            if t0 != 0 or upper:
                continue
            uh = float(self.u_half(face, 0.0, upper))
            sp = 0.21 * sc
            n = int(2 * uh / sp)
            if n < 4:
                continue
            U = (np.arange(n) - (n - 1) / 2) * sp + r.uniform(-0.25, 0.25, n) * sp
            U = U[np.abs(U) < uh - self.Lc - 0.5 * sc]
            if len(U) == 0:
                continue
            P0, Pu, Pt, N = self.frame(face, U, np.zeros(len(U)))
            out = -np.asarray(Pt, float).copy()
            out[:, 2] = 0
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
            if float((out @ R.T)[:, 1].mean()) > -0.5:          # south-facing eaves only
                continue
            # clustered: runs of icicles where a valley of the tiles drains, gaps between
            dens = 0.5 + 0.5 * np.sin(U * 0.9 + r.uniform(0, 6.3)) * np.sin(U * 0.37 + r.uniform(0, 6.3))
            keep = r.random(len(U)) < 0.6 * dens
            for c0, o, q in zip(P0[keep], out[keep], dens[keep]):
                u_ = r.random()
                L = (0.06 + (0.3 + 0.7 * q * q) * u_ ** 2.2) * min(sc, 1.2)
                rt = 0.012 + 0.07 * L
                c = np.asarray(c0, float) + o * 0.06 * sc + np.array([0.0, 0.0, -0.04 * sc])
                b0 = sum(len(v) for v in V)
                ring0 = np.c_[c[0] + rt * ca, c[1] + rt * sa, np.full(6, c[2])]
                ring1 = np.c_[c[0] + 0.5 * rt * ca, c[1] + 0.5 * rt * sa, np.full(6, c[2] - 0.38 * L)]
                tip = np.array([[c[0], c[1], c[2] - L]])
                V.append(np.vstack([ring0, ring1, tip]))
                for i in range(6):
                    j = (i + 1) % 6
                    F.append((b0 + i, b0 + 6 + i, b0 + 6 + j, b0 + j))
                    F.append((b0 + 6 + i, b0 + 12, b0 + 6 + j))
        if V:
            VV = np.vstack(V)
            mb.add(xform(VV, M) if M is not None else VV, F, mat=S_ICE, smooth=True)

    def _eave(self, mb, M):
        """Fascia, soffit (rafter underside) and rafter ends around eave edges."""
        sc = self.sc
        if self.kind in ('xuanshan', 'yingshan'):
            faces = [(0, False), (1, False)]
        else:
            faces = [(f, False) for f in range(4)]
        fh = 0.17 * sc
        und = self.under
        t_in = min(self.ove / self.B + 0.04, 0.6)
        from .core import grid
        fly_P, fly_D, rnd_P, rnd_D = [], [], [], []
        for face, up in faces:
            umax = float(self.u_half(face, 0.0))
            ns = max(8, int(2 * umax / 1.0))
            s = np.linspace(-1, 1, ns + 1)
            q = 1 - np.linspace(0, 1, 9) ** 2 * (self.Lc / max(umax, 1e-3))
            s = np.unique(np.round(np.concatenate([s, q, -q]), 6))
            s = s[(s >= -1) & (s <= 1)]
            U = s * umax
            E = self.P(face, U, np.zeros_like(U))  # eave edge
            I = self.P(face, U * float(self.u_half(face, t_in)) / umax, np.full_like(U, t_in))
            # fascia (连檐)
            top = E + np.array([0, 0, -0.015])
            bot = E + np.array([0, 0, -fh])
            P = np.stack([top, bot], 0)
            flip = face in (1, 2)
            grid(mb, P if M is None else xform(P.reshape(-1, 3), M).reshape(P.shape), mat=S_RED, smooth=False, flip=flip)
            # soffit: 飞椽 plane near the edge, then the lower 檐椽 plane further in
            nt = 8
            tt = np.concatenate([[0.0, 0.04 / self.B, 0.5 * sc / self.B, 0.56 * sc / self.B], np.linspace(0.6 * sc / self.B, t_in, nt - 4)])
            tt = np.clip(tt, 0, t_in)
            Ug = (s[None, :] * self.u_half(face, tt)[:, None])
            Sp = self.P(face, Ug, np.repeat(tt[:, None], len(s), 1))
            dm = tt * self.B
            dz = np.interp(dm, [0, 0.04, 0.5 * sc, 0.56 * sc, 10], [fh, fh + 0.11 * sc, fh + 0.11 * sc, fh + 0.2 * sc, fh + 0.2 * sc])
            Sp[..., 2] -= dz[:, None]
            uv = np.stack([Ug, np.repeat(tt[:, None], len(s), 1) * self.B], -1)
            grid(mb, Sp if M is None else xform(Sp.reshape(-1, 3), M).reshape(Sp.shape), mat=S_UNDER, UV=uv, smooth=True, flip=not flip)
            # rafter ends
            pr = 0.30 * sc
            n = int(2 * umax / pr)
            uu = (np.arange(n + 1) - n / 2) * pr
            uu = uu[np.abs(uu) < umax - pr * 0.4]
            Pe, Pu, Pt, N = self.frame(face, uu, np.zeros_like(uu))
            # direction inward along the slope; fan toward the corner diagonal near corners
            x, y = Pe[:, 0], Pe[:, 1]
            e = np.clip((np.abs(x) - (self.A - self.Lc)) / self.Lc, 0, 1)
            f = np.clip((np.abs(y) - (self.B - self.Lc)) / self.Lc, 0, 1)
            w = np.minimum(e, f) if self.kind not in ('xuanshan', 'yingshan') else np.zeros_like(e)
            diag = -np.stack([np.sign(x), np.sign(y), np.zeros_like(x)], -1) / math.sqrt(2)
            inward = Pt.copy()
            slope = inward[:, 2:3].copy()
            inward[:, 2] = 0
            inward /= np.linalg.norm(inward, axis=1, keepdims=True)
            dirh = inward * (1 - w[:, None]) + diag * w[:, None]
            dirh /= np.linalg.norm(dirh, axis=1, keepdims=True)
            d3 = dirh.copy()
            d3[:, 2] = 0.32 * (1 - w) + 0.2 * w
            d3 /= np.linalg.norm(d3, axis=1, keepdims=True)
            fly_P.append(Pe + np.array([0, 0, -fh - 0.055 * sc]) + dirh * 0.03 * sc)
            fly_D.append(d3)
            rnd_P.append(Pe + np.array([0, 0, -fh - 0.155 * sc]) + d3 * 0.52 * sc)
            rnd_D.append(d3)
        # build rafter geometry (painted ends via vertex colour)
        if fly_P and self.lod < 2:
            FP = np.concatenate(fly_P)
            FD = np.concatenate(fly_D)
            RP = np.concatenate(rnd_P)
            RD = np.concatenate(rnd_D)
            self._rafters(mb, M, FP, FD, 0.11 * sc, 0.6 * sc, square=True)
            self._rafters(mb, M, RP, RD, 0.085 * sc, 1.2 * sc, square=False)

    def _rafters(self, mb, M, P, D, s, L, square):
        n = len(P)
        if n == 0:
            return
        up = np.array([0, 0, 1.0])
        side = np.cross(D, up)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        upv = np.cross(side, D)
        k = 4 if square else 8
        if square:
            prof = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * (s / 2)
        else:
            a = np.linspace(0, 2 * math.pi, k, endpoint=False)
            prof = np.stack([np.cos(a), np.sin(a)], 1) * (s / 2)
        # vertices: outer ring (end face) then inner ring
        outer = P[:, None, :] + side[:, None, :] * prof[None, :, 0:1] + upv[:, None, :] * prof[None, :, 1:2]
        inner = outer + D[:, None, :] * L
        V = np.concatenate([outer, inner], 1).reshape(-1, 3)
        F = []
        C = []
        end_col = GOLDC if square else BLUE
        for i in range(n):
            b = i * 2 * k
            F.append(tuple(b + j for j in range(k))[::-1])
            C += [end_col] * k
            for j in range(k):
                j1 = (j + 1) % k
                F.append((b + j, b + j1, b + k + j1, b + k + j))
                C += [GREEN] * 4
        mb.add(xform(V, M) if M is not None else V, F, mat=S_VCOL, col=np.array(C, np.float32))

    # ───────────────────────────── ridges and ornaments
    def _rsweep(self, mb, h, w, path, M, caps=True):
        """A ridge of profile (h, w) along path, with this evening's snow riding its back: a rounded
        cap a little wider than the ridge's crown, its lip hanging over the yellow sides."""
        sweep(mb, self._ridge_prof(h, w), path, mat=S_RIDGE, caps=caps, M=M)
        from . import mats
        if mats.SNOW['on']:
            cap = [(-0.44 * w, 0.8 * h), (-0.47 * w, 0.93 * h), (-0.34 * w, 1.07 * h), (-0.14 * w, 1.13 * h), (0.14 * w, 1.13 * h),
                   (0.34 * w, 1.07 * h), (0.47 * w, 0.93 * h), (0.44 * w, 0.8 * h)]
            sweep(mb, cap, path, mat=S_SNOW, caps=caps, M=M, smooth=True)

    def _ridge_prof(self, h, w):
        return [(-w / 2, -0.25 * h), (w / 2, -0.25 * h), (w / 2, 0.5 * h), (0.42 * w, 0.58 * h), (0.42 * w, 0.86 * h),
                (0.3 * w, h), (-0.3 * w, h), (-0.42 * w, 0.86 * h), (-0.42 * w, 0.58 * h), (-w / 2, 0.5 * h)]

    def _ridges(self, mb, M):
        h = self.ridge_h
        w = 0.62 * h
        hh = 0.55 * h
        hw = 0.6 * hh + 0.12
        zt = float(self.z(self.t_end if self.kind in ('skirt', 'luding') else 1.0))
        k = self.kind
        if k == 'skirt':
            self._skirt_ridges(mb, M)
            return
        if k == 'luding':
            # ridges around the flat top + hips below
            hx, hy = float(self.hipx(self.t_end)), self.B * (1 - self.t_end)
            path = np.array([(-hx, -hy, zt), (hx, -hy, zt), (hx, hy, zt), (-hx, hy, zt), (-hx, -hy, zt)])
            for a, b2 in zip(path[:-1], path[1:]):
                self._rsweep(mb, hh, hw, np.array([a, b2]), M)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self._hip(mb, M, sx, sy, 0.0, self.t_end, hh, hw)
            if self.finial:                                                   # it stands in the middle of the flat top
                self._finial(mb, M, zt + 0.3 * self.sc)
            return
        if k in ('wudian', 'xieshan', 'xuanshan', 'yingshan') and self.has_ridge:
            if k == 'wudian':
                xr = self.R
            elif k == 'xieshan':
                xr = self.xg + self.gov * 0.55
            else:
                xr = self.A - 0.1 * self.sc
            if xr > 0.05:
                path = np.array([(-xr, 0, zt - 0.08 * h), (xr, 0, zt - 0.08 * h)])
                self._rsweep(mb, h, w, path, M)
                for sx in (-1, 1):
                    self._wen(mb, M, sx * (xr - 0.2 * h), zt + 0.0 * h, h, sx)
        if k == 'wudian':
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self._hip(mb, M, sx, sy, 0.0, 1.0, hh, hw)
        elif k == 'zanjian':
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self._hip(mb, M, sx, sy, 0.0, 0.985, hh, hw)
            self._finial(mb, M, zt)
        elif k == 'xieshan':
            ts = np.linspace(1, self.tb, 10)
            xe = self.xg + self.gov - 0.3 * hw
            for sx in (-1, 1):
                for sy in (-1, 1):
                    path = np.stack([np.full_like(ts, sx * xe), sy * self.B * (1 - ts), self.z(ts)], -1)
                    path[:, 2] -= 0.08 * hh
                    self._rsweep(mb, hh, hw, path, M)
                    # 戗脊 lower hips with beasts
                    self._hip(mb, M, sx, sy, 0.0, self.tb, hh * 0.9, hw * 0.9, top_target=(sx * xe, sy * self.B * (1 - self.tb)))
                # 博脊 along the foot of the gable
                yb = self.B * (1 - self.tb) * 0.97
                zb = float(self.z(self.tb))
                path = np.array([(sx * (self.xg + 0.05), -yb, zb - 0.05), (sx * (self.xg + 0.05), yb, zb - 0.05)])
                self._rsweep(mb, hh * 0.55, hw * 0.8, path, M)
        elif k in ('xuanshan', 'yingshan'):
            ts = np.linspace(1, 0, 14)
            xe = self.A - 0.25 * hw
            for sx in (-1, 1):
                for sy in (-1, 1):
                    path = np.stack([np.full_like(ts, sx * xe), sy * self.B * (1 - ts), self.z(ts)], -1)
                    path[:, 2] -= 0.08 * hh
                    self._rsweep(mb, hh * 0.8, hw * 0.8, path, M)

    def _skirt_ridges(self, mb, M):
        h = self.ridge_h * 0.75
        hh = 0.55 * self.ridge_h
        hw = 0.6 * hh + 0.12
        zt = float(self.z(self.t_end))
        hx, hy = float(self.hipx(self.t_end)), self.B * (1 - self.t_end)
        # 围脊: ridge along the junction with the upper wall
        path = np.array([(-hx, -hy, zt), (hx, -hy, zt), (hx, hy, zt), (-hx, hy, zt), (-hx, -hy, zt)])
        for a, b2 in zip(path[:-1], path[1:]):
            self._rsweep(mb, h * 0.6, h * 0.5, np.array([a, b2]) + np.array([0, 0, -0.1 * h]), M)
        for sx in (-1, 1):
            for sy in (-1, 1):
                self._hip(mb, M, sx, sy, 0.0, self.t_end, hh, hw)
                # 合角吻 at the inner corner
                c = np.array([sx * hx, sy * hy, zt])
                self._small_wen(mb, M, c, h * 1.2, sx, sy)

    def _hip_path(self, sx, sy, t0, t1, n=18):
        ts = np.linspace(t1, t0, n)
        x = sx * self.hipx(ts)
        y = sy * self.B * (1 - ts)
        P = self.deform(np.stack([x, y, self.z(ts)], -1))
        return P

    def _hip(self, mb, M, sx, sy, t0, t1, hh, hw, top_target=None):
        P = self._hip_path(sx, sy, t0, t1)
        if top_target is not None:
            # bend the top end toward the gable ridge foot (歇山 戗脊)
            P[0, 0] = top_target[0]
            P[0, 1] = top_target[1]
        P = P.copy()
        P[:, 2] += 0.02
        # extend beyond the corner with an upward curl
        d = P[-1] - P[-2]
        d[2] = 0
        d /= np.linalg.norm(d) + 1e-9
        ext = [P[-1] + d * (0.25 * hh) + np.array([0, 0, 0.08 * hh]), P[-1] + d * (0.5 * hh) + np.array([0, 0, 0.25 * hh])]
        path = np.vstack([P, ext])
        # 兽前 portion is lower: drop the profile height after the 垂兽
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        Ltot = L[-1]
        nb = self.beasts
        sp = 0.5 * self.sc
        Lb = Ltot - (nb + 1.6) * sp  # position of 垂兽

        def at(l):
            i = np.searchsorted(L, l)
            i = int(np.clip(i, 1, len(L) - 1))
            f = (l - L[i - 1]) / max(L[i] - L[i - 1], 1e-9)
            pt = path[i - 1] * (1 - f) + path[i] * f
            dv = path[i] - path[i - 1]
            dv /= np.linalg.norm(dv) + 1e-9
            return pt, dv
        # 兽后 and 兽前 both run right up to the 垂兽 (split the path at Lb itself, not at the nearest
        # path points, which left a dark slot either side of the beast)
        if Lb > 0.05:
            pb, _ = at(Lb)
            hi_ = np.vstack([path[L < Lb - 0.02], pb[None]])
            lo_ = np.vstack([pb[None], path[L > Lb + 0.02]])
            self._rsweep(mb, hh, hw, hi_, M)
            if len(lo_) >= 2:
                self._rsweep(mb, hh * 0.62, hw * 0.9, lo_, M)
        else:
            self._rsweep(mb, hh * 0.62, hw * 0.9, path, M)
        # 垂兽
        if Lb > 0:
            pt, dv = at(Lb)
            self._beast(mb, M, pt + np.array([0, 0, 0.55 * hh]), dv, hh * 1.5, big=True)
        for i in range(nb):
            pt, dv = at(Lb + (i + 1.1) * sp)
            self._beast(mb, M, pt + np.array([0, 0, 0.38 * hh]), dv, hh * 0.8, nth=nb - 1 - i)
        pt, dv = at(Ltot - 0.2 * sp)
        self._beast(mb, M, pt + np.array([0, 0, 0.38 * hh]), dv, hh * 1.05, rider=True)
        if self.sculpt:
            # the round tile end (勾頭) that closes the hip under the immortal's feet
            rc = 0.42 * hw
            u = np.array([dv[0], dv[1], 0.0])
            u /= np.linalg.norm(u) + 1e-9
            v_, w_ = np.array([-u[1], u[0], 0.0]), np.array([0, 0, 1.0])
            a_ = np.linspace(0, 2 * math.pi, 21)[:-1]
            c0 = path[-1] + np.array([0, 0, 0.1 * hh])
            rings = [(rc, -0.12), (rc, 0.05), (0.92 * rc, 0.075), (0.74 * rc, 0.06), (0.66 * rc, 0.066), (0.3 * rc, 0.085), (0.02 * rc, 0.085)]
            Pg = np.array([[c0 + u * o + q * (v_ * math.cos(t) + w_ * math.sin(t)) for t in np.r_[a_, a_[:1]]] for q, o in rings])
            from .core import grid
            grid(mb, Pg if M is None else xform(Pg.reshape(-1, 3), M).reshape(Pg.shape), mat=S_RIDGE, UV=np.zeros(Pg.shape[:2] + (2,)))
        # 套兽 under the corner + corner beam
        tipP = self.P(2 if sx < 0 else 3, sy * self.B * 0.999, 0.0)
        cdir = np.array([sx, sy, 0.0]) / math.sqrt(2)
        cb = tipP + np.array([0, 0, -0.3 * self.sc]) + np.array([sx, sy, 0]) * 0.12 * self.sc
        self._corner_beam(mb, M, cb, cdir)

    def _corner_beam(self, mb, M, tip, cdir):
        sc = self.sc
        L = 1.6 * sc
        P = np.array([tip - cdir * L + np.array([0, 0, 0.45 * sc]), tip])
        sweep(mb, [(-0.1 * sc, -0.14 * sc), (0.1 * sc, -0.14 * sc), (0.1 * sc, 0.1 * sc), (-0.1 * sc, 0.1 * sc)], P, mat=S_VCOL,
              caps=True, M=M, col=GREEN)
        # 套兽 head
        h = 0.26 * sc
        c = tip + cdir * 0.18 * sc
        V = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float) * (h / 2)
        ang = math.atan2(cdir[1], cdir[0])
        R = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
        V = V * np.array([1.4, 1.0, 0.9])
        V = V @ R.T + c
        from .core import _BOXF
        if self.sculpt:
            # a dragon's head drawn over the beam end, looking out from under the corner
            ornament.place(mb, ornament.beast('big', 0.06), c - cdir * 0.12 * sc + np.array([0, 0, -0.62 * h]), cdir, 1.25 * h, S_RIDGE, M, thick=1.1)
            return
        mb.add(xform(V, M) if M is not None else V, _BOXF, mat=S_RIDGE)

    def _beast(self, mb, M, pos, dirv, h, big=False, rider=False, nth=0):
        """Ridge beast (走兽 / 垂兽 / 仙人) facing down the hip: sculpted on the halls (fc.ornament;
        nth = place in the file, counted from the eave), an extruded silhouette on small roofs."""
        if self.sculpt:
            kind = 'big' if big else 'rider' if rider else ornament.ORDER[nth % len(ornament.ORDER)]
            sp = (0.05 if big else 0.075) if self.sc >= 0.8 else (0.075 if big else 0.105)
            ornament.place(mb, ornament.beast(kind, sp), np.asarray(pos, float) - np.array([0, 0, 0.03 * h]), dirv, h, S_RIDGE, M)
            return
        if rider:
            sil = [(-0.35, 0), (0.45, 0), (0.5, 0.18), (0.25, 0.3), (0.18, 0.55), (0.12, 1.15), (-0.05, 1.25), (-0.15, 1.1), (-0.12, 0.55), (-0.4, 0.3)]
        elif big:
            sil = [(-0.55, 0), (0.45, 0), (0.6, 0.3), (0.55, 0.55), (0.75, 0.75), (0.55, 0.95), (0.2, 1.0), (0.0, 0.85), (-0.3, 0.9), (-0.55, 0.6)]
        else:
            sil = [(-0.4, 0), (0.4, 0), (0.42, 0.3), (0.3, 0.42), (0.45, 0.72), (0.3, 1.0), (0.05, 0.9), (-0.05, 0.6), (-0.35, 0.55)]
        sil = [(a * h, b * h) for a, b in sil]
        t = 0.38 * h if not big else 0.5 * h
        dh = np.array([dirv[0], dirv[1], 0.0])
        dh /= np.linalg.norm(dh) + 1e-9
        side = np.cross(dh, [0, 0, 1.0])
        # prism in local (a along dh, b up), extruded along side
        n = len(sil)
        V = []
        for s in (-t / 2, t / 2):
            for a, b in sil:
                V.append(pos + dh * a + np.array([0, 0, b]) + side * s)
        V = np.array(V)
        from .core import tess
        tris = tess(sil)
        F = [(t_[2], t_[1], t_[0]) for t_ in tris] + [(n + t_[0], n + t_[1], n + t_[2]) for t_ in tris]
        F += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        mb.add(xform(V, M) if M is not None else V, F, mat=S_RIDGE)

    def _wen(self, mb, M, x, zt, h, sx):
        """正吻 (ridge-end dragon): mouth grips the ridge, faces inward.  Sculpted (fc.ornament) on
        the halls, an extruded silhouette on small roofs."""
        H = 2.6 * h
        if self.sculpt:
            ornament.place(mb, ornament.wen(0.016 if H > 1.9 else 0.024), (x, 0.0, zt - 0.12 * h), (sx, 0.0), H, S_RIDGE, M, joints=H > 1.9)
            return
        sil = [(-0.42, 0.0), (0.30, 0.0), (0.34, 0.25), (0.30, 0.55), (0.36, 0.75), (0.44, 0.9), (0.38, 1.0), (0.22, 1.03),
               (0.10, 0.95), (0.14, 0.86), (0.24, 0.86), (0.18, 0.78), (0.02, 0.80), (-0.12, 0.72), (-0.18, 0.56),
               (-0.32, 0.5), (-0.40, 0.42), (-0.24, 0.36), (-0.22, 0.2), (-0.42, 0.12)]
        # sil x>0 is outward; mirror for the left end
        n = len(sil)
        t = 0.32 * H
        V = []
        for s in (-t / 2, t / 2):
            for a, b in sil:
                V.append((x + sx * a * H, s, zt - 0.12 * h + b * H))
        V = np.array(V)
        from .core import tess
        tris = tess(sil)
        if sx > 0:
            F = [(t_[2], t_[1], t_[0]) for t_ in tris] + [(n + t_[0], n + t_[1], n + t_[2]) for t_ in tris]
            F += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        else:
            F = [(t_[0], t_[1], t_[2]) for t_ in tris] + [(n + t_[2], n + t_[1], n + t_[0]) for t_ in tris]
            F += [(n + i, n + (i + 1) % n, (i + 1) % n, i) for i in range(n)]
        mb.add(xform(V, M) if M is not None else V, F, mat=S_RIDGE)
        # sword hilt (剑把) and back beast knob
        box(mb, (x + sx * 0.16 * H, 0, zt - 0.12 * h + 1.08 * H), (0.07 * H, 0.1 * H, 0.22 * H), mat=S_RIDGE, M=M)
        box(mb, (x + sx * 0.34 * H, 0, zt - 0.12 * h + 0.45 * H), (0.12 * H, 0.18 * H, 0.14 * H), mat=S_RIDGE, M=M)

    def _small_wen(self, mb, M, c, h, sx, sy):
        if self.sculpt:
            # 合角吻: a pair meeting back to back at the corner, each biting its own stretch of ridge
            for ax, d in (((sx, 0.0), (sx * -0.36, 0.0)), ((0.0, sy), (0.0, sy * -0.36))):
                ornament.place(mb, ornament.wen(0.032), (c[0] + d[0] * h, c[1] + d[1] * h, c[2] - 0.1 * h), ax, 1.15 * h, S_RIDGE, M)
            return
        box(mb, (c[0], c[1], c[2] + 0.4 * h), (0.5 * h, 0.5 * h, 0.9 * h), mat=S_RIDGE, M=M)

    def _finial(self, mb, M, zt):
        s = self.sc
        prof = [(0.7, 0), (0.75, 0.12), (0.5, 0.3), (0.55, 0.55), (0.66, 0.8), (0.6, 1.05), (0.32, 1.25), (0.38, 1.5), (0.16, 1.78), (0.1, 2.1), (0.0, 2.25)]
        prof = [(a * s * 1.1, b * s * 1.1) for a, b in prof]
        lathe(mb, prof, n=20, c=(0, 0, zt - 0.3 * s), mat=S_GOLD, M=M)


def roof_mats(tile='y'):
    from . import mats
    if tile == 'y':
        return [mats.mat('tile_y_pan'), mats.mat('tile_y'), mats.mat('ridge_y'), mats.mat('rafter'), mats.mat('paint'),
                mats.mat('vcol'), mats.mat('gold'), mats.mat('shanhua'), mats.mat('tile_drip'), mats.mat('snow'), mats.mat('roof_snow_y'), mats.mat('eave_ice')]
    if tile == 'g':
        return [mats.mat('tile_green_pan'), mats.mat('tile_green'), mats.mat('ridge_green'), mats.mat('rafter'), mats.mat('paint'),
                mats.mat('vcol'), mats.mat('gold'), mats.mat('shanhua'), mats.mat('tile_green_drip'), mats.mat('snow'), mats.mat('roof_snow_g'), mats.mat('eave_ice')]
    if tile == 'trim':                                     # the gates of the city: grey tile, its ridges and the border of its eaves glazed green (綠剪邊)
        return [mats.mat('tile_gray'), mats.mat('tile_gray'), mats.mat('ridge_green'), mats.mat('rafter'), mats.mat('paint'),
                mats.mat('vcol'), mats.mat('gold'), mats.mat('shanhua'), mats.mat('tile_green_drip'), mats.mat('snow'), mats.mat('roof_snow_gray'), mats.mat('eave_ice')]
    return [mats.mat('tile_gray'), mats.mat('tile_gray'), mats.mat('ridge_gray'), mats.mat('rafter'), mats.mat('paint'),
            mats.mat('vcol'), mats.mat('gold'), mats.mat('shanhua'), mats.mat('tile_gray'), mats.mat('snow'), mats.mat('roof_snow_gray'), mats.mat('eave_ice')]
