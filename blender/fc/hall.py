"""Timber-frame hall assembler (殿/门/楼): columns, painted beams, brackets,
walls, lattice bays, porch ceilings, plaques and single or double-eave roofs."""
import math
import bpy
import numpy as np
from mathutils import Matrix, Euler
from .core import MB, box, boxz, cyl, lathe, T, xform, coll, quat_z
from . import parts, roof as roofm, mats, doors

# body material slots
B_VERM, B_WALL, B_BASE, B_HEXA, B_HEXB, B_RED, B_PING, B_DOOR, B_WIN, B_CEIL, B_STONE, B_GATE, B_MARBLE, B_PLAQ, B_VCOL, B_PLINTH, B_FLOOR, B_DGB, B_SOFF, B_LINING = range(20)


def body_mats(paint='hexi', plaque=None):
    a, b = ('hexi_a', 'hexi_b') if paint == 'hexi' else ('xuanzi_a', 'xuanzi_b')
    L = [mats.mat('verm'), mats.mat('wall_red'), mats.mat('wall_base'), mats.mat(a), mats.mat(b), mats.mat('paint'),
         mats.mat('pingban'), mats.mat('leaf_door'), mats.mat('leaf_win'), mats.mat('ceiling'), mats.mat('stone_gray'),
         mats.mat('gate_door'), mats.mat('marble'), mats.plaque_mat(plaque) if plaque else mats.mat('paint'), mats.mat('vcol'),
         mats.mat('stone_plinth'), mats.mat('fangzhuan'), mats.mat('dg_board'), mats.mat('soffit'), mats.mat('wall_porch')]
    return L


def grid_from_bays(b):
    t = np.concatenate([[0], np.cumsum(b)])
    return t - t[-1] / 2


DEFAULT = dict(bw=[5.0] * 5, bd=[5.0] * 3, ch=5.5, cr=None, roof='xieshan', double=False, gallery='none', dg=(2, 0.08), dg2=None,
               ove=1.6, ove2=None, paint='xuanzi', doors=3, back_doors=False, plaque=None, beasts=5, tile='y', glow=0.6,
               gate=False, s0=0.32, slopes=(0.5, 0.65, 0.75, 0.9), push=0.0, scale=None, finial=False, wall_all=False,
               top_t=0.8, open_front=False, side_doors=0, back_n=None, tm=None, lod=0, steps=None, shear=0.0, ends=True, carved=False)
# side_doors: how many bays in the middle of each end wall open in doors (windows over brick sills in the rest); 0: blank walls
# back_n: the same for the back wall, where it differs from the front (`doors`)
# steps: which sides of the 台明 get a flight, e.g. 'f' (front only), '' (none), 'fb', 's' (both ends); 'F', 'B': three flights, to
# the middle bay and to the one on either side of it; None = by gallery type
# carved: the front's lattice leaves as real joinery (fc.doors), for a camera that comes close
# shear: rise per metre along local x - a sloping gallery (斜廊): posts stay plumb, beams and roof climb
# ends: False leaves out the gable walls, where a gallery runs on into the next building

# halls built from the same numbers (the east and west of every pair, the bays of a long gallery) share
# one set of meshes: the first is built, the rest are placed copies.  Everything that varies from one
# to the next - weathering, snow, stains - is drawn in world space, so no two look alike.
_BUILT = {}


def reset():
    _BUILT.clear()


def _key(s):
    def fz(v):
        return tuple(fz(x) for x in v) if isinstance(v, (list, tuple, np.ndarray)) else v
    return tuple((k, fz(v)) for k, v in sorted(s.items()) if k != 'glow')


class Hall:
    def __init__(self, name, x, y, z=0.0, rz=0.0, **kw):
        s = dict(DEFAULT)
        s.update(kw)
        self.s = s
        self.name = name
        if s['tm']:
            z = z + s['tm'][0]                       # the hall stands on its own 台明
        self.M = T(x, y, z, rz)
        self.x, self.y, self.z, self.rz = x, y, z, rz
        self.xs = grid_from_bays(s['bw'])
        self.ys = grid_from_bays(s['bd'])
        if s['cr'] is None:
            s['cr'] = max(0.18, s['ch'] * 0.055)
        if s['scale'] is None:
            s['scale'] = float(np.clip(s['ch'] / 7.5, 0.55, 1.25))
        self.info = {}

    def _taiming(self, mb, xs, ys, th, ext):
        """台明: the hall's own stone base - a 土襯 footing, 陡板 facing, a kerb of 階條石 round
        the top and a floor of dark square 方磚 within, with a flight of 踏跺 steps down from
        the middle bay (front, and back where the hall opens both ways)."""
        x0, x1, y0, y1 = xs[0] - ext, xs[-1] + ext, ys[0] - ext, ys[-1] + ext
        boxz(mb, x0 - 0.08, y0 - 0.08, -th, x1 + 0.08, y1 + 0.08, -th + 0.1, mat=B_MARBLE)
        boxz(mb, x0, y0, -th + 0.1, x1, y1, -0.16, mat=B_STONE)
        # 陡板: a facing of stone slabs set a little proud of the core, their joints drawn in shadow,
        # between 角柱 standing at the corners (a blank face read as a charcoal slab)
        h0, h1 = -th + 0.1, -0.16
        rs = np.random.default_rng(int(abs(x1 - x0) * 37 + abs(y1 - y0) * 11) % 9973)

        def slab(c, size):
            """A stone with a colour and a grain of its own: mats._marble reads its tone in the UV (v = 9000 + tone)."""
            box(mb, c, size, mat=B_MARBLE)
            mb.UV[-1] = np.full_like(mb.UV[-1], 9000.0 + float(np.clip(rs.normal(0.5, 0.24), 0.02, 0.98)))
        for (ax, ay, bx, by, nx, ny) in ((x0, y0, x1, y0, 0, -1), (x1, y0, x1, y1, 1, 0), (x1, y1, x0, y1, 0, 1), (x0, y1, x0, y0, -1, 0)):
            L_ = math.hypot(bx - ax, by - ay) - 0.7
            ns = max(1, int(round(L_ / 1.35)))
            cuts = np.linspace(0.0, L_, ns + 1)
            cuts[1:-1] += rs.uniform(-0.22, 0.22, ns - 1)
            ux, uy = (bx - ax) / (L_ + 0.7), (by - ay) / (L_ + 0.7)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                t = 0.35 + (c0 + c1) / 2
                cxs, cys = ax + ux * t + nx * 0.02, ay + uy * t + ny * 0.02
                wl = c1 - c0 - 0.007
                slab((cxs, cys, (h0 + h1) / 2), (abs(ux) * wl + abs(nx) * 0.04, abs(uy) * wl + abs(ny) * 0.04, h1 - h0 - 0.012))
        for (qx, qy, sx, sy) in ((x0, y0, -1, -1), (x1, y0, 1, -1), (x1, y1, 1, 1), (x0, y1, -1, 1)):
            slab((qx - sx * 0.14, qy - sy * 0.14, (h0 + h1) / 2), (0.36, 0.36, h1 - h0))      # 角柱, 4 cm proud
        # 階條石: long stones round the edge, a hand's breadth out over the facing so that they draw a line of shadow along it
        lip, wide = 0.09, 0.62
        boxz(mb, x0 + 0.1, y0 + 0.1, -0.16, x1 - 0.1, y1 - 0.1, -0.012, mat=B_STONE)
        for a0, a1, across, turned in ((x0 - lip, x1 + lip, y0 - lip, False), (x0 - lip, x1 + lip, y1 + lip - wide, False),
                                       (y0 - lip + wide, y1 + lip - wide, x0 - lip, True), (y0 - lip + wide, y1 + lip - wide, x1 + lip - wide, True)):
            ns = max(1, int(round((a1 - a0) / 2.3)))
            cuts = np.linspace(a0, a1, ns + 1)
            cuts[1:-1] += rs.uniform(-0.4, 0.4, ns - 1)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                mid, w_, sink = (c0 + c1) / 2, c1 - c0 - 0.012, rs.uniform(0.0, 0.006)
                slab((across + wide / 2, mid, -0.08 - sink) if turned else (mid, across + wide / 2, -0.08 - sink), (wide, w_, 0.16) if turned else (w_, wide, 0.16))
        k = 0.5
        mb.add([(x0 + k, y0 + k, 0.004), (x1 - k, y0 + k, 0.004), (x1 - k, y1 - k, 0.004), (x0 + k, y1 - k, 0.004)], [(0, 1, 2, 3)],
               UV=[(x0 + k, y0 + k), (x1 - k, y0 + k), (x1 - k, y1 - k), (x0 + k, y1 - k)], mat=B_FLOOR)
        def middle(q):
            m = len(q) // 2
            return float(q[m] - q[m - 1]) if len(q) % 2 == 0 else float(q[m + 1] - q[m])
        wb = middle(xs)
        want = self.s['steps']
        if want is None:
            want = 'f' + ('b' if (self.s['back_doors'] or self.s['gallery'] == 'around') else '')
        # (turn, how far out the edge lies, along the edge, width): seen in a frame turned so that every flight comes down toward -y
        out = []
        for c, turn, ed in (('f', 0.0, -y0), ('b', math.pi, y1), ('s', math.pi / 2, x1), ('s', -math.pi / 2, -x0)):
            if c in want.lower():
                w_ = (middle(ys) if c == 's' else wb) * 0.92
                out.append((turn, float(ed), 0.0, w_))
                if c.upper() in want:
                    out += [(turn, float(ed), sd * (wb * 0.5 + w_ * 0.31 + 1.7), w_ * 0.62) for sd in (-1, 1)]
        self.info['steps'] = [(turn, ed, float(th), at, w_) for turn, ed, at, w_ in out]
        for turn, ed, at, w_ in out:
            parts.stairs(mb, at, -ed, -th, 0.0, w_, direction=-1, mat=B_MARBLE, riser_mat=B_STONE, side_mat=B_MARBLE, run_per_step=0.34, M=T(0, 0, 0, turn))

    # ─────────────────────────────────────────────────────────── build
    def _share(self, src, parent):
        """Place a copy of an identical hall already built (linked meshes, own transform and glow)."""
        C = self.C = coll(self.name, parent)
        D = self.M @ src.M.inverted()
        for o in list(src.C.objects):
            if o.type != 'MESH' or o.name.endswith('_roofsnow'):
                continue
            c = o.copy()
            c.name = self.name + o.name[len(src.name):]
            C.objects.link(c)
            c.matrix_world = D @ o.matrix_world
            if o.name.endswith('_body'):
                c['glow'] = self.s['glow']
        self.info = dict(src.info)
        self._roof_snow()
        self._door_light()
        return self

    def _far(self, ob, make):
        """Give a roof, or its snow, the light mesh that fc.cull puts in its place when a shot sees it from far off."""
        fb = MB()
        for r in self.info['roofs']:
            make(r.far(), fb)
        if not fb.n:
            return
        me = fb.mesh(ob.name + '_far')
        for m in ob.data.materials:
            me.materials.append(m)
        if self.s['shear']:
            S = Matrix.Identity(4)
            S[2][0] = self.s['shear']
            me.transform(S)
        ob['far'] = me

    def _shaft(self, mb, cx, cy, z0, r, z1):
        """A column: a fir trunk trued with the adze and clad in hemp and lime, a little slimmer at its head than at its foot and
        nowhere quite round.  (Drawn as a cylinder it was a length of plastic pipe.)"""
        if self.s['lod']:
            cyl(mb, (cx, cy, z0), r, z1 - z0, n=12, mat=B_VERM, r2=r * 0.94, caps=False)
            return
        rs = np.random.default_rng(int(abs(cx * 97.0 + cy * 13.0 + self.x * 7.1 + self.y * 3.3) * 10) % (2 ** 31))
        n, nz = 28, max(4, int((z1 - z0) / 0.7))
        a, z = np.linspace(0, 2 * math.pi, n, endpoint=False), np.linspace(0.0, 1.0, nz + 1)[:, None]
        p, q = rs.uniform(0, 6.28, 4), rs.uniform(0.6, 1.4, 4)
        k = 1.0 - 0.06 * z ** 1.3 + 0.006 * np.sin(2 * a + p[0] + 1.7 * q[0] * z) + 0.004 * np.sin(3 * a + p[1] - 6.0 * q[1] * z) + 0.0035 * np.sin(5 * a + p[2] + 9.0 * q[2] * z)
        k = k * (1.0 + 0.004 * np.sin(p[3] + 11.0 * q[3] * z))
        V = np.stack([cx + r * k * np.cos(a), cy + r * k * np.sin(a), np.broadcast_to(z0 + (z1 - z0) * z, k.shape)], -1).reshape(-1, 3)
        i, j = np.arange(n), np.arange(nz)[:, None] * n
        F = np.stack([j + i, j + (i + 1) % n, j + n + (i + 1) % n, j + n + i], -1).reshape(-1, 4)
        u = np.arange(n + 1) * (2 * math.pi * r / n)
        U0, U1, W = np.broadcast_to(u[:-1], (nz, n)), np.broadcast_to(u[1:], (nz, n)), z[:, 0] * (z1 - z0)
        w0, w1 = np.broadcast_to(W[:-1, None], (nz, n)), np.broadcast_to(W[1:, None], (nz, n))
        UV = np.stack([U0, w0, U1, w0, U1, w1, U0, w1], -1).reshape(-1, 2)
        mb.add(V, F, UV=UV, mat=B_VERM, smooth=True)

    def _roof_snow(self):
        """The snow on the roofs, this hall's own even where the tiles are shared."""
        sb = MB()
        for r in self.info['roofs']:
            r.at(self.M).snow(sb)
        # and on its steps: brushed off the middle of a hall in use, a line of feet up the others
        rs = np.random.default_rng(int(abs(self.x * 13.7 + self.y * 3.1)) % 100003)
        for (turn, ed, th, at, w) in self.info.get('steps', ()):
            used = not at and self.name in ('Huangji_Dian', 'Jianji_Dian', 'Qianqing_Gong', 'Qianqing_Men', 'Huangji_Men')      # (hundreds went up these today; the small hall between the two great ones saw few)
            lane = w * rs.uniform(0.38, 0.42) if used else None if (self.s['glow'] <= 0 or at) and rs.random() < 0.7 else w * rs.uniform(0.2, 0.3)
            one = MB()
            parts.tread_snow(one, at, -ed, -th, 0.0, w, run=0.34, rise=0.15, direction=-1, lane=lane, t=rs.uniform(0.03, 0.045) if used else rs.uniform(0.045, 0.08), mat=roofm.S_SNOW, seed=int(rs.integers(0, 9999)))
            sb.extend(one, T(0, 0, 0, turn))
        o = sb.obj(self.name + '_roofsnow', roofm.roof_mats(self.s['tile']), self.C)
        if o is None:
            return
        o.matrix_world = self.M
        if self.s['lod'] == 0:
            self._far(o, lambda r, mb: r.at(self.M).snow(mb))
        if self.s['shear']:
            S = Matrix.Identity(4)
            S[2][0] = self.s['shear']
            o.data.transform(S)

    def _door_light(self):
        """Warm spill from the lit lattice doors onto the porch (the doors' own emission is not
        light-sampled)."""
        s, I = self.s, self.info
        if s['glow'] <= 0 or s['gate']:
            return
        wx, (sill, ztop) = I['wx'], I['door_z']
        Wd, Hd = float(wx[-1] - wx[0]), float(ztop - sill)
        L = bpy.data.lights.new(self.name + '_doorglow', 'AREA')
        L.shape = 'RECTANGLE'
        L.size, L.size_y = Wd * 0.94, Hd * 0.9
        L.energy = 0.9 * s['glow'] * Wd * Hd
        L.color = (1.0, 0.58, 0.28)
        try:
            L.spread = math.radians(150)
        except Exception:
            pass
        lo = bpy.data.objects.new(self.name + '_doorglow', L)
        self.C.objects.link(lo)
        lo.matrix_world = self.M @ Matrix.Translation((float(wx[0] + wx[-1]) / 2, float(I['door_y']) - 0.4, sill + Hd / 2)) @ \
            Euler((-math.pi / 2, 0, 0)).to_matrix().to_4x4()
        lo.visible_camera = False
        lo.visible_glossy = False

    def build(self, parent):
        s = self.s
        key = _key(s)
        if key in _BUILT:
            return self._share(_BUILT[key], parent)
        C = coll(self.name, parent)
        self.C = C
        mb = MB()
        rb = MB()
        xs, ys = self.xs, self.ys
        ch, cr, sc = s['ch'], s['cr'], s['scale']
        e1, pad, e2, pb = 0.11 * ch, 0.045 * ch, 0.07 * ch, 0.035 * ch
        zbb = ch - e1 - pad - e2  # beam band bottom
        gal = s['gallery']
        if s['tm']:
            self._taiming(mb, xs, ys, *s['tm'])
        # ------------------------------------------------ column rings
        outer = parts.ring_points(xs, ys)
        cols = list(outer)
        if gal == 'around':
            inner_xs, inner_ys = xs[1:-1], ys[1:-1]
        elif gal == 'front':
            inner_xs, inner_ys = xs, ys[1:]
        else:
            inner_xs, inner_ys = xs, ys
        if gal in ('around', 'front'):
            cols += [p for p in parts.ring_points(inner_xs, inner_ys) if p not in cols]
        if gal == 'frontback':
            ym = ys[len(ys) // 2]
            cols += [(x_, ym) for x_ in xs]
        hcol = ch
        for (cx, cy) in cols:
            # 柱础: a square stone twice as wide as the column, all but level with the floor, and on it the raised 古镜, hollowed in its
            # flank like the foot of a goblet
            # (grey stone: in marble under the lanterns it took the columns' red and the columns seemed to stand straight on the boards)
            boxz(mb, cx - cr * 2.0, cy - cr * 2.0, -0.02, cx + cr * 2.0, cy + cr * 2.0, 0.03 * cr, mat=B_PLINTH)
            lathe(mb, [(cr * 1.62, 0.03 * cr), (cr * 1.62, 0.1 * cr), (cr * 1.53, 0.16 * cr), (cr * 1.38, 0.23 * cr), (cr * 1.27, 0.33 * cr), (cr * 1.22, 0.44 * cr),
                       (cr * 1.2, 0.5 * cr), (cr * 1.13, 0.54 * cr), (cr * 0.9, 0.55 * cr)], n=24 if s['lod'] == 0 else 12, c=(cx, cy, 0.0), mat=B_PLINTH)
            self._shaft(mb, cx, cy, 0.52 * cr, cr, hcol)
        # ------------------------------------------------ beam band on the outer ring
        dep = cr * 1.6
        for (a, b) in parts.ring_edges(xs, ys):
            parts.beam(mb, a, b, ch - e1, ch, dep, B_HEXA, under=B_SOFF)
            parts.beam(mb, a, b, ch - e1 - pad, ch - e1, dep * 0.7, B_RED)
            parts.beam(mb, a, b, zbb, ch - e1 - pad, dep * 0.9, B_HEXB, under=B_SOFF)
            if s['dg']:
                parts.beam(mb, a, b, ch, ch + pb, dep * 1.2, B_PING)
        # ------------------------------------------------ walls + door line
        tw = max(0.5, cr * 2.6)
        if gal == 'around':
            wx, wy = inner_xs, inner_ys
        elif gal == 'front':
            wx, wy = xs, ys[1:]
        else:
            wx, wy = xs, ys
        door_y = wy[0]
        zw_top = zbb if gal not in ('around', 'front') else zbb
        hb = min(1.2, 0.18 * zw_top)  # 下碱 height
        # side + back walls
        def wall(p0, p1, z0, z1):
            parts.beam(mb, p0, p1, z0, z0 + hb, tw * 1.05, B_BASE)
            parts.beam(mb, p0, p1, z0 + hb, z1, tw, B_WALL)
        def lining(p0, p1, out):
            """A wall's face under the porch of a gate, from column to column: smooth red plaster inside a painted border, a band of dark green
            between a white line and a red one."""
            p0, p1, o = np.array(p0, float), np.array(p1, float), np.array(out, float)
            d = p1 - p0
            ln = float(np.linalg.norm(d))
            d /= ln
            turn = d[1] * o[0] - d[0] * o[1] < 0

            def quad(s0, s1, a, b, e, mat, col=None):
                V = [(*(p0 + d * s_ + o * (tw / 2 + e)), z_) for s_, z_ in ((s0, a), (s1, a), (s1, b), (s0, b))]
                UV = [(s0, a), (s1, a), (s1, b), (s0, b)]
                mb.add(V, [(3, 2, 1, 0) if turn else (0, 1, 2, 3)], UV=UV[::-1] if turn else UV, mat=mat, **({} if col is None else {'col': col}))
            s0, s1, a, b = cr * 0.9, ln - cr * 0.9, hb + 0.0, zbb
            quad(s0, s1, a, b, 0.006, B_LINING)
            for m0, m1, e, col in ((0.13, 0.145, 0.01, (0.17, 0.02, 0.014)), (0.145, 0.262, 0.009, (0.016, 0.062, 0.036)), (0.262, 0.28, 0.01, (0.42, 0.4, 0.34))):
                for q in ((s0 + m0, s1 - m0, a + m0, a + m1), (s0 + m0, s1 - m0, b - m1, b - m0), (s0 + m0, s0 + m1, a + m1, b - m1), (s1 - m1, s1 - m0, a + m1, b - m1)):
                    quad(*q, e, B_VCOL, col)
        if gal != 'frontback':
            if s['ends'] and not s['side_doors']:
                wall((wx[0], wy[0]), (wx[0], wy[-1]), 0, zw_top)
                wall((wx[-1], wy[0]), (wx[-1], wy[-1]), 0, zw_top)
            if not s['back_doors']:
                wall((wx[0], wy[-1]), (wx[-1], wy[-1]), 0, zw_top)
            if gal in ('around', 'front'):
                # inner beam band over door line + inner ring top
                for (a, b) in parts.ring_edges(wx, wy):
                    parts.beam(mb, a, b, zbb - 0.05, zbb + e2 * 0.8, dep * 0.8, B_HEXB, under=B_SOFF)
        else:
            if s['ends']:
                wall((xs[0], ys[0]), (xs[0], ys[-1]), 0, zbb)
                wall((xs[-1], ys[0]), (xs[-1], ys[-1]), 0, zbb)
                if not s['lod']:
                    for xe, o in ((xs[0], (1, 0)), (xs[-1], (-1, 0))):
                        for ya, yb in zip(ys[:-1], ys[1:]):
                            lining((xe, ya), (xe, yb), o)
            door_y = ys[len(ys) // 2]
            parts.beam(mb, (xs[0], door_y), (xs[-1], door_y), zbb - 0.05, zbb + e2 * 0.8, dep * 0.8, B_HEXB, under=B_SOFF)
        # door-line bays
        sill = 0.28
        zt = zw_top
        transom = 0.16 * (zt - sill) if zt - sill > 4.0 else 0.0

        leaves = []

        def leaf_bay(mb, a, b, y, z0, z1, kind, outw, n=None):
            """The leaves between a and b: painted on one face, or on a carved front each a thing of its own."""
            if not (s['carved'] and y < 0 and outw < 0 and mb is self._mb):
                parts.leaf_bay(mb, a, b, y, z0, z1, 'door' if kind == 'door' else 'win', B_DOOR, B_WIN, outward=outw, nleaf=n)
                return
            if n is None:
                n = max(2, int(round((b - a) / 1.25)))
                n += n % 2 if kind == 'door' else 0
            mid = 1.0 if abs(a + b) < 0.1 else 0.0
            for i in range(n):
                leaves.append((kind, a + (b - a) * i / n, a + (b - a) * (i + 1) / n, y - 0.06, z0, z1, 0.16 * mid + 0.012))
            boxz(mb, a, y + 0.12, z0, b, y + 0.14, z1, mat=B_RED)                    # (nothing to be seen past them)
        self._mb = mb

        def bays(mb, W, yl, outw, nd):
            """The bays between the columns at W (along x), in the plane y = yl, looking toward outw * y: doors in the middle nd of them."""
            nb = len(W) - 1
            center = nb // 2
            door_bays = set(range(center - nd // 2, center + nd // 2 + 1)) if nd < nb else set(range(nb))

            def low(p0, p1, z0, z1):
                parts.beam(mb, p0, p1, z0, z0 + hb, tw * 1.05, B_BASE)
                parts.beam(mb, p0, p1, z0 + hb, z1, tw, B_WALL)
            for i in range(nb):
                x0, x1 = W[i] + cr * 0.9, W[i + 1] - cr * 0.9
                # frame: 下槛, 上槛
                boxz(mb, x0, yl - 0.12, 0, x1, yl + 0.12, sill, mat=B_VERM)
                boxz(mb, x0, yl - 0.1, zt - transom - 0.18, x1, yl + 0.1, zt - transom, mat=B_VERM)
                if s['gate'] and i in door_bays:
                    # plank gate doors (2 leaves) with studs
                    V = np.array([(x0, yl, sill), (x1, yl, sill), (x1, yl, zt - transom - 0.18), (x0, yl, zt - transom - 0.18)])
                    F = [(0, 1, 2, 3)] if outw < 0 else [(1, 0, 3, 2)]
                    UV = [(0, 0), (2, 0), (2, 1), (0, 1)] if outw < 0 else [(2, 0), (0, 0), (0, 1), (2, 1)]
                    mb.add(V, F, UV=UV, mat=B_GATE)
                    # door leaves slightly ajar shading: a recessed dark gap line
                    boxz(mb, (x0 + x1) / 2 - 0.03, yl - 0.02, sill, (x0 + x1) / 2 + 0.03, yl + 0.02, zt - transom - 0.18, mat=B_VERM)
                elif s['gate']:
                    low((x0 - cr * 0.9, yl), (x1 + cr * 0.9, yl), 0, zt)
                    if not s['lod'] and mb is self._mb:
                        for o in ((0, -1), (0, 1)):
                            lining((x0 - cr * 0.9, yl), (x1 + cr * 0.9, yl), o)
                    continue
                elif i in door_bays:
                    leaf_bay(mb, x0, x1, yl + 0.04 * outw, sill, zt - transom - 0.18, 'door', outw)
                else:
                    kw_h = min(1.05, 0.22 * zt)
                    boxz(mb, x0, yl - tw * 0.4, 0, x1, yl + tw * 0.4, kw_h, mat=B_BASE)
                    boxz(mb, x0, yl - 0.1, kw_h, x1, yl + 0.1, kw_h + 0.14, mat=B_VERM)
                    leaf_bay(mb, x0, x1, yl + 0.04 * outw, kw_h + 0.14, zt - transom - 0.18, 'win', outw)
                if transom > 0:
                    leaf_bay(mb, x0, x1, yl + 0.04 * outw, zt - transom, zt - 0.05, 'top', outw, max(2, int(round((x1 - x0) / 1.6))))
        bays(mb, wx, door_y, -1, s['doors'])
        if s['back_doors']:
            bays(mb, wx, wy[-1], 1, s['doors'] if s['back_n'] is None else s['back_n'])
        if s['side_doors'] and gal != 'frontback':
            for sd, xe in ((-1, wx[0]), (1, wx[-1])):
                one = MB()
                bays(one, wy, 0.0, -1, s['side_doors'])
                mb.extend(one, T(xe, 0, 0, sd * math.pi / 2))
        # ------------------------------------------------ porch ceilings
        zc = ch + (pb if s['dg'] else 0) - 0.02
        # over the doors the wall goes on to the ceiling: 走馬板 (red boards between uprights) and a second painted beam above
        # them, as over the outer columns; and from every outer column two beams run back to the one behind it (穿插枋, 隨梁枋)
        def up_wall(a, b):
            z0, z1 = zbb + e2 * 0.8, ch - e1
            parts.beam(mb, a, b, z0, z1, dep * 0.3, B_RED)
            a_, b_ = np.array(a, float), np.array(b, float)
            nu = max(2, int(round(np.linalg.norm(b_ - a_) / 1.25)))
            turned = abs(b_[1] - a_[1]) > abs(b_[0] - a_[0])
            for f in np.arange(1, nu) / nu:
                q = a_ + (b_ - a_) * f
                sx, sy = (dep * 0.46, 0.1 * sc) if turned else (0.1 * sc, dep * 0.46)
                box(mb, (q[0], q[1], (z0 + z1) / 2), (sx, sy, z1 - z0), mat=B_VERM)
            parts.beam(mb, a, b, z1, ch, dep * 0.8, B_HEXA, under=B_SOFF)
            parts.beam(mb, a, b, ch, zc + 0.015, dep * 0.5, B_RED)

        def tie(a, b):
            parts.beam(mb, a, b, zbb + e2 * 0.12, zbb + e2 * 0.92, dep * 0.5, B_HEXB, under=B_SOFF)
            parts.beam(mb, a, b, ch - e1 * 0.92, ch, dep * 0.6, B_HEXA, under=B_SOFF)
        if gal in ('around', 'front'):
            row = [((wx[i], wy[0]), (wx[i + 1], wy[0])) for i in range(len(wx) - 1)]
            ties = [((x_, ys[0]), (x_, ys[1])) for x_ in xs[1:-1]]
            if gal == 'around':
                row += [((wx[i], wy[-1]), (wx[i + 1], wy[-1])) for i in range(len(wx) - 1)]
                row += [((x_, wy[j]), (x_, wy[j + 1])) for x_ in (wx[0], wx[-1]) for j in range(len(wy) - 1)]
                ties += [((x_, ys[-1]), (x_, ys[-2])) for x_ in xs[1:-1]]
                ties += [((xo, y_), (xi, y_)) for xo, xi in ((xs[0], xs[1]), (xs[-1], xs[-2])) for y_ in ys[1:-1]]
                ties += [((xo, yo), (xi, yi)) for xo, xi in ((xs[0], xs[1]), (xs[-1], xs[-2])) for yo, yi in ((ys[0], ys[1]), (ys[-1], ys[-2]))]
        else:
            row, ties = [], []
            if gal == 'frontback':
                row = [((xs[i], door_y), (xs[i + 1], door_y)) for i in range(len(xs) - 1)]
                ties = [((x_, y_), (x_, door_y)) for x_ in xs[1:-1] for y_ in (ys[0], ys[-1])]
        for a, b in row:
            up_wall(a, b)
        for a, b in ties:
            tie(a, b)
        if gal in ('front', 'frontback', 'around'):
            strips = []
            if gal in ('front', 'around'):
                strips.append((xs[0], ys[0], xs[-1], wy[0]))
            if gal == 'frontback':
                strips.append((xs[0], ys[0], xs[-1], ys[-1]))
            if gal == 'around':
                strips += [(xs[0], wy[-1], xs[-1], ys[-1]), (xs[0], wy[0], wx[0], wy[-1]), (wx[-1], wy[0], xs[-1], wy[-1])]
            for (ax, ay, bx, by) in strips:
                V = np.array([(ax, ay, zc), (bx, ay, zc), (bx, by, zc), (ax, by, zc)])
                cs = 0.9 * sc
                UV = [(ax / cs, ay / cs), (bx / cs, ay / cs), (bx / cs, by / cs), (ax / cs, by / cs)]
                mb.add(V, [(3, 2, 1, 0)], UV=[UV[3], UV[2], UV[1], UV[0]], mat=B_CEIL)
        # ------------------------------------------------ brackets + roof(s)
        z_cur = ch + (pb if s['dg'] else 0)
        if s['dg']:
            st, dk = s['dg']
            hdg = parts.dougong_height(st, dk)
            pdg = parts.dougong_proj(st, dk)
            parts.dougong_ring(self.name + '_dg1', xs, ys, z_cur, st, dk, self.M, C)
            # 栱垫板 red boards between sets
            for (a, b) in parts.ring_edges(xs, ys):
                parts.beam(mb, a, b, z_cur, z_cur + hdg * 0.8, 0.12, B_RED)
            parts.dougong_boards(mb, xs, ys, z_cur, dk, B_DGB)
        else:
            hdg, pdg = 0.25, 0.25
            boxz(mb, xs[0] - 0.2, ys[0] - 0.2, z_cur, xs[-1] + 0.2, ys[-1] + 0.2, z_cur + 0.25, mat=B_RED) if False else None
        z_dt = z_cur + hdg
        ove = s['ove']
        fh = 0.17 * sc
        lift_to_surface = fh + 0.2 * sc + 0.12
        A = xs[-1] + pdg + ove
        B = ys[-1] + pdg + ove
        z0 = z_dt + lift_to_surface - s['s0'] * ove
        rmats = roofm.roof_mats(s['tile'])
        if not s['double']:
            r = roofm.Roof(s['roof'], A, B, z0, ove, s0=s['s0'], slopes=s['slopes'], push=s['push'], scale=sc, lod=s['lod'],
                           beasts=s['beasts'], finial=s['finial'], top_t=s['top_t'])
            r.build(rb, M=None, snow=False)
            under = r
            self.info.update(z_eave=z0, z_top=r.ztop, roof=r, roofs=[r])
            plaque_z = (zbb + z_dt) / 2
            plaque_y = ys[0] - dep * 0.6
            plaque_top = z_dt + 0.2
        elif s['double'] == 'storey':
            # the ground floor of a tower: an eave round it, up to the walls that go on into the storey above (a hall of its own, standing at info['z_w'] and more)
            marg = min(A - xs[-2] - tw * 0.5, B - ys[-2] - tw * 0.5)
            r1 = roofm.Roof('skirt', A, B, z0, ove, s0=s['s0'], slopes=(0.5, 0.58, 0.62), scale=sc, skirt_t=marg / B, beasts=max(3, s['beasts'] - 2))
            r1.build(rb, M=None, snow=False)
            under = r1
            r1.shelter = 1.2
            for (a, b) in parts.ring_edges(xs[1:-1], ys[1:-1]):
                parts.beam(mb, a, b, r1.ztop - 1.0, r1.ztop + 1.0, tw * 0.8, B_RED)
            self.info.update(z_eave=z0, z_top=r1.ztop, roof=r1, roof1=r1, roofs=[r1], z_w=r1.ztop)
        else:
            # lower skirt from outer ring to inner ring
            ix, iy = xs[1], ys[1]
            Aw = xs[-2] + tw * 0.5
            Bw = ys[-2] + tw * 0.5
            marg = min(A - Aw, B - Bw)
            Bw2 = B - marg
            Aw2 = A - marg
            ts = marg / B
            r1 = roofm.Roof('skirt', A, B, z0, ove, s0=s['s0'], slopes=(0.5, 0.58, 0.62), scale=sc, skirt_t=ts, beasts=max(3, s['beasts'] - 2))
            r1.build(rb, M=None, snow=False)
            under = r1
            z_w = r1.ztop
            # clerestory band on the inner ring
            st2, dk2 = s['dg2'] if s['dg2'] else s['dg']
            hdg2 = parts.dougong_height(st2, dk2)
            pdg2 = parts.dougong_proj(st2, dk2)
            ixs, iys = xs[1:-1], ys[1:-1]
            ch2 = z_w + 0.5 * sc + e1 + pad + e2
            for (cx, cy) in parts.ring_points(ixs, iys):
                cyl(mb, (cx, cy, z_w - 1.0), cr * 0.95, ch2 - z_w + 1.0, n=16, mat=B_VERM)
            for (a, b) in parts.ring_edges(ixs, iys):
                parts.beam(mb, a, b, z_w - 1.0, z_w + 0.5 * sc, tw * 0.8, B_RED)
                parts.beam(mb, a, b, ch2 - e1, ch2, dep, B_HEXA, under=B_SOFF)
                parts.beam(mb, a, b, ch2 - e1 - pad, ch2 - e1, dep * 0.7, B_RED)
                parts.beam(mb, a, b, z_w + 0.5 * sc, ch2 - e1 - pad, dep * 0.9, B_HEXB, under=B_SOFF)
                parts.beam(mb, a, b, ch2, ch2 + pb, dep * 1.2, B_PING)
            parts.dougong_ring(self.name + '_dg2', ixs, iys, ch2 + pb, st2, dk2, self.M, C)
            for (a, b) in parts.ring_edges(ixs, iys):
                parts.beam(mb, a, b, ch2 + pb, ch2 + pb + hdg2 * 0.8, 0.12, B_RED)
            parts.dougong_boards(mb, ixs, iys, ch2 + pb, dk2, B_DGB)
            z_dt2 = ch2 + pb + hdg2
            ove2 = s['ove2'] if s['ove2'] else ove * 1.1
            A2 = ixs[-1] + pdg2 + ove2
            B2 = iys[-1] + pdg2 + ove2
            z02 = z_dt2 + lift_to_surface - s['s0'] * ove2
            r2 = roofm.Roof(s['roof'], A2, B2, z02, ove2, s0=s['s0'], slopes=s['slopes'], push=s['push'], scale=sc * 1.05,
                            beasts=s['beasts'], finial=s['finial'], top_t=s['top_t'])
            r2.build(rb, M=None, snow=False)
            parts.eave_purlins(mb, ixs, iys, z_dt2, st2, dk2, B_HEXB, r2)
            r1.shelter = max(0.0, min(B2 - Bw2, marg - 0.6))                  # the upper eave keeps the snow off the top of the lower roof
            self.info.update(z_eave=z0, z_eave2=z02, z_top=r2.ztop, roof=r2, roof1=r1, roofs=[r1, r2], z_w=z_w)
            plaque_z = (z_w + z_dt2) / 2 + 0.3
            plaque_y = iys[0] - dep * 0.7
            plaque_top = z_dt2 + 0.4
        if s['dg']:
            parts.eave_purlins(mb, xs, ys, z_dt, st, dk, B_HEXB, under)
        # ------------------------------------------------ plaque (匾额)
        if s['plaque']:
            bwc = s['bw'][len(s['bw']) // 2]
            pw = float(np.clip(0.3 * bwc, 0.9, 2.2)) * (1.0 if not s['double'] else 1.05)
            ph = pw * 2.25
            pz1, lean = plaque_top, 9.0
            if s['double'] and s['double'] != 'storey':                      # (and its head well under the upper eave, which cut off the first character for everyone who stands back in the court)
                pz1, lean = pz1 - 0.2 * (pz1 - z_w - 0.45), 13.0
            if not s['double'] and ph > pz1 - zbb - 0.05:                    # (it covers the brackets and the painted beams, and ends with them)
                pw, ph = pw * (pz1 - zbb - 0.05) / ph, pz1 - zbb - 0.05
            if s['double'] and s['double'] != 'storey' and ph > pz1 - z_w - 0.45:              # (between two roofs: its foot stands clear of the lower one, on
                pw, ph = pw * (pz1 - z_w - 0.45) / ph, pz1 - z_w - 0.45                      # which the last character went down out of sight)
            pz0 = pz1 - ph
            # it hangs leaning out over whoever reads it from below: its foot on the lintel, its head held off by hooks
            yb = plaque_y - 0.3
            yt = yb - ph * math.sin(math.radians(lean))
            V = np.array([(-pw / 2, yb, pz0), (pw / 2, yb, pz0), (pw / 2, yt, pz1), (-pw / 2, yt, pz1)])
            back = V.copy()
            back[:, 1] += 0.22
            F = [(0, 1, 2, 3)]
            mb.add(V, F, UV=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=B_PLAQ)
            Vb = np.vstack([V, back])
            mb.add(Vb, [(4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], mat=B_VERM)
            self.info['plaque'] = (0, yb, pz0, pz1)
        # ------------------------------------------------ objects
        body = mb.obj(self.name + '_body', body_mats(s['paint'], s['plaque']), C)
        body.matrix_world = self.M
        body['glow'] = s['glow']
        if leaves:
            doors.hang(self.name + '_leaves', leaves, C, self.M)
        rob = rb.obj(self.name + '_roof', rmats, C)
        rob.matrix_world = self.M
        self.info.update(xs=xs, ys=ys, ch=ch, zbb=zbb, door_y=door_y, wx=wx, wy=wy, z_dt=z_dt, pdg=pdg, A=A, B=B,
                         door_z=(sill, zt - transom))
        if s['shear']:
            S = Matrix.Identity(4)
            S[2][0] = s['shear']
            body.data.transform(S)
            rob.data.transform(S)
        if s['lod'] == 0:
            self._far(rob, lambda r, mb: r.build(mb, M=None, snow=False))
        _BUILT[key] = self
        self._roof_snow()
        self._door_light()
        return self

    def world(self, p):
        return xform(np.atleast_2d(np.asarray(p, float)), self.M)
