"""People for scale and life on the Lantern Festival night of 1644 (崇禎十七年正月):
officials in 常服 (round-collar robe, 乌纱帽 with side wings, 补子 rank badge, holding a 笏)
watching the 鳌山, 大漢將軍 guards with halberds at the gate openings, and eunuchs
carrying lanterns on poles walking along the imperial way.

Figures are cloth-draped prototypes of a few thousand faces, front = local -y.  Crowds are instanced
with a per-figure 'pcol' attribute that picks the robe colour by rank (緋 red for the
upper ranks, 青 blue for the middle, 綠 green for the lower); the processions are real
objects with keyframed walks and a point light in each lantern."""
import math
import zlib
import numpy as np
import bpy
from mathutils import Matrix
from .core import MB, lathe, sweep, box, cyl, coll, instance, quat_z, proto_coll, rng
from . import mats
from .mats import NB, new_mat

S_ROBE, S_SKIN, S_HAT, S_GOLD, S_WOOD, S_LAN, S_BUZI, S_CLOAK, S_LIN = range(9)


# ─────────────────────────────────────────────────────────── materials
def m_robe(name):
    """Silk robe: colour by instancer 'pcol' (rank colours), faint woven sheen."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.attr('pcol', 'INSTANCER', 'Fac')
    col = b.ramp(rnd, [(0.0, (0.38, 0.035, 0.03)), (0.3, (0.31, 0.04, 0.035)), (0.45, (0.05, 0.085, 0.21)),
                       (0.7, (0.045, 0.09, 0.19)), (0.78, (0.045, 0.13, 0.065)), (0.9, (0.04, 0.11, 0.06)),
                       (0.93, (0.025, 0.025, 0.03))])
    n = b.noise(b.coord('Object'), 9.0, 3, 0.5)
    col = b.mixc(b.math('MULTIPLY', n, 0.18), col, (0.0, 0.0, 0.0))
    # every robe its own dye lot and wear
    col = b.mixc(1.0, col, b.comb(*([b.maprange(b.n('ShaderNodeObjectInfo').outputs['Random'], 0, 1, 0.78, 1.15)] * 3)), 'MULTIPLY')
    col, nrm = _cloth(b, col)
    p = b.principled(base=col, rough=0.62, normal=nrm)
    try:
        p.inputs['Sheen Weight'].default_value = 0.25
        p.inputs['Sheen Roughness'].default_value = 0.5
    except KeyError:
        pass
    b.out(p)
    return m


def _cloth(b, col):
    """Heavy silk hanging in long vertical folds that open toward the hem; the folds' hollows
    and the hem (dragged through snow) a little darker."""
    o = b.coord('Object')
    f = b.noise(b.vmath('MULTIPLY', o, (7.0, 7.0, 0.45)), 2.2, 3, 0.55)
    hem = b.maprange(b.sep(o)[2], 0.0, 0.5, 0.7, 1.0)
    k = b.math('MULTIPLY', b.maprange(f, 0.3, 0.7, 0.72, 1.0), hem)
    col = b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY')
    return col, b.bump(f, 0.55, 0.04)


def _dust(b, col, rough, thr=0.6, cover=0.5, scale=40.0):
    """A patchy dusting of the evening's snow on whatever faces up - hat crowns, shoulders - on
    people who stood out through the fall: each person a different scatter (object random)."""
    if not mats.SNOW['on']:
        return col, rough
    o = b.coord('Object')
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    q = b.vmath('ADD', o, b.comb(b.math('MULTIPLY', rnd, 17.0), b.math('MULTIPLY', rnd, 5.0), 0.0))
    n = b.noise(q, scale, 3, 0.6)
    up = b.maprange(b.sep(b.geom('Normal'))[2], thr, thr + 0.2, 0.0, 1.0)
    t = 0.5 + 0.25 * (0.5 - cover) * 2
    m = b.math('MULTIPLY', up, b.maprange(n, t - 0.04, t + 0.04, 0.0, 1.0))
    m = b.math('MULTIPLY', m, b.maprange(rnd, 0.0, 0.25, 0.0, 1.0))      # a quarter brushed it off
    return b.mixc(m, col, tuple(c * 0.92 for c in mats.SNOW['col'])), b.mixf(m, rough, 0.75)


def m_robe_dark(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    # 內使 in 曳撒 of many colours (as in 《憲宗元宵行樂圖》): red the most, then deep blue, teal and
    # brown - each man his own, catching the warm light of the lantern above
    n = b.noise(b.coord('Object'), 7.0, 3, 0.5)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    base = b.ramp(rnd, [(0.0, (0.2, 0.03, 0.025)), (0.42, (0.2, 0.03, 0.025)), (0.43, (0.03, 0.05, 0.13)), (0.66, (0.03, 0.05, 0.13)),
                        (0.67, (0.025, 0.085, 0.075)), (0.8, (0.025, 0.085, 0.075)), (0.81, (0.11, 0.06, 0.03)), (1.0, (0.11, 0.06, 0.03))])
    col, nrm = _cloth(b, b.mixc(n, base, b.vmath('MULTIPLY', base, (1.3, 1.3, 1.3))))
    p = b.principled(base=col, rough=0.62, normal=nrm)
    try:
        p.inputs['Sheen Weight'].default_value = 0.25
        p.inputs['Sheen Roughness'].default_value = 0.5
    except KeyError:
        pass
    b.out(p)
    return m


def m_skin(name):
    """Skin, with the face painted on in the figure's rest frame (attribute 'rest', head about
    the z axis, front -y, eyes at z 1.612): eyes and brows, a mouth, black hair gathered up
    under the cap, and on bearded figures (attribute 'beard') a moustache and a long thin beard."""
    m = new_mat(name)
    b = NB(m.node_tree)
    x, y, z = b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))
    ax = b.math('ABSOLUTE', x)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    head = b.math('MULTIPLY', b.math('LESS_THAN', ax, 0.13), b.math('LESS_THAN', b.math('ABSOLUTE', y), 0.14))
    front = b.maprange(y, -0.05, -0.085, 0.0, 1.0)

    def ell(cx, cz, rx, rz, xx=ax):
        dx = b.math('DIVIDE', b.math('SUBTRACT', xx, cx), rx)
        dz = b.math('DIVIDE', b.math('SUBTRACT', z, cz), rz)
        return b.maprange(b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dz, dz)), 0.7, 1.0, 1.0, 0.0)
    eyes = b.math('MULTIPLY', ell(0.036, 1.612, 0.016, 0.0065), front)
    brows = b.math('MULTIPLY', ell(0.038, 1.631, 0.022, 0.0042), front)
    mouth = b.math('MULTIPLY', ell(0.0, 1.558, 0.02, 0.0035, x), front)
    hair = b.math('MAXIMUM', b.math('MULTIPLY', b.math('GREATER_THAN', y, 0.0), b.math('GREATER_THAN', z, 1.54)),
                  b.math('GREATER_THAN', z, 1.64))
    hair = b.math('MULTIPLY', hair, head)
    beard_on = b.math('MULTIPLY', b.attr('beard', 'GEOMETRY', 'Fac'), b.math('GREATER_THAN', rnd, 0.3))
    must = b.math('MULTIPLY', ell(0.0, 1.574, 0.038, 0.0045, x), front)
    chin = b.math('MULTIPLY', b.math('MULTIPLY', b.math('LESS_THAN', z, 1.552), b.math('LESS_THAN', ax, b.math('SUBTRACT', 0.06, b.math('MULTIPLY', b.math('SUBTRACT', 1.552, z), 0.5)))), front)
    beard = b.math('MULTIPLY', b.math('MAXIMUM', must, chin), beard_on)
    dark = b.math('MINIMUM', b.math('MAXIMUM', b.math('MAXIMUM', eyes, brows), b.math('MAXIMUM', hair, beard)), 1.0)
    skin = b.mixc(rnd, (0.40, 0.235, 0.15), (0.33, 0.19, 0.115))
    col = b.mixc(mouth, skin, (0.2, 0.07, 0.05))
    col = b.mixc(dark, col, (0.012, 0.01, 0.009))
    b.out(b.principled(base=col, rough=b.mixf(dark, 0.55, 0.45), sss=0.05))
    return m


def _rest(ob, beard=0.0, dz=0.0):
    """Store the figure's undeformed coordinates (the face is painted in this frame) and whether it is bearded."""
    me = ob.data
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    co[:, 2] += dz
    a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set('vector', co.ravel())
    bd = me.attributes.new('beard', 'FLOAT', 'POINT')
    bd.data.foreach_set('value', np.full(len(me.vertices), beard, np.float32))


def m_buzi(name):
    """補子: a square of dark silk embroidered with the rank bird or beast in couched gold thread."""
    m = new_mat(name)
    b = NB(m.node_tree)
    o = b.coord('Object')
    n = b.noise(b.vmath('MULTIPLY', o, (60.0, 60.0, 60.0)), 1.0, 3, 0.6)
    w = b.noise(b.vmath('MULTIPLY', o, (14.0, 14.0, 14.0)), 1.0, 2, 0.5)
    thread = b.math('MULTIPLY', b.maprange(w, 0.45, 0.62, 0.0, 1.0), b.maprange(n, 0.3, 0.6, 0.5, 1.0))
    col = b.mixc(thread, (0.035, 0.03, 0.04), (0.42, 0.3, 0.1))
    b.out(b.principled(base=col, metal=b.math('MULTIPLY', thread, 0.7), rough=b.mixf(thread, 0.7, 0.42)))
    return m


def m_cloak(name):
    """斗篷: heavy winter cloaks of dark wool and padded silk - black, deep brown, slate, dark
    plum - each its own, the collar trimmed with fur."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    col = b.ramp(rnd, [(0.0, (0.02, 0.018, 0.017)), (0.3, (0.02, 0.018, 0.017)), (0.31, (0.06, 0.035, 0.022)), (0.55, (0.06, 0.035, 0.022)),
                       (0.56, (0.03, 0.036, 0.045)), (0.8, (0.03, 0.036, 0.045)), (0.81, (0.07, 0.025, 0.04)), (1.0, (0.07, 0.025, 0.04))])
    o = b.coord('Object')
    fur = b.maprange(b.sep(o)[2], 1.36, 1.4, 0.0, 1.0)
    col = b.mixc(fur, col, b.mixc(b.noise(o, 60.0, 2, 0.6), (0.16, 0.12, 0.08), (0.3, 0.24, 0.17)))
    col, nrm = _cloth(b, col)
    col, rough = _dust(b, col, b.mixf(fur, 0.8, 0.95), thr=0.7, cover=0.4)
    b.out(b.principled(base=col, rough=rough, sheen=b.mixf(fur, 0.15, 0.8), normal=nrm))
    return m


def m_hat_black(name):
    """乌纱 black gauze lacquer: dark with a soft sheen that catches lantern light, the crown
    dusted with the evening's snow."""
    m = new_mat(name)
    b = NB(m.node_tree)
    dusted, rough = _dust(b, (0.012, 0.012, 0.014), 0.32, thr=0.55, cover=0.6, scale=30.0)
    # (hats only: on the boots, which share this black, the flecks looked like a cow's hide)
    hat = b.math('GREATER_THAN', b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))[2], 1.0)
    col = b.mixc(hat, (0.012, 0.012, 0.014), dusted)
    b.out(b.principled(base=col, rough=rough))
    return m


def m_armor(name):
    """Lamellar armour of the 大漢將軍: overlapping rows of small gilt-lacquered iron plates laced
    in red, the gilding rubbed dull on the crown of each plate and dark in the laps."""
    m = new_mat(name)
    b = NB(m.node_tree)
    x, y, z = b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))
    rowf = b.math('DIVIDE', z, 0.042)
    row = b.math('FLOOR', rowf)
    v = b.math('FRACT', rowf)
    # plates about 3 cm wide round the body, each row shifted by half a plate
    ang = b.math('MULTIPLY', b.math('ARCTAN2', x, y), 8.0)
    u = b.math('FRACT', b.math('ADD', b.math('ADD', ang, b.math('MULTIPLY', b.math('MODULO', row, 2.0), 0.5)), 40.0))
    du = b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5))
    # each plate hangs with a rounded lower edge over the head of the row below
    edge = b.math('ADD', v, b.math('MULTIPLY', b.math('MULTIPLY', du, du), -1.6))
    lap = b.maprange(edge, 0.0, 0.16, 1.0, 0.0)
    gap = b.math('MAXIMUM', lap, b.maprange(du, 0.44, 0.5, 0.0, 1.0))
    n = b.noise(b.coord('Object'), 26.0, 3, 0.6)
    gilt = b.mixc(n, (0.42, 0.27, 0.09), (0.2, 0.12, 0.045))
    col = b.mixc(gap, gilt, (0.045, 0.016, 0.01))
    hgt = b.math('SUBTRACT', b.math('MULTIPLY', b.math('SUBTRACT', 1.0, v), 0.7), gap)
    b.out(b.principled(base=col, metal=b.mixf(gap, 0.9, 0.1), rough=b.mixf(gap, b.maprange(n, 0.3, 0.7, 0.38, 0.6), 0.75),
                       normal=b.bump(hgt, 0.7, 0.006)))
    return m


def m_linen(name):
    """White silk of the inner collar (護領) and the whited soles of the court boots (粉底靴)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.6, 0.57, 0.51), rough=0.8))
    return m


for _f in (m_robe, m_robe_dark, m_skin, m_hat_black, m_armor, m_buzi, m_cloak, m_linen):
    setattr(mats, _f.__name__, _f)


def _mats(robe='robe', gold='gold'):
    return [mats.mat(robe), mats.mat('skin'), mats.mat('hat_black'), mats.mat(gold), mats.mat('wood_dark'), mats.mat('lantern_silk'),
            mats.mat('buzi'), mats.mat('cloak'), mats.mat('linen')]


SQ = Matrix.Diagonal((1.0, 0.74, 1.0, 1.0))      # flatten lathe bodies front-to-back


def _rings(mb, P, mat=0, cap0=False, cap1=False, smooth=True):
    """Skin a stack of closed rings P (rings, points, 3), closing either end with a fan."""
    P = np.asarray(P, np.float32)
    nv, nu = P.shape[:2]
    j = np.arange(nv - 1)[:, None] * nu
    i = np.arange(nu)[None, :]
    i1 = (i + 1) % nu
    mb.add(P.reshape(-1, 3), np.stack([j + i, j + i1, j + nu + i1, j + nu + i], -1).reshape(-1, 4), mat=mat, smooth=smooth)
    for on, k, rev in ((cap0, 0, True), (cap1, nv - 1, False)):
        if on:
            V = np.vstack([P[k], P[k].mean(0)[None]])
            mb.add(V, [((a + 1) % nu, a, nu) if rev else (a, (a + 1) % nu, nu) for a in range(nu)], mat=mat, smooth=smooth)


def _curve(P, n):
    """n points on a Catmull-Rom curve through P."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, len(P) - 1 - 1e-9, n)
    i = t.astype(int)
    f = (t - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def _drape(mb, zp, rp, qp, seed=0, amp=0.05, z_top=0.97, folds=(9, 13), stride=0.0, lead=1, wings=0.0, lift=0.045, slit=0.0,
           s=1.0, nu=72, nv=26, mat=S_ROBE):
    """Cloth hanging about a body, not a turned cone.  (zp, rp, qp): height, half-width and depth /
    width of the garment, hem to neck.  Below z_top the cloth falls in broad pleats - their number,
    spacing, weight and slant different for every seed - that deepen toward a hem which rises and
    dips and lifts over the boots.  wings: the stiff side panels (擺) standing out at the hips.
    stride: how far the leading knee pushes the front forward and the trailing leg draws the back
    out behind (front is -y; lead = the side, +1 or -1, of the leading leg).  slit: a front opening."""
    r = rng(900 + seed)
    th = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    z0, z1 = zp[0], zp[-1]
    # rings closer together near the hem and the shoulders, where the shape turns fastest
    u = np.linspace(0, 1, nv)
    z = z0 + (z1 - z0) * (u - 0.09 * np.sin(2 * math.pi * u))
    R = np.interp(z, zp, rp)[:, None]
    q = np.interp(z, zp, qp)[:, None]
    low = np.clip((z_top - z) / (z_top - z0), 0, 1)[:, None]

    def near(c, w):
        d = (th[None, :] - c + math.pi) % (2 * math.pi) - math.pi
        return np.exp(-(d / w) ** 2)
    K = int(r.integers(folds[0], folds[1] + 1))
    pleat = np.zeros((nv, nu))
    for k in range(K):
        c = 2 * math.pi * (k + r.uniform(-0.32, 0.32)) / K + r.normal(0, 0.16) * low
        pleat = np.maximum(pleat, r.uniform(0.55, 1.15) * near(c, r.uniform(0.13, 0.26)))
    fine = sum(a_ * np.cos(k_ * th + ph_) for k_, a_, ph_ in zip((17, 23, 31), (0.12, 0.09, 0.05), r.uniform(0, 6.3, 3)))[None, :]
    # (above the belt only the slack of the cloth blousing over it)
    rad = R + amp * (pleat - 0.42 + fine) * np.maximum(low ** 0.8, 0.12 * np.clip((z1 - 0.12 - z) / 0.2, 0, 1)[:, None])
    if wings:
        rad = rad + wings * (near(0.0, 0.24) + near(math.pi, 0.24)) * np.clip(low * 3.0, 0, 1) * (0.5 + 0.5 * low)
    if slit:
        rad = rad - slit * near(-math.pi / 2, 0.09) * np.clip(low * 4.0 + 0.3, 0, 1)
    if stride:
        fwd, back = near(math.atan2(-1.0, 0.32 * lead), 0.62), near(math.atan2(1.0, -0.32 * lead), 0.7)
        rad = rad + stride * low ** 1.15 * (0.95 * fwd + 0.85 * back) / np.maximum(q, 0.5)
    wav = sum(a_ * np.cos(k_ * th + ph_) for k_, a_, ph_ in zip((2, 3, 5), (0.012, 0.012, 0.008), r.uniform(0, 6.3, 3)))[None, :]
    hem = (wav + lift * near(-math.pi / 2, 0.6) + (0.05 * near(math.pi / 2, 0.6) if stride else 0.0)) * np.clip((0.55 - z) / 0.55, 0, 1)[:, None]
    P = np.stack([rad * np.cos(th)[None, :], rad * q * np.sin(th)[None, :], z[:, None] + hem], -1)
    # the hem turned under, so the cloth has an edge and the figure no hollow
    inner = P[:1] * np.array([0.9, 0.9, 1.0]) + np.array([0.0, 0.0, 0.035])
    _rings(mb, np.concatenate([inner, P]) * s, mat=mat, cap0=True)


def _boot(mb, x, y, z, pitch=0.0, s=1.0):
    """Black court boot on its thick whited sole."""
    M = Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation((x, y, z)) @ Matrix.Rotation(pitch, 4, 'X')
    ball = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 7)]
    lathe(mb, ball, n=12, mat=S_HAT, M=M @ Matrix.Translation((0, -0.03, 0.062)) @ Matrix.Diagonal((0.054, 0.132, 0.048, 1.0)))
    lathe(mb, ball, n=12, mat=S_LIN, M=M @ Matrix.Translation((0, -0.03, 0.02)) @ Matrix.Diagonal((0.056, 0.138, 0.02, 1.0)))
    lathe(mb, [(0.052, 0.05), (0.058, 0.2), (0.064, 0.4)], n=10, mat=S_HAT, M=M @ Matrix.Translation((0, 0.05, 0.0)))


def _body(mb, h=1.0, waist=0.2, hem=0.27, seed=0, stride=0.0, lead=1):
    """Long round-collared robe hanging from the shoulders over boots, with a head on it."""
    zp = [0.03, 0.14, 0.45, 0.8, 0.96, 1.05, 1.18, 1.3, 1.37, 1.42, 1.45, 1.47]
    rp = [hem + 0.012, hem + 0.004, hem - 0.025, waist + 0.022, waist + 0.002, waist + 0.01, waist + 0.02, waist + 0.042, waist + 0.03,
          waist - 0.035, 0.1, 0.074]
    qp = [0.88, 0.87, 0.82, 0.78, 0.75, 0.75, 0.74, 0.7, 0.68, 0.76, 0.92, 1.0]
    _drape(mb, zp, rp, qp, seed=seed, stride=stride, lead=lead, wings=0.035, s=h)
    if stride:
        _boot(mb, 0.085 * lead, -0.13 - stride, 0.015, -0.16, h)
        _boot(mb, -0.085 * lead, -0.02 + stride, 0.05, 0.5, h)
    else:
        a = 0.03 * (1 if seed % 2 else -1)
        _boot(mb, 0.095, -0.11 - a, 0.0, 0.0, h)
        _boot(mb, -0.095, -0.11 + a, 0.0, 0.0, h)
    cyl(mb, (0, 0, 1.44 * h), 0.05 * h, 0.09 * h, n=12, mat=S_SKIN)
    lathe(mb, [(0.062, 1.462), (0.0715, 1.468), (0.068, 1.482), (0.054, 1.484)], n=20, mat=S_LIN)               # 護領
    head = Matrix.Diagonal((0.87, 1.0, 1.0, 1.0))
    lathe(mb, [(0.0, 1.484), (0.04, 1.487), (0.066, 1.502), (0.083, 1.532), (0.096, 1.575), (0.1, 1.615), (0.096, 1.655), (0.075, 1.7), (0.0, 1.72)],
          n=22, mat=S_SKIN, M=head)
    _blob(mb, (0, -0.098, 1.588), (0.012, 0.018, 0.024), S_SKIN, n=8)                                            # nose
    for sx in (-1, 1):
        _blob(mb, (sx * 0.087, 0.008, 1.595), (0.011, 0.02, 0.03), S_SKIN, n=8)                                 # ears


def _sleeve(mb, path, drop, wid, seed=0, ns=13, nu=18, mat=S_ROBE):
    """A wide Ming sleeve cut in one: along the arm `path` (shoulder to wrist) its section hangs
    `drop` below the arm and is `wid` half-wide, both given at 0, .3, .62, .85 and 1 of the way."""
    r = rng(700 + seed)
    P = _curve(path, ns)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.array([0.0, 0.45, -1.0]) / math.hypot(0.45, 1.0)       # loose cloth hangs down and a little behind
    D = ref[None, :] - (T @ ref)[:, None] * T
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-6)
    S = np.cross(D, T)
    u = np.linspace(0, 1, ns)
    st = (0.0, 0.3, 0.62, 0.85, 1.0)
    dr, wd = np.interp(u, st, drop)[:, None], np.interp(u, st, wid)[:, None]
    ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)[None, :]
    c, s_ = np.cos(ph), np.sin(ph)
    # the hanging bag thins toward its lower edge and ripples along its length
    side = wd * np.sign(c) * np.abs(c) ** 0.8 * (1 - 0.35 * np.clip(s_, 0, 1) * np.clip(dr / 0.2, 0, 1))
    side = side + 0.018 * np.sin(u[:, None] * 13.0 + s_ * 2.0 + r.uniform(0, 6.3)) * np.clip(s_, 0, 1) * np.clip(dr / 0.2, 0, 1)
    down = np.where(s_ > 0, dr * s_, np.minimum(wd, 0.07) * s_)
    _rings(mb, P[:, None, :] + S[:, None, :] * side[..., None] + D[:, None, :] * down[..., None], mat=mat, cap0=True, cap1=True)


PIPA = (0.055, 0.13, 0.33, 0.27, 0.1), (0.055, 0.088, 0.075, 0.065, 0.055)      # 琵琶袖: full at the forearm, gathered at the wrist


def _sleeves(mb, clasp=True, wx=1.0, seed=0):
    """Both arms in 琵琶袖.  clasp: hands joined in front of the chest; otherwise hanging at the
    sides.  wx widens the shoulders for a stouter body."""
    for sx in (-wx, wx):
        if clasp:
            path = [(sx * 0.165, 0.01, 1.335), (sx * 0.27, -0.015, 1.16), (sx * 0.23, -0.18, 1.055), (sx * 0.035, -0.255, 1.08)]
            _sleeve(mb, path, *PIPA, seed=seed + (1 if sx > 0 else 0))
        else:
            path = [(sx * 0.165, 0.01, 1.335), (sx * 0.262, 0.01, 1.14), (sx * 0.28, -0.04, 0.95), (sx * 0.27, -0.1, 0.8)]
            _sleeve(mb, path, (0.055, 0.12, 0.2, 0.2, 0.13), PIPA[1], seed=seed + (1 if sx > 0 else 0))
            _blob(mb, (sx * 0.272, -0.115, 0.765), (0.03, 0.035, 0.05), S_SKIN, n=8)


def _blob(mb, c, r, mat, n=8):
    prof = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 6)]
    lathe(mb, prof, n=n, mat=mat, M=Matrix.Translation(c) @ Matrix.Diagonal((r[0], r[1], r[2], 1.0)))


def _wusha(mb):
    """乌纱帽: low front crown, raised round back crown, and two short oval wings (展角) set on
    the back of the cap, tilted a little upward (Ming 常服 form, not the long Song 直脚)."""
    lathe(mb, [(0.0, 1.66), (0.105, 1.66), (0.11, 1.71), (0.1, 1.74), (0.0, 1.745)], n=10, mat=S_HAT)
    lathe(mb, [(0.0, 1.70), (0.085, 1.70), (0.09, 1.79), (0.07, 1.82), (0.0, 1.83)], n=10, mat=S_HAT,
          M=Matrix.Translation((0, 0.05, 0)))
    for sx in (-1, 1):
        M = Matrix.Translation((sx * 0.225, 0.1, 1.775)) @ Matrix.Rotation(sx * 0.16, 4, 'Y') @ Matrix.Diagonal((0.15, 0.01, 0.042, 1.0))
        lathe(mb, [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 6)], n=10, mat=S_HAT,
              M=M @ Matrix.Rotation(math.pi / 2, 4, 'X'))


_PROTOS = {}

# Footfall for the trample map (fc.snowmap): ('spot', x, y, radius, weight) where people stand,
# ('line', x0, y0, x1, y1, half_width, weight) where they walked.
FOOTFALL = []
WALKED = []           # those of them whose prints are laid man by man (see PRINTS), not scattered by fc.tracks
PRINTS = []           # (n, 4) arrays: x, y, yaw, frame on which the print is made


def _spots(P, rad=0.75, w=1.0):
    for p in np.asarray(P, float).reshape(-1, 3):
        FOOTFALL.append(('spot', float(p[0]), float(p[1]), rad, w))


def _badge(mb, waist, zc=1.215, w=0.23, h=0.23, out=0.014):
    """補子: the embroidered rank square, lying on the curve of the robe's breast (see _body)."""
    from .core import grid
    x = np.linspace(-w / 2, w / 2, 7)
    z = np.linspace(zc - h / 2, zc + h / 2, 5)
    R = np.interp(z, [0.96, 1.05, 1.18, 1.3, 1.37], [waist + 0.002, waist + 0.01, waist + 0.02, waist + 0.042, waist + 0.03]) + out
    q = np.interp(z, [0.96, 1.18, 1.3, 1.37], [0.75, 0.74, 0.7, 0.68])
    P = np.zeros((7, 5, 3))
    P[..., 0] = x[:, None]
    P[..., 1] = -q[None, :] * np.sqrt(np.maximum(R[None, :] ** 2 - x[:, None] ** 2, 0.0))
    P[..., 2] = z[None, :]
    grid(mb, P, mat=S_BUZI, smooth=True)


def proto_official(variant=0, cut=0):
    """Official in 常服.  variant 0: holding the 笏 tablet before the chest; 1: hands joined in
    the sleeves, head a little bowed; 2: arms hanging at the sides."""
    key = ('official', variant, cut)
    if key in _PROTOS:
        return _PROTOS[key]
    mb = MB()
    sd = variant * 2 + cut
    if variant == 6:                                                     # stout
        _body(mb, waist=0.25, hem=0.31, seed=sd)
        _sleeves(mb, True, wx=1.2, seed=sd)
    else:
        _body(mb, waist=(0.2, 0.212)[cut], hem=(0.27, 0.285)[cut], seed=sd)
    if variant == 4:                                                     # pointing up at the 鳌山
        _arm(mb, [(0.22, 0.0, 1.37), (0.31, -0.17, 1.5), (0.31, -0.4, 1.72)], bag=True)
        _arm(mb, [(-0.22, 0.0, 1.37), (-0.28, -0.03, 1.12), (-0.28, -0.08, 0.9)], bag=True)
    elif variant != 6:
        _sleeves(mb, variant not in (2,), seed=sd)
    _wusha(mb)
    _badge(mb, (0.25 if variant == 6 else (0.2, 0.212)[cut]))
    if variant == 0:
        box(mb, (0, -0.30, 1.25), (0.065, 0.014, 0.34), mat=S_WOOD,
            M=Matrix.Translation((0, -0.30, 1.1)) @ Matrix.Rotation(0.35, 4, 'X') @ Matrix.Translation((0, 0.30, -1.1)))  # 笏
    lathe(mb, [(0.0, -0.02), (0.25, -0.02), (0.255, 0.0), (0.25, 0.022), (0.0, 0.022)], n=14, mat=S_GOLD,
          M=Matrix.Translation((0, -0.035, 0.97)) @ Matrix.Rotation(0.13, 4, 'X') @ SQ)          # 革帶: a stiff hoop worn loose, low in front
    if variant in (7, 8):
        # 斗篷: a heavy winter cloak from the shoulders to the shins, fur at the collar
        _drape(mb, [0.34, 0.6, 1.0, 1.2, 1.32, 1.39, 1.43], [0.37, 0.355, 0.33, 0.32, 0.29, 0.22, 0.12], [0.86, 0.86, 0.88, 0.86, 0.8, 0.8, 0.9],
               seed=40 + sd, amp=0.045, z_top=1.3, folds=(7, 10), lift=0.0, slit=0.07, nv=20, mat=S_CLOAK)
        lathe(mb, [(0.0, 1.38), (0.13, 1.38), (0.17, 1.42), (0.15, 1.47), (0.1, 1.48), (0.0, 1.48)], n=12, mat=S_CLOAK,
              M=Matrix.Diagonal((1.0, 0.85, 1.0, 1.0)))
    ob = mb.obj(f'proto_official_{variant}_{cut}', _mats('robe'), proto_coll())
    _rest(ob, beard=1.0)
    r = rng(300 + sd)
    _bend(ob, stoop=r.uniform(0.0, 0.09) + (0.05 if variant == 6 else 0.0), hip=r.choice([-1, 1]) * r.uniform(0.012, 0.035), lean=r.uniform(-0.05, 0.05))
    if variant in (1, 3, 4, 5, 8):         # bow (1), raise (3, 4) or turn (5, 8) the head and hat about the neck
        me = ob.data
        co = np.zeros(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        top = (co[:, 2] > 1.46) & (np.abs(co[:, 0]) < 0.3) & (co[:, 1] > -0.3)
        if variant == 4:                   # leave the raised arm where it is
            arm = np.array([(0.22, 0.0, 1.37), (0.31, -0.17, 1.5), (0.31, -0.4, 1.72), (0.31, -0.48, 1.8)])
            dmin = np.full(len(co), 1e9)
            for p0, p1 in zip(arm[:-1], arm[1:]):
                v = p1 - p0
                t = np.clip(((co - p0) @ v) / (v @ v), 0, 1)
                dmin = np.minimum(dmin, np.linalg.norm(co - (p0 + t[:, None] * v), axis=1))
            top &= dmin > 0.13
        if variant in (5, 8):
            a = 0.6 if variant == 5 else -0.5
            x, y = co[top, 0], co[top, 1]
            co[top, 0] = x * math.cos(a) - y * math.sin(a)
            co[top, 1] = x * math.sin(a) + y * math.cos(a)
        else:
            a = {1: 0.22, 3: -0.32, 4: -0.38}[variant]
            y, z = co[top, 1], co[top, 2] - 1.44
            co[top, 1] = y * math.cos(a) - z * math.sin(a)
            co[top, 2] = y * math.sin(a) + z * math.cos(a) + 1.44
        me.vertices.foreach_set('co', co.ravel())
        me.update()
    _PROTOS[key] = ob
    return ob


def _bend(ob, stoop=0.0, hip=0.0, lean=0.0):
    """Take the parade-ground stiffness out of a standing figure: the weight on one hip, the
    shoulders dropped to that side, the back a little rounded and the head carried forward."""
    me = ob.data
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    z = co[:, 2].copy()
    k = np.clip((z - 0.85) / 0.65, 0, 1.3)
    co[:, 0] += hip * np.sin(math.pi * np.clip(z / 1.45, 0, 1)) + lean * 0.35 * k
    co[:, 2] -= co[:, 0] * lean * np.clip((z - 1.0) / 0.35, 0, 1) + 0.3 * stoop * k
    co[:, 1] -= stoop * k ** 1.7
    me.vertices.foreach_set('co', co.ravel())
    me.update()


def proto_eunuch():
    """Palace eunuch (内使) in a plain dark robe and the rounded 内使帽 cap, hands in sleeves."""
    if 'eunuch' in _PROTOS:
        return _PROTOS['eunuch']
    mb = MB()
    _body(mb, 0.97, seed=60)
    _sleeves(mb, True, seed=60)
    _eunuch_cap(mb)
    lathe(mb, [(0.0, 0.95), (0.215, 0.95), (0.215, 0.985), (0.0, 0.985)], n=12, mat=S_WOOD, M=SQ)
    ob = mb.obj('proto_eunuch', _mats('robe'), proto_coll())
    _rest(ob)
    _PROTOS['eunuch'] = ob
    return ob


def proto_guard():
    """大漢將軍 of the palace guard, as they stood at the gates: gilt helmet with a red plume,
    gilt lamellar armour with broad shoulder guards over a red robe, a knee-length armoured
    skirt over boots, the right hand grounding a tall halberd (戟)."""
    if 'guard' in _PROTOS:
        return _PROTOS['guard']
    mb = MB()
    for sx, fy in ((-1, 0.05), (1, -0.07)):                               # legs apart, one foot forward
        cyl(mb, (sx * 0.135, fy, 0.09), 0.066, 0.5, n=12, mat=S_HAT, r2=0.085)
        _boot(mb, sx * 0.14, fy - 0.05, 0.0)
    _drape(mb, [0.36, 0.5, 0.75, 0.95, 1.0], [0.315, 0.3, 0.27, 0.235, 0.23], [0.88, 0.86, 0.8, 0.75, 0.74], seed=80, amp=0.05, z_top=1.0,
           lift=0.02, nv=14)                                                                                               # red robe skirt
    _drape(mb, [0.52, 0.72, 0.9, 1.02], [0.325, 0.3, 0.27, 0.247], [0.86, 0.82, 0.77, 0.74], seed=81, amp=0.022, z_top=1.0, folds=(5, 6),
           lift=0.0, slit=0.05, nv=12, mat=S_GOLD)                                                                         # 甲裙
    lathe(mb, [(0.0, 0.98), (0.245, 0.98), (0.235, 1.12), (0.26, 1.28), (0.27, 1.38), (0.2, 1.46), (0.07, 1.48), (0.0, 1.49)],
          n=14, mat=S_GOLD, M=SQ)                                                                                         # cuirass
    lathe(mb, [(0.0, 0.99), (0.25, 0.99), (0.25, 1.04), (0.0, 1.04)], n=14, mat=S_ROBE, M=SQ)                                # red sash
    for sx in (-1, 1):
        _blob(mb, (sx * 0.27, 0.0, 1.36), (0.13, 0.12, 0.085), S_GOLD, n=10)                                              # 披膊
    _arm(mb, [(0.27, 0.0, 1.34), (0.33, -0.04, 1.12), (0.34, -0.12, 0.96)], bag=False)
    _arm(mb, [(-0.27, 0.0, 1.34), (-0.32, 0.02, 1.1), (-0.3, -0.04, 0.88)], bag=False)
    cyl(mb, (0, 0, 1.46), 0.055, 0.1, n=8, mat=S_SKIN)
    lathe(mb, [(0.0, 1.454), (0.04, 1.457), (0.066, 1.472), (0.083, 1.502), (0.096, 1.545), (0.1, 1.585), (0.096, 1.625), (0.0, 1.66)],
          n=22, mat=S_SKIN, M=Matrix.Diagonal((0.87, 1.0, 1.0, 1.0)))                                                       # face
    _blob(mb, (0, -0.098, 1.558), (0.012, 0.018, 0.024), S_SKIN, n=8)
    lathe(mb, [(0.0, 1.606), (0.146, 1.606), (0.135, 1.68), (0.12, 1.75), (0.08, 1.81), (0.025, 1.86), (0.012, 1.98), (0.0, 2.0)],
          n=12, mat=S_GOLD)                                                                                               # helmet
    from .core import grid
    a_ = np.linspace(-math.pi / 2 + 0.72, 1.5 * math.pi - 0.72, 22)                                                       # 頓項: neck guard, open at the face
    ng = np.array([[(r_ * math.cos(a), r_ * math.sin(a), z_) for r_, z_ in ((0.215, 1.425), (0.175, 1.47), (0.15, 1.54), (0.137, 1.63))] for a in a_])
    grid(mb, ng, mat=S_GOLD, smooth=True, flip=True)
    grid(mb, ng * np.array([0.95, 0.95, 1.0]), mat=S_ROBE, smooth=True)
    lathe(mb, [(0.0, 1.94), (0.05, 1.97), (0.065, 2.06), (0.04, 2.14), (0.0, 2.17)], n=8, mat=S_ROBE)                     # red plume
    cyl(mb, (0.36, -0.14, 0.0), 0.02, 2.62, n=8, mat=S_WOOD)                                                              # halberd shaft
    lathe(mb, [(0.0, 0.0), (0.028, 0.02), (0.03, 0.1), (0.022, 0.16), (0.0, 0.4)], n=6, c=(0.36, -0.14, 2.6), mat=S_GOLD)  # spear point
    # 戟 blade: a crescent on one side of the head, a short spur on the other
    cres = [(0.0, 0.0), (0.12, -0.05), (0.2, -0.0), (0.24, 0.1), (0.19, 0.06), (0.12, 0.03), (0.04, 0.08)]
    for sgn in (-1, 1):
        V = [(0.36 + sgn * 0.004, -0.14 - a, 2.66 + b) for a, b in cres]
        mb.add(V, [tuple(range(len(cres)))[::sgn]], mat=S_GOLD)
    box(mb, (0.36, -0.07, 2.69), (0.008, 0.1, 0.035), mat=S_GOLD)
    # red horse-hair tassel (纓) bunched under the head
    lathe(mb, [(0.0, 0.0), (0.035, 0.02), (0.05, 0.07), (0.045, 0.12), (0.022, 0.16), (0.0, 0.17)], n=10, c=(0.36, -0.14, 2.42), mat=S_ROBE)
    ob = mb.obj('proto_guard', _mats('robe', 'armor'), proto_coll())
    _rest(ob, beard=1.0, dz=0.03)
    _PROTOS['guard'] = ob
    return ob


LANTERN_HIGH = (0.0, -0.95, 2.6)        # lantern centre, bearer-local: on a tall pole, well above the head
LANTERN_LOW = (0.2, -0.62, 0.8)         # hand lantern carried low before the body
LANTERN_OFFSET = LANTERN_HIGH
STRIDE = 0.23                            # half the length of a step under the robe, m


def _eunuch_cap(mb):
    """內使帽 in the 三山 form worn by palace eunuchs in 《憲宗元宵行樂圖》: a tall, rounded black
    crown, and behind it a raised back plate whose two upper corners turn out like ears."""
    lathe(mb, [(0.0, 1.62), (0.108, 1.62), (0.112, 1.7), (0.104, 1.78), (0.085, 1.83), (0.05, 1.855), (0.0, 1.86)], n=12, mat=S_HAT)
    plate = MB()
    V = [(-0.12, 0, 0.0), (0.12, 0, 0.0), (0.13, 0, 0.2), (0.17, 0, 0.27), (0.09, 0, 0.235), (0.0, 0, 0.25), (-0.09, 0, 0.235),
         (-0.17, 0, 0.27), (-0.13, 0, 0.2)]
    V = [(x, y + 0.012 * k, z) for k in (-1, 1) for (x, y, z) in V]
    n = 9
    F = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    plate.add(V, F, mat=S_HAT)
    mb.extend(plate, M=Matrix.Translation((0, 0.1, 1.64)) @ Matrix.Rotation(-0.18, 4, 'X'))


def _bearer_body(mb, seed=0, stride=0.0, lead=1):
    """Eunuch (内使) in a red 曳撒: full robe, broad shoulders, cap with brim and back flap."""
    _body(mb, 1.0, waist=0.205, hem=0.3, seed=seed, stride=stride, lead=lead)
    lathe(mb, [(0.0, 0.95), (0.225, 0.95), (0.225, 0.99), (0.0, 0.99)], n=12, mat=S_WOOD, M=SQ)     # sash
    _eunuch_cap(mb)


def _arm(mb, pts, bag=True):
    """Sleeved arm along pts (shoulder -> hand) with the hand and, optionally, the hanging sleeve bag."""
    prof = [(0.075 * math.cos(a), 0.075 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    pts = np.asarray(pts, float)
    if bag:
        _sleeve(mb, pts, (0.085, 0.12, 0.26, 0.24, 0.1), PIPA[1], seed=len(mb.V))
    else:
        sweep(mb, prof, _curve(pts, 7), up=(0, 0, 1), mat=S_ROBE, caps=True, smooth=True)
    _blob(mb, tuple(pts[-1] + (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2]) * 0.06), (0.04, 0.04, 0.045), S_SKIN, n=6)


def _lantern(mb, c, rad=0.2, hgt=0.46):
    """Ribbed gauze lantern with lacquered rims and a tassel, centred at c."""
    c = np.asarray(c, float)
    h2 = hgt / 2
    # a melon (西瓜) lantern: gauze stretched over twelve bowed ribs, so it reads as a lantern
    # and not a glowing ball even when small - lobed silhouette, dark ribs, broad lacquered caps
    nr, nl = 12, 48
    prof = [(0.0, -h2), (rad * 0.62, -h2 * 0.93), (rad * 0.92, -h2 * 0.55), (rad, 0.0), (rad * 0.92, h2 * 0.55),
            (rad * 0.62, h2 * 0.93), (0.0, h2)]
    a = np.linspace(0, 2 * math.pi, nl, endpoint=False)
    lobe = 1.0 - 0.07 * np.abs(np.sin(a * nr / 2)) ** 0.6           # the gauze sags inward between ribs
    V, F, UV = [], [], []
    for j, (r_, z_) in enumerate(prof):
        for i in range(nl):
            rr_ = r_ * lobe[i]
            V.append((c[0] + rr_ * math.cos(a[i]), c[1] + rr_ * math.sin(a[i]), c[2] + z_))
    for j in range(len(prof) - 1):
        for i in range(nl):
            i1 = (i + 1) % nl
            F.append((j * nl + i, j * nl + i1, (j + 1) * nl + i1, (j + 1) * nl + i))
            # u phased so the silk material's dark rib lines (period pi/37.7) fall on the twelve ribs
            u0, u1 = 0.04167 + i / nl, 0.04167 + (i + 1) / nl
            UV += [(u0, j), (u1, j), (u1, j + 1), (u0, j + 1)]
    mb.add(np.array(V, np.float32), F, UV=UV, mat=S_LAN, smooth=True)
    for i in range(nr):                                               # the bamboo ribs, proud of the gauze
        t = a[0] + 2 * math.pi * i / nr
        P = np.array([(c[0] + r_ * 1.01 * math.cos(t), c[1] + r_ * 1.01 * math.sin(t), c[2] + z_) for r_, z_ in prof[1:-1]])
        sweep(mb, [(0.006 * math.cos(q), 0.006 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 4)[:-1]], P, mat=S_WOOD)
    for dz, rr_ in ((-h2 * 0.97, rad * 0.66), (h2 * 0.9, rad * 0.66)):
        cyl(mb, (c[0], c[1], c[2] + dz), rr_, 0.055, n=12, mat=S_GOLD)
    cyl(mb, (c[0], c[1], c[2] + h2 * 0.9 + 0.055), rad * 0.3, 0.04, n=8, mat=S_WOOD)
    cyl(mb, (c[0], c[1], c[2] - h2 - 0.3), 0.032, 0.3, n=6, mat=S_ROBE, r2=0.012)


# lantern centre (bearer-local) for each pole variant: how high and how far ahead the bamboo
# reaches, and how much it bends under the lantern
# the pole is carried angled out to the bearer's right, so the lantern hangs clear of his head in
# every view (from behind, a lantern straight ahead sits on the cap like a second head)
POLES = {0: ((0.55, -0.85, 2.45), 0.10), 1: ((0.66, -1.1, 2.2), 0.16), 2: ((0.46, -0.72, 2.7), 0.06),
         3: ((0.72, -1.0, 2.32), 0.2)}


def lantern_pos(kind='high', v=0):
    return LANTERN_LOW if kind == 'low' else POLES[v][0]


def mesh_bearer(kind='high', v=0):
    """Eunuch lantern bearer (挑燈), as in 《憲宗元宵行樂圖》: both hands on a bamboo pole raised
    forward, bowed a little by the lantern that hangs on a short cord from its tip, high above
    and ahead of the head, so the figure reads clearly against its own light.  v picks the pole
    (height, reach, bend).  kind 'low' (a hand lantern before the body) is kept for reference."""
    key = ('bearer', kind, v)
    if key in _PROTOS:
        return _PROTOS[key]
    mb = MB()
    _bearer_body(mb, seed=20 + v, stride=1e-6)
    n_body = mb.n
    if kind == 'high':
        c, bend = POLES[v]
        c = np.array(c)
        lo, hi = np.array([0.08, -0.26, 1.05]), np.array([0.2, -0.4, 1.42])
        _arm(mb, [(0.22, 0.0, 1.37), (0.27, -0.12, 1.2), tuple(hi)], bag=True)
        _arm(mb, [(-0.22, 0.0, 1.37), (-0.2, -0.12, 1.12), tuple(lo)], bag=True)
        cord = 0.32 + 0.1 * v
        tip = np.array([c[0], c[1] - 0.04, c[2] + 0.2 + cord])
        # the bamboo: butt below the lower hand, through both hands, then arching over to the tip
        butt = lo + (lo - hi) * 0.5
        t = np.linspace(0, 1, 7)
        base = hi[None, :] * (1 - t[:, None]) + tip[None, :] * t[:, None]
        base[:, 2] += bend * np.sin(math.pi * t) * 0.7 - bend * t ** 2 * 0.25         # a slight bow under the lantern's weight
        pole = np.vstack([butt, lo, base])
        sweep(mb, [(0.022 * math.cos(a), 0.022 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6)[:-1]], pole, mat=S_WOOD, caps=True)
        cyl(mb, (c[0], c[1] - 0.02, c[2] + 0.2), 0.005, tip[2] - c[2] - 0.2, n=4, mat=S_WOOD)
        _lantern(mb, c)
    else:
        c = np.array(LANTERN_LOW)
        hand = np.array([0.2, -0.36, 1.0])
        _arm(mb, [(0.22, 0.0, 1.37), (0.27, -0.12, 1.16), tuple(hand)], bag=False)
        _arm(mb, [(-0.22, 0.0, 1.37), (-0.27, -0.03, 1.14), (-0.27, -0.08, 0.92)], bag=True)
        tip = np.array([c[0], c[1], c[2] + 0.42])
        sweep(mb, [(0.012 * math.cos(a), 0.012 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 5)[:-1]],
              np.array([hand + (0, 0.06, -0.05), (hand + tip) / 2 + (0, 0, 0.04), tip]), mat=S_WOOD, caps=True)
        cyl(mb, (c[0], c[1], c[2] + 0.15), 0.004, tip[2] - c[2] - 0.15, n=4, mat=S_WOOD)
        _lantern(mb, c, rad=0.15, hgt=0.34)
    ob = mb.obj(f'proto_bearer_{kind}_{v}', _mats(robe='robe_dark'), proto_coll())
    _rest(ob)
    # the walk: two poses of the same body, either leg leading, as shape keys (blended in _gait)
    ob.shape_key_add(name='Basis')
    for nm, lead in (('step_a', 1), ('step_b', -1)):
        pose = MB()
        _bearer_body(pose, seed=20 + v, stride=STRIDE, lead=lead)
        assert pose.n == n_body
        kb = ob.shape_key_add(name=nm, from_mix=False)
        co = np.zeros(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get('co', co)
        co[:n_body * 3] = np.concatenate(pose.V).ravel()
        kb.data.foreach_set('co', co)
    # where the candle stands in this mesh, for the silk's glow (m_lantern_silk reads 'lan_off')
    flame = np.array(c, float) + (0.0, 0.0, -0.05)
    off = ob.data.attributes.new('lan_off', 'FLOAT_VECTOR', 'POINT')
    off.data.foreach_set('vector', np.tile(flame - (0.0, 0.0, -0.66), len(ob.data.vertices)).astype(np.float32))
    dim = ob.data.attributes.new('lan_dim', 'FLOAT', 'POINT')       # a carried lantern's smaller candle
    dim.data.foreach_set('value', np.full(len(ob.data.vertices), 0.4, np.float32))
    _PROTOS[key] = ob
    return ob


GAIT_RATE = 1.9                       # steps a second


def _gait(ob, f0, f1, r, rate=GAIT_RATE):
    """Walking under a long robe (frames f0..f1, on top of the keyframed glide): the legs changing
    lead at the step rate and pushing the robe before them, a small bob at each step and a roll
    from foot to foot."""
    ph = r.uniform(0, 2 * math.pi)
    w = 2 * math.pi * rate / 24.0
    first = f0 if f0 > 1 else f0 - 12                      # already in stride when a shot opens on them

    def wave(fc, amp, mul, off, clip=False):
        m = fc.modifiers.new('FNGENERATOR')
        m.function_type = 'SIN'
        m.amplitude = amp
        m.phase_multiplier = mul
        m.phase_offset = off
        m.value_offset = 0.0
        m.use_additive = True
        m.use_restricted_range = True
        m.frame_start, m.frame_end = first, f1
        m.blend_in = m.blend_out = 6
        if clip:
            c = fc.modifiers.new('LIMITS')
            c.use_min_y, c.min_y = True, 0.0
    ob.keyframe_insert('rotation_euler', frame=f0)
    for fc in _fcurves(ob.animation_data.action):
        if fc.data_path == 'location' and fc.array_index == 2:
            # lowest when the legs are widest apart
            wave(fc, 0.02, w, ph + math.pi / 2)
        elif fc.data_path == 'rotation_euler' and fc.array_index == 1:
            wave(fc, 0.028, w / 2, ph / 2)
        elif fc.data_path == 'rotation_euler' and fc.array_index == 0:
            wave(fc, 0.012, w, ph + 1.2)
    keys = ob.data.shape_keys
    if keys and 'step_a' in keys.key_blocks:
        for nm in ('step_a', 'step_b'):
            keys.key_blocks[nm].value = 0.0
            keys.key_blocks[nm].keyframe_insert('value', frame=f0)
        for fc in _fcurves(keys.animation_data.action):
            if fc.data_path.startswith('key_blocks'):      # (5.x keeps the object's own curves in the same action)
                wave(fc, 1.0, w / 2, ph / 2 + (0.0 if 'step_a' in fc.data_path else math.pi), clip=True)


# ─────────────────────────────────────────────────────────── placement
def _tilted(yaw, tx, ty):
    """Quaternions (wxyz): a small lean (tx about x, ty about y) then the yaw about z."""
    def q(ax, ang):
        o = np.zeros((len(ang), 4))
        o[:, 0] = np.cos(ang / 2)
        o[:, ax] = np.sin(ang / 2)
        return o

    def mul(a, b):
        w1, x1, y1, z1 = a.T
        w2, x2, y2, z2 = b.T
        return np.c_[w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    yaw = np.asarray(yaw, float)
    return mul(q(3, yaw), mul(q(1, np.asarray(tx, float)), q(2, np.asarray(ty, float))))


def _face(P, target):
    """Yaw so the figure's front (-y) faces target."""
    d = np.asarray(target, float)[None, :2] - np.asarray(P, float)[:, :2]
    return np.arctan2(d[:, 1], d[:, 0]) + math.pi / 2


def crowd(C, name, P, target, seed, kind='official', yaw_sd=0.35, talk=0.35):
    """Instanced crowd facing `target`: mixed poses, girth and height, some turned to talk."""
    r = rng(seed)
    P = np.asarray(P, float)
    n = len(P)
    _spots(P, 1.5, 1.0)
    yaw = _face(P, target) + r.normal(0, yaw_sd, n)
    for i in np.where(r.random(n) < talk)[0]:          # talking to a neighbour
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        d[i] = 1e9
        yaw[i] = _face(P[i:i + 1], P[int(np.argmin(d))])[0] + r.normal(0, 0.2)
    g = r.uniform(0.9, 1.12, n)
    S = np.c_[g, g * r.uniform(0.92, 1.08, n), r.uniform(0.92, 1.08, n)]
    Q = _tilted(yaw, r.normal(0, 0.05, n), r.normal(0, 0.04, n))
    if kind == 'eunuch':
        pc = r.choice([0.55, 0.9, 0.95], n) + r.uniform(-0.03, 0.03, n)
        instance(name, proto_eunuch(), P, Q, S, C, attrs={'pcol': pc})
        return
    pc = r.choice([0.1, 0.1, 0.55, 0.55, 0.55, 0.85, 0.85], n) + r.uniform(-0.05, 0.05, n)
    var = r.choice(9, n, p=[0.17, 0.11, 0.08, 0.14, 0.06, 0.11, 0.11, 0.12, 0.1])
    cut = r.integers(0, 2, n)
    for v in range(9):
        for c_ in (0, 1):
            sel = (var == v) & (cut == c_)
            if sel.any():
                instance(f'{name}_{v}_{c_}', proto_official(v, c_), P[sel], Q[sel], S[sel], C, attrs={'pcol': pc[sel]})


def guards(C, name, P, yaw, seed=21):
    """Guards stand to attention, but men: each turned and leaning a little his own way, of his
    own build, some with the halberd on the other side."""
    r = rng(seed)
    P = np.asarray(P, float)
    n = len(P)
    _spots(P, 0.6, 0.8)
    yaw = np.asarray(yaw, float) + r.normal(0, 0.1, n)
    g = r.uniform(0.95, 1.06, n)
    S = np.c_[g, g, r.uniform(0.95, 1.06, n)]
    flip = r.random(n) < 0.35                   # mirror: halberd in the left hand
    S[flip, 0] *= -1
    Q = _tilted(yaw, r.normal(0, 0.025, n), r.normal(0, 0.03, n))
    instance(name, proto_guard(), P, Q, S, C, attrs={'pcol': np.full(n, 0.05)})


def block(x0, x1, y0, y1, dx, dy, r, jitter=0.45, keep=1.0):
    """Officials stand in ranks (班) by grade, but loosely: wavy rows, uneven gaps."""
    pts = []
    ph = r.uniform(0, 2 * math.pi)
    for x in np.arange(x0, x1 + 1e-6, dx):
        wob = 0.6 * math.sin(0.35 * x + ph)
        for y in np.arange(y0, y1 + 1e-6, dy):
            if r.random() < keep and math.sin(0.5 * x + 0.8 * y + ph) + r.random() > -0.2:
                pts.append((x + 0.4 * math.sin(0.3 * y + 2 * ph) + r.normal(0, jitter), y + wob + r.normal(0, jitter), 0.0))
    return pts


def procession(C, L, name, start, heading, n, frames, speed=1.05, spacing=2.0, files=(-1.6, 1.6), z=0.0, power=11.0, seed=0,
               low=0.0):
    """Two files of lantern bearers walking from `start` along `heading` (radians, 0 = +y)
    over the frame range; most raise their lanterns on tall poles, some (fraction `low`) carry
    hand lanterns low before them.  Each lantern carries a small warm point light."""
    from . import dressing
    r = rng(seed)
    f0, f1 = frames
    d = np.array([-math.sin(heading), math.cos(heading), 0.0])
    side = np.array([d[1], -d[0], 0.0])
    yaw = heading + math.pi                 # (a figure's front is its local -y)
    out = []
    for i in range(n):
        for fx in files:
            kind = 'low' if r.random() < low else 'high'
            v = int(r.integers(0, len(POLES)))
            proto = mesh_bearer(kind, v)
            ob = bpy.data.objects.new(f'{name}_{i}_{"L" if fx < 0 else "R"}', proto.data.copy())    # (his own shape keys)
            C.objects.link(ob)
            ob.rotation_euler = (0, 0, yaw + r.normal(0, 0.04))
            if fx > 0 or (fx == 0 and r.random() < 0.5):
                ob.scale = (-1.0, 1.0, 1.0)             # each file carries its poles out to its own side
            p0 = np.array(start, float) + d * (-i * spacing + r.normal(0, 0.35) + (0.5 * spacing if fx > 0 else 0.0)) + side * (fx + r.normal(0, 0.16))
            p0[2] = z
            sp = speed * r.uniform(0.97, 1.03)
            pe = p0 + d * sp * (f1 - f0) / 24.0
            # they came up this way: each man's own line of prints behind him, wandering a little and
            # broken where he stepped wide - not a ruled pair of ruts
            ts = np.linspace(-r.uniform(45.0, 70.0), float(np.dot(pe - p0, d)), 10)
            lat = r.normal(0, 0.6, len(ts))
            lat[-2:] = 0.0
            for k in range(len(ts) - 1):
                if k < len(ts) - 3 and r.random() < 0.2:
                    continue
                a_ = p0 + d * ts[k] + side * lat[k]
                b_ = p0 + d * ts[k + 1] + side * lat[k + 1]
                FOOTFALL.append(('line', float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), 0.42, 0.38))
                WALKED.append(FOOTFALL[-1])
            # his own prints: an old line up to where he stands, and from there one at each step he takes
            s_ = np.arange(ts[0], ts[-1], sp / GAIT_RATE)
            s_ = s_[(s_ < 0) | (f1 > f0)] + r.normal(0, 0.02, len(s_[(s_ < 0) | (f1 > f0)]))
            ft = np.where((np.arange(len(s_)) + i) % 2 == 0, 1.0, -1.0)
            lt_ = np.interp(s_, ts, lat) + 0.085 * ft + r.normal(0, 0.015, len(s_))
            xy = p0[None, :2] + d[None, :2] * s_[:, None] + side[None, :2] * lt_[:, None]
            PRINTS.append(np.c_[xy, heading - ft * r.uniform(0.05, 0.18) + r.normal(0, 0.05, len(s_)),
                                np.where(s_ < 0.1, -1e6, f0 + 24.0 * (s_ - 0.1) / sp)])
            if i == 0 and fx == files[0]:
                # and the lane the whole procession scuffed between and around its files
                c0 = np.array(start, float) + side * float(np.mean(files))
                a_ = c0 - d * (n * spacing + 60.0)
                b_ = c0 + d * speed * (f1 - f0) / 24.0
                hw = (max(files) - min(files)) / 2 + 0.9
                FOOTFALL.append(('line', float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), hw, 0.45))
                WALKED.append(FOOTFALL[-1])
            for f in sorted({1, f0, f1}):       # stand still until f0, then walk
                ob.location = tuple(p0 + d * sp * max(f - f0, 0) / 24.0)
                ob.keyframe_insert('location', frame=f)
            if ob.animation_data and ob.animation_data.action:
                for fc in _fcurves(ob.animation_data.action):
                    for k in fc.keyframe_points:
                        k.interpolation = 'LINEAR'
            _gait(ob, f0, f1, r)
            lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
            lt.energy = power * r.uniform(0.85, 1.15) * (0.55 if kind == 'low' else 1.0)
            lt.color = dressing.LIGHT_COLORS['red']
            lt.shadow_soft_size = 0.0
            lo = bpy.data.objects.new(ob.name + '_L', lt)
            L.objects.link(lo)
            lo.parent = ob
            lo.location = lantern_pos(kind, v)
            lo['base_energy'] = lt.energy
            out.append(ob)
    return out


def attendants(C, L, name, P, target, seed, power=9.0):
    """Static eunuch attendants standing among the crowd with hand lanterns (real objects, each
    with its lantern light), so the knots of officials are lit warm from within."""
    from . import dressing
    r = rng(seed)
    P = np.asarray(P, float)
    yaw = _face(P, target) + r.normal(0, 0.5, len(P))
    _spots(P)
    for i, (p, y) in enumerate(zip(P, yaw)):
        v = int(r.integers(0, len(POLES)))
        ob = bpy.data.objects.new(f'{name}_{i}', mesh_bearer('high', v).data)
        C.objects.link(ob)
        ob.location = tuple(p)
        ob.rotation_euler = (0, 0, y)
        lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
        lt.energy = power * r.uniform(0.8, 1.2)
        lt.color = dressing.LIGHT_COLORS['red']
        lt.shadow_soft_size = 0.0
        lo = bpy.data.objects.new(ob.name + '_L', lt)
        L.objects.link(lo)
        lo.parent = ob
        lo.location = lantern_pos('high', v)
        lo['base_energy'] = lt.energy


def knots(zones, r, size=(4, 15), sigma=1.0, min_d=0.62, src=()):
    """Onlookers bunched in knots rather than spread like a scatter: knot centres fall in the
    zones [(x0, x1, y0, y1, n_knots)], members pack round each centre, never closer than min_d.
    src: doors [(x, y)] they came out of (y None = anywhere along a corridor front at x); each
    knot leaves a trodden path back to the nearest."""
    pts, centres = [], []
    for (x0, x1, y0, y1, nk) in zones:
        for _ in range(nk):
            cx, cy = r.uniform(x0, x1), r.uniform(y0, y1)
            k = int(r.integers(size[0], size[1] + 1))
            sx = sigma * r.uniform(0.8, 1.5)
            placed = tries = 0
            while placed < k and tries < k * 12:
                tries += 1
                x, y = cx + r.normal(0, sx * math.sqrt(k / 6)), cy + r.normal(0, sigma * math.sqrt(k / 6))
                if not (x0 - 1 < x < x1 + 1 and y0 - 1 < y < y1 + 1):
                    continue
                if pts and min((x - a) ** 2 + (y - b) ** 2 for a, b, _ in pts) < min_d ** 2:
                    continue
                pts.append((x, y, 0.0))
                placed += 1
            if placed and src:
                # the knot walked here from the nearest door: a trodden path, a little wandering
                sx_, sy_ = min(src, key=lambda q: (q[0] - cx) ** 2 + ((q[1] if q[1] is not None else cy) - cy) ** 2)
                if sy_ is None:
                    sy_ = cy + r.normal(0, 3.0)
                m_ = (cx + sx_) / 2 + r.normal(0, 1.5), (cy + sy_) / 2 + r.normal(0, 1.5)
                for a_, b_ in (((sx_, sy_), m_), (m_, (cx, cy))):
                    FOOTFALL.append(('line', a_[0], a_[1], b_[0], b_[1], 0.85, 0.85))
            if placed and centres:
                # and people drifted between neighbouring knots: fainter, narrower tracks
                ox, oy = min(centres, key=lambda q: (q[0] - cx) ** 2 + (q[1] - cy) ** 2)
                FOOTFALL.append(('line', ox, oy, cx, cy, 0.6, 0.55))
            if placed:
                centres.append((cx, cy))
                # the ground the knot milled about on, churned all over, not just under each man
                FOOTFALL.append(('spot', cx, cy, 0.8 + max(1.5, 1.6 * sx * math.sqrt(k / 6)), 0.7))
    return pts


def _fcurves(action):
    try:
        return list(action.fcurves)
    except AttributeError:
        fcs = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    fcs += list(bag.fcurves)
        return fcs


def populate(root, Y):
    """All people in the scene."""
    C = coll('People', root)
    L = coll('People_lights', root)
    r = rng(1644)
    # 1. officials watching the 鳌山 (0,-628): flanking blocks and a block to the south, axis kept clear
    # in knots (bunched toward the 鳌山), one zone pair before the 朝房 fronts at x ±49, one pair
    # south of the 鳌山 outside the lamp posts at x ±9
    for q in (FOOTFALL, WALKED, PRINTS):
        q.clear()
    # everyone has walked round the lantern mountain to see it: a trodden ring about its foot
    ring = [(26.0 * math.cos(t), -628 + 15.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 41)]
    for (xa, ya), (xb, yb) in zip(ring[:-1], ring[1:]):
        FOOTFALL.append(('line', xa, ya, xb, yb, 2.4, 0.5))
    # and they came out through the side openings of the 午門: two trodden lanes down to it,
    # wandering a little, with fainter strays off them
    for sx in (-1, 1):
        lane = [(sx * 13.0, -508.0), (sx * 12.0, -540.0), (sx * 14.5, -572.0), (sx * 12.0, -598.0), (sx * 10.0, -614.0)]
        for (xa, ya), (xb, yb) in zip(lane[:-1], lane[1:]):
            FOOTFALL.append(('line', xa, ya, xb, yb, 1.5, 0.5))
        for (xa, ya, xb, yb) in ((sx * 13.0, -530.0, sx * 30.0, -600.0), (sx * 14.0, -560.0, sx * 6.0, -604.0)):
            FOOTFALL.append(('line', xa, ya, xb, yb, 0.7, 0.3))
    # the court drawn up to view the 鳌山 (as at the 元宵 賜宴觀燈): a block of officials in ranks on
    # either flank, facing in, and two smaller blocks to the south facing north - the ranks a little
    # ragged, a man stepped out here and there; behind them a few loose knots still arriving
    def ranks(cx, cy, nr, nc, dr, dc, facing):
        f = np.array([math.cos(facing), math.sin(facing)])
        s_ = np.array([-f[1], f[0]])
        out = []
        for i in range(nr):
            for j in range(nc):
                if r.random() < 0.07:
                    continue
                q = np.array([cx, cy]) - f * (i * dr) + s_ * ((j - (nc - 1) / 2) * dc) + r.normal(0, 0.13, 2)
                out.append((float(q[0]), float(q[1]), 0.0))
        # the block's trodden ground: they stood here a long while
        FOOTFALL.append(('spot', float(cx - f[0] * dr * (nr - 1) / 2), float(cy - f[1] * dr * (nr - 1) / 2),
                         0.6 + 0.5 * max(nr * dr, nc * dc), 0.55))
        return out
    R = (ranks(31.0, -630.0, 5, 14, 1.25, 0.95, math.pi) + ranks(-31.0, -630.0, 5, 14, 1.25, 0.95, 0.0)
         + ranks(17.5, -683.0, 4, 8, 1.2, 0.95, math.pi / 2) + ranks(-17.5, -683.0, 4, 8, 1.2, 0.95, math.pi / 2))
    crowd(C, 'Officials_ranks', R, (0, -628), 14, yaw_sd=0.1, talk=0.06)
    P = knots([(38, 46, -656, -604, 5), (-46, -38, -656, -604, 5), (11.5, 26, -704, -694, 3), (-26, -11.5, -704, -694, 3)], r,
              size=(2, 6), sigma=1.2, min_d=0.8, src=[(49.0, None), (-49.0, None), (14.0, -849.0), (-14.0, -849.0)])
    crowd(C, 'Officials_aoshan', P, (0, -628), 11)
    P = list(P) + R
    A = []
    for (x0, x1, y0, y1) in ((30, 44, -650, -610), (-44, -30, -650, -610), (12, 25, -698, -670), (-25, -12, -698, -670)):
        for _ in range(4):
            for _t in range(30):
                q = (r.uniform(x0, x1), r.uniform(y0, y1))
                if min((q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b, _ in P) > 0.7 ** 2:
                    A.append((q[0], q[1], 0.0))
                    break
    attendants(C, L, 'Attendants_aoshan', A, (0, -628), 13)
    # eunuch attendants tending the 鳌山 lanterns, in loose knots along its foot
    E = []
    for cx_, cy_ in ((-8, -652.5), (7.5, -652), (-17.5, -647.5), (17, -648), (-27, -633), (27, -632), (-26.5, -621), (26.5, -620)):
        for _ in range(r.integers(2, 5)):
            E.append((cx_ + r.normal(0, 1.2), cy_ + r.normal(0, 0.8), 0.0))
    crowd(C, 'Eunuchs_aoshan', E, (0, -628), 12, kind='eunuch')
    # 2. guards flanking the gate openings: 午門 (south face y -506.5), 端門 (-881/-851), 承天門 (-1130)
    G, Gy = [], []
    # 午門: not a mirrored line-up - a pair at the central opening (one a step forward), one man at
    # each side opening on whichever side, and two off duty warming their hands at the braziers
    # (yaw 0 faces south, -y; yaw t faces (sin t, -cos t))
    for (x, y, t) in ((-3.9, -508.6, 0.0), (4.4, -509.6, 0.35), (-15.6, -508.4, -0.2), (9.8, -508.9, 0.15)):
        G.append((x, y, 0.0))
        Gy.append(t)
    for (x, y, bx, by) in ((-7.3, -516.2, -8.6, -517.0), (10.6, -515.2, 9.6, -516.4)):     # (clear of the door lanterns)
        G.append((x, y, 0.0))
        Gy.append(math.atan2(bx - x, -(by - y)))
    for (yf, arches, facing) in ((-882.8, [(0, 6.0), (-14, 5.0), (14, 5.0)], math.pi),
                                 (-849.2, [(0, 6.0), (-14, 5.0), (14, 5.0)], 0.0),
                                 (-1131.8, [(0, 6.5), (-14, 5.5), (14, 5.5)], math.pi)):
        for (ax, w) in arches:
            for sx in (-1, 1):
                G.append((ax + sx * (w / 2 + 0.9), yf, 0.0))
                Gy.append(facing + math.pi)
    # 大漢將軍 lining the imperial way before 皇極門 (front face -315.5, stairs to ~ -323)
    way = [(sx * 7.5, y, 0.0) for y in np.arange(-440, -330, 9.0) if not -378 < y < -346 for sx in (-1, 1)]
    G += way
    Gy += [math.pi / 2 if x < 0 else 1.5 * math.pi for (x, _, _) in way]      # facing the imperial way
    # and before the 皇極殿: a pair at the foot of the great stair, a pair by the steps up to the porch
    for (x, y, z, t) in ((-7.9, -156.4, 0.0, 0.1), (7.7, -156.0, 0.0, -0.15), (-5.3, -120.5, 8.13, 0.05), (5.4, -120.2, 8.13, -0.1)):
        G.append((x, y, z))
        Gy.append(t)
    guards(C, 'Guards', G, Gy)
    # a few officials still on their way down from the 午門 to the lantern mountain
    P2 = knots([(-24, -12, -566, -532, 2), (11, 25, -560, -526, 2), (-9, 9, -600, -588, 1)], r, size=(2, 5), sigma=1.0, min_d=0.8,
               src=[(-13.0, -508.0), (13.0, -508.0)])
    crowd(C, 'Officials_forecourt', P2, (0, -628), 17)
    attendants(C, L, 'Attendants_forecourt', [(-16.4, -544.5, 0.0), (15.2, -552.0, 0.0), (20.6, -531.0, 0.0)], (0, -628), 18)
    # 3. lantern processions: north along the 千步廊 street (shot S02), and across the
    #    乾清宮 courtyard (shot S09)
    # beside the 御路 (the axial way itself is the emperor's), on its west side
    procession(C, L, 'Bearers_qianbu', (-7.2, Y['daming'] + 150, 0.0), 0.0, 10, (1, 4500), speed=1.0, spacing=3.4, files=(-1.3, 1.3),
               power=24.0, seed=3)
    procession(C, L, 'Bearers_qianqing', (0, Y['qianqing_men'] + 16, 0.0), 0.0, 4, (3217, 4500), speed=0.9,
               files=(-1.4, 1.4), z=1.5, power=24.0, seed=4)
    night_watch(C, L)
    print(f'[people] officials {len(P) + len(P2)}, guards {len(G)}')
    return C


def night_watch(C, L):
    """The watch on its rounds with lanterns (每更官軍提銅鈴巡之): in the great court, behind the
    three halls, down the long lanes, and outside the wall between the guard huts and the moat.
    Each party walks through the shots that see it (frames as in fc.shots)."""
    from .shots import shot_frames
    F = {n[:3]: (f, f + k) for (n, f, k) in shot_frames()}
    s6, s7, s8, s9, s11 = F['S06'][0], F['S07'][1], F['S08'], F['S09'], F['S11']
    for (name, start, heading, n, fr, files) in (
            ('Watch_court', (17.5, -208.0, 0.0), 0.0, 2, (s6, s7), (-0.5, 0.5)),
            ('Watch_wenlou', (-62.0, -205.0, 0.0), math.pi / 2, 3, (s6, s7), (0.0,)),
            ('Watch_rear_e', (90.0, -46.0, 0.0), 0.0, 2, s8, (-0.5, 0.5)),
            ('Watch_rear_w', (-90.0, -20.0, 0.0), math.pi, 2, s8, (-0.5, 0.5)),
            ('Watch_lane_e', (72.0, 214.0, 0.0), 0.0, 2, (s9[0], s11[1]), (0.0,)),
            ('Watch_lane_w', (-128.0, 262.0, 0.0), math.pi, 2, (s9[0], s11[1]), (0.0,)),
            ('Watch_moat_n1', (-92.0, 486.6, 0.0), -math.pi / 2, 3, s11, (0.0,)),
            ('Watch_moat_n2', (196.0, 486.8, 0.0), math.pi / 2, 2, s11, (0.0,)),
            ('Watch_moat_s', (150.0, -486.8, 0.0), -math.pi / 2, 3, (1, F['S05'][1]), (0.0,)),
            ('Watch_moat_e', (382.8, -240.0, 0.0), 0.0, 3, (1, s8[1]), (0.0,))):
        procession(C, L, name, start, heading, n, fr, speed=0.95, spacing=2.6, files=files, power=28.0, seed=zlib.crc32(name.encode()) % 1000)
