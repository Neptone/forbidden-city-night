"""People for scale and life on the Lantern Festival night of 1644 (崇禎十七年正月): officials in 常服 gathered
before the 鳌山 in twos and threes, 大漢將軍 guards with halberds at the gate openings, and eunuchs with
lanterns on poles walking the imperial way.

The figures come from fc.figures (robes simulated as cloth, see fc.cloth), front = local -y.  Standing
people are instanced, with a per-figure 'pcol' attribute that picks the robe colour (officials: 緋 red for
the upper ranks, 青 blue for the middle, 綠 green for the lower; eunuchs: below 0.5 the dark blue of the
rank and file, above it the red of those who attend the emperor); walking parties are real objects with a
walk cycle and a point light in each lantern."""
import math
import zlib
import numpy as np
import bpy
from mathutils import Matrix
from .core import MB, coll, instance, proto_coll, quat_z, rng
from . import mats, figures, cloth
from .mats import NB, new_mat
from .tex import p as T_


# ─────────────────────────────────────────────────────────── materials
def _gown(b, base, badge, skirt=False):
    """Heavy silk cut from the pattern of fc.cloth (UV: x and height on the pattern, front +50, back +60):
    a damask of cloud roundels showing only as a change of sheen, fine creases, the hem dark with wet and
    crusted with the snow it has swept.  badge: 0 or 1 = which embroidered square sits on breast and back.
    skirt: a 貼裏 - crossed at the breast with a white collar, close pleats pressed in below the waist seam, a paler lining."""
    uv = b.sep(b.coord('UV'))
    back = b.math('GREATER_THAN', uv[0], 55.0)
    x = b.math('SUBTRACT', uv[0], b.mixf(back, figures.FRONT_UV, figures.BACK_UV))
    z = uv[1]
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    # every robe its own dye lot and wear
    k = b.maprange(rnd, 0, 1, 0.75, 1.2)
    o = b.coord('Object')
    oz = b.sep(o)[2]
    # damask
    v = b.math('DIVIDE', z, 0.13)
    u = b.math('ADD', b.math('DIVIDE', x, 0.11), b.math('MULTIPLY', b.math('MODULO', b.math('FLOOR', v), 2.0), 0.5))
    du, dv = b.math('SUBTRACT', b.math('FRACT', b.math('ADD', u, 40.0)), 0.5), b.math('SUBTRACT', b.math('FRACT', v), 0.5)
    rad = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', du, du), b.math('MULTIPLY', dv, dv)))
    lobes = b.math('MULTIPLY', b.math('COSINE', b.math('MULTIPLY', b.math('ARCTAN2', dv, du), 4.0)), 0.07)
    fig = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('ADD', rad, lobes), 0.26)), 0.07, 0.1, 1.0, 0.0)
    pv = b.comb(x, z, b.math('MULTIPLY', rnd, 9.0))
    crease = b.noise(b.vmath('MULTIPLY', pv, (1.0, 0.45, 1.0)), 13.0, 4, 0.6)
    wet = b.maprange(b.math('ADD', oz, b.math('MULTIPLY', b.noise(pv, 6.0, 3, 0.6), 0.14)), 0.12, 0.34, 0.5, 1.0)
    f = b.math('MULTIPLY', b.math('MULTIPLY', k, wet), b.math('MULTIPLY', b.maprange(crease, 0.3, 0.7, 0.86, 1.06), b.mixf(fig, 1.0, 1.05)))
    # the dye is worn pale along the ridges of the folds and lies dark in the hollows
    f = b.math('MULTIPLY', f, b.maprange(b.geom('Pointiness'), 0.44, 0.56, 0.38, 1.5))
    col = b.mixc(1.0, base, b.comb(f, f, f), 'MULTIPLY')
    rough = b.mixf(fig, 0.8, 0.6)
    metal = None
    relief = crease
    if skirt:
        sk = cloth.EUN['cut']
        (zw, ww), z0, hem = sk['skirt'], sk['z0'], sk['hem']
        below = b.math('SUBTRACT', zw, z)
        hw_ = b.math('ADD', ww, b.math('MULTIPLY', below, (hem - ww) / (zw - z0)))
        pl = b.math('FRACT', b.math('ADD', b.math('MULTIPLY', b.math('DIVIDE', x, hw_), 27.0), 60.0))      # folded all one way, two to each deep fold
        fold = b.math('MULTIPLY', b.math('POWER', pl, 0.6), b.maprange(below, 0.0, 0.5, 1.0, 0.25))
        fold = b.math('MULTIPLY', fold, b.math('GREATER_THAN', below, 0.0))
        relief = b.math('ADD', b.math('MULTIPLY', crease, 0.8), b.math('MULTIPLY', fold, 1.5))
        lap = b.maprange(pl, 0.0, 0.16, 0.22, 1.0)                                # dark where one fold goes under the next
        dk = b.mixf(b.math('MULTIPLY', b.math('GREATER_THAN', below, 0.0), b.maprange(below, 0.0, 0.6, 0.95, 0.45)), 1.0, lap)
        col = b.mixc(1.0, col, b.comb(dk, dk, dk), 'MULTIPLY')
        # 交領: the left side crosses over the right; a collar of white silk is tacked over the band's upper part
        front = b.math('SUBTRACT', 1.0, back)
        for (x0, zt), (x1, zb), end in (((-0.07, 1.47), (0.05, 1.345), 1.0), ((0.07, 1.47), (-0.262, 1.125), 0.52)):
            dx, dz = x1 - x0, zb - zt
            ln = math.hypot(dx, dz)
            tt = b.math('DIVIDE', b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', x, x0), dx / ln), b.math('MULTIPLY', b.math('SUBTRACT', z, zt), dz / ln)), ln)
            ss = b.math('ABSOLUTE', b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', x, x0), dz / ln), b.math('MULTIPLY', b.math('SUBTRACT', z, zt), -dx / ln)))
            on = b.math('MULTIPLY', b.math('MULTIPLY', front, b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', tt, 0.5)), 0.5)), b.maprange(ss, 0.024, 0.027, 1.0, 0.0))
            edge = b.math('MULTIPLY', b.math('MULTIPLY', front, b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', tt, 0.5)), 0.5)), b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', ss, 0.027)), 0.0, 0.004, 0.75, 0.0))
            white = b.math('MULTIPLY', on, b.math('LESS_THAN', tt, end))
            col = b.mixc(white, b.mixc(edge, col, (0.002, 0.004, 0.01)), (0.42, 0.4, 0.36))
        col = b.mixc(b.geom('Backfacing'), col, b.mixc(1.0, (0.12, 0.17, 0.26), b.comb(k, k, k), 'MULTIPLY'))
    if badge is not None:
        hw = 0.178
        zc = b.mixf(back, 1.175, 1.215)
        bu, bv = b.math('DIVIDE', b.math('ADD', x, hw), 2 * hw), b.math('DIVIDE', b.math('ADD', b.math('SUBTRACT', z, zc), hw), 2 * hw)
        on = b.math('MULTIPLY', b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', bu, 0.5)), 0.5),
                    b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', bv, 0.5)), 0.5))
        if badge == 1:                                      # only the red robes of those near the throne carry one
            on = b.math('MULTIPLY', on, b.math('GREATER_THAN', b.attr('pcol', 'INSTANCER', 'Fac'), 0.5))
        im = b.img(T_('badges.png'), b.comb(b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', bu, 0.996), badge + 0.002), 0.5), bv, 0.0))
        q = b.sep(im)
        # couched gold thread and dull silks, worn and seen by lamplight: no whites, no blacks, the robe's own colour in the ground
        lum = b.math('ADD', b.math('ADD', b.math('MULTIPLY', q[0], 0.3), b.math('MULTIPLY', q[1], 0.6)), b.math('MULTIPLY', q[2], 0.1))
        thread = b.math('MULTIPLY', b.maprange(b.noise(b.vmath('MULTIPLY', b.comb(bu, bv, rnd), (1.0, 1.0, 5.0)), 26.0, 3, 0.7), 0.3, 0.7, 0.55, 1.1), k)
        tone = b.ramp(lum, [(0.0, (0.03, 0.028, 0.032)), (0.3, (0.075, 0.06, 0.04)), (0.7, (0.2, 0.135, 0.055)), (1.0, (0.27, 0.19, 0.085))])
        tone = b.mixc(0.28, tone, b.mixc(1.0, im, (0.4, 0.4, 0.4), 'MULTIPLY'))
        tone = b.mixc(1.0, b.mixc(0.22, tone, col), b.comb(thread, thread, thread), 'MULTIPLY')
        gold = b.math('MULTIPLY', on, b.maprange(lum, 0.35, 0.8, 0.0, 0.45))
        col = b.mixc(on, col, tone)
        rough = b.mixf(on, rough, 0.62)
        metal = gold
    # snow caught in the hem, and a little lying on shoulders and sleeves
    if mats.SNOW['on']:
        crust = b.maprange(b.math('ADD', b.math('MULTIPLY', oz, -7.0), b.noise(o, 70.0, 4, 0.7)), -0.02, 0.5, 0.0, 0.62)
        col = b.mixc(crust, col, tuple(c * 0.9 for c in mats.SNOW['col']))
        col, rough = _dust(b, col, rough, thr=0.62, cover=0.2, scale=55.0)
    p = b.principled(base=col, rough=rough, normal=b.bump(relief, 0.55, 0.014), **({'metal': metal} if metal is not None else {}))
    # (a white sheen turned the blue robes grey under the lanterns: it takes the colour of the dye)
    # (the gloss of the silk itself has the colour of the light: near a lantern every shoulder and fold is edged with amber)
    for nm, v_ in (("Sheen Weight", 0.1 if skirt else 0.14), ('Sheen Roughness', 0.4), ('Specular IOR Level', 0.36 if skirt else 0.32)):
        if nm in p.inputs:
            p.inputs[nm].default_value = v_
    if skirt:
        p.inputs['Sheen Tint'].default_value = (0.8, 0.58, 0.34, 1.0)
    else:
        top = b.math('MAXIMUM', b.math('MAXIMUM', b.sep(base)[0], b.sep(base)[1]), b.math('MAXIMUM', b.sep(base)[2], 0.01))
        b.link(b.mixc(0.5, (1.0, 0.62, 0.38), b.vmath('DIVIDE', base, b.comb(top, top, top))), p.inputs['Sheen Tint'])
    b.out(p)


def m_robe(name):
    """The robes of the court, coloured by rank (instancer 'pcol'): 緋, 青, 綠; guards wear the red."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.attr('pcol', 'INSTANCER', 'Fac')
    col = b.ramp(rnd, [(0.0, (0.105, 0.0122, 0.0095)), (0.3, (0.078, 0.0095, 0.0082)), (0.45, (0.005, 0.043, 0.108)), (0.7, (0.004, 0.031, 0.076)),        # (with more red in it a fire close by bleaches it white)
                       (0.78, (0.026, 0.058, 0.036)), (0.9, (0.019, 0.042, 0.03)), (0.93, (0.02, 0.02, 0.026))])
    _gown(b, col, 0)
    return m


def m_robe_plain(name):
    """What people wear in the street (instancer 'pcol'): white silk below 0.2, then indigo, hemp, browns and near black."""
    m = new_mat(name)
    b = NB(m.node_tree)
    col = b.ramp(b.attr('pcol', 'INSTANCER', 'Fac'), [(0.0, (0.5, 0.49, 0.47)), (0.19, (0.42, 0.41, 0.4)), (0.21, (0.02, 0.04, 0.1)), (0.45, (0.035, 0.055, 0.1)), (0.5, (0.12, 0.1, 0.075)),
                                                      (0.68, (0.085, 0.062, 0.042)), (0.72, (0.022, 0.02, 0.02)), (1.0, (0.035, 0.03, 0.03))])
    _gown(b, col, None)
    return m


def m_robe_dark(name):
    """貼裏 of the palace eunuchs: "all in dark blue" for the rank and file, red for those near the throne."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pc = b.attr('pcol', 'INSTANCER', 'Fac')
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    # indigo dyed many times over: almost no red in it, or an amber lamp makes it grey.  A new one is next to black, one worn for years a dull mid blue
    # (paler than that, a man under his own lantern wore undyed felt)
    old = b.math('FRACT', b.math('MULTIPLY', rnd, 7.7))
    blue = b.ramp(old, [(0.0, (0.0016, 0.0095, 0.027)), (0.3, (0.0026, 0.02, 0.058)), (0.55, (0.0026, 0.03, 0.054)), (0.75, (0.005, 0.035, 0.092)), (1.0, (0.011, 0.055, 0.118))])          # (nor without its share of green, or it is violet)
    _gown(b, b.mixc(b.math('GREATER_THAN', pc, 0.5), blue, (0.27, 0.02, 0.014)), 1, skirt=True)
    return m


def m_puppet(name):
    """Painted silk and paper over a bamboo frame: the images of immortals on the lantern mountain.  'pcol' picks the
    robe's colour; borders and cloud figures in gold; a lamp's glow comes through the silk."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    back = b.math('GREATER_THAN', uv[0], 55.0)
    x = b.math('SUBTRACT', uv[0], b.mixf(back, figures.FRONT_UV, figures.BACK_UV))
    z = uv[1]
    pc = b.attr('pcol', 'INSTANCER', 'Fac')
    base = b.ramp(pc, [(0.0, (0.5, 0.035, 0.02)), (0.12, (0.5, 0.035, 0.02)), (0.13, (0.62, 0.55, 0.4)), (0.25, (0.62, 0.55, 0.4)), (0.26, (0.04, 0.24, 0.15)), (0.37, (0.04, 0.24, 0.15)),
                       (0.38, (0.05, 0.12, 0.36)), (0.5, (0.05, 0.12, 0.36)), (0.51, (0.68, 0.4, 0.06)), (0.62, (0.68, 0.4, 0.06)), (0.63, (0.25, 0.07, 0.26)), (0.75, (0.25, 0.07, 0.26)),
                       (0.76, (0.55, 0.16, 0.14)), (0.87, (0.55, 0.16, 0.14)), (0.88, (0.1, 0.3, 0.33)), (1.0, (0.1, 0.3, 0.33))])
    v = b.math('DIVIDE', z, 0.24)
    u = b.math('ADD', b.math('DIVIDE', x, 0.22), b.math('MULTIPLY', b.math('MODULO', b.math('FLOOR', v), 2.0), 0.5))
    du, dv = b.math('SUBTRACT', b.math('FRACT', b.math('ADD', u, 40.0)), 0.5), b.math('SUBTRACT', b.math('FRACT', v), 0.5)
    rad = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', du, du), b.math('MULTIPLY', dv, dv)))
    lob = b.math('MULTIPLY', b.math('COSINE', b.math('MULTIPLY', b.math('ARCTAN2', dv, du), 4.0)), 0.07)
    fig = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('ADD', rad, lob), 0.25)), 0.03, 0.05, 1.0, 0.0)
    hem = b.math('MULTIPLY', b.math('LESS_THAN', z, 0.3), b.math('GREATER_THAN', z, 0.02))
    mid = b.math('LESS_THAN', b.math('ABSOLUTE', x), 0.055)
    gold = b.math('MAXIMUM', b.math('MULTIPLY', fig, 0.8), b.math('MAXIMUM', hem, b.math('MULTIPLY', mid, b.math('SUBTRACT', 1.0, back))))
    col = b.mixc(gold, base, (0.62, 0.38, 0.09))
    k = b.maprange(b.noise(b.coord('Object'), 9.0, 3, 0.6), 0.3, 0.7, 0.8, 1.1)
    col = b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY')
    b.out(b.principled(base=col, rough=b.mixf(gold, 0.6, 0.38), metal=b.math('MULTIPLY', gold, 0.5), emit=b.mixc(1.0, col, (1.0, 0.7, 0.4), 'MULTIPLY'), emit_s=0.08))
    return m


def m_puppet_face(name):
    """The painted faces and hands of those images: white and pink on paper, brows, eyes and hair in black, lit from within (see m_skin for the frame)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    x, y, z = b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))
    ax = b.math('ABSOLUTE', x)
    front = b.maprange(y, -0.045, -0.08, 0.0, 1.0)

    def ell(cx, cz, rx, rz, xx=ax):
        dx, dz = b.math('DIVIDE', b.math('SUBTRACT', xx, cx), rx), b.math('DIVIDE', b.math('SUBTRACT', z, cz), rz)
        return b.math('MULTIPLY', b.maprange(b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dz, dz)), 0.7, 1.0, 1.0, 0.0), front)
    ink = b.math('MAXIMUM', ell(0.032, 1.6125, 0.017, 0.006), ell(0.034, 1.637, 0.024, 0.005))
    head = b.math('MULTIPLY', b.math('LESS_THAN', ax, 0.13), b.math('LESS_THAN', b.math('ABSOLUTE', y), 0.14))
    hair = b.math('MULTIPLY', b.math('MAXIMUM', b.math('MULTIPLY', b.math('GREATER_THAN', y, 0.0), b.math('GREATER_THAN', z, 1.54)), b.math('GREATER_THAN', z, 1.655)), head)
    skin = b.mixc(ell(0.044, 1.582, 0.028, 0.022), (0.85, 0.68, 0.56), (0.8, 0.4, 0.32))
    skin = b.mixc(ell(0.0, 1.5535, 0.02, 0.009, x), skin, (0.55, 0.05, 0.04))
    col = b.mixc(b.math('MAXIMUM', ink, hair), skin, (0.008, 0.007, 0.007))
    b.out(b.principled(base=col, rough=0.6, emit=b.mixc(1.0, col, (1.0, 0.8, 0.58), 'MULTIPLY'), emit_s=0.3))
    return m


def m_puppet_glory(name):
    """What stands behind their heads (figures.immortal: 'rest' holds the share of the radius, the kind in quarters, the angle in turns): 1 a glory
    painted in rings, 2 a bank of clouds in ink blue and white, 3 a dark round glory, red or green."""
    m = new_mat(name)
    b = NB(m.node_tree)
    q, kind, turn = b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))
    pc = b.attr('pcol', 'INSTANCER', 'Fac')
    rays = b.maprange(b.math('SINE', b.math('MULTIPLY', turn, 2 * math.pi * 24.0)), -0.4, 0.4, 0.78, 1.0)
    # (stone green round the head, a vermilion ring, gilt between them and at the rim, as in the temple paintings of the time.  All of gilt silk with the
    # lamp behind it, it was a white ball, and the face in front of it gone)
    gold = b.ramp(q, [(0.0, (0.02, 0.11, 0.095)), (0.62, (0.035, 0.17, 0.14)), (0.64, (0.8, 0.5, 0.16)), (0.69, (0.8, 0.5, 0.16)), (0.71, (0.42, 0.035, 0.018)), (0.87, (0.42, 0.035, 0.018)), (0.89, (0.9, 0.58, 0.2)), (1.0, (0.9, 0.58, 0.2))])
    gold = b.mixc(1.0, gold, b.comb(rays, rays, rays), 'MULTIPLY')
    curl = b.math('SINE', b.math('ADD', b.math('MULTIPLY', q, 30.0), b.math('MULTIPLY', b.math('SINE', b.math('MULTIPLY', turn, 2 * math.pi * 7.0)), 1.6)))
    cloud = b.mixc(b.math('MAXIMUM', b.math('GREATER_THAN', q, 0.93), b.math('GREATER_THAN', curl, 0.93)), b.mixc(q, (0.012, 0.045, 0.07), (0.035, 0.14, 0.17)), (0.6, 0.56, 0.42))
    dark = b.mixc(b.math('GREATER_THAN', pc, 0.5), (0.03, 0.12, 0.09), (0.2, 0.02, 0.014))
    dark = b.mixc(b.math('MULTIPLY', b.math('GREATER_THAN', q, 0.76), b.math('LESS_THAN', q, 0.84)), dark, (0.62, 0.38, 0.09))
    col = b.mixc(b.math('GREATER_THAN', kind, 0.375), gold, b.mixc(b.math('GREATER_THAN', kind, 0.625), cloud, dark))
    lit = b.mixf(b.math('GREATER_THAN', kind, 0.375), 0.3, 0.12)
    b.out(b.principled(base=col, rough=0.6, emit=col, emit_s=lit))
    return m


def m_puppet_scarf(name):
    """Their long scarves: silk of another colour than the robe."""
    m = new_mat(name)
    b = NB(m.node_tree)
    t = b.math('FRACT', b.math('MULTIPLY_ADD', b.attr('pcol', 'INSTANCER', 'Fac'), 2.0, 0.55))
    col = b.ramp(t, [(0.0, (0.55, 0.05, 0.03)), (0.25, (0.55, 0.05, 0.03)), (0.26, (0.05, 0.3, 0.2)), (0.5, (0.05, 0.3, 0.2)), (0.51, (0.75, 0.5, 0.12)), (0.75, (0.75, 0.5, 0.12)), (0.76, (0.08, 0.2, 0.45)), (1.0, (0.08, 0.2, 0.45))])
    b.out(b.principled(base=col, rough=0.55, emit=b.mixc(1.0, col, (1.0, 0.75, 0.5), 'MULTIPLY'), emit_s=0.22))
    return m


def m_puppet_white(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    rose = b.sep(b.attr('rest'))[0]                                                  # (the petals of the lotus)
    b.out(b.principled(base=b.mixc(rose, (0.85, 0.74, 0.62), (0.78, 0.2, 0.26)), rough=0.6, emit=b.mixc(rose, (0.85, 0.62, 0.42), (0.85, 0.2, 0.2)), emit_s=0.3))
    return m


def _dust(b, col, rough, thr=0.6, cover=0.5, scale=40.0):
    """A patchy dusting of the evening's snow on whatever faces up - hat crowns, shoulders - on
    people who stood out through the fall: each person a different scatter (object random)."""
    if not mats.SNOW['on']:
        return col, rough
    o = b.coord('Object')
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    q = b.vmath('ADD', o, b.comb(b.math('MULTIPLY', rnd, 17.0), b.math('MULTIPLY', rnd, 5.0), 0.0))
    n = b.math('ADD', b.math('MULTIPLY', b.noise(q, scale * 0.35, 3, 0.6), 0.45), b.math('MULTIPLY', b.noise(q, scale * 3.0, 3, 0.65), 0.55))
    up = b.maprange(b.sep(b.geom('Normal'))[2], thr, thr + 0.2, 0.0, 1.0)
    t = 0.5 + 0.25 * (0.5 - cover) * 2
    m = b.math('MULTIPLY', up, b.maprange(n, t - 0.05, t + 0.09, 0.0, 0.85))
    m = b.math('MULTIPLY', m, b.maprange(rnd, 0.0, 0.25, 0.0, 1.0))      # a quarter brushed it off
    return b.mixc(m, col, tuple(c * 0.92 for c in mats.SNOW['col'])), b.mixf(m, rough, 0.75)


def m_skin(name):
    """Skin, with the face painted on in the figure's rest frame (attribute 'rest', head about
    the z axis, front -y, eyes at z 1.612): eyes and brows, a mouth, black hair gathered up
    under the cap (whiskers are modelled: figures.beard)."""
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
    # (bolder than life: by firelight, a face forty pixels high with fine brows and slits for eyes was a blank oval)
    eyes = b.math('MULTIPLY', ell(0.0315, 1.6125, 0.0142, 0.006), front)
    brows = b.math('MULTIPLY', ell(0.033, 1.634, 0.021, 0.0052), front)
    mouth = b.math('MULTIPLY', ell(0.0, 1.5535, 0.0205, 0.0075, x), front)
    hair = b.math('MAXIMUM', b.math('MULTIPLY', b.math('GREATER_THAN', y, 0.0), b.math('GREATER_THAN', z, 1.54)),
                  b.math('GREATER_THAN', z, 1.64))
    hair = b.math('MAXIMUM', hair, b.math('MULTIPLY', b.math('MULTIPLY', b.math('GREATER_THAN', y, -0.034), b.math('GREATER_THAN', z, 1.598)), b.math('GREATER_THAN', ax, 0.05)))        # (and at the temples, before the ear)
    hair = b.math('MULTIPLY', hair, head)
    dark = b.math('MINIMUM', b.math('MAXIMUM', b.math('MAXIMUM', eyes, brows), hair), 1.0)
    # (deeper than skin measures by day: by a fire, against the night, anything lighter was porcelain; with less blue in it the faces were black under the moon)
    skin = b.mixc(rnd, (0.205, 0.116, 0.108), (0.148, 0.084, 0.078))
    # the sockets of the eyes, the hollows under the cheekbones and the folds beside the mouth, a shaven chin: weather and years
    def soft(cx, cz, rx, rz, xx=ax):
        dx, dz = b.math('DIVIDE', b.math('SUBTRACT', xx, cx), rx), b.math('DIVIDE', b.math('SUBTRACT', z, cz), rz)
        return b.math('EXPONENT', b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dz, dz)), -1.0))
    lined = b.math('ADD', b.math('MULTIPLY', soft(0.031, 1.6175, 0.021, 0.0115), 0.85), b.math('MULTIPLY', soft(0.031, 1.602, 0.015, 0.0045), 0.42))
    lined = b.math('ADD', lined, b.math('MULTIPLY', soft(0.052, 1.565, 0.017, 0.024), 0.5))
    lined = b.math('ADD', lined, b.math('MULTIPLY', soft(b.math('ADD', 0.027, b.math('MULTIPLY', b.math('SUBTRACT', 1.575, z), 0.28)), 1.568, 0.0035, 0.015), 0.4))
    lined = b.math('ADD', lined, b.math('MULTIPLY', soft(0.0, 1.566, 0.012, 0.0045, x), 0.35))
    skin = b.mixc(b.math('MULTIPLY', b.math('MINIMUM', lined, 0.88), front), skin, (0.062, 0.032, 0.03))
    skin = b.mixc(b.math('MULTIPLY', b.math('MULTIPLY', soft(0.0, 1.528, 0.05, 0.02), front), 0.3), skin, (0.07, 0.048, 0.04))
    # colder and redder at the nose, ears and cheeks: it is a freezing night
    ruddy = b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', ell(0.0, 1.584, 0.02, 0.024, x), 0.5), b.math('MULTIPLY', ell(0.046, 1.588, 0.026, 0.022), 0.4)), front)
    skin = b.mixc(b.math('MINIMUM', b.math('MULTIPLY', ruddy, 1.4), 0.85), skin, (0.215, 0.062, 0.058))
    col = b.mixc(b.math('MULTIPLY', mouth, 0.7), skin, (0.15, 0.05, 0.038))
    col = b.mixc(dark, col, (0.012, 0.01, 0.009))
    b.out(b.principled(base=col, rough=b.mixf(dark, 0.55, 0.45), sss=0.05))
    return m


def m_buzi(name):
    """Crimson silk cord and horsehair: tassels, plumes."""
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.vmath('MULTIPLY', b.coord('Object'), (90.0, 90.0, 4.0)), 1.0, 2, 0.5)
    b.out(b.principled(base=b.mixc(n, (0.12, 0.008, 0.006), (0.4, 0.035, 0.02)), rough=0.7, sheen=0.3))
    return m


def m_cloak(name):
    """雨衣, the cloaks worn in snow: "jade-coloured, deep blue or official green, of silk or oiled silk", with a
    dull gloss; some of plain dark wool.  (The jade is kept deep: pale, by a fire, it is the white of mourning.)"""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    col = b.ramp(rnd, [(0.0, (0.02, 0.036, 0.085)), (0.36, (0.02, 0.036, 0.085)), (0.37, (0.022, 0.07, 0.045)), (0.62, (0.022, 0.07, 0.045)),
                       (0.63, (0.07, 0.125, 0.1)), (0.74, (0.07, 0.125, 0.1)), (0.75, (0.045, 0.028, 0.018)), (1.0, (0.03, 0.024, 0.02))])
    wool = b.math('GREATER_THAN', rnd, 0.75)
    o = b.coord('Object')
    n = b.noise(b.vmath('MULTIPLY', o, (1.0, 1.0, 0.4)), 16.0, 4, 0.6)
    k = b.maprange(n, 0.3, 0.7, 0.8, 1.1)
    col = b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY')
    col, rough = _dust(b, col, b.mixf(wool, 0.52, 0.88), thr=0.6, cover=0.45)
    # (a dull gloss: by a fire anything smoother than this is satin)
    b.out(b.principled(base=col, rough=b.maprange(rough, 0.5, 0.9, 0.74, 0.92), spec=b.mixf(wool, 0.3, 0.15), sheen=b.mixf(wool, 0.05, 0.25), normal=b.bump(n, 0.3, 0.01)))
    return m


def m_sash(name):
    """扁辮 and 圍脖: flat woven bands and felt, "of poor purple, or blue-green"."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    o = b.coord('Object')
    w = b.noise(b.vmath('MULTIPLY', o, (1.0, 1.0, 1.6)), 90.0, 2, 0.6)
    col = b.mixc(b.math('GREATER_THAN', rnd, 0.55), (0.05, 0.014, 0.045), (0.014, 0.055, 0.055))
    k = b.maprange(w, 0.3, 0.7, 0.7, 1.15)
    b.out(b.principled(base=b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY'), rough=0.9, sheen=0.12, normal=b.bump(w, 0.5, 0.004)))
    return m


def m_band(name):
    """扁辮, the broad flat band a man ties his robe up with: plaited of undyed, madder-red or green yarn (UV in metres)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.math('FRACT', b.math('MULTIPLY', b.n('ShaderNodeObjectInfo').outputs['Random'], 7.3))
    given = b.attr('livery', 'INSTANCER', 'Fac')                      # (a train of carriers turned out alike: people.procession, drill)
    rnd = b.mixf(b.math('GREATER_THAN', given, 0.0), rnd, given)
    u, v, _ = b.sep(b.coord('UV'))
    col = b.ramp(rnd, [(0.0, (0.3, 0.2, 0.085)), (0.5, (0.26, 0.17, 0.075)), (0.52, (0.2, 0.024, 0.014)), (0.8, (0.2, 0.024, 0.014)), (0.82, (0.05, 0.13, 0.085)), (1.0, (0.05, 0.13, 0.085))])
    # a plait: strands slanting in toward the middle line from either edge
    s = b.math('SUBTRACT', b.math('ADD', b.math('DIVIDE', u, 0.011), b.math('MULTIPLY', b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.032)), 95.0)), 0.0)
    st = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('ADD', s, 50.0)), 0.5))
    g = b.maprange(st, 0.3, 0.5, 1.0, 0.45)
    n = b.maprange(b.noise(b.coord('Object'), 60.0, 3, 0.6), 0.3, 0.7, 0.75, 1.12)
    k = b.math('MULTIPLY', g, n)
    b.out(b.principled(base=b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY'), rough=0.88, sheen=0.05, normal=b.bump(g, 0.6, 0.003)))
    return m


def m_hemp(name):
    """Padded breeches of undyed hemp cloth, quilted in rows, grey with wear and wet below the knee."""
    m = new_mat(name)
    b = NB(m.node_tree)
    o = b.coord('Object')
    z = b.sep(o)[2]
    n = b.noise(o, 22.0, 4, 0.6)
    q = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('MULTIPLY', z, 21.0)), 0.5))
    k = b.math('MULTIPLY', b.maprange(n, 0.3, 0.7, 0.75, 1.1), b.math('MULTIPLY', b.maprange(q, 0.42, 0.5, 1.0, 0.7), b.maprange(z, 0.3, 0.5, 0.6, 1.0)))
    b.out(b.principled(base=b.mixc(1.0, (0.2, 0.175, 0.14), b.comb(k, k, k), 'MULTIPLY'), rough=0.92, normal=b.bump(b.math('ADD', n, b.math('MULTIPLY', q, -1.2)), 0.5, 0.012)))
    return m


def m_fur(name):
    """Marten: long dark guard hairs over a paler underfur, lying downward, tipped with snow."""
    m = new_mat(name)
    b = NB(m.node_tree)
    o = b.coord('Object')
    h = b.noise(b.vmath('MULTIPLY', o, (1.0, 1.0, 0.22)), 160.0, 2, 0.6)
    t = b.noise(o, 28.0, 3, 0.6)
    col = b.mixc(b.maprange(h, 0.3, 0.7, 0.0, 1.0), (0.016, 0.008, 0.005), (0.07, 0.034, 0.016))
    k = b.maprange(t, 0.3, 0.7, 0.6, 1.25)
    col = b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY')
    col, rough = _dust(b, col, 0.75, thr=0.6, cover=0.12, scale=70.0)      # (more snow in it, and the fur looks like grey hair)
    b.out(b.principled(base=col, rough=rough, sheen=0.12, normal=b.bump(b.math('ADD', h, b.math('MULTIPLY', t, 0.8)), 0.9, 0.014)))
    return m


def m_belt_plate(name):
    """The plaques of an official's belt, which tell his rank: black horn for most, silver for some, gilt for the few, none of it new or bright."""
    m = new_mat(name)
    b = NB(m.node_tree)
    rnd = b.math('FRACT', b.math('MULTIPLY', b.n('ShaderNodeObjectInfo').outputs['Random'], 13.7))
    n = b.noise(b.coord('Object'), 60.0, 3, 0.6)
    col = b.ramp(rnd, [(0.0, (0.03, 0.026, 0.022)), (0.42, (0.03, 0.026, 0.022)), (0.43, (0.2, 0.19, 0.17)), (0.64, (0.2, 0.19, 0.17)), (0.65, (0.27, 0.16, 0.055)), (1.0, (0.23, 0.13, 0.042))])
    k = b.maprange(n, 0.3, 0.7, 0.6, 1.1)
    b.out(b.principled(base=b.mixc(1.0, col, b.comb(k, k, k), 'MULTIPLY'), metal=b.mixf(b.math('GREATER_THAN', rnd, 0.425), 0.0, 0.45), rough=b.maprange(n, 0.0, 1.0, 0.42, 0.62)))
    return m


def m_hat_black(name):
    """乌纱 black gauze lacquer: dark with a soft sheen that catches lantern light, the crown
    dusted with the evening's snow."""
    m = new_mat(name)
    b = NB(m.node_tree)
    dusted, rough = _dust(b, (0.0045, 0.0045, 0.0055), 0.6, thr=0.55, cover=0.42, scale=30.0)         # (woven: with the sheen of a lacquered box it was brass beside a fire)
    # (hats only: on the boots, which share this black, the flecks looked like a cow's hide)
    hat = b.math('GREATER_THAN', b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))[2], 1.0)
    col = b.mixc(hat, (0.012, 0.012, 0.014), dusted)
    b.out(b.principled(base=col, rough=b.mixf(hat, 0.78, rough), spec=b.mixf(hat, 0.25, 0.12)))           # (boots of black felt and greased hide, not lacquer)
    return m


def m_hat_gauze(name):
    """真青羅: the breadth of dark blue-black gauze behind an ordinary eunuch's cap - matt, thin enough for a
    lamp beyond it to show a little through."""
    m = new_mat(name)
    b = NB(m.node_tree)
    # a ribbon, not hair: a shade lighter than the cap, bound along its edges and hemmed below (UV: across, and along from the cap)
    u, v, _ = b.sep(b.coord('UV'))
    rim = b.math('MAXIMUM', b.math('GREATER_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5)), 0.42), b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.93)), 0.012))
    weave = b.maprange(b.noise(b.comb(b.math('MULTIPLY', u, 6.0), b.math('MULTIPLY', v, 150.0), 0.0), 1.0, 2, 0.6), 0.3, 0.7, 0.75, 1.15)
    base = b.mixc(1.0, b.mixc(rim, (0.05, 0.075, 0.135), (0.11, 0.135, 0.19)), b.comb(weave, weave, weave), 'MULTIPLY')
    p = b.principled(base=base, rough=0.8, sheen=0.05, spec=0.12)
    t = b.n('ShaderNodeBsdfTranslucent', Color=(0.03, 0.036, 0.055, 1.0))
    mx = b.n('ShaderNodeMixShader')
    mx.inputs[0].default_value = 0.3
    b.link(p.outputs[0], mx.inputs[1])
    b.link(t.outputs[0], mx.inputs[2])
    b.out(mx)
    return m


def m_armor(name):
    """Lamellar armour of the 大漢將軍: overlapping rows of small gilt-lacquered iron plates laced
    in red, the gilding rubbed dull on the crown of each plate and dark in the laps."""
    m = new_mat(name)
    b = NB(m.node_tree)
    x, y, z = b.sep(b.attr('rest', 'GEOMETRY', 'Vector'))
    rowf = b.math('DIVIDE', z, 0.031)
    row = b.math('FLOOR', rowf)
    v = b.math('FRACT', rowf)
    # plates about 2 cm wide round the body (88 to the row), each row shifted by half a plate
    ang = b.math('MULTIPLY', b.math('ARCTAN2', x, y), 88 / (2 * math.pi))
    u = b.math('FRACT', b.math('ADD', b.math('ADD', ang, b.math('MULTIPLY', b.math('MODULO', row, 2.0), 0.5)), 40.0))
    du = b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5))
    # each plate hangs with a rounded lower edge over the head of the row below
    edge = b.math('ADD', v, b.math('MULTIPLY', b.math('MULTIPLY', du, du), -1.6))
    lap = b.maprange(edge, 0.0, 0.16, 1.0, 0.0)
    gap = b.math('MAXIMUM', lap, b.maprange(du, 0.44, 0.5, 0.0, 1.0))
    n = b.noise(b.coord('Object'), 26.0, 3, 0.6)
    gilt = b.mixc(n, (0.42, 0.27, 0.09), (0.2, 0.12, 0.045))
    col = b.mixc(gap, gilt, (0.045, 0.016, 0.01))
    # (from a few steps off the rows are a fine shimmer, no longer plate and gap)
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


for _f in (m_puppet, m_puppet_face, m_puppet_glory, m_puppet_scarf, m_puppet_white, m_robe, m_robe_plain, m_robe_dark, m_skin, m_belt_plate, m_hat_black, m_hat_gauze, m_armor, m_buzi, m_cloak, m_linen, m_sash, m_band, m_hemp, m_fur):
    setattr(mats, _f.__name__, _f)


# Footfall for the trample map (fc.snowmap): ('spot', x, y, radius, weight) where people stand,
# ('line', x0, y0, x1, y1, half_width, weight) where they walked.
FOOTFALL = []
WALKED = []           # those of them whose prints are laid man by man (see PRINTS), not scattered by fc.tracks
GROWING = []          # ways beaten during the film: x0, y0, x1, y1, half-width, frames on which the first man passes either end, frames until the last has passed
PRINTS = []           # (n, 4) arrays: x, y, yaw, frame on which the print is made; or with a fifth column, its depth
MELTED = []           # x, y, how far out: bare wet stone round the fires (dressing.braziers)


def _spots(P, rad=0.75, w=1.0):
    for p in np.asarray(P, float).reshape(-1, 3):
        FOOTFALL.append(('spot', float(p[0]), float(p[1]), rad, w))


GAIT_RATE = 2.0                       # steps a second (a cycle of fc.cloth.CYCLE frames is two of them)


def _look_aside(me, a, nod):
    """Turn the head on one walker's own mesh by a (radians, to his left) and bow it by nod, in every pose of his stride."""
    n = len(me.vertices)
    rest = np.zeros(3 * n, np.float32)
    me.attributes['rest'].data.foreach_get('vector', rest)
    z = rest[2::3]
    head = (z > 1.45) & (z < 3.0)                              # (skull, hat and its strip; the hands are marked 9)
    if not head.any():
        return
    w = np.where(z > 1.9, 1.0, np.clip((z - 1.47) / 0.06, 0.0, 1.0))[head][:, None]
    c, s = math.cos(a), math.sin(a)
    R = np.array([(c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)]) @ np.array([(1.0, 0.0, 0.0), (0.0, math.cos(nod), -math.sin(nod)), (0.0, math.sin(nod), math.cos(nod))])
    for block in [me.vertices] + [k.data for k in me.shape_keys.key_blocks]:
        co = np.zeros(3 * n, np.float32)
        block.foreach_get('co', co)
        V = co.reshape(-1, 3)
        H = V[head]
        o = np.array([H[:, 0].mean(), H[:, 1].mean() + 0.02, H[:, 2].min()])
        V[head] = H + w * ((H - o) @ R.T + o - H)
        block.foreach_set('co', V.ravel())
    me.update()


def _gait(ob, f0, f1, period, fl):
    """Walk through frames f0..f1: the eight simulated poses of a stride in turn, blended, once every `period`
    frames, the left heel coming down at frame fl (and every period before and after)."""
    kb = ob.data.shape_keys.key_blocks
    n = cloth.PHASES
    q = period / n
    for k in range(n):
        key = kb[f'w{k}']
        for d, v in ((-1, 0.0), (0, 1.0), (1, 0.0), (n - 1, 0.0)):
            key.value = v
            key.keyframe_insert('value', frame=fl + (k + d) * q)
    for fc in _fcurves(ob.data.shape_keys.animation_data.action):
        if not fc.data_path.startswith('key_blocks'):          # (5.x keeps the object's own curves in the same action)
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        fc.modifiers.new('CYCLES')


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


NEAR = 0.1            # of the picture's height: whoever stands taller than this somewhere in the film is not left standing like a statue
HAND = ('shade', 'beard', 'stoop')          # (poses with a hand to the face: the head is kept still)
_FILM = []


def _close_ups(P, tall=1.75):
    """Which of the points P (n, 3) the film comes so near that a man standing there is seen taller than NEAR, and in which frames he is
    near enough for his movements to be seen: {index: [(first, last), ...]}."""
    from . import shots
    if not _FILM:                                          # the camera of every sixth frame: frames, its axes, its place, the size of a metre at a metre's distance
        path = shots.camera_path()
        for _, f, n in shots.shot_frames():
            fr = np.arange(f, f + n, 6)
            M = np.array([path[k][:3] for k in fr], float)
            _FILM.append((fr, M[:, :, :3], M[:, :, 3], np.array([path[k][3] for k in fr]) / 36.0 * 16 / 9))
    P, big, when = np.asarray(P, float) + (0.0, 0.0, 0.55 * tall), np.zeros(len(P)), {}
    for fr, R, at, size in _FILM:
        q = np.einsum('fpa,fab->fpb', P[None] - at[:, None], R)
        far = np.maximum(-q[..., 2], 0.5)
        high = tall * size[:, None] / far
        edge = 0.5 / size[:, None]                         # (half the picture's height at a metre's distance)
        on = (-q[..., 2] > 0.8) & (np.abs(q[..., 0]) / far < 16 / 9 * edge + 0.05) & (np.abs(q[..., 1]) / far < edge * (1 + 1.2 * high))
        high = np.where(on, high, 0.0)
        big = np.maximum(big, high.max(0))
        for i in np.nonzero(high.max(0) > 0.045)[0]:
            k = np.nonzero(high[:, i] > 0.045)[0]
            when.setdefault(int(i), []).append((int(fr[k[0]]) - 6, int(fr[k[-1]]) + 6))
    return {i: v for i, v in when.items() if big[i] > NEAR}


def _drift(t, r, period):
    """A slow swaying about nought, never quite the same twice."""
    a, b = period * r.uniform(0.85, 1.2, 2) * (1.0, 0.53)
    return 0.62 * np.sin(2 * math.pi * t / a + r.uniform(0, 6.3)) + 0.38 * np.sin(2 * math.pi * t / b + r.uniform(0, 6.3))


def _shifts(t, r, hold, move, home=0.45):
    """One position kept for a while (hold: seconds, from - to), then another within `move` seconds: -1..1, now and then back to nought."""
    q, v = [t[0] - r.uniform(0, hold[1])], [0.0]
    while q[-1] < t[-1]:
        q += [q[-1] + r.uniform(*hold)]
        v += [v[-1]]
        q += [q[-1] + move * r.uniform(0.8, 1.3)]
        v += [0.0 if v[-1] and r.random() < home else r.uniform(0.35, 1.0) * r.choice([-1.0, 1.0])]
    i = np.clip(np.searchsorted(q, t) - 1, 0, len(q) - 2)
    q, v = np.array(q), np.array(v)
    k = np.clip((t - q[i]) / (q[i + 1] - q[i]), 0, 1)
    return v[i] + (v[i + 1] - v[i]) * k * k * (3 - 2 * k)


_TURNED = {}


def alive(C, name, proto, P, turn, S, pc, when, r, stiff=False):
    """Somebody who stands near the lens, as an object of his own: he sways a little, as everyone does, now and then shifts his weight,
    and looks about him.  turn: his lean and his yaw; when: the frames in which he is near; stiff: a guard on his post."""
    ob = bpy.data.objects.new(name, proto.data.copy())
    C.objects.link(ob)
    ob.location, ob.scale, ob.rotation_euler = P, S, turn
    ob['pcol'] = float(pc)
    free = not any(proto.name.startswith(f'proto_official_{k}_') for k in HAND)
    if free:
        a = 0.17 if 'cloaked' in proto.name else 0.2 if stiff else 0.3
        if proto.name not in _TURNED:
            _TURNED[proto.name] = [figures.turned(proto, q).astype(np.float32).ravel() for q in (a, -a)]
        ob.shape_key_add(name='Basis')
        for k, co in zip('lr', _TURNED[proto.name]):
            assert len(co) == 3 * len(ob.data.vertices), (proto.name, len(co) // 3, len(ob.data.vertices))
            kb = ob.shape_key_add(name=k, from_mix=False)
            kb.data.foreach_set('co', co)
            kb.value = 0.0                                  # (5.x adds keys switched on)
    _sway(ob, turn, when, r, 0.45 if stiff else 1.0, ((1.8, 6.5) if not stiff else (5.0, 12.0)) if free else None)
    return ob


def _sway(ob, turn, when, r, small=1.0, look=None):
    """Let somebody who stands there move a little during the frames `when`, about his feet.  look: how long he keeps his head turned one way."""
    ob['fc_alive'] = 1.0                                    # (render_film.py carries him from key frame to key frame like those who walk)
    for f0, f1 in when:
        fr = np.arange(f0, f1 + 6, 6)
        t = fr / 24.0
        lean = np.stack([turn[0] + small * 0.006 * _drift(t, r, 5.0),
                         turn[1] + small * (0.004 * _drift(t, r, 6.5) + 0.016 * _shifts(t, r, (4.0, 11.0), 1.5)),
                         turn[2] + small * (0.018 * _drift(t, r, 9.0) + 0.05 * _shifts(t, r, (5.0, 13.0), 1.3))], 1)
        for f, e in zip(fr, lean):
            ob.rotation_euler = e
            ob.keyframe_insert('rotation_euler', frame=int(f))
        if look:
            way = _shifts(t, r, look, 0.8, 0.6)
            for k, s in (('l', 1.0), ('r', -1.0)):
                key = ob.data.shape_keys.key_blocks[k]
                for f, v in zip(fr, np.maximum(s * way, 0.0)):
                    key.value = float(v)
                    key.keyframe_insert('value', frame=int(f))


SUNK = 0.045          # how deep a man's boots stand in the snow (the courts are planes whose surface is the top of the snow)
RANKS = ((0.1, 0.24), (0.55, 0.46), (0.85, 0.3))          # pcol of red, blue and green robes, and how many wear each


def _place(C, name, items, r, snow=False):
    """Instance people given as (figure, x, y, z, yaw, mirrored[, colour or None[, size]]): each of his own height and girth, robes by rank.
    snow: they stand in snow that nobody has cleared, their boots sunk in it."""
    by = {}
    if snow:
        from .site import BRAZIERS
        # (on the swept way, and where a fire has melted the ground bare about it, they stand on stone)
        deep = lambda x, y: abs(x) > 5.2 and all(math.hypot(x - bx, y - by_) > 1.75 for bx, by_ in BRAZIERS)
        treads(name + '_tread', [(it[1], it[2], it[3]) for it in items if deep(it[1], it[2])], C)
        items = [(*it[:3], it[3] - (SUNK if deep(it[1], it[2]) else 0.0), *it[4:]) for it in items]
    for it in items:
        by.setdefault(it[0], []).append(it[1:])
    for proto, L in by.items():
        A = np.array([q[:5] for q in L], float)
        n = len(A)
        g, hgt = r.normal(1.005, 0.078, n).clip(0.85, 1.2), r.normal(0.988, 0.06, n).clip(0.855, 1.1)
        S = np.c_[g * np.where(A[:, 4] > 0, -1.0, 1.0), g, hgt]
        if 'townswoman' in proto.name:
            S *= 0.94
        S *= np.array([q[6] if len(q) > 6 else 1.0 for q in L])[:, None]                     # (and children)
        # (nobody who stands about stands plumb: he hangs on one hip, leans to his neighbour or back to look up.  Upright all of them, and all alike, a crowd
        # is a set of chessmen; only the guard is drilled to it)
        lean = 0.012 if 'guard' in proto.name else 0.03
        tx, ty = r.normal(0, lean, n).clip(-0.075, 0.075), r.normal(0, lean, n).clip(-0.075, 0.075)
        Q = _tilted(A[:, 3], tx, ty)
        pc = np.array([RANKS[k][0] for k in r.choice(3, n, p=[w for _, w in RANKS])]) + r.uniform(-0.05, 0.05, n)
        if 'eunuch' in proto.name:
            pc = np.full(n, 0.8 if proto.name.endswith('_1') else 0.2)
        elif 'guard' in proto.name:
            pc = np.full(n, 0.05)
        elif 'townswoman' in proto.name:
            pc = np.where(r.random(n) < 0.75, r.uniform(0.0, 0.19, n), r.uniform(0.21, 0.7, n))
        elif 'townsman' in proto.name:
            pc = r.uniform(0.21, 1.0, n)
        pc = np.array([q[5] if len(q) > 5 and q[5] is not None else c for q, c in zip(L, pc)])
        near = _close_ups(A[:, :3])
        for i, when in near.items():
            alive(C, f'{name}_{proto.name[6:]}_{i}', proto, A[i, :3], (tx[i], ty[i], A[i, 3]), S[i], pc[i], when,
                  rng(int(977 * abs(A[i, 0]) + 131 * abs(A[i, 1])) % 100003), stiff='guard' in proto.name)
        k = [i for i in range(n) if i not in near]
        if k:
            instance(f'{name}_{proto.name[6:]}', proto, A[k, :3], Q[k], S[k], C, attrs={'pcol': pc[k]})


def treads(name, P, C, seed=5):
    """The snow round the feet of people who have stood in it for a while, stamping: trodden down in the middle and pushed up
    in a low broken rim about them."""
    r = rng(seed)
    P = np.asarray(P, float).reshape(-1, 3)
    if not len(P):
        return
    v = r.integers(0, 3, len(P))
    for k in range(3):
        n = int((v == k).sum())
        if n:
            instance(f'{name}_{k}', _tread(k), P[v == k], quat_z(r.uniform(0, 2 * math.pi, n)), np.c_[r.uniform(0.85, 1.2, (n, 2)), r.uniform(0.7, 1.25, n)], C)


def _tread(k):
    key = f'proto_tread_{k}'
    if key in _TREADS:
        return _TREADS[key]
    r = rng(910 + k)
    n = 60
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)

    def round_(lo, hi, waves):
        s = sum(r.normal(0, 1) * np.cos(q * a + r.uniform(0, 6.28)) / q ** 0.6 for q in waves)
        return lo + (hi - lo) * np.clip(0.5 + 0.28 * s, 0, 1)
    rad, high = round_(0.3, 0.37, range(2, 7)), round_(0.0, 0.042, range(2, 22))
    S = [(-0.12, -0.012), (-0.07, 0.1), (-0.035, 0.6), (0.0, 1.0), (0.04, 0.82), (0.09, 0.42), (0.16, 0.12), (0.24, -0.012)]
    V = np.zeros((len(S), n, 3))
    for i, (d, h) in enumerate(S):
        rr = rad + d + r.normal(0, 0.008, n)
        V[i] = np.stack([rr * np.cos(a), 0.9 * rr * np.sin(a), high * h * r.uniform(0.75, 1.2, n) if h > 0 else np.full(n, h)], 1)
    F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(len(S) - 1) for j in range(n)]
    mb = MB()
    mb.add(V.reshape(-1, 3), F, smooth=True)
    _TREADS[key] = mb.obj(key, [mats.mat('snow_tread')], proto_coll())
    return _TREADS[key]


_TREADS = {}

# how people stand together: (pose, right, ahead, turned) - metres and radians from a point facing what they
# look at, a positive turn being to the left
PARTIES = [
    (('point', 0.0, 0.0, 0.1), ('gaze', -0.86, -0.12, 0.05), ('cold', 0.92, -0.3, 0.35)),
    (('talk', 0.6, 0.0, 0.55), ('beard', -0.62, 0.16, -0.6)),                   # (far enough apart that no hand seems to meet the other's)
    (('old', 0.0, 0.0, 0.0), ('ear', 0.7, -0.08, 0.4)),
    (('cloaked', -0.44, 0.0, -0.1), ('cloaked2', 0.46, -0.16, 0.25)),
    (('behind', 0.0, 0.0, 0.0),),
    (('stout', 0.0, 0.0, 0.0), ('ear', 0.76, -0.06, 0.3), ('gong', -0.95, -0.28, -0.15)),
    (('gaze', -0.42, 0.0, 0.1), ('gong', 0.5, -0.12, 0.15)),
    (('behind', 0.0, 0.2, 0.0), ('cold', 0.95, 0.0, 0.2), ('talk', -0.95, 0.15, -0.95), ('gong', -1.75, 0.1, -1.7)),
    (('cold', -0.4, 0.05, -0.35), ('talk', 0.55, 0.0, 0.8), ('cloaked', 0.1, -0.85, 0.0)),
    (('beard', 0.0, 0.0, 0.1), ('point', 0.9, 0.1, 0.25)),
    # one of them turned round to the others with something to tell: his face is toward whoever comes up behind
    (('talk', 0.5, 0.95, 2.7), ('behind', -0.42, 0.0, -0.25), ('cold', 0.6, -0.15, 0.3)),
    (('gong', -0.25, 1.0, -2.65), ('beard', 0.42, 0.1, 0.35), ('cloaked', -0.7, 0.0, -0.3)),
    # seven or eight round one who knows the story of the pictures; a father of the court and the two who hold back for him
    (('point', 0.0, 1.35, 2.2), ('gaze', -0.95, 0.35, -0.5), ('behind', -0.3, -0.15, -0.1), ('talk', 0.55, 0.0, 0.25), ('cloaked2', 1.3, 0.5, 0.9), ('stout', -1.55, -0.25, -0.35), ('ear', 1.15, -0.45, 0.3)),
    (('old', 0.0, 0.0, 0.15), ('cloaked2', -0.7, -0.66, -0.5), ('belt', 0.72, 0.44, 1.45), ('cold', 2.75, -0.35, 1.1)),
    # 14: one with an arm about his friend's shoulders, a third at his ease beside them
    (('arm', 0.29, 0.0, 0.0), ('gaze', -0.31, 0.04, 0.05), ('belt', -1.22, -0.12, 0.3)),
    # 15: two who have just met bow to each other over joined sleeves, a companion waits
    (('yi', 0.8, 0.0, 1.45), ('yi', -0.8, 0.12, -1.4), ('gong', 1.75, -0.3, 0.9)),
    # 16: a man stoops to a boy, who shows him where to look
    (('stoop', 0.42, -0.12, 0.45), ('boy', -0.24, 0.3, 0.05), ('behind', -1.0, -0.35, 0.1)),
    # 17: a storyteller, arms flung wide, with his back to the mountain; those round him laugh, listen, press in
    (('wide', 0.0, 1.0, 2.75), ('stout', -0.72, 0.1, -0.45), ('ear', 0.62, -0.15, 0.2), ('cold', 1.15, 0.2, 0.75), ('crane', -0.05, -0.3, 0.0), ('boy2', -0.95, 0.75, -0.9)),
    # 18: one pressing forward, one with a hand over his eyes, a boy between them
    (('crane', 0.42, 0.22, 0.0), ('shade', -0.44, -0.05, 0.1), ('boy2', -0.02, 0.5, 0.0)),
    # 19, 20: families of the town - the smallest rides on his father's shoulders, over all the hats
    (('dad2', 0.0, 0.0, 0.05), ('wife4', 0.78, -0.08, 0.3), ('boy2', -0.52, 0.4, -0.1)),
    (('dad0', 0.0, 0.0, 0.0), ('dad1', 1.05, 0.12, 0.35), ('wife0', -0.74, -0.12, -0.25), ('point', 1.95, -0.3, 0.5)),
]
# who stands where in a crowd that presses to see: at the front, in the thick of it, and at the back on their toes
FRONT = (('gaze', 0.17), ('behind', 0.1), ('point', 0.2), ('belt', 0.1), ('shade', 0.13), ('cold', 0.07), ('stout', 0.06), ('old', 0.04), ('boy', 0.07), ('boy2', 0.06), ('dad0', 0.03))
THICK = (('cold', 0.1), ('shade', 0.16), ('point', 0.2), ('gong', 0.08), ('gaze', 0.1), ('beard', 0.06), ('cloaked', 0.06), ('cloaked2', 0.07), ('talk', 0.07), ('crane', 0.1), ('dad0', 0.05), ('dad1', 0.05), ('dad2', 0.03))
BACK = (('crane', 0.3), ('point', 0.2), ('shade', 0.14), ('talk', 0.12), ('cloaked2', 0.07), ('gaze', 0.08), ('ear', 0.05), ('cloaked', 0.04), ('dad0', 0.06), ('dad1', 0.06), ('dad2', 0.05))


def _who(nm, r):
    if nm.startswith(('dad', 'wife')):
        r.random()
        return figures.father(int(nm[3:])) if nm[0] == 'd' else figures.townsman(int(nm[4:]), True)
    return figures.boy(int(nm[3:] or 1) - 1) if nm.startswith('boy') else figures.official(nm, 0 if nm in ONE else int(r.random() < 0.5))


TOWN = {'gaze': 4, 'point': 6, 'crane': 7, 'shade': 8, 'talk': 1, 'ear': 5, 'stout': 2, 'wide': 9, 'walk': 3, 'cloaked2': 1, 'beard': 1}     # which townsman stands as which official does


def townsfolk(own, r, share=1.0, women=0.45):
    """Of a group of officials make one of people of the town: from the tenth year of 永樂 on "officials and people were let come before the 午門 to see the
    lantern mountain, and so every year" (黃瑜, 雙槐歲鈔).  Women go out that night in white silk, and the children come too.  (All in robes of office, the
    crowd was one dark fence from end to end.)"""
    out = []
    for it in own:
        nm = it[0].name.split('_')[2] if it[0].name.startswith('proto_official_') else ''
        if not nm or nm in ('yi', 'arm', 'stoop', 'old') or r.random() > share:       # (two who bow to one another, or stand arm in arm, are left as they are)
            out.append(it)
            continue
        w = r.random() < women
        out.append((figures.townsman(TOWN.get(nm, 0), w), *it[1:6]))
        if r.random() < (0.3 if w else 0.1):                # a child at her side
            a = it[4] + r.choice([-1, 1]) * r.uniform(1.2, 1.9)
            out.append((figures.townsman(int(r.choice([0, 1, 4])), r.random() < 0.4), it[1] + 0.52 * math.sin(a), it[2] - 0.52 * math.cos(a), it[3], it[4] + r.normal(0, 0.3), it[5], None, float(r.uniform(0.58, 0.76))))
    return out


ONE = ('shade', 'yi', 'crane', 'arm', 'wide', 'belt', 'stoop')          # (poses kept in one likeness)


def press(x, y, target, n, r, wide=2.2, deep=1.25):
    """n people pressing forward to see `target` from about (x, y): shoulder to shoulder and half behind one another, loose at the edges, heads up."""
    a = float(_face(np.array([(x, y)]), target)[0])
    f = np.array([math.sin(a), -math.cos(a)])
    rt = np.array([f[1], -f[0]])
    Q = []
    for _ in range(n * 40):
        t, q = r.uniform(0, 2 * math.pi), math.sqrt(r.random())
        u, v = wide * q * math.cos(t), deep * q * math.sin(t)
        if all(((u - b) / 0.6) ** 2 + ((v - c) / 0.52) ** 2 > 1.0 for b, c in Q):
            Q.append((u, v))
            if len(Q) == n:
                break
    out = []
    for i, (u, v) in enumerate(Q):
        names, w = zip(*(FRONT if v > 0.38 * deep else BACK if v < -0.4 * deep else THICK))
        nm = names[int(r.choice(len(names), p=np.array(w) / sum(w)))]
        yaw = a + r.normal(0, 0.2) - 0.1 * u / wide
        if nm in ('talk', 'ear', 'cloaked2', 'beard') and len(Q) > 1:                    # he has turned to the man beside him
            j = min((j for j in range(len(Q)) if j != i), key=lambda j: (Q[j][0] - u) ** 2 + (Q[j][1] - v) ** 2)
            d = rt * (Q[j][0] - u) + f * (Q[j][1] - v)
            yaw = math.atan2(d[0], -d[1]) + r.normal(0, 0.25)
        p = np.array([x, y]) + rt * u + f * v
        out.append((_who(nm, r), float(p[0]), float(p[1]), 0.0, yaw, int(r.random() < 0.5)))
    return out


# three men at the fire nearest the way, as chance has set them and not as for a picture: a blue robe bent over the coals with
# his back half to whoever comes up the way, a red one across from him holding out one hand, and an old man in cloak and hood who
# stays a step behind and has something to say to the second.  Between the two the flames stand clear against the snow
WARMING = (('warm', 3.72, 1.3, 0.0, 0, 1), ('warm2', -0.3, 1.36, 0.06, 0, 0), ('cold', 2.25, 1.7, -0.42, 1, 2))        # (seen from the south-west: one from behind, one from the side, one across the fire with his face to us - in a cloak and turned away he was a sack)


def round_fire(x, y, r, who, gap=None):
    """Men about a brazier at (x, y): who = [(figure, bearing seen from the fire, how far off, turned[, look, robe])], all facing
    it; look as in figures.official, robe 0 red, 1 blue, 2 green."""
    out = []
    for nm, a, d, da, *own in who:
        a, d = a + r.normal(0, 0.06), d + r.normal(0, 0.04)
        px, py = x + d * math.cos(a), y + d * math.sin(a)
        look, mir = int(r.random() < 0.5), int(r.random() < 0.5)
        out.append((figures.official(nm, own[0] if own else look), px, py, 0.0, a - math.pi / 2 + da, mir) + ((RANKS[own[1]][0],) if own else ()))
        FOOTFALL.append(('spot', px, py, 0.7, 0.9))
    return out


def came(P, places, r, spread=0.42):
    """The tracks of a party that walked together along the points P, each man to the place where he stands: laid boot by boot
    and unbroken, from the beaten way they turned off to under his feet."""
    from . import tracks
    P, k = np.asarray(P, float), len(places)
    for i, (x, y) in enumerate(places):
        q = tracks.along(np.vstack([P, [(x, y)]]), (i - (k - 1) / 2) * spread + r.normal(0, 0.12), r, step=r.uniform(0.5, 0.6), home=True)
        PRINTS.append(np.c_[q[:, :3], np.full(len(q), -1e6), np.maximum(q[:, 3], 0.6)])
    end = np.mean(np.asarray(places, float), 0)
    for a, b in zip(P, np.vstack([P[1:], end])):
        FOOTFALL.append(('line', float(a[0]), float(a[1]), float(b[0]), float(b[1]), 0.3 + 0.16 * k, 0.26))
        WALKED.append(FOOTFALL[-1])


def party(x, y, target, kind, r, z=0.0, turn=0.0, loose=1.0):
    """The people of PARTIES[kind] standing at (x, y) and looking toward target.  loose: how much wider apart than written there."""
    a = float(_face(np.array([(x, y)]), target)[0]) + turn
    f = np.array([math.sin(a), -math.cos(a)])               # the way they face
    rt = np.array([f[1], -f[0]])
    mir = r.random() < 0.5
    out = []
    for (nm, dx, dy, da) in PARTIES[kind]:
        if mir:
            dx, da = -dx, -da
        q = np.array([x, y]) + rt * (loose * dx + r.normal(0, 0.05)) + f * (loose * dy + r.normal(0, 0.06))
        out.append((_who(nm, r), float(q[0]), float(q[1]), z, a + da + r.normal(0, 0.08), 1 if mir else 0))
    return out


def crowd(C, name, P, target, seed, kind='official', yaw_sd=0.35, talk=0.35):
    """A loose crowd facing `target`, some turned to talk to a neighbour."""
    r = rng(seed)
    P = np.asarray(P, float)
    n = len(P)
    _spots(P, 1.5, 1.0)
    yaw = _face(P, target) + r.normal(0, yaw_sd, n)
    items = []
    names = ['gong', 'cold', 'gaze', 'behind', 'beard', 'stout', 'cloaked', 'cloaked2', 'old', 'point', 'ear']
    w = np.array([0.15, 0.16, 0.17, 0.1, 0.1, 0.06, 0.07, 0.07, 0.04, 0.06, 0.02])
    for i in range(n):
        if kind == 'eunuch':
            items.append((figures.eunuch(r.choice(['eunuch', 'eunuch', 'reach', 'tray']), int(r.random() < 0.35)), *P[i], yaw[i], int(r.random() < 0.5)))
            continue
        nm = names[int(r.choice(len(names), p=w / w.sum()))]
        if r.random() < talk:                               # turned to the nearest man
            d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
            d[i] = 1e9
            yaw[i] = _face(P[i:i + 1], P[int(np.argmin(d))])[0] + r.normal(0.1, 0.2)
            nm = r.choice(['talk', 'talk', 'beard', 'gong', 'cold'])
        items.append((figures.official(nm, int(r.random() < 0.5)), *P[i], yaw[i], int(r.random() < 0.5)))
    _place(C, name, items, r)


def guards(C, name, P, yaw, seed=21):
    """Guards stand to attention, but men: each turned and leaning a little his own way, of his
    own build, some with the halberd on the other side."""
    r = rng(seed)
    P = np.asarray(P, float)
    _spots(P, 0.6, 0.8)
    # (nobody stands four hours in the snow without stamping his feet and walking three paces up and down by his post)
    r2 = rng(seed + 5000)
    for (x, y, z), a in zip(P, yaw):
        if z < 0.5:
            u, v = float(a) + math.pi / 2 + r2.normal(0, 0.25), r2.uniform(1.0, 2.3)
            c, s = math.sin(u), -math.cos(u)
            FOOTFALL.append(('line', x - c * v, y - s * v, x + c * v * r2.uniform(0.5, 1.0), y + s * v * r2.uniform(0.5, 1.0), 0.34, 0.42))
            FOOTFALL.append(('spot', x + r2.normal(0, 0.25), y + r2.normal(0, 0.25), r2.uniform(0.8, 1.2), 0.6))
    # (six in ten have been given a cloak, and all of those up on the terraces: it is the small hours, and freezing hard)
    _place(C, name, [(figures.guard(int(r.random() < 0.62 or q[2] > 5.0)), *q, float(a) + r.normal(0, 0.16), int(r.random() < 0.35)) for q, a in zip(P, yaw)], r)


def from_below(C, L, name, P, power=14.0):
    """What the lit floor and the wall opposite throw back, on the few guards the camera comes close to: P = [(x, y, z, yaw)].  A broad, weak lamp breast
    high, a step and a half before each man, that nobody but people can see.  (Every lantern hangs above them: under the rim of a helmet a face was a black
    hole; from knee height it was the skirts that shone.)"""
    from . import dressing
    for i, (x, y, z, t) in enumerate(P):
        lt = bpy.data.lights.new(f'{name}_{i}_own', 'POINT')
        lt.energy, lt.color, lt['deep'] = power, (1.0, 0.62, 0.31), True
        lt.shadow_soft_size = 0.3
        dressing.unmet(lt)
        o = bpy.data.objects.new(lt.name, lt)
        L.objects.link(o)
        o.location = (x + 1.3 * math.sin(t), y - 1.3 * math.cos(t), z + 1.35)
        o.light_linking.receiver_collection = C


def lamplighters(posts, r):
    """From the swept way out to every lamp mast, and to each guard who stands in the snow beside it: one line of steps, there and
    back, and a trodden place at the foot."""
    from . import dressing, tracks
    for (x, y), hw, w, rad in [(p, 0.34, 0.5, 1.15) for p in dressing.FEET] + [(p[:2], 0.28, 0.42, 0.0) for p in posts]:
        if not 5.5 < abs(x) < 60.0:
            continue
        s, far = (1.0 if x > 0 else -1.0), abs(x) - 5.0
        a = (s * 4.9, y + r.normal(0, 0.12) * far - 0.1 * far)
        m = (s * (4.9 + 0.55 * far), 0.42 * a[1] + 0.58 * y + r.normal(0, 0.05) * far)
        FOOTFALL.append(('line', a[0], a[1], m[0], m[1], hw, w))
        FOOTFALL.append(('line', m[0], m[1], float(x), float(y), hw, w))
        # boot by boot, out and back, a little beside one another, and a few steps to and fro where he has stood
        for k in range(2):
            q = tracks.along(np.array([a, m, (float(x), float(y))])[::1 - 2 * k], r.normal(0.0, 0.16) + 0.2 * (k - 0.5), r, step=r.uniform(0.52, 0.64), home=k == 0)
            PRINTS.append(np.c_[q[:, :3], np.full(len(q), -1e6), np.maximum(q[:, 3], 0.6)])
        n = 9 if rad else 14
        t, d = r.uniform(0, 2 * math.pi, n), 0.35 + 0.75 * np.sqrt(r.random(n))
        PRINTS.append(np.c_[x + d * np.cos(t), y + d * np.sin(t), r.uniform(0, 2 * math.pi, n), np.full(n, -1e6), r.uniform(0.6, 1.0, n)])
        if rad:
            FOOTFALL.append(('spot', float(x), float(y), rad, 0.8))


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


def procession(C, L, name, start, heading, n, frames, speed=1.0, spacing=2.0, files=(-1.6, 1.6), z=0.0, power=11.0, seed=0, rank=0, who='bearer', bow=0.0, poles=None, drill=False, back=(45.0, 70.0)):
    """Files of lantern bearers (or, who='official', of officials in twos) walking from `start` along `heading` (radians, 0 = +y) over the frame range,
    each at his own pace and with his own pole; each lantern carries a small warm point light.
    bow: how far to the right of their line the trail behind them lies sixty metres back - nobody crosses a court as if by a ruler.
    poles: which of the ways to carry a lantern (figures.POLES) are to be seen among them, if not all.
    drill: they go in ranks, abreast, all with the same red band about the waist, the men of a rank with the same pole."""
    from . import dressing
    r, own = rng(seed), rng(seed + 9100)
    turn = rng(seed + 77).uniform(0, 2 * math.pi)

    def bent(t):
        """Sideways offset of the trail t metres along the line (0 where the first man starts, less behind him)."""
        q = np.minimum(np.asarray(t, float), 0.0) / -60.0
        return bow * q ** 1.6 + 1.3 * np.sin(q * 7.0 + turn) * np.clip(q * 3.0, 0, 1) * (bow != 0)
    f0, f1 = frames
    d = np.array([-math.sin(heading), math.cos(heading), 0.0])
    side = np.array([d[1], -d[0], 0.0])
    yaw = heading + math.pi                 # (a figure's front is its local -y)
    out = []
    last = []
    for i in range(n):
        for fx in files:
            v = int(r.choice([k for k in poles or range(len(figures.POLES)) if k not in last[-3:] or poles]))        # no two alike near each other
            if drill:
                v = poles[(2 * i + (fx > 0)) % len(poles)]
            last.append(v)
            proto = figures.bearer(v, rank) if who == 'bearer' else figures.walker(v % 3)
            ob = bpy.data.objects.new(f'{name}_{i}_{"L" if fx < 0 else "R"}', proto.data.copy())    # (his own shape keys)
            C.objects.link(ob)
            ob['pcol'] = (0.8 if rank else 0.2) if who == 'bearer' else float(r.choice([k for k, _ in RANKS]))
            if drill and own.random() < 0.7:
                ob['livery'] = 0.65
            ob.rotation_euler = (0, 0, yaw + r.normal(0, 0.05))
            mir = fx > 0 or (fx == 0 and r.random() < 0.5)
            if drill and own.random() < 0.3:                       # (one in three has his pole on the other side)
                mir = not mir
            hs = r.uniform(0.95, 1.05) if not drill else r.uniform(0.92, 1.065)
            if who == 'bearer':                                    # one looks at his feet, one at his lantern, one at the gate they are coming to
                _look_aside(ob.data, float(np.clip(r.normal(0, 0.24), -0.5, 0.5)), float(r.uniform(-0.04, 0.2)))
            wide = own.uniform(0.92, 1.12)                          # thin ones and stout ones
            ob.scale = ((-hs if mir else hs) * wide, hs * wide, hs * r.uniform(0.98, 1.02))        # each file carries its poles out to its own side
            # not drilled soldiers: the gaps close and open, a man walks a little out of his file
            loose = 0.55 if drill else 1.0                          # (drilled or not, nobody walks along a ruler)
            p0 = np.array(start, float) + d * (-i * spacing + loose * r.normal(0, 0.2 * spacing) + (0.5 * spacing if fx > 0 and not drill else 0.0)) + side * (fx + loose * r.normal(0, 0.2))
            p0[2] = z - (0.6 * SUNK if z == 0 and abs(start[0]) > 5.2 else 0.0)          # (walking, they tread it down a little less)
            sp = speed
            period = cloth.CYCLE * r.uniform(0.95, 1.06)          # his own cadence at the common pace: shorter men take more steps
            fl = f0 + period * ((0.382 * len(last) + turn / 6.283 + r.uniform(-0.05, 0.05)) % 1.0)      # a frame on which his left heel comes down (never in step with his neighbours)
            pe = p0 + d * sp * (f1 - f0) / 24.0
            # they came up this way: each man's own line of prints behind him, wandering a little and
            # broken where he stepped wide - not a ruled pair of ruts
            ts = np.linspace(-r.uniform(*back), float(np.dot(pe - p0, d)), 10)            # (back: as far as nothing stands in their way)
            lat = r.normal(0, 0.6, len(ts))
            lat[-2:] = 0.0
            lat = lat + bent(ts - i * spacing)
            for k in range(len(ts) - 1):
                if k < len(ts) - 3 and r.random() < 0.2:
                    continue
                a_ = p0 + d * ts[k] + side * lat[k]
                b_ = p0 + d * ts[k + 1] + side * lat[k + 1]
                FOOTFALL.append(('line', float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), 0.42, 0.2 if 3 <= n * len(files) <= 4 else 0.38))      # (the trails of a small party, one on the other, were a grey smear across the court)
                WALKED.append(FOOTFALL[-1])
            # his own prints: an old line up to where he stands, and from there one wherever and whenever a
            # heel comes down - a foot lands `reach` ahead of the hips, left and right in turn
            step = sp * period / 48.0
            reach = 0.27 * hs
            k0 = int(math.floor((ts[0] - sp * (fl - f0) / 24.0) / step))
            k1 = int(math.ceil((ts[-1] - sp * (fl - f0) / 24.0) / step)) if f1 > f0 else 0
            kk = np.arange(k0, k1 + 1)
            s_ = sp * (fl - f0) / 24.0 + kk * step                 # where his hips are at each footfall
            left = np.where(kk % 2 == 0, -1.0, 1.0) * (-1.0 if mir else 1.0)
            jit = np.where(s_ < 0, 1.0, 0.25)
            lt_ = np.interp(s_, ts, lat) + 0.085 * left * hs + r.normal(0, 0.015, len(s_)) * jit
            sp_ = s_ + reach + r.normal(0, 0.02, len(s_)) * jit
            xy = p0[None, :2] + d[None, :2] * sp_[:, None] + side[None, :2] * lt_[:, None]
            PRINTS.append(np.c_[xy, heading - left * r.uniform(0.05, 0.18) + r.normal(0, 0.05, len(s_)),
                                np.where(s_ < 0.02, -1e6, f0 + 24.0 * s_ / sp)])
            if i == 0 and fx == files[0]:
                # and the lane the whole procession scuffed between and around its files
                c0 = np.array(start, float) + side * float(np.mean(files))
                tail = n * spacing + max(back[1] - 10.0, 1.0)
                a_ = c0 - d * tail
                b_ = c0 + d * speed * (f1 - f0) / 24.0
                hw = (max(files) - min(files)) / 2 + 0.9
                far, last_ = -tail, -((n - 1) * spacing + 0.6)
                q = np.linspace(far, 0.0, 12) if bow else np.array([far, 0.0])
                q = np.r_[q[q < last_ - 0.5], last_, q[q > last_ + 0.5]]
                way = [c0 + d * t + side * float(bent(t)) for t in q] + [b_]
                for t, a_, b_ in zip(np.r_[q, 1.0], way[:-1], way[1:]):
                    FOOTFALL.append(('line', float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), hw, 0.45))
                    WALKED.append(FOOTFALL[-1])
                    if t < last_ and n * len(files) > 3:        # and behind the last of them the snow is broken up (three men in a line leave their prints, no lane: from the air that was a crack across the court)
                        FOOTFALL.append(('line', float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), max(0.55, hw - 0.55), min(0.8, 0.44 + 0.03 * n * len(files))))
                if n * len(files) >= 10:                         # a long train of them breaks it up as they go, from under the last man to where the first one gets to
                    a_, b_ = c0 + d * last_, c0 + d * speed * (f1 - f0) / 24.0
                    ta, tb = f0 + 24.0 * last_ / speed, float(f1)
                    GROWING.append((float(a_[0]), float(a_[1]), float(b_[0]), float(b_[1]), max(0.55, hw - 0.2), ta, tb, -24.0 * last_ / speed))
            for f in sorted({1, f0, f1}):       # stand still until f0, then walk
                ob.location = tuple(p0 + d * sp * max(f - f0, 0) / 24.0)
                ob.keyframe_insert('location', frame=f)
            if ob.animation_data and ob.animation_data.action:
                for fc in _fcurves(ob.animation_data.action):
                    for k in fc.keyframe_points:
                        k.interpolation = 'LINEAR'
            _gait(ob, f0, f1, period, fl)
            out.append(ob)
            if who != 'bearer':
                continue
            lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
            lt.energy = power * r.uniform(0.8, 1.2)
            lt.color = dressing.LIGHT_COLORS['red']
            lt.shadow_soft_size = 0.13
            dressing.unmet(lt)
            lo = bpy.data.objects.new(ob.name + '_L', lt)
            L.objects.link(lo)
            lo.parent = ob
            lo.location = figures.lantern_pos(v)
            # (a globe carried low burnt a small hot patch into the snow, one held over his head left nothing at all: the taller the pole, the bigger the candle)
            lt.energy *= min(1.3, max(0.66, (lo.location.z / 1.7) ** 0.7))
            lo['base_energy'] = lt.energy
            for_people(lo, C, L)
            if drill and i == n - 1:                                # every man's back is lit by the lantern behind him, but the last man's: he was a black cut-out before the rest
                b = for_people(lo, C, L, k=1.1)
                b.name = ob.name + '_L_back'
                b.location = (0.55 * (1.0 if mir else -1.0), 1.9, 1.9)
    return out


FOR_PEOPLE = 1.6        # how much of a carried lantern's light, over and above its own, falls on the people alone


def for_people(lo, C, L, k=None, near=None, col=None):
    """A second lamp in the place of the lamp lo that lights only the people (all that is in the collection C).  A lantern an arm's length off lights
    a man's cap and shoulders ten times as strongly as the snow at his feet; but his gown is dark blue, blue gives back little of an orange light,
    and what was left was the grey of the moon: men who looked pasted in beside their own lanterns."""
    lt = lo.data.copy()
    lt.name = lo.data.name + '_own'
    lt.energy *= FOR_PEOPLE if k is None else k
    if col:                                                # (as deep as given: look.apply pales the others, for the snow's sake)
        lt.color, lt['deep'] = col, True
    if 'base_energy' in lt:
        lt['base_energy'] = lt.energy
    o = bpy.data.objects.new(lo.name + '_own', lt)
    L.objects.link(o)
    o.parent, o.location = lo.parent, lo.location
    if near is not None:
        near(lt)
    o.light_linking.receiver_collection = C
    return o


def attendants(C, L, name, P, target, seed, power=9.0, sd=0.5):
    """Static eunuch attendants standing among the crowd with hand lanterns (real objects, each
    with its lantern light), so the knots of officials are lit warm from within."""
    from . import dressing
    r = rng(seed)
    P = np.asarray(P, float)
    yaw = _face(P, target) + r.normal(0, sd, len(P))
    _spots(P)
    near = _close_ups(P)
    for i, (p, y) in enumerate(zip(P, yaw)):
        v = (i * 5 + int(r.integers(0, 2)) + 4) % len(figures.POLES)
        ob = bpy.data.objects.new(f'{name}_{i}', figures.bearer(v).data)
        C.objects.link(ob)
        ob['pcol'] = 0.2
        ob.scale = (r.choice([-1.0, 1.0]), 1.0, 1.0)
        ob.location = tuple(p)
        ob.rotation_euler = (0, 0, y)
        if i in near:
            _sway(ob, (0.0, 0.0, y), near[i], rng(seed * 100 + i), 0.8)
        lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
        lt.energy = power * r.uniform(0.8, 1.2)
        lt.color = dressing.LIGHT_COLORS['red']
        lt.shadow_soft_size = 0.13
        dressing.unmet(lt)
        lo = bpy.data.objects.new(ob.name + '_L', lt)
        L.objects.link(lo)
        lo.parent = ob
        lo.location = figures.lantern_pos(v)
        lo['base_energy'] = lt.energy
        for_people(lo, C, L)


def children(C, L, name, P, target, seed, power=6.0):
    """Children of the town, each with a small lantern on a stick, as they carry them through the streets on this night: P = [(x, y, turned)]."""
    from . import dressing
    r = rng(seed)
    yaw = _face(np.array([(x, y, 0.0) for x, y, _ in P]), target)
    for i, ((x, y, da), a) in enumerate(zip(P, yaw)):
        s, mir = float(r.uniform(0.56, 0.7)), float(r.choice([-1.0, 1.0]))
        ob = bpy.data.objects.new(f'{name}_{i}', figures.bearer(4).data)
        C.objects.link(ob)
        ob['pcol'] = float(r.choice([0.8, 0.2, 0.8]))
        ob.scale, ob.location, ob.rotation_euler = (mir * s, s, s), (x, y, 0.0), (0.0, 0.0, float(a) + da)
        FOOTFALL.append(('spot', x, y, 0.8, 0.8))
        lt = bpy.data.lights.new(ob.name + '_L', 'POINT')
        lt.energy, lt.color, lt.shadow_soft_size = power * r.uniform(0.8, 1.2), dressing.LIGHT_COLORS['red'], 0.1
        dressing.unmet(lt)
        lo = bpy.data.objects.new(ob.name + '_L', lt)
        L.objects.link(lo)
        lo.parent, lo.location = ob, figures.lantern_pos(4)
        lo['base_energy'] = lt.energy
        for_people(lo, C, L)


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


# the lane trodden up from the side openings of the 端門 toward the lantern mountain, on the east side (the west's is its mirror image)
UP = [(14.0, -849.0), (13.4, -826.0), (11.4, -801.0), (12.6, -776.0), (10.8, -750.0), (12.2, -724.0), (10.4, -700.0), (11.6, -680.0), (9.8, -660.0), (8.4, -646.0)]


def gate_ways():
    """The snow round the lantern mountain, trodden since dusk by all who have come to see it (into FOOTFALL)."""
    def way(P, hw, w):
        for (xa, ya), (xb, yb) in zip(P[:-1], P[1:]):
            FOOTFALL.append(('line', xa, ya, xb, yb, hw, w))
    # everyone has walked round it: a trodden ring about its foot
    way([(20.0 * math.cos(t), -628 + 10.5 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 41)], 2.4, 0.5)
    # and they came out through the side openings of the 午門: a road trodden down to it on either hand, others bending off to those who
    # stand farther out, and from the corner doors a way to join them
    for sx in (-1, 1):
        way([(sx * 13.0, -507.5), (sx * 12.4, -530.0), (sx * (13.6 + 0.8 * sx), -556.0), (sx * 12.3, -583.0), (sx * 10.6, -603.0), (sx * 12.0, -615.0)], 2.1, 0.86)
        way([(sx * 13.4, -512.0), (sx * (17.0 + sx), -531.0), (sx * 21.5, -557.0), (sx * (20.0 - 2 * sx), -588.0), (sx * 19.0, -613.0)], 1.15, 0.72)
        way([(sx * 39.0, -511.0), (sx * 35.5, -526.0), (sx * (26.0 - sx), -549.0), (sx * 15.4, -574.0), (sx * 11.5, -596.0)], 1.0, 0.7)
        way([(sx * 13.0, -510.0), (sx * 24.0, -512.6), (sx * 40.0, -512.0)], 0.9, 0.68)                    # (along the foot of the wall)
        way([(sx * 13.6, -533.0), (sx * 9.0, -556.0), (sx * 5.8, -574.0), (sx * 5.6, -606.0)], 0.7, 0.5)
        way([(sx * 13.0, -530.0), (sx * 22.0, -566.0), (sx * 30.0, -600.0)], 0.8, 0.5)
    # the lanes trodden up from the side openings of the 端門, thinning as people leave them
    # (beaten all the way to the crescent under the mountain: a track that gives out half way was a row of patches)
    for sx in (-1, 1):
        for i, ((xa, ya), (xb, yb)) in enumerate(zip(UP[:-1], UP[1:])):
            FOOTFALL.append(('line', sx * xa, ya, sx * xb, yb, 1.75 - 0.08 * i, 0.82 - 0.012 * i))
        FOOTFALL.append(('line', sx * 14.0, -852.0, sx * 5.0, -842.0, 0.8, 0.4))


def opening(C, L, Y, s1, s2):
    """正陽門, as the film opens: twos and threes making their way through the market and along the wide street with a lantern, up from the side
    gates of the 甕城 to the great one, and the watch on the city's wall.  s1: the frames of the shot, s2: of it and the next (for those whom the camera still sees
    when it has come down to the avenue)."""
    from .site import WARD, WARD_GATE, CITY_WALL
    wd = {'x': WARD['X'] - 9.5, 'y': WARD_GATE}
    for k, (nm, x, y, hd, n_, sp_, lamp) in enumerate((
            ('mk1', -58.0, -1921.4, -math.pi / 2, 2, 0.7, 0), ('mk2', 61.0, -1920.8, math.pi / 2, 1, 0.8, 1), ('mk3', 22.0, -1897.6, -math.pi / 2, 2, 0.62, 0), ('mk4', -20.0, -1896.8, math.pi / 2, 1, 0.75, 1),
            ('mk5', 47.0, -1873.4, math.pi / 2, 2, 0.66, 0), ('mk6', -3.4, -1933.0, 0.0, 2, 0.85, 1), ('mk7', 3.6, -1868.0, math.pi, 1, 0.8, 0), ('mk8', -5.8, -1889.0, math.pi, 2, 0.72, 0),
            ('st1', 96.0, -1862.0, -math.pi / 2, 1, 0.95, 1), ('st2', 150.0, -1863.6, math.pi / 2, 2, 0.9, 1), ('st3', -92.0, -1862.6, math.pi / 2, 1, 0.9, 1), ('st4', -171.0, -1861.8, -math.pi / 2, 2, 0.95, 1),
            ('st5', 118.0, -1941.0, math.pi / 2, 1, 0.9, 1), ('st6', -104.0, -1941.8, -math.pi / 2, 1, 0.85, 1),
            # (late clerks on the avenue beyond, in the shadow of the gallery, each with his own small light on the snow)
            ('av1', 24.0, -1774.0, 0.12, 1, 0.9, 1), ('av2', 17.5, -1716.0, math.pi, 2, 0.8, 1), ('av3', 28.5, -1655.0, 0.0, 1, 0.9, 1), ('av4', 21.0, -1571.0, 0.35, 1, 0.85, 1),
            ('av5', -23.0, -1690.0, 0.0, 2, 0.85, 1), ('av6', 27.0, -1488.0, math.pi, 1, 0.9, 1),
            ('wd1', wd['x'], wd['y'], 1.02, 2, 0.8, 1), ('wd2', -wd['x'] + 9.0, wd['y'] + 5.0, -0.7, 1, 0.75, 1), ('wd3', 4.0, wd['y'] + 27.0, 0.12, 1, 0.7, 0))):
        q = (x, y, 0.0)
        sd = 210 + 7 * k
        bk = {'mk': (8.0, 14.0), 'st': (45.0, 70.0), 'av': (22.0, 34.0), 'wd': (2.0, 3.0) if nm == 'wd1' else (8.0, 10.0)}[nm[:2]]        # (their prints begin where they came round a corner, not under a house or a wall)
        fr = s2 if nm[:2] == 'av' else s1
        if lamp:                                           # (the one with the lantern a pace and a half ahead)
            procession(C, L, f'Lamp_{nm}', (x - 1.7 * math.sin(hd), y + 1.7 * math.cos(hd), 0.0), hd, 1, fr, speed=sp_, files=(0.0,), power=26.0, seed=sd, back=bk)
        for i_, ob in enumerate(procession(C, L, f'Walk_{nm}', q, hd, n_, fr, speed=sp_, spacing=1.7, files=(-0.45, 0.5), seed=sd + 3, who='official', back=bk)):
            ob['pcol'] = (0.55, 0.62, 0.85, 0.5)[(i_ + k) % 4]                              # (townsfolk's blue and grey)
    for nm, x, hd in (('e', 74.0, -math.pi / 2), ('w', -81.0, math.pi / 2)):
        procession(C, L, f'Watch_wall_{nm}', (x, Y['zhengyang'] + 2.0, 0.0), hd, 2, s1, speed=0.9, spacing=2.2, files=(0.0,), z=CITY_WALL['H'], power=26.0, seed=171 + int(x) % 7)
    # (and two on the wall of the 甕城, in the middle of the first picture)
    procession(C, L, 'Watch_ward', (WARD['X'], WARD_GATE + 10.0, 0.0), 0.0, 2, s1, speed=0.9, spacing=2.2, files=(0.0,), z=WARD['H'], power=26.0, seed=177)


def populate(root, Y):
    """All people in the scene."""
    C = coll('People', root)
    L = coll('People_lights', root)
    r = rng(1644)
    # 1. officials watching the 鳌山 (0,-628): flanking blocks and a block to the south, axis kept clear
    # in knots (bunched toward the 鳌山), one zone pair before the 朝房 fronts at x ±49, one pair
    # south of the 鳌山 outside the lamp posts at x ±9
    for q in (FOOTFALL, WALKED, PRINTS, GROWING, MELTED):
        q.clear()
    gate_ways()
    # the court come to view the 鳌山: not drawn up in ranks but standing about in twos, threes and fours, thick
    # before the mountain and on either flank, thinner behind; everyone has his own patch of trodden snow
    items, spots, A = [], [], []

    def near(x, y, L, d):
        return any((x - a) ** 2 + (y - b) ** 2 < d * d for a, b in L)
    keep = [(-7.2, -702.4), (8.5, -703.5), (-30.0, -687.0), (30.5, -684.5), (-9.0, -690.0), (9.0, -690.0)]        # braziers, posts
    rp = rng(4077)                                                                                              # (for their tracks)
    from .shots import low_path
    lane_ = [tuple(p[:2]) for p in low_path(5.0, 6) if -800 < p[1] < -640]                                           # and the way the camera comes

    rt_ = rng(6021)                                                                                             # (who of them are people of the town)

    def stand(x, y, kind, turn=0.0, loose=1.0):
        own = party(x, y, (r.normal(0, 5.0), -628.0), kind, r, turn=turn, loose=loose)
        if rt_.random() < 0.42:
            own = townsfolk(own, rt_)
        items.extend(own)
        n_ = len(PARTIES[kind])
        spots.append((x, y))
        FOOTFALL.append(('spot', x, y, 1.7 + 0.5 * n_, 0.86))
        # and the way they came: from the galleries on either side, or up one of the two lanes trodden from the 端門,
        # leaving it wherever they saw their friends
        sx = 1.0 if x > 0 else -1.0
        if abs(x) > 24 or r.random() < 0.35:
            e = (sx * 49.0, y + r.normal(0, 6.0))
            m = ((x + e[0]) / 2 + r.normal(0, 2.0), (y + e[1]) / 2 + r.normal(0, 2.0))
            way = [e, m]
        else:
            # (they keep to the lane as long as it goes their way, and bend off it: no corner)
            yl = max(-838.0, min(-660.0, y - 7.0 - 0.45 * r.uniform(12.0, 75.0)))
            lane = lambda v: sx * float(np.interp(v, [q[1] for q in UP], [q[0] for q in UP]))                          # noqa: E731
            r.normal(0, 0.7), r.normal(0, 2.0), r.normal(0, 2.0)
            y1, y2 = yl + 0.3 * (y - yl), yl + 0.62 * (y - yl)
            way = [(lane(yl), yl), (0.86 * lane(y1) + 0.14 * x, y1), (0.45 * lane(y2) + 0.55 * x, y2)]
        came(way, [(it[1], it[2]) for it in own], rp)
        if len(spots) > 1:
            o = min(spots[:-1], key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2)
            if (o[0] - x) ** 2 + (o[1] - y) ** 2 < 90:
                FOOTFALL.append(('line', o[0], o[1], x, y, 0.5, 0.45))
    # those nearest the way, seen close from the shot that comes up to the mountain
    # (turned: the storyteller and whoever points something out are seen from the side with their listeners round them - all of them facing the
    # mountain, a group was a wall of equal backs)
    for (x, y, kind, turn, loose) in ((-19.8, -690.6, 17, -1.35, 1.35), (-24.4, -680.0, 13, -0.9, 1.1), (-8.9, -678.8, 16, -1.0, 1.0), (-14.8, -668.6, 12, -1.0, 1.4), (-24.0, -667.4, 18, 0.0, 1.1),
                                      (-9.4, -663.6, 14, 0.15, 1.0), (-30.6, -671.5, 15, 0.5, 1.1), (13.4, -686.0, 11, 0.4, 1.15), (8.2, -676.4, 14, -0.1, 1.0), (20.0, -681.6, 12, 0.9, 1.35),
                                      (14.6, -669.8, 17, 1.2, 1.3), (26.4, -673.5, 20, 0.2, 1.1), (10.6, -662.6, 19, 0.0, 1.1), (29.0, -688.5, 15, -1.4, 1.1),
                                      (-18.2, -676.6, 19, -0.35, 1.0), (-29.5, -661.0, 20, 0.25, 1.0), (17.4, -676.2, 19, 0.45, 1.0)):
        stand(x, y, kind, turn, loose)
    # A few hundred people have been moving about here since dusk: between the groups, too, the snow is trodden over - thickest toward
    # the mountain and along the lanes, whole only at the edges of the square.  (With a patch under every group and a line between
    # them, the square was a diagram of dots and strokes on untouched snow.)
    rm = rng(5150)
    for _ in range(330):
        x, y = rm.uniform(-41, 41), rm.uniform(-724, -636)
        full = (1.0 - 0.75 * max(0.0, (abs(x) - 24.0) / 17.0)) * (0.62 + 0.38 * (y + 724.0) / 88.0)
        if rm.random() < full and abs(x) > 4.6:
            FOOTFALL.append(('spot', float(x), float(y), float(rm.uniform(1.6, 4.2)), float(rm.uniform(0.4, 0.8) * full)))
    for _ in range(150):                                         # and on its other side, toward the gate
        x, y = rm.choice([-1, 1]) * rm.uniform(5.5, 27.0), rm.uniform(-604, -509)
        full = 1.0 - 0.7 * max(0.0, (abs(x) - 15.0) / 12.0)
        if rm.random() < full:
            FOOTFALL.append(('spot', float(x), float(y), float(rm.uniform(1.4, 3.6)), float(rm.uniform(0.26, 0.5) * full)))
    # The best places are close under the mountain: there they press together in knots, five or six deep, wherever there is something
    # to be seen, with bare trodden snow between one knot and the next (spread evenly along the curve they were ninepins set out in rows)
    arc = lambda q, k: (18.0 * k * math.sin(q), -628.0 - (9.5 * k + 3.0) * math.cos(q))                              # noqa: E731
    for k in (1.02, 1.16, 1.3, 1.44):
        for q0, q1 in zip(np.linspace(-1.9, 1.8, 25), np.linspace(-1.75, 1.95, 25)):
            FOOTFALL.append(('line', *arc(q0, k), *arc(q1, k), 1.3, 0.92 - 0.3 * max(0.0, k - 1.16)))
    for q, k, n_, wide in ((-1.5, 1.2, 9, 1.9), (-1.17, 1.14, 15, 2.5), (-0.83, 1.3, 6, 1.3), (-0.62, 1.12, 17, 2.7), (-0.36, 1.24, 12, 1.9), (0.33, 1.14, 9, 1.7), (0.55, 1.22, 18, 2.8),
                           (0.86, 1.12, 8, 1.6), (1.08, 1.28, 13, 2.3), (1.42, 1.14, 12, 2.2), (-0.98, 1.52, 7, 1.6), (0.72, 1.55, 8, 1.7)):
        x, y = arc(q, k)
        if near(x, y, lane_, 3.4):
            continue
        items.extend(townsfolk(press(x, y, (0.35 * x, -628.0), n_, r, wide=wide, deep=0.55 * wide), rt_, share=0.55))
        spots.append((x, y))
        spots.extend((x + s_ * 0.6 * wide, y) for s_ in (-1, 1))
        FOOTFALL.append(('spot', x, y, 1.2 + wide, 0.92))
    for k, n_ in ((1.08, 12), (1.33, 11), (1.5, 9), (1.68, 7)):
        for q in np.linspace(-1.62, 1.62, n_) + r.normal(0, 0.028, n_):
            x, y = arc(q, k * r.uniform(0.985, 1.025))
            # (here a crowd and there an open place: as even as they were, they stood like skittles)
            if abs(x) < 4.6 or r.random() < 0.1 + 0.16 * abs(q) or math.sin(5.7 * q + 4.4 * k) > 0.62 or near(x, y, spots, 2.05) or near(x, y, lane_, 3.4):
                continue
            own = party(x, y, (r.normal(0, 4.0), -628.0), int(r.choice(len(PARTIES), p=[0.07, 0.07, 0.05, 0.05, 0.08, 0.08, 0.07, 0.05, 0.05, 0.07, 0.0, 0.0, 0.0, 0.02, 0.07, 0.04, 0.04, 0.02, 0.06, 0.06, 0.05])), r,
                        turn=r.normal(0, 0.3))
            items.extend(townsfolk(own, rt_) if rt_.random() < 0.5 else own)
            spots.append((x, y))
    # the rest wherever there is room
    for (x0, x1, y0, y1, n_, gap) in ((-32, -5.5, -672, -650, 5, 4.6), (5.5, 32, -672, -650, 5, 4.6), (22, 45, -652, -602, 15, 3.0), (-45, -22, -652, -602, 15, 3.0),
                                      (-44, -26, -712, -664, 7, 4.5), (26, 44, -712, -664, 7, 4.5), (-30, -20, -735, -698, 3, 5.0), (10, 24, -735, -698, 4, 5.0)):
        for _ in range(n_):
            for _t in range(40):
                # drawn toward the mountain: of two places the nearer to it is taken
                q = min(((r.uniform(x0, x1), r.uniform(y0, y1)) for _ in range(2)), key=lambda q: math.hypot(q[0], (q[1] + 628) * 1.3))
                if not near(*q, spots, gap) and not near(*q, keep, 2.2) and not near(*q, lane_, 3.6) and math.hypot(q[0] / 20.0, (q[1] + 628) / 11.5) > 1.0:
                    stand(*q, int(r.choice(len(PARTIES), p=[0.07, 0.07, 0.04, 0.06, 0.06, 0.07, 0.07, 0.05, 0.05, 0.05, 0.03, 0.02, 0.02, 0.03, 0.06, 0.05, 0.03, 0.02, 0.04, 0.06, 0.05])),
                          float(np.clip(rp.normal(0, 0.55), -1.3, 1.3)), float(rp.uniform(1.0, 1.35)))
                    break
    # and a few who have had enough of the cold stand about the braziers
    for (x, y, who) in ((-7.2, -702.4, WARMING),
                        (8.5, -703.5, (('warm', 1.9, 1.27, 0.0, 1, 1), ('warm2', 2.9, 1.3, 0.1, 0, 0), ('cloaked', 0.9, 1.7, 0.1), ('cold', -0.2, 1.6, 0.0, 2, 2))),
                        (-30.0, -687.0, (('warm2', 1.2, 1.3, 0.0, 3, 1), ('stout', 2.5, 1.65, 0.1, 0, 0), ('warm', -0.3, 1.27, 0.0, 2, 1))),
                        (30.5, -684.5, (('warm', 2.4, 1.27, 0.0), ('gong', 1.2, 1.6, 0.0)))):
        items.extend(round_fire(x, y, r, who))
        spots.append((x, y))
    _place(C, 'Officials', items, r, snow=True)
    P = [(it[1], it[2], 0.0) for it in items]
    # attendants with lanterns beside them
    # (one behind each of the groups nearest the way the camera comes, his light on their backs and shoulders: with the mountain before them
    # and nothing but the moon behind, they were a row of black cut-outs)
    for i_, (x, y, to) in enumerate(((-18.7, -694.1, (-19.6, -690.8)), (-12.6, -672.2, (-14.6, -668.9)), (-22.6, -683.7, (-24.2, -680.2)), (-10.9, -681.6, (-9.1, -679.0)),
                                     (12.1, -689.4, (13.3, -686.2)), (18.4, -684.8, (19.8, -681.8)), (9.6, -679.6, (8.4, -676.6)))):
        attendants(C, L, f'Attendant_near_{i_}', [(x, y, 0.0)], to, 40 + i_, power=17.0, sd=0.15)
        A.append((x, y, 0.0))
    # and children with a little lantern of their own on a stick, a light among the skirts and a face or two lit from below
    small = [(-17.4, -688.7, 0.5), (-26.6, -678.2, -0.4), (-12.3, -666.4, 0.3), (-7.1, -676.8, -0.6), (-20.0, -673.9, 0.9), (11.6, -683.7, 0.4), (17.9, -679.0, -0.5), (12.6, -660.6, 0.2), (28.2, -671.4, -0.3), (22.8, -667.0, 0.6)]
    children(C, L, 'Child_lamp', small, (0, -628), 77)
    A += [(x, y, 0.0) for x, y, _ in small]
    lit_ = len(A)
    for (x0, x1, y0, y1, n_) in ((21, 44, -650, -604, 5), (-44, -21, -650, -604, 5), (8, 32, -662, -643, 3), (-32, -8, -662, -643, 3), (-34, -14, -716, -696, 2), (14, 34, -716, -696, 2)):
        for _ in range(n_):
            for _t in range(40):
                q = (r.uniform(x0, x1), r.uniform(y0, y1))
                if not near(*q, [(a_, b_) for a_, b_, _ in P], 0.95) and near(*q, spots, 2.6) and not near(*q, [(a_, b_) for a_, b_, _ in A], 6.0):
                    A.append((q[0], q[1], 0.0))
                    break
    attendants(C, L, 'Attendants_aoshan', A[lit_:], (0, -628), 13)
    # eunuchs tending the 鳌山's lanterns along its foot
    E = []
    for cx_, cy_ in ((-5.1, -635.9), (5.6, -636.0), (-11.8, -635.8), (12.7, -636.1), (-17.4, -630.5), (17.6, -626.0), (-6.5, -620.0), (11.0, -619.8)):
        for _ in range(r.integers(1, 3)):
            E.append((cx_ + r.normal(0, 0.9), cy_ + r.normal(0, 0.25), 0.0))
    crowd(C, 'Eunuchs_aoshan', E, (0, -628), 12, kind='eunuch', talk=0.0)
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
    for (x, y, z, t) in ((-7.9, -156.4, 0.0, 0.1), (7.7, -156.0, 0.0, -0.15), (-5.5, -120.9, 8.13, -1.27), (9.4, -121.8, 8.13, -0.62)):          # (on the terrace, each with his face between his lamp and whoever comes up the steps)
        G.append((x, y, z))
        Gy.append(t)
    guards(C, 'Guards', G, Gy)
    from_below(C, L, 'Guards_porch', [(-5.5, -120.9, 8.13, -1.27), (9.4, -121.8, 8.13, -0.62)], power=26.0)
    lamplighters(way + [(-7.9, -156.4), (7.7, -156.0)], rng(507))
    # a few officials still on their way down from the 午門 to the lantern mountain, some of them walking
    from .shots import shot_frames
    F = {n[:3]: (f, f + k) for (n, f, k) in shot_frames()}
    items2, groups = [], []
    for (x, y, kind) in ((-18.5, -556.0, 1), (-13.0, -538.5, 3), (16.0, -546.0, 0), (21.5, -533.0, 6), (-14.4, -575.5, 13), (9.5, -585.0, 2), (-24.0, -575.0, 6), (12.5, -527.0, 1)):
        own = party(x, y, (0.0, -628.0), kind, r, turn=r.normal(0, 0.15))
        items2 += own
        FOOTFALL.append(('spot', x, y, 2.4, 0.88))
        # (they came down the lane from the gate and turned off it to where they stand; and some have been over at the others')
        sx, yl = (1.0 if x > 0 else -1.0), min(-509.0, y + 0.5 * abs(abs(x) - 13.0) + rp.uniform(5.0, 13.0))
        xl = sx * float(np.interp(-yl, (508.0, 540.0, 572.0, 598.0, 614.0), (13.0, 12.0, 14.5, 12.0, 10.0)))
        came([(xl, yl), (0.55 * xl + 0.45 * x, y + 0.42 * (yl - y)), (0.15 * xl + 0.85 * x, y + 0.14 * (yl - y))], [(it[1], it[2]) for it in own], rp)
        if len(groups):
            o = min(groups, key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2)
            came([(o[0] + 0.8 * sx, o[1] - 0.6), (0.5 * (o[0] + x) + rp.normal(0, 1.2), 0.5 * (o[1] + y) + rp.normal(0, 1.0))], [(x + rp.normal(0, 0.5), y + rp.normal(0, 0.4))], rp)
    # those on duty at the great hall go up its side flights: across the court, up over the landings where the snow of the steps is
    # trodden (parts.tread_snow), and along the terrace to the porch
    from . import parts
    for sx in (-1, 1):
        cx = 31.0 * sx
        up = [(parts.trodden(cx, y, 8.0), y) for y in np.arange(-158.0, -137.5, 1.0)]
        came([(sx * 58.0, -236.0), (sx * 47.0, -205.0), (sx * 38.5, -180.0)] + up + [(cx - 1.4 * sx, -132.0), (cx - 6.0 * sx, -126.5)], [(cx - (11.0 + 0.7 * k) * sx, -122.3 - 0.5 * k) for k in range(3 if sx < 0 else 2)], rp, spread=0.5)
        groups.append((x, y))
    _place(C, 'Officials_forecourt', items2, r, snow=True)
    P2 = items2
    attendants(C, L, 'Attendants_forecourt', [(-16.4, -544.5, 0.0), (18.2, -548.0, 0.0), (20.6, -531.0, 0.0)], (0, -628), 18)
    # (and the old man on his staff, seen close as we come through under the mountain, has his servant by him with a light)
    attendants(C, L, 'Attendant_old', [(-12.35, -576.75, 0.0)], (-14.6, -575.7), 23, power=17.0, sd=0.05)
    s4, s5 = F['S04'], F['S05']
    for (nm, start, hd, fr, sd) in (('Walk_down_w', (-13.4, -524.0, 0.0), math.pi, (s4[0], s5[1]), 31), ('Walk_down_e', (14.2, -556.0, 0.0), math.pi + 0.12, (s4[0], s5[1]), 32),
                                    ('Walk_in_w', (-7.4, -742.0, 0.0), 0.1, (s4[0], s5[0]), 33), ('Walk_in_e', (8.0, -756.0, 0.0), -0.08, (s4[0], s5[0]), 34)):
        procession(C, L, nm, start, hd, 1, fr, speed=0.85, spacing=1.1, files=(-0.62, 0.6), seed=sd, who='official')          # (closer, the two were one bell from behind)
    # and as the camera lifts over the lantern mountain, two parties crossing the lamplight before the gate, dark against the lit wall
    procession(C, L, 'Cross_gate_w', (-13.5, -512.8, 0.0), -math.pi / 2, 2, (s5[0], s5[1]), speed=0.8, spacing=1.9, files=(-0.45, 0.5), seed=36, who='official')
    procession(C, L, 'Cross_gate_lamp', (-9.2, -513.0, 0.0), -math.pi / 2, 1, (s5[0], s5[1]), speed=0.8, files=(0.0,), power=24.0, seed=39, poles=(3,))
    procession(C, L, 'Cross_gate_e', (12.0, -514.6, 0.0), math.pi / 2, 1, (s5[0], s5[1]), speed=0.7, files=(-0.4, 0.5), seed=35, who='official')
    # 3. lantern processions: north along the 千步廊 street (shot S02), and across the
    #    乾清宮 courtyard (shot S09)
    # before the lantern mountain (S04) not everyone stands: two going home with a servant and his lantern ahead of them,
    # their faces to whoever comes up; three only now arriving; two strolling across to see it from the other corner
    s4 = F['S04']
    for (nm, x, y, tx, ty, n_, files, sp_, lamp, sd) in (('home', -5.9, -659.0, -6.6, -680.0, 1, (-0.6, 0.58), 0.75, 2.6, 61), ('come', 9.7, -702.0, 10.2, -686.0, 2, (-0.58, 0.6), 0.8, 2.2, 62),
                                                         ('cross', -35.0, -677.2, -17.0, -674.6, 1, (-0.5, 0.4), 0.7, 0.0, 63), ('home2', 31.0, -655.0, 38.0, -676.0, 1, (-0.45, 0.45), 0.8, 2.4, 64)):
        hd = math.atan2(-(tx - x), ty - y)
        if lamp:
            procession(C, L, f'Lamp_ao_{nm}', (x - lamp * math.sin(hd), y + lamp * math.cos(hd), 0.0), hd, 1, s4, speed=sp_, files=(0.0,), power=18.0, seed=sd)
        procession(C, L, f'Walk_ao_{nm}', (x, y, 0.0), hd, n_, s4, speed=sp_, spacing=1.9, files=files, seed=sd + 10, who='official')
    # beside the 御路 (the axial way itself is the emperor's), on its west side
    opening(C, L, Y, (1, F['S01'][1]), (1, F['S03'][0]))
    procession(C, L, 'Bearers_qianbu', (-7.3, Y['daming'] + 127, 0.0), 0.0, 9, (1, F['S03'][0]), speed=1.0, spacing=3.4, files=(-1.2, 1.2),
               power=15.0, seed=7, drill=True, poles=(2, 5, 6, 0, 7, 6, 5))          # (a seed that leaves nobody cut in half by the edge of the shot's last frame)
    # (two of rank at their head, in red)
    procession(C, L, 'Leaders_qianbu', (-7.3, Y['daming'] + 131.2, 0.0), 0.0, 1, (1, F['S03'][0]), speed=1.0, files=(-0.8, 0.9), power=13.5, seed=41, rank=1, poles=(0, 1, 3))
    # and on the east side a few officials on their way in to see the lanterns, a servant lighting them along from beside and behind (ahead of them his
    # lantern was hidden and they were four black cones)
    procession(C, L, 'Bearers_qianbu_e', (6.05, Y['daming'] + 117.2, 0.0), 0.0, 1, (1, F['S03'][0]), speed=0.8, files=(0.0,), power=19.0, seed=37)
    procession(C, L, 'Walk_qianbu_e', (7.5, Y['daming'] + 120.5, 0.0), 0.0, 2, (1, F['S03'][0]), speed=0.8, spacing=1.9, files=(-0.5, 0.5), seed=38, who='official')
    # before the 承天門 (S03), people coming in from the 長安右門 and the 長安左門, a servant with a lantern ahead of each party, making for the side bridges
    # (the first party far enough on to be seen whole: from farther back only its lantern came into the picture, carried by nobody)
    s3 = F['S03']
    for (nm, x, y, tx, ty, n_, sd) in (('w', -32.0, -1176.1, -21.2, -1159.0, 2, 51), ('w2', -92.0, -1192.0, -34.0, -1171.0, 1, 52), ('e', 52.0, -1181.0, 21.5, -1160.0, 2, 53)):
        hd = math.atan2(-(tx - x), ty - y)
        q = (x + 2.6 * math.sin(-hd), y + 2.6 * math.cos(hd), 0.0)
        procession(C, L, f'Lamp_ct_{nm}', q, hd, 1, s3, speed=0.85, files=(0.0,), power=42.0, seed=sd)
        procession(C, L, f'Walk_ct_{nm}', (x, y, 0.0), hd, n_, s3, speed=0.85, spacing=1.8, files=(-0.45, 0.5), seed=sd + 10, who='official')
    procession(C, L, 'Bearers_qianqing', (0, Y['qianqing_men'] + 16, 0.0), 0.0, 4, (F['S09'][0] - 23, F['S09'][1] + 40), speed=0.9,
               files=(-1.4, 1.4), z=1.5, power=18.0, seed=4)
    lamp_men(C, L)
    night_watch(C, L)
    print(f'[people] officials {len(P) + len(P2)} in {len(spots)} parties, guards {len(G)}, lantern bearers {len(A)} standing')
    return C


def lamp_men(C, L, y=124.8, z=1.5):
    """The eunuchs who look after the lights of the 七層牌坊燈: one trims a lantern with a wick on a pole while another holds a light for him, one brings fresh
    candles, and across the way two more look up to see which have gone out."""
    r = rng(641)
    _place(C, 'Lamp_men', [(figures.eunuch('reach'), -4.35, y - 2.0, z, math.pi - 0.15, 0), (figures.eunuch('tray'), -2.75, y - 3.9, z, math.pi + 0.5, 0),
                           (figures.eunuch('eunuch', 1), 3.3, y - 3.3, z, math.pi - 0.35, 1), (figures.eunuch('eunuch'), 4.25, y - 2.9, z, math.pi / 2 + 0.55, 0),
                           (figures.eunuch('reach'), 4.2, y + 2.1, z, 0.2, 1)], r)
    attendants(C, L, 'Lamp_men_light', [(-5.0, y - 3.3, z)], (-4.35, y - 2.0), 47, power=12.0, sd=0.1)


def night_watch(C, L):
    """The watch on its rounds with lanterns (每更官軍提銅鈴巡之): in the great court, behind the
    three halls, down the long lanes, and outside the wall between the guard huts and the moat.
    Each party walks through the shots that see it (frames as in fc.shots)."""
    from .shots import shot_frames
    F = {n[:3]: (f, f + k) for (n, f, k) in shot_frames()}
    s6, s7, s8, s9, s10, s11 = F['S06'][0], F['S07'][1], F['S08'], F['S09'], F['S10'], F['S11']
    for (name, start, heading, n, fr, files) in (
            ('Watch_court', (17.5, -208.0, 0.0), 0.0, 2, (s6, s7), (-0.5, 0.5)),
            ('Watch_deck_e', (51.4, -477.0, 0.0), math.pi / 2, 1, F['S05'], (-0.5, 0.55)),             # (up on the 午門, as we come over its roof: their light shows the parapet and that there is a drop behind it)
            ('Watch_wenlou', (-60.0, -199.0, 0.0), math.pi / 2 - 0.2, 3, (s6, s7), (0.0,)),
            ('Watch_rear_e', (90.0, -46.0, 0.0), 0.0, 2, s8, (-0.5, 0.5)),
            ('Watch_rear_w', (-90.0, -20.0, 0.0), math.pi, 2, s8, (-0.5, 0.5)),
            ('Watch_terrace_e', (24.0, -44.0, 0.0), 0.05, 2, s8, (-0.5, 0.5)),                 # (whole in the picture as we come over the terrace)
            ('Watch_terrace_w', (-31.0, 6.0, 0.0), math.pi, 2, s8, (0.0,)),
            ('Watch_lane_e', (72.0, 214.0, 0.0), 0.0, 2, (s9[0], s11[1]), (0.0,)),
            ('Watch_lane_w', (-128.0, 262.0, 0.0), math.pi, 2, (s9[0], s11[1]), (0.0,)),
            ('Watch_garden', (0.6, 307.5, 0.0), 0.0, 1, s10, (-0.55, 0.6)),                       # (two of them going up the walk ahead of us)
            ('Watch_garden_x', (-9.5, 323.6, 0.0), -math.pi / 2, 1, s10, (0.0,)),
            # (and those that are seen over the wall from the hill, before dawn)
            ('Watch_garden_e', (40.6, 351.0, 0.0), 0.0, 2, s11, (0.0,)),
            ('Watch_garden_w', (-40.4, 371.0, 0.0), math.pi, 2, s11, (0.0,)),
            ('Watch_yard_nw', (-103.0, 321.5, 0.0), -math.pi / 2, 2, s11, (-0.5, 0.5)),         # (the open ground north of the six palaces on either side:
            ('Watch_yard_ne', (107.0, 329.0, 0.0), math.pi / 2, 3, s11, (0.0,)),                # of all inside the walls the hill sees only this; whole, or they are lamps adrift over a roof)
            ('Watch_moat_n1', (-92.0, 486.6, 0.0), -math.pi / 2, 3, s11, (0.0,)),
            ('Watch_moat_n2', (196.0, 486.8, 0.0), math.pi / 2, 2, s11, (0.0,)),
            ('Watch_bridge_n', (-1.6, 511.0, 0.0), 0.0, 4, s11, (-0.6, 0.65)),
            ('Watch_bridge_s', (3.0, 515.0, 0.0), math.pi, 1, s11, (-0.5, 0.55)),                # (two going home by the gate as it grows light)
            ('Watch_yard_e', (128.0, 596.6, 0.0), math.pi / 2, 2, s11, (-0.5, 0.5)),
            ('Watch_yard_w', (-46.0, 596.2, 0.0), math.pi / 2, 3, s11, (0.0,)),
            ('Watch_moat_s', (150.0, -486.8, 0.0), -math.pi / 2, 3, (1, F['S05'][1]), (0.0,)),
            ('Watch_moat_e', (382.8, -240.0, 0.0), 0.0, 3, (1, s8[1]), (0.0,))):
        bow = {'Watch_court': -5.0, 'Watch_wenlou': -5.0, 'Watch_rear_e': 4.0, 'Watch_yard_nw': -8.0, 'Watch_yard_ne': 8.0, 'Watch_yard_e': 5.0,
               'Watch_yard_w': -6.0}.get(name, 0.0)
        procession(C, L, name, start, heading, n, fr, speed=0.95, spacing=2.6, files=files, power=24.0, seed=zlib.crc32(name.encode()) % 1000,
                   z=8.13 if 'terrace' in name else 12.0 if 'deck' in name else 0.0, bow=bow)
