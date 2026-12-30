"""Procedural materials (Cycles / EEVEE compatible)."""
import os
import math
import bpy
from . import tex

_cache = {}


class NB:
    """Tiny node-graph helper."""

    def __init__(self, tree, clear=True):
        self.t = tree
        self.N = tree.nodes
        self.L = tree.links
        if clear:
            for n in list(self.N):
                self.N.remove(n)

    def link(self, out, inp):
        self.L.new(out, inp)

    def n(self, typ, *args, **kw):
        nd = self.N.new(typ)
        props = kw.pop('props', {})
        for k, v in props.items():
            setattr(nd, k, v)
        for i, v in enumerate(args):
            if v is not None:
                self.set(nd.inputs[i], v)
        for k, v in kw.items():
            key = k.replace('_', ' ')
            sock = nd.inputs.get(key) if key in nd.inputs else nd.inputs[k]
            self.set(sock, v)
        return nd

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.L.new(v.outputs[0], sock)
        else:
            if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == 'RGBA':
                v = (*v, 1.0)
            sock.default_value = v

    # common helpers --------------------------------------------------------
    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        nd = self.N.new('ShaderNodeMath')
        nd.operation = op
        nd.use_clamp = clamp
        self.set(nd.inputs[0], a)
        self.set(nd.inputs[1], b)
        if len(nd.inputs) > 2:
            self.set(nd.inputs[2], c)
        return nd.outputs[0]

    def vmath(self, op, a, b=(0, 0, 0), out=0):
        nd = self.N.new('ShaderNodeVectorMath')
        nd.operation = op
        self.set(nd.inputs[0], a)
        self.set(nd.inputs[1], b)
        return nd.outputs[out]

    def mixc(self, fac, a, b, blend='MIX'):
        nd = self.N.new('ShaderNodeMix')
        nd.data_type = 'RGBA'
        nd.blend_type = blend
        self.set(nd.inputs[0], fac)
        self.set(nd.inputs[6], a)
        self.set(nd.inputs[7], b)
        return nd.outputs[2]

    def mixf(self, fac, a, b):
        nd = self.N.new('ShaderNodeMix')
        nd.data_type = 'FLOAT'
        self.set(nd.inputs[0], fac)
        self.set(nd.inputs[2], a)
        self.set(nd.inputs[3], b)
        return nd.outputs[0]

    def maprange(self, v, a, b, c, d, interp='LINEAR', clamp=True):
        nd = self.N.new('ShaderNodeMapRange')
        nd.interpolation_type = interp
        nd.clamp = clamp
        for i, x in enumerate((v, a, b, c, d)):
            self.set(nd.inputs[i], x)
        return nd.outputs[0]

    def noise(self, vec=None, scale=5.0, detail=4.0, rough=0.5, dist=0.0, out='Factor', dims='3D'):
        nd = self.N.new('ShaderNodeTexNoise')
        nd.noise_dimensions = dims
        if vec is not None:
            self.set(nd.inputs['Vector'], vec)
        nd.inputs['Scale'].default_value = scale
        nd.inputs['Detail'].default_value = detail
        nd.inputs['Roughness'].default_value = rough
        nd.inputs['Distortion'].default_value = dist
        return nd.outputs[out]

    def white(self, vec, dims='3D', out='Value'):
        nd = self.N.new('ShaderNodeTexWhiteNoise')
        nd.noise_dimensions = dims
        self.set(nd.inputs['Vector'], vec)
        return nd.outputs[out]

    def coord(self, kind='Object'):
        if not hasattr(self, '_tc'):
            self._tc = self.N.new('ShaderNodeTexCoord')
        return self._tc.outputs[kind]

    def geom(self, out):
        if not hasattr(self, '_geo'):
            self._geo = self.N.new('ShaderNodeNewGeometry')
        return self._geo.outputs[out]

    def sep(self, v):
        nd = self.N.new('ShaderNodeSeparateXYZ')
        self.set(nd.inputs[0], v)
        return nd.outputs

    def comb(self, x, y, z):
        nd = self.N.new('ShaderNodeCombineXYZ')
        self.set(nd.inputs[0], x)
        self.set(nd.inputs[1], y)
        self.set(nd.inputs[2], z)
        return nd.outputs[0]

    def attr(self, name, kind='GEOMETRY', out='Color'):
        nd = self.N.new('ShaderNodeAttribute')
        nd.attribute_type = kind
        nd.attribute_name = name
        return nd.outputs[out]

    def img(self, path, vec=None, colorspace='sRGB', interp='Cubic', ext='REPEAT', out='Color'):
        nd = self.N.new('ShaderNodeTexImage')
        im = bpy.data.images.load(path, check_existing=True)
        im.colorspace_settings.name = colorspace
        nd.image = im
        nd.interpolation = interp
        nd.extension = ext
        if vec is not None:
            self.set(nd.inputs['Vector'], vec)
        return nd.outputs[out]

    def bump(self, height, strength=0.5, dist=0.02, normal=None):
        nd = self.N.new('ShaderNodeBump')
        nd.inputs['Strength'].default_value = strength
        nd.inputs['Distance'].default_value = dist
        self.set(nd.inputs['Height'], height)
        if normal is not None:
            self.set(nd.inputs['Normal'], normal)
        return nd.outputs[0]

    def ramp(self, fac, stops):
        nd = self.N.new('ShaderNodeValToRGB')
        self.set(nd.inputs[0], fac)
        el = nd.color_ramp.elements
        while len(el) > len(stops):
            el.remove(el[-1])
        while len(el) < len(stops):
            el.new(0.5)
        for e, (pos, c) in zip(el, stops):
            e.position = pos
            e.color = (*c, 1.0) if len(c) == 3 else c
        return nd.outputs[0]

    def principled(self, **kw):
        nd = self.N.new('ShaderNodeBsdfPrincipled')
        for k, v in kw.items():
            key = {'base': 'Base Color', 'rough': 'Roughness', 'metal': 'Metallic', 'normal': 'Normal',
                   'coat': 'Coat Weight', 'coat_rough': 'Coat Roughness', 'spec': 'Specular IOR Level',
                   'emit': 'Emission Color', 'emit_s': 'Emission Strength', 'alpha': 'Alpha',
                   'sss': 'Subsurface Weight', 'trans': 'Transmission Weight', 'sheen': 'Sheen Weight'}.get(k, k)
            self.set(nd.inputs[key], v)
        return nd

    def out(self, surf, disp=None):
        o = self.N.new('ShaderNodeOutputMaterial')
        self.set(o.inputs['Surface'], surf)
        return o


def new_mat(name):
    m = bpy.data.materials.get(name)
    if m:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    return m


def mat(name):
    if name in _cache:
        return _cache[name]
    fn = globals().get('m_' + name)
    if fn is None:
        raise KeyError(name)
    m = fn(name)
    if name in NO_EMISSION_SAMPLING:
        try:
            m.cycles.emission_sampling = 'NONE'   # glow-only: lit by point/area lights instead
        except Exception:
            pass
    _cache[name] = m
    return m


NO_EMISSION_SAMPLING = {'palace_silk', 'lantern_silk', 'lantern_yellow', 'lantern_white', 'lantern_green', 'lantern_panel', 'candle',
                        'window_warm', 'moon', 'window_city', 'lantern_city', 'leaf_door', 'leaf_win', 'geshan', 'gate_silk', 'scroll_silk', 'puppet', 'puppet_face',
                        'puppet_glory', 'puppet_scarf', 'puppet_white', 'lantern_cap'}


def reset():
    _cache.clear()


def T(name):
    return os.path.join(tex.CACHE, name)


# ─────────────────────────────────────────────────────────── roofs
def _glaze_color(b, base_hi, base_lo, scale_obj=0.08):
    obj = b.coord('Object')
    big = b.noise(obj, scale_obj, 4, 0.6)
    streak_v = b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.15))
    streak = b.noise(streak_v, 0.9, 3, 0.55)
    c = b.mixc(b.maprange(big, 0.3, 0.7, 0, 1), base_lo, base_hi)
    dirt = b.maprange(streak, 0.5, 0.8, 1.0, 0.8)
    return b.mixc(1.0, c, b.comb(dirt, dirt, dirt), 'MULTIPLY'), big


SNOW = dict(on=True, col=(0.86, 0.88, 0.93), amount=1.0)


def _north(b, amount=1.0):
    """1 on north-facing slopes (shaded all day in winter: the snow stays), 0 facing south."""
    return b.math('MULTIPLY', b.maprange(b.sep(b.geom('Normal'))[1], -0.25, 0.25, 0.0, 1.0, 'SMOOTHSTEP'), amount * SNOW['amount'])


def _snow_field(b):
    """(sun, open) from the baked top-down map (fc.snowmap): sun 1 = sunlit by day .. 0 = shade,
    open 1 = open sky .. 0 = under a roof or canopy.  Outside the map: open, half sun."""
    from . import snowmap
    if hasattr(b, '_field'):
        return b._field
    snowmap.ensure_placeholder()
    s = b.sep(b.geom('Position'))
    u = b.math('DIVIDE', b.math('SUBTRACT', s[0], snowmap.X0), snowmap.X1 - snowmap.X0)
    v = b.math('DIVIDE', b.math('SUBTRACT', s[1], snowmap.Y0), snowmap.Y1 - snowmap.Y0)
    c = b.sep(b.img(snowmap.path(), b.comb(u, v, 0.0), 'Non-Color', 'Linear', 'EXTEND'))
    inside = b.math('MULTIPLY', b.math('MULTIPLY', b.math('GREATER_THAN', u, 0.0), b.math('LESS_THAN', u, 1.0)),
                    b.math('MULTIPLY', b.math('GREATER_THAN', v, 0.0), b.math('LESS_THAN', v, 1.0)))
    b._field = (b.mixf(inside, 0.55, c[0]), b.mixf(inside, 1.0, c[1]))
    # (in the courts along the axis step by step, from the fine map)
    u, v = b.math('DIVIDE', b.math('SUBTRACT', s[0], snowmap.SX0), snowmap.SX1 - snowmap.SX0), b.math('DIVIDE', b.math('SUBTRACT', s[1], snowmap.SY0), snowmap.SY1 - snowmap.SY0)
    fine = b.sep(b.img(snowmap.path(snowmap.STEPS), b.comb(u, v, 0.0), 'Non-Color', 'Linear', 'EXTEND'))[0]
    within = b.math('MULTIPLY', b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', u, 0.5)), 0.499), b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.5)), 0.4999))
    b._foot = b.mixf(within, b.math('MULTIPLY', inside, c[2]), fine)
    return b._field


def _snow(b, col, rough, cover=0.4, up=(0.55, 0.85), scale=0.22, edge=0.05, joint=None, joint_w=0.0, extra=None, cover_shade=None):
    """Lingering snow a few days after a fall: only on up-facing surfaces, in metre-scale patches,
    packed into `joint` (0..1 mask, e.g. brick joints or tile channels).  With `cover_shade` the
    cover follows the baked sun/shelter map: `cover` in the sun, `cover_shade` in the shade of walls
    and halls, none under the eaves.  Returns (col, rough, mask)."""
    cover = cover * SNOW['amount']
    if not SNOW['on'] or (cover <= 0 and not cover_shade):
        return col, rough, None
    pos = b.geom('Position')
    nz = b.sep(b.geom('Normal'))[2]
    upm = b.maprange(nz, up[0], up[1], 0.0, 1.0, 'SMOOTHSTEP')
    n1 = b.noise(pos, scale, 5, 0.62)
    n2 = b.noise(pos, scale * 11.0, 3, 0.55)
    pat = b.math('ADD', n1, b.math('MULTIPLY', b.math('SUBTRACT', n2, 0.5), 0.3))
    if cover_shade is not None:
        sun, opn = _snow_field(b)
        # the shade edge wanders a little (drifts, footprints, the sun's arc)
        shade = b.maprange(b.math('ADD', sun, b.math('MULTIPLY', b.math('SUBTRACT', n2, 0.5), 0.35)), 0.2, 0.75, 1.0, 0.0, 'SMOOTHSTEP')
        cov = b.mixf(shade, min(cover, 1.0), min(cover_shade * SNOW['amount'], 1.0))
        t = b.math('SUBTRACT', 0.62, b.math('MULTIPLY', cov, 0.24))
        m = b.maprange(b.math('SUBTRACT', pat, t), 0.0, edge, 0.0, 1.0)
        if joint is not None and joint_w > 0:
            jm = b.math('MULTIPLY', joint, b.maprange(b.math('SUBTRACT', pat, t), -0.12, 0.0, 0.0, joint_w))
            m = b.math('MAXIMUM', m, jm)
    else:
        t = 0.62 - 0.24 * min(cover, 1.0)
        m = b.maprange(pat, t, t + edge, 0.0, 1.0)
        if joint is not None and joint_w > 0:
            jm = b.math('MULTIPLY', joint, b.maprange(pat, t - 0.12, t, 0.0, joint_w))
            m = b.math('MAXIMUM', m, jm)
    if extra is not None:
        m = b.math('MAXIMUM', m, extra)
    m = b.math('MULTIPLY', m, upm)
    if cover_shade is not None:
        m = b.math('MULTIPLY', m, b.maprange(opn, 0.35, 0.8, 0.0, 1.0, 'SMOOTHSTEP'))
    sc = b.mixc(b.maprange(n2, 0.3, 0.7, 0.0, 1.0), SNOW['col'], tuple(c * 0.9 for c in SNOW['col']))
    return b.mixc(m, col, sc), b.mixf(m, rough, 0.72), m


# fresh fall this evening: every open, up-facing surface under an even few centimetres
# broad, light trampling (the baked footfall map in fc.snowmap does the knots, tracks and paths)
TRAMPLE = [(-46.0, -708.0, 46.0, -598.0, 0.4),        # officials before the 鰲山 (the whole plaza walked over)
           (-12.0, -515.0, 12.0, -496.0, 0.35),       # guards at the 午門 openings
           (-60.0, -600.0, 60.0, -578.0, 0.12)]


def _trample(b):
    """Trodden snow where crowds stood or walked (soft-edged boxes in plan)."""
    if hasattr(b, '_tr'):
        return b._tr
    s = b.sep(b.geom('Position'))
    n = b.noise(b.geom('Position'), 0.25, 3, 0.6)
    acc = None
    for (x0, y0, x1, y1, a) in TRAMPLE:
        mx = b.math('MULTIPLY', b.maprange(s[0], x0 - 3.0, x0 + 1.0, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(s[0], x1 - 1.0, x1 + 3.0, 1.0, 0.0, 'SMOOTHSTEP'))
        my = b.math('MULTIPLY', b.maprange(s[1], y0 - 3.0, y0 + 1.0, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(s[1], y1 - 1.0, y1 + 3.0, 1.0, 0.0, 'SMOOTHSTEP'))
        t = b.math('MULTIPLY', b.math('MULTIPLY', mx, my), a)
        acc = t if acc is None else b.math('MAXIMUM', acc, t)
    _snow_field(b)
    acc = b.math('MAXIMUM', b.math('MULTIPLY', acc, 0.55), b._foot)
    # a lane walked by a few is broken and ragged - clumps of prints and scuffs, never a soft even
    # band (which reads as a shadow); only where many stood does the ground close up
    rag = b.maprange(b.noise(b.geom('Position'), 1.5, 3, 0.65), 0.38, 0.6, 0.16, 1.0)
    acc = b.math('MULTIPLY', acc, b.mixf(b.maprange(acc, 0.5, 0.8, 0.0, 1.0), rag, 1.0))
    b._tr = b.math('MULTIPLY', acc, b.maprange(n, 0.3, 0.6, 0.75, 1.0))
    return b._tr


def _packed(b):
    """Where so many have gone that the layer is trodden down hard: packed snow, a hand lower than the loose snow beside it, with a ragged
    edge between them.  (Fading out softly to either side, a road trodden from a gate was only a shadow on the court.)"""
    if not hasattr(b, '_pk'):
        _snow_field(b)
        pos = b.geom('Position')
        v = b.math('ADD', b._foot, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.7, 4, 0.62), 0.5), 0.5))
        v = b.math('ADD', v, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 4.5, 3, 0.6), 0.5), 0.2))
        # (only on a road, or where groups have stood: where a few had passed it left single dark flakes lying about the court)
        b._pk = b.math('MULTIPLY', b.maprange(v, 0.5, 0.57, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(b._foot, 0.42, 0.47, 0.0, 1.0))
        # (how far down it lies there: boots have rounded the step to a slope as long as a boot.  As sharp as its colour's edge it was a crack
        # with splinters along it, running through the court)
        b._pk_lie = b.math('MULTIPLY', b.maprange(v, 0.4, 0.68, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(b._foot, 0.34, 0.5, 0.0, 1.0, 'SMOOTHSTEP'))
    return b._pk


TREAD = 5.12            # how wide the square of trodden snow is that tex.trodden_texture draws (m)
DEEP = 0.08             # and how deep its prints are: one unit of its heights (m), of which untouched snow has 0.8


def _footprints(b):
    """Boot prints pressed into the trodden snow, one over the other (tex.trodden_texture).  They are drawn at three stages, and how
    much a spot has been trampled takes it from one to the next: along the edge of a trodden patch lie the shallow prints of a few, that
    grow deeper and crowd together toward the middle, where step lies on step.  Returns (how high the snow lies there, in the
    picture's own units; the pits, 1 = as deep as they go; how near)."""
    if hasattr(b, '_fp'):
        return b._fp
    pos = b.geom('Position')
    s = b.sep(pos)
    # (two squares, the one turned against the other, by turns in patches a few strides wide: from above one would see the pattern come round.
    # 500: the sockets of colours cut off what is below zero)
    c, q = math.cos(0.61) / (TREAD * 1.07), math.sin(0.61) / (TREAD * 1.07)
    turned = b.math('GREATER_THAN', b.noise(pos, 0.3, 2, 0.5), 0.5)
    # (where a few have gone their steps are modelled one by one, tracks.footfall_prints: this is for where they lie on one another)
    gone = b.maprange(_trample(b), 0.27, 0.68, 0.0, 3.0)

    def square(x, y):
        one = b.comb(b.math('MULTIPLY_ADD', x, 1 / TREAD, 500.0), b.math('MULTIPLY_ADD', y, 1 / TREAD, 500.0), 0.0)
        two = b.comb(b.math('ADD', b.math('MULTIPLY', x, c), b.math('MULTIPLY_ADD', y, q, 500.37)),
                     b.math('ADD', b.math('MULTIPLY', x, -q), b.math('MULTIPLY_ADD', y, c, 500.11)), 0.0)
        return b.mixc(turned, one, two)
    # (far off they are smaller than a pixel, and nothing but noise.  On a road beaten hard a boot goes in a little less: at half the depth the
    # prints throw no shadow, and the road is grey felt)
    # (and lower already from a dozen paces on: seen flat along the ground a thousand prints, each as sharp as the next, are the ripples of a beach)
    # - not so from above: there it is they that make a road of it
    from . import env
    far = b.n('ShaderNodeCameraData').outputs['View Distance']
    lost = b.math('MULTIPLY', far, b.n('ShaderNodeGroup', props={'node_tree': env.pixel_group()}).outputs[0])
    above = b.maprange(b.math('ABSOLUTE', b.sep(b.geom('Incoming'))[2]), 0.12, 0.36, 0.36, 1.0)
    near = b.math('MULTIPLY', b.maprange(lost, 34.0, 90.0, 1.0, 0.0), b.math('MAXIMUM', b.maprange(far, 9.0, 30.0, 1.0, 0.36), above))
    on = b.math('MULTIPLY', near, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', _packed(b), 0.12)))
    # how much of each of the three pictures there is: they follow one another as the trampling grows
    share = [b.math('MULTIPLY', on, b.math('MAXIMUM', b.math('SUBTRACT', 1.0, b.math('ABSOLUTE', b.math('SUBTRACT', gone, k))), 0.0)) for k in (1.0, 2.0)]
    share.append(b.math('MULTIPLY', on, b.maprange(gone, 2.0, 3.0, 0.0, 1.0)))
    all_ = b.math('MULTIPLY', b.math('ADD', b.math('ADD', share[0], share[1]), share[2]), 0.8)
    share = b.comb(*share)

    def high(uv, interp):
        return b.math('SUBTRACT', b.vmath('DOT_PRODUCT', b.img(T('tread_hgt.png'), uv, colorspace='Non-Color', interp=interp), share, out=1), all_)
    uv = square(s[0], s[1])
    h = high(uv, 'Cubic')
    pits = b.vmath('DOT_PRODUCT', b.img(T('tread.png'), uv, colorspace='Non-Color', interp='Linear'), share, out=1)
    # the shadow that the walls and rims throw into them: is there anything toward the moon that stands higher than its rays?
    md = b.sep(b.n('ShaderNodeGroup', props={'node_tree': env.moon_group()}).outputs[0])
    flat = b.math('SQRT', b.math('MAXIMUM', b.math('SUBTRACT', 1.0, b.math('MULTIPLY', md[2], md[2])), 0.01))
    rise = b.math('DIVIDE', md[2], flat)
    ex, ey = b.math('DIVIDE', md[0], flat), b.math('DIVIDE', md[1], flat)
    dark = None
    for d in (0.02, 0.04, 0.07):
        h2 = high(square(b.math('MULTIPLY_ADD', ex, d, s[0]), b.math('MULTIPLY_ADD', ey, d, s[1])), 'Linear')
        over = b.math('SUBTRACT', b.math('MULTIPLY', b.math('SUBTRACT', h2, h), DEEP), b.math('MULTIPLY', rise, d))       # (m above the ray that meets this point)
        k = b.maprange(over, -0.003, 0.017, 0.0, 1.0, 'SMOOTHSTEP')
        dark = k if dark is None else b.math('MAXIMUM', dark, k)
    b._fp = h, b.math('MAXIMUM', pits, b.math('MULTIPLY', b.math('MULTIPLY', dark, near), 0.75)), near
    return b._fp


def _trails(b):
    """Footpaths trodden across the courts since the fall: a network of slightly wandering
    straight-ish lanes (Voronoi cell edges ~20 m apart), broken and soft-edged."""
    pos = b.geom('Position')
    s = b.sep(pos)
    wob = b.noise(pos, 0.08, 2, 0.5)
    p2 = b.comb(b.math('ADD', s[0], b.math('MULTIPLY', wob, 4.0)), b.math('ADD', s[1], b.math('MULTIPLY', wob, 3.0)), 0.0)
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'DISTANCE_TO_EDGE'
    b.set(vor.inputs['Vector'], p2)
    vor.inputs['Scale'].default_value = 0.05
    w = b.maprange(vor.outputs['Distance'], 0.012, 0.045, 1.0, 0.0, 'SMOOTHSTEP')       # ~0.5..0.9 m wide
    keep = b.maprange(b.noise(pos, 0.05, 2, 0.5), 0.42, 0.55, 0.0, 1.0)
    return b.math('MULTIPLY', w, keep)


GLINT = 0.17            # how rough a crystal's face is taken to be (true mirrors would hit the moon once in a hundred thousand)


def _sparkle(b, sm, density=0.85):
    """Snow crystals: a sparse scatter of millimetre facets, each tilted its own way, as a sharp
    clear-coat - under the moon and the lanterns a few of them always flash back at the camera.
    Returns (coat weight, coat normal)."""
    if sm is None:
        return 0.0, None
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'F1'
    b.set(vor.inputs['Vector'], b.geom('Position'))
    vor.inputs['Scale'].default_value = 150.0
    rc = vor.outputs['Color']
    # (kept for the ground near the lens: farther off a facet is far smaller than a pixel, and nothing but noise)
    density = b.math('MULTIPLY', density, b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 14.0, 34.0, 1.0, 0.0))
    tilt = b.vmath('MULTIPLY', b.vmath('SUBTRACT', rc, (0.5, 0.5, 0.5)), (2.6, 2.6, 1.2))
    gn = b.vmath('NORMALIZE', b.vmath('ADD', b.geom('Normal'), tilt))
    on = b.math('GREATER_THAN', b.white(b.vmath('MULTIPLY', rc, (7.1, 3.3, 5.9))), b.math('SUBTRACT', 1.0, density))
    # only facets turned toward the eye: one seen edge-on is all Fresnel - it hides the white snow
    # under it and mirrors the black sky, and the glints turned to pepper
    on = b.math('MULTIPLY', on, b.maprange(b.vmath('DOT_PRODUCT', gn, b.geom('Incoming'), out=1), 0.45, 0.65, 0.0, 1.0))
    return b.math('MULTIPLY', sm, on), gn


def _snow_normal(b, m, nrm=None, amp=1.0, joint=None, trample=False, base=None):
    """Normal for snow-covered parts: a gentle swell and a fine crust instead of the surface below;
    the layer sags a little into the joints beneath, and boot prints dent it where trodden.
    `base`: what to take for the lie of the surface itself, in place of the mesh's own normal."""
    pos = b.geom('Position')
    h = b.math('ADD', b.math('MULTIPLY', b.noise(pos, 0.3, 2, 0.5), 0.6), b.math('MULTIPLY', b.noise(pos, 5.0, 3, 0.55), 0.1))
    h = b.math('ADD', h, b.math('MULTIPLY', b.noise(b.vmath('MULTIPLY', pos, (1.0, 0.45, 1.0)), 0.07, 3, 0.5), 2.6))
    # low drifts that the night's north-west wind has laid: long, soft crests across it, some strides apart, that the moon in the
    # south-east picks out in light and shade
    # (al: metres downwind, ac: across)
    s_ = b.sep(pos)
    al, ac = b.math('MULTIPLY', b.math('SUBTRACT', s_[0], s_[1]), 0.707), b.math('MULTIPLY', b.math('ADD', s_[0], s_[1]), 0.707)
    rip = b.noise(b.comb(al, b.math('MULTIPLY', ac, 0.5), 0.0), 0.42, 3, 0.55, dist=0.35)
    # (kept faint: a courtyard swept by a night's light wind, not a desert of dunes)
    h = b.math('ADD', h, b.math('MULTIPLY', b.maprange(rip, 0.33, 0.67, 0.0, 1.0, 'SMOOTHSTEP'), 0.3))
    # broader ones too, a dozen paces from back to back and a hand deep, here and there over a court where the wind slackened: from a gate tower it is these that
    # the moon models.  (Without them a whole court was one even slate grey)
    bank = b.noise(b.comb(al, b.math('MULTIPLY', ac, 0.7), 11.0), 0.066, 2, 0.4, dist=0.9)
    slack = b.maprange(b.noise(pos, 0.021, 2, 0.5), 0.38, 0.6, 0.3, 1.0, 'SMOOTHSTEP')
    h = b.math('ADD', h, b.math('MULTIPLY', b.math('MULTIPLY', b.maprange(bank, 0.36, 0.64, 0.0, 1.0, 'SMOOTHSTEP'), slack), 2.5))
    # and in places the crests have an edge: a long back toward the wind and a short, steep front away from it, a couple of fingers high,
    # curved, broken off, never two alike
    ph = b.math('FRACT', b.math('ADD', b.math('MULTIPLY', al, 0.27), b.math('MULTIPLY', b.noise(b.comb(b.math('MULTIPLY', al, 0.6), ac, 3.0), 0.07, 2, 0.3), 5.0)))
    # (the front no steeper than loose snow lies, and the crests in slow curves: sharp and wriggling they were white hairs strewn over the court)
    tooth = b.math('MINIMUM', b.math('DIVIDE', ph, 0.66), b.math('DIVIDE', b.math('SUBTRACT', 1.0, ph), 0.34))
    crest = b.maprange(b.noise(b.comb(b.math('MULTIPLY', al, 1.4), b.math('MULTIPLY', ac, 0.55), 7.0), 0.13, 3, 0.55), 0.38, 0.6, 0.0, 1.0, 'SMOOTHSTEP')
    # (from the air, all at once, they are the strokes of a brush, or the grain of a plank: there only a trace of them)
    crest = b.math('MULTIPLY', crest, b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 25.0, 110.0, 0.85, 0.16))
    h = b.math('ADD', h, b.math('MULTIPLY', b.maprange(tooth, 0.0, 1.0, 0.0, 1.0, 'SMOOTHSTEP'), crest))
    # and on them, in patches, the small ripple the wind combs into the last dry powder: crests a hand or two apart across the wind,
    # finger-high at most, that fork and die out; lost to the eye thirty paces off
    small = b.noise(b.comb(b.math('ADD', b.math('MULTIPLY', al, 5.4), b.math('MULTIPLY', b.noise(pos, 0.5, 2, 0.5), 5.0)), b.math('MULTIPLY', ac, 1.5), 0.0), 1.0, 2, 0.45, dist=0.5)
    where = b.math('MULTIPLY', b.maprange(b.noise(pos, 0.22, 3, 0.55), 0.4, 0.62, 0.12, 1.0, 'SMOOTHSTEP'), b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 14.0, 48.0, 1.0, 0.0))
    h = b.math('ADD', h, b.math('MULTIPLY', b.math('MULTIPLY', b.maprange(small, 0.3, 0.7, 0.0, 1.0, 'SMOOTHSTEP'), where), 0.085))
    if joint is not None:
        h = b.math('SUBTRACT', h, b.math('MULTIPLY', joint, 0.022))
    if hasattr(b, '_sw_edge'):                              # the layer ends in a rounded lip where the broom stopped, with a low, lumpy ridge of what it pushed there
        out = b.math('MULTIPLY', b._sw_edge, -1.0)
        ridge = b.math('MULTIPLY', b.maprange(out, 0.1, 0.34, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(out, 0.34, 0.95, 1.0, 0.0, 'SMOOTHSTEP'))
        h = b.math('ADD', h, b.math('ADD', b.maprange(out, -0.05, 0.16, -0.5, 0.0, 'SMOOTHSTEP'),
                                    b.math('MULTIPLY', ridge, b.maprange(b.noise(pos, 1.6, 4, 0.62), 0.3, 0.7, 0.05, 0.75))))
    sn = b.bump(h, 0.55 * amp, 0.16, **({} if base is None else {'normal': base}))
    if hasattr(b, '_lip'):                                  # (its rounded edge along the drip line of an eave: _fresh)
        sn = b.bump(b._lip, 1.0, 0.065, normal=sn)
    if trample:
        # where many have gone or stood it has also been pushed about, in low lumps a forearm wide
        many = b.maprange(_trample(b), 0.36, 0.72, 0.0, 1.0, 'SMOOTHSTEP')
        sn = b.bump(b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', b.noise(pos, 2.3, 3, 0.55, dist=0.3), 0.75), b.math('MULTIPLY', b.noise(pos, 0.8, 2, 0.5), 0.8)), many), 0.5, 0.05, normal=sn)
        sn = b.bump(_footprints(b)[0], 0.55, DEEP, normal=sn)                              # (their walls are soft: at full strength each print had a white line about it)
        _packed(b)
        sn = b.bump(b.math('SUBTRACT', 1.0, b._pk_lie), 0.5, 0.055, normal=sn)              # (the slope down onto the packed snow)
    if nrm is None:
        nrm = b.geom('Normal') if base is None else base
    return b.vmath('NORMALIZE', b.mixc(m, nrm, sn))


def _fresh(b, col, rough, up=(0.7, 0.9), holes=0.0, scale=0.3, joint=None, joint_dark=0.0, sheltered=True, swept=None,
           trample=False, extra=None, gain=1.0, trails=False, dust=0.6):
    """Fresh snow from this evening's fall: an unbroken layer on every up-facing open surface,
    thinning to nothing under the eaves (baked shelter map), its depth and brightness drifting
    softly; `holes` lets the surface show through in places, `joint` darkens faintly where the
    layer sags into brick joints, `trample` greys and breaks it where crowds stood.
    Returns (col, rough, mask)."""
    if not SNOW['on']:
        return col, rough, None
    pos = b.geom('Position')
    nz = b.sep(b.geom('Normal'))[2]
    m = b.maprange(nz, up[0], up[1], 0.0, 1.0, 'SMOOTHSTEP')
    n1 = b.noise(pos, scale, 5, 0.62)
    n2 = b.noise(pos, 1.7, 3, 0.55)
    if holes > 0:
        t = 0.30 + 0.4 * holes
        m = b.math('MULTIPLY', m, b.maprange(b.math('ADD', n1, b.math('MULTIPLY', b.math('SUBTRACT', n2, 0.5), 0.25)), t - 0.06, t + 0.02, 0.0, 1.0))
    if extra is not None:
        m = b.math('MULTIPLY', m, extra)
    lip = None
    if sheltered:
        _, opn = _snow_field(b)
        # the drip line under the eaves: the layer ends there in an edge of its own, a hand high and rounded off, in long lobes as the wind has laid it
        # and crumbled a little
        # (it used to run out in a fringe as wide as the brush it seemed painted with)
        v = b.math('ADD', b.math('ADD', opn, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.42, 3, 0.5), 0.5), 0.46)),
                   b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 5.0, 2, 0.5), 0.5), 0.035))
        full = b.maprange(v, 0.468, 0.488, 0.0, 1.0)
        b._lip = b.maprange(v, 0.468, 0.55, 0.0, 1.0, 'SMOOTHSTEP')
        # beyond it lies what little the wind has carried in: grains and thin crusts, close together by the edge and few a stride farther, more of it
        # (`dust`) on the open courts than on a step
        nigh = b.maprange(v, 0.47 - 0.3 * dust, 0.47, 0.0, 1.0)
        bits = b.math('ADD', b.math('MULTIPLY', b.noise(pos, 2.4, 3, 0.6), 0.55), b.math('MULTIPLY', b.noise(pos, 21.0, 3, 0.7), 0.45))
        bits = b.math('ADD', bits, b.math('MULTIPLY', b.math('MULTIPLY', nigh, nigh), 0.12 * dust))
        dst = b.math('MULTIPLY', b.maprange(bits, 0.6, 0.65, 0.0, 0.85), b.maprange(nigh, 0.0, 0.15, 0.0, 1.0))
        m = b.math('MULTIPLY', m, b.math('MAXIMUM', full, dst))
        lip = b.maprange(v, 0.48, 0.53, 0.9, 1.0)
        # (the stone right under the edge lies in its shadow)
        col = b.mixc(b.math('MULTIPLY', b.maprange(v, 0.435, 0.47, 0.0, 0.5), b.maprange(nz, 0.8, 0.95, 0.0, 1.0)), col, (0.01, 0.01, 0.012))
    if swept is not None:
        m = b.math('MULTIPLY', m, b.math('SUBTRACT', 1.0, swept))
    # the layer's brightness: broad drifts and a fine crust
    # (the wind has drawn it out in long streaks from the north-west, loose powder beside packed crust: even all over, a court was a
    # sheet of grey card)
    big = b.noise(pos, 0.04, 3, 0.5)
    xy = b.sep(pos)
    # (in slow bends, as it goes round the halls: dead parallel over a whole court they were the marks of a brush)
    # (and no more than a little, or they lie round one another like the rings of a pond)
    bend = b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.0105, 2, 0.45), 0.5), 5.0)
    wind = b.noise(b.comb(b.math('MULTIPLY', b.math('SUBTRACT', xy[0], xy[1]), 0.026), b.math('ADD', b.math('MULTIPLY', b.math('ADD', xy[0], xy[1]), 0.17), bend), 0.0), 1.0, 4, 0.55, dist=0.4)
    k = b.math('MULTIPLY', b.maprange(big, 0.3, 0.7, 0.88, 1.0), b.maprange(n2, 0.2, 0.8, 0.93, 1.0))
    wind = b.mixf(b.maprange(b.noise(pos, 0.028, 3, 0.55), 0.4, 0.58, 0.25, 1.0, 'SMOOTHSTEP'), 0.64, wind)                 # (in tongues that begin and end)
    # (faintly: the drifts lie across the wind, and where streaks as strong crossed them the snow was hatched with a brush)
    k = b.math('MULTIPLY', k, b.maprange(wind, 0.36, 0.64, 0.945, 1.0, 'SMOOTHSTEP'))
    k = b.math('MULTIPLY', k, gain)
    if lip is not None:
        k = b.math('MULTIPLY', k, lip)
    if joint is not None and joint_dark > 0:
        k = b.math('MULTIPLY', k, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', joint, joint_dark)))
    sc = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    if trails:
        tl = _trails(b)
        fp = b.noise(pos, 6.0, 2, 0.5)                                   # footprint dents
        sc = b.mixc(b.math('MULTIPLY', tl, b.maprange(fp, 0.3, 0.7, 0.55, 0.85)), sc, (0.4, 0.41, 0.44))
    wet = None
    if trample:
        # trodden: compacted, greyed snow full of boot prints, scuffed in metre-wide patches and
        # carrying grit from the boots; where the crowd milled longest it is churned to slush,
        # dark and wet, with the paving showing through
        tr = _trample(b)
        _, fp, near = _footprints(b)
        churn = b.noise(pos, 1.3, 3, 0.62)
        trc = b.math('MULTIPLY', tr, b.maprange(churn, 0.3, 0.7, 0.72, 1.18))
        # (greyest where crowds stood a long while; a lane walked once only dulls the crust)
        # (packed snow stays snow: a dulled, dimpled white, greying only a little - never the dark
        # smudge of bare wet paving except in a few churned spots)
        # (where a few have gone it is their prints that show, not the snow between them: a grey band there was a crack in plaster)
        # (close by it is as bright as the snow beside it, and dark in the pits alone: greyed all over it was felt.  Where the prints are too
        # small to be seen, what they take from it in all)
        k2 = b.maprange(b.math('POWER', trc, 1.3), 0.26, 0.85, 1.0, b.mixf(near, 0.78, 0.93))
        sc = b.mixc(1.0, sc, b.comb(k2, k2, k2), 'MULTIPLY')
        # Beaten in patches: here hard and dirty with what fell from the boots, a stride farther loose and white, kicked up again; all this in the
        # thick of it, none along its edges
        patch = b.math('ADD', b.math('MULTIPLY', b.noise(pos, 0.75, 4, 0.62, dist=0.4), 0.62), b.math('MULTIPLY', b.noise(pos, 3.6, 3, 0.6), 0.38))
        k3 = b.mixf(b.maprange(trc, 0.32, 0.68, 0.0, 1.0), 1.0, b.maprange(patch, 0.38, 0.6, 0.76, 1.04, 'SMOOTHSTEP'))
        sc = b.mixc(1.0, sc, b.comb(k3, k3, k3), 'MULTIPLY')
        sc = b.mixc(b.math('MULTIPLY', b.maprange(trc, 0.45, 0.95, 0.0, 0.34), b.maprange(patch, 0.4, 0.58, 1.0, 0.1)), sc, (0.4, 0.365, 0.32))
        # (in the streets of the town carts and beasts go too, and there it is brown slush by the evening)
        town = b.math('MULTIPLY', b.maprange(xy[1], -1853.0, -1848.0, 1.0, 0.0), b.maprange(trc, 0.4, 0.95, 0.0, 0.55))
        sc = b.mixc(town, sc, (0.27, 0.235, 0.2))
        # in the pits less light arrives, and what does has gone through snow and is bluer
        sc = b.mixc(b.math('MULTIPLY', fp, 0.75), sc, b.mixc(1.0, sc, (0.42, 0.47, 0.56), 'MULTIPLY'))
        # and packed hard by many it is a duller white, mottled with what fell from their boots
        pk = _packed(b)
        sc = b.mixc(b.math('MULTIPLY', pk, b.maprange(churn, 0.3, 0.7, 0.05, 0.4)), sc, b.mixc(1.0, sc, (0.8, 0.8, 0.8), 'MULTIPLY'))
        m = b.math('MULTIPLY', m, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', b.maprange(tr, 0.9, 1.0, 0.0, 0.3),
                                                                  b.maprange(n1, 0.45, 0.6, 0.9, 0.0))))
        wet = b.maprange(b.math('ADD', trc, b.math('MULTIPLY', b.math('SUBTRACT', n1, 0.5), 0.3)), 1.1, 1.25, 0.0, 1.0)
        sc = b.mixc(wet, sc, (0.3, 0.29, 0.28))                                              # slush
    # (snow is matt: smoother than this, a lantern standing over it drew a bright streak down the snow toward the eye, as on a wet
    # street, and a trodden track glittered like cobbles in the rain)
    out_rough = b.mixf(m, rough, 0.92)
    if trample:
        # packed snow is smoothed by the boots a little
        out_rough = b.mixf(m, rough, b.mixf(b.maprange(trc, 0.3, 0.9, 0.0, 1.0), 0.92, 0.78))
    if wet is not None:
        out_rough = b.mixf(b.math('MULTIPLY', wet, m), out_rough, 0.45)
    return b.mixc(m, col, sc), out_rough, m


# lanes swept clear of tonight's snow (x0, x1, y0, y1, broom 0 = along y / 1 = across): the flights either
# side of the carved slab, up the three-tier terrace, over its deck to the porch, and down behind
SWEPT = [(1.9, 7.2, -152.6, -129.0, 0), (-7.2, -1.9, -152.6, -129.0, 0), (-6.2, 6.2, -131.0, -117.6, 1),
         (2.4, 7.2, 23.5, 46.6, 0), (-7.2, -2.4, 23.5, 46.6, 0)]


def _swept(b):
    """1 where the brooms have been tonight: ragged at the edges, with thin combed streaks of snow left
    behind by the bamboo twigs."""
    if hasattr(b, '_sw'):
        return b._sw
    pos = b.geom('Position')
    s = b.sep(pos)
    # (the sweeper follows no line: the edge wanders by a stride or two along the way, and is ragged by a hand's breadth)
    w = b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.7, 4, 0.62), 0.5), 1.5),
               b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.15, 2, 0.5), 0.5), 3.6))
    acc = far = None
    for (x0, x1, y0, y1, turn) in SWEPT:
        mx = b.math('MINIMUM', b.math('SUBTRACT', s[0], x0), b.math('SUBTRACT', x1, s[0]))
        my = b.math('MINIMUM', b.math('SUBTRACT', s[1], y0), b.math('SUBTRACT', y1, s[1]))
        e = b.math('ADD', b.math('MINIMUM', mx, my), w)
        far = e if far is None else b.math('MAXIMUM', far, e)
        t = b.maprange(e, -0.06, 0.12, 0.0, 1.0)
        u, v = (s[0], s[1]) if turn == 0 else (s[1], s[0])
        # each sweep of the broom a shallow arc of fine parallel scratches
        row = b.math('FLOOR', b.math('MULTIPLY', v, 0.62))
        arc = b.math('ADD', u, b.math('MULTIPLY', b.math('SINE', b.math('ADD', b.math('MULTIPLY', v, 1.9), b.math('MULTIPLY', b.white(row), 1.3))), 0.1))
        comb = b.noise(b.comb(b.math('MULTIPLY', arc, 21.0), b.math('ADD', b.math('MULTIPLY', v, 0.5), b.math('MULTIPLY', row, 3.7)), 0.0), 1.0, 4, 0.62)
        left = b.math('MULTIPLY', b.maprange(comb, 0.54, 0.8, 0.0, 0.24), b.maprange(b.noise(pos, 0.45, 4, 0.62), 0.42, 0.62, 0.0, 1.0))
        t = b.math('MULTIPLY', t, b.math('SUBTRACT', 1.0, left))
        acc = t if acc is None else b.math('MAXIMUM', acc, t)
    b._sw = acc
    b._sw_edge = far                                       # (metres in from the edge of what was swept: _snow_normal heaps the broom's leavings along it)
    return acc


def m_snow_tread(name):
    """The same snow turned over by feet: it never stands higher than a hand, so it keeps its own relief right down to the ground."""
    return m_snow_bank(name, melt=False)


def m_snow_bank(name, melt=True):
    """Snow shovelled off the ways into banks (fc.banks): where it runs out it is the very snow of the
    court; as it rises it turns lumpy, greyer in the hollows, with grit carried up by the shovel.
    melt: its foot takes the light as the level ground does (under a low moon the slope would end in a hard, bright edge)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    nz = b.sep(b.geom('Normal'))[2]
    big, n2 = b.noise(pos, 0.04, 3, 0.5), b.noise(pos, 1.7, 3, 0.55)
    k = b.math('MULTIPLY', b.maprange(big, 0.3, 0.7, 0.84, 1.0), b.maprange(n2, 0.2, 0.8, 0.93, 1.0))      # (as in _fresh)
    c = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    up = b.maprange(s[2], 0.05, 0.16, 0.0, 1.0, 'SMOOTHSTEP')
    clod = b.noise(pos, 7.0, 4, 0.62)
    grit = b.math('MULTIPLY', b.maprange(b.noise(pos, 1.1, 4, 0.65), 0.45, 0.72, 0.0, 1.0), up)
    c = b.mixc(b.math('MULTIPLY', grit, 0.12), c, (0.5, 0.51, 0.53))
    c = b.mixc(b.math('MULTIPLY', b.maprange(b.noise(pos, 26.0, 2, 0.6), 0.71, 0.78, 0.0, 0.4), up), c, (0.2, 0.2, 0.21))          # specks
    # the cut face: scraped flat by the spade, a little ice in it
    face = b.maprange(nz, 0.8, 0.55, 0.0, 1.0)
    c = b.mixc(b.math('MULTIPLY', face, 0.3), c, (0.68, 0.73, 0.8))
    # (and where it runs out over ground that has been trodden since, it has been trodden with it: clean to its last centimetre, it ended
    # there in a pale, jagged edge like torn paper)
    trod, _, _ = _fresh(b, (0.3, 0.3, 0.3), 0.6, up=(-0.9, -0.5), scale=0.06, trample=True)
    c = b.mixc(up, trod, c)
    # the spade's own marks down it, and the layers of the fall across
    scr = b.math('ADD', b.noise(b.vmath('MULTIPLY', pos, (2.0, 15.0, 1.2)), 1.0, 3, 0.55), b.math('MULTIPLY', b.noise(b.vmath('MULTIPLY', pos, (0.6, 0.6, 26.0)), 1.0, 2, 0.5), 0.8))
    # (soft lumps: a fine hard grain in a low light makes gravel of it)
    h = b.math('ADD', b.math('MULTIPLY', clod, 0.42), b.math('MULTIPLY', b.noise(pos, 2.4, 2, 0.5), 1.0))
    # (and close by, what crumbled between the lumps: rounded grains a finger wide, lying in drifts)
    near = b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 5.0, 15.0, 1.0, 0.0)
    loose = b.math('MULTIPLY', b.maprange(b.noise(pos, 2.3, 4, 0.66), 0.44, 0.62, 0.0, 1.0), b.maprange(b.noise(pos, 41.0, 3, 0.7), 0.42, 0.74, 0.0, 1.0, 'SMOOTHSTEP'))
    h = b.math('ADD', h, b.math('MULTIPLY', b.math('MULTIPLY', near, loose), 0.22))
    h = b.math('ADD', b.math('MULTIPLY', h, up), b.math('MULTIPLY', face, b.math('MULTIPLY', scr, 0.6)))
    cw, cn = _sparkle(b, 1.0, 0.5)
    nrm = b.bump(h, 0.55, 0.05)
    if melt:
        nrm = b.vmath('NORMALIZE', b.mixc(b.math('MAXIMUM', b.maprange(s[2], 0.02, 0.13, 0.0, 1.0, 'SMOOTHSTEP'), face), (0.0, 0.0, 1.0), nrm))
    b.out(b.principled(base=c, rough=0.9, normal=nrm, coat=cw, coat_rough=GLINT, **{'Coat Normal': cn}))
    return m


def m_snow_clod(name):
    """A loose lump off the shovel: clean snow right through, and the light comes through it - a clod with a dark side is a stone."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 9.0, 3, 0.6)
    k = b.maprange(n, 0.25, 0.8, 0.92, 1.0)
    c = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    # (broken snow is a crumb of grains, not a cast surface: seen from near by only, further off it would glitter)
    crumb = b.math('MULTIPLY', b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], 4.0, 13.0, 1.0, 0.0), b.noise(pos, 170.0, 2, 0.7))
    nrm = b.bump(b.math('ADD', b.math('ADD', n, b.math('MULTIPLY', b.noise(pos, 40.0, 2, 0.6), 0.34)), b.math('MULTIPLY', crumb, 0.13)), 0.6, 0.02)
    cw, cn = _sparkle(b, 1.0, 0.5)
    # (light goes a hand deep into loose snow, wanders about and comes out on every side: no face of a clod is much darker than the snow it lies on.
    # Lit by its slopes alone, each lump that leaned from the low moon was a pebble, each plate a slate.)
    b.out(b.principled(base=c, rough=0.85, normal=nrm, coat=cw, coat_rough=GLINT, sss=0.9,
                       **{'Coat Normal': cn, 'Subsurface Radius': (1.0, 1.0, 1.0), 'Subsurface Scale': 0.035}))
    return m


def m_snow(name):
    """Banked snow / slush along the swept imperial ways."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 1.6, 5, 0.6)
    dirt = b.noise(pos, 0.4, 4, 0.6)
    # shovelled tonight: clean on top, a little grey grit toward the foot of the heap
    foot = b.maprange(b.sep(pos)[2], 0.02, 0.12, 1.0, 0.0)
    c = b.mixc(b.math('MAXIMUM', b.maprange(dirt, 0.45, 0.75, 0.0, 0.32), b.math('MULTIPLY', foot, 0.45)), SNOW['col'], (0.36, 0.355, 0.35))
    clods = b.noise(pos, 6.0, 3, 0.6)
    # the shovel's scrapes down the cut face at the kerb: vertical grooves a few fingers apart
    face = b.maprange(b.math('ABSOLUTE', b.sep(b.geom('Normal'))[0]), 0.45, 0.8, 0.0, 1.0)
    scr = b.noise(b.vmath('MULTIPLY', pos, (0.5, 14.0, 0.35)), 1.0, 2, 0.5)
    h = b.math('ADD', b.math('ADD', n, b.math('MULTIPLY', clods, 0.4)), b.math('MULTIPLY', face, b.math('MULTIPLY', scr, 0.9)))
    cw, cn = _sparkle(b, 1.0, 0.5)
    b.out(b.principled(base=c, rough=0.7, normal=b.bump(h, 1.0, 0.08), coat=cw, coat_rough=GLINT,
                       **{'Coat Normal': cn}))
    return m


def _roof_snow(name, glaze):
    """Tonight's snow on a glazed roof (fc.roof Roof._slab).  Its points carry how deep it lies over the crests of the rolls ('dep', m): where it is deep it is
    smooth and white; where it thins, the rows come up one by one, greyed, and at last the wet glaze along their backs.
    UV: u = rib pitches across the slope (a crest at every whole number), v = metres up it."""
    m = new_mat(name)
    b = NB(m.node_tree)
    M_ = b.math
    pos = b.geom('Position')
    uv = b.sep(b.coord('UV'))
    du = M_('ABSOLUTE', M_('SUBTRACT', M_('FRACT', M_('ADD', uv[0], 0.5)), 0.5))
    ridge = b.maprange(du, 0.0, 0.4, 1.0, 0.0, 'SMOOTHSTEP')
    rib_id = M_('FLOOR', M_('ADD', uv[0], 0.5))
    # (long low swells that lie along the slope, three times as wide as they are high.  Round ones all over a great roof, dark and light by
    # turns, were a camouflage net)
    n1 = b.noise(b.comb(M_('MULTIPLY', uv[0], 0.034), M_('MULTIPLY', uv[1], 0.3), M_('MULTIPLY', b.sep(pos)[2], 0.05)), 1.0, 2, 0.5)
    n2 = b.noise(pos, 4.0, 3, 0.55)
    n3 = b.noise(pos, 17.0, 4, 0.62)                              # (the crust the wind left: without it the blanket is a sheet of plastic)
    along = b.noise(b.comb(M_('MULTIPLY', rib_id, 0.731), M_('MULTIPLY', uv[1], 0.9), M_('MULTIPLY', b.sep(pos)[2], 0.02)), 1.0, 3, 0.6)          # (on every roll by itself)
    deep = M_('ADD', b.attr('dep', out='Fac'), M_('ADD', M_('MULTIPLY', M_('SUBTRACT', along, 0.5), 0.05), M_('MULTIPLY', M_('SUBTRACT', n2, 0.5), 0.02)))
    thin = b.maprange(deep, 0.012, 0.105, 1.0, 0.0, 'SMOOTHSTEP')
    # the wet back of a roll, wider the less there lies on it (half its width in pitches; the roll itself is 0.26)
    wide = b.maprange(deep, -0.02, 0.024, 0.3, -0.04)
    bare = b.maprange(M_('ADD', M_('SUBTRACT', wide, du), M_('MULTIPLY', M_('SUBTRACT', n3, 0.5), 0.09)), 0.0, 0.05, 0.0, 1.0, 'SMOOTHSTEP')
    crest = M_('MULTIPLY', M_('POWER', ridge, 2.1), thin)
    # (and a great white slope is no sheet of paper: the wind has polished it in long smears, duller than the loose snow between)
    smear = b.maprange(b.noise(b.comb(M_('MULTIPLY', M_('ADD', uv[0], M_('MULTIPLY', uv[1], 1.4)), 0.09), M_('MULTIPLY', uv[1], 0.55), 0.0), 1.0, 4, 0.6), 0.42, 0.66, 1.0, 0.92)
    k = M_('MULTIPLY', M_('MULTIPLY', M_('MULTIPLY', b.maprange(n1, 0.3, 0.7, 0.93, 1.0), b.maprange(n3, 0.3, 0.7, 0.94, 1.0)), smear), b.maprange(crest, 0.0, 1.0, 1.0, 0.62))
    sc = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    c = b.mixc(bare, sc, glaze)
    h = M_('ADD', M_('MULTIPLY', M_('MULTIPLY', ridge, thin), 0.7), M_('ADD', M_('MULTIPLY', n1, 1.2), M_('ADD', M_('MULTIPLY', n2, 0.16), M_('MULTIPLY', n3, 0.09))))
    nrm = b.bump(h, 0.32, 0.035)
    cw, cn = _sparkle(b, M_('SUBTRACT', 1.0, bare))
    bs = b.principled(base=c, rough=b.mixf(bare, 0.74, 0.22), normal=nrm, coat=cw, coat_rough=GLINT, **{'Coat Normal': cn})
    b.out(bs)
    return m


def m_roof_snow_y(name):
    return _roof_snow(name, (0.42, 0.25, 0.04))


def m_roof_snow_g(name):
    return _roof_snow(name, (0.05, 0.17, 0.07))


def m_roof_snow_gray(name):
    return _roof_snow(name, (0.09, 0.09, 0.1))


def m_snow_cap(name):
    """Snow lying where it fell on copings, merlons, rails and posts: clean, softly uneven."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 1.4, 4, 0.6)
    k = b.maprange(n, 0.25, 0.75, 0.9, 1.0)
    c = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    cw, cn = _sparkle(b, 1.0, 0.5)
    b.out(b.principled(base=c, rough=0.68, normal=b.bump(n, 0.6, 0.06), coat=cw, coat_rough=GLINT, **{'Coat Normal': cn}))
    return m


def m_coping_snow(name, tile=(0.27, 0.145, 0.032)):
    """The snow along the walls' copings: slid off in places, from somewhere up the slope down to the eave and a metre
    or three wide, so that the wet rolls of glazed tile show - from the air no wall is an unbroken white line."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 1.4, 4, 0.6)
    k = b.maprange(n, 0.25, 0.75, 0.86, 1.0)
    uv = b.sep(b.coord('UV'))                                            # (metres along the wall, place on the slopes: see site._coping_snow)
    roll = b.math('MULTIPLY_ADD', b.math('COSINE', b.math('MULTIPLY', uv[0], 2 * math.pi / 0.26)), 0.5, 0.5)
    # it broke along a soft, wandering line that hangs a little lower in the channels between the rolls, and only here and there
    # right from the ridge; whole stretches of wall hold less than others.  (Steps from roll to roll made it a row of teeth.)
    big = b.noise(pos, 0.035, 3, 0.6)
    p1 = b.comb(uv[0], b.math('MULTIPLY', b.math('SIGN', uv[1]), 40.0), 0.0)            # (the same all the way down the slope)
    slide = b.math('ADD', b.noise(p1, 0.36, 2, 0.45), b.math('MULTIPLY', b.math('SUBTRACT', big, 0.5), 0.5))
    lump = b.noise(p1, 1.5, 2, 0.5)
    # (it lets go in blocks: steep, ragged sides that keep to a channel for a while, and a torn upper edge - not a scallop)
    torn = b.math('MULTIPLY', b.math('SUBTRACT', b.noise(p1, 5.0, 4, 0.7), 0.5), 0.3)
    top = b.math('ADD', b.maprange(b.math('ADD', slide, b.math('MULTIPLY', torn, 0.1)), 0.575, 0.625, 1.12, b.maprange(b.noise(p1, 0.21, 1, 0.5), 0.35, 0.65, 0.12, 0.8)),
                 b.math('ADD', torn, b.math('MULTIPLY', b.math('SUBTRACT', lump, 0.5), 0.3)))
    under = b.math('SUBTRACT', b.math('ADD', b.math('ABSOLUTE', uv[1]), b.math('MULTIPLY', b.math('SUBTRACT', n, 0.5), 0.05)),
                   b.math('ADD', top, b.math('MULTIPLY', b.math('SUBTRACT', 1.0, roll), 0.045)))
    gone = b.maprange(under, 0.0, 0.035, 0.0, 1.0)
    dull = b.maprange(roll, 0.1, 0.8, 0.28, 1.35)
    dull = b.math('MULTIPLY', dull, b.maprange(under, 0.02, 0.2, 0.3, 1.0, 'SMOOTHSTEP'))      # (in the shade of the slab above)
    t = b.mixc(1.0, tile, b.comb(dull, dull, dull), 'MULTIPLY')
    # crumbs of it are left on the bared tiles, most of them in the channels
    left = b.math('MULTIPLY', b.maprange(b.noise(pos, 5.5, 3, 0.6), 0.56, 0.64, 0.0, 0.85), b.maprange(roll, 0.25, 0.6, 1.0, 0.0))
    t = b.mixc(left, t, SNOW['col'])
    c = b.mixc(gone, b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY'), t)
    lie = b.math('ADD', b.math('MULTIPLY', n, 0.036), b.math('MULTIPLY', gone, b.math('SUBTRACT', b.math('MULTIPLY', roll, 0.05), 0.09)))
    b.out(b.principled(base=c, rough=b.mixf(gone, 0.68, 0.4), normal=b.bump(lie, 0.8, 1.0)))
    return m


def m_coping_snow_gray(name):
    return m_coping_snow(name, tile=(0.055, 0.056, 0.058))


def m_coping_snow_green(name):
    return m_coping_snow(name, tile=(0.03, 0.09, 0.045))


def m_snow_drift(name):
    """Drifted snow heaped against the feet of walls and terraces (fc.snowmap.drifts): the same
    fresh layer as the courts it rises out of, so the two meet without a seam."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c, rough, sm = _fresh(b, (0.3, 0.3, 0.3), 0.6, up=(-0.2, 0.25), scale=0.06, trample=True)
    # (on the town's ground it is clean only where it lies deep, and runs out as grey as what is trodden round it (m_ground): white to its very
    # edge, it lay along the foot of the city wall like torn paper)
    lies = b.sep(b.coord('UV'))
    c = b.mixc(b.math('MULTIPLY', lies[1], b.maprange(lies[0], 0.03, 0.42, 0.35, 0.06, 'SMOOTHSTEP')), c, (0.36, 0.37, 0.39))
    cw, cn = _sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    # (and it rises out of level snow little by little: a slope that began at once caught the low moon all along its edge, and lay there like a kerb)
    turn = b.maprange(lies[0], 0.0, 0.34, 0.0, 1.0, 'SMOOTHSTEP')
    lie = b.vmath('NORMALIZE', b.vmath('ADD', b.vmath('MULTIPLY', b.geom('Normal'), b.comb(turn, turn, turn)), b.comb(0.0, 0.0, b.math('SUBTRACT', 1.0, turn))))
    b.out(b.principled(base=c, rough=rough, normal=_snow_normal(b, sm, None, trample=True, base=lie), coat=cw, coat_rough=GLINT, **kw))
    return m


def _roof_loss(b):
    """(combed, thawed): what a roof has lost of tonight's snow, 0..1, no two alike.  The north-west wind
    has combed the slopes that face it, down to the rolls of tile, in broad ragged fields; and over
    rooms with a fire in them - one roof in four - it has sunk and slid from the ridge down."""
    if hasattr(b, '_loss'):
        return b._loss
    o = b.n('ShaderNodeObjectInfo').outputs['Random']
    pos = b.geom('Position')
    N = b.sep(b.geom('Normal'))
    lee = b.math('ADD', b.math('MULTIPLY', N[0], -0.6), b.math('MULTIPLY', N[1], 0.8))
    wind = b.maprange(lee, 0.05, 0.4, 0.42, 1.0)
    big, fine = b.noise(pos, 0.12, 4, 0.62), b.noise(pos, 0.8, 4, 0.65)
    n = b.math('ADD', big, b.math('MULTIPLY', b.math('SUBTRACT', fine, 0.5), 0.45))
    k = b.math('ADD', n, b.math('MULTIPLY', b.math('SUBTRACT', o, 0.5), 0.34))
    combed = b.math('MULTIPLY', wind, b.maprange(k, 0.42, 0.62, 0.0, 1.0))
    warm = b.math('GREATER_THAN', b.math('FRACT', b.math('MULTIPLY', o, 13.7)), 0.75)
    thawed = b.math('MULTIPLY', warm, b.maprange(b.math('ADD', n, b.math('MULTIPLY', b.math('FRACT', b.math('MULTIPLY', o, 41.0)), 0.16)), 0.5, 0.62, 0.0, 1.0))
    b._loss = (combed, thawed)
    return b._loss


def m_tile_y(name, hi=(0.66, 0.315, 0.036), lo=(0.5, 0.222, 0.025)):
    """筒瓦 glazed ribs. UV: v = metres along the rib."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    # UV u = rib_id*10 + profile position, v = metres along the rib
    seg = b.math('FLOOR', b.math('DIVIDE', uv[1], 0.385))
    rib = b.math('FLOOR', b.math('DIVIDE', uv[0], 10.0))
    orand = b.n('ShaderNodeObjectInfo').outputs['Random']
    rnd = b.white(b.comb(seg, rib, orand))
    rnd2 = b.white(b.comb(rib, seg, b.math('ADD', orand, 0.37)))
    col, big = _glaze_color(b, hi, lo)
    # tile-to-tile: some darker and browner, a few greener (old repairs)
    col = b.mixc(b.math('MULTIPLY', b.math('POWER', rnd, 2.0), 0.6), col, b.mixc(0.5, lo, (0.26, 0.105, 0.018)))
    col = b.mixc(b.math('MULTIPLY', b.math('GREATER_THAN', rnd2, 0.93), 0.6), col, (0.32, 0.2, 0.05))
    # weathering streaks running down each rib
    st = b.noise(b.comb(b.math('MULTIPLY', rib, 0.61), b.math('MULTIPLY', uv[1], 0.22), orand), 1.0, 3, 0.55)
    dk = b.maprange(st, 0.52, 0.75, 1.0, 0.62)
    col = b.mixc(1.0, col, b.comb(dk, dk, dk), 'MULTIPLY')
    fr = b.math('FRACT', b.math('DIVIDE', uv[1], 0.385))
    joint = b.maprange(fr, 0.0, 0.07, 0.0, 1.0, 'SMOOTHSTEP')
    nrm = b.bump(joint, 0.6, 0.02)
    ring = b.maprange(fr, 0.02, 0.075, 0.5, 1.0, 'SMOOTHSTEP')
    col = b.mixc(1.0, col, b.comb(ring, ring, ring), 'MULTIPLY')
    rough = b.math('ADD', b.maprange(big, 0.2, 0.8, 0.14, 0.34), b.math('MULTIPLY', rnd2, 0.12))
    # tonight's snow lies over them as a slab of its own (fc.roof Roof.snow); where it has gone only a broken line
    # is left along the backs of some of the rolls
    prof = b.math('FRACT', b.math('DIVIDE', uv[0], 10.0))
    dist = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('MULTIPLY', prof, 10.0), 0.5))
    left = b.noise(b.comb(b.math('MULTIPLY', rib, 0.83), b.math('MULTIPLY', uv[1], 0.9), orand), 1.0, 4, 0.62)
    crest = b.math('MULTIPLY', b.maprange(dist, 0.1, 0.17, 1.0, 0.0), b.maprange(left, 0.6, 0.68, 0.0, 0.8))
    col, rough, sm = _fresh(b, col, rough, up=(0.05, 0.3), scale=0.5, extra=crest, sheltered=False)
    coat = 0.6 if sm is None else b.mixf(sm, 0.6, 0.0)
    bs = b.principled(base=col, rough=rough, coat=coat, coat_rough=0.11, spec=0.5, normal=nrm)
    b.out(bs)
    return m


def _boarded_under(b, surf):
    """Seen from below (a free-standing frame's little roof) the tile layer is the 望板 boarding
    over the rafters: dark, red-ochre painted timber, not the back of the glaze."""
    under = b.principled(base=(0.1, 0.038, 0.026), rough=0.72)
    mx = b.n('ShaderNodeMixShader')
    # (told by the normal, which always turns to the viewer - not by Backfacing: the faces of
    # some slopes are wound downward)
    b.link(b.math('LESS_THAN', b.sep(b.geom('Normal'))[2], 0.0), mx.inputs[0])
    b.link(surf.outputs[0], mx.inputs[1])
    b.link(under.outputs[0], mx.inputs[2])
    return mx.outputs[0]


def m_tile_y_pan(name, hi=(0.4, 0.185, 0.024), lo=(0.24, 0.105, 0.014)):
    """板瓦 base surface between ribs: darker, grooved along slope.  Lingering snow lies in these
    channels: unbroken white lines on the shaded north slopes, broken streaks on the south slopes
    where the sun has been at it - so each roof reads as yellow rolls between lines of snow."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    col, big = _glaze_color(b, hi, lo)
    fr = b.math('FRACT', b.math('DIVIDE', uv[1], 0.26))
    lap = b.maprange(fr, 0.0, 0.12, 0.0, 1.0, 'SMOOTHSTEP')
    nrm = b.bump(lap, 0.5, 0.015)
    rough = b.maprange(big, 0.2, 0.8, 0.3, 0.55)
    if SNOW['on']:
        gn = b.sep(b.geom('Normal'))
        streak = b.noise(b.comb(b.math('MULTIPLY', uv[0], 2.6), b.math('MULTIPLY', uv[1], 0.22), b.n('ShaderNodeObjectInfo').outputs['Random']),
                         1.0, 3, 0.5)
        # (seen only where the slab over them has gone: a film of packed snow left lodged in nearly all the channels, so that the
        # scoured part is a pinstripe of glaze and white and not a pattern of dashes; here and there it is worn through)
        sm = b.maprange(b.math('ADD', streak, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(b.geom('Position'), 0.35, 3, 0.6), 0.5), 0.6)), 0.3, 0.52, 0.0, 1.0)
        sm = b.math('MULTIPLY', sm, b.maprange(b.noise(b.geom('Position'), 7.0, 4, 0.7), 0.3, 0.5, 0.45, 1.0))
        sm = b.math('MULTIPLY', sm, SNOW['amount'])
        fine = b.noise(b.geom('Position'), 3.0, 3, 0.5)
        sc = b.mixc(fine, SNOW['col'], tuple(c * 0.86 for c in SNOW['col']))
        col = b.mixc(sm, col, sc)
        rough = b.mixf(sm, rough, 0.72)
        coat = b.mixf(sm, 0.35, 0.0)
    else:
        coat = 0.35
    bs = b.principled(base=col, rough=rough, coat=coat, coat_rough=0.1, normal=nrm)
    b.out(_boarded_under(b, bs))
    return m


def m_tile_gray(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    obj = b.coord('Object')
    n = b.noise(obj, 0.3, 4, 0.6)
    col = b.mixc(n, (0.055, 0.058, 0.062), (0.09, 0.092, 0.095))
    uv = b.sep(b.coord('UV'))
    fr = b.math('FRACT', b.math('DIVIDE', uv[1], 0.22))
    nrm = b.bump(b.maprange(fr, 0, 0.1, 0, 1, 'SMOOTHSTEP'), 0.5, 0.01)
    # grey roofs carry their snow in the channels between the rolls (u is across the slope)
    ch = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.math('DIVIDE', uv[0], 0.36)), 0.5)), 0.12, 0.3, 1.0, 0.0)
    combed, thawed = _roof_loss(b)
    keep = b.math('MULTIPLY', ch, b.maprange(b.math('ADD', b.noise(b.geom('Position'), 1.1, 4, 0.6), b.math('MULTIPLY', b.math('SUBTRACT', combed, thawed), 0.1)), 0.48, 0.55, 0.0, 1.0))
    col, rough, _ = _fresh(b, col, 0.82, up=(0.4, 0.6), scale=0.12, extra=keep, sheltered=False)
    b.out(b.principled(base=col, rough=rough, normal=nrm))
    return m


def m_tile_green(name):
    return m_tile_y(name, hi=(0.10, 0.30, 0.12), lo=(0.05, 0.16, 0.07))


def m_tile_green_pan(name):
    return m_tile_y_pan(name, hi=(0.06, 0.18, 0.08), lo=(0.03, 0.09, 0.04))


def m_tile_drip(name, hi=(0.32, 0.15, 0.025), lo=(0.2, 0.09, 0.016)):
    """滴水 drip-tile faces: near-vertical, so a glossy glaze catches the moon as a white zigzag
    along every eave.  Weathered, dulled glaze instead: the same ochre, rough, no coat."""
    m = new_mat(name)
    b = NB(m.node_tree)
    col, big = _glaze_color(b, hi, lo)
    bs = b.principled(base=col, rough=b.maprange(big, 0.2, 0.8, 0.62, 0.8))
    bs.inputs['Specular IOR Level'].default_value = 0.22
    b.out(bs)
    return m


def m_tile_green_drip(name):
    return m_tile_drip(name, hi=(0.04, 0.12, 0.055), lo=(0.02, 0.06, 0.028))


def m_ridge_y(name):
    """Ridges / 正吻 / beasts: glazed yellow, smoother."""
    m = new_mat(name)
    b = NB(m.node_tree)
    # old amber-ochre glaze on fired clay - a soft sheen, never the mirror of polished brass (an
    # olive-yellow reads as metal under the blue moon: keep it on the orange side)
    col, big = _glaze_color(b, (0.42, 0.185, 0.026), (0.27, 0.112, 0.016), 0.15)
    # built of 脊筒 sections: a dark mortar joint every 0.72 m along the ridge (UV v = metres along
    # the sweep; the beasts, with no UVs, sit at fract 0 and stay unjointed)
    fr = b.math('FRACT', b.math('DIVIDE', b.sep(b.coord('UV'))[1], 0.72))
    jt = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', fr, 0.5)), 0.006, 0.022, 1.0, 0.0)
    col = b.mixc(b.math('MULTIPLY', jt, 0.8), col, (0.05, 0.04, 0.03))
    # tonight's fall rides the rounded ridge tiles as a thick cap, the glaze showing only on the
    # flanks below it
    col, rough, sm = _fresh(b, col, b.maprange(big, 0.2, 0.8, 0.4, 0.62), up=(0.3, 0.56), holes=0.02, scale=0.35, sheltered=False)
    b.out(b.principled(base=col, rough=rough, coat=0.12 if sm is None else b.mixf(sm, 0.12, 0.0), coat_rough=0.36, spec=0.26,
                       normal=b.bump(b.math('SUBTRACT', 1.0, jt), 0.5, 0.012)))
    return m


def m_ridge_gray(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.07, 0.07, 0.075), rough=0.75))
    return m


def m_ridge_green(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    col, big = _glaze_color(b, (0.062, 0.17, 0.082), (0.032, 0.098, 0.05), 0.15)
    col, rough, sm = _fresh(b, col, b.maprange(big, 0.2, 0.8, 0.4, 0.6), up=(0.3, 0.56), holes=0.02, scale=0.35, sheltered=False)
    b.out(b.principled(base=col, rough=rough, coat=0.12 if sm is None else b.mixf(sm, 0.12, 0.0), coat_rough=0.36, spec=0.26))
    return m


def m_rafter(name):
    """Eave underside: green rafters on red boards (UV u = metres across)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    fr = b.math('FRACT', b.math('DIVIDE', uv[0], 0.32))
    raf = b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', fr, 0.5)), 0.24)
    col = b.mixc(raf, (0.22, 0.03, 0.02), (0.035, 0.12, 0.08))
    h = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', fr, 0.5)), 0.18, 0.26, 1, 0, 'SMOOTHSTEP')
    b.out(b.principled(base=col, rough=0.65, normal=b.bump(h, 0.8, 0.05)))
    return m


def m_paint(name, color=(0.30, 0.035, 0.02), rough=0.55):
    m = new_mat(name)
    b = NB(m.node_tree)
    obj = b.coord('Object')
    n = b.noise(obj, 1.5, 5, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), color, tuple(x * 0.7 for x in color))
    b.out(b.principled(base=c, rough=b.maprange(n, 0, 1, rough - 0.1, rough + 0.15), coat=0.12))
    return m


def m_verm(name):
    """朱红 for columns, frames, doors: tung oil and vermilion over a ground of hemp and lime as thick as a finger (一麻五灰).  Of the timber under it nothing
    is seen: the skin is smooth, a little uneven from the hand that laid it, and has a dull polish.  What age does to it is a net of hairlines (断纹), a long
    crack here and there, chips down to the grey lime at the foot.  (With dark runs and gashes down the grain every column was a stained pine.)"""
    m = new_mat(name)
    b = NB(m.node_tree)
    obj = b.coord('Object')
    M_ = b.math
    n = b.noise(obj, 2.0, 6, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.30, 0.023, 0.012), (0.245, 0.0185, 0.0108))
    # coat over coat, each a little thicker here and thinner there: broad soft changes of tone
    hand = b.maprange(b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.34)), 2.6, 3, 0.5), 0.3, 0.7, 0.84, 1.1)
    c = b.mixc(1.0, c, b.comb(hand, hand, hand), 'MULTIPLY')
    # where weather has had it: chalked, toward the brick
    fade = b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.4)), 0.62, 3, 0.55)
    old = b.maprange(M_('ADD', fade, M_('MULTIPLY', M_('SUBTRACT', b.noise(obj, 7.0, 4, 0.65), 0.5), 0.1)), 0.48, 0.68, 0.0, 1.0, 'SMOOTHSTEP')
    c = b.mixc(M_('MULTIPLY', old, 0.36), c, (0.225, 0.052, 0.034))

    def net(scale, tall, wide, wander=0.0):
        """Hairlines between cells of a net: 1 on the line; wide in metres."""
        p = b.vmath('MULTIPLY', obj, (1.0, 1.0, tall))
        if wander:
            p = b.vmath('ADD', p, b.comb(*(M_('MULTIPLY', M_('SUBTRACT', b.noise(b.vmath('ADD', obj, (k, 0.0, 0.0)), 5.0, 3, 0.6), 0.5), wander) for k in (0.0, 11.0)), 0.0))
        v = b.N.new('ShaderNodeTexVoronoi')
        v.feature = 'DISTANCE_TO_EDGE'
        b.set(v.inputs['Vector'], p)
        v.inputs['Scale'].default_value = scale
        return b.maprange(v.outputs['Distance'], 0.3 * wide * scale, wide * scale, 1.0, 0.0), v.outputs['Distance']
    # the net of hairlines, finer in some places than in others, and whole lengths that have none
    big, _ = net(8.0, 0.55, 0.0032, 0.05)
    fine, _ = net(24.0, 0.7, 0.0016)
    crack = M_('MAXIMUM', M_('MULTIPLY', big, b.maprange(n, 0.4, 0.58, 0.0, 0.62)), M_('MULTIPLY', fine, b.maprange(b.noise(obj, 1.1, 3, 0.55), 0.5, 0.62, 0.0, 0.42)))
    # and a crack or two as long as a man, thin as a knife's cut, upright
    long_, away = net(1.9, 0.085, 0.0036, 0.05)
    split = M_('MULTIPLY', long_, b.maprange(b.noise(obj, 0.55, 2, 0.5), 0.5, 0.56, 0.0, 1.0))
    c = b.mixc(M_('MAXIMUM', crack, M_('MULTIPLY', split, 0.85)), c, (0.062, 0.012, 0.008))
    # flaked beside such a crack, down to the grey ground, as high as a man can knock against it
    low = b.maprange(b.sep(obj)[2], 0.4, 2.6, 1.0, 0.0)
    chip = M_('MULTIPLY', M_('MULTIPLY', b.maprange(away, 0.02, 0.05, 1.0, 0.0), b.maprange(b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.4)), 12.0, 4, 0.7), 0.6, 0.64, 0.0, 0.8)), low)
    # scuffed and knocked at the foot, where brooms, boots and snow have been at it
    foot = b.maprange(M_('ADD', b.sep(obj)[2], M_('MULTIPLY', M_('SUBTRACT', b.noise(obj, 3.0, 4, 0.65), 0.5), 0.9)), 0.06, 0.62, 1.0, 0.0)
    foot = M_('MULTIPLY', foot, M_('GREATER_THAN', b.sep(obj)[2], -0.3))
    c = b.mixc(M_('MULTIPLY', foot, 0.75), c, (0.11, 0.04, 0.028))
    chip = M_('MAXIMUM', chip, M_('MULTIPLY', foot, b.maprange(b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.6)), 11.0, 4, 0.7), 0.53, 0.58, 0.0, 0.95)))
    c = b.mixc(chip, c, (0.2, 0.158, 0.122))
    # and rubbed dark by hands and shoulders at the height where people lean on it
    lean = M_('MULTIPLY', b.maprange(M_('ABSOLUTE', M_('SUBTRACT', b.sep(obj)[2], 1.25)), 0.1, 0.55, 1.0, 0.0, 'SMOOTHSTEP'), b.maprange(b.noise(obj, 1.7, 3, 0.55), 0.42, 0.62, 0.0, 0.35))
    c = b.mixc(lean, c, (0.115, 0.016, 0.01))
    nrm = b.bump(M_('MULTIPLY', M_('MAXIMUM', M_('MAXIMUM', crack, split), M_('MULTIPLY', chip, 1.4)), -1.0), 0.3, 0.004)
    rough = M_('ADD', b.maprange(n, 0, 1, 0.42, 0.56), M_('MULTIPLY', old, 0.12))
    # what is left of the polish: whole on one side, dulled where it has chalked.  (It lies on ground laid by hand, here and there a finger's breadth out
    # of true, and a lamp's line of light wanders on it.  With a normal of its own, that knew nothing of all this, every column shone like a plastic pipe)
    dull = b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.3)), 4.0, 4, 0.6)
    polish = M_('MULTIPLY', b.maprange(dull, 0.36, 0.66, 0.62, 0.22), M_('SUBTRACT', 1.0, M_('MAXIMUM', M_('MULTIPLY', old, 0.8), M_('MAXIMUM', chip, foot))))
    out = b.noise(b.vmath('MULTIPLY', obj, (1.0, 1.0, 0.34)), 3.1, 3, 0.55)
    b.out(b.principled(base=c, rough=rough, sheen=0.05, normal=b.bump(out, 0.4, 0.03, normal=nrm), coat=polish, coat_rough=b.maprange(dull, 0.36, 0.66, 0.24, 0.4),
                       **{'Coat Normal': b.bump(out, 0.5, 0.032, normal=nrm)}))
    return m


def _along(b):
    """Metres along a wall, whichever way it runs (x on north/south faces, y on east/west ones)."""
    s = b.sep(b.geom('Position'))
    n = b.sep(b.geom('Normal'))
    return b.mixf(b.math('GREATER_THAN', b.math('ABSOLUTE', n[0]), b.math('ABSOLUTE', n[1])), s[0], s[1])


def m_wall_red(name):
    """红墙: limewash red with iron oxide over plaster, as palace walls weather - painted in lengths, one work stage above the
    other, so that it changes tone along ruled edges and never in clouds; squares of later repair; dark runs let down from the
    coping, each its own length; the coat flaked and damp near the foot, tonight's snow splashed against the lowest hand's breadth.
    Col.r = height below the wall's top (1 at the top, 0 ten metres down; see parts.from_top)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    z = b.sep(pos)[2]
    h = _along(b)
    add, sub, mul = (lambda op: lambda p, q: b.math(op, p, q))('ADD'), (lambda op: lambda p, q: b.math(op, p, q))('SUBTRACT'), (lambda op: lambda p, q: b.math(op, p, q))('MULTIPLY')
    grey = lambda k: b.comb(k, k, k)
    line = lambda k, seed, d=3, r=0.6: b.noise(b.comb(mul(h, k), seed, 0.0), 1.0, d, r)               # noise along the wall alone
    hand = mul(sub(b.noise(pos, 4.0, 3, 0.6), 0.5), 0.2)                                             # what a brush wanders off its line
    h_, z_ = add(h, hand), add(z, hand)
    # iron-oxide red, a little deeper than fresh paint: by moonlight alone it should sink toward
    # oxblood, keeping its vermilion only where a lantern reaches it
    slow = b.maprange(b.noise(b.comb(mul(h, 0.05), mul(z, 0.07), 3.0), 1.0, 3, 0.5), 0.3, 0.7, 0.86, 1.13)
    # laid on with a broad brush, here a little thinner and there a little thicker; and the grain of the plaster under it
    # (strokes down and strokes across, all of one strength, wove the wall into a hanging of red linen)
    down = b.maprange(b.noise(b.comb(mul(h_, 1.9), mul(z_, 0.35), 1.0), 1.0, 2, 0.5), 0.3, 0.7, 0.93, 1.06)
    across = mul(b.maprange(b.noise(pos, 6.5, 5, 0.72), 0.32, 0.68, 0.9, 1.09), b.maprange(b.noise(b.comb(mul(h_, 0.7), mul(z_, 1.3), 8.0), 1.0, 2, 0.5), 0.3, 0.7, 0.96, 1.04))
    # (earth red, not vermilion: purer than this, a wall with a lantern on it glowed like a sign)
    c = b.mixc(1.0, (0.212, 0.05, 0.0345), grey(mul(slow, mul(down, across))), 'MULTIPLY')
    # so many paces of wall to a gang and a year, one stage of the scaffold above the other
    # (the coat brushed out over its neighbour's edge while that was wet: a change of tone within a pace, no ruled line)
    loose = mul(sub(b.noise(pos, 0.9, 5, 0.62), 0.5), 1.5)

    def stage(v, seed):
        i, f = b.math('FLOOR', v), b.math('FRACT', v)
        return i, b.maprange(f, 0.74, 1.0, 0.0, 1.0, 'SMOOTHSTEP')
    run_, over_ = stage(b.math('DIVIDE', add(add(h_, loose), mul(line(0.055, 2.0, 2, 0.5), 13.0)), 8.6), 0)
    lift, up_ = stage(b.math('DIVIDE', add(add(z_, loose), mul(b.noise(b.comb(mul(h, 0.05), 9.0, 0.0), 1.0, 1, 0.5), 3.0)), 3.3), 0)
    of = lambda k: b.mixf(up_, b.mixf(over_, b.white(b.comb(run_, lift, k)), b.white(b.comb(add(run_, 1.0), lift, k))),
                          b.mixf(over_, b.white(b.comb(run_, add(lift, 1.0), k)), b.white(b.comb(add(run_, 1.0), add(lift, 1.0), k))))
    tone = b.mixf(of(1.0), 0.86, 1.15)
    c = b.mixc(1.0, c, b.comb(tone, b.mixf(of(2.0), 0.87, 1.18), tone), 'MULTIPLY')

    # squares cut out and plastered again: a cleaner red, or one that has gone dark
    def repair(cell, seed, share, col, much):
        # (cut to no rule: the edge runs where the old coat still held, and the new one was feathered out over it)
        u = b.math('DIVIDE', add(h_, mul(sub(b.noise(b.comb(h, z, seed), 0.7, 4, 0.62), 0.5), 1.5)), cell)
        y_ = add(z_, mul(sub(b.noise(b.comb(h, z, seed + 5.0), 0.6, 4, 0.62), 0.5), 1.7))
        i = b.math('FLOOR', u)
        q = [b.white(b.comb(i, seed, float(k))) for k in range(5)]
        wide, high = b.mixf(q[2], 0.4, 1.7), b.mixf(q[4], 0.35, 1.1)
        away = b.math('SQRT', add(b.math('POWER', b.math('DIVIDE', b.math('ABSOLUTE', mul(sub(sub(u, i), b.mixf(q[1], 0.3, 0.7)), cell)), wide), 4.0),
                                  b.math('POWER', b.math('DIVIDE', b.math('ABSOLUTE', sub(y_, b.mixf(q[3], 0.8, 6.5))), high), 4.0)))
        w = mul(b.maprange(away, 0.5, 1.25, 1.0, 0.0, 'SMOOTHSTEP'), mul(b.math('LESS_THAN', q[0], share), much))
        return b.mixc(w, c, col), w
    # (faint: beside a lamp, a repair that shows its outline is a paper sticker on the wall)
    c, w1 = repair(6.1, 11.0, 0.22, (0.245, 0.07, 0.049), 0.24)
    c, w2 = repair(7.7, 23.0, 0.24, (0.125, 0.034, 0.026), 0.3)
    # rain and thaw let down from the coping: broad dark tails, each its own length and width, and thin ones from between the tiles
    r_ = b.sep(b.attr('Col'))[0]
    under = b.math('GREATER_THAN', r_, 0.002)
    d = mul(sub(1.0, r_), 10.0)
    tail = lambda ln, soft: b.maprange(b.math('DIVIDE', d, ln), soft, 1.0, 1.0, 0.0, 'SMOOTHSTEP')
    broad = mul(tail(b.maprange(line(0.75, 0.0, 3, 0.65), 0.38, 0.72, 0.12, 5.4), 0.2),
                b.maprange(b.noise(b.comb(mul(h, 3.4), mul(z, 0.1), 0.0), 1.0, 3, 0.6), 0.38, 0.6, 0.25, 1.0))
    thin = mul(tail(b.maprange(line(5.5, 6.0, 3, 0.75), 0.46, 0.74, 0.1, 4.6), 0.35), b.maprange(line(9.0, 9.0, 2, 0.6), 0.5, 0.62, 0.0, 1.0))
    stain = mul(b.math('MAXIMUM', mul(broad, 0.78), mul(thin, 0.7)), under)
    c = b.mixc(stain, c, (0.045, 0.017, 0.015))
    # soot and damp in a band right under the eave of the coping
    c = b.mixc(mul(b.maprange(d, 0.0, 0.45, 0.5, 0.0), under), c, (0.05, 0.02, 0.018))
    # damp drawn up from the ground, its edge a tide line of lime bloom (返碱); below it the coat comes off in scales, down to the lime
    rise = add(b.maprange(line(0.3, 1.0, 4, 0.6), 0.3, 0.7, 0.35, 1.35), mul(hand, 1.2))
    c = b.mixc(b.maprange(sub(rise, z), 0.0, 0.4, 0.0, 0.62), c, (0.082, 0.027, 0.022))
    bloom = b.maprange(b.math('ABSOLUTE', sub(z, rise)), 0.0, 0.16, 1.0, 0.0, 'SMOOTHSTEP')
    c = b.mixc(mul(bloom, b.maprange(line(1.1, 4.0, 4, 0.65), 0.46, 0.7, 0.0, 0.3)), c, (0.3, 0.17, 0.14))
    scale_ = b.noise(pos, 2.3, 6, 0.68)
    off = mul(b.maprange(sub(scale_, b.maprange(z, 0.1, 2.0, 0.55, 0.78)), 0.0, 0.012, 0.0, 1.0), 0.8)
    c = b.mixc(off, c, b.mixc(b.maprange(b.noise(pos, 9.0, 3, 0.6), 0.3, 0.7, 0.0, 1.0), (0.27, 0.15, 0.115), (0.17, 0.075, 0.055)))
    # tonight's snow, blown against the lowest courses and caught in the rough of the plaster
    sn = b.maprange(line(0.22, 5.0, 3, 0.6), 0.3, 0.7, 0.12, 0.5)
    c = b.mixc(b.maprange(sub(b.noise(pos, 22.0, 4, 0.72), sub(0.82, mul(b.maprange(b.math('DIVIDE', z, sn), 0.0, 1.0, 1.0, 0.0), 0.6))), 0.0, 0.1, 0.0, 0.85), c, SNOW['col'])
    rough_ = add(mul(b.noise(pos, 0.9, 4, 0.55), 1.4), mul(b.noise(pos, 40.0, 3, 0.7), 0.3))
    nrm = b.bump(add(rough_, sub(mul(add(w1, w2), 0.25), mul(off, 0.6))), 0.3, 0.02)
    b.out(b.principled(base=c, rough=0.9, spec=0.2, normal=nrm))        # (lime plaster is dead matt: any sheen on it reads as pink)
    return m


def m_wall_porch(name):
    """The same red under a roof, where no rain comes: smoother, deeper, drawn down with a broad brush; grey with lamp soot toward the ceiling,
    rubbed and scuffed at the height of shoulders and brooms, hairline cracks where the plaster has settled on the brick.  (As light as the
    walls outside, it was one flat orange in the light of the porch's own lanterns.)  UV in metres."""
    m = new_mat(name)
    b = NB(m.node_tree)
    mul = lambda p, q: b.math('MULTIPLY', p, q)  # noqa: E731
    u, v, _ = b.sep(b.coord('UV'))
    pos = b.geom('Position')
    h = _along(b)
    # (brushed on crosswise, coat over coat: drawn downward alone it looked like boards)
    down = b.maprange(b.noise(b.comb(mul(h, 1.9), mul(v, 0.7), 1.0), 1.0, 4, 0.6), 0.3, 0.7, 0.88, 1.1)
    down = mul(down, b.maprange(b.noise(b.comb(mul(h, 0.8), mul(v, 3.4), 6.0), 1.0, 4, 0.6), 0.3, 0.7, 0.93, 1.06))
    slow = b.maprange(b.noise(b.comb(mul(h, 0.45), mul(v, 0.5), 3.0), 1.0, 4, 0.6), 0.3, 0.7, 0.72, 1.22)
    k = mul(down, slow)
    c = b.mixc(1.0, (0.128, 0.0285, 0.0205), b.comb(k, k, k), 'MULTIPLY')
    soot = mul(b.maprange(b.math('ADD', v, mul(b.math('SUBTRACT', b.noise(b.comb(mul(h, 0.9), mul(v, 0.5), 7.0), 1.0, 4, 0.6), 0.5), 2.6)), 2.6, 5.8, 0.0, 0.62), 1.0)
    c = b.mixc(soot, c, (0.036, 0.016, 0.013))
    rub = mul(b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', v, 1.45)), 0.0, 0.55, 1.0, 0.0), b.maprange(b.noise(b.comb(mul(h, 1.6), mul(v, 3.2), 2.0), 1.0, 5, 0.66), 0.5, 0.7, 0.0, 0.5))
    c = b.mixc(rub, c, (0.2, 0.09, 0.066))
    # (a crack runs down in one line and wanders off it: noise along its own length only)
    cell = b.math('DIVIDE', h, 2.3)
    i = b.math('FLOOR', cell)
    off = b.math('ADD', b.mixf(b.white(b.comb(i, 5.0, 0.0)), 0.25, 0.75), mul(b.math('SUBTRACT', b.noise(b.comb(mul(v, 1.7), i, 4.0), 1.0, 5, 0.7), 0.5), 0.5))
    line = b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', cell), off)), 0.0008, 0.0026, 1.0, 0.0)
    line = mul(line, mul(b.math('LESS_THAN', b.white(b.comb(i, 9.0, 0.0)), 0.4), b.maprange(v, b.mixf(b.white(b.comb(i, 2.0, 0.0)), 1.2, 3.4), 4.2, 0.0, 0.8)))
    c = b.mixc(line, c, (0.02, 0.01, 0.009))
    n = b.math('ADD', mul(b.noise(pos, 1.3, 4, 0.55), 1.2), mul(b.noise(b.comb(mul(h, 26.0), mul(v, 2.2), 0.0), 1.0, 3, 0.65), 0.25))
    b.out(b.principled(base=c, rough=0.88, spec=0.2, normal=b.bump(n, 0.3, 0.02)))
    return m


# Burnt clay, however grey, is a little brown.  Without it the grade counts a wall with the snow (env.PALE) and paints it with the
# snow's blue shade: thirty feet of city wall read as washed denim.
CLAY = (1.12, 0.985, 0.7)


def m_city_brick(name):
    """The palace city wall: large grey bricks (澄漿磚, 48 cm by 24 by 12) laid close on a batter, headers among the stretchers.
    Weathered as a wall is and not as a sky: bricks of many firings, some gone hollow; squares and whole lengths refaced in later
    reigns, with ruled edges; dark runs below the parapet; the lower courses damp and scaled.  Tonight's snow lodges on the
    little ledge every leaning course makes, and lies blown against the bottom.
    UV = (metres along, metres up); Col.r = height below the top, as for the red plaster."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.coord('UV')
    pos = b.geom('Position')
    z = b.sep(pos)[2]
    h = _along(b)
    add, sub, mul = (lambda p, q: b.math('ADD', p, q)), (lambda p, q: b.math('SUBTRACT', p, q)), (lambda p, q: b.math('MULTIPLY', p, q))
    su = b.sep(uv)
    # the bond: courses 12 cm high; in each, stretchers of 48 cm and every third brick a header
    row = b.math('FLOOR', b.math('DIVIDE', su[1], 0.12))
    along = add(b.math('DIVIDE', su[0], 1.2), mul(b.white(b.comb(row, 0.0, 3.0)), 7.0))            # a run of two stretchers and a header: 1.2 m
    unit, f = b.math('FLOOR', along), b.math('FRACT', along)
    one, two = b.math('GREATER_THAN', f, 0.4), b.math('GREATER_THAN', f, 0.8)
    which = add(add(mul(unit, 3.0), one), two)
    edge = b.math('MINIMUM', b.math('MINIMUM', b.math('ABSOLUTE', f), b.math('ABSOLUTE', sub(f, 1.0))), b.math('MINIMUM', b.math('ABSOLUTE', sub(f, 0.4)), b.math('ABSOLUTE', sub(f, 0.8))))
    v = b.math('FRACT', b.math('DIVIDE', su[1], 0.12))
    joint = b.math('MAXIMUM', b.maprange(mul(edge, 1.2), 0.002, 0.008, 1.0, 0.0), b.maprange(b.math('MINIMUM', v, sub(1.0, v)), 0.02, 0.07, 1.0, 0.0))
    fire = b.white(b.comb(which, row, 5.0))                                                      # how it came out of the kiln
    c = b.ramp(fire, [(0.0, (0.088, 0.087, 0.09)), (0.3, (0.125, 0.123, 0.123)), (0.72, (0.158, 0.154, 0.149)), (0.94, (0.196, 0.19, 0.18)), (1.0, (0.21, 0.185, 0.16))])
    # lengths refaced in later reigns (paler, cooler, closer brick), and squares let in where the face had come off: every edge
    # runs along a joint, so it steps from course to course
    step = mul(sub(b.white(b.comb(row, 1.0, 9.0)), 0.5), 0.9)
    cu = b.math('FLOOR', b.math('DIVIDE', add(add(h, step), mul(b.noise(b.comb(mul(h, 0.03), 0.0, 0.0), 1.0, 2, 0.5), 22.0)), 13.0))
    cell = b.white(b.comb(cu, 3.0, 1.0))
    c = b.mixc(mul(b.math('GREATER_THAN', cell, 0.66), 0.5), c, (0.205, 0.207, 0.213))
    c = b.mixc(mul(b.math('LESS_THAN', cell, 0.2), 0.4), c, (0.083, 0.082, 0.084))
    u = b.math('DIVIDE', add(h, step), 7.3)
    i = b.math('FLOOR', u)
    q = [b.white(b.comb(i, 17.0, float(k))) for k in range(5)]
    in_h = b.math('LESS_THAN', b.math('ABSOLUTE', mul(sub(sub(u, i), b.mixf(q[1], 0.3, 0.7)), 7.3)), b.mixf(q[2], 0.5, 2.0))
    in_z = b.math('LESS_THAN', b.math('ABSOLUTE', sub(su[1], b.mixf(q[3], 1.0, 7.5))), b.mixf(q[4], 0.4, 1.5))
    c = b.mixc(mul(mul(in_h, in_z), mul(b.math('LESS_THAN', q[0], 0.45), 0.6)), c, (0.23, 0.228, 0.225))
    # a slow drift only, no clouds
    k = b.maprange(b.noise(b.comb(mul(h, 0.04), mul(z, 0.1), 5.0), 1.0, 3, 0.55), 0.3, 0.7, 0.84, 1.15)
    c = b.mixc(1.0, c, b.comb(k, k, mul(k, 1.03)), 'MULTIPLY')
    c = b.mixc(mul(joint, 0.75), c, (0.245, 0.24, 0.23))
    # scaled bricks: the face gone, the hollow behind it dark - one here, a few together there, most of them low down
    lost = b.math('GREATER_THAN', add(b.white(b.comb(which, row, 6.0)), add(b.maprange(b.noise(pos, 0.45, 3, 0.6), 0.45, 0.7, -0.06, 0.1), b.maprange(z, 0.4, 3.5, 0.05, -0.02))), 0.985)
    lost = mul(lost, sub(1.0, joint))
    c = b.mixc(mul(lost, 0.7), c, (0.05, 0.048, 0.047))
    # rain let down from the spouts and joints of the parapet
    r_ = b.sep(b.attr('Col'))[0]
    under = b.math('GREATER_THAN', r_, 0.002)
    d = mul(sub(1.0, r_), 10.0)
    line = lambda k_, seed, dt=3, rg=0.6: b.noise(b.comb(mul(h, k_), seed, 0.0), 1.0, dt, rg)
    tail = lambda ln, soft: b.maprange(b.math('DIVIDE', d, ln), soft, 1.0, 1.0, 0.0, 'SMOOTHSTEP')
    broad = mul(tail(b.maprange(line(0.42, 0.0, 4, 0.66), 0.36, 0.72, 0.3, 8.5), 0.2), b.maprange(b.noise(b.comb(mul(h, 2.2), mul(z, 0.1), 0.0), 1.0, 3, 0.6), 0.36, 0.62, 0.2, 1.0))
    thin = mul(tail(b.maprange(line(3.1, 6.0, 3, 0.75), 0.48, 0.74, 0.1, 7.0), 0.35), b.maprange(line(6.0, 9.0, 2, 0.6), 0.5, 0.6, 0.0, 1.0))
    c = b.mixc(mul(b.math('MAXIMUM', mul(broad, 0.6), mul(thin, 0.75)), under), c, (0.04, 0.04, 0.043))
    # damp in the lowest courses, and the white of saltpetre along its edge
    rise = add(b.maprange(line(0.3, 1.0, 4, 0.6), 0.3, 0.7, 0.6, 2.0), mul(sub(fire, 0.5), 0.5))
    c = b.mixc(b.maprange(sub(rise, z), 0.0, 0.5, 0.0, 0.5), c, (0.055, 0.056, 0.058))
    c = b.mixc(mul(b.maprange(b.math('ABSOLUTE', sub(z, rise)), 0.0, 0.3, 1.0, 0.0, 'SMOOTHSTEP'), b.maprange(line(0.9, 4.0, 4, 0.65), 0.45, 0.7, 0.0, 0.45)), c, (0.36, 0.355, 0.345))
    c = b.mixc(1.0, c, CLAY, 'MULTIPLY')
    # snow on the ledges of the courses - fine level lines, some courses holding more than others, each line thinning out and
    # coming back over many metres - and against the foot.  (Patches as wide as they were high looked like worn cloth from the hill.)
    holds = b.maprange(b.white(b.comb(row, 4.0, 2.0)), 0.25, 1.0, 0.0, 1.0)
    pack = b.maprange(b.noise(b.comb(mul(h, 0.11), mul(row, 0.83), 2.0), 1.0, 4, 0.7), 0.46, 0.8, 0.0, 0.4)
    pack = mul(pack, b.math('MULTIPLY_ADD', holds, 0.95, 0.05))
    ledge = b.maprange(v, 0.0, 0.3, 1.0, 0.0)
    frost = b.maprange(sub(b.maprange(b.noise(pos, 0.8, 4, 0.65), 0.3, 0.7, 0.05, 1.0), z), 0.0, 0.25, 0.0, 0.9)
    # the storm came down from the north, and what looks that way keeps some of it: a dusting in the joints and on the rough of the brick, thick
    # at the foot where the drift was banked up, going up the wall in long uneven tongues and scoured away between them; and where the spouts let
    # down the thaw of a milder day, a pale skin of ice.  (Upright, all of it.  Caught on the ledge of brick after brick, in lying dashes of one
    # length, it made a choppy sea of the whole wall from the hill.)
    north = b.maprange(b.sep(b.geom('Normal'))[1], 0.25, 0.75, 0.0, 1.0)
    reach = b.math('MAXIMUM', add(b.maprange(line(0.085, 21.0, 4, 0.62), 0.34, 0.68, 0.8, 9.0), mul(sub(line(0.3, 23.0, 3, 0.55), 0.5), 3.0)), 0.5)
    up = b.maprange(b.math('DIVIDE', z, reach), -0.1, 1.25, 1.0, 0.0, 'SMOOTHSTEP')
    worn = mul(b.maprange(b.noise(b.comb(mul(h, 0.5), mul(z, 0.16), 7.0), 1.0, 4, 0.62), 0.34, 0.66, 0.45, 1.0), b.maprange(b.noise(pos, 0.6, 4, 0.64), 0.36, 0.62, 0.32, 1.0))
    grain = add(b.maprange(b.noise(pos, 7.0, 4, 0.72), 0.36, 0.66, 0.3, 1.0), mul(joint, 0.35))
    caught = mul(mul(add(mul(mul(up, worn), 0.7), 0.07), grain), north)
    seep = line(1.1, 31.0, 3, 0.7)
    ice = mul(mul(tail(b.maprange(seep, 0.58, 0.76, 0.1, 8.0), 0.2), b.maprange(seep, 0.58, 0.64, 0.0, 1.0)), mul(north, under))
    c = b.mixc(mul(ice, b.mixf(grain, 0.25, 0.6)), c, (0.47, 0.5, 0.53))
    c = b.mixc(caught, c, (0.66, 0.635, 0.59))                                                  # (rime and brick dust: greyer than the snow on the ground)
    c = b.mixc(b.math('MAXIMUM', mul(mul(ledge, pack), sub(1.0, mul(north, 0.8))), frost), c, SNOW['col'])
    lie = add(sub(1.0, joint), sub(mul(b.white(b.comb(which, row, 8.0)), 0.5), mul(lost, 1.5)))
    b.out(b.principled(base=c, rough=0.86, normal=b.bump(lie, 0.5, 0.014)))
    return m


def m_wall_base(name):
    """下碱: smooth-ground gray brick (干摆) base of walls."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    br = b.n('ShaderNodeTexBrick', pos, (0.16, 0.16, 0.16), (0.12, 0.12, 0.125), (0.22, 0.22, 0.21), 1.0, 0.004, 0.2, 0.0, 0.48, 0.12,
             props={'offset': 0.5, 'squash': 1.0})
    # project on dominant axis: use x+y for horizontal
    n = b.noise(pos, 2, 4, 0.6)
    c = b.mixc(b.maprange(n, 0.2, 0.8, 0, 1), br.outputs['Color'], (0.09, 0.09, 0.09), 'MULTIPLY')
    b.out(b.principled(base=c, rough=0.7, normal=b.bump(br.outputs['Factor'], 0.3, 0.01)))
    return m


def m_marble(name):
    """汉白玉 long out in the weather: a warm grey stone a full stop darker than the snow, rain-streaked down its
    faces, soot and lichen in every hollow, edges chipped; snow lies only on what is truly level, and is swept off
    the lanes that are walked (SWEPT)."""
    # (warm enough to stay stone beside the snow: a neutral one took the moon's blue like it, and the whole terrace was one plaster)
    return _marble(name, (0.87, 0.815, 0.705), (0.75, 0.7, 0.598), 0.34, blocks=True)


def m_marble_base(name):
    """須彌座, the base of a terrace: the same stone carved with lotus leaves above and below a drawn-in waist, knots of ribbons on the waist
    (tex.xumi_texture; the UV of parts.poly_profile with a span), black in the ground of the carving, stained where the spouts drip."""
    return _marble(name, (0.89, 0.833, 0.72), (0.78, 0.728, 0.62), 0.28, blocks=True, base=True)


def m_marble_rail(name):
    """The balustrades of the same stone: cut new for the halls of 1627, and rubbed clean by hands and sleeves since -
    paler than the stained bases under them, but stone: what is white on them is the snow on rails and posts."""
    return _marble(name, (0.88, 0.824, 0.71), (0.77, 0.716, 0.61), 0.24, heads='post_rel.png')


def m_marble_shaft(name):
    """The 華表: two hundred winters out of doors, soot in the ground of the carving, what stands proud rubbed pale by the wind."""
    return _marble(name, (0.8, 0.775, 0.72), (0.66, 0.635, 0.58), 0.6, heads='shaft_rel.png', reach=(35.0, 90.0), deep=0.075)


# Two hundred years of dust and weather have yellowed the stone. The grade needs it as well: what is less blue than this counts as
# stone there, not as snow, and the terrace stands out from the court before it instead of being cast in one piece with it.
IVORY = (1.12, 0.96, 0.805)


def _marble(name, hi, lo, grime, heads=None, reach=(9.0, 30.0), deep=0.034, blocks=False, base=False, hollow=0.35, steps=False):
    """heads: the relief (tex) of what is carved of it, laid on where u > 49.5: the posts' heads (parts._carved_post), the shafts
    of the 華表; reach: its fine lines are drawn to the first distance and gone at the second; deep: how deep they are cut.
    blocks: upright faces are laid up of blocks, each of its own bed and tone, with open joints.
    base: carved as the base of a terrace; its blocks are the members of the profile.
    hollow: how wide a corner must be for the soot to keep out of it.  steps: laid in long slabs, one row to a step."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    # a slab that was cut and laid by itself has a tone and a grain of its own (hall._taiming: v = 9000 + tone)
    v = b.sep(b.coord('UV'))[1]
    own = b.math('GREATER_THAN', v, 8999.0)
    tone = b.math('MULTIPLY', own, b.math('SUBTRACT', v, 9000.0))
    pos = b.vmath('ADD', pos, b.comb(b.math('MULTIPLY', tone, 61.0), b.math('MULTIPLY', tone, 37.0), 0.0))
    s = b.sep(pos)
    nz = b.sep(b.geom('Normal'))[2]
    n = b.noise(pos, 0.8, 6, 0.6)
    n2 = b.noise(pos, 7.0, 4, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), hi, lo)
    c = b.mixc(b.math('MULTIPLY', own, b.maprange(tone, 0.0, 1.0, 0.62, 0.0)), c, (0.3, 0.29, 0.268))
    # the bed of the stone: faint grey veins running with the block
    v = b.noise(b.comb(b.math('MULTIPLY', b.math('ADD', s[0], s[1]), 0.5), b.math('MULTIPLY', s[2], 2.6), b.math('MULTIPLY', s[1], 0.2)),
                1.3, 5, 0.62, dist=1.4)
    c = b.mixc(b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', v, 0.5)), 0.0, 0.035, 0.42 * (0.4 + 0.6 * grime), 0.0), c, (0.3, 0.3, 0.29))
    # rain streaks: they start at the ledges and run down the upright faces, brown-black
    wall = b.maprange(b.math('ABSOLUTE', nz), 0.55, 0.25, 0.0, 1.0)
    st = b.noise(b.comb(b.math('MULTIPLY', b.math('ADD', s[0], s[1]), 3.4), b.math('MULTIPLY', s[2], 0.22), b.math('MULTIPLY', b.math('SUBTRACT', s[0], s[1]), 3.4)),
                 1.0, 4, 0.6)
    c = b.mixc(b.math('MULTIPLY', wall, b.maprange(st, 0.5, 0.74, 0.0, 0.72 * grime)), c, (0.17, 0.155, 0.13))
    if base:
        mu, mv = b.sep(b.coord('UV'))[:2]
        cv = b.sep(b.img(T('xumi_rel.png'), b.comb(b.math('MULTIPLY', mu, 0.5), mv, 0.0), colorspace='Non-Color'))
        c = b.mixc(b.maprange(cv[0], 0.3, 0.8, 0.0, 0.6), c, (0.8, 0.746, 0.634))                    # rubbed pale by wind and rain where it stands proud
        # (it is white marble for all its dirt: with the soot as dark as it is close by, from across the court the terrace was old concrete)
        c = b.mixc(b.math('MULTIPLY', cv[2], 0.62), c, (0.2, 0.18, 0.145))                         # soot and moss in the ground of the carving
        # under every spout the wall is wet by day: a stain of its own length, or none; between them the drip of the ledge
        post = b.math('FLOOR', b.math('ADD', mu, 0.5))
        off = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('SUBTRACT', mu, post), 0.0))
        wob = b.math('MULTIPLY', b.math('SUBTRACT', b.noise(b.comb(b.math('MULTIPLY', mu, 9.0), b.math('MULTIPLY', mv, 2.2), 3.0), 1.0, 3, 0.6), 0.5), 0.12)
        far = b.maprange(b.white(b.comb(post, b.math('FLOOR', b.math('MULTIPLY', s[2], 0.369)), 2.0)), 0.15, 1.0, 0.92, 0.0)       # how far down it comes
        run = b.math('MULTIPLY', b.maprange(b.math('ADD', off, wob), 0.035, 0.1, 1.0, 0.0), b.maprange(b.math('SUBTRACT', mv, far), 0.0, 0.25, 0.0, 0.95))
        drip = b.noise(b.comb(b.math('MULTIPLY', mu, 13.0), b.math('MULTIPLY', mv, 0.7), 7.0), 1.0, 3, 0.6)
        run = b.math('MAXIMUM', run, b.math('MULTIPLY', b.maprange(drip, 0.58, 0.72, 0.0, 0.6), b.maprange(mv, 0.2, 0.95, 0.05, 1.0)))
        c = b.mixc(run, c, (0.2, 0.18, 0.142))
    if blocks:
        if base:
            course = 0.0
            for q in (0.116, 0.251, 0.41, 0.618, 0.792):
                course = b.math('ADD', course, b.math('GREATER_THAN', mv, q))
        else:
            course = b.math('FLOOR', b.math('DIVIDE', s[2], 0.58))
        u = b.math('ADD', b.math('MULTIPLY', mu, 0.83) if base else b.math('DIVIDE', _along(b), 1.72), b.math('MULTIPLY', b.white(b.comb(course, 0.0, 4.0)), 5.0))
        bed = b.mixf(b.white(b.comb(b.math('FLOOR', u), course, 2.0)), 0.86, 1.12)
        f = b.math('FRACT', u)
        open_ = b.maprange(b.math('MULTIPLY', b.math('MINIMUM', f, b.math('SUBTRACT', 1.0, f)), 1.72), 0.004, 0.014, 1.0, 0.0)
        c = b.mixc(wall, c, b.mixc(1.0, c, b.comb(bed, bed, bed), 'MULTIPLY'))
        c = b.mixc(b.math('MULTIPLY', b.math('MULTIPLY', wall, open_), 0.75), c, (0.1, 0.092, 0.08))
    ao = b.n('ShaderNodeAmbientOcclusion', props={'samples': 8, 'only_local': True})
    if steps:                                       # every step two or three long slabs, no two alike, their ends open by a finger
        row = b.math('FLOOR', b.math('ADD', b.math('DIVIDE', s[1], 0.32), b.math('MULTIPLY', s[2], 0.02)))
        row = b.mixf(b.maprange(b.math('ABSOLUTE', nz), 0.5, 0.6, 0.0, 1.0), b.math('FLOOR', b.math('DIVIDE', b.math('ADD', s[2], 0.02), 0.15)), row)
        u = b.math('ADD', b.math('DIVIDE', s[0], 1.9), b.math('MULTIPLY', b.white(b.comb(row, 0.0, 9.0)), 7.0))
        bed = b.mixf(b.white(b.comb(b.math('FLOOR', u), row, 5.0)), 0.84, 1.1)
        c = b.mixc(1.0, c, b.comb(bed, bed, bed), 'MULTIPLY')
        f = b.math('FRACT', u)
        c = b.mixc(b.maprange(b.math('MULTIPLY', b.math('MINIMUM', f, b.math('SUBTRACT', 1.0, f)), 1.9), 0.003, 0.011, 0.8, 0.0), c, (0.1, 0.092, 0.08))
    ao.inputs['Distance'].default_value = hollow
    c = b.mixc(b.maprange(ao.outputs['AO'], 0.2, 0.95, 0.8 * (0.3 + 0.7 * grime), 0.0), c, (0.12, 0.112, 0.098))
    # patches of lichen and old repairs
    c = b.mixc(b.maprange(b.noise(pos, 0.33, 5, 0.68), 0.6, 0.7, 0.0, 0.5 * grime), c, (0.27, 0.262, 0.235))
    c = b.mixc(b.maprange(n2, 0.55, 0.8, 0, 0.3 * grime), c, (0.33, 0.32, 0.295))
    pit = b.maprange(b.noise(pos, 19.0, 3, 0.6), 0.6, 0.72, 0.0, 1.0)
    c = b.mixc(b.math('MULTIPLY', pit, 0.5 * grime), c, (0.18, 0.17, 0.15))
    cut = None
    if heads:                                      # what the chisel left: soot in the ground of the relief, its fine lines as bump
        uv = b.coord('UV')
        on = b.math('GREATER_THAN', b.sep(uv)[0], 49.5)
        rel = b.sep(b.img(T(heads), uv, colorspace='Non-Color'))
        c = b.mixc(b.math('MULTIPLY', on, b.maprange(rel[0], 0.05, 0.5, 0.5, 0.0)), c, (0.2, 0.186, 0.163))
        near = b.maprange(b.n('ShaderNodeCameraData').outputs['View Distance'], *reach, 1.0, 0.0)
        cut = b.bump(rel[1], 1.0, deep)
        b.set(cut.node.inputs['Strength'], b.math('MULTIPLY', on, near))
    if base:
        cut = b.bump(cv[1], 1.0, 0.016, normal=b.bump(cv[0], 1.0, 0.085))
    c = b.mixc(1.0, c, IVORY, 'MULTIPLY')
    # (on a carved base none on its sloping ledges: a thread of snow in their shade was a ruled blue line)
    c, rough, sm = _fresh(b, c, b.maprange(n2, 0, 1, 0.5, 0.75), up=(0.91, 0.98) if base else (0.72, 0.9), holes=0.04, scale=0.3, swept=_swept(b))
    cw, cn = _sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    h = b.math('SUBTRACT', b.math('ADD', n2, b.math('MULTIPLY', b.noise(pos, 2.2, 4, 0.6), 1.2)), b.math('MULTIPLY', pit, 0.6))
    b.out(b.principled(base=c, rough=rough, normal=b.bump(h, 0.35, 0.012, normal=cut), coat=cw, coat_rough=GLINT, **kw))
    return m


def m_marble_tread(name):
    """The treads: the same marble laid flat and rubbed pale by the feet, soot only in the corner under the next riser.  (Made of the terrace's
    weathered stone, with a hand's width of soot along every corner, a swept flight was black, and with the snow left at its sides a grating.)"""
    return _marble(name, (0.66, 0.62, 0.535), (0.52, 0.485, 0.415), 0.4, hollow=0.06, steps=True)


def m_marble_riser(name):
    """Stair risers: the same marble, but shaded, dirtier and rougher than the treads, so the
    tread/riser rhythm survives at a distance."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 0.8, 6, 0.6)
    n2 = b.noise(pos, 7.0, 4, 0.6)
    # in the shadow of the nosing above, damp from the snow melting off it: half a stop darker than the treads, no more.
    # (Twice as dark as that, a flight under snow was drawn in black and white stripes)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.53, 0.49, 0.41), (0.42, 0.388, 0.322))
    s = b.sep(pos)
    streak = b.noise(b.comb(b.math('MULTIPLY', s[0], 3.0), b.math('MULTIPLY', s[1], 3.0), b.math('MULTIPLY', s[2], 0.4)), 4.0, 3, 0.5)
    c = b.mixc(b.maprange(streak, 0.5, 0.8, 0, 0.4), c, (0.19, 0.175, 0.15))
    c = b.mixc(1.0, c, IVORY, 'MULTIPLY')
    b.out(b.principled(base=c, rough=b.maprange(n2, 0, 1, 0.55, 0.75), normal=b.bump(n2, 0.15, 0.01)))
    return m


def m_yulu(name):
    """御路 slab: the marble of the steps beside it, carved a hand deep with dragons and clouds over sea and cliffs (the broad forms are mesh:
    parts._ramp).  It was swept with the steps: what stands proud is bare and rubbed pale, soot lies in every groove, and in places the broom
    has left the snow in the ground between the clouds."""
    m = new_mat(name)
    b = NB(m.node_tree)
    mul = lambda p, q: b.math('MULTIPLY', p, q)  # noqa: E731
    pos = b.geom('Position')
    uv = b.sep(b.coord('UV'))
    turned = b.math('GREATER_THAN', uv[0], 3.5)                         # (parts._ramp: a slab in mirror image, a ramp that falls to the north)
    u_ = b.math('SUBTRACT', uv[0], mul(turned, 4.0))
    north = b.math('GREATER_THAN', u_, 1.5)
    uv = b.comb(b.math('SUBTRACT', u_, mul(north, 2.0)), uv[1], 0.0)
    at = lambda p: b.n('ShaderNodeSeparateColor', b.img(T('yulu_hgt.png'), p, colorspace='Non-Color', ext='EXTEND')).outputs  # noqa: E731
    h, fine = at(uv)[0], at(uv)[1]
    # The modelling.  The moon stands almost square before these ramps, and square light shows no relief at all: the carving was a flat print.  So
    # it is painted in, from the side the moon does stand on (across the slab, and up or down it), the way a draughtsman would shade a rubbing.
    from . import env
    mx, my, mz = b.sep(b.n('ShaderNodeGroup', props={'node_tree': env.moon_group()}).outputs[0])
    lv = b.math('ADD', mul(mul(my, b.mixf(north, 1.0, -1.0)), 0.906), mul(mz, 0.4226))
    way = b.vmath('NORMALIZE', b.comb(mul(mx, b.mixf(turned, 1.0, -1.0)), lv, 0.0))
    turn = lambda d: b.vmath('MULTIPLY', way, (d / 3, 0.625 * d, 0.0))  # noqa: E731 (three slabs to the texture)
    model = 0.0
    for d, g in ((0.009, 1.5), (0.03, 1.1)):
        o = turn(d)
        model = b.math('ADD', model, mul(b.math('SUBTRACT', at(b.vmath('SUBTRACT', uv, o))[0], at(b.vmath('ADD', uv, o))[0]), g))
    n = b.noise(pos, 0.8, 6, 0.6)
    n2 = b.noise(pos, 7.0, 4, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.62, 0.575, 0.485), (0.47, 0.432, 0.36))
    c = b.mixc(b.maprange(n2, 0.55, 0.8, 0, 0.35), c, (0.36, 0.335, 0.285))
    c = b.mixc(b.maprange(h, 0.05, 0.5, 0.55, 0.0), c, (0.23, 0.208, 0.168))                      # the ground of the carving, never rubbed
    c = b.mixc(b.maprange(fine, 0.36, 0.49, 0.75, 0.0), c, (0.115, 0.1, 0.08))                    # soot in the cut lines and at the foot of every form
    lies = b.maprange(b.math('ADD', b.noise(pos, 0.55, 5, 0.62), mul(b.math('SUBTRACT', n2, 0.5), 0.25)), 0.36, 0.5, 0.25, 1.0)
    held = b.maprange(b.math('SUBTRACT', h, mul(b.math('SUBTRACT', b.noise(pos, 5.0, 4, 0.65), 0.5), 0.18)), 0.03, 0.09, 1.0, 0.0)
    c = b.mixc(1.0, c, IVORY, 'MULTIPLY')
    k = b.maprange(model, -0.55, 0.55, 0.42, 1.5)
    c = b.mixc(1.0, c, b.comb(k, k, k), 'MULTIPLY')
    # snow in the whole ground of it, thin where the broom went twice: what stands proud of that is drawn dark on white, line for line.  (It used
    # to lie in patches of its own that had nothing to do with the carving, and hid it like camouflage)
    ks = b.maprange(model, -0.4, 0.4, 0.62, 1.06)
    c = b.mixc(mul(mul(lies, held), 0.85), c, b.mixc(1.0, SNOW['col'], b.comb(ks, ks, ks), 'MULTIPLY'))
    nm = b.bump(fine, 1.0, 0.09, normal=b.bump(n2, 0.12, 0.012))
    b.out(b.principled(base=c, rough=b.mixf(mul(lies, held), b.maprange(h, 0.3, 0.9, 0.66, 0.46), 0.9), normal=nm))
    return m


def m_stone_gray(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 1.2, 6, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.22, 0.22, 0.21), (0.15, 0.15, 0.145))
    c = b.mixc(1.0, c, CLAY, 'MULTIPLY')                    # (without colour it went blue in the shade, like snow: the risers of the great hall's steps were enamel)
    c, rough, _ = _fresh(b, c, 0.7, up=(0.8, 0.94), holes=0.05, scale=0.3)
    b.out(b.principled(base=c, rough=rough, normal=b.bump(b.noise(pos, 12, 4), 0.15, 0.01)))
    return m


def m_bank_stone(name, foot=0.0, pale=1.0, lodged=1.0):
    """The moat's banks: long courses of dressed grey stone, stained by the water line, snow lodged on
    the edges and drifted against the foot.  foot: how much higher than the moat's the ice lies; pale: how much paler the stone; lodged: how much
    snow stays on its courses."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    z = b.math('SUBTRACT', b.sep(pos)[2], foot)
    h = _along(b)
    br = b.N.new('ShaderNodeTexBrick')
    br.offset = 0.5
    b.set(br.inputs['Vector'], b.comb(h, z, 0.0))
    br.inputs['Color1'].default_value = (0.21 * pale, 0.208 * pale, 0.2 * pale, 1)
    br.inputs['Color2'].default_value = (0.15 * pale ** 0.6, 0.15 * pale ** 0.6, 0.148 * pale ** 0.6, 1)
    br.inputs['Mortar'].default_value = (0.07, 0.07, 0.07, 1)
    br.inputs['Scale'].default_value = 1.0
    br.inputs['Mortar Size'].default_value = 0.012
    br.inputs['Brick Width'].default_value = 1.35
    br.inputs['Row Height'].default_value = 0.42
    n = b.noise(pos, 0.7, 5, 0.65)
    k = b.maprange(n, 0.3, 0.7, 0.65, 1.2)
    c = b.mixc(1.0, br.outputs['Color'], b.comb(k, k, k), 'MULTIPLY')
    c = b.mixc(b.maprange(b.math('ADD', z, b.math('MULTIPLY', n, 0.8)), -3.1, -2.2, 0.6, 0.0), c, (0.05, 0.052, 0.05))
    c = b.mixc(1.0, c, CLAY, 'MULTIPLY')
    v = b.math('FRACT', b.math('DIVIDE', z, 0.42))
    # The bank that looks north took the storm in the face: a drift lies against it on the ice in long smooth rises, dust goes up the stones from
    # there, here and there water has frozen on its way down them.  (Upright again: with a wedge of snow on every course and a ragged edge
    # below, the bank was a strip of rippling water with surf along it.)
    add, sub, mul = (lambda p, q: b.math('ADD', p, q)), (lambda p, q: b.math('SUBTRACT', p, q)), (lambda p, q: b.math('MULTIPLY', p, q))
    along = lambda k_, seed, dt=3, rg=0.6: b.noise(b.comb(mul(h, k_), seed, 0.0), 1.0, dt, rg)
    north = b.maprange(b.sep(b.geom('Normal'))[1], 0.25, 0.75, 0.0, 1.0)
    much = b.noise(b.comb(mul(h, 0.6), mul(z, 1.3), 2.0), 1.0, 4, 0.66)
    pack = mul(b.maprange(much, 0.5, 0.66, 0.0, 0.9 * lodged), sub(1.0, mul(north, 0.85)))
    drift = add(b.maprange(along(0.075, 4.0, 2, 0.5), 0.3, 0.7, -4.4, -2.7), mul(sub(along(0.8, 5.0, 2, 0.5), 0.5), 0.3))
    lie = b.mixf(north, b.maprange(n, 0.3, 0.7, -4.35, -3.6), drift)
    climb = b.math('MAXIMUM', add(b.maprange(along(0.1, 14.0, 4, 0.62), 0.32, 0.7, 0.5, 3.8), mul(sub(along(0.35, 15.0), 0.5), 1.6)), 0.3)
    dust = mul(b.maprange(b.math('DIVIDE', sub(z, lie), climb), -0.1, 1.2, 1.0, 0.0, 'SMOOTHSTEP'), b.maprange(b.noise(pos, 5.0, 4, 0.7), 0.36, 0.66, 0.2, 1.0))
    dust = mul(dust, b.maprange(b.noise(pos, 0.8, 4, 0.64), 0.36, 0.62, 0.3, 1.0))
    seep = along(0.8, 31.0, 4, 0.72)
    drop = b.maprange(b.math('DIVIDE', b.math('MULTIPLY', z, -1.0), b.maprange(seep, 0.58, 0.76, 0.4, 4.4)), 0.3, 1.0, 1.0, 0.0, 'SMOOTHSTEP')
    ice = mul(mul(b.maprange(seep, 0.57, 0.66, 0.0, 1.0), drop), mul(north, b.maprange(b.noise(b.comb(mul(h, 7.0), mul(z, 0.6), 1.0), 1.0, 3, 0.6), 0.4, 0.62, 0.2, 1.0)))
    c = b.mixc(mul(ice, 0.55), c, (0.47, 0.5, 0.53))
    c = b.mixc(mul(add(mul(dust, 0.66), 0.06), north), c, (0.66, 0.635, 0.59))
    sm = b.math('MAXIMUM', mul(b.maprange(v, 0.0, 0.16, 1.0, 0.0), pack), b.maprange(sub(lie, z), 0.0, 0.2, 0.0, 0.95))
    c = b.mixc(sm, c, SNOW['col'])
    b.out(b.principled(base=c, rough=0.85, normal=b.bump(b.math('SUBTRACT', 1, br.outputs['Factor']), 0.5, 0.015)))
    return m


def m_stone_plinth(name):
    """柱础 / 古镜 under the eaves: worn grey stone, sheltered from the snow."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 2.5, 6, 0.6)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0, 1), (0.36, 0.315, 0.226), (0.23, 0.2, 0.145))
    c = b.mixc(b.math('MULTIPLY', b.maprange(b.noise(pos, 9.0, 4, 0.65), 0.5, 0.68, 0.0, 1.0), 0.45), c, (0.13, 0.12, 0.1))          # (a century of mops)
    b.out(b.principled(base=c, rough=0.55, normal=b.bump(b.noise(pos, 18, 4), 0.2, 0.006)))
    return m


def m_pave(name):
    """Courtyard paving: grey bricks laid in courses (海墁), worn and uneven, with lingering snow
    packed into the joints and lying in patches."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    # Courses 0.48 m deep of slabs 0.96 long, laid to a line once and shifted since: no joint quite straight, no two slabs of one
    # grey or lying level with each other, some of them renewed.
    M_ = b.math
    wob = M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 0.8, 2, 0.5), 0.5), 0.05)
    vy = M_('DIVIDE', M_('ADD', s[1], wob), 0.48)
    row, fy = M_('FLOOR', vy), M_('FRACT', vy)
    vx = M_('ADD', M_('DIVIDE', M_('SUBTRACT', s[0], wob), 0.96), M_('ADD', M_('MULTIPLY', row, 0.5), M_('MULTIPLY', b.white(b.comb(row, 0.0, 5.0)), 0.14)))
    cell, fx = M_('FLOOR', vx), M_('FRACT', vx)
    r1, r2, r3 = (b.white(b.comb(row, cell, q)) for q in (1.0, 2.0, 3.0))
    ex, ey = (M_('MULTIPLY', M_('MINIMUM', f, M_('SUBTRACT', 1.0, f)), w) for f, w in ((fx, 0.96), (fy, 0.48)))
    ed = M_('MINIMUM', ex, ey)                                            # metres to the nearest joint
    jt = b.maprange(M_('SUBTRACT', ed, b.maprange(b.noise(pos, 1.7, 2, 0.5), 0.3, 0.7, 0.003, 0.014)), 0.0, 0.006, 1.0, 0.0)
    n = b.noise(pos, 0.05, 5, 0.7)
    wear = b.noise(pos, 0.6, 4, 0.6)
    lum = b.maprange(r1, 0.0, 1.0, 0.085, 0.175)
    k = M_('MULTIPLY', M_('MULTIPLY', lum, b.maprange(n, 0.3, 0.7, 0.75, 1.2)), b.maprange(b.noise(pos, 7.0, 4, 0.65), 0.3, 0.7, 0.84, 1.14))
    c = b.comb(k, M_('MULTIPLY', k, b.mixf(r2, 0.965, 1.0)), M_('MULTIPLY', k, b.mixf(r2, 0.91, 1.0)))
    c = b.mixc(jt, c, (0.042, 0.041, 0.04))
    # worn hollows: smoother, slightly darker
    c = b.mixc(b.maprange(wear, 0.55, 0.75, 0.0, 0.35), c, (0.06, 0.06, 0.06))
    rough = b.maprange(wear, 0.35, 0.7, 0.66, 0.9)
    # uneven slabs: arrises worn round, each at its own height and tipped a little its own way
    h = M_('ADD', M_('ADD', b.maprange(ed, 0.0, 0.045, 0.0, 1.0, 'SMOOTHSTEP'), M_('MULTIPLY', lum, 2.0)),
           M_('ADD', M_('MULTIPLY', M_('SUBTRACT', r2, 0.5), M_('MULTIPLY', fx, 2.2)), M_('ADD', M_('MULTIPLY', M_('SUBTRACT', r3, 0.5), M_('MULTIPLY', fy, 1.4)), M_('MULTIPLY', wear, 0.8))))
    on_ground = b.maprange(s[2], 0.6, 0.3, 0.0, 1.0)        # ground courts only (terrace tops keep less)
    # a few centimetres of fresh snow hide the joints completely; they show again where the crowd has trodden the layer
    # through (trample), and where the night wind out of the north-west has worn it thin, in long ragged streaks across the open
    # courts (from the air a wide court under an even sheet was a blank)
    al, ac = b.math('SUBTRACT', b.math('MULTIPLY', s[0], 0.011), b.math('MULTIPLY', s[1], 0.011)), b.math('ADD', b.math('MULTIPLY', s[0], 0.05), b.math('MULTIPLY', s[1], 0.05))
    worn = b.math('ADD', b.noise(b.comb(al, ac, 0.0), 1.0, 6, 0.62), b.math('MULTIPLY', b.math('SUBTRACT', b.noise(pos, 0.8, 4, 0.65), 0.5), 0.2))
    # where a fire has melted it off (snowmap.melted) the stone is black with wet and mirrors the flames in its hollows, and ash has drifted
    sun, opn = _snow_field(b)
    fire = M_('MULTIPLY', M_('MULTIPLY', M_('SUBTRACT', 1.0, opn), b.maprange(sun, 0.75, 0.95, 0.0, 1.0)), b.maprange(b._foot, 0.35, 0.6, 0.0, 1.0))
    wet = b.maprange(fire, 0.12, 0.4, 0.0, 1.0)
    c = b.mixc(M_('MULTIPLY', wet, 0.6), c, (0.014, 0.0135, 0.013))
    rough = b.mixf(wet, rough, b.maprange(b.noise(pos, 2.1, 4, 0.6), 0.4, 0.62, 0.14, 0.62))
    ash = M_('MULTIPLY', b.maprange(fire, 0.55, 1.0, 0.0, 1.0), b.maprange(b.noise(pos, 3.3, 5, 0.7), 0.44, 0.66, 0.0, 0.75))
    c = b.mixc(ash, c, (0.2, 0.19, 0.178))
    rough = b.mixf(ash, rough, 0.92)
    # where the wind has scoured it the snow is a finger deep, and the courses of the paving stand in it: a soft hollow over every joint, one slab a
    # shade duller than the next.  It is what gives a court its measure from the air
    thin = M_('MULTIPLY', b.maprange(M_('ADD', b.noise(b.comb(M_('MULTIPLY', al, 2.6), M_('MULTIPLY', ac, 0.55), 5.0), 1.0, 4, 0.6), M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 0.35, 3, 0.6), 0.5), 0.3)), 0.47, 0.62, 0.0, 1.0, 'SMOOTHSTEP'),
              b.maprange(b._foot, 0.15, 0.4, 1.0, 0.0))
    # (not beside the swept way on the axis: the shovelled bank runs out over the court there, and where its last snow ended the courses began in a
    # line drawn with a ruler)
    off = b.maprange(M_('ADD', M_('ABSOLUTE', s[0]), M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 0.22, 3, 0.6), 0.5), 5.0)), 7.6, 11.5, 0.0, 1.0, 'SMOOTHSTEP')
    thin = M_('MULTIPLY', thin, off)
    seam = M_('MULTIPLY', M_('MAXIMUM', b.maprange(M_('SUBTRACT', ed, M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 3.0, 3, 0.6), 0.4), 0.05)), 0.0, 0.075, 1.0, 0.0, 'SMOOTHSTEP'), M_('MULTIPLY', r1, 0.3)), thin)
    # (and never the whole net of them: a stretch of joint here, a corner there, the rest drifted level)
    seam = M_('MULTIPLY', seam, b.maprange(M_('ADD', M_('MULTIPLY', b.noise(pos, 0.55, 3, 0.6), 0.5), M_('MULTIPLY', b.noise(pos, 2.1, 4, 0.68), 0.5)), 0.44, 0.6, 0.0, 1.0, 'SMOOTHSTEP'))
    c, rough, sm = _fresh(b, c, rough, up=(0.7, 0.9), scale=0.06, trample=True, swept=_swept(b), dust=0.92, extra=b.mixf(off, 1.0, b.maprange(worn, 0.55, 0.78, 1.0, 0.84, 'SMOOTHSTEP')), joint=seam, joint_dark=0.26)
    if sm is not None:
        sw = _swept(b)
        jn = b.math('MULTIPLY', jt, b.maprange(b.noise(pos, 0.75, 4, 0.66), 0.5, 0.68, 0.0, 0.55))              # (snow left packed in a stretch of joint here and there, not a white net over it all)
        film = b.math('MULTIPLY', b.maprange(b.math('ADD', b.noise(pos, 0.55, 5, 0.68), b.math('MULTIPLY', b.math('SUBTRACT', lum, 0.13), -1.6)), 0.5, 0.7, 0.0, 0.26),
                      b.maprange(b.noise(b.vmath('MULTIPLY', pos, (3.0, 9.0, 1.0)), 1.0, 5, 0.68), 0.3, 0.66, 0.3, 1.0))
        dust_ = b.math('MULTIPLY', sw, b.math('MAXIMUM', jn, film))
        c = b.mixc(dust_, c, b.mixc(1.0, SNOW['col'], (0.86, 0.86, 0.87), 'MULTIPLY'))
        rough = b.mixf(dust_, rough, 0.7)
    cw, cn = _sparkle(b, sm)
    kw = {} if cn is None else {'Coat Normal': cn}
    b.out(b.principled(base=c, rough=rough, normal=_snow_normal(b, sm, b.bump(h, 0.35, 0.012), trample=True), coat=cw, coat_rough=GLINT, **kw))
    return m


def m_fangzhuan(name):
    """方磚: the dark grey square floor bricks of a hall's 台明 and porch, rubbed smooth and laid
    on the square, a little polished where feet pass along the front."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    # every brick for itself: its own grey, its own wear, a hair out of level with its neighbours, so that a lantern's reflection breaks at the joints
    M_ = b.math
    qx, qy = M_('DIVIDE', s[0], 0.64), M_('DIVIDE', s[1], 0.64)
    cell = b.comb(M_('FLOOR', qx), M_('FLOOR', qy), 0.0)
    r1, r2, r3 = b.white(cell), b.white(b.vmath('ADD', cell, (7.3, 1.9, 4.1))), b.white(b.vmath('ADD', cell, (3.7, 11.3, 2.9)))
    ex, ey = (M_('SUBTRACT', 0.5, M_('ABSOLUTE', M_('SUBTRACT', M_('FRACT', q), 0.5))) for q in (qx, qy))
    edge = M_('MULTIPLY', M_('MINIMUM', ex, ey), 0.64)                                      # metres to the nearest joint
    edge = M_('ADD', edge, M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 14.0, 3, 0.65), 0.5), 0.012))         # (arrises worn and chipped)
    joint = b.maprange(edge, 0.004, 0.011, 1.0, 0.0)
    c = b.mixc(M_('POWER', r1, 1.3), (0.05, 0.053, 0.059), (0.135, 0.136, 0.137))
    c = b.mixc(b.maprange(b.noise(pos, 0.3, 4, 0.6), 0.3, 0.7, 0.35, 0.0), c, (0.045, 0.045, 0.046))
    c = b.mixc(b.maprange(b.noise(pos, 5.0, 5, 0.65), 0.5, 0.75, 0.0, 0.3), c, (0.15, 0.143, 0.13))      # (dust of the plaza, trodden in)
    c = b.mixc(M_('MULTIPLY', joint, 0.85), c, (0.02, 0.019, 0.018))
    wear = b.noise(pos, 1.2, 3, 0.6)
    # rubbed smooth (金磚 style): a soft, dull sheen - stone, not lacquered boards (glossier, it
    # mirrored the red columns and read as polished wood)
    rough = M_('ADD', b.maprange(wear, 0.3, 0.7, 0.27, 0.45), M_('MULTIPLY', r2, 0.16))
    c, rough, sm = _fresh(b, c, b.mixf(joint, rough, 0.8), up=(0.7, 0.9), scale=0.06)
    tilt = b.vmath('ADD', b.geom('Normal'), b.comb(M_('MULTIPLY', M_('SUBTRACT', r2, 0.5), 0.02), M_('MULTIPLY', M_('SUBTRACT', r3, 0.5), 0.02), 0.0))
    hollow = b.math('MULTIPLY', b.noise(pos, 2.6, 2, 0.5), 0.35)                            # worn a little hollow by the feet of the guards
    b.out(b.principled(base=c, rough=rough, coat=0.06, coat_rough=0.3,
                       normal=b.bump(M_('ADD', M_('MULTIPLY', joint, -1.0), hollow), 0.55, 0.006, normal=b.vmath('NORMALIZE', tilt))))
    return m


def m_imperial_path(name, kerb=3.2):
    """御路, the stone way on the axis: a run of great slabs down the middle with two rows of smaller ones on either
    side, two centuries walked - every stone its own grey, a little up or down or aslant to its neighbours, the
    arrises worn round.  Swept this evening: hoarfrost on the stone, snow left packed in the joints, a thin film
    where the brooms went lightly, a ragged fringe along both kerbs."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    s = b.sep(pos)
    M_ = b.math
    # which row of slabs, counted from the axis: 0 the great slabs (2.3 m wide), then 1.05 m rows
    # (no joint ruled down the whole avenue: from stone to stone it steps a finger or two aside)
    near_ = M_('ROUND', M_('DIVIDE', M_('SUBTRACT', M_('ABSOLUTE', s[0]), 1.15), 1.05))
    step_ = M_('MULTIPLY', M_('SUBTRACT', b.white(b.comb(M_('MULTIPLY', M_('ADD', near_, 1.0), M_('SIGN', s[0])), M_('FLOOR', M_('DIVIDE', s[1], 1.64)), 9.0)), 0.5), 0.075)
    wob = M_('ADD', M_('MULTIPLY', M_('SUBTRACT', b.noise(pos, 1.3, 2, 0.5), 0.5), 0.03), step_)
    ax = M_('ABSOLUTE', M_('ADD', s[0], wob))
    side = M_('MAXIMUM', M_('CEIL', M_('DIVIDE', M_('SUBTRACT', ax, 1.15), 1.05)), 0.0)
    mid = M_('LESS_THAN', side, 0.5)
    row = M_('ADD', M_('MULTIPLY', side, M_('SIGN', s[0])), 10.0)
    wid = b.mixf(mid, 1.05, 2.3)
    fx = b.mixf(mid, M_('FRACT', M_('DIVIDE', M_('SUBTRACT', ax, 1.15), 1.05)), M_('DIVIDE', M_('ADD', M_('ADD', s[0], wob), 1.15), 2.3))
    ln = b.mixf(mid, 1.36, 1.92)                                    # a slab's length
    # (nor are two stones of a row the same length)
    own = M_('MULTIPLY', M_('SUBTRACT', b.noise(b.comb(M_('MULTIPLY', row, 17.3), M_('MULTIPLY', s[1], 0.27), 0.0), 1.0, 2, 0.5), 0.5), 2.2)
    vy = M_('ADD', M_('DIVIDE', M_('ADD', s[1], M_('ADD', M_('MULTIPLY', wob, 0.8), own)), ln), M_('MULTIPLY', b.white(row), 7.31))
    cell = M_('FLOOR', vy)
    fy = M_('FRACT', vy)
    ex = M_('MULTIPLY', M_('MINIMUM', fx, M_('SUBTRACT', 1.0, fx)), wid)
    ey = M_('MULTIPLY', M_('MINIMUM', fy, M_('SUBTRACT', 1.0, fy)), ln)
    ed = M_('MINIMUM', ex, ey)                                          # metres to the nearest joint
    r1, r2, r3 = (b.white(b.comb(row, cell, k)) for k in (1.0, 2.0, 3.0))
    n, n2 = b.noise(pos, 0.5, 5, 0.6), b.noise(pos, 9.0, 4, 0.65)
    tone = M_('MULTIPLY', b.maprange(r1, 0.0, 1.0, 0.56, 1.22), M_('MULTIPLY', b.maprange(n, 0.3, 0.7, 0.82, 1.12), b.maprange(n2, 0.3, 0.7, 0.88, 1.1)))
    # (yellower than it looks by day: in moonlight a neutral grey went the blue of the snow's shadows, clean and flat as enamel, and the
    # light of the lanterns that turned the snow beside it to gold stopped dead at its kerb)
    # (blue less than two thirds of its red: above that env.compositor takes it for snow and gives it the snow's blue shade)
    c = b.mixc(r2, (0.385, 0.335, 0.24), (0.335, 0.295, 0.215))
    c = b.mixc(1.0, c, b.comb(tone, tone, tone), 'MULTIPLY')
    # what lies on it is a dust of grains and no paint: every edge of frost, film and fringe breaks up in them (drawn with soft
    # noise alone they were washes of a brush)
    far = b.n('ShaderNodeCameraData').outputs['View Distance']
    grain = M_('SUBTRACT', b.mixf(b.maprange(far, 7.0, 22.0, 0.0, 1.0), b.noise(pos, 95.0, 2, 0.7), b.noise(pos, 17.0, 3, 0.75)), 0.5)
    # (seen flat along the ground, one pixel of the picture takes in a stride of the way and more: what is finer than that is given there as its average,
    # or the last of the snow and the skins of ice would be a dust of white dots)
    flat = M_('DIVIDE', far, M_('MAXIMUM', M_('ABSOLUTE', b.vmath('DOT_PRODUCT', b.geom('True Normal'), b.geom('Incoming'), out=1)), 0.01))
    wide = b.maprange(flat, 260.0, 1300.0, 0.0, 1.0, 'SMOOTHSTEP')
    grain = M_('MULTIPLY', grain, M_('SUBTRACT', 1.0, wide))
    dish = b.maprange(ed, 0.03, 0.42, 0.0, 1.0, 'SMOOTHSTEP')            # every slab is worn hollow toward its middle
    # frost: thick along the joints and in the corners where nobody treads, worn through where they do
    bloom = b.noise(pos, 1.15, 7, 0.7)
    # (more on one stone, less on the next: spread over them all in soft clouds it was a wash of blue and grey ink)
    frost = b.maprange(M_('ADD', M_('ADD', M_('MULTIPLY', M_('SUBTRACT', bloom, 0.5), 0.8), M_('MULTIPLY', grain, 0.42)), M_('ADD', M_('MULTIPLY', M_('SUBTRACT', r3, 0.5), 0.34), M_('MULTIPLY', dish, -0.1))), -0.12, 0.2, 0.2, 0.45)
    # and they have all walked down the middle, a little to this side and to that: there the frost is trodden off and the stone darker and smoother; toward
    # either kerb it lies thick, and in places the brooms have been and gone without taking all of it.  (Alike from kerb to kerb the way was a tiled floor)
    lane = M_('ABSOLUTE', M_('ADD', s[0], M_('MULTIPLY', M_('SUBTRACT', b.noise(b.comb(0.0, M_('MULTIPLY', s[1], 0.05), 3.0), 1.0, 2, 0.5), 0.5), 2.4)))
    trod = b.maprange(M_('ADD', lane, M_('MULTIPLY', M_('SUBTRACT', bloom, 0.5), 1.1)), 0.5, 2.1, 1.0, 0.0, 'SMOOTHSTEP')
    left = b.maprange(M_('ADD', b.noise(b.vmath('MULTIPLY', pos, (1.0, 0.45, 1.0)), 0.21, 4, 0.6), M_('MULTIPLY', grain, 0.1)), 0.47, 0.6, 0.0, 1.0, 'SMOOTHSTEP')
    frost = M_('MINIMUM', M_('MULTIPLY', frost, M_('MULTIPLY', b.maprange(trod, 0.0, 1.0, 1.7, 0.2), b.maprange(left, 0.0, 1.0, 0.6, 1.7))), 0.9)
    dull = b.maprange(trod, 0.0, 1.0, 1.0, 0.62)
    c = b.mixc(1.0, c, b.comb(dull, dull, dull), 'MULTIPLY')
    c = b.mixc(frost, c, (0.51, 0.455, 0.345))
    # polished by feet down the middle, some stones more than others; in the hollows a skin of ice, dark, that gives back the lanterns
    polish = M_('MULTIPLY', M_('MULTIPLY', M_('MULTIPLY', b.maprange(r2, 0.2, 1.0, 0.25, 1.0), b.maprange(trod, 0.0, 1.0, 0.35, 1.0)), b.maprange(n, 0.38, 0.62, 0.45, 1.0)), M_('SUBTRACT', 1.0, frost))
    rough = b.mixf(polish, 0.8, 0.4)
    # (in rags and islands, trodden dull again here and there: a whole smooth sheet gave back the lanterns far ahead as one pale beam)
    rag = b.noise(b.vmath('MULTIPLY', pos, (1.0, 0.7, 1.0)), 5.2, 5, 0.72)
    ice = M_('MULTIPLY', b.maprange(M_('ADD', M_('ADD', b.noise(b.vmath('MULTIPLY', pos, (1.0, 0.55, 1.0)), 1.1, 3, 0.55), M_('MULTIPLY', M_('SUBTRACT', rag, 0.5), 0.5)), M_('ADD', M_('MULTIPLY', M_('SUBTRACT', r3, 0.5), -0.2), M_('MULTIPLY', grain, 0.12))), 0.64, 0.68, 0.0, 1.0),
             b.maprange(ed, 0.03, 0.12, 0.0, 1.0))
    ice = b.mixf(wide, ice, 0.16)
    c = b.mixc(M_('MULTIPLY', ice, 0.4), c, (0.15, 0.13, 0.094))
    rough = b.mixf(M_('MULTIPLY', ice, b.maprange(trod, 0.0, 1.0, 0.45, 0.9)), rough, b.maprange(b.noise(pos, 13.0, 3, 0.6), 0.36, 0.66, 0.24, 0.46))
    # (arrises knocked off here and there, most at the corners)
    corner = b.maprange(M_('MAXIMUM', ex, ey), 0.0, 0.26, 1.0, 0.0)
    knock = b.noise(pos, 6.5, 5, 0.7)
    chip = M_('MULTIPLY', b.maprange(knock, 0.52, 0.72, 0.0, 1.0), M_('ADD', 0.02, M_('MULTIPLY', corner, 0.1)))
    jw = M_('ADD', b.maprange(b.noise(pos, 2.0, 2, 0.5), 0.3, 0.7, 0.006, 0.016), chip)
    # and a stone in five has cracked across under the carts
    r4, r5 = b.white(b.comb(row, cell, 5.0)), b.white(b.comb(row, cell, 6.0))
    way_ = lambda k, seed: M_('SUBTRACT', b.noise(b.comb(M_('MULTIPLY', M_('MULTIPLY', fx, wid), k), M_('MULTIPLY', r4, 40.0), seed), 1.0, 1, 0.5), 0.5)      # (along the crack alone: it never doubles back)
    run = M_('ADD', M_('MULTIPLY', M_('SUBTRACT', fx, 0.5), M_('MULTIPLY', M_('SUBTRACT', r2, 0.5), 0.9)), M_('ADD', M_('MULTIPLY', way_(1.5, 0.0), 0.3), M_('MULTIPLY', way_(9.0, 4.0), 0.03)))
    split = M_('MULTIPLY', M_('ABSOLUTE', M_('SUBTRACT', M_('ADD', fy, run), b.maprange(r5, 0.0, 1.0, 0.3, 0.7))), ln)
    split = M_('ADD', split, M_('MULTIPLY', M_('GREATER_THAN', r4, 0.2), 9.0))
    crack = b.maprange(M_('SUBTRACT', split, M_('MULTIPLY', b.maprange(knock, 0.5, 0.75, 0.0, 1.0), 0.012)), 0.002, 0.006, 1.0, 0.0)
    line = M_('SUBTRACT', ed, jw)
    joint = b.maprange(line, 0.0, 0.006, 1.0, 0.0)
    c = b.mixc(M_('MAXIMUM', M_('MULTIPLY', joint, 0.85), M_('MULTIPLY', crack, 0.6)), c, (0.085, 0.082, 0.078))
    # most joints are packed with trodden snow, level with the stone; it has blown or been swept out of the rest
    full = b.maprange(M_('ADD', M_('ADD', b.noise(pos, 0.7, 5, 0.7), M_('MULTIPLY', M_('SUBTRACT', r1, 0.5), 0.12)), M_('MULTIPLY', grain, 0.12)), 0.42, 0.52, 0.0, 1.0)
    packed = M_('MULTIPLY', full, b.maprange(line, 0.004, 0.014, 0.8, 0.0))
    # broom strokes: sidelong, one over the end of the other, each a fan of fine scratches through the last of the snow
    sx_, sy_ = M_('ADD', s[0], M_('MULTIPLY', b.noise(pos, 0.5, 2, 0.5), 0.7)), M_('ADD', s[1], M_('MULTIPLY', b.noise(b.vmath('ADD', pos, (31.0, 7.0, 0.0)), 0.5, 2, 0.5), 0.9))
    qx, qy = M_('DIVIDE', sx_, 1.55), M_('DIVIDE', sy_, 2.3)
    lay = b.white(b.comb(M_('FLOOR', qx), M_('FLOOR', qy), 4.0))
    gx, gy = M_('SUBTRACT', M_('FRACT', qx), 0.5), M_('SUBTRACT', M_('FRACT', qy), 0.5)
    lean = b.maprange(lay, 0.0, 1.0, -0.9, 0.9)
    across = M_('ADD', M_('ADD', s[0], M_('MULTIPLY', s[1], lean)), M_('MULTIPLY', M_('MULTIPLY', gy, gy), 0.55))
    hair = b.noise(b.comb(M_('MULTIPLY', across, 62.0), M_('MULTIPLY', s[1], 1.3), M_('MULTIPLY', lay, 50.0)), 1.0, 3, 0.62)
    hair = b.mixf(b.maprange(far, 6.0, 16.0, 0.0, 1.0), b.maprange(hair, 0.5, 0.72, 0.0, 1.0), 0.17)
    fan = M_('MULTIPLY', b.maprange(M_('ABSOLUTE', gx), 0.28, 0.5, 1.0, 0.0, 'SMOOTHSTEP'), b.maprange(M_('ABSOLUTE', gy), 0.25, 0.5, 1.0, 0.0, 'SMOOTHSTEP'))
    film = M_('MULTIPLY', M_('MULTIPLY', hair, fan), b.maprange(M_('ADD', b.noise(pos, 0.42, 4, 0.6), M_('MULTIPLY', M_('SUBTRACT', lay, 0.5), 0.2)), 0.44, 0.62, 0.0, 0.5))
    # toward the kerbs (3.2 m out inside the palace, 3.6 before the 午門) what the brooms did not reach: a ragged margin that comes
    # and goes over metres
    kx = M_('SUBTRACT', M_('ABSOLUTE', s[0]), M_('MULTIPLY', M_('LESS_THAN', s[1], -488.5), 0.4)) if kerb == 3.2 else M_('ADD', M_('ABSOLUTE', s[0]), 3.2 - kerb)
    reach = M_('ADD', M_('MULTIPLY', M_('SUBTRACT', b.noise(b.comb(M_('MULTIPLY', s[0], 0.35), M_('MULTIPLY', s[1], 0.42), 0.0), 1.0, 3, 0.5), 0.5), 1.0),
               M_('ADD', M_('MULTIPLY', M_('SUBTRACT', b.noise(b.vmath('MULTIPLY', pos, (1.0, 0.34, 1.0)), 2.1, 6, 0.66), 0.5), 0.75), M_('MULTIPLY', grain, 0.2)))        # (drawn out along the way: seen aslant, round lobes were the ends of brush strokes)
    # (no more than that: a clean white edging between the stone and the bank, and the bank's shadow behind it was a gutter full of water)
    fringe = b.maprange(M_('ADD', kx, M_('MULTIPLY', reach, 0.8)), 2.98, 3.14, 0.0, 0.9)
    snow = M_('MAXIMUM', M_('MAXIMUM', packed, film), fringe)
    edge_ = b.maprange(M_('ADD', kx, M_('MULTIPLY', M_('SUBTRACT', b.noise(b.comb(M_('MULTIPLY', s[0], 0.35), M_('MULTIPLY', s[1], 0.42), 0.0), 1.0, 1, 0.5), 0.5), 0.8)), 2.6, 3.4, 0.05, 0.85, 'SMOOTHSTEP')
    snow = b.mixf(wide, snow, edge_)
    c, rough, _ = _fresh(b, c, rough, up=(0.7, 0.9), scale=0.1, extra=snow, sheltered=False)
    # worn arrises, sunk or proud stones, each tipped a little and dished
    worn = M_('MULTIPLY', b.maprange(M_('SUBTRACT', line, 0.002), 0.0, 0.045, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(split, 0.0, 0.016, 0.45, 1.0))
    worn = M_('MAXIMUM', worn, M_('MULTIPLY', full, 0.72))             # (where the joint is packed there is no groove)
    tip = M_('ADD', M_('MULTIPLY', M_('SUBTRACT', r1, 0.5), fx), M_('MULTIPLY', M_('SUBTRACT', r3, 0.5), fy))
    pits = M_('MULTIPLY', b.noise(pos, 24.0, 4, 0.7), b.maprange(far, 6.0, 18.0, 0.5, 0.0))
    h = M_('ADD', M_('ADD', worn, M_('ADD', M_('MULTIPLY', tip, 1.6), M_('MULTIPLY', dish, -0.55))), M_('ADD', M_('ADD', M_('MULTIPLY', n2, 0.2), pits), M_('MULTIPLY', b.noise(pos, 2.6, 3, 0.55), 0.5)))
    h = b.mixf(M_('MULTIPLY', fringe, 0.85), h, M_('ADD', 0.75, M_('ADD', M_('MULTIPLY', b.noise(pos, 3.0, 5, 0.62), 1.3), M_('MULTIPLY', grain, 0.35))))
    b.out(b.principled(base=c, rough=rough, normal=b.bump(h, 0.8, 0.012)))
    return m


def m_walk_path(name):
    """The same stone on the raised walk before the 乾清宮, swept no wider than a lane."""
    return m_imperial_path(name, kerb=1.85)


def m_rampart(name):
    """The wall of the city: great bricks in lime on a lean, two centuries out in the weather and seen from a bowshot off, where no brick is told from the
    next.  What the eye finds there is what has happened to it: lengths whose skin came down and was built up again, each with the brick of its own year;
    squares let in; hollows where the face has scaled; a crack here and there from the parapet down; the soot-black runs of the rain below the battlements;
    the foot dark with damp under a tide-line of salt.  (Of one even brick it was a slab of cast concrete.)
    UV = (metres along, metres up)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    z = b.sep(b.coord('UV'))[1]
    h = _along(b)
    add, sub, mul = (lambda p, q: b.math('ADD', p, q)), (lambda p, q: b.math('SUBTRACT', p, q)), (lambda p, q: b.math('MULTIPLY', p, q))
    gt, lt, ab = (lambda p, q: b.math('GREATER_THAN', p, q)), (lambda p, q: b.math('LESS_THAN', p, q)), (lambda p: b.math('ABSOLUTE', p))
    row = b.math('FLOOR', b.math('DIVIDE', z, 0.125))
    along = add(b.math('DIVIDE', h, 0.46), mul(b.white(b.comb(row, 0.0, 3.0)), 7.0))
    unit, f, v = b.math('FLOOR', along), b.math('FRACT', along), b.math('FRACT', b.math('DIVIDE', z, 0.125))
    fire = b.white(b.comb(unit, row, 5.0))
    joint = b.math('MAXIMUM', b.maprange(b.math('MINIMUM', f, sub(1.0, f)), 0.006, 0.02, 1.0, 0.0), b.maprange(b.math('MINIMUM', v, sub(1.0, v)), 0.03, 0.09, 1.0, 0.0))
    c = b.ramp(fire, [(0.0, (0.07, 0.069, 0.071)), (0.35, (0.104, 0.102, 0.101)), (0.8, (0.138, 0.133, 0.127)), (1.0, (0.18, 0.165, 0.147))])
    # every edge of old work against new steps from course to course
    jig = mul(sub(b.white(b.comb(b.math('FLOOR', b.math('DIVIDE', z, 0.375)), 1.0, 9.0)), 0.5), 1.1)
    hj = add(h, jig)
    # lengths of ten and thirty metres rebuilt, some of them to the top, some only as high as the hole went
    cu = b.math('FLOOR', b.math('DIVIDE', add(hj, mul(b.noise(b.comb(mul(h, 0.02), 0.0, 0.0), 1.0, 2, 0.5), 60.0)), 17.0))
    w1, w2, w3 = (b.white(b.comb(cu, k, 1.0)) for k in (3.0, 5.0, 7.0))
    top = b.mixf(w3, 2.0, 15.0)
    reign = b.mixf(lt(z, top), b.maprange(w1, 0.0, 1.0, 0.72, 1.28), b.maprange(w2, 0.0, 1.0, 0.6, 1.62))
    k = reign

    def squares(pitch, seed, share, wide, high, reach):
        """Oblongs let into the wall: one to every `pitch` metres for a `share` of them; returns (inside, a number of its own)."""
        u = b.math('DIVIDE', hj, pitch)
        i = b.math('FLOOR', u)
        q = [b.white(b.comb(i, seed, float(n_))) for n_ in range(6)]
        in_h = lt(ab(mul(sub(sub(u, i), b.mixf(q[1], 0.32, 0.68)), pitch)), b.mixf(q[2], *wide))
        in_z = lt(ab(sub(z, b.mixf(q[3], *reach))), b.mixf(q[4], *high))
        return mul(mul(in_h, in_z), lt(q[0], share)), q[5]
    for pitch, seed, share, wide, high, reach, lo, hi in ((11.0, 17.0, 0.7, (1.0, 3.6), (0.7, 2.6), (1.0, 10.0), 0.5, 1.8), (4.3, 23.0, 0.55, (0.35, 1.3), (0.25, 0.9), (0.6, 11.0), 0.42, 1.9)):
        on, own = squares(pitch, seed, share, wide, high, reach)
        k = b.mixf(on, k, b.maprange(own, 0.0, 1.0, lo, hi))
    k = mul(k, b.maprange(b.noise(b.comb(mul(h, 0.06), mul(z, 0.12), 5.0), 1.0, 4, 0.6), 0.3, 0.7, 0.78, 1.2))
    k = mul(k, b.maprange(b.white(b.comb(row, 4.0, 2.0)), 0.0, 1.0, 0.86, 1.12))
    c = b.mixc(1.0, c, b.comb(k, k, mul(k, 0.98)), 'MULTIPLY')
    c = b.mixc(mul(joint, 0.6), c, (0.22, 0.205, 0.18))
    # where the faces of the bricks have gone, a few together, the most of them low down
    n = b.noise(pos, 0.55, 5, 0.68)
    lost = mul(b.maprange(add(add(n, mul(sub(b.white(b.comb(unit, row, 6.0)), 0.5), 0.13)), b.maprange(z, 0.5, 6.0, 0.05, 0.0)), 0.68, 0.71, 0.0, 1.0), sub(1.0, joint))
    c = b.mixc(mul(lost, 0.72), c, (0.034, 0.032, 0.03))
    # a crack to every thirty metres or so, down along the joints of the bricks
    uc = b.math('DIVIDE', h, 27.0)
    ic = b.math('FLOOR', uc)
    c1, c2 = b.white(b.comb(ic, 41.0, 1.0)), b.white(b.comb(ic, 41.0, 2.0))
    bent = add(mul(sub(b.noise(b.comb(mul(c1, 50.0), mul(z, 0.35), 0.0), 1.0, 3, 0.7), 0.5), 5.0), mul(sub(b.white(b.comb(row, ic, 3.0)), 0.5), 0.3))
    off = ab(sub(mul(sub(sub(uc, ic), b.mixf(c1, 0.25, 0.75)), 27.0), bent))
    crack = mul(b.maprange(off, 0.02, 0.09, 1.0, 0.0), mul(gt(z, b.mixf(c2, 0.5, 10.0)), lt(c1, 0.75)))
    c = b.mixc(mul(crack, 0.85), c, (0.02, 0.019, 0.018))
    # the rain of two centuries: under the battlements broad black runs, and many thin ones, each to its own length
    d = sub(13.0, z)
    line = lambda k_, seed, dt=3, rg=0.6: b.noise(b.comb(mul(h, k_), seed, 0.0), 1.0, dt, rg)
    tail = lambda ln, soft: b.maprange(b.math('DIVIDE', d, ln), soft, 1.0, 1.0, 0.0, 'SMOOTHSTEP')
    broad = mul(tail(b.maprange(line(0.3, 0.0, 4, 0.66), 0.38, 0.7, 1.2, 12.0), 0.3), b.maprange(b.noise(b.comb(mul(h, 1.6), mul(z, 0.08), 0.0), 1.0, 3, 0.6), 0.36, 0.62, 0.3, 1.0))
    thin = mul(tail(b.maprange(line(2.2, 6.0, 3, 0.75), 0.46, 0.72, 1.4, 11.0), 0.45), b.maprange(line(3.4, 9.0, 2, 0.6), 0.5, 0.58, 0.0, 1.0))
    c = b.mixc(b.math('MAXIMUM', mul(broad, 0.72), mul(thin, 0.8)), c, (0.026, 0.026, 0.028))
    # and white ones, where the lime has come out with it
    pale = mul(tail(b.maprange(line(1.3, 14.0, 3, 0.7), 0.56, 0.76, 1.2, 9.0), 0.4), b.maprange(line(1.3, 14.0, 3, 0.7), 0.58, 0.64, 0.0, 1.0))
    c = b.mixc(mul(pale, 0.5), c, (0.33, 0.315, 0.28))
    # the damp of the ground, and the line of salt above it
    rise = add(b.maprange(line(0.13, 1.0, 5, 0.62), 0.3, 0.7, 0.4, 3.4), mul(sub(fire, 0.5), 0.4))
    c = b.mixc(b.maprange(sub(rise, z), 0.0, 0.8, 0.0, 0.68), c, (0.036, 0.036, 0.035))
    c = b.mixc(mul(b.maprange(ab(sub(z, rise)), 0.0, 0.55, 1.0, 0.0, 'SMOOTHSTEP'), b.maprange(line(0.5, 4.0, 4, 0.65), 0.42, 0.64, 0.0, 0.7)), c, (0.37, 0.355, 0.32))
    c = b.mixc(1.0, c, (1.07, 0.965, 0.79), 'MULTIPLY')                      # (CLAY, but for so large a face in the moon a little less yellow: it went olive)
    # snow blown into the scaled places and on the ledge of a course that stands out, thickest toward the foot
    rime = mul(b.maprange(b.noise(pos, 2.6, 4, 0.72), 0.52, 0.66, 0.0, 1.0), b.maprange(z, 0.0, 2.6, 0.5, 0.0))
    c = b.mixc(mul(rime, b.maprange(v, 0.0, 0.6, 1.0, 0.35)), c, SNOW['col'])
    lie = add(sub(1.0, joint), sub(mul(b.white(b.comb(unit, row, 8.0)), 0.5), mul(b.math('MAXIMUM', lost, crack), 1.6)))
    b.out(b.principled(base=c, rough=0.88, normal=b.bump(lie, 0.6, 0.02)))
    return m


def m_brick_gray(name):
    """City-wall brick (城砖) on vertical faces (box UVs in metres)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.coord('UV')
    br = b.N.new('ShaderNodeTexBrick')
    br.offset = 0.5
    b.set(br.inputs['Vector'], uv)
    br.inputs['Color1'].default_value = (0.13, 0.13, 0.13, 1)
    br.inputs['Color2'].default_value = (0.10, 0.10, 0.105, 1)
    br.inputs['Mortar'].default_value = (0.19, 0.19, 0.18, 1)
    br.inputs['Scale'].default_value = 1.0
    br.inputs['Mortar Size'].default_value = 0.01
    br.inputs['Brick Width'].default_value = 0.48
    br.inputs['Row Height'].default_value = 0.12
    pos = b.geom('Position')
    n = b.noise(pos, 0.3, 5, 0.65)
    c = b.mixc(b.maprange(n, 0.3, 0.7, 0.7, 1.15), br.outputs['Color'], (1, 1, 1), 'MULTIPLY')
    # what two hundred years do to a wall of it: lengths refaced in other reigns, each a shade of its own from joint to joint; dark runs
    # below the parapet that thin out on the way down; saltpetre, white, above the damp foot
    s, h = b.sep(uv), _along(b)
    u = b.math('DIVIDE', b.math('ADD', h, b.math('MULTIPLY', b.math('SUBTRACT', b.white(b.comb(b.math('FLOOR', b.math('DIVIDE', s[1], 0.12)), 1.0, 9.0)), 0.5), 0.9)), 17.0)
    reign = b.maprange(b.white(b.comb(b.math('FLOOR', u), 3.0, 1.0)), 0.0, 1.0, 0.72, 1.3)
    runs = b.maprange(b.noise(b.comb(b.math('MULTIPLY', h, 1.1), b.math('MULTIPLY', s[1], 0.05), 0.0), 1.0, 4, 0.65), 0.46, 0.68, 1.0, 0.56)
    runs = b.mixf(b.maprange(s[1], 1.0, 11.0, 0.15, 1.0), 1.0, runs)
    k = b.math('MULTIPLY', reign, runs)
    c = b.mixc(1.0, c, b.comb(k, k, k), 'MULTIPLY')
    salt = b.math('MULTIPLY', b.maprange(s[1], 0.5, 3.2, 1.0, 0.0), b.maprange(b.noise(b.comb(b.math('MULTIPLY', h, 0.35), b.math('MULTIPLY', s[1], 0.9), 4.0), 1.0, 4, 0.6), 0.48, 0.66, 0.0, 0.5))
    c = b.mixc(salt, c, (0.3, 0.295, 0.28))
    c = b.mixc(1.0, c, CLAY, 'MULTIPLY')
    b.out(b.principled(base=c, rough=0.85, normal=b.bump(b.math('SUBTRACT', 1, br.outputs['Factor']), 0.4, 0.01)))
    return m


def m_brick_rubbed(name):
    """Rubbed brickwork (磨磚對縫): bricks ground to fit so that the joints are hairlines, each a shade of its own; a century's
    weather in streaks down from the eaves (box UVs in metres)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.coord('UV')
    br = b.N.new('ShaderNodeTexBrick')
    br.offset = 0.5
    b.set(br.inputs['Vector'], uv)
    br.inputs['Color1'].default_value = (0.2, 0.198, 0.19, 1)
    br.inputs['Color2'].default_value = (0.135, 0.134, 0.13, 1)
    br.inputs['Mortar'].default_value = (0.05, 0.05, 0.048, 1)
    br.inputs['Scale'].default_value = 1.0
    br.inputs['Mortar Size'].default_value = 0.0028
    br.inputs['Mortar Smooth'].default_value = 0.4
    br.inputs['Brick Width'].default_value = 0.44
    br.inputs['Row Height'].default_value = 0.11
    pos = b.geom('Position')
    n = b.noise(pos, 1.1, 5, 0.65)
    st = b.noise(b.vmath('MULTIPLY', pos, (2.2, 2.2, 0.16)), 1.0, 4, 0.62)
    k = b.maprange(b.math('ADD', b.math('MULTIPLY', n, 0.5), b.math('MULTIPLY', st, 0.5)), 0.32, 0.66, 0.6, 1.2)
    c = b.mixc(1.0, br.outputs['Color'], b.comb(k, k, k), 'MULTIPLY')
    b.out(b.principled(base=c, rough=b.maprange(n, 0.3, 0.7, 0.62, 0.85), normal=b.bump(b.math('SUBTRACT', b.math('MULTIPLY', n, 0.15), br.outputs['Factor']), 0.35, 0.006)))
    return m


def m_brick_vault(name):
    """The passages of the gates: great grey bricks in lime, their courses running into the dark, two centuries of torch and lamp smoke
    up the vault, the old limewash left in scabs through which the courses still show, damp and salt climbing from the foot.
    UV = (metres along the passage, metres round it).  (Limed all over it was a smooth khaki shell with nothing to tell its size.)"""
    m = new_mat(name)
    b = NB(m.node_tree)
    u, v, _ = b.sep(b.coord('UV'))
    pos = b.geom('Position')
    z = b.sep(pos)[2]
    add, sub, mul = (lambda p, q: b.math('ADD', p, q)), (lambda p, q: b.math('SUBTRACT', p, q)), (lambda p, q: b.math('MULTIPLY', p, q))
    row = b.math('FLOOR', b.math('DIVIDE', v, 0.14))
    along = add(b.math('DIVIDE', u, 0.48), mul(b.white(b.comb(row, 0.0, 3.0)), 5.0))
    unit, f = b.math('FLOOR', along), b.math('FRACT', along)
    g = b.math('FRACT', b.math('DIVIDE', v, 0.14))
    joint = b.math('MAXIMUM', b.maprange(b.math('MINIMUM', f, sub(1.0, f)), 0.008, 0.022, 1.0, 0.0), b.maprange(b.math('MINIMUM', g, sub(1.0, g)), 0.03, 0.09, 1.0, 0.0))
    n = b.noise(pos, 0.45, 5, 0.65)
    n2 = b.noise(pos, 5.0, 4, 0.62)
    c = b.ramp(b.white(b.comb(unit, row, 5.0)), [(0.0, (0.05, 0.044, 0.041)), (0.35, (0.088, 0.076, 0.07)), (0.8, (0.13, 0.112, 0.101)), (1.0, (0.18, 0.146, 0.124))])
    # no two courses alike, and lengths of the wall made good with other brick
    k = mul(b.maprange(b.white(b.comb(row, 2.0, 7.0)), 0.0, 1.0, 0.62, 1.3), b.maprange(b.noise(b.comb(mul(u, 0.4), mul(v, 0.9), 0.0), 1.0, 4, 0.66), 0.32, 0.68, 0.55, 1.45))
    c = b.mixc(1.0, c, b.comb(k, k, k), 'MULTIPLY')
    c = b.mixc(mul(joint, 0.65), c, (0.19, 0.165, 0.142))
    # limewash, brushed on course by course: it has held on some bricks and gone from their neighbours
    hold = add(add(n, mul(n2, 0.3)), mul(sub(b.white(b.comb(unit, row, 9.0)), 0.5), 0.12))
    lime = mul(b.maprange(hold, 0.72, 0.8, 0.0, 0.8), b.maprange(z, 4.0, 7.5, 1.0, 0.35))
    c = b.mixc(lime, c, b.mixc(joint, (0.225, 0.183, 0.16), (0.15, 0.12, 0.104)))
    # the damp of the ground, and the white line of salt it leaves
    rise = b.maprange(n, 0.3, 0.7, 0.5, 2.0)
    c = b.mixc(b.maprange(sub(rise, z), 0.0, 0.7, 0.0, 0.7), c, (0.045, 0.04, 0.036))
    c = b.mixc(mul(b.maprange(b.math('ABSOLUTE', sub(z, rise)), 0.0, 0.28, 0.5, 0.0), b.maprange(n2, 0.45, 0.65, 0.0, 1.0)), c, (0.34, 0.3, 0.26))
    # smoke: from the height of a man's torch up, all but black under the crown
    # (and in long licks of it, a wash of grey between them)
    lick = b.noise(b.comb(mul(u, 0.55), mul(v, 0.12), 3.0), 1.0, 4, 0.66)
    soot = b.maprange(add(z, add(mul(sub(n, 0.5), 5.0), mul(sub(lick, 0.5), 7.0))), 1.6, 6.4, 0.12, 0.94)
    c = b.mixc(soot, c, (0.017, 0.0145, 0.013))
    # (soot takes on every brick differently, and the joints stay open lines in it: with one coat over all of it the lamplit vault was a smooth shell)
    k = mul(mul(b.maprange(b.white(b.comb(unit, row, 13.0)), 0.0, 1.0, 0.52, 1.55), b.maprange(b.white(b.comb(row, 4.0, 1.0)), 0.0, 1.0, 0.72, 1.28)), sub(1.0, mul(joint, 0.62)))
    c = b.mixc(b.maprange(soot, 0.1, 0.8, 0.0, 1.0), c, b.mixc(1.0, c, b.comb(k, k, k), 'MULTIPLY'))
    c = b.mixc(1.0, c, (0.92, 0.66, 0.7), 'MULTIPLY')                        # (dull, and with a breath of red: from across the court, in lamplight, it was brass)
    h = add(sub(mul(n2, 0.35), joint), mul(b.white(b.comb(unit, row, 11.0)), 0.6))
    b.out(b.principled(base=c, rough=b.maprange(n2, 0.0, 1.0, 0.8, 0.95), normal=b.bump(h, 0.9, 0.012)))
    return m


def m_gold(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.coord('Object'), 8, 4, 0.6)
    col, rough, sm = _fresh(b, b.mixc(n, (0.95, 0.62, 0.22), (0.75, 0.45, 0.15)), b.maprange(n, 0, 1, 0.2, 0.42), up=(0.85, 0.97),
                            holes=0.1, scale=3.0, sheltered=False)
    b.out(b.principled(base=col, metal=1.0 if sm is None else b.mixf(sm, 1.0, 0.0), rough=rough))
    return m


def m_gilt_bronze(name):
    """銅鎏金 out of doors: the gold rubbed thin over dark bronze, brown in the hollows, and never bright enough to mirror the
    snow about it (it looked like chrome); snow lies on its upper sides only."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    n = b.noise(pos, 9, 5, 0.62)
    worn = b.maprange(b.math('ADD', n, b.math('MULTIPLY', b.math('SUBTRACT', b.geom('Pointiness'), 0.5), 2.2)), 0.4, 0.66, 0.0, 1.0, 'SMOOTHSTEP')
    col = b.mixc(worn, (0.075, 0.048, 0.022), (0.42, 0.225, 0.062))
    rough = b.maprange(worn, 0.0, 1.0, 0.72, 0.46)
    col, rough, sm = _fresh(b, col, rough, up=(0.72, 0.93), holes=0.06, scale=3.0, sheltered=False)
    metal = b.maprange(worn, 0.0, 1.0, 0.55, 0.92)
    b.out(b.principled(base=col, metal=metal if sm is None else b.mixf(sm, metal, 0.0), rough=rough))
    return m


def m_bronze(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    n = b.noise(pos, 3, 5, 0.6)
    pat = b.maprange(b.noise(pos, 1.2, 4, 0.6), 0.5, 0.7, 0, 1)
    col = b.mixc(pat, (0.22, 0.15, 0.08), (0.10, 0.16, 0.12))
    col, rough, sm = _fresh(b, col, b.maprange(n, 0, 1, 0.3, 0.6), up=(0.45, 0.72), holes=0.08, scale=2.0, sheltered=True)
    metal = b.mixf(pat, 0.95, 0.3)
    b.out(b.principled(base=col, metal=metal if sm is None else b.mixf(sm, metal, 0.0), rough=rough))
    return m


# What finds its way up under the eaves after many turns between snow, floor and red walls.  The renderer follows light over two
# turns only: the undersides of the arms, lit straight from below, hung as loose chevrons in the dark.  (A share of its own colour.)
EAVES = 0.027


def m_dougong(name):
    """Painted brackets: colour from per-corner attribute 'Col' (blue/green/gold)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    col = b.attr('Col')
    # blue arms with green blocks, green arms with blue blocks, turn about along the eaves
    cs = b.sep(col)
    col = b.mixc(b.math('MULTIPLY', b.attr('dg_alt', 'INSTANCER', 'Factor'), b.math('LESS_THAN', cs[0], 0.2)), col,
                 b.comb(cs[0], b.math('MULTIPLY', cs[2], 0.8), b.math('MULTIPLY', cs[1], 1.25)))
    n = b.noise(b.coord('Object'), 3, 4, 0.6)
    col = b.mixc(1.0, col, b.comb(b.maprange(n, 0, 1, 0.8, 1.1), b.maprange(n, 0, 1, 0.8, 1.1), b.maprange(n, 0, 1, 0.8, 1.1)), 'MULTIPLY')
    # smoke-dulled blue and green, dark under the eaves at night: the sets read by their gilt and
    # white outlines, not as coloured lumps
    hs = b.n('ShaderNodeHueSaturation')
    hs.inputs['Saturation'].default_value = 1.16                               # (azurite under a lamp's yellow light goes grey soon enough)
    hs.inputs['Value'].default_value = 0.86
    b.link(col, hs.inputs['Color'])
    # (the rounded undersides of the arms are painted dark and smoked darker: lamplight from below, falling on them as brightly
    # as on the faces, turned every set into a heap of fish scales)
    under = b.maprange(b.sep(b.geom('True Normal'))[2], -0.75, -0.15, 0.3, 1.0)
    col = b.mixc(1.0, hs.outputs['Color'], b.comb(under, under, under), 'MULTIPLY')
    # The painter's lines, laid by parts._painted (UV: how far in from the edge of the face; how it is painted): 沥粉贴金, a raised
    # gilt edge, a white line inside it, then the colour laid on in two shades, pale before deep (退暈).  The little blocks have
    # the gilt edge alone, the tie beams (3) a gilt and a white line above and below.
    u, kind, _ = b.sep(b.coord('UV'))
    faced = b.math('GREATER_THAN', kind, 0.5)
    arm = b.math('MULTIPLY', faced, b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', kind, 2.0)), 1.5))
    block = b.math('LESS_THAN', b.math('ABSOLUTE', b.math('SUBTRACT', kind, 2.0)), 0.5)
    broad = b.math('SUBTRACT', arm, block)
    edge = b.math('MULTIPLY', arm, b.math('LESS_THAN', u, b.mixf(block, 0.018, 0.012)))
    line = b.math('MULTIPLY', broad, b.math('LESS_THAN', u, 0.029))
    band = b.math('MULTIPLY', broad, b.math('LESS_THAN', u, 0.044))
    worn = _gilt_wear(b)
    pale = b.vmath('ADD', b.vmath('MULTIPLY', col, (1.5, 1.5, 1.5)), (0.018, 0.024, 0.028))
    col = b.mixc(b.math('MULTIPLY', band, 0.8), col, pale)
    col = b.mixc(line, col, (0.5, 0.51, 0.46))
    col = b.mixc(b.math('MULTIPLY', edge, b.maprange(worn, 0.0, 1.0, 1.0, 0.6)), col, (0.78, 0.54, 0.17))
    # (what stands behind lies in the shade of what stands before it: parts.dougong_proto)
    out_ = b.attr('Col', out='Alpha')
    lit = b.comb(out_, out_, out_)
    col = b.mixc(1.0, col, lit, 'MULTIPLY')
    b.out(b.principled(base=col, rough=b.mixf(edge, 0.6, 0.34), metal=b.mixf(edge, 0.0, 0.45), emit=b.mixc(1.0, b.mixc(edge, col, (0.3, 0.2, 0.07)), lit, 'MULTIPLY'), emit_s=EAVES))
    return m


def m_dg_board(name):
    """栱墊板, the board between two bracket sets: vermilion, a gilt line round the opening and in it a flaming jewel.
    UV: 0..1 between the middles of the two sets, 0..1 from the plate to the first tie beam (eleven modules by six)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    x = b.math('MULTIPLY', b.math('ABSOLUTE', b.math('SUBTRACT', uv[0], 0.5)), 11.0)              # modules from the middle
    y = b.math('MULTIPLY', uv[1], 6.0)
    # the opening narrows upward between the arms: 3.4 modules either way at the foot, 0.6 at the top
    half = b.maprange(y, 0.4, 5.0, 3.35, 0.35, 'SMOOTHSTEP')
    rim = b.math('ABSOLUTE', b.math('SUBTRACT', x, half))
    line = b.math('MULTIPLY', b.maprange(rim, 0.1, 0.17, 1.0, 0.0), b.math('GREATER_THAN', y, 0.42))
    foot = b.math('MULTIPLY', b.maprange(b.math('ABSOLUTE', b.math('SUBTRACT', y, 0.45)), 0.07, 0.13, 1.0, 0.0), b.math('LESS_THAN', x, half))
    # flames: a drop drawn out upward, its tongues parted by dark lines that lean outward
    drop = b.math('MULTIPLY', b.math('POWER', b.maprange(y, 0.75, 4.3, 1.0, 0.0), 0.75), b.maprange(y, 0.7, 1.15, 0.0, 1.55))
    tongue = b.math('SINE', b.math('SUBTRACT', b.math('MULTIPLY', x, 7.5), b.math('MULTIPLY', y, 2.6)))
    fire = b.math('MULTIPLY', b.math('LESS_THAN', x, b.math('ADD', drop, b.math('MULTIPLY', tongue, 0.13))), b.maprange(tongue, -0.72, -0.45, 0.0, 1.0))
    r = b.math('SQRT', b.math('ADD', b.math('POWER', x, 2.0), b.math('POWER', b.math('SUBTRACT', y, 1.65), 2.0)))
    ring = b.math('LESS_THAN', r, 0.72)
    core = b.math('LESS_THAN', r, 0.5)
    gold = b.math('MAXIMUM', b.math('MAXIMUM', line, foot), b.math('MAXIMUM', fire, ring))
    worn = _gilt_wear(b)
    pos = b.geom('Position')
    k = b.maprange(b.noise(pos, 0.7, 4, 0.62), 0.3, 0.72, 0.7, 1.05)
    c = b.mixc(1.0, (0.5, 0.042, 0.026), b.comb(k, k, k), "MULTIPLY")
    gold = b.math('MULTIPLY', gold, b.maprange(worn, 0.0, 1.0, 1.0, 0.45))
    c = b.mixc(gold, c, (0.68, 0.46, 0.13))
    c = b.mixc(core, c, (0.1, 0.3, 0.24))
    b.out(b.principled(base=c, rough=b.mixf(gold, 0.55, 0.32), metal=b.math('MULTIPLY', gold, 0.5), emit=c, emit_s=0.6 * EAVES))
    return m


def m_vcol(name):
    """Generic vertex-coloured paint (snow on its open tops; brackets under the eaves stay bare)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    col, rough, _ = _fresh(b, b.attr('Col'), 0.6, up=(0.8, 0.95), holes=0.05, scale=1.5, sheltered=True)
    b.out(b.principled(base=col, rough=rough))
    return m


def _gilt_wear(b, scale=1.0):
    """How far the gold leaf has gone (0 sound .. 1 rubbed through to the brown size): patchy, no two
    pieces alike, and dust greying what is left."""
    pos = b.geom('Position')
    a = b.noise(pos, 0.9 * scale, 4, 0.65)
    f = b.noise(pos, 13.0 * scale, 4, 0.68)
    return b.maprange(b.math('ADD', b.math('MULTIPLY', a, 0.62), b.math('MULTIPLY', f, 0.55)), 0.58, 0.72, 0.0, 1.0)


def _image_paint(name, img, gold_mask=None, rough=0.5, tile=False, tone=1.0, value=0.84, metal=0.9):
    m = new_mat(name)
    b = NB(m.node_tree)
    c = b.img(T(img))
    if tone < 1.0:
        c = b.mixc(1.0, c, (tone, tone, tone), 'MULTIPLY')
    # mineral pigments under seventeen winters of lamp and charcoal smoke: a little duller and
    # darker than the fresh pattern, sootier in patches, flaking to the grey ground coat here and there
    hs = b.n('ShaderNodeHueSaturation')
    hs.inputs['Saturation'].default_value = 0.8
    hs.inputs['Value'].default_value = value
    b.link(c, hs.inputs['Color'])
    pos = b.geom('Position')
    k = b.maprange(b.noise(pos, 0.7, 4, 0.62), 0.3, 0.72, 0.66, 1.06)
    c = b.mixc(1.0, hs.outputs['Color'], b.comb(k, k, k), 'MULTIPLY')
    flake = b.maprange(b.math('ADD', b.math('MULTIPLY', b.noise(pos, 1.6, 3, 0.6), 0.5), b.math('MULTIPLY', b.noise(pos, 21.0, 4, 0.7), 0.6)), 0.68, 0.71, 0.0, 0.8)
    if gold_mask:
        g = b.sep(b.img(T(gold_mask), colorspace='Non-Color'))[0]
        wear = _gilt_wear(b)
        c = b.mixc(b.math('MULTIPLY', flake, b.math('SUBTRACT', 1.0, g)), c, (0.2, 0.185, 0.16))
        c = b.mixc(b.math('MULTIPLY', g, b.math('MULTIPLY', wear, 0.8)), c, (0.13, 0.068, 0.026))
        gm = b.math('MULTIPLY', g, b.math('MULTIPLY', tone, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', wear, 0.85))))
        # 瀝粉貼金: the gilt lines stand proud of the colour, laid over ridges of piped putty
        bs = b.principled(base=c, metal=b.math('MULTIPLY', gm, metal), rough=b.mixf(gm, rough + 0.1, b.maprange(b.noise(pos, 5.0, 3, 0.6), 0.3, 0.7, 0.22, 0.42)),
                          normal=b.bump(b.math('SUBTRACT', g, b.math('MULTIPLY', flake, 0.4)), 0.85, 0.006))
    else:
        c = b.mixc(flake, c, (0.2, 0.185, 0.16))
        bs = b.principled(base=c, rough=rough)
    b.out(bs)
    return m


def m_hexi_a(name):
    return _image_paint(name, 'hexi_a.png', 'hexi_a_gold.png')


def m_hexi_b(name):
    return _image_paint(name, 'hexi_b.png', 'hexi_b_gold.png')


def m_xuanzi_a(name):
    return _image_paint(name, 'xuanzi_a.png', 'xuanzi_a_gold.png')


def m_xuanzi_b(name):
    return _image_paint(name, 'xuanzi_b.png', 'xuanzi_b_gold.png', tone=0.5)


def m_pingban(name):
    return _image_paint(name, 'pingban.png')


def m_soffit(name):
    """枋底: the undersides of the painted beams, seen by whoever stands in the porch: a malachite field between a dark and a gilt line, and down the
    middle of it a running flower in a ring of azurite, one to every hand's length; smoked and dull like the rest."""
    m = new_mat(name)
    b = NB(m.node_tree)
    M_ = b.math
    u, v, _ = b.sep(b.coord('UV'))
    pos = b.geom('Position')
    edge = M_('ABSOLUTE', M_('SUBTRACT', v, 0.5))
    c = b.mixc(b.maprange(b.noise(pos, 3.0, 4, 0.6), 0.3, 0.7, 0, 1), (0.022, 0.085, 0.052), (0.04, 0.125, 0.075))
    x = M_('SUBTRACT', M_('FRACT', M_('DIVIDE', u, 0.62)), 0.5)
    y = M_('MULTIPLY', M_('SUBTRACT', v, 0.5), 0.9)
    r = M_('SQRT', M_('ADD', M_('MULTIPLY', x, x), M_('MULTIPLY', y, y)))
    a = M_('ARCTAN2', y, x)
    rose = M_('MULTIPLY_ADD', M_('COSINE', M_('MULTIPLY', a, 8.0)), 0.025, 0.2)                    # the petals' edge
    ring = M_('LESS_THAN', r, 0.31)
    c = b.mixc(ring, c, (0.022, 0.045, 0.135))
    petal = M_('LESS_THAN', r, rose)
    c = b.mixc(petal, c, b.mixc(b.maprange(r, 0.09, 0.2, 0, 1), (0.16, 0.022, 0.012), (0.34, 0.34, 0.27)))
    gold = M_('MAXIMUM', M_('LESS_THAN', M_('ABSOLUTE', M_('SUBTRACT', r, 0.31)), 0.016), M_('LESS_THAN', M_('ABSOLUTE', M_('SUBTRACT', edge, 0.37)), 0.022))
    gold = M_('MAXIMUM', gold, M_('LESS_THAN', r, 0.05))
    c = b.mixc(M_('GREATER_THAN', edge, 0.41), c, (0.014, 0.026, 0.07))
    wear = _gilt_wear(b)
    c = b.mixc(gold, c, b.mixc(M_('MULTIPLY', wear, 0.8), (0.72, 0.42, 0.12), (0.13, 0.068, 0.026)))
    k = b.maprange(b.noise(pos, 0.7, 4, 0.62), 0.3, 0.72, 0.6, 1.0)
    c = b.mixc(1.0, c, b.comb(k, k, k), 'MULTIPLY')
    flake = b.maprange(M_('ADD', M_('MULTIPLY', b.noise(pos, 1.6, 3, 0.6), 0.5), M_('MULTIPLY', b.noise(pos, 21.0, 4, 0.7), 0.6)), 0.68, 0.71, 0.0, 0.7)
    c = b.mixc(flake, c, (0.16, 0.15, 0.13))
    gm = M_('MULTIPLY', gold, M_('SUBTRACT', 1.0, M_('MULTIPLY', wear, 0.85)))
    b.out(b.principled(base=c, metal=M_('MULTIPLY', gm, 0.85), rough=b.mixf(gm, 0.62, 0.34)))
    return m


def m_ceiling(name):
    """天花, the coffers over the porch.  The lanterns hang below it under canopies of their own, and it gets only what floor
    and doors throw back: two bounces in the render do not reach it, so that is given here (object attribute 'porch')."""
    m = _image_paint(name, 'ceiling.png', rough=0.7)
    b = NB(m.node_tree, clear=False)
    p = next(n for n in b.N if n.type == 'BSDF_PRINCIPLED')
    warm = b.mixc(1.0, p.inputs['Base Color'].links[0].from_socket, (1.0, 0.6, 0.3), 'MULTIPLY')
    b.link(warm, p.inputs['Emission Color'])
    k = b.maprange(b.noise(b.geom('Position'), 0.13, 2, 0.5), 0.35, 0.65, 0.35, 1.3)
    b.link(b.math('MULTIPLY', b.attr('porch', 'OBJECT', 'Fac'), k), p.inputs['Emission Strength'])
    return m


def m_shanhua(name):
    # (it hangs out under the roof's end with nothing to mirror but the night: brighter paint, the gold more a colour than a mirror,
    # or every gable turned from the moon is a black hole)
    return _image_paint(name, 'shanhua.png', 'shanhua_gold.png', rough=0.6, value=1.45, metal=0.45)


def _leaf(name, kind):
    """Lattice doors/windows. UV: u in leaves (0..n), v 0..1 bottom->top.
    Paper glows from inside; strength from object property 'glow'."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.coord('UV')
    two = b.vmath('MULTIPLY', uv, (0.5, 1.0, 1.0))           # (the image holds a pair of leaves)
    c = b.img(T(f'leaf_{kind}_col.png'), two)
    e = b.sep(b.img(T(f'leaf_{kind}_emit.png'), two, 'Non-Color'))[0]
    h = b.sep(b.img(T(f'leaf_{kind}_hgt.png'), two, 'Non-Color'))[0]
    glow = b.attr('glow', 'INSTANCER', 'Factor')
    glow2 = b.attr('glow', 'OBJECT', 'Factor')
    g = b.math('MAXIMUM', glow, glow2)
    pos = b.geom('Position')
    flick = b.noise(pos, 0.6, 2, 0.5)
    bay = b.noise(b.vmath('MULTIPLY', b.coord('Object'), (0.16, 0.02, 0.02)), 1.0, 1, 0.5)   # uneven: some rooms lit, some dark
    es = b.math('MULTIPLY', b.math('MULTIPLY', e, g), b.maprange(flick, 0.3, 0.7, 0.55, 1.25))
    es = b.math('MULTIPLY', es, b.maprange(bay, 0.35, 0.65, 0.08, 1.35))
    # rooms lit or dark in ~2.4 m cells; even the busiest palace keeps most rooms dark at night,
    # dim buildings (low glow) nearly all
    ob = b.coord('Object')
    cell = b.vmath('FLOOR', b.vmath('MULTIPLY', ob, (0.42, 0.42, 0.2)))
    wn = b.white(cell)
    thr = b.math('SUBTRACT', 0.86, b.math('MULTIPLY', b.math('MINIMUM', g, 1.0), 0.5))
    onoff = b.math('GREATER_THAN', wn, thr)
    es = b.math('MULTIPLY', es, b.mixf(onoff, 0.025, b.maprange(wn, 0.4, 1.0, 0.55, 1.25)))
    # a lit room is lit by one lamp standing on the floor somewhere inside: the paper brightest
    # low and near it, falling off across the bay and toward the head of the doors
    wn2 = b.white(b.vmath('ADD', cell, (3.1, 7.3, 1.7)))
    fx = b.math('FRACT', b.math('ADD', b.math('MULTIPLY', b.sep(ob)[0], 0.42), b.math('MULTIPLY', b.sep(ob)[1], 0.42)))
    dx = b.math('DIVIDE', b.math('SUBTRACT', fx, b.maprange(wn2, 0, 1, 0.2, 0.8)), 0.42)
    dv = b.math('DIVIDE', b.math('SUBTRACT', b.sep(uv)[1], 0.32), 0.42)
    hot = b.math('EXPONENT', b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dv, dv)), -1.0))
    # each leaf's paper shadowed toward its frame by the depth of the lattice
    lu = b.math('ABSOLUTE', b.math('SUBTRACT', b.math('FRACT', b.sep(uv)[0]), 0.5))
    vig = b.maprange(lu, 0.3, 0.5, 1.0, 0.55)
    es = b.math('MULTIPLY', es, b.math('MULTIPLY', b.maprange(hot, 0.0, 1.0, 0.18, 1.6), vig))
    # paper seen from outside at night: dull grey-buff where the room is dark, so the red lattice dominates
    paper = b.mixc(e, c, b.mixc(b.math('MINIMUM', es, 1.0), (0.36, 0.33, 0.28), (0.85, 0.78, 0.62)))
    # the carving is gilt over red lacquer: leaf where it is sound, brown size where hands and weather have
    # rubbed it through; the lacquer itself chalky and faded in patches
    gold = b.math('MULTIPLY', b.maprange(b.sep(c)[1], 0.1, 0.24, 0.0, 1.0), b.math('SUBTRACT', 1.0, e))
    wear = _gilt_wear(b)
    fade = b.maprange(b.noise(pos, 0.8, 4, 0.62), 0.45, 0.75, 0.0, 0.35)
    base = b.mixc(b.math('MULTIPLY', fade, b.math('SUBTRACT', 1.0, b.math('MAXIMUM', gold, e))), paper, (0.2, 0.05, 0.036))
    base = b.mixc(b.math('MULTIPLY', gold, b.math('MULTIPLY', wear, 0.8)), base, (0.12, 0.05, 0.02))
    gm = b.math('MULTIPLY', gold, b.math('SUBTRACT', 1.0, b.math('MULTIPLY', wear, 0.85)))
    bs = b.principled(base=base, metal=b.math('MULTIPLY', gm, 0.85), rough=b.mixf(gm, b.mixf(e, 0.5, 0.9), 0.3), coat=b.mixf(e, 0.12, 0.0),
                      emit=(1.0, 0.50, 0.17), emit_s=b.math('MULTIPLY', es, 2.2), normal=b.bump(h, 0.8, 0.02))
    b.out(bs)
    return m


def m_leaf_door(name):
    return _leaf(name, 'door')


def m_leaf_win(name):
    return _leaf(name, 'win')


def m_geshan(name):
    """The carved leaves of fc.doors: old red lacquer, leaf gold on the flowers, the dragon and the beads - rubbed to the brown size where hands and
    dusters reach, black with lamp soot in the hollows - and winter paper pasted on the inside in sheets, wrinkled where it dried, stained here and
    there.  Col: r = gilt, g = hollow, b = paper; on each copy 'leaf' = a number of its own, 'lit' = lamplight on the paper from within."""
    m = new_mat(name)
    b = NB(m.node_tree)
    M_ = b.math
    gilt, dirt, paper = b.sep(b.attr('Col'))
    pos = b.geom('Position')
    own = b.attr('leaf', 'INSTANCER', 'Fac')
    at = b.vmath('ADD', pos, b.comb(M_('MULTIPLY', own, 31.0), M_('MULTIPLY', own, 7.0), M_('MULTIPLY', own, 17.0)))       # (every leaf has weathered in its own way)
    # lacquer
    c = b.mixc(b.maprange(b.noise(at, 1.7, 5, 0.6), 0.32, 0.68, 0, 1), (0.29, 0.024, 0.012), (0.19, 0.016, 0.01))
    c = b.mixc(b.maprange(b.noise(at, 0.7, 3, 0.55), 0.5, 0.74, 0.0, 0.5), c, (0.17, 0.04, 0.026))
    run = b.maprange(b.noise(b.vmath('MULTIPLY', at, (9.0, 9.0, 0.35)), 1.6, 3, 0.55), 0.5, 0.78, 1.0, 0.62)
    c = b.mixc(1.0, c, b.comb(run, run, run), 'MULTIPLY')
    # gilding
    wear = _gilt_wear(b, 1.3)
    leafgold = b.mixc(b.maprange(b.noise(at, 5.0, 3, 0.6), 0.3, 0.7, 0, 1), (0.86, 0.55, 0.17), (0.66, 0.38, 0.1))
    leafgold = b.mixc(M_('MULTIPLY', wear, 0.8), leafgold, (0.14, 0.06, 0.022))
    c = b.mixc(gilt, c, leafgold)
    c = b.mixc(M_('MULTIPLY', dirt, 0.82), c, (0.022, 0.011, 0.007))
    metal = M_('MULTIPLY', gilt, M_('MULTIPLY', b.maprange(wear, 0.0, 1.0, 0.82, 0.12), M_('SUBTRACT', 1.0, dirt)))
    rough = b.mixf(gilt, b.maprange(b.noise(at, 3.0, 3, 0.6), 0.3, 0.7, 0.36, 0.56), b.maprange(wear, 0.0, 1.0, 0.27, 0.6))
    # paper
    s = b.sep(at)
    sheet = b.white(b.comb(M_('FLOOR', M_('DIVIDE', s[0], 0.47)), 0.0, M_('FLOOR', M_('DIVIDE', s[2], 0.62))))
    p = b.mixc(sheet, (0.6, 0.53, 0.41), (0.74, 0.67, 0.54))
    p = b.mixc(b.maprange(b.noise(at, 2.2, 5, 0.65, 0.4), 0.52, 0.72, 0.0, 0.6), p, (0.4, 0.29, 0.17))
    seam = b.maprange(M_('ABSOLUTE', M_('SUBTRACT', M_('FRACT', M_('DIVIDE', s[2], 0.62)), 0.5)), 0.47, 0.485, 1.0, 0.7)
    p = b.mixc(1.0, p, b.comb(seam, seam, seam), 'MULTIPLY')
    c = b.mixc(paper, c, p)
    crease = b.noise(b.vmath('MULTIPLY', at, (1.0, 1.0, 0.45)), 11.0, 4, 0.62, 0.8)
    grain = b.noise(b.vmath('MULTIPLY', at, (7.0, 7.0, 0.5)), 9.0, 3, 0.6)
    n = b.bump(b.mixf(paper, M_('MULTIPLY', grain, 0.05), crease), 0.65, 0.012)
    low = b.maprange(b.noise(at, 0.9, 2, 0.5), 0.35, 0.65, 0.5, 1.4)
    # (and the paper glows a little of itself: some lamp is always burning in there, and black holes behind a lattice are a lattice in the open air)
    lit = M_('MULTIPLY', M_('MULTIPLY', M_('MAXIMUM', b.attr('lit', 'INSTANCER', 'Fac'), 0.03), paper), M_('MULTIPLY', low, b.maprange(sheet, 0, 1, 0.8, 1.15)))
    b.out(b.principled(base=c, metal=metal, rough=b.mixf(paper, rough, 0.92), coat=M_('MULTIPLY', M_('SUBTRACT', 1.0, M_('MAXIMUM', paper, gilt)), 0.1), normal=n,
                       emit=(1.0, 0.52, 0.18), emit_s=lit))
    return m


def m_gate_door(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.coord('UV')
    c = b.img(T('gate_door_col.png'), uv)
    h = b.sep(b.img(T('gate_door_hgt.png'), uv, 'Non-Color'))[0]
    gold = b.maprange(h, 0.55, 0.7, 0, 1)
    b.out(b.principled(base=c, metal=b.math('MULTIPLY', gold, 0.9), rough=b.mixf(gold, 0.45, 0.28), coat=0.2, normal=b.bump(h, 0.9, 0.05)))
    return m


def plaque_mat(key):
    name = 'plaque_' + key
    if name in _cache:
        return _cache[name]
    path = tex.plaque(key)
    m = new_mat(name)
    b = NB(m.node_tree)
    c = b.img(path)
    s = b.sep(c)
    goldness = b.maprange(b.math('SUBTRACT', s[0], s[2]), 0.25, 0.45, 0, 1)
    # (leaf over carving has as much of a colour as of a mirror: all mirror, the boards showed the night sky and were dull tin)
    b.out(b.principled(base=c, metal=b.math('MULTIPLY', goldness, 0.5), rough=b.mixf(goldness, 0.5, 0.36),
                       normal=b.bump(b.math('MULTIPLY', goldness, b.maprange(s[0], 0.35, 0.95, 0.4, 1.0)), 0.6, 0.012)))
    _cache[name] = m
    return m


# ─────────────────────────────────────────────────────────── light sources
def shadow_pass(b, shader_out, tint=(0.92, 0.92, 0.92)):
    """Let shadow rays through (lights sit inside lanterns): Is Shadow Ray -> Transparent."""
    lp = b.n('ShaderNodeLightPath')
    tr = b.n('ShaderNodeBsdfTransparent', Color=tint)
    mx = b.n('ShaderNodeMixShader')
    b.link(lp.outputs['Is Shadow Ray'], mx.inputs[0])
    b.link(shader_out, mx.inputs[1])
    b.link(tr.outputs[0], mx.inputs[2])
    return mx.outputs[0]


def frame_value(b, scale=1.0):
    """A Value node driven by the scene frame (simple expression: no Python needed at render time)."""
    v = b.N.new('ShaderNodeValue')
    fc = v.outputs[0].driver_add('default_value')
    fc.driver.type = 'SCRIPTED'
    fc.driver.expression = f'frame * {scale}'
    return v.outputs[0]


def flicker(b, amount=0.12, speed=0.22):
    """Candle flicker per lantern: 4D noise of the instance position and time."""
    loc = b.n('ShaderNodeObjectInfo').outputs['Location']
    nd = b.N.new('ShaderNodeTexNoise')
    nd.noise_dimensions = '4D'
    nd.inputs['Scale'].default_value = 1.3
    nd.inputs['Detail'].default_value = 1.0
    b.link(loc, nd.inputs['Vector'])
    b.link(frame_value(b, speed), nd.inputs['W'])
    return b.maprange(nd.outputs['Fac'], 0.3, 0.7, 1.0 - amount, 1.0 + amount)


def _through(b, at, flame, tall=1.7):
    """How far (m, in the lantern's own measure) the line of sight through a point of the silk passes from the flame behind
    it.  Thin silk hardly scatters: one sees the candle through it as a soft spot that stays where the flame is, wherever
    one stands, and everything else of the lantern only by the light that the flame throws on it."""
    vt = b.n('ShaderNodeVectorTransform', b.geom('Incoming'), props={'vector_type': 'VECTOR', 'convert_from': 'WORLD', 'convert_to': 'OBJECT'})
    I = b.vmath('NORMALIZE', vt.outputs[0])
    q = b.vmath('SUBTRACT', flame, at)
    t = b.vmath('DOT_PRODUCT', q, I, out=1)
    off = b.vmath('SUBTRACT', q, b.vmath('MULTIPLY', I, b.comb(t, t, t)))
    return b.vmath('LENGTH', b.vmath('MULTIPLY', off, (1.0, 1.0, 1.0 / tall)), out=1)


def _spot(b, d, w):
    return b.math('EXPONENT', b.math('MULTIPLY', b.math('POWER', b.math('DIVIDE', d, w), 2.0), -1.0))


def m_lantern_silk(name, color=(1.0, 0.21, 0.022), strength=3.1):
    """Silk lantern skin lit by one candle standing low inside: the flame itself seen through it, burnt out as a camera
    has it that is set for the dark around; round it the silk glows, and falls off to a deep saturated colour toward the
    caps; the frame's ribs in silhouette; every lantern its own brightness, the odd one guttering."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uv = b.sep(b.coord('UV'))
    ribs = b.math('POWER', b.math('ABSOLUTE', b.math('SINE', b.math('MULTIPLY', uv[0], 37.7))), 14.0)
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    rnd2 = b.attr('lan_rnd', 'INSTANCER', 'Factor')
    k = b.maprange(b.math('ADD', rnd, rnd2), 0, 2, 0.4, 1.4)
    k = b.math('MULTIPLY', k, b.math('ADD', 1.0, b.attr('lan_gain', 'INSTANCER', 'Factor')))
    k = b.math('MULTIPLY', k, b.mixf(b.math('GREATER_THAN', rnd2, 0.965), 1.0, 0.18))       # guttering
    # a lantern carried in the open (a bearer's) burns a smaller candle: 'lan_dim' on its mesh
    k = b.math('MULTIPLY', k, b.math('SUBTRACT', 1.0, b.attr('lan_dim', 'GEOMETRY', 'Factor')))
    # the flame: ~0.65 below the hook in every prototype's frame; a lantern built into a larger
    # mesh (a bearer's pole lantern) carries the flame's offset from there in 'lan_off'
    pos = b.coord('Object')
    obj = b.vmath('SUBTRACT', pos, b.attr('lan_off', 'GEOMETRY', 'Vector'))
    flame = (0.0, 0.0, -0.66)
    d = b.vmath('LENGTH', b.vmath('SUBTRACT', obj, flame), out=1)
    near = b.math('DIVIDE', 0.03, b.math('ADD', b.math('MULTIPLY', d, d), 0.03))          # 0.43 of it at 0.2 m, 0.25 at 0.3, 0.1 at 0.5
    dl = _through(b, obj, flame)
    # the paper itself: cockled where it was pasted wet, its fibres, soot under the top ring
    crease = b.noise(b.vmath('MULTIPLY', pos, (1.0, 1.0, 0.45)), 17.0, 4, 0.62)
    fibre = b.noise(b.vmath('MULTIPLY', pos, (1.0, 1.0, 0.2)), 90.0, 2, 0.6)
    paper = b.math('MULTIPLY', b.maprange(crease, 0.3, 0.7, 0.62, 1.3), b.maprange(fibre, 0.3, 0.7, 0.88, 1.12))
    glow = b.math('ADD', b.math('MULTIPLY', near, 1.0), b.math('MULTIPLY', _spot(b, dl, 0.17), 0.4))
    glow = b.math('MULTIPLY', b.math('MULTIPLY', glow, paper), b.maprange(b.sep(obj)[2], -0.52, -0.24, 1.0, 0.55))
    es = b.math('ADD', b.math('ADD', 0.02, glow), b.math('MULTIPLY', _spot(b, dl, 0.062), 1.75))
    es = b.math('MULTIPLY', b.math('MULTIPLY', es, k), b.maprange(ribs, 0, 1, 1.0, 0.1))
    es = b.math('MULTIPLY', es, strength * 0.85)
    # colour follows heat, as in a flame-lit lantern photographed at night: deep saturated silk
    # where it is dim, orange, then gold as it brightens, white-yellow only over the candle - so a
    # lantern never passes through pink on its way to white
    # (yellow silk too goes through orange where it is dim: dark yellow is olive)
    c_deep = (color[0] * 0.7, color[1] * 0.24, color[2] * 0.08)
    c_dim = (color[0], color[1] * 0.74, color[2] * 0.6)
    c_org = tuple(0.4 * c + 0.6 * f for c, f in zip(color, (1.0, 0.46, 0.04)))
    c_gold = tuple(0.12 * c + 0.88 * f for c, f in zip(color, (1.0, 0.68, 0.12)))
    col = b.mixc(b.maprange(es, 0.04, 0.35, 0.0, 1.0), c_deep, c_dim)
    col = b.mixc(b.maprange(es, 0.4, 0.95, 0.0, 1.0), col, c_org)
    col = b.mixc(b.maprange(es, 0.95, 2.1, 0.0, 1.0), col, c_gold)
    col = b.mixc(b.maprange(es, 2.1, 4.5, 0.0, 1.0), col, (1.0, 0.8, 0.28))
    e = b.n('ShaderNodeEmission')
    b.link(col, e.inputs['Color'])
    b.link(b.math('MULTIPLY', es, flicker(b, 0.14, 0.3)), e.inputs['Strength'])
    # emission only: the point light inside sits a hand's breadth from the silk, so any diffuse or
    # translucent response to it clips the skin to white; the light is for the surroundings
    b.out(shadow_pass(b, e.outputs[0]))
    return m


def m_palace_silk(name):
    """Painted silk of the palace lanterns (tex.lantern_silks: plum, bamboo, hills; UV picks the painting),
    lit from inside by a candle: about half of them pale silk that glows amber, the others dyed red."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c = b.img(T('lan_silks.png'), b.coord('UV'))
    rnd = b.n('ShaderNodeObjectInfo').outputs['Random']
    rnd2 = b.attr('lan_rnd', 'INSTANCER', 'Factor')
    gain = b.attr('lan_gain', 'INSTANCER', 'Factor')
    k = b.math('MULTIPLY', b.maprange(b.math('ADD', rnd, rnd2), 0, 2, 0.5, 1.35), b.math('ADD', 1.0, gain))
    k = b.math('MULTIPLY', k, b.mixf(b.math('GREATER_THAN', rnd2, 0.965), 1.0, 0.18))
    flame = (0.0, 0.0, -0.79)
    d = b.vmath('LENGTH', b.vmath('MULTIPLY', b.vmath('SUBTRACT', b.coord('Object'), flame), (1.0, 1.0, 0.85)), out=1)
    near = b.math('DIVIDE', 0.034, b.math('ADD', b.math('MULTIPLY', d, d), 0.034))
    dl = _through(b, b.coord('Object'), flame, 1.9)
    red = b.math('LESS_THAN', b.math('FRACT', b.math('ADD', b.math('MULTIPLY', rnd2, 7.31), b.math('MULTIPLY', rnd, 3.17))), 0.55)
    red = b.math('MULTIPLY', red, b.math('SUBTRACT', 1.0, b.attr('lan_pale', 'INSTANCER', 'Factor')))
    # the light of the flame on the silk, falling off toward the head of the lantern; the silk itself is never quite even
    weave = b.maprange(b.noise(b.vmath('MULTIPLY', b.coord('Object'), (1.0, 1.0, 0.4)), 11.0, 4, 0.6), 0.3, 0.7, 0.74, 1.22)
    glow = b.math('ADD', b.math('MULTIPLY', b.math('POWER', near, 1.25), 1.75), b.math('MULTIPLY', _spot(b, dl, 0.19), 0.42))
    es = b.math('MULTIPLY', b.math('MULTIPLY', b.math('ADD', 0.06, b.math('MULTIPLY', glow, weave)), k), b.mixf(red, 1.0, 0.72))
    # held under what the film can take (0.8, then a knee toward 1.4), or red silk turns salmon pink
    knee = b.math('ADD', 0.8, b.math('MULTIPLY', 0.6, b.math('SUBTRACT', 1.0, b.math('EXPONENT', b.math('MULTIPLY', b.math('SUBTRACT', es, 0.8), -1.6)))))
    es = b.mixf(b.math('GREATER_THAN', es, 0.8), es, knee)
    # and the flame itself through it: not its shape, a hot place on the silk
    es = b.math('ADD', es, b.math('MULTIPLY', b.math('MULTIPLY', _spot(b, dl, 0.088), 2.4), b.math('MINIMUM', k, 1.3)))
    # as each silk passes it on: deep toward the frame, orange, gold (an orange made bright turns to pink), white-yellow over the candle
    amber = b.mixc(b.maprange(es, 0.12, 0.6, 0.0, 1.0), (0.9, 0.2, 0.012), (1.0, 0.42, 0.04))
    dyed = b.mixc(b.maprange(es, 0.1, 0.55, 0.0, 1.0), (0.6, 0.02, 0.003), (1.0, 0.17, 0.01))
    dyed = b.mixc(b.maprange(es, 0.55, 1.2, 0.0, 1.0), dyed, (1.0, 0.48, 0.05))
    col = b.mixc(b.maprange(es, 0.6, 1.4, 0.0, 1.0), b.mixc(red, amber, dyed), b.mixc(red, (1.0, 0.66, 0.12), (1.0, 0.52, 0.05)))
    col = b.mixc(b.maprange(es, 1.5, 4.0, 0.0, 1.0), col, (1.0, 0.8, 0.28))
    col = b.mixc(1.0, col, b.mixc(b.maprange(es, 1.5, 3.5, 0.0, 0.8), c, (1.0, 1.0, 1.0)), 'MULTIPLY')
    e = b.n('ShaderNodeEmission')
    b.link(col, e.inputs['Color'])
    b.link(b.math('MULTIPLY', es, flicker(b, 0.14, 0.3)), e.inputs['Strength'])
    b.out(shadow_pass(b, e.outputs[0]))
    return m


def m_lantern_wood(name):
    """Rosewood frame of the palace lanterns: near black, rubbed to a dull shine."""
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.coord('Object'), 40.0, 3, 0.6)
    p = b.principled(base=b.mixc(n, (0.03, 0.008, 0.005), (0.07, 0.02, 0.012)), rough=0.35, coat=0.3)
    b.out(shadow_pass(b, p.outputs[0], (1, 1, 1)))
    return m


def m_lantern_yellow(name):
    return m_lantern_silk(name, (1.0, 0.45, 0.085), 2.6)


def m_lantern_white(name):
    return m_lantern_silk(name, (1.0, 0.7, 0.38), 1.9)


def m_lantern_green(name):
    return m_lantern_silk(name, (0.35, 1.0, 0.45), 2.1)


def m_gate_silk(name):
    """Painted silk stretched over the lantern boxes of the festival archway, lit from behind by a candle
    or two standing on the floor of each box: brightest low down over the flame, falling away to the
    frame, no two boxes alike.  Mesh: UV = tex.arch_silks_texture (5 panels x 4 bands), corner colour
    r, g = panel randoms, b = how much this one is dimmed (the lantern mountain's, that have footlights before them)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    uvv = b.coord('UV')
    uv = b.sep(uvv)
    c = b.img(T('arch_silks.png'), uvv)
    col = b.sep(b.attr('Col'))
    rnd, rn2, dim = col[0], col[1], b.math('SUBTRACT', 1.0, col[2])
    px = b.math('FRACT', b.math('MULTIPLY', uv[0], 5.0))
    py = b.math('FRACT', b.math('MULTIPLY', uv[1], 4.0))
    dy = b.math('DIVIDE', b.math('SUBTRACT', py, 0.27), b.mixf(b.math('GREATER_THAN', py, 0.27), 0.26, 0.6))   # flames reach upward
    x1 = b.maprange(rn2, 0.0, 1.0, 0.3, 0.62)
    hot = None
    for x0, a in ((x1, 1.0), (b.math('ADD', x1, 0.32), b.math('GREATER_THAN', rn2, 0.45))):                   # one candle, or two close together
        dx = b.math('DIVIDE', b.math('SUBTRACT', px, x0), 0.3)
        g = b.math('EXPONENT', b.math('MULTIPLY', b.math('ADD', b.math('MULTIPLY', dx, dx), b.math('MULTIPLY', dy, dy)), -1.0))
        g = b.math('MULTIPLY', g, a)
        hot = g if hot is None else b.math('ADD', hot, b.math('MULTIPLY', g, 0.6))
    lamp = b.math('MULTIPLY', b.maprange(b.math('MULTIPLY', rnd, rnd), 0.0, 1.0, 0.5, 1.25), b.mixf(b.math('GREATER_THAN', rnd, 0.94), 1.0, 0.1))   # the odd box burnt out
    ed = b.math('MINIMUM', b.math('MINIMUM', px, b.math('SUBTRACT', 1.0, px)), b.math('MINIMUM', py, b.math('SUBTRACT', 1.0, py)))
    # (dark at the frame, burning in the middle: with a tenth of the glow all over and as much light on it from the lanterns before it, it was a printed card)
    far = b.math('SUBTRACT', 1.0, b.maprange(col[2], 0.3, 0.55, 0.0, 1.0))
    glow = b.math('MULTIPLY', b.math('ADD', b.mixf(far, 0.13, 0.055), b.math('MULTIPLY', hot, b.mixf(far, 1.0, 1.9))), b.maprange(ed, 0.0, 0.14, 0.3, 1.0))
    glow = b.math('MULTIPLY', b.math('MULTIPLY', b.math('MULTIPLY', glow, lamp), b.maprange(col[2], 0.55, 0.95, 1.0, 0.1)), flicker(b, 0.08, 0.15))      # (dimmed, its lamps burn low too)
    warm = b.mixc(1.0, c, b.mixc(b.math('MINIMUM', hot, 1.0), (1.0, 0.4, 0.12), (1.0, 0.68, 0.34)), 'MULTIPLY')
    warm = b.mixc(far, warm, b.mixc(1.0, warm, b.vmath('MULTIPLY', c, (1.25, 1.25, 1.25)), 'MULTIPLY'))              # (what is painted on it stands dark in the light)
    body = b.math('MULTIPLY', dim, b.mixf(far, 0.55, 0.035))
    b.out(b.principled(base=b.mixc(1.0, c, b.comb(body, body, body), 'MULTIPLY'), rough=0.7, spec=b.mixf(far, 0.5, 0.06), sheen=b.mixf(far, 0.2, 0.0), emit=warm, emit_s=b.math('MULTIPLY', glow, b.math('MULTIPLY', dim, GATE_GLOW[0]))))
    return m


GATE_GLOW = [1.15]


def m_lantern_panel(name):
    """宫灯 painted silk panels (image)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    c = b.img(T('lan_fu.png'), b.coord('UV'))
    e = b.n('ShaderNodeEmission')
    b.link(c, e.inputs['Color'])
    e.inputs['Strength'].default_value = 3.4
    b.out(shadow_pass(b, e.outputs[0]))
    return m


def m_candle(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(shadow_pass(b, b.n('ShaderNodeEmission', Color=(1.0, 0.55, 0.2), Strength=40.0).outputs[0], (1, 1, 1)))
    return m


def m_window_warm(name):
    """Generic lit paper window for distant/simple buildings."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 0.25, 2, 0.5)
    glow = b.attr('glow', 'OBJECT', 'Factor')
    s = b.math('MULTIPLY', b.maprange(n, 0.3, 0.7, 0.3, 1.4), b.math('MULTIPLY', glow, 4.0))
    e = b.n('ShaderNodeEmission', Color=(1.0, 0.55, 0.24))
    b.link(s, e.inputs['Strength'])
    b.out(e)
    return m


# ─────────────────────────────────────────────────────────── nature
def m_eave_ice(name):
    """The fringe of icicles under the eaves: clear ice clouded in layers, catching the moon and the lanterns as thin glints."""
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.geom('Position'), 30.0, 3, 0.6)
    b.out(b.principled(base=(0.86, 0.92, 0.98), rough=b.maprange(n, 0.2, 0.8, 0.03, 0.16), trans=0.85, normal=b.bump(n, 0.25, 0.004), IOR=1.31))
    return m


def m_icicle(name):
    """Icicles: clear ice, glossy, a little milky at the root where it froze in layers."""
    m = new_mat(name)
    b = NB(m.node_tree)
    z = b.sep(b.coord('Object'))[2]
    milk = b.maprange(z, -0.25, 0.0, 0.0, 0.6)
    col = b.mixc(milk, (0.78, 0.86, 0.95), (0.85, 0.88, 0.92))
    b.out(b.principled(base=col, rough=b.mixf(milk, 0.06, 0.35), trans=b.mixf(milk, 0.92, 0.4), IOR=1.31))
    return m


def m_ice(name):
    """Frozen moat / river under tonight's calm snowfall: an even, unbroken white layer over the
    ice, swelling faintly over the pressure ridges beneath, thinner and greyer in a few broad
    patches where the ice is smooth and the snow slid or never settled."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'DISTANCE_TO_EDGE'
    # (bent and broken by noise: left straight, the plates' edges read from the hill as lines ruled on the snow)
    bent = b.vmath('ADD', pos, b.vmath('MULTIPLY', b.vmath('SUBTRACT', b.noise(pos, 0.11, 3, 0.6, out='Color'), (0.5, 0.5, 0.5)), (16.0, 16.0, 0.0)))
    b.set(vor.inputs['Vector'], bent)
    vor.inputs['Scale'].default_value = 0.06
    ridge = b.math('MULTIPLY', b.maprange(vor.outputs['Distance'], 0.0, 0.07, 1, 0, 'SMOOTHSTEP'), b.maprange(b.noise(pos, 0.05, 2, 0.5), 0.45, 0.65, 0.0, 0.7))
    big = b.noise(pos, 0.03, 3, 0.5)
    fine = b.noise(pos, 1.7, 3, 0.55)
    k = b.math('MULTIPLY', b.maprange(big, 0.3, 0.7, 0.88, 1.0), b.maprange(fine, 0.2, 0.8, 0.94, 1.0))
    col = b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY')
    thin = b.maprange(b.noise(pos, 0.012, 2, 0.5), 0.66, 0.78, 0.0, 0.5)
    col = b.mixc(thin, col, (0.3, 0.33, 0.37))
    # the wind runs down the moat: snow combed into long drifts, scoured to the black ice between them
    s = b.sep(pos)
    ns_ = b.math('GREATER_THAN', b.math('ABSOLUTE', s[0]), 380.0)          # east / west moats run north-south
    along = b.mixf(ns_, s[0], s[1])
    across = b.mixf(ns_, s[1], s[0])
    # (dry powder does not lie on smooth ice: most of it is bare, black-green and glassy, and what it has lost is heaped along the
    # foot of either bank, more under the north-west wind's side, and runs out from there in tongues)
    ax_, ay_ = b.math('ABSOLUTE', s[0]), b.math('ABSOLUTE', s[1])
    moat = b.math('MAXIMUM', ns_, b.math('MULTIPLY', b.math('GREATER_THAN', ay_, 495.0), b.math('LESS_THAN', ay_, 560.0)))
    off = b.math('SUBTRACT', b.math('ABSOLUTE', b.mixf(ns_, b.math('SUBTRACT', ay_, 526.5), b.math('SUBTRACT', ax_, 422.5))), 0.0)
    e = b.math('SUBTRACT', 26.0, off)                                      # metres from the nearer bank
    lee = b.math('MULTIPLY', moat, b.math('ADD', b.maprange(e, 0.0, 6.0, 0.36, 0.05, 'SMOOTHSTEP'), b.maprange(e, 3.0, 14.0, 0.05, -0.05)))
    wind = b.noise(b.comb(b.math('MULTIPLY', along, 0.011), b.math('MULTIPLY', across, 0.045), 0.0), 1.0, 5, 0.6)
    tongue = b.noise(b.comb(b.math('MULTIPLY', along, 0.05), b.math('MULTIPLY', across, 0.21), 3.0), 1.0, 4, 0.6)
    v = b.math('SUBTRACT', b.math('ADD', wind, b.math('MULTIPLY', b.math('SUBTRACT', tongue, 0.5), 0.3)), lee)
    bare = b.maprange(v, 0.395, 0.43, 0.0, 0.97, 'SMOOTHSTEP')
    film = b.maprange(v, 0.43, 0.51, 0.45, 0.0)                             # a grey film of frost and blown grains toward the edges
    frost = b.maprange(b.noise(b.comb(b.math('MULTIPLY', along, 0.35), b.math('MULTIPLY', across, 1.6), 0.0), 1.0, 4, 0.65), 0.52, 0.75, 0.0, 0.32)
    ice = b.mixc(fine, (0.012, 0.022, 0.028), (0.026, 0.04, 0.048))
    ice = b.mixc(b.math('MAXIMUM', film, frost), ice, (0.15, 0.175, 0.2))
    crk = b.math('MULTIPLY', b.maprange(vor.outputs['Distance'], 0.0, 0.008, 0.6, 0.0), bare)          # pressure cracks, white in black ice
    ice = b.mixc(crk, ice, (0.3, 0.33, 0.36))
    col = b.mixc(bare, col, ice)
    h = b.math('ADD', b.math('MULTIPLY', ridge, 0.5), b.math('MULTIPLY', b.noise(pos, 0.3, 2, 0.5), 0.6))
    h = b.math('ADD', h, b.math('MULTIPLY', b.math('SUBTRACT', 1.0, bare), 0.9))
    b.out(b.principled(base=col, rough=b.mixf(bare, b.mixf(thin, 0.88, 0.45), b.maprange(b.math('MAXIMUM', film, frost), 0.0, 0.5, 0.06, 0.3)), spec=b.mixf(bare, 0.4, 0.6),
                       normal=b.bump(h, 0.4, 0.12)))
    return m


def m_stream_stone(name):
    """The banks of the 金水河 within the walls, darker than the snow and the marble above them: the cut must read from afar - but as a wall of dressed
    stone (as dark as the moat's, with a dash of snow on every course, the far bank was open water with the moon glinting on it)."""
    return m_bank_stone(name, foot=1.75, pale=2.8, lodged=0.2)


def m_stream_ice(name):
    """Ice of the 金水河: swept black by the wind down the middle, tonight's snow drifted against both banks, deeper under the
    northern one, and lying across it here and there in tongues.  UV: metres along the stream; -1..1 across it."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    uv = b.sep(b.coord('UV'))
    slow = b.noise(b.comb(b.math('MULTIPLY', uv[0], 0.045), b.math('MULTIPLY', uv[1], 0.35), 0.0), 1.0, 4, 0.6)
    fine = b.noise(b.comb(b.math('MULTIPLY', uv[0], 0.42), b.math('MULTIPLY', uv[1], 2.6), 4.0), 1.0, 4, 0.62)
    # how far in from either bank the drift reaches (in half-widths), and the ice left between
    # (long smooth-edged windows in the snow: small and ragged, from the air they were the leaves of a hedge)
    # (and more snow than ice: bare from bank to bank, and as dark as that, it was a river running open)
    e = b.math('SUBTRACT', b.math('SUBTRACT', 0.44, b.math('ABSOLUTE', b.math('ADD', uv[1], 0.13))),
               b.math('ADD', b.math('MULTIPLY', b.math('SUBTRACT', slow, 0.42), 2.5), b.math('MULTIPLY', b.math('SUBTRACT', fine, 0.5), 0.12)))
    bare = b.maprange(e, 0.0, 0.12, 0.0, 1.0, 'SMOOTHSTEP')
    film = b.math('MAXIMUM', b.maprange(e, 0.05, 0.32, 0.55, 0.0), b.maprange(fine, 0.56, 0.8, 0.0, 0.4))
    crk = b.N.new('ShaderNodeTexVoronoi')
    crk.feature = 'DISTANCE_TO_EDGE'
    b.set(crk.inputs['Vector'], b.vmath('ADD', pos, b.vmath('MULTIPLY', b.noise(pos, 0.3, 3, 0.6, out='Color'), (3.0, 3.0, 0.0))))
    crk.inputs['Scale'].default_value = 0.16
    ice = b.mixc(fine, (0.05, 0.068, 0.08), (0.1, 0.125, 0.14))                 # (full of air, as ice is that froze over running water)
    ice = b.mixc(film, ice, (0.27, 0.295, 0.32))
    ice = b.mixc(b.maprange(crk.outputs['Distance'], 0.0, 0.012, 0.55, 0.0), ice, (0.3, 0.33, 0.36))
    k = b.maprange(b.noise(pos, 1.3, 4, 0.6), 0.25, 0.75, 0.88, 1.0)
    c = b.mixc(bare, b.mixc(1.0, SNOW['col'], b.comb(k, k, k), 'MULTIPLY'), ice)
    lie = b.math('MULTIPLY', b.math('SUBTRACT', 1.0, bare), b.math('ADD', 0.12, b.math('MULTIPLY', b.math('SUBTRACT', slow, 0.5), 0.3)))
    b.out(b.principled(base=c, rough=b.mixf(bare, 0.7, b.maprange(film, 0.0, 0.5, 0.16, 0.42)), spec=b.mixf(bare, 0.4, 0.5), normal=b.bump(lie, 0.8, 1.0)))
    return m


def m_water(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(b.vmath('MULTIPLY', pos, (1, 3, 1)), 1.5, 4, 0.5)
    b.out(b.principled(base=(0.01, 0.012, 0.012), rough=0.03, normal=b.bump(n, 0.08, 0.02)))
    return m


def m_foliage(name, c1=(0.014, 0.05, 0.032), c2=(0.034, 0.08, 0.046)):
    """Conifer needles. Per-corner 'Col' from the tuft builder: R = snow exposure of the tuft,
    G = its tone, B = radial position (0 at the tuft's heart, 1 at the needle tips)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    a = b.sep(b.attr('Col'))
    n = b.noise(pos, 6, 5, 0.7)
    col = b.mixc(b.math('ADD', b.math('MULTIPLY', n, 0.45), b.math('MULTIPLY', a[1], 0.55)), c1, c2)
    # the heart of each tuft sits in its own shade; the tips catch the light
    v = b.maprange(a[2], 0.0, 0.85, 0.42, 1.0)
    col = b.mixc(1.0, col, b.comb(v, v, v), 'MULTIPLY')
    nrm = b.bump(b.noise(b.vmath('MULTIPLY', pos, (9, 9, 3)), 14, 3, 0.7), 0.7, 0.03)
    # snow lodged in the heart of exposed tufts; the needles themselves come through it dark (white to its tips a tuft is a
    # white leaf as long as a hand)
    ex = b.math('MULTIPLY', a[0], b.maprange(b.math('ADD', a[2], b.math('MULTIPLY', b.math('SUBTRACT', a[1], 0.5), 0.2)), 0.26, 0.6, 1.0, 0.0))
    col, rough, sm = _fresh(b, col, 0.75, up=(0.4, 0.75), holes=0.22, scale=3.0, sheltered=False, extra=ex)
    surf = b.principled(base=col, rough=rough, sheen=0.3, normal=nrm)
    # a little light through the needles from lanterns behind (none through the snow)
    tr = b.n('ShaderNodeBsdfTranslucent')
    b.link(b.mixc(1.0, col, (0.6, 0.9, 0.5), 'MULTIPLY'), tr.inputs['Color'])
    mx = b.n('ShaderNodeMixShader')
    b.link(b.math('MULTIPLY', b.math('SUBTRACT', 1.0, sm if sm is not None else 0.0), 0.22), mx.inputs[0])
    b.link(surf.outputs[0], mx.inputs[1])
    b.link(tr.outputs[0], mx.inputs[2])
    b.out(mx)
    return m


def m_pine(name):
    return m_foliage(name, (0.016, 0.046, 0.026), (0.04, 0.075, 0.038))


def m_bark(name):
    """Dark winter bark; tonight's calm fall lodged along the top of every branch and fork, so a
    bare tree reads as a snowy winter tree and not a dead one."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    # (long strips of it, half lifting, with dark furrows between, that run together and part again as they climb)
    n = b.noise(b.vmath('MULTIPLY', pos, (4, 4, 0.6)), 4, 5, 0.7)
    s = b.sep(pos)
    s = [b.math('ADD', q, b.math('MULTIPLY', b.math('SUBTRACT', b.noise(b.vmath('ADD', pos, (k, k, 0.0)), 1.6, 2, 0.5), 0.5), 0.3)) for q, k in ((s[0], 0.0), (s[1], 17.0))] + [s[2]]
    v = b.N.new('ShaderNodeTexVoronoi')
    v.feature = 'DISTANCE_TO_EDGE'
    b.set(v.inputs['Vector'], b.comb(s[0], s[1], b.math('MULTIPLY', s[2], 0.034)))
    v.inputs['Scale'].default_value = 18.0
    strip = b.maprange(v.outputs['Distance'], 0.02, 0.22, 0.0, 1.0, 'SMOOTHSTEP')
    wood = b.mixc(b.math('MULTIPLY', strip, b.maprange(n, 0.25, 0.75, 0.35, 1.0)), (0.02, 0.016, 0.013), (0.115, 0.094, 0.074))
    col, rough, sm = _snow(b, wood, 0.9, cover=1.0, up=(0.25, 0.6), scale=1.4, edge=0.1)
    b.out(b.principled(base=col, rough=rough, normal=b.bump(b.math('ADD', strip, b.math('MULTIPLY', n, 0.5)), 0.8, 0.03)))
    return m


def m_ground(name):
    """Packed earth / old brick outside the courts, lightly frosted."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 0.08, 6, 0.65)
    n2 = b.noise(pos, 1.5, 4, 0.6)
    col = b.mixc(n, (0.07, 0.06, 0.05), (0.11, 0.095, 0.08))
    col2, rough, sm = _fresh(b, col, 0.92, up=(0.6, 0.85), holes=0.03, scale=0.02, trample=True)
    # trampled and thawing toward the outer plain; beyond ~3 km the fields are dark under the haze
    far = b.maprange(b.vmath('LENGTH', b.geom('Position'), out=1), 1800.0, 3200.0, 1.0, 0.0)
    col = b.mixc(far, col, b.mixc(0.35, col2, (0.36, 0.37, 0.39)))
    b.out(b.principled(base=col, rough=rough, normal=_snow_normal(b, sm, b.bump(n2, 0.3, 0.02), trample=True)))
    return m


def m_rock(name):
    """Taihu rock / hill stone: pitted grey limestone, streaked dark where the wet runs, the night's snow
    on every ledge."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 3, 6, 0.7, 0.5)
    v = b.noise(b.vmath('MULTIPLY', pos, (1.6, 1.6, 0.25)), 1.0, 4, 0.6)
    pit = b.maprange(b.noise(pos, 1.7, 3, 0.55), 0.36, 0.48, 0.42, 1.0)
    c = b.mixc(b.math('ADD', b.math('MULTIPLY', n, 0.6), b.math('MULTIPLY', v, 0.4)), (0.1, 0.1, 0.094), (0.31, 0.305, 0.285))     # (darker, from the hill behind it was a heap of coal)
    c = b.mixc(1.0, c, b.comb(pit, pit, pit), 'MULTIPLY')
    c, rough, _ = _fresh(b, c, 0.8, up=(0.28, 0.6), holes=0.06, scale=0.8, sheltered=False)
    b.out(b.principled(base=c, rough=rough, normal=b.bump(b.math('MULTIPLY', n, pit), 0.9, 0.08)))
    return m


def m_lake_stone(name):
    """A pierced stone from the lake: pale grey limestone, water-stained, near black in its hollows ('Col' R = how deep one is in them)."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    hollow = b.sep(b.attr('Col'))[0]
    n = b.noise(pos, 6.0, 6, 0.7, 0.6)
    v = b.noise(b.vmath('MULTIPLY', pos, (5.0, 5.0, 0.8)), 1.0, 5, 0.65)
    # (yellower than it is, or the moon makes it blue; and near black wherever the water has got in)
    c = b.mixc(b.maprange(b.math('ADD', b.math('MULTIPLY', n, 0.5), b.math('MULTIPLY', v, 0.5)), 0.34, 0.66, 0.0, 1.0), (0.065, 0.057, 0.04), (0.31, 0.278, 0.2))
    c = b.mixc(b.maprange(hollow, 0.52, 0.85, 0.0, 0.9), c, (0.02, 0.018, 0.013))
    c = b.mixc(b.maprange(hollow, 0.5, 0.3, 0.0, 0.7), c, (0.46, 0.42, 0.32))
    c, rough, _ = _fresh(b, c, 0.72, up=(0.72, 0.93), holes=0.2, scale=2.5, sheltered=False)
    b.out(b.principled(base=c, rough=rough, normal=b.bump(b.math('ADD', b.math('MULTIPLY', n, 0.7), b.math('MULTIPLY', v, 0.3)), 0.7, 0.02)))
    return m


def m_crag_stone(name):
    """The same stone piled as high as a house and seen from a hill: its stains and hollows metres long.  Darker and browner than by day:
    as light and as grey as it is, it took the moon's blue like the snow on it, and the crag was a heap of ice."""
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.coord('Object')
    hollow = b.sep(b.attr('Col'))[0]
    n = b.noise(pos, 1.6, 6, 0.7, 0.6)
    v = b.noise(b.vmath('MULTIPLY', pos, (1.1, 1.1, 0.16)), 1.0, 5, 0.68)
    c = b.mixc(b.maprange(b.math('ADD', b.math('MULTIPLY', n, 0.45), b.math('MULTIPLY', v, 0.55)), 0.32, 0.68, 0.0, 1.0), (0.05, 0.045, 0.031), (0.215, 0.195, 0.14))
    c = b.mixc(b.maprange(hollow, 0.5, 0.8, 0.0, 0.9), c, (0.014, 0.0125, 0.009))
    c, rough, _ = _fresh(b, c, 0.8, up=(0.6, 0.9), holes=0.12, scale=0.9, sheltered=False)
    b.out(b.principled(base=c, rough=rough, normal=b.bump(b.math('ADD', b.math('MULTIPLY', n, 0.6), b.math('MULTIPLY', v, 0.4)), 0.8, 0.09)))
    return m


def m_house_wall(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    pos = b.geom('Position')
    n = b.noise(pos, 0.5, 4, 0.6)
    b.out(b.principled(base=b.mixc(n, (0.09, 0.09, 0.095), (0.13, 0.13, 0.13)), rough=0.85))
    return m


def m_wood_dark(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    n = b.noise(b.coord('Object'), 2.0, 4, 0.6)
    b.out(b.principled(base=b.mixc(n, (0.10, 0.025, 0.018), (0.06, 0.018, 0.014)), rough=0.6))
    return m


def m_blind(name):
    """A blind of split bamboo let down between two columns: fine rods lying one on another, five tapes that hold them, a border of dark blue cloth.
    UV = (metres across, metres up from its lower edge); Col.r, g = its width and height, in tens of metres."""
    m = new_mat(name)
    b = NB(m.node_tree)
    u, v, _ = b.sep(b.coord('UV'))
    s = b.sep(b.attr('Col'))
    w, h = b.math('MULTIPLY', s[0], 10.0), b.math('MULTIPLY', s[1], 10.0)
    lt = lambda p, q: b.math('LESS_THAN', p, q)
    rod = b.math('FLOOR', b.math('DIVIDE', v, 0.011))
    k = b.math('MULTIPLY', b.maprange(b.white(b.comb(rod, 1.0, 0.0)), 0.0, 1.0, 0.7, 1.25), b.maprange(b.noise(b.comb(b.math('MULTIPLY', u, 0.8), b.math('MULTIPLY', v, 2.5), 0.0), 1.0, 4, 0.65), 0.3, 0.7, 0.7, 1.2))
    c = b.mixc(1.0, (0.088, 0.05, 0.026), b.comb(k, k, k), 'MULTIPLY')
    t = b.math('FRACT', b.math('ADD', b.math('MULTIPLY', b.math('DIVIDE', u, w), 5.0), 0.5))
    tape = lt(b.math('ABSOLUTE', b.math('SUBTRACT', t, 0.5)), b.math('DIVIDE', 0.16, w))
    edge = b.math('MINIMUM', b.math('MINIMUM', u, b.math('SUBTRACT', w, u)), b.math('MINIMUM', v, b.math('SUBTRACT', h, v)))
    c = b.mixc(b.math('MAXIMUM', tape, lt(edge, 0.17)), c, (0.008, 0.017, 0.045))
    b.out(b.principled(base=c, rough=0.75, spec=0.25, normal=b.bump(b.math('FRACT', b.math('DIVIDE', v, 0.011)), 0.4, 0.004)))
    return m


def m_lantern_cap(name):
    """Lantern caps and frames: carved wood in red lacquer picked out in gilt; open-topped in reality
    (candle vent) -> let shadow rays through."""
    m = new_mat(name)
    b = NB(m.node_tree)
    obj = b.coord('Object')
    n = b.noise(obj, 8, 4, 0.6)
    # gilt lines along the arrises (where a bevelled normal leaves the face), lacquer between
    bev = b.n('ShaderNodeBevel', props={'samples': 4}, Radius=0.008)
    gilt = b.maprange(b.vmath('DOT_PRODUCT', bev.outputs[0], b.geom('True Normal'), out=1), 0.9, 0.985, 1.0, 0.0)
    col = b.mixc(gilt, b.mixc(n, (0.2, 0.03, 0.018), (0.28, 0.05, 0.025)), (0.8, 0.55, 0.2))
    g = b.principled(base=col, metal=b.math('MULTIPLY', gilt, 0.9), rough=b.mixf(gilt, 0.5, 0.3), coat=0.15, coat_rough=0.3)
    b.out(shadow_pass(b, g.outputs[0], (1, 1, 1)))
    return m


def m_lantern_tassel(name):
    """Red silk cords and tassels (流苏), a soft sheen, a little light through the threads."""
    m = new_mat(name)
    b = NB(m.node_tree)
    # dark against the glow: the lantern's base plate shades them from its own flame, so they
    # are drawn unlit - a faint deep-red sheen at the silhouette, no response to the light
    # sitting a hand's breadth above them (that clipped them to glowing pink streaks)
    n = b.noise(b.coord('Object'), 30, 2, 0.5)
    col = b.mixc(n, (0.5, 0.022, 0.012), (0.62, 0.045, 0.02))
    lw = b.n('ShaderNodeLayerWeight', Blend=0.4)
    e = b.n('ShaderNodeEmission')
    b.link(col, e.inputs['Color'])
    b.link(b.math('MULTIPLY', b.maprange(lw.outputs['Facing'], 0.0, 1.0, 0.07, 0.2), b.maprange(n, 0.3, 0.7, 0.75, 1.2)), e.inputs['Strength'])
    b.out(e)
    return m


def m_moon(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    c = b.img(T('moon.png'), b.coord('UV'), ext='CLIP')
    a = b.img(T('moon.png'), b.coord('UV'), ext='CLIP', out='Alpha')
    e = b.n('ShaderNodeEmission', Strength=60.0)
    b.link(b.mixc(1.0, c, (1.0, 0.97, 0.9), 'MULTIPLY'), e.inputs['Color'])
    tr = b.n('ShaderNodeBsdfTransparent')
    mx = b.n('ShaderNodeMixShader')
    b.link(a, mx.inputs[0])
    b.link(tr.outputs[0], mx.inputs[1])
    b.link(e.outputs[0], mx.inputs[2])
    b.out(mx)
    m.blend_method = 'HASHED' if hasattr(m, 'blend_method') else None
    return m


def m_black(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.01, 0.01, 0.01), rough=0.9))
    return m


def m_far_hills(name):
    """The Western Hills on the horizon.  Their haze is their own (env.haze_outputs()): the foot of the range is lost in the air over
    the plain, its crest stands out, less so the farther off it is."""
    m = new_mat(name)
    b = NB(m.node_tree)
    p = b.geom('Position')
    # (its folds are modelled, site.distant_hills(): the moon draws them.  Over them only broad patches of scrub and of deeper snow, in the coordinates
    # of someone who looks at it from the city, along the range and up its slope)
    x, y, z = b.sep(p)
    along = b.math('MULTIPLY', b.math('ARCTAN2', x, y), 25000.0)
    scrub = b.noise(b.comb(b.math('MULTIPLY', along, 0.00042), b.math('MULTIPLY', z, 0.0021), 0.0), 1.0, 4, 0.55, dist=0.5)
    b.out(b.principled(base=b.mixc(b.maprange(scrub, 0.36, 0.64, 0.0, 1.0), (0.12, 0.138, 0.175), (0.235, 0.265, 0.32)), rough=1.0, spec=0.0))
    d = b.math('SQRT', b.math('ADD', b.math('MULTIPLY', x, x), b.math('MULTIPLY', y, y)))
    k = b.math('MULTIPLY', b.maprange(b.math('DIVIDE', z, d), 0.0, 0.021, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(d, 15000.0, 70000.0, 0.5, 0.22))
    q = b.math('SUBTRACT', 1.0, k)
    q.node.name = 'haze_own'
    return m


def m_cloth_dark(name):
    m = new_mat(name)
    b = NB(m.node_tree)
    b.out(b.principled(base=(0.04, 0.02, 0.02), rough=0.9, sheen=0.5))
    return m
