"""Night environment: sky with stars, full moon (light + disc), render settings
and compositor (aerial fog from mist, bloom, grade, vignette)."""
import math
import numpy as np
import bpy
from mathutils import Vector
from .mats import NB, mat, T, new_mat
from .core import coll

# 崇祯十七年正月十五 (22 Feb 1644), early evening in Beijing: the full moon a couple of hours
# above the eastern horizon (az ~100-120, el ~25-40 between 19:30 and 21:00); set a little
# south of its true bearing so it rakes across the south-facing fronts
# the full moon of 元宵 two or three hours after dusk: it rose a little north of east (opposite a
# February sun that set south of west) and now stands low in the east, so it lights both slopes
# of every east-west roof and lays long, hard shadows westward across the courts
# (set round to the east-south-east: a raking key across every south front, with long shadows
# running back to the north-west, where due east left the facades to flat sky fill)
MOON_AZ = 125.0   # degrees from north, clockwise
MOON_EL = 25.0


def moon_dir(az=MOON_AZ, el=MOON_EL):
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


SHEETS = 64             # so many see-through sheets a line of sight may cross


def light_sampling(w):
    """The sky is a smooth dome: the rays that leave a surface at random find its light well enough, and every sample not spent on
    it goes to the lamps (nor has a map of it to be made afresh for each frame).  And how deep a line of sight goes: each smoke has a
    front and a back, and low over the town a dozen of them stand behind one another; where the count ran out the ray came back
    black, a dark splinter on the horizon."""
    try:
        w.cycles.sampling_method = 'NONE'
        for sc in bpy.data.scenes:
            sc.cycles.transparent_max_bounces = SHEETS
    except Exception:
        pass


MOON_WEIGHT = 800.0


def weigh_moon(L, k=MOON_WEIGHT):
    """Cycles shares its light samples out between the moon and all the lamps of the city together, and in a scene kilometres
    wide it took the lamps for next to nothing: beside a lantern one sample in seventy went to the lantern, each of them so
    strong that the clamp cut it down, and the pool of light was lost.  So the moon is made to look k times weaker than it is
    to that reckoning, which goes by the strength of the emission and cannot see through a colour that is worked out."""
    try:
        L.use_nodes = True
    except Exception:
        pass
    nt = L.node_tree
    nt.nodes.clear()
    out, em, lp, m = (nt.nodes.new(t) for t in ('ShaderNodeOutputLight', 'ShaderNodeEmission', 'ShaderNodeLightPath', 'ShaderNodeMath'))
    m.operation = 'MULTIPLY_ADD'                            # (always k; written so that it is not folded into a constant)
    m.inputs[1].default_value, m.inputs[2].default_value = 1e-5, k
    em.inputs['Strength'].default_value = 1.0 / k
    nt.links.new(lp.outputs['Is Camera Ray'], m.inputs[0])
    nt.links.new(m.outputs[0], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs[0])


DAWN_AZ = 97.0                            # where the sun stands under the horizon of Beijing about 6 in the morning, 23 February
# first light an hour before sunrise, by the sine of the height above the horizon: rose on the horizon itself, where the far city
# fades into it, apricot half a degree up, then straw, a pale grey-green, and the blue of the night again three fingers higher
# (added to the moonlit haze.  Every colour in it has its share of blue: a dim orange without any, laid over the night, is brown smog)
DAWN_FOOT = (0.58, 0.29, 0.20)
DAWN = ((0.0, DAWN_FOOT), (0.008, (0.6, 0.335, 0.17)), (0.018, (0.44, 0.32, 0.17)), (0.03, (0.22, 0.235, 0.17)), (0.045, (0.08, 0.13, 0.13)), (0.08, (0.02, 0.05, 0.07)),
        (0.25, (0.0, 0.0, 0.0)))


def _dawnward(b, dot):
    """How much of the first light is seen in a direction, from its cosine to the sun's: widest and brightest over the sun, half of
    it forty degrees of the compass away, next to none at eighty."""
    return b.math('POWER', b.math('MULTIPLY', b.math('ADD', dot, 1.0), 0.5), 12.0)


def world(strength=1.0, az=MOON_AZ, el=MOON_EL, hor=(0.050, 0.062, 0.090), zen=(0.006, 0.011, 0.030), glow=(0.0, 0.0, 0.0),
          star_gain=6.0, mist_start=30.0, mist_depth=1400.0, clouds=0.0, cam_gain=1.0, falloff='LINEAR',
          star_cut=0.985, moon_glow=0.035, hor_band=1.0, dawn=0.0, fill=1.0):
    w = bpy.data.worlds.get('Night') or bpy.data.worlds.new('Night')
    try:
        w.use_nodes = True
    except Exception:
        pass
    light_sampling(w)
    b = NB(w.node_tree)
    md = moon_dir(az, el)
    tc = b.N.new('ShaderNodeTexCoord')
    d = tc.outputs['Generated']
    dn = b.vmath('NORMALIZE', d)
    s = b.sep(dn)
    zc = s[2]
    # sky gradient: brighter, greyer near the horizon (moonlit haze), deep blue at zenith
    el = b.math('MAXIMUM', zc, 0.0)
    g = b.math('POWER', b.maprange(el, 0.0, 0.6, 0.0, 1.0), 0.7)
    sky = b.mixc(g, hor, zen)
    # moonlit haze lying on the horizon (matches the fogged far city), fading out over ~15 degrees
    hb = b.N.new('ShaderNodeValue')
    hb['sky_band'] = True                 # (keyed per shot by shots.bake_sky)
    hb.outputs[0].default_value = hor_band
    sky = b.mixc(1.0, sky, b.maprange(zc, 0.0, 0.26, hb.outputs[0], 1.0, 'SMOOTHSTEP'), 'MULTIPLY')
    # and palest a finger's breadth above it, where one looks through the most of the moonlit air: the far hills stand out against that
    pale = b.math('MULTIPLY', b.maprange(zc, 0.002, 0.024, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(zc, 0.03, 0.2, 1.0, 0.0, 'SMOOTHSTEP'))
    sky = b.mixc(1.0, sky, b.comb(b.mixf(pale, 1.0, 1.24), b.mixf(pale, 1.0, 1.21), b.mixf(pale, 1.0, 1.16)), 'MULTIPLY')
    # warm glow low on the horizon: the lantern-lit city reflected by haze
    gl = b.maprange(zc, 0.0, 0.12, 1.0, 0.0)
    sky = b.mixc(1.0, sky, b.comb(b.math('MULTIPLY', gl, glow[0]), b.math('MULTIPLY', gl, glow[1]), b.math('MULTIPLY', gl, glow[2])), 'ADD')
    # first light: a band low in the east, over the place where the sun will come up
    dw = b.N.new('ShaderNodeValue')
    dw['dawn'] = True                     # (keyed per shot by shots.bake_sky)
    dw.outputs[0].default_value = dawn
    band = b.math('MULTIPLY', _dawnward(b, b.vmath('DOT_PRODUCT', dn, tuple(moon_dir(DAWN_AZ, 0.0)), out=1)), dw.outputs[0])
    band = b.math('MULTIPLY', band, b.mixf(b.N.new('ShaderNodeLightPath').outputs['Is Camera Ray'], 0.25, 1.0))     # (it is seen long before it lights anything)
    tint = DAWN[0][1]
    for (z0, _), (z1, c1) in zip(DAWN[:-1], DAWN[1:]):
        tint = b.mixc(b.maprange(zc, z0, z1, 0.0, 1.0), tint, c1)
    sky = b.mixc(1.0, sky, b.vmath('MULTIPLY', tint, b.comb(band, band, band)), 'ADD')
    # moon halo
    dm = b.vmath('DOT_PRODUCT', dn, tuple(md), out=1)
    dm.node['moon_dir'] = True            # (keyed per shot by shots.bake_sky)
    dmc = b.math('MAXIMUM', dm, 0.0)
    halo = b.math('ADD', b.math('MULTIPLY', b.math('POWER', dmc, 60.0), 0.10), b.math('MULTIPLY', b.math('POWER', dmc, 900.0), 0.6))
    # broad moonlit-haze brightening on the moon side of the dome: scattered moonlight, so the same
    # blue as a day sky only dim - never the grey of an overcast (only the tight aureole is white)
    broad = b.math('MULTIPLY', b.math('ADD', b.math('POWER', dmc, 8.0), b.math('MULTIPLY', b.math('POWER', dmc, 24.0), 1.5)), moon_glow)
    # and a gentle gradient over the whole dome, so even looking away from the moon the sky
    # brightens toward its side
    grad = b.math('MULTIPLY', b.math('POWER', b.math('MULTIPLY', b.math('ADD', dm, 1.0), 0.5), 2.0), moon_glow * 0.5)
    # (none of it right at the horizon, which must equal the haze the far ground fades into)
    broad = b.math('MULTIPLY', b.math('ADD', broad, grad), b.maprange(zc, 0.0, 0.1, 0.0, 1.0, 'SMOOTHSTEP'))
    sky = b.mixc(1.0, sky, b.comb(b.math('MULTIPLY', halo, 0.80), b.math('MULTIPLY', halo, 0.86), b.math('MULTIPLY', halo, 1.0)), 'ADD')
    sky = b.mixc(1.0, sky, b.comb(b.math('MULTIPLY', broad, 0.32), b.math('MULTIPLY', broad, 0.52), b.math('MULTIPLY', broad, 1.0)), 'ADD')
    # stars (camera rays only)
    vor = b.N.new('ShaderNodeTexVoronoi')
    vor.feature = 'F1'
    b.set(vor.inputs['Vector'], dn)
    vor.inputs['Scale'].default_value = 260.0
    vor.inputs['Randomness'].default_value = 1.0
    st = b.maprange(vor.outputs['Distance'], 0.0, 0.07, 1.0, 0.0)
    rnd = b.sep(vor.outputs['Color'])[0]
    # under a full moon only the brightest few stars survive: most cells stay empty
    br = b.math('POWER', b.maprange(rnd, star_cut, 1.0, 0.0, 1.0), 2.2)
    star = b.math('MULTIPLY', b.math('MULTIPLY', st, br), star_gain)
    star = b.math('MULTIPLY', star, b.maprange(zc, 0.10, 0.35, 0, 1))      # none near the horizon (they read as city lights)
    star = b.math('MULTIPLY', star, b.maprange(dm, 0.97, 0.995, 1, 0))
    lp = b.N.new('ShaderNodeLightPath')
    star = b.math('MULTIPLY', star, lp.outputs['Is Camera Ray'])
    # thin cirrus: streaky noise on the dome, lit by the moon (brighter toward it)
    cov = 0.0
    if clouds > 0:
        cv = b.vmath('MULTIPLY', dn, (1.2, 4.0, 7.0))
        cn = b.noise(cv, 1.8, 7, 0.62)
        cn2 = b.noise(b.vmath('MULTIPLY', dn, (6.0, 6.0, 6.0)), 1.0, 4, 0.6)
        cov = b.math('MULTIPLY', b.maprange(cn, 0.47, 0.74, 0.0, 1.0), b.maprange(cn2, 0.3, 0.7, 0.45, 1.0))
        cov = b.math('MULTIPLY', cov, b.math('MULTIPLY', b.maprange(zc, 0.02, 0.3, 0.0, 1.0), clouds))
        lit = b.math('ADD', 0.62, b.math('MULTIPLY', b.math('POWER', dmc, 8.0), 2.5))
        ccol = b.comb(b.math('MULTIPLY', lit, hor[0] * 0.9), b.math('MULTIPLY', lit, hor[1] * 0.9), b.math('MULTIPLY', lit, hor[2] * 0.85))
        sky = b.mixc(cov, sky, ccol)
        star = b.math('MULTIPLY', star, b.math('SUBTRACT', 1.0, cov))
    sky = b.mixc(1.0, sky, b.comb(star, star, b.math('MULTIPLY', star, 1.1)), 'ADD')
    # below the horizon: the hazy horizon colour (no visible edge where the world ends)
    # below the horizon the sky simply continues its horizon value (every term above clamps at
    # zc = 0), so the sliver past the end of the ground plane matches the haze
    # the sky seen directly is brighter than the fill it casts: moonlight stays the key
    bg = b.n('ShaderNodeBackground')
    lp2 = b.N.new('ShaderNodeLightPath')
    sg = b.N.new('ShaderNodeValue')
    sg['sky_gain'] = True                 # (keyed per shot by shots.bake_sky)
    sg.outputs[0].default_value = 1.0
    fl = b.N.new('ShaderNodeValue')
    fl['sky_fill'] = True                 # (how much more of its light the snow gets than the picture of the sky lets on; keyed likewise)
    fl.outputs[0].default_value = fill
    b.link(b.math('MULTIPLY', b.mixf(lp2.outputs['Is Camera Ray'], b.math('MULTIPLY', fl.outputs[0], strength), strength * cam_gain), sg.outputs[0]), bg.inputs['Strength'])
    b.link(sky, bg.inputs['Color'])
    o = b.N.new('ShaderNodeOutputWorld')
    b.link(bg.outputs[0], o.inputs['Surface'])
    bpy.context.scene.world = w
    w.mist_settings.start = mist_start
    w.mist_settings.depth = mist_depth
    w.mist_settings.falloff = falloff
    return w


def moon(parent=None, energy=0.5, az=MOON_AZ, el=MOON_EL, disc_deg=1.25, dist=9000.0):
    C = coll('Sky', parent)
    md = moon_dir(az, el)
    L = bpy.data.lights.get('Moon') or bpy.data.lights.new('Moon', 'SUN')
    L.energy = energy
    L.color = (0.74, 0.82, 1.0)
    L.angle = math.radians(0.55)
    weigh_moon(L)
    try:
        L.cycles.max_bounces = 3
    except Exception:
        pass
    ob = bpy.data.objects.get('Moon') or bpy.data.objects.new('Moon', L)
    if ob.name not in C.objects:
        C.objects.link(ob)
    ob.rotation_euler = md.to_track_quat('Z', 'Y').to_euler()
    set_moon(md)
    # visible disc
    me = bpy.data.meshes.new('MoonDisc')
    r = dist * math.tan(math.radians(disc_deg) / 2)
    me.from_pydata([(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, l in enumerate(me.loops):
        uv.data[i].uv = [(0, 0), (1, 0), (1, 1), (0, 1)][l.vertex_index]
    me.materials.append(mat('moon'))
    disc = bpy.data.objects.new('MoonDisc', me)
    C.objects.link(disc)
    disc.location = md * dist
    disc.rotation_euler = (-md).to_track_quat('-Z', 'Y').to_euler()
    disc.visible_shadow = False
    disc.visible_diffuse = False
    disc.visible_glossy = True
    disc.visible_transmission = False
    disc.visible_volume_scatter = False
    return ob, disc


DAWN_LIGHT = (1.0, 0.63, 0.46)             # the glow in the east as it falls on snow


def dawn_sun(power=0.0):
    """First light: a wide soft glow over the place where the sun will rise, that puts rose on the eastern slopes long before there are shadows.
    (The band in the sky alone lights next to nothing: it is a finger high.)  0 = none; keyed shot by shot, see shots.LAST_LIGHT."""
    L = bpy.data.lights.get('Dawn') or bpy.data.lights.new('Dawn', 'SUN')
    L.energy = power
    L.color = DAWN_LIGHT
    L.angle = math.radians(56.0)
    try:
        L.cycles.max_bounces = 2
    except Exception:
        pass
    ob = bpy.data.objects.get('Dawn')
    if ob is None:
        ob = bpy.data.objects.new('Dawn', L)
        coll('Sky').objects.link(ob)
    ob.rotation_euler = moon_dir(DAWN_AZ, 15.0).to_track_quat('Z', 'Y').to_euler()
    return ob


def render_settings(engine='CYCLES', res=(1920, 1080), samples=64, pct=100, fps=24, denoise=True, persistent=True):
    sc = bpy.context.scene
    sc.render.engine = engine
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = pct
    sc.render.fps = fps
    sc.render.film_transparent = True      # sky comes from the (un-denoised) Environment pass, see compositor()
    sc.render.use_persistent_data = persistent
    sc.view_settings.view_transform = 'AgX'
    try:
        sc.view_settings.look = 'AgX - Medium High Contrast'
    except Exception:
        pass
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    if engine == 'CYCLES':
        c = sc.cycles
        c.device = 'CPU'
        c.samples = samples
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.use_denoising = denoise
        try:
            c.denoiser = 'OPENIMAGEDENOISE'
            c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
            c.denoising_prefilter = 'ACCURATE'
        except Exception:
            pass
        c.max_bounces = 6
        c.diffuse_bounces = 2
        c.glossy_bounces = 2
        c.transmission_bounces = 2
        c.transparent_max_bounces = SHEETS
        c.min_transparent_bounces = 8           # (left to chance, what lies behind a flame or a smoke comes out speckled in the passes the grade reads)
        c.volume_bounces = 0
        c.caustics_reflective = False
        c.caustics_refractive = False
        c.sample_clamp_indirect = 4.0
        c.sample_clamp_direct = 80.0           # (a lone sample that finds a lamp in the gilding leaves a bright dot, and flickers; but at 12 the lamps lost most of their light)
        c.blur_glossy = 1.0
        try:
            c.use_light_tree = True
        except Exception:
            pass
        c.debug_use_compact_bvh = True          # (a third less memory for the geometry, a little slower)
        c.use_auto_tile = True
        c.tile_size = 1024
    vl = sc.view_layers[0]
    vl.use_pass_mist = True
    vl.use_pass_z = True
    vl.use_pass_environment = True
    return sc


def moon_group():
    """Shader group: the way to the moon and how strongly it shines, for what scatters its light instead of having sides
    (keyed per shot by shots.bake_sky).  Outputs: Moon, Power (see sheet_light)."""
    g = bpy.data.node_groups.get('FC_Moon')
    if not g:
        g = bpy.data.node_groups.new('FC_Moon', 'ShaderNodeTree')
        g.use_fake_user = True
        g.interface.new_socket('Moon', in_out='OUTPUT', socket_type='NodeSocketVector')
        way = g.nodes.new('ShaderNodeCombineXYZ')
        way.name = 'way'
        for s, v in zip(way.inputs, moon_dir()):
            s.default_value = v
        g.links.new(way.outputs[0], g.nodes.new('NodeGroupOutput').inputs[0])
    if not g.nodes.get('power'):                                          # (a scene saved by an older version has none)
        g.interface.new_socket('Power', in_out='OUTPUT', socket_type='NodeSocketFloat')
        power = g.nodes.new('ShaderNodeValue')
        power.name = 'power'
        power.outputs[0].default_value = sheet_light(0.5, 0.27)
        g.links.new(power.outputs[0], next(n for n in g.nodes if n.type == 'GROUP_OUTPUT').inputs[1])
    return g


PIXEL = 36.0 / (30.0 * 1600.0)              # a pixel of a picture 1600 wide through a 30 mm lens, a metre away (m): what distances in the materials were tried with


def pixel_group():
    """Shader group: how far off a thing looks for each metre it is away, next to a picture 1600 wide through a 30 mm lens.  By it the ground
    knows from where on a boot print is lost: that is a question of the picture, not of metres - at 4K the prints of a whole court can be made out."""
    g = bpy.data.node_groups.get('FC_Pixel')
    if not g:
        g = bpy.data.node_groups.new('FC_Pixel', 'ShaderNodeTree')
        g.use_fake_user = True
        g.interface.new_socket('Far', in_out='OUTPUT', socket_type='NodeSocketFloat')
        v = g.nodes.new('ShaderNodeValue')
        v.name = 'far'
        v.outputs[0].default_value = 1.0
        g.links.new(v.outputs[0], g.nodes.new('NodeGroupOutput').inputs[0])
    return g


def set_pixel(sc):
    """Fit pixel_group() to the picture about to be made: its width, and the lens the camera has at this frame."""
    v = pixel_group().nodes['far'].outputs[0]
    k = 36.0 / (sc.camera.data.lens * sc.render.resolution_x * sc.render.resolution_percentage / 100.0) / PIXEL
    if abs(v.default_value - k) > 1e-3 * k:                             # (touched, every material that asks is made ready anew)
        v.default_value = k


def sheet_light(moon, sky, fill=1.0):
    """How bright a white sheet is that is turned full to the moon, under a sky of this strength."""
    return 0.236 * moon + 0.034 * sky * fill


def set_moon(md, frame=None, power=None):
    """power: see sheet_light"""
    nodes = moon_group().nodes
    at = list(zip(nodes['way'].inputs, md)) + ([(nodes['power'].outputs[0], power)] if power is not None else [])
    for s, v in at:
        s.default_value = v
        if frame is not None:
            s.keyframe_insert('default_value', frame=frame)


def haze_group(fresh=False):
    """Shader group: the share of what the camera sees at a point that is lost to the night air.  A thin,
    even frost haze, plus a low layer of moonlit chimney smoke over the city - thick at the ground,
    gone a little above the roofs, lying in banks - so far courts sink into it while the great halls
    stand clear, from the air as from the ground.  Values (named nodes): air, low = loss per
    kilometre; top = height in metres over which the smoke thins to a third.
    mist: for the views from above, the loss per kilometre in the frost mist that lies a few metres deep in the streets and on
    the ice outside the palace, in long level banks; moonlit, it is brighter than the air (output Mist: its share, as far as the
    air before it lets it be seen).  fresh: draw the group anew in a scene that was saved with an older one."""
    g = bpy.data.node_groups.get('FC_Haze')
    if g and not fresh:
        return g
    was = {}
    if g:
        was = {nd.name: nd.outputs[0].default_value for nd in g.nodes if nd.type == 'VALUE'}
        g.nodes.clear()
    else:
        g = bpy.data.node_groups.new('FC_Haze', 'ShaderNodeTree')
        g.use_fake_user = True
        for nm in ('Haze', 'Dawn', 'Mist'):
            g.interface.new_socket(nm, in_out='OUTPUT', socket_type='NodeSocketFloat')
    b = NB(g)

    def val(name, v):
        nd = b.N.new('ShaderNodeValue')
        nd.name = nd.label = name
        nd.outputs[0].default_value = was.get(name, v)
        return nd.outputs[0]
    air, low, top, mist = val('air', 0.2), val('low', 0.7), val('top', 16.0), val('mist', 0.0)
    D = b.N.new('ShaderNodeCameraData').outputs['View Distance']
    pos = b.sep(b.geom('Position'))
    zp = b.math('MAXIMUM', pos[2], -3.0)
    zc = b.math('MAXIMUM', b.math('ADD', pos[2], b.math('MULTIPLY', b.sep(b.geom('Incoming'))[2], D)), -3.0)
    # mean density of the layer along the line of sight, exp(-z/top) integrated between the two heights
    lo = b.math('MINIMUM', zp, zc)
    dz = b.math('MAXIMUM', b.math('ABSOLUTE', b.math('SUBTRACT', zc, zp)), 0.5)

    def layer(top):
        e1 = b.math('EXPONENT', b.math('DIVIDE', b.math('MULTIPLY', lo, -1.0), top))
        e2 = b.math('EXPONENT', b.math('DIVIDE', b.math('MULTIPLY', b.math('ADD', lo, dz), -1.0), top))
        return b.math('DIVIDE', b.math('MULTIPLY', top, b.math('SUBTRACT', e1, e2)), dz)
    E = layer(top)
    # the smoke lies in banks a few hundred metres long, drawn out by the north-west wind
    p2 = b.comb(b.math('MULTIPLY', b.math('ADD', pos[0], b.math('MULTIPLY', pos[1], 0.6)), 0.0042),
                b.math('MULTIPLY', b.math('SUBTRACT', pos[1], b.math('MULTIPLY', pos[0], 0.6)), 0.0085), 0.0)
    bank = b.maprange(b.noise(p2, 1.0, 4, 0.58, dims='2D'), 0.32, 0.68, 0.25, 2.1, 'SMOOTHSTEP')
    # and thicker over one yard than over the next
    bank = b.math('MULTIPLY', bank, b.maprange(b.noise(p2, 5.5, 3, 0.55, dims='2D'), 0.32, 0.68, 0.45, 1.55, 'SMOOTHSTEP'))
    tau = b.math('MULTIPLY', b.math('MULTIPLY', D, 0.001), b.math('ADD', air, b.math('MULTIPLY', b.math('MULTIPLY', low, E), bank)))
    # the frost mist: none within the palace walls and along the axis south of them, full from some 250 m outside; seen only from
    # above it, and less and less of it where the air itself has swallowed the ground
    ax, ay = b.math('ABSOLUTE', pos[0]), b.math('ABSOLUTE', pos[1])
    out = b.maprange(b.math('MAXIMUM', b.math('SUBTRACT', ax, 376.0), b.math('SUBTRACT', ay, 480.0)), -30.0, 260.0, 0.0, 1.0, 'SMOOTHSTEP')
    south = b.math('MULTIPLY', b.math('LESS_THAN', pos[1], -470.0), b.math('GREATER_THAN', pos[1], -1950.0))
    out = b.math('MULTIPLY', out, b.mixf(south, 1.0, b.maprange(ax, 70.0, 300.0, 0.0, 1.0, 'SMOOTHSTEP')))
    # (by the end of the night it has crept into the courts as well: seen from the hill to the north, before daybreak, it lies thinly
    # between the halls and sets each off from the next)
    yc = b.math('ADD', pos[1], b.math('MULTIPLY', b.sep(b.geom('Incoming'))[1], D))
    out = b.math('MAXIMUM', out, b.maprange(yc, 540.0, 640.0, 0.0, 0.42))
    lie = b.maprange(b.noise(p2, 0.62, 5, 0.6, dims='2D'), 0.36, 0.66, 0.12, 1.9, 'SMOOTHSTEP')
    lie = b.math('MULTIPLY', b.math('MULTIPLY', lie, out), b.math('MULTIPLY', b.maprange(zc, 14.0, 45.0, 0.0, 1.0, 'SMOOTHSTEP'), b.maprange(D, 1500.0, 4500.0, 1.0, 0.25)))
    tm = b.math('MULTIPLY', b.math('MULTIPLY', D, 0.001), b.math('MULTIPLY', b.math('MULTIPLY', mist, layer(6.5)), lie))
    # its own light has to come through the clear part of the way, all that lies above the layer: near the horizon nothing of it is
    # left, and the far ground ends in the colour of the sky behind it (shared out by the losses alone, it drew a line there)
    before = b.math('MULTIPLY', tau, b.math('SUBTRACT', 1.0, b.math('DIVIDE', 10.0, b.math('MAXIMUM', b.math('SUBTRACT', zc, zp), 10.0))))
    seen = b.math('MULTIPLY', b.math('EXPONENT', b.math('MULTIPLY', before, -1.0)), b.math('SUBTRACT', 1.0, b.math('EXPONENT', b.math('MULTIPLY', tm, -1.0))))
    tau = b.math('ADD', tau, tm)
    hz = b.math('SUBTRACT', 1.0, b.math('EXPONENT', b.math('MULTIPLY', tau, -1.0)))
    o = b.N.new('NodeGroupOutput')
    b.link(hz, o.inputs[0])
    b.link(b.math('MULTIPLY', seen, 1.25), o.inputs[2])
    # and how much of that air lies toward the sunrise, for first light in it (as in world()): only of the far air, high enough
    # to be reached by it; what hangs between the near roofs is still night's
    far = b.math('MULTIPLY', hz, b.maprange(hz, 0.34, 0.95, 0.0, 1.0, 'SMOOTHSTEP'))
    b.link(b.math('MULTIPLY', far, _dawnward(b, b.vmath('DOT_PRODUCT', b.geom('Incoming'), tuple(-moon_dir(DAWN_AZ, 0.0)), out=1))), o.inputs[1])
    return g


HAZE_FIXED = {'moon': 0.0}


def haze_outputs():
    """Give every material the haze output, and the view layer the pass that collects it."""
    vl = bpy.context.scene.view_layers[0]
    for nm in ('haze', 'dawn', 'mist'):
        if nm not in [a.name for a in vl.aovs]:
            a = vl.aovs.add()
            a.name = nm
            a.type = 'VALUE'
    g = haze_group()
    for m in bpy.data.materials:
        nt = m.node_tree
        if nt is None or any(n.type == 'OUTPUT_AOV' for n in nt.nodes):
            continue
        o = nt.nodes.new('ShaderNodeOutputAOV')
        o.aov_name = 'haze'
        fixed = next((v for k, v in HAZE_FIXED.items() if m.name.split('__')[0] == k), None)
        if fixed is not None:
            o.inputs['Value'].default_value = fixed
            continue
        if nt.nodes.get('haze_own'):
            nt.links.new(nt.nodes['haze_own'].outputs[0], o.inputs['Value'])
            continue
        gn = nt.nodes.new('ShaderNodeGroup')
        gn.node_tree = g
        own = gn.outputs[:3]
        veil = nt.nodes.get('veil')
        if veil:
            # Smoke and flame: the pass adds up what every surface along the way gives, down to the first that covers more than
            # half of what lies behind it.  A thinner veil must give nothing, or the air is counted once for each of its layers
            # (smoke far off came out as solid lumps of haze); it takes the haze of what is seen through it.
            thick = nt.nodes.new('ShaderNodeMath')
            thick.operation = 'GREATER_THAN'
            thick.inputs[1].default_value = 0.5
            nt.links.new(veil.outputs[0], thick.inputs[0])
            own = []
            for q in gn.outputs[:3]:
                k = nt.nodes.new('ShaderNodeMath')
                k.operation = 'MULTIPLY'
                nt.links.new(q, k.inputs[0])
                nt.links.new(thick.outputs[0], k.inputs[1])
                own.append(k.outputs[0])
            if veil.label == 'smoke':                       # and is lost in the air by itself, for the sky behind it has none
                k = nt.nodes.new('ShaderNodeMath')
                k.operation = 'SUBTRACT'
                k.inputs[0].default_value = 1.0
                nt.links.new(gn.outputs[0], k.inputs[1])
                nt.links.new(k.outputs[0], veil.inputs[1])
        nt.links.new(own[0], o.inputs['Value'])
        for nm, q in zip(('dawn', 'mist'), own[1:]):
            o = nt.nodes.new('ShaderNodeOutputAOV')
            o.aov_name = nm
            nt.links.new(q, o.inputs['Value'])


def veil(b, dens, smoke=True):
    """How much a see-through material covers, marked so that haze_outputs() can tell."""
    q = b.math('MULTIPLY', dens, 1.0)
    q.node.name, q.node.label = 'veil', 'smoke' if smoke else 'flame'
    return q


def set_haze(air, low, top, mist=0.0):
    g = haze_group()
    for k, v in (('air', air), ('low', low), ('top', top), ('mist', mist)):
        g.nodes[k].outputs[0].default_value = v


def mist_light(moon, el):
    """What frost mist sends back of a moon of this strength at this height, over and above the colour of the air."""
    k = 0.085 * moon * min(1.0, 2.0 * math.sin(math.radians(el))) / 0.7476
    return tuple(k * v for v in MOONLIGHT)


MOONLIGHT, LAMPLIGHT = (0.6, 0.76, 1.0), (1.0, 0.64, 0.33)         # the lights of the scene, as look.apply colours them
LAMPLIT = (0.9, 1.9, 0.4)                                              # red to blue in the light on a thing (moon 0.6, lamp 3): from where on it counts as lamplit, where it does wholly, and how much of the greying is left then
FIR = (0.85, 1.03, 0.82)                                             # the grey that green things go to by night: blackish green, where all else leans blue
FIR_AT = (0.0, 0.06)                                                  # how green a thing must be for that: needles dusted with snow are hardly green any more
OXIDE = (1.25, 0.8, 0.52)                                             # and red ones, lacquer and limewash: brown-black.  (Given the blue all else has, what red was left in them made violet of it)
INDIGO = 0.3                                                         # how far the blue goes out of blue cloth beside a flame
LAMP_GREY = (1.3, 1.02, 0.72)                                         # and that grey
LAMP_PALE = (1.35, 0.95, 0.5)                                          # what its colour goes over to where the lamplight is strong
LAMP_GOLD = (1.36, 0.82, 0.19)                                         # gilding and yellow glaze: these stay what they are, close to a lamp too
LAMP_KNEE = (0.12, 0.12)                                               # and from the first brightness on it is held back as an eye or a film does it: every doubling adds the same step (the second figure x 0.7), so near a flame stays brighter than a little way off
SNOW_MOON, SNOW_FAINT, SNOW_LAMP = (0.76, 0.9, 1.18), (1.03, 0.96, 0.82), (1.0, 0.67, 0.31)       # and snow under them: moon, weak lamp, strong lamp
SNOW_SHADE = (0.48, 0.84, 1.52)                                        # snow the moon does not reach, under the open sky: blue beside its silver
SNOW_OWN = (0.0, 0.24, 0.4)                                          # an eye that looks at a lamp's pool sees less of the moonlight in it: by the last figure where the pool is strong
SNOW_WARM = (0.02, 0.5)                                              # how much lamplight counts as weak, and as strong
SNOW_RATIO = (0.15, 0.95)                                              # and where it outshines the moon by this share, it is seen as lamplight however weak
SNOW_DIM = (0.0, 0.2, 0.25)                                            # (but less so the weaker it is: a glimmer of orange in deep shade is brown, and snow turns to earth)
SNOW_KNEE = (0.19, 0.27)                                               # above the first figure lamplight is held back in the same way: a pool is never as bright as its flame, and still falls off and carries shadows
SNOW_TOE = (0.7, 0.0, 0.12)                                           # of the weakest only this share is seen, all of it from the last figure on
SNOW_DROWN = (0.0, 1.8, 0.5)                                          # and next to nothing of what is weak beside the moonlight on the same snow (this much of it, or as strong as it: shares of the moonlight; seen at the first)
                                                                       # (all of these ease in over a wide range: with steps among them a lone lantern on the court stood in a disc with a rim)


PALE = (0.05, 0.17)                                                    # how light a colourless thing is that counts with the snow, from not at all to wholly: all bare stone does (when paving counted for a
                                                                       # half and the frost on it wholly, each bloom of frost near a lamp was a brown stain on the way)
SNOW_BRIGHT = (0.42, 0.16)                                             # moonlit snow is held back from this share of white on (as the camera shows it, after its exposure), by a knee like the lamps':
                                                                       # a roof that faces a low moon is five times as bright as the court below it, and was a scrap of white paper without a tile row on it


def open_snow(moon, el, sky, fill):
    """How bright snow is that only the sky lights, and snow that the moon lights as well: between the two the grade goes over
    from the blue of the one to the silver of the other."""
    shade = 0.056 * sky * fill
    return shade, shade + 0.11 * moon * max(math.sin(math.radians(el)), 0.3)


def _unit(c):
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return tuple(v / y for v in c)


def compositor(fog_color=(0.040, 0.050, 0.075), fog_max=0.85, glare=0.55, halo=0.0, vignette=0.35, grade=True, shadow_desat=0.0,
               desat_lo=0.02, desat_hi=0.2, desat_tint=(0.93, 0.98, 1.08), pale=0.0, amber=0.0, lacquer=0.0, snow_cool=0.0, snow_pale=0.0, snow_two=0.0, dawn_col=(0.0, 0.0, 0.0), dawn=0.0, mist_col=(0.0, 0.0, 0.0), moon=0.0, sky=0.273, el=30.0, fill=1.0):
    sc = bpy.context.scene
    ng = bpy.data.node_groups.get('FC_Comp')
    if ng:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new('FC_Comp', 'CompositorNodeTree')
    ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    sc.compositing_node_group = ng
    N, L = ng.nodes, ng.links
    rl = N.new('CompositorNodeRLayers')
    img = rl.outputs['Image']
    def mth(op, a, b_=None, c_=None):
        q = N.new('ShaderNodeMath')
        q.operation = op
        for i, v in enumerate((a, b_, c_)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                q.inputs[i].default_value = v
            else:
                L.new(v, q.inputs[i])
        return q.outputs[0]

    def ramp(v, a, b_, c_=0.0, d=1.0):
        q = N.new('ShaderNodeMapRange')
        q.interpolation_type = 'SMOOTHSTEP'
        L.new(v, q.inputs[0])
        for i, x in enumerate((a, b_, c_, d)):
            q.inputs[i + 1].default_value = x
        return q.outputs[0]
    def split(c):
        q = N.new('CompositorNodeSeparateColor')
        L.new(c, q.inputs[0])
        return q.outputs

    def blend(f, a, b_):
        q = N.new('ShaderNodeMix')
        q.data_type = 'RGBA'
        L.new(f, q.inputs[0])
        L.new(a, q.inputs[6])
        L.new(b_, q.inputs[7])
        return q.outputs[2]
    # What a surface is, apart from how it is lit, the render says in its colour pass: white (snow, marble; bare paving a
    # little), yellow (glaze, gilding) or red (lacquer, plaster, scarlet cloth).  Each keeps or loses its colour in its own way.
    bpy.context.view_layer.use_pass_diffuse_color = True
    ar, ag, ab = split(rl.outputs['Diffuse Color'])[:3]
    top = mth('MAXIMUM', mth('MAXIMUM', mth('MAXIMUM', ar, ag), ab), 1e-3)
    low = mth('MINIMUM', mth('MINIMUM', ar, ag), ab)
    white = mth('MULTIPLY', ramp(low, *PALE), ramp(mth('DIVIDE', low, top), 0.66, 0.82))
    # (needles dusted with snow are neither: taken for snow in the shade they made ultramarine trees)
    green = mth('MULTIPLY', ramp(mth('DIVIDE', mth('SUBTRACT', ag, mth('MAXIMUM', ar, ab)), top), FIR_AT[0], FIR_AT[1]), ramp(top, 0.006, 0.02))
    white = mth('MULTIPLY', white, mth('SUBTRACT', 1.0, green))
    yellow = mth('MULTIPLY', ramp(mth('DIVIDE', mth('SUBTRACT', ag, ab), top), 0.24, 0.42), ramp(top, 0.01, 0.04))
    red = mth('MULTIPLY', ramp(mth('DIVIDE', mth('SUBTRACT', ar, mth('MAXIMUM', ag, ab)), top), 0.55, 0.74), ramp(top, 0.02, 0.06))
    # and what shines by itself is known by the share of its light that is its own (the sky seen through it counted in: thin
    # smoke with a glow in it is no lamp)
    bpy.context.view_layer.use_pass_emit = bpy.context.view_layer.use_pass_environment = True
    lum_ = lambda c: mth('MULTIPLY_ADD', c[0], 0.2126, mth('MULTIPLY_ADD', c[1], 0.7152, mth('MULTIPLY', c[2], 0.0722)))
    whole = mth('ADD', lum_(split(img)), lum_(split(rl.outputs['Environment'])))
    lamp = ramp(mth('DIVIDE', lum_(split(rl.outputs['Emission'])), mth('MAXIMUM', whole, 1e-3)), 0.25, 0.75)
    for s_, nm in ((white, 'white'), (yellow, 'yellow'), (red, 'red'), (lamp, 'lamp')):
        s_.node.label = nm
    # night vision: surfaces lit only by the moon lose most of their colour (and lean cool);
    # flame-lit surfaces keep their warmth. Geometry only, before the fog, so sky and haze stay navy.
    if shadow_desat > 0:
        bw = N.new('CompositorNodeRGBToBW')
        L.new(img, bw.inputs['Image'])
        lum = bw.outputs['Val']
        mr = N.new('ShaderNodeMapRange')
        L.new(lum, mr.inputs[0])
        for i, x in enumerate((desat_lo, desat_hi, shadow_desat, 0.0)):
            mr.inputs[i + 1].default_value = x
        fac = mr.outputs[0]
        if amber > 0:
            # yellow glaze and gilding are let keep most of their colour: without it the palace's roofs went to slate
            # wherever no lamp reached them
            fac = mth('MULTIPLY', fac, mth('SUBTRACT', 1.0, mth('MULTIPLY', yellow, amber)))
        # (nor does silk with a flame behind it go grey where the light in it is weak)
        fac = mth('MULTIPLY', fac, mth('SUBTRACT', 1.0, mth('MULTIPLY', lamp, 0.9)))
        # What a lamp lights, however dimly, goes less grey, and to a warm grey, not a blue one.  (What the light itself was,
        # before the surface coloured it, shows in how much more red than blue comes back than the surface alone accounts for.)
        r_, _, b_ = split(img)[:3]
        # (indigo has next to no red of its own; the little that comes back is the light on the nap of the cloth, and is reckoned as such)
        own_ = mth('MAXIMUM', mth('MAXIMUM', ar, 0.004), mth('MULTIPLY', ab, 0.15))
        glow_ = mth('DIVIDE', mth('MULTIPLY', r_, mth('MAXIMUM', ab, 0.004)), mth('MAXIMUM', mth('MULTIPLY', b_, own_), 1e-6))
        byl = ramp(glow_, LAMPLIT[0], LAMPLIT[1])
        fac = mth('MULTIPLY', fac, mth('MULTIPLY_ADD', byl, LAMPLIT[2] - 1.0, 1.0))
        # But blue cloth by a flame is no longer blue.  Left as the lamp's colour times the dye's it came out as slate or as teal, and the men who
        # carry the lanterns looked cut out of the moonlight and pasted in beside them.
        blue = mth('MULTIPLY', ramp(mth('DIVIDE', ab, mth('MAXIMUM', ar, 0.002)), 1.8, 4.0), ramp(top, 0.02, 0.05))
        fac = mth('MAXIMUM', fac, mth('MULTIPLY', mth('MULTIPLY', byl, blue), INDIGO))
        if snow_cool > 0:
            # snow and marble take their colour from how brightly they are lit: pale gold close under a lamp, neutral a little
            # farther off, blue again beyond.  Left alone, the thin edge of a lamp's pool goes through brown, and reads as earth.
            fac = mth('MAXIMUM', fac, mth('MULTIPLY', white, ramp(lum, 0.04, 0.25, snow_cool, 0.0)))
        # the grey is the brightness the rods see - hardly any red in it - so vermilion walls and columns
        # sink to a deep blackish red under the moon instead of turning mauve
        r_, g_, b_ = split(img)[:3]
        rod = mth('MULTIPLY_ADD', b_, 0.35, mth('MULTIPLY_ADD', g_, 0.6, mth('MULTIPLY', r_, 0.05)))
        grey = N.new('ShaderNodeMix')
        grey.data_type = 'RGBA'
        grey.blend_type = 'MULTIPLY'
        grey.inputs[0].default_value = 1.0
        L.new(rod, grey.inputs[6])
        cool_, warm_ = N.new('CompositorNodeCombineColor'), N.new('CompositorNodeCombineColor')
        for i, (c0, c1, c2, c3) in enumerate(zip(desat_tint, LAMP_GREY, FIR, OXIDE)):
            leaf = mth('MULTIPLY_ADD', green, c2 - c0, c0)
            L.new(mth('MULTIPLY_ADD', red, mth('SUBTRACT', c3, leaf), leaf), cool_.inputs[i])
            warm_.inputs[i].default_value = c1
        L.new(blend(byl, cool_.outputs[0], warm_.outputs[0]), grey.inputs[7])
        img = blend(fac, img, grey.outputs[2])
    # and as a thing grows bright its colour pales, as film and the eye have it: lamplit snow goes to pale gold; red things do
    # not (vermilion bleached is pink, and no lacquer ever looked it), and what shines by itself but little - the view transform
    # bleaches a flame behind silk enough
    if pale > 0:
        bw = N.new('CompositorNodeRGBToBW')
        L.new(img, bw.inputs['Image'])
        fac = mth('MULTIPLY', ramp(bw.outputs['Val'], 0.12, 0.8, 0.0, pale), mth('SUBTRACT', mth('SUBTRACT', 1.0, red), mth('MULTIPLY', lamp, 0.8)))
        fac = mth('MAXIMUM', fac, mth('MULTIPLY', white, ramp(bw.outputs['Val'], 0.05, 0.3, 0.0, max(pale, snow_pale))))      # (snow sooner, and more: tan is sand)
        if shadow_desat > 0:
            # (close to a flame things go to gold, not to white, and stop short of the brightness at which the view transform would
            # bleach them: a face lit by a fire is orange, and never as bright as the fire)
            gold_ = N.new('ShaderNodeMix')
            gold_.data_type, gold_.blend_type = 'RGBA', 'MULTIPLY'
            gold_.inputs[0].default_value = 1.0
            L.new(bw.outputs['Val'], gold_.inputs[6])
            tint_ = N.new('CompositorNodeCombineColor')
            for i, (c1, c2) in enumerate(zip(LAMP_PALE, LAMP_GOLD)):
                L.new(mth('MULTIPLY_ADD', byl, mth('MULTIPLY_ADD', yellow, c2 - c1, c1 - 1.0), 1.0), tint_.inputs[i])
            L.new(tint_.outputs[0], gold_.inputs[7])
            fac = mth('MAXIMUM', fac, mth('MULTIPLY', mth('MULTIPLY', byl, ramp(bw.outputs['Val'], 0.08, 0.5, 0.0, 0.75)), mth('MAXIMUM', mth('SUBTRACT', mth('SUBTRACT', 1.0, red), lamp), 0.0)))
            img = blend(fac, img, gold_.outputs[2])
            over = mth('MAXIMUM', mth('SUBTRACT', bw.outputs['Val'], LAMP_KNEE[0]), 0.0)
            held = mth('DIVIDE', mth('ADD', mth('MINIMUM', bw.outputs['Val'], LAMP_KNEE[0]), mth('MULTIPLY', mth('LOGARITHM', mth('MULTIPLY_ADD', over, 1.0 / LAMP_KNEE[1], 1.0), math.e), LAMP_KNEE[1])), mth('MAXIMUM', bw.outputs['Val'], 1e-4))
            held = mth('MULTIPLY_ADD', mth('MULTIPLY', byl, mth('SUBTRACT', 1.0, lamp)), mth('SUBTRACT', held, 1.0), 1.0)
            dim_ = N.new('ShaderNodeMix')
            dim_.data_type, dim_.blend_type = 'RGBA', 'MULTIPLY'
            dim_.inputs[0].default_value = 1.0
            L.new(img, dim_.inputs[6])
            L.new(held, dim_.inputs[7])
            sa_ = N.new('CompositorNodeCombineColor')
            for i in range(3):
                L.new(split(dim_.outputs[2])[i], sa_.inputs[i])
            L.new(split(img)[3], sa_.inputs[3])
            img = sa_.outputs[0]
        else:
            img = blend(fac, img, bw.outputs['Val'])
    if lacquer > 0:
        # vermilion close to a lamp goes toward orange: its red is held under a shoulder before the view transform can bleach
        # it, and with it, by more, the blue and green that its sheen has put there
        r_, g_, b_, a_ = split(img)[:4]
        over = mth('MAXIMUM', mth('SUBTRACT', r_, 0.2), 0.0)
        held = mth('ADD', mth('MINIMUM', r_, 0.2), mth('DIVIDE', over, mth('ADD', 1.0, mth('DIVIDE', over, 0.27))))
        k = mth('DIVIDE', held, mth('MAXIMUM', r_, 1e-4))
        cc = N.new('CompositorNodeCombineColor')
        L.new(held, cc.inputs[0])
        L.new(mth('MULTIPLY', mth('MULTIPLY', g_, k), mth('MULTIPLY_ADD', k, 0.22, 0.78)), cc.inputs[1])
        L.new(mth('MULTIPLY', mth('MULTIPLY', b_, k), mth('MULTIPLY_ADD', k, 0.5, 0.5)), cc.inputs[2])
        L.new(a_, cc.inputs[3])
        img = blend(mth('MULTIPLY', red, lacquer), img, cc.outputs[0])
    if snow_two > 0:
        # Snow and marble have next to no colour of their own, so what the render gives them can be taken apart again into the
        # moonlight and the lamplight that made it - and each drawn as an eye that has settled on the lanterns sees it: the
        # lamplight almost white, going to pale gold where it is strong, the moonlight blue.  (Added up in the colours they
        # really have, the two make every shade of brown at the rim of a lamp's pool, and snow turns to sand.)
        # (what shines by itself in front of it, a flame, is taken off first and laid over the result again)
        raw_r, _, raw_b = split(rl.outputs['Image'])[:3]
        own = split(rl.outputs['Emission'])[:3]
        raw_r, raw_b = mth('MAXIMUM', mth('SUBTRACT', raw_r, own[0]), 0.0), mth('MAXIMUM', mth('SUBTRACT', raw_b, own[2]), 0.0)
        er, eb = mth('DIVIDE', raw_r, mth('MAXIMUM', ar, 0.03)), mth('DIVIDE', raw_b, mth('MAXIMUM', ab, 0.03))
        M, Q = _unit(MOONLIGHT), _unit(LAMPLIGHT)
        det = M[0] * Q[2] - M[2] * Q[0]
        alb = mth('MULTIPLY_ADD', ar, 0.2126, mth('MULTIPLY_ADD', ag, 0.7152, mth('MULTIPLY', ab, 0.0722)))
        cold = mth('MULTIPLY', alb, mth('MAXIMUM', mth('MULTIPLY_ADD', er, Q[2] / det, mth('MULTIPLY', eb, -Q[0] / det)), 0.0))
        warm = mth('MULTIPLY', alb, mth('MAXIMUM', mth('MULTIPLY_ADD', eb, M[0] / det, mth('MULTIPLY', er, -M[2] / det)), 0.0))
        # (an eye used to the lanterns does not see how far the last of their light carries: without this every lamp stood in a
        # wide white disc that had nothing to do with its flame)
        warm = mth('MULTIPLY', warm, ramp(warm, SNOW_TOE[1], SNOW_TOE[2], SNOW_TOE[0], 1.0))
        warm = mth('MULTIPLY', warm, ramp(mth('DIVIDE', warm, mth('MAXIMUM', cold, 1e-3)), SNOW_DROWN[0], SNOW_DROWN[1], SNOW_DROWN[2], 1.0))
        k = mth('MAXIMUM', ramp(warm, *SNOW_WARM), mth('MULTIPLY', ramp(warm, SNOW_DIM[0], SNOW_DIM[1], SNOW_DIM[2], 1.0),
                                                       ramp(mth('DIVIDE', warm, mth('MAXIMUM', mth('ADD', warm, cold), 1e-3)), *SNOW_RATIO)))
        cold = mth('MULTIPLY', cold, mth('SUBTRACT', 1.0, ramp(warm, SNOW_OWN[0], SNOW_OWN[1], 0.0, SNOW_OWN[2])))
        lit = ramp(cold, *open_snow(moon, el, sky, fill))
        lit.node['snow_open'] = (moon, sky)                           # (keyed per shot by shots.bake_sky)
        lev = mth('DIVIDE', cold, SNOW_BRIGHT[0] / 2.0 ** sc.view_settings.exposure)
        lev.node['snow_full'] = 1                                     # (and so is this)
        soft = SNOW_BRIGHT[1] / SNOW_BRIGHT[0]
        held = mth('ADD', mth('MINIMUM', lev, 1.0), mth('MULTIPLY', mth('LOGARITHM', mth('MULTIPLY_ADD', mth('MAXIMUM', mth('SUBTRACT', lev, 1.0), 0.0), 1.0 / soft, 1.0), math.e), soft))
        cold = mth('MULTIPLY', cold, mth('DIVIDE', held, mth('MAXIMUM', lev, 1e-4)))
        # and close by a flame the snow is held under a shoulder before the view transform can bleach it: amber, not cream
        over = mth('MAXIMUM', mth('SUBTRACT', warm, SNOW_KNEE[0]), 0.0)
        warm = mth('ADD', mth('MINIMUM', warm, SNOW_KNEE[0]), mth('MULTIPLY', mth('LOGARITHM', mth('MULTIPLY_ADD', over, 1.0 / SNOW_KNEE[1], 1.0), math.e), SNOW_KNEE[1]))
        cc = N.new('CompositorNodeCombineColor')
        for i, (c0, c1, c2, c3) in enumerate(zip(_unit(SNOW_MOON), _unit(SNOW_FAINT), _unit(SNOW_LAMP), _unit(SNOW_SHADE))):
            L.new(mth('ADD', own[i], mth('MULTIPLY_ADD', cold, mth('MULTIPLY_ADD', lit, c0 - c3, c3), mth('MULTIPLY', warm, mth('MULTIPLY_ADD', k, c2 - c1, c1)))), cc.inputs[i])
        L.new(split(img)[3], cc.inputs[3])
        img = blend(mth('MULTIPLY', white, snow_two), img, cc.outputs[0])
    # fog: mix toward fog colour by mist, on geometry only.  The film is premultiplied, so the
    # fog colour is weighted by alpha and the alpha kept as rendered: an edge pixel half ground,
    # half sky then fogs to exactly the fog colour (no dark seam along the horizon)
    # the mist pass is alpha-weighted too: divide it out so a half-covered edge pixel fogs fully
    am = N.new('ShaderNodeMath')
    am.operation = 'MAXIMUM'
    L.new(rl.outputs['Alpha'], am.inputs[0])
    am.inputs[1].default_value = 0.001
    md = N.new('ShaderNodeMath')
    md.operation = 'DIVIDE'
    md.use_clamp = True
    L.new(rl.outputs['haze'] if 'haze' in rl.outputs else rl.outputs['Mist'], md.inputs[0])
    L.new(am.outputs[0], md.inputs[1])
    mf = N.new('ShaderNodeMath')
    mf.operation = 'MULTIPLY'
    L.new(md.outputs[0], mf.inputs[0])
    mf.inputs[1].default_value = fog_max
    fogp = N.new('ShaderNodeMix')
    fogp.data_type = 'RGBA'
    fogp.blend_type = 'MULTIPLY'
    fogp.inputs[0].default_value = 1.0
    fogp.inputs[6].default_value = (*fog_color, 1.0)
    fogp['fog'] = True                    # (keyed per shot by shots.bake_sky)
    L.new(rl.outputs['Alpha'], fogp.inputs[7])
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    L.new(mf.outputs[0], mix.inputs[0])
    L.new(img, mix.inputs[6])
    L.new(fogp.outputs[2], mix.inputs[7])
    # first light in the haze, as in the sky behind it; moonlight in the frost mist
    for nm, tag, c0, c1 in (('dawn', 'dawn_fog', tuple(dawn_col), tuple(v * dawn for v in dawn_col)), ('mist', 'mist_fog', (moon,), tuple(mist_col))):
        if nm not in rl.outputs:
            continue
        dl = N.new('ShaderNodeMix')
        dl.data_type, dl.blend_type = 'RGBA', 'MULTIPLY'
        dl.inputs[0].default_value = 1.0
        dl.inputs[6].default_value = (*c1, 1.0)
        dl[tag] = c0                                                  # (keyed per shot by shots.bake_sky)
        L.new(rl.outputs[nm], dl.inputs[7])
        both = N.new('ShaderNodeMix')
        both.data_type, both.blend_type = 'RGBA', 'ADD'
        both.inputs[0].default_value = 1.0
        L.new(mix.outputs[2], both.inputs[6])
        L.new(dl.outputs[2], both.inputs[7])
        mix = both
    sa = N.new('CompositorNodeSetAlpha')
    try:
        sa.mode = 'REPLACE_ALPHA'
    except Exception:
        try:
            sa.inputs['Type'].default_value = 'Replace Alpha'
        except Exception:
            pass
    L.new(mix.outputs[2], sa.inputs['Image'])
    L.new(rl.outputs['Alpha'], sa.inputs['Alpha'])
    cur = sa.outputs[0]
    # the film is transparent: put the sky (Environment pass: stars and cirrus stay crisp,
    # the denoiser never sees them) behind the denoised, fogged geometry
    # the Environment pass is already weighted by how much of each pixel saw the sky, and the
    # fogged geometry is premultiplied, so the two simply add; an alpha-over would weight the sky
    # by (1 - alpha) a second time and leave a dark line along every skyline and the horizon
    if sc.render.film_transparent and 'Environment' in rl.outputs:
        ad = N.new('ShaderNodeMix')
        ad.data_type = 'RGBA'
        ad.blend_type = 'ADD'
        ad.inputs[0].default_value = 1.0
        L.new(cur, ad.inputs[6])
        L.new(rl.outputs['Environment'], ad.inputs[7])
        op = N.new('CompositorNodeSetAlpha')
        try:
            op.mode = 'REPLACE_ALPHA'
        except Exception:
            try:
                op.inputs['Type'].default_value = 'Replace Alpha'
            except Exception:
                pass
        L.new(ad.outputs[2], op.inputs['Image'])
        op.inputs['Alpha'].default_value = 1.0
        cur = op.outputs[0]
    # bloom
    if glare > 0:
        gl = N.new('CompositorNodeGlare')
        gl.inputs['Type'].default_value = 'Bloom'
        try:
            gl.inputs['Quality'].default_value = 'High'
        except Exception:
            pass
        gl.inputs['Threshold'].default_value = 0.9
        gl.inputs['Strength'].default_value = glare
        gl.inputs['Size'].default_value = 0.7 if gl.inputs['Size'].type == 'VALUE' else gl.inputs['Size'].default_value
        L.new(cur, gl.inputs['Image'])
        cur = gl.outputs['Image']
        if halo > 0:
            # and close round a flame the light that strays inside the lens and the film: it spills over whatever is next to it
            g3 = N.new('CompositorNodeGlare')
            g3.inputs['Type'].default_value = 'Bloom'
            g3.inputs['Threshold'].default_value = 1.1
            g3.inputs['Strength'].default_value = halo
            g3.inputs['Size'].default_value = 0.22
            for s in g3.inputs:
                if s.name == 'Tint' and s.type == 'RGBA':
                    s.default_value = (1.0, 0.66, 0.36, 1.0)
            L.new(cur, g3.inputs['Image'])
            cur = g3.outputs['Image']
        # wide soft halo (fog glow) for lanterns in mist
        g2 = N.new('CompositorNodeGlare')
        g2.inputs['Type'].default_value = 'Fog Glow'
        g2.inputs['Threshold'].default_value = 1.0
        g2.inputs['Strength'].default_value = glare * 0.6
        L.new(cur, g2.inputs['Image'])
        cur = g2.outputs['Image']
    if grade:
        cb = N.new('CompositorNodeColorBalance')
        try:
            cb.inputs['Type'].default_value = 'Lift/Gamma/Gain'
        except Exception:
            pass
        # inputs: Lift (color), Gamma (color), Gain (color) — names duplicated (float/color variants)
        def setc(name, val):
            for s in cb.inputs:
                if s.name == name and s.type == 'RGBA':
                    s.default_value = (*val, 1.0)
        setc('Lift', (1.0, 1.0, 1.0))
        setc('Gamma', (1.0, 1.0, 1.0))
        setc('Gain', (1.02, 1.0, 0.98))
        L.new(cur, cb.inputs['Image'])
        cur = cb.outputs['Image']
        # one restrained look for the whole film: colour held back everywhere, so what saturation there is belongs to the
        # lantern light - and to lacquer and silk with a flame behind it, which a little grey turns to salmon
        hs = N.new('CompositorNodeHueSat')
        L.new(mth('SUBTRACT', 1.0, mth('MAXIMUM', mth('MULTIPLY', red, 0.6 * lacquer), mth('MULTIPLY', lamp, 0.9))), next(q for q in hs.inputs if q.name in ('Fac', 'Factor')))
        try:
            hs.inputs['Saturation'].default_value = 0.86
        except Exception:
            hs.color_saturation = 0.86
        L.new(cur, hs.inputs['Image'])
        cur = hs.outputs['Image']
    if vignette > 0:
        em = N.new('CompositorNodeEllipseMask')
        em.inputs['Size'].default_value = (0.92, 0.92) if len(em.inputs['Size'].default_value) == 2 else em.inputs['Size'].default_value
        bl = N.new('CompositorNodeBlur')
        try:
            bl.inputs['Size'].default_value = (220, 220)
        except Exception:
            pass
        bl['at_1280'] = 220.0                                         # (see fit())
        L.new(em.outputs['Mask'], bl.inputs['Image'])
        mv = N.new('ShaderNodeMapRange')
        L.new(bl.outputs['Image'], mv.inputs[0])
        mv.inputs[3].default_value = 1.0 - vignette
        mv.inputs[4].default_value = 1.0
        mm = N.new('ShaderNodeMix')
        mm.data_type = 'RGBA'
        mm.blend_type = 'MULTIPLY'
        mm.inputs[0].default_value = 1.0
        L.new(cur, mm.inputs[6])
        L.new(mv.outputs[0], mm.inputs[7])
        cur = mm.outputs[2]
    out = N.new('NodeGroupOutput')
    L.new(cur, out.inputs[0])
    return ng


def fit(ng, width):
    """What the compositor measures in pixels, for a picture this wide."""
    for n in ng.nodes:
        if n.get('at_1280'):
            n.inputs['Size'].default_value = (n['at_1280'] * width / 1280.0,) * 2


def camera(name='Cam', lens=35.0, sensor=36.0, clip_end=90000.0):
    cam = bpy.data.cameras.get(name) or bpy.data.cameras.new(name)
    cam.lens = lens
    cam.sensor_width = sensor
    cam.clip_start = 0.1
    cam.clip_end = clip_end
    ob = bpy.data.objects.get(name) or bpy.data.objects.new(name, cam)
    if ob.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def look_at(ob, loc, tgt, roll=0.0):
    ob.location = loc
    d = Vector(tgt) - Vector(loc)
    q = d.to_track_quat('-Z', 'Y')
    ob.rotation_euler = q.to_euler()
    if roll:
        ob.rotation_euler.rotate_axis('Z', roll)


# which lamps belong together when their strengths are balanced (first match by name wins)
LAMP_GROUPS = (('fire', ('_fire',)), ('market', ('Market', 'Dengshi')), ('row', ('Qianbu', 'Chaofang')), ('glow', ('_doorglow',)), ('wash', ('_wash_',)), ('hill', ('Aoshan',)), ('mast', ('Tiandeng', 'Dengshu')),
               ('arch', ('Racks', 'Paifang')), ('door', ('_door',)), ('post', ('Santai', 'Garden_lamp', 'North_bridge', 'Way_lamp')), ('yard', ('Yard', 'yard')),
               ('hall', ('_lan',)))


def lamp_kind(name):
    """The kind of lamp a light of this name is; those not told by their names are carried by people."""
    return next((k for k, ws in LAMP_GROUPS if any(w in name for w in ws)), 'men')


def lamp_groups(sc):
    """Give every kind of lamp a light group of its own, so that raw_layers writes the light of each by itself; the rest of
    the point lights are carried by people.  Returns the names of the groups in use."""
    vl = sc.view_layers[0]
    used = {}
    for ob in sc.objects:
        if ob.type != 'LIGHT':
            continue
        if ob.data.type == 'SUN':
            g = 'dawn' if ob.name == 'Dawn' else 'moon'
        else:
            g = lamp_kind(ob.name)
        used.setdefault(g, []).append(ob)
    for g, obs in used.items():
        if g not in vl.lightgroups:
            vl.lightgroups.add(name=g)
        for ob in obs:
            ob.lightgroup = g
    if 'dome' not in vl.lightgroups:
        vl.lightgroups.add(name='dome')
    sc.world.lightgroup = 'dome'
    return {g: sorted({o.name for o in obs}) for g, obs in used.items()} | {'dome': [sc.world.name]}


def raw_layers(sc, folder, name, groups=()):
    """Also write the layers the grade works on (<name>_image / _colour / _haze / _sky.exr) to `folder`: tests/t_grade.py
    tries other grades on them without rendering again.  groups: light groups (lamp_groups) to write as well, denoised."""
    import os
    ng = sc.compositing_node_group
    if groups:
        sc.view_layers[0].cycles.denoising_store_passes = True
    for n in [n for n in ng.nodes if n.get('raw_layers')]:       # those of the view before would write this one over its files
        ng.nodes.remove(n)
    rl = next(n for n in ng.nodes if n.bl_idname == 'CompositorNodeRLayers')
    fo = ng.nodes.new('CompositorNodeOutputFile')
    fo['raw_layers'] = 1
    fo.directory, fo.file_name = os.path.abspath(folder), name + '_'
    f = fo.format
    f.media_type, f.file_format, f.color_mode, f.color_depth, f.exr_codec = 'IMAGE', 'OPEN_EXR', 'RGBA', '32', 'NONE'
    for nm, sk in (('image', 'Image'), ('colour', 'Diffuse Color'), ('emit', 'Emission'), ('haze', 'haze'), ('dawn', 'dawn'), ('mist', 'mist'), ('sky', 'Environment')):
        if sk not in rl.outputs:
            continue
        fo.file_output_items.new('FLOAT' if nm in ('haze', 'dawn', 'mist') else 'RGBA', nm)
        ng.links.new(rl.outputs[sk], fo.inputs[nm])
    for g in groups:
        dn = ng.nodes.new('CompositorNodeDenoise')
        dn['raw_layers'] = 1
        ng.links.new(rl.outputs['Combined_' + g], dn.inputs['Image'])
        for sk in ('Albedo', 'Normal'):
            ng.links.new(rl.outputs['Denoising ' + sk], dn.inputs[sk])
        fo.file_output_items.new('RGBA', 'g_' + g)
        ng.links.new(dn.outputs[0], fo.inputs['g_' + g])
