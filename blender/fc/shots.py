"""Camera tour: 11 shots, 3 minutes at 24 fps.  Each shot is a smooth spline through
camera positions and look-at targets with eased timing.  Shots are baked to one
camera as keyframes (frame 1 .. N) so the .blend renders with `blender -b -a`."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix, Euler
from . import env
from .site import Y

FPS = 24
HANDLE = 12  # extra frames rendered at each shot end for dissolves

# (name, seconds, lens, [(u, cam_xyz, target_xyz)], dissolve_out_s)
# One walk through the palace as a small crew would film it: at eye level wherever there is something to walk up to, off the axis more often than on
# it (the buildings are symmetrical enough), a crane over each great gate, and three views from the air to show the plan.
SHOTS = [
    ('S01_zhengyang_aerial', 16.0, 32, [       # up from behind the barbican of the city's front gate, past its tower and over the market, swinging round into the axis
        (0.00, (100, Y['zhengyang'] - 211, 76), (-6, Y['zhengyang'] + 114, 16)),
        (0.55, (48, Y['zhengyang'] - 66, 90), (0, Y['daming'] + 290, 8)),
        (1.00, (9, Y['zhengyang'] + 118, 66), (-2, Y['tianjie'] + 120, 10))], 1.0),
    ('S02_qianbulang', 14.0, 30, [            # down onto the 天街 and in behind a lantern procession going under its archway
        (0.00, (-2.0, Y['daming'] + 82, 6.6), (-0.6, Y['daming'] + 330, 4.6)),
        (0.50, (-2.4, Y['daming'] + 104, 3.8), (-1.2, Y['daming'] + 245, 4.7)),
        (1.00, (-2.6, Y['daming'] + 121, 2.5), (-0.4, Y['daming'] + 235, 5.2))], 1.0),
    ('S03_chengtian', 16.0, 28, [
        (0.00, (-48, Y['wai_jinshui'] - 70, 4.0), (0, Y['chengtian'], 16)),
        (0.50, (-20, Y['wai_jinshui'] - 30, 8.0), (0, Y['chengtian'], 20)),
        (1.00, (18, Y['wai_jinshui'] - 8, 26.0), (0, Y['chengtian'] + 10, 24))], 1.0),
    ('S04_duanmen_aoshan', 18.0, 30, [         # on foot through the snow, beside the swept way, up to the lantern mountain and past its shoulder
        (0.00, (-10.5, -764, 2.0), (0, -628, 9.5)),
        (0.52, (-13.3, -716, 2.7), (-1, -622, 10.5)),
        (1.00, (-25, -672, 12.0), (2, -602, 15.5))], 1.0),
    ('S05_wumen_over', 16.0, 28, [             # a man's view of the gate, then up across its face, past the east corner of the gatehouse and out over the inner court
        (0.00, (-8.5, -598, 2.0), (1, Y['wu'], 18.5)),
        (0.20, (-7.0, -580, 3.4), (1.5, Y['wu'], 21)),
        (0.62, (31.0, -528, 27.0), (17, -455, 21)),
        (0.80, (38.5, -503, 32.5), (10, -400, 14)),
        (1.00, (37.0, -476, 34.0), (-3, Y['huangji_men'] - 20, 7))], 1.0),
    ('S06_huangji_plaza', 18.0, 26, [          # crane up the face of 皇極門, over its ridge (27 m) and down into the great court
        (0.00, (-16, Y['huangji_men'] - 46, 3.0), (0, Y['huangji_men'], 15)),
        (0.27, (-9, Y['huangji_men'] - 19, 32.5), (0, -170, 12)),
        (0.49, (-13, Y['huangji_men'] + 15, 32.0), (1, -122, 16)),
        (1.00, (-24, Y['huangji_men'] + 91, 8.6), (4, Y['huangji'], 19))], 1.0),
    ('S07_yulu_porch', 16.0, 30, [             # up the great stair by its west lane and along under the porch
        (0.00, (-10.0, -186, 1.9), (0, Y['huangji'], 18)),
        (0.45, (-5.4, -155, 3.4), (0, Y['huangji'], 17)),
        (0.74, (-5.8, -137, 10.6), (0.5, Y['huangji'] - 8, 15.6)),          # (over the heads of the stair's posts, not among them)
        (1.00, (-16.5, -130, 10.9), (2, Y['huangji'] - 15, 13.9))], 1.0),
    ('S08_over_three_halls', 16.0, 30, [       # past the three halls on the moon's side
        (0.00, (64, Y['huangji'] - 52, 42.0), (0, Y['zhongji'] - 6, 13)),
        (0.50, (50, Y['zhongji'] - 22, 27.0), (2, Y['zhongji'] + 32, 13)),
        (1.00, (35, Y['jianji'] + 22, 25.0), (-2, Y['qianqing_men'] + 18, 9))], 1.0),
    ('S09_qianqing', 16.0, 28, [               # rise over 乾清門 (ridge 17 m) onto the procession and the lantern archway
        (0.00, (-10, Y['qianqing_men'] - 31, 2.2), (0, Y['qianqing_men'], 8.5)),
        # (the archway is seen whole from over the gate, foot and all, and still whole when it goes out at the right, past the palace's last bay, as we
        # swing wide round it on the west: cut off by the lower edge and standing before the palace all the way down it was a shelf of lit crates)
        (0.38, (-11, Y['qianqing_men'] - 12, 21.5), (0.0, Y['qianqing'] - 8, 9.0)),
        (0.58, (-22.5, Y['qianqing_men'] + 7, 17.8), (-2.0, Y['qianqing'] - 6, 9.8)),
        (0.78, (-22.0, Y['qianqing_men'] + 20, 12.0), (-2.0, Y['qianqing'] - 4, 10.2)),
        (1.00, (-13.0, Y['qianqing_men'] + 31, 7.4), (1.0, Y['qianqing'] - 13, 9.4))], 1.0),
    ('S10_garden', 14.0, 30, [                 # behind the watch, between the old trees of the garden, then up over the wall of 1535 to the hall it shuts in
        (0.00, (-3.4, 288.5, 1.9), (0.8, 327, 4.3)),
        (0.42, (-3.3, 300.0, 2.2), (0.6, 329, 4.6)),
        (1.00, (-7.6, 312.6, 10.2), (1.0, Y['qinan'], 6.0))], 1.0),
    ('S11_wansui_finale', 20.0, 60, [          # and away, back over the hill: roof behind roof up the axis, from the north gate to the 午門
        (0.00, (-25, Y['wansui'] - 128, 49.0), (0.5, 392, 9.0)),
        (0.50, (-36, Y['wansui'] - 46, 70.0), (-2, 240, 8.0)),
        (1.00, (-46, Y['wansui'] + 40, 92.0), (-4, 122, 17.0))], 0.0),         # (and the first light comes into the picture over the city)
]


# The light of each shot: (azimuth of the moon from north, its height, its strength × LOOK, haze × LOOK, exposure in stops over LOOK, sky × LOOK[, first light in the east]).
# The moon stands where it stood over Beijing at the clock time beside it, on the night of 22-23 February 1644 (computed, in local mean time; it was
# exactly full at about 23:00): in the east as we come up the axis, high in the south-south-east on the porch of the great hall, south-west over the
# three halls, and low in the west before dawn for the last view from 萬歲山.  How strong it is, is chosen for the picture: near the ground the lanterns
# are the key and the moon fills; from the air a view is exposed for the snow.
SKY = {                                               # local mean time
    'S01_zhengyang_aerial': (91.3, 15.7, 2.3, 2.05, 0.28, 0.6, 0.0, 1.65, 8.5),  # 19:00; long shadows from the low moon, the town fading street by street into the frost
    'S02_qianbulang': (94.6, 19.4, 0.8, 1.7, 0.0, 0.85, 0.0, 1.5),            # 19:20; frost haze down the avenue, the gate at its end behind it
    'S03_chengtian': (98.7, 24.0, 0.85, 1.0, 0.0, 0.8, 0.0, 1.5),             # 19:45
    'S04_duanmen_aoshan': (103.1, 28.6, 0.51, 1.0, 0.0, 0.75, 0.0, 1.4),       # 20:10; the lantern mountain lights its square, and toward the camera the snow goes over to the moon
    'S05_wumen_over': (108.7, 34.0, 0.8, 1.55, 0.0, 0.7, 0, 1.85, 7.0),    # 20:40; air enough that the inner court lies behind the gate's deck, not on it
    'S06_huangji_plaza': (117.5, 40.9, 0.82, 1.3, -0.1, 0.75, 0.0, 1.7, 7.0),        # 21:20
    'S07_yulu_porch': (147.5, 54.7, 0.44, 1.0, -0.05, 0.9, 0.0, 1.5),           # 23:00, the moment of full moon
    'S08_over_three_halls': (239.7, 41.8, 1.62, 1.65, -0.4, 0.5, 0.0, 2.7, 9.0),  # 03:00; crisp shadows between the halls, blue but not black
    'S09_qianqing': (249.5, 34.0, 0.8, 1.3, -0.05, 0.7, 0.0, 2.4, 7.0),    # 03:45
    'S10_garden': (257.9, 25.9, 0.85, 1.0, 0.0, 0.8, 0.0, 1.6),               # 04:30
    'S11_wansui_finale': (272.3, 9.0, 1.0, 2.4, 0.2, 0.7, 60.0, 4.5, 7.0),    # 06:00, the sun nine degrees under the horizon: the last of the low moon on the western slopes, the first of the day on the eastern ones
}


# what the picture shows and when, for the captions of the cut (render/assemble.py)
CAPTIONS = {
    'S01_zhengyang_aerial': ('正陽門內　戌初', 'Inside the Front Gate of Beijing · 7 pm'),
    'S02_qianbulang': ('千步廊', 'The Thousand-Pace Gallery · 7.20 pm'),
    'S03_chengtian': ('承天門', 'The Gate of Heavenly Succession, today Tiananmen · 7.45 pm'),
    'S04_duanmen_aoshan': ('午門前　鰲山燈', 'The lantern mountain before the Meridian Gate · 8.10 pm'),
    'S05_wumen_over': ('午門', 'The Meridian Gate · 8.40 pm'),
    'S06_huangji_plaza': ('皇極門　皇極殿', 'The great court and the Hall of Imperial Supremacy · 9.20 pm'),
    'S07_yulu_porch': ('皇極殿　子初', 'The porch of the great hall · 11 pm, full moon'),
    'S08_over_three_halls': ('皇極殿　中極殿　建極殿', 'Over the three great halls · 3 am'),
    'S09_qianqing': ('乾清宮', 'The Palace of Heavenly Purity · 3.45 am'),
    'S10_garden': ('宮後苑', 'The palace garden · 4.30 am'),
    'S11_wansui_finale': ('萬歲山南望　卯正', 'From Prospect Hill · 6 am, first light'),
}


def sky_of(name):
    """(az, el, moon gain, haze, stops, sky gain, dawn, fill, mist) of a shot."""
    s = SKY.get(name, (env.MOON_AZ, env.MOON_EL, 1.0))
    return tuple(s) + (1.0, 0.0, 1.0, 0.0, 1.0, 0.0)[len(s) - 3:]


# the last shot has two lights of its own: the moon a hand above the hills in the west, spent and yellow with the smoke of the city, and the first of the
# day in the east.  (With the moon of the shots before it the western hips of every roof were sails of white paper, brighter than lamps and dawn together.)
LAST_LIGHT = {'S11_wansui_finale': dict(moon_col=(0.9, 0.8, 0.66), dawn_sun=2.6)}


# how strongly the lantern mountain shines on the snow round it, shot by shot (x look 'wash').  In its own shot it is what lights the square, gold at its foot
# and spent before it reaches us (with twice as much the snow outshone the mountain, right up to the lens); as we fly on from it toward the 午門 it is behind
# the lens, and with as much of it the snow under us was sand
WASH = {'S04_duanmen_aoshan': 0.75, 'S05_wumen_over': 0.65}

# how pale the air lies on the horizon (x look 'hor_band'), where one looks far out over the town: paler than the snow it covers, and the far ridge stands
# against it.  (As dark as over our heads, it was a dirty band between the roofs and the hills)
BAND = {'S01_zhengyang_aerial': 1.7, 'S05_wumen_over': 1.7, 'S08_over_three_halls': 2.6}


def bake_sky():
    """Key the moonlight, its disc, the sky's glow and level, the haze and the exposure at the first frame of
    every shot (held)."""
    sc = bpy.context.scene
    moon, disc = bpy.data.objects.get('Moon'), bpy.data.objects.get('MoonDisc')
    base = moon.data.get('base_moon', moon.data.energy)
    moon.data['base_moon'] = base
    nodes = [n for n in sc.world.node_tree.nodes if n.get('moon_dir')]
    domes = [n for n in sc.world.node_tree.nodes if n.get('sky_gain')]
    dawns = [n for n in sc.world.node_tree.nodes if n.get('dawn')]
    fills = [n for n in sc.world.node_tree.nodes if n.get('sky_fill')]
    bands = [(n, n.outputs[0].default_value) for n in sc.world.node_tree.nodes if n.get('sky_band')]
    comp = sc.compositing_node_group
    fogs = [(n, tuple(n.inputs[6].default_value)) for n in comp.nodes if n.get('fog')] if comp else []
    firsts = [(n, tuple(n['dawn_fog'])) for n in comp.nodes if n.get('dawn_fog') is not None] if comp else []
    hz = env.haze_group()
    hn = {k: hz.nodes[k].outputs[0] for k in ('air', 'low', 'mist')}
    mists = [(n, float(n['mist_fog'][0])) for n in comp.nodes if n.get('mist_fog') is not None] if comp else []
    opens = [(n, tuple(n['snow_open'])) for n in comp.nodes if n.get('snow_open') is not None] if comp else []
    fulls = [n for n in comp.nodes if n.get('snow_full')] if comp else []
    sky0 = opens[0][1][1] if opens else 0.27
    h0 = {k: s.default_value for k, s in hn.items()}
    e0 = sc.view_settings.exposure
    col0, dawn_ = tuple(moon.data.color), env.dawn_sun(0.0)
    glows = []
    for L in bpy.data.lights:
        if L.type == 'AREA' and '_wash_' in L.name:
            if L.get('base_wash') is None:
                L['base_wash'] = L.energy
            glows.append((L, L['base_wash']))
    for (name, f, n) in shot_frames():
        az, el, gain, haze, stops, dome, dawn, fill, mist = sky_of(name)
        md = env.moon_dir(az, el)
        moon.rotation_euler = md.to_track_quat('Z', 'Y').to_euler()
        moon.keyframe_insert('rotation_euler', frame=f)
        env.set_moon(md, f, power=env.sheet_light(base * gain, sky0 * dome, fill))
        moon.data.energy = base * gain
        moon.data.keyframe_insert('energy', frame=f)
        own = LAST_LIGHT.get(name, {})
        moon.data.color, dawn_.data.energy = own.get('moon_col', col0), own.get('dawn_sun', 0.0)
        moon.data.keyframe_insert('color', frame=f)
        dawn_.data.keyframe_insert('energy', frame=f)
        for L, v in glows:
            L.energy = v * WASH.get(name, 1.0)
            L.keyframe_insert('energy', frame=f)
        if disc:
            disc.location = md * disc.location.length
            disc.rotation_euler = (-md).to_track_quat('-Z', 'Y').to_euler()
            disc.keyframe_insert('location', frame=f)
            disc.keyframe_insert('rotation_euler', frame=f)
        for nd in nodes:
            nd.inputs[1].default_value = tuple(md)
            nd.inputs[1].keyframe_insert('default_value', frame=f)
        for k, s in hn.items():
            s.default_value = mist if k == 'mist' else h0[k] * haze
            s.keyframe_insert('default_value', frame=f)
        # the sky dome - its light and what the camera sees of it - and the haze, which has its colour
        for nd, v in [(q, dome) for q in domes] + [(q, dawn) for q in dawns] + [(q, fill) for q in fills]:
            nd.outputs[0].default_value = v
            nd.outputs[0].keyframe_insert('default_value', frame=f)
        pale = BAND.get(name, 1.0)
        for nd, v in bands:
            nd.outputs[0].default_value = v * pale
            nd.outputs[0].keyframe_insert('default_value', frame=f)
        for nd, c in fogs:
            nd.inputs[6].default_value = (*(v * dome * pale for v in c[:3]), 1.0)
            nd.inputs[6].keyframe_insert('default_value', frame=f)
        for nd, c in firsts:
            nd.inputs[6].default_value = (*(v * dome * dawn for v in c), 1.0)
            nd.inputs[6].keyframe_insert('default_value', frame=f)
        for nd, m0 in mists:
            nd.inputs[6].default_value = (*env.mist_light(m0 * gain, el), 1.0)
            nd.inputs[6].keyframe_insert('default_value', frame=f)
        for nd, (m0, s0) in opens:
            for i, v in enumerate(env.open_snow(m0 * gain, el, s0 * dome, fill)):
                nd.inputs[i + 1].default_value = v
                nd.inputs[i + 1].keyframe_insert('default_value', frame=f)
        for nd in fulls:
            nd.inputs[1].default_value = env.SNOW_BRIGHT[0] / 2.0 ** (e0 + stops)
            nd.inputs[1].keyframe_insert('default_value', frame=f)
        sc.view_settings.exposure = e0 + stops
        sc.keyframe_insert('view_settings.exposure', frame=f)
    for k, s in hn.items():
        s.default_value = h0[k]
    for nd, v in [(q, 1.0) for q in domes] + [(q, 0.0) for q in dawns] + [(q, 1.0) for q in fills] + bands:
        nd.outputs[0].default_value = v
    for nd, c in fogs:
        nd.inputs[6].default_value = c
    for nd, c in firsts:
        nd.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
    sc.view_settings.exposure = e0
    moon.data.color, dawn_.data.energy = col0, 0.0
    for L, v in glows:
        L.energy = v
    seen = set()
    for idb in (moon, moon.data, dawn_.data, disc, sc.world.node_tree, hz, env.moon_group(), sc, comp, *(L for L, _ in glows)):
        act = idb and idb.animation_data and idb.animation_data.action
        if act and act.name not in seen:
            seen.add(act.name)
            for fc in _fcurves(act):
                for k in fc.keyframe_points:
                    k.interpolation = 'CONSTANT'


def free_sky():
    """Drop the baked moon, sky, haze and exposure keys, so look.apply can light a one-off view."""
    moon, disc = bpy.data.objects.get('Moon'), bpy.data.objects.get('MoonDisc')
    base = moon.data.get('base_moon')
    sc = bpy.context.scene
    for idb in (moon, moon.data, bpy.data.lights.get('Dawn'), disc, sc.world.node_tree, *(bpy.data.node_groups.get(k) for k in ('FC_Haze', 'FC_Moon', 'FC_Comp')), sc):
        if idb and idb.animation_data:
            idb.animation_data_clear()
    for L in bpy.data.lights:
        if L.get('base_wash') is not None:
            L.animation_data_clear()
            L.energy = L['base_wash']
    if base:
        moon.data.energy = base


def ease(u):
    return u * u * (3 - 2 * u)


def through(us, P, u):
    """Points P passed at the times us: a smooth curve without a jolt at any of them, which between two of them never swings out
    past either (cubic, with the tangents of Fritsch and Butland) - so a camera set to rise does not duck first."""
    P = np.asarray(P, float)
    if len(P) == 1:
        return P[0]
    h = np.diff(us)[:, None]
    d = np.diff(P, axis=0) / h
    m = np.empty_like(P)
    if len(P) == 2:
        m[:] = d
    else:
        a, b = d[:-1], d[1:]
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = a * b > 0
        m[1:-1] = np.where(same, (w1 + w2) / np.where(same, w1 / np.where(same, a, 1.0) + w2 / np.where(same, b, 1.0), 1.0), 0.0)
        for e, h0, h1, d0, d1 in ((0, h[0], h[1], d[0], d[1]), (-1, h[-1], h[-2], d[-1], d[-2])):
            v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            v = np.where(v * d0 <= 0, 0.0, np.where((d0 * d1 <= 0) & (np.abs(v) > 3 * np.abs(d0)), 3 * d0, v))
            m[e] = v
    k = int(np.clip(np.searchsorted(us, u, side='right') - 1, 0, len(P) - 2))
    t = (u - us[k]) / h[k, 0]
    return ((1 + 2 * t) * (1 - t) ** 2) * P[k] + t * (1 - t) ** 2 * h[k] * m[k] + t * t * (3 - 2 * t) * P[k + 1] + t * t * (t - 1) * h[k] * m[k + 1]


def shot_eval(shot, u):
    name, dur, lens, keys, _ = shot
    us = np.array([k[0] for k in keys])
    return through(us, [k[1] for k in keys], ease(u)), through(us, [k[2] for k in keys], ease(u)), lens


def low_path(height=16.0, step=24):
    """Where the tour's camera passes within `height` metres of the ground: (n, 3) points along it."""
    P = [shot_eval(s, u)[0] for s in SHOTS for u in np.linspace(0, 1, frames_for(s) // step + 2)]
    return np.array([p for p in P if p[2] < height])


def frames_for(shot):
    return int(round(shot[1] * FPS))


def timeline():
    """List of (shot_index, frame_start, n_frames) on the edit timeline (handles appended)."""
    out = []
    f = 1
    for i, s in enumerate(SHOTS):
        n = frames_for(s)
        out.append((i, f, n))
        f += n
    return out


def cam_matrix(cam, tgt, roll=0.0):
    d = Vector(tgt) - Vector(cam)
    q = d.to_track_quat('-Z', 'Y')
    M = q.to_matrix().to_4x4()
    M.translation = Vector(cam)
    return M


def _float(i, j, z):
    """A camera carried by people is never quite still: a slow drift of a centimetre and a few hundredths of a degree, less
    of it from the crane.  (offset of the camera in metres, of its aim in radians: each to the right and up)"""
    t = j / FPS + 17.3 * i
    a = [sum(m * math.sin(2 * math.pi * hz * t + 1.7 * k + p) for m, hz, p in ((1.0, 0.13, 0.4), (0.6, 0.31, 2.1), (0.3, 0.57, 4.4))) for k in range(4)]
    g = 0.35 + 0.65 * (1.0 - ease(min(max((z - 12.0) / 20.0, 0.0), 1.0)))
    return [0.008 * g * v for v in a[:2]] + [math.radians(0.045) * g * v for v in a[2:]]


def camera_at(i, j):
    """Camera, target and lens at frame j (from 0) of shot i; past its end, through the handle, it keeps the speed it had."""
    s = SHOTS[i]
    n = frames_for(s)
    u = j / max(n - 1, 1)
    cam, tgt, ln = shot_eval(s, min(u, 1.0))
    if u > 1.0:
        c1, t1, _ = shot_eval(s, 1.0 - 1.0 / n)
        ex = (min(u, 1.0 + HANDLE / max(n, 1)) - 1.0) * n
        cam, tgt = cam + (cam - c1) * ex, tgt + (tgt - t1) * ex
    d = tgt - cam
    right = np.array([d[1], -d[0], 0.0]) / max(math.hypot(d[0], d[1]), 1e-6)
    x, y, yaw, pitch = _float(i, j, cam[2])
    move = right * x + np.array([0.0, 0.0, y])
    return cam + move, tgt + move + np.linalg.norm(d) * (right * yaw + np.array([0.0, 0.0, pitch])), ln


def baked_path():
    """camera_path() as it stands in the open scene, where somebody may have moved the camera by hand."""
    ob = bpy.data.objects['TourCam']
    n = sum(k for _, _, k in shot_frames())
    val = {('location', a): np.full(n, ob.location[a]) for a in range(3)}
    val.update({('rotation_euler', a): np.full(n, ob.rotation_euler[a]) for a in range(3)})
    val['lens', 0] = np.full(n, ob.data.lens)
    seen = set()
    for idb in (ob, ob.data):
        act = idb.animation_data and idb.animation_data.action
        if act and act.name not in seen:
            seen.add(act.name)
            for fc in _fcurves(act):
                if (fc.data_path, fc.array_index) in val:
                    val[fc.data_path, fc.array_index] = np.array([fc.evaluate(f) for f in range(1, n + 1)])
    out = {}
    for j in range(n):
        M = Euler([val['rotation_euler', a][j] for a in range(3)], 'XYZ').to_matrix()
        out[j + 1] = [[round(float(v), 7) for v in M[r]] + [round(float(val['location', r][j]), 7)] for r in range(3)] + [float(val['lens', 0][j])]
    return out


def rebake():
    """Camera, light and grade of every shot anew from today's fc/shots.py and fc/look.py, in a scene built with older ones."""
    from . import look
    free_sky()
    look.apply()
    bpy.context.scene.timeline_markers.clear()
    setup()


def camera_path():
    """{frame: [camera to world, three rows of four; lens in mm]} for the whole tour, for render/inbetween.py."""
    out = {}
    for i, (_, f, n) in enumerate(shot_frames()):
        for j in range(n):
            cam, tgt, ln = camera_at(i, j)
            M = cam_matrix(cam, tgt)
            out[f + j] = [[round(v, 7) for v in M[r]] for r in range(3)] + [ln]
    return out


def setup(bake=True):
    """Create the tour camera; bake all shots to keyframes on one camera, one after another
    (each shot renders HANDLE extra frames past its end for dissolves)."""
    sc = bpy.context.scene
    ob = env.camera('TourCam', 30.0)
    ob.data.dof.use_dof = False
    sc.frame_start = 1
    if not bake:
        return ob
    f = 1
    markers = []
    locs, rots, lens = [], [], []
    for i, s in enumerate(SHOTS):
        n = frames_for(s) + (HANDLE if s[4] > 0 else 0)
        markers.append((s[0], f))
        for j in range(n):
            cam, tgt, ln = camera_at(i, j)
            M = cam_matrix(cam, tgt)
            locs.append(tuple(M.translation))
            rots.append(tuple(M.to_euler('XYZ')))
            lens.append(ln)
        f += n
    sc.frame_end = f - 1
    # write keyframes quickly through fcurves
    ob.animation_data_clear()
    ob.location = locs[0]
    ob.rotation_euler = rots[0]
    for idx, attr in enumerate(('location', 'rotation_euler')):
        data = locs if attr == 'location' else rots
        # unwrap euler angles for continuity
        arr = np.array(data)
        if attr == 'rotation_euler':
            arr = np.unwrap(arr, axis=0)
        for ax in range(3):
            ob.keyframe_insert(attr, index=ax, frame=1)
    act = ob.animation_data.action
    fcs = _fcurves(act)
    for fc in fcs:
        path, ax = fc.data_path, fc.array_index
        if path not in ('location', 'rotation_euler'):
            continue
        arr = np.array(locs if path == 'location' else rots)
        if path == 'rotation_euler':
            arr = np.unwrap(arr, axis=0)
        vals = arr[:, ax]
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(vals))
        co = np.empty(2 * len(vals))
        co[0::2] = np.arange(1, len(vals) + 1)
        co[1::2] = vals
        fc.keyframe_points.foreach_set('co', co)
        fc.keyframe_points.foreach_set('interpolation', [1] * len(vals))  # LINEAR
        fc.update()
    # lens
    cam = ob.data
    cam.lens = lens[0]
    cam.keyframe_insert('lens', frame=1)
    for fc in _fcurves(cam.animation_data.action):
        if fc.data_path != 'lens':
            continue  # 5.x: object and camera data can share one slotted action
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(lens))
        co = np.empty(2 * len(lens))
        co[0::2] = np.arange(1, len(lens) + 1)
        co[1::2] = lens
        fc.keyframe_points.foreach_set('co', co)
        fc.keyframe_points.foreach_set('interpolation', [1] * len(lens))
        fc.update()
    for nm, fr in markers:
        m = sc.timeline_markers.new(nm, frame=fr)
    bake_sky()
    return ob


def _fcurves(act):
    """Blender 4.4+/5.x layered actions: collect fcurves from all channelbags."""
    try:
        return list(act.fcurves)
    except Exception:
        pass
    out = []
    for layer in act.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                out += list(cb.fcurves)
    return out


def shot_frames():
    """Return [(name, first_frame, n_frames_incl_handles)] matching setup()."""
    f = 1
    out = []
    for s in SHOTS:
        n = frames_for(s) + (HANDLE if s[4] > 0 else 0)
        out.append((s[0], f, n))
        f += n
    return out
