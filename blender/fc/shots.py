"""Camera tour: 11 shots, 3 minutes at 24 fps.  Each shot is a smooth spline through
camera positions and look-at targets with eased timing.  Shots are baked to one
camera as keyframes (frame 1 .. N) so the .blend renders with `blender -b -a`."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix
from . import env
from .site import Y

FPS = 24
HANDLE = 12  # extra frames rendered at each shot end for dissolves

# (name, seconds, lens, [(u, cam_xyz, target_xyz)], dissolve_out_s)
SHOTS = [
    ('S01_zhengyang_aerial', 16.0, 32, [
        (0.00, (0, Y['zhengyang'] - 260, 120), (0, Y['zhengyang'] + 400, 20)),
        (0.55, (0, Y['zhengyang'] - 60, 95), (0, Y['daming'] + 300, 10)),
        (1.00, (0, Y['zhengyang'] + 120, 70), (0, Y['tianjie'] + 120, 12))], 1.0),
    ('S02_qianbulang', 14.0, 30, [            # down onto the 天街 and in among a lantern procession going under its archway
        (0.00, (-2.6, Y['daming'] + 84, 6.6), (-0.6, Y['daming'] + 330, 4.6)),
        (0.50, (-3.5, Y['daming'] + 107, 3.7), (-2.4, Y['daming'] + 245, 4.6)),
        (1.00, (-3.9, Y['daming'] + 125, 2.6), (-3.3, Y['daming'] + 235, 5.0))], 1.0),
    ('S03_chengtian', 16.0, 28, [
        (0.00, (-48, Y['wai_jinshui'] - 70, 4.0), (0, Y['chengtian'], 16)),
        (0.50, (-20, Y['wai_jinshui'] - 30, 8.0), (0, Y['chengtian'], 20)),
        (1.00, (18, Y['wai_jinshui'] - 8, 26.0), (0, Y['chengtian'] + 10, 24))], 1.0),
    ('S04_duanmen_aoshan', 18.0, 30, [
        (0.00, (0, Y['duan'] + 30, 6.0), (0, -620, 12)),
        (0.45, (-10, -700, 10.0), (0, -628, 12)),
        (1.00, (0, -660, 48.0), (0, Y['wu'], 30))], 1.0),
    ('S05_wumen_over', 16.0, 28, [
        (0.00, (0, -596, 40.0), (0, Y['wu'], 30)),
        (0.45, (0, -500, 52.0), (0, -400, 10)),
        (1.00, (0, -420, 20.0), (0, Y['huangji_men'], 12))], 1.0),
    ('S06_huangji_plaza', 18.0, 26, [          # crane up the face of 皇極門 and over its ridge (27 m)
        (0.00, (0, Y['huangji_men'] - 62, 11.0), (0, Y['huangji_men'], 17)),
        (0.40, (0, Y['huangji_men'] - 12, 34.0), (0, Y['huangji'], 20)),
        (1.00, (0, Y['santai_s'] - 70, 26.0), (0, Y['huangji'], 22))], 1.0),
    ('S07_yulu_porch', 16.0, 30, [
        (0.00, (-3, Y['santai_s'] - 30, 3.0), (0, Y['huangji'], 16)),
        (0.50, (-2, Y['santai_s'] + 2, 10.5), (0, Y['huangji'], 16)),
        (1.00, (-8, Y['huangji'] - 26, 11.0), (2, Y['huangji'] - 18, 15.5))], 1.0),
    ('S08_over_three_halls', 16.0, 30, [
        (0.00, (30, Y['huangji'] - 40, 46.0), (0, Y['zhongji'], 20)),
        (0.50, (12, Y['zhongji'], 48.0), (0, Y['qianqing_men'], 10)),
        (1.00, (0, Y['jianji'] + 40, 30.0), (0, Y['qianqing'], 16))], 1.0),
    ('S09_qianqing', 16.0, 28, [               # rise over 乾清門 (ridge 17 m) onto the procession and the lantern archway
        (0.00, (0, Y['qianqing_men'] - 26, 3.5), (0, Y['qianqing_men'], 8)),
        (0.40, (0, Y['qianqing_men'] - 12, 21.0), (0, Y['qianqing'], 12)),
        (0.70, (-5, Y['qianqing_men'] + 4, 18.5), (0.5, Y['qianqing'] - 3, 11.5)),
        (1.00, (-12, Y['qianqing_men'] + 11, 9.8), (1.5, Y['qianqing'] - 13, 9.2))], 1.0),
    ('S10_garden', 14.0, 30, [                 # down the garden allée between the old trees
        (0.00, (0, 292, 3.5), (0, Y['qinan'], 7)),
        (0.50, (0, 316, 5.5), (0, Y['qinan'], 9)),
        (1.00, (0, 330, 18.0), (0, 480, 18))], 1.0),
    ('S11_wansui_finale', 20.0, 38, [
        (0.00, (0, Y['wansui'] - 60, 52.0), (0, 300, -18)),
        (0.50, (0, Y['wansui'] - 10, 62.0), (0, 0, -63)),
        (1.00, (0, Y['wansui'] + 40, 80.0), (0, -200, -85))], 0.0),
]


# where the moon stands in each shot: (azimuth from north, elevation, key strength).  The tour is one
# night: the full moon of the fifteenth is two hours up in the east as we come up the axis, raking
# across the courts; it has passed into the south-west by the inner court, and hangs low in the west
# before dawn over the last view from 萬歲山 - from where, looking south, a moon in the south-east
# would leave every roof dark.
# Fourth and fifth figures: how thick the haze lies (1 = LOOK), and exposure in stops over LOOK - from
# the air a view is exposed for the snow.
SKY = {
    'S01_zhengyang_aerial': (93.0, 15.0, 1.5, 1.5, 0.15),
    'S02_qianbulang': (96.0, 17.0, 1.5),
    'S03_chengtian': (99.0, 19.0, 1.4),
    'S04_duanmen_aoshan': (102.0, 21.0, 1.2),
    'S05_wumen_over': (105.0, 22.0, 1.35, 1.2, 0.05),
    'S06_huangji_plaza': (110.0, 23.0, 1.35),
    'S07_yulu_porch': (147.0, 25.0, 1.25),            # (round to the south-south-east: through the porch columns)
    'S08_over_three_halls': (222.0, 30.0, 1.3, 1.5, 0.1),
    'S09_qianqing': (232.0, 27.0, 1.15),
    'S10_garden': (248.0, 24.0, 1.3),
    'S11_wansui_finale': (281.0, 18.0, 1.9, 1.6, 0.15),
}


def sky_of(name):
    """(az, el, gain, haze, stops) of a shot."""
    s = SKY.get(name, (env.MOON_AZ, env.MOON_EL, 1.0))
    return tuple(s) + (1.0, 0.0)[len(s) - 3:]


def bake_sky():
    """Key the moonlight, its disc, the sky's glow, the haze and the exposure at the first frame of
    every shot (held)."""
    sc = bpy.context.scene
    moon, disc = bpy.data.objects.get('Moon'), bpy.data.objects.get('MoonDisc')
    base = moon.data.get('base_moon', moon.data.energy)
    moon.data['base_moon'] = base
    nodes = [n for n in sc.world.node_tree.nodes if n.get('moon_dir')]
    hz = env.haze_group()
    hn = {k: hz.nodes[k].outputs[0] for k in ('air', 'low')}
    h0 = {k: s.default_value for k, s in hn.items()}
    e0 = sc.view_settings.exposure
    for (name, f, n) in shot_frames():
        az, el, gain, haze, stops = sky_of(name)
        md = env.moon_dir(az, el)
        moon.rotation_euler = md.to_track_quat('Z', 'Y').to_euler()
        moon.keyframe_insert('rotation_euler', frame=f)
        moon.data.energy = base * gain
        moon.data.keyframe_insert('energy', frame=f)
        if disc:
            disc.location = md * disc.location.length
            disc.rotation_euler = (-md).to_track_quat('-Z', 'Y').to_euler()
            disc.keyframe_insert('location', frame=f)
            disc.keyframe_insert('rotation_euler', frame=f)
        for nd in nodes:
            nd.inputs[1].default_value = tuple(md)
            nd.inputs[1].keyframe_insert('default_value', frame=f)
        for k, s in hn.items():
            s.default_value = h0[k] * haze
            s.keyframe_insert('default_value', frame=f)
        sc.view_settings.exposure = e0 + stops
        sc.keyframe_insert('view_settings.exposure', frame=f)
    for k, s in hn.items():
        s.default_value = h0[k]
    sc.view_settings.exposure = e0
    seen = set()
    for idb in (moon, moon.data, disc, sc.world.node_tree, hz, sc):
        act = idb and idb.animation_data and idb.animation_data.action
        if act and act.name not in seen:
            seen.add(act.name)
            for fc in _fcurves(act):
                for k in fc.keyframe_points:
                    k.interpolation = 'CONSTANT'


def free_sky():
    """Drop the baked moon, haze and exposure keys, so look.apply can light a one-off view."""
    moon, disc = bpy.data.objects.get('Moon'), bpy.data.objects.get('MoonDisc')
    base = moon.data.get('base_moon')
    sc = bpy.context.scene
    for idb in (moon, moon.data, disc, sc.world.node_tree, bpy.data.node_groups.get('FC_Haze'), sc):
        if idb and idb.animation_data:
            idb.animation_data_clear()
    if base:
        moon.data.energy = base


def ease(u):
    return u * u * (3 - 2 * u)


def catmull(P, u):
    """Centripetal-ish Catmull-Rom through points P at parameter u in [0,1] (uniform knots)."""
    P = np.asarray(P, float)
    n = len(P)
    if n == 1:
        return P[0]
    if n == 2:
        return P[0] * (1 - u) + P[1] * u
    seg = min(int(u * (n - 1)), n - 2)
    t = u * (n - 1) - seg
    p0 = P[max(seg - 1, 0)]
    p1 = P[seg]
    p2 = P[seg + 1]
    p3 = P[min(seg + 2, n - 1)]
    if seg == 0:
        p0 = 2 * p1 - p2
    if seg + 2 > n - 1:
        p3 = 2 * p2 - p1
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def shot_eval(shot, u):
    name, dur, lens, keys, _ = shot
    us = np.array([k[0] for k in keys])
    # map eased u through the key parameter spacing
    ue = ease(u) if len(keys) > 1 else 0
    # remap: keys are at us; find equivalent uniform-knot parameter
    k = np.interp(ue, us, np.linspace(0, 1, len(keys)))
    cam = catmull([kk[1] for kk in keys], k)
    tgt = catmull([kk[2] for kk in keys], k)
    return cam, tgt, lens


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
            u = min(j / max(frames_for(s) - 1, 1), 1.0 + HANDLE / max(frames_for(s), 1))
            uc = min(u, 1.0)
            cam, tgt, ln = shot_eval(s, uc)
            if u > 1.0:  # continue with the end velocity for handles
                c2, t2, _ = shot_eval(s, 1.0)
                c1, t1, _ = shot_eval(s, 1.0 - 1.0 / frames_for(s))
                ex = (u - 1.0) * frames_for(s)
                cam = c2 + (c2 - c1) * ex
                tgt = t2 + (t2 - t1) * ex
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
