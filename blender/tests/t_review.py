"""Render the fixed review views: python t_review.py <blend> <outdir> [w h spp] [views=a,b] [expo=x]

vary=tag:key=value,key=value;tag2:...  renders every view once more per tag with those look
parameters changed (gain=x multiplies the moon of that view), as <view>_<tag>.png.

raw=1 also writes what the grade is made from - <view>_image, _colour, _haze and _sky .exr - so that a
grade can be tried on it in seconds (tests/t_grade.py)."""
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
from mathutils import Vector
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
blend, outdir = args[:2]
pos = [a for a in args[2:] if '=' not in a]
kw = dict(a.split('=', 1) for a in args[2:] if '=' in a)
w, h, spp = (int(pos[0]), int(pos[1]), int(pos[2])) if len(pos) >= 3 else (960, 540, 16)
# each view is a moment of the film - (shot, how far through it) - or a place of its own, lit as that shot and with its people where they are then
MOMENTS = {'v1_wumen': ('S05', 0.0), 'v2_plaza': ('S06', 1.0), 'v3_porch': ('S07', 1.0), 'v4_aerial': ('S08', 0.35), 'v5_roofs': ('S08', 0.5),
           'v6_wansui': ('S11', 0.5), 'v7_aoshan': ('S04', 0.52), 'v8_qianbu': ('S02', 1.0)}
VIEWS = {'v4_aerial': ((260, -560, 170), (0, -130, 5), 40)}
# (a view that is no frame of the film has a light of its own: that shot's sky with these for its moon, haze, fill and mist - from up there a harder moon)
OWN = {'v4_aerial': {2: 2.2, 7: 2.7, 8: 15.0}}
if 'cam' in kw:                                   # a one-off view: cam=x,y,z tgt=x,y,z lens=.. name=..
    VIEWS[kw.get('name', 'custom')] = (tuple(map(float, kw['cam'].split(','))), tuple(map(float, kw['tgt'].split(','))),
                                       float(kw.get('lens', 30)))
    kw['views'] = kw.get('name', 'custom')
addon_utils.enable('cycles', default_set=True)
from fc import look, city, shots, env, cull  # noqa: F401,E402  (city registers its material factories)
LIKE, AT = {v: k for v, (k, u) in MOMENTS.items()}, {v: u for v, (k, u) in MOMENTS.items()}
for v, (k, u) in MOMENTS.items():
    if v not in VIEWS:
        VIEWS[v] = shots.shot_eval(next(q for q in shots.SHOTS if q[0].startswith(k)), u)
sel = kw['views'].split(',') if 'views' in kw else list(MOMENTS)
lk = {k[5:]: v for k, v in kw.items() if k.startswith('look.')}
SKY = {v: next(shots.sky_of(n) for n in shots.SKY if n.startswith(k)) for v, k in LIKE.items()}
LIT = {v: next(n for n in shots.SKY if n.startswith(k)) for v, k in LIKE.items()}
for v, q in OWN.items():
    SKY[v] = tuple(q.get(i, x) for i, x in enumerate(SKY[v]))
if 'like' in kw:                                  # light a one-off view as a given shot
    SKY[sel[0]] = next(shots.sky_of(n) for n in shots.SKY if n.startswith(kw['like']))
    LIT[sel[0]] = next(n for n in shots.SKY if n.startswith(kw['like']))
FRAME = {v: next(f + int(round(AT[v] * (n - 1))) for (nm, f, n) in shots.shot_frames() if nm.startswith(k)) for v, k in LIKE.items()}
if 'like' in kw:
    FRAME[sel[0]] = next(f + int(round(float(kw.get('at', 0.5)) * (n - 1))) for (nm, f, n) in shots.shot_frames() if nm.startswith(kw['like']))


def load():
    """A fresh copy of the scene, its camera freed from the film (each view is stripped of what it cannot see: whole=1 to keep all)."""
    bpy.ops.wm.open_mainfile(filepath=blend)
    addon_utils.enable('cycles', default_set=True)
    sc = bpy.context.scene
    if 'remat' in kw:                              # (remat=haze: the air's shader group; other names: materials)
        names = kw['remat'].split(',')
        if 'haze' in names:
            env.haze_group(fresh=True)
        look.rebuild_materials([n for n in names if n != 'haze'])
    shots.free_sky()
    P0 = look.apply(**lk)
    env.light_sampling(sc.world)
    sc.timeline_markers.clear()                   # (they would hand the view back to the film's camera)
    cam = sc.camera
    cam.animation_data_clear()
    if cam.data.animation_data:
        cam.data.animation_data_clear()
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.cycles.samples = spp
    if 'expo' in kw:
        sc.view_settings.exposure = float(kw['expo'])
    return sc, cam, P0


os.makedirs(outdir, exist_ok=True)
vary = [('', {})]
for v in filter(None, kw.get('vary', '').split(';')):
    tag, ov = v.split(':')
    vary.append((tag, dict(q.split('=', 1) for q in re.split(r',(?=[a-z_]+=)', ov))))
if 'novar0' in kw:
    vary = vary[1:]
at = lit = None
for name, (tag, ov) in ((n, v) for n in sel for v in vary):
    loc, tgt, lens = VIEWS[name]
    fresh = name != at
    if fresh:
        sc, cam, P0 = load()
        at, lit = name, None
        if name in FRAME:
            sc.frame_set(FRAME[name])
    sc.camera = cam
    cam.location = loc
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    env.set_pixel(sc)
    sky = SKY.get(name, (P0['moon_az'], P0['moon_el'], 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0))
    if 'look.moon_az' in kw:
        sky = (P0['moon_az'], P0['moon_el'], 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0)
    ov = dict(ov)
    g, hz = float(ov.pop('gain', 1.0)), float(ov.pop('haze', 1.0))
    sky = (sky[0], sky[1], sky[2] * g, sky[3] * hz, sky[4], sky[5], sky[6], sky[7], sky[8], tuple(sorted(ov.items())))
    if sky != lit:
        q = {**lk, 'moon_az': sky[0], 'moon_el': sky[1], 'moon': P0['moon'] * sky[2], 'haze_air': P0['haze_air'] * sky[3],
             'haze_low': P0['haze_low'] * sky[3], **ov}
        q['exposure'] = float(q.get('exposure', P0['exposure'])) + sky[4]
        q['sky'] = float(q.get('sky', P0['sky'])) * sky[5]
        q.setdefault('dawn', sky[6])
        q.setdefault('fill', sky[7])
        q.setdefault('haze_mist', sky[8])
        q.setdefault('wash', P0['wash'] * shots.WASH.get(LIT.get(name), 1.0))
        q.setdefault('hor_band', P0['hor_band'] * shots.BAND.get(LIT.get(name), 1.0))
        for k_, v_ in shots.LAST_LIGHT.get(LIT.get(name), {}).items():
            q[k_] = ov.get(k_, v_)
        look.apply(**q)
        if 'expo' in kw:
            sc.view_settings.exposure = float(kw['expo'])
        lit = sky
    if fresh and kw.get('whole') != '1':          # whole=1 keeps everything, whole=view all that is in the field of view, walls or no walls
        cull.WALLS = 'whole' not in kw
        cull.for_camera(sky[0], sky[1])
    if kw.get('groups') == '1':                   # the light of each kind of lamp by itself, to balance them in tests/t_grade.py
        G = env.lamp_groups(sc)
        for g, obs in G.items():
            print('GROUP', g, len(obs), ' '.join(obs[:6]), flush=True)
        env.raw_layers(sc, outdir, name, list(G))
    elif kw.get('raw') == '1':
        env.raw_layers(sc, outdir, name)
    sc.render.filepath = os.path.join(outdir, name + (f'_{tag}' if tag else '') + '.png')
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print('VIEW', name, tag, round(time.time() - t0, 1), flush=True)
    # alt=Transform|Look|exposure;...  re-save the same render under other view settings
    if 'alt' in kw:
        vs = sc.view_settings
        keep = (vs.view_transform, vs.look, vs.exposure)
        for j, spec in enumerate(kw['alt'].split(';')):
            tr, lk_, ex = (spec.split('|') + ['', '', ''])[:3]
            vs.view_transform = tr or keep[0]
            vs.look = lk_ or 'None'
            vs.exposure = float(ex) if ex else keep[2]
            bpy.data.images['Render Result'].save_render(os.path.join(outdir, f'{name}_alt{j}.png'), scene=sc)
        vs.view_transform, vs.look, vs.exposure = keep
