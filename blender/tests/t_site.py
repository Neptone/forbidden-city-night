"""Part of the palace under moonlight, without the city: quicker than a full build for checking how
buildings stand and join.

  python t_site.py <outdir> [spp=12] [res=960x540] [what=court,inner,...] [az=125] [el=25] [like=S11]
                   view=name:cx,cy,cz:tx,ty,tz:lens [view=...]

what: court = the three great halls, their terrace, galleries and gates; inner, side, que, arch, huts
(fc/ming.py); walls = the palace wall, its towers and side gates; moat = moat and ground; terrain; garden;
wumen; south; jinshui = the stream before the 皇極門 (with moat, whose ground is cut for it); fill = the side courts; lanterns; people; bake = the snow maps, drifts and prints.
view=name:S01@0.4 takes the film's own camera at that point of the shot.  like=S11 lights it as that shot of the film; frame=N puts the people where they are on that frame."""
import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import addon_utils
from mathutils import Vector

out = sys.argv[1]
args = [a.split('=', 1) for a in sys.argv[2:]]
kw = {k: v for k, v in args if k != 'view'}
views = [v.split(':') for k, v in args if k == 'view']
what = kw.get('what', 'court').split(',')
os.environ['FC_MAP'] = 'shade_' + os.path.basename(os.path.normpath(out))      # so that two of these can run side by side
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
from fc import tex, mats, site, env, look, hall, ming, dressing   # noqa: E402
from fc.core import coll, MB   # noqa: E402

t0 = time.time()
tex.build_all()
mats.reset()
hall.reset()
root = coll('T')
H, gates = {}, {}
if 'court' in what:
    H = site.build_halls(coll('Axis', root))
    site.corridors(coll('Corridors', root))
    site.santai(coll('Axis', root))
    site.hall_platforms(coll('Axis', root), H)
    H.update(ming.halls_court(root))
if 'jinshui' in what:
    site.jinshui_inner(coll('Axis', root))
if 'inner' in what or 'arch' in what:
    H.update(ming.inner_court(root))
if 'side' in what:
    H.update(ming.side_palaces(root))
if 'que' in what:
    H.update(ming.que_gates(root))
if 'huts' in what:
    ming.guard_huts(root)
if 'huts' in what or 'walls' in what:
    site.palace_wall(coll('Walls', root))
if 'walls' in what:
    site.corner_towers(coll('Corner', root))
    gates.update(site.side_gates(coll('Gates', root)))
if 'wumen' in what:
    H['wumen'] = gates['wumen'] = site.wumen(coll('Wumen', root))
if 'south' in what:
    S = site.south_axis(coll('South', root))
    gates.update({'duan': S['duan'], 'chengtian': S['chengtian']})
    H.update({k: v for k, v in S.items() if k.startswith(('qianbu_', 'chaofang_'))})
if 'zhengyang' in what:
    site.zhengyang(coll('Zhengyang', root))
if 'fill' in what:
    site.palace_fill(coll('Fill', root))
if 'garden' in what:
    site.garden(coll('Garden', root))
if 'terrain' in what:
    site.terrain(coll('Terrain', root))
if 'arch' in what:
    from fc import caifang
    caifang.stand('Paifang', 0.0, 124.8, 1.5, root)
if 'lanterns' in what:
    site.festival(root, H, gates)
if 'people' in what:
    from fc import people
    people.populate(root, site.Y)
    dressing.braziers('Braziers', site.BRAZIERS, coll('Festival_fire', root))
if 'moat' in what:
    site.moat_and_ground(coll('Ground', root))
    if 'city' in what:
        site.city(coll('City', root))
else:
    mb = MB()
    site.paving(mb, -430, -640, 430, 560, 0.0, 0)
    mb.obj('Ground', site.M_mat(['pave']), root)
print(f'[t_site] geometry {time.time() - t0:.1f}s')
env.moon()
w, h = (int(v) for v in kw.get('res', '960x540').split('x'))
env.render_settings('CYCLES', (w, h), samples=int(kw.get('spp', 12)))
lk = {k[5:]: v for k, v in kw.items() if k.startswith('look.')}
if 'like' in kw:
    from fc import shots
    az, el, gain, haze, stops, dome, dawn, fill, mist = next(shots.sky_of(n) for n in shots.SKY if n.startswith(kw['like']))
    look.apply(**{'moon_az': az, 'moon_el': el, 'moon': look.LOOK['moon'] * gain, 'haze_air': look.LOOK['haze_air'] * haze,
                  'haze_low': look.LOOK['haze_low'] * haze, 'exposure': look.LOOK['exposure'] + stops, 'sky': look.LOOK['sky'] * dome, 'dawn': dawn, 'fill': fill, 'haze_mist': mist, **lk})
else:
    look.apply(**{'moon_az': float(kw.get('az', 125)), 'moon_el': float(kw.get('el', 25)), **lk})
if 'bake' in what:
    from fc import people, snowmap, yamen, yards
    # the ways worn round the courts, as site.build() lays them
    people.FOOTFALL.extend(ming.footpaths() + yamen.FOOT + (yards.FOOT if 'fill' in what else []) + (site._world.get('garden_foot', []) if 'garden' in what else []))
    snowmap.bake()
    env.haze_outputs()
sc = bpy.context.scene
cam = env.camera('TestCam', 30.0)
sc.camera = cam
os.makedirs(out, exist_ok=True)
for name, c, *rest in views:
    if '@' in c:                                  # view=name:S01@0.4 - the film's camera at that point of the shot
        from fc import shots
        k, u = c.split('@')
        c, t, lens = shots.shot_eval(next(s_ for s_ in shots.SHOTS if s_[0].startswith(k)), float(u))
        c, t = Vector(c), Vector(t)
    else:
        t, lens = rest
        c, t = Vector([float(v) for v in c.split(',')]), Vector([float(v) for v in t.split(',')])
    cam.location = c
    cam.rotation_euler = (t - c).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = float(lens)
    sc.render.filepath = os.path.join(out, name + '.png')
    if 'frame' in kw:
        sc.frame_set(int(kw['frame']))
    if kw.get('groups') == '1':                   # the light of each kind of lamp by itself, for tests/t_grade.py
        env.raw_layers(sc, out, name, list(env.lamp_groups(sc)))
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print('VIEW', name, round(time.time() - t1, 1), flush=True)
from fc import snowmap  # noqa: E402
for q in (snowmap.NAME, snowmap.STEPS):
    try:
        os.remove(snowmap.path(q))
    except OSError:
        pass
