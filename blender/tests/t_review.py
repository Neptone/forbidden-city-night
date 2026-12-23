"""Render the fixed review views: python t_review.py <blend> <outdir> [w h spp] [views=a,b] [expo=x]

vary=tag:key=value,key=value;tag2:...  renders every view once more per tag with those look
parameters changed (gain=x multiplies the moon of that view), as <view>_<tag>.png."""
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
from mathutils import Vector
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
blend, outdir = args[:2]
pos = [a for a in args[2:] if '=' not in a]
kw = dict(a.split('=', 1) for a in args[2:] if '=' in a)
w, h, spp = (int(pos[0]), int(pos[1]), int(pos[2])) if len(pos) >= 3 else (960, 540, 16)
VIEWS = {
    'v1_wumen': ((-4, -589, 5), (0, -489, 22), 26),
    'v2_plaza': ((0, -250, 7), (0, -110, 16), 24),
    'v3_porch': ((-17, -131, 10.4), (2, -114, 14.5), 28),
    'v4_aerial': ((430, -720, 230), (0, -120, 0), 35),
    'v5_roofs': ((46, -66, 21), (0, -22, 15), 30),
    'v6_wansui': ((40, 700, 100), (-4, 120, -20), 32),
    'v7_aoshan': ((-16, -702, 3.4), (-1, -622, 10.5), 28),
    'v8_qianbu': ((-6, -1760, 3.2), (0, -1400, 6), 60),
}
if 'cam' in kw:                                   # a one-off view: cam=x,y,z tgt=x,y,z lens=.. name=..
    VIEWS[kw.get('name', 'custom')] = (tuple(map(float, kw['cam'].split(','))), tuple(map(float, kw['tgt'].split(','))),
                                       float(kw.get('lens', 30)))
    kw['views'] = kw.get('name', 'custom')
# (azimuth, elevation, gain) where a view is not lit as the first shots are: the high view from the
# south-east side-lit from the south-west, the view south from 萬歲山 as in the last shot
SKY = {'v1_wumen': (105.0, 22.0, 1.35), 'v2_plaza': (107.0, 22.0, 1.35), 'v3_porch': (110.0, 24.0, 1.2), 'v4_aerial': (236.0, 26.0, 1.6),
       'v6_wansui': (281.0, 18.0, 2.0), 'v7_aoshan': (102.0, 21.0, 1.2), 'v8_qianbu': (96.0, 17.0, 1.5)}
sel = kw['views'].split(',') if 'views' in kw else list(VIEWS)
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.open_mainfile(filepath=blend)
addon_utils.enable('cycles', default_set=True)
sc = bpy.context.scene
from fc import look, city, shots, env  # noqa: F401  (city registers its material factories)
if 'remat' in kw:
    look.rebuild_materials(kw['remat'].split(','))
lk = {k[5:]: v for k, v in kw.items() if k.startswith('look.')}
shots.free_sky()
P0 = look.apply(**lk)
print('LOOK', P0)
lit = None
cam = sc.camera
cam.animation_data_clear()
if cam.data.animation_data:
    cam.data.animation_data_clear()
sc.render.resolution_x, sc.render.resolution_y = w, h
sc.cycles.samples = spp
if 'expo' in kw:
    sc.view_settings.exposure = float(kw['expo'])
os.makedirs(outdir, exist_ok=True)
vary = [('', {})]
for v in filter(None, kw.get('vary', '').split(';')):
    tag, ov = v.split(':')
    vary.append((tag, dict(q.split('=', 1) for q in re.split(r',(?=[a-z_]+=)', ov))))
if 'novar0' in kw:
    vary = vary[1:]
for name, (tag, ov) in ((n, v) for n in sel for v in vary):
    loc, tgt, lens = VIEWS[name]
    cam.location = loc
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = lens
    sky = SKY.get(name, (P0['moon_az'], P0['moon_el'], 1.0))
    if 'look.moon_az' in kw:
        sky = (P0['moon_az'], P0['moon_el'], 1.0)
    ov = dict(ov)
    sky = (sky[0], sky[1], sky[2] * float(ov.pop('gain', 1.0)), tuple(sorted(ov.items())))
    if sky != lit:
        look.apply(**{**lk, 'moon_az': sky[0], 'moon_el': sky[1], 'moon': P0['moon'] * sky[2], **ov})
        if 'expo' in kw:
            sc.view_settings.exposure = float(kw['expo'])
        lit = sky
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
