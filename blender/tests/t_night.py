import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
import numpy as np
from fc import core, mats, roof, tex, parts, hall, env, dressing
from fc.core import MB
from mathutils import Vector
tex.build_all(); mats.reset()
sc = bpy.context.scene
C = core.coll('test')
t0 = time.time()
H = hall.Hall('huangji', 0, 0, 2.0, bw=[5.6, 6.6, 7.0, 7.0, 8.4, 7.0, 7.0, 6.6, 5.6], bd=[5.6, 8.0, 8.4, 8.0, 5.6], ch=7.8,
              roof='wudian', double=True, gallery='around', dg=(3, 0.12), dg2=(3, 0.135), ove=2.4, ove2=2.9, plaque='huangji_dian',
              beasts=9, push=1.5, glow=0.8, slopes=(0.5, 0.65, 0.8, 0.95, 1.1))
H.build(C)
I = H.info
mb = MB()
poly = parts.rect(0, 0, 36, 24)
parts.poly_profile(mb, poly, parts.XUMI, 0, 2.0, 0, scale_o=2.0)
parts.poly_cap(mb, poly, 2.0, 1)
mb.add([(-400,-400,0),(400,-400,0),(400,400,0),(-400,400,0)], [(0,1,2,3)], mat=2)
mb.obj('plat', [mats.mat('marble'), mats.mat('pave'), mats.mat('pave')], C)
parts.railing('rail', parts.offset_poly(poly, -0.3), 2.0, C, gaps=[(-6, 6, -30, -20)])
mb2 = MB(); parts.stairs(mb2, 0, -24, 0, 2.0, 12, yulu=3.5, mat=0, yulu_mat=0); mb2.obj('stairs', [mats.mat('marble')], C)
# lanterns under the lower eave, one per bay
xs, ys = I['xs'], I['ys']
hooks = [((a + b) / 2, ys[0] - 1.3, 2.0 + I['zbb'] - 1.0) for a, b in zip(xs[:-1], xs[1:])]
dressing.hang('eave_lan', hooks, C, 'gongdeng', 'red', 1.35, yaw=0.0)
# lantern posts along the path and two poles
P = [(sx * 9, y, 0) for y in np.arange(-40, -90, -10) for sx in (-1, 1)]
yaw = [(-math.pi / 2 if p[0] < 0 else math.pi / 2) for p in P]
dressing.lamp_posts('posts', P, np.array(yaw), C)
dressing.lantern_poles('poles', [(-22, -45, 0), (22, -45, 0)], C)
dressing.objects('vats', 'vat', [(-30, -32, 0), (30, -32, 0)], 0.0, C)
print('build', time.time() - t0)
env.world(1.0)
env.moon()
mode = sys.argv[-2]
eng = sys.argv[-1]
env.render_settings(eng, (960, 540), samples=int(os.environ.get('SPP', 32)))
env.compositor()
cam = env.camera('Cam', 28)
views = {'front': ((-18, -78, 5.5), (0, 0, 13)), 'porch': ((-15, -30, 4.5), (-4, -14, 9)), 'high': ((-80, -110, 60), (0, 0, 8))}
loc, tgt = views[mode]
env.look_at(cam, loc, tgt)
sc.view_settings.exposure = float(os.environ.get('EXPO', 0.0))
sc.render.filepath = f'/tmp/claude-0/-home-user/f37adc35-6cdd-5223-9f2b-78d21b276487/scratchpad/bl/night_{mode}_{eng}.png'
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('render', time.time() - t0)
bpy.ops.wm.save_as_mainfile(filepath='/tmp/claude-0/-home-user/f37adc35-6cdd-5223-9f2b-78d21b276487/scratchpad/bl/night_test.blend')
