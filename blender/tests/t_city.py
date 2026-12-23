"""Quick check of the courtyard-compound prototypes: python t_city.py <out_prefix> [engine]"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
import numpy as np
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
out = args[0]
eng = args[1] if len(args) > 1 else 'BLENDER_WORKBENCH'
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
from fc import tex, mats, city, env, core
tex.build_all()
mats.reset()
C = core.coll('Test')
protos = city.compound_protos()
P = []
x = -60.0
for k, (ob, W, D) in enumerate(protos):
    y = 0.0 if D < 40 else 17.5
    if k >= 5:
        y -= 80
    if k == 5:
        x = -60.0
    P.append((k, x + W / 2, y))
    x += W + 2
for k, px, py in P:
    core.instance(f'T{k}', protos[k][0], [(px, py, 0)], None, None, C, attrs={'wrnd': [0.37 * k % 1]})
mb = core.MB()
core.boxz(mb, -200, -200, -0.1, 200, 200, 0.0)
mb.obj('ground', [mats.mat('ground')], C)
print('verts per proto', [len(o.data.vertices) for o, W, D in protos])
sc = bpy.context.scene
cam = env.camera('Cam', 30)
if eng == 'CYCLES':
    env.world(1.0)
    env.moon()
    env.render_settings('CYCLES', (960, 540), samples=16)
    env.compositor()
else:
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'MATERIAL'
    sc.render.resolution_x, sc.render.resolution_y = 960, 540
from mathutils import Vector
for i, (loc, tgt) in enumerate([((40, -120, 70), (20, -20, 0)), ((10, -40, 14), (0, 10, 2))]):
    cam.location = loc
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{i}.png'
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print('RENDER_TIME', round(time.time() - t0, 1))
