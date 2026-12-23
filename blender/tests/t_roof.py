import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
from fc import core, mats, roof, tex
from fc.core import MB
from mathutils import Vector, Matrix
tex.build_all()
mats.reset()
sc = bpy.context.scene
C = core.coll('test')
kinds = [('wudian', 0, 0), ('xieshan', 50, 0), ('zanjian', 0, 45), ('xuanshan', 50, 45), ('luding', 95, 0)]
t0 = time.time()
for k, x, y in kinds:
    mb = MB()
    A, B = (20, 12) if k != 'zanjian' else (12, 12)
    r = roof.Roof(k, A, B, 8.0, 2.6, scale=1.0, beasts=7, finial=(k == 'zanjian'))
    r.build(mb, M=core.T(x, y, 0))
    mb.obj('roof_' + k, roof.roof_mats('y'), C)
    print(k, 'verts', mb.n, 'ztop', r.ztop)
# skirt
mb = MB()
r = roof.Roof('skirt', 20, 12, 4.0, 2.2, skirt_t=0.4, beasts=5)
r.build(mb, M=core.T(95, 45, 0))
mb.obj('roof_skirt', roof.roof_mats('y'), C)
print('build', time.time() - t0)
# ground
mb = MB(); core.box(mb, (45, 20, -0.5), (220, 160, 1.0)); mb.obj('ground', [mats.mat('pave')], C)
# camera & light
cam = bpy.data.cameras.new('cam'); cam.lens = 35
co = bpy.data.objects.new('cam', cam); C.objects.link(co); sc.camera = co
mode = sys.argv[-1]
if mode == 'top':
    co.location = (45, -95, 70); 
    d = Vector((48, 22, 8)) - co.location
elif mode == 'xs':
    co.location = (26, -30, 9)
    d = Vector((36, -6, 12)) - co.location
else:
    co.location = (-12, -26, 5)
    d = Vector((-4, -8, 10)) - co.location
co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.0; sun.angle = math.radians(1)
so = bpy.data.objects.new('sun', sun); C.objects.link(so)
so.rotation_euler = Vector((0.6, -0.5, 0.6)).to_track_quat('Z', 'Y').to_euler()
w = bpy.data.worlds.new('w'); sc.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.3, 0.35, 0.45, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
sc.render.engine = 'CYCLES'
sc.cycles.samples = 24
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
sc.view_settings.view_transform = 'AgX'
sc.render.filepath = f'/tmp/claude-0/-home-user/f37adc35-6cdd-5223-9f2b-78d21b276487/scratchpad/bl/roof_{mode}.png'
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('render', time.time() - t0)
