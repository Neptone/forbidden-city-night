import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
from fc import core, mats, roof, tex, parts, hall
from fc.core import MB
from mathutils import Vector
tex.build_all(); mats.reset()
sc = bpy.context.scene
C = core.coll('test')
t0 = time.time()
H = hall.Hall('huangji', 0, 0, 2.0, bw=[5.6, 6.6, 7.0, 7.0, 8.4, 7.0, 7.0, 6.6, 5.6], bd=[5.6, 8.0, 8.4, 8.0, 5.6], ch=7.8,
              roof='wudian', double=True, gallery='around', dg=(3, 0.12), dg2=(3, 0.135), ove=2.4, ove2=2.9, plaque='huangji_dian',
              beasts=9, push=1.5, glow=0.8)
H.build(C)
print('hall build', time.time() - t0, H.info['z_top'])
# platform
mb = MB()
poly = parts.rect(0, 0, 36, 24)
parts.poly_profile(mb, poly, parts.XUMI, 0, 2.0, 0, scale_o=2.0)
parts.poly_cap(mb, poly, 2.0, 1)
mb.add([(-200,-200,0),(200,-200,0),(200,200,0),(-200,200,0)], [(0,1,2,3)], mat=2)
mb.obj('plat', [mats.mat('marble'), mats.mat('pave'), mats.mat('pave')], C)
parts.railing('rail', parts.offset_poly(poly, -0.3), 2.0, C, gaps=[(-6, 6, -30, -20)])
L = parts.stairs(MB(), 0, -24, 0, 2.0, 10, yulu=3.0)
mb2 = MB(); parts.stairs(mb2, 0, -24, 0, 2.0, 12, yulu=3.5, mat=0, yulu_mat=0); mb2.obj('stairs', [mats.mat('marble')], C)
print('built', time.time() - t0)
cam = bpy.data.cameras.new('cam'); cam.lens = 28
co = bpy.data.objects.new('cam', cam); C.objects.link(co); sc.camera = co
mode = sys.argv[-1]
views = {'front': ((-18, -72, 6), (0, 0, 14)), 'porch': ((-14, -30, 4.5), (-4, -14, 9)), 'corner': ((-48, -40, 14), (-30, -18, 16)), 'high': ((-70, -95, 55), (0, 0, 10))}
loc, tgt = views[mode]
co.location = loc
co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.0; sun.angle = math.radians(1)
so = bpy.data.objects.new('sun', sun); C.objects.link(so)
so.rotation_euler = Vector((-0.5, -0.8, 0.5)).to_track_quat('Z', 'Y').to_euler()
w = bpy.data.worlds.new('w'); sc.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.3, 0.35, 0.45, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.8
sc.render.engine = 'CYCLES'
sc.cycles.samples = 24
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
sc.view_settings.view_transform = 'AgX'
sc.render.filepath = f'/tmp/claude-0/-home-user/f37adc35-6cdd-5223-9f2b-78d21b276487/scratchpad/bl/hall_{mode}.png'
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('render', time.time() - t0)
