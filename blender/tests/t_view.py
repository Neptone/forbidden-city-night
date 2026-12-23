"""Render a still from the built blend: python t_view.py <blend> <out.png> <engine> <w> <h> <spp> cam=x,y,z tgt=x,y,z lens=35 [ortho=scale] [frame=N]"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
blend, out, eng, w, h, spp = args[:6]
kw = dict(a.split('=') for a in args[6:])
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.open_mainfile(filepath=blend)
addon_utils.enable('cycles', default_set=True)
from mathutils import Vector
sc = bpy.context.scene
cam = sc.camera
if 'frame' in kw:
    sc.frame_set(int(kw['frame']))
else:
    cam.animation_data_clear() if cam.animation_data else None
    if cam.data.animation_data: cam.data.animation_data_clear()
    loc = Vector([float(v) for v in kw['cam'].split(',')])
    tgt = Vector([float(v) for v in kw['tgt'].split(',')])
    cam.location = loc
    cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = float(kw.get('lens', 35))
    if 'ortho' in kw:
        cam.data.type = 'ORTHO'; cam.data.ortho_scale = float(kw['ortho'])
sc.render.engine = eng
sc.render.resolution_x, sc.render.resolution_y = int(w), int(h)
sc.render.resolution_percentage = 100
if eng == 'CYCLES':
    sc.cycles.samples = int(spp)
    sc.cycles.use_adaptive_sampling = True
elif eng == 'BLENDER_WORKBENCH':
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'MATERIAL'
    sc.view_settings.view_transform = 'Standard'
    sc.compositing_node_group = None
if 'expo' in kw:
    sc.view_settings.exposure = float(kw['expo'])
sc.render.filepath = out
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('RENDER_TIME', round(time.time() - t0, 1))
