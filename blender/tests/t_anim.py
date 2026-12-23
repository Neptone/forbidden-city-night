"""Render a range of tour frames and report per-frame times.

python t_anim.py <blend> <outdir> <engine> <w> <h> <spp> <start> <end> [step=1] [persist=1] [expo=0]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
blend, outdir, eng, w, h, spp, start, end = args[:8]
kw = dict(a.split('=') for a in args[8:])
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.open_mainfile(filepath=blend)
addon_utils.enable('cycles', default_set=True)
sc = bpy.context.scene
sc.render.engine = eng
sc.render.resolution_x, sc.render.resolution_y = int(w), int(h)
sc.render.resolution_percentage = 100
sc.frame_start, sc.frame_end = int(start), int(end)
sc.frame_step = int(kw.get('step', 1))
if eng == 'CYCLES':
    sc.cycles.samples = int(spp)
    sc.render.use_persistent_data = kw.get('persist', '1') == '1'
else:
    try:
        sc.eevee.taa_render_samples = int(spp)
    except Exception:
        pass
if 'expo' in kw:
    sc.view_settings.exposure = float(kw['expo'])
os.makedirs(outdir, exist_ok=True)
sc.render.filepath = os.path.join(outdir, 'f_####')
sc.render.image_settings.file_format = 'PNG'
T = {'t': time.time()}


def pre(scene, *a):
    T['t'] = time.time()


def post(scene, *a):
    print(f'FRAME {scene.frame_current} {time.time() - T["t"]:.1f}s', flush=True)


bpy.app.handlers.render_pre.append(pre)
bpy.app.handlers.render_post.append(post)
t0 = time.time()
bpy.ops.render.render(animation=True)
print('TOTAL', round(time.time() - t0, 1))
