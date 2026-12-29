"""Stills from the tour as the film will render them (camera, moon and people at their own frame).

  python t_film.py <blend> <outdir> [at=S01@0.5,S03@1.0,...] [res=640x360] [spp=12] [rebake=1]

Without `at`: every shot at a third and at its end.  rebake=1: camera, light and grade as fc/shots.py and fc/look.py have them
now, not as the .blend was built.  Writes one PNG per still and sheet.png.  Every shot is rendered by a process of its own."""
import os
import subprocess
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import addon_utils

blend, out = sys.argv[1:3]
kw = dict(a.split('=', 1) for a in sys.argv[3:])
addon_utils.enable('cycles', default_set=True)
from fc import shots, env, cull   # noqa: E402
w, h = (int(v) for v in kw.get('res', '640x360').split('x'))
F = {n: (f, k) for (n, f, k) in shots.shot_frames()}
at = [a.split('@') for a in kw['at'].split(',')] if 'at' in kw else [(n[:3], t) for n in F for t in (0.33, 1.0)]
os.makedirs(out, exist_ok=True)
names, loaded = [], None
if len({s for s, _ in at}) > 1:                         # (what Blender keeps of one shot leaves no room for the next in 16 GB)
    for s in dict.fromkeys(s for s, _ in at):
        mine = [f'{q}@{t}' for q, t in at if q == s]
        r = subprocess.run([sys.executable, os.path.abspath(__file__), blend, out, *(f'{k}={v}' for k, v in kw.items() if k != 'at'), 'at=' + ','.join(mine)])
        names += [f'{q}_{int(float(t) * 100):03d}' for q, t in at if q == s] if r.returncode == 0 else []
    at = []
for (s, t) in at:
    n = next(k for k in F if k.startswith(s))
    if n != loaded:                                 # as render_film.py: a fresh copy of the scene for every shot, stripped of what it cannot see
        bpy.ops.wm.open_mainfile(filepath=blend)
        addon_utils.enable('cycles', default_set=True)
        sc = bpy.context.scene
        if 'rebake' in kw:
            shots.rebake()
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
        sc.cycles.samples = int(kw.get('spp', 12))
        sc.render.use_persistent_data = True
        env.light_sampling(sc.world)
        if 'whole' not in kw:
            cull.for_shot(n)
        loaded = n
    f0, k = F[n]
    f = int(round(f0 + float(t) * (k - 1)))
    sc.frame_set(f)
    env.set_pixel(sc)
    nm = f'{s}_{int(float(t) * 100):03d}'
    sc.render.filepath = os.path.join(out, nm + '.png')
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    moon = bpy.data.objects['Moon']
    print('STILL', nm, 'frame', f, 'moon', [round(v, 2) for v in moon.rotation_euler], round(moon.data.energy, 2), round(time.time() - t0, 1), flush=True)
    names.append(nm)
from PIL import Image   # noqa: E402
cols = 2 if len(names) < 9 else 4
W = Image.new('RGB', (w * cols, h * ((len(names) + cols - 1) // cols)))
for i, nm in enumerate(names):
    W.paste(Image.open(os.path.join(out, nm + '.png')).convert('RGB'), ((i % cols) * w, (i // cols) * h))
W.save(os.path.join(out, 'sheet.png'))
