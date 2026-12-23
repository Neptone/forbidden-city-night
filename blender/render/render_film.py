"""Render the 3-minute tour (or part of it) from the built .blend.

Run with Blender 5.x (or the bpy module):

  blender -b cache/fc_full.blend -P render/render_film.py -- --out frames_4k --res 3840x2160 --spp 128 --device OPTIX
  python render/render_film.py --blend cache/fc_full.blend --out preview --res 960x540 --spp 8 --step 2

Options
  --res WxH        output size (default 3840x2160)
  --spp N          Cycles samples (default 128; OIDN denoising stays on)
  --device D       CPU | CUDA | OPTIX | HIP | ONEAPI | METAL (default: CPU)
  --shots LIST     comma-separated shot names or numbers (S04,S05 or 4,5); default all
  --frames A-B     explicit frame range instead of shots
  --step N         render every Nth frame (preview at 12 fps: --step 2)
  --format PNG|EXR 16-bit PNG (default) or half-float EXR

Each shot is rendered from its own copy of the scene in memory, stripped of everything it cannot see (fc/cull.py; --whole
keeps all): a third to a half of the memory and time.  Frames already on disk are skipped (placeholders are written first),
so several machines can share one output folder and an interrupted run can simply be restarted.
A shots.json describing the edit is written next to the frames for render/assemble.py.
"""
import sys
import os
import json
import argparse
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import bpy
import addon_utils


def args_():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument('--blend', default=None)
    ap.add_argument('--out', default=os.path.join(ROOT, 'frames'))
    ap.add_argument('--res', default='3840x2160')
    ap.add_argument('--spp', type=int, default=128)
    ap.add_argument('--device', default='CPU')
    ap.add_argument('--shots', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--format', default='PNG')
    ap.add_argument('--whole', action='store_true')
    return ap.parse_args(argv)


def gpu(device):
    if device == 'CPU':
        bpy.context.scene.cycles.device = 'CPU'
        return
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    n = 0
    for d in prefs.devices:
        d.use = d.type != 'CPU'
        n += d.use
    bpy.context.scene.cycles.device = 'GPU'
    print(f'[render] {device}: {n} GPU device(s)')


def load(blend, a):
    """A fresh copy of the scene with this run's settings."""
    from fc import env
    bpy.ops.wm.open_mainfile(filepath=blend)
    addon_utils.enable('cycles', default_set=True)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in a.res.lower().split('x'))
    sc.render.resolution_percentage = 100
    sc.cycles.samples = a.spp
    sc.render.use_persistent_data = True
    env.light_sampling(sc.world)
    gpu(a.device)
    im = sc.render.image_settings
    if a.format.upper() == 'EXR':
        im.file_format = 'OPEN_EXR'
        im.color_depth = '16'
        im.exr_codec = 'DWAA'
    else:
        im.file_format = 'PNG'
        im.color_mode = 'RGB'
        im.color_depth = '16'
        im.compression = 15
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    sc.frame_step = a.step
    return sc


def main():
    a = args_()
    addon_utils.enable('cycles', default_set=True)
    blend = os.path.abspath(a.blend or bpy.data.filepath)
    from fc import shots, cull
    ext = 'exr' if a.format.upper() == 'EXR' else 'png'
    os.makedirs(a.out, exist_ok=True)
    edit = [dict(name=n, first=f, n=c, nominal=shots.frames_for(s), dissolve=s[4] > 0, caption=shots.CAPTIONS.get(n))
            for (n, f, c), s in zip(shots.shot_frames(), shots.SHOTS)]
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(dict(fps=shots.FPS, handle=shots.HANDLE, step=a.step, shots=edit), fh, indent=1)
    want = [s.strip() for s in a.shots.split(',') if s.strip()]
    lo, hi = (int(v) for v in a.frames.split('-')) if a.frames else (1, 10 ** 9)
    t0 = time.time()
    for i, e in enumerate(edit):
        if want and not (e['name'] in want or e['name'].split('_')[0] in want or str(i + 1) in want):
            continue
        f0, f1 = max(lo, e['first']), min(hi, e['first'] + e['n'] - 1)
        f0 += (1 - f0) % a.step                         # on the step grid, so --step 2 picks the same frames in every run
        todo = [f for f in range(f0, f1 + 1, a.step) if not os.path.exists(os.path.join(a.out, f'f_{f:04d}.{ext}'))]
        if not todo:
            continue
        sc = load(blend, a)
        if not a.whole:
            cull.for_shot(e['name'])
        sc.frame_start, sc.frame_end = f0, f1
        sc.render.filepath = os.path.join(os.path.abspath(a.out), 'f_####')
        print(f"[render] {e['name']}: frames {f0}-{f1} step {a.step}, {len(todo)} to do -> {a.out}/f_####.{ext}", flush=True)
        bpy.ops.render.render(animation=True)
    print(f'[render] done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
