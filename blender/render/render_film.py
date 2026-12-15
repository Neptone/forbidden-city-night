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

Frames already on disk are skipped (placeholders are written first), so several machines
can share one output folder and an interrupted run can simply be restarted.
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


def main():
    a = args_()
    addon_utils.enable('cycles', default_set=True)
    if a.blend:
        bpy.ops.wm.open_mainfile(filepath=a.blend)
        addon_utils.enable('cycles', default_set=True)
    from fc import shots
    sc = bpy.context.scene
    w, h = (int(v) for v in a.res.lower().split('x'))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.cycles.samples = a.spp
    sc.render.use_persistent_data = True
    gpu(a.device)
    os.makedirs(a.out, exist_ok=True)
    sf = shots.shot_frames()
    edit = [dict(name=n, first=f, n=c, nominal=shots.frames_for(s), dissolve=s[4] > 0)
            for (n, f, c), s in zip(sf, shots.SHOTS)]
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(dict(fps=shots.FPS, handle=shots.HANDLE, step=a.step, shots=edit), fh, indent=1)
    if a.frames:
        f0, f1 = (int(v) for v in a.frames.split('-'))
        ranges = [(f0, f1)]
    else:
        want = [s.strip() for s in a.shots.split(',') if s.strip()]
        ranges = []
        for i, e in enumerate(edit):
            if not want or e['name'] in want or e['name'].split('_')[0] in want or str(i + 1) in want:
                ranges.append((e['first'], e['first'] + e['n'] - 1))
    im = sc.render.image_settings
    if a.format.upper() == 'EXR':
        im.file_format = 'OPEN_EXR'
        im.color_depth = '16'
        im.exr_codec = 'DWAA'
        ext = 'exr'
    else:
        im.file_format = 'PNG'
        im.color_mode = 'RGB'
        im.color_depth = '16'
        im.compression = 15
        ext = 'png'
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    sc.frame_step = a.step
    t0 = time.time()
    for (f0, f1) in ranges:
        # align to the step grid so --step 2 picks the same frames in every run
        f0 = f0 + ((1 - f0) % a.step)
        sc.frame_start, sc.frame_end = f0, f1
        sc.render.filepath = os.path.join(a.out, 'f_####')
        print(f'[render] frames {f0}-{f1} step {a.step} -> {a.out}/f_####.{ext}', flush=True)
        bpy.ops.render.render(animation=True)
    print(f'[render] done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
