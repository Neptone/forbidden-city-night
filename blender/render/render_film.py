"""Render the 3-minute tour (or part of it) from the built .blend.

Run with Blender 5.x (or the bpy module):

  blender -b cache/fc_full.blend -P render/render_film.py -- --out frames_4k --res 3840x2160 --spp 128 --device OPTIX
  python render/render_film.py --blend cache/fc_full.blend --out keys --res 1280x720 --spp 12 --keys 8

Options
  --res WxH        output size (default 3840x2160)
  --spp N          Cycles samples (default 128; OIDN denoising stays on)
  --device D       CPU | CUDA | OPTIX | HIP | ONEAPI | METAL (default: CPU)
  --shots LIST     comma-separated shot names or numbers (S04,S05 or 4,5); default all
  --frames A-B     explicit frame range instead of shots
  --step N         render every Nth frame
  --keys N         render only every Nth frame of each shot, and its last, with their depth: render/inbetween.py makes
                   the frames between from them, the paths of the camera and of everyone who walks being known
  --unseen X       with --keys: where one key frame shows more than this share of the picture that the one before could not see
                   (default 0.12; the camera passing close over a roof), render another half way, and so on down to every other frame
  --format PNG|EXR 16-bit PNG (default) or half-float EXR
  --stale M        an empty frame older than M minutes (default 60) was left by a run that was stopped, and is rendered again;
                   0 when no other machine is at work on the same folder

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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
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
    ap.add_argument('--keys', type=int, default=0)
    ap.add_argument('--unseen', type=float, default=0.12)
    ap.add_argument('--format', default='PNG')
    ap.add_argument('--stale', type=float, default=60.0)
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


def data_out(sc, folder):
    """Have the compositor write two more things beside each picture (plain float EXR, one channel each): the depth, and the
    number of the walker that is seen (0: nobody); see key_frame()."""
    sc.view_layers[0].use_pass_object_index = True
    ng = sc.compositing_node_group
    fo = ng.nodes.new('CompositorNodeOutputFile')
    fo.directory = os.path.abspath(folder)
    f = fo.format
    f.media_type, f.file_format, f.color_mode, f.color_depth, f.exr_codec = 'IMAGE', 'OPEN_EXR', 'BW', '32', 'NONE'
    rl = next(n for n in ng.nodes if n.bl_idname == 'CompositorNodeRLayers')
    for nm, sk in (('z', 'Depth'), ('i', 'Object Index')):
        fo.file_output_items.new('FLOAT', nm)
        ng.links.new(rl.outputs[sk], fo.inputs[nm])
    return fo


def number_walkers(sc, path, first, n):
    """Give everything that travels during the shot a number of its own (pass index), and write down where it is at every frame."""
    from fc.shots import _fcurves
    pos = [np.zeros((n, 3))]
    for ob in sc.objects:
        act = ob.animation_data and ob.animation_data.action
        cs = [c for c in _fcurves(act) if c.data_path == 'location'] if act and ob.type == 'MESH' else []
        if not cs:
            continue
        p = np.tile(np.array(ob.location, float), (n, 1))
        for c in cs:
            p[:, c.array_index] = [c.evaluate(f) for f in range(first, first + n)]
        if np.ptp(p, axis=0).max() > 0.02:
            pos.append(p)
            ob.pass_index = len(pos) - 1
    np.savez_compressed(path, pos=np.array(pos, np.float32))
    return len(pos) - 1


def key_frame(sc, fo, f, ext='png'):
    """Render frame f as f_####.png, with z_####.exr and i_####.exr beside it."""
    sc.render.use_overwrite, sc.render.use_placeholder = True, False
    sc.render.filepath = os.path.join(fo.directory, f'f_{f:04d}.{ext}')
    fo.file_name = f'k_{f:04d}_'                        # (a still gets no frame number of its own)
    bpy.ops.render.render(write_still=True)
    for c in 'iz':
        os.replace(os.path.join(fo.directory, f'k_{f:04d}_{c}.exr'), os.path.join(fo.directory, f'{c}_{f:04d}.exr'))


def taken(a, f, ext):
    """Is frame f there already, or claimed (by an empty file) by someone who is rendering it?  What a run that was cut short
    has left unfinished is cleared away."""
    p = os.path.join(a.out, f'f_{f:04d}.{ext}')
    if not os.path.exists(p):
        return False
    whole = os.path.getsize(p) > 0 and (not a.keys or all(os.path.exists(os.path.join(a.out, f'{c}_{f:04d}.exr')) for c in 'iz'))
    if whole or time.time() - os.path.getmtime(p) < 60 * a.stale:
        return True
    os.remove(p)
    return False


def between_keys(a, span):
    """Frames half way between two key frames of a shot that have too little in common."""
    from keyframes import nearness, unseen
    from fc.shots import camera_path
    done = [f for f in span if os.path.exists(os.path.join(a.out, f'z_{f:04d}.exr'))]
    cams, out = camera_path(), []
    for p, q in zip(done, done[1:]):
        if q - p > 2:
            wp, wq = nearness(a.out, p), nearness(a.out, q)
            if max(unseen(wp, cams[p], wq, cams[q]), unseen(wq, cams[q], wp, cams[p])) > a.unseen:
                out.append((p + q) // 2)
    return out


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
        json.dump(dict(fps=shots.FPS, handle=shots.HANDLE, step=a.step, keys=a.keys, shots=edit), fh, indent=1)
    if a.keys:
        with open(os.path.join(a.out, 'camera.json'), 'w') as fh:
            json.dump(shots.camera_path(), fh)
    want = [s.strip() for s in a.shots.split(',') if s.strip()]
    lo, hi = (int(v) for v in a.frames.split('-')) if a.frames else (1, 10 ** 9)
    t0 = time.time()
    for i, e in enumerate(edit):
        if want and not (e['name'] in want or e['name'].split('_')[0] in want or str(i + 1) in want):
            continue
        f0, f1 = max(lo, e['first']), min(hi, e['first'] + e['n'] - 1)
        if a.keys:
            last = e['first'] + e['n'] - 1
            todo = [f for f in sorted({*range(e['first'], last, a.keys), last}) if f0 <= f <= f1]
        else:
            f0 += (1 - f0) % a.step                     # on the step grid, so --step 2 picks the same frames in every run
            todo = list(range(f0, f1 + 1, a.step))
        todo = [f for f in todo if not taken(a, f, ext)]
        if a.keys and not todo:
            todo = [f for f in between_keys(a, range(e['first'], e['first'] + e['n'])) if f0 <= f <= f1]
        if not todo:
            continue
        sc = load(blend, a)
        if not a.whole:
            cull.for_shot(e['name'])
        sc.frame_start, sc.frame_end = f0, f1
        sc.render.filepath = os.path.join(os.path.abspath(a.out), 'f_####')
        print(f"[render] {e['name']}: frames {f0}-{f1} step {a.keys or a.step}, {len(todo)} to do -> {a.out}/f_####.{ext}", flush=True)
        if not a.keys:
            bpy.ops.render.render(animation=True)
            continue
        fo = data_out(sc, a.out)
        m = number_walkers(sc, os.path.join(a.out, f"walk_{e['name'].split('_')[0]}.npz"), e['first'], e['n'])
        print(f'[render] {m} walkers', flush=True)
        while todo:
            made = 0
            for f in todo:
                if taken(a, f, ext):                    # (by another machine, since)
                    continue
                open(os.path.join(a.out, f'f_{f:04d}.{ext}'), 'wb').close()
                sc.frame_set(f)
                t1 = time.time()
                key_frame(sc, fo, f, ext)
                made += 1
                print(f'[render] key {f} {time.time() - t1:.1f}s', flush=True)
            if not made:                                # (the rest is being rendered elsewhere)
                break
            todo = [f for f in between_keys(a, range(e['first'], e['first'] + e['n'])) if f0 <= f <= f1]
            if todo:
                print(f'[render] {len(todo)} more where the camera sees much that is new: {todo}', flush=True)
    print(f'[render] done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
