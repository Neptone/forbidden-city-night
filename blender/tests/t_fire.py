"""Men round a fire, as render/inbetween.py makes them between key frames, next to frames that were really rendered.

  python t_fire.py <outdir> [keys=24] [n=73] [every=6] [res=640x360] [spp=8] [look.k=v] [again]      (bpy's Python; then, with OpenCV's:)
  python t_fire.py <outdir> check [shutter=0]

The first call sets up one brazier with the men about it, all of them alive (fc.people.alive), a camera that drifts past as in the
fourth shot, and renders every `keys`-th frame as a key frame - the flames put out, as render_film.py does - and every `every`-th
one whole (again: only the key frames anew).  The second makes all the frames between, prints how close they come, and writes check.png (whole and made, one above
the other) and living.mkv."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'render')]
out = os.path.abspath(sys.argv[1])
kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
KEYS, FULL, MADE = (os.path.join(out, d) for d in ('keys', 'whole', 'made'))

if 'check' not in sys.argv:
    import time
    import bpy
    import addon_utils
    import numpy as np
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    from fc import core, dressing, env, look, mats, people, shots, tex
    from render_film import data_out, key_frame, number_walkers
    tex.build_all()
    mats.reset()
    C, n, k, e = core.coll('Test'), int(kw.get('n', 73)), int(kw.get('keys', 24)), int(kw.get('every', 6))
    mb = core.MB()
    core.boxz(mb, -300, -900, -0.1, 300, -300, 0.0)
    mb.obj('ground', [mats.mat('pave')], C)
    x, y = -1.5, -630.0
    dressing.braziers('Bz', [(x, y)], C, power=24.0)
    people._close_ups = lambda P, tall=1.75: {i: [(1, n)] for i in range(len(P))}
    r = np.random.default_rng(int(kw.get('men', 3)))
    people._place(C, 'Men', people.round_fire(x, y, r, people.WARMING), r)
    cam = env.camera('Cam', 45)
    env.moon(az=103, el=28.6)
    w, h = (int(v) for v in kw.get('res', '640x360').split('x'))
    env.render_settings('CYCLES', (w, h), samples=int(kw.get('spp', 8)))
    look.apply(**{**dict(moon=0.65, sky=0.205, fill=1.4), **{a[5:]: v for a, v in kw.items() if a.startswith('look.')}})
    sc = bpy.context.scene
    env.fit(sc.compositing_node_group, w)
    path = {}
    for f in range(1, n + 1):
        t = (f - 1) / 24.0
        path[f] = shots.cam_matrix(Vector((-5.0 + 0.45 * t, -640.6 + 0.8 * t, 2.1 + 0.1 * t)), Vector((-1.3 + 0.1 * t, -629.4, 1.05)))
    for d in (KEYS, FULL)[:1 if 'again' in sys.argv else 2]:
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    lit = bpy.data.materials['brazier_flame'].node_tree.nodes['flames_on'].outputs[0]
    ks, t0 = sorted({*range(1, n, k), n}), time.time()
    for f in range(1, n + 1, e) if 'again' not in sys.argv else ():      # first the whole ones, with everything there is
        sc.frame_set(f)
        cam.matrix_world = path[f]
        sc.render.filepath = os.path.join(FULL, f'f_{f:04d}.png')
        bpy.ops.render.render(write_still=True)
        print('whole', f, round(time.time() - t0), flush=True)
    m = number_walkers(sc, os.path.join(KEYS, 'walk_T01.npz'), 1, n)
    assert lit.default_value == 0
    fo = data_out(sc, KEYS, m)
    for f in ks:
        sc.frame_set(f)
        cam.matrix_world = path[f]
        key_frame(sc, fo, f)
        print('key', f, round(time.time() - t0), flush=True)
    json.dump(dict(fps=24, handle=0, step=1, keys=k, shots=[dict(name='T01', first=1, n=n, nominal=n)]), open(os.path.join(KEYS, 'shots.json'), 'w'))
    json.dump({f: [list(M[a]) for a in range(3)] + [cam.data.lens] for f, M in path.items()}, open(os.path.join(KEYS, 'camera.json'), 'w'))
    print('FIRE DONE', m, 'men', flush=True)
else:
    import cv2
    import numpy as np
    shutil.rmtree(MADE, ignore_errors=True)
    subprocess.run([sys.executable, os.path.join(ROOT, 'render', 'inbetween.py'), KEYS, MADE, '--jobs', kw.get('jobs', '2'), '--shutter', kw.get('shutter', '0')], check=True)

    def rd(p):
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)[:, :, :3]
        return im.astype(np.float32) / (65535 if im.dtype == np.uint16 else 255)
    fs = sorted(int(q[2:6]) for q in os.listdir(FULL))
    rows = []
    for f in fs:
        a, b = rd(os.path.join(FULL, f'f_{f:04d}.png')), rd(os.path.join(MADE, f'f_{f:04d}.png'))
        print('%3d  %.1f dB' % (f, -10 * np.log10(np.mean((a - b) ** 2) + 1e-12)))
        rows.append(np.hstack([a, b]))
    pick = [rows[i] for i in sorted({int(v) for v in np.linspace(0, len(rows) - 1, int(kw.get('show', 5)))})]
    cv2.imwrite(os.path.join(out, 'check.png'), np.rint(np.vstack(pick) * 255).astype(np.uint8))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24', '-i', os.path.join(MADE, 'f_%04d.png'), '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv420p', os.path.join(out, 'living.mkv')], check=True)
