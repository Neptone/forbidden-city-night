"""Build the late-Ming Forbidden City scene and save it as a .blend.

usage: /opt/bpyenv/bin/python build.py [--out scene.blend] [--lod full|lite] [--no-city]
"""
import sys
import os
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import addon_utils


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', 'forbidden_city_1644.blend'))
    ap.add_argument('--lod', default='full')
    ap.add_argument('--engine', default='CYCLES')
    a = ap.parse_args(argv)
    addon_utils.enable('cycles', default_set=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    from fc import tex, mats, site, env, shots
    t0 = time.time()
    tex.build_all()
    mats.reset()
    root, H = site.build_all(lod=a.lod)
    print(f'[build] geometry {time.time() - t0:.1f}s')
    from fc import look
    env.moon()
    env.render_settings(a.engine, (3840, 2160), samples=128)
    look.apply()
    shots.setup()
    from fc import snowmap
    snowmap.bake()
    env.haze_outputs()                          # (the drifts and boot prints brought new materials)
    from fc import core
    print(f'[build] unused mesh data dropped: {core.slim_meshes():.0f} MB')
    n_obj = len(bpy.data.objects)
    n_v = sum(len(o.data.vertices) for o in bpy.data.objects if o.type == 'MESH')
    print(f'[build] objects {n_obj}  mesh verts {n_v:,}  time {time.time() - t0:.1f}s')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for im in bpy.data.images:
        if im.source == 'FILE' and not im.packed_file:
            try:
                im.pack()
            except Exception:
                pass
    bpy.ops.wm.save_as_mainfile(filepath=a.out, compress=True)
    print('[build] saved', a.out)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(argv)
