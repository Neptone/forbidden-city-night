"""Build the late-Ming Forbidden City scene and save it as a .blend.

usage: /opt/bpyenv/bin/python build.py [--out scene.blend] [--lod full|lite] [--no-city]
"""
import sys
import os
import time
import argparse
import resource

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import addon_utils


def peak():
    """The most memory the build has needed so far (it has to fit beside the system into 16 GB)."""
    return f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GB'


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
    print(f'[build] geometry {time.time() - t0:.1f}s, {peak()}', flush=True)
    from fc import look
    env.moon()
    env.render_settings(a.engine, (3840, 2160), samples=128)
    look.apply()
    shots.setup()
    from fc import core, snowmap
    print(f'[build] unused mesh data dropped: {core.slim_meshes():.0f} MB, {peak()}', flush=True)     # (before the snow map: it needs the room)
    snowmap.bake()
    print(f'[build] snow map, {peak()}', flush=True)
    env.haze_outputs()                          # (the drifts and boot prints brought new materials)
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
    print(f'[build] saved {a.out}, {peak()}')


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(argv)
