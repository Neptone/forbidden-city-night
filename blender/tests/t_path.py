"""Does the camera brush against anything on its way?  Nothing is rendered; about a minute for the whole film.

  python tests/t_path.py cache/fc_full.blend [step=4] [near=2.0] [shots=S04,S05] [code=1]      (code: the path in fc/shots.py, not the scene's)

For every step-th frame it finds the nearest point of everything that comes within `near` metres of the camera, and prints shot
by shot what that was, at which frame and on which side.  What lies underfoot is told apart: there it gives the least height of
the camera above it.  (People on the move are looked at where they stand in the first frame of the shot: see `walkers`.)"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy
import numpy as np
from mathutils import Vector

from fc import shots

kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
step, near = int(kw.get('step', 4)), float(kw.get('near', 2.0))
only = [s for s in kw.get('shots', '').split(',') if s]
t0 = time.time()
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
sc = bpy.context.scene
print('LOADED', round(time.time() - t0, 1), 's')
RING = [Vector((math.cos(a), math.sin(a), 0.0)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]


def boxes(dg):
    """Everything the camera can see, copies made by instancing too: (object, its matrix, the inverse), and their boxes in the world."""
    who, lo, hi = [], [], []
    for it in dg.object_instances:
        ob = it.object
        if ob.type != 'MESH' or not it.show_self or ob.original.hide_render or not ob.original.visible_camera or not len(ob.data.polygons):
            continue
        M = it.matrix_world.copy()
        B = np.array([M @ Vector(c) for c in ob.bound_box])
        who.append((ob.original, M, M.inverted_safe()))
        lo.append(B.min(0))
        hi.append(B.max(0))
    return who, np.array(lo), np.array(hi)


def beside(ob, M, I, p):
    """[(distance, nearest point)] of the mesh around p: the nearest of all, and the nearest at eye level."""
    q, k = I @ p, M.median_scale or 1.0
    out = []
    ok, co, _, _ = ob.closest_point_on_mesh(q, distance=near / k)
    if ok:
        out.append(M @ co)
        if out[0].z < p.z - 0.6 * (out[0] - p).length:                     # that was the ground: what stands on it?
            R = I.to_3x3()
            for d in RING:
                ok, co, _, _ = ob.ray_cast(q, (R @ d).normalized(), distance=near / k)
                if ok:
                    out.append(M @ co)
    return [((w - p).length, w) for w in out]


path = shots.camera_path() if kw.get('code') == '1' else shots.baked_path()
for name, f0, n in shots.shot_frames():
    if only and not any(name.startswith(s) for s in only):
        continue
    sc.frame_set(f0)
    dg = bpy.context.evaluated_depsgraph_get()
    t1 = time.time()
    who, lo, hi = boxes(dg)
    found, height = {}, (1e9, 0, '')
    for f in range(f0, f0 + n, step):
        A = np.array(path[f][:3], float)
        p, fw, right = Vector(A[:, 3]), -A[:, 2], A[:, 0]
        for i in np.flatnonzero(((lo - near < A[:, 3]) & (hi + near > A[:, 3])).all(1)):
            ob, M, I = who[i]
            for d, w in beside(ob, M, I, p):
                v = np.array(w - p)
                if v[2] < -0.6 * d:
                    height = min(height, (d, f, ob.name))
                elif d < near:
                    key = ob.name.split('.')[0]
                    if d < found.get(key, (1e9,))[0]:
                        a, r = float(v @ fw), float(v @ right)
                        side = 'ahead' if a > abs(r) else 'behind' if -a > abs(r) else 'right' if r > 0 else 'left'
                        found[key] = (d, f, side, [round(float(x), 1) for x in w])
    say = '; '.join(f'{k} {v[0]:.2f} m {v[2]} @{v[1]} {v[3]}' for k, v in sorted(found.items(), key=lambda q: q[1][0])[:8])
    under = f'{height[0]:.2f} m over {height[2]} @{height[1]}' if height[2] else f'more than {near:g} m'
    print(f'{name:24s} {len(who)} things, {time.time() - t1:4.1f} s; height: {under}; beside: {say or "-"}', flush=True)
