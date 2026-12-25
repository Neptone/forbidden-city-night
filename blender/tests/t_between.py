"""How close render/inbetween.py comes to frames that were really rendered.

  python t_between.py <outdir> [keys=8] [n=33] [res=480x270] [spp=48] [lamp=1]        (bpy's Python; then, with OpenCV's:)
  python t_between.py <outdir> check [men=4]

The first call renders every frame of a small court - columns, a wall, a lamp, someone walking - and lays aside every
eighth as a key frame.  The second makes the frames between and prints how far they are from the rendered ones, next to a
plain cross-fade and to the nearest key frame.  Writes check.png: rendered, made, and their difference four times over.
lamp=1: whoever walks carries a light.  men=4: as if the part round the walker had been rendered every fourth frame too."""
import json
import math
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
out = sys.argv[1]
kw = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
KEYS, FULL = os.path.join(out, 'keys'), os.path.join(out, 'all')

if 'check' not in sys.argv:
    import bpy
    import addon_utils
    import numpy as np
    from mathutils import Vector
    sys.path.insert(0, os.path.join(ROOT, 'render'))
    from render_film import data_out, number_walkers, key_frame
    from fc.shots import cam_matrix
    k, n = int(kw.get('keys', 8)), int(kw.get('n', 33))
    w, h = (int(v) for v in kw.get('res', '480x270').split('x'))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable('cycles', default_set=True)
    sc = bpy.context.scene
    C = sc.collection

    def mat(name, a, b, scale):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        N, L = m.node_tree.nodes, m.node_tree.links
        t, g, r = N.new('ShaderNodeTexBrick'), N.new('ShaderNodeTexCoord'), next(x for x in N if x.bl_idname == 'ShaderNodeBsdfPrincipled')
        t.inputs['Color1'].default_value, t.inputs['Color2'].default_value, t.inputs['Scale'].default_value = (*a, 1), (*b, 1), scale
        L.new(g.outputs['Object'], t.inputs['Vector'])
        L.new(t.outputs['Color'], r.inputs['Base Color'])
        r.inputs['Roughness'].default_value = 0.8
        return m
    red, stone, blue = mat('r', (.5, .05, .03), (.4, .04, .03), 1.5), mat('s', (.7, .7, .72), (.5, .5, .55), 1.0), mat('b', (.12, .2, .7), (.08, .1, .4), 4.0)

    def put(ob, m, loc, sca):
        ob.data.materials.append(m)
        ob.location, ob.scale = loc, sca
    bpy.ops.mesh.primitive_plane_add(size=80)
    put(bpy.context.object, stone, (0, 20, 0), (1, 1, 1))
    bpy.ops.mesh.primitive_cube_add()
    put(bpy.context.object, red, (0, 24, 3), (12, .3, 3))
    for x in (-6, -2, 2, 6):
        bpy.ops.mesh.primitive_cylinder_add(radius=.35, depth=5, vertices=48)
        put(bpy.context.object, red, (x, 16, 2.5), (1, 1, 1))
    for x, y in ((-3, 9), (3.4, 7)):
        bpy.ops.mesh.primitive_cylinder_add(radius=.12, depth=3.4, vertices=24)
        put(bpy.context.object, stone, (x, y, 1.7), (1, 1, 1))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.25)
    ball = bpy.context.object
    put(ball, blue, (-3, 9, 3.6), (1, 1, 1))
    bpy.ops.mesh.primitive_cube_add()                       # someone walking across at 1.2 m a second, with a swinging arm
    man = bpy.context.object
    put(man, blue, (-1, 12, .85), (.22, .16, .85))
    bpy.ops.mesh.primitive_cube_add()
    arm = bpy.context.object
    put(arm, stone, (-1, 11.75, 1.1), (.06, .06, .35))
    for ob, x0 in ((man, -1.4), (arm, -1.4)):
        for f in (1, n):
            ob.location.x = x0 + 1.2 * (f - 1) / 24
            ob.keyframe_insert('location', index=0, frame=f)
        act = ob.animation_data.action
        from fc.shots import _fcurves
        for c in _fcurves(act):
            for p in c.keyframe_points:
                p.interpolation = 'LINEAR'
    for f in range(1, n + 1, 3):
        arm.rotation_euler.y = 0.6 * math.sin(f / 24 * 2 * math.pi * .95)
        arm.keyframe_insert('rotation_euler', index=1, frame=f)
    if kw.get('lamp'):
        lt = bpy.data.lights.new('carried', 'POINT')
        lt.energy, lt.color, lt.shadow_soft_size = 45, (1, .55, .2), .1
        o = bpy.data.objects.new('carried', lt)
        C.objects.link(o)
        for f in (1, n):
            o.location = (-1.0 + 1.2 * (f - 1) / 24, 11.4, 1.2)
            o.keyframe_insert('location', frame=f)
        for c in _fcurves(o.animation_data.action):
            for p in c.keyframe_points:
                p.interpolation = 'LINEAR'
    for loc, e, c in (((-4, 6, 4), 260, (1, .6, .3)), ((8, 2, 9), 500, (.6, .7, 1))):
        lt = bpy.data.lights.new('l', 'POINT')
        lt.energy, lt.color, lt.shadow_soft_size = e, c, .3
        o = bpy.data.objects.new('l', lt)
        o.location = loc
        C.objects.link(o)
    sc.world = bpy.data.worlds.new('w')
    sc.world.color = (.01, .015, .03)
    cam = bpy.data.cameras.new('c')
    cam.lens = 28
    co = bpy.data.objects.new('c', cam)
    C.objects.link(co)
    sc.camera = co
    sc.render.engine = 'CYCLES'
    sc.cycles.samples, sc.cycles.use_denoising = int(kw.get('spp', 48)), True
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.image_settings.color_mode, sc.render.image_settings.color_depth = 'RGB', '16'
    sc.view_layers[0].use_pass_z = True
    ng = bpy.data.node_groups.new('C', 'CompositorNodeTree')
    ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    sc.compositing_node_group = ng
    rl, go = ng.nodes.new('CompositorNodeRLayers'), ng.nodes.new('NodeGroupOutput')
    ng.links.new(rl.outputs['Image'], go.inputs[0])
    for d in (KEYS, FULL):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    m = number_walkers(sc, os.path.join(KEYS, 'walk_T01.npz'), 1, n)
    print('walkers', m)
    fo = data_out(sc, FULL, m)
    path = {}
    for f in range(1, n + 1):
        u = (f - 1) / 24                                    # 5 m a second forward, 2 to the side, rising
        M = cam_matrix(Vector((-2.5 + 2 * u, -2 + 5 * u, 1.8 + .8 * u)), Vector((0 + .5 * u, 18, 2.4)))
        path[f] = [list(M[r]) for r in range(3)] + [cam.lens]
        co.matrix_world = M
        sc.frame_set(f)
        co.matrix_world = M
        key_frame(sc, fo, f)
    for f in sorted({*range(1, n, k), n}):
        for nm in (f'f_{f:04d}.png', *(f'{c}_{f:04d}.exr' for c in 'ziar')):
            shutil.copy(os.path.join(FULL, nm), KEYS)
    json.dump(dict(fps=24, handle=0, step=1, keys=k, shots=[dict(name='T01', first=1, n=n, nominal=n)]), open(os.path.join(KEYS, 'shots.json'), 'w'))
    json.dump(path, open(os.path.join(KEYS, 'camera.json'), 'w'))
    print('rendered', n)
else:
    import cv2
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, 'render'))
    from keyframes import near_people, part, read_exr, write_exr
    at = lambda d, c, f: os.path.join(d, f'{c}_{f:04d}.' + ('png' if c == 'f' else 'json' if c == 'part' else 'exr'))
    for f in [int(q[5:9]) for q in os.listdir(KEYS) if q.startswith('part_')]:
        for c in ('f', 'z', 'i', 'a', 'r', 'part'):
            os.remove(at(KEYS, c, f))
    ks, H, W = sorted(int(f[2:6]) for f in os.listdir(KEYS) if f.startswith('f_')), *read_exr(at(FULL, 'z', 1)).shape
    near = near_people(os.path.join(KEYS, 'walk_T01.npz'), {int(k): v for k, v in json.load(open(os.path.join(KEYS, 'camera.json'))).items()}, 1, ks[-1], W, H)
    if 'men' in kw:
        for p, q in zip(ks, ks[1:]):
            for f in [f for f in range(p + int(kw['men']), q, int(kw['men'])) if f in near]:
                x0, y0, x1, y1 = near[f]
                m = np.zeros((H, W), bool)
                m[y0:y1, x0:x1] = True
                cv2.imwrite(at(KEYS, 'f', f), cv2.imread(at(FULL, 'f', f), cv2.IMREAD_UNCHANGED)[:, :, :3] * m[..., None])
                for c in 'ziar':
                    a = read_exr(at(FULL, c, f))
                    write_exr(at(KEYS, c, f), np.where(m if a.ndim == 2 else m[..., None], a, -1.0 if c == 'z' else 0.0), half=c in 'ar')
                json.dump(dict(box=near[f], n=1), open(at(KEYS, 'part', f), 'w'))
    made = os.path.join(out, 'made')
    shutil.rmtree(made, ignore_errors=True)
    subprocess.run([sys.executable, os.path.join(ROOT, 'render', 'inbetween.py'), KEYS, made, '--jobs', kw.get('jobs', '2'), '--shutter', kw.get('shutter', '0')], check=True)
    rd = lambda p: cv2.imread(p, cv2.IMREAD_UNCHANGED)[:, :, :3].astype(np.float32) / 65535
    n = ks[-1]
    T = {f: rd(os.path.join(FULL, f'f_{f:04d}.png')) for f in range(1, n + 1)}
    psnr = lambda a, b: -10 * np.log10(np.mean((a - b) ** 2) + 1e-12)
    rows = []
    for f in range(1, n + 1):
        a = max(k for k in ks if k <= f)
        b = min(k for k in ks if k >= f)
        t = (f - a) / max(b - a, 1)
        m = rd(os.path.join(made, f'f_{f:04d}.png'))
        rows.append((f, psnr(m, T[f]), psnr(T[a] * (1 - t) + T[b] * t, T[f]), psnr(T[a] if t < .5 else T[b], T[f]), cv2.Laplacian(m, cv2.CV_32F).std() / cv2.Laplacian(T[f], cv2.CV_32F).std()))
    R = np.array(rows)
    mid = ~np.isin(R[:, 0], ks)
    print('PSNR over the frames made: %.1f dB (worst %.1f); a cross-fade %.1f, the nearest key %.1f' % (R[mid, 1].mean(), R[mid, 1].min(), R[mid, 2].mean(), R[mid, 3].mean()))
    box = lambda f: (slice(near[f][1], near[f][3]), slice(near[f][0], near[f][2]))
    P = [psnr(rd(at(made, 'f', f))[box(f)], T[f][box(f)]) for f in range(1, n + 1) if f in near and f not in ks]
    if P:
        print('in the part of the picture round the walker: %.1f dB (worst %.1f)' % (np.mean(P), min(P)))
    print('on the key frames themselves: %.1f dB' % R[~mid, 1].mean())
    print('sharpness against the rendered frames: from %.2f to %.2f' % (R[:, 4].min(), R[:, 4].max()))
    f = int(kw.get('show', ks[1] + (ks[2] - ks[1]) // 2))
    m = rd(os.path.join(made, f'f_{f:04d}.png'))
    cv2.imwrite(os.path.join(out, 'check.png'), (np.clip(np.vstack([T[f], m, np.abs(T[f] - m) * 4]), 0, 1) * 255).astype(np.uint8))
