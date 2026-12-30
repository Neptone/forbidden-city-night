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
  --also F,F,...   with --keys: these frames are key frames too
  --men N          with --keys: where people walk near the camera, render between two key frames every Nth frame too, but only the part
                   of the picture round them (part_####.json says which).  The camera's way changes little in a second, a stride much
                   (and the places that the camera sees between two key frames and neither of them shows, because a roof hid them in the one and they have
                   left the picture in the next: --no-patches leaves them out, and they are filled from round about)
  --format PNG|EXR 16-bit PNG (default) or half-float EXR
  --rebake         take the camera path, light and grade of every shot from fc/shots.py and fc/look.py as they are now, not as
                   they were when the .blend was built
  --strips N       render each frame in N horizontal strips and grade them in a process of its own, without the scene: the only way a
                   4K picture fits beside the city in 16 GB (default: 3 for 4K on a CPU, more for a shot whose scene leaves too little of the
                   memory free; 1 on a GPU)
  --keep-raw       keep the strips (raw_####_#.exr, some 300 MB a frame at 4K) when the frame has been graded
  --stale M        an empty frame older than M minutes (default 60) was left by a run that was stopped, and is rendered again;
                   0 when no other machine is at work on the same folder

For each shot the scene is first stripped of everything the shot cannot see (fc/cull.py) and saved by itself (OUT/scenes/S01.blend
and so on, removed when the shot is done; --keep-scenes leaves them); a second process renders from that file, with a third to a half
of the memory and time the whole scene would take (--whole).  Frames already on disk are skipped (placeholders are written first), so
several machines can share one output folder and an interrupted run can simply be restarted.
A shots.json describing the edit is written next to the frames for render/assemble.py.
"""
import sys
import os
import glob
import json
import argparse
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
import bpy
import addon_utils
import strips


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
    ap.add_argument('--also', default='')
    ap.add_argument('--men', type=int, default=0)
    ap.add_argument('--no-patches', action='store_true')
    ap.add_argument('--format', default='PNG')
    ap.add_argument('--stale', type=float, default=60.0)
    ap.add_argument('--whole', action='store_true')
    ap.add_argument('--rebake', action='store_true')
    ap.add_argument('--keep-scenes', action='store_true')
    ap.add_argument('--strips', type=int, default=0)
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--stage', default='', help=argparse.SUPPRESS)      # (how the script calls itself: 'scene', then 'frames')
    a = ap.parse_args(argv)
    w, h = (int(v) for v in a.res.lower().split('x'))
    a.given, a.strips = a.strips, a.strips or (-(-w * h // 3000000) if a.device == 'CPU' else 1)
    if a.men and a.keys:
        a.strips = max(a.strips, 2)                     # (a part is graded in the whole picture's place, which only the strips' way can)
    a.patch = a.men > 0 and a.keys > 0 and not a.no_patches
    return a


def strips_for(a, size):
    """Into how many strips the pictures of a shot are cut whose scene is a file of `size` bytes.  What the scene leaves free of the memory is all
    there is for a strip's passes and its denoising (measured: 5.8 bytes for each of the file, 960 for each pixel of a strip)."""
    w, h = (int(v) for v in a.res.lower().split('x'))
    if a.given or a.device != 'CPU' or a.strips < 2 or not hasattr(os, 'sysconf'):
        return a.strips
    room = 0.73 * os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') - 5.8 * size
    return min(max(a.strips, -(-h // max(int(room / 960 / w) - 2 * strips.OVER, 1))), 8)


def strips_of(a, e):
    """The number of strips for a shot, as it was settled when its scene was cut."""
    p = scene_file(a, e) + '.json'
    if a.given or not os.path.exists(p):
        return a.strips
    with open(p) as fh:
        return json.load(fh).get('strips', a.strips)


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


def data_out(sc, folder, walkers=0):
    """Have the compositor write more beside each picture (plain EXR files, see key_frame()): z, the depth; i, the number of the
    walker that is seen (0: nobody); and if anybody walks, a, how much of the pixel walkers cover, and r, which point of their
    bodies it shows (number_walkers())."""
    vl = sc.view_layers[0]
    vl.use_pass_object_index = True
    ng = sc.compositing_node_group
    fo = ng.nodes.new('CompositorNodeOutputFile')
    fo.directory = os.path.abspath(folder)
    f = fo.format
    f.media_type, f.file_format, f.color_mode, f.color_depth, f.exr_codec = 'IMAGE', 'OPEN_EXR', 'BW', '32', 'NONE'
    rl = next(n for n in ng.nodes if n.bl_idname == 'CompositorNodeRLayers')
    for nm, sk in (('z', 'Depth'), ('i', 'Object Index')) + ((('a', 'fc_walk'), ('r', 'fc_rest')) if walkers else ()):
        it = fo.file_output_items.new('RGBA' if nm == 'r' else 'FLOAT', nm)
        if nm in 'ar':
            it.override_node_format = True
            g = it.format
            g.media_type, g.file_format, g.color_mode, g.color_depth, g.exr_codec = 'IMAGE', 'OPEN_EXR', 'RGB' if nm == 'r' else 'BW', '16', 'NONE'
        ng.links.new(rl.outputs[sk], fo.inputs[nm])
    return fo


def number_walkers(sc, path, first, n):
    """Give everything that travels during the shot a number of its own (pass index), and write down how it goes: for every walker
    its mesh, its matrix and the weight of each pose of the stride at every frame; for every mesh its points at rest and how far
    each pose takes them.  Two more passes tell in which pixels walkers are seen, and which point of the mesh at rest it is that
    is seen there: with these render/inbetween.py knows where that point is at any other moment."""
    from mathutils import Euler, Matrix, Vector
    from fc.cull import _proto
    from fc.shots import _fcurves
    from keyframes import VEIL
    frames, mats, wts, which, meshes, names, still = range(first, first + n), [], [], [], [], {}, []
    for ob in list(sc.objects):
        act = ob.animation_data and ob.animation_data.action
        cs = {(c.data_path, c.array_index): [c.evaluate(f) for f in frames] for c in _fcurves(act)} if act and ob.type == 'MESH' else {}
        go = any(np.ptp(v) > 0.02 for (p, _), v in cs.items() if p == 'location')
        if not go and not ('fc_alive' in ob and any(np.ptp(v) > 1e-4 for v in cs.values())):         # (fc.people.alive: they only sway where they stand)
            continue
        at = lambda p, now: np.array([cs.get((p, a), [now[a]] * n) for a in range(3)]).T
        L, R, S = at('location', ob.location), at('rotation_euler', ob.rotation_euler), at('scale', ob.scale)
        mats.append([np.array(Matrix.LocRotScale(Vector(l), Euler(r, ob.rotation_mode), Vector(s)))[:3] for l, r, s in zip(L, R, S)])
        me = ob.data
        kb = me.shape_keys.key_blocks if me.shape_keys else []
        rest = np.empty(3 * len(me.vertices), np.float32)
        (kb[0].data if len(kb) else me.vertices).foreach_get('co', rest)
        if 'fc_rest' not in me.attributes:
            me.attributes.new('fc_rest', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', rest)
        kind = (me.name.split('.')[0], len(rest))           # (every walker has a copy of the mesh for himself)
        if kind not in names:
            names[kind] = len(meshes)
            P = []
            for k in list(kb)[1:]:
                co = np.empty_like(rest)
                k.data.foreach_get('co', co)
                P.append((co - rest).reshape(-1, 3))
            meshes.append(closer(me, rest.reshape(-1, 3), np.array(P, np.float32).reshape(-1, len(rest) // 3, 3), 0.012 if go else 0.04))
        which.append(names[kind])
        w = np.zeros((n, 8), np.float32)
        act = len(kb) and me.shape_keys.animation_data and me.shape_keys.animation_data.action
        curves = {c.data_path: c for c in _fcurves(act)} if act else {}
        for j, k in enumerate(list(kb)[1:]):
            c = curves.get(f'key_blocks["{k.name}"].value')
            w[:, j] = [c.evaluate(f) for f in frames] if c else k.value
        wts.append(w)
        still.append(not go)
        ob.pass_index = len(mats)
        ob['fc_walk'] = 1.0
        for m in {s.material for s in ob.material_slots if s.material}:
            _walk_pass(m)
    if mats:
        vl = sc.view_layers[0]
        for nm, ty in (('fc_walk', 'VALUE'), ('fc_rest', 'COLOR')):
            if nm not in vl.aovs:
                a = vl.aovs.add()
                a.name, a.type = nm, ty
    for ob in bpy.data.objects:                             # smoke: see keyframes.nearness()
        if ob.type == 'MESH' and any(o is not None and _thin(o) for o in (ob, _proto(ob))):
            ob.pass_index = VEIL
    at, flames = fires(sc)
    np.savez_compressed(path, mat=np.array(mats, np.float64).reshape(-1, n, 3, 4), weight=np.array(wts, np.float32).reshape(-1, n, 8), mesh=np.array(which, np.int32),
                        still=np.array(still, bool), fire=at, flames=flames,
                        **{f'rest{i}': r for i, (r, _) in enumerate(meshes)}, **{f'pose{i}': q.astype(np.float16) for i, (_, q) in enumerate(meshes)})
    return len(mats)


def _thin(ob):
    """Smoke, or air that is lit (fc.env.veil has marked their materials)."""
    return any(m and m.node_tree and any(n.name.startswith('veil') and n.label == 'smoke' for n in m.node_tree.nodes) for m in ob.data.materials)


def fires(sc):
    """Put out the flames in the braziers, but not their light: render/fires.py draws them into the finished frames.  Returns where
    the braziers of this shot stand (x, y, z, turn) and the flames of each (x, y, foot, radius, height)."""
    from fc.dressing import FLAMES
    m = bpy.data.materials.get('brazier_flame')
    at = []
    if m is not None and 'flames_on' in m.node_tree.nodes:                # (a scene built before this was thought of keeps its painted flames)
        m.node_tree.nodes['flames_on'].outputs[0].default_value = 0.0
        at = [v for ob in sc.objects if 'fc_fires' in ob for v in ob['fc_fires']]
    return np.array(at, float).reshape(-1, 4), np.array(FLAMES)


def closer(me, rest, pose, step=0.012):
    """The points of a mesh and, between the ends of every edge longer than `step`, some more: a boot has no points of its own from
    its ankle to its top, and render/inbetween.py wants to know how each place on it moves."""
    e = np.empty(2 * len(me.edges), np.int32)
    me.edges.foreach_get('vertices', e)
    a, b = e.reshape(-1, 2).T
    n = np.minimum(np.ceil(np.linalg.norm(rest[a] - rest[b], axis=1) / step).astype(int), 40)
    R, P = [rest], [pose]
    for k in np.unique(n[n > 1]):
        m = n == k
        for t in np.arange(1, k) / k:
            R.append(((1 - t) * rest[a[m]] + t * rest[b[m]]).astype(np.float32))
            P.append(((1 - t) * pose[:, a[m]] + t * pose[:, b[m]]).astype(np.float32))
    return np.concatenate(R), np.concatenate(P, 1)


def _walk_pass(m):
    """Have material m write the passes fc_walk (1 on a walker, 0 on anybody else who wears it) and fc_rest."""
    nt = m.node_tree
    if any(n.type == 'OUTPUT_AOV' and n.aov_name == 'fc_walk' for n in nt.nodes):
        return
    on, at, mul = nt.nodes.new('ShaderNodeAttribute'), nt.nodes.new('ShaderNodeAttribute'), nt.nodes.new('ShaderNodeVectorMath')
    on.attribute_type, on.attribute_name = 'OBJECT', 'fc_walk'
    at.attribute_name, mul.operation = 'fc_rest', 'SCALE'
    nt.links.new(at.outputs['Vector'], mul.inputs[0])
    nt.links.new(on.outputs['Fac'], mul.inputs['Scale'])
    for nm, out, sk in (('fc_walk', on.outputs['Fac'], 'Value'), ('fc_rest', mul.outputs[0], 'Color')):
        o = nt.nodes.new('ShaderNodeOutputAOV')
        o.aov_name = nm
        nt.links.new(out, o.inputs[sk])


def key_frame(sc, fo, f, ext='png'):
    """Render frame f as f_####.png, with z_####.exr, i_####.exr and so on beside it."""
    sc.render.use_overwrite, sc.render.use_placeholder = True, False
    sc.render.filepath = os.path.join(fo.directory, f'f_{f:04d}.{ext}')
    fo.file_name = f'k_{f:04d}_'                        # (a still gets no frame number of its own)
    bpy.ops.render.render(write_still=True)
    for c in reversed([it.name for it in fo.file_output_items]):        # (z last: a frame that has it is complete)
        os.replace(os.path.join(fo.directory, f'k_{f:04d}_{c}.exr'), os.path.join(fo.directory, f'{c}_{f:04d}.exr'))


def taken(a, f, ext):
    """Is frame f there already, or claimed (by an empty file) by someone who is rendering it?  What a run that was cut short
    has left unfinished is cleared away."""
    p = os.path.join(a.out, f'f_{f:04d}.{ext}')
    if strips.part(a.out, f):                           # (a part of it only, from a run with other key frames)
        for c in ('f', 'z', 'i', 'a', 'r', 'raw', 'part'):
            for q in glob.glob(os.path.join(a.out, f'{c}_{f:04d}[._]*')):
                os.remove(q)
        return False
    data = not a.keys or all(os.path.exists(os.path.join(a.out, f'{c}_{f:04d}.exr')) for c in 'iz')
    if a.strips > 1 and data and strips.there(a.out, f, a.strips):          # (only its grade is missing)
        return True
    if not os.path.exists(p):
        return False
    whole = os.path.getsize(p) > 0 and data
    if whole or time.time() - os.path.getmtime(p) < 60 * a.stale:
        return True
    os.remove(p)
    return False


def to_grade(a, e, ext):
    """The frames of a shot that lie there in strips."""
    ps = {f: os.path.join(a.out, f'f_{f:04d}.{ext}') for f in range(e['first'], e['first'] + e['n'])}
    fs = [f for f, p in ps.items() if a.strips > 1 and strips.there(a.out, f, a.strips) and not (os.path.exists(p) and os.path.getsize(p))]
    return sorted(fs, key=lambda f: (strips.part(a.out, f) is None, f))        # (parts first: they need the whole ones beside them)


def keyed(a, span):
    """The whole key frames of a shot that are there."""
    return [f for f in span if os.path.exists(os.path.join(a.out, f'z_{f:04d}.exr')) and not strips.part(a.out, f)]


def parts_to_do(a, e, lo, hi, ext):
    """[(frame, part of the picture, strips)] still to be rendered between the key frames, once these are there."""
    done = keyed(a, range(e['first'], e['first'] + e['n'])) if a.men and a.keys else []
    if len(done) < 2:
        return []
    from keyframes import near_people
    with open(os.path.join(a.out, 'camera.json')) as fh:
        cams, out = {int(k): v for k, v in json.load(fh).items()}, []
    boxes = near_people(os.path.join(a.out, f"walk_{e['name'].split('_')[0]}.npz"), cams, e['first'], e['n'], *(int(v) for v in a.res.lower().split('x')))
    for p, q in zip(done, done[1:]):
        n = -(-(q - p) // a.men)
        for f in (p + round((q - p) * k / n) for k in range(1, n)):
            if f in boxes and lo <= f <= hi and p < f < q:
                pic = os.path.join(a.out, f'f_{f:04d}.{ext}')
                if not (strips.part(a.out, f) and os.path.exists(os.path.join(a.out, f'z_{f:04d}.exr'))
                        and (strips.there(a.out, f, 1) or (os.path.exists(pic) and os.path.getsize(pic)))):
                    b = boxes[f]
                    w, h = (int(v) for v in a.res.lower().split('x'))
                    out.append((f, b, max(1, -(-(b[2] - b[0]) * (b[3] - b[1]) * a.strips // (w * h)))))
    return out


def between_keys(a, span):
    """Frames half way between two key frames of a shot that have too little in common."""
    from keyframes import nearness, unseen
    done = keyed(a, span)
    if len(done) < 2:
        return []
    with open(os.path.join(a.out, 'camera.json')) as fh:
        cams, out = {int(k): v for k, v in json.load(fh).items()}, []
    for p, q in zip(done, done[1:]):
        if q - p > 2:
            wp, wq = nearness(a.out, p), nearness(a.out, q)
            if max(unseen(wp, cams[p], wq, cams[q]), unseen(wq, cams[q], wp, cams[p])) > a.unseen:
                out.append((p + q) // 2)
    return out


HOLE = 0.00015          # so large a place between two key frames may be in neither of them, as a share of the picture (about 35 x 35 pixels at 4K)
ROUNDS = 16             # so many patches at most between two key frames


def patches_name(a, e):
    return os.path.join(a.out, f"patched_{e['name'].split('_')[0]}.json")


def patched(a, e, lo, hi):
    """Has every hole between the key frames that are there been looked for, and filled?"""
    done = [f for f in keyed(a, range(e['first'], e['first'] + e['n'])) if lo <= f <= hi]
    if not a.keys or not a.patch or a.strips < 2 or not any(q - p <= a.keys for p, q in zip(done, done[1:])):
        return True
    try:
        t = os.path.getmtime(patches_name(a, e))
        with open(patches_name(a, e)) as fh:
            return json.load(fh) == done and all(os.path.getmtime(os.path.join(a.out, f'z_{f:04d}.exr')) <= t for f in done)
    except (OSError, ValueError):
        return False


THIN = {}               # how near everything is in the frames rendered so far, every fourth pixel: to read a 4K frame takes longer than to look it over


def thinned(a, f):
    from keyframes import nearness
    t = os.path.getmtime(os.path.join(a.out, f'z_{f:04d}.exr'))
    if THIN.get(f, (None,))[0] != t:
        w = nearness(a.out, f)
        THIN[f] = t, (w[::4, ::4].copy() if w.shape[1] > 2000 else w)
    return THIN[f][1]


def patches_to_do(a, e, lo, hi, clean):
    """[(frame, part of the picture, strips)]: what the camera sees between two key frames and neither they nor the ones beyond them show, nor what has been
    rendered between them by now.  For every pair at most one, where the hole is largest.  clean: the pairs that have none (any more)."""
    from keyframes import filler, lost
    every = keyed(a, range(e['first'], e['first'] + e['n']))
    with open(os.path.join(a.out, 'camera.json')) as fh:
        cams, out = {int(k): v for k, v in json.load(fh).items()}, []
    W, H = (int(v) for v in a.res.lower().split('x'))

    def look(i, p, q):
        """What has been rendered of the frames between the i-th key frame p and the next, q; and (the largest place that is missing, frame, all of them) at its most."""
        parts = [f for f in range(p + 1, q) if strips.part(a.out, f) and os.path.exists(os.path.join(a.out, f'z_{f:04d}.exr'))]
        ks = every[max(i - 1, 0):i + 3] + parts
        most = (HOLE, None, None)
        # (a frame has room for one patch only: beside it, then)
        free = [f for f in range(p + 1, q) if f not in parts]
        for f in sorted({min(free, key=lambda g: abs(g - f)) for f in range(p + 1, q, max(1, (q - p) // 8))} if free else ()):
            hs = lost([(thinned(a, k), cams[k]) for k in ks], cams[f], W, H)
            if hs and hs[0][0] > most[0]:
                most = (hs[0][0], f, hs)
        return parts, most

    gaps = [(i, p, q) for i, (p, q) in enumerate(zip(every, every[1:])) if (p, q) not in clean and p >= lo and q <= hi and 2 < q - p <= a.keys]
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        found = list(pool.map(lambda g: look(*g), gaps))
    for (i, p, q), (parts, most) in zip(gaps, found):
        if most[1] is None or len([f for f in parts if filler(a.out, f)]) >= ROUNDS:
            clean.add((p, q))
            continue
        # the largest place, and those beside it that cost less with it than by themselves
        m = 0.014 * W                                       # (the denoiser cannot see beyond the edge of a part; and a frame later the hole lies elsewhere)
        big = lambda b: (max(0, int(b[0] - m) // 8 * 8), max(0, int(b[1] - m) // 8 * 8), min(W, -(-int(b[2] + m) // 8) * 8), min(H, -(-int(b[3] + m) // 8) * 8))
        size = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        box = big(most[2][0][1])
        for _, b in most[2][1:]:
            b = big(b)
            both = (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
            if size(both) < 1.15 * (size(box) + size(b)):
                box = both
        out.append((most[1], box, max(1, -(-size(box) * a.strips // (W * H)))))
        print(f'[render] between {p} and {q} up to {100 * sum(h for h, _ in most[2]):.2f} % of the picture is in neither', flush=True)
    return out


def load(blend, a):
    """A fresh copy of the scene with this run's settings."""
    from fc import env, shots
    bpy.ops.wm.open_mainfile(filepath=blend)
    addon_utils.enable('cycles', default_set=True)
    sc = bpy.context.scene
    if a.rebake and (a.whole or a.stage == 'scene'):         # (the shot's own scene has it already)
        shots.rebake()
    if a.keys:                                          # the way of the camera as it is in the scene, for inbetween.py
        with open(os.path.join(a.out, 'camera.json'), 'w') as fh:
            json.dump(shots.baked_path(), fh)
    sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in a.res.lower().split('x'))
    sc.render.resolution_percentage = 100
    env.fit(sc.compositing_node_group, sc.render.resolution_x)
    sc.cycles.samples = a.spp
    sc.render.use_persistent_data = True
    env.light_sampling(sc.world)
    gpu(a.device)
    picture_format(sc, a)
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    sc.frame_step = a.step
    return sc


def picture_format(sc, a):
    im = sc.render.image_settings
    if a.format.upper() == 'EXR':
        im.file_format = 'OPEN_EXR'
        im.color_depth = '16'
        im.exr_codec = 'DWAA'
    else:
        im.file_format = 'PNG'
        im.color_mode = 'RGB'
        im.color_depth = '16'
        im.compression = 0 if a.keys else 15              # (at 4K packing a key frame took as long as grading it, and it is gone once its shot is made)


def scene_file(a, e, what=''):
    return os.path.join(os.path.abspath(a.out), 'scenes', e['name'].split('_')[0] + what + '.blend')


def is_cut(a, blend, e):
    """Is the shot's own scene there, cut from this .blend, fine enough for this size of picture and, with --rebake, from the present code?"""
    from fc import cull
    try:
        with open(scene_file(a, e) + '.json') as fh:
            was = json.load(fh)
    except (OSError, ValueError):
        return False
    code = max(os.path.getmtime(os.path.join(ROOT, 'fc', f'{m}.py')) for m in ('shots', 'look', 'env', 'cull')) if a.rebake else 0
    return (os.path.exists(scene_file(a, e)) and was['blend'] == os.path.getmtime(blend) and was['rebake'] == a.rebake and was['made'] > code
            and was['width'] >= min(int(a.res.lower().split('x')[0]), cull.FINE))


def cut_scene(a, blend, e):
    """The scene with only what this shot can see, in a file of its own.  A process that has once held the whole of it never gives
    that memory back; one that opens this file has it for the picture."""
    from fc import cull
    made, p = time.time(), scene_file(a, e)
    sc = load(blend, a)
    cull.for_shot(e['name'])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f'{p[:-6]}_{os.getpid()}.blend'
    bpy.ops.wm.save_as_mainfile(filepath=tmp, copy=True, compress=False)
    os.replace(tmp, p)
    with open(p + '.json', 'w') as fh:
        n = strips_for(a, os.path.getsize(p))
        json.dump(dict(blend=os.path.getmtime(blend), width=min(sc.render.resolution_x, cull.FINE), rebake=a.rebake, made=made, strips=n), fh)
    print(f"[render] {e['name']}: scene of {os.path.getsize(p) / 1e9:.2f} GB in {time.time() - made:.0f}s; pictures in {n} strips", flush=True)


def to_do(a, e, lo, hi, ext):
    """The frames of a shot that are still to be rendered, as far as is known by now."""
    f0, f1, last = max(lo, e['first']), min(hi, e['first'] + e['n'] - 1), e['first'] + e['n'] - 1
    if a.keys:
        todo = [f for f in sorted({*range(e['first'], last, a.keys), last, *(int(f) for f in a.also.split(',') if f)}) if f0 <= f <= f1]
    else:
        todo = list(range(f0 + (1 - f0) % a.step, f1 + 1, a.step))      # on the step grid, so --step 2 picks the same frames in every run
    todo = [f for f in todo if not taken(a, f, ext)]
    if a.keys and not todo:
        todo = [f for f in between_keys(a, range(e['first'], last + 1)) if f0 <= f <= f1]
    return todo


def one_by_one(a, blend, shots_, lo, hi, ext):
    """Every shot in processes of its own: what Blender still holds of one when it opens the next would not fit into 16 GB."""
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    me = os.path.abspath(__file__)
    start = [bpy.app.binary_path, '-b', '-P', me, '--'] if bpy.app.binary_path else [sys.executable, me]
    if bpy.data.filepath:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    failed = []
    usual = a.strips
    for e in shots_:
        a.strips = usual
        a.strips = strips_of(a, e)
        stages = [] if patched(a, e, lo, hi) and not (to_do(a, e, lo, hi, ext) or parts_to_do(a, e, lo, hi, ext)) else ['frames'] if a.whole or is_cut(a, blend, e) else ['scene', 'frames']
        if a.strips > 1 and (stages or to_grade(a, e, ext)):
            stages.append('grade')
        if not stages:
            continue
        for stage in stages:
            if subprocess.run(start + argv + ['--blend', blend, '--shots', e['name'], '--stage', stage]).returncode:
                failed.append(e['name'])
                break
            a.strips = strips_of(a, e)
        else:
            if not a.whole and not a.keep_scenes and patched(a, e, 1, 10 ** 9) and not to_do(a, e, 1, 10 ** 9, ext) and not parts_to_do(a, e, 1, 10 ** 9, ext):
                for p in (scene_file(a, e), scene_file(a, e) + '.json', scene_file(a, e, '_grade')):
                    if os.path.exists(p):
                        os.remove(p)
    if failed:
        sys.exit(f'[render] not finished: {", ".join(failed)} (the same command goes on from here)')


def grade(a, e, ext):
    """The frames that lie there in strips, joined and graded, with nothing else in memory."""
    from fc import env
    todo = to_grade(a, e, ext)
    if not todo:
        return
    W, H = (int(v) for v in a.res.lower().split('x'))
    g = strips.open_grade(scene_file(a, e, '_grade'), W, H, env.fit)
    picture_format(g, a)
    for fs in strips.together(a.out, todo, a.strips, W):
        t1 = time.time()
        p, *others = (os.path.join(os.path.abspath(a.out), f'f_{f:04d}.{ext}') for f in fs)
        tmp = os.path.join(os.path.abspath(a.out), f'graded_{fs[0]:04d}.{ext}')
        strips.grade(g, a.out, fs, a.strips, tmp)
        for q in others:                                # (one picture for all the patches in it)
            if os.path.exists(q):
                os.remove(q)
            try:
                os.link(tmp, q)
            except OSError:
                shutil.copyfile(tmp, q)
        os.replace(tmp, p)
        for f in fs if not a.keep_raw else ():
            strips.drop(a.out, f, a.strips)
        print(f'[render] graded {" ".join(str(f) for f in fs)} {time.time() - t1:.1f}s', flush=True)


def main():
    a = args_()
    addon_utils.enable('cycles', default_set=True)
    blend = os.path.abspath(a.blend or bpy.data.filepath)
    from fc import env, shots
    ext = 'exr' if a.format.upper() == 'EXR' else 'png'
    os.makedirs(a.out, exist_ok=True)
    edit = [dict(name=n, first=f, n=c, nominal=shots.frames_for(s), dissolve=s[4] > 0, caption=shots.CAPTIONS.get(n))
            for (n, f, c), s in zip(shots.shot_frames(), shots.SHOTS)]
    if not a.stage:
        with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
            json.dump(dict(fps=shots.FPS, handle=shots.HANDLE, step=a.step, keys=a.keys, shots=edit), fh, indent=1)
    want = [s.strip() for s in a.shots.split(',') if s.strip()]
    lo, hi = (int(v) for v in a.frames.split('-')) if a.frames else (1, 10 ** 9)
    t0 = time.time()
    mine = [e for i, e in enumerate(edit) if (not want or e['name'] in want or e['name'].split('_')[0] in want or str(i + 1) in want)
            and e['first'] <= hi and e['first'] + e['n'] > lo]
    if not a.stage:
        one_by_one(a, blend, mine, lo, hi, ext)
        print(f'[render] all done in {time.time() - t0:.0f}s')
        return
    for e in mine:
        a.strips = strips_of(a, e)
        if a.stage == 'scene':
            cut_scene(a, blend, e)
            continue
        if a.stage == 'grade':
            grade(a, e, ext)
            continue
        f0, f1 = max(lo, e['first']), min(hi, e['first'] + e['n'] - 1)
        f0 += 0 if a.keys else (1 - f0) % a.step
        todo = to_do(a, e, lo, hi, ext)
        if not todo and patched(a, e, lo, hi) and not parts_to_do(a, e, lo, hi, ext):
            continue
        sc = load(blend if a.whole else scene_file(a, e), a)
        sc.frame_start, sc.frame_end = f0, f1
        sc.render.filepath = os.path.join(os.path.abspath(a.out), 'f_####')
        print(f"[render] {e['name']}: frames {f0}-{f1} step {a.keys or a.step}, {len(todo)} to do -> {a.out}/f_####.{ext}", flush=True)
        if not a.keys and a.strips < 2:
            bpy.ops.render.render(animation=True)
            continue
        if a.strips > 1:
            os.makedirs(os.path.dirname(scene_file(a, e)), exist_ok=True)
            strips.save_grade(sc, scene_file(a, e, '_grade'))
            sc.view_layers[0].use_pass_mist = False
        if a.keys:
            m = number_walkers(sc, os.path.join(a.out, f"walk_{e['name'].split('_')[0]}.npz"), e['first'], e['n'])
            print(f'[render] {m} walkers', flush=True)
            sc.view_layers[0].use_pass_object_index = True
            fo = data_out(sc, a.out, m) if a.strips < 2 else None
        while todo:
            made = 0
            for f in todo:
                if taken(a, f, ext):                    # (by another machine, since)
                    continue
                open(os.path.join(a.out, f'f_{f:04d}.{ext}'), 'wb').close()
                sc.frame_set(f)
                env.set_pixel(sc)
                t1 = time.time()
                if a.strips > 1:
                    strips.render(sc, os.path.abspath(a.out), f, a.strips)
                else:
                    key_frame(sc, fo, f, ext)
                made += 1
                print(f'[render] key {f} {time.time() - t1:.1f}s', flush=True)
            if not made or not a.keys:                  # (the rest is being rendered elsewhere)
                break
            todo = [f for f in between_keys(a, range(e['first'], e['first'] + e['n'])) if f0 <= f <= f1]
            if todo:
                print(f'[render] {len(todo)} more where the camera sees much that is new: {todo}', flush=True)
        parts = parts_to_do(a, e, lo, hi, ext)
        if parts:
            print(f'[render] {len(parts)} times the part round the people near the camera', flush=True)
        for f, box, n in parts:
            sc.frame_set(f)
            env.set_pixel(sc)
            t1 = time.time()
            strips.render(sc, os.path.abspath(a.out), f, n, box)
            print(f'[render] part {f} {box[2] - box[0]}x{box[3] - box[1]} at {box[0]},{box[1]} {time.time() - t1:.1f}s', flush=True)
        clean = set()
        while not patched(a, e, lo, hi):
            t1 = time.time()
            holes = patches_to_do(a, e, lo, hi, clean)
            print(f'[render] {len(holes)} patches to fill what no key frame shows (looked for {time.time() - t1:.0f}s)', flush=True)
            for f, box, n in holes:
                sc.frame_set(f)
                env.set_pixel(sc)
                t1 = time.time()
                strips.render(sc, os.path.abspath(a.out), f, n, box, True)
                print(f'[render] patch {f} {box[2] - box[0]}x{box[3] - box[1]} at {box[0]},{box[1]} {time.time() - t1:.1f}s', flush=True)
            if not holes:
                with open(patches_name(a, e), 'w') as fh:
                    json.dump([f for f in keyed(a, range(e['first'], e['first'] + e['n'])) if lo <= f <= hi], fh)
    print(f'[render] done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
