"""Top-down sun / shelter map of the palace, for snow that lies where it really would.

A few days after a snowfall the snow is gone from the sunny courts but lingers in the shade of
walls and halls, and none ever fell under the eaves.  This bakes, once per build:

  R  winter daytime sun: three low suns (SE, S, SW, 30 deg up) - 1 = sunlit flat ground, 0 = shade
  G  shelter: one sun straight overhead - 1 = open to the sky, 0 = under a roof or a tree canopy
  B  footfall: 1 = snow trodden and churned where people stood or walked (fc.people.FOOTFALL)

with an orthographic camera looking straight down.  Roofs, brackets and trees are hidden from the
camera but still cast shadows, so the map records the ground (or terrace, or wall top) beneath
them.  Materials sample it by world XY (see mats._snow_field)."""
import os
import math
import numpy as np
import bpy
from mathutils import Vector
from . import tex

X0, X1, Y0, Y1 = -430.0, 430.0, -2000.0, 900.0
RES = 0.5                     # metres per pixel
NAME = 'shade_map.png'
OCCLUDE_ONLY = ('_roof', '_pavroof', '_cross', '_dg1', '_dg2')
TREES = ('pine', 'cypress', 'bare', 'trees')
SKIP = ('MoonDisc', 'Distant_hills', 'Aoshan_haze')


def path():
    return os.path.join(tex.CACHE, NAME)


def ensure_placeholder():
    """Materials load the map by path; write a neutral one if it has never been baked."""
    p = path()
    if os.path.exists(p):
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    im = bpy.data.images.new('shade_map_tmp', 4, 4, alpha=False)
    im.pixels.foreach_set(np.tile(np.array([0.6, 1.0, 0.0, 1.0], np.float32), 16))
    im.filepath_raw = p
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)


def _box_blur(a, r, axis):
    if r <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def blur(a, sigma_px):
    """Gaussian-ish blur: three box passes per axis."""
    r = int(round((math.sqrt(4 * sigma_px * sigma_px + 1) - 1) / 2))
    for _ in range(3):
        a = _box_blur(a, r, 0)
        a = _box_blur(a, r, 1)
    return a


def _sun(name, az, el, color, energy, C):
    L = bpy.data.lights.new(name, 'SUN')
    L.color = color
    L.energy = energy
    L.angle = math.radians(3.0)
    ob = bpy.data.objects.new(name, L)
    C.objects.link(ob)
    d = Vector((math.sin(math.radians(az)) * math.cos(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el)),
                math.sin(math.radians(el))))
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    return ob


def trample(w, h):
    """Rasterise fc.people.FOOTFALL onto the map grid: soft disks where people stand, capsules
    along the tracks they walked, the overlap churned hardest."""
    from . import people
    acc = np.zeros((h, w), np.float32)
    xs = X0 + (np.arange(w) + 0.5) * RES
    ys = Y0 + (np.arange(h) + 0.5) * RES
    for f in people.FOOTFALL:
        if f[0] == 'spot':
            _, x, y, rad, wt = f
            x0, x1, y0, y1 = x - rad * 2, x + rad * 2, y - rad * 2, y + rad * 2
        else:
            _, xa, ya, xb, yb, rad, wt = f
            x0, x1, y0, y1 = min(xa, xb) - rad * 2, max(xa, xb) + rad * 2, min(ya, yb) - rad * 2, max(ya, yb) + rad * 2
        i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1)
        j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1)
        if i1 <= i0 or j1 <= j0:
            continue
        gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
        if f[0] == 'spot':
            d = np.hypot(gx - x, gy - y)
        else:
            vx, vy = xb - xa, yb - ya
            t = np.clip(((gx - xa) * vx + (gy - ya) * vy) / max(vx * vx + vy * vy, 1e-6), 0, 1)
            d = np.hypot(gx - (xa + t * vx), gy - (ya + t * vy))
        v = wt * np.clip(1.5 - d / rad, 0, 1)
        acc[j0:j1, i0:i1] = 1 - (1 - acc[j0:j1, i0:i1]) * (1 - np.clip(v, 0, 1))
    return blur(acc, 0.35 / RES)


def bake(spp=4, sun_el=30.0):
    sc = bpy.context.scene
    r = sc.render
    vl = bpy.context.view_layer
    t_ = __import__('time').time()
    saved = dict(engine=r.engine, rx=r.resolution_x, ry=r.resolution_y, pct=r.resolution_percentage, cam=sc.camera, film=r.film_transparent,
                 comp=r.use_compositing, seq=r.use_sequencer, mb=r.use_motion_blur, vt=sc.view_settings.view_transform,
                 look=sc.view_settings.look, expo=sc.view_settings.exposure, gamma=sc.view_settings.gamma, world=sc.world,
                 samples=sc.cycles.samples, bounces=sc.cycles.max_bounces, denoise=sc.cycles.use_denoising,
                 adaptive=sc.cycles.use_adaptive_sampling, fmt=r.image_settings.file_format, depth=r.image_settings.color_depth,
                 mode=r.image_settings.color_mode, override=vl.material_override, fpath=r.filepath)
    vis = {}
    for ob in sc.objects:
        if ob.type == 'LIGHT' or ob.name in SKIP:
            vis[ob.name] = ('hide_render', ob.hide_render)
            ob.hide_render = True
        elif ob.name.endswith(OCCLUDE_ONLY) or any(t in ob.name.lower() for t in TREES):
            vis[ob.name] = ('visible_camera', ob.visible_camera)
            ob.visible_camera = False
    C = bpy.data.collections.new('ShadeBake')
    sc.collection.children.link(C)
    k = math.pi / (3 * math.sin(math.radians(sun_el)))         # flat open ground in full sun -> R = 1
    suns = [_sun(f'bake_sun_{a}', a, sun_el, (1, 0, 0), k, C) for a in (150, 180, 210)]
    suns.append(_sun('bake_sun_top', 0.0, 90.0, (0, 1, 0), math.pi, C))
    cd = bpy.data.cameras.new('bake_cam')
    cd.type = 'ORTHO'
    W, H = X1 - X0, Y1 - Y0
    cd.ortho_scale = max(W, H)
    cd.clip_start, cd.clip_end = 1.0, 2000.0
    cam = bpy.data.objects.new('bake_cam', cd)
    C.objects.link(cam)
    cam.location = ((X0 + X1) / 2, (Y0 + Y1) / 2, 600.0)
    cam.rotation_euler = (0, 0, 0)
    wd = bpy.data.worlds.new('bake_black')
    wd.color = (0, 0, 0)
    try:
        wd.use_nodes = True
    except Exception:
        pass
    if wd.node_tree:
        for nd in wd.node_tree.nodes:
            if nd.type == 'BACKGROUND':
                nd.inputs['Color'].default_value = (0, 0, 0, 1)
                nd.inputs['Strength'].default_value = 0.0
    white = bpy.data.materials.new('bake_white')
    white.diffuse_color = (1, 1, 1, 1)
    try:
        white.use_nodes = True
        bs = white.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (1, 1, 1, 1)
        bs.inputs['Roughness'].default_value = 1.0
        bs.inputs['Specular IOR Level'].default_value = 0.0
    except Exception:
        pass
    raw = os.path.join(tex.CACHE, 'shade_raw.exr')
    try:
        sc.camera = cam
        sc.world = wd
        vl.material_override = white
        r.engine = 'CYCLES'
        r.resolution_x, r.resolution_y, r.resolution_percentage = int(W / RES), int(H / RES), 100
        r.film_transparent = False
        r.use_compositing = False
        r.use_sequencer = False
        r.use_motion_blur = False
        sc.view_settings.view_transform = 'Standard'
        sc.view_settings.look = 'None'
        sc.view_settings.exposure = 0.0
        sc.view_settings.gamma = 1.0
        sc.cycles.samples = spp
        sc.cycles.max_bounces = 0
        sc.cycles.use_denoising = False
        sc.cycles.use_adaptive_sampling = False
        r.image_settings.file_format = 'OPEN_EXR'
        r.image_settings.color_depth = '16'
        r.image_settings.color_mode = 'RGB'
        r.filepath = raw
        bpy.ops.render.render(write_still=True)
    finally:
        sc.camera = saved['cam']
        sc.world = saved['world']
        vl.material_override = saved['override']
        r.engine = saved['engine']
        r.resolution_x, r.resolution_y, r.resolution_percentage = saved['rx'], saved['ry'], saved['pct']
        r.film_transparent, r.use_compositing, r.use_sequencer, r.use_motion_blur = saved['film'], saved['comp'], saved['seq'], saved['mb']
        sc.view_settings.view_transform, sc.view_settings.look = saved['vt'], saved['look']
        sc.view_settings.exposure, sc.view_settings.gamma = saved['expo'], saved['gamma']
        sc.cycles.samples, sc.cycles.max_bounces = saved['samples'], saved['bounces']
        sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling = saved['denoise'], saved['adaptive']
        r.image_settings.file_format, r.image_settings.color_depth = saved['fmt'], saved['depth']
        r.image_settings.color_mode = saved['mode']
        r.filepath = saved['fpath']
        for name, (attr, v) in vis.items():
            setattr(bpy.data.objects[name], attr, v)
        for ob in list(C.objects):
            data = ob.data
            bpy.data.objects.remove(ob)
            if isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
        bpy.data.collections.remove(C)
        bpy.data.worlds.remove(wd)
        bpy.data.materials.remove(white)
    # post-process: soften (the sun moves through the day), store as an 8-bit data PNG
    im = bpy.data.images.load(raw)
    w, h = im.size
    buf = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    a = buf.reshape(h, w, 4)
    R = blur(np.clip(a[..., 0], 0, 1), 2.0 / RES)
    G = blur(np.clip(a[..., 1], 0, 1), 0.6 / RES)
    B = trample(w, h)
    out = np.stack([R, G, B, np.ones_like(R)], -1).astype(np.float32)
    p = path()
    old = bpy.data.images.get(NAME)
    tmp = bpy.data.images.new('shade_map_out', w, h, alpha=False)
    tmp.pixels.foreach_set(out.ravel())
    tmp.filepath_raw = p
    tmp.file_format = 'PNG'
    tmp.save()
    bpy.data.images.remove(tmp)
    if old is not None:
        old.reload()
    try:
        os.remove(raw)
    except OSError:
        pass
    print(f'[snowmap] baked {w}x{h} in {__import__("time").time() - t_:.1f}s  sunlit {float((R > 0.5).mean()):.2f}  open {float((G > 0.5).mean()):.2f}')
    return p
