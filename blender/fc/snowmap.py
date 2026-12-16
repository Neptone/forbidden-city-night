"""Top-down sun / shelter map of the palace, for snow that lies where it really would.

A few days after a snowfall the snow is gone from the sunny courts but lingers in the shade of
walls and halls, and none ever fell under the eaves.  This bakes, once per build:

  R  winter daytime sun: three low suns (SE, S, SW, 30 deg up) - 1 = sunlit flat ground, 0 = shade
  G  shelter: one sun straight overhead - 1 = open to the sky, 0 = under a roof or a tree canopy
  B  footfall: 1 = snow trodden and churned where people stood or walked (fc.people.FOOTFALL)

The same render also records the height of the top surface (in its blue channel, before the
footfall replaces it), from which drifts() heaps snow against the foot of every wall, terrace and
gate the night wind has blown it into.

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
    # people and the festival's lanterns, frames and fires neither stand in the map nor shade it:
    # snow lies on under them, and drifts never heap against them (the 鳌山 stays - it is a hill)
    crowd = set()
    for cn in ('People', 'Lanterns', 'Festival_fire'):
        pc = bpy.data.collections.get(cn)
        if pc is not None:
            crowd |= {o.name for o in pc.all_objects if not o.name.startswith('Aoshan')}
    for ob in sc.objects:
        if ob.name in crowd:
            # people neither stand in the map nor shade it: the snow lies on under their feet
            vis[ob.name] = ('hide_render', ob.hide_render)
            ob.hide_render = True
        elif ob.type == 'LIGHT' or ob.name in SKIP:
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
        # height of the surface seen from above, (z + 50) / 100, in the blue channel - the suns
        # are pure red and green, so it adds to nothing else
        nt = white.node_tree
        gm = nt.nodes.new('ShaderNodeNewGeometry')
        sx = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(gm.outputs['Position'], sx.inputs[0])
        ad = nt.nodes.new('ShaderNodeMath')
        ad.operation = 'MULTIPLY_ADD'
        nt.links.new(sx.outputs[2], ad.inputs[0])
        ad.inputs[1].default_value = 0.01
        ad.inputs[2].default_value = 0.5
        lp = nt.nodes.new('ShaderNodeLightPath')
        cr = nt.nodes.new('ShaderNodeMath')
        cr.operation = 'MULTIPLY'
        nt.links.new(ad.outputs[0], cr.inputs[0])
        nt.links.new(lp.outputs['Is Camera Ray'], cr.inputs[1])     # seen, but lighting nothing
        bs.inputs['Emission Color'].default_value = (0, 0, 1, 1)
        nt.links.new(cr.outputs[0], bs.inputs['Emission Strength'])
        white.cycles.emission_sampling = 'NONE'      # or every triangle becomes a light
    except Exception as e:
        print('[snowmap] height pass unavailable:', e)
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
        r.image_settings.color_depth = '32'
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
    try:
        drifts(a[..., 2] * 100.0 - 50.0, G, B)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print('[snowmap] drifts failed:', e)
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


def _dmax(a):
    """3x3 maximum filter."""
    b = a.copy()
    b[1:] = np.maximum(b[1:], a[:-1])
    b[:-1] = np.maximum(b[:-1], a[1:])
    c = b.copy()
    c[:, 1:] = np.maximum(c[:, 1:], b[:, :-1])
    c[:, :-1] = np.maximum(c[:, :-1], b[:, 1:])
    return c


def drifts(H, G, B, rise=1.4, reach=7, depth=0.75, seed=5):
    """Heap drifted snow against the feet of walls, terraces and gate platforms.

    H: top-surface height map (m; < -40 where nothing was seen), G: open-sky map, B: footfall.
    Every open, level cell within `reach` px of a cell standing `rise` m above it gets a drift
    that is deepest at the wall (about `depth` m, varying along it) and slopes away to nothing;
    the surface runs on into the wall itself so the two meet without a gap."""
    from .core import MB, coll
    from . import mats
    t_ = __import__('time').time()
    if os.environ.get('FC_DRIFT_DEBUG'):
        np.save(os.environ['FC_DRIFT_DEBUG'], np.stack([H, G, B]).astype(np.float32))
    h_, w_ = H.shape
    valid = H > -40.0
    Hn = np.where(valid, H, -1e3).astype(np.float32)
    lo = -_dmax(-Hn)                                   # 3x3 minimum
    level = valid & (Hn - lo < 0.3)                    # not standing on the lip of a drop
    # distance (px) to the nearest wall: the top edge of a sheer face (a metre's drop within half a
    # metre - hill slopes never), standing `rise` above this cell
    cliff = valid & (Hn - lo > 1.0)
    dist = np.full(H.shape, 99, np.int16)
    M = np.where(cliff, Hn, -1e3).astype(np.float32)
    for k in range(1, reach + 1):
        M = _dmax(M)
        dist[(M - Hn > rise) & (dist == 99)] = k
    xs = X0 + (np.arange(w_) + 0.5) * RES
    ys = Y0 + (np.arange(h_) + 0.5) * RES
    ax, ay = np.abs(xs)[None, :], ys[:, None]
    axis = ax < 4.4                                    # the swept 御路 and its gate passages
    # the palace, the south axis and its walled square - not the lanes of the city round it
    inside = np.where(ay < -1240, ax < 58, np.where(ay < -578, ax < 320, np.where(ay < 800, ax < 420, ax < 240)))
    ok = level & (dist < 99) & (G > 0.55) & (B < 0.3) & ~axis & inside
    r = np.random.default_rng(seed)
    var = blur(r.random(H.shape).astype(np.float32), 3.0)
    var = (var - var.min()) / max(float(var.max() - var.min()), 1e-6)
    var = np.clip((var - 0.3) / 0.4, 0, 1)
    wgt = np.clip(1.0 - (dist.astype(np.float32) - 0.5) / (reach + 0.5), 0, 1)
    hgt = np.where(ok, depth * wgt ** 1.7 * (0.3 + 0.95 * var), 0.0).astype(np.float32)
    hgt = blur(hgt, 0.8) * ok
    act = ok & (hgt > 0.02)
    Z = np.where(act, Hn + hgt - 0.03, -1e3).astype(np.float32)
    # carry the surface on into the wall: cells whose top stands above the drift beside them
    for _ in range(2):
        Zd = _dmax(Z)
        ext = ~act & (Zd > -1e2) & (Hn > Zd + 0.3)
        Z = np.where(ext, Zd, Z)
        act = act | ext
    # quads over every 2x2 block of active cells that does not span a drop
    a00, a01, a10, a11 = act[:-1, :-1], act[:-1, 1:], act[1:, :-1], act[1:, 1:]
    z00, z01, z10, z11 = Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]
    zmx = np.maximum(np.maximum(z00, z01), np.maximum(z10, z11))
    zmn = np.minimum(np.minimum(z00, z01), np.minimum(z10, z11))
    q = a00 & a01 & a10 & a11 & (zmx - zmn < 0.9)
    qj, qi = np.nonzero(q)
    if len(qj) == 0:
        print('[snowmap] no drifts')
        return None
    used = np.zeros(H.shape, bool)
    for dj in (0, 1):
        for di in (0, 1):
            used[qj + dj, qi + di] = True
    idx = np.full(H.shape, -1, np.int64)
    vj, vi = np.nonzero(used)
    idx[vj, vi] = np.arange(len(vj))
    V = np.c_[xs[vi], ys[vj], Z[vj, vi]].astype(np.float32)
    F = np.c_[idx[qj, qi], idx[qj, qi + 1], idx[qj + 1, qi + 1], idx[qj + 1, qi]]
    mb = MB()
    mb.add(V, F, UV=np.zeros((F.size, 2), np.float32), mat=0, smooth=True)
    C = bpy.data.collections.get('Ground') or bpy.context.scene.collection
    ob = mb.obj('Snow_drifts', [mats.mat('snow_drift')], C)
    print(f'[snowmap] drifts: {len(F):,} quads, {int(act.sum()):,} cells, max {float(hgt.max()):.2f} m '
          f'in {__import__("time").time() - t_:.1f}s')
    return ob
