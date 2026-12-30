"""4K pictures in little memory: a frame is rendered in a few horizontal strips, their passes written down as they are, and in a
second process, which knows nothing of the scene, joined and put through the very grade that the scene's own compositor holds.
Used by render_film.py (--strips); the strips can be kept (--keep-raw) and graded anew when the look changes, without rendering."""
import glob
import json
import os

import numpy as np

import bpy
from keyframes import filler, part, read_exr, read_layers, write_exr

OVER = 40                                   # rows that two strips share (what the denoiser does near an edge it cannot see beyond is thrown away)
LAST = {}                                   # the whole frame that was joined last for the parts beside it
COLOURS = ('Combined', 'Diffuse Color', 'Emission', 'Environment', 'haze', 'dawn', 'mist')      # the passes that the grade reads


def rows(H, n, box=None):
    """[(first row, last row + 1, first of its own, last of its own + 1)] of every strip, from the top; of the whole picture or of the
    part (x0, y0, x1, y1) of it."""
    y0, y1 = (box[1], box[3]) if box else (0, H)
    cut = [y0 + round((y1 - y0) * k / n) for k in range(n + 1)]
    return [(max(a - OVER, y0) if n > 1 else a, min(b + OVER, y1) if n > 1 else b, a, b) for a, b in zip(cut, cut[1:])]


def file(folder, f, k):
    return os.path.join(folder, f'raw_{f:04d}_{k}.exr')


def there(folder, f, n):
    n = (part(folder, f) or (None, n))[1]
    return all(os.path.exists(file(folder, f, k)) for k in range(n))


def render(sc, folder, f, n, box=None, hole=False):
    """Render frame f of the scene in n strips, and write what the in-betweens need of it: z the depth, i the number of the walker
    that is seen, a and r as in render_film.data_out.  box: only this part of it (hole: for what the key frames round about do not show)."""
    r, im, W, H = sc.render, sc.render.image_settings, sc.render.resolution_x, sc.render.resolution_y
    if box:
        with open(os.path.join(folder, f'part_{f:04d}.json'), 'w') as fh:
            json.dump(dict(box=[int(v) for v in box], n=n, hole=hole), fh)
    x0, x1 = (box[0], box[2]) if box else (0, W)
    r.use_compositing = False
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x = x0 and (x0 + 0.01) / W, 1.0 if x1 == W else (x1 + 0.01) / W
    r.use_overwrite, r.use_placeholder = True, False
    im.media_type = 'MULTI_LAYER_IMAGE'
    im.file_format, im.color_depth, im.exr_codec = 'OPEN_EXR_MULTILAYER', '16', 'ZIP'
    for k, (a, b, _, _) in enumerate(rows(H, n, box)):
        p = file(folder, f, k)
        if os.path.exists(p):
            continue
        r.border_min_y, r.border_max_y = (H - b + 0.01) / H, (H - a + 0.01) / H
        r.filepath = os.path.join(folder, f'part_{f:04d}_{k}.exr')
        bpy.ops.render.render(write_still=True)
        os.replace(r.filepath, p)
    data(folder, f, n, W, H, box)


def whole(x, W, H, box, without=0.0):
    """A part of the picture laid into the whole of it, with nothing (or `without`) round it."""
    if not box:
        return x
    out = np.full((H, W) + x.shape[2:], without, x.dtype)
    out[box[1]:box[3], box[0]:box[2]] = x
    return out


def data(folder, f, n, W, H, box=None):
    """The passes that are numbers and not colours, joined: every row from the strip it belongs to.  (Outside a part the depth is -1.)"""
    lay = [read_layers(file(folder, f, k), ('Depth', 'Object Index', 'fc_walk', 'fc_rest')) for k in range(n)]
    for nm, ps in (('a', 'fc_walk'), ('r', 'fc_rest'), ('i', 'Object Index'), ('z', 'Depth')):            # (z last: a frame that has it is complete)
        if ps in lay[0]:
            x = whole(np.concatenate([q[ps][c - a:d - a] for q, (a, b, c, d) in zip(lay, rows(H, n, box))]), W, H, box, -1.0 if nm == 'z' else 0.0)
            write_exr(os.path.join(folder, f'{nm}_{f:04d}.exr'), x[..., :3] if nm == 'r' else x, half=nm in 'ar')


def _shifted(a, dy, dx):
    """a[y + dy, x + dx]; at the rims the row or column that is there."""
    H, W = a.shape
    y, x = (np.clip(np.arange(n) + d, 0, n - 1) for n, d in ((H, dy), (W, dx)))
    return a[y][:, x] if dy and dx else a[y] if dy else a[:, x]


def evened(q, z, far=3, tol=0.003):
    """Where a thing laid on the ground thins out to nothing (the trodden middle of a street, the rim of a drift) chance decides for every ray whether
    it is let through or stopped; and where one was stopped, the haze of the ground under it is missing from the sum: a row of dark specks along every
    such rim in the distance.  But over an even surface the air is the same from one pixel to the next: there the most that is found `far` pixels
    round about holds.  z: the depth; one over it runs in a straight line across the picture of a plane, and nowhere else."""
    w = np.where((z > 0) & (z < 1e6), 1.0 / np.maximum(z, 1e-3), 0.0).astype(np.float32)
    even = w > 0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for k in (1, far):
            even &= np.abs(_shifted(w, k * dy, k * dx) + _shifted(w, -k * dy, -k * dx) - 2 * w) < tol * w
    for ps in ('haze', 'dawn', 'mist'):
        if ps in q:
            m = q[ps]
            for ax in (0, 1):
                m = np.maximum.reduce([_shifted(m, *((k, 0) if ax == 0 else (0, k))) for k in range(-far, far + 1)])
            q[ps] = np.where(even, m, q[ps])


def skyline(q):
    """The denoiser lets a little of the ground's light run over into the pixels of the sky beside it, where there is no ground and so no haze either.
    Round a roof close by it only softens the edge; but along the horizon, where the ground itself is lost in the haze, that light came through
    unveiled: a dotted line, brighter than what lies on either side of it.  So it is veiled like the ground it came from (at most two pixels away)."""
    c = q['Combined']
    a = c[..., 3]
    r = np.where(a > 0, q['haze'] / np.maximum(a, 1e-3), -1.0).astype(np.float32)
    for ax in (0, 1):
        m = r.copy()
        for k in (1, 2):
            p, n = [slice(None)] * 2, [slice(None)] * 2
            p[ax], n[ax] = slice(None, -k), slice(k, None)
            p, n = tuple(p), tuple(n)
            np.maximum(m[p], r[n], out=m[p])
            np.maximum(m[n], r[p], out=m[n])
        r = m
    sky = a == 0
    c[sky, :3] *= np.where(r[sky] < 0, 0.0, 1.0 - np.clip(r[sky], 0.0, 1.0))[:, None]


def _beside(folder, f, n):
    """The nearest whole frame whose strips are there."""
    near = [k for k in (int(os.path.basename(p)[4:8]) for p in glob.glob(os.path.join(folder, 'raw_*_0.exr'))) if not part(folder, k) and there(folder, k, n)]
    return min(near, key=lambda k: (abs(k - f), k), default=None)


def together(folder, fs, n, W):
    """The frames fs in lists of those that are graded in one go: the patches beside one whole frame (parts that only fill a hole), if they lie well
    apart.  A 4K picture takes its ten seconds, however little of it is wanted."""
    out, open_, m = [], {}, 0.02 * W
    for f in fs:
        k = _beside(folder, f, n) if filler(folder, f) else None
        if k is None:
            out.append([f])
            continue
        a = part(folder, f)[0]
        for g in open_.setdefault(k, []):
            if all(a[0] > b[2] + m or b[0] > a[2] + m or a[1] > b[3] + m or b[1] > a[3] + m for b in (part(folder, h)[0] for h in g)):
                g.append(f)
                break
        else:
            open_[k].append([f])
            out.append(open_[k][-1])
    return out


def joined(folder, f, n, W, H, on=None):
    """The passes of a whole frame that the grade reads.  Where two strips meet, the denoised picture goes over from the one to the other.
    Round a part of a frame lies what the nearest whole one shows there: the glow of its lamps reaches into the part too.  on: such a frame,
    with another part laid into it already."""
    box, n0 = part(folder, f) or (None, n)
    around = on or {}
    if box and not on:
        k = _beside(folder, f, n)
        if k is not None:
            if k not in LAST:
                LAST.clear()
                LAST[k] = joined(folder, k, n, W, H)
            around = LAST[k]
    n = n0
    lay, R = [read_layers(file(folder, f, k), COLOURS) for k in range(n)], rows(H, n, box)
    out = {}
    for ps in lay[0]:
        x = np.concatenate([q[ps][c - a:d - a] for q, (a, b, c, d) in zip(lay, R)])
        if ps == 'Combined':
            for (p, (a, _, _, cut)), (q, (a1, *_)) in zip(zip(lay, R), list(zip(lay, R))[1:]):
                m, y = OVER // 2, cut - R[0][2]                # (y: its row in what is joined here)
                t = np.linspace(0, 1, 2 * m + 2, dtype=np.float32)[1:-1, None, None]
                x[y - m:y + m] = p[ps][cut - m - a:cut + m - a] * (1 - t) + q[ps][cut - m - a1:cut + m - a1] * t
        out[ps] = x
    if 'haze' in out:
        z = read_exr(os.path.join(folder, f'z_{f:04d}.exr'))
        evened(out, z[box[1]:box[3], box[0]:box[2]] if box else z)
        skyline(out)
    if box:
        for ps, x in out.items():
            if ps in around:
                y = around[ps] if on else around[ps].copy()
                y[box[1]:box[3], box[0]:box[2]] = x
                out[ps] = y
            else:
                out[ps] = whole(x, W, H, box)
    return out


# ───────────────────────────────────────────────────────────── the grade by itself
def save_grade(sc, path):
    """What the scene's compositor does to a picture, and how it is keyed from shot to shot, in a small file of its own."""
    ng = sc.compositing_node_group.copy()
    ng.name = 'FC_Grade'
    L = ng.links
    for n in [n for n in ng.nodes if n.bl_idname == 'CompositorNodeOutputFile']:
        ng.nodes.remove(n)
    rl = next(n for n in ng.nodes if n.bl_idname == 'CompositorNodeRLayers')
    src = {}

    def picture(nm):
        if nm not in src:
            q = src[nm] = ng.nodes.new('CompositorNodeImage')
            q.name = q.label = 'fc_' + nm
            q.image = bpy.data.images.new('fc_' + nm, 8, 8, alpha=True, float_buffer=True)
        return src[nm]

    def channel(i):
        if 'split' not in src:
            src['split'] = ng.nodes.new('CompositorNodeSeparateColor')
            L.new(picture('air').outputs['Image'], src['split'].inputs[0])
        return src['split'].outputs[i]
    for ln in [ln for ln in L if ln.from_node == rl]:
        ps, to = ln.from_socket.name, ln.to_socket
        L.remove(ln)
        if ps in ('haze', 'dawn', 'mist'):
            L.new(channel(('haze', 'dawn', 'mist').index(ps)), to)
        elif ps == 'Alpha':
            L.new(picture('Combined').outputs['Alpha'], to)
        else:
            L.new(picture({'Image': 'Combined'}.get(ps, ps)).outputs['Image'], to)
    ng.nodes.remove(rl)
    g = bpy.data.scenes.new('fc_grade')
    g.compositing_node_group = ng
    g.render.use_compositing = True
    for a in ('display_device',):
        setattr(g.display_settings, a, getattr(sc.display_settings, a))
    for a in ('view_transform', 'look', 'exposure', 'gamma'):
        setattr(g.view_settings, a, getattr(sc.view_settings, a))
    for a in ('compositor_device', 'compositor_precision'):
        if hasattr(sc.render, a):
            setattr(g.render, a, getattr(sc.render, a))
    if sc.animation_data and sc.animation_data.action:
        g.animation_data_create().action = sc.animation_data.action
        if hasattr(g.animation_data, 'action_slot'):
            g.animation_data.action_slot = sc.animation_data.action_slot
    bpy.data.libraries.write(path, {g}, fake_user=True, compress=False)
    bpy.data.scenes.remove(g)
    bpy.data.node_groups.remove(ng)
    for im in [im for im in bpy.data.images if im.name.startswith('fc_') and im.users == 0]:
        bpy.data.images.remove(im)


def _soft_mask(g, W, H, fit, small=640):
    """The dark corners of the picture are a mask blurred over a sixth of its width: at 3840 that blur alone took half a minute for every
    frame, and it is the same mask each time.  So it is made once, `small` pixels wide, enlarged, and handed to the grade as a picture."""
    ng = g.compositing_node_group
    bl = next((n for n in ng.nodes if n.bl_idname == 'CompositorNodeBlur' and n.get('at_1280')), None)
    if bl is None or W <= small:
        return
    q = ng.copy()
    b2 = q.nodes[bl.name]
    out = next(n for n in q.nodes if n.bl_idname == 'NodeGroupOutput')
    q.links.new(b2.outputs['Image'], out.inputs[0])
    for n in [n for n in q.nodes if n not in (b2, out) and n != b2.inputs['Image'].links[0].from_node]:
        q.nodes.remove(n)
    s = bpy.data.scenes.new('fc_mask')
    s.compositing_node_group = q
    s.render.use_compositing = True
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = small, round(small * H / W), 100
    s.render.image_settings.file_format, s.render.image_settings.color_depth = 'OPEN_EXR', '32'
    s.render.filepath = os.path.join(bpy.app.tempdir, 'fc_mask.exr')
    fit(q, small)
    s.camera = None
    bpy.ops.render.render(write_still=True, scene=s.name)
    im = bpy.data.images.load(s.render.filepath)
    im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = _larger(a.reshape(h, w, 4)[..., 0], W, H)
    big = bpy.data.images.new('fc_mask', W, H, alpha=True, float_buffer=True, is_data=True)
    big.pixels.foreach_set(np.repeat(a[..., None], 4, 2).ravel())
    big.update()
    p = ng.nodes.new('CompositorNodeImage')
    p.name, p.image = 'soft mask', big
    for ln in list(bl.outputs['Image'].links):
        ng.links.new(p.outputs['Image'], ln.to_socket)
    ng.nodes.remove(bl)
    bpy.data.scenes.remove(s)
    bpy.data.node_groups.remove(q)
    bpy.data.images.remove(im)


def _larger(a, W, H):
    """A smooth picture (h, w) at W x H, by cubics through its pixels (Catmull and Rom's)."""
    for ax, n in ((0, H), (1, W)):
        m = a.shape[ax]
        x = (np.arange(n) + 0.5) * m / n - 0.5
        i = np.floor(x).astype(int)
        t = (x - i).astype(np.float32).reshape((-1, 1) if ax == 0 else (1, -1))
        p = [np.take(a, np.clip(i + k, 0, m - 1), ax) for k in (-1, 0, 1, 2)]
        a = p[1] + 0.5 * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])))
    return a.astype(np.float32)


def open_grade(path, W, H, fit):
    """The scene that save_grade wrote, made the current one, for pictures of W x H.  fit(node tree, width): what depends on the size."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(path) as (src, dst):
        dst.scenes = ['fc_grade']
    g = dst.scenes[0]
    if bpy.context.window:
        bpy.context.window.scene = g
    g.render.resolution_x, g.render.resolution_y, g.render.resolution_percentage = W, H, 100
    fit(g.compositing_node_group, W)
    _soft_mask(g, W, H, fit)
    for n in g.compositing_node_group.nodes:
        if n.name.startswith('fc_') and n.bl_idname == 'CompositorNodeImage':
            n.image = bpy.data.images.new(n.name + '_', W, H, alpha=True, float_buffer=True, is_data=True)
            n.image.alpha_mode = 'CHANNEL_PACKED' if n.name != 'fc_Combined' else 'PREMUL'
    return g


def grade(g, folder, f, n, path):
    """Join frame f's strips and write the graded picture to `path` (in the format of the scene's image settings).  f may be a list that
    together() made: patches laid into one picture."""
    lay = None
    for q in ([f] if isinstance(f, int) else f):
        lay, f = joined(folder, q, n, g.render.resolution_x, g.render.resolution_y, lay), q
    H, W = lay['Combined'].shape[:2]
    buf = np.empty((H, W, 4), np.float32)
    for nd in g.compositing_node_group.nodes:
        if not (nd.name.startswith('fc_') and nd.bl_idname == 'CompositorNodeImage'):
            continue
        nm = nd.name[3:]
        buf[:] = (0, 0, 0, 1)
        if nm == 'air':
            for c, ps in enumerate(('haze', 'dawn', 'mist')):
                if ps in lay:
                    buf[..., c] = lay[ps]
        else:
            x = lay[nm]
            buf[..., :x.shape[-1]] = x
        nd.image.pixels.foreach_set(buf[::-1].ravel())                     # (Blender's pictures begin at the bottom)
        nd.image.update()
    g.frame_set(f)
    g.render.use_overwrite, g.render.use_placeholder = True, False
    g.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=g.name)


def drop(folder, f, n):
    for k in range((part(folder, f) or (None, n))[1]):
        if os.path.exists(file(folder, f, k)):
            os.remove(file(folder, f, k))


if __name__ == '__main__':
    print(json.dumps(rows(2160, 3)))
