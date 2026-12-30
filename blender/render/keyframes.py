"""What render_film.py (inside Blender) and inbetween.py (outside it) both need to know about key frames: reading their depth,
where a pixel of one camera is seen by another, and how much of one key frame the next has not seen.  Needs numpy only."""
import json
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SENSOR = 36.0                       # mm, the width of the film (fc/env.py camera)


def _header(b, p):
    """One header of an EXR file: its attributes {name: bytes}, and where it ends."""
    at = {}
    while b[p]:
        e = b.index(b'\0', p)
        name, p = b[p:e].decode(), e + 1
        p = b.index(b'\0', p) + 1
        n, = struct.unpack_from('<i', b, p)
        at[name], p = b[p + 4:p + 4 + n], p + 4 + n
    return at, p + 1


def _unzip(c, size):
    """A block of scan lines as EXR's ZIP packs it: first the low bytes of all numbers and then the high ones, each the difference to the last."""
    if len(c) == size:                          # (what does not get smaller is stored as it is)
        return np.frombuffer(c, np.uint8)
    d = np.frombuffer(zlib.decompress(c), np.uint8).copy()
    d[1:] -= 128
    d = np.cumsum(d, dtype=np.uint8)
    out, h = np.empty_like(d), (size + 1) // 2
    out[0::2], out[1::2] = d[:h], d[h:]
    return out


def _zip(d, level):
    d = np.concatenate([d[0::2], d[1::2]])
    d[1:] = d[1:] - d[:-1] + np.uint8(128)
    c = zlib.compress(d.tobytes(), level)
    return c


def read_layers(path, only=None):
    """Every picture in an EXR file of scan lines, uncompressed or ZIP, in one part or (as Blender writes its passes) in many:
    {name: (h, w) or (h, w, channels in the order R, G, B, A)}.  only: names wanted, without the view layer's in front."""
    b = open(path, 'rb').read()
    magic, flags = struct.unpack_from('<ii', b)
    assert magic == 20000630, path
    many, p, parts = bool(flags & 0x1000), 8, []
    while True:
        at, p = _header(b, p)
        parts.append(at)
        if not many:
            break
        if not b[p]:                            # (an empty header ends the list)
            p += 1
            break
    out = {}
    for at in parts:
        kind = at['compression'][0]
        assert kind in (0, 2, 3), f'{path}: EXR must be uncompressed or ZIP'
        lines = 16 if kind == 3 else 1
        x0, y0, x1, y1 = struct.unpack('<4i', at['dataWindow'])
        w, h = x1 - x0 + 1, y1 - y0 + 1
        c, q, chans = at['channels'], 0, []
        while c[q]:
            e = c.index(b'\0', q)
            chans.append((c[q:e].decode(), {1: 2, 2: 4}[struct.unpack_from('<i', c, e + 1)[0]]))     # (name, bytes a pixel)
            q = e + 17
        n = (h + lines - 1) // lines
        off = np.frombuffer(b, '<i8', n, p)
        p += 8 * n
        name = at['name'].decode() if 'name' in at else ''
        if only is not None and name.split('.')[-1] not in only:
            continue
        row = w * sum(k for _, k in chans)
        a, skip = np.empty((h, row), np.uint8), 4 if many else 0

        def block(i):
            y, size = struct.unpack_from('<ii', b, off[i] + skip)
            y -= y0
            m = min(lines, h - y)
            a[y:y + m] = _unzip(b[off[i] + skip + 8:off[i] + skip + 8 + size], m * row).reshape(m, row)
        if kind:
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(block, range(n)))
        elif n and (np.diff(off) == row + 8 + skip).all():       # (all in one piece: no need to go line by line)
            a = np.frombuffer(b, np.uint8, n * (row + 8 + skip), off[0]).reshape(n, -1)[:, 8 + skip:]
        else:
            list(map(block, range(n)))
        o, pic = 0, {}
        for nm, k in chans:
            pic[nm.split('.')[-1]] = np.ascontiguousarray(a[:, o:o + k * w]).view('<f2' if k == 2 else '<f4').astype(np.float32)
            o += k * w
        out[name.split('.')[-1]] = next(iter(pic.values())) if len(pic) == 1 else np.stack([pic[k] for k in sorted(pic, key='RGBA'.find)], -1)
    return out


def read_exr(path):
    """An EXR of one picture, half or whole floats: (h, w) if it has one channel, or (h, w, channels) in the order R, G, B, A."""
    return next(iter(read_layers(path).values()))


def write_exr(path, a, half=False, level=4):
    """(h, w) or (h, w, 3 or 4) as a small EXR (ZIP)."""
    a = a[..., None] if a.ndim == 2 else a
    h, w, k = a.shape
    names, ty = (['V'], ['B', 'G', 'R'], ['A', 'B', 'G', 'R'])[(1, 3, 4).index(k)], '<f2' if half else '<f4'
    a = np.stack([a[..., 'RGBA'.find(n) if k > 1 else 0] for n in names], 1).astype(ty)      # (h, channel, w)
    a = np.ascontiguousarray(a).view(np.uint8).reshape(h, -1)
    head = struct.pack('<ii', 20000630, 2)
    box = struct.pack('<4i', 0, 0, w - 1, h - 1)
    for nm, t, v in (('channels', 'chlist', b''.join(n.encode() + b'\0' + struct.pack('<iiii', 1 if half else 2, 0, 1, 1) for n in names) + b'\0'), ('compression', 'compression', b'\3'),
                     ('dataWindow', 'box2i', box), ('displayWindow', 'box2i', box), ('lineOrder', 'lineOrder', b'\0'), ('pixelAspectRatio', 'float', struct.pack('<f', 1.0)),
                     ('screenWindowCenter', 'v2f', struct.pack('<2f', 0.0, 0.0)), ('screenWindowWidth', 'float', struct.pack('<f', 1.0))):
        head += nm.encode() + b'\0' + t.encode() + b'\0' + struct.pack('<i', len(v)) + v
    head += b'\0'
    rows = [a[y:y + 16].reshape(-1) for y in range(0, h, 16)]
    with ThreadPoolExecutor(4) as ex:
        packed = list(ex.map(lambda d: _zip(d, level), rows))
    packed = [c if len(c) < d.size else d.tobytes() for c, d in zip(packed, rows)]
    at = len(head) + 8 * len(rows)
    off = at + np.r_[0, np.cumsum([8 + len(c) for c in packed[:-1]])].astype('<i8')
    tmp = f'{path}.{os.getpid()}'
    with open(tmp, 'wb') as fh:
        fh.write(head + off.astype('<i8').tobytes())
        for i, c in enumerate(packed):
            fh.write(struct.pack('<ii', 16 * i, len(c)) + c)
    os.replace(tmp, path)


def part(folder, f):
    """((x0, y0, x1, y1), strips) if only that part of frame f has been rendered (pixels, from the upper left corner), or None."""
    try:
        with open(os.path.join(folder, f'part_{f:04d}.json')) as fh:
            d = json.load(fh)
        return tuple(d['box']), d['n']
    except (OSError, ValueError, KeyError):
        return None


def near_people(walk, cams, first, n, W, H, tall=0.07, still=0.12, pad=0.045):
    """For the frames of a shot the part of the picture in which people walk so near that they stand higher than `tall` of it, or stand
    about so near that they are higher than `still` of it: {frame: (x0, y0, x1, y1)}, with a margin of `pad` of its width.
    walk: the file that render_film.number_walkers wrote."""
    if not os.path.exists(walk):
        return {}
    d = np.load(walk)
    mat, mesh, out = d['mat'], d['mesh'], {}
    # (whoever only sways where he stands is shown well enough by the key frames, as long as the camera does not pass close by him)
    tall = np.where(d['still'], still, tall) if 'still' in d else np.full(len(mesh), tall)
    if not len(mesh):
        return out
    ends = []
    for i in range(int(mesh.max()) + 1):                    # (a stride takes a boot or a hem some way out of the mesh at rest)
        p = d[f'rest{i}']
        lo, hi = p.min(0) - (0.3, 0.3, 0.03), p.max(0) + (0.3, 0.3, 0.1)
        ends.append(np.array([[(lo, hi)[k >> c & 1][c] for c in range(3)] for k in range(8)]))
    ends = np.array(ends)[mesh]                             # (walkers, 8, 3)
    for t in range(n):
        R, C, fo = camera(cams[first + t], W)
        q = (np.einsum('nab,nkb->nka', mat[:, t, :, :3], ends) + mat[:, t, None, :, 3] - C) @ R
        far = -q[..., 2]
        on = (far.mean(1) > 0.8) & (1.7 * fo / np.maximum(far.mean(1), 0.8) > tall * H)
        far = np.maximum(far, 0.3)
        x, y = q[..., 0] / far * fo + W / 2, H / 2 - q[..., 1] / far * fo
        on &= (x.max(1) > 0) & (x.min(1) < W) & (y.max(1) > 0) & (y.min(1) < H)
        if on.any():
            g = pad * W
            b = [max(0, x[on].min() - g), max(0, y[on].min() - g), min(W, x[on].max() + g), min(H, y[on].max() + g)]
            out[first + t] = (int(b[0]) // 8 * 8, int(b[1]) // 8 * 8, min(W, -(-int(b[2]) // 8) * 8), min(H, -(-int(b[3]) // 8) * 8))
    return out


VEIL = 30000            # the number of smoke and lit air in the pass that numbers the walkers


def nearness(folder, f):
    """1 / depth of key frame f; 0 for the sky, 1000 outside the part of it that was rendered."""
    z = np.nan_to_num(read_exr(os.path.join(folder, f'z_{f:04d}.exr')), nan=1e10, posinf=1e10)
    w = np.where(z < 1e6, 1.0 / np.maximum(z, 1e-3), 0.0).astype(np.float32)
    i = os.path.join(folder, f'i_{f:04d}.exr')
    if os.path.exists(i):
        _behind(w, read_exr(i) > VEIL - 100)
    return w


def _behind(w, thin):
    """Cycles writes the depth of smoke into some of the pixels that see it, at random, however thin it is.  Smoke has no edges to be
    kept: put what lies beside them into the pixels `thin` of w, from their rim inward."""
    H, W = w.shape
    y, x = np.nonzero(thin)
    while len(y):
        val, ok = np.zeros(len(y), np.float32), np.zeros(len(y), bool)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            v, u = np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)
            m = ~ok & ~thin[v, u]
            val[m] = w[v[m], u[m]]
            ok |= m
        if not ok.any():
            break
        w[y[ok], x[ok]] = val[ok]
        thin[y[ok], x[ok]] = False
        y, x = y[~ok], x[~ok]


def camera(c, W):
    """(rotation world <- camera, position, focal length in pixels) from three rows of the matrix and the lens."""
    M = np.array(c[:3], float)
    return M[:, :3], M[:, 3], c[3] / SENSOR * W


def project(a, b, u, v, w, shift, W, H):
    """Pixels (u, v) of camera `a` show points of nearness w.  Once they have moved by `shift` (metres in the world; None: they
    stay), where does camera `b` see them, and how much farther?  (x, y, depth in b / depth in a)."""
    Ra, Ca, fa = a
    Rb, Cb, fb = b
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    # a point at p = z (x, y, -1) of a lies at z (R (x, y, -1) + w t) of b
    q = np.stack([(u - cx) / fa, (cy - v) / fa, -np.ones_like(w)], -1) @ (Rb.T @ Ra).T.astype(np.float32)
    q += w[..., None] * (Rb.T @ (Ca - Cb)).astype(np.float32)
    if shift is not None:
        q += w[..., None] * (shift @ Rb.astype(np.float32))
    s = -q[..., 2]
    d = np.where(s > 0.02, s, 1.0)
    return (fb * q[..., 0] / d + cx).astype(np.float32), (cy - fb * q[..., 1] / d).astype(np.float32), s


def unseen(wa, ca, wb, cb):
    """Share of key frame b (nearness wb, camera cb) that was hidden from key frame a behind something, or that a saw so much smaller
    or so much more aslant that its picture would have to be stretched.  What merely lay outside a is not counted."""
    H, W = wb.shape
    a, b = camera(ca, W), camera(cb, W)
    v, u = np.mgrid[0:H:2, 0:W:2].astype(np.float32)
    w = wb[::2, ::2]
    x, y, s = project(b, a, u, v, w, None, W, H)
    ins = (s > 0.02) & (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
    there = np.zeros_like(w)
    i, j = np.rint(x[ins]).astype(int), np.rint(y[ins]).astype(int)
    # (the farthest of the pixels round about: beside an edge it need not be the very pixel)
    there[ins] = np.min([wa[np.clip(j + dj, 0, H - 1), np.clip(i + di, 0, W - 1)] for dj in (-1, 0, 1) for di in (-1, 0, 1)], axis=0)
    want = w / np.where(s > 0.02, s, 1)
    hidden = ins & (there > 1.05 * want + 1e-7)
    # how far apart two neighbouring pixels of b lie in a: under a third, and a has less than a third of the detail
    gx, gy = np.hypot(np.diff(x, axis=1)[:-1], np.diff(y, axis=1)[:-1]) / 2, np.hypot(np.diff(x, axis=0)[:, :-1], np.diff(y, axis=0)[:, :-1]) / 2
    thin = ins[:-1, :-1] & (np.minimum(gx, gy) < 0.34) & (w[:-1, :-1] > 0)
    hidden[:-1, :-1] |= thin
    return float(hidden.sum()) / max(int(ins.sum()), 1)



def lost(keys, cm, W, H, slit=3):
    """Where a camera cm between key frames sees what none of them shows, keys = [(nearness, camera), ...]: a near roof hid the ground in the one, and by
    the next that ground has left the picture.  [(share of the picture, (x0, y0, x1, y1))], the largest place first.  Counted in squares of 8 pixels (at 4K);
    a place that no square of slit x slit of these fits into is filled from round about, and nobody sees it.  (Of a large picture every fourth pixel is
    looked at; the nearness may come thinned like that already.)"""
    cell = max(1, round(8 * W / 3840))
    NY, NX = -(-H // cell), -(-W // cell)
    C, there = camera(cm, W), np.zeros(NY * NX, bool)
    n = 4 if W > 2000 else 1
    v, u = np.mgrid[0:H:n, 0:W:n].astype(np.float32)

    def put(at, x, y, k):                                   # the nearest thing in every square
        i, j = np.floor((x + 0.5) / cell).astype(np.int64), np.floor((y + 0.5) / cell).astype(np.int64)
        ok = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
        np.maximum.at(at, j[ok] * NX + i[ok], k[ok])

    seen = []
    for w, c in keys:
        w, c = w[::n, ::n] if w.shape[1] == W else w, camera(c, W)
        on = w < 999                                        # (what was rendered)
        x, y, s = project(c, C, u, v, np.where(on, w, np.float32(0)), None, W, H)
        ahead = on & (s > 0.02)
        k = np.where(ahead, w / np.where(ahead, s, 1), 0).astype(np.float32)
        ok = ahead & (x > -cell) & (x < W + cell) & (y > -cell) & (y < H + cell)
        at, veil = np.full(NY * NX, -1, np.float32), np.zeros(NY * NX, np.float32)
        for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):         # (what comes nearer is drawn apart)
            m = ok if i == j else ok & (s < 0.55)
            put(at, x[m] + i * cell, y[m] + j * cell, k[m])
        # where two things that touch in this key frame have come apart, nothing behind both of them shows in between (as in warp.splat)
        for p, q in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
            lo = np.minimum(k[p], k[q])
            m = ahead[p] & ahead[q] & (lo > 0) & (np.maximum(k[p], k[q]) > 1.06 * lo)
            x0, y0, x1, y1, lo = x[p][m], y[p][m], x[q][m], y[q][m], lo[m]
            d = np.maximum(np.abs(x1 - x0), np.abs(y1 - y0))
            m = (d > 1.5 * cell) & (d < W / 3)
            x0, y0, x1, y1, lo, d = (a[m] for a in (x0, y0, x1, y1, lo, d))
            steps = np.ceil(d / cell).astype(np.int64)
            for i in range(1, int(steps.max(initial=0))):
                m = steps > i
                t = (i / steps[m]).astype(np.float32)
                put(veil, x0[m] + t * (x1[m] - x0[m]), y0[m] + t * (y1[m] - y0[m]), lo[m])
        at[veil > 1.06 * at] = -1
        veil[at >= 0] = 0
        seen.append((at, veil, np.where(on, w, np.float32(1e6)), c))
    # (and not in another key frame either, unless that one looks right through where something near ought to be)
    veil = np.max([q[1] for q in seen], 0)
    for at, _, w, c in seen:
        ok = at >= 0
        m = np.flatnonzero(ok & (veil > 1.06 * at + 1e-6))
        if len(m):
            x, y, s = project(C, c, (m % NX + 0.5).astype(np.float32) * cell - 0.5, (m // NX + 0.5).astype(np.float32) * cell - 0.5, veil[m], None, W, H)
            i, j = np.rint(x / n).astype(np.int64), np.rint(y / n).astype(np.int64)
            inside = (s > 0.02) & (i >= 0) & (i < w.shape[1]) & (j >= 0) & (j < w.shape[0])
            look = np.where(inside, w[np.clip(j, 0, w.shape[0] - 1), np.clip(i, 0, w.shape[1] - 1)], 1e6)
            ok[m[~(look < 0.94 * veil[m] / np.maximum(s, 1e-3))]] = False
        there |= ok
    there = there.reshape(NY, NX)
    n = np.pad((~there).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = slit
    full = n[k:, k:] - n[:-k, k:] - n[k:, :-k] + n[:-k, :-k] == k * k
    out, left = [], set(zip(*(q.tolist() for q in np.nonzero(full))))
    while left:                                             # each place by itself
        todo, got = [left.pop()], []
        while todo:
            j, i = todo.pop()
            got.append((j, i))
            for q in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if q in left:
                    left.remove(q)
                    todo.append(q)
        (j0, i0), (j1, i1) = np.min(got, 0).tolist(), np.max(got, 0).tolist()
        out.append((len(got) / full.size, (i0 * cell, j0 * cell, min((i1 + k) * cell, W), min((j1 + k) * cell, H))))
    return sorted(out, reverse=True)


def filler(folder, f):
    """Is the part of frame f that was rendered there only to fill a hole?"""
    try:
        with open(os.path.join(folder, f'part_{f:04d}.json')) as fh:
            return bool(json.load(fh).get('hole'))
    except (OSError, ValueError):
        return False
