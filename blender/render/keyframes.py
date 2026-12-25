"""What render_film.py (inside Blender) and inbetween.py (outside it) both need to know about key frames: reading their depth,
where a pixel of one camera is seen by another, and how much of one key frame the next has not seen.  Needs numpy only."""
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


def nearness(folder, f):
    """1 / depth of key frame f; 0 for the sky."""
    z = np.nan_to_num(read_exr(os.path.join(folder, f'z_{f:04d}.exr')), nan=1e10, posinf=1e10)
    return np.where(z < 1e6, 1.0 / np.maximum(z, 1e-3), 0.0).astype(np.float32)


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


def project_all(a, b, w):
    """project() for all pixels of a picture of nearness w, in a third of the time: across a row and down a column the rays add up."""
    Ra, Ca, fa = a
    Rb, Cb, fb = b
    H, W = w.shape
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    M, t = Rb.T @ Ra, Rb.T @ (Ca - Cb)
    X, Y = (np.arange(W) - cx) / fa, (cy - np.arange(H)) / fa
    w = w.astype(np.float32, copy=False)

    def along(i, k):
        q = np.multiply(w, np.float32(k * t[i]))
        q += (k * M[i, 0] * X).astype(np.float32)[None, :]
        q += (k * (M[i, 1] * Y - M[i, 2])).astype(np.float32)[:, None]
        return q
    s = along(2, -1.0)
    d = np.reciprocal(np.where(s > 0.02, s, np.float32(1)))
    x, y = along(0, fb), along(1, -fb)
    x *= d
    x += np.float32(cx)
    y *= d
    y += np.float32(cy)
    return x, y, s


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
