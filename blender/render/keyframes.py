"""What render_film.py (inside Blender) and inbetween.py (outside it) both need to know about key frames: reading their depth,
where a pixel of one camera is seen by another, and how much of one key frame the next has not seen.  Needs numpy only."""
import os
import struct

import numpy as np

SENSOR = 36.0                       # mm, the width of the film (fc/env.py camera)


def read_exr(path):
    """An uncompressed EXR of half or whole floats: (h, w) if it has one channel, or (h, w, channels) in the order R, G, B, A."""
    b = open(path, 'rb').read()
    assert struct.unpack_from('<i', b)[0] == 20000630, path
    p, at = 8, {}
    while b[p]:
        e = b.index(b'\0', p)
        name, p = b[p:e].decode(), e + 1
        p = b.index(b'\0', p) + 1
        n, = struct.unpack_from('<i', b, p)
        at[name], p = b[p + 4:p + 4 + n], p + 4 + n
    assert at['compression'] == b'\0', 'EXR must be uncompressed'
    x0, y0, x1, y1 = struct.unpack('<4i', at['dataWindow'])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    c, q, chans = at['channels'], 0, []
    while c[q]:
        e = c.index(b'\0', q)
        chans.append((c[q:e].decode(), {1: 2, 2: 4}[struct.unpack_from('<i', c, e + 1)[0]]))     # (name, bytes a pixel)
        q = e + 17
    first, = struct.unpack_from('<q', b, p + 1)
    row = 8 + w * sum(n for _, n in chans)
    assert struct.unpack_from('<i', b, first + 4)[0] == row - 8, path
    a, o, out = np.frombuffer(b, np.uint8, h * row, first).reshape(h, row), 8, {}
    for nm, n in chans:
        out[nm.split('.')[-1]] = np.ascontiguousarray(a[:, o:o + n * w]).view('<f2' if n == 2 else '<f4').astype(np.float32)
        o += n * w
    if len(out) == 1:
        return next(iter(out.values()))
    return np.stack([out[k] for k in sorted(out, key='RGBA'.find)], -1)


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
