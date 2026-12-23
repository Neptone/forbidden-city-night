"""Make the frames between rendered key frames, so that a film of 4 440 frames costs one render in eight.

  python render/render_film.py --blend cache/fc_full.blend --out keys --res 1280x720 --spp 12 --keys 8
  python render/inbetween.py keys frames [--jobs 4] [--shots S04,S05] [--frames A-B]
  python render/assemble.py frames film.mp4

The scene hardly moves; the camera does, and its path is known.  So every key frame is carried over to the wanted
moment pixel by pixel: its depth says where in the world each pixel lies, and the camera of that moment says where
it is seen from there.  What one key frame could not see (behind a column, say) comes from the next.  Four key frames
are mixed for each frame of the film, with weights that change smoothly, which also evens out the grain of a render
with few samples.  People, lanterns on their poles and flames do move: what is still different between the two nearest
key frames once the camera's part is taken out is followed by optical flow.

Needs numpy and OpenCV (pip install opencv-python-headless).  Reads f_####.png, z_####.exr, shots.json and camera.json
written by render_film.py --keys; writes f_####.png for every frame, and a shots.json for render/assemble.py.
"""
import argparse
import json
import os
import struct
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

SENSOR = 36.0                       # mm, the width of the film (fc/env.py camera)
cv2.setNumThreads(1)


def read_depth(path):
    """The one channel of an uncompressed float EXR, as render_film.py writes it, turned to 1 / depth (0 = sky)."""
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
    first, = struct.unpack_from('<q', b, p + 1)
    size = struct.unpack_from('<i', b, first + 4)[0]
    assert size == 4 * w, 'one 32-bit channel expected'
    a = np.frombuffer(b, np.uint8, h * (size + 8), first).reshape(h, size + 8)[:, 8:]
    z = a.reshape(-1).view('<f4').reshape(h, w)
    z = np.nan_to_num(z, nan=1e10, posinf=1e10)
    return np.where(z < 1e6, 1.0 / np.maximum(z, 1e-3), 0.0).astype(np.float32)


class Key:
    """A rendered frame: its picture, how near each pixel is, and its camera."""

    def __init__(self, folder, f, cam):
        im = cv2.imread(os.path.join(folder, f'f_{f:04d}.png'), cv2.IMREAD_UNCHANGED)
        self.im = im[:, :, :3].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
        w = read_depth(os.path.join(folder, f'z_{f:04d}.exr'))
        # a pixel on an edge is a mixture; let it go with the nearer of the things in it
        n = cv2.dilate(w, np.ones((3, 3), np.uint8))
        self.w = np.where(n > 1.04 * w, n, w)
        self.cam = cam


def camera(c, W, H):
    """(rotation world <- camera, position, focal length in pixels) from three rows of the matrix and the lens."""
    M = np.array(c[:3], float)
    return M[:, :3], M[:, 3], c[3] / SENSOR * W


def carry(key, cam, W, H):
    """The key frame as seen by another camera: (picture, which pixels it knows, nearness)."""
    Rs, Cs, fs = camera(key.cam, W, H)
    Rt, Ct, ft = camera(cam, W, H)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    # a point at p = z (x, y, -1) of the source lies at z (R (x, y, -1) + w t) of the target, w = 1 / z
    R, t = Rt.T @ Rs, Rt.T @ (Cs - Ct)
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ray = np.stack([(u - cx) / fs, (cy - v) / fs, -np.ones_like(u)], -1)
    q = ray @ R.T.astype(np.float32) + key.w[..., None] * t.astype(np.float32)
    s = -q[..., 2]                                       # depth in the target over depth in the source
    ok = s > 0.02
    x, y = ft * q[..., 0] / np.where(ok, s, 1) + cx, cy - ft * q[..., 1] / np.where(ok, s, 1)
    wt = key.w / np.where(ok, s, 1)
    ok &= (x > -1) & (x < W) & (y > -1) & (y < H)
    x, y, wt = x[ok], y[ok], wt[ok]
    o = np.argsort(wt, kind='stable')                    # far to near: the last to write a pixel wins
    x, y, wt = x[o], y[o], wt[o]
    near = np.full((H + 1) * (W + 1), -1.0, np.float32)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    best = near.copy()
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        a, b_ = np.clip(xi + dx, 0, W), np.clip(yi + dy, 0, H)
        near[:] = -1.0
        near[b_ * (W + 1) + a] = wt
        np.maximum(best, near, out=best)
    best = best.reshape(H + 1, W + 1)[:H, :W].copy()
    # hairline cracks where a surface is stretched: filled when most of the pixels round about are known
    for _ in range(2):
        gap = best < 0
        if not gap.any():
            break
        n = cv2.blur((~gap).astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9
        m = cv2.blur(np.where(gap, 0, best), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9 / np.maximum(n, 1e-6)
        best = np.where(gap & (n > 5.5), m, best)
    known = best >= 0
    # and back: where in the key frame is each pixel of the new one
    w = np.maximum(best, 0)
    ray = np.stack([(u - cx) / ft, (cy - v) / ft, -np.ones_like(u)], -1)
    q = ray @ R.astype(np.float32) - w[..., None] * (R.T @ t).astype(np.float32)
    s = np.maximum(-q[..., 2], 1e-3)
    mx, my = (fs * q[..., 0] / s + cx).astype(np.float32), (cy - fs * q[..., 1] / s).astype(np.float32)
    known &= (mx > -0.6) & (mx < W - 0.4) & (my > -0.6) & (my < H - 0.4)
    im = cv2.remap(key.im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(im, 0, 1), known, w


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def between(keys, cams, f, W, H, flow):
    """The picture of frame f from the key frames about it: keys = [(frame, Key)] in order, two or up to four."""
    fr = [k for k, _ in keys]
    i = max(j for j in range(len(fr) - 1) if fr[j] <= f)
    a, b = fr[i], fr[i + 1]
    t = (f - a) / (b - a)
    # weights of a cubic B-spline: they add up to one, change smoothly, and let the same amount of noise through at every moment
    wt = {i - 1: (1 - t) ** 3 / 6, i: (3 * t ** 3 - 6 * t * t + 4) / 6, i + 1: (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, i + 2: t ** 3 / 6}
    A, B = (carry(keys[j][1], cams[f], W, H) for j in (i, i + 1))
    fill = lambda p, q: np.where(p[1][..., None], p[0], q[0])
    ia, ib = fill(A, B), fill(B, A)
    ma, mb = A[1].astype(np.float32), B[1].astype(np.float32)
    dif = cv2.GaussianBlur(np.abs(ia - ib).max(-1), (0, 0), 1.5)
    moving = np.zeros((H, W), np.float32)
    if flow is not None and t not in (0.0, 1.0):
        g = [(np.clip(cv2.cvtColor(np.sqrt(p), cv2.COLOR_BGR2GRAY), 0, 1) * 255).astype(np.uint8) for p in (ia, ib)]
        F = flow.calc(g[0], g[1], None)
        size = np.hypot(F[..., 0], F[..., 1])
        moving = cv2.GaussianBlur(cv2.dilate(((dif > 0.03) & (size > 0.6) & (size < 0.06 * W)).astype(np.float32), np.ones((7, 7), np.uint8)), (0, 0), 2.0)
        F = F * moving[..., None]
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        at = lambda im, k: cv2.remap(im, u + k * F[..., 0], v + k * F[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ja, jb = np.clip(at(ia, -t), 0, 1), np.clip(at(ib, 1 - t), 0, 1)
        # keep the moved pictures only where they agree better than the unmoved ones did
        d1 = cv2.GaussianBlur(np.abs(ja - jb).max(-1), (0, 0), 1.5)
        good = smooth(dif - d1, 0.0, 0.02)[..., None]
        ia, ib = ia + (ja - ia) * good, ib + (jb - ib) * good
    ma, mb = (cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0) for m in (ma, mb))
    pa, pb = wt[i] * ma + 1e-4, wt[i + 1] * mb + 1e-4
    if t in (0.0, 1.0):                                   # on a key frame, only that one knows where the people are
        still = smooth(dif, 0.02, 0.06)
        pa, pb = (pa, pb * (1 - still)) if t == 0.0 else (pa * (1 - still), pb)
    # beside a thing that moves the nearer moment counts for more: no ghosts
    mid = (ia * pa[..., None] + ib * pb[..., None]) / (pa + pb)[..., None]
    out, tot = mid * (pa + pb)[..., None], pa + pb
    lo, hi = cv2.erode(np.minimum(ia, ib), np.ones((3, 3), np.uint8)), cv2.dilate(np.maximum(ia, ib), np.ones((3, 3), np.uint8))
    quiet = (1 - np.clip(moving, 0, 1)) * (1 - smooth(dif, 0.03, 0.1))
    for j in (i - 1, i + 2):                              # the two farther ones only calm the noise, and may not bring anything of their own
        if 0 <= j < len(keys) and wt[j] > 1e-3:
            C = carry(keys[j][1], cams[f], W, H)
            p = wt[j] * cv2.erode(C[1].astype(np.float32), np.ones((3, 3), np.uint8)) * quiet
            out += np.clip(C[0], lo, hi) * p[..., None]
            tot += p
    return out / tot[..., None]


def work(job):
    src, dst, frames, span, keyed, cams, use_flow = job
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if use_flow else None
    have = {}
    n = 0
    for f in frames:
        p = os.path.join(dst, f'f_{f:04d}.png')
        if os.path.exists(p):
            continue
        i = max([j for j in range(len(keyed) - 1) if keyed[j] <= f], default=0)
        need = keyed[max(i - 1, 0):i + 3]
        for k in [k for k in have if k not in need]:
            del have[k]
        for k in need:
            if k not in have:
                have[k] = Key(src, k, cams[k])
        H, W = have[need[0]].w.shape
        im = between([(k, have[k]) for k in need], cams, f, W, H, flow)
        # (sixteen bits, so that the film grain added later has smooth night skies to lie on)
        tmp = p + f'.{os.getpid()}.png'
        cv2.imwrite(tmp, (np.clip(im, 0, 1) * 65535 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        os.replace(tmp, p)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keys')
    ap.add_argument('out')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--shots', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--no-flow', action='store_true')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.keys, 'shots.json')))
    cams = {int(k): v for k, v in json.load(open(os.path.join(a.keys, 'camera.json'))).items()}
    want = [s for s in a.shots.split(',') if s]
    lo, hi = (int(v) for v in a.frames.split('-')) if a.frames else (1, 10 ** 9)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for s in meta['shots']:
        if want and s['name'].split('_')[0] not in want:
            continue
        span = range(s['first'], s['first'] + s['n'])
        keyed = [f for f in span if os.path.exists(os.path.join(a.keys, f'z_{f:04d}.exr')) and os.path.getsize(os.path.join(a.keys, f'f_{f:04d}.png')) > 0]
        if len(keyed) < 2:
            print(s['name'], 'has', len(keyed), 'key frames: left out')
            continue
        fs = [f for f in span if keyed[0] <= f <= keyed[-1] and lo <= f <= hi]
        if len(fs) < s['n'] and not a.frames:
            print(s['name'], f'covered from {keyed[0]} to {keyed[-1]} of {span[0]}-{span[-1]}')
        for k in range(0, len(fs), 32):
            jobs.append((a.keys, a.out, fs[k:k + 32], span, keyed, cams, not a.no_flow))
    meta.update(step=1, keys=0)
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    t0, n = time.time(), 0
    total = sum(len(j[2]) for j in jobs)
    with Pool(a.jobs) as pool:
        for k in pool.imap_unordered(work, jobs):
            n += k
            print(f'[between] {n} of {total} frames, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
