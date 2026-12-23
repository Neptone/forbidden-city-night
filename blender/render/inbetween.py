"""Make the frames between rendered key frames, so that a film of 4 440 frames costs one render in eight.

  python render/render_film.py --blend cache/fc_full.blend --out keys --res 1280x720 --spp 12 --keys 8
  python render/inbetween.py keys frames [--jobs 4] [--shots S04,S05] [--frames A-B]
  python render/assemble.py frames film.mp4

The scene hardly moves; the camera does, and its path is known.  So every key frame is carried over to the wanted
moment pixel by pixel: its depth says where in the world each pixel lies, and the camera of that moment says where
it is seen from there.  People who walk have a number of their own in the key frame, and are carried along their way
as well.  What one key frame could not see (behind a column, say) comes from the next.  Four key frames are mixed for
each frame of the film, with weights that change smoothly, which also evens out the grain of a render with few
samples.  What is still different after all that - a swinging leg - is followed by optical flow.

Needs numpy and OpenCV (pip install opencv-python-headless).  Reads what render_film.py --keys has written: f_####.png,
z_####.exr (depth), i_####.exr (who is who), walk_S##.npz, shots.json and camera.json; writes f_####.png for every frame,
and a shots.json for render/assemble.py.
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
SHARP = 0.92                        # sharpness of every frame, of that of a key frame
cv2.setNumThreads(1)
box = lambda n: np.ones((n, n), np.uint8)
soft = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def read_exr(path):
    """The one channel of an uncompressed float EXR."""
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
    assert struct.unpack_from('<i', b, first + 4)[0] == 4 * w, 'one 32-bit channel expected'
    a = np.frombuffer(b, np.uint8, h * (4 * w + 8), first).reshape(h, 4 * w + 8)[:, 8:]
    return a.reshape(-1).view('<f4').reshape(h, w)


class Key:
    """A rendered frame: its picture, how near each pixel is (1 / depth, 0 for the sky), who it shows, and its camera."""

    def __init__(self, folder, f, cam):
        im = cv2.imread(os.path.join(folder, f'f_{f:04d}.png'), cv2.IMREAD_UNCHANGED)
        self.im = im[:, :, :3].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
        z = np.nan_to_num(read_exr(os.path.join(folder, f'z_{f:04d}.exr')), nan=1e10, posinf=1e10)
        w = np.where(z < 1e6, 1.0 / np.maximum(z, 1e-3), 0.0).astype(np.float32)
        p = os.path.join(folder, f'i_{f:04d}.exr')
        who = np.rint(read_exr(p)).astype(np.int32) if os.path.exists(p) else np.zeros(w.shape, np.int32)
        # a pixel on an edge is a mixture; let it go with the nearer of the things in it
        n = cv2.dilate(w, box(3))
        edge = n > 1.04 * w
        self.w = np.where(edge, n, w)
        own = cv2.dilate(np.where(who > 0, w, 0), box(3))
        self.who = np.where(edge, np.where(own >= n, cv2.dilate(who.astype(np.float32), box(3)).astype(np.int32), 0), who)
        self.f, self.cam = f, cam
        self.edge = cv2.Laplacian(cv2.cvtColor(self.im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()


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


def camera(c, W):
    """(rotation world <- camera, position, focal length in pixels) from three rows of the matrix and the lens."""
    M = np.array(c[:3], float)
    return M[:, :3], M[:, 3], c[3] / SENSOR * W


class Between:
    """One shot, ready to be asked for any of its frames."""

    def __init__(self, folder, name, first, keyed, cams, flow=True):
        self.folder, self.first, self.keyed, self.cams, self.have = folder, first, keyed, cams, {}
        p = os.path.join(folder, f'walk_{name.split("_")[0]}.npz')
        self.walk = np.load(p)['pos'].astype(np.float32) if os.path.exists(p) else None     # (who, frame of the shot, xyz); nobody is 0
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if flow else None

    def key(self, k):
        if k not in self.have:
            self.have[k] = Key(self.folder, k, self.cams[k])
        return self.have[k]

    def shift(self, who, f0, f1):
        """How far everybody in the map `who` walks from frame f0 to f1."""
        if self.walk is None or not who.any():
            return None
        return (self.walk[:, f1 - self.first] - self.walk[:, f0 - self.first])[np.minimum(who, len(self.walk) - 1)]

    def carry(self, k, f):
        """Key frame k as it would look at frame f: [picture, which pixels it knows, nearness, who]."""
        key = self.key(k)
        H, W = key.w.shape
        a, b = camera(key.cam, W), camera(self.cams[f], W)
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        x, y, s = project(a, b, u, v, key.w, self.shift(key.who, k, f), W, H)
        ok = (s > 0.02) & (x > -1) & (x < W) & (y > -1) & (y < H)
        x, y, w, who = x[ok], y[ok], key.w[ok] / s[ok], key.who[ok]
        o = np.argsort(w, kind='stable')                 # far to near: the last to write a pixel wins
        x, y, w, who = x[o], y[o], w[o], who[o]
        xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
        best, one = np.full((H + 1) * (W + 1), -1.0, np.float32), np.empty((H + 1) * (W + 1), np.float32)
        bw, ow = np.zeros((H + 1) * (W + 1), np.int32), np.zeros((H + 1) * (W + 1), np.int32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            at = np.clip(yi + dy, 0, H) * (W + 1) + np.clip(xi + dx, 0, W)
            one[:] = -1.0
            one[at], ow[at] = w, who
            m = one > best
            best[m], bw[m] = one[m], ow[m]
        best, bw = best.reshape(H + 1, W + 1)[:H, :W].copy(), bw.reshape(H + 1, W + 1)[:H, :W].copy()
        for _ in range(2):                               # hairline cracks where a surface is stretched: filled when most of the pixels round about are known
            gap = best < 0
            if not gap.any():
                break
            n = cv2.blur((~gap).astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9
            m = cv2.blur(np.where(gap, 0, best), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9 / np.maximum(n, 1e-6)
            best = np.where(gap & (n > 5.5), m, best)
        known, w = best >= 0, np.maximum(best, 0)
        # and back: where in the key frame is each pixel of the new one
        mx, my, s = project(b, a, u, v, w, self.shift(bw, f, k), W, H)
        known &= (s > 0.02) & (mx > -0.6) & (mx < W - 0.4) & (my > -0.6) & (my < H - 0.4)
        im = cv2.remap(key.im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return [np.clip(im, 0, 1), known, w, bw]

    def missed(self, k, f, w, who):
        """Things of nearness w seen at frame f: could key frame k have seen them, and does it see farther there instead?
        True only for what was not in that place at the time."""
        key = self.key(k)
        H, W = w.shape
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        mx, my, s = project(camera(self.cams[f], W), camera(key.cam, W), u, v, w, self.shift(who, f, k), W, H)
        there = cv2.remap(key.w, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e6)     # (outside the picture: it cannot say)
        return there < 0.94 * w / np.maximum(s, 1e-3)

    def frame(self, f):
        ks = self.keyed
        i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
        for k in [k for k in self.have if k not in ks[max(i - 1, 0):i + 3]]:
            del self.have[k]
        a, b = ks[i], ks[i + 1]
        t = (f - a) / (b - a)
        # weights of a cubic B-spline: they add up to one, change smoothly, and let about the same amount of noise through at every moment
        wa, wb = (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6
        A, B = self.carry(a, f), self.carry(b, f)
        outer = [(self.carry(ks[j], f), p) for j, p in ((i - 1, (1 - t) ** 3 / 6), (i + 2, t ** 3 / 6)) if 0 <= j < len(ks) and p > 1e-3]
        H, W = A[1].shape
        # where the two show different things in one place, the nearer is right if the other key frame could not see it (it lay outside
        # the picture, or behind something); if it could and did not, the thing has moved
        gone = np.zeros((H, W), bool)
        for P, Q, k in ((A, B, b), (B, A, a)):
            apart = P[1] & Q[1] & (P[2] > 1.06 * Q[2] + 1e-6)
            if apart.any():
                m = apart & self.missed(k, f, P[2], P[3])
                Q[1] = Q[1] & ~(apart & ~m)
                gone |= m
        # hidden from both: from one of the farther two, or else from what lies round about, the farther things first
        lost = ~A[1] & ~B[1]
        for C, _ in outer:
            m = lost & C[1]
            for P in (A, B):
                P[0][m], P[2][m] = C[0][m], C[2][m]
                P[1] = P[1] | m
            lost &= ~m
        if lost.any():
            P = A[0] * A[1][..., None] + B[0] * (B[1] & ~A[1])[..., None]
            n = np.where(A[1], A[2], B[2])
            c = np.where(lost, 0, 1.0 / (n / max(float(n.max()), 1e-6) + 0.02) ** 2).astype(np.float32)
            r = 1.0
            while lost.any() and r < 40:
                d = soft(c, r)
                m = lost & (d > 1e-3)
                q = soft(P * c[..., None], r) / np.maximum(d, 1e-6)[..., None]
                A[0][m] = B[0][m] = q[m]
                lost &= ~m
                r *= 2
        ia, ib = np.where(A[1][..., None], A[0], B[0]), np.where(B[1][..., None], B[0], A[0])
        dif = soft(np.abs(ia - ib).max(-1), 1.5)
        # (single pixels along an edge are no moving thing)
        gone = cv2.morphologyEx(cv2.morphologyEx(gone.astype(np.uint8), cv2.MORPH_OPEN, box(2)), cv2.MORPH_CLOSE, box(9))
        moving = np.zeros((H, W), np.float32)
        if self.flow is not None and 0 < t < 1 and gone.any():
            g = [(np.clip(cv2.cvtColor(np.sqrt(p), cv2.COLOR_BGR2GRAY), 0, 1) * 255).astype(np.uint8) for p in (ia, ib)]
            F = self.flow.calc(g[0], g[1], None)
            size = np.hypot(F[..., 0], F[..., 1])
            moving = soft(cv2.dilate(gone, box(7)) * (size < 0.06 * W), 1.5)
            F = F * moving[..., None]
            u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            at = lambda im, k: np.clip(cv2.remap(im, u + k * F[..., 0], v + k * F[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 1)
            ja, jb = at(ia, -t), at(ib, 1 - t)
            # keep the moved pictures only where they agree better than the unmoved ones did
            good = smooth(dif - soft(np.abs(ja - jb).max(-1), 1.5), 0.0, 0.02)[..., None]
            ia, ib = ia + (ja - ia) * good, ib + (jb - ib) * good
        pa, pb = wa * soft(cv2.erode(A[1].astype(np.float32), box(3)), 1.0) + 1e-4, wb * soft(cv2.erode(B[1].astype(np.float32), box(3)), 1.0) + 1e-4
        if t in (0.0, 1.0):                               # on a key frame, only that one knows how a moving thing looks
            still = 1 - np.maximum(smooth(dif, 0.03, 0.08), soft(cv2.dilate(gone, box(5)), 1.0))
            pa, pb = (pa, pb * still) if t == 0.0 else (pa * still, pb)
        out, tot = ia * pa[..., None] + ib * pb[..., None], pa + pb
        lo, hi = cv2.erode(np.minimum(ia, ib), box(3)), cv2.dilate(np.maximum(ia, ib), box(3))
        quiet = (1 - np.clip(moving, 0, 1)) * (1 - smooth(dif, 0.03, 0.1))
        for C, p in outer:                                # the two farther ones only calm the noise, and may not bring anything of their own
            p = p * cv2.erode(C[1].astype(np.float32), box(3)) * quiet
            out += np.clip(C[0], lo, hi) * p[..., None]
            tot += p
        im = out / tot[..., None]
        # carrying a picture over by fractions of a pixel softens it, and only the key frames themselves would be crisp: a pulse, three
        # times a second.  So every frame is brought to the same share of the sharpness that the key frames have
        edge = lambda p: cv2.Laplacian(cv2.cvtColor(p.astype(np.float32), cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()
        goal = SHARP * ((1 - t) * self.key(a).edge + t * self.key(b).edge)
        fine, k, e = im - soft(im, 0.8), 0.0, edge(im)
        e1 = edge(im + 0.5 * fine)
        if e1 > 1.01 * e:
            k = float(np.clip(0.5 * (goal - e) / (e1 - e), -0.9, 1.2))
        return np.clip(im + k * fine, 0, 1)


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def work(job):
    src, dst, name, first, frames, keyed, cams, flow = job
    shot, n = Between(src, name, first, keyed, cams, flow), 0
    for f in frames:
        p = os.path.join(dst, f'f_{f:04d}.png')
        if os.path.exists(p):
            continue
        im = shot.frame(f)
        # (sixteen bits, so that the film grain added later has smooth night skies to lie on)
        tmp = p[:-4] + f'.{os.getpid()}.png'
        cv2.imwrite(tmp, (im * 65535 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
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
        at = lambda c, f: os.path.join(a.keys, f'{c}_{f:04d}.' + ('png' if c == 'f' else 'exr'))
        keyed = [f for f in span if os.path.exists(at('z', f)) and os.path.exists(at('f', f)) and os.path.getsize(at('f', f)) > 0]
        if len(keyed) < 2:
            print(s['name'], 'has', len(keyed), 'key frames: left out')
            continue
        fs = [f for f in span if keyed[0] <= f <= keyed[-1] and lo <= f <= hi]
        if len(fs) < s['n'] and not a.frames:
            print(s['name'], f'covered from {keyed[0]} to {keyed[-1]} of {span[0]}-{span[-1]}')
        for k in range(0, len(fs), 32):
            jobs.append((a.keys, a.out, s['name'], s['first'], fs[k:k + 32], keyed, cams, not a.no_flow))
    meta.update(step=1, keys=0)
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    t0, n = time.time(), 0
    total = sum(len(j[4]) for j in jobs)
    with Pool(a.jobs) as pool:
        for k in pool.imap_unordered(work, jobs):
            n += k
            print(f'[between] {n} of {total} frames, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
