"""Make the frames between rendered key frames, so that a film of 4 440 frames costs one render in eight.

  python render/render_film.py --blend cache/fc_full.blend --out keys --res 1280x720 --spp 12 --keys 8
  python render/inbetween.py keys frames [--jobs 4] [--shots S04,S05] [--frames A-B] [--shutter 0.5] [--pack]
  python render/assemble.py frames film.mp4

The scene hardly moves; the camera does, and its path is known.  So every key frame is carried over to the wanted
moment pixel by pixel: its depth says where in the world each pixel lies, and the camera of that moment says where
it is seen from there.  What one key frame could not see (behind a column, say) comes from the next.  Four key frames
are mixed for each frame of the film, with weights that change smoothly, which also evens out the grain of a render
with few samples.  People who walk are cut out of the key frames first, soft edges and all.  Of each of their pixels it
is known which point of whose body it shows, and so where that point is at any other moment of his stride: they are
carried there by themselves and laid over the rest again, behind whatever stands before them.  Last, everything is blurred
along its way across the picture for as long as the shutter of a film camera is open: half of the time.

Where people walk near the camera, render_film.py --men has rendered the part of the picture round them more often than the whole
of it.  They, and the lamplight that goes with them, are then taken from the nearest two of these, and all the rest as before.

Needs numpy, OpenCV and Numba (pip install opencv-python-headless numba).  Reads what render_film.py --keys has written: f_####.png,
z_####.exr (depth), i_####, a_####, r_####.exr (the walkers), walk_S##.npz, shots.json and camera.json; writes f_####.png for every
frame (--pack: one all but lossless video for every shot instead, which takes a tenth of the room), and a shots.json for
render/assemble.py.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import namedtuple
from multiprocessing import Pool

import cv2
import numpy as np

import warp
from keyframes import camera, near_people, nearness, part, project, read_exr

SHARP = 0.92                        # sharpness of every frame, of that of a key frame
cv2.setNumThreads(1)
square = lambda n: np.ones((n, n), np.uint8)
soft = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def grid(W, H):
    return np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def inside(W, H, b, g):
    """1 in the part b = (x0, y0, x1, y1) of a picture, falling to 0 within g pixels of its sides; not of those that are the picture's own."""
    u, v = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    x, y = np.full(W, g, np.float32), np.full(H, g, np.float32)
    for d, k, n, lo, hi in ((u, x, W, b[0], b[2]), (v, y, H, b[1], b[3])):
        if lo > 0:
            np.minimum(k, d - lo, out=k)
        if hi < n:
            np.minimum(k, hi - 1 - d, out=k)
    return smooth(np.minimum(x[None, :], y[:, None]) / g, 0.0, 1.0)


class Corners:
    """The compositor's vignette (fc/env.py).  It belongs to the picture's frame and not to the things in it: carried over with them
    it leaves the outline of every key frame in the frames between.  So it is taken off the key frames, and laid over each finished
    frame: exactly, on the light behind the view transform (Khronos PBR Neutral, sRGB)."""

    def __init__(self, W, H):
        here = os.path.dirname(os.path.abspath(__file__))
        m = re.search(r'vignette=([0-9.]+)', open(os.path.join(here, '..', 'fc', 'look.py'), encoding='utf-8').read())
        u, v = grid(W, H)
        inside = (np.hypot(u + 0.5 - W / 2, v + 0.5 - H / 2) < 0.46 * W).astype(np.float32)
        k = 1 - float(m.group(1)) * (1 - cv2.GaussianBlur(inside, (0, 0), 220 / 3 * W / 1280, borderType=cv2.BORDER_REPLICATE))
        self.at = k < 0.9985
        self.k = k[self.at][:, None]

    @staticmethod
    def light(c):
        """Scene light of display values (n, 3)."""
        c = np.where(c <= 0.04045, c / 12.92, cv2.pow((np.maximum(c, 0) + 0.055) / 1.055, 2.4))
        p1 = np.clip(c.max(1, keepdims=True), 1e-6, 0.9995)
        p = 0.24 * 0.24 / (1 - p1) - 0.24 + 0.76
        white = 1 - 1 / (0.15 * (p - p1) + 1)
        c = np.where(p1 > 0.76, np.maximum((c - p1 * white) / (1 - white), 0) * p / p1, c)
        x = c.min(1, keepdims=True)
        return c + np.where(x < 0.04, np.sqrt(np.maximum(x, 0) / 6.25), x + 0.04) - x

    @staticmethod
    def shown(c):
        """And back."""
        x = c.min(1, keepdims=True)
        c = c - np.where(x < 0.08, x - 6.25 * x * x, 0.04)
        p = c.max(1, keepdims=True)
        p1 = 1 - 0.24 * 0.24 / np.maximum(p + 0.24 - 0.76, 1e-6)
        white = 1 - 1 / (0.15 * (p - p1) + 1)
        c = np.where(p > 0.76, c * (p1 / np.maximum(p, 1e-6)) * (1 - white) + p1 * white, c)
        return np.where(c <= 0.0031308, 12.92 * c, 1.055 * cv2.pow(np.maximum(c, 0), 1 / 2.4) - 0.055)

    def off(self, im):
        im[self.at] = self.shown(self.light(im[self.at]) / self.k)
        return im

    def on(self, im):
        im[self.at] = self.shown(self.light(im[self.at]) * self.k)
        return im


CORNERS = {}


def corners(im):
    H, W = im.shape[:2]
    if (W, H) not in CORNERS:
        CORNERS[W, H] = Corners(W, H)
    return CORNERS[W, H]


def fill(im, ok, where, least=1.0):
    """The picture with everything outside the mask `ok`, but within `where`, filled in from round about."""
    out, left, r = im.copy(), ~ok & where, least
    base = im * ok[..., None]
    while left.any() and r < 60:
        d = soft(ok, r)
        m = left & (d > 1e-3)
        out[m] = (soft(base, r)[m] / d[m][:, None])
        left &= ~m
        r *= 2
    return out


class Stride:
    """The points of one walker's mesh at rest, and how far each pose of the stride takes the points about any place."""
    CELL = 0.012

    def __init__(self, rest, pose):
        self.n = len(pose)
        q = self._key(np.floor(rest / self.CELL).astype(np.int64))
        self.keys, at = np.unique(q, return_inverse=True)
        n = np.bincount(at).astype(np.float32)
        mean = lambda v: np.stack([np.bincount(at, v[:, a]) for a in range(3)], -1).astype(np.float32) / n[:, None]
        self.mid = mean(rest)
        self.move = np.stack([mean(p.astype(np.float32)) for p in pose], 1) if self.n else np.zeros((len(n), 0, 3), np.float32)

    @staticmethod
    def _key(q):
        return ((q[..., 0] + 4096) << 26) + ((q[..., 1] + 4096) << 13) + q[..., 2] + 4096

    def __call__(self, r):
        """(points, poses, xyz) for points r of the mesh at rest."""
        out = np.zeros((len(r), self.n, 3), np.float32)
        if not self.n or not len(r):
            return out
        q = np.floor(r / self.CELL).astype(np.int64)
        cells = []
        for d in np.ndindex(3, 3, 3):
            k = self._key(q + np.array(d) - 1)
            i = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
            d2 = ((r - self.mid[i]) ** 2).sum(-1)
            cells.append((i, np.where(self.keys[i] == k, d2, np.inf)))
        near = np.min([d2 for _, d2 in cells], axis=0)
        far = np.nonzero(~np.isfinite(near))[0]              # in the middle of a large face: the nearest point there is
        for a in range(0, len(far), 512):
            j = far[a:a + 512]
            d2 = ((r[j][:, None] - self.mid[None]) ** 2).sum(-1)
            out[j] = self.move[np.argmin(d2, 1)]
        tot = np.zeros(len(r), np.float32)
        for i, d2 in cells:                              # (the nearest points say most: a robe and what is worn under it do not move alike)
            m = np.isfinite(d2)
            g = np.exp(-(d2[m] - near[m]) / (2 * 0.006 ** 2)).astype(np.float32)
            out[m] += self.move[i[m]] * g[:, None, None]
            tot[m] += g
        return np.where((tot > 0)[:, None, None], out / np.maximum(tot, 1e-6)[:, None, None], out)


class Walks:
    """What render_film.py has written down about everybody who walks in a shot."""

    def __init__(self, path, first):
        d = np.load(path)
        self.first, self.mat, self.weight, self.mesh = first, d['mat'], d['weight'], d['mesh']
        self.stride = [Stride(d[f'rest{i}'], d[f'pose{i}']) for i in range(int(self.mesh.max()) + 1)] if len(self.mesh) else []

    def where(self, f, who, rest, moves):
        """Where in the world the points `rest` of the walkers `who` (from 0) are at frame f."""
        t = f - self.first
        p = rest.astype(np.float64)
        if moves.shape[1]:
            p = p + np.einsum('np,npa->na', self.weight[who, t][:, :moves.shape[1]], moves)
        M = self.mat[who, t]
        return np.einsum('nab,nb->na', M[..., :3], p) + M[..., 3]


class Men:
    """Everybody who walks in one key frame, cut out of it: colour (times cover), cover, how far each pixel is to be trusted, and
    for each of their pixels where it is, how near, who it shows and which point of him."""

    def __init__(self, im, back, w, who, a, rest, walks):
        H, W = w.shape
        self.a = np.clip(a, 0, 1)
        self.im = np.clip(im - (1 - self.a[..., None]) * back, 0, None) * (self.a > 0)[..., None]
        on = self.a > 0.02
        rest = rest / np.maximum(a, 1e-3)[..., None]
        # inside a figure: nothing but him all round, and no jump from one part of him to another
        inner, rim = on & (who > 0) & (self.a > 0.97), np.zeros((H, W), bool)
        size = 0.03 + 3.0 / 1000 / np.maximum(w, 1e-4)           # what counts as a jump, in metres: more, the farther off
        for ax in (0, 1):
            lo = (slice(None),) * ax + (slice(None, -1),)
            hi = (slice(None),) * ax + (slice(1, None),)
            jump = (who[lo] != who[hi]) | (np.abs(rest[lo] - rest[hi]).max(-1) > size[lo])
            for s in (lo, hi):
                inner[s] &= ~jump
                rim[s] |= jump & (who[lo] > 0) & (who[hi] > 0)
        # every other pixel of his goes with the nearest of these
        idx = np.where(inner, np.arange(H * W).reshape(H, W), -1)
        for step in range(5):
            if step == 4:                                     # thin things - a pole, a cord - have no inside: they go by themselves
                idx = np.where((idx < 0) & on & (who > 0), np.arange(H * W).reshape(H, W), idx)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                n = np.roll(idx, (dy, dx), (0, 1))
                ok = on & (idx < 0) & (n >= 0)
                ok[ok] = (who[ok] == 0) | (who.ravel()[n[ok]] == who[ok])
                idx = np.where(ok, n, idx)
        self.v, self.u = np.nonzero(idx >= 0)
        self.flat = self.v * W + self.u                    # (in rising order)
        src = idx[self.v, self.u]
        self.w, self.who = w.ravel()[src], who.ravel()[src] - 1
        self.rest = rest.reshape(-1, 3)[src]
        self.moves = np.zeros((len(src), max([s.n for s in walks.stride], default=0), 3), np.float32)
        for i, s in enumerate(walks.stride):
            m = walks.mesh[self.who] == i
            self.moves[m, :s.n] = s(self.rest[m])
        # where something before him cuts him off, his cover falls away without his ending there
        front = np.where(on, 0, w)
        cut = np.zeros((H, W), bool)
        cut[self.v, self.u] = cv2.dilate(front, square(3))[self.v, self.u] > 1.02 * self.w
        self.sure = np.where(cut, 0.02, np.where(rim, 0.3, 1.0)).astype(np.float32)
        self.pic = np.dstack([self.im, self.a]).astype(np.float32)
        self.home, self.at = None, {}


# People as one key frame shows them, carried to another moment: colour (times cover), cover, how far each pixel is to be trusted, nearness;
# {other key frame: does it see this too}; how far it moves in a frame; and whether it lies in the part of the picture that was rendered more often
Layer = namedtuple('Layer', 'im cover sure near see way own')


class Key:
    """A rendered frame: its picture without the people walking there, how near each pixel is (1 / depth, 0 for the sky), its camera;
    and those people by themselves.  box: the part of it round those who are near, if that is rendered more often than the whole."""

    def __init__(self, folder, f, cam, walks, box=None):
        im = cv2.imread(os.path.join(folder, f'f_{f:04d}.png'), cv2.IMREAD_UNCHANGED)
        im = im[:, :, :3].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
        im = corners(im).off(im)
        self.f, self.cam = f, cam
        self.edge = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()
        self.all = w = nearness(folder, f)
        H, W = w.shape
        self.own = inside(W, H, box, 0.04 * W) if box else None
        there = w < 999                                     # (what was rendered)
        self.free, self.men = there, None
        w = np.where(there, w, 0)
        if walks is not None:
            a, rest = (read_exr(os.path.join(folder, f'{c}_{f:04d}.exr')) for c in 'ar')
            self.who = np.rint(read_exr(os.path.join(folder, f'i_{f:04d}.exr'))).astype(np.int32)
            on = (a > 0.01) | (self.who > 0)
            if on.any():
                self.free = there & (cv2.dilate(on.astype(np.uint8), square(3)) == 0)
                back = fill(im, self.free, there)
                self.men = Men(im, back, self.all, self.who, a, rest, walks)
                im, w = back, np.where(self.free, w, 0)
        self.im = im
        # a pixel on an edge is a mixture; let it go with the nearer of the things in it
        n = cv2.dilate(w, square(3))
        edge = n > 1.04 * w
        # and on either side of the edge its colour is not to be relied on: once the things have moved apart, a bit of the one would
        # be seen lying on the other
        self.sure = 1.0 - (edge | (w > 1.04 * cv2.erode(w, square(3)))).astype(np.float32)
        # (toward its own frame it is trusted less and less, so that nobody sees where it ends)
        u, v = grid(W, H)
        self.sure *= 0.02 + 0.98 * smooth(np.minimum(np.minimum(u, W - 1 - u), np.minimum(v, H - 1 - v)) / (0.06 * W), 0.0, 1.0)
        self.w = np.where(edge & there, n, w)
        self.look = self.w if there.all() else np.where(there, self.w, 1e6)          # (where nothing was rendered it cannot say)


class Between:
    """One shot, ready to be asked for any of its frames."""

    def __init__(self, folder, name, first, n, keyed, parts, cams, shutter=0.5):
        self.folder, self.keyed, self.cams, self.have, self.shutter = folder, keyed, cams, {}, shutter
        self.close = sorted(keyed + parts) if parts else []
        p = os.path.join(folder, f'walk_{name.split("_")[0]}.npz')
        self.walks = Walks(p, first) if os.path.exists(p) else None
        if self.walks is not None and not len(self.walks.mesh):
            self.walks = None
        # the part of every key frame that is rendered more often: of a whole one, only while it is so both before and after
        self.box = {k: part(folder, k)[0] for k in parts}
        if parts and self.walks is not None:
            H, W = nearness(folder, keyed[0]).shape
            near = near_people(p, cams, first, n, W, H)
            for x, k, y in zip(keyed, keyed[1:], keyed[2:]):
                if k in near and any(x < q < k for q in parts) and any(k < q < y for q in parts):
                    self.box[k] = near[k]

    def key(self, k):
        if k not in self.have:
            self.have[k] = Key(self.folder, k, self.cams[k], self.walks, self.box.get(k))
        return self.have[k]

    def carry(self, k, f, close=False):
        """Key frame k, but for the people, as it would look at frame f: picture, nearness (-1 where it knows nothing), how far each pixel is
        to be trusted; with close=True only the part of it that is rendered more often counts, and how far a pixel lies in it is the fourth."""
        key = self.key(k)
        H, W = key.w.shape
        a, b = camera(key.cam, W), camera(self.cams[f], W)
        near = warp.splat(key.w, key.free, *warp.pose(a, b))
        if close and key.own is None:                        # (none of it counts)
            near[:] = -1
        im, sure, own = warp.fetch(key.im, key.sure, key.own if close else None, near, *warp.pose(b, a))
        return im, near, sure, own if own.shape == near.shape else np.zeros(near.shape if close else (1, 1), np.float32)

    def goes(self, k, f):
        """Where the pixels of the walkers of key frame k are seen at frame f: (x, y, nearness)."""
        key, men = self.key(k), self.key(k).men
        if f not in men.at:
            if len(men.at) > 8:
                men.at.clear()
            H, W = key.w.shape
            if men.home is None:
                men.home = self.walks.where(k, men.who, men.rest, men.moves)
            shift = (self.walks.where(f, men.who, men.rest, men.moves) - men.home).astype(np.float32)
            x, y, s = project(camera(key.cam, W), camera(self.cams[f], W), men.u.astype(np.float32), men.v.astype(np.float32), men.w, shift, W, H)
            men.at[f] = (x, y, np.where(s > 0.02, men.w / np.where(s > 0.02, s, 1), -1.0))
        return men.at[f]

    def shown(self, k, other):
        """Which of the walkers' pixels in key frame k can be seen in the other key frame too."""
        x, y, w = self.goes(k, other)
        o, men = self.key(other), self.key(k).men
        H, W = o.all.shape
        i, j = np.rint(x), np.rint(y)
        ins = np.nonzero((w > 0) & (i >= 0) & (i < W) & (j >= 0) & (j < H))[0]
        i, j, w, f = i[ins].astype(np.int64), j[ins].astype(np.int64), w[ins], camera(o.cam, W)[2]
        see = o.all[j, i] < before(w, 0.03, 2 / f)
        if o.men is not None and len(o.men.u):
            # where the other shows a walker it must be the same one, and the same place on him: his arm hides his body too
            q = j * W + i
            at = np.minimum(np.searchsorted(o.men.flat, q), len(o.men.flat) - 1)
            somebody = o.men.flat[at] == q
            size = np.linalg.norm(self.walks.mat[men.who[ins], other - self.walks.first][:, :, :3], axis=1)
            off = np.linalg.norm((o.men.rest[at] - men.rest[ins]) * size, axis=1)
            see &= ~somebody | ((o.men.who[at] == men.who[ins]) & (off < 0.05 + 4 / f / np.maximum(w, 1e-4)))
        out = np.zeros(len(x), bool)
        out[ins] = see
        return out

    def people(self, k, others, f):
        """The walkers of key frame k as they are at frame f, a Layer (all 0 where there are none)."""
        key, men = self.key(k), self.key(k).men
        H, W = key.w.shape
        if men is None or not len(men.u):
            return None
        x, y, w = self.goes(k, f)
        too = {o: self.shown(k, o) for o in others}
        ok = (w > 0) & (x > -1) & (x < W) & (y > -1) & (y < H)
        o = np.nonzero(ok)[0]
        o = o[np.argsort(w[o], kind='stable')]
        xi, yi = np.floor(x[o]).astype(int), np.floor(y[o]).astype(int)
        near, src = np.full((H + 1) * (W + 1), -1.0, np.float32), np.full((H + 1) * (W + 1), -1, np.int64)
        one, who = np.empty_like(near), np.empty_like(src)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            at = np.clip(yi + dy, 0, H) * (W + 1) + np.clip(xi + dx, 0, W)
            one[:] = -1.0
            one[at], who[at] = w[o], o
            m = one > near
            near[m], src[m] = one[m], who[m]
        near, src = near.reshape(H + 1, W + 1)[:H, :W], src.reshape(H + 1, W + 1)[:H, :W]
        on = src >= 0
        s = src[on]
        mx, my = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        mx[on], my[on] = x[s] - men.u[s], y[s] - men.v[s]
        see = {o: np.zeros((H, W), np.float32) for o in others}
        for o in others:
            see[o][on] = too[o][s]
        g = f + 1 if f < self.keyed[-1] else f - 1
        x1, y1, _ = self.goes(k, g)
        way = np.zeros((H, W, 2), np.float32)
        way[on] = np.stack([x1 - x, y1 - y], -1)[s] * (g - f)
        near = np.where(on, near, 0)
        n = cv2.blur(on.astype(np.float32), (3, 3)) * 9
        gap = ~on & (n > 4.5)                              # cracks, where he comes nearer or turns
        for a in (mx, my, near, *see.values()):
            a[gap] = (cv2.blur(a, (3, 3)) * 9)[gap] / n[gap]
        on |= gap
        u, v = grid(W, H)
        mx, my = np.where(on, u - mx, -9), np.where(on, v - my, -9)
        p = cv2.remap(men.pic, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sure = cv2.remap(men.sure, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        own = None if key.own is None else cv2.remap(key.own, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        near[p[..., 3] < 0.02] = 0
        return Layer(np.clip(p[..., :3], 0, 1), np.clip(p[..., 3], 0, 1), sure, near, see, way, own)

    def walkers(self, ks, f, least=1e-5):
        """Everybody who walks, at frame f: (colour times cover, cover, nearness, motion) or None.  ks: {key frame: (its weight, its weight in
        the part of it that is rendered more often, how far each pixel of frame f lies in that part)}."""
        P = {k: self.people(k, [o for o in ks if o != k], f) for k in ks}
        P = {k: p for k, p in P.items() if p is not None}
        if not P:
            return None
        top = np.maximum.reduce([p.near for p in P.values()])
        mine = {k: (p.near > 0) & (before(p.near, 0.05, 4 / camera(self.cams[f], top.shape[1])[2]) >= top) for k, p in P.items()}
        im, cover, tot, way, have = 0, 0, 0, None, False
        for k, (w, wc, own) in ks.items():
            p = P.get(k)
            on = p.near > 0 if p else np.zeros(top.shape, bool)
            g = np.where(on, p.sure, 1.0) if p else 1.0
            if wc > 0 and own is not None:
                w = w + wc * (np.where(on, p.own, own) if p and p.own is not None else own)
            g = g * w
            # where another has somebody and this one nobody, or somebody farther off: does it know better, or could it not see him?
            # (it knows better only if all who have him say that it could, there and right beside it; and then it has half a voice)
            lost = (top > 0) & ~mine[k] if p else top > 0
            seen = np.minimum.reduce([np.where(mine[o], P[o].see[k], 1) for o in P if o != k] or [np.zeros(top.shape, np.float32)])
            seen = cv2.erode(seen.astype(np.float32), square(3))
            g = (g * np.where(lost, 0.5 * seen, 1.0) + least).astype(np.float32)
            tot = tot + g
            if p:
                im, cover = im + p.im * g[..., None], cover + p.cover * g
        for k in sorted(P, key=lambda k: -sum(ks[k][:2])):
            on = P[k].near > 0
            way = P[k].way if way is None else np.where((on & ~have)[..., None], P[k].way, way)
            have = on | have
        return im / tot[..., None], cover / tot, top, way

    def ground(self, ks, f, close=False):
        """The scene without the people at frame f, from the key frames of the list ks before and after it: (picture, nearness; with
        close=True, how far the picture is to be taken from here), only the part of them being used that is rendered more often)."""
        i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
        a, b = ks[i], ks[i + 1]
        t = (f - a) / (b - a)
        # weights of a cubic B-spline: they add up to one, change smoothly, and let about the same amount of noise through at every moment
        wa, wb = (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6
        A, B = self.carry(a, f, close), self.carry(b, f, close)
        outer = [(self.carry(ks[j], f, close), p) for j, p in ((i - 1, (1 - t) ** 3 / 6), (i + 2, t ** 3 / 6)) if 0 <= j < len(ks) and p > 1e-3]
        H, W = A[1].shape
        # where the two show different things in one place, the nearer is right if the other key frame could not see it (it lay outside
        # the picture, or behind something)
        for P, Q, k in ((A, B, b), (B, A, a)):
            warp.settle(P[1], Q[1], self.key(k).look, *warp.pose(camera(self.cams[f], W), camera(self.key(k).cam, W)))
        # hidden from both: from one of the farther two, or else from what lies round about, the farther things first
        for C, _ in outer:
            warp.borrow(*A[:3], *B[:3], *C[:3])
        if not close:
            lost = (A[1] < 0) & (B[1] < 0)
            if lost.any():
                mend(A, B, lost)
        dif, ka, kb = warp.apart(A[0], A[1], B[0], B[1])
        dif = soft(dif, 1.5)
        pa, pb = (p * soft(cv2.erode(q, square(3)), 1.0) * P[2] + np.float32(1e-4) for p, P, q in ((np.float32(wa), A, ka), (np.float32(wb), B, kb)))
        far = []                                             # the two farther ones only calm the noise
        for C, p in outer:
            q = C[2] * np.float32(p)
            q[cv2.erode((C[1] >= 0).astype(np.uint8), square(3)) == 0] = 0
            far += [C[0], q]
        far += [np.zeros((1, 1, 3), np.float32), np.zeros((1, 1), np.float32)] * (2 - len(outer))
        im, near = warp.mix(A[0], A[1], pa, B[0], B[1], pb, dif, *far)
        if not close:
            return im, near
        s = t * t * (3 - 2 * t)
        know = soft(cv2.erode(ka | kb, square(3)), 1.0)
        return im, near, ((1 - s) * A[3] + s * B[3]) * know, A[3], B[3]

    def frame(self, f):
        ks, cs = self.keyed, self.close
        i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
        j = max([j for j in range(len(cs) - 1) if cs[j] <= f], default=0)
        for k in [k for k in self.have if k not in ks[max(i - 1, 0):i + 3] and k not in cs[max(j - 1, 0):j + 3]]:
            del self.have[k]
        a, b = ks[i], ks[i + 1]
        t = (f - a) / (b - a)
        im, near = self.ground(ks, f)
        # (halfway between two key frames both have the same say; on one of them, it alone)
        s = t * t * (3 - 2 * t)
        men, who, least = None, {a: (1 - s, 0, None), b: (s, 0, None)}, 1e-5
        if cs and cs[j + 1] - cs[j] < b - a:
            p, q = cs[j], cs[j + 1]
            im2, _, m, op, oq = self.ground(cs, f, True)
            im = im + (im2 - im) * m[..., None]
            s2 = (f - p) / (q - p)
            s2, few = s2 * s2 * (3 - 2 * s2), 1e-3
            who = {k: (few * w, 0, None) for k, (w, _, _) in who.items()}
            for k, w, own in ((p, 1 - s2, op), (q, s2, oq)):
                who[k] = (who.get(k, (0, 0, None))[0], w, own)
            least *= few
        if self.walks is not None:
            men = self.walkers(who, f, least)
            if men:
                see = soft((near < 1.02 * men[2]).astype(np.float32), 0.5)
                im = im * (1 - men[1] * see)[..., None] + men[0] * see[..., None]
        # carrying a picture over by fractions of a pixel softens it, and only the key frames themselves would be crisp: a pulse, three
        # times a second.  So every frame is brought to the same share of the sharpness that the key frames have
        edge = lambda p: cv2.Laplacian(cv2.cvtColor(p.astype(np.float32), cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()
        goal = SHARP * ((1 - t) * self.key(a).edge + t * self.key(b).edge)
        im = im.astype(np.float32)
        fine, k, e = im - soft(im, 0.8), 0.0, edge(im)
        e1 = edge(im + 0.5 * fine)
        if e1 > 1.01 * e:
            k = float(np.clip(0.5 * (goal - e) / (e1 - e), -0.9, 1.2))
        im = np.clip(im + k * fine, 0, 1)
        im = self.blur(im, f, near, men and (men[3], men[1] * see)) if self.shutter else im
        return np.clip(corners(im).on(im), 0, 1)

    def blur(self, im, f, near, men):
        """The picture as the open shutter smears it."""
        H, W = near.shape
        g = f + 1 if f < self.keyed[-1] else f - 1
        M = warp.pose(camera(self.cams[f], W), camera(self.cams[g], W))
        k = np.float32((g - f) * self.shutter)
        m = warp.way(near, *M, k)
        far = np.percentile(np.hypot(m[::3, ::3, 0], m[::3, ::3, 1]), 99.5)
        if far > 1:                                       # what is near sweeps over the edge of what is behind it
            m = warp.way(cv2.dilate(near, square(2 * int(min(far / 2, W / 80)) + 1)), *M, k)
        if men is not None:
            m += (men[0] * np.float32(self.shutter) - m) * np.clip(men[1], 0, 1)[..., None]
        return warp.smear(im, m, np.float32(0.06 * W))


def mend(A, B, lost):
    """What no key frame has seen, from what lies round about it, the farther things first: gathered in ever coarser pictures, and laid
    out again from the coarsest."""
    na, nb = A[1], B[1]
    n = np.maximum(np.where(na >= 0, na, nb), 0)
    c = np.where(lost, 0, 1.0 / (n / max(float(n.max()), 1e-6) + 0.02) ** 2).astype(np.float32)
    p = [np.dstack([np.where((na >= 0)[..., None], A[0], B[0]) * c[..., None], c])]
    while min(p[-1].shape[:2]) > 8:
        p.append(cv2.pyrDown(p[-1]))
    q = p[-1][..., :3] / np.maximum(p[-1][..., 3:], 1e-6)
    for a in p[-2::-1]:
        q = cv2.pyrUp(q, dstsize=(a.shape[1], a.shape[0]))
        k = np.minimum(a[..., 3:] / 0.5, 1)                  # (where this one knows enough, it is finer)
        q = q * (1 - k) + a[..., :3] / np.maximum(a[..., 3:], 1e-6) * k
    A[0][lost] = B[0][lost] = np.clip(q[lost], 0, 1)


def before(w, metres, share):
    """The nearness of what stands so much (metres, and a share of the distance) before things of nearness w."""
    return w / np.maximum(1 - metres * w - share, 0.5)


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def work(job):
    src, dst, name, first, length, frames, keyed, parts, cams, shutter = job
    shot, n = Between(src, name, first, length, keyed, parts, cams, shutter), 0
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


def pack(folder, s, fps):
    """All pictures of a finished shot as one all but lossless video, <shot>.mkv, and the pictures gone (at 4K a shot's would take
    some 25 GB).  render/assemble.py takes either."""
    at = os.path.join(folder, 'f_%04d.png')
    span = range(s['first'], s['first'] + s['n'])
    gone = [f for f in span if not os.path.exists(at % f)]
    if gone:
        print(s['name'], 'is not packed:', len(gone), 'frames are missing')
        return
    out = os.path.join(folder, s['name'] + '.mkv')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(fps), '-start_number', str(s['first']), '-i', at, '-frames:v', str(s['n']),
                    '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '5',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', out[:-4] + '.part.mkv'], check=True)
    n = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0',
                        out[:-4] + '.part.mkv'], capture_output=True, text=True, check=True).stdout.strip(' ,\n')
    if int(n) != s['n']:
        raise SystemExit(f"{s['name']}: {n} of {s['n']} frames in the video, the pictures are kept")
    os.replace(out[:-4] + '.part.mkv', out)
    for f in span:
        os.remove(at % f)
    print(f"[between] {out}: {os.path.getsize(out) / 1e6:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keys')
    ap.add_argument('out')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--shots', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--shutter', type=float, default=0.5, help='part of the time between two frames that the shutter is open (0: no blur)')
    ap.add_argument('--pack', action='store_true', help='make each finished shot one all but lossless video and delete its pictures')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.keys, 'shots.json')))
    cams = {int(k): v for k, v in json.load(open(os.path.join(a.keys, 'camera.json'))).items()}
    want = [s for s in a.shots.split(',') if s]
    lo, hi = (int(v) for v in a.frames.split('-')) if a.frames else (1, 10 ** 9)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for s in meta['shots']:
        if (want and s['name'].split('_')[0] not in want) or os.path.exists(os.path.join(a.out, s['name'] + '.mkv')):
            continue
        span = range(s['first'], s['first'] + s['n'])
        at = lambda c, f: os.path.join(a.keys, f'{c}_{f:04d}.' + ('png' if c == 'f' else 'exr'))
        keyed = [f for f in span if os.path.exists(at('z', f)) and os.path.exists(at('f', f)) and os.path.getsize(at('f', f)) > 0]
        parts = [f for f in keyed if part(a.keys, f)]
        keyed = [f for f in keyed if f not in parts]
        if len(keyed) < 2:
            print(s['name'], 'has', len(keyed), 'key frames: left out')
            continue
        fs = [f for f in span if keyed[0] <= f <= keyed[-1] and lo <= f <= hi]
        if len(fs) < s['n'] and not a.frames:
            print(s['name'], f'covered from {keyed[0]} to {keyed[-1]} of {span[0]}-{span[-1]}')
        jobs.append((s, [(a.keys, a.out, s['name'], s['first'], s['n'], fs[k:k + 32], keyed, parts, cams, a.shutter) for k in range(0, len(fs), 32)]))
    meta.update(step=1, keys=0)
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    t0, n = time.time(), 0
    total = sum(len(j[5]) for _, js in jobs for j in js)
    with Pool(a.jobs) as pool:
        for s, js in ([(s, js) for s, js in jobs] if a.pack else [(None, [j for _, js in jobs for j in js])]):
            for k in pool.imap_unordered(work, js):
                n += k
                print(f'[between] {n} of {total} frames, {time.time() - t0:.0f}s', flush=True)
            if s:
                pack(a.out, s, meta['fps'])


if __name__ == '__main__':
    sys.exit(main())
