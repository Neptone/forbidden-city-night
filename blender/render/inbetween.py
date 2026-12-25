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

Needs numpy and OpenCV (pip install opencv-python-headless).  Reads what render_film.py --keys has written: f_####.png,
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
from multiprocessing import Pool

import cv2
import numpy as np

from keyframes import camera, nearness, project, project_all, read_exr

SHARP = 0.92                        # sharpness of every frame, of that of a key frame
cv2.setNumThreads(1)
box = lambda n: np.ones((n, n), np.uint8)
soft = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def grid(W, H):
    return np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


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
        p1 = np.minimum(c.max(1, keepdims=True), 0.9995)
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


def fill(im, ok, least=1.0):
    """The picture with everything outside the mask `ok` filled in from round about."""
    out, left, r = im.copy(), ~ok, least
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
        cut[self.v, self.u] = cv2.dilate(front, box(3))[self.v, self.u] > 1.02 * self.w
        self.sure = np.where(cut, 0.02, np.where(rim, 0.3, 1.0)).astype(np.float32)
        self.pic = np.dstack([self.im, self.a]).astype(np.float32)
        self.home, self.at = None, {}


class Key:
    """A rendered frame: its picture without the people walking there, how near each pixel is (1 / depth, 0 for the sky), its camera;
    and those people by themselves."""

    def __init__(self, folder, f, cam, walks):
        im = cv2.imread(os.path.join(folder, f'f_{f:04d}.png'), cv2.IMREAD_UNCHANGED)
        im = im[:, :, :3].astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
        im = corners(im).off(im)
        self.f, self.cam = f, cam
        self.edge = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()
        self.all = w = nearness(folder, f)
        self.free, self.men = np.ones(w.shape, bool), None
        if walks is not None:
            a, rest = (read_exr(os.path.join(folder, f'{c}_{f:04d}.exr')) for c in 'ar')
            self.who = np.rint(read_exr(os.path.join(folder, f'i_{f:04d}.exr'))).astype(np.int32)
            on = (a > 0.01) | (self.who > 0)
            if on.any():
                self.free = cv2.dilate(on.astype(np.uint8), box(3)) == 0
                back = fill(im, self.free)
                self.men = Men(im, back, w, self.who, a, rest, walks)
                im, w = back, np.where(self.free, w, 0)
        self.im = im
        # a pixel on an edge is a mixture; let it go with the nearer of the things in it
        n = cv2.dilate(w, box(3))
        edge = n > 1.04 * w
        # and on either side of the edge its colour is not to be relied on: once the things have moved apart, a bit of the one would
        # be seen lying on the other
        self.sure = 1.0 - (edge | (w > 1.04 * cv2.erode(w, box(3)))).astype(np.float32)
        # (toward its own frame it is trusted less and less, so that nobody sees where it ends)
        H, W = w.shape
        u, v = grid(W, H)
        self.sure *= 0.02 + 0.98 * smooth(np.minimum(np.minimum(u, W - 1 - u), np.minimum(v, H - 1 - v)) / (0.06 * W), 0.0, 1.0)
        self.w = np.where(edge, n, w)


class Between:
    """One shot, ready to be asked for any of its frames."""

    def __init__(self, folder, name, first, keyed, cams, shutter=0.5):
        self.folder, self.keyed, self.cams, self.have, self.shutter = folder, keyed, cams, {}, shutter
        p = os.path.join(folder, f'walk_{name.split("_")[0]}.npz')
        self.walks = Walks(p, first) if os.path.exists(p) else None
        if self.walks is not None and not len(self.walks.mesh):
            self.walks = None

    def key(self, k):
        if k not in self.have:
            self.have[k] = Key(self.folder, k, self.cams[k], self.walks)
        return self.have[k]

    def carry(self, k, f):
        """Key frame k, but for the people, as it would look at frame f: [picture, which pixels it knows, nearness, how far each is to be trusted]."""
        key = self.key(k)
        H, W = key.w.shape
        a, b = camera(key.cam, W), camera(self.cams[f], W)
        x, y, s = project_all(a, b, key.w)
        ok = (s > 0.02) & (x > -1) & (x < W) & (y > -1) & (y < H) & key.free
        w = key.w[ok] / s[ok]
        # (the pixel up and to the left of where each comes to lie, in a picture with a margin of one)
        at = (np.floor(y[ok]).astype(np.int64) + 1) * (W + 2) + np.floor(x[ok]).astype(np.int64) + 1
        o = order(w)                                     # far to near: the last to write a pixel wins
        at, w = at[o], w[o]
        best, one = np.full((H + 2) * (W + 2), -1.0, np.float32), np.empty((H + 2) * (W + 2), np.float32)
        for d in (0, 1, W + 2, W + 3):
            one.fill(-1.0)
            one[at + d] = w
            np.maximum(best, one, out=best)
        best = best.reshape(H + 2, W + 2)[1:H + 1, 1:W + 1].copy()
        for _ in range(2):                               # hairline cracks where a surface is stretched: filled when most of the pixels round about are known
            gap = best < 0
            if not gap.any():
                break
            n = cv2.blur((~gap).astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9
            m = cv2.blur(np.where(gap, 0, best), (3, 3), borderType=cv2.BORDER_REPLICATE) * 9 / np.maximum(n, 1e-6)
            best = np.where(gap & (n > 5.5), m, best)
        known, w = best >= 0, np.maximum(best, 0)
        # and back: where in the key frame is each pixel of the new one
        mx, my, s = project_all(b, a, w)
        known &= (s > 0.02) & (mx > -0.6) & (mx < W - 0.4) & (my > -0.6) & (my < H - 0.4)
        im = cv2.remap(key.im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        sure = cv2.remap(key.sure, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return [np.clip(im, 0, 1), known, w, 0.03 + 0.97 * sure]

    def missed(self, k, f, w):
        """Things of nearness w seen at frame f: could key frame k have seen them, and does it see farther there instead?"""
        key = self.key(k)
        H, W = w.shape
        mx, my, s = project_all(camera(self.cams[f], W), camera(key.cam, W), w)
        there = cv2.remap(key.w, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e6)     # (outside the picture: it cannot say)
        return there < 0.94 * w / np.maximum(s, 1e-3)

    def goes(self, k, f):
        """Where the pixels of the walkers of key frame k are seen at frame f: (x, y, nearness)."""
        key, men = self.key(k), self.key(k).men
        if f not in men.at:
            if len(men.at) > 4:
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
        o = self.key(other)
        H, W = o.all.shape
        i, j = np.rint(x), np.rint(y)
        ins = (w > 0) & (i >= 0) & (i < W) & (j >= 0) & (j < H)
        out = np.zeros(len(x), bool)
        i, j = i[ins].astype(int), j[ins].astype(int)
        out[ins] = (o.all[j, i] < 1.03 * w[ins]) | (o.who[j, i] == self.key(k).men.who[ins] + 1)
        return out

    def people(self, k, other, f):
        """The walkers of key frame k as they are at frame f: (colour times cover, cover, trust, nearness, does the other key frame see
        this too, how far it moves in one frame), the last three 0 where there are none."""
        key, men = self.key(k), self.key(k).men
        H, W = key.w.shape
        if men is None or not len(men.u):
            return None
        x, y, w = self.goes(k, f)
        too = self.shown(k, other)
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
        see = np.zeros((H, W), np.float32)
        see[on] = too[s]
        g = f + 1 if f < self.keyed[-1] else f - 1
        x1, y1, _ = self.goes(k, g)
        way = np.zeros((H, W, 2), np.float32)
        way[on] = np.stack([x1 - x, y1 - y], -1)[s] * (g - f)
        near = np.where(on, near, 0)
        n = cv2.blur(on.astype(np.float32), (3, 3)) * 9
        gap = ~on & (n > 4.5)                              # cracks, where he comes nearer or turns
        for a in (mx, my, near, see):
            a[gap] = (cv2.blur(a, (3, 3)) * 9)[gap] / n[gap]
        on |= gap
        u, v = grid(W, H)
        mx, my = np.where(on, u - mx, -9), np.where(on, v - my, -9)
        p = cv2.remap(men.pic, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sure = cv2.remap(men.sure, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        return np.clip(p[..., :3], 0, 1), np.clip(p[..., 3], 0, 1), sure, near, see, way

    def walkers(self, a, b, wa, wb, f):
        """Everybody who walks, at frame f, from the key frames before and after: (colour times cover, cover, nearness, motion) or None."""
        A, B = self.people(a, b, f), self.people(b, a, f)
        if A is None or B is None:
            P = A or B
            return P and (P[0], P[1], P[3], P[5])
        on = [P[3] > 0 for P in (A, B)]
        g = []
        for p, P, Q, i in ((wa, A, B, 0), (wb, B, A, 1)):
            # where the other has somebody and this one nobody, or somebody farther off: does it know better, or could it not see him?
            blind = (on[1 - i] & (~on[i] | (Q[3] > 1.03 * P[3]))) * (1 - Q[4])
            g.append(p * np.where(on[i], P[2], 1.0) * (1 - blind) + 1e-5)
        tot = g[0] + g[1]
        im = (A[0] * g[0][..., None] + B[0] * g[1][..., None]) / tot[..., None]
        return im, (A[1] * g[0] + B[1] * g[1]) / tot, np.maximum(A[3], B[3]), np.where(on[0][..., None], A[5], B[5])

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
        # where the two show different things in one place, the nearer is right if the other key frame could not see it (it lay outside
        # the picture, or behind something)
        for P, Q, k in ((A, B, b), (B, A, a)):
            apart = P[1] & Q[1] & (P[2] > 1.06 * Q[2] + 1e-6)
            if apart.any():
                Q[1] = Q[1] & ~(apart & ~self.missed(k, f, P[2]))
        # hidden from both: from one of the farther two, or else from what lies round about, the farther things first
        lost = ~A[1] & ~B[1]
        for C, _ in outer:
            m = lost & C[1]
            for P in (A, B):
                P[0][m], P[2][m], P[3][m] = C[0][m], C[2][m], C[3][m]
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
        pa, pb = (p * soft(cv2.erode(P[1].astype(np.float32), box(3)), 1.0) * P[3] + 1e-4 for p, P in ((wa, A), (wb, B)))
        out, tot = ia * pa[..., None] + ib * pb[..., None], pa + pb
        lo, hi = cv2.erode(np.minimum(ia, ib), box(3)), cv2.dilate(np.maximum(ia, ib), box(3))
        quiet = 1 - smooth(dif, 0.03, 0.1)
        for C, p in outer:                                # the two farther ones only calm the noise, and may not bring anything of their own
            p = p * cv2.erode(C[1].astype(np.float32), box(3)) * quiet * C[3]
            out += np.clip(C[0], lo, hi) * p[..., None]
            tot += p
        im = out / tot[..., None]
        near = np.where(A[1] | B[1], np.maximum(A[2] * A[1], B[2] * B[1]), 0).astype(np.float32)
        men = None
        if self.walks is not None:
            # (halfway between two key frames both have the same say; on one of them, it alone)
            men = self.walkers(a, b, 1 - t * t * (3 - 2 * t), t * t * (3 - 2 * t), f)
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
        a, b, (u, v) = camera(self.cams[f], W), camera(self.cams[g], W), grid(W, H)

        def way(w):
            x, y, s = project_all(a, b, w)
            return np.stack([x - u, y - v], -1) * ((g - f) * self.shutter) * (s > 0.02)[..., None]
        m = way(near)
        far = np.percentile(np.hypot(m[..., 0], m[..., 1]), 99.5)
        if far > 1:                                       # what is near sweeps over the edge of what is behind it
            m = way(cv2.dilate(near, box(2 * int(min(far / 2, 12)) + 1)))
        if men is not None:
            m += (men[0] * self.shutter - m) * np.clip(men[1], 0, 1)[..., None]
        size = np.hypot(m[..., 0], m[..., 1])
        m *= np.minimum(1, 0.06 * W / np.maximum(size, 1e-6))[..., None]
        n = int(np.clip(np.ceil(min(float(size.max()), 0.06 * W) / 1.5), 1, 32))
        if n < 2:
            return im
        lin, out = im.astype(np.float32) ** 2, 0
        for t in (np.arange(n) + 0.5) / n - 0.5:
            x, y = (u + t * m[..., 0]).astype(np.float32), (v + t * m[..., 1]).astype(np.float32)
            out = out + cv2.remap(lin, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = smooth(size, 0.4, 1.2)[..., None]             # (below a pixel there is nothing to smear, only sharpness to lose)
        return np.sqrt(np.clip(lin + (out / n - lin) * k, 0, 1))


def order(w):
    """The order from far to near, to a fiftieth of a per cent of the distance (whole numbers of 16 bits are sorted ten times faster)."""
    q = np.log2(np.maximum(w, 2.0 ** -20), dtype=np.float32)
    q -= q.min()
    return np.argsort((q * (65535.0 / max(float(q.max()), 1e-6))).astype(np.uint16), kind='stable')


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def work(job):
    src, dst, name, first, frames, keyed, cams, shutter = job
    shot, n = Between(src, name, first, keyed, cams, shutter), 0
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
        if len(keyed) < 2:
            print(s['name'], 'has', len(keyed), 'key frames: left out')
            continue
        fs = [f for f in span if keyed[0] <= f <= keyed[-1] and lo <= f <= hi]
        if len(fs) < s['n'] and not a.frames:
            print(s['name'], f'covered from {keyed[0]} to {keyed[-1]} of {span[0]}-{span[-1]}')
        jobs.append((s, [(a.keys, a.out, s['name'], s['first'], fs[k:k + 32], keyed, cams, a.shutter) for k in range(0, len(fs), 32)]))
    meta.update(step=1, keys=0)
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    t0, n = time.time(), 0
    total = sum(len(j[4]) for _, js in jobs for j in js)
    with Pool(a.jobs) as pool:
        for s, js in ([(s, js) for s, js in jobs] if a.pack else [(None, [j for _, js in jobs for j in js])]):
            for k in pool.imap_unordered(work, js):
                n += k
                print(f'[between] {n} of {total} frames, {time.time() - t0:.0f}s', flush=True)
            if s:
                pack(a.out, s, meta['fps'])


if __name__ == '__main__':
    sys.exit(main())
