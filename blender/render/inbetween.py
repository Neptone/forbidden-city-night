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
carried there by themselves and laid over the rest again, behind whatever stands before them.  So are the people near the camera
who only stand there, sway a little and look about them.  The flames in the braziers are missing from the key frames; they are
drawn here (fires.py), new for every frame.  Last, everything is blurred along its way across the picture for as long as the
shutter of a film camera is open: half of the time.

Where people walk near the camera, render_film.py --men has rendered the part of the picture round them more often than the whole
of it.  They, and the lamplight that goes with them, are then taken from the nearest two of these, and all the rest as before.

Needs numpy, OpenCV and Numba (pip install opencv-python-headless numba).  Reads what render_film.py --keys has written: f_####.png,
z_####.exr (depth), i_####, a_####, r_####.exr (the walkers), walk_S##.npz (they and the fires), shots.json and camera.json; writes f_####.png for every
frame (--pack: one all but lossless video for every shot instead, which takes a tenth of the room), and a shots.json for
render/assemble.py.  --jobs frames are made at a time, from the same key frames; at 3840x2160 four of them take some 7 GB.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import warp
from fires import Fires
from keyframes import VEIL, camera, filler, near_people, nearness, part, project, read_exr

SHARP = 0.92                        # sharpness of every frame, of that of a key frame
cv2.setNumThreads(1)
square = lambda n: np.ones((n, n), np.uint8)
soft = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)


def inside(W, H, b, g):
    """1 in the part b = (x0, y0, x1, y1) of a picture, falling to 0 within g pixels of its sides; not of those that are the picture's own."""
    u, v = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
    x, y = np.full(W, g, np.float32), np.full(H, g, np.float32)
    for d, k, n, lo, hi in ((u, x, W, b[0], b[2]), (v, y, H, b[1], b[3])):
        if lo > 0:
            np.minimum(k, d - lo, out=k)
        if hi < n:
            np.minimum(k, hi - 1 - d, out=k)
    return smooth(np.minimum(x[None, :], y[:, None]) / np.float32(g), 0.0, 1.0)


class Corners:
    """The compositor's vignette (fc/env.py).  It belongs to the picture's frame and not to the things in it: carried over with them
    it leaves the outline of every key frame in the frames between.  So it is taken off the key frames, and laid over each finished
    frame: exactly, on the light behind the view transform (Khronos PBR Neutral, sRGB)."""

    def __init__(self, W, H):
        here = os.path.dirname(os.path.abspath(__file__))
        m = re.search(r'vignette=([0-9.]+)', open(os.path.join(here, '..', 'fc', 'look.py'), encoding='utf-8').read())
        w = min(W, 1280)                                     # (it is so soft that a small one, enlarged, is the same)
        h = max(int(round(H * w / W)), 1)
        u, v = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / w - 0.5, ((np.arange(h, dtype=np.float32) + 0.5) / h - 0.5) * H / W)
        k = cv2.GaussianBlur((np.hypot(u, v) < 0.46).astype(np.float32), (0, 0), 220 / 3 * w / 1280, borderType=cv2.BORDER_REPLICATE)
        self.k = cv2.resize(1 - np.float32(m.group(1)) * (1 - k), (W, H), interpolation=cv2.INTER_CUBIC)

    def off(self, im):
        warp.shade(im, 1 / self.k, np.float32(0.9995), warp.LINEAR, warp.SRGB)
        return im

    def on(self, im):
        warp.shade(im, self.k, np.float32(0.9995), warp.LINEAR, warp.SRGB)
        return im


CORNERS = {}


def corners(im):
    H, W = im.shape[:2]
    if (W, H) not in CORNERS:
        CORNERS[W, H] = Corners(W, H)
    return CORNERS[W, H]


def mend(im, known, lost):
    """The picture im, where it is `lost`, made up from what lies round about and is known, as far as `known` says: gathered in ever
    coarser pictures, and laid out again from the coarsest."""
    p = [warp.halve(im, known)]
    while min(p[-1].shape[:2]) > 8:
        p.append(cv2.pyrDown(p[-1]))
    q = p[-1][..., :3] / np.maximum(p[-1][..., 3:], 1e-6)
    for a in p[-2::-1]:
        q = cv2.pyrUp(q, dstsize=(a.shape[1], a.shape[0]))
        k = np.minimum(a[..., 3:] / 0.5, 1)                  # (where this one knows enough, it is finer)
        q = q * (1 - k) + a[..., :3] / np.maximum(a[..., 3:], 1e-6) * k
    im[lost] = np.clip(cv2.pyrUp(q, dstsize=(im.shape[1], im.shape[0]))[lost], 0, 1)


class Stride:
    """The points of one walker's mesh at rest, and how far each pose of the stride takes the points about any place."""
    CELL = 0.012

    def __init__(self, rest, pose):
        self.n = len(pose)
        q = np.floor(rest / self.CELL).astype(np.int64) + 4096
        self.keys, at = np.unique((q[:, 0] << 26) + (q[:, 1] << 13) + q[:, 2], return_inverse=True)
        n = np.bincount(at).astype(np.float32)
        mean = lambda v: np.stack([np.bincount(at, v[:, a]) for a in range(3)], -1).astype(np.float32) / n[:, None]
        self.mid = mean(rest)
        self.move = np.stack([mean(p.astype(np.float32)) for p in pose], 1) if self.n else np.zeros((len(n), 0, 3), np.float32)

    def __call__(self, r):
        """(points, poses, xyz) for points r of the mesh at rest, in tenths of a millimetre."""
        return warp.poses(r, self.keys, self.mid, self.move, self.CELL)


class Walks:
    """What render_film.py has written down about everybody who walks in a shot."""

    def __init__(self, path, first):
        d = np.load(path)
        self.fires = Fires(d['fire'], d['flames']) if 'fire' in d and len(d['fire']) else None
        self.first, self.mesh = first, d['mesh']
        self.still = d['still'] if 'still' in d else np.zeros(len(self.mesh), bool)
        self.mat, self.weight = d['mat'].astype(np.float64), d['weight'].astype(np.float64)       # (walker, frame, ...)
        self.stride = [Stride(d[f'rest{i}'], d[f'pose{i}']) for i in range(int(self.mesh.max()) + 1)] if len(self.mesh) else []


class Men:
    """Everybody who walks in one key frame, cut out of it: colour (times cover) and cover, how far each pixel is to be trusted, and
    for each of their pixels where it is, how near, who it shows and which point of him.  All pictures given are the part of the key
    frame that they are in; it begins at (x0, y0).  frame: how far each pixel is to be trusted for being so near the edge of the picture."""

    def __init__(self, im, back, w, who, a, rest, walks, x0, y0, frame):
        a = np.clip(a, 0, 1)
        pic = np.dstack([np.clip(im - (1 - a[..., None]) * back, 0, None) * (a > 0)[..., None], a])
        self.pic = np.rint(np.minimum(pic, 1) * 65535).astype(np.uint16)
        rest = np.ascontiguousarray(rest[..., :3] / np.maximum(a, 1e-3)[..., None])
        idx, rim = warp.figures(who, a, rest, w)
        v, u = np.nonzero(idx >= 0)
        src = idx[v, u]
        self.x0, self.y0, self.u, self.v = x0, y0, (u + x0).astype(np.int16), (v + y0).astype(np.int16)
        self.index = np.full(idx.shape, -1, np.int32)        # which of them lies on a pixel
        self.index[v, u] = np.arange(len(u), dtype=np.int32)
        self.w, self.who, self.rest = w.ravel()[src], (who.ravel()[src] - 1).astype(np.int16), rest.reshape(-1, 3)[src]
        self.moves = np.zeros((len(src), max([s.n for s in walks.stride], default=0), 3), np.int16)
        mesh = walks.mesh[self.who]
        for i, s in enumerate(walks.stride):
            m = mesh == i
            if s.n and m.any():
                self.moves[m, :s.n] = s(self.rest[m])
        # where something before him cuts him off, his cover falls away without his ending there
        cut = np.zeros(idx.shape, bool)
        cut[v, u] = cv2.dilate(np.where(a > 0.02, np.float32(0), w), square(3))[v, u] > 1.02 * self.w
        # (and toward the frame of the picture, beyond which there is more of him, less and less, so that nobody sees where it ends)
        self.sure = np.where(cut, 0.02, np.where(rim, 0.3, 1.0)).astype(np.float32) * frame
        self.own, self.at, self.seen = None, {}, {}
        self.lock = threading.Lock()


def tidy(im, cover, top, rim):
    """The walkers' picture (colour times cover), cover and nearness, without the dots that are left where one part of somebody slides over another and
    along his outline: single pixels that the key frames do not agree on.  On those farther off only holes are closed and outlines made soft:
    there a cord is as thin as a dot.  rim: how far such places are to be trusted at worst (see Men)."""
    close = cv2.dilate(top, square(5)) > FAR
    if not close.any():
        return im, cover, top
    v, u = np.nonzero(close.any(1))[0], np.nonzero(close.any(0))[0]
    c = np.s_[max(v[0] - 4, 0):v[-1] + 5, max(u[0] - 4, 0):u[-1] + 5]
    i, a, close, big = im[c], np.ascontiguousarray(cover[c]).astype(np.float32), close[c], cv2.dilate(top[c], square(GAP)) > NEAR
    # (and what is open by no more than a few pixels, all round it nothing but him, is a gap in what the key frames show)
    calm = np.maximum(cv2.medianBlur(a, 5), cv2.morphologyEx(a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP, GAP))))
    # (what is left of it is as round as that tool: closed as well, the more the smaller it is)
    _, one, box, _ = cv2.connectedComponentsWithStats(np.uint8(calm < 0.5), connectivity=4)
    calm = np.maximum(calm, np.clip((5 - box[:, cv2.CC_STAT_AREA] / GAP ** 2) / 3, 0, 1).astype(np.float32)[one])
    calm = np.where(big, calm, cv2.morphologyEx(a, cv2.MORPH_CLOSE, square(3)))
    colour = i / np.maximum(a, 1e-3)[..., None]
    # a dot: where one looks through him, or a colour of its own beside such a jump
    middle = cv2.medianBlur(np.ascontiguousarray(np.where((a > 0.7)[..., None], colour, soft(i, GAP / 3) / np.maximum(soft(a, GAP / 3), 1e-3)[..., None])).astype(np.float32), 5)
    beside = cv2.erode(rim[c].astype(np.float32), square(5)) < 0.5
    odd = close & ((np.abs(a - calm) > 0.15) | (big & beside & (np.abs(colour - middle).max(2) > 0.03)))
    odd = np.where(big, soft(cv2.dilate(odd.astype(np.float32), square(3)), 0.7), odd)
    a2 = a + (calm - a) * odd
    colour += (middle - colour) * odd[..., None]
    i2 = colour * a2[..., None]
    # and his outline as soft as a lens draws it, not a staircase
    edge = close & (cv2.dilate(a2, square(3)) - cv2.erode(a2, square(3)) > 0.3)
    edge = soft(edge.astype(np.float32), 0.8)
    edge *= np.where(big, np.float32(1), np.float32(0.55))
    a3, i3 = soft(a2, 0.9), soft(i2, 0.9)
    im, cover = im.astype(np.float32), cover.astype(np.float32)
    im[c], cover[c] = i2 + (i3 - i2) * edge[..., None], a2 + (a3 - a2) * edge
    # (what he covers now and did not before is as near as he is round about)
    top = np.where((top <= 0) & (cover > 0.004), cv2.dilate(top, square(GAP)), top)
    return im, cover, top


# People as one key frame shows them, carried to another moment, in one part of the picture: colour (times cover), cover, how far each pixel
# is to be trusted, nearness; which of the other key frames see this too (bits); how far it moves in a frame; and whether it lies in the
# part of the key frame that was rendered more often
Layer = namedtuple('Layer', 'im cover sure near see way own')


class Key:
    """A rendered frame: its picture without the people walking there, how near each pixel is (1 / depth, 0 for the sky), its camera;
    and those people by themselves.  box: the part of it round those who are near, if that is rendered more often than the whole.
    fill: this is only a patch for a place that no key frame shows, and nothing is kept of it but that place."""

    def __init__(self, folder, f, cam, walks, box=None, fill=False):
        im = cv2.imread(os.path.join(folder, f'f_{f:04d}.png'), cv2.IMREAD_UNCHANGED)
        im = np.multiply(im[:, :, :3], np.float32(1 / 65535 if im.dtype == np.uint16 else 1 / 255), dtype=np.float32)
        im = corners(im).off(im)
        self.f, self.cam = f, cam
        self.edge = warp.edges(im, im, np.float32(0))
        self.all = w = nearness(folder, f)
        H, W = w.shape
        self.own = inside(W, H, box, 0.04 * W) if box else None
        u, v = (np.minimum(np.arange(k, dtype=np.float32), np.arange(k, dtype=np.float32)[::-1]) for k in (W, H))
        frame = 0.02 + 0.98 * smooth(np.minimum(u[None, :], v[:, None]) / np.float32(0.06 * W), 0.0, 1.0)
        there = w < 999                                     # (what was rendered)
        self.free, self.men = there, None
        w = np.where(there, w, np.float32(0))
        if walks is not None:
            a, rest, who = (read_exr(os.path.join(folder, f'{c}_{f:04d}.exr')) for c in 'ari')
            who = np.rint(who).astype(np.int32)
            who[who > VEIL - 100] = 0
            on = (a > 0.01) | (who > 0)
            if on.any():
                # beside those who walk one pixel more is left out: the denoiser smears them as far as that.  (The shade at the feet of
                # those who only stand there belongs to them wherever they are seen)
                go = on & ~np.append(False, walks.still)[np.rint(cv2.dilate(who.astype(np.float32), square(3))).astype(np.int32)]
                self.free = there & ~on & (cv2.dilate(go.astype(np.uint8), square(3)) == 0)
                w = np.where(self.free, w, np.float32(0))
            if on.any() and not fill:
                back = im.copy()
                mend(back, self.free.astype(np.float32), ~self.free & there)
                y, x = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
                x0, y0 = max(x[0] - 3, 0), max(y[0] - 3, 0)
                c = np.s_[y0:y[-1] + 4, x0:x[-1] + 4]
                self.men = Men(im[c], back[c], self.all[c], who[c], a[c], rest[c], walks, x0, y0, frame[c])
                if self.own is not None:
                    self.men.own = self.own[c]
                im = back
        self.im = np.rint(im * 65535).astype(np.uint16)
        # a pixel on an edge is a mixture; let it go with the nearer of the things in it
        n = cv2.dilate(w, square(3))
        edge = n > 1.04 * w
        # and on either side of the edge its colour is not to be relied on: once the things have moved apart, a bit of the one would
        # be seen lying on the other
        self.sure = 1 - (edge | (w > 1.04 * cv2.erode(w, square(3)))).astype(np.float32)
        # (toward its own frame it is trusted less and less, so that nobody sees where it ends)
        self.sure *= frame
        self.w = np.where(edge & there, n, w)
        self.size, self.cut = (H, W), None
        if fill:
            self.cut, self.all = np.s_[box[1]:box[3], box[0]:box[2]], None
            self.im, self.w, self.free, self.sure, self.own = (a[self.cut].copy() for a in (self.im, self.w, self.free, self.sure, self.own))
            self.look = self.w
        else:
            self.look = self.w if there.all() else np.where(there, self.w, np.float32(1e6))      # (where nothing was rendered it cannot say)

    def whole(self, a, beyond=0):
        """Its array a in the place it has in the whole picture."""
        if self.cut is None or a is None:
            return a
        out = np.full(self.size + a.shape[2:], beyond, a.dtype) if beyond else np.zeros(self.size + a.shape[2:], a.dtype)
        out[self.cut] = a
        return out


class Between:
    """One shot, ready to be asked for any of its frames, by several threads at a time."""

    def __init__(self, folder, name, first, n, keyed, parts, cams, shutter=0.5):
        self.folder, self.keyed, self.cams, self.have, self.shutter = folder, keyed, cams, {}, shutter
        self.fill = sorted(k for k in parts)                 # (any part that was rendered between two key frames can fill a hole between them)
        self.box = {k: part(folder, k)[0] for k in parts}
        self.only = {k for k in parts if filler(folder, k)}
        parts = [k for k in parts if k not in self.only]
        self.close = sorted(keyed + parts) if parts else []
        self.holes = {}                                      # frame: share of the picture that no key frame shows
        self.lock = threading.Lock()
        p = os.path.join(folder, f'walk_{name.split("_")[0]}.npz')
        self.walks = Walks(p, first) if os.path.exists(p) else None
        self.fires = self.walks.fires if self.walks is not None else None
        if self.walks is not None and not len(self.walks.mesh):
            self.walks = None
        # the part of every key frame that is rendered more often: of a whole one, only while it is so both before and after
        if parts and self.walks is not None:
            H, W = nearness(folder, keyed[0]).shape
            near = near_people(p, cams, first, n, W, H)
            for x, k, y in zip(keyed, keyed[1:], keyed[2:]):
                if k in near and any(x < q < k for q in parts) and any(k < q < y for q in parts):
                    self.box[k] = near[k]

    def key(self, k):
        with self.lock:
            q = self.have.get(k)
            if q is None:
                q = self.have[k] = [threading.Lock(), None]
        with q[0]:                                          # (whoever comes first loads it, the others wait)
            if q[1] is None:
                q[1] = Key(self.folder, k, self.cams[k], self.walks, self.box.get(k), k in self.only)
        return q[1]

    def needs(self, f):
        """The key frames that frame f is made from."""
        out = set()
        for ks in (self.keyed, self.close):
            i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
            out.update(ks[max(i - 1, 0):i + 3])
        a, b = max((k for k in self.keyed if k <= f), default=f), min((k for k in self.keyed if k > f), default=f)
        out.update(k for k in self.fill if a < k < b)
        return out

    def forget(self, fs):
        """Let go of what none of the frames fs needs."""
        keep = set().union(*(self.needs(f) for f in fs))
        with self.lock:
            for k in [k for k in self.have if k not in keep]:
                del self.have[k]
            for q in self.have.values():
                if q[1] is not None and q[1].men is not None:
                    for f in [f for f in list(q[1].men.at) if f < min(fs) - 1 and f not in keep]:
                        q[1].men.at.pop(f, None)

    def carry(self, k, f, close=False):
        """Key frame k, but for the people, as it would look at frame f: picture, nearness (-1 where it knows nothing), how far each pixel is
        to be trusted; with close=True only the part of it that is rendered more often counts, and how far a pixel lies in it is the fourth."""
        key = self.key(k)
        H, W = key.size
        a, b = camera(key.cam, W), camera(self.cams[f], W)
        near = warp.splat(key.whole(key.w), key.whole(key.free), *warp.pose(a, b))
        if close and key.own is None:                        # (none of it counts)
            near[:] = -1
        im, sure, own = warp.fetch(key.whole(key.im), key.whole(key.sure), key.whole(key.own) if close else None, near, *warp.pose(b, a))
        return im, near, sure, own if own.shape == near.shape else np.zeros(near.shape if close else (1, 1), np.float32)

    def helps(self, k, f, lost):
        """Does the part of key frame k that was rendered reach, at frame f, a place that is still lost?"""
        key, (x0, y0, x1, y1) = self.key(k), self.box[k]
        H, W = key.size
        v, u = np.mgrid[y0:y1:8, x0:x1:8].astype(np.float32)
        w = key.whole(key.w)[y0:y1:8, x0:x1:8]
        x, y, s = project(camera(key.cam, W), camera(self.cams[f], W), u, v, w, None, W, H)
        ok = (s > 0.02) & (x > -16) & (x < W + 16) & (y > -16) & (y < H + 16)
        if not ok.any():
            return False
        x, y = x[ok], y[ok]
        return bool(lost[max(int(y.min()) - 16, 0):max(int(y.max()) + 17, 0), max(int(x.min()) - 16, 0):max(int(x.max()) + 17, 0)].any())

    def goes(self, k, f):
        """Where the pixels of the walkers of key frame k are seen at frame f: (x, y, nearness)."""
        key, men, W = self.key(k), self.key(k).men, self.key(k).w.shape[1]
        with men.lock:
            if f not in men.at:
                a, b, d = camera(key.cam, W), camera(self.cams[f], W), self.walks
                i, j = k - d.first, f - d.first
                men.at[f] = warp.goes(men.u, men.v, men.w, men.who, men.rest, men.moves, d.weight[:, i], d.mat[:, i], d.weight[:, j], d.mat[:, j], b[0].T.copy(), *warp.pose(a, b), *key.w.shape[::-1])
            return men.at[f]

    def shown(self, k, other):
        """Which of the walkers' pixels in key frame k can be seen in the other key frame too."""
        o, men = self.key(other), self.key(k).men
        x, y, w = self.goes(k, other)
        with men.lock:
            if other not in men.seen:
                f, d, t = camera(o.cam, o.all.shape[1])[2], o.men, self.walks
                size = np.linalg.norm(t.mat[:, other - t.first, :, :3], axis=1)
                men.seen[other] = warp.shown(x, y, w, men.who, men.rest, size, f, o.all, *((d.index, d.x0, d.y0, d.who, d.rest) if d else (NOBODY, 0, 0, men.who, men.rest)))
            return men.seen[other]

    def people(self, k, bit, f, b):
        """The walkers of key frame k as they are at frame f, in the part b of the picture, a Layer.  bit: {other key frame: its bit}."""
        men = self.key(k).men
        g = f + 1 if f < self.keyed[-1] else f - 1
        see = np.zeros(len(men.u), np.uint8)
        for o, i in bit.items():
            if o != k:
                see |= self.shown(k, o) << np.uint8(i)
        near, mx, my, see, way = warp.lay(*self.goes(k, f), men.u, men.v, see, *self.goes(k, g)[:2], np.float32(g - f), b, men.x0, men.y0)
        p = cv2.remap(men.pic, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * np.float32(1 / 65535)
        sure = cv2.remap(men.sure, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        own = None if men.own is None else cv2.remap(men.own, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        near[p[..., 3] < 0.02] = 0
        return Layer(p[..., :3], p[..., 3], sure, near, see, way, own)

    def walkers(self, ks, f, least=1e-5):
        """Everybody who walks, at frame f: (colour times cover, cover, nearness, motion, the part of the picture that these are) or None.
        ks: {key frame: (its weight, its weight in the part of it that is rendered more often, how far each pixel of frame f lies there)}."""
        P = [k for k in ks if self.key(k).men is not None and len(self.key(k).men.u)]
        if not P:
            return None
        H, W = self.key(P[0]).w.shape
        b = np.array([warp.extent(*self.goes(k, f), W, H) for k in P])
        b = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
        if not len(b):
            return None
        b = (*(int(v) for v in b[:, :2].min(0)), *(int(v) for v in b[:, 2:].max(0)))
        at, bit = np.s_[b[1]:b[3], b[0]:b[2]], {k: i for i, k in enumerate(ks)}
        P = {k: self.people(k, bit, f, b) for k in P}
        top = np.maximum.reduce([p.near for p in P.values()])
        mine = {k: (p.near > 0) & (before(p.near, 0.05, 4 / camera(self.cams[f], W)[2]) >= top) for k, p in P.items()}
        im, cover, tot, way, have = 0, 0, 0, None, False
        im2, cover2, tot2 = 0, 0, np.float32(1e-9)           # (those who stand behind the nearest)
        full = np.maximum.reduce([np.where(mine[k], p.cover, np.float32(0)) for k, p in P.items()])
        for k, (w, wc, own) in ks.items():
            p = P.get(k)
            on = p.near > 0 if p else np.zeros(top.shape, bool)
            g = np.where(on, p.sure, np.float32(1)) if p else np.float32(1)
            if wc > 0 and own is not None:
                w = w + wc * (np.where(on, p.own, own[at]) if p and p.own is not None else own[at])
            g = g * w
            # where another has somebody and this one nobody, or somebody farther off: does it know better, or could it not see him?
            # (it knows better only if all who have him say that it could, there and right beside it; and then it has half a voice)
            lost = (top > 0) & ~mine[k] if p else top > 0
            seen = np.ones(top.shape, np.uint8) if any(o != k for o in P) else np.zeros(top.shape, np.uint8)
            for o in P:
                if o != k:
                    seen &= np.where(mine[o], P[o].see >> np.uint8(bit[k]) & 1, np.uint8(1))
            g = (g * np.where(lost, np.float32(0.5) * cv2.erode(seen, square(3)), np.float32(1)) + least).astype(np.float32)
            if p:
                h = np.where(on & ~mine[k], g, np.float32(0))
                im2, cover2, tot2 = im2 + p.im * h[..., None], cover2 + p.cover * h, tot2 + h
                # (the soft rim that he has in one of them says nothing where another shows him whole: it drew a dotted line inside his outline)
                g = g * np.where(mine[k], ((p.cover + np.float32(0.02)) / (full + np.float32(0.02))) ** 4, np.float32(1))
                im, cover = im + p.im * g[..., None], cover + p.cover * g
            tot = tot + g
        for k in sorted(P, key=lambda k: -sum(ks[k][:2])):
            on = P[k].near > 0
            way = P[k].way if way is None else np.where((on & ~have)[..., None], P[k].way, way)
            have = on | have
        # (and through his soft rim one sees who stands behind him, not the snow behind them both)
        im, cover = im / tot[..., None], cover / tot
        im, cover = im + (1 - cover[..., None]) * im2 / tot2[..., None], cover + (1 - cover) * cover2 / tot2
        rim = np.minimum.reduce([np.where(p.near > 0, p.sure, np.float32(1)) for p in P.values()])
        return *tidy(im, cover, top, rim), way, at

    def ground(self, ks, f, close=False):
        """The scene without the people at frame f, from the key frames of the list ks before and after it: (picture, nearness, what neither
        of them shows, and how near it must be at least, as in warp.splat; with close=True, how far the picture is to be taken from here,
        only the part of them being used that is rendered more often)."""
        i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
        a, b = ks[i], ks[i + 1]
        t = (f - a) / (b - a)
        # weights of a cubic B-spline: they add up to one, change smoothly, and let about the same amount of noise through at every moment
        wa, wb = (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6
        A, B = self.carry(a, f, close), self.carry(b, f, close)
        beyond = [(j, p) for j, p in ((i - 1, (1 - t) ** 3 / 6 - 0.008), (i + 2, t ** 3 / 6 - 0.008)) if 0 <= j < len(ks)]
        outer = [(self.carry(ks[j], f, close), p) for j, p in beyond if p > 0]
        H, W = A[1].shape
        # where the two show different things in one place, the nearer is right if the other key frame could not see it (it lay outside
        # the picture, or behind something)
        for P, Q, k in ((A, B, b), (B, A, a)):
            warp.settle(P[1], Q[1], self.key(k).look, *warp.pose(camera(self.cams[f], W), camera(self.key(k).cam, W)))
        # hidden from both: from one of the farther two, or else from what lies round about, the farther things first
        def lend(C, k):
            for P in (A, B):
                warp.settle(P[1], C[1], self.key(k).look, *warp.pose(camera(self.cams[f], W), camera(self.key(k).cam, W)))
            warp.borrow(*A[:3], *B[:3], *C[:3])

        for (C, _), k in zip(outer, [ks[j] for j, p in beyond if p > 0]):
            lend(C, k)
        if not close:                                        # (from both of them, however little they have to say about the rest)
            for j, p in beyond:
                if p <= 0 and np.count_nonzero((A[1] < 0) & (B[1] < 0)) > 1e-4 * H * W:
                    lend(self.carry(ks[j], f), ks[j])
        lost = None if close else (A[1] < 0) & (B[1] < 0)
        hide = None if close else np.where(lost, np.minimum(A[1], B[1]), np.float32(-1))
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
            if lost.any():
                mend(im, np.where(lost, np.float32(0), 1 / (near / max(float(near.max()), 1e-6) + np.float32(0.02)) ** 2), lost)
            return im, near, lost, hide
        # (how deep a pixel lies in that part, by those of the two that show it: what only one of them has seen is as good as the rest)
        s = t * t * (3 - 2 * t)
        sa, sb = np.float32(1.001 - s) * (A[1] >= 0), np.float32(0.001 + s) * (B[1] >= 0)
        deep = (sa * A[3] + sb * B[3]) / np.maximum(sa + sb, np.float32(1e-6))
        return im, near, deep * soft(cv2.erode(ka | kb, square(3)), 1.0), A[3], B[3]

    def frame(self, f):
        ks, cs = self.keyed, self.close
        i = max([j for j in range(len(ks) - 1) if ks[j] <= f], default=0)
        j = max([j for j in range(len(cs) - 1) if cs[j] <= f], default=0)
        a, b = ks[i], ks[i + 1]
        t = (f - a) / (b - a)
        im, near, lost, hide = self.ground(ks, f)
        # (halfway between two key frames both have the same say; on one of them, it alone)
        s = t * t * (3 - 2 * t)
        men, who, least = None, {a: (1 - s, 0, None), b: (s, 0, None)}, 1e-5
        if cs and cs[j + 1] - cs[j] < b - a:
            p, q = cs[j], cs[j + 1]
            im2, _, m, op, oq = self.ground(cs, f, True)
            im2 -= im
            im2 *= m[..., None]
            im += im2
            # (what none of them has seen is made up from what lies round about now, by the light of now)
            lost &= m < 0.5
            if lost.any():
                mend(im, np.where(lost, np.float32(0), 1 / (near / max(float(near.max()), 1e-6) + np.float32(0.02)) ** 2), lost)
            del im2, m
            s2 = (f - p) / (q - p)
            s2, few = s2 * s2 * (3 - 2 * s2), 1e-3
            who = {k: (few * w, 0, None) for k, (w, _, _) in who.items()}
            for k, w, own in ((p, 1 - s2, op), (q, s2, oq)):
                who[k] = (who.get(k, (0, 0, None))[0], w, own)
            least *= few
        # what the key frames do not show, from the nearest of the patches that were rendered for it (and only there: elsewhere two pictures are calmer than one)
        more, thick = False, square(max(3, near.shape[1] // 640))
        for h in sorted((h for h in self.fill if a < h < b), key=lambda h: abs(h - f)):
            left = cv2.erode(lost.astype(np.uint8), thick)
            if not left.any():
                break
            if not self.helps(h, f, left):
                continue
            im3, near3, _, own = self.carry(h, f, True)
            key, W = self.key(h), near.shape[1]
            warp.settle(hide, near3, key.whole(key.look, 1e6), *warp.pose(camera(self.cams[f], W), camera(key.cam, W)))
            there = (near3 >= 0) & (own > 0.002)             # (at its very edge the patch is mixed with the nothing beyond)
            got = lost & there
            if got.any():
                near[got] = near3[got]
                rim = np.maximum(soft(np.float32(cv2.dilate(got.astype(np.uint8), square(5))), 1.2) * there, got)[..., None]
                im3 -= im
                im3 *= rim
                im += im3
                lost &= ~got
                more = True
            del im3, near3
        if more and lost.any():
            mend(im, np.where(lost, np.float32(0), 1 / (near / max(float(near.max()), 1e-6) + np.float32(0.02)) ** 2), lost)
        if self.walks is not None:
            men = self.walkers(who, f, least)
            if men:
                at = men[4]
                see = soft(near[at] < 1.02 * men[2], 0.5)[..., None]
                cover = men[1][..., None] * see
                im[at] = im[at] * (1 - cover) + men[0] * see
                lost[at] &= cover[..., 0] < 0.5
                front = near
                if self.fires is not None:
                    front = near.copy()
                    front[at] = np.where(cover[..., 0] > 0.5, np.maximum(men[2], near[at]), near[at])
                men = (men[3], cover, at, men[2])
        k = max(3, near.shape[1] // 160)
        self.holes[f] = float(cv2.erode(lost.astype(np.uint8), np.ones((k, k), np.uint8)).mean()) if lost.any() else 0.0
        # carrying a picture over by fractions of a pixel softens it, and only the key frames themselves would be crisp: a pulse, three
        # times a second.  So every frame is brought to the same share of the sharpness that the key frames have
        goal = SHARP * ((1 - t) * self.key(a).edge + t * self.key(b).edge)
        fine, k, e = im - soft(im, 0.8), 0.0, warp.edges(im, im, np.float32(0))
        e1 = warp.edges(im, fine, np.float32(0.5))
        if e1 > 1.01 * e:
            k = np.clip(0.5 * (goal - e) / (e1 - e), -0.9, 1.2)
        fine *= np.float32(k)
        im = np.clip(np.add(im, fine, out=im), 0, 1, out=im)
        if self.fires is not None:
            fire = self.fires(im, front if men is not None else near, self.cams[f], f)
            near = np.maximum(near, fire)                    # (what the flames cover moves with them)
        im = self.blur(im, f, near, men) if self.shutter else im
        im = corners(im).on(im)
        return np.clip(im, 0, 1, out=im)

    def blur(self, im, f, near, men):
        """The picture as the open shutter smears it."""
        H, W = near.shape
        g = f + 1 if f < self.keyed[-1] else f - 1
        M = warp.pose(camera(self.cams[f], W), camera(self.cams[g], W))
        k = np.float32((g - f) * self.shutter)
        m, most, on = warp.way(near, *M, k), np.float32(0.06 * W), None
        if men is not None:
            way, cover, at, top = men
            on = cover[..., 0] > 0.5
            m[at] += (way * np.float32(self.shutter) - m[at]) * np.clip(cover, 0, 1)
        # what is near sweeps over the edge of what is behind it: how far from its own edge at most
        r = int(min(float(np.hypot(m[::3, ::3, 0], m[::3, ::3, 1]).max()), most) / 2) + 1
        d = warp.way(cv2.dilate(near, square(2 * r + 1)), *M, k)
        if on is not None and on.any():
            near = near.copy()
            near[at] = np.where(on, np.maximum(top, near[at]), near[at])
            y0, x0 = max(at[0].start - r, 0), max(at[1].start - r, 0)
            box = np.s_[y0:at[0].stop + r, x0:at[1].stop + r]
            some = np.zeros(near[box].shape, bool)
            some[at[0].start - y0:at[0].stop - y0, at[1].start - x0:at[1].stop - x0] = on
            # (each goes his own way: round about him, that of the nearest pixel of anybody)
            off, whose = cv2.distanceTransformWithLabels(np.uint8(~some), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            goes = np.zeros((int(whose.max()) + 1, 2), np.float32)
            goes[whose[some]] = m[box][some]
            d[box] = np.where((off <= r)[..., None], goes[whose], d[box])
        return warp.smear(im, m, d, near, most)


NEAR, FAR = 1 / 14, 1 / 50   # (one over metres) who is nearer than this is large enough for all that tidy() does; for some of it
GAP = 11                 # pixels
NOBODY = np.full((1, 1), -1, np.int32)
HOLE = 0.00015          # (as in render_film.py)


def before(w, metres, share):
    """The nearness of what stands so much (metres, and a share of the distance) before things of nearness w."""
    return w / np.maximum(1 - np.float32(metres) * w - np.float32(share), np.float32(0.5))


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


class Pictures:
    """Where finished frames go: one picture each."""

    def __init__(self, folder):
        self.folder = folder

    def has(self, f):
        return os.path.exists(os.path.join(self.folder, f'f_{f:04d}.png'))

    def put(self, f, im):
        # (sixteen bits, so that the film grain added later has smooth night skies to lie on)
        p = os.path.join(self.folder, f'f_{f:04d}.png')
        cv2.imwrite(p[:-4] + '.part.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        os.replace(p[:-4] + '.part.png', p)

    def end(self):
        pass


class Video:
    """Or a shot as one all but lossless video, <shot>.mkv (as pictures, a shot at 4K takes some 25 GB).  render/assemble.py takes either.
    It is made in pieces, from one key frame to the next, that are laid by in the folder <shot>.pieces under a name that says what they were
    made from.  So after a break, or when a key frame has been added, only those are made that are missing.  keep: leave them there."""

    def __init__(self, folder, s, fps, W, H, shot, keep=False):
        self.out, self.said, self.keep, self.to = os.path.join(folder, s['name'] + '.mkv'), s['n'], keep, None
        self.dir = self.out[:-4] + '.pieces'
        os.makedirs(self.dir, exist_ok=True)
        self.cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr48le', '-s', f'{W}x{H}', '-framerate', str(fps), '-i', '-',
                    '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '5', '-bf', '0',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
        self.at, self.pieces = {}, []                       # frame -> (its piece, the last frame of that)
        for a, b in zip(shot.keyed, shot.keyed[1:]):
            fs = range(a, b + (b == shot.keyed[-1]))
            made = sorted(set().union(*(shot.needs(f) for f in fs)))
            made = [(k, os.path.getmtime(os.path.join(shot.folder, f'f_{k:04d}.png')), [int(v) for v in shot.box.get(k) or ()]) for k in made]
            p = os.path.join(self.dir, f'{a:04d}_{fs[-1]:04d}_{hashlib.md5(repr((made, shot.shutter, W, H)).encode()).hexdigest()[:12]}.mkv')
            self.pieces.append(p)
            self.at.update({f: (p, fs[-1]) for f in fs})

    def has(self, f):
        return os.path.exists(self.at[f][0])

    def put(self, f, im):
        p, last = self.at[f]
        if self.to is None:
            self.to = subprocess.Popen(self.cmd + [p[:-4] + '.part.mkv'], stdin=subprocess.PIPE)
        self.to.stdin.write(memoryview(im).cast('B'))
        if f == last:
            self.to.stdin.close()
            if self.to.wait():
                raise SystemExit(f'{p}: ffmpeg has failed')
            os.replace(p[:-4] + '.part.mkv', p)
            self.to = None

    def end(self):
        part = self.out[:-4] + '.part.mkv'
        with open(os.path.join(self.dir, 'list.txt'), 'w') as fh:
            fh.writelines(f"file '{os.path.basename(p)}'\n" for p in self.pieces)
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(self.dir, 'list.txt'), '-c', 'copy', part], check=True)
        n = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', part],
                           capture_output=True, text=True, check=True).stdout.strip(' ,\n')
        if int(n) != self.said:
            raise SystemExit(f'{self.out}: {n} frames in the video, {self.said} wanted')
        os.replace(part, self.out)
        if not self.keep:
            shutil.rmtree(self.dir)
        print(f"[between] {self.out}: {os.path.getsize(self.out) / 1e6:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('keys')
    ap.add_argument('out')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--shots', default='')
    ap.add_argument('--frames', default='')
    ap.add_argument('--shutter', type=float, default=0.5, help='part of the time between two frames that the shutter is open (0: no blur)')
    ap.add_argument('--pack', action='store_true', help='make each shot one all but lossless video instead of pictures')
    ap.add_argument('--keep-pieces', action='store_true', help='leave the pieces of that video, for when key frames are added')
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
        whole = len(fs) == s['n']
        if not whole and not a.frames:
            print(s['name'], f'covered from {keyed[0]} to {keyed[-1]} of {span[0]}-{span[-1]}' + (': no video of it' if a.pack else ''))
        jobs.append((s, fs, keyed, parts, a.pack and whole))
    meta.update(step=1, keys=0)
    with open(os.path.join(a.out, 'shots.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    t0, n, total = time.time(), 0, sum(len(j[1]) for j in jobs)
    with ThreadPoolExecutor(a.jobs) as pool:
        for s, fs, keyed, parts, video in jobs:
            shot = Between(a.keys, s['name'], s['first'], s['n'], keyed, parts, cams, a.shutter)
            H, W = nearness(a.keys, keyed[0]).shape
            to = Video(a.out, s, meta['fps'], W, H, shot, a.keep_pieces) if video else Pictures(a.out)
            fs, busy = deque(f for f in fs if not to.has(f)), deque()
            made = lambda f: np.rint(shot.frame(f) * 65535).astype(np.uint16)
            while fs or busy:
                while fs and len(busy) <= a.jobs:            # (one more than are being made, so that nobody waits)
                    f = fs.popleft()
                    busy.append((f, pool.submit(made, f)))
                shot.forget([f for f, _ in busy])
                f, r = busy.popleft()
                to.put(f, r.result())
                n += 1
                if n % 32 == 0 or not (fs or busy):
                    print(f'[between] {n} of {total} frames, {time.time() - t0:.0f}s', flush=True)
            to.end()
            # (what no key frame shows is only smeared over from round about: such a place, where it is wider than a sliver, needs a key frame of its own)
            bad = {f: round(v, 5) for f, v in sorted(shot.holes.items()) if v > HOLE}
            with open(os.path.join(a.out, s['name'] + '.lost.json'), 'w') as fh:
                json.dump(bad, fh)
            print(f"[between] {s['name']}: " + (f"{len(bad)} frames from {min(bad)} to {max(bad)} with places that no key frame shows, up to "
                                                f"{100 * max(bad.values()):.2f} % of the picture" if bad else 'no place that no key frame shows'), flush=True)


if __name__ == '__main__':
    sys.exit(main())
