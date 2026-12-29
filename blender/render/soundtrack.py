"""The sound of the tour, all of it synthesised; no recordings are used.

  python render/soundtrack.py render/soundtrack.wav [--no-music] [--stems DIR] [--loudness -19]       (a minute or two, 1.5 GB of memory)

What is heard belongs to the place and the hour (fc/shots.py): the wind, more of it high up than in the courts; the great
bell; crackers going off over the city early in the evening; boots in fresh snow; the voices of the court round the lantern
mountain and the fires that keep it warm; the watches of the night told on a far drum - three strokes at eleven, five at
three - and the watch itself, with its wooden clapper and the copper hand bells the memoir gives it (「每更官軍提銅鈴巡之」).
Over it a sparse piece written for the film, for 琴 (the seven-stringed zither) and 簫 (the end-blown flute), in the mode D F G A C.
"""
import argparse
import os
import wave

import numpy as np

SR = 48000
DUR = [16, 14, 16, 18, 16, 18, 16, 16, 16, 14, 20]            # seconds of each shot (fc/shots.py)
AT = np.r_[0.0, np.cumsum(DUR)]                                # where each begins; AT[k - 1] is the start of shot k
TOTAL = float(AT[-1])
N = int(TOTAL * SR)
S = {f'S{k + 1:02d}': (float(AT[k]), float(AT[k + 1])) for k in range(len(DUR))}
T = np.arange(N) / SR


def shaped(x, H):
    """x through the magnitude response H(f)."""
    n = len(x)
    m = 1 << int(np.ceil(np.log2(n + 1)))
    return np.fft.irfft(np.fft.rfft(x, m) * H(np.fft.rfftfreq(m, 1 / SR)), m)[:n]


def band(x, lo, hi, k=2):
    def H(f):
        g = 1.0 / np.sqrt(1 + (f / hi) ** (2 * k)) if hi else 1.0
        return g * (1.0 / np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** (2 * k)) if lo else 1.0)
    return shaped(x, H)


def level(points):
    """A curve through (second, value) points for the whole film, rounded at the corners."""
    t, v = zip(*sorted(points))
    c = np.interp(np.arange(0, TOTAL, 0.05), t, v)
    w = np.hanning(17)
    return np.interp(T, np.arange(0, TOTAL, 0.05), np.convolve(np.pad(c, 8, 'edge'), w / w.sum(), 'valid'))


class Mix:
    """A stereo bus with a send to a reverberation."""

    def __init__(self):
        self.dry, self.wet = np.zeros((N, 2)), np.zeros((N, 2))

    def add(self, s, t0=0.0, gain=1.0, pan=0.5, send=0.2):
        i = int(round(t0 * SR))
        s = s[max(0, -i):max(0, N - i)]
        i = max(i, 0)
        a = np.array([np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)]) * gain
        self.dry[i:i + len(s)] += s[:, None] * a
        self.wet[i:i + len(s)] += s[:, None] * a * send

    def out(self, r, tail, dark, early=()):
        """Dry, and the sends through a room whose echo dies away in `tail` seconds and is cut above `dark` Hz."""
        n = int(tail * 1.3 * SR)
        t = np.arange(n) / SR
        m = 1 << int(np.ceil(np.log2(N + n)))
        o = self.dry.copy()
        for c in range(2):
            ir = r.normal(0, 1, n) * 10 ** (-3 * t / tail) * np.clip((t - 0.018) / 0.03, 0, 1)
            ir = band(ir, 90, dark, 1)
            ir /= np.sqrt(np.sum(ir ** 2))
            for d, g in early:                                       # walls of the court
                ir[int((d + 0.004 * c) * SR)] += g
            o[:, c] += np.fft.irfft(np.fft.rfft(self.wet[:, c], m) * np.fft.rfft(ir, m), m)[:N]
        return o


# ------------------------------------------------------------------ the place

def wind(r):
    o = np.zeros((N, 2))
    high = level([(0, 0.85), (12, 0.8), (18, 0.42), (30, 0.4), (40, 0.5), (47, 0.25), (58, 0.4), (66, 0.7), (74, 0.7), (82, 0.45), (90, 0.75), (98, 0.4), (104, 0.3),
                  (113, 0.35), (116, 0.9), (128, 0.8), (132, 0.35), (140, 0.5), (147, 0.28), (156, 0.4), (162, 0.8), (172, 0.95), (180, 0.9)])
    for c in range(2):
        x = shaped(r.normal(0, 1, N), lambda f: 1 / np.maximum(f, 20) ** 0.9)
        for lo, hi, g, p in ((40, 160, 1.0, 11.0), (150, 420, 0.8, 7.0), (420, 1100, 0.42, 4.6)):
            b = band(x, lo, hi)
            e = np.interp(T, np.arange(0, TOTAL + p, p / 3), r.uniform(0.25, 1.0, len(np.arange(0, TOTAL + p, p / 3))))
            o[:, c] += b / b.std() * g * e
        # a thin whistle under the eaves when it freshens
        f = 620 + 90 * np.sin(2 * np.pi * T / 9.7 + c) + 60 * np.sin(2 * np.pi * T / 4.1)
        a = band(r.normal(0, 1, N), 0, 9)
        o[:, c] += 0.16 * a / a.std() * np.sin(2 * np.pi * np.cumsum(f) / SR) * high ** 2
    return o * high[:, None] * 0.032


def bell(f0, r, seconds=17.0):
    """A great bronze bell: a cluster of partials, each a pair a fraction of a hertz apart, so that it throbs as it dies away."""
    t = np.arange(int(seconds * SR)) / SR
    o = np.zeros_like(t)
    for q, a, d in ((0.5, 0.75, 11.0), (1.0, 1.0, 8.0), (1.19, 0.6, 5.5), (1.51, 0.4, 4.5), (2.0, 0.5, 4.0), (2.53, 0.28, 2.6), (3.02, 0.22, 2.2), (4.15, 0.13, 1.3), (5.4, 0.08, 0.7)):
        for s in (-1, 1):
            o += 0.5 * a * np.sin(2 * np.pi * (f0 * q + s * r.uniform(0.12, 0.5)) * t + r.uniform(0, 6.28)) * np.exp(-t / d)
    hit = band(r.normal(0, 1, len(t)), 60, 1600) * np.exp(-t / 0.03)
    return (o * np.clip(t / 0.006, 0, 1) + 0.6 * hit) * np.clip((seconds - t) / 2.0, 0, 1)


def drum(f0, r, seconds=3.2, hard=1.0):
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * (1 + 0.55 * np.exp(-t / 0.035))
    ph = 2 * np.pi * np.cumsum(f) / SR
    o = np.sin(ph) * np.exp(-t / 0.75)
    for q, a, d in ((1.59, 0.5, 0.35), (2.14, 0.35, 0.25), (2.65, 0.22, 0.18), (3.5, 0.12, 0.1)):
        o += a * np.sin(q * ph + r.uniform(0, 6.28)) * np.exp(-t / d)
    return (o + hard * 0.5 * band(r.normal(0, 1, len(t)), 50, 900) * np.exp(-t / 0.02)) * np.clip(t / 0.002, 0, 1)


def clapper(r, f=760.0):
    t = np.arange(int(0.3 * SR)) / SR
    o = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.032) + 0.5 * np.sin(2 * np.pi * f * 2.31 * t) * np.exp(-t / 0.018) + 0.25 * np.sin(2 * np.pi * f * 3.9 * t) * np.exp(-t / 0.01)
    return (o + 0.5 * r.normal(0, 1, len(t)) * np.exp(-t / 0.003)) * np.clip(t / 0.0008, 0, 1)


def handbell(r, f=1750.0):
    t = np.arange(int(1.4 * SR)) / SR
    f *= r.uniform(0.995, 1.005)
    return sum(a * np.sin(2 * np.pi * f * q * t + r.uniform(0, 6.28)) * np.exp(-t / d)
               for q, a, d in ((1.0, 1.0, 0.42), (1.006, 0.6, 0.38), (2.03, 0.55, 0.22), (2.94, 0.4, 0.14), (4.2, 0.25, 0.08))) * np.clip(t / 0.001, 0, 1)


def step(r):
    """A boot in a hand's breadth of dry snow: it packs with a crunch of a tenth of a second or two, heel and then sole."""
    n = int(0.42 * SR)
    t = np.arange(n) / SR
    d = r.uniform(0.1, 0.17)
    e = np.exp(-((t - 0.035) / 0.022) ** 2) + r.uniform(0.6, 1.0) * np.exp(-((t - 0.035 - d) / 0.05) ** 2)
    grains = (r.random(n) < 0.055) * r.exponential(1.0, n) * r.choice([-1.0, 1.0], n)                # (single crystals giving way)
    o = band(grains * e, r.uniform(500, 900), r.uniform(3200, 5200)) + 0.1 * band(r.normal(0, 1, n) * e, 300, 2500)
    return o + 0.25 * np.sin(2 * np.pi * 85 * t) * np.exp(-((t - 0.04) / 0.03) ** 2)


def voices(r, seconds, n=26):
    """A crowd talking, none of it to be made out: many voices, each a buzz through three moving formants, a few syllables a second."""
    sr = 12000
    m = int(seconds * sr)
    t = np.arange(m) / sr
    o = np.zeros((m, 2))
    for _ in range(n):
        slow = lambda s, a, b: np.interp(t, np.arange(0, seconds + s, s), r.uniform(a, b, len(np.arange(0, seconds + s, s))))
        f0 = r.uniform(95, 175) * (1 + slow(0.31, -0.13, 0.13))
        ph = 2 * np.pi * np.cumsum(f0) / sr
        f1, f2 = slow(0.19, 280, 760), slow(0.19, 850, 1900)
        v = np.zeros(m)
        for k in range(1, 20):
            f = k * f0
            v += np.sin(k * ph) / k ** 0.7 * (np.exp(-((f - f1) / 110) ** 2) + 0.55 * np.exp(-((f - f2) / 160) ** 2) + 0.12 * np.exp(-((f - 2600) / 300) ** 2) + 0.05)
        syl = np.clip(slow(0.12, -0.5, 1.0), 0, None) * (slow(1.7, -0.7, 1.0) > 0)              # (he speaks, he listens)
        syl = np.convolve(syl, np.hanning(601) / 300, 'same')
        p = r.uniform(0.1, 0.9)
        o += (v * syl * r.uniform(0.3, 1.0) ** 2)[:, None] * [np.cos(p * np.pi / 2), np.sin(p * np.pi / 2)]
    k = int(seconds * SR)
    return np.stack([np.interp(np.arange(k) / SR, t, o[:, c] / o.std()) for c in range(2)], 1)


def fire(r, seconds):
    n = int(seconds * SR)
    pops = (r.random(n) < 9.0 / SR) * r.exponential(1.0, n) ** 1.6
    o = np.zeros(n)
    for i in np.flatnonzero(pops):
        L = int(r.uniform(0.004, 0.02) * SR)
        q = r.normal(0, 1, L) * np.exp(-np.arange(L) / (0.25 * L))
        o[i:i + L] += (q * pops[i])[:max(0, n - i)]
    e = np.interp(np.arange(n), np.linspace(0, n, 40), r.uniform(0.4, 1.0, 40))
    return band(o, 700, 7000, 1) * 0.5 + band(r.normal(0, 1, n), 60, 320) * e * 0.5


# ------------------------------------------------------------------ the music

hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)


def qin(m, r, kind='open', seconds=7.0, into=0.0, slides=(), sway=0.0):
    """One note of the 琴 on silk strings.  kind: open (散), stopped (按: shorter, the left thumb may slide on to other notes), or
    harmonic (泛: touched at a node, like a small bell).  into: semitones below from which the thumb comes up into the note;
    slides: (second, semitones) it goes on to; sway: the 吟, a slow vibrato, in semitones."""
    t = np.arange(int(seconds * SR)) / SR
    f0 = hz(m)
    p = -into * np.exp(-t / 0.07)
    for at, to in slides:
        x = np.clip((t - at) / 0.32, 0, 1)
        p = p + (to - 0.0) * x * x * (3 - 2 * x)
    if sway:
        p = p + sway * np.sin(2 * np.pi * 4.6 * (t - 0.25)) * np.clip((t - 0.25) / 0.4, 0, 1) * np.exp(-t / 1.6)
    f = f0 * 2 ** (p / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    o = np.zeros_like(t)
    if kind == 'harmonic':
        for k, a in ((1, 1.0), (2, 0.42), (3, 0.16), (4, 0.09), (5, 0.03)):
            o += a * np.sin(k * ph + r.uniform(0, 0.6)) * np.exp(-t / (3.4 / (1 + (k * f0 / 900) ** 1.2)))
        o *= np.clip(t / 0.004, 0, 1)
        nail = 0.05
    else:
        long = 4.6 if kind == 'open' else 2.5
        body = lambda q: 0.75 + 1.1 * np.exp(-((q - 175) / 60) ** 2) + 0.8 * np.exp(-((q - 350) / 90) ** 2) + 0.5 * np.exp(-((q - 640) / 160) ** 2)
        for k in range(1, 42):
            q = k * f0 * np.sqrt(1 + 7e-5 * k * k)
            if q > 5200:
                break
            a = abs(np.sin(np.pi * k * 0.13)) / k ** 1.05 * body(q) / (1 + (q / 1900) ** 2)
            o += a * np.sin(ph * q / f0 + r.uniform(0, 0.5)) * np.exp(-t / (long / (1 + (q / 620) ** 1.25)))
        o *= np.clip(t / 0.003, 0, 1)
        nail = 0.12
    o += nail * band(r.normal(0, 1, len(t)), 300, 2600) * np.exp(-t / 0.012)
    if slides:                                                        # the thumb hisses along the silk
        v = np.abs(np.gradient(p)) * SR
        o += 0.0022 * band(r.normal(0, 1, len(t)), 900, 4200) * np.convolve(v, np.hanning(801) / 400, 'same')
    return o * np.clip((seconds - t) / 0.8, 0, 1)


def xiao(notes, r):
    """A breath of the 簫: notes = [(seconds, midi)], slurred into one another."""
    d = np.array([q[0] for q in notes])
    e = np.r_[0.0, np.cumsum(d)]
    L = e[-1] + 0.7
    t = np.arange(int(L * SR)) / SR
    p = np.full(len(t), float(notes[0][1]))
    dip = np.ones(len(t))
    for i in range(1, len(notes)):
        x = np.clip((t - e[i] + 0.05) / 0.1, 0, 1)
        p = p + (notes[i][1] - notes[i - 1][1]) * x * x * (3 - 2 * x)
        dip *= 1 - 0.35 * np.exp(-((t - e[i]) / 0.05) ** 2)
    p = p - 0.5 * np.exp(-t / 0.09)
    vib = np.zeros(len(t))
    for i in range(len(notes)):                                        # (only once a note has settled)
        vib += np.clip((t - e[i] - 0.55) / 0.7, 0, 1) * (t < e[i + 1]) * (t >= e[i])
    vib = np.convolve(vib, np.hanning(2401) / 1200, 'same')
    p = p + 0.16 * vib * np.sin(2 * np.pi * 4.7 * t + 0.4)
    ph = 2 * np.pi * np.cumsum(hz(p)) / SR
    env = np.clip(t / 0.28, 0, 1) ** 1.3 * np.clip((e[-1] + 0.45 - t) / 0.7, 0, 1) ** 1.2 * dip * (1 + 0.1 * vib * np.sin(2 * np.pi * 4.7 * t))
    air = band(r.normal(0, 1, len(t)), 500, 3800)
    tone = np.sin(ph) + 0.3 * np.sin(2 * ph + 0.3) + 0.13 * np.sin(3 * ph) + 0.05 * np.sin(4 * ph)
    return (tone + 0.12 * air * (1 + 0.8 * np.sin(ph)) + 0.5 * air * np.exp(-t / 0.05)) * env


def pad(chord, seconds, r, bright=620.0):
    """Low strings, far off."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    o = np.zeros((n, 2))
    for m in chord:
        for c in range(2):
            for _ in range(3):
                f = hz(m) * 2 ** (r.normal(0, 4.5) / 1200) * (1 + 0.0011 * np.sin(2 * np.pi * r.uniform(3.8, 5.2) * t + r.uniform(0, 6.28)))
                ph = 2 * np.pi * np.cumsum(f) / SR
                for k in range(1, 12):
                    if k * hz(m) < 3000:
                        o[:, c] += np.sin(k * ph + r.uniform(0, 6.28)) / k / (1 + (k * hz(m) / bright) ** 2)
    e = np.sin(np.pi * np.clip(t / seconds, 0, 1)) ** 1.4
    return o / o.std() * e[:, None]


# note names of the mode: D F G A C
D2, F2, G2, A2, C3, D3, F3, G3, A3, C4, D4, F4, G4, A4, C5, D5, F5, G5, A5 = 38, 41, 43, 45, 48, 50, 53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77, 79, 81


def music(r):
    m = Mix()

    def q(t, n, v=0.7, kind='open', **k):
        m.add(qin(n, r, kind, **k), t + r.normal(0, 0.015), 0.105 * v, 0.44 + r.normal(0, 0.02), 0.34)

    def f(t, notes, v=1.0):
        m.add(xiao(notes, r), t, 0.05 * v, 0.6, 0.55)

    def low(t, chord, seconds, v=1.0, bright=620.0):
        s = pad(chord, seconds, r, bright)
        i = int(t * SR)
        s = s[:N - i]
        m.dry[i:i + len(s)] += s * 0.02 * v
        m.wet[i:i + len(s)] += s * 0.012 * v

    def boom(t, v=1.0, f0=52.0):
        m.add(drum(f0, r, 4.0, 0.5), t, 0.2 * v, 0.5, 0.5)
    a = S['S01'][0]                                                   # the city from the air: harmonics out of the wind, then the first line
    for t, n, v in ((6.2, D4, .55), (7.1, A4, .5), (8.0, D5, .6), (9.7, C5, .45), (10.5, A4, .5), (12.6, G4, .5), (13.4, A4, .45), (14.4, D5, .4)):
        q(a + t, n, v, 'harmonic')
    q(a + 8.0, D2, .8)
    q(a + 12.6, G2, .6)
    a = S['S02'][0]                                                   # behind the procession: a slow tread on the low strings
    for k, n in enumerate((D2, A2, D2, C3, G2, D3)):
        q(a + 0.4 + 2.3 * k, n, .72 if k % 2 == 0 else .5)
    q(a + 1.5, A3, .7, 'stopped', into=2.0, sway=.2)
    q(a + 3.9, C4, .65, 'stopped', slides=((0.7, 2.0),), sway=.12)
    q(a + 6.2, A3, .6, 'stopped', slides=((0.8, -2.0),))
    q(a + 8.5, G3, .65, 'stopped', into=2.0, sway=.22)
    q(a + 10.4, F3, .6, 'stopped', slides=((0.6, 2.0), (1.4, -5.0)))
    q(a + 12.9, D3, .7, 'stopped', sway=.18)
    a = S['S03'][0]                                                   # the first great gate
    low(a - 1.0, (D2, A2, D3), 11.0, .9)
    low(a + 7.5, (F2, C3, F3), 10.0, .9)
    boom(a + 0.8, .55)
    boom(a + 9.0, .7)
    for t, n, v, k in ((1.0, D2, .8, {}), (2.2, D3, .6, {}), (3.0, A3, .7, dict(kind='stopped', into=2.0, sway=.2)), (4.9, D4, .7, dict(kind='stopped', slides=((0.9, -2.0),), sway=.12)),
                       (7.0, A3, .6, dict(kind='stopped', sway=.2)), (9.0, F2, .8, {}), (10.0, C3, .55, {}), (10.9, F3, .65, dict(kind='stopped', slides=((0.7, 2.0),))),
                       (12.8, A3, .65, dict(kind='stopped', slides=((0.7, 3.0),), sway=.15)), (15.0, G3, .55, dict(kind='stopped', slides=((0.8, -2.0),)))):
        q(a + t, n, v, **k)
    a = S['S04'][0]                                                   # the lantern mountain: warmer, quicker, the flute comes in
    low(a - 1.5, (F2, C3, A3), 11.0, 1.0, 760)
    low(a + 8.0, (G2, D3, A3), 11.0, 1.05, 800)
    for t0, notes in ((0.6, (F2, C3, F3, A3)), (3.0, (D2, A2, D3, A3)), (5.4, (F2, C3, G3, C4)), (7.8, (G2, D3, G3, C4)), (10.2, (A2, C3, A3, D4)), (12.6, (G2, D3, A3, D4)), (15.0, (F2, C3, A3, C4))):
        for j, n in enumerate(notes):
            q(a + t0 + 0.3 * j + (0.3 if j == 3 else 0), n, .62 - .06 * j)
    f(a + 1.6, [(1.5, A4), (0.5, C5), (1.9, D5)])
    f(a + 6.0, [(0.6, C5), (0.6, D5), (1.5, F5), (0.5, D5), (1.7, C5)], 1.05)
    f(a + 12.0, [(0.7, A4), (0.6, C5), (2.4, D5), (1.6, A4)], .95)
    a = S['S05'][0]                                                   # up and over the Meridian Gate
    low(a - 1.0, (D2, A2, F3), 10.0, 1.1)
    low(a + 6.5, (C3 - 12, G2, C3, G3), 11.0, 1.2, 700)
    boom(a + 0.5, .7)
    boom(a + 7.4, .8)
    for t, n, v, k in ((0.6, D2, .85, {}), (1.8, A2, .5, {}), (2.6, D4, .65, dict(kind='stopped', into=2.0, slides=((0.9, -2.0),))), (5.0, A3, .6, dict(kind='stopped', slides=((0.7, -2.0),), sway=.15)),
                       (7.4, G2, .8, {}), (8.5, G3, .6, dict(kind='stopped', into=2.0, sway=.2)), (10.4, C4, .65, dict(kind='stopped', slides=((0.8, 2.0),))), (13.0, C3, .6, {}), (13.8, G3, .5, dict(kind='stopped', sway=.2))):
        q(a + t, n, v, **k)
    a = S['S06'][0]                                                   # over the roof of the last gate - and there is the great court
    low(a + 1.0, (A2 - 12, A2, D3), 8.0, 1.15)
    low(a + 6.4, (D2 - 12, D2, A2, D3, A3), 13.0, 1.9, 900)
    boom(a + 3.0, .5)
    boom(a + 5.4, .65)
    boom(a + 7.4, 1.25, 46.0)
    boom(a + 12.4, .7)
    for t, n, v, k in ((0.8, A2, .7, {}), (2.0, A3, .6, dict(kind='stopped', sway=.2)), (4.0, C4, .6, dict(kind='stopped', slides=((0.7, 2.0),))),
                       (7.4, D2, 1.0, {}), (7.46, D3, .85, {}), (7.54, A3, .8, dict(kind='stopped', sway=.15)), (9.9, D4, .75, dict(kind='stopped', into=2.0, sway=.22)),
                       (12.0, F4, .7, dict(kind='stopped', slides=((0.8, -3.0),))), (12.4, G2, .7, {}), (14.6, A3, .65, dict(kind='stopped', slides=((0.8, -2.0),), sway=.15)), (16.4, D3, .6, {})):
        q(a + t, n, v, **k)
    f(a + 8.6, [(1.7, D5), (0.5, F5), (2.2, G5), (0.6, F5), (2.0, D5)], 1.15)
    a = S['S07'][0]                                                   # the porch at midnight: only harmonics, and room for the drum of the third watch
    for t, n, v in ((3.4, A4, .5), (4.4, D5, .55), (5.5, F5, .45), (7.6, D5, .5), (8.5, C5, .45), (10.5, A4, .5), (11.4, C5, .4), (13.0, D5, .5)):
        q(a + t, n, v, 'harmonic')
    q(a + 7.6, D2, .6)
    q(a + 13.0, A2, .5)
    a = S['S08'][0]                                                   # over the three halls: the flute alone, on a drone
    low(a - 1.0, (D2, A2), 18.0, 1.1, 480)
    f(a + 1.0, [(2.0, D5), (0.6, C5), (1.8, A4)], 1.0)
    f(a + 6.2, [(0.7, G4), (0.7, A4), (1.6, C5), (0.6, D5), (2.0, A4)], 1.0)
    f(a + 12.3, [(0.8, G4), (2.6, F4)], .85)
    q(a + 6.0, D2, .6)
    q(a + 12.2, G2, .55)
    a = S['S09'][0]                                                   # the inner court
    low(a + 3.0, (G2, D3, G3), 11.0, .85)
    for t, n, v, k in ((2.4, G2, .65, {}), (3.6, D3, .5, {}), (4.6, C4, .6, dict(kind='stopped', into=2.0, slides=((0.9, -3.0),))), (7.4, G3, .6, dict(kind='stopped', sway=.22)), (9.4, F2, .65, {}),
                       (10.4, A3, .6, dict(kind='stopped', slides=((0.8, -2.0), (1.6, -2.0)))), (13.2, D3, .6, dict(kind='stopped', sway=.2)), (14.4, A2, .5, {})):
        q(a + t, n, v, **k)
    a = S['S10'][0]                                                   # the garden: a few drops
    for t, n, v in ((2.2, D5, .4), (3.4, A4, .4), (6.6, G4, .42), (7.7, C5, .36), (10.8, A4, .4), (11.7, D5, .34)):
        q(a + t, n, v, 'harmonic')
    q(a + 6.6, D3, .4)
    a = S['S11'][0]                                                   # from the hill, before dawn: the first line again, low, and it is not finished
    low(a - 0.5, (D2, A2, F3), 11.0, 1.2, 560)
    low(a + 7.0, (D2 - 12, D2, A2), 12.5, 1.1, 420)
    boom(a + 1.2, .5)
    for t, n, v, k in ((1.2, D2, .85, {}), (2.4, A3, .65, dict(kind='stopped', into=2.0, sway=.22)), (4.6, C4, .6, dict(kind='stopped', slides=((0.9, 2.0),))), (7.0, A3, .6, dict(kind='stopped', slides=((0.9, -2.0),))),
                       (9.4, F3, .55, dict(kind='stopped', slides=((0.8, -3.0),), sway=.12)), (9.5, D2, .7, {}), (12.4, D4, .42, dict(kind='harmonic')), (13.6, A4, .36, dict(kind='harmonic')), (15.6, D5, .3, dict(kind='harmonic'))):
        q(a + t, n, v, **k)
    f(a + 3.4, [(1.8, D5), (0.6, C5), (2.0, A4)], .7)
    return m.out(r, 3.4, 4200)


def place(r):
    m = Mix()
    m.dry += wind(r)
    # the great bell as the picture opens, and again before dawn
    for t, g in ((0.7, 0.12), (S['S11'][0] + 9.0, 0.085)):
        m.add(bell(92.0, r), t, g, 0.42, 0.5)
    # crackers over the city: strings of them, and now and then a big one
    for _ in range(26):
        t0 = r.uniform(0.5, S['S04'][0] - 3)
        p, far = r.uniform(0.15, 0.85), r.uniform(0.25, 1.0)
        for j in range(int(r.integers(1, 16))):
            n = int(0.12 * SR)
            b = band(r.normal(0, 1, n) * np.exp(-np.arange(n) / (0.007 * SR)), 120, 900 + 1500 * far)
            m.add(b, t0 + j * r.uniform(0.05, 0.11), 0.03 * far * r.uniform(0.5, 1.2), p, 1.1)
    for t in (4.2, 13.7, 24.5, 37.9):
        m.add(band(drum(70, r, 1.5, 2.0), 40, 500), t, 0.05, r.uniform(0.2, 0.8), 1.2)
    # the night market on the square, from high above: a murmur that swells as we come over it
    q = np.random.default_rng(1435)
    a, b = S['S01']
    v = voices(q, b - a + 2, 34)
    e = np.interp(np.arange(len(v)) / SR, [0, 3, 8, 12, 15, 18], [0, 0.35, 1.0, 0.9, 0.4, 0.0])
    i = int(a * SR)
    v = np.stack([band(v[:, c], 200, 1500, 1) for c in range(2)], 1) * e[:, None] * 0.011
    m.dry[i:i + len(v)] += v * 0.7
    m.wet[i:i + len(v)] += v
    # boots in the snow: the procession up the avenue, the one before 乾清宮, two men ahead of us in the garden
    for (a, b), men, g, near in ((S['S02'], 16, 0.05, 1.0), ((S['S03'][0], S['S03'][0] + 7), 9, 0.018, 0.5), ((S['S09'][0] + 5, S['S09'][1]), 12, 0.026, 0.7), (S['S10'], 3, 0.06, 1.0), ((S['S07'][0], S['S07'][0] + 9), 1, 0.035, 0.8)):
        for _ in range(men):
            pace, t, p, v = r.uniform(0.52, 0.6), a + r.uniform(0, 0.6), r.uniform(0.2, 0.8), r.uniform(0.35, 1.0)
            while t < b:
                e = np.clip((t - a) / 2.0, 0.1, 1) * np.clip((b - t) / 2.0, 0.05, 1)
                m.add(step(r), t, g * v * e * r.uniform(0.7, 1.15), p + r.normal(0, 0.02), 0.12 + 0.3 * (1 - near))
                t += pace * r.uniform(0.95, 1.05)
    # round the lantern mountain
    a, b = S['S04']
    v = voices(r, b - a + 7)
    e = np.interp(np.arange(len(v)) / SR, [0, 4, 9, 13, 18, 25], [0, 0.7, 1.0, 0.85, 0.35, 0.0])
    i = int((a - 2) * SR)
    v = np.stack([band(v[:, c], 180, 2600, 1) for c in range(2)], 1) * e[:, None] * 0.028
    m.dry[i:i + len(v)] += v
    m.wet[i:i + len(v)] += v * 0.6
    m.add(fire(r, b - a - 3) * np.interp(np.arange(int((b - a - 3) * SR)) / SR, [0, 3, 9, 15], [0.2, 1, 0.8, 0]), a + 1, 0.05, 0.3, 0.15)
    m.add(fire(r, 9.0) * np.interp(np.arange(int(9.0 * SR)) / SR, [0, 3, 6, 9], [0, 1, 1, 0]), S['S07'][0] + 6, 0.03, 0.7, 0.2)
    # the watches of the night on the drum tower: three strokes at eleven, five at three
    for t0, k in ((S['S07'][0] + 0.8, 3), (S['S08'][0] + 0.2, 5)):
        for j in range(k):
            m.add(band(drum(62, r, 3.0, 0.8), 35, 420), t0 + 1.25 * j, 0.11, 0.38, 1.0)
    # and the watch: clapper in the inner court, hand bells in the garden and, far below, on the last view
    for t0, g in ((S['S09'][0] + 0.8, 0.075), (S['S09'][0] + 9.6, 0.05)):
        for d in (0.0, 0.42, 1.35, 1.77, 2.7):
            m.add(clapper(r), t0 + d + r.normal(0, 0.012), g, 0.66, 0.6)
    for a, b, g, p in ((S['S10'][0] + 0.4, S['S10'][1] - 0.5, 0.016, 0.46), (S['S08'][0] + 8.0, S['S08'][1], 0.005, 0.7), (S['S11'][0] + 1.0, S['S11'][0] + 12.0, 0.005, 0.6)):
        t = a
        while t < b:
            m.add(handbell(r), t, g * r.uniform(0.6, 1.1) * np.clip((b - t) / 3, 0.2, 1), p, 0.45)
            t += 1.12 * r.uniform(0.93, 1.07)
    return m.out(r, 1.9, 2600, early=((0.11, 0.16), (0.19, 0.1), (0.31, 0.07)))


def save(path, x):
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


def loudness(x):
    """Loudness as it is heard, in LUFS (ITU-R BS.1770: weighted for the ear, in blocks of 0.4 s, the quiet ones left out)."""
    def K(f):
        z = np.exp(-2j * np.pi * f / SR)
        P = lambda c: c[0] + c[1] * z + c[2] * z * z
        return np.abs(P((1.53512485958697, -2.69169618940638, 1.19839281085285)) / P((1.0, -1.69065929318241, 0.73248077421585))
                      * P((1.0, -2.0, 1.0)) / P((1.0, -1.99004745483398, 0.99007225036621)))
    e = np.zeros(len(x) + 1)
    for c in range(x.shape[1]):
        e[1:] += np.cumsum(shaped(x[:, c], K) ** 2)
    i = np.arange(0, len(x) - int(0.4 * SR), int(0.1 * SR))
    p = (e[i + int(0.4 * SR)] - e[i]) / (0.4 * SR)
    lu = lambda q: -0.691 + 10 * np.log10(q + 1e-12)
    p = p[lu(p) > -70]
    return float(lu(np.mean(p[lu(p) > lu(np.mean(p)) - 10])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--no-music', action='store_true')
    ap.add_argument('--stems', default='')
    ap.add_argument('--loudness', type=float, default=-19.0)      # LUFS over the whole film
    a = ap.parse_args()
    parts = {'place': place(np.random.default_rng(1644))}
    if not a.no_music:
        parts['music'] = music(np.random.default_rng(16440222))
    fade = np.clip(T / 1.0, 0, 1) * np.clip((TOTAL - T) / 3.0, 0, 1) ** 1.5
    mix = sum(parts.values()) * fade[:, None]
    gain = 10 ** ((a.loudness - loudness(mix)) / 20)
    # (only what would come near full scale is rounded off; the drums keep their blow)
    top = lambda x: np.where(np.abs(x) > 0.6, np.sign(x) * (0.6 + 0.22 * np.tanh((np.abs(x) - 0.6) / 0.22)), x)
    mix = top(mix * gain)
    save(a.out, mix)
    if a.stems:
        os.makedirs(a.stems, exist_ok=True)
        for k, v in parts.items():
            save(os.path.join(a.stems, k + '.wav'), v * gain * fade[:, None])
    print(f'wrote {a.out}: {TOTAL:.0f} s, {loudness(mix):.1f} LUFS, peak {20 * np.log10(np.abs(mix).max()):.1f} dB; by shot (whole | ' + ' | '.join(parts) + ')')
    for k, (b, e) in S.items():
        w = slice(int(b * SR), int(e * SR))
        print(f'  {k} {loudness(mix[w]):6.1f} | ' + ' | '.join(f'{loudness(v[w] * gain):6.1f}' for v in parts.values()))


if __name__ == '__main__':
    main()
