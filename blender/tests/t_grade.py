"""Try a grade on raw passes in seconds: python3 t_grade.py <dir> <out.png> view[,view...] [name:key=value,...]...

<dir> holds <view>_image/_colour/_emit/_haze/_sky .exr (tests/t_review.py raw=1).  Each `name:...` is one column, with those look
parameters changed from look.LOOK; g_men=0.4 changes the strength of one kind of lamp (t_review.py groups=1 writes the
light of each kind by itself: env.LAMP_GROUPS), g_lamps=0.4 that of all lamps at once.  The arithmetic is that of env.compositor
(bloom only roughly) and of the view transform.  A view that is not one of the review's is graded as the shot given by like=S11."""
import math
import os
import struct
import sys
import types

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(path):
    """An uncompressed float EXR as (h, w, channels in the order R G B A)."""
    b = open(path, 'rb').read()
    p, at = 8, {}
    while b[p]:
        e = b.index(b'\0', p)
        name, p = b[p:e].decode(), e + 1
        p = b.index(b'\0', p) + 1
        n, = struct.unpack_from('<i', b, p)
        at[name], p = b[p + 4:p + 4 + n], p + 4 + n
    assert at['compression'] == b'\0'
    ch, q = [], 0
    c = at['channels']
    while c[q]:
        e = c.index(b'\0', q)
        ch.append(c[q:e].decode().split('.')[-1])
        q = e + 17
    x0, y0, x1, y1 = struct.unpack('<4i', at['dataWindow'])
    w, h, k = x1 - x0 + 1, y1 - y0 + 1, len(ch)
    first, = struct.unpack_from('<q', b, p + 1)
    a = np.frombuffer(b, np.uint8, h * (4 * w * k + 8), first).reshape(h, 4 * w * k + 8)[:, 8:]
    a = a.reshape(-1).view('<f4').reshape(h, k, w).transpose(0, 2, 1)
    order = [ch.index(n) for n in 'RGBA' if n in ch] or [0]
    return a[..., order].astype(np.float32)


def ramp(v, a, b, c=0.0, d=1.0):
    t = np.clip((v - a) / (b - a), 0, 1)
    return c + (d - c) * t * t * (3 - 2 * t)


def lum(c):
    return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722


def neutral(c):
    """Khronos PBR Neutral."""
    x = c.min(-1)
    off = np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    c = c - off[..., None]
    pk = c.max(-1)
    s = 0.8 - 0.04
    d = 1.0 - s
    new = 1.0 - d * d / np.maximum(pk + d - s, 1e-6)
    g = 1.0 - 1.0 / (0.15 * (pk - new) + 1.0)
    hi = c * (new / np.maximum(pk, 1e-6))[..., None]
    hi = hi * (1 - g[..., None]) + new[..., None] * g[..., None]
    return np.where((pk < s)[..., None], c, hi)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def unit(c):
    c = np.array(c, float)
    return c / (c @ (0.2126, 0.7152, 0.0722))


def two_lights(raw, img, col, white, E, own=0.0, open_=(0.02, 0.13), stops=0.8):
    """env.compositor's snow under two lights (E: the colours it keeps in fc/env.py)."""
    M, Q = unit(E['MOONLIGHT']), unit(E['LAMPLIGHT'])
    raw = np.maximum(raw - own, 0)
    er, eb = raw[..., 0] / np.maximum(col[..., 0], 0.03), raw[..., 2] / np.maximum(col[..., 2], 0.03)
    det = M[0] * Q[2] - M[2] * Q[0]
    cold = lum(col) * np.maximum((er * Q[2] - eb * Q[0]) / det, 0)
    warm = lum(col) * np.maximum((eb * M[0] - er * M[2]) / det, 0)
    warm = warm * ramp(warm, E['SNOW_TOE'][1], E['SNOW_TOE'][2], E['SNOW_TOE'][0], 1.0)
    warm = warm * ramp(warm / np.maximum(cold, 1e-3), E['SNOW_DROWN'][0], E['SNOW_DROWN'][1], E['SNOW_DROWN'][2], 1.0)
    d = E['SNOW_DIM']
    k = np.maximum(ramp(warm, *E['SNOW_WARM']), ramp(warm, d[0], d[1], d[2], 1.0) * ramp(warm / np.maximum(warm + cold, 1e-3), *E['SNOW_RATIO']))[..., None]
    cold = cold * (1 - ramp(warm, E['SNOW_OWN'][0], E['SNOW_OWN'][1], 0.0, E['SNOW_OWN'][2]))
    lit = ramp(cold, *open_)[..., None]
    lev, soft = cold * 2.0 ** stops / E['SNOW_BRIGHT'][0], E['SNOW_BRIGHT'][1] / E['SNOW_BRIGHT'][0]
    cold = cold * (np.minimum(lev, 1.0) + soft * np.log1p(np.maximum(lev - 1.0, 0.0) / soft)) / np.maximum(lev, 1e-4)
    over = np.maximum(warm - E['SNOW_KNEE'][0], 0)
    warm = np.minimum(warm, E['SNOW_KNEE'][0]) + E['SNOW_KNEE'][1] * np.log1p(over / E['SNOW_KNEE'][1])
    new = own + cold[..., None] * (unit(E['SNOW_SHADE']) * (1 - lit) + unit(E['SNOW_MOON']) * lit) + warm[..., None] * (unit(E['SNOW_FAINT']) * (1 - k) + unit(E['SNOW_LAMP']) * k)
    return img * (1 - white[..., None]) + new * white[..., None]


def reds(col):
    top = np.maximum(col[..., :3].max(-1), 1e-3)
    return ramp((col[..., 0] - np.maximum(col[..., 1], col[..., 2])) / top, 0.55, 0.74) * ramp(top, 0.02, 0.06)


def lamps(img, emit, sky):
    return ramp(lum(emit) / np.maximum(lum(img) + lum(sky), 1e-3), 0.25, 0.75)


def grade(img, col, P, lamp=0.0, own=0.0):
    """env.compositor's part that treats surfaces by what they are."""
    f = lambda c: (c[..., 0], c[..., 1], c[..., 2])
    raw = img
    ar, ag, ab = f(col)
    top = np.maximum(col[..., :3].max(-1), 1e-3)
    low = col[..., :3].min(-1)
    green = ramp((ag - np.maximum(ar, ab)) / top, *P['E']['FIR_AT']) * ramp(top, 0.006, 0.02)
    white = ramp(low, *P['E']['PALE']) * ramp(low / top, 0.66, 0.82) * (1 - green)
    yellow = ramp((ag - ab) / top, 0.24, 0.42) * ramp(top, 0.01, 0.04)
    red = reds(col)
    L = lum(img)
    t = np.clip((L - P['desat_lo']) / (P['desat_hi'] - P['desat_lo']), 0, 1)
    fac = P['shadow_desat'] * (1 - t)
    fac = fac * (1 - yellow * P['amber']) * (1 - 0.9 * lamp)
    t = P['E']['LAMPLIT']
    byl = ramp(img[..., 0] * np.maximum(ab, 0.004) / np.maximum(img[..., 2] * np.maximum(np.maximum(ar, 0.004), 0.15 * ab), 1e-6), t[0], t[1])
    fac = fac * (1 - (1 - t[2]) * byl)
    fac = np.maximum(fac, byl * ramp(ab / np.maximum(ar, 0.002), 1.8, 4.0) * ramp(top, 0.02, 0.05) * P['E']['INDIGO'])
    fac = np.maximum(fac, white * ramp(L, P.get('cool_lo', 0.04), P.get('cool_hi', 0.25), P['snow_cool'], 0.0))
    r, g, b = f(img)
    rod = b * 0.35 + g * 0.6 + r * 0.05
    green = green[..., None]
    cool = np.array(P['desat_tint']) * (1 - green) + np.array(P['E']['FIR']) * green
    cool = cool * (1 - red[..., None]) + np.array(P['E']['OXIDE']) * red[..., None]
    grey = rod[..., None] * (cool * (1 - byl[..., None]) + np.array(P['E']['LAMP_GREY']) * byl[..., None])
    img = img * (1 - fac[..., None]) + grey * fac[..., None]
    L = lum(img)
    fac = ramp(L, 0.12, 0.8, 0.0, P['pale']) * (1 - red - 0.8 * lamp)
    fac = np.maximum(fac, white * ramp(L, 0.05, 0.3, 0.0, max(P['pale'], P['snow_pale'])))
    fac = np.maximum(fac, byl * ramp(L, 0.08, 0.5, 0.0, 0.75) * np.maximum(1 - red - lamp, 0))
    img = img * (1 - fac[..., None]) + L[..., None] * fac[..., None] * (1 + byl[..., None] * (np.array(P['E']['LAMP_PALE']) + yellow[..., None] * (np.array(P['E']['LAMP_GOLD']) - np.array(P['E']['LAMP_PALE'])) - 1))
    kn = P['E']['LAMP_KNEE']
    over = np.maximum(L - kn[0], 0)
    held = (np.minimum(L, kn[0]) + kn[1] * np.log1p(over / kn[1])) / np.maximum(L, 1e-4)
    img = img * (1 + byl * (1 - lamp) * (held - 1))[..., None]
    r, g, b = f(img)
    over = np.maximum(r - 0.2, 0)
    held = np.minimum(r, 0.2) + over / (1 + over / 0.27)
    k = held / np.maximum(r, 1e-4)
    lac = np.stack([held, g * k * (0.22 * k + 0.78), b * k * (0.5 * k + 0.5)], -1)
    w = (red * P['lacquer'])[..., None]
    img = img * (1 - w) + lac * w
    return two_lights(raw, img, col, white * P['snow_two'], P['E'], own, P['open'], P['exposure']) if P.get('snow_two') else img


def blur(a, s):
    h, w = a.shape[:2]
    p = int(3 * s)
    a = np.pad(a, ((p, p), (p, p), (0, 0)))
    fy, fx = np.fft.fftfreq(h + 2 * p)[:, None], np.fft.rfftfreq(w + 2 * p)[None]
    g = np.exp(-2 * (np.pi * s) ** 2 * (fy ** 2 + fx ** 2))[..., None]
    return np.fft.irfft2(np.fft.rfft2(a, axes=(0, 1)) * g, a.shape[:2], axes=(0, 1))[p:-p, p:-p]


def finish(img, haze, sky, P, fog, alpha, red, lamp, first=0.0):
    m = np.clip(haze * P.get('haze', 1.0) / np.maximum(alpha, 1e-3), 0, 1)[..., None] * P['fog_max']
    img = img * (1 - m) + np.array(fog) * alpha[..., None] * m + first
    c = img + sky[..., :3]
    hot = np.maximum(c - 0.9, 0)
    W = c.shape[1]
    bl, b2 = blur(hot, W / 60), blur(hot, W / 14)
    c = c + P['glare'] * (0.5 * bl + 0.35 * b2)
    c = c + P['halo'] * blur(np.maximum(c - 1.1, 0), W / 260) * (1.0, 0.62, 0.3)
    c = c * (1.02, 1.0, 0.98)
    v = c.max(-1, keepdims=True)
    c = v + (c - v) * (0.86 + 0.14 * np.maximum(red * P.get('redsat', 0.6 * P['lacquer']), 0.9 * lamp))[..., None]
    return srgb(neutral(c * 2.0 ** P['exposure']))


if __name__ == '__main__':
    like = next((a[5:] for a in sys.argv if a.startswith('like=')), None)
    sys.argv = [a for a in sys.argv if not a.startswith('like=')]
    d, out, views, cols = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4:] or ['now:']
    src = open(os.path.join(HERE, 'fc', 'look.py'), encoding='utf8').read()
    env = types.SimpleNamespace(MOON_AZ=0, MOON_EL=0)
    ns = {'env': env}
    exec(src[src.index('LOOK = dict('):src.index('def _f(')], ns)
    esrc = open(os.path.join(HERE, 'fc', 'env.py'), encoding='utf8').read()
    E = {'math': math}
    exec(esrc[esrc.index('MOONLIGHT, LAMPLIGHT'):esrc.index('def _unit(')], E)
    exec(esrc[esrc.index('DAWN_FOOT = '):].split('\n')[0], E)
    ssrc = open(os.path.join(HERE, 'fc', 'shots.py'), encoding='utf8').read()
    exec(ssrc[ssrc.index('SKY = {'):ssrc.index('CAPTIONS')], E)
    SHOT = {'v1_wumen': 'S05', 'v2_plaza': 'S06', 'v3_porch': 'S07', 'v4_aerial': 'S08', 'v5_roofs': 'S08', 'v6_wansui': 'S11', 'v7_aoshan': 'S04', 'v8_qianbu': 'S02'}
    rows = []
    for v in views:
        img, col, haze, sky = (read(os.path.join(d, f'{v}_{k}.exr')) for k in ('image', 'colour', 'haze', 'sky'))
        a = img[..., 3]
        own = read(os.path.join(d, f'{v}_emit.exr'))[..., :3]
        lamp = lamps(img, own, sky)
        sh = next(t for k, t in E['SKY'].items() if k.startswith(SHOT.get(v, like or 'S06')))
        st, dome, first = sh[4], sh[5], sh[6] if len(sh) > 6 else 0.0
        fd = os.path.join(d, f'{v}_dawn.exr')
        east = read(fd)[..., :1] * E['DAWN_FOOT'] if first and os.path.exists(fd) else 0.0
        fm = os.path.join(d, f'{v}_mist.exr')
        k_ = 0.085 * ns['LOOK']['moon'] * sh[2] * min(1.0, 2.0 * np.sin(np.radians(sh[1]))) / 0.7476
        frost = read(fm)[..., :1] * np.array(E['MOONLIGHT']) * k_ if os.path.exists(fm) else 0.0
        row = []
        for c in cols:
            nm, _, ov = c.partition(':')
            P = dict(ns['LOOK'], E=E)
            for kv in filter(None, ov.split(',')):
                k, x = kv.split('=')
                if k.isupper():         # one of fc/env.py's own constants: SNOW_KNEE=0.2/0.3
                    P['E'] = dict(P['E'], **{k: tuple(float(q) for q in x.split('/'))})
                else:
                    P[k] = float(x)
            P['exposure'] += st
            P['open'] = E['open_snow'](P['moon'] * sh[2] * P.get('g_moon', 1.0), sh[1], P['sky'] * dome, (sh[7] if len(sh) > 7 else 1.0) * P.get('g_dome', 1.0))
            mix = img
            for f in sorted(os.listdir(d)):
                if f.startswith(v + '_g_') and f.endswith('.exr'):
                    g = f[len(v) + 3:-4]
                    k = P.get('g_' + g, 1.0) * (P.get('g_lamps', 1.0) if g not in ('moon', 'dome') else 1.0)
                    if k != 1.0:
                        mix = mix + (k - 1.0) * read(os.path.join(d, f)) * (1, 1, 1, 0) * np.clip(a, 0, 1)[..., None]     # (the dome's layer has the sky itself in it)
            mix = np.maximum(mix, 0).astype(np.float32)
            g = P['sky'] * P['sky_cam'] * P['fog_gain'] * dome
            fog = [(h * P['hor_band'] + w) * g for h, w in zip(P['hor'], P['glow'])]
            row.append((finish(grade(mix[..., :3], col, P, lamp, own), haze[..., 0], sky, P, fog, a, reds(col), lamp,
                               east * P['sky'] * P['sky_cam'] * dome * P.get('dawn_', first) + frost * P.get('mist_', 1.0)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out)
