"""Synthesised ambient soundtrack for the tour (no recordings used): winter night wind, a
bronze palace bell at the opening and the close, distant firecrackers over the city
(Lantern Festival), the murmur of the court around the lantern mountain, and the night
watchman's wooden clapper (梆子) in the inner court.

  python render/ambience.py render/ambience.wav [--seconds 180]
"""
import sys
import wave
import argparse
import numpy as np

SR = 48000


def lp(x, fc):
    """Fast one-pole low-pass via FFT-domain filtering (equivalent magnitude response)."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    H = 1 / np.sqrt(1 + (f / fc) ** 2)
    return np.fft.irfft(X * H, n)


def bp(x, f0, f1):
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    H = 1 / np.sqrt(1 + (f / f1) ** 4) * (f / f0) ** 2 / (1 + (f / f0) ** 2)
    return np.fft.irfft(X * H, n)


def env_at(t, pts):
    """Piecewise-linear envelope through [(time, level)]."""
    ts, ls = zip(*pts)
    return np.interp(t, ts, ls)


def bell(n, t0, f0, gain, r):
    out = np.zeros(n)
    i0 = int(t0 * SR)
    L = min(n - i0, int(16 * SR))
    tt = np.arange(L) / SR
    for ratio, amp, dec in ((0.5, 0.6, 9.0), (1.0, 1.0, 7.0), (1.19, 0.55, 5.0), (1.56, 0.45, 4.0), (2.0, 0.5, 3.5),
                            (2.66, 0.3, 2.5), (3.01, 0.25, 2.0), (4.1, 0.15, 1.2)):
        f = f0 * ratio
        beat = 1 + 0.3 * np.cos(2 * np.pi * r.uniform(0.3, 1.2) * tt)
        out[i0:i0 + L] += amp * np.sin(2 * np.pi * f * tt + r.uniform(0, 6.28)) * np.exp(-tt / dec) * beat
    strike = np.exp(-tt / 0.02) * r.normal(0, 1, L) * 0.3
    out[i0:i0 + L] += lp(strike, 2000)
    return out * gain


def knock(n, t0, gain, r, f=820.0):
    out = np.zeros(n)
    i0 = int(t0 * SR)
    L = int(0.25 * SR)
    if i0 + L > n:
        return out
    tt = np.arange(L) / SR
    s = np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.035) + 0.5 * np.sin(2 * np.pi * f * 2.3 * tt) * np.exp(-tt / 0.02)
    s += r.normal(0, 1, L) * np.exp(-tt / 0.004) * 0.6
    out[i0:i0 + L] = s * gain
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seconds', type=float, default=180.0)
    a = ap.parse_args()
    r = np.random.default_rng(1644)
    n = int(a.seconds * SR)
    t = np.arange(n) / SR
    mix = np.zeros((n, 2))
    # wind: brown-ish noise, slow gusts, decorrelated channels
    for c in range(2):
        w = np.cumsum(r.normal(0, 1, n))
        w -= lp(w, 0.5)                                   # remove drift
        w = lp(w, 380 + 120 * c)
        w /= np.abs(w).max() + 1e-9
        gust = 0.55 + 0.45 * np.sin(2 * np.pi * 0.06 * t + c) * np.sin(2 * np.pi * 0.017 * t + 1.3)
        mix[:, c] += w * gust * 0.5
    # palace bell at the start and near the end
    for t0, f0 in ((0.6, 98.0), (a.seconds - 14.0, 98.0)):
        b = bell(n, t0, f0, 0.16, r)
        mix[:, 0] += b
        mix[:, 1] += b * 0.92
    # distant firecrackers over the city (opening aerials and the 承天門 shot)
    for k in range(140):
        t0 = r.uniform(0.0, 48.0) if k < 110 else r.uniform(120, a.seconds - 4)
        i0 = int(t0 * SR)
        L = int(0.06 * SR)
        if i0 + L >= n:
            continue
        burst = r.normal(0, 1, L) * np.exp(-np.arange(L) / (0.008 * SR))
        burst = lp(burst, 1800) * r.uniform(0.02, 0.07)
        pan = r.uniform(0.2, 0.8)
        mix[i0:i0 + L, 0] += burst * (1 - pan)
        mix[i0:i0 + L, 1] += burst * pan
    # murmur of the court around the 鳌山 (shot S04 ~47-66 s)
    mur = np.zeros(n)
    for v in range(12):
        x = bp(r.normal(0, 1, n), 250, 1400)
        syl = lp(np.abs(r.normal(0, 1, n)), 4.0)
        mur += x * syl
    mur /= np.abs(mur).max() + 1e-9
    mur *= env_at(t, [(0, 0), (44, 0), (50, 0.14), (64, 0.14), (70, 0)])
    mix[:, 0] += mur
    mix[:, 1] += np.roll(mur, int(0.013 * SR))
    # night watch clapper in the inner court (S09-S10, ~140-160 s): 打更 pattern
    for base in (141.0, 152.5):
        for dt in (0.0, 0.55, 1.6):
            k_ = knock(n, base + dt, 0.18, r)
            mix[:, 0] += k_ * 0.7
            mix[:, 1] += k_
    # fades and normalisation
    fade = np.clip(t / 1.5, 0, 1) * np.clip((a.seconds - t) / 2.0, 0, 1)
    mix *= fade[:, None]
    mix /= np.abs(mix).max() + 1e-9
    mix *= 0.7
    pcm = (mix * 32767).astype('<i2')
    with wave.open(a.out, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print('wrote', a.out, f'{a.seconds:.0f}s')


if __name__ == '__main__':
    main()
