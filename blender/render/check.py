"""Look over the finished video of a shot for what an eye would catch at once: a patch that changes from one frame to the next as no
movement explains (a place that neither key frame could see, filled one way up to here and another way from here), brightness that
jumps, frames that stand still.  Needs OpenCV.

  python render/check.py frames/S09_qianqing.mkv [...]

Every frame, small and grey, is moved onto the one before by optical flow; what is left over is judged against its neighbours in time.
Frames are counted from 0.  make_film.py puts a key frame in the middle of every gap that shows a jump, and fills it anew.
"""
import os
import subprocess
import sys

import numpy as np
import cv2

W, H = 320, 180
TIMES, MORE = 2.2, 3.0             # a jump: this many times what the frames round it leave over in their worst place, and this many grey levels more
STILL = 0.004                      # grey levels; two frames less than this apart are one frame twice


def grey(video):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-vf', f'scale={W}:{H}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                       stdout=subprocess.PIPE, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W)


def look(video):
    """dict: jumps [(frame, grey levels)], step (largest change of the mean brightness), still (number of frames that repeat the one before), rest (median change that is left)"""
    a = grey(video)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    rest, worst, still = [], [], 0
    for p, q in zip(a[:-1], a[1:]):
        f = flow.calc(q, p, None)
        w = cv2.remap(p, u + f[..., 0], v + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(w.astype(np.float32) - q)[4:-4, 4:-4]
        rest.append(float(d.mean()))
        worst.append(float(cv2.blur(d, (12, 12)).max()))
        still += float(np.abs(p.astype(np.float32) - q).mean()) < STILL
    worst = np.array(worst)
    usual = np.array([np.median(worst[max(0, i - 6):i + 7]) for i in range(len(worst))])
    jumps = [(i + 1, round(float(worst[i]), 1)) for i in np.flatnonzero(worst > TIMES * usual + MORE)]
    return dict(frames=len(a), jumps=jumps, step=float(np.abs(np.diff(a.reshape(len(a), -1).mean(1))).max()), still=still, rest=float(np.median(rest)))


if __name__ == '__main__':
    for path in sys.argv[1:]:
        r = look(path)
        print(f"[check] {os.path.basename(path)}: {r['frames']} frames, brightness step at most {r['step']:.2f}, {r['still']} still, jumps "
              + (' '.join(f'{f}:{d}' for f, d in r['jumps']) or 'none'), flush=True)
