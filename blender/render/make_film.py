"""The whole film on one machine, shot by shot: key frames, the frames between them, one video for every shot, and at the end the
sound and the cut.

  python render/make_film.py --blend cache/fc_full.blend --out film --res 3840x2160 --spp 4 --cv ~/cv/bin/python

Each shot's video is looked over (check.py); where a patch jumps from one frame to the next, a key frame is put in the gap and the
shot is filled in again.

It can be stopped at any moment; the same command goes on from there, and loses a key frame or a second of film at most.  What a shot needed is deleted once its video is made and
counted (a shot at 4K takes some 15 GB while it is being worked on, 1 to 2 GB when it is done).

Options
  --blend FILE     the built scene
  --out DIR        everything goes here: DIR/keys, DIR/frames (a video for each shot), DIR/sound.wav, DIR/film.mp4
  --res WxH, --spp N, --device D, --unseen X, --rebake      as for render_film.py
  --keys N         a key frame every N frames (default 24: one for every second of the film; 36 and 48 in the first shot and the last)
  --men N          where people walk near the camera, the part of the picture round them every N frames (default 8; 0: never)
  --shots LIST     only these (S04,S05); the cut is made once every shot is there
  --cv PYTHON      a Python that has OpenCV and Numba, for inbetween.py (default: this one)
  --jobs N         how many frames inbetween.py makes at a time (default: one for every processor)
  --keep-keys      do not delete the key frames
  --cut-only       only the sound and the cut, of whatever shots are there
  --codec, --crf, --preset   as for assemble.py
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MENDED = 8                                                                 # (so many key frames more at most, to mend a shot)
KEYS = {'S01': 36, 'S11': 48}                                              # (spacing of the key frames, shot by shot, where it is not 24: seen from far off, little changes)


def run(*argv):
    print('[film]', ' '.join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv]).returncode


def spacing(a, shot):
    return a.keys or KEYS.get(shot, 24)


def mend(a, keys, s, video, known):
    """The frames that would have to be key frames too, for the jumps in this shot's video to go (see check.py).  known: the jumps that were
    there before the last key frame was put beside them; one that is still there is somebody who takes a quick step, and stays."""
    r = subprocess.run([a.cv, os.path.join(HERE, 'check.py'), video], capture_output=True, text=True)
    print((r.stdout + r.stderr[-400:]).strip(), flush=True)
    if r.returncode or ' jumps ' not in r.stdout or r.stdout.strip().endswith('none'):
        return set()
    part = {int(os.path.basename(p)[5:9]) for p in glob.glob(os.path.join(keys, 'part_*.json'))}
    whole = sorted(int(os.path.basename(p)[2:6]) for p in glob.glob(os.path.join(keys, 'z_*.exr')))
    whole = [f for f in whole if s['first'] <= f < s['first'] + s['n'] and f not in part]
    out = set()
    for word in r.stdout.strip().split(' jumps ')[1].split():
        f = s['first'] + int(word.split(':')[0])
        if f in known:
            continue
        known.add(f)
        p, q = max((k for k in whole if k < f), default=f), min((k for k in whole if k >= f), default=f)
        if q - p > 2:
            out.add((p + q) // 2)
    return out


def one_shot(a, keys, frames, shot):
    """Render, fill in and pack one shot.  True when its video is there."""
    done = [p for p in glob.glob(os.path.join(frames, shot + '_*.mkv')) if not p.endswith('.part.mkv')]
    if done and not glob.glob(os.path.join(keys, 'scenes', shot + '*')):                     # (as long as its scene is there it has not been looked over)
        return True
    more = ['--men', a.men] * (a.men > 0) + (['--rebake'] if a.rebake else []) + (['--unseen', a.unseen] if a.unseen is not None else [])
    also, known = set(), set()
    while True:
        if run(sys.executable, os.path.join(HERE, 'render_film.py'), '--blend', a.blend, '--out', keys, '--res', a.res, '--spp', a.spp, '--device', a.device,
               '--shots', shot, '--keys', spacing(a, shot), '--stale', 0, '--keep-scenes', *more, *(['--also', ','.join(str(f) for f in sorted(also))] if also else [])):
            return False
        if run(a.cv, os.path.join(HERE, 'inbetween.py'), keys, frames, '--shots', shot, '--jobs', a.jobs, '--pack', '--keep-pieces'):
            return False
        with open(os.path.join(keys, 'shots.json')) as fh:
            s = next(s for s in json.load(fh)['shots'] if s['name'].split('_')[0] == shot)
        video = os.path.join(frames, s['name'] + '.mkv')
        if not os.path.exists(video):
            return False
        new = mend(a, keys, s, video, known) - also
        if not new or len(also) >= MENDED:
            break
        also |= new
        print(f'[film] {shot}: jumps; key frames at', *sorted(new), 'and once more', flush=True)
        os.remove(video)
    shutil.rmtree(video[:-4] + '.pieces', ignore_errors=True)
    for p in glob.glob(os.path.join(keys, 'scenes', shot + '*')):
        os.remove(p)
    if not a.keep_keys:
        for f in range(s['first'], s['first'] + s['n']):
            for c in ('f', 'z', 'i', 'a', 'r', 'part'):
                for p in glob.glob(os.path.join(keys, f'{c}_{f:04d}.*')):
                    os.remove(p)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blend', default=os.path.join(os.path.dirname(HERE), 'cache', 'fc_full.blend'))
    ap.add_argument('--out', default='film')
    ap.add_argument('--res', default='3840x2160')
    ap.add_argument('--spp', type=int, default=4)
    ap.add_argument('--device', default='CPU')
    ap.add_argument('--unseen', type=float, default=None)
    ap.add_argument('--rebake', action='store_true')
    ap.add_argument('--keys', type=int, default=0)
    ap.add_argument('--men', type=int, default=8)
    ap.add_argument('--shots', default='')
    ap.add_argument('--cv', default=sys.executable)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--keep-keys', action='store_true')
    ap.add_argument('--cut-only', action='store_true')
    ap.add_argument('--codec', default='libx265')
    ap.add_argument('--crf', type=int, default=16)
    ap.add_argument('--preset', default='medium')
    a = ap.parse_args()
    keys, frames, t0 = os.path.join(a.out, 'keys'), os.path.join(a.out, 'frames'), time.time()
    every = [f'S{i:02d}' for i in range(1, 12)]
    want = [s for s in a.shots.split(',') if s] or every
    for shot in [] if a.cut_only else [s for s in every if s in want]:
        if not one_shot(a, keys, frames, shot):
            sys.exit(f'[film] {shot} is not finished: the same command goes on from here')
        print(f'[film] {shot} done, {(time.time() - t0) / 60:.0f} min', flush=True)
    there = [s for s in every if glob.glob(os.path.join(frames, s + '_*.mkv'))]
    if there != every and not a.cut_only:
        print('[film] shots still to be made:', ' '.join(s for s in every if s not in there))
        return
    sound = os.path.join(a.out, 'sound.wav')
    if not os.path.exists(sound) and run(sys.executable, os.path.join(HERE, 'soundtrack.py'), sound):
        sys.exit('[film] no sound')
    sys.exit(run(sys.executable, os.path.join(HERE, 'assemble.py'), frames, os.path.join(a.out, 'film.mp4'), '--audio', sound, '--codec', a.codec, '--crf', a.crf, '--preset', a.preset))


if __name__ == '__main__':
    main()
