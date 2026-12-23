"""Cut the rendered frames into the film: per-shot sequences, cross-dissolves through the
render handles, optional motion interpolation (for 12 fps previews), title and end cards, a small
caption with the place and the hour at the start of every shot, light film grain and the ambient soundtrack, encoded with ffmpeg.

  python render/assemble.py <frames_dir> <out.mp4> [--size 3840x2160] [--crf 16] [--codec libx265]
                            [--no-titles] [--no-captions] [--audio render/soundtrack.wav]

Reads <frames_dir>/shots.json written by render_film.py.  Needs ffmpeg (with libfreetype for
the titles) and a CJK font (Noto Serif CJK is used when present).
"""
import os
import sys
import json
import shutil
import argparse
import subprocess
import tempfile

FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'

TITLE = [('紫禁城 · 元宵', 0.072, 0.40), ('THE FORBIDDEN CITY · LANTERN FESTIVAL', 0.026, 0.50),
         ('崇禎十七年正月十五　公元一六四四年二月二十二日', 0.026, 0.56)]
END = [('三個月後，李自成兵敗西撤，焚燬宮闕。', 0.034, 0.44),
       ('Three months later the retreating rebel army set the palace on fire.', 0.024, 0.52),
       ('Reconstruction: Ming palace c. 1627–1644 · all geometry and textures generated in code', 0.018, 0.90)]


def esc(t):
    return t.replace('\\', '\\\\').replace(':', '\\:').replace("'", "’").replace('%', '\\%')


def cards(lines, t0, t1, H, fade=1.0):
    """drawtext filters for a centred card shown from t0 to t1 (seconds) with fades."""
    a = (f"if(lt(t,{t0}),0,if(lt(t,{t0 + fade}),(t-{t0})/{fade},if(lt(t,{t1 - fade}),1,"
         f"if(lt(t,{t1}),({t1}-t)/{fade},0))))")
    out = []
    for text, size, y in lines:
        fs = int(H * size)
        out.append(f"drawtext=fontfile='{FONT}':fontcolor=0xF2E6CC:fontsize={fs}:text='{esc(text)}':"
                   f"x=(w-text_w)/2:y=h*{y}-text_h/2:alpha='{a}':shadowcolor=black@0.6:shadowx=2:shadowy=2")
    return out


def caption(zh, en, t0, t1, H, fade=0.8):
    """Place and hour, small, low on the left."""
    a = f"if(lt(t,{t0:.2f}),0,if(lt(t,{t0 + fade:.2f}),(t-{t0:.2f})/{fade},if(lt(t,{t1 - fade:.2f}),1,if(lt(t,{t1:.2f}),({t1:.2f}-t)/{fade},0))))"
    return [f"drawtext=fontfile='{FONT}':fontcolor=0xEFE6D2:fontsize={int(H * size)}:text='{esc(text)}':x=h*0.075:y=h*{y}:alpha='0.9*({a})':"
            f"shadowcolor=black@0.7:shadowx=1:shadowy=1" for text, size, y in ((zh, 0.030, 0.868), (en, 0.0195, 0.915))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames')
    ap.add_argument('out')
    ap.add_argument('--size', default='')
    ap.add_argument('--crf', type=int, default=16)
    ap.add_argument('--codec', default='libx264')
    ap.add_argument('--no-titles', action='store_true')
    ap.add_argument('--no-captions', action='store_true')
    ap.add_argument('--audio', default='')
    ap.add_argument('--grain', type=float, default=5.0)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.frames, 'shots.json')))
    fps, step, handle = meta['fps'], meta['step'], meta['handle']
    ext = 'png' if any(f.endswith('.png') for f in os.listdir(a.frames)) else 'exr'
    tmp = tempfile.mkdtemp(prefix='fc_cut_')
    inputs, chains = [], []
    total = 0.0
    offsets, captions = [], []
    for i, s in enumerate(meta['shots']):
        d = os.path.join(tmp, f's{i:02d}')
        os.makedirs(d)
        k = 0
        for f in range(s['first'], s['first'] + s['n']):
            if (f - 1) % step:
                continue
            src = os.path.join(a.frames, f'f_{f:04d}.{ext}')
            if not os.path.exists(src) or os.path.getsize(src) == 0:
                continue
            os.symlink(os.path.abspath(src), os.path.join(d, f'{k:05d}.{ext}'))
            k += 1
        if k == 0:
            print('missing frames for', s['name'])
            continue
        inputs += ['-framerate', f'{fps / step}', '-i', os.path.join(d, f'%05d.{ext}')]
        idx = len(inputs) // 4 - 1
        f = f'[{idx}:v]'
        if step > 1:
            f += f'minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,'
        f += f'fps={fps},format=yuv444p,setpts=PTS-STARTPTS[v{idx}]'
        chains.append(f)
        captions.append(s.get('caption'))
        offsets.append(s['nominal'] / fps)
    n = len(chains)
    fc = chains[:]
    cur = '[v0]'
    t = 0.0
    dis = handle / fps
    for j in range(1, n):
        t += offsets[j - 1]
        fc.append(f'{cur}[v{j}]xfade=transition=fade:duration={dis:.3f}:offset={t - 0.0:.3f}[x{j}]')
        cur = f'[x{j}]'
    total = sum(offsets)
    post = []
    if a.size:
        w, h = a.size.lower().split('x')
        post.append(f'scale={w}:{h}:flags=lanczos')
        H = int(h)
    else:
        H = 2160
    if not a.no_titles and os.path.exists(FONT):
        post += cards(TITLE, 1.0, 7.0, H)
        post += cards(END, total - 8.5, total - 0.6, H)
    if not a.no_captions and os.path.exists(FONT):
        t0 = 0.0
        for j, (cap, sec) in enumerate(zip(captions, offsets)):
            if cap:
                b = t0 + (8.4 if j == 0 and not a.no_titles else 1.5)             # (the first waits for the title to go)
                post += caption(*cap, b, min(b + 5.5, t0 + sec - 0.4 - (8.5 if j == n - 1 and not a.no_titles else 0.0)), H)
            t0 += sec
    if a.grain > 0:
        post.append(f'noise=alls={a.grain:.0f}:allf=t')
    post.append(f'fade=t=in:st=0:d=1.2,fade=t=out:st={total - 1.2:.2f}:d=1.2,format=yuv420p')
    fc.append(f'{cur}{",".join(post)}[vout]')
    cmd = ['ffmpeg', '-y'] + inputs
    if a.audio and os.path.exists(a.audio):
        cmd += ['-i', a.audio]
    cmd += ['-filter_complex', ';'.join(fc), '-map', '[vout]']
    if a.audio and os.path.exists(a.audio):
        cmd += ['-map', f'{len(inputs) // 4}:a', '-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += ['-c:v', a.codec, '-crf', str(a.crf), '-preset', 'slow', '-r', str(fps), '-movflags', '+faststart', a.out]
    print(' '.join(cmd[:6]), '...', f'({n} shots, {total:.1f}s)')
    try:
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
