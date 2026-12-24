"""Cut the rendered frames into the film: per-shot sequences, cross-dissolves through the
render handles, optional motion interpolation (for 12 fps previews), title and end cards, a small
caption with the place and the hour at the start of every shot, light film grain and the ambient soundtrack, encoded with ffmpeg.

  python render/assemble.py <frames_dir> <out.mp4> [--size 3840x2160] [--crf 16] [--codec libx265]
                            [--no-titles] [--no-captions] [--audio render/soundtrack.wav]

Reads <frames_dir>/shots.json written by render_film.py, and each shot either as pictures or as the video that inbetween.py --pack
makes of them.  Needs ffmpeg and, for the lettering, Pillow and the
Noto Serif CJK fonts (without them the film is cut without it).
"""
import os
import sys
import json
import shutil
import argparse
import subprocess
import tempfile

FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-%s.ttc'
TC = 3                                  # the traditional Chinese face in that collection
# everything is done in ten bits and with the colour matrix of high-definition video, which players take for granted
YUV = 'scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le'

# (text, height as a share of the picture's, space between letters as a share of theirs, space above the line, strength)
TITLE = [('紫禁城 · 元宵', 0.082, 0.30, 0.0, 1.0),
         ('THE FORBIDDEN CITY AT THE LANTERN FESTIVAL', 0.0215, 0.26, 0.030, 0.95),
         ('崇禎十七年正月十五　公元一六四四年二月二十二日', 0.0215, 0.16, 0.017, 0.85)]
END = [('三個月後，李自成兵敗西撤，焚燬宮闕。', 0.036, 0.12, 0.0, 1.0),
       ('Three months later the retreating rebel army set the palace on fire.', 0.0235, 0.03, 0.020, 0.95),
       ('A reconstruction of the Ming palace as it stood from 1627 to 1644 · every shape and texture made in code', 0.0165, 0.03, 0.030, 0.75)]


def lettering(lines, H, centred, bed=0.0):
    """Lines of text as a picture of their own: letter-spaced, cream, on a soft shadow, so that they can be read on snow
    (bed: how much the picture is darkened round them as well, fading out without an edge)."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
    face = lambda h, bold: ImageFont.truetype(FONT % ('Bold' if bold else 'Regular'), max(int(round(H * h)), 8), index=TC)
    pad, set_, y, width = int((0.17 if bed else 0.05) * H), [], 0.0, 0.0
    for k, (text, h, track, above, a) in enumerate(lines):
        bold = os.path.exists(FONT % 'Bold') and (k == 0 or not os.path.exists(FONT % 'Regular'))
        ft = face(h, bold)
        x, at = 0.0, []
        for c in text:
            at.append((c, x))
            x += ft.getlength(c) + track * H * h * (0.6 if c in ' ·' else 1.0)
        w = x - track * H * h
        y += above * H
        set_.append((ft, at, w, y, a))
        y += 1.25 * H * h
        width = max(width, w)
    size = (int(width) + 2 * pad, int(y) + 2 * pad)
    ink = Image.new('L', size, 0)
    for ft, at, w, y, a in set_:
        one = Image.new('L', size, 0)
        g = ImageDraw.Draw(one)
        x0 = pad + ((width - w) / 2 if centred else 0)
        for c, x in at:
            g.text((x0 + x, pad + y), c, font=ft, fill=int(255 * a))
        ink = ImageChops.lighter(ink, one)
    near, wide = ink.filter(ImageFilter.GaussianBlur(0.0022 * H)), ink.filter(ImageFilter.GaussianBlur(0.013 * H))
    shade = Image.eval(ImageChops.add(near.point(lambda v: min(255, int(1.1 * v))), wide.point(lambda v: min(255, int(1.5 * v)))), lambda v: int(0.72 * v))
    if bed:
        field, out_ = Image.new('L', size, 0), int(0.02 * H)
        ImageDraw.Draw(field).rectangle((pad - out_, pad - out_ // 2, size[0] - pad + out_, size[1] - pad + out_ // 2), fill=int(255 * bed))
        shade = ImageChops.screen(shade, field.filter(ImageFilter.GaussianBlur(0.045 * H)))
    out = Image.new('RGBA', size, (4, 6, 12, 0))
    out.putalpha(shade)
    out.alpha_composite(Image.merge('RGBA', [Image.new('L', size, v) for v in (243, 232, 208)] + [ink]))
    return out, pad


def grain(path, w, h, strength):
    """A sheet of film grain, larger than the picture: each frame is laid on another part of it.  Soft little clumps, in brightness
    only; the mean is what the blend below takes for nothing."""
    import numpy as np
    from PIL import Image
    r = np.random.default_rng(1644)
    a = r.normal(0, 1, (h + 480, w + 640)).astype(np.float32)
    k = min(0.24, 0.11 * h / 1080)                                          # (as wide on the screen whatever the size of the picture)
    for _ in range(2 if h > 1500 else 1):
        for ax in (0, 1):
            a = (1 - 2 * k) * a + k * (np.roll(a, 1, ax) + np.roll(a, -1, ax))
    a = a / a.std() * strength / 255 + (512 - 64) / 876
    Image.fromarray((np.clip(a, 0, 1) * 65535).astype(np.uint16)).save(path)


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
    ap.add_argument('--grain', type=float, default=2.2)            # its spread, in 255ths
    ap.add_argument('--preset', default='slow')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.frames, 'shots.json')))
    fps, step, handle = meta['fps'], meta['step'], meta['handle']
    ext = 'exr' if not any(f.endswith('.png') for f in os.listdir(a.frames)) else 'png'
    tmp = tempfile.mkdtemp(prefix='fc_cut_')
    inputs, chains = [], []
    total = 0.0
    offsets, captions = [], []
    for i, s in enumerate(meta['shots']):
        d = os.path.join(tmp, f's{i:02d}')
        os.makedirs(d)
        k, whole = 0, os.path.join(a.frames, s['name'] + '.mkv')
        for f in range(s['first'], s['first'] + s['n']) if not os.path.exists(whole) else ():
            if (f - 1) % step:
                continue
            src = os.path.join(a.frames, f'f_{f:04d}.{ext}')
            if not os.path.exists(src) or os.path.getsize(src) == 0:
                continue
            os.symlink(os.path.abspath(src), os.path.join(d, f'{k:05d}.{ext}'))
            k += 1
        if os.path.exists(whole):
            inputs += ['-r', f'{fps / step}', '-i', whole]
        elif k:
            inputs += ['-framerate', f'{fps / step}', '-i', os.path.join(d, f'%05d.{ext}')]
        else:
            print('missing frames for', s['name'])
            continue
        idx = len(inputs) // 4 - 1
        f = f'[{idx}:v]{YUV}'
        if step > 1:
            f += f',format=yuv444p,minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv444p10le'
        f += f',fps={fps},setpts=PTS-STARTPTS[v{idx}]'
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
    if a.size:
        W, H = (int(v) for v in a.size.lower().split('x'))
        fc.append(f'{cur}scale={W}:{H}:flags=lanczos[t0]')
    else:
        out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', '-i', inputs[3].replace('%05d', '00000')], capture_output=True, text=True, check=True)
        W, H = (int(v) for v in out.stdout.strip().split(',')[:2])
        fc.append(f'{cur}null[t0]')
    # title and end card stand in the empty sky of the first and the last shot; the captions low on the left
    text = []                                                                 # (picture, x, y, from, to, fade)
    can = os.path.exists(FONT % 'Bold')
    if not a.no_titles and can:
        for lines, y, t0, t1 in ((TITLE, 0.062, 1.0, 7.4), (END, 0.055, total - 8.6, total - 0.7)):
            im, pad = lettering(lines, H, True)
            text.append((im, '(W-w)/2', int(y * H) - pad, t0, t1, 1.2))
    if not a.no_captions and can:
        t0 = 0.0
        for j, (cap, sec) in enumerate(zip(captions, offsets)):
            if cap:
                b = t0 + (8.4 if j == 0 and not a.no_titles else 1.5)             # (the first waits for the title to go)
                im, pad = lettering([(cap[0], 0.032, 0.14, 0.0, 1.0), (cap[1], 0.0212, 0.03, 0.007, 1.0)], H, False, 0.5)
                text.append((im, int(0.075 * H) - pad, int(0.862 * H) - pad, b, min(b + 5.5, t0 + sec - 0.4 - (8.6 if j == n - 1 and not a.no_titles else 0.0)), 0.8))
            t0 += sec
    for k, (im, x, y, t0, t1, fade) in enumerate(text):
        p = os.path.join(tmp, f'text_{k:02d}.png')
        im.save(p)
        inputs += ['-loop', '1', '-framerate', str(fps), '-t', f'{t1 - t0:.3f}', '-i', p]
        fc.append(f'[{n + k}:v]{YUV.replace("yuv444", "yuva444")},fade=t=in:st=0:d={fade}:alpha=1,fade=t=out:st={t1 - t0 - fade:.3f}:d={fade}:alpha=1,setpts=PTS+{t0:.3f}/TB[c{k}]')
        fc.append(f"[t{k}][c{k}]overlay=x={x}:y={y}:format=yuv444p10:eof_action=pass:enable='between(t,{t0:.3f},{t1:.3f})'[t{k + 1}]")
    cur, more = f'[t{len(text)}]', len(text)
    if a.grain > 0:
        p = os.path.join(tmp, 'grain.png')
        grain(p, W, H, a.grain)
        inputs += ['-loop', '1', '-framerate', str(fps), '-t', f'{total:.3f}', '-i', p]
        fc.append(f"[{n + more}:v]{YUV},crop={W}:{H}:x='2*floor(random(1)*(iw-ow)/2)':y='2*floor(random(2)*(ih-oh)/2)'[grain]")
        fc.append(f'{cur}[grain]blend=c0_mode=grainmerge:c1_mode=normal:c2_mode=normal[g]')
        cur, more = '[g]', more + 1
    deep = 'yuv420p10le' if a.codec == 'libx265' else 'yuv420p'
    fc.append(f'{cur}fade=t=in:st=0:d=1.2,fade=t=out:st={total - 1.2:.2f}:d=1.2,format={deep}[vout]')
    cmd = ['ffmpeg', '-y'] + inputs
    if a.audio and os.path.exists(a.audio):
        cmd += ['-i', a.audio]
    cmd += ['-filter_complex', ';'.join(fc), '-map', '[vout]']
    if a.audio and os.path.exists(a.audio):
        cmd += ['-map', f'{n + more}:a', '-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += ['-c:v', a.codec, '-crf', str(a.crf), '-preset', a.preset, '-r', str(fps), '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
    cmd += (['-tag:v', 'hvc1'] if a.codec == 'libx265' else []) + ['-movflags', '+faststart', a.out]
    print(' '.join(cmd[:6]), '...', f'({n} shots, {total:.1f}s)')
    try:
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
