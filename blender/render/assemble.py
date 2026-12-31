"""Cut the rendered frames into the film: per-shot sequences, cross-dissolves through the
render handles, optional motion interpolation (for 12 fps previews), title and end cards, a small
caption with the place and the hour at the start of every shot, light film grain and the ambient soundtrack, encoded with ffmpeg.

  python render/assemble.py <frames_dir> <out.mp4> [--size 3840x2160] [--crf 16] [--codec libx265]
                            [--no-titles] [--no-captions] [--audio render/soundtrack.wav] [--keep-parts]

Reads <frames_dir>/shots.json written by render_film.py, and each shot either as pictures or as the video that inbetween.py --pack
makes of them.  The film is encoded shot by shot, each part from one cut to the next, and the parts are joined without encoding them
again: what is finished is kept beside the film (<out>.parts), so a run that was cut short goes on where it was with the same command.
Needs ffmpeg and, for the lettering, Pillow and the Noto Serif CJK fonts (without them the film is cut without it).
"""
import os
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
         ('崇禎十七年正月十五　公元一六四四年二月二十二日', 0.0245, 0.16, 0.019, 1.0)]
END = [('三個月後，李自成兵敗西撤，焚燬宮闕。', 0.036, 0.12, 0.0, 1.0),
       ('Three months later the retreating rebel army set the palace on fire.', 0.0235, 0.03, 0.020, 0.95),
       ('A reconstruction of the Ming palace as it stood from 1627 to 1644 · every shape and texture made in code', 0.0165, 0.03, 0.030, 0.75)]


def lettering(lines, H, centred, bed=0.0, under=0):
    """Lines of text as a picture of their own: letter-spaced, cream, on a soft shadow, so that they can be read on snow
    (bed: how much the picture is darkened round them as well, fading out without an edge; under: from which line on)."""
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
        w, top = max(q[2] for q in set_[under:]), pad + set_[under][3]
        left = pad + ((width - w) / 2 if centred else 0)
        ImageDraw.Draw(field).rectangle((left - out_, top - out_ // 2, left + w + out_, size[1] - pad + out_ // 2), fill=int(255 * bed))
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


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', '-i', path], capture_output=True, text=True, check=True)
    return [int(v) for v in out.stdout.strip().split(',')[:2]]


def sources(folder, meta, tmp):
    """The shots that are there: {src: a video or a row of pictures, n: frames up to the next cut, cap: its caption}."""
    out = []
    ext = 'png' if any(f.endswith('.png') for f in os.listdir(folder)) else 'exr'
    for i, s in enumerate(meta['shots']):
        src = os.path.join(folder, s['name'] + '.mkv')
        if not os.path.exists(src):
            d, k = os.path.join(tmp, f's{i:02d}'), 0
            os.makedirs(d)
            for f in range(s['first'], s['first'] + s['n'], 1):
                p = os.path.join(folder, f'f_{f:04d}.{ext}')
                if (f - 1) % meta['step'] == 0 and os.path.exists(p) and os.path.getsize(p):
                    os.symlink(os.path.abspath(p), os.path.join(d, f'{k:05d}.{ext}'))
                    k += 1
            if not k:
                print('missing frames for', s['name'])
                continue
            src = os.path.join(d, f'%05d.{ext}')
        out.append({'src': src, 'name': s['name'], 'n': s['nominal'], 'cap': s.get('caption')})
    return out


def cards(a, shots, fps, H, tmp):
    """The lettering, each as (picture, x, y, from, to, fade), in seconds of the film: title and end card stand in the empty sky of the
    first and the last shot, the captions low on the left."""
    text, start = [], [sum(s['n'] for s in shots[:j]) / fps for j in range(len(shots) + 1)]
    if not os.path.exists(FONT % 'Bold'):
        return text

    def card(im, *rest):
        p = os.path.join(tmp, f'text_{len(text):02d}.png')
        im.save(p)
        text.append((p, *rest))
    if not a.no_titles:
        for lines, y, t0, t1, bed in ((TITLE, 0.062, 1.0, 7.4, 0.5), (END, 0.055, start[-1] - 8.6, start[-1] - 0.7, 0.0)):
            im, pad = lettering(lines, H, True, bed, len(lines) - 1)            # (the last line of the title stands before the snowy town)
            card(im, '(W-w)/2', int(y * H) - pad, t0, t1, 1.2)
    for j, s in enumerate(shots if not a.no_captions else ()):
        if s['cap']:
            b = start[j] + (8.4 if j == 0 and not a.no_titles else 1.5)           # (the first waits for the title to go)
            im, pad = lettering([(s['cap'][0], 0.032, 0.14, 0.0, 1.0), (s['cap'][1], 0.0212, 0.03, 0.007, 1.0)], H, False, 0.5)
            last = 8.6 if j == len(shots) - 1 and not a.no_titles else 0.0
            card(im, int(0.075 * H) - pad, int(0.862 * H) - pad, b, min(b + 5.5, start[j + 1] - 0.4 - last), 0.8)
    return text


def piece(a, shots, j, meta, text, sheet, size, out):
    """Encode the film from the beginning of shot j to the next cut: ffmpeg's arguments.  The dissolve out of the shot before belongs to it."""
    fps, step, handle = meta['fps'], meta['step'], meta['handle']
    s, t0 = shots[j], sum(q['n'] for q in shots[:j]) / fps
    n, W, H = s['n'], *size
    inputs, fc = [], []
    even = f'settb=1/{fps},setpts=N,fps={fps}'

    def clip(q, name, first=0):                               # a shot from its frame `first` on
        k = inputs.count('-i')
        if q['src'].endswith('.mkv'):                         # (sought half a frame early: the stamps in the file are whole milliseconds)
            inputs.extend((['-ss', f'{(first - 0.5) / fps:.4f}'] if first else []) + ['-i', q['src']])
            fc.append(f'[{k}:v]{even},{YUV}[{name}]')
            return
        inputs.extend(['-framerate', f'{fps / step}', '-i', q['src']])
        smooth = f',format=yuv444p,minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv444p10le' if step > 1 else ''
        fc.append(f'[{k}:v]{YUV}{smooth},trim=start_frame={first},{even}[{name}]')

    def still(path, how):                                     # a picture held as long as it is wanted (and read only once)
        inputs.extend(['-i', path])
        return f'[{inputs.count("-i") - 1}:v]{how},loop=loop=-1:size=1:start=0,{even}'
    clip(s, 'own')
    cur = '[own]'
    if j and handle:
        clip(shots[j - 1], 'left', shots[j - 1]['n'])
        fc.append(f'[left]trim=end_frame={handle}[gone];[gone][own]xfade=transition=fade:duration={handle / fps:.6f}:offset=0[mixed]')
        cur = '[mixed]'
    fc.append(f'{cur}trim=end_frame={n}{f",scale={W}:{H}:flags=lanczos" if a.size else ""}[t0]')
    k = 0
    for (p, x, y, b, e, fade) in text:
        b, e = b - t0, e - t0
        if e <= 0 or b >= n / fps or e - b < 2 * fade:
            continue
        cut = f',trim=start={-b:.3f},setpts=PTS-STARTPTS' if b < 0 else ''
        fc.append(still(p, YUV.replace('yuv444', 'yuva444')) + f',trim=duration={e - b:.3f},fade=t=in:st=0:d={fade}:alpha=1,fade=t=out:st={e - b - fade:.3f}:d={fade}:alpha=1{cut},setpts=PTS+{max(b, 0.0):.3f}/TB[c{k}]')
        fc.append(f"[t{k}][c{k}]overlay=x={x}:y={y}:format=yuv444p10:eof_action=pass:enable='between(t,{max(b, 0.0):.3f},{e:.3f})'[t{k + 1}]")
        k += 1
    cur = f'[t{k}]'
    if sheet:
        at = lambda v, w: f"'if(eq(n,0)*lt({v},2),st(1,{1 + 7 * j})*0)+2*floor(random({v})*{w}/2)'"
        fc.append(still(sheet, YUV) + f",trim=end_frame={n},crop={W}:{H}:x={at(1, '(iw-ow)')}:y={at(2, '(ih-oh)')}[grain]")
        fc.append(f'{cur}[grain]blend=c0_mode=grainmerge:c1_mode=normal:c2_mode=normal[g]')
        cur = '[g]'
    ends = ('fade=t=in:st=0:d=1.2,' if j == 0 else '') + (f'fade=t=out:st={n / fps - 1.2:.2f}:d=1.2,' if j == len(shots) - 1 else '')
    fc.append(f'{cur}{ends}format={"yuv420p10le" if a.codec == "libx265" else "yuv420p"}[vout]')
    return (['ffmpeg', '-y', '-v', 'error', '-stats'] + inputs + ['-filter_complex', ';'.join(fc), '-map', '[vout]', '-frames:v', str(n), '-c:v', a.codec, '-crf', str(a.crf), '-preset', a.preset, '-r', str(fps)]
            + ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv'] + (['-tag:v', 'hvc1', '-x265-params', 'log-level=error'] if a.codec == 'libx265' else []) + [out])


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
    ap.add_argument('--keep-parts', action='store_true')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.frames, 'shots.json')))
    tmp, parts = tempfile.mkdtemp(prefix='fc_cut_'), a.out + '.parts'
    os.makedirs(parts, exist_ok=True)
    try:
        shots = sources(a.frames, meta, tmp)
        size = tuple(int(v) for v in a.size.lower().split('x')) if a.size else probe(shots[0]['src'].replace('%05d', '00000'))
        text, sheet = cards(a, shots, meta['fps'], size[1], tmp), ''
        if a.grain > 0:
            sheet = os.path.join(tmp, 'grain.png')
            grain(sheet, *size, a.grain)
        made = []
        for j, s in enumerate(shots):
            p = os.path.join(parts, f'{j:02d}_{s["name"]}.mp4')
            cmd = piece(a, shots, j, meta, text, sheet, size, p[:-4] + '.new.mp4')
            # a part made before is used again if it was made in the same way from the same videos
            key = json.dumps([[c.replace(tmp, '') for c in cmd], [[os.path.getsize(q['src']), int(os.path.getmtime(q['src']))] for q in shots[max(j - 1, 0):j + 1] if os.path.exists(q['src'])]])
            note = p[:-4] + '.json'
            if not (os.path.exists(p) and os.path.exists(note) and open(note).read() == key):
                print(f'{s["name"]}: {s["n"]} frames', flush=True)
                subprocess.run(cmd, check=True)
                os.replace(p[:-4] + '.new.mp4', p)
                with open(note, 'w') as fh:
                    fh.write(key)
            made.append(p)
        with open(os.path.join(tmp, 'list.txt'), 'w') as fh:
            fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in made)
        sound = ['-i', a.audio] if a.audio and os.path.exists(a.audio) else []
        cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt')] + sound + ['-map', '0:v', '-c:v', 'copy']
        cmd += (['-map', '1:a', '-c:a', 'aac', '-b:a', '192k', '-shortest'] if sound else []) + (['-tag:v', 'hvc1'] if a.codec == 'libx265' else []) + ['-movflags', '+faststart', a.out]
        subprocess.run(cmd, check=True)
        print(f'{a.out}: {len(shots)} shots, {sum(s["n"] for s in shots) / meta["fps"]:.1f} s')
        if not a.keep_parts:
            shutil.rmtree(parts)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
