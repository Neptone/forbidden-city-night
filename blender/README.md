# The Forbidden City, Lantern Festival 1644 — Blender reconstruction

A night-time reconstruction of the Ming palace (c. 1627–1644, before the fire of June 1644)
built entirely from Python. Every building, ornament, texture, person and sound is generated
in code (Blender 5.x `bpy` + numpy + PIL). Nothing is downloaded, scanned or modelled by hand.

See [RESEARCH.md](RESEARCH.md) for the historical sources, the Ming-vs-Qing differences that
were modelled, and the list of assumptions, and [FILM.md](FILM.md) for the film shot by shot: what in each picture is
on record and what was staged.

## What is in the scene

- **Axis**
  - The city's front gate, 正陽門, with its barbican, arrow tower, side gates and two chapels, and the brick city wall
    running on to both sides with bastions and watch huts.
  - From there the full central axis: 大明門, the 千步廊, 承天門, 端門 and 午門.
  - The outer court: 皇極門, the three-tier 三台 with 皇極殿 / 中極殿 / 建極殿.
  - The inner court: 乾清門, 乾清宮 / 交泰殿 / 坤寧宮.
  - 宮後苑, with 欽安殿 behind its wall and brick gate of 1535, and 玄武門, then 萬歲山.
- **Around the axis**
  - Walls and corner towers; the frozen moat between its stone banks, blown half clear of snow; the inner and
    outer Golden Water rivers in their channels, with their bridges.
  - The walled yard between the moat and 萬歲山, with its three gates.
  - 太廟 and 社稷壇.
  - The ministries on either side of the 千步廊, in walled compounds in their recorded order (`fc/yamen.py`), tiled
    houses with ridges, lattice windows and smoking chimneys among old trees, and a night market on the 棋盤街 inside the 正陽門, with rutted streets and people walking about.
  - The quarters east and west of the axis, some 700 halls laid out in the order of the memoir.
  - The western park with its frozen lakes, round fort and bridges, seen from the air.
  - The storehouse yards of the Imperial City, and about 18 000 courtyard houses beyond it.
- **Ming buildings that no longer stand** (`fc/ming.py`, after an eyewitness memoir; see RESEARCH.md)
  - Sloping galleries beside 皇極殿 down to 中左門 / 中右門; 後左門 / 後右門; 雲臺門 on the terrace
    behind 建極殿; closed passages joining the halls; corner towers of the gallery court.
  - 日精門 / 月華門, 昭仁殿 / 弘德殿; 文華殿 and 武英殿 in walled courts of their own.
  - 闕左門 / 闕右門, and the 36 guard huts between the wall and the moat.
- **Details**
  - Hall generator (`fc/hall.py`): bay grids, columns, 斗栱 rings, lattice doors. The doors of 皇極殿, which the camera
    comes close to, are carved: 三交六椀 lattice of real depth with paper behind it, gilt copper plates, dragon boards
    (`fc/doors.py`).
  - Painted beams: 和璽-type dragon painting and Ming 旋子 painting.
  - Roofs (`fc/roof.py`): curved 庑殿 / 歇山 / 攢尖 / 盝頂 roofs with ridge beasts and 正吻.
  - 須彌座 terraces with balustrades and 螭首 spouts.
  - Stairs with nosed treads, darker risers and 垂帶 balustrades ending in 抱鼓石; the
    三台 flights cascade onto projecting landings; carved 御路 slabs (cloud dragon over
    海水江崖).
  - 柱礎 column bases, 團龍 door panels, 平板枋 cloud bands.
  - Guardian lions sculpted in the round (`fc/sculpt.py`): stone before 承天門, bronze before 皇極門, and the two
    gilded ones the memoir names outside 乾清門. Bronze water vats with their winter fire baskets lit.
- **Festival**
  - About 2 000 lanterns and lamp stands.
  - The 鰲山 lantern mountain in the 午門 forecourt (`fc/aoshan.py`), after two Ming scrolls: a timber base with three
    arched passages (six doorways) and four stages above it, covered in pine boughs, with some 170 lanterns of many
    kinds, the Eight Immortals and haloed deities on lit terraces before painted silk screens, lamp smoke and a
    summit pavilion.
  - A seven-storey archway of painted silk lanterns before 乾清宮.
  - Officials in Ming 常服 and winter hats, talking, pointing and warming their hands, eunuch attendants, 大漢將軍 guards,
    lantern processions, the night watch on its rounds. Their robes are cut from the flat Ming pattern
    and draped by cloth simulation (`fc/cloth.py`).
- **Snow**
  - A day's fresh fall. On every roof it lies as a layer with real thickness: deep and smooth low on the slope, thin toward
    the ridge, where the rows of tiles come through it, its edge hanging ragged over the eave, no two roofs alike.
  - Drifts, shovelled banks along the swept ways, snow on every step and ledge, loaded trees.
  - Boot prints and churned snow where people have walked, and worn ways from every door in the side courts to
    its gate. The ways across the great courts are drawn step by step: some 160 000 footsteps of single walkers in a
    map of their own (`fc/snowmap.py`, 10 cm to the pixel). Near every low camera the trodden snow is a real surface
    (`relief` in `fc/tracks.py`), so that lamps and moon rake over it.
- **Trees**
  - Pines, bare elms and locust trees, young cypresses, and the old cypresses of the palace garden (古柏): leaning,
    half-dead trunks with bare antlers and a few clouds of green (`fc/dressing.py`, `proto_ancient`).
- **Light**
  - One night under the full moon of 22 February 1644. Each shot has a clock time and the moon stands where it
    stood then (computed; see RESEARCH.md): in the east on the way up the axis, high in the south at 23:00 on
    the porch of the great hall, low in the west at the end.
  - Lanterns are the key light at ground level; the moon fills. In the last shot it is setting, yellow and weak, and
    the first light of the day comes up in the east.
  - The halls of the axis are hung with lanterns on both faces, and the watch is on its rounds. The long lanes are
    dark: their street lamps had been taken away before 1644 (see RESEARCH.md).
  - Stars and cirrus; lantern light that actually lights the buildings.
  - Hue-preserving tone curve, mist, bloom. The grade knows what a surface is (it reads the colour pass): snow goes
    neutral and then blue as the lamplight thins, lacquer stays red beside a lamp, glaze keeps its amber.

## Building the scene

It needs a Python with `bpy` 5.x, numpy and Pillow (`pip install bpy numpy pillow`), and two font packages of Debian or
Ubuntu: `fonts-noto-cjk` for the film's titles, and `fonts-arphic-ukai` for the name boards, which are written with a brush
(without it they are printed). `/opt/bpyenv/bin/python` below stands for that Python.

```bash
/opt/bpyenv/bin/python build.py --out cache/fc_full.blend
```

About seven and a half minutes and 12.8 GB of memory on 4 CPU cores (the peak is the snow map, which looks at everything that can shade the
ground; it is taken in three lengths, `LENGTHS` in `fc/snowmap.py`, and more of them need less memory); the saved `.blend` is about 1.9 GB and is not committed. The first build also drapes the 35 cloth
figures, which takes about half an hour on four cores; they are kept in `cache/cloth/`. To run that step on its own:

```bash
/opt/bpyenv/bin/python fc/cloth.py all
```

Use `--lod lite` to skip the city for faster ground-level work.

## Rendering the film

The tour is 11 shots, 180 s at 24 fps (`fc/shots.py`). Each shot carries 12 extra handle
frames for cross-dissolves, so the render range is 4 440 frames.

```bash
# 4K master on NVIDIA GPUs (frames already rendered are skipped; machines can share the folder)
blender -b cache/fc_full.blend -P render/render_film.py -- --out frames_4k --res 3840x2160 --spp 128 --device OPTIX
python render/soundtrack.py render/soundtrack.wav
python render/assemble.py frames_4k film_4k.mp4 --codec libx265 --crf 16 --audio render/soundtrack.wav

# without a GPU: render one frame a second, make the others from them, shot by shot, and cut the film
python render/make_film.py --blend cache/fc_full.blend --out film --res 3840x2160 --spp 4    # needs opencv-python-headless and numba
```

(One a second: in the first shot and the last, seen from far off, every 36 and 48 frames will do; `--keys N` sets the same for all.)

`make_film.py` can be stopped at any moment and started again with the same command: at most one key frame or one second of
film is lost. It looks over every finished shot (`render/check.py`): where a patch of the picture jumps from one frame to the
next, it renders one more key frame in that gap (`render_film.py --also`) and makes the seconds round it again. It runs these
three in turn for every shot, which can also be used by themselves:

```bash
python render/render_film.py --blend cache/fc_full.blend --out keys --res 1280x720 --spp 12 --keys 24 --men 8
python render/inbetween.py keys frames --pack
python render/assemble.py frames film.mp4 --audio render/soundtrack.wav
```

`inbetween.py` does not blur one picture into the next. Each key frame is saved with its depth and the path of the
camera, so every pixel can be put where it belongs at the moments between; what one key frame could not see comes from
the next, and where the camera uncovers much at once `render_film.py` adds key frames by itself (`--unseen`). Some places are
in neither: the corner of a roof close to the camera hid them in the one, and by the next they have left the picture. They are
looked for between every two key frames and rendered by themselves, a few per cent of a picture each (`--no-patches` does without
them; `inbetween.py` says how much is still missing). People who
walk are cut out with soft edges; for each of their pixels it is known which point of the body it shows and how the
stride moves it, so legs and hems swing as they would in a rendered frame. In a second, though, a stride shows sides of a
walker that neither key frame has seen, and the lantern in his hand lights other snow. So `--men 8` renders the part of the
picture round people near the camera every eighth frame as well - those who walk, and those who stand so near that they take up a
good part of its height (a third of the picture in the shot behind the procession, and next to nothing elsewhere) - and they,
with the light about them, are taken from there. Those who stand near the
camera are not statues either: they sway, shift their weight and look about them (`fc/people.py`, `alive`), and are carried from
key frame to key frame in the same way. A fire is another one in every frame, so key frames are rendered with the flames put out,
and `render/fires.py` draws them into the finished frames, tube by tube along the same lines of sight as the material in the
scene, and lets their light waver on what stands about them. Last, everything is smeared along its way for as long as a film
camera's shutter is open (`--shutter 0.5`; 0 for none). `tests/t_between.py` compares such frames with really rendered ones: 33.3 dB
in its small court, where a plain cross-fade reaches 23.1. `tests/t_fire.py` does the same for a brazier and the men about it (32.6 to 37 dB).

`--shots S04,S05` renders single shots; `--frames 1200-1300` renders a range. A run that was cut short can be started
again with the same command: finished frames are kept, and empty ones it left behind are rendered again after an hour
(`--stale 0`: at once, when nobody else works in the folder). After a change to the camera, light or grade in
`fc/shots.py` or `fc/look.py`, `--rebake` uses it without building the scene again.

Every shot is rendered by a process of its own, from a copy of the scene stripped of what it cannot see (`fc/cull.py`: whole
objects, single boot prints out of 220 000, tiles and folds finer than a pixel): 7 to 10 GB of memory instead of
more than 14. `--whole` keeps everything. A 4K picture would still not fit beside the scene
in 16 GB, so without a GPU it is rendered in strips (`--strips`; three for 4K, more where the scene of a shot is a heavy one) whose raw layers go to disk; a last process,
which knows nothing of the scene, joins and grades them (`render/strips.py`; ten seconds for a 4K frame, the dark corners of the
picture being blurred once and not for each). `--keep-raw` keeps the layers, so that a changed
grade costs seconds a frame and no rendering. `assemble.py` adds a title and an end card and, at
the start of each shot, a small caption with the place and the hour; `--no-titles` and `--no-captions` leave
them out. `--grain 2.2` sets the film grain, `--size 3840x2160` scales the cut. It encodes the film shot by shot and joins the parts, so that
the same command goes on where a run was cut short.

### Render cost (measured on this machine, estimated for GPUs)

Measured on 4 CPU cores at 2.1 GHz with 16 GB of memory:

- The film was rendered at 3840×2160 with 3 samples and the denoiser: 205 whole key frames, 130 smaller pictures of the part round
  people near the camera, 377 small patches for ground that no key frame shows. The other frames were made by `inbetween.py`.
- A key frame takes 3 to 5 minutes, one second or so for each frame between them.
- The eleven shots took 17.5 hours in all, from 58 minutes (the first) to 2 h 14 min (over the Meridian Gate). Shots with large
  crowds or roofs close by hold up to 12.8 GB of memory.
- Two faults of so few samples were painted out by hand in the key frames, and a fresh render will show them again: streaks on the
  far hills in the first shot, where the denoiser smeared faint moonlight, and a small false shadow on an eave in the ninth. More samples
  should lessen the first.

| Target | Per picture | The whole film |
|---|---|---|
| **4K from key frames (`make_film.py`, 3 samples), 4 CPU cores** | 3 to 5 min for a key frame, about 1 s for each of the others | 17.5 h, measured, without the final cut |
| 1080p, every frame rendered, 32 samples, 4 CPU cores | about 7 min | about 3 weeks |
| 4K, every frame rendered, 64 samples, one RTX 4090 (OptiX, estimated at 30 to 50 times these 4 cores) | 70 to 110 s | 85 to 140 h |
| 4K from key frames, 128 samples, the same card (estimate) | 140 to 230 s | 10 to 16 h |

## Layout

| Path | Contents |
|---|---|
| `fc/core.py` | Mesh builder, primitives, geometry-nodes instancing |
| `fc/site.py` | Plan of the palace and the southern approach, all buildings placed |
| `fc/hall.py`, `fc/roof.py`, `fc/parts.py` | Timber halls, roofs, terraces, railings, stairs, gate platforms |
| `fc/doors.py` | The carved lattice doors of the great hall |
| `fc/mats.py`, `fc/tex.py` | Shader materials and procedurally drawn textures (beam painting, lattices, plaques, moon) |
| `fc/ming.py` | Ming buildings that no longer stand, the lantern archway, the trodden paths |
| `fc/yards.py` | The palace quarters east and west of the axis, after the memoir |
| `fc/xiyuan.py` | The western park: lakes, island, round fort, bridges |
| `fc/dressing.py` | Lanterns, lights, lamp stands, masts, braziers, trees, smoke |
| `fc/caifang.py` | Festival archways of timber, silk and pine, and the seven-storey one before 乾清宮 |
| `fc/aoshan.py` | The lantern mountain |
| `fc/snowmap.py` | Sun, shelter and footfall maps that shape the snow, and its drifts |
| `fc/banks.py` | Shovelled snow banks and loose lumps along the swept ways |
| `fc/tracks.py` | Boot prints as real hollows in the loose snow, appearing as people walk (on beaten roads the ground is printed: `trodden_texture` in `fc/tex.py`, `_footprints` in `fc/mats.py`) |
| `fc/ornament.py` | Glazed roof ornaments sculpted in relief: ridge dragons, roof beasts, corner dragon heads |
| `fc/sculpt.py` | Sculpture from blended solids: the guardian lions and the snow that lies on them |
| `fc/dragon.py` | The five-clawed dragon, clouds and pearl, drawn for beams, doors and slabs |
| `fc/cloth.py` | Robes cut from the Ming pattern and draped on posed bodies by cloth simulation |
| `fc/figures.py` | Heads, hands, hats, belts, armour and boots of the people |
| `fc/people.py` | Where everyone stands and walks: groups, guards, processions, the watch |
| `fc/courts.py` | What stands about in a court seen from the air: swept ways, heaps of snow, carts, firewood, wells, sheds, flagpoles |
| `fc/city.py` | Inner-city courtyard houses, the Imperial City wall, palace compounds |
| `fc/env.py`, `fc/look.py` | Sky, moon, render settings, compositor, look parameters |
| `fc/shots.py` | The 11-shot camera tour: paths, the moon and light of each shot, captions |
| `fc/cull.py` | What a shot can see: strips the scene for it before rendering, and thins every mesh to the detail the shot can show (`FINE`: as for a picture that many pixels wide) |
| `render/` | `make_film.py` the whole film on one machine, `render_film.py` the frames, `strips.py` 4K frames in little memory, `inbetween.py` the frames between key frames, `fires.py` the flames in them, `check.py` looks for jumps in a finished shot, `assemble.py` cut and encoding, `soundtrack.py` the sound |
| `tests/` | `t_piece.py` one object (`aoshan`, `figures row=a`, `mast`, `lantern`, `carving` …), `t_cloth.py` a draped robe in clay, `t_site.py` part of the palace (`what=wumen,moat,people …`), `t_review.py` the eight review angles, each a moment of the film (`raw=1` saves the layers before the grade, `whole=view` keeps what the stripping would remove), `t_grade.py` tries grades on such layers in a second, `t_film.py` stills from the tour, `t_path.py` what the camera comes close to on its way, `t_between.py` made frames against rendered ones, `t_fire.py` the same with a fire and three men |
