"""Look development parameters: sky, moon, exposure, fog, glare and lantern power.
Applied at build time and re-applicable to a saved scene (tests/t_review.py look.key=value)."""
import math
import bpy
from . import env, mats

LOOK = dict(
    # a clear, frosty night under a full moon on fresh snow - the brightest kind of night there is: the moon fills, blue
    # and even, the sky keeps shadowed snow readable, the horizon is pale with moonlit haze; and wherever there are lanterns
    # they outshine it all by a good deal, as real ones do, in pools of their own
    sky=0.273, sky_cam=1.935, hor=(0.046, 0.070, 0.118), zen=(0.012, 0.021, 0.052), glow=(0.012, 0.0055, 0.0015), stars=7.0,
    star_cut=0.985, moon_glow=0.25, hor_band=2.0, dawn=0.0, dawn_sun=0.0, fill=1.0,
    clouds=0.35, moon=1.12, moon_col=(0.6, 0.76, 1.0), exposure=0.8, mist_start=40.0, mist_depth=3400.0, mist_falloff='LINEAR',
    # haze (env.haze_group): loss per kilometre in the clear air, and in the smoke lying on the city
    # (at the ground; it thins to a third in haze_top metres)
    # (haze_mist: in the frost mist outside the walls, for the views from above; set shot by shot, see shots.SKY)
    haze_air=0.17, haze_low=0.62, haze_top=15.0, haze_mist=0.0,
    # fog None: the haze takes the colour of the horizon sky as the camera sees it, so the far
    # city fades into the sky with no line where the ground ends
    fog=None, fog_max=1.0, fog_gain=1.02, glare=0.85, halo=0.6, vignette=0.36,
    # night vision: what is dim loses its colour toward blue, so lamplight dying away on snow turns blue, not brown,
    # and red walls out of the lamps' reach go nearly black
    shadow_desat=0.8, amber=0.75, pale=0.4, lacquer=1.0, snow_cool=0.9, snow_pale=0.58, snow_two=1.0, desat_lo=0.015, desat_hi=0.15, desat_tint=(0.74, 0.93, 1.26),
    lantern=5.0, door=0.54, wash=1.4, lamp_pale=0.6, moon_az=env.MOON_AZ, moon_el=env.MOON_EL,
    # hue-preserving tone map: vermilion and red silk stay deep red under flame light instead of
    # going salmon-pink the way AgX takes bright reds; lantern lights are cut above the horizontal
    # lantern lights are points: the silk walls pass light upward too, so the brackets and painted
    # beams over a hanging lantern are lit from below (lan_spot > 0 cuts them off as a spot)
    view='Khronos PBR Neutral', vlook='None', lan_spot=0.0, lan_blend=0.3,
)


def _f(v):
    if isinstance(v, str) and (',' in v or '/' in v):
        return tuple(float(x) for x in v.replace('/', ',').split(','))
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


# judged on the film's views with the light of each kind of lamp laid in by itself (tests/t_grade.py g_hall=1.7 ...)
LEVELS = {'hill': 1.15, 'men': 0.53, 'market': 1.8, 'row': 2.1, 'fire': 1.7, 'hall': 4.4, 'door': 2.1, 'post': 1.9, 'mast': 0.52, 'glow': 1.7, 'arch': 2.4}


def apply(**over):
    P = dict(LOOK)
    P.update({k: _f(v) for k, v in over.items()})
    if P['fog'] is None:
        g = P['sky'] * P['sky_cam']
        P['fog'] = tuple((h * P['hor_band'] + w) * g * P['fog_gain'] for h, w in zip(P['hor'], P['glow']))
    sc = bpy.context.scene
    env.world(P['sky'], hor=P['hor'], zen=P['zen'], glow=P['glow'], star_gain=P['stars'],
              mist_start=P['mist_start'], mist_depth=P['mist_depth'], clouds=P['clouds'], cam_gain=P['sky_cam'],
              falloff=P['mist_falloff'], star_cut=P['star_cut'], moon_glow=P['moon_glow'],
              hor_band=P['hor_band'], dawn=P['dawn'], fill=P['fill'], az=P['moon_az'], el=P['moon_el'])
    moon = bpy.data.objects.get('Moon')
    if not moon:
        moon, _ = env.moon(energy=P['moon'], az=P['moon_az'], el=P['moon_el'])
    md = env.moon_dir(P['moon_az'], P['moon_el'])
    moon.rotation_euler = md.to_track_quat('Z', 'Y').to_euler()
    env.set_moon(md, power=env.sheet_light(P['moon'], P['sky'], P['fill']))
    disc = bpy.data.objects.get('MoonDisc')
    if disc:
        disc.location = md * disc.location.length
        disc.rotation_euler = (-md).to_track_quat('-Z', 'Y').to_euler()
    moon.data.energy = P['moon']
    env.weigh_moon(moon.data)
    env.light_sampling(bpy.context.scene.world)
    # What glows - silk, paper windows, a lit ceiling - is seen to glow, but its light on other things comes from the lamps
    # set beside it.  One material left to Cycles' own judgement (the ceilings of 256 halls) took nine light samples in ten.
    for m in bpy.data.materials:
        m.cycles.emission_sampling = 'NONE'
    moon.data.color = P['moon_col']
    env.dawn_sun(P['dawn_sun'])
    sc.view_settings.exposure = P['exposure']
    sc.view_settings.view_transform = P['view']
    sc.view_settings.look = P['vlook']
    env.haze_outputs()
    env.set_haze(P['haze_air'], P['haze_low'], P['haze_top'], P['haze_mist'])
    env.compositor(fog_color=P['fog'], fog_max=P['fog_max'], glare=P['glare'], halo=P['halo'], vignette=P['vignette'],
                   shadow_desat=P['shadow_desat'], desat_lo=P['desat_lo'], desat_hi=P['desat_hi'], desat_tint=P['desat_tint'], pale=P['pale'], amber=P['amber'],
                   lacquer=P['lacquer'], snow_cool=P['snow_cool'], snow_pale=P['snow_pale'], snow_two=P['snow_two'],
                   dawn_col=tuple(v * P['sky'] * P['sky_cam'] for v in env.DAWN_FOOT), dawn=P['dawn'],
                   mist_col=env.mist_light(P['moon'], P['moon_el']), moon=P['moon'], sky=P['sky'], el=P['moon_el'], fill=P['fill'])
    # how strong each kind of lamp is beside the others (LEVELS, by the names of env.LAMP_GROUPS): a lamp takes its kind from
    # what it hangs on
    kind = {ob.data.name: env.lamp_kind(ob.name) for ob in sc.objects if ob.type == 'LIGHT'}
    # light groups: lantern point lights, door glow areas, 鳌山 wash
    # (snow under a candle is pale gold to the eye beside it, not the orange of the flame's own colour temperature:
    # every warm light is drawn part of the way toward that)
    for L in bpy.data.lights:
        base = L.get('base_energy')
        if base is None:
            L['base_energy'] = base = L.energy
        if L.type != 'SUN':
            c0 = L.get('base_col')
            if c0 is None:
                L['base_col'] = c0 = list(L.color)
            if c0[0] > 0.95 and c0[2] < 0.6 and not L.get('deep'):
                L.color = [a + (b - a) * P['lamp_pale'] for a, b in zip(c0, (1.0, 0.72, 0.46))]
        if L.type in ('POINT', 'SPOT') and L.get('lantern', _is_lantern(L.name)):
            # a lantern's lid and base plate stop most of the light going up: the eaves above
            # stay in moonlit shadow and the light falls in pools on the walls and the ground
            if P['lan_spot'] > 0:
                if L.type != 'SPOT':
                    L.type = 'SPOT'
                    L = bpy.data.lights[L.name]          # the RNA wrapper changes with the type
                L.spot_size = math.radians(P['lan_spot'])
                L.spot_blend = P['lan_blend']
                L.show_cone = False
            else:
                L.type = 'POINT'
            L.energy = base * P['lantern'] * LEVELS.get(kind.get(L.name), 1.0)
        elif L.type == 'POINT':
            L.energy = base * P['lantern'] * LEVELS.get(kind.get(L.name), 1.0)
        elif L.type == 'AREA' and 'doorglow' in L.name:
            L.energy = base * P['door'] * LEVELS['glow']
        elif L.type == 'AREA' and '_wash_' in L.name:
            L.energy = L['base_wash'] = base * P['wash']
    return P


def _is_lantern(name):
    return ('_lan' in name or name.startswith(('Bearers', 'Attend', 'Dengshu', 'Racks', 'Santai_stand'))) and 'fire' not in name


def rebuild_materials(names):
    """Re-create materials from the current factories and swap them in place."""
    for name in names:
        old = bpy.data.materials.get(name)
        fn = getattr(mats, 'm_' + name, None)
        if fn is None:
            print('no factory for', name)
            continue
        new = fn(name + '__new')
        if name in mats.NO_EMISSION_SAMPLING:
            new.cycles.emission_sampling = 'NONE'
        if old:
            old.user_remap(new)
            bpy.data.materials.remove(old)
        new.name = name
        mats._cache[name] = new
    env.haze_outputs()
