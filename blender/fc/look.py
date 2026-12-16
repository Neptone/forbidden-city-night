"""Look development parameters: sky, moon, exposure, fog, glare and lantern power.
Applied at build time and re-applicable to a saved scene (tests/t_review.py look.key=value)."""
import bpy
from . import env, mats

LOOK = dict(
    sky=0.75, sky_cam=0.67, hor=(0.040, 0.053, 0.092), zen=(0.010, 0.020, 0.062), glow=(0.012, 0.006, 0.002), stars=7.0,
    star_cut=0.985, moon_glow=0.07, hor_band=1.38,
    clouds=0.6, moon=1.15, moon_col=(0.6, 0.76, 1.0), exposure=0.55, mist_start=0.0, mist_depth=3600.0, mist_falloff='INVERSE_QUADRATIC',
    fog=(0.0356, 0.0412, 0.0658), fog_max=0.985, glare=0.55, vignette=0.35, shadow_desat=0.3,
    lantern=4.0, door=2.0, wash=1.0, moon_az=env.MOON_AZ, moon_el=env.MOON_EL,
)


def _f(v):
    if isinstance(v, str) and ',' in v:
        return tuple(float(x) for x in v.split(','))
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def apply(**over):
    P = dict(LOOK)
    P.update({k: _f(v) for k, v in over.items()})
    sc = bpy.context.scene
    env.world(P['sky'], hor=P['hor'], zen=P['zen'], glow=P['glow'], star_gain=P['stars'],
              mist_start=P['mist_start'], mist_depth=P['mist_depth'], clouds=P['clouds'], cam_gain=P['sky_cam'],
              falloff=P['mist_falloff'], star_cut=P['star_cut'], moon_glow=P['moon_glow'],
              hor_band=P['hor_band'], az=P['moon_az'], el=P['moon_el'])
    moon = bpy.data.objects.get('Moon')
    if not moon:
        moon, _ = env.moon(energy=P['moon'], az=P['moon_az'], el=P['moon_el'])
    md = env.moon_dir(P['moon_az'], P['moon_el'])
    moon.rotation_euler = md.to_track_quat('Z', 'Y').to_euler()
    disc = bpy.data.objects.get('MoonDisc')
    if disc:
        disc.location = md * disc.location.length
        disc.rotation_euler = (-md).to_track_quat('-Z', 'Y').to_euler()
    moon.data.energy = P['moon']
    moon.data.color = P['moon_col']
    sc.view_settings.exposure = P['exposure']
    env.compositor(fog_color=P['fog'], fog_max=P['fog_max'], glare=P['glare'], vignette=P['vignette'],
                   shadow_desat=P['shadow_desat'])
    # light groups: lantern point lights, door glow areas, 鳌山 wash
    for L in bpy.data.lights:
        base = L.get('base_energy')
        if base is None:
            L['base_energy'] = base = L.energy
        if L.type == 'POINT':
            L.energy = base * P['lantern']
        elif L.type == 'AREA' and 'doorglow' in L.name:
            L.energy = base * P['door']
        elif L.type == 'AREA' and '_wash_' in L.name:
            L.energy = base * P['wash']
    return P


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
