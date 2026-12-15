"""Look development parameters: sky, moon, exposure, fog, glare and lantern power.
Applied at build time and re-applicable to a saved scene (tests/t_review.py look.key=value)."""
import bpy
from . import env, mats

LOOK = dict(
    sky=0.6, hor=(0.052, 0.058, 0.072), zen=(0.006, 0.009, 0.020), glow=(0.02, 0.011, 0.005), stars=10.0, clouds=0.6,
    moon=1.2, moon_col=(0.86, 0.90, 1.0), exposure=0.0, mist_start=30.0, mist_depth=2600.0,
    fog=(0.034, 0.036, 0.042), fog_max=0.5, glare=0.4, vignette=0.35,
    lantern=1.0, door=1.0, wash=1.0,
)


def _f(v):
    return tuple(float(x) for x in v.split(',')) if isinstance(v, str) and ',' in v else (float(v) if isinstance(v, str) else v)


def apply(**over):
    P = dict(LOOK)
    P.update({k: _f(v) for k, v in over.items()})
    sc = bpy.context.scene
    env.world(P['sky'], hor=P['hor'], zen=P['zen'], glow=P['glow'], star_gain=P['stars'],
              mist_start=P['mist_start'], mist_depth=P['mist_depth'], clouds=P['clouds'])
    moon = bpy.data.objects.get('Moon')
    if not moon:
        moon, _ = env.moon(energy=P['moon'])
    moon.data.energy = P['moon']
    moon.data.color = P['moon_col']
    sc.view_settings.exposure = P['exposure']
    env.compositor(fog_color=P['fog'], fog_max=P['fog_max'], glare=P['glare'], vignette=P['vignette'])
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
