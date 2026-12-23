"""Clay views of the draped figures: t_cloth.py out.png name[,name...] [back=1] [body=1] [phase=k] [res=WxH] [spp=N]
Runs the simulations that are missing (four at a time)."""
import math, os, sys
import numpy as np
import bpy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fc import cloth
out, names = sys.argv[1], sys.argv[2].split(',')
kw = dict(a.split('=', 1) for a in sys.argv[3:])
if names == ['all']:
    names = list(cloth.FIGURES)
cloth.prepare(names)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def mat(name, c):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*c, 1)
    b.inputs['Roughness'].default_value = 0.7
    return m


M = [mat('robe', (0.32, 0.08, 0.07)), mat('cloak', (0.1, 0.09, 0.1)), mat('body', (0.5, 0.4, 0.3)), mat('floor', (0.6, 0.6, 0.62))]


def add(V, F, m, x, smooth=True, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    V = np.asarray(V, float) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    me = bpy.data.meshes.new('m')
    me.from_pydata([tuple(v) for v in V + np.array([x, 0, 0])], [], [tuple(int(i) for i in f) for f in F])
    me.materials.append(m)
    if smooth:
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ob = bpy.data.objects.new('o', me)
    sc.collection.objects.link(ob)
    return ob


n = len(names)
yaw = math.pi if kw.get('back') else 0.0
if 'yaw' in kw:
    yaw = float(kw['yaw'])
for i, nm in enumerate(names):
    d = cloth.figure(nm, 1)
    x = (i - (n - 1) / 2) * 1.05
    V, F = d['V'], d['F']
    if 'phase' in kw and 'walk' in d:
        d0 = cloth.figure(nm)
        V, F = cloth.refine(d0['walk'][int(kw['phase'])], d0['F'])
    p = cloth.FIGURES[nm]['pose']
    if cloth.FIGURES[nm].get('walk'):
        p = cloth.gait(p, int(kw.get('phase', 0)) / cloth.PHASES)
    add(V, F, M[0], x, yaw=yaw)
    if 'Vc' in d and not kw.get('nocloak'):
        add(d['Vc'], d['Fc'], M[1], x, yaw=yaw)
    if kw.get('body', '1') == '1':
        B, BF = cloth.body(p)
        add(B, BF, M[2], x, yaw=yaw)
        J = cloth.joints(p)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(0, 0, 0))
        h = bpy.context.object
        c, s = math.cos(yaw), math.sin(yaw)
        q = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ J['head']
        h.location = (x + q[0], q[1], q[2])
        h.scale = (0.85, 0.98, 1.2)
        h.data.materials.append(M[2])
add([(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [(0, 1, 2, 3)], M[3], 0)
W, H = (int(v) for v in kw.get('res', '960x540').split('x'))
cam = bpy.data.cameras.new('c')
co = bpy.data.objects.new('c', cam)
sc.collection.objects.link(co)
wid = max(n * 1.05 + 0.5, 2.05 * W / H)
cam.lens = 50
dist = wid * 50 / 36
co.location = (0, -dist, 1.35)
co.rotation_euler = (math.radians(88), 0, 0)
sc.camera = co
sun = bpy.data.lights.new('s', 'SUN')
sun.energy = 3.0
sun.angle = 0.05
so = bpy.data.objects.new('s', sun)
so.rotation_euler = (math.radians(55), 0, math.radians(-50))
sc.collection.objects.link(so)
w = bpy.data.worlds.new('w')
sc.world = w
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.45, 0.5, 0.6, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.5
sc.render.engine = 'CYCLES'
sc.cycles.samples = int(kw.get('spp', 16))
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filepath = os.path.abspath(out)
bpy.ops.render.render(write_still=True)
