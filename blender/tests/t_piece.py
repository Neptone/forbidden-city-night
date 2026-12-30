"""Build one dressing piece in isolation and render it at night.
python t_piece.py <out.png> <piece> [cam=x,y,z tgt=x,y,z lens=28 spp=16 look.k=v]"""
import sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bpy, addon_utils
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
out, piece = args[:2]
kw = dict(a.split('=') for a in args[2:])
addon_utils.enable('cycles', default_set=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
addon_utils.enable('cycles', default_set=True)
if piece in ('brazier', 'ways', 'prints') or 'ground' in kw:    # (they paint a snow map of their own: not over the one of the last build, nor over each other's)
    os.environ['FC_MAP'] = 'shade_' + piece
from fc import tex, mats, env, core, dressing, look, city
from mathutils import Vector
tex.build_all()
mats.reset()
C = core.coll('Test')


def eyes():
    """The test's own camera, for the snow that is modelled only near one (tracks.relief)."""
    a, b = ([float(v) for v in kw.get(k, d).split(',')] for k, d in (('cam', '-34,-705,7'), ('tgt', '0,-628,13')))
    return [(*a, math.atan2(b[1] - a[1], b[0] - a[0]), math.atan(18.0 / float(kw.get('lens', 28))) + 0.07)]


mb = core.MB()
core.boxz(mb, -300, -900, -0.1, 300, float(kw.get('north', -300)), 0.0)
mb.obj('ground', [mats.mat('pave')], C)
if piece == 'aoshan':
    from fc import aoshan
    aoshan.build('Aoshan', 0, -628, C)
    if 'paved' in kw:                         # paved=1: with the emperor's way that leads through it
        from fc import site
        site.paving(pv_ := core.MB(), -3.6, -760.0, 3.6, -500.0, 0.03, 0)
        pv_.obj('T_way', [mats.mat('imperial_path')], C)
    if 'people' in kw:                        # with everybody who has come to see it
        from fc import people, site
        people.populate(C, site.Y)
        if 'ground' in kw:                    # ground=1: and with what their boots have left of the snow
            from fc import tracks, snowmap as sm
            people.gate_ways()
            sh = (int((sm.Y1 - sm.Y0) / sm.RES), int((sm.X1 - sm.X0) / sm.RES))
            B_ = sm.trample(sh[1], sh[0])
            sm.store(np.full(sh, 0.6, np.float32), np.ones(sh, np.float32), B_)
            sm.steps(sm.trample(sh[1], sh[0], beaten=False))
            tracks.place(np.zeros(sh, np.float32), np.ones(sh, np.float32), B_)
            tracks.relief(np.zeros(sh, np.float32), np.ones(sh, np.float32), B_, eyes())
if piece == 'arch':
    from fc import caifang
    caifang.stand('Paifang', 0.0, -628.0, 0.0, C)
    if 'way' in kw:                           # way=1: with the lane swept through it, and the men who look after its lamps
        from fc import ming, people
        ming.raised_way(C, dy=-752.8, flat=True)
        people.lamp_men(C, C, y=-628.0, z=0.0)
if piece == 'caifang':                        # the festival archway of the avenue
    from fc import caifang
    caifang.UP = float(kw.get('up', caifang.UP))
    caifang.build('Racks_arch', [(0.0, -628.0, 0.0)], C, C, [(-11.2, -4.35, 6.4), (-4.35, 4.35, 8.7), (4.35, 11.2, 6.4)])
if piece == 'people':
    from fc import people
    import numpy as np
    r = core.rng(2)
    P = people.knots([(-8, 8, -626, -621, 4)], r)
    people.crowd(C, 'Off', P, (0, -640), 5)
    people.guards(C, 'Gd', [(-9, -628, 0), (9, -628, 0)], [0.0, 0.0])
    people.procession(C, C, 'Bear', (0, -633, 0), math.pi / 2, 2, (1, 100), files=(0.0,), seed=1)
    people.procession(C, C, 'Bear2', (2.5, -636, 0), 0.0, 3, (1, 100), files=(-1.2, 1.2), seed=2, power=40.0)
    dressing.racks('R', [(-12.5, -619, 0)], [0.0], C, w=7.0, h=6.0, n=4)
    dressing.racks('R2', [(12.5, -622, 0)], [0.0], C, w=2.6, h=3.6, n=1, scale=0.95)
    for x in (-5, 5):
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = 300; lt.color = (1, 0.45, 0.2); lt.shadow_soft_size = 0
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, -630, 3.5)
if piece == 'figures':                        # a line-up at close range: officials, eunuch, guard, a bearer in mid-step
    from fc import people
    import numpy as np
    from mathutils import Matrix as Mx
    def show(ob, x, y, yaw, pc=0.1):
        from fc.core import instance, quat_z
        instance(f'show_{x}_{y}', ob, [(x, y, 0.0)], quat_z(np.array([yaw])), None, C, attrs={'pcol': np.array([pc])})
    from fc import figures
    row_ = kw.get('row', 'a')
    def show_men(x0):
        """The carriers of the lanterns, `poles` 0-5, those of `ranks` 1 in red, each lit by his own lantern."""
        rk_ = [int(q) for q in kw.get('ranks', '0').split(',')]
        for i_, v_ in enumerate(int(q) for q in kw.get('poles', '0,1,2,3,4,5').split(',')):
            r1 = rk_[i_ % len(rk_)]
            ob_ = bpy.data.objects.new(f'b{i_}', figures.bearer(v_, r1).data); C.objects.link(ob_); ob_['pcol'] = 0.8 if r1 else 0.2; ob_.location = (x0 + 1.25 * i_, -628.8 + 0.7 * (i_ % 2), 0); ob_.rotation_euler = (0, 0, float(kw.get('turn', 0)))
            if 'ph' in kw:
                k_ = ob_.data = ob_.data.copy()
                k_.shape_keys.key_blocks[f"w{(int(kw['ph']) + 3 * i_) % 8}"].value = 1.0
            lt = bpy.data.lights.new('l', 'POINT'); lt.energy = float(kw.get('power', 11)); lt.color = dressing.LIGHT_COLORS['red']; lt.shadow_soft_size = 0.13; dressing.unmet(lt)
            o = bpy.data.objects.new('l', lt); C.objects.link(o); o.parent = ob_; o.location = figures.lantern_pos(v_)
    if row_ == 'c':
        show_men(-2.0)
    elif row_ == 't':                         # people of the town: who=0,1,...,9 the men, w0, w4 women, d0, d1, d2 a father with his child on his shoulders
        for i_, nm_ in enumerate(kw.get('who', '1,3,5,6,8,w0,d0,d1,d2,9').split(',')):
            ob_ = figures.father(int(nm_[1:])) if nm_[0] == 'd' else figures.townsman(int(nm_.lstrip('w')), nm_[0] == 'w')
            show(ob_, -4.6 + i_ * 1.02, -629.0 - 0.25 * (i_ % 2), 0.35 * math.sin(i_ * 2.1) + float(kw.get('turn', 0)), 0.1 if nm_[0] == 'w' else (0.3, 0.6, 0.45, 0.8)[i_ % 4])
    elif row_ == 'a':
        for i_, nm_ in enumerate(kw.get('who', 'gong,cold,point,behind,talk,beard,old,gaze,ear,stout,cloaked,cloaked2').split(',')):
            show(figures.boy(int(nm_[3:] or 0)) if nm_.startswith('boy') else figures.official(nm_, i_ % 2), -5.4 + i_ * 0.98, -629.0 - 0.25 * (i_ % 2), 0.35 * math.sin(i_ * 2.1) + float(kw.get('turn', 0)), (0.1, 0.55, 0.85)[i_ % 3])
    else:
        for i_, (nm_, rk_) in enumerate((('eunuch', 0), ('reach', 0), ('tray', 1), ('eunuch', 1))):
            show(figures.eunuch(nm_, rk_), -5.0 + i_ * 1.15, -629.0, 0.3 * math.sin(i_ * 2.1) + float(kw.get('turn', 0)), 0.8 if rk_ else 0.2)
        show(figures.guard(), 0.2, -629.0, -0.15 + float(kw.get('turn', 0)), 0.05)
        show(figures.guard(1), -1.0, -629.3, -0.15 + float(kw.get('turn', 0)), 0.05)
        show_men(1.7)
    if row_ == 'w':
        people.procession(C, C, 'Walk', (-3.4, -631.6, 0), -math.pi / 2, 4, (1, 100), files=(0.0,), seed=1, spacing=2.1, power=20.0)
    for x in (-4, 3) if row_ != 'c' else ():
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = 160; lt.color = (1, 0.5, 0.25); lt.shadow_soft_size = 0.15
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, -634.5, 3.2)
    if 'frame' in kw:
        bpy.context.scene.frame_set(int(kw['frame']))
if piece == 'prints':                         # a walking party and the boot prints it leaves; frame=N to see them grow
    from fc import people, tracks, snowmap as sm
    import numpy as np
    for q in (people.FOOTFALL, people.WALKED, people.PRINTS, people.GROWING):
        q.clear()
    if 'own' in kw:
        people.FOR_PEOPLE = float(kw['own'])
    people.procession(core.coll('People', C), C, 'Walk', (50.0, -432, 0), 0.0, int(kw.get('n', 4)), (1, 400), files=(-1.2, 1.2), seed=3, spacing=3.0, power=14.0)
    people.FOOTFALL += [('line', 40.0, -470.0, 60.0, -410.0, 0.5, 0.4), ('spot', 54.5, -440.0, 1.6, 0.9),
                        ('line', 57.0, -470.0, 63.0, -410.0, 0.6, 0.52), ('line', 45.0, -470.0, 38.0, -410.0, 1.3, 0.68)]      # and two beaten tracks
    sh = (int((sm.Y1 - sm.Y0) / sm.RES), int((sm.X1 - sm.X0) / sm.RES))
    sm.store(np.full(sh, 0.6, np.float32), np.ones(sh, np.float32), sm.trample(sh[1], sh[0]))
    sm.steps(sm.trample(sh[1], sh[0], beaten=False))
    tracks.place(np.zeros(sh, np.float32), np.ones(sh, np.float32))
    if 'lamp' in kw:                          # a low warm light from behind the camera, as from the lantern mountain
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = float(kw['lamp']); lt.color = (1.0, 0.5, 0.2); lt.shadow_soft_size = 2.5
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (64.0, -492.0, 7.0)
    if 'frame' in kw:
        bpy.context.scene.frame_set(int(kw['frame']))
if piece == 'ways':                           # all the ways trodden across the courts, on bare ground; men=1: with the groups before the 午門 for scale
    from fc import people, tracks, ming, snowmap as sm
    for q in (people.FOOTFALL, people.WALKED, people.PRINTS, people.GROWING, people.MELTED):
        q.clear()
    people.gate_ways()
    if 'men' in kw:
        r_ = np.random.default_rng(3)
        people._place(C, 'Men', [q for (x_, y_, k_) in ((-14.4, -575.5, 13), (-15.5, -536.5, 7), (14.8, -541.0, 5)) for q in people.party(x_, y_, (0, -628), k_, r_)], r_)
    people.FOOTFALL += ming.footpaths()
    sh = (int((sm.Y1 - sm.Y0) / sm.RES), int((sm.X1 - sm.X0) / sm.RES))
    sm.store(np.full(sh, 0.6, np.float32), np.ones(sh, np.float32), sm.trample(sh[1], sh[0]))
    sm.steps(sm.trample(sh[1], sh[0], beaten=False))
    tracks.place(np.zeros(sh, np.float32), np.ones(sh, np.float32))
    if 'flat' not in kw:
        tracks.relief(np.zeros(sh, np.float32), np.ones(sh, np.float32), sm.trample(sh[1], sh[0]), eyes())
if piece == 'bank':                           # the shovelled banks along a swept way
    from fc import banks
    mb, L = core.MB(), []
    banks.bank(mb, 3.5, -648.0, -600.0, 0.0, 0, seed=int(kw.get('seed', 4)), lumps=L, close=[(-646.0, -615.0)], crumbs=[(-646.0, -622.0)])
    banks.crisp(mb.obj('T_bank', [mats.mat('snow_bank')], C))
    banks.clods('T_clods', L, C)
if piece == 'way':                            # the swept stone way on the axis, a lantern hung over it and a pair of posts beside it
    from fc import site
    mb = core.MB()
    if 'arch' in kw:                          # arch=1: the avenue as shot 2 ends on it, with the three great lanterns of the festival archway ahead
        site.paving(mb, -3.6, -1720.0, 3.6, -1560.0, 0.03, 0)
        gr_ = core.MB(); site.paving(gr_, -60.0, -1730.0, 60.0, -1500.0, 0.0, 0); gr_.obj('T_beside', [mats.mat('pave')], C)
        if 'men' in kw:                       # men=1: the carriers beside it, and the boot marks of those who have crossed
            from fc import people, tracks
            people.procession(C, C, 'Bearers_qianbu', (-7.3, -1708.0, 0.0), 0.0, 9, (300, 760), files=(-1.2, 1.2), spacing=3.4, power=22.0, seed=7, drill=True, poles=(2, 5, 6, 0, 7, 6, 5))
            print(tracks.marks('Marks', [([(s_ * 3.5, y_), (0.0, y_ + 0.8), (-s_ * 3.5, y_ + 1.5)], n_) for (y_, s_, n_) in ((-1708.5, -1, 3), (-1702.0, 1, 2), (-1689.0, 1, 4), (-1674.0, -1, 3))], C, z=0.0315), 'boot marks')
            bpy.context.scene.frame_set(int(kw.get('frame', 440)))
        for j_, (x_, z_, k_) in enumerate(((-2.7, 5.83, 0.8), (0.0, 5.31, 1.35), (2.7, 5.92, 0.8))):
            dressing.hang(f'Racks_{j_}', np.array([[x_, -1688.0, z_]]), C, 'gongdeng', 'red', k_, 3 + j_, power=20.0 * k_ ** 1.5)
    else:
        site.paving(mb, -3.6, -660.0, 3.6, -560.0, 0.03, 0)
        dressing.hang('Over', np.array([[0.0, -626.0, 6.2]]), C, 'gongdeng', 'red', 1.35, 3, power=120.0, cord=4.0)
        dressing.lamp_posts('Lp', [(-5.6, -632.0, 0.0), (5.6, -616.0, 0.0)], 0.0, C, seed=3, scale=0.85, power=np.array([40.0, 40.0]))
    mb.obj('T_way', [mats.mat('imperial_path')], C)
if piece == 'carving':                        # a lantern post, a length of balustrade with its spouts; gap=1: open at a stair, to see the end posts
    from fc import parts, site
    dressing.lamp_posts('Lp', [(-1.6, -628.0, 0.0)], [-math.pi / 2 - 0.5], C, seed=3, scale=0.85)
    mb2 = core.MB()
    site.simple_platform(mb2, 4.0, -624.5, 4.2, 3.0, 1.6, 0, 1)
    mb2.obj('plat', site.M_mat(['marble', 'pave']), C)
    parts.railing('Rl', parts.offset_poly(parts.rect(4.0, -624.5, 4.2, 3.0), -0.3), 1.6, C, gaps=[(2.4, 5.6, -640.0, -625.0)] if 'gap' in kw else ())
if piece == 'terrace':                        # the three tiers of the 三台 in their own place, from the court
    from fc import site
    site.santai(C)
    core.boxz(g_ := core.MB(), -140, -420, -0.1, 140, -139, 0.0)
    g_.obj('ground3', [mats.mat('pave')], C)
if piece == 'end':                            # the end post of the balustrade before the 乾清宮, in its own place
    from fc import parts, site
    mb2 = core.MB()
    poly_ = [(-32, 140), (32, 140), (32, 178), (-32, 178)]
    parts.poly_profile(mb2, poly_, parts.XUMI, 0, 2.9, 0, scale_o=1.6)
    parts.poly_cap(mb2, poly_, 2.9, 1)
    mb2.obj('plat', site.M_mat(['marble', 'pave']), C)
    parts.railing('Rl', parts.offset_poly(np.array(poly_, float), -0.3), 2.9, C, gaps=[(-5.8, 5.8, 100, 145)])
if piece == 'lantern':                        # palace lanterns at arm's length, a red wall behind them; posts=1: on their posts, as before the gates
    wide = 14 if 'posts' in kw else 4
    core.boxz(mb2 := core.MB(), -wide, -625.6, 0, wide, -625, 12 if 'posts' in kw else 5)
    mb2.obj('wall', [mats.mat('wall_red')], C)
    if 'posts' in kw:
        k_ = np.array([1.0, 0.5, 0.8])
        dressing.lamp_posts('Post', [(-7.0, -628.0, 0.0), (0.0, -628.0, 0.0), (7.0, -628.0, 0.0)], 0.0, C, seed=41, scale=0.8, power=float(kw.get('power', 18)) * k_, gain=0.8 + 1.2 * k_, pale=True)
    if 'kinds' in kw:                          # kinds=1: one of each in a row, half of them in red silk, the rest pale; far=60: a second row that far behind
        for r_, y_ in enumerate((-627.6,) + ((-627.6 + float(kw['far']),) if 'far' in kw else ())):
            for i_, (k_, c_) in enumerate((('ball', 'red'), ('ball', 'yellow'), ('shadeng', 'red'), ('shadeng', 'yellow'), ('tong', 'red'), ('gourd', 'yellow'), ('gongdeng', 'red'), ('gongdeng', 'red'))):
                dressing.hang(f'Pk{r_}{i_}', [(-3.5 + i_, y_, 2.7)], C, k_, c_, 0.8, seed=3 + i_, power=float(kw.get('power', 6)), pale=k_ == 'gongdeng' and i_ % 2 == 0)
    for i_, x_ in enumerate((-1.15, 0.0, 1.15) if 'posts' not in kw and 'kinds' not in kw else ()):
        dressing.hang(f'Pl{i_}', [(x_, -627.2 - 0.2 * i_, 2.9)], C, 'gongdeng', 'red', 1.0, seed=3 + i_, power=float(kw.get('power', 9)))
if piece == 'wall':                           # courtyard walls under their snow: one across the picture, one running away from the camera
    from fc import site
    mb = core.MB()
    if kw.get('fine'):                        # (the coping of walls that the camera comes close to)
        site.red_wall(mb, (-26, -628), (14, -628), h=3.1, t=0.8, coping=False)
        cb = core.MB()
        site.tiled_coping(cb, (-26, -628), (14, -628), 3.1, 0.8)
        cb.obj('coping', site.roofm.roof_mats('y'), C)
        print('coping:', len(cb.V), 'parts')
    else:
        site.red_wall(mb, (-26, -628), (14, -628), h=3.75, t=0.94)
    site.red_wall(mb, (14, -640), (14, -560), h=5.0, t=1.4)
    mb.obj('wall', site.wall_mats(tile=kw.get('tile', 'y')), C)
if piece == 'citywall':                       # eighty metres of the palace wall, its battlements to the north
    from fc import site
    mb = core.MB()
    site._wall_piece(mb, (45.0, -628.0), (-45.0, -628.0), 4.3, 3.33)
    mb.obj('Palace_Wall', site.M_mat(['city_brick', 'brick_gray', 'ridge_y', 'pave', 'snow_cap', 'stone_gray']), C)
    if 'moat' in kw:                          # moat=1: with the strip before it and the near bank of the frozen moat (the common ground laid lower)
        bpy.data.objects['ground'].location.z = -30.0
        g_ = core.MB(); core.boxz(g_, -60, -700, -0.3, 60, -608, 0.0); g_.obj('strip', [mats.mat('ground')], C)
        g_ = core.MB(); core.boxz(g_, -60, -608, site.MOAT_Z - 0.3, 60, -550, site.MOAT_Z); g_.obj('ice', [mats.mat('ice')], C)
        g_ = core.MB(); g_.add([(-60, -607.99, site.MOAT_Z - 0.5), (60, -607.99, site.MOAT_Z - 0.5), (60, -607.99, 0.0), (-60, -607.99, 0.0)], [(3, 2, 1, 0)]); g_.obj('bank', [mats.mat('bank_stone')], C)
if piece == 'front':                          # the city's front gate with its 甕城 and the wall, in its own place (cam and tgt as in shot 1)
    from fc import site
    site.zhengyang(C)
    site.front_lamps(C)
    g_ = core.MB(); core.boxz(g_, -900, -2400, -0.3, 900, -1600, 0.0); g_.obj('ground', [mats.mat('ground')], C)
    if 'men' in kw:                           # men=1: the people of the opening shot, as at frame=
        from fc import people
        people.opening(core.coll('People', C), C, site.Y, (1, 397), (1, 745))
    if 'drift' in kw:                         # drift=x0,x1,y0,y1: the snow blown against the feet of the walls there
        from fc import snowmap as sm
        bpy.context.view_layer.update()
        dg_ = bpy.context.evaluated_depsgraph_get()
        x0, x1, y0, y1 = [float(v) for v in kw['drift'].split(',')]
        H_ = np.full((int((sm.Y1 - sm.Y0) / sm.RES), int((sm.X1 - sm.X0) / sm.RES)), -50.0, np.float32)
        for i in range(int((x0 - sm.X0) / sm.RES), int((x1 - sm.X0) / sm.RES)):
            for j in range(int((y0 - sm.Y0) / sm.RES), int((y1 - sm.Y0) / sm.RES)):
                hit = bpy.context.scene.ray_cast(dg_, (sm.X0 + (i + 0.5) * sm.RES, sm.Y0 + (j + 0.5) * sm.RES, 90.0), (0.0, 0.0, -1.0))
                if hit[0]:
                    H_[j, i] = hit[1][2]
        sm.drifts(H_, np.ones_like(H_), np.zeros_like(H_))
if piece == 'huabiao':
    dressing.objects('Hb', 'huabiao', [(0.0, -628.0, 0.0)], 0.0, C)
if piece == 'stones':                         # the garden's lake stones on their bases
    from fc import sculpt
    sculpt.lake_stones('St', [(-2.6, -628.0, 0), (0.0, -628.0, 0), (2.6, -628.0, 0)], 0.0, C)
    lt = bpy.data.lights.new('l', 'POINT'); lt.energy = float(kw.get('lamp', 60)); lt.color = (1, 0.5, 0.24); lt.shadow_soft_size = 0.12
    o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (-4.5, -631.5, 2.4)
if piece == 'lion':                           # the guardian lions: mat=stone_lion|gilt_lion|bronze_lion; the pair 5 m apart, facing the camera
    from fc import sculpt
    t0 = time.time()
    for male, x_ in ((False, -1.9), (True, 1.9)):
        o = sculpt.lion(f'L{int(male)}', kw.get('mat', 'stone_lion'), male, C, scale=float(kw.get('scale', 1.0)), base=float(kw.get('base', 1.45)))
        o.location = (x_, -628.0, 0.0)
        o.rotation_euler[2] = -math.pi / 2 + math.radians(float(kw.get('turn', 0)))
        print('LION', male, len(o.data.vertices), [round(v, 2) for v in o.dimensions], round(time.time() - t0, 1), 's')
    for x, y in ((-5.5, -634.5), (4.5, -635.5)):
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = float(kw.get('lamp', 260)); lt.color = (1, 0.5, 0.24); lt.shadow_soft_size = 0.12
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, y, 3.0)
if piece == 'vat':
    dressing.vats('Vats', [(-1.6, -628, 0), (2.2, -626.5, 0)], C)
if piece == 'brazier':
    from fc import snowmap as sm
    men_ = core.coll('People', C)
    dressing.FIRE_ON_MEN = float(kw.get('own', dressing.FIRE_ON_MEN))
    dressing.braziers('Bz', [(-1.5, -630), (2.5, -627.5)], C, power=float(kw.get('power', 24)))
    if 'men' in kw:                           # men=1: some who warm themselves at it, as at the first of those before the lantern mountain
        from fc import people
        r_ = np.random.default_rng(int(kw['men']))
        people._place(men_, 'Men', people.round_fire(-1.5, -630, r_, people.WARMING), r_)
        sh = (int((sm.Y1 - sm.Y0) / sm.RES), int((sm.X1 - sm.X0) / sm.RES))
        sm.store(*sm.melted(np.full(sh, 0.6, np.float32), np.ones(sh, np.float32)), sm.trample(sh[1], sh[0]))
        sm.steps(sm.trample(sh[1], sh[0], beaten=False))
    if 'racks' in kw:
        dressing.racks('R', [(-6.5, -621, 0)], [0.0], C, w=7.0, h=6.0, n=4)
if piece == 'plume':                          # chimney smoke over a few dark houses in the snow, as the film sees it from the air
    mb2 = core.MB()
    r_ = np.random.default_rng(4)
    for x_ in range(-120, 121, 24):
        for y_ in range(-700, -480, 22):
            core.boxz(mb2, x_ + r_.uniform(-3, 3), y_ + r_.uniform(-2, 2), 0, x_ + r_.uniform(11, 16), y_ + 7, 4.2)
    mb2.obj('houses', [mats.mat('brick_gray')], C)
    one = kw.get('one') == '1'                # (one=1: a single plume to look at closely)
    dressing.plumes('Pl', np.array([(-20.0, -630.0, 5.0)]) if one else np.c_[r_.uniform(-110, 90, 14), r_.uniform(-690, -500, 14), np.full(14, 5.0)], C,
                    scale=(1.0, 1.001) if one else (0.5, 1.15))
if piece == 'market':                         # the square before the 大明門 with its people and lamps, in its own place (cam and tgt as in shot 1)
    from fc import yamen
    yamen.market(C, C)
    g_ = core.MB(); core.boxz(g_, -900, -2400, -0.3, 900, -1600, 0.0); g_.obj('ground', [mats.mat('ground')], C)
if piece == 'offices':                        # the ministries with their trees, in their own place (cam and tgt as in shot 1)
    from fc import yamen, city
    G_ = yamen.build(C)
    g_ = core.MB(); core.boxz(g_, -900, -2400, -0.3, 900, -1100, 0.0); g_.obj('ground', [mats.mat('ground')], C)
    r_ = np.random.default_rng(4)
    q_ = np.array(G_['bare'], float).reshape(-1, 3)
    for v_ in range(3):
        k_ = np.arange(len(q_)) % 3 == v_
        core.instance(f'Off_trees_{v_}', city.proto_tree_lite(v_), q_[k_], core.quat_z(r_.uniform(0, 6.28, k_.sum())), r_.uniform(0.9, 1.6, k_.sum()) ** 1.7, C)
    gr_ = np.array(G_['green'], float).reshape(-1, 3)
    dressing.trees('Off_green', gr_[1::2], 'cypress', C, seed=83, scale=(0.6, 1.1))
    dressing.trees('Off_old', gr_[::2], 'ancient', C, seed=84, scale=(0.62, 0.95))
if piece == 'trees':
    if 'old' not in kw:
        dressing.trees('T_cyp', [(-7, -622, 0), (9, -617, 0)], 'cypress', C, seed=3, scale=(0.8, 0.8), variants=2)
        dressing.trees('T_pine', [(1, -608, 0), (-15, -604, 0)], 'pine', C, seed=4, scale=(0.8, 0.8), variants=2)
    if 'old' in kw:                           # (old=1: the garden's ancient cypresses, all three of them)
        for j_, (x_, y_) in enumerate(((-6.5, -612.0), (1.5, -614.0), (10.0, -612.0))):
            core.instance(f'T_old_{j_}', dressing.proto_ancient(j_), [(x_, y_, 0.0)], core.quat_z(np.array([0.6 * j_])), np.array([0.9]), C)
    else:
        dressing.trees('T_jun', [(-3, -612, 0), (13, -608, 0)], 'juniper', C, seed=5, scale=(0.8, 0.8), variants=2)
    for x, y in ((-3, -628), (5, -626)):
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = 250; lt.color = (1, 0.45, 0.2); lt.shadow_soft_size = 0.1
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, y, 2.6)
if piece == 'redwall':                        # the wall of the 承天門 with the lamps at its foot, in its own place (cam and tgt as in shot 3)
    from fc import site, parts
    mb_ = core.MB()
    parts.gate_platform(mb_, 60, 20, 13.0, [(0, 6.5, 7.5), (-14, 5.5, 6.5), (14, 5.5, 6.5), (-27, 4.5, 5.5), (27, 4.5, 5.5)], 0, 1, 2, batter=0.39, M=site.T(0, site.Y['chengtian'], 0),
                        mat_cap=3, door_at=0.2, mat_door=4, mat_base=5, mat_snow=6, mat_vault=7)
    mb_.obj('T_wall', [mats.mat(q) for q in ('wall_red', 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow', 'brick_vault')], C)
    site.wall_lamps(C)
    g_ = core.MB(); core.boxz(g_, -300, -1400, -0.3, 300, -1000, 0.0); g_.obj('ground', [mats.mat('pave')], C)
if piece == 'post':                           # a lamp post of the terrace, its dragon-headed arm
    dressing.lamp_posts('P_Santai', [(0.0, -628.0, 0.0)], float(kw.get('yaw', 1.57)), C, seed=74, scale=0.8)
if piece == 'mast':
    if 'big' in kw:                           # the tall one of the great court
        dressing.tiandeng('T', [(0.0, -628.0, 0.0)], C, seed=76)
    else:
        dressing.masts('M', [(-2.2, -628.0, 0.0), (2.6, -621.0, 0.0)], C, h=9.5)
if piece == 'paifang':                        # the seven-storey lantern archway before the 乾清宮
    from fc import caifang
    caifang.stand('Paifang', 0.0, -628.0, 0.0, C)
if piece == 'yards':                          # the side courts without their halls: walls, swept ways, heaps, trees, lamps
    from fc import yards

    class Bare_:
        def __init__(s, name, x, y, z, rz=0, **k):
            s.C, s.x, s.y, s.z, s.info = C, x, y, z, dict(z_top=8.0)

        def build(s, c):
            return s
    yards.Hall = Bare_
    g_ = core.MB()
    core.boxz(g_, -420, -299.9, -0.1, 420, 480, 0.0)
    g_.obj('ground2', [mats.mat('pave')], C)
    yards.build(C)
if piece == 'standing':                       # the lanterns on stands along the way of the first court
    dressing.standing('Way_lamp', [(-1.2, -628.0, 0.0), (1.4, -627.0, 0.0), (0.4, -616.0, 0.0)], [-math.pi / 2, math.pi / 2, 0.0], C, seed=76, power=26.0, gain=0.25)
if piece == 'storeys':                        # the lantern archway of seven storeys before the 乾清宮
    from fc import caifang
    caifang.stand('Paifang', 0.0, -628.0, 0.0, C)
if piece == 'stand':
    dressing.racks('Santai_stand', [(0.0, -628.0, 0.0)], [0.0], C, seed=74, w=2.6, h=3.6, n=1, scale=0.95)
    for x, y in ((-3, -633), (3, -633)):
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = 200; lt.color = (1, 0.45, 0.2); lt.shadow_soft_size = 0.1
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, y, 2.0)
if piece == 'stairs':                         # a flight of the great terrace with its ramp, and a side flight, under snow
    from fc import parts
    mb, sb = core.MB(), core.MB()
    for cx, w, yl, lane in ((0.0, 15.0, 5.0, 1.75), (-14.0, 8.0, 0.0, None)):
        parts.flight(mb, sb, cx, -628.0, 0, 2.71, w, run=0.34, yulu=yl, lane=lane, mat=0, yulu_mat=3, riser_mat=2, tread_mat=4)
    core.boxz(mb, -22, -628, 0, 12, -616, 2.71, mat=0)
    mb.obj('T_stairs', [mats.mat(n) for n in ('marble', 'pave', 'marble_riser', 'yulu', 'marble_tread')], C)
    sb.obj('T_stair_snow', [mats.mat('snow')], C)
if piece == 'hall':
    from fc.hall import Hall
    if kw.get('kind') == 'zhong':              # (as site.build_halls has it)
        hh = Hall('T_zhong', 0, -628, 0.0, bw=[4.2, 5.0, 5.4, 5.0, 4.2], bd=[4.2, 5.0, 5.4, 5.0, 4.2], ch=6.6, roof='zanjian', gallery='around', dg=(2, 0.1), ove=2.2, plaque='zhongji_dian',
             beasts=7, finial=True, tm=(1.05, 1.5), steps='FBs', glow=0.08, doors=5, back_doors=True, back_n=1, side_doors=1, slopes=(0.42, 0.58, 0.8, 1.06, 1.36)).build(C)
    else:
        hh = Hall('T_hall', 0, -628, 0.0, bw=[4.2, 5.0, 5.6, 5.0, 4.2], bd=[4.4, 5.2, 4.4], ch=5.6,
         roof=kw.get('roof', 'xieshan'), double=kw.get('double', '0') == '1',
         tm=(1.05, 1.5) if kw.get('tm', '0') == '1' else None).build(C)
    if 'porch' in kw:                         # porch=1: lanterns under the eave as site.festival hangs them on the great hall
        bpy.data.objects[hh.name + '_body']['porch'] = float(kw['porch']) * 0.075
        I_ = hh.info
        xm = [(a_ + b_) / 2 for a_, b_ in zip(I_['xs'][:-1], I_['xs'][1:])]
        in_ = kw.get('inside', '0') == '1'       # inside=1: every other one hung in the depth of the porch, as on the 皇極殿
        deep = np.array([in_ and i % 2 == 1 for i in range(len(xm))])
        P_ = [(x, -628 + (I_['ys'][:2].mean() if deep[i] else I_['ys'][0] - 1.1), I_['zbb'] - 1.0 - 0.1 * (i % 3)) for i, x in enumerate(xm)]
        pw = np.array([44.0, 26.0, 92.0, 66.0, 18.0])[:len(xm)] * 1.5 * (np.where(deep, 0.24, 0.42) if in_ else 1.0) * float(kw.get('power', 1))
        dressing.hang('T_lan', P_, C, 'gongdeng', 'red', 1.1, 3, yaw=0.0, power=pw, gain=np.array([0.45, 0.0, 0.45, 0.3, -0.38])[:len(xm)] + in_)
    for x, y in ((-6, -640), (6, -640)) if 'porch' not in kw else ():
        lt = bpy.data.lights.new('l', 'POINT'); lt.energy = 400; lt.color = (1, 0.45, 0.2); lt.shadow_soft_size = 0.1
        o = bpy.data.objects.new('l', lt); C.objects.link(o); o.location = (x, y, 3.0)
if piece == 'crag':                           # the garden's artificial hill, at (38, 420)
    from fc import sculpt
    sculpt.crag('Crag', 38, 420, C)
    g_ = core.MB()
    core.boxz(g_, -60, 380, -0.1, 100, 460, 0.0)
    g_.obj('ground3', [mats.mat('pave')], C)
if piece == 'tianyi':                         # the garden's brick gate with its glazed screens, at y 327
    from fc import site
    site.tianyi(C)
    dressing.hang('T_side', [(sx * 2.35, site.TIANYI - 2.05, 2.35) for sx in (-1, 1)], C, 'gongdeng', 'red', 0.62, 50, yaw=0.0, power=[8.0, 10.5])
    g_ = core.MB()
    core.boxz(g_, -60, 280, -0.1, 60, 360, 0.0)
    g_.obj('ground3', [mats.mat('pave')], C)
if piece == 'gate':                           # a hall of the axis alone, with its own lanterns: which=qianqing_men|huangji_men|jianji|qianqing..., its name in site.build_halls
    from fc import site
    want, Real = kw.get('which', 'qianqing_men'), site.Hall

    class Only:
        def __init__(self, nm, *a, **k):
            self.h = Real(nm, *a, **k) if nm.lower().startswith(want) and not nm.lower().startswith(want + '_') else None

        def build(self, C_):
            return self.h.build(C_) if self.h else self
    site.Hall = Only
    try:
        H_ = site.build_halls(C)
    except Exception:
        raise
    finally:
        site.Hall = Real
    site.eave_lanterns(H_[want], C, level=float(kw.get('level', 1.2)), every=1, inside='all')
    g_ = core.MB()
    core.boxz(g_, -60, H_[want].y - 60, H_[want].z - 0.6, 60, H_[want].y + 40, H_[want].z - 0.5)
    g_.obj('ground3', [mats.mat('pave')], C)
if piece == 'vault':                          # the platform of the 承天門 with its five passages, the lanterns in them and the posts before it, in its own place
    from fc import site, parts
    mb = core.MB()
    y_ = site.Y['chengtian']
    ar_ = [(0, 6.5, 7.5), (-14, 5.5, 6.5), (14, 5.5, 6.5), (-27, 4.5, 5.5), (27, 4.5, 5.5)]
    parts.gate_platform(mb, 60, 20, 13.0, ar_, 0, 1, 2, batter=0.39, M=core.T(0, y_, 0), parapet=True, mat_cap=3, door_at=0.2, mat_door=4, mat_base=5, mat_snow=6, mat_vault=7)
    mb.obj('platform', [mats.mat(m) for m in ('wall_red', 'brick_gray', 'pave', 'ridge_y', 'gate_door', 'marble', 'snow', 'brick_vault')], C)
    core.boxz(mb2_ := core.MB(), -90, y_ - 120, -0.3, 90, y_ + 40, 0.0); mb2_.obj('ground', [mats.mat('pave')], C)
    k_ = np.array([1.0, 0.4, 0.62, 0.3, 0.16])
    dressing.door_lanterns('Chengtian_door_lan', [(cx, y_ - 16.2, zc) for cx, zc in ((0, 10.75), (-14, 9.25), (14, 9.25), (-27, 7.75), (27, 7.75))], C, 0.95, 0.9, seed=49, power=0.6 * 108.0 * k_, gain=0.1 + 0.8 * k_)
    x_ = np.array([(-33.0, 0.55), (-20.4, 0.75), (-7.2, 1.0), (7.0, 0.75), (20.7, 0.9), (32.6, 0.45)])
    dressing.lamp_posts('Chengtian_door', [(x, y_ - 23.5, 0.0) for x in x_[:, 0]], 0.0, C, seed=41, scale=0.8, power=66.0 * x_[:, 1], gain=0.8 + 1.2 * x_[:, 1], pale=True)
if piece == 'columns':                        # lacquered columns on their drums, lanterns between them, as on the porch of the great hall
    for k_, x_ in enumerate((-6.4, -2.2, 2.2, 6.4)):
        mb = core.MB()
        core.cyl(mb, (3.1 * k_, 0.0, 0.0), 0.53, 7.6, n=48, mat=0, r2=0.5)
        o_ = mb.obj('T_column_%d' % k_, [mats.mat('verm')], C)
        o_.location = (x_ - 3.1 * k_, -628.0, 0.0)
    dressing.hang('T_lan', [(0.0, -628.2, 3.6), (4.3, -628.2, 3.6), (-4.4, -628.2, 3.6)], C, kind='gongdeng', color='panel', scale=1.25, seed=5, power=float(kw.get('power', 60.0)))
    core.boxz(mb := core.MB(), -14, -624.4, 0, 14, -624.0, 8.0); mb.obj('T_back', [mats.mat('verm')], C)
if piece == 'eave':                           # where the snow ends under the eaves of the 乾清宮, in its own place: paving, columns and a slab for the roof (cam and tgt as in shot 9)
    from fc import parts
    e_ = core.MB()
    core.boxz(e_, -32, 140, 2.0, 32, 178, 2.9)
    e_.obj('deck', [mats.mat('pave')], C)
    e_ = core.MB()
    core.boxz(e_, -25, 146.1, 9.6, 25, 176, 10.4)
    core.boxz(e_, -18.6, 152.5, 2.9, 18.6, 170, 9.6)
    for x_ in np.cumsum([-22.8, 4.2, 4.8, 5.2, 5.4, 6.4, 5.4, 5.2, 4.8, 4.2]):
        for y_ in (148.3, 173.7):
            core.cyl(e_, (x_, y_, 2.9), 0.36, 6.7, 20)
    for y_ in (154.0, 160.0, 166.0):
        core.cyl(e_, (-22.8, y_, 2.9), 0.36, 6.7, 20)
    e_.obj('hall', [mats.mat('verm')], C)
    parts.railing('Rl', parts.offset_poly(np.array([(-32, 140), (32, 140), (32, 178), (-32, 178)], float), -0.3), 2.9, C, gaps=[(-5.8, 5.8, 100, 145)])
if piece == 'stream':                         # the inner 金水河 with its bridges, in its own place (cam and tgt as at the end of shot 5)
    from fc import site
    site.jinshui_inner(C)
    e_ = core.MB()
    xs_, yc_, w_ = site._inner_river()
    for x0_, x1_, ya_, yb_ in zip(xs_[:-1], xs_[1:], yc_[:-1], yc_[1:]):
        for s_ in (1, -1):
            q_ = [(x0_, ya_ + s_ * w_ / 2, 0.0), (x1_, yb_ + s_ * w_ / 2, 0.0), (x1_, yb_ + s_ * 90, 0.0), (x0_, ya_ + s_ * 90, 0.0)]
            e_.add(q_, [(0, 1, 2, 3)[::s_]], mat=0)
    e_.obj('T_banks', [mats.mat('pave')], C)
    bpy.data.objects['ground'].hide_render = True
if piece == 'porch':                          # the front of the 皇極殿 as shot 7 comes to rest on it: the hall alone on its deck, its lanterns, the posts and the guards
    from fc import site, people
    hh = site.huangji_dian(C)
    if 'lamps' in kw:                         # lamps=1.5: another level for them
        site.HUANGJI_LAMPS['level'] = float(kw['lamps'])
    site.eave_lanterns(hh, C, **site.HUANGJI_LAMPS)
    y_ = site.Y['huangji']
    dk_ = core.MB(); core.boxz(dk_, -60, y_ - 40, 8.0, 60, y_ + 40, 8.13); dk_.obj('deck', [mats.mat('pave')], C)
    dressing.lamp_posts('Santai', [(-7.4, y_ - 20.9, 8.13), (7.4, y_ - 20.9, 8.13)], [math.pi / 2, -math.pi / 2], C, seed=74, scale=0.8)
    G_ = core.coll('Porch_guards', C)
    people.guards(G_, 'Guards', [(-5.5, -120.9, 8.13), (9.4, -121.8, 8.13)], [-1.27, -0.62])
    people.from_below(G_, C, 'Guards_porch', [(-5.5, -120.9, 8.13, -1.27), (9.4, -121.8, 8.13, -0.62)], power=float(kw.get('below', 14.0)))
if piece == 'hills':                          # the hills on the horizon over an empty plain (cam and tgt as in shot 1)
    from fc import site
    g_ = core.MB(); core.boxz(g_, -60000, -60000, -0.3, 60000, 60000, 0.0); g_.obj('ground', [mats.mat('ground')], C)
    site.distant_hills(C)
if piece == 'roof':                           # a roof on its own, its eave at z 0: kind=wudian|xieshan|skirt|zanjian
    from fc import roof
    rb = core.MB()
    k_ = kw.get('kind', 'wudian')
    r_ = roof.Roof(k_, 20.0, 12.0 if k_ != 'zanjian' else 20.0, 0.0, 2.6, scale=float(kw.get('scale', 1.0)), beasts=9, finial=k_ == 'zanjian',
                   skirt_t=0.4 if k_ == 'skirt' else None)
    r_.shelter = float(kw.get('shelter', 0.0))
    r_.at(core.T(0, -628, 0))
    r_.slides = float(kw.get('slides', 0.0))
    if 'seed' in kw:                                                # (another place, another way the snow lies)
        r_.spot = (float(kw['seed']), 0.0)
    pl_ = r_._lie(0)
    dd_ = r_._deep(pl_, *np.meshgrid(pl_['U'], np.linspace(0, pl_['run'], 60)))
    print('ROOF snow, m over the crests at the eave, half-way and at the ridge:', [round(float(v), 3) for v in dd_[[2, 30, 57]].mean(1)], 'crests bare:', round(float((dd_ < 0.01).mean()), 3))
    r_.build(rb, M=core.T(0, -628, 0))
    ro = rb.obj('T_roof', roof.roof_mats('y'), C)
    print('ROOF verts', rb.n, 'ridge', [round(v, 2) for v in ro.dimensions])
cam = env.camera('Cam', float(kw.get('lens', 28)))
env.moon(**({'az': float(kw['az']), 'el': float(kw['el'])} if 'az' in kw else {}))
env.render_settings('CYCLES', tuple(int(v) for v in kw.get('res', '960x540').split('x')), samples=int(kw.get('spp', 16)))
look.apply(**({'moon_az': float(kw['az']), 'moon_el': float(kw['el'])} if 'az' in kw else {}), **{k[5:]: v for k, v in kw.items() if k.startswith('look.')})
loc = Vector([float(v) for v in kw.get('cam', '-34,-705,7').split(',')])
tgt = Vector([float(v) for v in kw.get('tgt', '0,-628,13').split(',')])
cam.location = loc
cam.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.render.filepath = out
env.set_pixel(bpy.context.scene)
if 'thin' in kw:                              # thin=0.03: every mesh drawn together in cells of so many metres, as the film's scenes are (fc/cull.py)
    from fc import cull
    for ob_ in cull._shown():
        if ob_.type == 'MESH' and len(ob_.data.polygons) > 1500:
            got_ = cull._clustered(ob_.data, float(kw['thin']))
            print('THIN', ob_.name, len(ob_.data.polygons), '->', got_ and len(got_[0].polygons))
            if got_:
                ob_.data = got_[0]
if 'raw' in kw:                               # raw=1: the layers for tests/t_grade.py beside the picture
    env.raw_layers(bpy.context.scene, os.path.dirname(os.path.abspath(out)), os.path.splitext(os.path.basename(out))[0])
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('RENDER_TIME', round(time.time() - t0, 1))
print('MOON shines from', [round(v, 2) for v in bpy.data.objects['Moon'].matrix_world.col[2][:3]])
if 'strips' in kw:                            # strips=3: the same picture as render_film.py --strips makes it, in strips graded by themselves
    #                                           box=x0,y0,x1,y1: and that part of it alone, in two strips, as --men makes it
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'render'))
    import strips
    sc, n_, d_ = bpy.context.scene, int(kw['strips']), os.path.dirname(os.path.abspath(out))
    W_, H_ = sc.render.resolution_x, sc.render.resolution_y
    env.fit(sc.compositing_node_group, W_)
    bpy.ops.render.render(write_still=True)                 # (its vignette fitted to the size)
    fmt = {k: getattr(sc.render.image_settings, k) for k in ('file_format', 'color_mode', 'color_depth', 'compression')}
    strips.save_grade(sc, os.path.join(d_, 'strips_grade.blend'))
    box_ = tuple(int(v) for v in kw['box'].split(',')) if 'box' in kw else None
    strips.drop(d_, 1, n_)
    strips.drop(d_, 2, 2)
    strips.render(sc, d_, 1, n_)
    if box_:
        strips.render(sc, d_, 2, 2, box_)
    g = strips.open_grade(os.path.join(d_, 'strips_grade.blend'), W_, H_, env.fit)
    for k, v in fmt.items():
        setattr(g.render.image_settings, k, v)
    p2 = out[:-4] + '_strips.png'
    t0 = time.time()
    strips.grade(g, d_, 1, n_, p2)
    A, B = (np.array(__import__('PIL.Image').Image.open(p).convert('RGB'), float) for p in (out, p2))
    D = np.abs(A - B).max(-1)
    print('STRIPS graded in', round(time.time() - t0, 1), 's; difference mean', round(D.mean(), 3), 'max', D.max(), 'over 3 of 255:', round((D > 3).mean(), 5),
          'rows of the seams', [round(D[r[2] - 6:r[2] + 6].mean(), 3) for r in strips.rows(H_, n_)[1:]])
    if box_:
        strips.grade(g, d_, 2, 2, out[:-4] + '_part.png')
        x0, y0, x1, y1 = box_
        D = np.abs(A - np.array(__import__('PIL.Image').Image.open(out[:-4] + '_part.png').convert('RGB'), float)).max(-1)[y0:y1, x0:x1]
        print('PART difference mean', round(D.mean(), 3), 'max', D.max(), 'over 3 of 255:', round((D > 3).mean(), 5), 'at its seam', round(D[(y1 - y0) // 2 - 6:(y1 - y0) // 2 + 6].mean(), 3),
              'along its border', round(np.concatenate([D[:8].ravel(), D[-8:].ravel(), D[:, :8].ravel(), D[:, -8:].ravel()]).mean(), 3))
