"""The detectors of exact_transport.py: scenes.py, TriChroma's tape fixtures, small ones full of special cases, and those of cells.py."""
import numpy as np
from chroma import make
from chroma.detector import Detector
from chroma.geometry import Mesh, Solid
from chroma.transform import make_rotation_matrix
from chroma.triton.tape import fixtures

import scenes
from exact import cells
from exact.cells import plane
from scenes import FOREVER, W, Scene, material, surface, uniform_points


def flat(geo):
    geo.flatten()
    return geo


def fixture(name):
    """A detector of TriChroma's tapes. The default engine has no complex, dichroic and angular surfaces: they become default ones here."""
    def build():
        d = fixtures.build_detector(name)
        for s in d.unique_surfaces:
            if s is not None and s.model not in (0, 2):
                s.model = 0
                for key, value in dict(detect=0.3, absorb=0.1, reflect_diffuse=0.2, reflect_specular=0.2).items():
                    s.set(key, value)
        flat(d)
        if name == "synthetic":
            return Scene(d, uniform_points(-40, 40), 420.0, (150.0, 600.0))
        pos = np.random.default_rng(1).uniform(-15, 15, (200, 3)) + np.where(np.arange(200) % 2, 1000, -1000)[:, None] * [1, 0, 0]
        return Scene(d, pos.astype(np.float32), 128.0 if name.endswith("vuv") else 450.0, (120.0, 140.0) if name.endswith("vuv") else (390.0, 495.0))
    return build


def wires():
    """Wire planes of every kind, a metre and more from the origin: thin, fat and overlapping wires, crossing planes, a single wire, wires that end
    in the open, run through the walls and touch them, transparent wires, a plane without a surface (never hit), planes parallel to no axis."""
    argon, steel, glass = material("argon", 1.38, 5000.0, 900.0), material("steel", 1.07, 0.0, 0.0), material("glass", 1.5, 300.0, 200.0)
    gap = surface("gap", absorb=0.1, reflect_specular=0.3, reflect_diffuse=0.2)  # 0.4 pass
    polished = surface("polished", absorb=0.2, reflect_specular=0.8)
    shifter = surface("shifter", 2, absorb=0.4, reemit=0.8, reflect_specular=0.1, reflect_diffuse=0.1, reemission_cdf=np.clip((W - 400) / 100, 0, 1))
    geo = Detector(argon)
    c = np.array([1600.0, -900.0, 300.0])
    geo.add_solid(Solid(make.box(400, 400, 400), argon, argon, surface=surface("walls", reflect_diffuse=0.4, reflect_specular=0.5, absorb=0.1)), displacement=c)
    geo.add_pmt(Solid(make.sphere(30.0, 12), glass, argon, surface=surface("eye", detect=0.5, absorb=0.1)), displacement=c + [0, 0, -120])
    for i, (m, s) in enumerate([(steel, polished), (glass, gap), (glass, shifter)]):  # registers the wires' materials and surfaces
        geo.add_solid(Solid(make.box(1.0, 1.0, 1.0), m, argon, surface=s), displacement=c + [150, 150, 10 * i])
    x, y, z = np.eye(3)
    a = np.array([0.8, 0.1, 0.59]); a /= np.linalg.norm(a)
    b = np.cross(a, [0.05, 1.0, -0.1]); b /= np.linalg.norm(b)
    on = dict(material_outer=argon)
    geo.wireplanes = [
        plane(c + [100, 0, 0], y, z, 3.0, 0.075, (-250, 250), (-60, 60), surface=polished, material_inner=steel, **on),
        plane(c + [103, 0, 0], z, y, 3.0, 0.075, (-200, 200), (-60, 60), v0=0.7, surface=polished, material_inner=steel, **on),
        plane(c + [-100, 0, 0], y, z, 10.0, 3.0, (-50, 80), (-8, 9), surface=gap, material_inner=glass, **on),
        plane(c + [-60, 0, 0], y, z, 10.0, 6.0, (-90, 90), (-5, 5), surface=gap, material_inner=glass, **on),     # overlap
        plane(c + [-60, 0, 0], z, y, 40.0, 4.0, (-100, 100), (-2, 2), surface=shifter, material_inner=glass, **on),  # cross the last ones
        plane(c + [30, 20, 10], a, b, 25.0, 2.0, (-70, 70), (-3, 3), v0=1.3, surface=shifter, material_inner=glass, **on),
        plane(c + [198, 0, 0], y, z, 12.0, 2.0, (-90, 90), (-7, 7), surface=gap, material_inner=glass, **on),  # touch the wall
        plane(c + [0, 0, 60], x, y, 1000.0, 5.0, (-40, 40), (0, 0), surface=polished, material_inner=steel, **on),
        plane(c + [0, 100, 0], x, z, 5.0, 1.0, (-100, 100), (-9, 9), surface=None, material_inner=steel, **on)]
    return Scene(flat(geo), (uniform_points(-190, 190) + c).astype(np.float32), 450.0, (300.0, 700.0))


def odds():
    """A box of oddities: more boxes than are tested as boxes, nested, touching, coincident and duplicate solids, sheets down to 0.1 um, media with
    absorption or scattering length 0, faces cut in many triangles, mirrored, scaled and turned meshes, zero-area, duplicate and lone triangles,
    and 200 materials and surfaces."""
    air, glass, dense = material("air", 1.0, FOREVER, 5000.0), material("glass", 1.5, 400.0, 300.0), material("dense", 2.4, 100.0, 1000.0)
    black, still = material("black", 1.2, 0.0), material("still", 1.0, 50.0, 0.0)
    both = material("both", 1.1, 0.0, 0.0)
    eye = surface("eye", detect=0.5, absorb=0.2, reflect_diffuse=0.1, reflect_specular=0.1)
    milk = surface("milk", reflect_diffuse=1.0)
    geo = Detector(air)
    add = lambda mesh, inner, outer=air, s=None, at=(0, 0, 0), turn=None: geo.add_solid(Solid(mesh, inner, outer, surface=s), turn, at)
    add(make.box(600, 600, 600), air, s=surface("walls", reflect_specular=0.6, reflect_diffuse=0.3, absorb=0.1))
    # nested boxes that share a face, an edge and a corner; boxes that touch; the same box twice
    add(make.box(200, 200, 200), glass, at=(-200, -200, -200))
    add(make.box(100, 100, 100), dense, glass, at=(-250, -200, -200))
    add(make.box(50, 50, 50), air, dense, at=(-275, -225, -225))
    for i, m in enumerate((glass, dense, glass)):
        add(make.box(40, 40, 40), m, at=(-60 + 40 * i, -200, -200))
    for m, s in ((glass, None), (dense, eye)):
        add(make.box(60, 60, 60), m, s=s, at=(100, -200, -200))
    # sheets
    for i, d in enumerate((1.0, 1e-2, 1e-3, 1e-4, 3e-5)):
        add(make.box(80, d, 80), glass, s=(None, eye, milk, None, milk)[i], at=(200, -150 + 30 * i, -200))
        add(Mesh(make.box(1, 1, 1).vertices * [80, 80, d], make.box(1, 1, 1).triangles), dense, at=(200, -100, -90 + 10 * i),
            turn=make_rotation_matrix(0.3 * i, np.array([1.0, 0, 0])))
    # media of length 0
    for i, m in enumerate((black, still, both)):
        add(make.box(40, 40, 40), m, at=(-200 + 60 * i, 0, -200))
        add(make.sphere(20.0, 10), m, at=(-200 + 60 * i, 60, -200))
    # a box whose faces are cut in strips
    v, t = [], []
    for z in (0.0, 1.0):
        for j in range(5):
            v += [[j / 4 * 50, 0, z * 50], [j / 4 * 50, 50, z * 50]]
    for z in (0, 10):
        for j in range(4):
            a, b, c, d = np.array([2 * j, 2 * j + 2, 2 * j + 3, 2 * j + 1]) + z
            t += [[a, b, c], [a, c, d]] if z else [[a, c, b], [a, d, c]]
        t += [] if z else [[2 * j + s, 2 * j + 2 + s, 2 * j + 12 + s] if not s else [2 * j + s, 2 * j + 12 + s, 2 * j + 2 + s] for j in range(4) for s in (0, 1)]
        t += [] if z else [[2 * j + s, 2 * j + 12 + s, 2 * j + 10 + s] if not s else [2 * j + s, 2 * j + 10 + s, 2 * j + 12 + s] for j in range(4) for s in (0, 1)]
    t += [[0, 10, 11], [0, 11, 1], [8, 9, 19], [8, 19, 18]]
    add(Mesh(v, t), glass, s=surface("half", reflect_specular=0.2, absorb=0.1), at=(-200, 150, -200))
    # meshes: a cone, plain, turned, mirrored and scaled; a cylinder flush with the wall and one flush with that; a mesh with bad triangles
    cone = make.cylinder(30.0, 60.0, 0.0, nsteps=9)
    turn = make_rotation_matrix(1.1, np.array([0.6, 0.0, 0.8]))
    for i, r in enumerate((np.eye(3), turn, np.diag([1.0, 1.0, -1.0]), turn @ np.diag([-1.0, 1.0, 1.0]), 1.5 * turn)):
        geo.add_pmt(Solid(cone, dense, air, surface=eye if i % 2 else None), r, (-200 + 100 * i, 0, 0))
    add(make.cylinder(40.0, 20.0, nsteps=16), glass, at=(-100, 290, 100))
    add(make.cylinder(40.0, 20.0, nsteps=16), dense, at=(-100, 270, 100))
    add(make.cylinder(40.0, 20.0, nsteps=16), dense, at=(0, 290, 100))
    add(make.cylinder(20.0, 20.0, nsteps=16), glass, dense, at=(0, 290, 100))
    ball = make.sphere(30.0, 8)
    bad = np.concatenate([ball.triangles, ball.triangles[:5], [[3, 3, 7], [1, 2, 1]]])
    add(Mesh(ball.vertices, bad, remove_null_triangles=False), glass, at=(100, 200, 100))
    add(Mesh([[0, 0, 0], [100, 0, 0], [0, 80, 60]], [[0, 1, 2]]), air, s=eye, at=(150, 150, 150))
    # 200 materials and surfaces
    for i in range(200):
        s = surface(f"s{i}", detect=0.1 + 0.002 * i, absorb=0.05, reflect_specular=0.001 * i)
        geo.add_pmt(Solid(make.box(12, 12, 12) if i % 2 else make.sphere(7.0, 5), material(f"m{i}", 1 + 0.004 * i, 5.0 + i, 300.0 - i), air, surface=s),
                    displacement=(-285 + 30 * (i % 20), -285 + 30 * (i // 20), 200))
    return Scene(flat(geo), uniform_points(-295, 295), 450.0, (200.0, 800.0))


def tank():
    """A round tank of mesh (searched last) with parts mounted flush on its flat ends, three solutes that re-emit, and a WLS sheet."""
    ls, glass, air = material("ls", 1.5, 200.0, 400.0), material("glass", 1.47, 1000.0), material("air", 1.0)
    time = np.arange(0, 1000, 0.05)
    for length, prob, start in ((300.0, 0.9, 300), (900.0, 0.8, 400), (1800.0, 0.5, 500)):
        ls.comp_absorption_length.append(np.column_stack((W, np.full(len(W), length))))
        ls.comp_reemission_prob.append(np.column_stack((W, np.full(len(W), prob))))
        ls.comp_reemission_wvl_cdf.append(np.column_stack((W, np.clip((W - start) / 90, 0, 1))))
        cdf = 1 - np.exp(-time / (start / 100))
        ls.comp_reemission_time_cdf.append(np.column_stack((time, cdf / cdf[-1])))
    tyvek = surface("tyvek", reflect_diffuse=0.7, reflect_specular=0.1, absorb=0.1)
    sheet = surface("sheet", 2, absorb=0.3, reemit=0.6, reflect_specular=0.2, reflect_diffuse=0.2, reemission_cdf=np.clip((W - 420) / 60, 0, 1))
    geo = Detector(air)
    geo.add_solid(Solid(make.cylinder(500.0, 1000.0, nsteps=48), ls, air, surface=tyvek))
    geo.add_solid(Solid(make.sphere(150.0, 20), glass, ls, surface=sheet))
    for i in range(6):
        at = np.array([300 * np.cos(i), 0, 300 * np.sin(i)])
        geo.add_pmt(Solid(make.cylinder(60.0, 40.0, nsteps=12 + i), glass, ls, surface=surface(f"pmt{i}", detect=0.3) if i % 2 else None),
                    make_rotation_matrix(0.4 * i, np.array([0, 1.0, 0])), at + [0, 480 if i % 2 else -480, 0])
    return Scene(flat(geo), uniform_points(-490, 490, keep=lambda p: p[:, 0] ** 2 + p[:, 2] ** 2 < 480**2), 380.0, (300.0, 600.0))


def mirrors():
    """Perfect mirrors: every photon goes on until max_steps."""
    return Scene(flat(scenes.wall(reflect_specular=0.9, reflect_diffuse=0.1)), uniform_points(-499, 499), 450.0, (300.0, 700.0))


def void():
    """Vacuum in a box of 200 m: free paths up to 1e31 mm."""
    return Scene(flat(scenes.medium(1.0)), uniform_points(-9e4, 9e4), 450.0, (300.0, 700.0))


def slab():
    return Scene(flat(scenes.slab()), uniform_points(-1500, 1900), 450.0, (300.0, 700.0))


SCENES = {**scenes.SCENES, **{name: fixture(name) for name in ("synthetic", "reflect3wires_vuv", "pixel_vuv")},
          **{f.__name__: f for f in (wires, odds, tank, mirrors, void, slab)}, **cells.SCENES}
