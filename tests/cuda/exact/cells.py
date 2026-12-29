"""Small detectors with a cell (goop_cuda/transport/geometry.h), where the tracer skips most searches: each has one special case; and random ones."""
import re

import numpy as np
from chroma import make
from chroma.detector import Detector
from chroma.geometry import Mesh, Solid
from chroma.transform import make_rotation_matrix

from scenes import FOREVER, W, Scene, material, surface, uniform_points

X, Y, Z = np.eye(3)
WALL = dict(reflect_specular=0.5, reflect_diffuse=0.4, absorb=0.1)
MIRROR = np.diag([1.0, 1.0, -1.0])


def plane(at, u, v, pitch, radius, length, k, v0=0.0, **rest):
    """A wire plane: wires of `length` = (from, to) along u, numbers k = (first, last) along v."""
    return dict(origin=list(at), u=u, v=v, pitch=pitch, radius=radius, umin=length[0], umax=length[1], vmin=(k[0] - 0.4) * pitch + v0, vmax=(k[1] + 0.4) * pitch + v0,
                v0=v0, color=0, **rest)


def boxes(size, m, **walls):
    """The boxes `size` around the origin, the outer ones first; walls: of the last one."""
    geo = Detector(m)
    for s in size[:-1]: geo.add_solid(Solid(make.box(s, s, s), m, m, surface=surface("black", absorb=0.8, reflect_diffuse=0.2)))
    geo.add_solid(Solid(make.box(size[-1], size[-1], size[-1]), m, m, surface=surface("walls", **walls or WALL)))
    return geo


def sensors(geo, m, mesh, places, turn=None):
    s = Solid(mesh, material("glass", 1.5, 100.0), m, surface=surface("eye", detect=0.6, absorb=0.2))
    for at in places: geo.add_pmt(s, turn, at)
    return geo


def scene(geo, wavelength=450.0, size=900.0):
    geo.flatten()
    return Scene(geo, uniform_points(-size, size), wavelength, (300.0, 700.0))


def grid(step, *y): return [(step * i, h, step * j) for i in range(-2, 3) for j in range(-2, 3) for h in y]


def mirrored():
    """Sensors that are mirror images of one shape: their triangles wind the other way round, so that TriChroma sees their glass outside."""
    m = material("fluid", 1.3, 3e3, 2e3)
    return scene(sensors(boxes([2000], m), m, make.sphere(80, 12), grid(350, -860, 860), MIRROR))


def foil():
    """Walls that shift the wavelength, as a foil or a coated window, and sensors behind them: light re-emitted outwards leaves the cell."""
    m = material("fluid", 1.3, 3e4, 2e3)
    geo = Detector(m)
    geo.add_solid(Solid(make.box(3000, 3000, 3000), m, m, surface=surface("black", absorb=1)))
    geo.add_solid(Solid(make.box(2000, 2000, 2000), m, m, surface=surface("foil", 2, absorb=0.7, reemit=0.9, reflect_diffuse=0.1, reemission_cdf=np.clip((W - 420) / 60, 0, 1))))
    return scene(sensors(geo, m, make.sphere(80, 12), grid(350, 1150)))


def column():
    """64 sensors along an edge of the cell, beyond two sides of the void: a ray along them is near each of them twice."""
    m = material("fluid", 1.3, FOREVER, 1e5)
    return scene(sensors(boxes([1000], m), m, make.sphere(5, 8), [(470, 0, 0), (0, 470, 0)] + [(480, 480, z) for z in np.linspace(-475, 475, 64)]), size=450)


def crowd(side=105):
    """66,150 sensors on the six walls, more than 2^16."""
    m = material("fluid", 1.3, FOREVER, 1e5)
    dot = make.cylinder(4, 8, nsteps=6)
    at = 30 * (np.arange(side) + 0.5) - 15 * side
    y, z = (x.ravel() for x in np.meshgrid(at, at))
    return scene(sensors(boxes([30.0 * side], m), m, dot, [np.roll([s * (15.0 * side - 10), b, c], a) for a in range(3) for s in (-1, 1) for b, c in zip(y, z)]), size=1500)


def glow(components=2):
    """A medium that re-emits what it absorbs, and nothing that shifts at a surface."""
    m = material("fluid", 1.3, 500.0, 2e3)
    dissolve(m, components)
    return scene(sensors(boxes([2000], m), m, make.sphere(80, 12), grid(350, -860, 860)))


def dissolve(m, components, prob=0.7):
    t = np.arange(0, 100, 0.1)
    for k in range(components):
        m.comp_absorption_length.append(np.column_stack((W, components * np.asarray(m.absorption_length)[0, 1] * np.ones(len(W)))))
        m.comp_reemission_prob.append(np.column_stack((W, np.full(len(W), prob))))
        m.comp_reemission_wvl_cdf.append(np.column_stack((W, np.clip((W - 380 - 30 * k) / 80, 0, 1))))
        c = 1 - np.exp(-t / (3 + k))
        m.comp_reemission_time_cdf.append(np.column_stack((t, c / c[-1])))


def fences(short=0.0, origin=0.0, slanted=True, wired=True, at=900.0, size=(2000,), turn=None, few=False, side=0):
    """Three wire planes at each end of the box, small sensors behind them. The wires reach the corners of the box less `short`; planes whose coordinates begin at `origin` across the wires;
    wires without a surface; planes at `at`; `few`: too few wires for the box; the sensors along the axis `side`."""
    m, steel = material("fluid", 1.3, 3e4, 3e3), material("steel", 1.07, 0.0, 0.0)
    shine = surface("shine", reflect_specular=0.7, absorb=0.3)
    geo = boxes(size, m)
    sensors(geo, m, make.cylinder(30, 20, nsteps=12), [np.roll([s * 975, y, z], side) for s in (-1, 1) for y in (-960, -300, 400) for z in (-800, 0, 960)], turn if turn is not None else make_rotation_matrix(np.pi / 2, Z))
    c = np.cos(np.pi / 6)
    first = (c * Y + 0.5 * Z, c * Z - 0.5 * Y, 1000 * (c + 0.5)) if slanted else (Z, Y, 1000.0)
    geo.wireplanes = []
    for s in (1, -1):
        for i, (u, v, end, cut) in enumerate(((*first, short), (Y, Z, 1000.0, short), (*first, -1.0))):
            v0 = (1000 * (Y + Z) @ v) % 3.0  # a wire runs into a corner
            n = 100 if few else 460
            geo.wireplanes.append(plane(np.array([s * (at + 3 * i), 0, 0]) - origin * v, u, v, 3.0, 0.075, (cut - end, end - cut), (-n, n), v0=v0 + origin, surface=shine if wired else None, material_inner=steel, material_outer=m))
    return scene(geo, size=890)


def flush(size=2000.2):
    """Sensors with flat faces in the planes of the walls, from in front and from behind, and mirrors for walls: photons go on along the walls, a rounding error before or behind them."""
    m = material("fluid", 1.3, 3e4, 1e4)
    geo = boxes([1.5 * size, size], m, reflect_specular=0.95, reflect_diffuse=0.05)
    h = size / 2
    sensors(geo, m, make.cylinder(60, 40, nsteps=6), [(300 * i, y, 300 * j) for i in range(-3, 4) for j in range(-3, 4) for y in (h + 20, -h - 20 if (i + j) % 2 else -h + 20)])
    sensors(geo, m, make.cylinder(60, 40, nsteps=6), [(h + 20, 300 * i, 300 * j) for i in range(-3, 4) for j in range(-3, 4)], make_rotation_matrix(np.pi / 2, Z))
    return scene(geo)


def edges():
    """Sensors with large flat faces, turned, close together and one behind the other: triangles seen edge-on, whose distance is badly known."""
    m = material("fluid", 1.3, 3e4, 1e4)
    geo = boxes([2000], m)
    for k in range(60):
        turn = make_rotation_matrix(0.7 * k, np.array([0.6, 0.48, 0.64])) if k % 3 else make_rotation_matrix(0.3, Z)
        sensors(geo, m, make.cylinder(70, 30, nsteps=4 + k % 5), [((k % 10 - 4.5) * 170, 880 - 40 * (k % 3), (k // 10 - 2.5) * 260)], turn)
    return scene(geo, size=800)


def plates():
    """Flat sensors with a row of small ones around the rim, all faces in one plane: for a ray in that plane rounding alone decides which triangles it hits and at which t of theirs, and the
    small sensor that it meets just before the box of the flat one may be farther than that."""
    m = material("fluid", 1.3, 3e4, 1e4)
    geo, turn = boxes([2000], m), make_rotation_matrix(np.pi / 2, Z)
    for y in (-500, 0, 500):
        for z in (-500, 0, 500):
            sensors(geo, m, make.cylinder(100, 40, nsteps=6), [(920, y, z)], turn)
            sensors(geo, m, make.cylinder(10, 40, nsteps=3), [(920, y + r * np.cos(phi), z + r * np.sin(phi)) for r in (115, 135) for phi in np.linspace(0, 2 * np.pi, 16, endpoint=False) + 0.1], turn)
    return scene(geo, size=850)


def partition():
    """Two cells, one of them a cube around the origin: rays into its edges meet the partition and a wall at the very same distance."""
    m = material("fluid", 1.3, 3e4, 3e3)
    geo = Detector(m)
    geo.add_solid(Solid(make.box(2000, 2000, 3000), m, m, surface=surface("walls", **WALL)), displacement=(0, 0, 500))
    geo.add_solid(Solid(make.box(2000, 2000, 10), material("glass", 1.5, 100.0), m, surface=surface("half", absorb=0.3, reflect_specular=0.3)), displacement=(0, 0, 1005))
    return scene(sensors(geo, m, make.sphere(60, 12), [(350 * i, 930, 350 * j) for i in (-2, 0, 2) for j in (-2, 0, 2, 4)]))


def speck():
    """A tetrahedron of 4e-12 mm at the origin: the squares of its normals are 0 in float32."""
    m = material("fluid", 1.3, 3e4, 3e3)
    geo = sensors(boxes([2000], m), m, make.sphere(80, 12), grid(350, 860))
    return scene(sensors(geo, m, Mesh(4e-12 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]), [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]), [(0, 0, 0)]))


def windows():
    """Glass against two mirrors: light that comes back from such a mirror never enters the glass again, but leaves it twice, and each time its direction gets longer. Wires and sensors in between."""
    m, steel = material("fluid", 1.3, FOREVER, 1e6), material("steel", 1.07, 0.0, 0.0)
    geo = boxes([2000], m, reflect_specular=0.99, absorb=0.01)
    for y in (-995, 995): geo.add_solid(Solid(make.box(2000, 10, 2000), material("glass", 1.6, FOREVER), m), displacement=(0, y, 0))
    sensors(geo, m, make.cylinder(60, 40, nsteps=6), [(s * 970, y, z) for s in (-1, 1) for y in (-600, -200, 200, 600) for z in (-600, -200, 200, 600)], make_rotation_matrix(np.pi / 2, Z))
    geo.wireplanes = [plane((s * (900 + 3 * i), 0, 0), *uv, 3.0, 0.075, (-1000, 1000), (-333, 333), surface=surface("shine", reflect_specular=0.7, absorb=0.3), material_inner=steel, material_outer=m)
                      for s in (1, -1) for i, uv in enumerate(((Z, Y), (Y, Z)))]
    return scene(geo)


def capsule():
    """A cell beside a tank with sensors inside, whose mesh is around more than a quarter of the scene and therefore searched last."""
    m = material("fluid", 1.3, 1e4, 3e3)
    geo = Detector(m)
    geo.add_solid(Solid(make.box(4000, 2000, 2000), m, m, surface=surface("walls", **WALL)))
    geo.add_solid(Solid(make.cylinder(900, 1900, nsteps=40), m, m, surface=surface("half", reflect_specular=0.2, reflect_diffuse=0.2, absorb=0.1)), displacement=(1000, 0, 0))
    sensors(geo, m, make.sphere(100, 12), [(1000 + 400 * i, 400 * j, 0) for i in (-1, 0, 1) for j in (-1, 0, 1)] + [(-1800, 400 * j, 400 * i) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    return scene(geo)


def variant(components, shifts, wires, meshes):
    """TriChroma's kernel is compiled anew for these four, and which additions its compiler fuses may depend on them."""
    m = material("fluid", 1.3, 800.0, 2e3)
    dissolve(m, components)
    geo = Detector(m)
    cdf = np.clip((W - 420) / 60, 0, 1)
    geo.add_solid(Solid(make.box(2000, 2000, 2000), m, m, surface=surface("walls", 2, absorb=0.4, reemit=0.8, reflect_diffuse=0.4, reflect_specular=0.2, reemission_cdf=cdf) if shifts else surface("walls", **WALL)))
    if meshes: sensors(geo, m, make.sphere(80, 12), grid(350, -860, 860)[:meshes])
    else: geo.add_pmt(Solid(make.box(200, 200, 200), material("glass", 1.5, 100.0), m, surface=surface("eye", detect=0.6, absorb=0.2)), displacement=(500, 0, 0))
    shine, steel = surface("shine", reflect_specular=0.7, absorb=0.3), material("steel", 1.07, 0.0, 0.0)
    geo.wireplanes = [plane((s, 0, 0), Y, Z, 10.0, 0.5, (-1000, 1000), (-100, 100), surface=shine, material_inner=steel, material_outer=m) for s in (900, -900, 950, -950)[:wires]]
    return scene(geo)


SIZES = dict(random=1.0, tiny=1e-3, huge=1e3)


def random_detector(seed, scale=1.0):
    """Boxes, plates, sensors, wire planes, media, surfaces, places; every third one with wire planes that the tracer can judge as fences. 200 to 6000 mm, times `scale`."""
    fenced = seed % 3 == 0
    r = np.random.default_rng(seed)
    log = lambda lo, hi: float(10 ** r.uniform(np.log10(lo), np.log10(hi)))
    wavelength = float(r.choice([450.0, 128.0, 400.0, 412.3, 61.0, 994.0]))
    dispersion = 0.05 * (W - W[0]) / (W[-1] - W[0]) if r.random() < 0.5 else 0 * W
    m = material("fluid", 1.0 + 0.6 * r.random() + dispersion, scale * log(300, 1e6), scale * log(300, 1e6))
    if r.random() < 0.3: dissolve(m, r.integers(1, 5), r.uniform(0.3, 1))
    other = material("other", 1.0 + r.random(), log(10, 1e5), log(10, 1e5))
    steel, glass = material("steel", 1.07, 0.0, 0.0), material("glass", 1.5, 200.0, 1000.0)
    cdf = np.clip((W - r.uniform(200, 500)) / 80, 0, 1)

    def skin(shifting=0.15, detects=False, bare=0.15):
        a, d, s, f, _ = r.dirichlet(np.ones(5) * 0.7)
        if r.random() < shifting: return surface(f"shift{r.random()}", 2, absorb=a + d, reemit=0.8, reflect_specular=s, reflect_diffuse=f, reemission_cdf=cdf)
        if r.random() < bare and not detects: return None
        return surface(f"skin{r.random()}", absorb=a, detect=d if detects or r.random() < 0.2 else 0.0, reflect_specular=s, reflect_diffuse=f)

    size = scale * np.array([log(200, 6000) for _ in range(3)])
    far = float(r.choice([0, 0, 1e3, 1e5]))
    at = r.normal(size=3) * far if far else r.normal(size=3) * 10 * (r.random() < 0.5)
    geo = Detector(m)
    boxed = r.random() < 0.93 or fenced
    if boxed:
        if r.random() < 0.4: geo.add_solid(Solid(make.box(*(size * r.uniform(1.05, 1.6, 3))), m, m, surface=skin()), displacement=at)
        geo.add_solid(Solid(make.box(*size), m, m if r.random() < 0.7 else other, surface=skin()), displacement=at)
        for _ in range(int(r.choice([0, 1, 1, 2, 3, 20], p=[0.3, 0.25, 0.15, 0.15, 0.1, 0.05]))):
            a = r.integers(3)
            if r.random() < 0.5:  # a plate from wall to wall
                s, p = size.copy(), at.copy()
                s[a] = size[a] * log(1e-4, 0.1); p[a] += r.uniform(-0.4, 0.4) * size[a] * (r.random() < 0.6)
            else: s, p = size * r.uniform(0.02, 0.3, 3), at + (r.random(3) - 0.5) * size * 0.9
            geo.add_solid(Solid(make.box(*s), steel if r.random() < 0.5 else glass, m, surface=skin()), displacement=p)
    small = size.min()
    shapes = [make.sphere(0.03 * small, 10), make.cylinder(0.04 * small, 0.03 * small, nsteps=12), make.cylinder(0.05 * small, 0.06 * small, 0.02 * small, nsteps=16), make.sphere(0.05 * small, 24)]
    behind = r.random() < 0.25
    for wall in r.permutation(6)[:r.integers(1, 7)] if r.random() < 0.9 else []:
        a, sign, shape = wall // 2, 1 - 2 * (wall % 2), r.integers(len(shapes))
        sensor = Solid(shapes[shape], glass, m, surface=skin(0.1, True))
        inner = Solid(make.sphere(0.012 * small, 8), steel, glass, surface=skin(0.1, True)) if r.random() < 0.4 else None
        k, flush = r.integers(1, 7, 2), r.random() < 0.3
        for i in range(k[0]):
            for j in range(k[1]):
                p = np.zeros(3)
                p[a], p[(a + 1) % 3], p[(a + 2) % 3] = sign * size[a] * (0.5 + (0.03 if behind else 0 if flush else -r.uniform(0.03, 0.12))), ((i + 0.5) / k[0] - 0.5) * size[(a + 1) % 3], ((j + 0.5) / k[1] - 0.5) * size[(a + 2) % 3]
                turn = make_rotation_matrix(r.uniform(0, 6.28), (v := r.normal(size=3)) / np.linalg.norm(v)) if r.random() < 0.7 else np.eye(3)
                if r.random() < 0.15: turn = turn @ MIRROR
                if r.random() < 0.05: turn = turn * r.uniform(0.5, 2)
                geo.add_pmt(sensor, turn, p + at)
                if inner is not None: geo.add_pmt(inner, turn, p + at)
    if not geo.solids: geo.add_pmt(Solid(shapes[0], glass, m, surface=skin(0.1, True)), displacement=at)
    if r.random() < 0.5 or fenced:
        axes, a = np.eye(3), r.integers(3)
        b, c = (a + 1) % 3, (a + 2) % 3
        radius = 0.0002 * small * log(0.3, 10)
        pitch = radius * log(5, 80)
        kind, pairs = r.integers(3), r.integers(1, 5)
        if fenced: kind, radius = 0, min(radius, 0.4)
        geo.wireplanes = []
        for sign in (1, -1) if r.random() < 0.7 or fenced else (1,):
            for k in range(pairs if fenced else r.integers(1, 4)):
                phi = r.choice([0, np.pi / 2, np.pi / 3, -np.pi / 3, r.uniform(0, 3.14)])
                u = np.cos(phi) * axes[b] + np.sin(phi) * axes[c]
                if kind == 2: u = u + 0.1 * r.normal(size=3)
                L, n = size.max() if kind != 1 else size.max() * r.uniform(0.2, 0.6), int(size.max() / pitch) + 1
                center = at + sign * axes[a] * (size[a] * 0.3 + k * (2 * radius + 1 + 0.003 * small))
                if r.random() < 0.2 and not fenced: center = center + (axes[b] * r.normal() + axes[c] * r.normal()) * size.max()
                if n < 2**18: geo.wireplanes.append(plane(center, u, np.cross(axes[a], u), pitch, radius, (-L, L), (-n, n), v0=r.uniform(0, pitch), surface=skin(0.05, bare=0.0 if fenced else 0.15), material_inner=steel, material_outer=m))
    geo.flatten()
    lo, hi = (at - size / 2, at + size / 2) if boxed else geo.mesh.get_bounds()
    return Scene(geo, (lo + r.random((200, 3)) * (hi - lo)).astype(np.float32), wavelength, (300.0, 700.0))


def names(text):
    """"wire,random3-5,variants" -> the names of the scenes."""
    out = []
    for name in text.split(","):
        several = re.fullmatch(r"(random|tiny|huge)(\d+)-(\d+)", name)
        if name == "variants": out += [f"variant{c}{s}{w}{m}" for c in (0, 1, 2, 3, 4) for s in (0, 1) for w in (0, 1, 2) for m in (0, 1, 9)]
        elif several: out += [f"{several[1]}{k}" for k in range(int(several[2]), int(several[3]) + 1)]
        else: out.append(name)
    return out


def more(name):
    """Scenes too many or too slow to be among SCENES."""
    if name == "crowd": return {name: crowd}
    one = re.fullmatch(r"(random|tiny|huge|variant)(\d+)", name)
    if not one: return {}
    return {name: (lambda: variant(*map(int, one[2]))) if one[1] == "variant" else lambda: random_detector(int(one[2]), SIZES[one[1]])}


SCENES = {f.__name__: f for f in (mirrored, foil, column, glow, fences, flush, edges, plates, partition, speck, windows, capsule)} | {
    "flush exactly": lambda: flush(2000.0), "wires too short": lambda: fences(short=9e-4), "wires numbered from afar": lambda: fences(origin=1e6, slanted=False), "wires without a surface": lambda: fences(wired=False, turn=make_rotation_matrix(np.pi / 2, Z) @ MIRROR),
    "wires behind the walls": lambda: fences(at=1100.0, size=(3000, 2000), side=1), "few wires": lambda: fences(few=True)} | {f"random{k}": (lambda k=k: random_detector(k)) for k in (*range(12), 2001)}
