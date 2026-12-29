"""Chroma detectors to test the transport with.

    scene = SCENES["water"]()      # wire, pixel, water, scintillator, blobs
    scene.detector                 # flattened chroma Detector, as Tracer takes it
    scene.pos                      # [200, 3] float32 mm: source points
    scene.wavelength               # nm, for Tracer(wavelength=...)
    scene.spectrum                 # (lo, hi) nm, for photons given to trace_photons

The small scenes whose answer is known by hand are plain functions that return a detector: `medium`, `slab`, `wall`, `panels`.
"""
import dataclasses
import os

import numpy as np
import chroma.demo.pmt
from chroma import make
from chroma.demo import detector as demo_detector
from chroma.demo.optics import glass
from chroma.demo.pmt import build_8inch_pmt
from chroma.detector import Detector
from chroma.geometry import Material, Mesh, Solid, Surface, standard_wavelengths
from chroma.loader import create_geometry_from_obj
from chroma.transform import make_rotation_matrix

if "TRICHROMA" in os.environ:  # a source checkout of TriChroma: an installed one lacks the PMT profiles of `water` and `scintillator`
    chroma.demo.pmt.dirname = lambda _: os.environ["TRICHROMA"] + "/chroma/demo"
W = standard_wavelengths.astype(float)
FOREVER = 1e30  # mm


@dataclasses.dataclass
class Scene:
    detector: Detector
    pos: np.ndarray
    wavelength: float
    spectrum: tuple


def material(name, n=1.0, absorption=FOREVER, scattering=FOREVER):
    m = Material(name)
    m.set("refractive_index", n)
    m.set("absorption_length", absorption)
    m.set("scattering_length", scattering)
    return m


def surface(name, model=0, **probabilities):
    s = Surface(name, model=model)
    for key, value in probabilities.items():
        s.set(key, value)
    return s


def uniform_points(lo, hi, n=200, keep=lambda p: np.ones(len(p), bool)):
    p = np.random.default_rng(1).uniform(lo, hi, (100 * n, 3))
    return p[keep(p)][:n].astype(np.float32)


# ------------------------------------------------------------------ GOOP's detectors

def lartpc(config):
    from chroma_lar.geometry import build_detector_from_config
    pos = uniform_points(-2150, 2150, keep=lambda p: abs(p[:, 0]) > 4)
    return Scene(build_detector_from_config(config, flatten=True), pos, 450.0, (120.0, 600.0))


def wire():
    return lartpc("detector_config_reflect_reflect3wires")


def pixel():
    return lartpc("detector_config_pixel")


# ------------------------------------------------------------------ very different ones

def water():
    """A water sphere with 630 PMTs with light concentrators: one mesh repeated, turned every way; everything depends on the wavelength."""
    geo = demo_detector(pmt_radius=5000.0, sphere_radius=5600.0, spiral_step=500.0)
    return Scene(create_geometry_from_obj(geo), uniform_points(-4500, 4500, keep=lambda p: (p**2).sum(1) < 4500**2), 400.0, (330.0, 600.0))


def scintillator():
    """A cylinder of scintillator with two re-emitting solutes in an acrylic vessel, inside a sheet of wavelength shifter that also lets light
    through and a tank with a shifting, diffuse wall and 240 PMTs."""
    dispersion = 0.01 / (W / 1000) ** 2
    ls = material("scintillator", 1.45 + dispersion, scattering=9000 * (W / 400) ** 4)
    solutes = [150 + 5e4 / (1 + np.exp((390 - W) / 8)), 60 + 8e4 / (1 + np.exp((430 - W) / 8))]
    ls.set("absorption_length", 1 / sum(1 / a for a in solutes))
    time = np.arange(0, 1000, 0.05)
    for length, prob, start, tau in zip(solutes, (0.8, 0.9), (380, 420), (3.0, 1.5)):
        ls.comp_absorption_length.append(np.column_stack((W, length)))
        ls.comp_reemission_prob.append(np.column_stack((W, np.where(W < 500, prob, 0.1))))
        ls.comp_reemission_wvl_cdf.append(np.column_stack((W, np.clip((W - start) / 80, 0, 1))))
        cdf = 1 - np.exp(-time / tau)
        ls.comp_reemission_time_cdf.append(np.column_stack((time, cdf / cdf[-1])))
    acrylic = material("acrylic", 1.48 + dispersion, 2000.0, 20000.0)
    oil = material("oil", 1.42 + dispersion, 8000.0, 15000.0)
    shifted = np.clip((W - 430) / 100, 0, 1)
    sheet = surface("sheet", 2, absorb=np.where(W < 430, 0.6, 0.02), reemit=0.9, reflect_diffuse=0.1, reflect_specular=0.05, reemission_cdf=shifted)
    wall = surface("wall", 2, absorb=np.where(W < 430, 0.7, 0.1), reemit=0.7, reflect_diffuse=np.where(W < 430, 0.3, 0.9), reemission_cdf=shifted)
    geo = Detector(oil)
    geo.add_solid(Solid(make.cylinder(3300.0, 6000.0, nsteps=96), oil, oil, surface=wall))
    geo.add_solid(Solid(make.rotate_extrude([2400.0, 2400.0], [-2300.0, 2300.0], 96), oil, oil, surface=sheet))
    geo.add_solid(Solid(make.cylinder(2050.0, 4100.0, nsteps=64), acrylic, oil))
    geo.add_solid(Solid(make.cylinder(2000.0, 4000.0, nsteps=64), ls, acrylic))
    pmt = build_8inch_pmt(outer_material=oil, nsteps=16)
    for y in np.linspace(-2600, 2600, 10):
        for phi in np.arange(24) * 2 * np.pi / 24 + 0.01:
            out = np.array([np.cos(phi), 0, np.sin(phi)])
            geo.add_pmt(pmt, facing(-out), 2900 * out + [0, y, 0])
    inside = uniform_points(-2000, 2000, keep=lambda p: p[:, 0] ** 2 + p[:, 2] ** 2 < 1950**2)
    return Scene(create_geometry_from_obj(geo), inside, 360.0, (340.0, 550.0))


def facing(direction):
    """The rotation that turns a PMT (which looks along +y) to `direction`."""
    y = np.array([0.0, 1.0, 0.0])
    r = make_rotation_matrix(np.arccos(np.dot(y, direction)), np.cross(direction, y))
    assert np.allclose(r @ y, direction, atol=1e-5)
    return r


def blob(radius, seed, nsteps=48):
    """A closed, bumpy, star-shaped mesh."""
    rng = np.random.default_rng(seed)
    ball = make.sphere(1.0, nsteps)
    k, phase = rng.normal(0, 4, (12, 3)), rng.uniform(0, 2 * np.pi, 12)
    r = radius * np.exp(0.12 * np.sin(ball.vertices @ k.T + phase).sum(1) / 1.5)
    return Mesh(ball.vertices * r[:, None], ball.triangles, remove_duplicate_vertices=True)


def blobs():
    """Irregular meshes: a hollow lump of glass and 12 different sensors that detect, absorb, reflect both ways and let light in, in a diffuse
    box; below them thick wires in a plane that is parallel to nothing."""
    fluid = material("fluid", 1.33, 4000.0, 800.0)
    lump = material("lump", 1.55, 3000.0, 5000.0)
    air = material("air", 1.0)
    silicon = material("silicon", 1.7, 40.0)
    steel = material("wire steel", 1.07, 0.0, 0.0)
    sensor = surface("sensor", detect=0.4, absorb=0.2, reflect_diffuse=0.2, reflect_specular=0.1)
    geo = Detector(fluid)
    geo.add_solid(Solid(make.box(3000.0, 3000.0, 3000.0), fluid, fluid, surface=surface("paint", reflect_diffuse=0.8, absorb=0.2)))
    geo.add_solid(Solid(blob(500.0, 0, 96), lump, fluid), displacement=(0, 400, 0))
    geo.add_solid(Solid(blob(220.0, 1), air, lump), displacement=(0, 400, 0))
    for i in range(12):
        a = 2 * np.pi * i / 12
        geo.add_pmt(Solid(blob(110.0, 10 + i, 24), silicon, fluid, surface=sensor), facing(np.array([np.cos(5 * a), np.sin(5 * a), 0])),
                    (1150 * np.cos(a), 300 + 500 * np.sin(3 * a), 1150 * np.sin(a)))
    u, n = np.array([0.8, 0.1, 0.59]), np.array([0.05, 1.0, -0.1])
    u /= np.linalg.norm(u)
    n -= n @ u * u
    geo.wireplanes = [dict(origin=[20.0, -1000.0, 10.0], u=u, v=np.cross(n / np.linalg.norm(n), u), pitch=25.0, radius=2.0, umin=-1100.0, umax=900.0,
                           vmin=-1000.0, vmax=1100.0, v0=0.7, surface=surface("wire", absorb=0.2, reflect_specular=0.5, reflect_diffuse=0.3),
                           material_inner=steel, material_outer=fluid, color=0)]
    return Scene(create_geometry_from_obj(geo), uniform_points(-1450, 1450), 450.0, (300.0, 700.0))


SCENES = {f.__name__: f for f in (wire, pixel, water, scintillator, blobs)}


# ------------------------------------------------------------------ answers known by hand

def medium(n=1.5, absorption=FOREVER, scattering=FOREVER):
    """One material without end (a black box of 200 m)."""
    m = material("medium", n, absorption, scattering)
    return closed([Solid(make.box(2e5, 2e5, 2e5), m, m, surface=surface("black", absorb=1))], m)


def slab(n1=1.0, n2=1.5):
    """n1 at x < 0, n2 at 0 < x < 2000 mm, no surface between them."""
    m1, m2 = material("n1", n1), material("n2", n2)
    box = make.box(2000.0, 8000.0, 8000.0, center=(1000.0, 0, 0))
    return closed([Solid(make.box(1e4, 1e4, 1e4), m1, m1, surface=surface("black", absorb=1)), Solid(box, m2, m1)], m1)


def wall(**probabilities):
    """A box of 1 m whose walls have the given probabilities."""
    m = material("medium", 1.3)
    return closed([Solid(make.box(1000.0, 1000.0, 1000.0), m, m, surface=surface("wall", **probabilities))], m)


def panels(size=(1000.0, 1600.0, 2400.0)):
    """The six walls of a box, each a perfect detector: channels 0-5 = -x, +x, -y, +y, -z, +z. The solid angles are known."""
    m = material("medium", 1.3)
    eye = surface("eye", detect=1)
    geo = Detector(m)
    half = np.array(size) / 2
    for axis in range(3):
        for sign in (-1, 1):
            a, b = [k for k in range(3) if k != axis]
            v = np.zeros((4, 3))
            v[:, axis] = sign * half[axis]
            v[:, a], v[:, b] = half[a] * np.array([-1, 1, 1, -1]), half[b] * np.array([-1, -1, 1, 1])
            geo.add_pmt(Solid(Mesh(v, [[0, 1, 2], [0, 2, 3]]), m, m, surface=eye), displacement=(0, 0, 0))
    return create_geometry_from_obj(geo)


def closed(solids, outside):
    """A Detector of these solids; it needs a channel, so the last one is it."""
    geo = Detector(outside)
    for solid in solids[:-1]:
        geo.add_solid(solid)
    geo.add_pmt(solids[-1], displacement=(0, 0, 0))
    return create_geometry_from_obj(geo)


if __name__ == "__main__":
    for name, build in SCENES.items():
        s = build()
        d = s.detector
        lo, hi = d.mesh.get_bounds()
        print(f"{name:13s} {len(d.solids):6d} solids {len(d.mesh.triangles):9d} triangles {d.num_channels():5d} channels, {len(getattr(d, 'wireplanes', []))} wire planes, "
              f"{len(d.unique_materials)} materials, {len(d.unique_surfaces)} surfaces, {np.round(lo)} to {np.round(hi)} mm")
    for f in (medium, slab, panels):
        print(f.__name__, f())
    print("wall", wall(absorb=1))
