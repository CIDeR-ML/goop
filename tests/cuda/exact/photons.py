"""Photons for a detector: ordinary ones, and `adversarial` ones aimed at every special case of the geometry, the wires, the tables and the input."""
import numpy as np
import torch

KINDS = {}
WIRE_KINDS = {}


def kind(table):
    return lambda f: table.setdefault(f.__name__.replace("_", " "), f)


def unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


class Draw:
    """n random picks of the things that a photon can be aimed at; `state` is what is not special."""

    def __init__(self, scene, n, rng):
        d, self.n, self.rng = scene.detector, n, rng
        self.iso = unit(rng.normal(size=(n, 3)))
        self.pos = scene.pos[rng.integers(len(scene.pos), size=n)].astype(float)
        self.pol = unit(np.cross(self.iso, rng.normal(size=(n, 3))))
        self.wavelength = np.where(rng.random(n) < 0.5, scene.wavelength, rng.uniform(*scene.spectrum, n))  # half of them as the sources', which a tracer may treat in its own way
        self.t, self.flags, self.last = rng.uniform(0, 100, n), np.zeros(n, np.uint32), np.full(n, -1)
        first = np.concatenate([[0], np.cumsum([len(s.mesh.triangles) for s in d.solids])])
        # half of the solids are picked among the kinds of solid: a detector has many PMTs and few boxes
        sizes = np.diff(first)
        rare = np.concatenate([rng.permutation(np.flatnonzero(sizes == s))[:3] for s in np.unique(sizes)])
        solid = np.where(rng.random(n) < 0.5, rng.integers(len(sizes), size=n), rng.choice(rare, n))
        self.triangle = first[solid] + (rng.random(n) * sizes[solid]).astype(int)
        v = d.mesh.vertices.astype(float)
        corner = lambda t: v[d.mesh.triangles[t]]
        c = corner(self.triangle)
        self.a, self.b, self.c = np.take_along_axis(c, (rng.integers(3, size=n)[:, None] + np.arange(3))[:, :, None] % 3, 1).transpose(1, 0, 2)
        self.other = corner(first[solid] + (rng.random(n) * sizes[solid]).astype(int))[:, 0]
        w = rng.dirichlet((1, 1, 1), n)
        self.point = w[:, :1] * self.a + w[:, 1:2] * self.b + w[:, 2:] * self.c
        cross = np.cross(self.b - self.a, self.c - self.a)
        length = np.linalg.norm(cross, axis=1)[:, None]
        self.normal = np.where(length > 0, cross / np.where(length > 0, length, 1), [0, 0, 1.0]) * rng.choice([-1, 1], n)[:, None]
        self.along = unit(self.b - self.a + 1e-30)
        self.planes = getattr(d, "wireplanes", None) or []
        if self.planes:
            self.pick_wires()

    def pick_wires(self):
        rng, n = self.rng, self.n
        i = rng.integers(len(self.planes), size=n)
        get = lambda key: np.array([np.asarray(p[key], np.float32) for p in self.planes], float)[i]
        self.u = unit(get("u"))
        v = get("v")
        self.v = unit(v - (v * self.u).sum(1)[:, None] * self.u)
        self.w = np.cross(self.u, self.v)
        self.radius, self.pitch, self.ends = get("radius")[:, None], get("pitch")[:, None], np.stack([get("umin"), get("umax")], 1)
        lo, hi = np.ceil((get("vmin") - get("v0")) / get("pitch")), np.floor((get("vmax") - get("v0")) / get("pitch"))
        k = np.where(rng.random(n) < 0.2, rng.choice([-1, 0, 1], n) + np.where(rng.random(n) < 0.5, lo, hi), np.floor(rng.uniform(lo, hi + 1)))
        self.wire = -3 - (i << 20 | k.astype(int) + 2**19)  # as goop_cuda.transport numbers it: means nothing to TriChroma
        self.foot = get("origin") + (get("v0") + k * self.pitch[:, 0])[:, None] * self.v  # of the wire's axis
        self.axis = self.foot + rng.uniform(self.ends[:, 0], self.ends[:, 1])[:, None] * self.u
        phi = rng.uniform(0, 2 * np.pi, n)
        phi = np.where(rng.random(n) < 0.3, np.round(phi / (np.pi / 2)) * np.pi / 2, phi)[:, None]
        self.radial = np.cos(phi) * self.v + np.sin(phi) * self.w

    def small(self, lo, hi, signed=True):
        """10^uniform(lo, hi), a tenth of them 0."""
        x = 10 ** self.rng.uniform(lo, hi, (self.n, 1)) * (self.rng.random((self.n, 1)) > 0.1)
        return x * self.rng.choice([-1, 1], (self.n, 1)) if signed else x


@kind(KINDS)
def towards_a_vertex(s): return dict(dir=s.a - s.pos)
@kind(KINDS)
def near_a_vertex(s): return dict(pos=s.a - s.iso * s.small(-5, 2, False))
@kind(KINDS)
def on_a_vertex(s): return dict(pos=s.a)
@kind(KINDS)
def vertex_to_vertex(s): return dict(pos=s.a, dir=s.other - s.a + 1e-30)
@kind(KINDS)
def towards_an_edge(s): return dict(dir=s.a + s.rng.random((s.n, 1)) * (s.b - s.a) - s.pos)
@kind(KINDS)
def along_an_edge(s): return dict(pos=s.a - s.along * s.small(-3, 2), dir=s.along)
@kind(KINDS)
def on_a_face(s): return dict(pos=s.point)
@kind(KINDS)
def on_a_face_last_hit(s): return dict(pos=s.point, last=s.triangle)
@kind(KINDS)
def off_a_face(s): return dict(pos=s.point + s.normal * s.small(-6, -1))
@kind(KINDS)
def grazing(s): return dict(pos=s.point + s.normal * s.small(-6, 0), dir=unit(s.iso - (s.iso * s.normal).sum(1)[:, None] * s.normal) + s.normal * s.small(-8, -1))
@kind(KINDS)
def normal_incidence(s): return dict(pos=s.point + s.normal * s.small(-4, 3, False), dir=-s.normal)
@kind(KINDS)
def normal_incidence_on_an_edge(s): return dict(pos=(s.a + (s.b - s.a) * s.rng.choice([0, 0.25, 0.5, 0.75], (s.n, 1))) + s.normal * s.small(-4, 3, False), dir=-s.normal)
@kind(KINDS)
def nearly_normal_incidence(s): return dict(pos=s.point + s.normal * s.small(-4, 3, False), dir=-s.normal + s.iso * s.small(-8, -3))


@kind(KINDS)
def along_an_axis(s):
    """With both signs of zero, from ordinary points and from the planes of the faces."""
    d = s.rng.choice([0.0, -0.0], (s.n, 3))
    d[np.arange(s.n), s.rng.integers(3, size=s.n)] = s.rng.choice([-1.0, 1.0], s.n)
    return dict(dir=d, pos=np.where(s.rng.random((s.n, 3)) < 0.3, s.a, s.pos))


@kind(KINDS)
def in_a_coordinate_plane(s): return dict(dir=s.iso * (np.arange(3) != s.rng.integers(3, size=s.n)[:, None]))
@kind(KINDS)
def equal_direction_components(s): return dict(dir=s.rng.choice([-1.0, 1.0], (s.n, 3)) * np.where(s.rng.random((s.n, 3)) < 0.2, 0, 1) + [1e-30, 0, 0])
@kind(KINDS)
def polarization_parallel(s): return dict(pol=s.iso * s.rng.choice([-1, 1], (s.n, 1)))
@kind(KINDS)
def polarization_along_an_axis(s): return dict(pol=np.eye(3)[s.rng.integers(3, size=s.n)] * s.rng.choice([-1, 1], (s.n, 1)) + s.iso * s.small(-6, -4))
@kind(KINDS)
def polarization_zero_or_long(s): return dict(pol=s.pol * s.small(-25, 25))
@kind(KINDS)
def direction_not_a_unit_vector(s): return dict(dir=s.iso * s.small(-3, 3), raw=True)


@kind(KINDS)
def wavelength_at_and_beyond_the_ends(s):
    w = np.array([60, 995, 990, 65, 59.99999, 60.00001, 994.9999, 995.0001, 0, -100, 5000, 1e30, 400, 402.5, np.inf, -np.inf, np.nan])
    return dict(wavelength=np.where(s.rng.random(s.n) < 0.7, s.rng.choice(w, s.n), 5 * s.rng.integers(12, 200, s.n)))


@kind(KINDS)
def flags_already_set(s): return dict(flags=np.where(s.rng.random(s.n) < 0.5, np.uint32(1) << s.rng.integers(32, size=s.n).astype(np.uint32), s.rng.integers(2**32, size=s.n)).astype(np.uint32))
@kind(KINDS)
def any_last_triangle(s): return dict(last=np.where(s.rng.random(s.n) < 0.2, -2, s.rng.integers(-2, s.triangle.max(), s.n)))
@kind(KINDS)
def strange_times(s): return dict(t=s.rng.choice([-5, 1e4, 1e9, 1e30, -0.0, np.inf, -np.inf, np.nan], s.n))


@kind(KINDS)
def not_finite(s):
    bad = s.rng.choice([np.nan, np.inf, -np.inf, 1e38, -1e38, 1e-42], (s.n, 9))
    where = np.where(s.rng.random((s.n, 9)) < 0.15, bad, np.concatenate([s.pos, s.iso, s.pol], 1))
    return dict(pos=where[:, :3], dir=where[:, 3:6], pol=where[:, 6:])


@kind(KINDS)
def direction_zero(s): return dict(dir=0 * s.iso, raw=True)
@kind(KINDS)
def from_outside(s): return dict(pos=s.pos - s.iso * 10 ** s.rng.uniform(3, 7, (s.n, 1)))
@kind(KINDS)
def outwards_from_outside(s): return dict(pos=s.pos + s.iso * 1e6)


@kind(WIRE_KINDS)
def tangent_to_a_wire(s):
    side = unit(np.cross(s.iso, s.u)) * s.rng.choice([-1, 1], (s.n, 1))
    return dict(pos=s.axis + side * s.radius * (1 + s.small(-7, -1)) - s.iso * s.small(-3, 3, False))


@kind(WIRE_KINDS)
def parallel_to_a_wire(s):
    rho = s.radius * s.rng.choice([0, 0.5, 1 - 1e-6, 1, 1 + 1e-6, 1.01, 2], (s.n, 1))
    return dict(pos=s.axis + rho * s.radial, dir=s.u * s.rng.choice([-1, 1], (s.n, 1)))


@kind(WIRE_KINDS)
def nearly_parallel_to_a_wire(s): return dict(pos=s.axis + s.radius * s.rng.uniform(0, 2, (s.n, 1)) * s.radial, dir=s.u + s.iso * s.small(-9, -2))


@kind(WIRE_KINDS)
def at_the_end_of_a_wire(s):
    end = np.take_along_axis(s.ends, s.rng.integers(2, size=(s.n, 1)), 1)
    return dict(pos=s.foot + (end + s.small(-5, 1)) * s.u + s.radial * s.radius * s.rng.uniform(0, 1.2, (s.n, 1)) - s.iso * s.small(-3, 3, False))


@kind(WIRE_KINDS)
def on_a_wire(s): return dict(pos=s.axis + s.radial * s.radius * (1 + s.small(-8, -3)), last=np.choose(s.rng.integers(3, size=s.n), [-1, -2, s.wire]))
@kind(WIRE_KINDS)
def inside_a_wire(s): return dict(pos=s.axis + s.radial * s.radius * s.rng.random((s.n, 1)))
@kind(WIRE_KINDS)
def out_of_a_wire(s): return dict(pos=s.axis + s.radial * s.radius * s.rng.random((s.n, 1)), dir=s.radial + s.iso * s.small(-8, -2))
@kind(WIRE_KINDS)
def normal_to_a_wire(s): return dict(pos=s.axis + s.radial * (s.radius + s.small(-4, 2, False)), dir=-s.radial)
@kind(WIRE_KINDS)
def in_the_plane_of_the_wires(s): return dict(pos=s.axis + s.pitch / 2 * s.v + s.w * s.radius * s.rng.uniform(-1.1, 1.1, (s.n, 1)),
                                              dir=s.v * s.rng.choice([-1, 1], (s.n, 1)) + s.iso * s.small(-9, -1) + s.u * s.small(-3, 1))
@kind(WIRE_KINDS)
def between_two_wires(s): return dict(pos=s.axis + s.pitch / 2 * s.v + s.w * s.small(-1, 3), dir=s.w * s.rng.choice([-1, 1], (s.n, 1)))
@kind(WIRE_KINDS)
def through_the_plane_of_the_wires(s): return dict(pos=s.axis + s.pitch * s.v * s.rng.uniform(-1, 1, (s.n, 1)) - s.iso * s.small(-2, 3, False))


def pack(s, change):
    """float32 columns, in the order that trace_photons takes them; new directions are made unit vectors unless their length is the point (raw)."""
    raw = change.pop("raw", False)
    f = dict(pos=s.pos, dir=s.iso, pol=s.pol, wavelength=s.wavelength, t=s.t, flags=s.flags, last=s.last) | change
    if "dir" in change and "pol" not in change:
        with np.errstate(all="ignore"):
            f["pol"] = np.cross(f["dir"], s.pol)
            f["pol"] = np.where(np.linalg.norm(f["pol"], axis=1)[:, None] > 1e-6, f["pol"], s.pol)
            if not raw:
                f["dir"], f["pol"] = unit(f["dir"]), unit(f["pol"])
    kinds = dict(pos=np.float32, dir=np.float32, pol=np.float32, wavelength=np.float32, t=np.float32, flags=np.uint32, last=np.int32)
    with np.errstate(all="ignore"):
        return [np.asarray(f[k]).astype(d) for k, d in kinds.items()]


def cuda(columns):
    pos, d, pol, w, t, flags, last = (torch.from_numpy(np.ascontiguousarray(x.view(np.int32) if x.dtype == np.uint32 else x)).cuda() for x in columns)
    return pos, d, pol, w, t, flags, last


def adversarial(scene, n, seed=0):
    """About n photons, all kinds equally often -> photons, kind of each, names of the kinds."""
    rng = np.random.default_rng(seed)
    table = KINDS | (WIRE_KINDS if getattr(scene.detector, "wireplanes", None) else {})
    each = max(1, n // len(table))
    parts = []
    for name, f in table.items():
        s = Draw(scene, each, rng)
        parts.append(pack(s, f(s)))
    return cuda([np.concatenate(x) for x in zip(*parts)]), np.repeat(np.arange(len(table)), each), list(table)


def ordinary(scene, n, seed=0):
    """Isotropic photons from the scene's points, over its spectrum."""
    s = Draw(scene, n, np.random.default_rng(seed + 1000))
    return cuda(pack(s, {}))
