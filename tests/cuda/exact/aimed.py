"""Photons aimed at every bound that lets goop_cuda/transport skip a search, at the wavelength of its sources, without which its fastest kernel is never entered."""
import numpy as np
import torch

F = dict(device="cuda", dtype=torch.float64)
unit = lambda x: x / x.norm(dim=1, keepdim=True).clamp(min=1e-300)
KINDS = {}


def kind(f):
    KINDS[f.__name__.replace("_", " ")] = f
    return f


class Aim:
    """The bounds, from the tracer's own tables, and random picks among them."""

    def __init__(self, tracer, detector, seed):
        self.g = torch.Generator("cuda").manual_seed(seed)
        S, A, d = tracer.scene, tracer.arrays, tracer.defines
        v = torch.as_tensor(np.asarray(detector.mesh.vertices), **F)
        self.corners = v[torch.as_tensor(np.asarray(detector.mesh.triangles).astype(np.int64), device="cuda")]
        boxes, cells = list(S.box)[:d["NBOX"]], list(S.cell)[:d["NCELL"]]
        world = [boxes[-1][:3], boxes[-1][3:6]] if boxes else [v.min(0)[0].tolist(), v.max(0)[0].tolist()]
        self.cells = torch.tensor([[list(c.low), list(c.high)] for c in cells] or [world], **F)
        nodes = A["nodes"][:d["TOP_NODES"]]
        leaves = nodes[nodes[:, 7].contiguous().view(torch.int32) >= 0].double()
        self.special = []  # per axis: coordinates where something begins or ends
        for a in range(3):
            x = [S.void_lo[a], S.void_hi[a]] + [b[k] for b in boxes for k in (a, 3 + a)] + [getattr(c, f)[a] for c in cells for f in ("low", "high", "lo", "hi", "void_lo", "void_hi")]
            x += [S.shadows[2 * a + side][3] for side in range(2)] * 3
            if d["FENCED"] == a: x += [S.zone_lo, S.zone_hi] + [f[8] + r for side in S.fence for f in list(side)[:d["NFENCE"]] for r in (0, -S.reach, S.reach)]
            some = leaves[torch.randperm(len(leaves), generator=self.g, device="cuda")[:20]]
            self.special.append(torch.cat([torch.tensor([y for y in x if abs(y) < 1e30], **F), some[:, a], some[:, 3 + a]]))
        P = A["proxies"].double()
        self.proxies = P[torch.isfinite(P[:, 0, 3])]
        self.wires = [{k: np.asarray(w[k], dtype=float) for k in ("origin", "u", "v", "pitch", "radius", "umin", "umax", "vmin", "vmax", "v0")} for w in getattr(detector, "wireplanes", None) or []]

    def u(self, *n): return torch.rand(n, generator=self.g, **F)
    def pick(self, k, *n): return torch.randint(k, n, generator=self.g, device="cuda")
    def sign(self, *n): return 2 * self.pick(2, *n).double() - 1
    def iso(self, n): return unit(torch.randn((n, 3), generator=self.g, **F))
    def small(self, lo, hi, *n): return 10 ** (lo + (hi - lo) * self.u(*n))

    def points(self, n, share=0.4):
        """In a cell; each coordinate with probability `share` at a special place, up to 8 last bits or 1e-9 to 1e-4 of it beside."""
        box = self.cells[self.pick(len(self.cells), n)]
        p = box[:, 0] + self.u(n, 3) * (box[:, 1] - box[:, 0])
        for a in range(3):
            s = self.special[a][self.pick(len(self.special[a]), n)]
            f = (s + torch.where(self.u(n) < 0.5, 0.0, self.sign(n) * self.small(-9, -4, n)) * s.abs()).float()
            p[:, a] = torch.where(self.u(n) < share, (f.view(torch.int32) + (self.pick(17, n) - 8).int()).view(torch.float32).double(), p[:, a])
        return p


@kind
def special_place(s, n): return s.points(n), s.iso(n)


@kind
def nearly_parallel_to_walls(s, n):
    """Components down to denormal ones, and 0 of both signs."""
    which = s.pick(8, n, 3)
    d = s.iso(n) * torch.where(which < 3, 1.0, torch.where(which < 6, s.small(-12, -1, n, 3), torch.where(which == 6, 0.0, s.small(-44, -20, n, 3))))
    d = torch.where(d == 0, torch.where(s.u(n, 3) < 0.5, 0.0, -0.0).double(), d)
    return s.points(n), torch.where((d.abs().sum(1) == 0)[:, None], s.iso(n), d)


@kind
def from_place_to_place(s, n):
    a, b = s.points(n, 0.5), s.points(n, 0.7)
    return a, b - a + s.iso(n) * s.small(-8, 0, n, 1) * (s.u(n, 1) < 0.5)


@kind
def at_edges_of_meshes(s, n):
    c, d, w = s.corners[s.pick(len(s.corners), n)], s.iso(n), s.u(n, 1)
    return c[:, 0] + torch.where(s.u(n, 1) < 0.3, 0.0, w) * (c[:, 1] - c[:, 0]) - d * torch.where(s.u(n, 1) < 0.1, s.small(-6, -3, n, 1), s.small(-3, 3.7, n, 1)), d


@kind
def in_the_planes_of_faces(s, n):
    """Triangles seen edge-on, from near and afar."""
    w = -s.u(n, 3).log()
    c = s.corners[s.pick(len(s.corners), n, 8)]  # the largest of 1 to 8 random ones
    normal = torch.linalg.cross(c[:, :, 1] - c[:, :, 0], c[:, :, 2] - c[:, :, 0])
    i = torch.where(torch.arange(8, device="cuda") <= s.pick(8, n, 1), normal.norm(dim=2), -1.0).argmax(1)
    c, normal = c[torch.arange(n, device="cuda"), i], unit(normal[torch.arange(n, device="cuda"), i])
    tilt = lambda lo, hi: normal * s.sign(n, 1) * s.small(lo, hi, n, 1) * (s.u(n, 1) < 0.7)
    d = unit(torch.linalg.cross(normal, s.iso(n))) + tilt(-9, -4)
    return (c * (w / w.sum(1, keepdim=True))[:, :, None]).sum(1) + tilt(-7, -3) - d * s.small(0, 3.7, n, 1), d


@kind
def beside_hulls(s, n):
    if not len(s.proxies): return special_place(s, n)
    P = s.proxies[s.pick(len(s.proxies), n)]
    axis = unit(P[:, 1, :3])
    e = unit(torch.linalg.cross(axis, s.iso(n))); f = torch.linalg.cross(axis, e)
    phi, a = 2 * torch.pi * s.u(n, 1), 2 * torch.pi * s.u(n, 1)
    radial, along = phi.cos() * e + phi.sin() * f, -phi.sin() * e + phi.cos() * f
    near = lambda lo, hi: s.sign(n, 1) * s.small(lo, hi, n, 1)
    r = torch.stack([P[:, 0, 3], P[:, 1, 3], P[:, 3, 0].clamp(min=0)], 1).gather(1, s.pick(3, n, 1)).sqrt() * (1 + near(-8, -1))
    ends = torch.cat([P[:, 2], P[:, 3, 1:]], 1)
    z = torch.where(s.u(n, 1) < 0.5, ends.gather(1, s.pick(7, n, 1)) + near(-6, 0), ends[:, :1] + s.u(n, 1) * 1.1 * (ends[:, 3:4] - ends[:, :1]))
    d = torch.where(s.u(n, 1) < 0.6, a.cos() * along + a.sin() * axis + radial * near(-7, -1), s.iso(n))
    return P[:, 0, :3] + axis * z + radial * r - unit(d) * s.small(-2, 3.7, n, 1), d


@kind
def beside_wires(s, n):
    """Tangent to wires, at their ends, and where the next wires would be."""
    if not s.wires: return special_place(s, n)
    parts = []
    for i, w in enumerate(s.wires):
        m = n // len(s.wires) + (i < n % len(s.wires))
        u, v = w["u"] / np.linalg.norm(w["u"]), w["v"]
        v = v - (v @ u) * u
        U, V, O = (torch.tensor(x, **F) for x in (u, v / np.linalg.norm(v), w["origin"]))
        k0, k1 = np.ceil((w["vmin"] - w["v0"]) / w["pitch"]), np.floor((w["vmax"] - w["v0"]) / w["pitch"])
        k = torch.where(s.u(m, 1) < 0.1, torch.where(s.u(m, 1) < 0.5, k0, k1) + s.pick(5, m, 1) - 2, torch.floor(k0 + s.u(m, 1) * (k1 - k0 + 1)))
        d, e = s.iso(m), s.u(m, 1)
        e = torch.where(s.u(m, 1) < 0.1, (e > 0.5).double() + s.sign(m, 1) * s.small(-7, -3, m, 1), e)
        axis = O + (float(w["v0"]) + k * float(w["pitch"])) * V + (float(w["umin"]) + e * float(w["umax"] - w["umin"])) * U
        miss = torch.where(s.u(m, 1) < 0.7, 1 + s.sign(m, 1) * s.small(-6, 0, m, 1), 2 * s.u(m, 1) - 1) * float(w["radius"])
        parts.append((axis + unit(torch.linalg.cross(d, U.expand(m, 3))) * miss * s.sign(m, 1) - d * s.small(-2, 3.7, m, 1), d))
    return tuple(torch.cat(x) for x in zip(*parts))


def at_wall(s, n, share):
    """Points of which one coordinate lies on a wall of a cell -> points, the cells, the axis, the side; and rows."""
    p, c, a, up, row = s.points(n, share), s.cells[s.pick(len(s.cells), n)], s.pick(3, n), s.pick(2, n), torch.arange(n, device="cuda")
    p[row, a] = c[row, up, a]
    return p, c, a, up, row


@kind
def from_walls(s, n):
    """Inwards, down to grazing."""
    p, c, a, up, row = at_wall(s, n, 0.3)
    d = s.iso(n)
    d[row, a] = (1 - 2 * up.double()) * torch.where(s.u(n) < 0.5, d[row, a].abs(), s.small(-9, -1, n))
    return p, d


@kind
def grazing_to_walls(s, n):
    p, c, a, up, row = at_wall(s, n, 0.0)
    d, inwards = s.iso(n), 1 - 2 * up.double()
    p[row, a] += inwards * s.small(-3, 1, n)
    d[row, a] = -inwards * s.small(-6, -1.5, n)
    return p, d


@kind
def along_edges_of_cells(s, n):
    """Within 1e-5 to 60 mm of both walls where they end: along sensors in a row there, and through the ends of wires."""
    p, c, a, up, row = at_wall(s, n, 0.0)
    b = (a + 1 + s.pick(2, n)) % 3
    side = s.pick(2, n)
    p[row, a] += (1 - 2 * up.double()) * s.small(-5, 1.8, n)
    p[row, b] = c[row, side, b] + (1 - 2 * side.double()) * s.small(-5, 1.8, n)
    d = s.iso(n) * s.small(-6, -0.5, n, 1)
    d[row, 3 - a - b] = s.sign(n)
    return p, d


@kind
def into_edges_of_cells(s, n):
    """Two or three walls at the same distance: to the last bit if the cell is a cube around the origin."""
    c, row, a, up = s.cells[s.pick(len(s.cells), n)], torch.arange(n, device="cuda"), s.pick(3, n), s.pick(2, n, 3)
    d = c.gather(1, up[:, None])[:, 0] - c.mean(1)
    p = c.mean(1) + d * s.u(n, 1) * 0.99
    edge = s.u(n) < 0.8
    p[row, a], d[row, a] = torch.where(edge, s.points(n)[row, a], p[row, a]), torch.where(edge, d[row, a] * s.sign(n) * s.small(-4, -0.1, n), d[row, a])
    return p, d


@kind
def to_ends_of_wires(s, n):
    """Along walls, coming nearer to them, through a wire of one plane near and beyond its end, then through one of another plane."""
    if len(s.wires) < 2: return special_place(s, n)
    stack = lambda k: torch.tensor(np.array([w[k] for w in s.wires]), **F)
    O, U, V, pitch, v0 = stack("origin"), unit(stack("u")), unit(stack("v")), stack("pitch"), stack("v0")
    normals = torch.linalg.cross(U, V)
    depth = ((O[None] - s.cells.mean((0, 1))) * normals[:, None]).sum(2)  # [i, j]: of plane j along the normal of i
    out = depth / depth.diagonal()[:, None]
    after = torch.where(out > 1, out, torch.inf).min(1)[1]                # the next plane outwards
    i, c, row = s.pick(len(O), n), s.cells[s.pick(len(s.cells), n)], torch.arange(n, device="cuda")
    j = torch.where(s.u(n) < 0.8, after[i], s.pick(len(O), n))
    N, up, near = normals[i], s.pick(2, n, 3), s.u(n, 3) < 0.6
    a = torch.where(V[i].abs() > 0.1, s.u(n, 3) + ~near, 0).argmax(1)     # the wires are reached along this axis, not that of a near wall if possible

    def onto(p, k):  # a wire of plane k
        p = p + N * ((O[k] - p) * N).sum(1, keepdim=True)
        v = (((p - O[k]) * V[k]).sum(1) - v0[k]) / pitch[k]
        p[row, a] += torch.where(V[k][row, a].abs() > 0.1, (v.round() - v) * pitch[k] / V[k][row, a], 0)
        return p

    e, outwards = s.small(-6, -2.5, n, 3), 2 * up - 1
    A = onto(torch.where(near, c.gather(1, up[:, None])[:, 0] - outwards * e, c[:, 0] + s.u(n, 3) * (c[:, 1] - c[:, 0])), i)
    d = unit(onto(A + torch.where(near, outwards * e * s.u(n, 3), s.iso(n) * s.small(-6, 0.5, n, 1)), j) - A)
    t = torch.where(near, (s.small(-1.98, 0, n, 1) - e) / d.abs(), 0).max(1, keepdim=True)[0]
    return A - d * torch.where((t > 0) & (t < 1e4), t, s.small(-1, 3.5, n, 1)), d


def photons(tracer, detector, wavelength, n, seed=0):
    """About n photons, all kinds equally often -> as photons.adversarial."""
    s = Aim(tracer, detector, seed)
    each = max(1, n // len(KINDS))
    out = []
    for f in KINDS.values():
        p, d = f(s, each)
        d = torch.where(d == 0, d, unit(d))  # keeps the sign of 0
        out.append((p, d, unit(torch.linalg.cross(d, s.iso(each)))))
    p, d, e = (torch.cat(x).float().contiguous() for x in zip(*out))
    m, whole = len(p), lambda x: torch.full((len(p),), x, dtype=torch.int32, device="cuda")
    return (p, d, e, torch.full((m,), wavelength, device="cuda"), torch.zeros(m, device="cuda"), whole(0), whole(-1)), np.repeat(np.arange(len(KINDS)), each), list(KINDS)
