"""TriChroma's default engine behind the interface of our Tracer."""
import torch
from chroma.sim import Simulation
from chroma.triton.engine.api import SURFACE_DETECT, DevicePhotons

BATCH = 25_000_000 if torch.cuda.get_device_properties(0).total_memory < 2e10 else 50_000_000


def isotropic(n, generator=None):
    """n directions with a random polarization each."""
    u = torch.rand((4, n), device="cuda", generator=generator)
    cos = 2 * u[:2] - 1
    sin = (1 - cos * cos).sqrt()
    phi = 2 * torch.pi * u[2:]
    a, b = torch.stack([sin * phi.cos(), sin * phi.sin(), cos], 2)
    return a, torch.nn.functional.normalize(torch.linalg.cross(a, b), dim=1)


class Tracer:
    def __init__(self, detector, seed=0, wavelength=450.0, max_steps=1000):
        self.engine = Simulation(detector, seed=seed).engine
        self.generator = torch.Generator("cuda").manual_seed(seed)
        self.wavelength, self.max_steps, self.next_id = wavelength, max_steps, 0

    def _propagate(self, pos, direction, pol, wavelength, t):
        p = DevicePhotons.empty(len(pos), torch.device("cuda"))
        p.pos.copy_(pos), p.dir.copy_(direction), p.pol.copy_(pol), p.t.copy_(t)
        p.wavelengths[:] = wavelength
        torch.arange(self.next_id, self.next_id + len(pos), out=p.ids)
        self.next_id += len(pos)
        self.engine.propagate(p, max_steps=self.max_steps)
        return p

    def trace(self, pos, n):
        pos, n = (torch.as_tensor(x, dtype=torch.float32, device="cuda") for x in (pos, n))
        end = torch.poisson(n, generator=self.generator).long().cumsum(0)
        out, total = [], int(end[-1])
        for start in range(0, total, BATCH):
            row = torch.arange(start, min(start + BATCH, total), device="cuda")
            source = torch.searchsorted(end, row, right=True, out_int32=True)
            del row
            p = self._propagate(pos[source], *isotropic(len(source), self.generator), self.wavelength, torch.zeros((), device="cuda"))
            hit = torch.nonzero(((p.flags & SURFACE_DETECT) != 0) & (p.last_hit_triangles >= 0)).flatten()
            channel = self.engine.solid_id_to_channel_index[self.engine.triangle_solid(p.last_hit_triangles[hit])]
            hit, channel = hit[channel >= 0], channel[channel >= 0]
            out.append((p.t[hit], channel, source[hit]))
        return tuple(torch.cat(x) for x in zip(*out)) if out else (n[:0], n[:0].int(), n[:0].int())

    def trace_photons(self, pos, direction, pol, wavelength, t):
        parts = []
        for k in range(0, len(pos), BATCH):
            p = self._propagate(*(x[k:k + BATCH] for x in (pos, direction, pol, wavelength, t)))
            parts.append((p.pos, p.dir, p.pol, p.wavelengths, p.t, p.flags, p.last_hit_triangles, self.engine.last_steps))
        *state, self.steps = (torch.cat(x) for x in zip(*parts))
        return tuple(state)
