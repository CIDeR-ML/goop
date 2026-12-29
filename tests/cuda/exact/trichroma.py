"""TriChroma's engine, with the photon numbers in the caller's hands, and as a Tracer (to test the test)."""
import contextlib
import importlib
import os

import torch
from trichroma import isotropic

FIELDS = ("position x", "position y", "position z", "direction x", "direction y", "direction z", "polarization x", "polarization y", "polarization z",
          "wavelength", "time", "flags", "last triangle", "steps")
BATCH = 5_000_000


@contextlib.contextmanager
def options(text):
    old = os.environ.get("CHROMA_TRITON", "")
    os.environ["CHROMA_TRITON"] = text
    yield
    os.environ["CHROMA_TRITON"] = old


def make_engine(detector, seed, text="", package="chroma.triton"):
    """`text`: the CHROMA_TRITON options. The default engine has none."""
    with options(text):
        return importlib.import_module(package + ".engine.core").ProductionEngine(detector, seed=seed, device="cuda")


def words(*fields):
    """The bits of a tracer's 8 outputs, one row of 14 int32 per photon."""
    return torch.cat([(x.float() if x.is_floating_point() else x.int()).contiguous().view(torch.int32).view(len(x), -1) for x in fields], 1)


def run(engine, photons, first=0, max_steps=1000, batch=BATCH, ids=None):
    """`photons`: pos, dir, pol, wavelength, t, flags, last -> the bits of the 8 outputs."""
    from chroma.triton.engine.api import DevicePhotons
    out = []
    n = len(photons[0])
    ids = torch.arange(first, first + n, device="cuda") if ids is None else ids
    for k in range(0, n, batch):
        pos, d, pol, wavelength, t, flags, last = (x[k:k + batch].clone() for x in photons)
        m = len(pos)
        p = DevicePhotons(pos=pos, dir=d, pol=pol, wavelengths=wavelength, t=t, flags=flags, last_hit_triangles=last, ids=ids[k:k + batch].clone(),
                          weights=torch.ones(m, device="cuda"), evidx=torch.zeros(m, dtype=torch.int32, device="cuda"))
        engine.propagate(p, max_steps=max_steps)
        out.append(words(p.pos, p.dir, p.pol, p.wavelengths, p.t, p.flags, p.last_hit_triangles, engine.last_steps))
    return torch.cat(out)


def hits(engine, state):
    """Rows and channels of the detected photons."""
    row = torch.nonzero(((state[:, 11] & 4) != 0) & (state[:, 12] >= 0)).flatten()
    channel = engine.solid_id_to_channel_index[engine.triangle_solid(state[row, 12])]
    return row[channel >= 0], channel[channel >= 0]


class Tracer:
    def __init__(self, detector, seed=0, wavelength=450.0, max_steps=1000, **engine):
        self.engine = make_engine(detector, seed, **engine)
        self.seed, self.wavelength, self.max_steps, self.calls, self.next = seed, wavelength, max_steps, 0, {1: 0}

    def trace_photons(self, pos, dir, pol, wavelength, t, first_photon=0, flags=None, last=None):
        n = len(pos)
        flags = torch.zeros(n, dtype=torch.int32, device="cuda") if flags is None else flags
        last = torch.full((n,), -1, dtype=torch.int32, device="cuda") if last is None else last
        s = run(self.engine, (pos, dir, pol, wavelength, t, flags, last), first_photon, self.max_steps)
        f = s[:, :11].contiguous().view(torch.float32)
        return f[:, :3], f[:, 3:6], f[:, 6:9], f[:, 9], f[:, 10], s[:, 11], s[:, 12], s[:, 13]

    def photons(self, pos, n, call=None):
        """The photons that call number `call` of trace makes."""
        call = self.calls if call is None else call
        g = torch.Generator("cuda").manual_seed(self.seed * 1000003 + call)
        source = torch.repeat_interleave(torch.poisson(n, generator=g).long())
        d, pol = isotropic(len(source), g)
        first = self.next[call]
        self.next[call + 1] = first + len(source)
        state = pos[source], d, pol, torch.full((len(source),), self.wavelength, device="cuda"), torch.zeros(len(source), device="cuda")
        return state, source, torch.arange(first, first + len(source), device="cuda")

    def trace(self, pos, n):
        self.calls += 1
        state, source, number = self.photons(pos, n)
        out = [(state[4][:0], source[:0].int(), source[:0])]
        for k in range(0, len(source), BATCH):
            s = words(*self.trace_photons(*(x[k:k + BATCH] for x in state), first_photon=int(number[k])))
            row, channel = hits(self.engine, s)
            out.append((s[row, 10].contiguous().view(torch.float32), channel, source[k + row]))
        return tuple(torch.cat(x) for x in zip(*out))
