"""Photon transport: see transport.cu. With changes=() it has TriChroma's bits; "Switches" in README.md says what each change does."""
import ctypes as C
import functools
import pathlib
from typing import NamedTuple

import numpy as np
import torch
from scipy.special import pdtrc

from goop_cuda import build
from .scene import compile as compile_scene, inside_out, outermost

CHANGES = "fast_functions", "surface_numbers", "known_medium"
SOURCE = pathlib.Path(__file__).parent / "transport.cu"
CAPACITY = 1 << 23                 # photons in flight
ASTRAY, CHANCE = 3e-6, 1e-9        # with known_medium, this share of the photons may end in a wrong medium. `hits` refuses a count that is less likely than CHANCE with that share
BLOCKS = 9, 8, 8, 8, 8             # blocks of 128 threads per multiprocessor: VOID, OPEN, NEAR, search, MESH
# threads of a warp without a photon that make it take new ones, and that make it stop when there are none; photons left for `finish`; rounds that the host is ahead;
# threads without a ray that make a warp of `search` take new ones, and those at a leaf that make it test triangles
# threads of a warp in VOID that wait for `clear` before it runs
# one photon in so many looks beyond the end of its path, for the check of known_medium
DEFINES = dict(REFILL=8, QUIT=16, FINISH=100000, AHEAD=3, ATTEND=8, LEAVES=12, PARK=3, LOOKS_ON=16)


def tracer(names):
    """For tests/cuda/exact_transport.py --tracer goop_cuda.transport:NAMES: none, all, or some joined by "+" """
    return functools.partial(Tracer, changes={"none": (), "all": CHANGES}.get(names) or tuple(n for n in names.split("+") if n != "none"))


class Key(C.Structure): _fields_ = [("k", C.c_uint32 * 10), ("first", C.c_uint64)]
class Run(C.Structure):
    _fields_ = [("queue", C.c_void_p * 42), ("shared", C.c_void_p), ("source", C.c_void_p), ("first", C.c_void_p), ("coarse", C.c_void_p), ("shift", C.c_int), ("flight", C.c_void_p), ("channel", C.c_void_p),
                ("origin", C.c_void_p), ("wave", C.c_void_p), ("state", C.c_void_p), ("ends", C.c_bool), ("sources", C.c_int), ("made", C.c_uint32), ("total", C.c_uint32), ("capacity", C.c_uint32), ("max_hits", C.c_uint32),
                ("max_steps", C.c_int), ("key", Key), ("wavelength", C.c_float)]


class Hits(NamedTuple):
    flight: torch.Tensor      # float32 ns
    channel: torch.Tensor     # int32
    source: torch.Tensor      # int32: the source i that made the photon, or len(pos) + i for photon i of the list
    wavelength: torch.Tensor  # float32 nm, at the end


class Tracer:
    def __init__(self, detector, seed=0, wavelength=450.0, max_steps=1000, capacity=CAPACITY, blocks=BLOCKS, changes=CHANGES, **options):
        """`wavelength`: of the light of trace's sources, or an array of equally likely ones. The tables' grid is `detector.wavelengths`, else Chroma's; the speed of light in a material is
        its table `group_velocity`, if it has one, else c / n."""
        if set(changes) - set(CHANGES): raise ValueError(f"unknown changes {set(changes) - set(CHANGES)}; there are {CHANGES}")
        self.seed, self.max_steps, self.capacity, self.blocks, self.calls, self.max_hits = int(seed), int(max_steps), capacity, blocks, 0, 1 << 22
        self.wavelength = np.atleast_1d(np.asarray(wavelength, np.float32))
        if self.wavelength.ndim != 1 or not 1 <= len(self.wavelength) <= 1 << 16: raise ValueError("one to 65536 wavelengths")
        if self.capacity < 1: raise ValueError("capacity must be at least 1")
        self.scene, arrays, defines = compile_scene(detector, self.wavelength)
        self.arrays = {k: torch.tensor(a).cuda() for k, a in arrays.items()}
        if "fast_functions" in changes and not all(np.isfinite(arrays[k]).all() for k in ("absorption", "scattering")): raise ValueError("fast_functions needs finite absorption and scattering lengths")
        if "known_medium" in changes:
            self.scene.outermost = outermost(detector) or (0, 0)
            if not self.scene.outermost[1]: raise ValueError("known_medium needs a closed, convex solid around everything else")
            if len(inside_out(detector)): raise ValueError("known_medium: a mirrored solid has the media of its sides exchanged, so that TriChroma's medium depends on the direction")
        for k, a in self.arrays.items(): setattr(self.scene, k, a.data_ptr())
        self.changes = tuple(c for c in CHANGES if c in changes)
        self.defines = defines | DEFINES | {c.upper(): int(c in changes) for c in CHANGES} | options
        self.lib = build.load(SOURCE, [f"{k}={v}" for k, v in self.defines.items()], ["-fmad=false"])  # physics.h says what is fused
        self.even = self.lib.tables(C.byref(self.scene), build.ptr(torch.zeros(1, dtype=torch.int32, device="cuda")))  # has shifted light a row (or is there one row)?
        if self.even < 0: raise RuntimeError("the kernel failed")
        if not self.even: self.scene.shifted[:] = 1.0, 0.0
        media = self.arrays["media"].cpu().numpy()
        for cell in self.scene.cell: cell.medium[:] = media[cell.here]
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.queue = [torch.empty((capacity, n), device="cuda") for n in (4, 4, 4, 1, 1) * 8 + (4, 4)]
        self.shared, self.alive = torch.empty(64, dtype=torch.int64, device="cuda"), torch.zeros(64, dtype=torch.int32).pin_memory()

    def _key(self, first): return Key((C.c_uint32 * 10)(*((self.seed + i * 0x9E3779B9) & 0xFFFFFFFF for i in range(10))), first)

    def _counts(self, mean, first):
        count = torch.empty(len(mean), dtype=torch.long, device="cuda")
        if self.lib.counts(C.byref(self._key(first)), build.ptr(mean), C.c_uint32(len(mean)), build.ptr(count)): raise RuntimeError("the kernel failed")
        return count

    def _run(self, total, first_photon, **values):
        if "state" in values and total - values.get("made", 0) >= 2**30: raise ValueError("2^30 or more photons in one list")  # their 4 rows are numbered with 32 bits
        return Run(queue=tuple(q.data_ptr() for q in self.queue), shared=self.shared.data_ptr(), total=total, capacity=self.capacity, max_steps=self.max_steps, key=self._key(first_photon),
                   wavelength=float(self.wavelength[0]), **{k: v.data_ptr() if torch.is_tensor(v) else v for k, v in values.items()})

    def _trace(self, run):
        most = self.lib.most_steps()
        if not 1 <= self.max_steps < most: raise ValueError(f"max_steps must be at least 1 and below {most}; without known_medium or with fewer wavelengths there is room for more")
        found = self.lib.trace(C.byref(self.scene), C.byref(run), build.ptr(self.alive), (C.c_int * 5)(*(b * self.sms for b in self.blocks)), astray := (C.c_ulonglong * 2)())
        if found < 0: raise RuntimeError("the transport kernels failed")
        self.astray, self.ahead = astray  # at least about so many photons ended in a wrong medium; so many did, of one in LOOKS_ON
        return found

    def _sources(self, pos, n, call):
        """-> the arguments of _run for the photons of call number `call`; their numbers start at call * 2^40."""
        pos = torch.as_tensor(pos, dtype=torch.float32, device="cuda").contiguous()
        if call >= 2**23: raise ValueError("more than 2^23 calls: no photon numbers are left")
        first = torch.cat([torch.zeros(1, dtype=torch.long, device="cuda"), self._counts(torch.as_tensor(n, dtype=torch.float32, device="cuda").contiguous(), call << 40)]).cumsum(0)
        total = int(first[-1])
        if total >= 2**32: raise ValueError("more than 2^32 photons in one call")
        shift = max(total.bit_length() - 18, 0)
        coarse = torch.searchsorted(first, torch.arange((total >> shift) + 2, device="cuda") << shift, right=True).clamp(1, len(pos)) - 1
        return dict(total=total, made=total, sources=len(pos), first_photon=call << 40, source=pos, first=first.to(torch.uint32), coarse=coarse.to(torch.uint32), shift=shift)

    @staticmethod
    def _state(pos, dir, pol, wavelength, t, last=None, flags=None, row=None):
        """The photons as the kernel takes them, four rows of four words each."""
        state = torch.zeros((len(pos), 4, 4), device="cuda")
        word = state.view(torch.int32)
        word[:, 3, :2] = -1
        for i, column, x in ((0, slice(3), pos), (0, 3, t), (1, slice(3), dir), (1, 3, wavelength), (2, slice(3), pol)): state[:, i, column] = torch.as_tensor(x, dtype=torch.float32, device="cuda")
        for i, column, x in ((2, 3, flags), (3, 0, last), (3, 1, row)):
            if x is not None: word[:, i, column] = torch.as_tensor(x, device="cuda").int()
        return state

    def hits(self, pos, n, photons=None):
        """The hits of Poisson(n[i]) isotropic, randomly polarized photons from pos[i], and of the `photons` of a list (pos, dir, pol, wavelength, t), whose clocks start at t:
        with t = 0 `flight` is the time of flight, to be added to the photon's own time in float64."""
        self.calls += 1
        source = self._sources(pos, n, self.calls)
        if photons is not None:
            source |= dict(state=(state := self._state(*photons)), total=source["made"] + len(state))
            if source["total"] >= 2**32: raise ValueError("more than 2^32 photons in one call")
        while True:
            out = [torch.empty(self.max_hits, dtype=d, device="cuda") for d in (torch.float32, torch.int32, torch.int32, torch.float32)]
            found = self._trace(self._run(**source, flight=out[0], channel=out[1], origin=out[2], wave=out[3], max_hits=self.max_hits)) if source["total"] else 0
            every, wrong = self.defines["LOOKS_ON"], lambda count, photons: pdtrc(count - 1, ASTRAY * photons) < CHANCE  # so many or more, if the number is Poisson's
            if source["total"] and (wrong(self.astray, source["total"]) or wrong(self.ahead, source["total"] / every)):
                raise ValueError(f"known_medium is wrong here: solids of this detector disagree about the medium between them, or light starts exactly on a surface. About {max(self.astray, self.ahead * every)} of {source['total']} photons ended in the wrong medium (counted: {self.astray} of all, and {self.ahead} of one in {every}); leave it out of `changes`")
            if found <= self.max_hits: return Hits(*(x[:found] for x in out))
            self.max_hits = found + found // 8  # the same photons again, with room for all

    def trace(self, pos, n):
        """-> (flight time, channel, source) of the detected ones of Poisson(n[i]) isotropic, randomly polarized photons from pos[i]."""
        return self.hits(pos, n)[:3]

    def photons(self, pos, n, call):
        """The photons that call number `call` (1, 2, ...) of trace(pos, n) makes -> (pos, dir, pol, wavelength, t), source, photon number."""
        source = self._sources(pos, n, call)
        state = torch.empty((source["total"], 4, 4), device="cuda")
        if len(state) and self.lib.photons(C.byref(self.scene), C.byref(self._run(**source, state=state))): raise RuntimeError("the kernel failed")
        return (state[:, 0, :3], state[:, 1, :3], state[:, 2, :3], state[:, 1, 3], state[:, 0, 3]), state.view(torch.int32)[:, 3, 0], source["first_photon"] + torch.arange(len(state), device="cuda")

    def row_of(self, wavelength):
        """Which of the sources' wavelengths, -1: none."""
        wavelength = torch.as_tensor(wavelength, dtype=torch.float32, device="cuda").contiguous()
        known, order = torch.as_tensor(self.wavelength, device="cuda").sort()
        i = torch.searchsorted(known, wavelength).clamp(max=len(known) - 1)
        return torch.where(known[i] == wavelength, order[i], -1)

    def trace_photons(self, pos, dir, pol, wavelength, t, first_photon=0, flags=None, last=None):
        """The end of each given photon, in input order: pos, dir, pol, wavelength, t, flags, last triangle, steps, with Chroma's flags. Photon i has the random numbers of number first_photon + i."""
        state = self._state(pos, dir, pol, wavelength, t, last, flags, self.row_of(wavelength))
        word = state.view(torch.int32)
        if len(state): self._trace(self._run(len(state), first_photon, state=state, ends=True))
        self.medium = word[:, 3, 2]  # that the photon is in, for the tests of known_medium
        return state[:, 0, :3], state[:, 1, :3], state[:, 2, :3], state[:, 1, 3], state[:, 0, 3], word[:, 2, 3], word[:, 3, 0], word[:, 3, 1]
