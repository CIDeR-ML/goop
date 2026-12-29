"""Light beyond today's isotropic scintillation, for the physical mode (docs/PHYSICAL.md).

    fast = light.fast_fraction(steps.pdg)              # of each step's scintillation light
    n = n_photons * light.quenching(steps.pdg)         # only with quenching=True: x 0.71 (protons, other baryons, d, t) or 0.43 (He-3 and heavier)
    photons = light.cherenkov(steps, key, event)       # single photons, thinned by the detection efficiency
    decays = light.argon39(key, event, start, stop)    # more sources of isotropic light, with the label ARGON39

mm, ns, MeV, nm. `key` is Simulator.key: 32 bits made of the mesh and the seed. Random numbers: Philox4x32 with the key 2^62 + event * 2^32 + key and the counter
(photon, step) for Cherenkov light (csrc/light.cu), numpy's Philox4x64 with 2^65 + event * 2^32 + key for argon-39. No other part of the simulation has these keys (goop_cuda/simulator.py)."""
import ctypes
import functools
import pathlib
from typing import NamedTuple

import numpy as np
import torch
from scipy.special import loggamma

from . import build, optics

ARGON39 = -2  # the label of the decays' light; -1 is the dark counts
ALPHA, ELECTRON = 1 / 137.035999, 0.51099895


class Steps(NamedTuple):
    """Geant4 steps on the GPU, named and defined as in the edep-sim step file; pdg and mass from the particle table of its mctruth file."""
    positions: torch.Tensor  # middle of the step
    t: torch.Tensor          # there
    de: torch.Tensor
    dx: torch.Tensor         # 0 for neutral particles
    p: torch.Tensor          # at the step's start, like theta and phi
    theta: torch.Tensor
    phi: torch.Tensor
    pdg: torch.Tensor
    mass: torch.Tensor
    label: torch.Tensor      # interaction; below 0: no light


class Photons(NamedTuple):
    pos: torch.Tensor
    dir: torch.Tensor
    pol: torch.Tensor
    wavelength: torch.Tensor
    t: torch.Tensor          # float64
    label: torch.Tensor


class Decays(NamedTuple):
    pos: torch.Tensor
    photons: torch.Tensor    # mean number made; the efficiency is still to be applied, as for steps
    t: torch.Tensor          # float64
    energy: torch.Tensor


def fast_fraction(pdg):
    """Fast part of the scintillation light: LArSoft, larproperties.fcl *ScintYieldRatio. It rises with the density of ionization, so particles without a value of
    their own get that of the known one with the same charge and a similar mass: tau as mu, all mesons as pi and K, baryons, d and t as p, nuclei from He-3 on as alpha."""
    first, fast, _ = _by_particle()
    return fast[torch.bucketize(pdg.abs(), first, right=True)]


def quenching(pdg):
    """Scintillation quenching: the factor on a step's mean number of scintillation photons, by PDG code. 0.71 for protons (SBND's QProton), 0.43 for alphas (LArSoft's default QAlpha), 1 for e, mu, tau, gamma and mesons.
    LArSoft applies them to PDG 2212 and 1000020040 alone. Here all other baryons, d and t have 0.71 too, He-3 and all heavier nuclei 0.43. From published yields we get about 0.78 to 0.92 (calculated, protons below 40 MeV) and 0.75 (alphas): docs/PHYSICAL.md."""
    first, _, left = _by_particle()
    return left[torch.bucketize(pdg.abs(), first, right=True)]


@functools.cache
def _by_particle():  # PDG codes: e | mu, tau | gamma | mesons | baryons, H-2, H-3 | He-3 and heavier
    return (torch.tensor([13, 22, 100, 1000, 1000020000], dtype=torch.int32, device="cuda"),
            torch.tensor([0.27, 0.23, 0.27, 0.23, 0.29, 0.56], device="cuda"), torch.tensor([1, 1, 1, 1, 0.71, 0.43], device="cuda"))


# ---- Cherenkov light
SHORTEST, LONGEST = optics.SHORTEST, 650.0  # nm: below, argon's index runs into its resonance; above, the photocathode sees 2% of what it sees in the blue
# The photocathode against wavelength, relative to the coating's blue light: chroma-lar, geometry/photocathodes/__init__.py r5912_mod
_CATHODE = np.interp(optics._AT, [260, 270, 280, 285, 290, 300, 310, 330, 370, 420, 475, 500, 530, 570, 600, 630, 670, 700],
                     [0, .01, .05, .10, .15, .18, .20, .25, .27, .25, .20, .17, .10, .05, .025, .01, .001, 0])
_CATHODE = _CATHODE / _CATHODE[optics.WAVELENGTHS == optics.BLUE]
# The most that can become of a photon at the photocathode: the coating may turn it into a blue one below 400 nm, above it stays as it is.
_BEST = np.where(optics._COATED > 0, np.maximum(1, _CATHODE), _CATHODE)


def detected(start, end):
    """The probability with which a photon that reached the photocathode counts, given its wavelength at birth and there; the rest of the efficiency is already in the
    number that `cherenkov` makes. Below 1 for ultraviolet light that came in beside the coating (0 to 1), and for converted light born between 329 and 400 nm (0.91 to 1),
    because there the bare photocathode is up to 1.10 times better than for blue light."""
    at = lambda table, wl: torch.tensor(table, dtype=torch.float32, device=wl.device)[(wl - 60).round().long()]
    return (at(_CATHODE, end) / at(_BEST, start)).clamp(max=1)


class Spectrum(NamedTuple):
    """Photons that a particle of charge 1 at the speed of light makes."""
    per_mm: float
    knots: torch.Tensor  # [2, cells + 1]: 1 / wavelength and w = 1 / (n^2 - 1) at equally spaced quantiles
    w_min: float


class _Light(ctypes.Structure):
    """light.cu's Light."""
    _fields_ = [(k, ctypes.c_double) for k in ("per_mm", "w_min", "c")] + [("cells", ctypes.c_int64), ("k", ctypes.c_void_p), ("w", ctypes.c_void_p)]


def spectrum(index, efficiency, cells=1 << 16, dtype=torch.float32):
    """`index`, `efficiency`: functions of the wavelength. Frank and Tamm: dN / (dx dk) = 2 pi alpha z^2 sin^2(theta), k = 1 / wavelength, cos(theta) = 1 / (beta n)."""
    k = np.linspace(1 / LONGEST, 1 / SHORTEST, 200_001)
    n, eff = index(1 / k), efficiency(1 / k)
    y = 2 * np.pi * ALPHA * 1e6 * eff * (1 - 1 / n**2)
    below = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(k))])
    knots = np.interp(np.linspace(0, 1, cells + 1), below / below[-1], k)
    w = 1 / (n**2 - 1)
    return Spectrum(below[-1], torch.tensor(np.stack([knots, np.interp(knots, k, w)]), dtype=dtype, device="cuda"), w.min())


@functools.cache
def argon():
    """Of argon, times the largest probability with which a photon can become a photoelectron."""
    at = lambda table: lambda wl: np.interp(wl, optics.WAVELENGTHS, table)
    return spectrum(at(optics.MATERIALS["liquid_argon"]["refractive_index"]), at(optics.SOURCE_FACTOR * _BEST))


@functools.cache
def _lib(source=pathlib.Path(__file__).parent / "csrc/light.cu"):
    # Without the flag the compiler fuses other operations in `count` than in `make`. Once in 1e9 photons they then disagree whether one stays, and `make` reads what nothing has written.
    return build.load(source, flags=["-fmad=false"])


def _pointers(*columns):
    """The struct of a kernel's columns; the caller keeps them alive."""
    return (ctypes.c_void_p * len(columns))(*(build.ptr(x) if torch.is_tensor(x) else x for x in columns))


@torch.no_grad()
def cherenkov(s, key, event, light=None):
    """With b = (m / p)^2 and w = 1 / (n^2 - 1), sin^2(theta) is 1 - b w times its value at the speed of light. So wavelengths are drawn for the speed of light, places
    uniformly along the step, as many as the step's start with the largest index asks for, and a photon stays with (1 - b w) / (1 - b_start w_min), b taken where it is
    made: the particle loses `de` evenly along the step, and its light stops where it falls below the threshold b w = 1.
    Photons come in the order of the steps, `label` as int32."""
    light = light or argon()
    seed = ctypes.c_uint64(1 << 62 | event << 32 | key)
    columns = [x.contiguous() for x in (s.positions.float(), s.t.double(), *(x.float() for x in (s.de, s.dx, s.p, s.theta, s.phi, s.mass)), s.pdg.int(), s.label.int())]
    steps, count = _pointers(len(s.pdg), *columns), torch.empty(len(s.pdg), dtype=torch.int64, device="cuda")
    table = _Light(light.per_mm, light.w_min, optics.C, light.knots.shape[1] - 1, *map(build.ptr, light.knots))
    error = _lib().count(steps, ctypes.byref(table), seed, build.ptr(count))
    end = count.cumsum(0)
    n = int(end[-1]) if len(end) else 0
    if error or n >= 1 << 40:
        raise RuntimeError(f"light.cu: CUDA error {error}") if error else ValueError("a step that is not finite, or with a million Cherenkov photons")
    new = lambda *shape, dtype=light.knots.dtype: torch.empty(shape, dtype=dtype, device="cuda")
    h = Photons(new(n, 3), new(n, 3), new(n, 3), new(n), new(n, dtype=torch.float64), new(n, dtype=torch.int32))
    found = new(n, 2, dtype=torch.float64)  # light.cu's Found: 12 bytes, 16 with double
    if n and (error := _lib().make(steps, ctypes.byref(table), seed, build.ptr(end), ctypes.c_int64(n), build.ptr(found), _pointers(*h))):
        raise RuntimeError(f"light.cu: CUDA error {error}")
    return h


# ---- Argon-39
ACTIVITY, DENSITY = 1.01, 1396.0  # Bq/kg: LArSoft, larproperties.fcl, a comment in line 17; kg/m3: chroma-lar, detector_config*.yaml
END = 0.565  # MeV, +- 0.005: ENSDF (Chen, Nuclear Data Sheets 149, 2018)
DRIFT = ((3, -2160, -2160), (2160, 2160, 2160)), ((-2160, -2160, -2160), (-3, 2160, 2160))  # both our detectors: chroma-lar, detector_config*.yaml
# Photons per MeV that JAXTPC gives to electrons, by their kinetic energy
_YIELD = [0.029, 0.075, 0.142, 0.249, 0.359, 0.478], [37029, 30926, 27852, 25964, 25013, 24418]


@functools.cache
def beta_spectrum(z=19, radius=1.2 * 39 ** (1 / 3) / 386.159):
    """The energies of argon-39's electrons and the part of the decays below them. First forbidden, unique: p W q^2 (F0 q^2 + F1 p^2) in units of the electron's
    mass, with Fermi's functions F0 and F1 for a nucleus of finite radius."""
    e = np.linspace(0, END, 20_001)[1:]
    W, q = 1 + e / ELECTRON, (END - e) / ELECTRON
    p = np.sqrt(W * W - 1)
    def fermi(k, odd):  # odd = (2k - 1)!!
        g, eta = np.sqrt(k * k - (ALPHA * z) ** 2), ALPHA * z * W / p
        return 4 ** (k - 1) * 2 * k * (k + g) * odd**2 * np.exp(np.pi * eta + 2 * (g - k) * np.log(2 * p * radius) + 2 * loggamma(g + 1j * eta).real - 2 * loggamma(1 + 2 * g))
    y = np.concatenate([[0], p * W * q**2 * (fermi(1, 1) * q**2 + fermi(2, 3) * p**2)])
    below = np.concatenate([[0], np.cumsum(y[1:] + y[:-1])])
    return np.concatenate([[0], e]), below / below[-1]


def argon39(key, event, start, stop, boxes=DRIFT):
    """The decays in the argon of `boxes` (low and high corner each) between two times: Poisson in number, uniform in place and time. An electron of up to
    0.565 MeV runs at most 2 mm, so each is one point of light."""
    random = np.random.Generator(np.random.Philox(key=1 << 65 | event << 32 | key))
    low, high = np.array(boxes, float).transpose(1, 0, 2)
    volume = (high - low).prod(1)
    n = random.poisson(volume.sum() * 1e-9 * DENSITY * ACTIVITY * (stop - start) * 1e-9)
    box = random.choice(len(volume), n, p=volume / volume.sum())
    energies, below = beta_spectrum()
    energy = np.interp(random.random(n), below, energies)
    x = torch.from_numpy(np.c_[random.uniform(low[box], high[box]), energy * np.interp(energy, *_YIELD), random.uniform(start, stop, n), energy]).cuda()
    return Decays(x[:, :3].float(), x[:, 3].float(), x[:, 4], x[:, 5].float())
