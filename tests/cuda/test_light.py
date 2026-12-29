"""goop_cuda/light.py against the exact laws.
usage: test_light.py laws          Cherenkov photons and argon-39 against float64 integrals, and versions made wrong on purpose
       test_light.py agree         that the kernel which makes the Cherenkov photons keeps the same ones as the kernel that counts them
A statistic is a deviation in standard deviations and passes below LIMIT; everything made wrong on purpose must exceed it."""
import contextlib
import pathlib
import sys
import tempfile
from unittest import mock

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2])]
import numpy as np
import torch
from scipy import stats
from goop_cuda import light, optics
from goop_cuda.light import Steps

LIMIT = 4.5
MU, E, P = (13, 105.6583755), (11, 0.51099895), (2212, 938.272088)
NM = optics.WAVELENGTHS.astype(float)
INDEX = optics.MATERIALS["liquid_argon"]["refractive_index"]
FAILED = []


@contextlib.contextmanager
def kernel(*changes):
    """light.py with csrc/light.cu after these replacements of its text."""
    text = (pathlib.Path(light.__file__).parent / "csrc/light.cu").read_text()
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = pathlib.Path(tempfile.mkdtemp()) / "changed.cu"; path.write_text(text)
    good, light._lib = light._lib, lambda lib=light._lib.__wrapped__(path): lib
    try: yield
    finally: light._lib = good


def verdict(name, sigma, wrong=False):
    ok = (abs(sigma) > LIMIT) if wrong else (abs(sigma) < LIMIT)
    if not ok: FAILED.append(name)
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {sigma:+12.2f}", flush=True)


def chi2(found, expected):
    """In standard deviations; bins below 25 expected counts go together."""
    found, expected = (np.asarray(x, float).ravel() for x in (found, expected))
    small = expected < 25
    f, e = (np.append(x[~small], x[small].sum()) for x in (found, expected))
    f, e = f[e > 0], e[e > 0]
    return (((f - e)**2 / e).sum() - len(f)) / np.sqrt(2 * len(f) + (1 / e).sum())


# ---- Cherenkov
def make(particle, p, dx, de=0.0, steps=1000, theta=1.1, phi=-2.0):
    f = lambda x: torch.full((steps,), x, device="cuda", dtype=torch.float32)
    return Steps(torch.zeros(steps, 3, device="cuda"), f(5.0), f(de), f(dx), f(p), f(theta), f(phi), f(0).int() + particle[0], f(particle[1]), torch.arange(steps, device="cuda"))


def law(particle, p, dx, de, efficiency, ns=2000, nk=20_000):
    """Mean number of photons of one step in cells of (place along the step, 1 / wavelength), by the midpoint rule in float64."""
    m, z = particle[1], particle[0] // 10_000 % 1000 if particle[0] > 10**9 else 1
    coarse = np.linspace(1 / light.LONGEST, 1 / light.SHORTEST, 1_000_001)
    shines = np.flatnonzero(np.interp(1 / coarse, NM, INDEX) * p / np.hypot(p, m) > 1)  # the index rises with 1 / wavelength
    if not len(shines): return np.zeros((ns, nk)), coarse[:: 1_000_000 // nk]
    s, edge = (np.arange(ns) + 0.5) / ns, np.linspace(coarse[max(shines[0] - 1, 0)], coarse[-1], nk + 1)
    k = (edge[1:] + edge[:-1]) / 2
    e = np.sqrt(p * p + m * m) - s * de
    beta = np.sqrt(np.maximum(e * e - m * m, 0)) / e
    with np.errstate(divide="ignore"):
        sin2 = np.maximum(0, 1 - 1 / (beta[:, None] * np.interp(1 / k, NM, INDEX))**2)
    return 2 * np.pi / 137.035999 * z * z * dx * 1e6 * sin2 * np.interp(1 / k, NM, efficiency) * (edge[1] - edge[0]) / ns, edge


def compare(name, particle, p, dx, de=0.0, efficiency=np.ones(len(NM)), table=None, photons=2e8, truth=None, wrong=(), K=50, spoil=lambda h: h):
    """`truth`: other steps for the law than for the code, to see that the test notices. `wrong`: what must be noticed; nothing else is then judged. `spoil` changes the photons."""
    cells, edge = law(particle, p, dx, de, efficiency)
    mean, S = cells.sum(), 40
    table = table or light.spectrum(lambda wl: np.interp(wl, NM, INDEX), lambda wl: np.interp(wl, NM, efficiency))
    given = dict(particle=particle, p=p, dx=dx, de=de) | (truth or {})
    tried = table.per_mm * dx * max(1 - (given["particle"][1] / given["p"])**2 * table.w_min, 0) * (4 if particle[0] == 1000020040 else 1)
    steps = int(min(2e7 / tried, 200_000))
    events = max(1, round(photons / mean / steps))
    x = make(**given, steps=steps)
    cut = np.interp(np.linspace(0, 1, K + 1), np.append(0, cells.sum(0).cumsum()) / mean, np.arange(len(edge))).round().astype(int); cut[[0, -1]] = 0, len(edge) - 1
    kbin = torch.tensor(edge[cut[1:-1]], device="cuda")
    found, turns, squares, worst = torch.zeros(S * K, device="cuda").double(), torch.zeros(16 * 16, device="cuda").double(), 0.0, np.zeros(5)
    numbers = torch.zeros(int(mean + 10 * mean**0.5 + 20), device="cuda").double()
    th, ph = float(x.theta[0]), float(x.phi[0])
    axes = torch.tensor([[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], [np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], [-np.sin(ph), np.cos(ph), 0]], device="cuda").double()
    n_wl, n_of = torch.tensor(NM, device="cuda"), torch.tensor(INDEX, device="cuda")
    for e in range(events):
        h = spoil(light.cherenkov(x, 77, e, table))
        c = torch.bincount(h.label, minlength=steps).double(); squares += float(((c - mean)**2).sum()); numbers += torch.bincount(c.long().clamp(max=len(numbers) - 1), minlength=len(numbers))
        along, d, pol, wl = h.pos.double() @ axes[0], h.dir.double() @ axes.T, h.pol.double() @ axes.T, h.wavelength.double()
        s = (along / dx + 0.5).clamp(0, 1 - 1e-12); kb = torch.bucketize(1 / wl, kbin)
        found += torch.bincount((s * S).long() * K + kb, minlength=S * K)
        turn = torch.atan2(d[:, 2], d[:, 1]) / (2 * np.pi) + 0.5
        turns += torch.bincount((turn * 16).long().clamp(max=15) * 16 + kb * 16 // K, minlength=256)
        energy = (p * p + particle[1]**2)**0.5 - s * de; ib = energy / (energy**2 - particle[1]**2).clamp(min=1e-30).sqrt()  # 1 / beta
        i = wl.long() - 60; n = torch.lerp(n_of[i], n_of[i + 1], wl - n_wl[i])
        plane = pol[:, 1] * d[:, 2] - pol[:, 2] * d[:, 1]  # out of the plane of track and photon
        # the cone is compared as cos^2, whose slope stays finite at the threshold
        worst = np.maximum(worst, [float(y.abs().max()) for y in (d[:, 0]**2 - (ib / n)**2, (pol * d).sum(1), pol.norm(dim=1) - 1, plane, h.t - 5 - along * ib / optics.C)])
    total, N = float(found.sum()), steps * events
    out = {"number": (total - mean * N) / np.sqrt(mean * N), "variance of the number per step": (squares / mean / N - 1) / np.sqrt((2 + 1 / mean) / N),
           "numbers of the steps": chi2(numbers.cpu(), N * stats.poisson.pmf(np.arange(len(numbers)), mean)),
           "wavelength": chi2(found.view(S, K).sum(0).cpu(), np.add.reduceat(cells.sum(0), cut[:-1]) * total / mean),
           "place along the step": chi2(found.view(S, K).sum(1).cpu(), cells.sum(1).reshape(S, -1).sum(1) * total / mean),
           "place and wavelength together": chi2(found.cpu(), np.add.reduceat(cells.reshape(S, -1, cells.shape[1]).sum(1), cut[:-1], 1) * total / mean),
           "angle around the track, and wavelength": chi2(turns.cpu(), np.broadcast_to(turns.view(16, 16).sum(0).cpu() / 16, (16, 16)))}
    print(f"{name}: {total:.3g} photons in {N} steps, {mean / dx * 10:.2f} per cm; found/law {total / mean / N:.6f}, 5 sigma = {5 / np.sqrt(mean * N):.1e}")
    exact = {f"largest error, {k}: {v:.1e} of {limit:.0e} allowed": v / limit * LIMIT for k, v, limit in
             zip(("cos^2 of the cone", "polarization . direction", "|polarization| - 1", "polarization out of the plane", "time, ns"), worst, (3e-6, 1e-6, 1e-6, 1e-6, 1e-6))}
    out |= exact
    for k, v in out.items():
        if not wrong: verdict(k, v)
        elif k in wrong or any(k.startswith(f"largest error, {w}") for w in wrong): verdict(f"must fail: {k}", v, True)
    return out


def laws():
    at = lambda beta, m: m * beta / np.sqrt(1 - beta**2)
    real = optics.SOURCE_FACTOR * light._BEST
    n_max = np.interp(light.SHORTEST, NM, INDEX); print(f"threshold: beta = {1 / n_max:.4f} at {light.SHORTEST} nm, {1 / np.interp(425, NM, INDEX):.4f} at 425 nm")
    # At beta 0.665 all light has 118.0 to 118.25 nm, 33,000 float32 numbers: too coarse for 50 bins with 4e5 photons each. The same code with wavelengths in float64 passes them.
    near = dict(particle=MU, p=at(0.665, MU[1]), dx=100.0, photons=2e7)
    compare("muon, beta 0.665, 10 wavelength bins", **near, K=10)
    with kernel(("typedef float real;", "typedef double real;")):
        compare("muon, beta 0.665, wavelengths in float64", **near, table=light.spectrum(lambda wl: np.interp(wl, NM, INDEX), np.ones_like, dtype=torch.float64))
    for beta in (0.70, 0.80, 0.90, 0.99): compare(f"muon, beta {beta}", MU, at(beta, MU[1]), 100.0)
    compare("electron of 10 GeV", E, 1e4, 100.0)
    compare("electron of 10 GeV, steps of 0.3 mm", E, 1e4, 0.3)
    compare("deuteron, beta 0.8", (1000010020, 1875.6), at(0.8, 1875.6), 100.0)
    compare("alpha, beta 0.8", (1000020040, 3727.4), at(0.8, 3727.4), 100.0)
    compare("muon that falls below the threshold", MU, 130.0, 100.0, 40.0)
    compare("muon that stops", MU, 120.0, 100.0, 54.36)
    compare("electron that stops, 0.3 mm", E, 0.9, 0.3, float(np.hypot(0.9, E[1]) - E[1]))
    compare("electron of 10 GeV, detection efficiency", E, 1e4, 100.0, efficiency=real, table=light.argon())
    compare("muon that stops, detection efficiency", MU, 120.0, 100.0, 54.36, efficiency=real, table=light.argon())

    print("== made wrong on purpose")
    fall = dict(particle=MU, p=130.0, dx=100.0, de=40.0)
    other = lambda index=0.0, power=0: light.spectrum(lambda wl: np.interp(wl, NM, INDEX) + index, lambda wl: (wl / 200)**power)
    compare("no energy loss in the step", **fall, truth=dict(de=0.0), wrong=("number", "place along the step"))
    compare("the mean energy for the whole step", **fall, truth=dict(de=0.0, p=float(np.sqrt((np.hypot(130, MU[1]) - 20)**2 - MU[1]**2))), wrong=("number", "place along the step"))
    compare("1% less energy loss", **fall, truth=dict(de=39.6), wrong=("number",))
    compare("index + 0.0005", E, 1e4, 100.0, table=other(0.0005), wrong=("number",))
    compare("photons per nm, not per 1/nm", E, 1e4, 100.0, table=other(power=0.01), wrong=("wavelength",))
    compare("charge 1 for an alpha", (1000020040, 3727.4), at(0.8, 3727.4), 100.0, truth=dict(particle=(2212, 3727.4)), wrong=("number",))
    compare("beta 0.6655 for 0.665", MU, at(0.665, MU[1]), 100.0, photons=2e7, truth=dict(p=at(0.6655, MU[1])), wrong=("number",))
    fast = dict(particle=MU, p=at(0.9, MU[1]), dx=100.0, photons=2e7)
    compare("cone of an index 0.0005 too large", **fast, table=other(0.0005), wrong=("cos^2 of the cone",))
    compare("polarization around the track", **fast, spoil=lambda h: h._replace(pol=torch.linalg.cross(h.dir, h.pol)), wrong=("polarization out of the plane",))
    compare("polarization along the track", **fast, spoil=lambda h: h._replace(pol=h.pol * 0 + torch.tensor([np.sin(1.1) * np.cos(2), -np.sin(1.1) * np.sin(2), np.cos(1.1)], device="cuda").float()), wrong=("polarization . direction",))
    compare("the particle runs at the speed of light", **fast, spoil=lambda h: h._replace(t=5 + (h.t - 5) * 0.9), wrong=("time",))
    with kernel(("sincospi(2 * uniform(u.w),", "sincospi((real)1.998 * uniform(u.w),")): compare("99.9% of the circle around the track", **fast, wrong=("angle around the track, and wavelength",))
    with kernel(("along = (a.place - ", "along = (a.place * (real)0.999 - ")): compare("99.9% of the step", **fast, wrong=("place along the step",))
    with kernel(("uniform(u.z)", "uniform(u.y)")): compare("one random word for wavelength and thinning", **fast, wrong=("number", "wavelength"))
    with kernel(("0;; j++) {", "0;; j++) {\n        if (!j) place = uniform(curand_Philox4x32_10({0, (unsigned)i, 1, 0}, key).x) / mean;")): compare("the first gap too long by half a photon", E, 1e4, 0.3, wrong=("number", "numbers of the steps"))
    # cuRAND's generator, which torch.poisson calls: not exact above a mean of some 400
    curand = "curandStatePhilox4_32_10_t g; curand_init((u64)key.y << 32 | key.x, i, 0, &g);\n    const unsigned number = curand_poisson(&g, mean);\n    "
    with kernel(("for (unsigned j = 0;", curand + "for (unsigned j = 0;"), ("place -= log(uniform(u.x)) / mean;", "place = uniform(u.x);"), ("if (!(place < 1))", "if (j >= number)")):
        compare("curand_poisson at a mean of 3,600", E, 1e4, 30.0, photons=2e9, wrong=("variance of the number per step",))
    compare("the same with light.py's numbers", E, 1e4, 30.0, photons=2e9)

    print("== fast fraction")
    codes = {11: .27, -11: .27, 22: .27, 13: .23, -13: .23, 15: .23, 211: .23, -211: .23, 321: .23, 2212: .29, 3112: .29, 1000010020: .29, 1000010030: .29, 1000020030: .56, 1000020040: .56, 1000180400: .56}
    f = light.fast_fraction(torch.tensor(list(codes), dtype=torch.int32, device="cuda")).cpu().numpy()
    verdict("by particle", 0 if np.allclose(f, list(codes.values())) else 99)

    print("== quenching")
    codes = {11: 1, -11: 1, 22: 1, 13: 1, -13: 1, 15: 1, 211: 1, -211: 1, 321: 1, -321: 1, 111: 1, 2212: .71, 2112: .71, 1000010020: .71, 1000010030: .71, 1000020030: .43, 1000020040: .43, 1000160320: .43, 1000180400: .43}
    given = torch.tensor(list(codes), dtype=torch.int32, device="cuda")
    verdict("by particle", 0 if np.allclose(light.quenching(given).cpu().numpy(), list(codes.values())) else 99)
    verdict("exactly 1 for electrons, muons and mesons", 99 * int((light.quenching(given[:11]) != 1).sum()))

    print("== random numbers")
    x = make(MU, 300.0, 100.0); same = lambda a, b: all(torch.equal(i, j) for i, j in zip(a, b))
    none = Steps(*(q[:0] for q in x)); dark = x._replace(label=x.label * 0 - 1)
    verdict("no steps, or none with an interaction: no photons", 99 * (len(light.cherenkov(none, 1, 5).t) + len(light.cherenkov(dark, 1, 5).t)))
    for bad in (float("inf"), 1e5):
        try: light.cherenkov(x._replace(dx=x.dx * bad), 1, 5); verdict(f"a step of {bad} mm is refused", 99)
        except ValueError: verdict(f"a step of {bad} mm is refused", 0)
    a = light.cherenkov(x, 1, 5); light.cherenkov(x, 1, 6); torch.manual_seed(3)
    verdict("the same (key, event) gives the same photons", 0 if same(a, light.cherenkov(x, 1, 5)) else 99)
    verdict("another event, another key: other photons", 0 if not any(torch.isin(light.cherenkov(x, *q).wavelength[:1000], a.wavelength[:1000]).float().mean() > .01 for q in ((1, 6), (2, 5))) else 99)
    verdict("and the same decays", 0 if same(light.argon39(1, 5, 0, 1e6), light.argon39(1, 5, 0, 1e6)) else 99)
    argon39()


def argon39():
    print("== argon-39")
    e, below = light.beta_spectrum()
    mean = float((np.diff(below) * (e[1:] + e[:-1]) / 2).sum())
    print(f"mean energy {mean * 1e3:.2f} keV; ENSDF 218.8 +- 2.1, its end point 565 +- 5"); verdict("mean energy against ENSDF's", (mean - 0.2188) / 0.0021)
    kg = sum(np.prod(np.subtract(hi, lo)) for lo, hi in light.DRIFT) * 1e-9 * light.DENSITY
    expected = kg * light.ACTIVITY * 1.2e-3
    n = np.array([len(light.argon39(3, i, -1e5, 1.1e6).t) for i in range(20_000)])
    print(f"{kg:.0f} kg, {expected:.2f} decays per 1.2 ms; found {n.mean():.3f} in {len(n)} events, 5 sigma = {5 / np.sqrt(expected * len(n)):.1e}")
    verdict("decays per event", (n.mean() - expected) / np.sqrt(expected / len(n))); verdict("their variance", (n.var(ddof=1) / expected - 1) / np.sqrt(2 / len(n)))
    verdict("must fail: 0.5% more argon", (n.mean() - expected * 1.005) / np.sqrt(expected / len(n)), True)
    d = [light.argon39(4, i, 10.0, 1e9 + 10) for i in range(200)]
    energy, pos, t = (torch.cat([getattr(q, k) for q in d]).double().cpu().numpy() for k in ("energy", "pos", "t"))
    edges = np.linspace(0, light.END, 201); N = len(energy); h = np.histogram(energy, edges)[0]
    expect = lambda curve: np.diff(np.interp(edges, *curve)) * N
    # the law once more, from the printed formula with the Coulomb factor of a point charge in Schroedinger's equation: right within a percent, so only for orientation
    print(f"{N} decays, mean {energy.mean() * 1e3:.3f} +- {energy.std() / N**.5 * 1e3:.3f} keV, largest {energy.max() * 1e3:.2f}, lowest {energy.min() * 1e3:.4f} keV")
    verdict("spectrum", chi2(h, expect((e, below)))); verdict("mean", (energy.mean() - mean) / energy.std() * N**.5)
    verdict("largest energy below the end point", 0 if 0.97 * light.END < energy.max() < light.END else 99)
    W = 1 + e[1:] / light.ELECTRON; p, q = np.sqrt(W * W - 1), (light.END - e[1:]) / light.ELECTRON; eta = 19 / 137.036 * W / p; F = 2 * np.pi * eta / (1 - np.exp(-2 * np.pi * eta))
    curve = lambda shape: (e, np.append(0, np.cumsum(shape)) / shape.sum())
    middle = lambda c: float((np.diff(c[1]) * (c[0][1:] + c[0][:-1]) / 2).sum()) * 1e3
    allowed, simple = curve(p * W * q**2 * F), curve(p * W * q**2 * F * (q**2 + p**2))
    print(f"mean energy of an allowed spectrum {middle(allowed):.1f} keV; unique with a non-relativistic Coulomb factor {middle(simple):.1f} keV")
    verdict("must fail: an allowed spectrum", chi2(h, expect(allowed)), True); verdict("must fail: a non-relativistic Coulomb factor", chi2(h, expect(simple)), True)
    verdict("must fail: end point 0.566 MeV", chi2(h, expect((e * 0.566 / 0.565, below))), True)
    g = np.histogramdd(np.c_[np.abs(pos[:, 0]), pos[:, 1:]], [np.linspace(3, 2160, 21), np.linspace(-2160, 2160, 21), np.linspace(-2160, 2160, 21)])[0]
    verdict("places uniform in the boxes", chi2(g, np.full(g.shape, N / g.size))); verdict("all in the boxes", 0 if g.sum() == N else 99)
    verdict("the two halves", ((pos[:, 0] > 0).sum() - N / 2) / np.sqrt(N / 4)); verdict("times uniform", chi2(np.histogram(t, np.linspace(10, 1e9 + 10, 1001))[0], np.full(1000, N / 1000)))
    verdict("time and energy independent", np.corrcoef(t, energy)[0, 1] * N**.5); verdict("place and energy independent", np.corrcoef(pos[:, 1], energy)[0, 1] * N**.5)


def agree(photons=2e10):
    """A photon that is counted but not made leaves an empty place in the list; one in 1e9 did. Memory is full of zeros here, so that such a place names step 0, which makes no light."""
    n, g = 200_000, torch.Generator("cuda").manual_seed(1)
    u = lambda low, high: low + (high - low) * torch.rand(n, device="cuda", generator=g)
    x = make(MU, 1.0, 1.0, steps=n)._replace(p=u(140, 340), dx=u(0, 3), de=u(0, 0.6)); x.dx[0] = 0  # slow ones: half of the light that is tried does not stay
    made = empty = event = 0
    with mock.patch.object(torch, "empty", torch.zeros):
        while made < photons:
            label = light.cherenkov(x, 1, event).label
            made += len(label); empty += int((label == 0).sum()); event += 1
    verdict(f"{made:.3g} photons counted, {empty} of them not made", 99 * empty)


if __name__ == "__main__":
    {"laws": laws, "agree": agree}[sys.argv[1]]()
    print("FAILED: " + "; ".join(FAILED) if FAILED else "no failure"); sys.exit(bool(FAILED))
