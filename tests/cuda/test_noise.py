"""goop_cuda/csrc/noise.h: known answers, exact distribution, independence, identical bits everywhere, speed.
    python tests/cuda/test_noise.py          everything on the CPU, four builds; minutes with 32 cores
    python tests/cuda/test_noise.py gpu      the GPU's bits against the pinned ones, and its speed
    python tests/cuda/test_noise.py table    prints the header's table"""
import ctypes
import hashlib
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HEADER, SOURCE = ROOT / "goop_cuda/csrc/noise.h", ROOT / "tests/cuda/noise_lib.cu"
BUILDS = ("-O3 -march=native", "-O3 -march=native -ffast-math", "-O3", "-O0")
UNIT, THREADS = 2.0**-24, len(os.sched_getaffinity(0))

# 134M samples: 32 PMTs x 2^20 ticks for each (seed, event, first tick); ticks cross 0 and the places where the counter's low word wraps.
CASES = ((1, 0, -2**19), (2**64 - 1, 2**32 - 1, 2**34 - 2**19), (0x0123456789ABCDEF, 7, -2**34 - 2**19), (42, 1000, 2**62))
PMTS, TICKS = 32, 2**20
LEVEL, SIGMA, TOP = 29490 * 65536 + 12345, round(1.3 * 65536), 2**15 - 1
PINNED = dict(noise="78eda033af5b8af391a37f123f6f8a6f7839699d545380badadb212e4ec93af2", adc="bc06196de4165f464432705076eec7e39dd781fb03767a3a04280f647d5714fe",
              rare="7aa30cec8b7eac25ae6a277ced8f07ed4ce7217586c9dfac95cd1706364b8c0b")  # files depend on these bits: never change them


def call(f, *args):
    return f(*(a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else ctypes.c_uint64(a % 2**64) for a in args))


def build(flags):
    out = pathlib.Path(tempfile.mkdtemp()) / "noise.so"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags.split(), "-shared", "-fPIC", f"-I{HEADER.parent}", "-x", "c++", str(SOURCE), "-o", str(out)], check=True)
    return ctypes.CDLL(str(out))


def fill(lib, seed, event, pmt, first, n, how="fill"):
    x = np.empty(n, np.int32)
    call(getattr(lib, f"cpu_{how}"), seed, event, pmt, first, n, x)
    return x


def digest(parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def table():
    """|x| = sqrt(2) erfcinv(p) on each eighth of p in [2^-(o + 1), 2^-o), as a cubic in s = 0 (largest p) .. 1 through its values at 0, 1/4, 3/4, 1."""
    import mpmath as mp
    mp.mp.dps = 40
    root = lambda p: mp.findroot(lambda x: mp.log(mp.erfc(x / mp.sqrt(2)) / p), mp.sqrt(2 * mp.log(1 / p)) * 0.9 if p < 0.5 else (1 - p) * 1.2533)
    rows = []
    for o in range(46):
        for k in range(8):
            h = mp.mpf(2) ** -(o + 4)
            f = lambda s: mp.mpf(0) if o == k - 7 == 0 and s == 0 else root(h * (9 + k - s))
            s, powers = [mp.mpf(i) / 4 for i in (0, 1, 3, 4)], range(4)
            if (o, k) == (0, 7):  # odd around x = 0; the plain fit has a square term just below 0
                s, powers = s[2:], (1, 3)
            c = mp.lu_solve(mp.matrix([[x**j for j in powers] for x in s]), mp.matrix([f(x) for x in s]))
            row = [0] * 4
            for j, v in zip(powers, c):
                row[j] = int(mp.nint(v * 2**29))
            assert all(0 <= v < 2**32 for v in row), (o, k, row)
            rows.append(row)
    return rows


def known_answers(lib):
    """Random123's tests/kat_vectors, philox4x32 10."""
    for counter, key, answer in (("00000000 00000000 00000000 00000000", "00000000 00000000", "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
                                 ("ffffffff ffffffff ffffffff ffffffff", "ffffffff ffffffff", "408f276d 41c83b0e a20bc7c6 6d5451fd"),
                                 ("243f6a88 85a308d3 13198a2e 03707344", "a4093822 299f31d0", "d16cfe09 94fdcceb 5001e420 24126ea1")):
        c, k = (np.array([int(w, 16) for w in x.split()], np.uint32) for x in (counter, key))
        call(lib.cpu_philox, c, int(k[0]) | int(k[1]) << 32)
        assert " ".join(f"{w:08x}" for w in c) == answer


def same_bits(lib):
    """Pinned bits; every way to ask for a sample gives the same one, wherever the range starts."""
    with ThreadPoolExecutor(THREADS) as pool:
        x = list(pool.map(lambda a: fill(lib, *a), [(seed, event, pmt, first, TICKS) for seed, event, first in CASES for pmt in range(PMTS)]))
        adc = list(pool.map(lambda v: to_adc(lib, np.full(len(v), LEVEL), v, SIGMA, TOP), x))
    rare = np.empty(2**24, np.int32)
    call(lib.cpu_rare, len(rare), rare)
    found = dict(noise=digest(x), adc=digest(adc), rare=digest([rare]))
    rng = np.random.default_rng(0)
    for seed, event, first in CASES:
        whole = fill(lib, seed, event, 3, first, TICKS)
        assert (whole == fill(lib, seed, event, 3, first, TICKS, "single")).all() and (whole == fill(lib, seed, event, 3, first, TICKS, "blocks")).all()
        for a, n in zip(rng.integers(0, TICKS - 2000, 200), rng.integers(1, 2000, 200)):
            assert (fill(lib, seed, event, 3, first + int(a), int(n)) == whole[a:a + n]).all()
    return found


def to_adc(lib, level, x, sigma, top):
    adc = np.empty(len(x), np.uint16)
    call(lib.cpu_digitize, level, x, sigma, top, len(x), adc)
    return adc


def rounding(lib):
    rng = np.random.default_rng(1)
    level = np.concatenate([rng.integers(-2**20, 2**31 + 2**20, 10**6), np.arange(-2**17, 2**17) * 2**15, [-2**62, 2**62 - 1]])  # with all halves near 0
    zero = np.zeros(len(level), np.int32)
    assert (to_adc(lib, level, zero, 0, TOP) == np.rint(level / 65536).clip(0, TOP)).all()
    x = fill(lib, 5, 0, 0, 0, 10**5)
    for sigma in (1, SIGMA, 2**32 - 1):
        exact = [y // 65536 + (y % 65536 > 32768 or y % 65536 == 32768 and y // 65536 % 2)
                 for y in (a + (sigma * b + 2**23 >> 24) for a, b in zip(level.tolist(), x.tolist()))]
        assert (to_adc(lib, level[:len(x)], x, sigma, TOP) == np.clip(exact, 0, TOP)).all()


def distribution(lib):
    """Exact: all 2^31 equally probable sizes of the body and of the tail, no random numbers."""
    from scipy.special import erfc
    step, cuts = 2**22, (1, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7)

    def part(job):
        octave, start = job
        x = np.empty(step, np.int32)
        call(lib.cpu_sizes, start, step, octave, x)
        low = 2**17 if octave == 0 and start == 0 else 0  # there the tail takes over
        y, x = x[low:], x[low:] * UNIT
        weight, n = 2.0 ** -(31 + octave), np.arange(start + low, start + step + 1)
        p = erfc(x / 2**0.5)
        error = max(np.abs(p - n[:-1] * weight).max(), np.abs(p - n[1:] * weight).max()) / 2
        return y[0], y[-1], (np.diff(y) <= 0).all(), error, *(weight * (x**k).sum() for k in (2, 4)), [weight * np.searchsorted(-x, -c, "right") for c in cuts]

    jobs = [(octave, start) for octave in (14, 0) for start in range(0, 2**31, step)]
    with ThreadPoolExecutor(THREADS) as pool:
        first, last, falling, error, m2, m4, above = zip(*pool.map(part, jobs))
    assert all(falling) and all(b <= a for a, b in zip(last, first[1:]))  # so a value's rank is its u
    m2, m4, above = sum(m2), sum(m4), np.sum(above, 0)
    print(f"exact distribution: mean 0 by symmetry, variance - 1 = {m2 - 1:.1e}, kurtosis - 3 = {m4 / m2**2 - 3:.1e}, largest CDF error {max(error):.1e}, largest value {first[0] * UNIT:.3f}")
    for c, p in zip(cuts, above):
        q = erfc(c / 2**0.5)
        print(f"  P(|x| >= {c}) = {p:.6e}, Gaussian {q:.6e}, ratio - 1 = {p / q - 1:+.1e}")
        assert abs(p / q - 1) < (1e-5 if c <= 6 else 1e-3)
    assert abs(m2 - 1) < 1e-6 and abs(m4 / m2**2 - 3) < 1e-5 and max(error) < 1e-6


def independence(lib):
    """2^28 samples: correlations of x and of x^2 with other samples, in units of their error; the spectrum; the number of large values."""
    from scipy import stats
    n, step = 2**28, 2**20
    base = dict(seed=11, event=5, pmt=8, first=0)
    others = {f"tick + {k}": dict(first=k) for k in (1, 2, 3, 4, 5, 8, 256, 2**34)} | {
        "PMT + 1": dict(pmt=9), "PMT + 8": dict(pmt=16), "event + 1": dict(event=6), "event and PMT swapped": dict(event=8, pmt=5),
        "seed + 1": dict(seed=12), "seed + 2^32": dict(seed=11 + 2**32)}
    edges = np.array([0, .25, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 9])

    def part(start):
        def get(seed, event, pmt, first):
            return fill(lib, seed, event, pmt, first + start, step) * UNIT
        x = get(**base)
        x2, z = x * x - 1, []
        for change in others.values():
            y = get(**base | change)
            z.append((x @ y, x2 @ (y * y - 1) / 2))
        return np.array(z), (np.abs(np.fft.rfft(x.reshape(-1, 4096)))**2).sum(0)[1:-1], np.histogram(np.abs(x), edges)[0], x.sum()

    with ThreadPoolExecutor(THREADS) as pool:
        z, power, seen, total = (sum(v) for v in zip(*pool.map(part, range(0, n, step))))
    z = z / n**0.5
    for name, (a, b) in zip(others, z):
        print(f"  correlation with {name}: x {a:+.1f}, x^2 {b:+.1f} sigma")
    chi2 = ((power / n - 1)**2).sum() * (n / 4096)
    p_flat = stats.chi2.sf(chi2, len(power))
    print(f"  spectrum: {len(power)} frequencies flat to {(power / n).std():.1e}, chi2 p = {p_flat:.2f}")
    expected = -np.diff(stats.norm.sf(edges)) * 2 * n
    p = stats.chisquare(seen, expected * n / expected.sum()).pvalue
    print(f"  sampled |x| from 3.5 on: seen {seen[-5:]} expected {expected[-5:].round(1)}; chi2 of all bins p = {p:.2f}; mean {total / n**0.5:+.1f} sigma")
    assert np.abs(z).max() < 4.5 and abs(total) < 4.5 * n**0.5 and min(p, p_flat) > 1e-4


def cpu():
    text = re.sub(r"//.*", "", HEADER.read_text())
    assert not re.search(r"\b(float|double)\b|\d\.\d", text)
    assert [int(v, 16) for v in re.findall(r"0x([0-9a-f]+)", text.split("TABLE[46 * 8][4] = {")[1].split("};")[0])] == sum(table(), [])
    print("the header has no floating point, and its table is the one that table() makes")
    libs = {flags: build(flags) for flags in BUILDS}
    good = True
    for flags, lib in libs.items():
        known_answers(lib), rounding(lib)
        found = same_bits(lib)
        good &= found == PINNED
        print(f"g++ {flags}: known answers, rounding, {len(CASES) * PMTS * TICKS / 1e6:.0f}M samples", "as pinned" if found == PINNED else found)
    distribution(libs[BUILDS[0]]), independence(libs[BUILDS[0]])
    n = 13 * 2**22
    x, adc, level = np.zeros(n, np.int32), np.zeros(n, np.uint16), np.full(n, LEVEL)
    for flags in ("-O3 -march=native", "-O3"):
        for how, args in (("fill", (1, 1, 1, 0, n, x)), ("blocks", (1, 1, 1, 0, n, x)), ("single", (1, 1, 1, 0, n, x)), ("digitize", (level, x, SIGMA, TOP, n, adc))):
            times = []
            for _ in range(5):
                t = time.perf_counter()
                call(getattr(libs[flags], f"cpu_{how}"), *args)
                times.append(time.perf_counter() - t)
            print(f"  one core, {flags}, {how}: {n / np.median(times) / 1e6:.0f}M samples/s")
    assert good


def gpu():
    import torch
    from goop_cuda import build as cuda
    lib = cuda.load(SOURCE, include=[HEADER.parent])
    call = lambda name, *args: getattr(lib, name)(*(cuda.ptr(a) if torch.is_tensor(a) else ctypes.c_uint64(a % 2**64) for a in args)) and sys.exit(f"{name}: CUDA error")
    n, found = PMTS * TICKS, []
    x, adc = torch.empty(n, dtype=torch.int32, device="cuda"), torch.empty(n, dtype=torch.uint16, device="cuda")
    for mode in (0, 1):
        parts = [], []
        for seed, event, first in CASES:
            call("gpu_fill", seed, event, first, TICKS, n, mode, x), call("gpu_adc", seed, event, first, TICKS, n, LEVEL, SIGMA, TOP, adc)
            parts[0].append(x.cpu().numpy()), parts[1].append(adc.cpu().numpy())
        call("gpu_fill", 0, 0, 0, TICKS, n, 3, x)
        found.append(dict(noise=digest(parts[0]), adc=digest(parts[1]), rare=digest([x[:2**24].cpu().numpy()])))
    print(torch.cuda.get_device_name(0), f"{len(CASES) * n / 1e6:.0f}M samples", "as pinned" if found == [PINNED] * 2 else found)
    pmts, ticks = 162, 320_000
    n = pmts * ticks
    x, adc = torch.empty(n, dtype=torch.int32, device="cuda"), torch.empty(n, dtype=torch.uint16, device="cuda")
    for name, run in {"noise_block": lambda: call("gpu_fill", 1, 1, 0, ticks, n, 0, x), "noise, one tick at a time": lambda: call("gpu_fill", 1, 1, 0, ticks, n, 1, x),
                      "Philox alone": lambda: call("gpu_fill", 1, 1, 0, ticks, n, 2, x), "noise_block + digitize": lambda: call("gpu_adc", 1, 1, 0, ticks, n, LEVEL, SIGMA, TOP, adc)}.items():
        times = []
        for _ in range(55):
            torch.cuda.synchronize()
            t = time.perf_counter()
            run()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        times = np.array(times[5:]) * 1e3
        print(f"  {name}: {n / 1e6:.1f}M samples in {np.median(times):.3f} ms (median of 50, {times.min():.3f} to {times.max():.3f})")
    assert found == [PINNED] * 2


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if what == "table":
        rows = table()
        for o in range(46):
            print("        " + " ".join("{" + ", ".join(f"0x{v:08x}" for v in row) + "}," for row in rows[8 * o:8 * o + 8]))
    else:
        dict(cpu=cpu, gpu=gpu)[what]()
        print("ok")
