"""goop_cuda/files.py: every sample back through h5py and goop.io, the sums, the noise of docs/FILES.md, damage, runs that broke off, limits.
    python tests/cuda/test_files.py      needs no GPU"""
import hashlib
import multiprocessing
import os
import pathlib
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import h5py
import numpy as np
from events import holds
from goop.io import load_event_light
from goop_cuda import files
from goop_cuda.files import ARGON39, CHUNK, DARK, Writer, noise, view

TMP = tempfile.TemporaryDirectory()
path, rng = TMP.name + "/test.h5", np.random.default_rng(0)
PEDESTAL, TOP = 29490, 32767


def made(*groups, labels=None, C=162, t0=None, pmt=None):
    """Interactions with the given samples; each group is a list of stretches, `t0` and `pmt` have a list for each."""
    out = []
    for g, x in enumerate(groups):
        K = len(x)
        out.append(dict(label=g if labels is None else labels[g], adc=np.concatenate([*x, []]).astype(np.uint16), offsets=np.cumsum([0, *map(len, x)]), t0_ns=np.array(rng.integers(-5000, 10**6, K) if t0 is None else t0[g], np.float32),
                        pmt_id=rng.integers(0, C, K) if pmt is None else np.array(pmt[g]), pe_counts=rng.integers(0, 99, C)))
    return out


def refused(f, *errors):
    try: f()
    except (errors or ValueError) as e: return e
    return False


def round_trip():
    N = 1 << 18
    cases = {
        "no interaction": made(), "interactions without light": made([], [], []), "only empty stretches": made([[], []]), "empty stretches": made([[], [1], []], [], [[2, 3]]), "one sample": made([[0]]),
        "tiny stretches": made(*[[rng.integers(0, 65536, k % 40) for k in range(200)] for _ in range(5)]), "constant 0": made([np.zeros(N)]), "constant 65535": made([np.full(N, 65535)]),
        "random": made([rng.integers(0, 65536, N)], [rng.integers(29000, 29490, N)]), "dark counts and argon-39": made([[1, 2]], [[3]], [[4]], labels=[5, ARGON39, DARK]),
        "around a chunk": made(*[[rng.integers(29480, 29500, CHUNK * n + more)] for n in (1, 2) for more in (-1, 0, 1)])}
    for name, e in cases.items():
        background = {x["label"] for x in e} & {DARK, ARGON39}
        with Writer(path, 162, seed=1, key=1, dark_rate=2000.0 * (DARK in background), physical=True, argon39=ARGON39 in background) as f:
            f.write(7, e), f.write(2**32 - 1, iter(e))
        with h5py.File(path) as f:
            assert f["config"].attrs["n_events"] == 2 and all(holds(f, i, e) and f[f"event_{i:03d}"].attrs["event"] == event for i, event in enumerate((7, 2**32 - 1))), name
            for x, w in zip(sorted(e, key=lambda x: x["label"]), load_event_light(f, "event_001"), strict=True):  # GOOP's reader
                assert (w.attrs["label"], w.attrs["pedestal"], w.n_channels, w.tick_ns) == (x["label"], PEDESTAL, 162, 1.0) and np.array_equal(w.attrs["pe_counts"], x["pe_counts"]), name
                assert all(np.array_equal(getattr(w, k), x[k]) for k in ("adc", "offsets", "t0_ns", "pmt_id")), name
            for x in e:
                d = f[f"event_000/label_{x['label']}/adc"]
                assert not len(d) or (d.compression, d.shuffle, d.dtype) == ("gzip", True, np.uint16), name
    print(f"{len(cases)} made-up events: bit for bit back through h5py and through goop.io, compressed with HDF5's own filters")


def tick_by_tick(e, labels):
    """-> {(PMT, tick): signal} of the ticks that have samples."""
    light = {}
    for x in e:
        for a, b, t, p in zip(x["offsets"], x["offsets"][1:], x["t0_ns"].astype(int), x["pmt_id"]):
            for k in range(a, b) if labels is None or x["label"] in labels else ():
                light[p, t + k - a] = light.get((p, t + k - a), 0) + int(x["adc"][k]) - PEDESTAL
    return light


def sums():
    """Stretches that overlap, touch, contain each other, saturate."""
    n = high = 0
    for trial in range(60):
        sizes = [rng.integers(0, 60, rng.integers(0, 9)) for _ in range(rng.integers(0, 5))]
        e = made(*[[rng.integers(PEDESTAL - (40 if trial % 3 else 20_000), PEDESTAL + (5 if trial % 3 else 5000), k) for k in s] for s in sizes], C=3, t0=[rng.integers(-60, 200, len(s)) for s in sizes], pmt=[rng.integers(0, 3, len(s)) for s in sizes])
        with Writer(path, 3, seed=1, key=2, noise_adc=50.0) as f: f.write(trial, e)
        with h5py.File(path) as f:
            for labels in None, [], [x["label"] for x in e[1:]]:
                light = tick_by_tick(e, labels)
                for window in None, (0, 100), (-70, 300), (50, 51), (7, 7):
                    quiet, loud = (view(f, 0, labels, noise_adc=sigma, window=window) for sigma in (0, None))
                    assert (quiet["adc"].dtype, quiet["t0_ns"].dtype, quiet["pmt_id"].dtype) == (np.uint16, np.float32, np.int32)
                    at = [(p, int(t) + k) for p, t, a, b in zip(quiet["pmt_id"], quiet["t0_ns"], quiet["offsets"], quiet["offsets"][1:]) for k in range(b - a)]
                    assert at == (sorted(light) if window is None else [(p, t) for p in range(3) for t in range(*window)])  # each tick once
                    assert quiet["adc"].tolist() == [min(max(PEDESTAL + light.get(x, 0), 0), TOP) for x in at]
                    assert loud["adc"].tolist() == [min(max(PEDESTAL + light.get((p, t), 0) + int(noise(2, trial, p, t, 1, 50.0)[0]), 0), TOP) for p, t in at]
                    n += len(at); high += (quiet["adc"] == TOP).sum()
    assert high
    print(f"sums of labels, with and without noise, in windows and without: {n:,d} ticks as added one by one, {high} of them at the ADC's upper limit")


def philox(counter, key):
    """Philox4x64-10 in Python's integers (Salmon et al., SC11)."""
    for _ in range(10):
        p, q = 0xD2E7470EE14C6C93 * counter[0], 0xCA5A826395121157 * counter[2]
        counter = [q >> 64 ^ counter[1] ^ key[0], q % 2**64, p >> 64 ^ counter[3] ^ key[1], p % 2**64]
        key = [(key[0] + 0x9E3779B97F4A7C15) % 2**64, (key[1] + 0xBB67AE8584CAA73B) % 2**64]
    return counter


def plain_noise(key, event, pmt, tick, sigma):
    """One tick by docs/FILES.md, with another formula for the Gaussian."""
    block, i = divmod(tick + 2**32, 8)
    u = philox([block + 1, pmt, 0, 0], [event * 2**32 + key, 3])[i // 2] >> 32 * (i % 2) & 0xFFFFFFFF
    return round(sigma * statistics.NormalDist().inv_cdf((u + 0.5) / 2**32))


def noises():
    rows = [[int(x) for x in r] for r in re.findall(r"^\| (\d+) \| (\d+) \| (\d+) \| (-?\d+) \| (-?\d+) \|$", (ROOT / "goop_cuda/docs/FILES.md").read_text(), re.M)]
    assert len(rows) == 6 and all(noise(*r[:4], 1, 3.7)[0] == r[4] == plain_noise(*r[:4], 3.7) for r in rows)
    for sigma in 0.01, 0.3, 3.7, 40.0, 5000.0:
        for _ in range(20):
            who = [int(rng.integers(0, high)) for high in (2**32, 2**32, 2**30)]
            first, n = int(rng.integers(-2**24, 2**24)), int(rng.integers(1, 100))
            assert noise(*who, first, n, sigma).tolist() == [plain_noise(*who, first + k, sigma) for k in range(n)]
    assert noise(1, 0, 135, 11552249, 1, 20.0)[0] == plain_noise(1, 0, 135, 11552249, 20.0) == -127  # the smallest random number, 0
    whole = noise(5, 6, 7, -5000, 2**20, 3.7)
    for a, n in zip(rng.integers(0, 2**20 - 3000, 300).tolist(), rng.integers(0, 3000, 300).tolist()): assert (noise(5, 6, 7, a - 5000, n, 3.7) == whole[a:a + n]).all()
    found = hashlib.sha256(whole.astype("<i2").tobytes()).hexdigest()
    assert found == "90238fea1329d61dd28260f67c91300831a66f72730995905f35ad4ab76807db", found  # files depend on these numbers: never change them
    print(f"noise: the {len(rows)} examples of docs/FILES.md, 100 pieces against its definition in Python's integers, any part like the whole")

    n, values = 2**26, np.arange(-24, 25)
    x = noise(1, 2, 3, 0, n, 3.7)
    law = statistics.NormalDist(0, 3.7)
    expected = n * np.array([law.cdf(k + 0.5) - law.cdf(k - 0.5) for k in values]); seen = np.bincount(x + 24, minlength=49)
    common = expected > 20
    chi2 = ((seen - expected)[common]**2 / expected[common]).sum() / common.sum()
    print(f"  {n:,d} ticks: standard deviation {x.std():.4f} (with the rounding {(3.7**2 + 1 / 12)**0.5:.4f}), chi^2 per value {chi2:.2f}; beyond 5 sigma {seen[abs(values) >= 19].sum()}, expected {expected[abs(values) >= 19].sum():.1f}")
    assert chi2 < 2 and abs(seen[~common].sum() - expected[~common].sum()) < 5 * expected[~common].sum()**0.5
    others = {f"tick + {k}": (1, 2, 3, k) for k in (1, 2, 7, 8, 9, 64)} | {"PMT + 1": (1, 2, 4, 0), "event + 1": (1, 3, 3, 0), "key + 1": (2, 2, 3, 0), "key and event exchanged": (2, 1, 3, 0)}
    z = {what: float(x.astype(np.float32) @ noise(*who, n, 3.7).astype(np.float32)) / (3.7**2 + 1 / 12) / n**0.5 for what, who in others.items()}
    print("  correlations in standard errors:", ", ".join(f"{what} {v:+.1f}" for what, v in z.items()))
    assert max(map(abs, z.values())) < 4.5


def damage():
    """A bit of an array that has changed in the file is an error when it is read: zlib has a checksum in each chunk."""
    e, seen = made([rng.integers(29480, 29500, 2 * CHUNK), [1, 2]]), [0, 0]
    with Writer(path, 162, seed=1, key=1) as f: f.write(1, e)
    with h5py.File(path) as f: places = [(c.byte_offset, c.size) for d in f["event_000/label_0"].values() for c in map(d.id.get_chunk_info, range(d.id.get_num_chunks()))]
    assert len(places) == 3 + 4  # adc, then one for each of the others
    whole = pathlib.Path(path).read_bytes()
    for start, size in places * 40:
        broken = bytearray(whole); broken[start + rng.integers(size)] ^= 1 << int(rng.integers(8))
        pathlib.Path(path).write_bytes(broken)
        with h5py.File(path) as f:
            try: right = holds(f, 0, e)
            except OSError: seen[0] += 1; continue
        assert right; seen[1] += 1
    print(f"one bit changed in a stored array: {seen[0]} times an error, {seen[1]} times no effect, never other numbers")


def limits():
    ok = made([[29490, 29480], [5]], [[29489, 29488, 29487]], t0=[[5, 9], [6]], pmt=[[3, 4], [3]])
    one = lambda **change: [ok[0] | change, ok[1]]
    with Writer(path, 162, seed=1, key=1) as f:
        for event in -1, 2**32, 1.5, "4", np.nan: assert refused(lambda: f.write(event, ok), ValueError, TypeError), event
        for bad in dict(pmt_id=np.array([3, 162])), dict(pmt_id=np.array([-1, 4])), dict(pmt_id=np.array([3])), dict(pmt_id=np.array([3.5, 4])), dict(label=1), dict(label=0.5), dict(label=DARK), dict(label=ARGON39), dict(pe_counts=ok[0]["pe_counts"][1:]), \
                dict(pe_counts=ok[0]["pe_counts"] + 0.25), dict(t0_ns=np.float32([5])), dict(t0_ns=np.float32([np.nan, 9])), dict(t0_ns=np.float32([5, np.inf])), dict(adc=ok[0]["adc"].astype(np.int32)), dict(adc=ok[0]["adc"][:2]), \
                dict(offsets=np.array([1, 2, 3])), dict(offsets=np.array([0, 4, 3])), dict(offsets=np.array([0, 3])): assert refused(lambda: f.write(0, one(**bad)), ValueError, TypeError), bad
        f.write(0, ok)
        assert refused(lambda: f.write(np.uint32(0), ok))
        last = 2**24 - 1
        for i, t in enumerate((last, -last, last + 1, -last - 1, 5.5)): f.write(i + 1, one(t0_ns=np.float32([t, 9])))
    with h5py.File(path) as f:
        assert holds(f, 0, ok) and len(f) == 7
        assert view(f, 1)["t0_ns"].tolist() == [6, last, 9] and view(f, 2, window=(-last, -last + 50))["adc"][150:152].tolist() == view(f, 2)["adc"][:2].tolist()
        assert all(refused(lambda: view(f, i)) for i in (3, 4, 5))
        assert all(refused(lambda: view(f, 0, noise_adc=x)) for x in (-1, 5001, np.nan)) and refused(lambda: view(f, 0, [17]), KeyError) and all(refused(lambda: view(f, 0, window=x)) for x in ((3, 2), (2**24, 2**24 + 1), (-2**24, 0)))
    for bad in dict(noise_adc=-1), dict(noise_adc=np.nan), dict(dark_rate=-1.0), dict(dark_rate=np.nan), dict(seed=1.5), dict(seed=None), dict(seed=2**32), dict(key=1.5), dict(key=2**32), dict(tick_ns=2.0), dict(n_events=3), dict(noise=0), dict(cherenkov=True), dict(argon39=True), dict(quenching=True):
        assert refused(lambda: Writer(path, **dict(n_channels=5, seed=1, key=1) | bad), ValueError, TypeError), bad
    background = made([[29490, 29480]], [[29488, 29487]], [[29400]], labels=[4, ARGON39, DARK], t0=[[5], [6], [7]], pmt=[[3]] * 3)
    with Writer(path, 162, seed=1, key=2, dark_rate=2000.0, physical=True, argon39=True, dataset_name="x") as f:
        for some in background[:1], background[:2], background[::2]: assert refused(lambda: f.write(0, some))  # the file says that there are both
        f.write(0, background)
    with h5py.File(path) as f:
        a = f["config"].attrs
        assert [a[k] for k in ("seed", "simulator_key", "dark_rate_hz", "noise_adc", "n_events", "dataset_name")] == [1, 2, 2000.0, 3.7, 1, "x"] and [bool(a[k]) for k in ("physical", "cherenkov", "argon39", "quenching")] == [True, False, True, False]
        assert view(f, 0, noise_adc=0)["adc"].tolist() == [29490, 29478, 29397] and view(f, 0, [4, DARK, 4], noise_adc=0)["adc"].tolist() == [29490, 29480, 29400]
    with Writer(path, 162, seed=1, key=1, pedestal=100.5) as f: f.write(0, ok)
    with h5py.File(path) as f: assert refused(lambda: view(f, 0)) and holds(f, 0, ok)
    kept = refused(lambda: Writer(path, 162, seed=1, key=1, source_file=ROOT), TypeError)  # HDF5 cannot store a Path; a notebook keeps the error, and with it the writer
    with Writer(path, 162, seed=1, key=1): assert kept
    print("limits and wrong types refused; 2^24 - 1 ns works, 2^24 ns is stored and read but gives no sum")


ENDS = {  # how a run ends after two events -> whether it leaves a whole file, or only the .part
    "exception in with": ("with W() as f:\n two(f); raise RuntimeError", False), "exit in with": ("with W() as f:\n two(f); sys.exit(0)", False), "Ctrl-C in with": ("with W() as f:\n two(f); os.kill(os.getpid(), 2); time.sleep(5)", False),
    "exception": ("f = W(); two(f); raise RuntimeError", False), "exit": ("f = W(); two(f); sys.exit(0)", False), "SIGTERM": ("with W() as f:\n two(f); os.kill(os.getpid(), 15); time.sleep(5)", False), "killed": ("f = W(); two(f); os._exit(0)", False),
    "exception in the writing thread": ("with W() as f, ThreadPoolExecutor(1) as t:\n two(f); t.submit(f.write, 1, e).result()", False), "with": ("with W() as f: two(f)", True), "close": ("f = W(); two(f); f.close(); f.close()", True)}


def ends():
    """Only a run that ended well gives PATH; else what was there before stays, and PATH.part does not say how many events it should have."""
    p, part = pathlib.Path(TMP.name, "run.h5"), pathlib.Path(TMP.name, "run.h5.part")
    e = [dict(label=5, adc=[1, 2, 3], offsets=[0, 2, 3], t0_ns=[5.0, 6.0], pmt_id=[0, 1], pe_counts=[4, 5, 6])]
    start = f"import os, sys, time\nsys.path.insert(0, {str(ROOT)!r})\nimport numpy as np\nfrom concurrent.futures import ThreadPoolExecutor\nfrom goop_cuda.files import Writer\n" \
            f"e = [{e[0]} | dict(adc=np.array({e[0]['adc']}, np.uint16))]\nW = lambda: Writer({str(p)!r}, 3, seed=1, key=1)\ndef two(f): f.write(1, e), f.write(2, e)\n"
    for name, (code, whole) in ENDS.items():
        for old in None, b"an older file":
            p.unlink(missing_ok=True), part.unlink(missing_ok=True)
            if old: p.write_bytes(old)
            done = subprocess.run([sys.executable, "-c", start + code], capture_output=True, text=True)
            if whole:
                assert not part.exists() and done.returncode == 0, (name, done.stderr)
                with h5py.File(p) as f: assert f["config"].attrs["n_events"] == 2 and holds(f, 1, e)
                continue
            assert (p.read_bytes() if p.exists() else None) == old and part.exists(), (name, done.stderr)
            try:
                with h5py.File(part) as f: assert "n_events" not in f["config"].attrs, name
            except OSError: pass  # nobody closed it
    print(f"{len(ENDS)} ways to end a run, with and without an older file: only a clean one gives the file")


def interrupted():
    """Ctrl-C in the middle of an event, then the run goes on: the file has whole events only."""
    e, compress = made(*[[[k] * 9] for k in range(5)]), files._compress
    def stops(samples, size):
        if samples[0] == 2: raise KeyboardInterrupt
        return compress(samples, size)
    f = Writer(path, 162, seed=1, key=1)
    f.write(1, e)
    files._compress = stops
    assert refused(lambda: f.write(2, e), KeyboardInterrupt)
    files._compress = compress
    f.write(3, e), f.close()
    with h5py.File(path) as f: assert [*f] == ["config", "event_000", "event_001"] and holds(f, 0, e) and holds(f, 1, e) and f["event_001"].attrs["event"] == 3
    print("an event that was interrupted is not in the file")


def full_disk():
    """A full disk, or a quota that is used up, can show only when the data goes to the disk: then the file does not get its name, and the next writer can begin."""
    e, p, sync = made([[1, 2]]), pathlib.Path(TMP.name, "full.h5"), os.fsync
    def fails(f):
        with h5py.File(f"{p}.part", locking=False) as g: assert os.path.samestat(os.fstat(f), os.stat(f"{p}.part")) and g["config"].attrs["n_events"] == 1 and holds(g, 0, e)  # HDF5 is done with it
        raise OSError("quota")
    os.fsync, f = fails, Writer(p, 162, seed=1, key=1)
    f.write(1, e)
    error, os.fsync = refused(f.close, OSError), sync
    assert str(error) == "quota" and not p.exists()
    with Writer(p, 162, seed=1, key=1) as f: f.write(1, e)
    with h5py.File(p) as f: assert holds(f, 0, e)
    print("an error while the data goes to the disk: no finished file, and the next writer works")


def child(f):
    """-> how a process of its own that calls f ends: 0, 1 after an exception, minus the signal that killed it."""
    p = multiprocessing.get_context("fork").Process(target=f)
    p.start(), p.join()
    return p.exitcode


def claims():
    """One writer at a time: a second one leaves the first one's file as it is; a writer that was killed is in nobody's way."""
    e, p = made([[1, 2], [3]], [[4]]), pathlib.Path(TMP.name, "claim.h5")
    begin = lambda: Writer(p, 162, seed=1, key=1)
    with begin() as f:
        f.write(1, e)
        assert child(lambda: refused(begin, BlockingIOError) or os._exit(3)) == 0 and refused(begin, BlockingIOError)
        f.write(2, e)
    with h5py.File(p) as f: assert f["config"].attrs["n_events"] == 2 and holds(f, 0, e) and holds(f, 1, e)
    def dies(): f = begin(); f.write(3, e); os.kill(os.getpid(), signal.SIGKILL)
    assert child(dies) == -signal.SIGKILL
    try:
        with begin() as f: f.write(4, e); raise KeyError
    except KeyError: pass
    with begin() as f: f.write(5, e)
    with h5py.File(p) as f: assert f["config"].attrs["n_events"] == 1 and f["event_000"].attrs["event"] == 5
    # another node can see a finished file under its old name, too, for a second
    whole, part = p.read_bytes(), pathlib.Path(f"{p}.part")
    os.link(p, part)
    threading.Timer(1, part.unlink).start()
    with begin(): assert p.read_bytes() == whole
    print("a second writer is refused and does no harm; after one that was killed or ended with an error the next one works")


if __name__ == "__main__":
    round_trip(), sums(), noises(), damage(), limits(), ends(), interrupted(), full_disk(), claims()
    print("ok")
