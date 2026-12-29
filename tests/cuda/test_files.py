"""goop_cuda.files: every sample back bit for bit, the same noise in every view, damage and runs that broke off noticed, limits refused.
    python tests/cuda/test_files.py      needs no GPU"""
import collections
import hashlib
import multiprocessing
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import h5py
import numpy as np
from goop_cuda import files
from goop_cuda.files import ARGON39, DARK, Reader, Writer
from plain_noise import noise

TMP = tempfile.TemporaryDirectory(); os.environ["TMPDIR"] = TMP.name
TOP, path, rng = 32767, os.environ["TMPDIR"] + "/test.h5", np.random.default_rng(0)
print("CPU:", next(x for x in open("/proc/cpuinfo") if x.startswith("model name")).split(":")[1].strip())


def made(*groups, C=162, t0=None, pmt=None):
    """An event of the given samples; each group is a list of chunks."""
    chunks = [c for g in groups for c in g]
    n = len(chunks)
    return dict(labels=np.arange(len(groups)), adc=np.concatenate([*chunks, []]).astype(np.uint16), offsets=np.cumsum([0, *map(len, chunks)]), t0_ns=np.array(rng.random(n) * 1e6 if t0 is None else t0, np.float32),
                pmt_id=rng.integers(0, C, n) if pmt is None else np.array(pmt, np.int64), chunks=np.cumsum([0, *map(len, groups)]), pe_counts=rng.integers(0, 99, (len(groups), C)))


def equal(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes() for k in a)


def refused(f, *errors):
    try: f()
    except (errors or ValueError) as e: return True
    return False


def group(e, g):
    a, b = e["chunks"][g:g + 2]
    o = e["offsets"][a:b + 1]
    return dict(labels=e["labels"][g:g + 1], adc=e["adc"][o[0]:o[-1]], offsets=o - o[0], t0_ns=e["t0_ns"][a:b], pmt_id=e["pmt_id"][a:b], chunks=np.array([0, b - a]), pe_counts=e["pe_counts"][g:g + 1])


def round_trip():
    """Made-up events in both orders, because the coder's tables come from the first event."""
    N = 1 << 18
    t, hits = np.arange(N), np.zeros(N)
    np.add.at(hits, rng.integers(0, N, N // 50), 1)
    ring = np.exp(-np.arange(4000) / 60) * np.cos(np.arange(4000) / 25) * -30  # a pulse that is no sum of three exponentials
    wave = 29490 + np.fft.irfft(np.fft.rfft(hits, 2 * N) * np.fft.rfft(ring, 2 * N))[:N]
    cases = {
        "nothing": made(), "empty groups": made([], [], []), "only empty chunks": made([[], []]), "empty chunks": made([[], [1], []], [], [[2, 3]]), "one sample": made([[0]]),
        "tiny chunks": made(*[[rng.integers(0, 65536, k % 40) for k in range(200)] for _ in range(5)]), "constant 0": made([np.zeros(N)]), "constant 65535": made([np.full(N, 65535)]),
        "0 and 65535": made([rng.integers(0, 2, N) * 65535]), "uniform": made([rng.integers(0, 65536, N)]), "ringing pulse": made([np.rint(wave)]), "noise of 1 ADC": made([np.rint(29490 + rng.normal(0, 1, N))]),
        "noise of 5 ADC": made([np.rint(29490 + rng.normal(0, 5, N))]), "ringing pulse, noise of 1 ADC": made([np.rint(wave + rng.normal(0, 1, N))]), "sine": made([np.rint(3e4 + 2e4 * np.sin(t / 300))]),
        "12 bits, other pedestal": made([np.rint((wave - 29490) / 10 + 200)]), "times at 1 s": made([[1, 2], [3]], t0=[1e9, 1e9 + 64])}
    options = {}, dict(pulse=dict(tau=None)), dict(pulse=dict(files.PULSE, noise=5.0)), dict(pulse=dict(tau=(2.0, 5.0, 100.0), peak=-3.0, jitter=0.4), pedestal=100.5, n_bits=12), dict(pulse=dict(tau=(0.5, 30.0, 5000.0), peak=80.0, jitter=0.0))
    for order in cases, dict(reversed(cases.items())):
        for option in options:
            with Writer(path, 162, seed=1, key=1, **option) as f: [f.write(i, **e) for i, e in enumerate(order.values())]
            with Reader(path) as f:
                assert len(f) == len(order)
                for i, (name, e) in enumerate(order.items()):
                    assert equal(f.read(i), e), name
                    assert all(equal(f.read(i, g), group(e, g)) for g in range(len(e["labels"]))), name
    print(f"{len(cases)} made-up events in 2 orders and {len(options)} sets of coder constants: whole and by group bit for bit")


def vectors():
    """The examples of goop_cuda/docs/FILES.md: the seed of an event's noise, and rows of PMT, tick, x, n."""
    text = (ROOT / "goop_cuda/docs/FILES.md").read_text()
    seed, rows = int(re.search(r"noise_seed = (\d+)", text)[1]), [[int(x) for x in r] for r in re.findall(r"^\| (\d+) \| (-?\d+) \| (-?\d+) \| (-?\d+) \|$", text, re.M)]
    with Writer(path, 3, seed=9, key=1) as f: f.write(17, [3, 8], np.empty(0, np.uint16), np.zeros(1, np.int64), np.empty(0, np.float32), np.empty(0, np.int64), np.zeros(3, np.int64), np.array([[2, 0, 1], [0, 5, 0]]))
    with Reader(path) as f:
        assert int(f.file["event_000"].attrs["noise_seed"]) == seed and len(rows) == 6
        table = np.array([int(x, 16) for x in re.findall(r"0x\w{8}", (ROOT / "goop_cuda/csrc/noise.h").read_text().split("TABLE[46 * 8][4] = {")[1].split("};")[0])], "<u4")
        assert len(table) == 1472 and hashlib.sha256(table.tobytes()).hexdigest() in text
        for pmt, tick, x, n in rows: assert noise(seed, 17, pmt, tick) == x and f.view(0, window=(tick, tick + 1))["adc"][pmt] == 29490 + n
    print(f"goop_cuda/docs/FILES.md: its noise_seed, {len(rows)} samples of noise and the table's hash")


def limits():
    ok = made([[29490, 29480], [5]], [[29489, 29488, 29487]], t0=[5, 9, 6], pmt=[3, 4, 3])
    with Writer(path, 162, seed=1, key=1, noise=0) as f:
        for event in -1, 2**32, 1.5, "4", np.nan: assert refused(lambda: f.write(event, **ok), ValueError, TypeError), event
        for bad in dict(pmt_id=np.array([3, 162, 3])), dict(pmt_id=np.array([-1, 4, 3])), dict(labels=np.array([4, 4])), dict(labels=np.array([4])), dict(pe_counts=ok["pe_counts"][:, 1:]), dict(t0_ns=ok["t0_ns"][1:]), \
                dict(adc=ok["adc"].astype(np.int32)), dict(offsets=ok["offsets"] + 1), dict(chunks=np.array([0, 3, 2])), \
                dict(labels=np.array([0.0, 1.0])), dict(labels=np.array([0, 255], np.uint8)), dict(labels=np.array([0, DARK])), dict(chunks=ok["chunks"].astype(np.uint64)), dict(pmt_id=ok["pmt_id"] + 0.5), \
                dict(pe_counts=ok["pe_counts"] + 0.25), dict(t0_ns=np.float32([np.nan, 9, 6])), dict(t0_ns=np.float32([5, np.inf, 6])): assert refused(lambda: f.write(0, **ok | bad)), bad
        f.write(2**32 - 1, **ok)
        assert refused(lambda: f.write(np.uint32(2**32 - 1), **ok))
        last = 2**24 - 1
        for i, t in enumerate(([last, 9, 6], [-last, 9, 6], [last + 1, 9, 6], [-last - 1, 9, 6], [5.5, 9, 6])): f.write(i, **ok | dict(t0_ns=np.array(t, np.float32)))
    with Reader(path) as f:
        v = f.view(0)
        assert v["adc"].tolist() == [29490, 29479, 29488, 29487, 5] and v["offsets"].tolist() == [0, 4, 5] and v["t0_ns"].tolist() == [5, 9] and v["pmt_id"].tolist() == [3, 4]
        assert v["adc"].dtype == np.uint16 and v["t0_ns"].dtype == np.float32
        assert f.view(0, window=(4, 8))["adc"].reshape(162, 4)[3].tolist() == [29490, 29490, 29479, 29488]
        noisy = [f.view(i, 0, noise=3.7) for i in range(3)]
        assert noisy[1]["t0_ns"].tolist() == [last, 9] and (f.view(1, window=(last, last + 50), noise=3.7)["adc"].reshape(162, 50)[3, :2] == noisy[1]["adc"][:2]).all()
        for i in 3, 4, 5: assert refused(lambda: f.view(i)) and len(f.read(i)["adc"]) == 6
        for noise in -1, 2**15, np.nan: assert refused(lambda: f.view(0, noise=noise))
        assert refused(lambda: f.view(0, 17), KeyError) and refused(lambda: f.view(0, window=(3, 2))) and refused(lambda: f.view(0, window=(2**24, 2**24 + 1)))
    for bad in dict(n_channels=2**30 + 1), dict(noise=-1), dict(dark_rate=-1.0), dict(dark_rate=np.nan), dict(seed=1.5), dict(seed=None), dict(seed=2**32), dict(key=1.5), dict(key=2**32), dict(tick_ns=2.0), dict(n_events=3), dict(noise_level=4), dict(cherenkov=True), dict(argon39=True):
        assert refused(lambda: Writer(path, **dict(n_channels=5, seed=1, key=1) | bad), ValueError, TypeError), bad
    with Writer(path, 162, seed=1, key=2, dark_rate=2000.0, dataset_name="x") as f:
        assert refused(lambda: f.write(0, **ok))  # no dark counts, although the file says so
        f.write(0, **ok | dict(labels=np.array([0, DARK])))
    with Reader(path) as f: assert [f.config[k] for k in ("seed", "simulator_key", "dark_rate_hz", "n_events", "dataset_name")] == [1, 2, 2000.0, 1, "x"]
    three, seeds = made([[29490, 29480]], [[29488, 29487]], [[29400]], t0=[5, 6, 7], pmt=[3, 3, 3]) | dict(labels=np.array([4, ARGON39, DARK])), []
    with Writer(path, 162, seed=1, key=1, dark_rate=2000.0, physical=True, argon39=True, quenching=True) as f:
        for labels in [4, 5, DARK], [4, ARGON39, 5], [4, 5, 6]: assert refused(lambda: f.write(0, **three | dict(labels=np.array(labels)))), labels
        f.write(0, **three)
    with Reader(path) as f:
        assert [f.config[k] for k in ("physical", "cherenkov", "argon39", "quenching")] == [True, False, True, True] and equal(f.read(0), three)
        for what, labels in (dict(labels=4), [4, ARGON39, DARK]), (dict(labels=4, argon39=False), [4, DARK]), (dict(dark=False), [4, ARGON39]), (dict(labels=ARGON39, dark=False), [ARGON39]), (dict(dark=False, argon39=False), [4]):
            assert f.read(0, **what)["labels"].tolist() == labels, what
        assert f.view(0, noise=0)["adc"].tolist() == [29490, 29478, 29397] and f.view(0, noise=0, argon39=False)["adc"].tolist() == [29490, 29480, 29400] and f.view(0, 4, dark=False, argon39=False, noise=0)["adc"].tolist() == [29490, 29480]
        seeds.append(int(f.file["event_000"].attrs["noise_seed"]))
    with Writer(path, 162, seed=1, key=1) as f: f.write(0, **group(three, 0))
    with Reader(path) as f: seeds.append(int(f.file["event_000"].attrs["noise_seed"])); assert not f.config["quenching"]
    assert seeds[0] == seeds[1]  # neither background changes the noise
    with Writer(path, 162, seed=1, key=1, pedestal=100.5) as f: f.write(0, **ok)
    with Reader(path) as f: assert refused(lambda: f.view(0)) and len(f.view(0, 1)["adc"]) == 3
    print("argon-39 beside the dark counts: read and left out by name, no change of the noise\nlimits and wrong types refused; 2^24 - 1 ns works, 2^24 ns is stored and read but gives no view")


ENDS = {  # how a run ends after two events -> what is left: no file but the .part, or a whole file
    "exception in with": ("with W() as f:\n two(f); raise RuntimeError", False), "exit in with": ("with W() as f:\n two(f); sys.exit(0)", False), "Ctrl-C in with": ("with W() as f:\n two(f); os.kill(os.getpid(), 2); time.sleep(5)", False),
    "exception": ("f = W(); two(f); raise RuntimeError", False), "exit": ("f = W(); two(f); sys.exit(0)", False), "SIGTERM": ("with W() as f:\n two(f); os.kill(os.getpid(), 15); time.sleep(5)", None), "killed": ("f = W(); two(f); os._exit(0)", None),
    "exception in the writing thread": ("with W() as f, ThreadPoolExecutor(1) as t:\n two(f); t.submit(f.write, 1, **e).result()", False), "with": ("with W() as f: two(f)", True), "close": ("f = W(); two(f); f.close(); f.close()", True)}


def ends():
    """Only a run that ended well gives PATH; else what was there before stays, and PATH.part says that it is not whole."""
    e, p, part = made([[1, 2], [3]], [[4]]), pathlib.Path(os.environ["TMPDIR"], "run.h5"), pathlib.Path(os.environ["TMPDIR"], "run.h5.part")
    np.savez(p.with_name("e.npz"), **e)
    start = f"import os, sys, time\nsys.path.insert(0, {str(ROOT)!r})\nimport numpy as np\nfrom concurrent.futures import ThreadPoolExecutor\nfrom goop_cuda.files import Writer\n" \
            f"e = dict(np.load({str(p.with_name('e.npz'))!r}))\nW = lambda: Writer({str(p)!r}, 162, seed=1, key=1)\ndef two(f): f.write(1, **e), f.write(2, **e)\n"
    for name, (code, whole) in ENDS.items():
        for old in None, b"an older file":
            p.unlink(missing_ok=True), part.unlink(missing_ok=True)
            if old: p.write_bytes(old)
            done = subprocess.run([sys.executable, "-c", start + code], capture_output=True, text=True)
            if whole:
                assert not part.exists() and done.returncode == 0, (name, done.stderr)
                with Reader(p) as f: assert len(f) == 2 and equal(f.read(1), e)
                continue
            assert (p.read_bytes() if p.exists() else None) == old and refused(lambda: Reader(part), ValueError, OSError), name
            if whole is None: assert refused(lambda: Reader(part, partial=True), OSError), name  # HDF5's own mark of a file that nobody closed
            else:
                with Reader(part, partial=True) as f: assert len(f) == 2 and equal(f.read(1), e), name
    with h5py.File(p, "r+") as f: del f["event_001"]
    assert refused(lambda: Reader(p))
    print(f"{len(ENDS)} ways to end a run, with and without an older file: only a clean one gives the file; an event deleted from the end is noticed")


def child(f):
    """-> how a process of its own that calls f ends: 0, 1 after an exception, minus the signal that killed it."""
    p = multiprocessing.get_context("fork").Process(target=f)
    p.start(), p.join()
    return p.exitcode


def claims():
    """One writer at a time: a second one leaves the first one's file as it is; a writer that was killed is in nobody's way."""
    e, p = made([[1, 2], [3]], [[4]]), pathlib.Path(os.environ["TMPDIR"], "claim.h5")
    begin = lambda: Writer(p, 162, seed=1, key=1)
    with begin() as f:
        f.write(1, **e)
        assert child(lambda: refused(begin, BlockingIOError) or os._exit(3)) == 0 and refused(begin, BlockingIOError)
        f.write(2, **e)
    with Reader(p) as f: assert len(f) == 2 and equal(f.read(0), e) and equal(f.read(1), e)
    def dies(): f = begin(); f.write(3, **e); os.kill(os.getpid(), signal.SIGKILL)
    assert child(dies) == -signal.SIGKILL
    try:
        with begin() as f: f.write(4, **e); raise KeyError
    except KeyError: pass
    with begin() as f: f.write(5, **e)
    with Reader(p) as f: assert len(f) == 1 and f.file["event_000"].attrs["event"] == 5
    # another node can see a finished file under its old name, too, for a second
    whole, part = p.read_bytes(), pathlib.Path(f"{p}.part")
    os.link(p, part)
    threading.Timer(1, part.unlink).start()
    with begin(): assert p.read_bytes() == whole
    print("a second writer is refused and does no harm; after one that was killed or ended with an error the next one works")


def zeros():
    """Parts of the file that hold something else, with right checksums (a second writer of another version did that): an error, never the end of the process."""
    e, p, q = made([rng.integers(29000, 29490, 5000)], [[4]]), pathlib.Path(os.environ["TMPDIR"], "whole.h5"), pathlib.Path(os.environ["TMPDIR"], "damaged.h5")
    with Writer(p, 162, seed=1, key=1) as f: f.write(1, **e)
    whole, said = p.read_bytes(), collections.Counter()
    def look():
        try:
            with Reader(q, threads=1) as f: right = equal(f.read(0), e)
        except Exception: os._exit(10)
        os._exit(11 if right else 12)
    for name in "coder/filter", "coder/map", "coder/freq", "event_000":
        for k in range(120 if name == "coder/filter" else 3):
            q.write_bytes(whole)
            with h5py.File(q, "r+") as f:
                x = f[name][:]
                if k == 0: x[...] = 0
                elif k % 2: x[rng.random(x.shape) < (0.01 if k % 3 else 1)] = 0 if k % 5 else -1 % 2**(8 * x.itemsize - 1)
                else: x = np.frombuffer(rng.bytes(x.nbytes), x.dtype).reshape(x.shape) >> (rng.integers(0, 50) if x.dtype == np.int64 else 0)
                f[name][...] = x
            said[{10: "an error", 11: "right", 12: "WRONG"}.get(c := child(look), f"KILLED by {c}")] += 1
    print("constants and events that hold something else:", dict(said))
    assert not {*said} - {"an error", "right"} and said["an error"] > 50


if __name__ == "__main__":
    round_trip(), limits(), ends(), claims(), zeros(), vectors()
    print("ok")
