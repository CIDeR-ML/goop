"""goop_cuda/simulator.py against GOOP's own OpticalSimulator with the same detector, many seeds of one event each.
usage: test_simulator.py edges                                      empty and odd events, seeds, switches
       test_simulator.py goop wire|pixel EVENT SEEDS, goop late SEEDS     statistics of an event of events.py, and of a made-up one; `late` is the pixel detector with light up to 5 ms after the first
Every number is a deviation in standard deviations; a statistic passes below 4.5, and the versions made wrong on purpose must exceed it."""
import json
import pathlib
import shutil
import sys
import tempfile
import time
import types
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import h5py
import numpy as np
import torch
from scipy import stats
from events import event
from goop import OpticalSimulator
from goop.config import build_optical_config, load_run_config, resolve_digitization
from goop.sampler import chroma_sampler
from goop.waveform import SlicedWaveform
from goop_cuda import files, simulator, transport, waveform as W
from goop_cuda.simulator import Simulator
from scenes import SCENES, panels

LIMIT, FIELDS = 4.5, ("adc", "offsets", "t0_ns", "pmt_id", "pe_counts")
DELAYS = W.Delays()


def saved(readout, i):
    z = event(i)
    return [torch.as_tensor(z[k], device="cuda") for k in ("pos", "photons", "t", "label")]


def made_up(scene, late=0.0):
    """3 interactions, 3000 steps; a tenth of the steps, and all of the last interaction, up to `late` ns after the first."""
    g = torch.Generator("cuda").manual_seed(3)
    u = lambda *n: torch.rand(n, device="cuda", generator=g)
    label = torch.arange(3000, device="cuda") % 3
    at = torch.as_tensor(scene.pos, device="cuda")
    t = u(3000) * 20 + torch.where((u(3000) < 0.1) | (label == 2), late * u(5)[torch.randint(5, (3000,), device="cuda", generator=g)], 0.0)
    return [at[label * 20] + 100 * u(3000, 3) - 50, (u(3000) * 40_000).int(), t, label.int() * 5]


def goop(detector, wavelength):
    """GOOP's production simulator with this detector."""
    chroma_sampler.build_detector_from_config = lambda *a, **k: detector
    cfg = load_run_config(f"{ROOT}/production/configs/doraemon_wire.yml")  # the two configurations differ in the detector alone
    cfg["sampler"] |= dict(wavelength=wavelength, photons_per_batch=8_000_000)
    return OpticalSimulator(build_optical_config(cfg, gain=resolve_digitization(cfg)["gain"], n_labels=None))


class Sums:
    """What the seeds of one event add up to. Times count from the first step of the interaction."""
    fine = torch.cat([torch.arange(-20, 400, 0.05), torch.logspace(np.log10(400), 7.2, 2000)]).double().cuda()
    coarse = torch.cat([torch.tensor([-1e9]), torch.tensor([0., 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 200, 500, 1000, 2000, 4000]), torch.tensor([1e9])]).double().cuda()

    def __init__(self, begin, C):
        self.begin, self.C, self.rows, self.lengths = begin, C, [], []
        G = len(begin)
        self.line, self.time, self.table, self.when, self.charge = (torch.zeros(n, dtype=torch.float64, device="cuda") for n in (G * C, len(self.fine) + 1, C * len(self.coarse), G * len(self.coarse), 202))

    def add(self, t, charge, line, adc, length):
        t = t.double() - self.begin[line // self.C]
        count = lambda to, x: to.add_(torch.bincount(x, minlength=len(to)))
        count(self.line, line), count(self.time, torch.bucketize(t, self.fine))
        count(self.table, line % self.C * len(self.coarse) + torch.bucketize(t, self.coarse)), count(self.when, line // self.C * len(self.coarse) + torch.bucketize(t, self.coarse))
        count(self.charge, ((charge - 0.5) * 200).long().clamp(-1, 200) + 1)
        y = 29490 - adc.double()
        self.rows.append([len(length), len(adc), y.sum().item(), y.square().sum().sqrt().item(), (y * (y > 2)).sum().item() / len(t), *((y > l).sum().item() for l in (2, 25, 250))])
        self.lengths.append(length)


def against(a, b):
    """{what: (deviation in sigma, the relative or absolute difference that is one sigma)} of b from a."""
    def chi2(x, y):
        x, y = x.cpu().numpy(), y.cpu().numpy()
        k = x + y > 30
        c = np.sum((y[k] * np.sqrt(ra) - x[k] / np.sqrt(ra)) ** 2 / (x[k] + y[k]))
        return stats.norm.isf(max(stats.chi2.sf(c, k.sum()), 1e-300))
    out, ra = {}, len(a.rows) / len(b.rows)
    n, m = a.line.sum().item(), b.line.sum().item() * ra
    out["photoelectrons"] = (m - n) / (n + m * ra) ** 0.5, (n + m * ra) ** 0.5 / n
    out["per PMT and interaction"] = chi2(a.line, b.line), None
    out["per PMT and time"] = chi2(a.table, b.table), None
    out["per interaction and time"] = chi2(a.when, b.when), None
    ks = lambda x, y, size: stats.norm.isf(max(stats.kstwobign.sf(float((x - y).abs().max()) * size**0.5), 1e-300))
    N, M = a.time.sum().item(), b.time.sum().item()
    p, q = a.time / N, b.time / M
    out["arrival time (KS)"] = ks(p.cumsum(0), q.cumsum(0), N * M / (N + M)), None
    # the common shift that fits the first 400 ns best, bins of 1 ns
    p, q = (x[1:8401].view(-1, 20).sum(1) for x in (p, q))
    slope, mean = torch.zeros_like(p), (N * p + M * q) / (N + M)
    slope[1:-1] = (mean[:-2] - mean[2:]) / 2
    k = mean > 1e-5
    information = (slope[k] ** 2 / mean[k]).sum()
    sigma = ((1 / N + 1 / M) / information).sqrt().item()
    out["shift of the times, ns"] = ((slope * (q - p))[k] / mean[k]).sum().item() / information.item() / sigma, sigma
    out["charge"] = chi2(a.charge, b.charge * M / b.charge.sum()), None
    x = torch.arange(202, device="cuda").double()
    for s in (a, b): s.mean = (s.charge * x).sum() / s.charge.sum(); s.var = (s.charge * (x - s.mean) ** 2).sum() / s.charge.sum()
    out["width of the charge"] = ((b.var / a.var).sqrt() - 1).item() / (0.5 / N + 0.5 / M) ** 0.5, (0.5 / N + 0.5 / M) ** 0.5
    A, B = np.array(a.rows), np.array(b.rows)
    error = np.sqrt(A.var(0, ddof=1) / len(A) + B.var(0, ddof=1) / len(B)) + 1e-12
    for name, d, e, v in zip(("chunks", "samples", "sum of samples", "their rms", "signal per photoelectron", "samples below -2", "below -25", "below -250"), B.mean(0) - A.mean(0), error, A.mean(0)):
        out[name] = d / e, e / v
    s = [torch.cat(x.lengths).double().cpu().numpy() for x in (a, b)]
    out["length of the chunks (KS)"] = stats.norm.isf(max(stats.ks_2samp(*s, method="asymp").pvalue, 1e-300)), None
    return out


def compare(name, a, b, wrong=False):
    out = against(a, b)
    worst = max(out, key=lambda k: abs(out[k][0]) if out[k][1] else out[k][0])  # a small chi2 or KS distance is no deviation
    z = abs(out[worst][0])
    print(f"{name}: " + ("FOUND" if wrong and z > LIMIT else "ok" if not wrong and z < LIMIT else "FAILED") + f", largest {z:.1f} sigma, {worst}")
    print("    " + ", ".join(f"{k} {v:+.1f}" + (f" (1 sigma = {s:.1e})" if s and not wrong else "") for k, (v, s) in out.items()), flush=True)
    return (z > LIMIT) == wrong


def statistics(what, i, K):
    scene = SCENES["pixel" if what == "late" else what]()
    event = saved(what, i) if what in ("wire", "pixel") else made_up(scene, 5e6 if what == "late" else 0.0)
    pos, photons, t, label = event
    values, group = label.unique(return_inverse=True)
    G = len(values)
    begin = torch.full((G,), np.inf, device="cuda", dtype=torch.float64).scatter_reduce_(0, group, t.double(), "amin")
    if what in ("wire", "pixel"):  # every interaction from 0 on: GOOP's float32 times are coarse (0.06 ns at 1 ms), which the statistics would find
        event[2], begin = (t.double() - begin[group]).float(), begin * 0
    else:
        begin = begin * 0
    ref, C = goop(scene.detector, scene.wavelength), scene.detector.num_channels()
    kept, original = [], SlicedWaveform.from_photons
    def record(times, channels, *a, **k):
        kept[:] = times.clone(), channels, k["weights"]
        return original(times, channels, *a, **k)
    SlicedWaveform.from_photons = staticmethod(record)

    def theirs(seeds):
        s = Sums(begin, C)
        for seed in seeds:
            torch.manual_seed(seed)
            w = ref.simulate(*event[:3], labels=label, stitched=True, subtract_t0=True)
            s.add(kept[0], kept[2], kept[1].long(), torch.cat([x.adc for x in w]), torch.cat([x.offsets.diff() for x in w]))
        assert [x.attrs["label"] for x in w] == values.tolist()
        return s

    def mine(seeds, **k):
        sim, s = Simulator(scene.detector, seed=5, wavelength=scene.wavelength, **k), Sums(begin, C)
        for number in seeds:
            pe, labels = sim.photoelectrons(*event, number)
            w = sim.digitize(pe, len(labels))
            s.add(pe.t, pe.charge, pe.group.long() * C + pe.channel, w.adc.int(), w.offsets.diff())
        assert torch.equal(labels, values) and torch.equal(w.pe_counts.flatten(), torch.bincount(pe.group.long() * C + pe.channel, minlength=G * C))
        return s

    print(f"{torch.cuda.get_device_name(0)}, {what}{f' event {i}' if what in ('wire', 'pixel') else ''}: {len(pos)} steps, {G} interactions, {C} PMTs, {K} seeds each")
    start = time.perf_counter()
    a, b = theirs(range(1, K + 1)), theirs(range(1001, 1001 + K))
    print("means of one event: photoelectrons %.0f, " % (a.line.sum() / K) + "chunks, samples, their sum and norm, signal per photoelectron, samples below -2, -25, -250: " + ", ".join(f"{x:.0f}" for x in np.mean(a.rows, 0)))
    print(f"{time.perf_counter() - start:.0f} s")
    ok = [compare("GOOP against GOOP", a, b), compare("goop_cuda", a, mine(range(K))), compare("goop_cuda, all switches off", a, mine(range(K, 2 * K), changes=()))]
    if what in ("wire", "pixel"):
        wrong = {"efficiency 0.1205 instead of 0.12": dict(efficiency=0.1205), "singlet 6.3 instead of 6 ns": dict(delays=DELAYS._replace(scintillation=((0.3, 6.3), (0.7, 1300.0)))),
                 "triplet 1310 instead of 1300 ns": dict(delays=DELAYS._replace(scintillation=((0.3, 6.0), (0.7, 1310.0)))), "charge 0.101 instead of 0.1": dict(jitter=0.101),
                 "pulse 0.5% larger": dict(pulse=W.Pulse(peak=-25.125))}
        ok += [compare("wrong on purpose: " + k, a, mine(range(2 * K, 3 * K), **v), wrong=True) for k, v in wrong.items()]
    assert all(ok)


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip((a.labels, *a.waveforms, *(a.photoelectrons or ())), (b.labels, *b.waveforms, *(b.photoelectrons or ()))))


def raises(f, says=""):
    try: f()
    except (ValueError, TypeError) as e: return says in str(e)


def fails(f):
    try: f()
    except RuntimeError as e: return "failed" in str(e)


def edges():
    scene = {k: SCENES[k]() for k in ("pixel", "wire")}
    sim, ref = Simulator(scene["pixel"].detector, seed=9), goop(scene["pixel"].detector, 450.0)
    C = sim.n_channels
    x = saved("pixel", 27)
    first = sim.simulate(*x, event=3, photoelectrons=True)
    other = sim.simulate(*x, event=4, photoelectrons=True)
    again = Simulator(scene["pixel"].detector, seed=9)
    again.tracer.max_hits = 1000  # too few: traced twice
    assert same(first, again.simulate(*x, event=3, photoelectrons=True)) and same(first, sim.simulate(*x, event=3, photoelectrons=True)) and not same(first, other)
    again.changes = set(); again.tracer.max_hits = 1 << 22
    a = again.simulate(*x, event=3); torch.rand(5, device="cuda"); assert same(a, again.simulate(*x, event=3)); del again  # a tracer holds 4 GB
    print("same seed and event: same bits, in another order, from another simulator, with GOOP's draws; checksum", int(first.waveforms.adc.long().sum()), zlib.crc32(first.photoelectrons.t.numpy().tobytes()))

    pe = first.photoelectrons
    remade = sim.digitize(type(pe)(*(v.cuda() for v in pe)), len(first.labels)).cpu()
    assert all(torch.equal(u, v) for u, v in zip(remade, first.waveforms))
    for d, g in zip(first.interactions, ref.simulate(*x[:3], labels=x[3], stitched=True, subtract_t0=True)):
        assert d["label"] == g.attrs["label"] and all(d[f].dtype == getattr(g, f).dtype for f in FIELDS[1:4]) and d["pe_counts"].shape == g.attrs["pe_counts"].shape and d["adc"].dtype == torch.uint16
        assert len(d["adc"]) == d["offsets"][-1] and len(d["pmt_id"]) == len(d["t0_ns"]) == len(d["offsets"]) - 1
    print("the photoelectrons remake the waveforms; fields, types and order of the interactions as GOOP's")

    # shared random numbers would show as equal photons, or as a correlation of the numbers of photons and of the delays
    n = torch.full((200_000,), 5.0, device="cuda"); at = torch.zeros(len(n), 3, device="cuda")
    def numbers(s, event):
        s.tracer.seed = s.key
        photons, source, _ = s.tracer.photons(at, n, event + 1)
        return torch.bincount(source, minlength=len(n)).double(), photons[1][:900_000, 0].double(), W.draw(900_000, 1 << 63 | event << 32 | s.key)[1].double()
    base = numbers(sim, 3)
    for name, other in (("the next event", lambda: numbers(sim, 4)), ("the other readout", lambda: numbers(Simulator(scene["wire"].detector, seed=9), 3)), ("the next seed", lambda: numbers(Simulator(scene["pixel"].detector, seed=10), 3))):
        r = [torch.corrcoef(torch.stack([u, v]))[0, 1].item() * len(u) ** 0.5 for u, v in zip(base, other())]
        print(f"correlation with {name}, in sigma: photons per step {r[0]:+.1f}, directions {r[1]:+.1f}, charges {r[2]:+.1f}")
        assert max(map(abs, r)) < LIMIT

    def both(name, pos, photons, t, label):
        x = [torch.tensor(v, device="cuda", dtype=d).view(-1, *s) for v, d, s in ((pos, torch.float32, (3,)), (photons, torch.int32, ()), (t, torch.float32, ()), (label, torch.int32, ()))]
        out = sim.simulate(*x, event=0, photoelectrons=True)
        g = ref.simulate(*x[:3], labels=x[3], stitched=True, subtract_t0=True) if len(pos) else []
        assert [d["label"] for d in out.interactions] == [w.attrs["label"] for w in g], name
        for d, w in zip(out.interactions, g):
            assert d["pe_counts"].shape == (C,) and (w.n_chunks > 0) == (len(d["pmt_id"]) > 0) and len(d["offsets"]) == len(d["pmt_id"]) + 1 and d["offsets"][0] == 0
        assert len(out.photoelectrons.t) == out.waveforms.pe_counts.sum() and (len(pe := out.photoelectrons.t) == 0 or pe.min() > -15)
        print(f"{name}: photoelectrons per interaction {[int(d['pe_counts'].sum()) for d in out.interactions]}, GOOP {[int(w.attrs['pe_counts'].sum()) for w in g]}; chunks {[len(d['t0_ns']) for d in out.interactions]}, GOOP {[w.n_chunks for w in g]}")
        return out
    p = [500.0, 100.0, -300.0]
    both("no steps", [], [], [], [])
    both("one step", [p], [100_000], [7.5], [4])
    both("one step without light", [p], [0], [7.5], [4])
    both("interactions with and without light", [p] * 4, [0, 200_000, 0, 0], [1.0, 2.0, 3.0, 4.0], [2, 3, 3, 8])
    both("one photon per step", [p] * 3000, [1] * 3000, [0.0] * 3000, [0] * 3000)
    both("steps without interaction (label -1)", [p] * 2, [100_000] * 2, [0.0, 50.0], [-1, 6])
    late = both("5 ms between two flashes, one interaction and two", [p] * 3, [2_000_000] * 3, [3.0, 5e6 + 3, 5e6 + 3], [0, 0, 1])
    t0 = late.interactions[0]["t0_ns"]
    assert (t0 < 1e5).any() and ((t0 > 4.9999e6) & (t0 < 5.1e6)).any() and late.interactions[1]["t0_ns"].min() > 4.9999e6

    for bad in (lambda: Simulator(scene["pixel"].detector, changes=("recursion", "recursoin")), lambda: Simulator(scene["pixel"].detector, seed=-1), lambda: Simulator(scene["pixel"].detector, dark_rate_hz=-1.0), lambda: sim.simulate(*x, event=2**24), lambda: sim.simulate(*x, event=-1), lambda: sim.simulate(*x)):
        assert raises(bad)
    sim.simulate(*x, event=2**23 - 2)
    assert raises(lambda: sim.simulate(*x, event=2**23 - 1), "event numbers")  # by the simulator, not in the middle of the event by the tracer
    ours = simulator.transport
    simulator.transport = types.SimpleNamespace(CHANGES=("a", "b"), Tracer=lambda detector, changes, **k: types.SimpleNamespace(changes=changes))
    for given, traced, made in ((None, ("a", "b"), {*W.CHANGES}), ((), (), set()), (("a", "recursion"), ("a",), {"recursion"})):
        s = Simulator(scene["pixel"].detector, changes=given)
        assert {*s.tracer.changes} == {*traced} and s.waveforms.keywords["changes"] == made and s.changes == made | {*traced}
    simulator.transport = ours
    x = saved("pixel", 27)
    for given, on, by_hand in ((None, transport.CHANGES, False), ((), (), False), (("known_medium", "own_draws"), ("known_medium",), False), (("own_draws",), ("surface_numbers",), True)):  # the real transport, and the file
        s = None
        s = Simulator(scene["pixel"].detector, seed=9, changes=given, tracer=transport.Tracer(scene["pixel"].detector, changes=on) if by_hand else None)
        assert s.tracer.changes == on and s.changes == ({*W.CHANGES, *transport.CHANGES} if given is None else {*given, *on})
        assert all(s.tracer.defines[c.upper()] == (c in on) for c in transport.CHANGES)
        out = s.simulate(*x, event=3)
        with tempfile.TemporaryDirectory() as folder:
            with files.Writer(f"{folder}/x.h5", s.n_channels, seed=9, key=s.key, changes=s.changes) as f: f.write(3, out.labels, *out.waveforms)
            with h5py.File(f"{folder}/x.h5") as f: assert json.loads(f["config"].attrs["changes"]) == sorted(s.changes)
    assert raises(lambda: Simulator(scene["pixel"].detector, changes=("known_medium",), tracer=s.tracer), "a given tracer has its own")
    print("switches reach the transport and the waveforms, and their names the file, also those of a tracer that is given: all by default, none with ()")
    print("refused: an unknown change, a negative dark rate, seeds and event numbers out of range, an event without its number\nall passed on", torch.cuda.get_device_name(0))


def unlit():
    """Argon-39 fills the time around the light, Cherenkov light too, and not that around steps without any."""
    sim = Simulator(SCENES["pixel"]().detector, seed=9, physical=True, cherenkov=True, argon39=True)
    c = lambda *x, dtype=torch.float32: torch.tensor(x, device="cuda", dtype=dtype)
    def run(t, dx):  # a flash, and at t a muon that makes no scintillation light, but Cherenkov light if dx > 0
        return sim.simulate(c([500, 100, -300], [-900, 0, 400]), c(100_000, 0), c(0, t), c(0, 0, dtype=torch.int32), event=3, photoelectrons=True, pdg=c(13, 13, dtype=torch.int32),
                            mass=c(105.66, 105.66), de=c(0, 0), dx=c(0, dx), p=c(1000, 1000), theta=c(0, 0), phi=c(0, 0))
    decays = lambda out: out.photoelectrons.t[out.photoelectrons.group == 1]
    soon, never, muon = run(5, 0), run(1e12, 0), run(1e6, 100)
    assert len(decays(soon)) and same(soon, never)
    assert decays(muon).max() > 9e5  # 11 decays are expected after that
    print(f"argon-39: a dark step 17 minutes after the light changes nothing ({len(decays(soon))} photoelectrons), Cherenkov light alone at 1 ms has it around it ({len(decays(muon))}, up to {decays(muon).max():.0f} ns)")


def refused():
    """A kernel that CUDA does not start, for lack of memory for example, or that fails, is an error and not missing light."""
    source, detector, x = transport.SOURCE, panels(), (torch.zeros(1, 3, device="cuda"), torch.tensor([1000.0], device="cuda"))
    for launch, call in ("read_tables<<<(ROWS + 127) / 128, 128", lambda t: t.trace(*x)), ("finish<<<blocks[4], 128", lambda t: t.trace(*x)), ("write_photons<<<1024, 128", lambda t: t.photons(*x, 1)):
        with tempfile.TemporaryDirectory() as folder:
            transport.SOURCE = pathlib.Path(shutil.copytree(source.parent, f"{folder}/kernels")) / source.name
            text = transport.SOURCE.read_text()
            assert text.count(launch) == 1
            transport.SOURCE.write_text(text.replace(launch, launch[:-3] + "4096"))  # threads per block, of which no GPU can have more than 1024
            assert fails(lambda: call(transport.Tracer(detector, changes=()))), launch
    transport.SOURCE = source
    tracer = transport.Tracer(detector, changes=())
    assert fails(lambda: tracer._trace(tracer._run(10**6, 0, state=16, ends=True)))  # photons at an address that is none; the GPU is of no use to this process afterwards
    print("a kernel that does not start, or fails, is an error")


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    (edges(), unlit(), refused()) if mode == "edges" else statistics(rest[0], *map(int, rest[1:] if rest[0] in ("wire", "pixel") else [0, *rest[1:]]))
