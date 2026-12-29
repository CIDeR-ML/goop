"""Is a transport kernel equal to TriChroma, photon by photon and bit by bit?

    python tests/cuda/exact_transport.py [--tracer goop_cuda.transport:none] [--scene wire,odds|all] [--photons N] [--seed S] [--events E] [--coverage]

The same photons with the same photon numbers and seed go through TriChroma's default engine and the tracer. Compared as int32 words, without
tolerance: position, direction, polarization, wavelength, time, flags, last triangle and number of steps of every photon, and the hits of whole
calls of trace (photons made by the tracer itself, and those of events.py for wire and pixel). A tracer with tables of its own (goop_cuda.transport)
also gets photons aimed at them (exact/aimed.py) and queues that are too small. For a photon that differs: a tape of both codes, the
photon alone with max_steps = 1, 2, 3, ..., up to the first step at which they part. Exit status 1 on any difference.
goop_cuda.transport:none has all switches off; with a switch on it differs by design.
Beyond `all`: --scene random100-399 (detectors by their seeds; tiny100-399, huge100-399: a thousandth, a thousand times as large), variants (of TriChroma's kernel), crowd (66,150 sensors; minutes to build).
`water` and `scintillator` need TRICHROMA, a source checkout of TriChroma (scenes.py).
"""
import argparse
import importlib
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import numpy as np
import torch

from events import event
from exact import aimed, cells, coverage, geometry, photons as sources, trichroma
from exact.trichroma import FIELDS, hits, run, words

BITS = {1: "no hit", 2: "bulk absorbed", 4: "detected", 8: "surface absorbed", 16: "Rayleigh", 32: "diffuse", 64: "mirror", 128: "surface re-emitted", 256: "surface passed",
        512: "bulk re-emitted", 1 << 31: "NaN"}


def names(flags):
    return ", ".join(v for k, v in BITS.items() if flags & k) or "nothing"


def value(word, field):
    return str(word) if field >= 11 else f"{np.int32(word).view(np.float32):.9g}"


class Scene:
    """One detector with both codes."""

    def __init__(self, name, make_tracer, seed):
        self.name, self.scene = name, (geometry.SCENES | cells.more(name))[name]()
        self.engine = trichroma.make_engine(self.scene.detector, seed)
        self.make = lambda **options: make_tracer(self.scene.detector, seed=seed, wavelength=self.scene.wavelength, **options)
        self.tracer = self.make()
        self.photons = self.bad = 0
        if hasattr(self.tracer, "defines"): print(f"  {name}:", " ".join(f"{k} {self.tracer.defines[k]}" for k in "NCELL OPEN_AXES NFENCE NBOX NWIRES INSTANCES HAS_WLS HAS_REEMIT HAS_SHELL".split() if k in self.tracer.defines), flush=True)

    def theirs(self, photons, first, max_steps):
        self.tracer.max_steps = max_steps
        *state, flags, last = (x.clone() for x in photons)
        return words(*self.tracer.trace_photons(*state, first_photon=first, flags=flags, last=last))

    def compare(self, title, photons, first=0, max_steps=1000, kind=None, kinds=("ordinary",)):
        a = run(self.engine, photons, first, max_steps)
        b = self.theirs(photons, first, max_steps)
        assert a.shape == b.shape, (a.shape, b.shape)
        bad = torch.nonzero((a != b).any(1)).flatten()
        self.report(title, len(a), int(a[:, 13].long().sum()), len(hits(self.engine, a)[0]), len(bad))
        if len(bad):
            print("        fields:", ", ".join(f"{f} {int(c)}" for f, c in zip(FIELDS, (a != b).sum(0)) if c))
            row = bad.cpu().numpy()
            if kind is not None:
                c = np.bincount(kind[row], minlength=len(kinds))
                print("        kinds:", ", ".join(f"{kinds[i]} {c[i]}" for i in np.argsort(-c) if c[i]))
            parts = [self.part(photons, first, int(i), max_steps, a[i]) for i in row[:: max(1, len(row) // 12)][:12]]
            print("        first difference (12 photons):", "; ".join(sorted(f"step {p[0]}: {p[1]}" if p else "none when alone" for p in parts)))
            for i, p in list(zip(row[:: max(1, len(row) // 12)], parts))[:2]:
                if p:
                    print(f"        photon {first + i}" + (f" ({kinds[kind[i]]})" if kind is not None else ""), p[2], sep="\n")
        return a

    def report(self, title, photons, steps, found, bad, unit="photons"):
        self.photons, self.bad = self.photons + photons, self.bad + bad
        print(f"  {'equal' if not bad else 'DIFFERENT'}  {self.name:17s} {title:34s} {photons:11,d} photons {steps:14,d} steps {found:10,d} hits  {bad:,d} {unit} differ", flush=True)

    def part(self, photons, first, i, max_steps, whole):
        """The first step at which photon i differs -> step, field, description; None if it does not when it runs alone."""
        one = [x[i:i + 1] for x in photons]
        before = words(*one, torch.zeros(1, dtype=torch.int32, device="cuda"))
        for k in range(1, int(whole[13]) + 2 if max_steps > 1 else 2):
            a, b = run(self.engine, one, first + i, k), self.theirs(one, first + i, k)
            if (a != b).any():
                return k, FIELDS[int(torch.nonzero(a[0] != b[0])[0])], self.describe(before, a[0].tolist(), b[0].tolist(), k, first + i)
            before = a

    def describe(self, before, a, b, k, number):
        e, d = self.engine, self.scene.detector
        s = before[0].tolist()
        f = before[:, :11].contiguous().view(torch.float32)
        direction = f[:, 3:6] / f[:, 3:6].norm(dim=1)
        t, tri, normal, codes = (x[0].tolist() for x in e.query(f[:, :3], direction, before[:, 12]))
        solid = int(e.triangle_solid(torch.tensor([tri], device="cuda"))) if tri >= 0 else None
        name = lambda things, j: getattr(things[j], "name", None) if j >= 0 else None
        met = "nothing" if tri == -1 else (f"wire" if tri == -2 else f"triangle {tri} of solid {solid}{' (tested as a box)' if solid in e.scene.box_solids else ''}") + \
            f" at {t:.9g} mm, normal {normal}, inside {name(e.scene.materials, codes[0])}, outside {name(e.scene.materials, codes[1])}, surface {name(e.scene.surfaces, codes[2])}"
        ids, key = torch.tensor([number], device="cuda"), torch.tensor([k - 1], device="cuda")
        lines = [f"          first differing step: {k}"]
        lines += [f"            {FIELDS[j]:15s} TriChroma {a[j] & 0xffffffff:08x} ({value(a[j], j)})   tracer {b[j] & 0xffffffff:08x} ({value(b[j], j)})" for j in range(14) if a[j] != b[j]]
        lines += ["          before it: " + ", ".join(f"{FIELDS[j]} {value(s[j], j)}" for j in range(14)), f"          met: {met}",
                  f"          happened: TriChroma {names(a[11] & ~s[11])}; tracer {names(b[11] & ~s[11])} (new bits of the history)",
                  "          uniforms: " + "; ".join(f"block {j}: " + " ".join(f"{float(u):.8f}" for u in coverage.uniforms(ids, e.seed, key, j)) for j in (0, 1))]
        return "\n".join(lines)

    def call(self, title, pos, n):
        """One call of trace against TriChroma on the photons that it made: the hits, and all words of the end of every photon, which trace_photons gives."""
        self.tracer.max_steps = 1000
        flight, channel, source = self.tracer.trace(pos, n)
        state, origin, number = self.tracer.photons(pos, n, self.tracer.calls)
        number = number if torch.is_tensor(number) else torch.arange(number, number + len(origin), device="cuda")
        assert len(state) == 5 and flight.dtype == torch.float32 and len(flight) == len(channel) == len(source)
        fresh = not len(number) or int(number.min()) > getattr(self, "used", -1)
        self.used = int(number.max()) if len(number) else getattr(self, "used", -1)
        assert fresh and (number[1:] == number[:-1] + 1).all(), "photon numbers are used twice, or not in order"
        mean, made = float(n.double().sum()), len(origin)
        assert abs(made - mean) < 6 * mean**0.5 + 1, f"{made} photons made, {mean} expected"
        mine, steps, bits = [], 0, 32 + self.scene.detector.num_channels().bit_length()
        assert len(pos).bit_length() + bits < 64
        for k in range(0, made, trichroma.BATCH):
            part = [x[k:k + trichroma.BATCH].contiguous() for x in state]
            m = len(part[0])
            a = self.compare(f"{title}: the ends", (*part, torch.zeros(m, dtype=torch.int32, device="cuda"), torch.full((m,), -1, dtype=torch.int32, device="cuda")), int(number[k]))
            row, c = hits(self.engine, a)
            mine.append(torch.stack([origin[k + row].long() << bits | c.long() << 32 | a[row, 10].long() & 0xffffffff, k + row]))
            steps += int(a[:, 13].long().sum())
        mine = torch.cat(mine, 1) if mine else torch.empty((2, 0), dtype=torch.long, device="cuda")
        theirs = source.long() << bits | channel.long() << 32 | flight.contiguous().view(torch.int32).long() & 0xffffffff
        key, order = mine[0].sort(stable=True)
        same = len(key) == len(theirs) and bool((key == theirs.sort()[0]).all())
        both, inverse = torch.cat([key, theirs]).unique(return_inverse=True)
        count = torch.bincount(inverse[:len(key)], minlength=len(both)) - torch.bincount(inverse[len(key):], minlength=len(both))
        bad = int(count.abs().sum())
        assert same == (bad == 0)
        self.report(title, made, steps, len(key), bad, "hits")
        if bad:
            print(f"        only TriChroma has {int(count.clamp(min=0).sum())}, only the tracer {int((-count).clamp(min=0).sum())} (source, channel, time) of {len(key)} and {len(theirs)}")
            shown = 0
            for i in mine[1][order][(count > 0)[inverse[:len(key)]]][:20].tolist():
                one = [x[i:i + 1] for x in state] + [torch.zeros(1, dtype=torch.int32, device="cuda"), torch.full((1,), -1, dtype=torch.int32, device="cuda")]
                p = self.part(one, int(number[i]), 0, 1000, run(self.engine, one, int(number[i]))[0])
                if p and shown < 2:
                    print(f"        photon {int(number[i])}", p[2], sep="\n")
                    shown += 1
            if not shown:
                print("        trace_photons agrees with TriChroma on the photons looked at: the difference is in trace")

    def made(self, pos, n):
        """The photons that trace makes: isotropic, randomly and transversely polarized, Poisson(n) of them, and none of their random numbers is
        one of TriChroma's for the first steps. (That trace propagates them like TriChroma does not show this.) 5.5 sigma each."""
        (_, d, pol, wavelength, t), source, number = self.tracer.photons(pos, n, self.tracer.calls)
        number = number if torch.is_tensor(number) else torch.arange(number, number + len(source), device="cuda")
        N, d, pol = len(source), d.double(), pol.double()
        z = torch.tensor([[0.0, 0.0, 1.0]], device="cuda", dtype=torch.float64).expand(N, 3)
        e = torch.nn.functional.normalize(torch.linalg.cross(z, d), dim=1)
        angle = torch.atan2((pol * torch.linalg.cross(d, e)).sum(1), (pol * e).sum(1))
        flat = dict(cosine=(d[:, 2] + 1) / 2, azimuth=torch.atan2(d[:, 1], d[:, 0]) / (2 * torch.pi) + 0.5, polarization=angle / (2 * torch.pi) + 0.5)
        z = {}
        for name, x in flat.items():
            c = torch.bincount((x * 100).long().clamp(0, 99), minlength=100).double()
            z[name + " flat"] = (((c - N / 100) ** 2).sum() / (N / 100) - 99) / 198**0.5
            for other, y in flat.items():
                if other > name:
                    z[f"{name}, {other}"] = ((x - 0.5) * (y - 0.5)).mean() * 12 * N**0.5
            for step in range(3):
                for block in range(10):
                    for j, u in enumerate(coverage.uniforms(number, self.engine.seed, torch.full_like(number, step), block)):
                        z[f"{name}, number {j} of block {block}, step {step}"] = ((x - 0.5) * (u - 0.5)).mean() * 12 * N**0.5
        c = torch.bincount(source.long(), minlength=len(n)).double()
        z["Poisson"] = (((c - n) ** 2 / n).sum() - len(n)) / (2 * len(n) + (1 / n).sum()) ** 0.5
        wrong = [f"{k}: {float(v):.1f} sigma" for k, v in z.items() if not abs(v) < 5.5]
        wrong += [k for k, ok in {"polarization not transverse": (d * pol).sum(1).abs().mean() < 1e-6, "direction not a unit vector": (d.norm(dim=1) - 1).abs().max() < 1e-6,
                                  "polarization not a unit vector": (pol.norm(dim=1) - 1).abs().max() < 1e-6, "wavelength": (wavelength == self.scene.wavelength).all(), "time": (t == 0).all()}.items() if not ok]
        self.bad += len(wrong)
        print(f"  {'right' if not wrong else 'WRONG'}  {self.name:17s} the photons of trace              {N:11,d} photons, {len(z)} statistics: {'; '.join(wrong) or 'all within 5.5 sigma'}", flush=True)

    def all(self, photons, seed, events):
        torch.cuda.empty_cache()
        x = sources.ordinary(self.scene, photons, seed)
        self.compare("ordinary photons", x)
        special, kind, kinds = sources.adversarial(self.scene, photons, seed)
        for steps in (1000, 1, 4):
            self.compare(f"adversarial, {steps} steps at most", special, 10**9, steps, kind, kinds)
        sets = [x, special]
        if hasattr(self.tracer, "scene"):
            aim, kind, kinds = aimed.photons(self.tracer, self.scene.detector, self.scene.wavelength, photons, seed)
            for steps in (1, 1000):
                self.compare(f"aimed, {steps} steps at most", aim, 2 * 10**9, steps, kind, kinds)
            sets.append(aim)
        few = max(1, photons // 20)
        for first in (2**32 - few // 2, 2**40 + 1, 2**63 - few - 1):
            self.compare(f"photon numbers from {first:.4g}", [y[:few] for y in x], first)
        self.compare("one photon", [y[:1] for y in x], 5)
        if self.name == "synthetic":  # TriChroma's own two sources
            for f in (geometry.fixtures.synthetic_photons, geometry.fixtures.adversarial_photons):
                p = f(photons, seed)
                self.compare(f"tape: {f.__name__}", sources.cuda([np.ascontiguousarray(np.asarray(y, k)) for y, k in (
                    (p.pos, np.float32), (p.dir, np.float32), (p.pol, np.float32), (p.wavelengths, np.float32), (p.t, np.float32), (p.flags, np.uint32), (p.last_hit_triangles, np.int32))]))
        pos = torch.as_tensor(self.scene.pos, device="cuda")
        for _ in range(2):
            self.call("trace, the scene's points", pos, torch.full((len(pos),), photons / len(pos), device="cuda"))
        self.made(pos, torch.full((len(pos),), photons / len(pos), device="cuda"))
        for i in range(events if self.name in ("wire", "pixel") else 0):
            z = event(i)
            self.call(f"trace, event {i}", torch.as_tensor(z["pos"], device="cuda"), 0.12 * torch.as_tensor(z["photons"], dtype=torch.float32, device="cuda"))
        if hasattr(self.tracer, "capacity"):  # below and just above what its last kernel takes at once
            for capacity in (1000, 120_000):
                self.tracer = None
                self.tracer, self.used = self.make(capacity=capacity), -1
                self.call(f"trace, room for {capacity:,d}", pos, torch.full((len(pos),), max(few, 5000) / len(pos), device="cuda"))
        return sets


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tracer", default="goop_cuda.transport:none", help="a module with a class Tracer, or module:NAME for module.tracer(NAME)")
    a.add_argument("--scene", default="all", help=", ".join(geometry.SCENES))
    a.add_argument("--photons", type=float, default=1e6, help="ordinary and adversarial ones, each, per scene")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--events", type=int, default=2, help="events of events.py in wire and pixel")
    a.add_argument("--coverage", action="store_true", help="list the branches that the photons reached")
    a = a.parse_args()
    module, _, name = a.tracer.partition(":")
    module = importlib.import_module(module)
    make_tracer = module.tracer(name) if name else module.Tracer
    print(f"{a.tracer} against TriChroma ({trichroma.make_engine.__globals__['importlib'].import_module('chroma').__file__}) on {torch.cuda.get_device_name(0)}, seed {a.seed}", flush=True)
    reached, total, bad, broken = {}, 0, 0, []
    for name in geometry.SCENES if a.scene == "all" else cells.names(a.scene):
        start = time.time()
        try:
            s = Scene(name, make_tracer, a.seed)
            sets = s.all(int(a.photons), a.seed, a.events)
            total, bad = total + s.photons, bad + s.bad
            if a.coverage:
                for x, first in zip(sets, (0, 10**9, 2 * 10**9)):
                    for k, c in coverage.coverage(s.engine, x, first).items():
                        reached.setdefault(k, {}).setdefault(name, 0)
                        reached[k][name] += c
        except Exception:
            traceback.print_exc()
            broken.append(name)
        print(f"  {name}: {time.time() - start:.0f} s", flush=True)
        s = sets = None
    if a.coverage:
        print("steps of TriChroma's that took each branch (ordinary + adversarial photons):")
        for k, c in reached.items():
            print(f"  {k:42s} {sum(c.values()):13,d}  " + " ".join(f"{n} {v}" for n, v in c.items() if v))
        print("never reached:", [k for k, c in reached.items() if not sum(c.values())])
    print("PASSED" if not bad and not broken else "FAILED", f"{total:,d} photons, {bad:,d} differences, scenes that raised: {broken}")
    sys.exit(bool(bad or broken))


if __name__ == "__main__":
    main()
