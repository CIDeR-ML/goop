"""Scintillation quenching, photons per step x 0.71 (p, d, t) or 0.43 (He-3 and heavier): light.quenching and Simulator(quenching=), goop_cuda/docs/PHYSICAL.md.
The photons that the transport makes for each step of the events of events.py, by particle, against the factors; versions made wrong on purpose.
usage: test_quenching.py wire|pixel [EVENTS]
Deviations are in standard deviations and pass below 4.5; versions made wrong on purpose must exceed it."""
import pathlib
import sys
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIMIT = 4.5
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import numpy as np
import torch
import events
from goop_cuda import light
from goop_cuda.simulator import COLUMNS, Simulator
from scenes import SCENES

ALL = dict(physical=True, cherenkov=True, argon39=True, dark_rate_hz=2000.0)
def event(readout, i, columns=COLUMNS):
    z = events.event(i)
    return {k: torch.as_tensor(z[name], device="cuda") for k, name in dict(pos="pos", n_photons="photons", t_step="t", labels="label", **{c: c for c in columns}).items()}


NAMES = "electrons, muons, mesons", "protons", "deuterons, tritons", "alphas", "other nuclei"


def kind(pdg):  # written apart from light.py; steps of neutrons have no light
    p = np.abs(pdg)
    return np.select([p < 1000, p == 2212, np.isin(p, (1000010020, 1000010030)), p == 1000020040, p > 1000020000], range(5), -1)


FACTOR = np.array([1, 0.71, 0.71, 0.43, 0.43])


@torch.no_grad()
def photons(readout, events=5):
    sim = Simulator(SCENES[readout]().detector, seed=9, quenching=True, **ALL)
    counts, cherenkov, made = sim.tracer._counts, light.cherenkov, []

    def run(**on):
        """-> per event the mean and the number of photons for each source, and the Cherenkov photons"""
        out = []
        for i in range(int(events)):
            made.clear()
            with mock.patch.object(sim, "quenching", on.get("quenching", True)), mock.patch.object(sim.tracer, "_counts", lambda mean, first: made.append((mean, on.get("after", lambda c: c)(counts(mean, first)))) or made[-1][1]), \
                 mock.patch.object(light, "cherenkov", lambda *a: made.append(cherenkov(*a)) or made[-1]):
                x = events_[i]; sim.photoelectrons(**x, event=i)
            (h, (mean, count)) = made  # one list of Cherenkov photons, then one draw of all sources' numbers
            out.append((mean.double().cpu().numpy(), count.cpu().numpy(), h))
        return out
    events_ = [event(readout, i) for i in range(int(events))]
    kinds = [kind(x["pdg"].cpu().numpy()) for x in events_]

    def judge(name, runs, wrong=False):
        z = []
        for k, what in enumerate(NAMES):
            m, c = (np.concatenate([a[:len(q)][q == k] for a, q in zip(column, kinds)]) for column in ([r[0] for r in full], [r[1] for r in runs]))
            m, c = m[m > 0] * FACTOR[k], c[m > 0]
            z.append((c.sum() - m.sum()) / m.sum()**0.5)
            lit = m > 5; x = (c - m)[lit]**2 / m[lit]  # of a Poisson number: mean 1, variance 2 + 1 / m
            z.append((x - 1).sum() / (2 + 1 / m[lit]).sum()**0.5)
            if not wrong: print(f"  {what:26s} {len(m):8d} steps, {c.sum():12,d} photons traced; over those without quenching {c.sum() / m.sum() * FACTOR[k]:.5f}, table {FACTOR[k]}: {z[-2]:+.1f} sigma (1 sigma {m.sum()**-0.5:.1e}); variance over mean {x.mean():.4f}: {z[-1]:+.1f}")
        worst = max(map(abs, z)); good = (worst > LIMIT) if wrong else (worst < LIMIT)
        print(f"{'ok    ' if good else 'FAILED'} {name}: largest {worst:.1f} sigma, {NAMES[np.argmax(np.abs(z)) // 2]}", flush=True)
        return good

    full, now = run(quenching=False), run()
    print(f"{torch.cuda.get_device_name(0)}, {readout}, {events} events")
    ok = [judge("photons by particle", now)]
    rest = all(np.array_equal(a[0][len(q):], b[0][len(q):]) and len(a[0]) > len(q) and all(torch.equal(x, y) for x, y in zip(a[2], b[2])) for a, b, q in zip(full, now, kinds))
    ok.append(rest); print(f"{'ok    ' if rest else 'FAILED'} Cherenkov photons ({sum(len(a[2].t) for a in now):,d}) are the same ones, and argon-39 has the same decays with the same means ({sum(len(a[0]) - len(q) for a, q in zip(now, kinds))})")
    first, fast, left = light._by_particle()
    table = lambda *x: mock.patch.object(light, "_by_particle", lambda: (first, fast, torch.tensor(x, device="cuda")))
    for name, change in {"protons 0.712": table(1, 1, 1, 1, .712, .43), "nuclei 0.44": table(1, 1, 1, 1, .71, .44), "muons 0.998": table(1, .998, 1, 1, .71, .43), "not applied": mock.patch.object(light, "quenching", lambda pdg: torch.ones_like(pdg, dtype=torch.float32))}.items():
        with change: ok.append(judge("wrong on purpose: " + name, run(), wrong=True))
    factor = [torch.as_tensor(np.where(q < 0, 1, FACTOR[q]), device="cuda") for q in kinds]; turn = iter(factor)
    def after(c): f = next(turn); return torch.cat([(c[:len(f)] * f).round().long(), c[len(f):]])
    ok.append(judge("wrong on purpose: the drawn number times the factor", run(quenching=False, after=after), wrong=True))
    return all(ok)


if __name__ == "__main__":
    print("PASSED" if (good := photons(*sys.argv[1:])) else "FAILED"); sys.exit(not good)
