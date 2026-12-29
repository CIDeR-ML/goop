"""The physical mode of goop_cuda/simulator.py, whole events (goop_cuda/docs/PHYSICAL.md): refusals, repeatability, what changes what, files.
usage: test_physical.py wire|pixel"""
import pathlib
import sys
import tempfile
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import numpy as np
import torch
import events
import test_simulator as T
from goop_cuda import files, waveform
from goop_cuda.simulator import ARGON39, COLUMNS, DARK, Simulator
from scenes import SCENES

LIMIT, RATE = T.LIMIT, 2000.0
ON = dict(cherenkov=True, argon39=True, dark_rate_hz=RATE)


def event(readout, i):
    """-> the four arguments that every mode has, and the columns of the steps."""
    z = events.event(i)
    x = {k: torch.as_tensor(z[k], device="cuda") for k in ("pos", "photons", "t", "label", *COLUMNS)}
    return [x.pop(k) for k in ("pos", "photons", "t", "label")], x


@torch.no_grad()
def edges(readout):
    detector = SCENES[readout]().detector
    (pos, photons, t, label), steps = args, steps = event(readout, 27)
    # a tracer fills 4 GB, so one simulator at a time and its switches
    sim = Simulator(detector, seed=9, physical=True)
    def run(number=3, args=args, steps=steps, **on):
        for k, v in (dict(cherenkov=False, argon39=False, dark_rate_hz=0.0) | on).items(): setattr(sim, k, v)
        return sim.simulate(*args, event=number, photoelectrons=True, **steps)
    def groups(e): return {l: (d["adc"], d["offsets"], d["t0_ns"], d["pmt_id"], d["pe_counts"], *(x[e.photoelectrons.group == g] for x in e.photoelectrons[:3])) for g, (l, d) in enumerate(zip(e.labels.tolist(), e.interactions))}
    def equal(a, b): return all(torch.equal(x, y) for x, y in zip(a, b))

    every = run(**ON)
    other = run(4, **ON)
    assert T.same(every, run(**ON)) and not T.same(every, other) and T.same(other, run(4, **ON))
    sim.tracer.max_hits = 1000  # too few: traced twice
    assert T.same(every, run(**ON))
    del sim.tracer; torch.cuda.empty_cache()
    sim = Simulator(detector, seed=9, physical=True, **ON)
    assert T.same(every, sim.simulate(*args, event=3, photoelectrons=True, **steps))
    print("same seed and event: same bits, after another event, from another simulator, traced twice")

    run_ = lambda **on: groups(run(**on))
    alone, with_c, with_a, with_d, all_ = run_(), run_(cherenkov=True), run_(argon39=True), run_(dark_rate_hz=RATE), groups(every)
    with_cd = run_(cherenkov=True, dark_rate_hz=RATE)
    interactions = [*alone]
    assert min(interactions) >= 0 and [*all_] == [*interactions, ARGON39, DARK] and [*with_a] == [*interactions, ARGON39] and [*with_d] == [*interactions, DARK] and [*with_c] == interactions
    assert all(equal(alone[l], with_a[l]) and equal(alone[l], with_d[l]) and equal(with_c[l], with_cd[l]) for l in interactions)
    more = {l: len(with_c[l][-1]) - len(alone[l][-1]) for l in interactions}
    times = {l: [set(x[l][5].tolist()) for x in (alone, with_c, all_)] for l in interactions}
    assert sum(more.values()) > 0 and all(b >= a and c >= a for a, b, c in times.values())
    print("Cherenkov light, with and without the backgrounds, adds photoelectrons and changes none:", more, "\nargon-39 and dark counts change no interaction:", {l: len(all_[l][-1]) for l in (ARGON39, DARK)}, "photoelectrons")
    both = groups(run(argon39=True, dark_rate_hz=RATE))
    assert equal(both[ARGON39], with_a[ARGON39]) and equal(both[DARK], with_d[DARK])
    light_t = run().photoelectrons.t
    for l in ARGON39, DARK:
        x = both[l][5]
        assert x.min() > light_t.min() - 10_001 and x.max() < light_t.max() + 10_001
    print("neither background changes the other; both lie in the window")

    # one PMT's hits of scintillation light are all converted, those of Cherenkov light not
    seen = []
    with mock.patch.object(waveform, "draw", lambda n, *x, stages, f=waveform.draw, **k: (seen.append(stages.clone()), f(n, *x, stages=stages, **k))[1]):
        run(), run(cherenkov=True)
    kinds = [dict(zip(*(v.tolist() for v in s.unique(return_counts=True)))) for s in seen]
    print("delays drawn (1: scintillation, 2: coating): scintillation light", kinds[0], ", with Cherenkov light", kinds[1])
    assert [*kinds[0]] == [3] and [*kinds[1]] == [0, 2, 3] and kinds[1][3] == kinds[0][3]

    unlit = label.clone(); unlit[label == interactions[0]] = -1; unlit[label == interactions[1]] = ARGON39
    out = run(args=[pos, photons, t, unlit], **ON)
    assert out.labels.tolist() == [*interactions[2:], ARGON39, DARK]
    none = [x[:0] for x in args], {k: x[:0] for k, x in steps.items()}
    out = run(args=none[0], steps=none[1], **ON); assert out.labels.tolist() == [ARGON39, DARK] and len(out.waveforms.adc) == 0
    dim = [pos, photons * 0, t, label]
    out = run(args=dim, argon39=True, dark_rate_hz=RATE); assert out.labels.tolist() == [*interactions, ARGON39, DARK] and len(out.waveforms.adc) == 0
    out = run(args=dim, cherenkov=True); print("Cherenkov light alone:", len(out.photoelectrons.t), "photoelectrons"); assert len(out.photoelectrons.t)
    print("steps of labels -1 and -2 make no light; events without steps and without light have empty groups")

    # the names must be there, and only they
    lacking = lambda *names: {k: v for k, v in steps.items() if k not in names}
    for on, given in [({}, lacking("pdg")), (dict(cherenkov=True), {"pdg": steps["pdg"]}), *((dict(cherenkov=True), lacking(k)) for k in COLUMNS), ({}, steps | dict(energy=t)), ({}, steps | dict(pdg=steps["pdg"][:-1])), (dict(cherenkov=True), steps | dict(p=None))]:
        try: run(steps=given, **on)
        except ValueError as e: message = str(e)
        else: raise AssertionError((on, [*given]))
    assert run(steps={"pdg": steps["pdg"]}).labels.tolist() == interactions
    sim = None; torch.cuda.empty_cache()
    for bad in (dict(cherenkov=True), dict(argon39=True), dict(quenching=True), *(dict(physical=True) | x for x in (dict(tracer=object()), dict(efficiency=0.12), dict(wavelength=450.0), dict(jitter=0.1), dict(changes=()), dict(changes=("known_medium",))))):
        assert T.raises(lambda: Simulator(detector, **bad)), bad
    print("refused: a column that is missing, unknown, None or too short; Cherenkov light, argon-39 or quenching without the physical mode; a tracer, efficiency, wavelength, charge spread or GOOP's draws with it")

    sim = Simulator(detector, seed=9, physical=True, changes=waveform.CHANGES, **ON)  # the transport without its switches
    assert sim.tracer.changes == () and sim.changes == {*waveform.CHANGES}
    slow = sim.simulate(*args, event=3, photoelectrons=True, **steps)
    n = [len(x.photoelectrons.t) for x in (every, slow)]; z = (n[0] - n[1]) / sum(n)**0.5
    print(f"without the transport's switches: {n[1]} photoelectrons, with them {n[0]} ({z:+.1f} sigma)"); assert abs(z) < LIMIT

    events = {3: every, 4: other}
    keep = dict(seed=9, key=sim.key, changes=sim.changes, physical=True, cherenkov=True, argon39=True, dark_rate=RATE)
    with tempfile.TemporaryDirectory() as folder:
        with files.Writer(f"{folder}/x.h5", sim.n_channels, **keep) as f:
            for i in 3, 4: f.write(i, events[i].labels, *events[i].waveforms)
            assert T.raises(lambda: f.write(9, out.labels, *out.waveforms))  # no backgrounds in it
        with files.Reader(f"{folder}/x.h5") as f:
            for place, i in enumerate((3, 4)):
                e, w = events[i], events[i].waveforms
                got = f.read(place)
                assert (got["labels"] == e.labels.numpy()).all() and all(got[k].tobytes() == getattr(w, k).numpy().tobytes() for k in ("adc", "offsets", "t0_ns", "pmt_id", "chunks", "pe_counts"))
                for l in ARGON39, DARK:
                    one = f.read(place, l, dark=l == DARK, argon39=l == ARGON39)
                    assert one["labels"].tolist() == [l] and (one["adc"] == groups(e)[l][0].numpy()).all()
                assert f.read(place, dark=False, argon39=False)["labels"].tolist() == interactions
                window = 0, 100_000
                quiet, noisy = ([f.view(place, window=window, noise=level, **k)["adc"].astype(int) for k in ({}, dict(argon39=False), dict(dark=False))] for level in (0, None))
                free = np.all([(q > 0) & (q < 32767) & (n > 0) & (n < 32767) for q, n in zip(quiet, noisy)], 0)
                noise = [(n - q)[free] for q, n in zip(quiet, noisy)]
                assert all((x == noise[0]).all() for x in noise) and noise[0].std() > 1 and not (quiet[0] == quiet[1]).all() and not (quiet[0] == quiet[2]).all()
                print(f"file, event {i}: {len(got['adc']):,d} samples, labels {got['labels'][-3:].tolist()} at the end, back bit for bit; the noise of {free.sum():,d} samples (rms {noise[0].std():.2f} ADC) the same with and without the backgrounds")
    print("all passed on", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    edges(sys.argv[1])
