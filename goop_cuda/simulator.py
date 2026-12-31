"""A whole event: energy deposits -> photon transport -> photoelectrons -> digitized waveforms per interaction, as GOOP's production makes them
(OpticalSimulator.simulate with stitched=True, subtract_t0=True). The tracer and the waveform maker are separate parts that can be exchanged.

    sim = Simulator(detector, seed=1)
    out = sim.simulate(pos, n_photons, t_step, labels, event=17)
    out.interactions[0]        # label, adc, offsets, t0_ns, pmt_id, pe_counts

The physical mode (docs/PHYSICAL.md) has the optics of optics.py, the fast fraction of each step's particle
and the coating's delay for the light that the coating converted:
    sim = Simulator(detector, seed=1, physical=True, cherenkov=True, argon39=True)
    out = sim.simulate(pos, n_photons, t_step, labels, event=17, pdg=pdg, mass=mass, de=de, dx=dx, p=p, theta=theta, phi=phi)
Cherenkov light belongs to the interaction of its step. Argon-39 is a group of its own, after the interactions and before the dark counts, with the label ARGON39.

With `dark_rate_hz` the PMTs' dark counts are one more group, the last, with the label -1. They are drawn once per event, uniform in PMT and in time, from one
pulse length + 1 ns before the event's first photoelectron to as long after its last: every sample of the event's waveforms then has the dark counts that reach it.
An event without photoelectrons has no such window: its dark group is there and empty. Argon-39 fills the same window, by the same rule; "the event's photoelectrons" are those of its
interactions, so neither background changes the other, nor the scintillation light. (Cherenkov light gets other random numbers when argon-39 is on.)

Random numbers: (seed, event) and the detector's mesh fix them all, on any day and in any order of events, on the same kind of GPU.
So the pair must be unique over a campaign: two events with the same one have the same dark counts and the same random numbers for their light. Not an index that starts
again at 0 in every input file under one seed; docs/FILES.md says how to choose.
`key` is 32 bits made of the mesh, the seed and the mode; one mesh never has the same key for two seeds, and two readouts, or the two modes, of one
seed have different keys (up to chance, 2^-32).
    transport           Philox, key = key, counter = (event + 1) * 2^40 + photon, step, block (transport; block 0 of step 2^32 - 1 makes the photon)
    photons per step    the same, counter = (event + 1) * 2^40 + source, 2^32 - 1, 1 + trial  (transport)
    Cherenkov photons   Philox, key = 2^62 + event * 2^32 + key, counter = trial, step        (light)
    which of them count torch's Philox, key = 2^63 + 2^62 + event * 2^32 + key
    delay and charge    Philox, key = 2^63 + event * 2^32 + key, counter = photoelectron
    dark counts         numpy's Philox4x64, key = 2^64 + event * 2^32 + key
    argon-39's decays   numpy's Philox4x64, key = 2^65 + event * 2^32 + key                   (light)
    electronic noise    numpy's Philox4x64, key = 2^65 + 2^64 + event * 2^32 + key, counter = (2^32 + tick) // 8, PMT  (files)
In one simulation the keys never coincide: from the third row on they differ in the bits 62 to 65, that of the first two is below 2^32. An event's interactions are
traced and drawn together, their photons and photoelectrons numbered through, so they share no number either."""
import functools
import zlib
from typing import NamedTuple

import numpy as np
import torch

from . import light, optics, transport, waveform

DARK, ARGON39 = -1, light.ARGON39  # the labels of the dark counts and of the decays' light, -2
COLUMNS = "pdg", "mass", "de", "dx", "p", "theta", "phi"


class Photoelectrons(NamedTuple):
    """Ordered by step, PMT and time of flight; then argon-39 by decay, Cherenkov light by photon, dark counts."""
    t: torch.Tensor        # float64, ns after the event's first step, delays included
    charge: torch.Tensor   # float32
    channel: torch.Tensor  # int32
    group: torch.Tensor    # int32, index into Event.labels


class Event(NamedTuple):
    labels: torch.Tensor                    # of the interactions, ascending; then ARGON39 and DARK, if they are on
    interactions: list                      # per interaction a dict of what GOOP saves, views of `waveforms`
    waveforms: waveform.Waveforms           # all interactions end to end
    photoelectrons: Photoelectrons | None   # if asked for


class Sources(NamedTuple):
    """What the physical mode knows of its light: a row for each step, then for each decay of argon-39, then for each Cherenkov photon."""
    start: torch.Tensor   # float64, ns after the event's first step
    group: torch.Tensor   # int32
    fast: torch.Tensor    # fraction of its scintillation light that is fast
    birth: torch.Tensor   # wavelength at birth; of scintillation light the longest that it has
    stages: torch.Tensor  # uint8: the delays of its light, but for the coating's


def _only(pe, those):
    k = those.nonzero().flatten()
    return Photoelectrons(*(x[k] for x in pe))


class Simulator:
    def __init__(self, detector, seed=0, tracer=None, waveforms=waveform.waveforms, changes=None, efficiency=None, wavelength=None, max_steps=1000,
                 delays=waveform.Delays(), jitter=None, pulse=waveform.Pulse(), pedestal=29490.0, n_bits=15, dark_rate_hz=0.0, physical=False, cherenkov=False, argon39=False, quenching=False):
        """`detector`: any flattened Chroma detector. `tracer`: an object with trace(pos, n) -> flight, channel, source, whose numbers follow from its
        attributes `seed` and `calls`; None for our own. `changes`: the names of the switches that are on, each for the part that knows it (its CHANGES); None for all, () for none.
        A given tracer keeps its own; the attribute `changes` names them too.
        `efficiency`, `wavelength`, `jitter`: 0.12, 450 nm and 0.1 unless given. The physical mode takes its own from optics.py. `dark_rate_hz`: per PMT.
        `physical`: `detector` is still the one that chroma-lar builds; this gives it the physical constants. `cherenkov` and `argon39` add that light.
        `quenching`: multiplies the mean number of scintillation photons of each step by 0.71 (protons, other baryons, d, t) or 0.43 (He-3, alphas, heavier nuclei): SBND's QProton and LArSoft's QAlpha. Published yields correspond to factors closer to 1 (light.quenching)."""
        given = [k for k, x in dict(tracer=tracer, efficiency=efficiency, wavelength=wavelength, jitter=jitter).items() if x is not None]
        if physical and given:
            raise ValueError(f"the physical mode has its own {', '.join(given)}")
        if (cherenkov or argon39 or quenching) and not physical:
            raise ValueError("Cherenkov light, argon-39 and quenching need the physical mode")
        ours = transport.CHANGES if tracer is None else ()
        self.changes = {*waveform.CHANGES, *ours} if changes is None else set(changes)
        if unknown := self.changes - {*waveform.CHANGES, *ours}:
            raise ValueError(f"unknown changes {sorted(unknown)}" + (" (a given tracer has its own)" if tracer else ""))
        if physical and "own_draws" not in self.changes:
            raise ValueError("GOOP's draws (without own_draws) have one fast fraction for all light and always the coating's delay: not for the physical mode")
        if not 0 <= seed < 2**32:
            raise ValueError("the seed has 32 bits")
        if not 0 <= dark_rate_hz < np.inf:
            raise ValueError(f"a dark rate of {dark_rate_hz} Hz")
        self.seed, self.physical, self.cherenkov, self.argon39, self.quenching = seed, physical, cherenkov, argon39, quenching
        self.key = zlib.crc32(b"physical" if physical else b"", zlib.crc32(detector.mesh.vertices.tobytes(), seed))
        if physical:
            detector, efficiency, wavelength, jitter = optics.physical(detector), optics.SOURCE_FACTOR, optics.LINE, optics.CHARGE_SPREAD
        efficiency, wavelength, jitter = (usual if x is None else x for x, usual in ((efficiency, 0.12), (wavelength, 450.0), (jitter, 0.1)))
        self.tracer = tracer or transport.Tracer(detector, wavelength=wavelength, max_steps=max_steps, changes=self.changes & {*ours})
        self.changes |= {*getattr(tracer, "changes", ())}  # what the file will say
        self.waveforms = functools.partial(waveforms, pulse=pulse, pedestal=pedestal, n_bits=n_bits, changes=self.changes & {*waveform.CHANGES})
        self.n_channels, self.efficiency, self.delays, self.jitter = detector.num_channels(), efficiency, delays, jitter
        self.dark_rate_hz, self.reach = dark_rate_hz, waveform.duration(pulse) + 1  # chunks begin and end on whole ns

    @torch.no_grad()
    def photoelectrons(self, pos, n_photons, t_step, labels, event, **steps):
        """-> Photoelectrons and the groups' labels, on the GPU. Steps with a label below 0 make no light. `steps`: see `simulate`."""
        if not 0 <= event < 2**23 - 1:  # the tracers have photon numbers for 2^23 - 1 calls
            raise ValueError("event numbers go from 0 to 2^23 - 2")
        if unknown := steps.keys() - {*COLUMNS}:
            raise ValueError(f"unknown columns {sorted(unknown)}; there are {COLUMNS}")
        needed = COLUMNS if self.cherenkov else COLUMNS[:1] if self.physical else ()
        if missing := [k for k in needed if steps.get(k) is None]:
            raise ValueError(f"{'Cherenkov light' if self.cherenkov else 'the physical mode'} needs {', '.join(missing)} of each step")
        pos, n_photons, t_step, labels, *columns = (torch.as_tensor(x, device="cuda") for x in (pos, n_photons, t_step, labels, *(steps[k] for k in needed)))
        steps = dict(zip(needed, columns))
        if wrong := [k for k, x in steps.items() if x.shape != labels.shape]:
            raise ValueError(f"{', '.join(wrong)}: not one number for each of the {len(labels)} steps")
        real, C = labels >= 0, self.n_channels
        start = t_step.double() - t_step.min() if len(t_step) else t_step.double()
        interactions = labels[real].unique()
        group, G = torch.searchsorted(interactions, labels, out_int32=True), len(interactions)
        self.tracer.seed, self.tracer.calls = self.key, event
        # the constant efficiency thins the photons before they are traced, as in GOOP's ChromaTOFSampler
        n = torch.where(real, n_photons.float() * self.efficiency, 0.0)
        if self.physical:
            pos, n, photons, made = self._physical(pos, n, start, torch.where(real, group, -1), G, steps, event)
            start, group = made.start, made.group
            flight, channel, source, wavelength = self.tracer.hits(pos, n, photons)
            line = (source.long() * C + channel) << 1 | (wavelength > made.birth[source])  # the coating makes light longer, and nothing else changes it
        else:
            flight, channel, source = self.tracer.trace(pos, n)
            line = source.long() * C + channel
        # Hits come in the order in which threads found them. Sorted, the same event gets the same delays every time; hits that tie are the same.
        bits = (len(start) * C << self.physical).bit_length()
        if bits > 32:
            raise ValueError(f"{len(start)} sources and {C} channels do not fit into the sort key")
        key = waveform.sort(line << 31 | flight.view(torch.int32), None, 31 + bits)[0]
        flight, line, own = (key & 0x7FFFFFFF).int().view(torch.float32), key >> 31, {}
        if self.physical:
            converted, line = (line & 1).byte(), line >> 1
        source = line // C
        if self.physical:
            own = dict(fast=made.fast[source], stages=made.stages[source] + converted * waveform.SHIFTER)

        seed = 1 << 63 | event << 32 | self.key
        if "own_draws" in self.changes:
            delay, charge = waveform.draw(len(key), seed, self.delays, self.jitter, **own)
        else:
            torch.cuda.manual_seed(seed)
            delay, charge = waveform.goop_draw(len(key), self.delays, self.jitter)
        pe, more = Photoelectrons(start[source] + flight + delay, charge, (line - source * C).int(), group[source]), []
        if self.cherenkov:  # scintillation light always counts
            random, birth = torch.rand(len(key), device="cuda", generator=torch.Generator("cuda").manual_seed(3 << 62 | event << 32 | self.key)), made.birth[source]
            pe = _only(pe, random < light.detected(birth, torch.where(converted > 0, optics.BLUE, birth)))
        if self.argon39 or self.dark_rate_hz:
            first, last = self._window(pe.t[pe.group < G] if self.argon39 else pe.t)
        if self.argon39:
            pe, more = _only(pe, (pe.group < G) | (first < pe.t) & (pe.t < last)), [ARGON39]
        if self.dark_rate_hz:
            pe = Photoelectrons(*map(torch.cat, zip(pe, self._dark_counts(first, last, event, G + len(more)))))
            more.append(DARK)
        return pe, torch.cat([interactions, interactions.new_tensor(more)]) if more else interactions

    def _physical(self, pos, n, start, group, G, steps, event):
        """The light of the physical mode -> places and photons of the isotropic sources and the list of Cherenkov photons, for the tracer, and Sources. `group`: -1 for steps without light."""
        def isotropic(start, group, pdg):
            return Sources(start, group, light.fast_fraction(pdg), torch.full_like(pdg, float(self.tracer.wavelength.max()), dtype=torch.float32), torch.full_like(pdg, waveform.SCINTILLATION, dtype=torch.uint8))
        if self.quenching: n = n * light.quenching(steps["pdg"].int())
        rows, photons, lit = [isotropic(start, group, steps["pdg"].int())], None, start[n > 0]
        if self.cherenkov:
            step = torch.arange(len(group), dtype=torch.int32, device="cuda")
            h = light.cherenkov(light.Steps(pos, start, label=torch.where(group < 0, -1, step), **steps), self.key, event)
            photons = h.pos, h.dir, h.pol, h.wavelength, torch.zeros_like(h.wavelength)
            rows.append(Sources(h.t, group[h.label], torch.zeros_like(h.wavelength), h.wavelength, torch.zeros_like(h.label, dtype=torch.uint8)))
            lit = torch.cat([lit, start[h.label]])
        if self.argon39:
            first, last = self._window(lit)  # a step without light may be at any time
            late = 20 * max(tau for mixture in self.delays[:2] for _, tau in mixture)  # one delay in 5e8 is longer: the window of the photoelectrons is not known yet
            d = light.argon39(self.key, event, first - late, last + late)
            pos, n = torch.cat([pos, d.pos]), torch.cat([n, d.photons * self.efficiency])
            rows.insert(1, isotropic(d.t, torch.full((len(d.t),), G, dtype=torch.int32, device="cuda"), torch.full((len(d.t),), 11, dtype=torch.int32, device="cuda")))  # as the tracer numbers its sources
        return pos, n, photons, Sources(*map(torch.cat, zip(*rows)))

    def _window(self, t):
        """The time that dark counts and argon-39 fill, given the interactions' photoelectrons."""
        if not len(t): return 0.0, 0.0
        first, last = torch.stack(t.aminmax()).tolist()
        return first - self.reach, last + self.reach

    def _dark_counts(self, first, last, event, group):
        """-> Photoelectrons: a Poisson process of constant rate in each PMT. Its number comes from numpy, because torch.poisson is not exact on a GPU."""
        random = np.random.Generator(np.random.Philox(key=1 << 64 | event << 32 | self.key))
        n = random.poisson(self.dark_rate_hz * 1e-9 * (last - first) * self.n_channels)
        t, charge, channel = random.uniform(first, last, n), random.normal(1.0, self.jitter, n).astype(np.float32), random.integers(self.n_channels, size=n, dtype=np.int32)
        return Photoelectrons(*(torch.from_numpy(x).cuda() for x in (t, charge, channel, np.full(n, group, np.int32))))

    def digitize(self, pe, n_groups, **options):
        """Photoelectrons -> Waveforms on the GPU; `options` for `waveforms`."""
        return self.waveforms(pe.t, torch.zeros_like(pe.charge), pe.channel, pe.group, n_groups, self.n_channels, delays=None, weight=pe.charge, **options)

    def simulate(self, pos, n_photons, t_step, labels, event, photoelectrons=False, **steps):
        """`pos` [N, 3] mm, `n_photons` [N] made there, `t_step` [N] ns, `labels` [N] the interaction of each step -> Event on the CPU.
        `event`: its number, for the random numbers. `steps`: more columns [N] by name, as in light.Steps; the physical mode needs `pdg`, Cherenkov light all of COLUMNS."""
        pe, labels = self.photoelectrons(pos, n_photons, t_step, labels, event, **steps)
        to_cpu = waveform.ToCPU()
        w, labels = self.digitize(pe, len(labels), to_cpu=to_cpu), labels.cpu()
        out = Event(labels, [dict(label=l, **x) for l, x in zip(labels.tolist(), w.split())], w, Photoelectrons(*(x.cpu() for x in pe)) if photoelectrons else None)
        to_cpu.wait()  # until here the samples were on their way
        return out
