# The physical mode

An option of the simulator, off by default: optical constants by wavelength, and light that GOOP's optics leaves out.

```python
sim = Simulator(detector, seed=SEED, physical=True, cherenkov=True, argon39=True, dark_rate_hz=2000.0)
out = sim.simulate(pos, photons, t, label, event=i, pdg=pdg, mass=mass, de=de, dx=dx, p=p, theta=theta, phi=phi)
```

- `detector` is the one that chroma-lar builds. The mode replaces the constants of its materials and surfaces and coats the PMT windows; the geometry stays. A material or surface that it does not know is an error.
- `cherenkov`, `argon39`, `quenching` and `dark_rate_hz` are independent of each other. The first three need `physical=True`.
- The steps need the particle, `pdg` (PDG code). Cherenkov light also needs mass (MeV), de (MeV), dx (mm), p (MeV/c), theta and phi of each step, as in edep-sim's step files. Do not merge steps into voxels for it.
- Cherenkov light belongs to the interaction of its step. Argon-39 is a group of its own with the label -2, the dark counts one with -1.

## What is in it

| | GOOP's optics | physical mode |
|---|---|---|
| optical constants | one per material | by wavelength, from the codes of LArSoft and SBND and from publications |
| scintillation light | 450 nm | the measured line, 118 to 146 nm, peak at 126.8 nm (Heindl et al., arXiv 1511.07718) |
| PMT window | bare | coated with TPB: ultraviolet light is absorbed there and emitted at 425 nm in any direction, half of it away from the PMT; 70% of blue light passes the coating |
| speed | c/n | group velocity (Babicz et al., arXiv 2002.09346) |
| part of the photons that is traced | 0.12 | 0.251, so that a window gives 0.12 photoelectrons per photon at 128 nm and normal incidence (Bonesini et al., arXiv 1807.07123) |
| fast fraction of the scintillation light | 0.30 | by particle: electron 0.27, muon and pion 0.23, proton 0.29, alpha 0.56 (LArSoft) |
| TPB delay | every photon | once for each photon that the coating converted: all scintillation light, 80% of the Cherenkov light |
| charge of one photoelectron, relative standard deviation | 0.10 | 0.22 |
| scintillation photons of a step | the input's | the input's; with `quenching=True` times the factor below |

Every constant and its source: [`optics.py`](../optics.py), [`light.py`](../light.py).

**Scintillation quenching**, `quenching=True`: multiplies each step's mean number of scintillation photons by 0.71 (protons, other baryons, d, t; SBND's `QProton`) or 0.43 (He-3, alphas, heavier nuclei; LArSoft's default `QAlpha`); 1 for all other particles. The input's photon number must not contain such a factor already. Off by default, because published light yields correspond to factors nearer to 1: about 0.75 for alphas, 0.78 to 0.92 for protons below 40 MeV by our calculation; ICARUS and DUNE leave protons at 1. Use it to see how much this uncertainty matters.

**Argon-39** decays in the argon of chroma-lar's drift volumes, and **dark counts**, fill the time from 10 us before the event's first photoelectron to 10 us after its last. Neither changes the event's light. A single step with very late light stretches this window: about 0.2 s of computing per second of event.

## What it changes

Mean of 50 simulated events, each with about 20 vertices of randomly drawn particles (e, mu, pi, gamma, p), wire / pixel detector:

| | GOOP's optics | physical mode |
|---|---|---|
| scintillation photoelectrons per event | 1.82e6 / 1.21e6 | 3.92e5 / 4.08e5: x 0.216 / 0.337 |
| the same with `quenching=True` | | x 0.92 of that |
| Cherenkov light | | 2.0 / 2.2% of the scintillation light |
| argon-39 | | 0.24 / 0.25% |
| dark counts at 2 kHz | | 0.10 / 0.10% |
| first photoelectron of 100 MeV at 2 m | 10.9 / 10.7 ns | 15.8 / 15.6 ns |

## How it was checked

Against an independent, slow simulation of the same events, in which TriChroma traces the ultraviolet and then the blue light, numpy draws the rest from its own formulas and GOOP makes the waveforms. The tables of constants and argon-39's spectrum are shared. Photoelectrons, times, charges and waveforms agree within the statistical errors, 0.05 to 0.08% for the amount of light. That tests the code, not the constants: nothing here has been compared with data.

## Good to know

- **The amount of light** rests on the 0.12 above, for which the measurement allows up to 0.15 while SBND's public simulation uses 0.039 (an effective value that includes a mesh in front of its PMTs), and on the input's photons per MeV. The factor is defined for light that starts 5 mm in front of a window; defined at the window, or simulated in vacuum where it was measured, all light would be 0.3 to 0.5% less.
- The two modes share no random numbers, also for the same seed. With quenching, the photons differ from the first proton on; Cherenkov light gets other random numbers when argon-39 is on. Compare means, not single photons.
