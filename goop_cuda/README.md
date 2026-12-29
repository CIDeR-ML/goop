# goop_cuda

The light of a liquid-argon detector on one GPU, in CUDA: energy deposits in, each interaction's digitized PMT waveforms out. It does what GOOP does with its `chroma` sampler (TriChroma propagates every photon, then delays, single-photoelectron response, digitization), in 0.05 to 0.09 s per event where GOOP takes 1.1 to 1.2 s. It stands beside `goop/`, which it neither needs nor changes. It has no photon library, no gradients and no `SirenTOFSampler`.

## Requirements

- an NVIDIA GPU with 11 GB (tested: RTX 2080 Ti, A100)
- the environment of [`environment.yml`](../environment.yml): PyTorch, chroma-lar with the TriChroma that it pins, h5py, scipy
- `nvcc` and `g++` on `PATH`, with the headers of cuRAND and CUB; the environment has all of it, a full CUDA toolkit too. The kernels and the file coder are compiled at first use, one library per GPU architecture, detector type and set of options, into `build/` of this repository; `GOOP_CUDA_BUILD=/other/folder` puts them elsewhere. The first event of a new combination therefore takes a minute or more. Tested with this environment (PyTorch 2.5.1, CUDA 12.1, g++ 11.4) and with PyTorch 2.13 and CUDA 12.9.

Reading files (`goop_cuda.files.Reader`) needs numpy, h5py and g++, no GPU.

## An event

```python
import sys; sys.path[:0] = [".", "tests/cuda"]   # from the repository's root
from chroma_lar.geometry import build_detector_from_config
from events import event                         # a made-up event; put your own arrays here
from goop_cuda.simulator import Simulator

detector = build_detector_from_config("detector_config_reflect_reflect3wires", flatten=True)   # wire; pixel: detector_config_pixel
sim, x = Simulator(detector, seed=1), event(0)
out = sim.simulate(x["pos"], x["photons"], x["t"], x["label"], event=0)
print(out.interactions[0]["adc"], out.waveforms.pe_counts.sum())
```

`pos` [N, 3] in mm, `photons` [N] scintillation photons made in each step, `t` [N] in ns, `label` [N] the interaction (steps with a label below 0 make no light); numpy arrays or tensors. `out.interactions` has a dict per interaction with GOOP's fields `label`, `adc`, `offsets`, `t0_ns`, `pmt_id`, `pe_counts`.

**Random numbers.** The seed, `event` and the detector fix them all, whatever was simulated before. So each pair (seed, event) must occur once in a campaign; events go from 0 to 2^23 - 2.

**Whole productions**, one file per edep-sim job: [`production/cuda/README.md`](../production/cuda/README.md).

## The two modes

| `Simulator(...)` | default | |
|---|---|---|
| (nothing) | | GOOP's optics, as in `production/configs/doraemon_wire.yml` and `doraemon_pixel.yml`: light of 450 nm, one constant per material, a detection efficiency of 0.12 applied to the number of photons |
| `physical=True` | off | optics by wavelength: argon's scintillation line at 128 nm, PMT windows coated with wavelength shifter, group velocity, fast fraction by particle ([`docs/PHYSICAL.md`](docs/PHYSICAL.md)). Steps need `pdg` |
| `cherenkov=True` | off | Cherenkov light, in the interaction of its step. Steps need `pdg, mass, de, dx, p, theta, phi` |
| `argon39=True` | off | light of argon-39's decays, a group of its own with the label -2 |
| `quenching=True` | off | scintillation quenching: multiplies each step's mean number of scintillation photons by 0.71 (protons, other baryons, d, t; SBND's `QProton`) or 0.43 (He-3, alphas, heavier nuclei; LArSoft's default `QAlpha`) |
| `dark_rate_hz=2000.0` | 0 | dark counts per PMT, a group of their own with the label -1; in either mode |

Cherenkov light, argon-39 and quenching need `physical=True`; anything else is a ValueError. The code and its comments call GOOP's optics "today's optics". `max_steps`, `delays`, `pulse`, `pedestal`, `n_bits` are GOOP's, with the values of its production.

## Switches

What differs from TriChroma and GOOP has a switch each. All are on by default; `changes=()` turns all off, `changes={"known_medium", ...}` names those that are on, `sim.changes` says which ran.

| switch | instead of | effect on the result |
|---|---|---|
| `fast_functions` | exact logarithm, sine, cosine | rounding, below 1e-6 |
| `surface_numbers` | a new block of random numbers at a surface: takes the two that the step has not used | the same distributions, other photons |
| `known_medium` | looking up the medium behind the end of each path: the photon remembers it | up to 3 photons in 10^7 end elsewhere |
| `own_draws` | torch's generators for delays and charges | the same distributions, other numbers |
| `recursion` | an FFT with the pulse as an array: an exact recursion for its three exponentials | rounding |
| `float64_times` | times in float32 | below 0.1 ns, more for late light |
| `no_grid` | times rounded down to 0.1 ns | light 0.05 ns later |

The first three belong to the transport, the others to the waveforms. The physical mode needs `own_draws`, `no_grid` needs `float64_times` and `recursion`.

**Repeatability.** The same input, seed, event and switches give the same bits on the same kind of machine. Without `recursion`, torch adds the charges in an order that varies: about 10 of 5e7 samples then differ by 1 ADC between two runs, in `goop_cuda` itself.

**TriChroma's bits.** With the transport's three switches off, a photon with the same start, number and seed ends with the same 14 words as in TriChroma's default engine: position, direction, polarization, wavelength, time, history, last triangle, number of steps. `tests/cuda/exact_transport.py` compares them; 4.7e9 photons in more than 200 detectors, 0 differences. That is a statement about the transport. A whole event is not the event of `goop`, since the two number their photons differently. TriChroma has no group velocity, so in the physical mode the times are compared with that table left out. With the switches on, the light in the wire and pixel detectors is the same within 0.02%.

## Speed

One A100, 50 events with a mean of 210,000 steps and 43 million traced photons, from steps on the GPU to samples in the computer's memory, mean in ms per event, each event seen once:

| | wire | pixel |
|---|---|---|
| GOOP's optics | 84 | 53 |
| the same, all switches off (median of 8 jobs on several A100 nodes, earlier version) | 107 | 64 |
| physical mode | 46 | 43 |
| physical mode with Cherenkov light, argon-39, dark counts | 52 | 47 |
| `goop` with the `chroma` sampler, GOOP's optics | 1194 | 1060 |

An RTX 2080 Ti takes 67 (wire) and 62 (pixel) in the physical mode. A new process needs 1 to 2 s more for its first event, without compiling.

## Files

```python
from goop_cuda.files import Reader, Writer

with Writer("events.h5", sim.n_channels, seed=1, key=sim.key, changes=sim.changes, dark_rate=sim.dark_rate_hz,
            physical=sim.physical, cherenkov=sim.cherenkov, argon39=sim.argon39, quenching=sim.quenching) as f:
    f.write(0, out.labels, *out.waveforms)      # event number, then what simulate gave
with Reader("events.h5") as f:
    f.labels(0)                                 # groups of the file's first event
    f.read(0)                                   # their samples as simulated: labels, adc, offsets, t0_ns, pmt_id, chunks, pe_counts
    f.read(0, 5, dark=False)                    # interaction 5 alone
    f.view(0)                                   # all groups summed, with electronic noise: what the PMTs record
```

About 2 MB per event (0.7 in the physical mode), lossless. **This is not GOOP's layout**: `production/load.py` and other readers of GOOP's files do not read it. [`docs/FILES.md`](docs/FILES.md) has the layout and the definition of the noise.

## Known limits

- **Detectors:** any flattened Chroma detector with Chroma's default and wavelength-shifting surfaces; other surface models are refused. `known_medium` needs a closed, convex solid around everything and solids that agree about the medium between them. It refuses what it finds to be otherwise, when the detector is built or, by counting photons, with a ValueError during an event; then use `changes=sim.changes - {"known_medium"}`. The physical mode knows chroma-lar's materials and surfaces only.
- **Same bits only on the same kind of machine.** chroma-lar builds the PMT's mesh with a sort that depends on the CPU: triangles move by up to 0.44 mm between CPU types, the light by up to 0.13%. The mesh also enters the random numbers' key. So compare bit for bit only between runs on one type of CPU and GPU, or give both codes one mesh, as the comparison with TriChroma does.
- **Absorption in argon with `fast_functions` off** (and in TriChroma): the free path comes from a random number of 23 bits. With GOOP's optics, where about 1 photon in 10^6 is absorbed in argon, 12% too few are. With the switch on the number is right within its error of 1%. Neither changes the detected light noticeably.
- **Time in wire on a busy node.** The samples are copied into the computer's memory. Where other jobs keep that memory busy, a wire event with GOOP's optics took up to 90 ms instead of 84.
- **Light yield of the physical mode** rests on constants that are measured with large errors, and 0.12 photoelectrons per photon at a coated window: [`docs/PHYSICAL.md`](docs/PHYSICAL.md). Nothing here has been compared with data.
- **Rounding:** each interaction's samples are rounded to whole ADC, as in GOOP. Sums over long stretches of dim light come out too large by about one photoelectron per chunk (`docs/FILES.md`).

## Tests

    pytest tests/test_goop_cuda.py -o addopts=""

on a GPU, about 20 minutes with compiling. Each script in `tests/cuda` also runs alone, for example with more photons:

    python tests/cuda/exact_transport.py --scene wire,random0-11 --photons 1e7

Two of its detectors need the PMT profiles from TriChroma's sources: `TRICHROMA=/path/to/trichroma` names a checkout.

## What is where

| | |
|---|---|
| `simulator.py` | the whole event; the table of random numbers |
| `transport/` | the photons: `transport.cu`, geometry, physics, the scene compiled from a Chroma detector |
| `optics.py`, `light.py` | constants of the physical mode with their sources; Cherenkov light, argon-39, quenching |
| `waveform.py`, `csrc/` | delays, chunks, pulses, digitization; kernels |
| `files/` | the event files and their coder |
| `build.py` | compiles and loads a kernel |
