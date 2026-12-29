# GOOP: GPU-Optimized Optical Propagation

GPU-accelerated optical simulation for LArTPCs: energy-deposit steps in, per-PMT waveforms out
(photon library lookup → scintillation / TPB / TTS delays → SER convolution → optional noise and
digitization). A differentiable mode gives gradients with respect to positions and photon counts.

## Install

```bash
git clone --recursive https://github.com/CIDeR-ML/goop.git goop
cd goop
git submodule update --init --recursive   # if cloned without --recursive

conda env create -f environment.yml
conda activate goop

export PYTHONPATH="$PWD:$PWD/jaxtpc:${PYTHONPATH:-}"
python production/preflight.py --skip-assets --skip-gpu
```

## Production run

```bash
python production/run_batch.py \
    --run-config production/configs/portable_template.yml \
    --data /path/to/edepsim_input.h5 \
    --plib-path /path/to/compressed_photon_library.h5 \
    --outdir /path/to/goop_outputs \
    --events 10
```

Options, run configs and Slurm usage: [`production/README.md`](production/README.md).

## Python

```python
import torch
from goop import OpticalSimConfig, OpticalSimulator, SERKernel, create_default_tof_sampler
from goop.delays import ScintillationBiexponentialDelay, TPBExponentialDelay, TTSDelay

config = OpticalSimConfig(
    tof_sampler=create_default_tof_sampler(device="cuda:0"),
    delays=[ScintillationBiexponentialDelay(), TPBExponentialDelay(tau_ns=20.0), TTSDelay(fwhm_ns=2.4)],
    kernel=SERKernel(device=torch.device("cuda")),
    tick_ns=1.0,
)
sim = OpticalSimulator(config)

# pos (N, 3) mm, n_photons (N,), t_step (N,) ns -- torch tensors or JAX arrays
wf = sim.simulate(pos, n_photons, t_step)          # SlicedWaveform; wf.deslice() for a dense one
wf.attrs["pe_counts"]                              # detected PE per PMT
```

**Differentiable mode:** put the delays into the kernel and call with `stochastic=False`;
gradients flow from `pos` and `n_photons` to the waveform.

```python
from goop import Response, ScintillationKernel, TPBExponentialKernel, TTSKernel
from goop.delays import Delays

dev = torch.device("cuda")
config = OpticalSimConfig(
    tof_sampler=create_default_tof_sampler(device="cuda:0"),
    delays=Delays([]),
    kernel=Response(kernels=[ScintillationKernel(device=dev), TPBExponentialKernel(device=dev),
                             TTSKernel(device=dev), SERKernel(duration_ns=2000.0, device=dev)],
                    tick_ns=1.0, device=dev),
    device="cuda", tick_ns=1.0, gain=-45.0,
)
sw = OpticalSimulator(config).simulate(pos, n_photons, t_step, stochastic=False)
sw.adc.pow(2).sum().backward()
```

## The same light in CUDA: `goop_cuda`

[`goop_cuda/`](goop_cuda/README.md) traces every photon like the `chroma` sampler and makes the same digitized waveforms per interaction, in 0.05 to 0.09 s per event on an A100 instead of 1.1 to 1.2 s. Options: optics by wavelength, Cherenkov light, argon-39, dark counts. It writes compressed files of its own format. No photon library, no gradients. Whole productions: [`production/cuda/README.md`](production/cuda/README.md).

## Photon-timing samplers

| Factory | What it reads | `--sampler` |
|---|---|---|
| `create_default_tof_sampler` | PCA-compressed photon library, trilinear lookup | `lut` (default) |
| `create_quantile_tof_sampler` | quantile photon library, read lazily from disk | `quantile_lut` |
| `create_siren_tof_sampler` | pre-trained quantile SIREN (sirentv q3, t0-aligned by default) | `siren` |
| `create_chroma_tof_sampler` | no library: TriChroma propagates every photon | `chroma` |

Default file paths for NERSC and s3df live in `goop/sites.py` (site auto-detected, or
`GOOP_SITE=nersc|s3df`). Override any entry with an environment variable `GOOP_<KEY>`
(e.g. `GOOP_Q3_T0ALIGN_CKPT_DIR=/my/run`) or the factory's keyword argument. When comparing the quantile
LUT with a SIREN, pass `create_quantile_tof_sampler(siren=siren)` so both use the same quantile grid.

Full walkthrough: [`notebooks/minimal_example.ipynb`](notebooks/minimal_example.ipynb).

## Tests

```bash
pytest tests/ -q
# without pytest-benchmark installed:
pytest tests/ -q -o addopts="" --ignore=tests/test_real_edepsim_bench.py
# leave out goop_cuda's, which take about 20 minutes on a GPU
pytest tests/ -q -o addopts="" --ignore=tests/test_real_edepsim_bench.py --ignore=tests/test_goop_cuda.py
```
