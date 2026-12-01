# GOOP Production Pipeline

Batch optical simulation of particle events in a liquid argon TPC: jaxtpc photon generation followed by GOOP waveform production, producing structured HDF5 output with per-PMT SlicedWaveform data.

## Contents

```
production/
├── run_batch.py                 # Main batch simulation script
├── preflight.py                 # Clone/environment/input checks
├── slurm_array.sbatch           # Generic one-GPU Slurm array launcher
├── configs/
│   └── portable_template.yml    # Cluster-portable run config template
├── load.py                      # HDF5 load/decode functions
└── README.md                    # This file
```

## Usage

From the project root:

```bash
# Basic run (5 events, digitization on)
python3 production/run_batch.py --data events.h5 --events 5

# YAML run config; CLI flags can still override individual settings
python3 production/run_batch.py --run-config production/configs/out_full_prod.yml

# Full options
python3 production/run_batch.py \
    --data mpvmpr_20.h5 \
    --config jaxtpc/config/cubic_wireplane_config.yaml \
    --dataset myrun \
    --outdir output/ \
    --events 1000 \
    --events-per-file 100 \
    --n-bits 15 \
    --oversample 10 \
    --dark-noise \
    --baseline-noise-std 2.6
```

### CLI Flags


| Flag                                                 | Default                                                               | Description                                                                                                                         |
| ---------------------------------------------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `--run-config`, `--run-yml`, `--run-yaml`            | unset                                                                 | YAML file containing run defaults. CLI flags override values loaded from the file.                                                  |
| `--data`                                             | `out.h5`                                                              | Input HDF5 file: edep-sim output, or a jaxtpc step file (`sim_*_step_*.h5`; skips jaxtpc, needs `--label-key volume`)               |
| `--config`                                           | `jaxtpc/config/cubic_wireplane_config.yaml`                           | Detector geometry YAML                                                                                                              |
| `--dataset`                                          | `sim`                                                                 | Dataset name prefix for output files                                                                                                |
| `--outdir`                                           | `.`                                                                   | Output directory (creates `sensor_optical/` subdir)                                                                                         |
| `--start-event`                                      | 0                                                                     | Absolute source event index to start processing                                                                                     |
| `--events`                                           | all                                                                   | Number of events to process                                                                                                         |
| `--events-per-file`                                  | 1000                                                                  | Events per output HDF5 file                                                                                                         |
| `--label-key`                                        | `interaction`                                                         | Per-waveform label: `interaction`, `track`, `ancestor`, or `volume`                                                                 |
| `--n-bits`                                           | 15                                                                    | ADC bit depth                                                                                                                       |
| `--pedestal`                                         | `round(0.9 * (2^n_bits - 1))`                                         | ADC pedestal value                                                                                                                  |
| `--max-pe-per-pmt`                                   | 32768                                                                 | Gain is 2^n_bits / this (1.0: 25 ADC/PE)                                                                                                 |
| `--no-digitize`                                      | (digitize ON)                                                         | Disable ADC digitization                                                                                                            |
| `--dark-noise`                                       | off                                                                   | Enable dark noise                                                                                                                   |
| `--dark-noise-rate`                                  | 2000.0                                                                | Dark noise rate in Hz                                                                                                               |
| `--baseline-noise-std`                               | 0.0                                                                   | Gaussian baseline noise std                                                                                                         |
| `--ser-jitter-std`                                   | 0.1                                                                   | SER weight jitter std                                                                                                               |
| `--tick-ns`                                          | 1.0                                                                   | Output time bin width in ns                                                                                                         |
| `--oversample`                                       | 10                                                                    | Internal oversampling factor                                                                                                        |
| `--total-pad`                                        | 250,000                                                               | Max deposits per side (jaxtpc JIT shape)                                                                                            |
| `--response-chunk-size`                              | 50,000                                                                | jaxtpc response chunk size                                                                                                          |
| `--sampler`                                          | `lut`                                                                 | TOF sampler backend: `lut` (eager voxel LUT), `siren` (SIREN neural net) or `chroma` (every photon propagated by TriChroma)         |
| `--pca-lut-path`, `--plib-path`                      | `/sdf/data/neutrino/youngsam/compressed_plib_b04_quantile_log_n50.h5` | PCA photon-library HDF5 used by the LUT sampler, and as the PCA basis for SIREN                                                     |
| `--pmt-qe`                                           | 0.12                                                                  | PMT quantum efficiency passed to the TOF sampler                                                                                    |
| `--lut-n-simulated`                                  | 15,000,000                                                            | Number of simulated photons represented by the PCA LUT                                                                              |
| `--sampler-device`                                   | `cuda:0`                                                              | Device string passed to the TOF sampler                                                                                             |
| `--sampler-lazy` / `--no-sampler-lazy`               | eager                                                                 | Toggle lazy HDF5-backed LUT access                                                                                                  |
| `--sampler-interpolate` / `--no-sampler-interpolate` | interpolate                                                           | Toggle LUT interpolation                                                                                                            |
| `--voxel-dx`                                         | 0.0                                                                   | Voxelize input segments to a cubic grid of side length `dx` (mm) before goop simulate, performed per-label group. `0` disables.     |
| `--file-index-offset`                                | 0                                                                     | Output file index for the first produced file                                                                                       |
| `--overwrite` / `--no-overwrite`                     | no-overwrite                                                          | Replace existing output files only after a complete temporary-file write                                                            |
| `--skip-existing`, `--resume`                        | off                                                                   | Skip complete existing output files with matching source and event offset                                                           |
| `--workers`                                          | 2                                                                     | Number of save worker threads (0 = serial)                                                                                          |
| `--seed`                                             | 42                                                                    | Random seed                                                                                                                         |
| `--deterministic` / `--no-deterministic`             | off                                                                   | Deterministic torch/cuBLAS/XLA kernels: bitwise-reproducible output for the same input, seed, GPU model and software; slower        |
| `--align`                                            | off                                                                   | Align chunks when returning `List[SlicedWaveform]`                                                                                  |
| `--time-window-ns`                                   | disabled                                                              | Randomly place labels inside a time window and crop outside it. `0` or YAML `null` disables this.                                   |
| `--label-dist`                                       | All                                                                   | `All` simulates every label in each event. `Uniform`, `Poisson`, `HalfNormal`, or `Fixed` simulate a random/fixed subset of labels. |


### YAML Run Configs

Run configs are nested by subsystem. Components use an explicit `type` field,
and every sibling key is passed to that component constructor as a kwarg. Omit
`aux_photon_sources`, or set it to `[]`, for no dark noise or other auxiliary
photon sources.

For full-event production from an existing input file, use `label_dist: All`
and `time_window_ns: null` so the runner does not randomly subset interaction
labels or randomly reposition/crop deposits in time.

```yaml
sampler:
  type: lut
  plib_path: /sdf/data/neutrino/youngsam/compressed_plib_b04_quantile_log_n50.h5
  pmt_qe: 0.12
  n_simulated: 15000000
  lazy: false
  interpolate: true
  device: cuda:0

delays:
  enabled: true
  chain:
    - type: ScintillationBiexponentialDelay
      singlet_fraction: 0.3
      tau_singlet_ns: 6.0
      tau_triplet_ns: 1300.0
    - type: TPBTriexponentialDelay
    - type: TTSDelay
      fwhm_ns: 2.4
      apply_transit_time: true

aux_photon_sources:
  - type: DarkNoise
    rate_hz: 2000.0
```

Flat legacy keys are still accepted. For example, `pca_lut_path` / `plib_path`
map to `sampler.plib_path`, and `dark_noise: true` with `dark_noise_rate` maps
to a `DarkNoise` aux source.

`production/configs/out_full_prod.yml` is set up as a production-style preset.
Run it directly for a single contiguous shard:

```bash
python3 production/run_batch.py --run-config production/configs/out_full_prod.yml
```

To change one value for a specific invocation, add the normal CLI flag:

```bash
python3 production/run_batch.py \
    --run-config production/configs/out_full_prod.yml \
    --events 10 \
    --dataset debug_10
```

### Portable Cluster Setup

For a fresh clone on a different cluster, initialize submodules, create the
environment, point the portable template at local assets, and run preflight
before submitting production jobs:

```bash
git clone --recursive <repo-url> goop
cd goop

conda env create -f environment.yml
conda activate goop

python production/preflight.py \
    --run-config production/configs/portable_template.yml \
    --data /cluster/path/to/edepsim_input.h5 \
    --plib-path /cluster/path/to/compressed_photon_library.h5 \
    --outdir /cluster/path/to/goop_outputs
```

If the clone was made without `--recursive`, run:

```bash
git submodule update --init --recursive
```

The portable template intentionally contains invalid `/path/to/...`
placeholders. Either copy `production/configs/portable_template.yml` and edit
the paths, or leave it unchanged and pass per-cluster overrides through normal
CLI flags, `RUN_BATCH_EXTRA_ARGS`, or the preflight flags above.

Useful smoke checks:

```bash
# Check imports/config/path wiring without requiring data assets or a visible GPU.
python production/preflight.py --skip-assets --skip-gpu

# Check the real production assets and GPU visibility.
python production/preflight.py \
    --data /cluster/path/to/edepsim_input.h5 \
    --plib-path /cluster/path/to/compressed_photon_library.h5 \
    --outdir /cluster/path/to/goop_outputs
```

The runner is not installed as a package. Submit and run from the repo root, or
set `PYTHONPATH` to include both the repo root and `jaxtpc/`.

### Slurm Arrays

Use `production/slurm_array.sbatch` for non-overlapping Slurm shards. Each
array task computes:

```text
start_event = BASE_EVENT + SLURM_ARRAY_TASK_ID * EVENTS_PER_TASK
file_index_offset = FILE_INDEX_BASE + SLURM_ARRAY_TASK_ID * ceil(EVENTS_PER_TASK / EVENTS_PER_FILE)
```

Example 1M-event launch with 1000 events per task:

```bash
sbatch \
    --array=0-999 \
    --export=ALL,GOOP_ENV_SETUP=/path/to/setup-goop-env.sh,EVENTS_PER_TASK=1000,EVENTS_PER_FILE=1000,RUN_CONFIG=production/configs/portable_template.yml,RUN_BATCH_EXTRA_ARGS="--data /cluster/path/to/edepsim_input.h5 --pca-lut-path /cluster/path/to/compressed_photon_library.h5 --outdir /cluster/path/to/goop_outputs --dataset prod" \
    production/slurm_array.sbatch
```

The template exports `PYTHONPATH` for this source tree, disables JAX prealloc by
default, and runs `production/run_batch.py` with `--skip-existing`.
`GOOP_ENV_SETUP` can source the site-specific environment module or conda
activation. `PYTHON_BIN` defaults to `python` and can be overridden if the site
requires an absolute interpreter path. Existing files are skipped only when
`/config.attrs` report the expected source file, event count, and global event
offset. Incomplete or mismatched files fail fast; rerun those shards with
`--overwrite` after inspecting or removing the bad file.

### Full test_00_00_02 Run

Use `production/slurm_test_00_00_02_4a100.sbatch` to sweep the full
`/sdf/data/neutrino/doraemon/test_00_00_02/run_0027575715/` dataset with four
A100s. The launcher:

1. sorts the 100 `edepsim_*.h5` files
2. splits them across `--array=0-3`
3. runs one input file per `production/run_batch.py` invocation
4. keeps the output file index aligned with the source file index

Submission example:

```bash
sbatch \
    --export=ALL,GOOP_ENV_SETUP=/path/to/setup-goop-env.sh \
    production/slurm_test_00_00_02_4a100.sbatch
```

This preset uses `production/configs/test_00_00_02_pixel_full.yml`, so the
geometry, pixel LUT, dataset name, and output directory are fixed for the full
dataset pass.

## Pipeline

For each event, `run_batch.py` performs:

1. **Load** particle step data from HDF5 via `load_event`
2. **Light generation** via jaxtpc `process_event_light` — yields per-volume photon counts, positions (mm), and deposit times (us)
3. **Extract** GOOP inputs: `positions_mm`, `ceil(photons).int32`, `t0_us * 1000` (-> ns), per-deposit labels (interaction ID by default; configurable via `--label-key`)
4. **Voxelize** *(optional, when `--voxel-dx > 0`)* — bin segments per-label-group into a cubic grid of side length `dx` mm via `voxelize_labeled`. Photon counts are summed within each voxel; positions and times are photon-weighted means. 4. **Voxelize** *(optional, when `--voxel-dx > 0`)* — bin segments per-label-group into a cubic grid of side length `dx` mm via `voxelize_labeled`. Photon counts are summed within each voxel; positions and times are photon-weighted means. Empirically a `dx` of 10 mm results in 20x less point simulated but indistinguishable waveforms.
5. **Optical simulation** via GOOP `OpticalSimulator.simulate` — produces one `SlicedWaveform` per unique label value:
  - TOF sampling: eager voxel LUT (default, `--sampler lut`) or SIREN neural net (`--sampler siren`), which use the same PCA basis (50 components, quantile-log) and inverse-CDF photon-time draw; or TriChroma ray tracing (`--sampler chroma`)
  - Stochastic delays: scintillation (bi-exponential), TPB re-emission (tri-exponential), PMT TTS (Gaussian)
  - Optional dark noise injection
  - Histogramming into per-PMT time bins
  - FFT convolution with SER kernel (10 us duration)
  - Optional baseline noise + ADC digitization (15-bit, pedestal offset, saturation clamping)
6. **Save** per-label `SlicedWaveform` to HDF5 via `save_event_light`

### Label Keys

The `--label-key` flag controls how deposits are grouped into separate waveforms:


| Key           | Field                | Description                                   |
| ------------- | -------------------- | --------------------------------------------- |
| `interaction` | `interaction_ids`    | One waveform per interaction vertex (default) |
| `track`       | `track_ids`          | One waveform per GEANT4 particle track        |
| `ancestor`    | `ancestor_track_ids` | One waveform per primary shower ancestor      |
| `volume`      | synthetic            | One waveform per detector volume (east/west)  |


### TOF Sampler Choice

`--sampler lut` (default) loads the full PCA-compressed photon library into GPU memory at startup (~26 GB). Each sample lookup is a fast trilinear interpolation on the resident grid.

`--sampler siren` uses a pre-trained `PcaSiren` network that predicts the same `(visibility, t0, PCA coefficients)` tuple as the LUT, but on demand via a network forward — no resident voxel grid. Memory footprint drops from ~26 GB to ~500 MB; per-call cost is higher because every unique segment position pays a network forward. **Voxelization (`--voxel-dx`) helps SIREN much more than LUT** because it dramatically reduces the number of unique positions hitting the network (see Performance below).

`--sampler chroma` uses no photon library. Instead, TriChroma (Chroma's Triton backend) propagates every photon, after the PMT efficiency is applied, through a chroma-lar detector. `environment.yml` installs [chroma-lar](https://github.com/youngsm/chroma-lar) and the TriChroma it pins. `CHROMA_BACKEND` must be unset or set to `triton`. Its options go in the run config's `sampler:` section; anything left out takes the default shown here:

```yaml
sampler:
  type: chroma
  detector_config: detector_config_reflect_reflect3wires  # detector_config_pixel for the pixel TPC
  wavelength: 450.0
  pmt_qe: 0.12
  seed: 0
  photons_per_batch: 50000000
  max_steps: 1000
  device: cuda:0
```

Keep `detector_config` matched to `detector.config`, because nothing checks that they agree. Chroma's cost scales with the number of photons rather than segments, so `--voxel-dx` saves little. Each event's TriChroma draws follow that event's seed (`--seed` plus the event index), so an event's output does not depend on which events ran before it.

### Voxelization

`--voxel-dx FLOAT` (mm) bins input segments into cubic voxels before the simulate call. For each label group separately, segments at the same voxel index are merged: photon counts summed, positions and times averaged photon-weighted. Total photon yield is exactly preserved.

Reduction is ~15–20× at 20 mm. The simulator output is unchanged in expectation; the only cost is the spatial averaging of segments within a voxel (relevant if intra-voxel timing structure matters, which it generally doesn't at this voxel scale because per-photon delays add ~1 ns of TTS jitter on top).

## Output File Format

One file type per batch, split by `events_per_file`:

```
{dataset}_sensor_optical_{NNNN}.h5   — per-PMT optical waveforms (SlicedWaveform)
```

### Sensor File Schema

```
/config/
    attrs: dataset_name, source_file, n_events, global_event_offset,
           tick_ns, n_channels, gain, oversample, ser_jitter_std,
           baseline_noise_std, digitized, n_bits, pedestal,
           kernel_type, label_key, n_labels

/event_{NNN}/
    attrs: source_event_idx, n_labels
    adc         (N,) uint16            combined ADC samples of all simulated labels (if digitized)
                (N,) float32           raw signal (if not digitized)
    offsets     (K+1,) int64           CSR chunk boundaries
    t0_ns       (K,) float32           real-time origin per chunk (ns)
    pmt_id      (K,) int32             PMT channel index per chunk
    pe_counts   (C,) int32             PE count per PMT channel (all labels, plus dark noise)
    label_{id}/                        one per simulated label value
        pe_index    (M,) uint32        adc sample index of each 1 ns bin holding this label's PEs
        pe_count    (M,) uint32        PEs in that bin (before the SER and its gain jitter)
        pe_counts   (C,) int32         this label's PE count per PMT channel
        tpc_*                          the label's input segments (positions, photons, times, dE, PDG)
```

`load_event_light` returns the combined waveform with `attrs["label_pe"] = {label: (pe_index, pe_count, pe_counts)}`.
To get one label's PEs on the waveform grid: `torch.zeros(len(adc)).index_add_(0, pe_index, pe_count.float())`.

**Decode:**

```python
# Chunk k spans adc[offsets[k]:offsets[k+1]]
# with time origin t0_ns[k] on PMT channel pmt_id[k]
# Time axis: t0_ns[k] + arange(chunk_len) * tick_ns
```

## Viewing Output

```python
from production.load import get_file_path, build_viz_config, load_event, list_events

path = get_file_path('output/', 'myrun', file_index=0)
config = build_viz_config(path)  # minimal config from HDF5 metadata
events = list_events(path)       # ['event_000', 'event_001', ...]

waveforms = load_event(path, event_idx=0, device='cpu')
# Returns List[SlicedWaveform], one per volume

for wf in waveforms:
    dense = wf.deslice()  # -> Waveform with shape (n_channels, n_bins)
    print(dense.data.shape, wf.attrs['pe_counts'].sum().item(), 'PEs')
```

## Model Sizes


| Component                    | Size          | Notes                                                                                          |
| ---------------------------- | ------------- | ---------------------------------------------------------------------------------------------- |
| Photon library (LUT sampler) | ~26 GB        | PCA-compressed, quantile-log, 50 components. Loaded eagerly into GPU VRAM.                     |
| SIREN sampler                | ~500 MB       | Pre-trained `PcaSiren` checkpoint; predicts the same `(vis, t0, coeffs)` as the LUT on demand. |
| SER kernel                   | ~10K samples  | 10 us duration at 1 ns tick, oversampled 10x internally                                        |
| 162 PMT channels             | 81 per volume | x-reflection symmetry maps half-detector library to full coverage                              |


## Size Reference

Benchmarked on `out.h5` (MPV/MPR events, ~180K deposits/event average), 15-bit digitization, oversample=10, no baseline noise, `--label-key interaction`:


| Metric                     | Value           |
| -------------------------- | --------------- |
| Per event                  | ~6 MB           |
| Per 1000 events            | ~6 GB           |
| Typical PE count           | ~1.3M PEs/event |
| Typical interactions/event | ~15             |
| Typical chunks             | ~2,500/event    |


## Threading Architecture

The pipeline uses three concurrent mechanisms to overlap I/O with GPU computation:

```
Prefetch thread:  read N+1 ──────── read N+2 ──────── read N+3 ────────
Main thread:      light+GOOP N ──── light+GOOP N+1 ── light+GOOP N+2 ──
Save workers:     save N-1 ──────── save N ─────────── save N+1 ────────
```

### 1. Prefetch thread

A single background thread pre-reads the next event from HDF5 via `load_event` (CPU-only: HDF5 read + numpy array construction). The result is held in a `Future` that the main thread collects at the start of the next iteration. This hides the ~0.15s HDF5 read latency behind GPU work.

Only CPU work runs in this thread — all GPU work (JAX light generation, PyTorch GOOP simulation) stays in the main thread to avoid CUDA contention.

### 2. Main thread (GPU)

Runs all GPU computation sequentially:

- **jaxtpc** `process_event_light` (JAX) — photon yield calculation (~0.02s)
- **voxelize_labeled** (torch on GPU, optional) — JAX → torch via dlpack (zero-copy), then per-label `torch.unique` + `index_add`_ (~20 ms when `--voxel-dx > 0`, dominated by the per-label Python loop; 0 when off)
- **GOOP** `simulate` (PyTorch) — TOF sampling, delays, histogramming, FFT convolution
- GPU → CPU tensor transfer before queuing to save workers

### 3. Save workers (`--workers N`, default 2)

Background threads that pull completed events from a bounded queue and write them to HDF5. The gzip compression inside h5py releases the GIL, allowing workers to compress while the main thread simulates.

- A **file lock** serializes HDF5 writes (one writer at a time)
- Queue depth = `workers + 2` to absorb event size variation
- Each queued item carries its own `(event_key, waveforms, source_event_idx)`, so event ordering is guaranteed regardless of which worker processes it
- With `--workers 0`: save runs synchronously in the main thread (no threading)

### Tuning `--workers`


| Workers | Behavior                                                     | When to use               |
| ------- | ------------------------------------------------------------ | ------------------------- |
| 0       | Serial — save blocks the main thread (~3s/event overhead)    | Debugging, minimal memory |
| 1       | Single background saver — hides most save latency            | Low-memory systems        |
| 2       | Default — 2 savers overlap with GPU work                     | Recommended               |
| 3+      | Diminishing returns — HDF5 writes serialize through the lock | Not recommended           |


## Performance

Benchmarked on NVIDIA A100-SXM4-40GB, `--label-key interaction`, `--workers 2`, `--oversample 10`, `--n-bits 15` (all defaults), `out.h5` events 0–2 (~95k–264k segments, ~140M–407M photons / event).

### Sampler × voxelization sweep (avg per-event wall-clock)


| Stage                            | LUT        | LUT, 10 mm voxels | SIREN      | SIREN, 10 mm voxels |
| -------------------------------- | ---------- | ----------------- | ---------- | ------------------- |
| Load (HDF5 read)                 | 0.05 s     | 0.05 s            | 0.05 s     | 0.05 s              |
| Light generation (jaxtpc)        | 0.01 s     | 0.01 s            | 0.01 s     | 0.01 s              |
| Voxelization (per-label)         | —          | 0.02 s            | —          | 0.02 s              |
| GOOP simulation                  | 0.89 s     | 0.74 s            | 4.20 s     | 1.04 s              |
| Save (queue put)                 | 0.01 s     | 0.01 s            | 0.01 s     | 0.01 s              |
| Loop overhead (gc + queue drain) | 0.30 s     | 0.14 s            | 0.28 s     | 0.14 s              |
| **Total / event**                | **1.26 s** | **0.97 s**        | **4.56 s** | **1.27 s**          |


At `--voxel-dx 10` the per-event voxel count drops from ~95k–264k raw segments to ~6k–21k voxels; with 1 ns ticks, the final waveform is preserved exactly.

The "Loop overhead" row is the wall-clock between per-event timed stages: `gc.collect()` and tensor reference releases at the bottom of the per-event loop, plus the end-of-file `save_queue.join()` that waits for trailing background saves. It scales with how big each event's tensors were (LUT/SIREN at no-vox hold ~370 M-photon intermediates, so the gc / dealloc cost is correspondingly larger).

With `--workers 0` the save stage runs synchronously and adds ~0.24 s / event to every total above (and removes the `save_queue.join()` portion of loop overhead).

## Tips

A voxel size of 10 mm is around the maximum voxel size you can use before seeing unphysical changes in the raw downstream waveforms.

If running into OOM issues when using the non-lazy LUT, switch to using Siren as the sampler (`--sampler siren`); set the voxelization to 10 mm (`--voxel-dx 10`), otherwise there will be a bottleneck due to the number of Siren evaluations scaling with the number of input segments.

When `--voxel-dx > 0`, the simulator runs on the voxelized point cloud but the **TPC arrays saved to HDF5 (`tpc_positions`, `tpc_n_photons`, `tpc_t_step`, `tpc_pdg`, `tpc_de`, `tpc_labels` inside each `event_NNN/label_K/`) are at the original per-segment granularity** — voxelization is purely a simulator-input optimisation, not a truth-data reduction.

## Tests

```bash
# Smoke + import check. GPU is needed.
pytest tests/test_run_batch_smoke.py -v
```
