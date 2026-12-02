# GOOP Production Pipeline

Batch simulation: jaxtpc photon generation, then GOOP waveforms, written to HDF5 (one
`SlicedWaveform` per label per event). Run from the repo root with `PYTHONPATH` set to the repo
root and `jaxtpc/` (see the top-level README).

## Usage

```bash
# check imports, config, input paths and GPU before a real run
python production/preflight.py --run-config production/configs/portable_template.yml \
    --data events.h5 --plib-path /path/to/compressed_photon_library.h5 --outdir output/

# a YAML run config, with any CLI flag overriding it
python production/run_batch.py --run-config production/configs/portable_template.yml \
    --data events.h5 --plib-path /path/to/compressed_photon_library.h5 \
    --outdir output/ --dataset myrun --events 10
```

`python production/run_batch.py --help` lists every flag. The ones most often changed:

| Flag | Default | Meaning |
|---|---|---|
| `--run-config` | unset | YAML run config; CLI flags override it |
| `--data` | `out.h5` | input file(s), recognized by content: an edep-sim file, optionally with a format-2 jaxtpc step file of the same events whose per-segment photons replace jaxtpc's light step; or a format-3 edep-sim `*_step.h5` with its JAXTPC `step_deposit` file (interactions from the `*_mctruth.h5` next to it; no jaxtpc needed) |
| `--outdir`, `--dataset` | `.`, `sim` | output directory and file-name prefix |
| `--start-event`, `--events`, `--events-per-file` | 0, all, 1000 | which events, and how many per output file |
| `--label-key` | `interaction` | one waveform per `interaction`, `track`, `ancestor` or `volume` |
| `--sampler` | `lut` | `lut`, `quantile_lut`, `siren` or `chroma` (see below) |
| `--plib-path` | b05 PCA library (`goop.sites`) | photon library for `lut`; leave unset for `quantile_lut` / `siren` |
| `--voxel-dx` | 0 (off) | merge segments into cubic voxels of this size (mm) before simulating |
| `--skip-existing`, `--overwrite` | off | resume a partial run / replace finished files |
| `--deterministic` | off | bitwise-reproducible output (slower) |

## Run config

Nested by subsystem; each component has a `type`, and its other keys go to that class's
constructor. For full-event production use `label_dist: All` and `time_window_ns: null`.

```yaml
sampler:
  type: lut
  plib_path: /sdf/data/neutrino/youngsam/compressed_plib_b05_quantile_log_prod_lite_n50.h5
  n_simulated: 30000000     # photons per voxel in the library (b05: 3e7, b04: 1.5e7)
  pmt_qe: 0.12
delays:
  enabled: true
  chain:
    - {type: ScintillationBiexponentialDelay, singlet_fraction: 0.3, tau_singlet_ns: 6.0, tau_triplet_ns: 1300.0}
    - {type: TPBTriexponentialDelay}
    - {type: TTSDelay, fwhm_ns: 2.4, apply_transit_time: false}
aux_photon_sources:
  - {type: DarkNoise, rate_hz: 2000.0}
```

Presets live in `production/configs/`; `portable_template.yml` has `/path/to/...` placeholders
to fill in or override on the command line. `doraemon_wire.yml` and `doraemon_pixel.yml` simulate a
doraemon production (TriChroma, every interaction, one file per edep-sim job); this is what the dprod
`goop_wire`/`goop_pixel` stages run.

## Samplers

- `lut` (default): PCA photon library loaded into GPU memory (~26 GB).
- `quantile_lut`: the quantile library (~265 GB), read from disk on demand; little GPU memory.
- `siren`: pre-trained quantile SIREN, ~500 MB. Use `--voxel-dx 10`, since its cost scales with
  the number of unique positions. Checkpoint and config default to `goop.sites`
  (`--siren-ckpt-path`, `--siren-cfg-path` to override).
- `chroma`: TriChroma propagates every photon through a chroma-lar detector; no library. Set
  `sampler.detector_config` to match `detector.config` (nothing checks it).

## Slurm

`production/slurm_array.sbatch` runs non-overlapping shards, task `i` starting at
`BASE_EVENT + i * EVENTS_PER_TASK`, with `--skip-existing`:

```bash
sbatch --array=0-999 \
    --export=ALL,GOOP_ENV_SETUP=/path/to/setup-goop-env.sh,EVENTS_PER_TASK=1000,EVENTS_PER_FILE=1000,RUN_CONFIG=production/configs/portable_template.yml,RUN_BATCH_EXTRA_ARGS="--data /path/to/edepsim_input.h5 --plib-path /path/to/compressed_photon_library.h5 --outdir /path/to/goop_outputs --dataset prod" \
    production/slurm_array.sbatch
```

## Output

`{outdir}/sensor_optical/{dataset}_sensor_optical_{NNNN}.h5`:

```
/config/                attrs: run settings (tick_ns, gain, n_bits, label_key, ...)
/event_{NNN}/label_{id}/      one waveform per label (interaction, track, ...); dark and baseline noise, when configured, are added per label
    adc        (N,)   uint16 if digitized, else float32
    offsets    (K+1,) int64     chunk k = adc[offsets[k]:offsets[k+1]]
    t0_ns      (K,)   float32   chunk start time
    pmt_id     (K,)   int32     chunk PMT channel
    pe_counts  (C,)   int32     PE per PMT
```

```python
from production.load import get_file_path, load_event

path = get_file_path('output/', 'myrun', file_index=0)
waveforms = load_event(path, event_idx=0, device='cpu')   # list[SlicedWaveform], one per label
dense = waveforms[0].deslice()                             # (n_channels, n_bins)
```
