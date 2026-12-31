# Production with goop_cuda

`run.py` simulates the light of whole edep-sim jobs with [goop_cuda](../../goop_cuda/README.md), one output file per job. Detectors, events, steps, photon numbers and interactions are those of `production/run_batch.py` with `doraemon_wire.yml` or `doraemon_pixel.yml`; the steps are not merged into voxels.

    python production/cuda/run.py wire OUT edepsim_j000000-000000_step.h5 [more jobs] sim_wire_step_deposit_....h5 [more] --seed 1

makes `OUT/optical_wire_sensor_optical_j000000-000000.h5`, in GOOP's layout. Inputs are format-3 files: edep-sim's `*_step.h5` with its `*_mctruth.h5` beside it, and JAXTPC's `step_deposit` files of the same events and readout, both in order. Other formats: `run_batch.py`.

| option | default | |
|---|---|---|
| `wire` or `pixel` | | chroma-lar's `detector_config_reflect_reflect3wires` or `detector_config_pixel` |
| `--seed` | required | one for the whole campaign, both readouts; another one for another campaign |
| `--physical`, `--cherenkov`, `--argon39`, `--quenching` | off | the physical mode and its parts ([PHYSICAL.md](../../goop_cuda/docs/PHYSICAL.md)) |
| `--dark-rate` | 2000 | dark counts in Hz per PMT, a group of their own in the file |
| `--noise` | 3.7 | electronic noise in ADC per sample; it is not in the samples, `view` adds it |

Reading an event (no GPU needed):

```python
import h5py
from goop_cuda.files import view
with h5py.File("OUT/optical_wire_sensor_optical_j000000-000000.h5") as f:
    event = view(f, 0)                                  # what the PMTs record: all interactions, dark counts, noise
    light = f["event_000/label_0/adc"][:]               # interaction 0 by itself, as simulated
    print(f["events"][0], list(f["event_000"]))         # (job_id, job_event, event_id); label_-1 has the dark counts
```

## Good to know

- **Random numbers** follow from the seed and the event's number, 2 x event_id for wire and 2 x event_id + 1 for pixel. event_id must be unique in the campaign and at most 4,194,302.
- **A file named `.h5` is complete.** The same command again makes only the files that are missing; if those that exist were made with other settings, it stops. A killed run leaves an `.h5.part`, which the next one overwrites. Two runs on one file: the second one stops and leaves the first one's file alone.
- **A bad input costs its own jobs only.** If a file cannot be read, a value cannot be right (not finite, negative, more than 1e9 photons in a step, more than 2^24 ns after the event's first step) or HDF5 does not come back from a damaged file within 60 s of computing, that job's file is not made and the run goes on. At the end `run.py` names what failed and exits with 1.
- **In the file**, besides the [layout](../../goop_cuda/docs/FILES.md): `/events`, whose row k gives job_id, job_event and event_id of `event_k`; `/skipped`, the events without deposits and why; and in `/config` `file_index`, the job_id.
- **Against `run_batch.py`** on 400 events: the same events, interactions, steps and photons, and 0.035% fewer photoelectrons. The difference comes from the 10 mm voxels: with them it is gone.

## Speed

One A100 with 16 CPUs, reading and writing included, ms per event in files of 200 events; a process needs 8 to 18 s to start and end, and 1 to 4 s more for its first file.

| | wire | pixel | MB per event |
|---|---|---|---|
| GOOP's optics | 93 to 97 | 67 to 72 | 7.3, 5.8 |
| physical | 58 to 63 | 57 to 63 | 3.1 |
| physical, Cherenkov light, argon-39 | 69 to 76 | 65 to 71 | 3.3 |

Where the CPUs are few or busy, compressing the files sets the pace, with GOOP's optics: 126 to 132 ms per event in wire and 114 to 123 in pixel with 8 CPUs, 95 to 105 and 89 to 100 with 16 on a busy node.
