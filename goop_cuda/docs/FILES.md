# Event files

`goop_cuda.files.Writer` writes simulated events into one HDF5 file in GOOP's layout, lossless, compressed with HDF5's own shuffle and gzip. So h5py reads it on any system, and `goop.io.load_event_light`, `production/load.py` and pimm-data read it like a file of GOOP's. pimm-data finds only files named `<dataset_name>_sensor_*.h5`, as `production/cuda/run.py` names them. gzip has a checksum: an array that was damaged on the disk gives an error, not other numbers.

Each interaction has its own samples. The dark counts and argon-39's light are two more labels, -1 and -2. `goop.io` and pimm-data sort the labels by number, so these two come before the interactions. **The electronic noise is not in the samples:** the file has its standard deviation and its key, and `goop_cuda.files.view` adds it, the same numbers every time. `view` needs numpy and h5py, no GPU.

## Layout

| | type | |
|---|---|---|
| `/config` | attributes | see below |
| `/event_000`, `/event_001`, ... | group | in the order of writing. Attributes: `event`, the simulation's number of the event, and `n_labels` |
| `/event_000/label_5` | group | interaction 5; `label_-1` has the dark counts, `label_-2` argon-39's light |
| `/event_000/label_5/adc` | uint16 | samples of 1 ns in ADC, without electronic noise, around the pedestal; pulses go down |
| `/event_000/label_5/offsets` | int64 | stretch k (GOOP's chunk) is `adc[offsets[k]:offsets[k + 1]]` |
| `/event_000/label_5/t0_ns` | float32 | time of a stretch's first sample, in ns after the event's first step |
| `/event_000/label_5/pmt_id` | int32 | PMT of a stretch |
| `/event_000/label_5/pe_counts` | int32 | photoelectrons in each PMT |

| attribute of `/config` | |
|---|---|
| `tick_ns`, `n_channels`, `pedestal`, `n_bits`, `digitized`, `label_key` | as in GOOP's files: 1.0; number of PMTs; 29490.0; 15; True; "interaction" |
| `n_events` | written at the end |
| `seed` | the one given to `Simulator`; for the record only |
| `simulator_key` | `Simulator.key`, 32 bits made of seed, mesh and mode; the light and the noise follow from this one |
| `changes` | JSON list of the switches that were on |
| `physical`, `cherenkov`, `argon39`, `quenching` | the simulator's |
| `dark_rate_hz` | dark counts per PMT |
| `noise_adc` | standard deviation of the electronic noise, 3.7 by default |

Further keyword arguments of `Writer` become attributes too.

## What the PMTs record

`view(file, i, labels=None, noise_adc=None, window=None)` gives the event `/event_00i` (i is its place in the file, not the attribute `event`) as one set of waveforms, with `adc`, `offsets`, `t0_ns` and `pmt_id` as in a label:

clip(pedestal + sum over the labels of (sample - pedestal) + noise, 0, 2^n_bits - 1)

`labels` chooses some of the labels, `noise_adc=0` leaves the noise out. `window=(a, b)` gives every PMT one stretch of the ticks a .. b - 1, with noise also where there is no light; without it, only the stretches with light come back, those that overlap as one.

The noise belongs to the PMT and the tick, not to the view: to add or subtract two views, take the noise once. A saturated sample gets noise too, where a real ADC would stay at its limit.

## The noise

The tick of a stretch's sample k is `t0_ns + k`: whole ns since the event's first step, negative ones included. `t0_ns` is exact below 2^24 ns = 16.8 ms; `view` refuses events with later stretches.

- **Random number.** (block, i) = divmod(tick + 2^32, 8). Philox4x64-10 with the key words [`event` 2^32 + `simulator_key`, 3], `event` being the event's attribute, and the counter words [block + 1, PMT, 0, 0] gives four numbers of 64 bits; u is the i-th of their eight halves of 32 bits, where the lower half of a number comes first. In numpy these are the raw numbers of `numpy.random.Philox` with the counter [block, PMT, 0, 0], which it raises by one before it draws.
- **Gaussian.** The noise is the smallest whole k with u < round(2^32 F(k + 1/2)), F being the Gaussian distribution function with the standard deviation `noise_adc`. That is a Gaussian random number rounded to whole ADC; its variance is 3.7^2 + 1/12.

Examples for 3.7 ADC, which `tests/cuda/test_files.py` compares:

| simulator_key | event | PMT | tick | noise |
|---|---|---|---|---|
| 1 | 17 | 0 | 0 | 4 |
| 1 | 17 | 0 | 1 | -5 |
| 1 | 17 | 0 | -1 | -8 |
| 1 | 17 | 2 | 1234567 | 3 |
| 3735928559 | 8388606 | 161 | -4321 | 3 |
| 4294967295 | 4294967295 | 80 | 16777215 | -1 |

## Writing

- **(seed, event number) must be unique over a campaign.** Two events with the same pair and detector have the same dark counts, the same decays of argon-39 and the same noise. Give each input file its own seed, or one seed and a number that counts through the campaign, at most 2^23 - 2.
- **A file with its final name is complete.** `Writer(path, ...)` fills `path + ".part"`, and `close()` renames it once all of it is on the disk; if an exception ends the `with`, the name stays. A second writer of the same `.part` gets a BlockingIOError.
- **Threads.** `write` takes about as long as the simulation and releases Python's lock most of the time, so let one thread write while the next event is simulated, as `production/cuda/run.py` does.

## What rounding twice costs

The simulation rounds each interaction's samples to whole ADC, as GOOP does; then the noise is added and rounded. A detector rounds once, after the noise. For single samples, pulse heights and times this does not matter. For sums over long stretches of dim light it does: the 25 ADC pulse of a lone photoelectron is followed by an overshoot of about +0.4 ADC that decays with 651 ns and carries the pulse's whole charge back, and the first rounding removes almost all of it.

| wire detector, lone photoelectrons | exact | file and noise | rounded once |
|---|---|---|---|
| mean 60 to 200 ns after the photoelectron, ADC | +0.421 | +0.056 | +0.427 |
| sum of the first 100 ns, in pulses of one photoelectron | -0.858 | -0.906 | -0.860 |
| sum of the whole stretch, 10 us | 0.000 | -0.908 | -0.015 |

The summed light of one label's stretch comes out too large: by 0.9 photoelectrons with one in it, 1.8 with about 100, 2.3 with about 1000. In the sum that `view` gives, this adds up over the labels.

## Size and time

Per event with GOOP's optics: the mean of six events, which have 52 (pixel) and 55 (wire) million samples on average, read on one core.

| | wire | pixel |
|---|---|---|
| MB | 6.9 | 5.5 |
| reading all labels with h5py, s | 0.17 | 0.15 |
| the same from a file that `goop.io` wrote, s | 0.38 | 0.36 |
| `view(f, i, noise_adc=0)`, s | 0.24 | 0.21 |
| `view(f, i)`, s | 0.65 | 0.61 |
| `view(f, i, [5])`, one interaction, s | 0.06 | 0.06 |
| `view(f, i, window=(0, 20_000))`, s | 0.23 | 0.22 |

`Writer` uses gzip's level 3 and chunks of 2^19 samples. With level 4, as in `goop.io`, the files would be 10% smaller and take twice as long to read; with the small chunks of `goop.io`, level 3 would gain less. In the physical mode an event has about 3 MB.
