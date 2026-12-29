# Event files

`goop_cuda.files` writes simulated events into one HDF5 file and reads them back. A file holds the noiseless ADC samples of every interaction bit for bit, dark counts and argon-39's light as groups of their own, and level and seed of the electronic noise. The reader adds that noise, the same samples on every machine.

- **Writing.** `Writer(path, ...)` fills `path + ".part"` and renames it in `close()`, which `with` calls only if no exception ended it. So a file with its final name is complete. `Reader(path, partial=True)` reads a `.part`, except that of a killed process, which h5py refuses. A second writer of the same `.part` gets a BlockingIOError.
- **Threads.** `write` takes about as long as the simulation and releases Python's lock, so let one thread write while the next event is simulated, as `production/cuda/run.py` does.
- **(seed, event number) must be unique over a campaign.** Two events with the same pair and detector have the same dark counts and the same decays of argon-39. Give each input file its own seed, or one seed and a number that counts through the campaign, at most 2^23 - 2.

## Views

| call | gives |
|---|---|
| `f.labels(i)` | labels of the file's i-th event; -1 is the dark counts, -2 argon-39 |
| `f.read(i, labels=None, dark=True, argon39=True)` | the arrays that were written, one row of `chunks` and `pe_counts` per group |
| `f.view(i, labels=None, dark=True, noise=None, window=None, argon39=True)` | the sum of those groups as one set of waveforms, what the PMTs would record |

`labels` is one interaction, several, or None for all. `dark` and `argon39` say whether those groups come along, if the event has them. `noise` is in ADC per sample: None means the file's level (3.7 by default), 0 none. `window=(a, b)` gives every PMT one chunk of the ticks a .. b - 1, with noise also where there is no light; without it, only the stored stretches come back.

A view is `clip(pedestal + sum over groups of (sample - pedestal) + n, 0, 2^n_bits - 1)`. n belongs to the PMT and the tick, not to the view: to add or subtract two views, take the noise once.

## Layout

`/config`, attributes:

| attribute | |
|---|---|
| `format`, `version` | "goop_cuda events", 1; the reader refuses others |
| `tick_ns`, `n_channels`, `pedestal`, `n_bits`, `digitized`, `label_key` | 1.0; number of PMTs; 29490.0; 15; True; "interaction" |
| `n_events` | written by `close`; missing in a `.part` |
| `seed` | the one given to `Simulator`; for the record only |
| `simulator_key` | `Simulator.key`, 32 bits made of seed, mesh and mode; the light and the noise follow from this one |
| `changes` | JSON list of the switches that were on |
| `physical`, `cherenkov`, `argon39`, `quenching` | the simulator's; `argon39` is True exactly if the events have a group -2 |
| `dark_rate_hz` | per PMT; above 0 exactly if the events have a group -1 |
| `noise_level`, `noise_unit` | an integer in units of 2^-16 ADC (3.7 is 242483); 2^-16 |
| `pulse` | JSON, the pulse that the coder expects. A wrong one costs bytes, never samples |
| `checksum` | CRC-32 of the other attributes, sorted by name: name, then the text or the raw bytes |

Further keyword arguments of `Writer` become attributes too; the names above are refused.

`/coder`: `filter`, the integer constants of the predictor; `map` and `freq`, one row per set of entropy tables, trained while writing, normally on the first event only.

`/event_000`, `/event_001`, ...: one per event, numbered in the order of writing; bytes, with the attributes `event` (the simulation's number, 32 bits, once per file), `noise_seed` (64 bits) and `coder` (row of `map` and `freq`). The bytes are the length of the head (uint32, little-endian), the head, and the coded units one after the other. The head is zlib: a JSON line with name, type and shape of each array, then the arrays, each with its bytes grouped by significance:

| array | shape | |
|---|---|---|
| `labels` | group | label of each interaction, -2 for argon-39, -1 for the dark counts |
| `chunks` | group + 1 | chunks `chunks[g] .. chunks[g+1] - 1` belong to group g |
| `length` | chunk | samples; `offsets` is their running sum |
| `t0_ns`, `pmt_id` | chunk | time of the first sample since the event's first step (float32); PMT |
| `pe_counts` | group, PMT | photoelectrons |
| `units` | unit + 1 | the same for units: whole chunks of one group, at least 131,072 samples except at its end |
| `unit_bytes`, `unit_hash` | unit | coded size, negative if the samples are stored as they are; 32-bit hash of the samples, compared on every read |

Each unit is coded on its own: a Kalman filter of the pulse predicts each sample, rANS codes the difference, all in integers as [`codec.cpp`](../files/codec.cpp) defines it.

**Damage** to anything that is used is reported as an error, but with some damaged files the HDF5 library does not return, and `Reader(path)` with it. For files of doubtful origin, open them in a process that may be ended from outside.

## The noise

For a chunk with first sample at `t0_ns`, sample k has the tick `t0_ns + k`: whole ns since the event's first step, negative ones included. `t0_ns` is float32 and exact below 2^24 ns = 16.8 ms; `view` refuses events with a later chunk. All in integers; / rounds down.

- **Seed.** `noise_seed` = first 8 bytes, little-endian, of the SHA-256 of the text `"{simulator_key} {event} "`, then the labels, then `pe_counts` row by row, both int64 little-endian and without the dark counts and argon-39.
- **Bits.** Philox4x32-10. Start: (a, b, c, d) = (block mod 2^32, block / 2^32 mod 2^32, `event`, 2^31 + 2 PMT + tail), where tick = 4 block + i with i = 0 .. 3, and (k, l) = (`noise_seed` mod 2^32, `noise_seed` / 2^32). Ten times: with P = 0xD2511F53 a and Q = 0xCD9E8D57 c, (a, b, c, d) becomes (Q / 2^32 xor b xor k, Q mod 2^32, P / 2^32 xor d xor l, P mod 2^32); then k grows by 0x9E3779B9 and l by 0xBB67AE85, mod 2^32. The result's i-th number, for tail = 0, is w.
- **Probability.** If w >= 2^18: u = w | 1 and o = 0. Else u = v | 1 and o = 14, where v is the i-th number for tail = 1. u / 2^(32 + o) is the probability of a larger |noise|.
- **Gaussian.** z = number of leading zeros of u in 32 bits; U = u 2^z; (c0, c1, c2, c3) = row 8 (o + z) + U / 2^28 - 8 of the table; s = 2^32 - 1 - (16 U mod 2^32). y = c0 + s (c1 + s (c2 + s c3 / 2^32) / 2^32) / 2^32, each division rounded down. |x| = (y + 16) / 32, and x = -|x| if w is odd: the noise in units of 2^-24 sigma. The table, 368 rows of 4, is `TABLE` in [`csrc/noise.h`](../csrc/noise.h); as uint32 little-endian its SHA-256 is `66f237807c2fb8b8b71d6e3da26215077f124b443f52bf94a9cafac0146b8a27`.
- **ADC.** n = (`noise_level` x + 2^39) / 2^40, rounded down. n does not depend on the sample. Its variance is 3.7^2 + 1/12. A saturated sample gets noise too, where a real ADC would stay at its limit.

Test vectors, compared by `tests/cuda/test_files.py`: `simulator_key` 1, event 17, labels [3, 8], `pe_counts` [[2, 0, 1], [0, 5, 0]] give noise_seed = 4447685613050720925. With it and level 242483:

| PMT | tick | x | n |
|---|---|---|---|
| 0 | 0 | 927026 | 0 |
| 0 | 1 | -20156122 | -4 |
| 0 | -1 | 9883621 | 2 |
| 2 | 1234567 | -16132769 | -4 |
| 1 | 8492 | 70566288 | 16 |
| 2 | 16777215 | 3507659 | 1 |

## What rounding twice costs

The simulation rounds each interaction's samples to whole ADC, as GOOP does; then the noise is added and rounded. A detector rounds once, after the noise. For single samples, pulse heights and times this does not matter. For sums over long stretches of dim light it does: the 25 ADC pulse of a lone photoelectron is followed by an overshoot of about +0.4 ADC that decays with 651 ns and carries the pulse's whole charge back, and the first rounding removes almost all of it.

| wire detector, lone photoelectrons | exact | file and noise | rounded once |
|---|---|---|---|
| mean 60 to 200 ns after the photoelectron, ADC | +0.421 | +0.056 | +0.427 |
| sum of the first 100 ns, in pulses of one photoelectron | -0.858 | -0.906 | -0.860 |
| sum of the whole chunk, 10 us | 0.000 | -0.908 | -0.015 |

The summed light of a chunk comes out too large: by 0.9 photoelectrons with one in it, 1.8 with about 100, 2.3 with about 1000.

## Size and time

Medians in ms on 8 CPUs, events of 2 million (wire) and 1.2 million (pixel) photoelectrons with GOOP's optics; the physical mode's take 0.72 MB.

| | wire | pixel |
|---|---|---|
| MB per event | 2.04 | 1.50 |
| write | 88 | 63 |
| read as written | 80 | 58 |
| whole event summed, with noise | 114 | 87 |
| one interaction as written; with noise | 7; 18 | 6; 12 |
