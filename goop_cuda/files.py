"""Simulated events in GOOP's file layout: plain HDF5 with gzip, which h5py, goop.io and pimm-data read without this module. docs/FILES.md describes it.
Each interaction has its own noiseless samples; the dark counts are label -1, argon-39's light is label -2. The electronic noise is not in the file: `view` adds it, the same numbers every time.

    with Writer("events.h5", sim.n_channels, seed=3, key=sim.key, changes=sim.changes, dark_rate=sim.dark_rate_hz,
                physical=sim.physical, cherenkov=sim.cherenkov, argon39=sim.argon39, quenching=sim.quenching) as f:   # events.h5.part until this ends well
        out = sim.simulate(..., event=17)
        f.write(17, out.interactions)
    with h5py.File("events.h5") as f:
        f["event_000/label_5/adc"][:]       # interaction 5 of the file's first event, as simulated
        view(f, 0)                          # what the PMTs record: all labels summed, with noise
        view(f, 0, [5], noise_adc=0)        # interaction 5 alone, without noise
        view(f, 0, window=(0, 20_000))      # the first 20 us of every PMT, also where there is no light

Reading needs numpy and h5py, on any system."""
import functools
import json
import math
import operator
import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

DARK, ARGON39 = -1, -2     # the labels of the dark counts and of argon-39's light, as in simulator.py
LAST_TICK = 1 << 24        # t0_ns is float32: whole numbers are exact below
CHUNK, LEVEL = 1 << 19, 3  # samples that are compressed together: with smaller chunks the writer holds Python's lock, which the simulation needs, more often; gzip's level: 4 and above take twice as long to read
KINDS = dict(offsets=np.int64, t0_ns=np.float32, pmt_id=np.int32, pe_counts=np.int32)  # as in GOOP's files
UNSETTLED = 2**15 - 1


@functools.lru_cache
def _gaussian(sigma):
    """For a random number u of 32 bits: the noise is at most k ADC if u < edge[k + K]. `quick` has the noise for the upper 16 bits of u, or UNSETTLED where it takes the others, too."""
    sigma = float(sigma)  # with a float32, numpy 1 and 2 would reckon differently
    if not 0 < sigma <= 5000: raise ValueError(f"noise of {sigma} ADC")
    K = math.ceil(6.4 * sigma)  # further out the limits are 0 and 2^32
    edge = np.array([round(2**31 * math.erfc(-(k + 0.5) / sigma / 2**0.5)) for k in range(-K, K)], np.int64)
    low, high = (np.searchsorted(edge, (np.arange(2**16, dtype=np.int64) << 16) + rest, "right") - K for rest in (0, 2**16 - 1))
    return edge, np.where(low == high, low, UNSETTLED).astype(np.int16)


def noise(key, event, pmt, first, n, sigma):
    """The electronics' noise of a PMT in the ticks first .. first + n - 1 of an event, in whole ADC, with the standard deviation `sigma`. `key` is simulator_key in /config, `event` the event's attribute.
    A tick always has the same noise, whatever else is read."""
    edge, quick = _gaussian(sigma)
    block, skip = divmod(int(first) + 2**32, 8)  # one block of Philox has 32 bits for each of 8 ticks; ticks can be negative
    bits = np.random.Philox(key=np.array([int(event) << 32 | int(key), 3], np.uint64), counter=np.array([block, pmt, 0, 0], np.uint64)).random_raw((skip + n + 7) // 8 * 4).astype("<u8", copy=False)
    u = bits.view("<u4")[skip:skip + n]
    x = quick.take(bits.view("<u2")[1::2][skip:skip + n])  # by the upper 16 bits of u
    rest = np.flatnonzero(x == UNSETTLED)
    x[rest] = np.searchsorted(edge, u[rest], "right") - len(edge) // 2
    return x


def view(file, i, labels=None, noise_adc=None, window=None):
    """What the PMTs record in the event `event_00i` of an open file: the sum of its labels, all or those given, and noise.
    -> adc, offsets, t0_ns, pmt_id as in the file, ordered by PMT and time; stretches of a PMT that overlap become one.
    `noise_adc`: the noise's standard deviation, None for the file's, 0 for none. `window`: two times in whole ns; every PMT then has one stretch from the first to the second."""
    event, config = file[f"event_{i:03d}"], file["config"].attrs
    sigma, pedestal = config["noise_adc"] if noise_adc is None else noise_adc, int(config["pedestal"])
    if pedestal != config["pedestal"]: raise ValueError("labels can only be added about a whole pedestal")
    groups = [event[k] for k in (event if labels is None else [f"label_{x}" for x in {*labels}])]
    t0, pmt = (np.concatenate([np.empty(0, kind), *(g[k][:] for g in groups)]) for k, kind in (("t0_ns", np.float32), ("pmt_id", np.int64)))
    begin = t0.astype(np.int64)
    if (begin != t0).any() or abs(begin).max(initial=0) >= LAST_TICK: raise ValueError(f"event {i}: ticks are exact for stretches that start at a whole ns below 2^24 = 16.8 ms")
    pieces = [x for g in groups for x in np.split(g["adc"][:], g["offsets"][1:-1])[:len(g["pmt_id"])]]
    length = np.array([len(x) for x in pieces], np.int64)

    at = (pmt << 40) + begin  # one axis of time for all PMTs, one after the other
    if window is None:
        order = np.argsort(at, kind="stable")
        reach = np.maximum.accumulate((at + length)[order])
        first = np.flatnonzero(np.append(True, at[order][1:] >= reach[:-1])[:len(at)])
        start, stop = at[order][first], np.append(reach[first[1:] - 1], reach[-1:])
        where = np.searchsorted(start, at, "right") - 1
    else:
        if not -LAST_TICK < window[0] <= window[1] <= LAST_TICK: raise ValueError(f"window {window}")
        start, stop = ((np.arange(config["n_channels"], dtype=np.int64) << 40) + t for t in window)
        where = pmt
    offsets = np.append(0, np.cumsum(stop - start))
    total = np.full(offsets[-1], pedestal, np.int32)
    for x, t, k in zip(pieces, at, where):
        a, b = max(start[k] - t, 0), min(stop[k] - t, len(x))
        if a < b: total[offsets[k] + t + a - start[k]:][:b - a] += x[a:b].astype(np.int32) - pedestal
    pmt = (start + LAST_TICK) >> 40
    start = start - (pmt << 40)
    if sigma:
        for p, t, a, b in zip(pmt, start, offsets, offsets[1:]): total[a:b] += noise(config["simulator_key"], event.attrs["event"], p, t, b - a, sigma)
    return dict(adc=np.clip(total, 0, 2**int(config["n_bits"]) - 1, out=total).astype(np.uint16), offsets=offsets, t0_ns=start.astype(np.float32), pmt_id=pmt.astype(np.int32))


def _compress(samples, size):
    """A chunk of `size` samples as HDF5's filters shuffle and gzip make it: all low bytes, then all high bytes. The last one of a dataset is filled up with zeros."""
    split, n = np.zeros((2, size), np.uint8), len(samples)
    split[0, :n], split[1, :n] = samples, samples >> 8
    return zlib.compress(split, LEVEL)


def _claim(path):
    """Opens or makes `path`.part for this writer alone, on any node. The claim ends when this process and all that were forked from it meanwhile have closed the file or ended, killed or not. What another writer has written stays as it is."""
    import fcntl  # here, because Windows has none, and can read all the same
    part = path + ".part"
    while True:
        f = open(part, "ab")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # else its writer has just finished and given it its name; another node can see the old name beside the new one for a second (Weka's dentry_max_age_positive)
            if [p for p in (part, path) if os.path.exists(p) and os.path.samestat(os.fstat(f.fileno()), os.stat(p))] == [part]: return f
        except BlockingIOError: f.close(); raise BlockingIOError(f"another run is writing {part}") from None
        except FileNotFoundError: pass
        f.close()


def _bits32(name, x):
    x = operator.index(x)  # raises for anything that is no integer
    if not 0 <= x < 2**32: raise ValueError(f"the {name} {x} does not fit into 32 bits")
    return x


class Writer:
    def __init__(self, path, n_channels, seed, key, changes=(), dark_rate=0.0, noise_adc=3.7, pedestal=29490.0, n_bits=15, label_key="interaction", threads=8,
                 physical=False, cherenkov=False, argon39=False, quenching=False, **config):
        """Writes `path`.part, and calls it `path` when it is closed; if an exception ends the `with`, or nobody closes it, it stays `path`.part. BlockingIOError if another writer has that in hand.
        `seed`: the user's, given to Simulator. `key`: Simulator.key, made of the seed and the mesh; the noise follows from it. `changes`: the names of those that were on. `dark_rate`: Hz per PMT.
        `physical`, `cherenkov`, `argon39`, `quenching`: the Simulator's attributes of these names. `noise_adc`: the standard deviation of the noise that `view` adds. `config`: more attributes for /config, such as dataset_name, source_file, and file_index, a number for each file of a campaign: pimm-data splits train, val and test by it."""
        if noise_adc: _gaussian(noise_adc)
        if not 0 <= dark_rate < math.inf: raise ValueError(f"a dark rate of {dark_rate} Hz")
        if (cherenkov or argon39 or quenching) and not physical: raise ValueError("Cherenkov light, argon-39 and quenching need the physical mode")
        settings = dict(tick_ns=1.0, n_channels=n_channels, pedestal=pedestal, n_bits=n_bits, digitized=True, label_key=label_key, seed=_bits32("seed", seed), simulator_key=_bits32("key", key), changes=json.dumps(sorted(changes)),
                        physical=bool(physical), cherenkov=bool(cherenkov), argon39=bool(argon39), quenching=bool(quenching), dark_rate_hz=dark_rate, noise_adc=noise_adc)
        if wrong := config.keys() & {*settings, "n_events", "noise"}: raise ValueError(f"{sorted(wrong)} cannot be set")  # `noise` was the name of noise_adc
        self.path, self.events, self.n_channels, self.background = os.fspath(path), set(), n_channels, {DARK: dark_rate > 0, ARGON39: argon39}
        self.claim = _claim(self.path)  # HDF5's own lock comes after it has emptied the file
        self.file, self.pool = h5py.File(self.path + ".part", "w", locking=False), ThreadPoolExecutor(threads)
        try: self.file.create_group("config").attrs.update(config | settings)  # without n_events, which close() adds
        except BaseException: self.close(whole=False); raise

    def close(self, whole=True):
        if not self.file: return
        if whole: self.file["config"].attrs["n_events"] = len(self.events)
        self.pool.shutdown()
        self.file.close()
        try:
            if whole:
                os.fsync(self.claim.fileno())  # the same file: if the node crashed after the renaming, what had not reached the disk yet would be missing
                os.replace(self.path + ".part", self.path)
        finally: self.claim.close()

    def __enter__(self): return self
    def __exit__(self, error, *_): self.close(whole=error is None)

    def write(self, event, interactions):
        """`event`: the simulation's number of it, once per file. `interactions`: what Simulator.simulate gives under this name, a dict for each label."""
        interactions = [*interactions]
        event, labels, groups = _bits32("event number", event), [operator.index(x["label"]) for x in interactions], []
        if event in self.events: raise ValueError(f"the file has an event {event} already")
        if len({*labels}) < len(labels): raise ValueError(f"a label occurs twice: {labels}")
        for label, on in self.background.items():
            if (label in labels) != on: raise ValueError(f"the labels {DARK} and {ARGON39} are for dark counts and argon-39: an event has them if the writer was given a dark_rate and argon39, and only then")
        for label, x in zip(labels, interactions):
            adc, group = np.asarray(x["adc"]), {k: np.asarray(x[k]).astype(kind, casting="same_kind") for k, kind in KINDS.items()}
            (offsets, t0, pmt, pe), K = group.values(), len(group["t0_ns"])
            if (adc.dtype, adc.ndim, offsets.shape, t0.shape, pmt.shape, pe.shape) != (np.uint16, 1, (K + 1,), (K,), (K,), (self.n_channels,)) or offsets[0] or offsets[-1] != len(adc) or (np.diff(offsets) < 0).any() \
                    or not np.isfinite(t0).all() or K and not 0 <= pmt.min() <= pmt.max() < self.n_channels: raise ValueError(f"label {label}: the arrays do not fit together")
            groups.append((adc, group))

        place, jobs = self.file.create_group(None), []  # it gets its name when it is whole
        place.attrs.update(event=event, n_labels=len(labels))
        for label, (adc, group) in zip(labels, groups):
            for k, x in group.items(): place.create_dataset(f"label_{label}/{k}", data=x, compression="gzip")  # as goop.io does; for its checksum
            size = min(len(adc), CHUNK)
            data = place.create_dataset(f"label_{label}/adc", adc.shape, "<u2", **dict(chunks=(size,), compression="gzip", compression_opts=LEVEL, shuffle=True) if size else {})
            jobs += [(data.id, k, self.pool.submit(_compress, adc[k:k + size], size)) for k in range(0, len(adc), CHUNK)]
        for data, k, job in jobs: data.write_direct_chunk((k,), job.result())  # HDF5 itself would compress in one thread
        self.file[f"event_{len(self.events):03d}"] = place
        self.events.add(event)
