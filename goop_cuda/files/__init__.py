"""Simulated events in one HDF5 file: the noiseless samples bit for bit, dark counts and argon-39 as groups of their own, the ADC noise as its level and a seed.
docs/FILES.md has the layout, the noise's definition and what this costs. Needs numpy, h5py and g++.

    sim = Simulator(detector, seed=3, dark_rate_hz=2000.0)
    with Writer("events.h5", sim.n_channels, seed=3, key=sim.key, changes=sim.changes, dark_rate=sim.dark_rate_hz,
                physical=sim.physical, cherenkov=sim.cherenkov, argon39=sim.argon39, quenching=sim.quenching) as f:   # events.h5.part until this ends well
        out = sim.simulate(..., event=17)
        f.write(17, out.labels, *out.waveforms)
    f = Reader("events.h5")
    f.labels(0)                          # of the file's first event: its interactions, -2 for argon-39 and -1 for the dark counts
    f.read(0), f.read(0, 5)              # the arrays that were written: of all groups; of interaction 5, argon-39 and the dark counts
    f.view(0)                            # what the PMTs give: everything summed, with noise
    f.view(0, 5, dark=False, argon39=False, noise=0)    # one interaction alone, exactly as it was simulated
    f.view(0, window=(0, 20_000))        # the first 20 us of every PMT, with noise also where there is no light"""
import ctypes
import fcntl
import functools
import hashlib
import json
import math
import operator
import os
import pathlib
import subprocess
import zlib

import h5py
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DARK, ARGON39 = -1, -2  # the labels of the dark counts and of argon-39's light, as in simulator.py
LAST_TICK = 1 << 24    # t0_ns is float32: whole numbers are exact below
RUN, SYMBOLS, SLOTS, CONTEXTS = 16, 81, 4096, 112 * 16 * 16 + 128
TABLES, MODEL_BYTES = 128, 30_000
UNIT = 1 << 17         # samples; a unit ends with the first chunk that reaches it
PULSE = dict(tau=(0.796, 10.951, 651.44), peak=-25.0, jitter=0.1)  # GOOP's SERKernel: rise, fall, overshoot


@functools.cache
def _lib():
    source, flags = HERE / "codec.cpp", ["-O3", "-march=native", "-fno-tree-slp-vectorize", "-std=c++17", "-fwrapv", "-shared", "-fPIC", "-pthread"]
    cache = pathlib.Path(os.environ.get("GOOP_CUDA_BUILD", HERE.parents[1] / "build")); cache.mkdir(parents=True, exist_ok=True)
    cpu = next((x for x in open("/proc/cpuinfo") if x.lower().startswith(("flags", "features"))), "")  # -march=native: one library per kind of CPU
    text = source.read_bytes() + (HERE.parent / "csrc/noise.h").read_bytes()
    out = cache / f"files-{hashlib.sha1(text + ' '.join([*flags, cpu]).encode()).hexdigest()[:16]}.so"
    if not out.exists():
        part = out.with_suffix(f".{os.uname().nodename}.{os.getpid()}")
        subprocess.run(["g++", *flags, str(source), "-o", str(part)], check=True)
        os.replace(part, out)
    return _load(out)


def _load(path):
    lib = ctypes.CDLL(str(path)); lib.filter_size.restype = lib.decode.restype = ctypes.c_int64; lib.model_new.restype = ctypes.c_void_p
    return lib


def _call(name, *args):
    return getattr(_lib(), name)(*(ctypes.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else ctypes.c_int64(a) if isinstance(a, int) else a for a in args))


def make_filter(pedestal=29490.0, n_bits=15, tau=PULSE["tau"], peak=PULSE["peak"], jitter=PULSE["jitter"], noise=0.0):
    """The integers of codec.cpp's Filter for a pulse of three exponentials without net area, or with tau=None for any other waveform. They decide the size, never the samples. `noise`: of the
    electronics, standard deviation in ADC per sample."""
    if abs(peak) < 0.01: raise ValueError("the pulse is smaller than 0.01 ADC")
    fixed = lambda x, bits: np.rint(np.asarray(x) * 2.0**bits).astype(np.int64).ravel()
    def fill(decay, jump, jump_y, jump_var, one):
        return np.concatenate([fixed(decay[:, None] ** np.arange(RUN + 1), 28), fixed([(decay[A] * decay[B]) ** k for k in (1, RUN)], 20), fixed(jump, 16), fixed(jump_y, 16),
                               fixed(jump_var, 20), fixed(0.15 + noise**2, 20), fixed(0.55 + 2.5 * noise, 14), fixed(pedestal, 14), [(1 << n_bits) - 1],
                               fixed([(1 - 2.0**-k) ** RUN for k in (4, 9)], 16), fixed(peak / 50, 14), one.ravel()])
    A, B = np.triu_indices(3); one = np.zeros((64, 14), np.int64)
    if tau is None: return fill(np.array([0, 0, 1.0]), [0, 0, 0, 0, 0, 1], [0, 0, 1], 1.0, one)  # the next sample is like this one
    tau = np.array(tau); b = -(tau[1] - tau[0]) / (tau[2] - tau[0]); amp = np.array([-(1 + b), 1, b]) * tau
    edge = np.arange(100_001)[:, None] / 10
    amp *= peak / abs(np.diff((amp * np.exp(-edge / tau)).sum(1)) * 10).max()
    decay = np.exp(-1 / tau); u = (np.arange(1000)[:, None] + 0.5) / 1000            # u: from the photoelectron to its tick's end
    left = amp * (1 - decay) * np.exp(-u / tau); own = -(amp * np.exp(-u / tau)).sum(1)  # in the next sample by exponential, in its own
    second = (1 + jitter**2) / 1000; var = second * (own**2).sum()
    # One photoelectron alone: what it leaves (mean, slope, covariance) as a linear function of what it does to its own sample, in bins of |peak| / 50
    z = np.linspace(-4, 4, 161); weight = np.tile(np.exp(-z**2 / 2) / np.exp(-z**2 / 2).sum() / len(u), (len(u), 1)); charge = 1 + jitter * z
    y, g = own[:, None] * charge, left[:, None] * charge[:, None]; width = peak / 50
    for k in range(63):
        at = (k + 0.5) * width; near = abs(y - at) < 1.5 * abs(width); w = weight[near]
        if w.sum() < 2e-4: continue
        w = w / w.sum(); dy, dg = y[near] - at, g[near]; my, mg = w @ dy, w @ dg
        slope = (w * (dy - my)) @ (dg - mg) / (w @ (dy - my)**2); rest = dg - mg - np.outer(dy - my, slope); cov = (rest * w[:, None]).T @ rest
        one[k] = np.concatenate([[1], fixed(at, 14), fixed(mg - slope * my, 14), fixed(slope, 16), fixed(cov[A, B], 20)])
    return fill(decay, second * (left.T @ left)[A, B] / var, second * left.T @ own / var, var, one)


def _train(hist, tables=TABLES, rounds=8):
    """Contexts with similar residuals share a table: k-means under the code length. -> map [CONTEXTS] uint8, freq [tables, SYMBOLS] uint16."""
    used = np.flatnonzero(hist.sum(1)); h = hist[used].astype(np.float64); n = h.sum(1)
    p = h / n[:, None]; order = np.argsort((p * np.arange(SYMBOLS)).sum(1))            # start: equal shares of the code length along the mean symbol
    cost = -(h * np.log2(p, where=p > 0, out=np.zeros_like(p))).sum(1) + 1
    which = np.empty(len(used), int); which[order] = np.minimum(cost[order].cumsum() / cost.sum() * tables, tables - 1).astype(int)
    for _ in range(rounds):
        total = np.zeros((tables, SYMBOLS)); np.add.at(total, which, h)
        q = total + 1e-3; which = (h @ -np.log2(q / q.sum(1, keepdims=True)).T).argmin(1)
    total = np.zeros((tables, SYMBOLS)); np.add.at(total, which, h); total[:, [0, 1, -1]] += 1e-9  # either flag and the escape are always possible
    freq = np.where(total > 0, np.maximum(np.rint(total / total.sum(1, keepdims=True) * SLOTS), 1), 0).astype(int)
    for f in freq:
        while (over := f.sum() - SLOTS): k = f.argmax(); f[k] -= min(over, f[k] // 2) if over > 0 else over
    table = np.full(CONTEXTS, -1); table[used] = which                                    # an unseen context: like the one with the next smaller variance
    grid = table[:-128].reshape(112, -1)
    for s in range(1, 112): grid[s] = np.where(grid[s] < 0, grid[s - 1], grid[s])
    for s in range(110, -1, -1): grid[s] = np.where(grid[s] < 0, grid[s + 1], grid[s])
    table[table < 0] = which[n.argmax()]
    return table.astype(np.uint8), freq.astype(np.uint16)


def _pack(arrays):
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    head = json.dumps([[k, v.dtype.str, v.shape] for k, v in arrays.items()]).encode() + b"\n"
    return zlib.compress(head + b"".join(v.reshape(-1, 1).view(np.uint8).T.tobytes() for v in arrays.values()))


def _unpack(data):
    head, data = zlib.decompress(data).split(b"\n", 1); out, at = {}, 0
    for name, dtype, shape in json.loads(head):
        size = np.dtype(dtype).itemsize; n = math.prod(shape)
        out[name] = np.frombuffer(data, np.uint8, n * size, at).reshape(size, n).T.copy().view(dtype).reshape(shape); at += n * size
    return out


def _claim(path):
    """`path`.part, opened or made, for this writer alone on any node, until it is closed or the process ends, however. What another one has written stays as it is."""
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


def _append(dataset, x):
    dataset.resize(len(dataset) + 1, 0); dataset[-1] = x


def _bits32(name, x):
    x = operator.index(x)  # raises for anything that is no integer
    if not 0 <= x < 2**32: raise ValueError(f"the {name} {x} does not fit into 32 bits")
    return x


def _level(noise):
    """ADC -> the file's unit, 2^-16 ADC."""
    if not 0 <= noise < 2**15: raise ValueError(f"a noise level of {noise} ADC")
    return round(noise * 65536)


def _checksum(attrs):
    """HDF5 has checksums of its own for all attributes but strings."""
    return zlib.crc32(b"".join(k.encode() + (v.encode() if isinstance(v, str) else np.asarray(v).tobytes()) for k, v in sorted(attrs.items()) if k != "checksum"))


class _File:
    models = []

    def add_model(self, table, freq):
        if len(self.filter) != _call("filter_size") or len(table) != CONTEXTS or table.max() >= len(freq) or (freq.sum(1) != SLOTS).any(): raise ValueError("damaged coder constants")
        keep = [np.ascontiguousarray(x) for x in (table, freq)]  # the C++ side points into them
        if not (model := _call("model_new", self.filter, *keep, len(freq))): raise ValueError("damaged coder constants")
        self.models = [*self.models, (ctypes.c_void_p(model), keep)]

    def close(self):
        for handle, _ in self.models: _call("model_delete", handle)
        self.models = []; self.file.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


class Writer(_File):
    def __init__(self, path, n_channels, seed, key, changes=(), dark_rate=0.0, noise=3.7, pedestal=29490.0, n_bits=15, label_key="interaction", pulse=PULSE, threads=8,
                 physical=False, cherenkov=False, argon39=False, quenching=False, **config):
        """Writes `path`.part, and calls it `path` when it is closed; if an exception ends the `with`, or nobody closes it, it stays `path`.part. BlockingIOError if another writer has that in hand.
        `seed`: the user's, given to Simulator. `key`: Simulator.key, made of the seed and the mesh; the noise follows from it. `changes`: the names of those that were on. `dark_rate`: Hz per PMT.
        `physical`, `cherenkov`, `argon39`, `quenching`: the Simulator's attributes of these names. `noise`: ADC per sample, added by the reader. `pulse` helps the coder. Neither changes the samples that are stored.
        `config`: more attributes for /config, such as dataset_name, file_index, source_file."""
        if not 0 < n_channels <= 2**30: raise ValueError("noise.h has room for 2^30 PMTs")
        if not 0 <= dark_rate < math.inf: raise ValueError(f"a dark rate of {dark_rate} Hz")
        if (cherenkov or argon39 or quenching) and not physical: raise ValueError("Cherenkov light, argon-39 and quenching need the physical mode")
        settings = dict(format="goop_cuda events", version=1, tick_ns=1.0, n_channels=n_channels, pedestal=pedestal, n_bits=n_bits, digitized=True, label_key=label_key, seed=_bits32("seed", seed), simulator_key=_bits32("key", key),
                        changes=json.dumps(sorted(changes)), physical=bool(physical), cherenkov=bool(cherenkov), argon39=bool(argon39), quenching=bool(quenching), dark_rate_hz=dark_rate, noise_level=_level(noise), noise_unit=2.0**-16, pulse=json.dumps(pulse))
        if twice := config.keys() & {*settings, "n_events", "checksum"}: raise ValueError(f"{sorted(twice)} cannot be set")
        self.filter = make_filter(pedestal, n_bits, **pulse)
        self.path, self.events = os.fspath(path), set()
        self.claim = _claim(self.path)  # HDF5's own lock comes after it has emptied the file
        self.file, self.threads, self.n_channels, self.key, self.background = h5py.File(self.path + ".part", "w", libver="latest", locking=False), threads, n_channels, settings["simulator_key"], {DARK: dark_rate > 0, ARGON39: argon39}
        self.out, self.trained, self.rate = np.empty(0, np.uint8), 0, 0  # the coded units; samples and bytes per sample of the event that the tables come from
        attrs, coder = self.file.create_group("config").attrs, self.file.create_group("coder")
        attrs.update(config | settings)  # without n_events, which close() adds
        attrs["checksum"] = _checksum(attrs)
        coder["filter"] = self.filter
        self.tables = [coder.create_dataset(name, (0, *shape), dtype, maxshape=(None, *shape), chunks=(1, *shape), compression="gzip", shuffle=True)
                       for name, dtype, *shape in (("map", np.uint8, CONTEXTS), ("freq", np.uint16, TABLES, SYMBOLS))]

    def close(self):
        if not self.file: return
        attrs = self.file["config"].attrs
        attrs["n_events"] = len(self.events)
        attrs["checksum"] = _checksum(attrs)
        super().close()
        os.replace(self.path + ".part", self.path)
        self.claim.close()

    def __exit__(self, error, *_):
        if error is None: self.close()
        else: super().close(), self.claim.close()

    def write(self, event, labels, adc, offsets, t0_ns, pmt_id, chunks, pe_counts):
        """`event`: the simulation's number of it, once per file. `labels`: of the groups, that is interactions, ARGON39, or DARK for the dark counts. Then the fields of goop_cuda.waveform.Waveforms
        in their order: offsets [chunk + 1] cuts adc into chunks, chunks [group + 1] cuts those into groups; t0_ns and pmt_id have a row per chunk, pe_counts [group, channel]."""
        labels, adc, offsets, t0_ns, pmt_id, chunks, pe_counts = (np.ascontiguousarray(x) for x in (labels, adc, offsets, t0_ns, pmt_id, chunks, pe_counts))
        G, K = len(chunks) - 1, len(offsets) - 1
        if adc.dtype != np.uint16 or offsets.dtype != np.int64: raise ValueError("adc must be uint16 and offsets int64")
        if any(x.dtype.kind != "i" for x in (labels, chunks)) or any(x.dtype.kind not in "iu" for x in (pmt_id, pe_counts)):
            raise ValueError("labels and chunks must be signed integers, pmt_id and pe_counts integers")
        for cut, end in (offsets, len(adc)), (chunks, K):
            if cut[0] or cut[-1] != end or (np.diff(cut) < 0).any(): raise ValueError("offsets must rise from 0 to len(adc), chunks from 0 to len(offsets) - 1")
        if (t0_ns.shape, pmt_id.shape, labels.shape, pe_counts.shape) != ((K,), (K,), (G,), (G, self.n_channels)) or len(np.unique(labels)) != G:
            raise ValueError("t0_ns and pmt_id need a row per chunk, pe_counts one per group, and each group a label of its own")
        if not np.isfinite(t0_ns).all(): raise ValueError("t0_ns is not finite")
        for label, on in self.background.items():
            if (label in labels) != on: raise ValueError(f"the labels {DARK} and {ARGON39} are for dark counts and argon-39: an event has them if the writer was given a dark_rate and argon39, and only then")
        if (event := _bits32("event number", event)) in self.events: raise ValueError(f"the file has an event {event} already")
        if K and not 0 <= pmt_id.min() <= pmt_id.max() < self.n_channels: raise ValueError(f"PMTs {pmt_id.min()} to {pmt_id.max()}, but there are {self.n_channels}")

        units, start = [0], 0
        for end in chunks[1:].tolist():
            while start < end:
                start = min(end, int(np.searchsorted(offsets, offsets[start] + UNIT)))
                units.append(start)
        units = np.array(units, np.int64)
        size, sums = self._encode(adc, offsets, units)
        head = dict(labels=labels, chunks=chunks, length=np.diff(offsets), units=units, unit_bytes=size, unit_hash=sums, t0_ns=t0_ns, pmt_id=pmt_id, pe_counts=pe_counts)
        packed = _pack(head)
        if any(a.dtype != b.dtype or a.tobytes() != b.tobytes() for a, b in zip(head.values(), _unpack(packed).values())): raise RuntimeError("the head does not come back")

        # The noise's seed is a hash of the simulation's key, the event's number and how many photoelectrons each PMT has from each interaction. So an event has the same noise in
        # any file, with or without dark counts and argon-39, and another event has its own, even if two inputs or two readouts were given the same key and number.
        light = ~np.isin(labels, (DARK, ARGON39))
        known = b"%d %d " % (self.key, event) + labels[light].astype("<i8").tobytes() + pe_counts[light].astype("<i8").tobytes()
        noise_seed = int.from_bytes(hashlib.sha256(known).digest()[:8], "little")
        begin = 2 * offsets[units[:-1]]
        parts = [np.frombuffer(len(packed).to_bytes(4, "little") + packed, np.uint8), *(self.out[a:a + abs(b)] for a, b in zip(begin.tolist(), size.tolist()))]
        data = self.file.create_dataset(f"event_{len(self.events):03d}", data=np.concatenate(parts))
        data.attrs.update(event=np.uint32(event), noise_seed=np.uint64(noise_seed), coder=len(self.models) - 1)
        self.events.add(event)

    def _encode(self, adc, offsets, units):
        """Fills self.out -> the bytes of each unit and the hash of its samples. An event gets tables of its own if there are none yet, or if they pay: tried when it is much longer
        than the event that the last ones come from, codes much worse, or has units that the coder does not shrink."""
        n = len(units) - 1
        size, sums = np.zeros(n, np.int64), np.zeros(n, np.uint32)
        if not len(adc): return size, sums
        if len(self.out) < 2 * len(adc): self.out = np.empty(2 * len(adc), np.uint8)  # kept, because its first use costs as much as the coding
        def encode():
            _call("encode", self.models[-1][0], adc, offsets, units, n, self.threads, self.out, size, sums)
            return int(abs(size).sum())
        used = encode() if self.models else 0
        if self.trained * 4 < len(adc) or used > 1.5 * self.rate * len(adc) + MODEL_BYTES or size.min() < 0:
            hist, before = np.zeros((self.threads, CONTEXTS, SYMBOLS), np.int64), self.models
            _call("count", self.filter, adc, offsets, units, n, self.threads, hist)
            model = _train(hist.sum(0))
            self.add_model(*model)
            new = encode()
            if not before or new + MODEL_BYTES < used:
                for d, x in zip(self.tables, model): _append(d, x)
                used = new
            else:
                _call("model_delete", self.models[-1][0])
                self.models = before
                encode()
            self.trained, self.rate = max(len(adc), self.trained), used / len(adc)
        return size, sums


class Reader(_File):
    def __init__(self, path, threads=8, partial=False):
        """`partial`: also a file that was not closed or has lost events."""
        self.file, self.threads = h5py.File(path, "r"), threads
        self.config = dict(self.file["config"].attrs) if "config" in self.file else {}
        if (self.config.get("format"), self.config.get("version")) != ("goop_cuda events", 1): raise ValueError(f"{path}: unknown format")
        if _checksum(self.config) != self.config["checksum"]: raise ValueError(f"{path}: /config is damaged")
        self.n_events, coder = sum(k.startswith("event_") for k in self.file), self.file["coder"]
        if not partial and self.config.get("n_events") != self.n_events: raise ValueError(f"{path} has {self.n_events} events, not the {self.config.get('n_events', 'number')} of a file that was closed")
        self.filter = coder["filter"][:]
        for model in zip(coder["map"][:], coder["freq"][:]): self.add_model(*model)

    def __len__(self): return self.n_events

    def _event(self, i):
        """All bytes of an event, its head, and where each unit begins in the bytes."""
        data = self.file[f"event_{i:03d}"][:]
        size = int.from_bytes(data[:4].tobytes(), "little") + 4
        head = _unpack(data[4:size].tobytes())
        at = size + np.concatenate([[0], abs(head["unit_bytes"]).cumsum()])
        if at[-1] != len(data): raise ValueError(f"event {i} is damaged")
        return data, head, at

    def labels(self, i):
        return self._event(i)[1]["labels"]

    def read(self, i, labels=None, dark=True, argon39=True):
        """The arrays that were written for the file's event i, bit for bit: of all groups, or of the interactions `labels` (one, or several).
        `dark`, `argon39`: with the dark counts and argon-39's light, if the event has any."""
        (data, head, at), coder = self._event(i), self.file[f"event_{i:03d}"].attrs["coder"]
        known, chunks, units = head["labels"], head["chunks"], head["units"]
        keep = np.ones(len(known), bool)
        if labels is not None:
            labels = np.atleast_1d(np.asarray(labels, np.int64))
            if not np.isin(labels, known).all(): raise KeyError(f"event {i} has the labels {known.tolist()}, not all of {labels.tolist()}")
            keep = np.isin(known, labels)
        keep[known == DARK] = dark
        keep[known == ARGON39] = argon39
        cut = lambda sizes: np.concatenate([[0], sizes.cumsum()]).astype(np.int64)
        rows = lambda ends: np.concatenate([np.arange(ends[g], ends[g + 1]) for g in np.flatnonzero(keep)] or [np.empty(0, np.int64)])
        chunk, unit = rows(chunks), rows(np.searchsorted(units, chunks))
        offsets = cut(head["length"][chunk])
        adc = np.empty(offsets[-1], np.uint16)
        if len(adc) and _call("decode", self.models[coder][0], data, at[unit], head["unit_bytes"][unit], head["unit_hash"][unit],
                              offsets, cut(np.diff(units)[unit]), len(unit), self.threads, adc):
            raise ValueError(f"event {i} is damaged")
        return dict(labels=known[keep], adc=adc, offsets=offsets, t0_ns=head["t0_ns"][chunk], pmt_id=head["pmt_id"][chunk],
                    chunks=cut(np.diff(chunks)[keep]).astype(chunks.dtype), pe_counts=head["pe_counts"][keep])

    def view(self, i, labels=None, dark=True, noise=None, window=None, argon39=True):
        """The sum of what `read` gives as one waveform set, its chunks in the order of PMT and time: what the PMTs would have recorded.
        `noise`: ADC per sample, None for the file's level, 0 for none. `window`: two times in whole ns; every PMT then has one chunk from the first to the second, with noise also
        where there is no light. pe_counts counts the whole event in any case."""
        w, attrs = self.read(i, labels, dark, argon39), self.file[f"event_{i:03d}"].attrs
        level = int(self.config["noise_level"]) if noise is None else _level(noise)
        pedestal, top = self.config["pedestal"], (1 << int(self.config["n_bits"])) - 1
        if pedestal % 1 and len(w["labels"]) > 1: raise ValueError("groups can only be added about a whole pedestal")
        begin = w["t0_ns"].astype(np.int64)
        order = np.lexsort((begin, w["pmt_id"]))
        if (begin != w["t0_ns"]).any() or abs(begin).max(initial=0) >= LAST_TICK: raise ValueError(f"event {i}: ticks are exact for chunks that start at a whole ns below 2^24 = 16.8 ms")
        end = (begin + np.diff(w["offsets"]))[order]
        begin, pmt, at = begin[order], w["pmt_id"][order], w["offsets"][:-1][order]
        if window is None:  # chunks of one PMT that overlap become one
            line = np.cumsum(np.diff(pmt, prepend=pmt[:1]) != 0) << 40
            reach = np.maximum.accumulate(line + end)
            first = np.flatnonzero(np.append(True, (line + begin)[1:] >= reach[:-1])[:len(pmt)])
            last = np.append(first[1:], len(pmt))[:len(first)]
            start, stop, pmt = begin[first], (reach - line)[last - 1], pmt[first]
        else:
            if not -LAST_TICK < window[0] <= window[1] or window[0] >= LAST_TICK: raise ValueError(f"window {window}")
            C = int(self.config["n_channels"])
            every = np.arange(C)
            first, last = (np.searchsorted(pmt, every, side) for side in ("left", "right"))
            start, stop, pmt = np.full(C, window[0], np.int64), np.full(C, window[1], np.int64), every
        offsets = np.concatenate([[0], (stop - start).cumsum()]).astype(np.int64)
        adc = np.empty(offsets[-1], np.uint16)
        _call("view", w["adc"], at, begin, end, first, last, start, pmt.astype(np.int64), offsets, len(start), round(pedestal), top,
              level, ctypes.c_uint64(int(attrs["noise_seed"])), int(attrs["event"]), self.threads, adc)
        return dict(adc=adc, offsets=offsets, t0_ns=start.astype(np.float32), pmt_id=pmt, pe_counts=w["pe_counts"].sum(0))
