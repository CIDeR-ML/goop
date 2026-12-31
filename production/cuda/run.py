"""The light of whole edep-sim jobs: GOOP's production/run_batch.py with doraemon_wire.yml or doraemon_pixel.yml, done by goop_cuda. How to use it: production/cuda/README.md.
    python production/cuda/run.py wire OUT edepsim_jNNNNNN-NNNNNN_step.h5 [more jobs] sim_wire_step_deposit_....h5 [more] --seed 1
One file per edep-sim job, OUT/optical_wire_sensor_optical_jNNNNNN-NNNNNN.h5, in GOOP's layout. A file has this name only when it is complete; run again, it makes those that are missing.
An input that cannot be read or an event that cannot be right costs the file of its job, not the others: the end says which are missing and why, and the exit code is 1. Any other error ends the run."""
import argparse
import functools
import itertools
import json
import mmap
import multiprocessing
import os
import pathlib
import queue
import signal
import sys
import threading
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import h5py
import hdf5plugin  # noqa: F401  the filter of the input files
import numpy as np
import torch
from goop_cuda.files import LAST_TICK, Writer
from goop_cuda.simulator import COLUMNS, Simulator

DETECTORS = dict(wire="detector_config_reflect_reflect3wires", pixel="detector_config_pixel")  # chroma-lar's, as in GOOP's configurations
IDS = "job_id", "job_event", "event_id"
LAST = 2**23 - 2  # the simulator's last event number
MOST = 1e9  # photons of a step: 20 GeV in one place
LIMIT = 60  # seconds that a process of `elsewhere` may compute, waiting for the disk not counted, from one look into a file to the next; those of a sound file take below 1
hung, now = set(), None  # the files that HDF5 did not come back from; in a process of `elsewhere`, the one it reads


def number(event_id, readout):
    """The event's number for the random numbers. dprod's event_id occurs once in a campaign, and both readouts simulate the same events: wire has the even numbers, pixel the odd ones."""
    n = 2 * event_id + (readout == "pixel")
    if not 0 <= n <= LAST: raise ValueError(f"event_id {event_id} does not fit: one seed has random numbers for the events 0 to {(LAST - 1) // 2}")
    return n


def reading(path):
    """`path`, which is read from here on; or an error, if HDF5 has not come back from it."""
    if str(path) in hung: raise OSError(f"{path} is damaged, HDF5 does not come back from it")
    if now is not None:
        now[0] = os.fsencode(path)
        signal.setitimer(signal.ITIMER_VIRTUAL, LIMIT)
    return path


def entries(f):
    return sorted(k for k in f if k.startswith("entry_"))


def numbers(entry):
    return tuple(int(entry.attrs[a]) for a in IDS)


class Deposits:
    """JAXTPC's step_deposit files: the photons of each step."""
    def __init__(self, paths, readout):
        self.open, self.unread, self.where, self.skipped, self.bad = functools.cache(h5py.File), [], {}, {}, []
        for path in paths:
            try:
                with h5py.File(reading(path)) as f: made_for = f["config"].attrs["readout_type"]
            except Exception as e: self.unused(path, e); continue
            if made_for != readout: raise ValueError(f"{path} was made for {made_for}, not for {readout}")
            self.unread.append(path)

    def unused(self, path, e):
        self.bad.append(f"{path}: {e}")
        print(f"{path} is not used, neither a step file nor readable step deposits: {e}", flush=True)

    def load(self, event_id):
        """-> the file, the rows of the edep-sim step file and the photons of each; or why there are none, None, None."""
        while event_id not in self.where and event_id not in self.skipped:
            if not self.unread: raise ValueError(f"no step_deposit file has the event {event_id} or says why not" + "".join(f"; not readable: {x}" for x in self.bad))
            path = self.unread.pop(0)
            try:
                f = self.open(reading(path))
                self.where |= {int(f[k].attrs["event_id"]): (path, k) for k in entries(f)}
                if "skipped" in f: self.skipped |= dict(zip(f["skipped/event_id"][:].tolist(), f["skipped/reason"].asstr()[:]))
            except Exception as e: self.unused(path, e)
        if event_id not in self.where: return f"JAXTPC: {self.skipped[event_id]}", None, None
        path, entry = self.where[event_id]
        volumes = [(np.cumsum(v["step_index"][:].astype(np.int64)), v["photons"][:]) for v in self.open(reading(path))[entry].values() if "step_index" in v]
        if not volumes: return "no deposits", None, None
        if any(len(r) != len(p) for r, p in volumes): raise ValueError(f"{path}, {entry}: not one number of photons for each step")
        rows, photons = map(np.concatenate, zip(*volumes))
        if (wrong := ~((photons >= 0) & (photons <= MOST))).any(): raise ValueError(f"{path}, {entry}, step {rows[wrong][0]}: {photons[wrong][0]} photons")
        return str(path), rows, np.ceil(photons).astype(np.int32)


def load(path, deposits, columns, first=0):
    """The events of an edep-sim step file, in the order and with the steps of GOOP's Format3Source (its production/inputs.py): ids, the file of the photons, the arguments of Simulator.simulate;
    or ids, why the event cannot be simulated, None. Light belongs to the interaction whose primary is the ancestor of the step's particle. `columns`: those that the physical mode needs. `first`: the event to begin with."""
    beside = path.with_name(path.name.replace("_step.h5", "_mctruth.h5"))
    with h5py.File(reading(path)) as steps, h5py.File(reading(beside)) as truth:
        reading(path)
        if not entries(steps): raise ValueError(f"{path} has no events")
        for k in entries(steps)[first:]:
            reading(path)
            ids = numbers(steps[k])
            reading(beside)
            if ids != numbers(truth[k]): raise ValueError(f"{path} and its mctruth file have different events in {k}")
            source, rows, photons = deposits.load(ids[-1])
            if rows is None:
                yield ids, source, None
                continue
            reading(beside)
            particle, primary = truth[k]["particle"].fields(["ancestor_track_id", "pdg", "mass"])[:], truth[k]["primary"][:]
            interaction = np.full(len(particle), -1, np.int32)
            interaction[primary["track_id"]] = primary["interaction_id"]
            reading(path)
            track = steps[k]["track_id"][:][rows]
            more = {c: particle[c][track] if c in ("pdg", "mass") else steps[k][c][:][rows] for c in columns}
            x = dict(pos=steps[k]["positions"][:][rows], n_photons=photons, t_step=steps[k]["t"][:][rows], labels=interaction[particle["ancestor_track_id"][track]], **more)
            for c, v in x.items():
                if not (good := np.isfinite(v).all(tuple(range(1, v.ndim)))).all(): raise ValueError(f"{path}, {k}, step {rows[~good][0]}: {c} is {v[~good][0]}")
            t = x["t_step"].astype(float)
            if (late := t - t.min(initial=np.inf) > LAST_TICK).any(): raise ValueError(f"{path}, {k}, step {rows[late][0]}: t_step is {t[late][0]}, more than {LAST_TICK} ns after the event's first step at {t.min()}")
            yield ids, source, x


def every(paths, deposits, columns, first=0):
    """(path, *event) for the events of all files, of the first file from event `first` on. After a file's last one come (path, None, None, None), or if it cannot be read to its end (path, None, why, None)."""
    for path in paths:
        why = None
        try:
            for event in load(path, deposits, columns, first): yield path, *event
        except Exception as e: why = f"{type(e).__name__}: {e}"
        first = 0
        yield path, None, why, None


def configs(files):
    """(input, None, None, the /config of its finished file), or if that cannot be read (input, None, why, None)."""
    for source, path in files:
        why = config = None
        try:
            with h5py.File(reading(path)) as f:
                config = dict(f["config"].attrs)
                if config["n_events"] != sum(k.startswith("event_") for k in f): raise ValueError("events are missing")
        except Exception as e: why = f"is there, but damaged: {e}"
        yield source, None, why, config


def ahead(items, n):
    """`items`, made in a thread of its own, up to `n` before they are asked for."""
    ready = queue.Queue(n)
    def make():
        try:
            for x in items: ready.put((x, None))
            ready.put((None, None))
        except Exception as e: ready.put((None, e))
    threading.Thread(target=make, daemon=True).start()
    while (x := ready.get())[0] is not None: yield x[0]
    if x[1]: raise x[1]


def elsewhere(make):
    """The items of make(0, 0), made in a process of its own, from now on: HDF5 holds Python's lock while it reads, and the simulation needs the lock at each of its kernels. If one of the processes dies, the other one ends too.
    But in a file with damaged texts HDF5 can compute for ever. The process then ends at its LIMIT, and another one goes on with make(files that are done, events of the next one that are done), without that file."""
    fork = multiprocessing.get_context("fork")
    here, there = fork.Pipe(duplex=False)
    done, path = (np.frombuffer(mmap.mmap(-1, 4096), kind) for kind in ("i8", "S4096"))  # seen by all three; multiprocessing would give the memory of its arrays to the next call
    def work():
        global now
        now = path
        try:
            for x in make(*done[:2]):
                there.send((x, None))
                done[:2] = (done[0] + 1, 0) if x[1] is None else (done[0], done[1] + 1)
            there.send((None, None))
        except BrokenPipeError: pass  # the simulation has ended
        except Exception as e: there.send((None, e))
    def watch():  # a process between the two, because the one with the GPU must not fork
        here.close()
        while True:
            if not (pid := os.fork()): work(); os._exit(0)
            if os.WTERMSIG(os.waitpid(pid, 0)[1]) != signal.SIGVTALRM: break
            hung.add(os.fsdecode(path[0]))
    fork.Process(target=watch, daemon=True).start()
    there.close()
    def take():
        while (x := here.recv())[0] is not None: yield x[0]
        if x[1]: raise x[1]
    return take()


def simulate(sim, readout, events, spent):
    """`events`: from `every`; an event that the simulator refuses ends its file, too. `spent`: adds up the seconds of waiting for an event, of simulating, and of waiting until the writer takes one."""
    clock, refused = time.perf_counter(), None
    def lap(k):
        nonlocal clock
        before, clock = clock, time.perf_counter()
        spent[k] += clock - before
    for path, ids, source, x in events:
        if path == refused: continue
        lap(0)
        n = out = None
        try:
            if ids: n = number(ids[-1], readout)
            if x: out = sim.simulate(**x, event=n)
        except (ValueError, torch.cuda.OutOfMemoryError) as e: refused, ids, source = path, None, f"event {dict(zip(IDS, ids))}: {e}"
        lap(1)
        yield path, ids, source, n, out
        lap(2)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("readout", choices=DETECTORS)
    a.add_argument("out", type=pathlib.Path, help="folder for the files")
    a.add_argument("inputs", type=pathlib.Path, nargs="+", help="edep-sim step files (*_step.h5, each with its *_mctruth.h5 next to it) and JAXTPC's step_deposit files of the same events and of this readout, both in order")
    a.add_argument("--seed", type=int, required=True, help="one for the whole campaign, wire and pixel; another one for another campaign")
    for k, what in dict(physical="physical optics instead of GOOP's (goop_cuda/docs/PHYSICAL.md)", cherenkov="with Cherenkov light; needs --physical", argon39="with argon-39's decays; needs --physical",
                        quenching="multiply each step's mean number of scintillation photons by 0.71 (protons, other baryons, d, t; SBND's QProton) or 0.43 (He-3, alphas, heavier nuclei; LArSoft's QAlpha); needs --physical").items():
        a.add_argument(f"--{k}", action="store_true", help=what)
    a.add_argument("--dark-rate", type=float, default=2000.0, metavar="HZ", help="dark counts per PMT, a group of their own in the file; 2000")
    a.add_argument("--noise", type=float, default=3.7, metavar="ADC", help="electronic noise per sample, which goop_cuda.files.view adds; 3.7")
    a = a.parse_args()
    inputs = [q if (q := p.resolve()).name == p.name else p.parent.resolve() / p.name for p in a.inputs]  # a link to a file of another name keeps its own: it says which job this is, and the mctruth file is beside it
    files = {p: a.out / f"optical_{a.readout}_sensor_optical_{p.name.removeprefix('edepsim_').removesuffix('_step.h5')}.h5" for p in inputs if p.name.endswith("_step.h5")}
    if not files or len({*files.values()}) < sum(p.name.endswith("_step.h5") for p in inputs): raise ValueError("give at least one *_step.h5, and none twice")
    missing = [p for p in files if not files[p].exists()]
    deposits, columns = [p for p in inputs if p not in files], COLUMNS if a.cherenkov else COLUMNS[:1] if a.physical else ()
    finished = elsewhere(lambda n, _: configs([(p, files[p]) for p in files if p not in missing][n:]))
    events = elsewhere(lambda n, first: every(missing[n:], Deposits(deposits, a.readout), columns, first))  # before anything uses the GPU, which a fork does not survive

    from chroma_lar.geometry import build_detector_from_config
    mode = dict(physical=a.physical, cherenkov=a.cherenkov, argon39=a.argon39, quenching=a.quenching)
    sim = Simulator(build_detector_from_config(DETECTORS[a.readout], flatten=True), seed=a.seed, dark_rate_hz=a.dark_rate, **mode)
    failed = {}
    for source, _, why, made in finished:
        if why: failed[source] = why; continue
        wanted = dict(simulator_key=sim.key, changes=json.dumps(sorted(sim.changes)), dark_rate_hz=a.dark_rate, noise_adc=a.noise, source_file=str(source), **mode)
        if other := {k: (made.get(k), v) for k, v in wanted.items() if made.get(k) != v}: raise ValueError(f"{files[source]} exists, but was made otherwise (there, here): {other}")
        print(f"{files[source]} is there already")

    a.out.mkdir(parents=True, exist_ok=True)
    spent, began = [0.0] * 3, time.perf_counter()
    for path, events in itertools.groupby(ahead(simulate(sim, a.readout, ahead(events, 32), spent), 4), key=lambda e: e[0]):
        written, skipped, photons = [], [], set()
        f = Writer(files[path], sim.n_channels, seed=a.seed, key=sim.key, changes=sim.changes, dark_rate=a.dark_rate, noise_adc=a.noise, **mode,
                   dataset_name=f"optical_{a.readout}", detector=DETECTORS[a.readout], source_file=str(path))
        try:
            with f:
                if files[path].exists():  # looked at only now, when no other run can write it
                    pathlib.Path(f"{files[path]}.part").unlink(missing_ok=True)
                    raise FileExistsError(f"another run has made {files[path]} meanwhile")
                for _, ids, source, n, out in events:
                    if ids is None:
                        if source: raise ValueError(source)
                        break  # the end of the file, before anything of the next one is looked at
                    if out is None: skipped.append((*ids, source))
                    else:
                        f.write(n, out.interactions)
                        written.append(ids), photons.add(source)
                for name, rows, more in ("events", written, []), ("skipped", skipped, [("reason", "S200")]):  # row k of `events` is event_k, as in GOOP's files
                    f.file.create_dataset(name, data=np.array(rows, [(k, "i8") for k in IDS] + more), fletcher32=bool(rows))
                f.file["config"].attrs.update(deposit_file=json.dumps(sorted(photons)), file_index=(written + skipped)[0][0])  # the job
        except ValueError as e:
            failed[path] = str(e)
            print(f"{files[path]} is not made: {e}", flush=True)
            continue
        now = time.perf_counter()
        print(f"{files[path]}: {len(written)} events{f', {len(skipped)} skipped' * bool(skipped)}, {(now - began) * 1e3 / max(len(written), 1):.1f} ms per event; "
              "seconds waiting for events %.1f, simulating %.1f, waiting for the writer %.1f" % tuple(spent), flush=True)
        began, spent[:] = now, [0.0] * 3
    if failed: sys.exit(f"{len(failed)} of {len(files)} files failed, the others are made; the same command tries the missing ones again:\n" + "\n".join(f"{files[p]}: {why}" for p, why in failed.items()))


if __name__ == "__main__":
    try: main()
    except Exception:
        sys.stdout.flush(); traceback.print_exc(); sys.stderr.flush()
        os._exit(1)  # at once: Python's own end stops the threads that still simulate in the middle of C++ code, which aborts
