"""production/cuda/run.py on made-up input files of dprod's format 3: every sample against the simulator called directly, an event without deposits, a second call, GOOP's own loader."""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/cuda")]
import h5py
import numpy as np
from events import event, holds
from goop_cuda.simulator import COLUMNS, Simulator
from production.load import list_events, load_event
from scenes import SCENES

IDS = [(3, 0, 0), (3, 1, 1), (3, 2, 2)]  # job_id, job_event, event_id; the last event has no deposits
STEPS = "de", "dx", "p", "theta", "phi"


def inputs(folder):
    """edep-sim's step file, its mctruth file, JAXTPC's step deposits for wire."""
    names = [folder / x for x in ("edepsim_j000000-000000_step.h5", "edepsim_j000000-000000_mctruth.h5", "sim_wire_step_deposit_j000000-000000.h5")]
    with h5py.File(names[0], "w") as steps, h5py.File(names[1], "w") as truth, h5py.File(names[2], "w") as deposits:
        deposits.create_group("config").attrs["readout_type"] = "wire"
        for ids in IDS:
            x, places = event(ids[-1]), [f.create_group(f"entry_{ids[-1]:06d}") for f in (steps, truth, deposits)]
            for g in places: g.attrs.update(zip(("job_id", "job_event", "event_id"), ids))
            # a particle for each kind in each interaction: its row is its track_id, and it is its own ancestor and a primary
            kinds, track = np.unique(np.stack([x["label"], x["pdg"]]), axis=1, return_inverse=True)
            track, N = track.ravel(), kinds.shape[1]
            places[0].update(dict(positions=x["pos"], t=x["t"], track_id=track.astype(np.int32), **{k: x[k] for k in STEPS}))
            mass = np.zeros(N, np.float32); mass[track] = x["mass"]
            places[1]["particle"] = np.array(list(zip(range(N), kinds[1], mass)), [("ancestor_track_id", "i4"), ("pdg", "i4"), ("mass", "f4")])
            places[1]["primary"] = np.array(list(zip(range(N), kinds[0])), [("track_id", "i4"), ("interaction_id", "i4")])
            if ids[-1] == 2: continue
            for v, rows in enumerate((np.flatnonzero(x["pos"][:, 0] < 0), np.flatnonzero(x["pos"][:, 0] >= 0))):  # row numbers as differences, volume by volume
                places[2].create_group(f"volume_{v}").update(dict(step_index=np.diff(rows, prepend=0).astype(np.int32), photons=x["photons"][rows].astype(np.float32)))
    return names


with tempfile.TemporaryDirectory() as folder:
    folder = pathlib.Path(folder)
    given, detector = inputs(folder), SCENES["wire"]().detector
    for options, mode in ([], {}), (["--physical", "--cherenkov", "--argon39", "--quenching"], dict(physical=True, cherenkov=True, argon39=True, quenching=True)):
        call = [sys.executable, str(ROOT / "production/cuda/run.py"), "wire", str(folder / f"out{len(options)}"), str(given[0]), str(given[2]), "--seed", "7", *options]
        said = [subprocess.run(call, capture_output=True, text=True) for _ in range(2)]
        assert not any(r.returncode for r in said), said[0].stderr + said[1].stderr
        assert "2 events, 1 skipped" in said[0].stdout and "is there already" in said[1].stdout, said
        sim = None; sim = Simulator(detector, seed=7, dark_rate_hz=2000.0, **mode)
        made = folder / f"out{len(options)}/optical_wire_sensor_optical_j000000-000000.h5"
        assert list_events(made) == ["event_000", "event_001"]
        with h5py.File(made) as f:
            assert (f["config"].attrs["n_events"], f["config"].attrs["file_index"]) == (2, 3) and [tuple(r) for r in f["events"][:]] == IDS[:2] and f["skipped"]["event_id"].tolist() == [2]
            for i in range(2):
                x = event(i); order = np.argsort(x["pos"][:, 0] >= 0, kind="stable")  # the order of the step deposits
                x = {k: v[order] for k, v in x.items()}
                out = sim.simulate(x["pos"], x["photons"], x["t"], x["label"], event=2 * i, **{k: x[k] for k in COLUMNS})
                assert holds(f, i, out.interactions) and [w.attrs["label"] for w in load_event(made, i)] == sorted(out.labels.tolist())
                print(f"run.py {' '.join(options)}, event {i}: {len(out.waveforms.adc):,d} samples as from the simulator, labels {out.labels.tolist()}", flush=True)
