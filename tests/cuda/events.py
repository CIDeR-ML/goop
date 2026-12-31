"""Made-up events in liquid argon with the columns that Simulator.simulate takes: straight tracks, energy loss and light yield constant along each. Input for tests, not physics."""
import numpy as np

# PDG code, mass and kinetic energy (MeV), energy loss (MeV/mm), scintillation photons per MeV
TRACKS = [(13, 105.658, 700.0, 0.21, 25_000), (13, 105.658, 500.0, 0.21, 25_000), (-211, 139.570, 300.0, 0.22, 25_000), (11, 0.511, 60.0, 0.20, 25_000), (2212, 938.272, 250.0, 0.8, 19_000), (2212, 938.272, 180.0, 0.9, 18_000),
          (2212, 938.272, 120.0, 1.1, 17_000), (1000010020, 1875.61, 120.0, 1.5, 16_000), (1000010030, 2808.92, 80.0, 2.0, 15_000), (1000020040, 3727.38, 40.0, 30.0, 8_000), (1000180400, 37215.5, 20.0, 200.0, 5_000), (2112, 939.565, 50.0, 0.0, 0)]


def event(number, step=0.4):
    """-> pos, photons, t, label and COLUMNS: three interactions (labels 0, 2, 5), and in the first one another electron 300 us later. Steps of `step` mm; the neutron's have no length and no light."""
    r, rows = np.random.default_rng(number), []
    for k, (pdg, mass, energy, loss, light) in enumerate(TRACKS * 3 + [TRACKS[3]]):
        which = k // len(TRACKS)
        length = min(energy / loss, 1000.0) if loss else 10 * step
        n = int(np.ceil(length / step)); dx = length / n
        direction = r.normal(size=3); direction /= np.linalg.norm(direction)
        along, energies = (np.arange(n) + 0.5) * dx, energy - loss * dx * np.arange(n)  # the middle of each step; the kinetic energy at its start
        rows.append(dict(pos=r.uniform(-900, 900, 3) + along[:, None] * direction, photons=np.full(n, np.ceil(loss * dx * light)), t=(400.0 * which if which < 3 else 3e5) + along / 299.8, label=np.full(n, (0, 2, 5, 0)[which]),
                         pdg=np.full(n, pdg), mass=np.full(n, mass), de=np.full(n, loss * dx), dx=np.full(n, dx * (loss > 0)), p=np.sqrt(energies * (energies + 2 * mass)), theta=np.full(n, np.arccos(direction[2])), phi=np.full(n, np.arctan2(direction[1], direction[0]))))
    return {k: np.concatenate([x[k] for x in rows]).astype(np.int32 if k in ("photons", "label", "pdg") else np.float32) for k in rows[0]}


def holds(file, i, interactions):
    """Whether event i of an open file has these interactions, dicts as from Simulator.simulate, with the types of GOOP's files, and nothing else."""
    event, fields = file[f"event_{i:03d}"], dict(adc="u2", offsets="i8", t0_ns="f4", pmt_id="i4", pe_counts="i4")
    return {*event} == {f"label_{x['label']}" for x in interactions} and all({*event[f"label_{x['label']}"]} == {*fields} and all((d := event[f"label_{x['label']}/{k}"][:]).dtype == fields[k] and np.array_equal(d, x[k]) for k in fields) for x in interactions)
