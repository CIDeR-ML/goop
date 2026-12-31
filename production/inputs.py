"""Event sources for run_batch: each input format yields GOOP's per-step inputs.

``open_source(paths, ...)`` tells the formats apart by the files themselves and
returns a source with

* ``n_events``, ``n_volumes``, ``path`` (the file the events are numbered in),
  ``description``
* ``event_table``: dprod ids per event (``job_id``, ``job_event``, ``event_id``),
  or None when the input has none
* ``load(i)``: read event ``i`` on the CPU (run_batch calls it in its prefetch thread)
* ``light(loaded)``: turn that into GOOP inputs on the main thread; only jaxtpc's
  light simulation does GPU work here
* ``skips``: ``{i: (kind, reason, detail)}`` for the events that are not simulated.
  ``kind`` is ``'upstream'`` for an event JAXTPC skipped (no step_deposit entry; it is
  listed in step_deposit's ``skipped/`` table) and ``'own'`` for an event GOOP itself
  cannot simulate (a step_deposit entry without deposits). run_batch records the
  first in the output's ``issues/`` group (as pysupera does: the event is not an
  input of this stage) and the second in its ``skipped/`` table.

GOOP inputs are numpy ``(pos_mm, n_photons, t_ns, labels, pdgs or None, dE, n_steps)``.
"""

import os

import h5py
import numpy as np

LABEL_KEYS = ('volume', 'interaction', 'track', 'ancestor')
EVENT_ID_DTYPE = [('job_id', 'i8'), ('job_event', 'i8'), ('event_id', 'i8')]

#: skips[i][1] of an event GOOP cannot simulate: its step_deposit entry has no deposits
NO_DEPOSITS = 'no_deposits'


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def read_jaxtpc_skipped(f):
    """{event_id: (reason, detail)} from a JAXTPC file's ``skipped/`` table ({} without one)."""
    if 'skipped' not in f:
        return {}
    g = f['skipped']
    return {int(e): (_text(r), _text(d)) for e, r, d in zip(g['event_id'][()], g['reason'][()], g['detail'][()])}


def file_role(path):
    """'edepsim', 'step' (format-3 edep-sim steps), 'step_deposit' (format-3 JAXTPC)
    or 'jaxtpc_step' (format-2 JAXTPC step file, photons per segment)."""
    with h5py.File(path, 'r') as f:
        if 'pstep' in f:
            return 'edepsim'
        if 'schema' in f:
            return 'step'
        attrs = f['config'].attrs if 'config' in f else {}
        if attrs.get('role') in ('step_deposit', b'step_deposit'):
            return 'step_deposit'
        if int(attrs.get('format_version', 0)) == 2:
            return 'jaxtpc_step'
    raise ValueError(f'{path}: not an edep-sim, format-3 step/step_deposit or format-2 jaxtpc step file')


def open_source(paths, label_key, detector_config=None, total_pad=None, response_chunk_size=None):
    """The event source for these input files (one per role)."""
    if label_key not in LABEL_KEYS:
        raise ValueError(f'label key {label_key!r} is not one of {LABEL_KEYS}')
    roles = {}
    for p in paths:
        r = file_role(p)
        if r in roles:
            raise ValueError(f'two {r} inputs: {roles[r]} and {p}')
        roles[r] = p
    if 'step' in roles:
        if 'step_deposit' not in roles:
            raise ValueError('a format-3 step file needs the step_deposit file of the same events')
        return Format3Source(roles['step'], roles['step_deposit'], label_key)
    if 'edepsim' in roles:
        return EdepsimSource(roles['edepsim'], roles.get('jaxtpc_step'), label_key,
                             detector_config, total_pad, response_chunk_size)
    raise ValueError(f'no events to simulate in {paths}: give an edep-sim file or a format-3 step file')


class Format3Source:
    """dprod format 3, no jaxtpc needed: steps (positions in mm, t in ns, track_id =
    row of mctruth's particle table) from the edep-sim step file, photons per step
    from JAXTPC's step_deposit (its step_index holds row differences), and the
    interaction from the mctruth file next to the step file: a particle's
    ancestor is a primary, which names its interaction."""

    def __init__(self, step_path, deposit_path, label_key):
        import hdf5plugin  # noqa: F401  blosc filters of the production files
        self.path, self._deposit_path, self._label_key = step_path, deposit_path, label_key
        self._mctruth_path = step_path.replace('_step.h5', '_mctruth.h5')
        with h5py.File(deposit_path, 'r') as f:
            self._deposit_entry = {int(f[k].attrs['event_id']): k for k in f if k.startswith('entry_')}
            self.n_volumes = int(f['config'].attrs['n_volumes'])
            jaxtpc_skipped = read_jaxtpc_skipped(f)
            # an entry with no volume holding deposits: nothing to simulate
            empty = {e for e, k in self._deposit_entry.items()
                     if not any('step_index' in g for g in f[k].values() if isinstance(g, h5py.Group))}
        with h5py.File(step_path, 'r') as f:
            self._entries = sorted(k for k in f if k.startswith('entry_'))
            self.event_table = np.array(
                [tuple(int(f[k].attrs[a]) for a in ('job_id', 'job_event', 'event_id')) for k in self._entries],
                dtype=EVENT_ID_DTYPE)
        self.n_events = len(self._entries)
        self.skips = {}
        for i, (job, job_event, eid) in enumerate(self.event_table.tolist()):
            if eid in empty:
                self.skips[i] = ('own', NO_DEPOSITS, f'step_deposit entry {self._deposit_entry[eid]} has no deposits')
            elif eid not in self._deposit_entry:
                if eid not in jaxtpc_skipped:  # missing without a skip record: wrong file pair
                    raise ValueError(f'{deposit_path} has no entry for event {eid} (job {job}, event {job_event}) '
                                     f'of {step_path} and does not list it in skipped/')
                reason, detail = jaxtpc_skipped[eid]
                self.skips[i] = ('upstream', reason, detail)
        self.description = f'format 3 (step + step_deposit {deposit_path})'

    def load(self, i):
        entry = self._entries[i]
        with h5py.File(self.path, 'r') as f:
            pos, t, de, tid = (f[entry][k][:] for k in ('positions', 't', 'de', 'track_id'))
        rows, nph, vol = [], [], []
        with h5py.File(self._deposit_path, 'r') as f:
            for vk, g in f[self._deposit_entry[int(self.event_table['event_id'][i])]].items():
                if 'step_index' not in g:  # a volume without deposits
                    continue
                rows.append(np.cumsum(g['step_index'][:].astype(np.int64)))
                nph.append(np.ceil(g['photons'][:]).astype(np.int32))
                vol.append(np.full(len(rows[-1]), int(vk.split('_')[1]), dtype=np.int32))
        if not rows:
            raise ValueError(f'{self._deposit_path}: event {int(self.event_table["event_id"][i])} has no deposits')
        rows, nph, vol = (np.concatenate(x) for x in (rows, nph, vol))
        tid = tid[rows].astype(np.int64)
        if self._label_key == 'volume':
            lbl = vol
        else:
            with h5py.File(self._mctruth_path, 'r') as f:
                particle, primary = f[entry]['particle'][:], f[entry]['primary'][:]
            anc = particle['ancestor_track_id'][tid].astype(np.int64)
            if self._label_key == 'interaction':
                interaction = np.full(len(particle), -1, dtype=np.int32)
                interaction[primary['track_id']] = primary['interaction_id']
                lbl = interaction[anc]
            else:
                lbl = tid if self._label_key == 'track' else anc
        return (pos[rows].astype(np.float32), nph, t[rows].astype(np.float32), lbl.astype(np.int32),
                None, de[rows].astype(np.float32), len(rows))

    def light(self, loaded):
        return loaded


_JAXTPC_FIELDS = {'interaction': 'interaction_ids', 'track': 'track_ids', 'ancestor': 'ancestor_track_ids'}


class EdepsimSource:
    """edep-sim through jaxtpc's loader. Photons come from jaxtpc's light simulation
    on the GPU, or, given a format-2 jaxtpc step file of the same production, from
    its per-segment photons (events matched by dprod event_id; JAX then stays on
    the CPU)."""

    def __init__(self, path, photons_path, label_key, detector_config, total_pad, response_chunk_size):
        if photons_path:
            os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        import jax
        from tools.geometry import generate_detector
        from tools.loader import load_event
        from tools.simulation import DetectorSimulator
        self._jax, self._load_event = jax, load_event
        self.path, self._photons_path, self._label_key = path, photons_path, label_key
        print(f'  JAX device:     {jax.devices()[0]}')
        self._sim = DetectorSimulator(generate_detector(detector_config), total_pad=total_pad,
                                      response_chunk_size=response_chunk_size, include_track_hits=False)
        self._cfg = self._sim.config
        self.n_volumes = self._cfg.n_volumes
        with h5py.File(path, 'r') as f:
            self.n_events = f['pstep/lar_vol'].shape[0]
            ev = f['dprod/events'] if 'dprod/events' in f else None
            self.event_table = None if ev is None else np.array(
                list(zip(ev['job_id'][:], ev['job_event'][:], ev['event_id'][:])), dtype=EVENT_ID_DTYPE)
        self._photon_entry = {}
        if photons_path:
            import hdf5plugin  # noqa: F401  blosc filter of jaxtpc step files
            if self.event_table is None:
                raise ValueError(f'{path} has no dprod event ids to match {photons_path} by')
            with h5py.File(photons_path, 'r') as f:
                self._photon_entry = {int(f[k].attrs['event_id']): k for k in f if k.startswith('entry_')}
            if not self._photon_entry:
                raise ValueError(f'{photons_path} has no entry_* groups')
        self.skips = {}  # every event is simulated
        self.description = 'edep-sim + ' + (f'photons from {photons_path}' if photons_path else 'jaxtpc light')

    def load(self, i):
        deposits = self._load_event(self.path, self._cfg, event_idx=i)
        if not self._photon_entry:
            return deposits
        with h5py.File(self._photons_path, 'r') as f:
            g = f[self._photon_entry[int(self.event_table['event_id'][i])]]
            # jaxtpc writes no datasets for a volume without deposits
            return deposits, [g[f'volume_{v}/photons'][:] if 'photons' in g[f'volume_{v}']
                              else np.zeros(0, np.float32) for v in range(self.n_volumes)]

    def light(self, loaded):
        if not self._photon_entry:
            filled = self._sim.process_event_light(loaded)
            self._jax.block_until_ready(filled.volumes[0].charge)
            return self._goop_inputs(filled)
        deposits, photons = loaded
        for vol, ph in zip(deposits.volumes, photons):
            if len(ph) != int(vol.n_actual):
                raise ValueError(f'step file has {len(ph)} segments where edep-sim has {int(vol.n_actual)}; '
                                 'is it the same event and jaxtpc configuration?')
        return self._goop_inputs(deposits._replace(
            volumes=[vol._replace(photons=ph) for vol, ph in zip(deposits.volumes, photons)]))

    def _goop_inputs(self, filled):
        """Concatenate the volumes, in global mm. Numpy, not jax.numpy: jax compiles
        each op anew for every event's array sizes (~0.5 s per event)."""
        field = _JAXTPC_FIELDS.get(self._label_key)
        pos, nph, t, lbl, pdg, de = [], [], [], [], [], []
        for v in range(self._cfg.n_volumes):
            vol, vc = filled.volumes[v], self._cfg.volumes[v]
            n = int(vol.n_actual)
            if n == 0:
                continue
            p = np.asarray(vol.positions_mm)[:n]  # volume-local: drift distance, y, z from the centre
            pos.append(np.stack([vc.x_anode_cm * 10.0 - vc.drift_direction * p[:, 0],
                                 p[:, 1] + vc.yz_center_cm[0] * 10.0,
                                 p[:, 2] + vc.yz_center_cm[1] * 10.0], axis=1))
            nph.append(np.ceil(np.asarray(vol.photons)[:n]).astype(np.int32))
            t.append(np.asarray(vol.t0_us)[:n] * 1000.0)  # us -> ns
            pdg.append(np.asarray(vol.pdg)[:n])
            de.append(np.asarray(vol.de)[:n])
            lbl.append(np.full(n, v, dtype=np.int32) if field is None
                       else np.asarray(getattr(vol, field))[:n].astype(np.int32))
        out = tuple(np.concatenate(x) for x in (pos, nph, t, lbl, pdg, de))
        return out + (len(out[0]),)
