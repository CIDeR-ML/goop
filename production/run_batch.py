"""
Batch optical simulation: run jaxtpc light generation + GOOP waveform production.

Produces one file type per batch:
    {dataset}_sensor_optical_{NNNN}.h5  — per-PMT SlicedWaveform data (digitized or raw)

See README.md for pipeline details, output schema, and performance benchmarks.

Usage (from project root):
    python3 production/run_batch.py --data events.h5
    python3 production/run_batch.py --data events.h5 --dataset mpvmpr --events 100
    python3 production/run_batch.py --data events.h5 --events 1000 --events-per-file 100
    python3 production/run_batch.py --run-config production/configs/out_full_prod.yml
"""

import argparse
import concurrent.futures
import gc
import json
import os
import queue
import sys
import threading
import time

# Add project root to path so goop/ is importable,
# and jaxtpc/ so its internal `from tools.X` imports resolve
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)
# GOOP_JAXTPC_DIR selects another jaxtpc checkout, e.g. the one a step-file campaign was made with
sys.path.insert(0, os.environ.get('GOOP_JAXTPC_DIR', os.path.join(_project_root, 'jaxtpc')))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import h5py
import numpy as np
import torch
from torch.distributions import Poisson, Uniform, HalfNormal

from goop import OpticalSimulator
from goop.config import (
    apply_flat_overrides,
    aux_photon_sources_config,
    build_optical_config,
    delay_chain_config,
    flatten_config_for_argparse,
    load_run_config,
    pca_lut_path,
    resolve_digitization,
    sampler_config,
)
from goop.io import write_config_light, save_event_light
from goop.utils import voxelize, throw_in_time_window


sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# HELPERS
# =============================================================================

def is_step_file(data_path):
    """True for a jaxtpc step file (entry_NNNNNN groups), False for edep-sim (pstep/)."""
    with h5py.File(data_path, 'r') as f:
        return 'pstep' not in f and 'entry_000000' in f


def get_num_events(data_path):
    with h5py.File(data_path, 'r') as f:
        if 'pstep' in f:
            return f['pstep/lar_vol'].shape[0]
        return sum(1 for k in f if k.startswith('entry_'))


def load_step_event(data_path, event_idx):
    """Read GOOP inputs for one event of a jaxtpc step file (no jaxtpc needed).

    Positions are stored as uint16 * pos_step_mm + per-volume origin, already in
    global mm. Returns numpy (pos_mm, n_photons, t_step_ns, labels, pdgs=None,
    de, total_segs) with the volume index as label.
    """
    import hdf5plugin  # noqa: F401  registers the blosc filter jaxtpc production writes with
    pos, nph, tns, lbl, des = [], [], [], [], []
    with h5py.File(data_path, 'r') as f:
        evt = f[f'entry_{event_idx:06d}']
        for v in range(int(evt.attrs.get('n_volumes', 2))):
            vg = evt.get(f'volume_{v}')
            if vg is None or int(vg.attrs['n_actual']) == 0:
                continue
            origin = np.array([vg.attrs[f'pos_origin_{a}'] for a in 'xyz'], dtype=np.float32)
            pos.append(vg['positions'][:].astype(np.float32) * np.float32(vg.attrs['pos_step_mm']) + origin)
            nph.append(np.ceil(vg['photons'][:]).astype(np.int32))
            tns.append(vg['t0_us'][:].astype(np.float32) * 1000.0)  # us -> ns
            lbl.append(np.full(len(pos[-1]), v, dtype=np.int32))
            des.append(vg['de'][:].astype(np.float32))
    if not pos:
        raise ValueError(f'{data_path}: entry_{event_idx:06d} has no deposits')
    pos, nph, tns, lbl, des = (np.concatenate(x) for x in (pos, nph, tns, lbl, des))
    return pos, nph, tns, lbl, None, des, len(pos)

def load_format3_event(step_path, mctruth_path, deposit_path, entry, deposit_entry, label_key):
    """GOOP inputs for one event of a dprod format-3 production (no jaxtpc needed).

    Steps (positions in mm, t in ns, track_id = row of mctruth's particle table)
    come from the edep-sim step file, photons per step from JAXTPC's step_deposit
    (step_index holds row differences), and the interaction from mctruth: a
    particle's ancestor is a primary, which names its interaction.
    """
    import hdf5plugin  # noqa: F401  blosc filters of the production files
    with h5py.File(step_path, 'r') as f:
        pos, t, de, tid = (f[entry][k][:] for k in ('positions', 't', 'de', 'track_id'))
    rows, nph, vol = [], [], []
    with h5py.File(deposit_path, 'r') as f:
        for vk, g in f[deposit_entry].items():
            if 'step_index' not in g:  # a volume without deposits
                continue
            rows.append(np.cumsum(g['step_index'][:].astype(np.int64)))
            nph.append(np.ceil(g['photons'][:]).astype(np.int32))
            vol.append(np.full(len(rows[-1]), int(vk.split('_')[1]), dtype=np.int32))
    if not rows:
        raise ValueError(f'{deposit_path}: {deposit_entry} has no deposits')
    rows, nph, vol = (np.concatenate(x) for x in (rows, nph, vol))
    tid = tid[rows].astype(np.int64)
    if label_key == 'volume':
        lbl = vol
    else:
        with h5py.File(mctruth_path, 'r') as f:
            particle, primary = f[entry]['particle'][:], f[entry]['primary'][:]
        anc = particle['ancestor_track_id'][tid].astype(np.int64)
        if label_key == 'interaction':
            interaction = np.full(len(particle), -1, dtype=np.int32)
            interaction[primary['track_id']] = primary['interaction_id']
            lbl = interaction[anc]
        else:
            lbl = tid if label_key == 'track' else anc
    return (pos[rows].astype(np.float32), nph, t[rows].astype(np.float32), lbl.astype(np.int32),
            None, de[rows].astype(np.float32), len(rows))

def output_file_complete(path, expected_events, expected_event_offset=None,
                         expected_source_file=None):
    """Return True when an existing output file looks complete."""
    try:
        with h5py.File(path, 'r') as f:
            if 'config' not in f:
                return False
            attrs = f['config'].attrs
            if int(attrs.get('n_events', -1)) != int(expected_events):
                return False
            if expected_event_offset is not None:
                if int(attrs.get('global_event_offset', -1)) != int(expected_event_offset):
                    return False
            if expected_source_file is not None:
                source_file = attrs.get('source_file', '')
                if isinstance(source_file, bytes):
                    source_file = source_file.decode()
                if str(source_file) != str(expected_source_file):
                    return False
            event_keys = [k for k in f.keys() if k.startswith('event_')]
            return len(event_keys) == int(expected_events)
    except OSError:
        return False

def get_num_labels(dist:torch.distributions.Distribution):
    if dist is None:
        return None
    if isinstance(dist, int):
        return dist
    return round(dist.sample((1,)).item())

def time_window_enabled(time_window_ns):
    return time_window_ns is not None and time_window_ns > 0

def seed_for_event(base_seed, event_idx):
    """Seed host/CUDA Torch and NumPy from the absolute source event index."""
    seed = int(base_seed) + int(event_idx)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32))

LABEL_FIELDS = {
    'volume': None,           # synthetic: filled with volume index
    'interaction': 'interaction_ids',
    'track': 'track_ids',
    'ancestor': 'ancestor_track_ids',
}


def extract_goop_inputs(filled, cfg, label_key='interaction'):
    """Extract concatenated GOOP inputs from jaxtpc process_event_light output.

    Parameters
    ----------
    label_key : str
        Which field to use as the per-deposit label for GOOP.
        One of 'volume', 'interaction', 'track', 'ancestor'.

    Returns (pos_mm, n_photons, t_step_ns, labels, pdgs, dEs) as numpy arrays,
    plus total_segs count. Numpy, not jax.numpy: jax compiles each op anew for
    every event's array sizes, which cost ~0.5 s per event.
    """
    field = LABEL_FIELDS[label_key]
    all_pos, all_nph, all_t, all_labels = [], [], [], []
    all_pdgs, all_des = [], []
    total_segs = 0
    for v in range(cfg.n_volumes):
        vol = filled.volumes[v]
        vol_cfg = cfg.volumes[v]                      # ← config, has geometry
        n = int(vol.n_actual)
        if n == 0:
            continue
        # shift the positions to the global coordinate system of the volume
        pos = np.asarray(vol.positions_mm)[:n]
        x_anode_mm  = vol_cfg.x_anode_cm * 10.0
        drift_dir   = vol_cfg.drift_direction
        y_center_mm = vol_cfg.yz_center_cm[0] * 10.0
        z_center_mm = vol_cfg.yz_center_cm[1] * 10.0
        
        x_global = x_anode_mm - drift_dir * pos[:, 0]
        y_global = pos[:, 1] + y_center_mm
        z_global = pos[:, 2] + z_center_mm
        pos = np.stack([x_global, y_global, z_global], axis=1)
        total_segs += n
        all_pos.append(pos)
        all_nph.append(np.ceil(np.asarray(vol.photons)[:n]).astype(np.int32))
        all_t.append(np.asarray(vol.t0_us)[:n] * 1000.0)  # us -> ns
        all_pdgs.append(np.asarray(vol.pdg)[:n])
        all_des.append(np.asarray(vol.de)[:n])
        if field is None:
            all_labels.append(np.full((n,), v, dtype=np.int32))
        else:
            raw = np.asarray(getattr(vol, field))[:n].astype(np.int32)
            # Combine volume index into the ID so interactions with the same
            # local ID in different volumes don't collide:
            #   combined = 1_000_000 + 1000 * v + orig_id  (sentinel -1 kept)
            #combined = jnp.where(raw == -1, jnp.int32(-1),
            #                     jnp.int32(1_000_000 + 1000 * v) + raw)
            #all_labels.append(combined)
            all_labels.append(raw)

    pos_mm = np.concatenate(all_pos)
    n_photons = np.concatenate(all_nph)
    t_step_ns = np.concatenate(all_t)
    labels = np.concatenate(all_labels)
    pdgs = np.concatenate(all_pdgs)
    dEs = np.concatenate(all_des)
    return pos_mm, n_photons, t_step_ns, labels, pdgs, dEs, total_segs


def voxelize_labeled(pos_mm, n_photons, t_step_ns, labels, dx,
                     device='cuda'):
    """Voxelize each label's segments independently and concatenate.

    Per-label voxelization preserves the label semantics that drive the
    OpticalSimulator's per-waveform split — segments from different labels
    cannot be merged into the same voxel.

    JAX inputs (from ``extract_goop_inputs``) are zero-copied onto the GPU
    via dlpack and the entire computation runs on `device`. Returns torch
    tensors on `device`, ready to feed into ``simulate``.
    """
    pos = torch.from_dlpack(pos_mm).to(device=device, dtype=torch.float32)
    nph = torch.from_dlpack(n_photons).to(device=device, dtype=torch.long)
    tns = torch.from_dlpack(t_step_ns).to(device=device, dtype=torch.float32)
    lbl = torch.from_dlpack(labels).to(device=device, dtype=torch.long)

    pv_all, npv_all, tv_all, lbl_all = [], [], [], []
    for unique_lbl in torch.unique(lbl).tolist():
        mask = lbl == unique_lbl
        if not bool(mask.any()):
            continue
        p_v, n_v, t_v = voxelize(pos[mask], nph[mask], tns[mask], dx=dx)
        pv_all.append(p_v)
        npv_all.append(n_v)
        tv_all.append(t_v)
        lbl_all.append(torch.full(
            (p_v.shape[0],), unique_lbl, device=device, dtype=torch.long,
        ))

    return (torch.cat(pv_all),
            torch.cat(npv_all),
            torch.cat(tv_all),
            torch.cat(lbl_all))


def build_parser(defaults=None):
    defaults = defaults or {}
    parser = argparse.ArgumentParser(
        description='Batch optical simulation (jaxtpc -> GOOP)')
    parser.add_argument('--run-config', '--run-yml', '--run-yaml',
                        default=None,
                        help='YAML file with defaults for this run. CLI flags '
                             'override values from the file.')
    # I/O
    parser.add_argument('--data', default=defaults['data'], help='Input HDF5 file')
    parser.add_argument('--step-photons', default=None,
                        help='jaxtpc step file whose per-segment photons replace jaxtpc\'s light step '
                             'on edep-sim input (events matched by dprod event_id)')
    parser.add_argument('--step-deposit', default=None,
                        help='JAXTPC step_deposit file of a format-3 production: --data is then the '
                             'edep-sim *_step.h5 file (its *_mctruth.h5 sits next to it); no jaxtpc needed')
    parser.add_argument('--config', default=defaults['config'],
                        help='Detector geometry YAML')
    parser.add_argument('--dataset', default=defaults['dataset'],
                        help='Dataset name prefix for output files')
    parser.add_argument('--outdir', default=defaults['outdir'], help='Output directory')
    parser.add_argument('--start-event', type=int, default=defaults['start_event'],
                        help='Absolute source event index to start from (default: 0)')
    parser.add_argument('--events', type=int, default=defaults['events'],
                        help='Number of events (default: all)')
    parser.add_argument('--events-per-file', type=int,
                        default=defaults['events_per_file'],
                        help='Events per output file (default: 1000)')
    parser.add_argument('--label-key', default=defaults['label_key'],
                        choices=list(LABEL_FIELDS.keys()),
                        help='Deposit label for per-waveform separation '
                             '(default: interaction)')
    parser.add_argument('--label-dist', default=defaults['label_dist'],
                        choices=['All', 'Uniform', 'Poisson', 'HalfNormal', 'Fixed'],
                        help='Distribution for label sampling (default: Uniform)')
    # Digitization
    parser.add_argument('--n-bits', type=int, default=defaults['n_bits'],
                        help='ADC bit depth (default: 15)')
    parser.add_argument('--pedestal', type=float, default=defaults['pedestal'],
                        help='ADC pedestal (default: round(0.9 * (2^n_bits - 1)))')
    parser.add_argument('--max-pe-per-pmt', type=float,
                        default=defaults['max_pe_per_pmt'],
                        help='Gain is 2^n_bits / this (default: 32768, i.e. gain 1.0)')
    parser.add_argument('--no-digitize', dest='no_digitize',
                        action='store_true', default=defaults['no_digitize'],
                        help='Disable ADC digitization')
    parser.add_argument('--digitize', dest='no_digitize',
                        action='store_false',
                        help='Enable ADC digitization, overriding a YAML no_digitize setting')
    # Physics
    parser.add_argument('--dark-noise', dest='dark_noise',
                        action='store_true', default=defaults['dark_noise'],
                        help='Enable dark noise')
    parser.add_argument('--no-dark-noise', dest='dark_noise',
                        action='store_false',
                        help='Disable dark noise, overriding a YAML dark_noise setting')
    parser.add_argument('--dark-noise-rate', type=float,
                        default=defaults['dark_noise_rate'],
                        help='Dark noise rate in Hz (default: 2000)')
    parser.add_argument('--baseline-noise-std', type=float,
                        default=defaults['baseline_noise_std'],
                        help='Gaussian baseline noise std (default: 0.0)')
    parser.add_argument('--ser-jitter-std', type=float,
                        default=defaults['ser_jitter_std'],
                        help='SER jitter std (default: 0.1)')
    parser.add_argument('--time-window-ns', type=int,
                        default=defaults['time_window_ns'],
                        help='Time window for GOOP simulation in ns (default: 10000)')

    # Timing / oversampling
    parser.add_argument('--tick-ns', type=float, default=defaults['tick_ns'],
                        help='Output time bin width in ns (default: 1.0)')
    parser.add_argument('--oversample', type=int, default=defaults['oversample'],
                        help='Internal oversampling factor (default: 10)')
    # jaxtpc
    parser.add_argument('--total-pad', type=int, default=defaults['total_pad'],
                        help='Padding for segment arrays (default: 250000)')
    parser.add_argument('--response-chunk-size', type=int,
                        default=defaults['response_chunk_size'],
                        help='jaxtpc response chunk size (default: 50000)')
    # Sampler
    parser.add_argument('--sampler', choices=['lut', 'quantile_lut', 'siren', 'chroma'],
                        default=defaults['sampler'],
                        help='TOF sampler backend: lut (PCA voxel LUT, eager), '
                             'quantile_lut (quantile-native voxel LUT, read lazily from the file), '
                             'siren (SIREN neural network) or chroma (every '
                             'photon propagated by TriChroma); default: lut')
    parser.add_argument('--pca-lut-path', '--plib-path',
                        default=defaults['pca_lut_path'],
                        help='photon-library HDF5 for the selected sampler: the PCA '
                             'library for lut, the quantile library for quantile_lut '
                             'and siren (leave unset for those: goop.sites default)')
    parser.add_argument('--pmt-qe', type=float, default=defaults.get('pmt_qe'),
                        help='Sampler PMT quantum efficiency passed to the TOF sampler')
    parser.add_argument('--lut-n-simulated', type=float,
                        default=defaults.get('lut_n_simulated'),
                        help='Number of simulated photons represented by the PCA LUT')
    parser.add_argument('--sampler-device', default=defaults.get('sampler_device'),
                        help='Device string passed to the TOF sampler')
    parser.add_argument('--sampler-lazy', dest='sampler_lazy',
                        action='store_true', default=defaults.get('sampler_lazy'),
                        help='Use lazy HDF5-backed LUT access instead of eager GPU load')
    parser.add_argument('--no-sampler-lazy', dest='sampler_lazy',
                        action='store_false',
                        help='Use eager LUT loading, overriding YAML sampler.lazy')
    parser.add_argument('--sampler-interpolate', dest='sampler_interpolate',
                        action='store_true', default=defaults.get('sampler_interpolate'),
                        help='Enable sampler interpolation')
    parser.add_argument('--no-sampler-interpolate', dest='sampler_interpolate',
                        action='store_false',
                        help='Disable sampler interpolation, overriding YAML sampler.interpolate')
    parser.add_argument('--siren-ckpt-path', default=defaults.get('siren_ckpt_path'),
                        help='SIREN checkpoint path passed to the SIREN sampler')
    parser.add_argument('--siren-cfg-path', default=defaults.get('siren_cfg_path'),
                        help='SIREN train config path passed to the SIREN sampler')
    parser.add_argument('--sirentv-src', default=defaults.get('sirentv_src'),
                        help='sirentv source tree path passed to the SIREN sampler')
    # Voxelization
    parser.add_argument('--voxel-dx', type=float, default=defaults['voxel_dx'],
                        help='Voxelize input segments to a cubic grid of side '
                             'length dx (mm) before goop simulate. Voxelization '
                             'is performed per-label group so per-waveform label '
                             'separation is preserved. 0 disables (default).')
    # Other
    parser.add_argument('--file-index-offset', type=int,
                        default=defaults['file_index_offset'],
                        help='Output file index for the first produced shard '
                             '(default: 0)')
    parser.add_argument('--overwrite', dest='overwrite',
                        action='store_true', default=defaults['overwrite'],
                        help='Replace existing output files after a successful '
                             'temporary-file write')
    parser.add_argument('--no-overwrite', dest='overwrite',
                        action='store_false',
                        help='Fail if an output file already exists')
    parser.add_argument('--skip-existing', '--resume', dest='skip_existing',
                        action='store_true', default=defaults['skip_existing'],
                        help='Skip existing complete output files')
    parser.add_argument('--no-skip-existing', dest='skip_existing',
                        action='store_false',
                        help='Do not skip existing files')
    parser.add_argument('--workers', type=int, default=defaults['workers'],
                        help='Number of save worker threads (0=serial, default: 2)')
    parser.add_argument('--seed', type=int, default=defaults['seed'])
    parser.add_argument('--align', dest='align',
                        action='store_true', default=defaults['align'],
                        help='Requires subtract_t0=True in goop_sim.simulate()')
    parser.add_argument('--no-align', dest='align',
                        action='store_false',
                        help='Disable waveform alignment, overriding a YAML align setting')
    parser.add_argument('--deterministic', dest='deterministic',
                        action='store_true', default=defaults['deterministic'],
                        help='Deterministic GPU kernels (torch, cuBLAS, XLA): same input + seed + '
                             'GPU model + software gives bitwise-identical output; slower')
    parser.add_argument('--no-deterministic', dest='deterministic',
                        action='store_false',
                        help='Disable deterministic mode, overriding a YAML deterministic setting')
    return parser


CLI_OVERRIDE_SPECS = [
    ('data', 'data', ['--data']),
    ('config', 'config', ['--config']),
    ('dataset', 'dataset', ['--dataset']),
    ('outdir', 'outdir', ['--outdir']),
    ('start_event', 'start_event', ['--start-event']),
    ('events', 'events', ['--events']),
    ('events_per_file', 'events_per_file', ['--events-per-file']),
    ('label_key', 'label_key', ['--label-key']),
    ('label_dist', 'label_dist', ['--label-dist']),
    ('n_bits', 'n_bits', ['--n-bits']),
    ('pedestal', 'pedestal', ['--pedestal']),
    ('max_pe_per_pmt', 'max_pe_per_pmt', ['--max-pe-per-pmt']),
    ('dark_noise_rate', 'dark_noise_rate', ['--dark-noise-rate']),
    ('baseline_noise_std', 'baseline_noise_std', ['--baseline-noise-std']),
    ('ser_jitter_std', 'ser_jitter_std', ['--ser-jitter-std']),
    ('time_window_ns', 'time_window_ns', ['--time-window-ns']),
    ('voxel_dx', 'voxel_dx', ['--voxel-dx']),
    ('tick_ns', 'tick_ns', ['--tick-ns']),
    ('oversample', 'oversample', ['--oversample']),
    ('total_pad', 'total_pad', ['--total-pad']),
    ('response_chunk_size', 'response_chunk_size', ['--response-chunk-size']),
    ('sampler', 'sampler', ['--sampler']),
    ('pca_lut_path', 'pca_lut_path', ['--pca-lut-path', '--plib-path']),
    ('pmt_qe', 'pmt_qe', ['--pmt-qe']),
    ('lut_n_simulated', 'lut_n_simulated', ['--lut-n-simulated']),
    ('sampler_device', 'sampler_device', ['--sampler-device']),
    ('siren_ckpt_path', 'siren_ckpt_path', ['--siren-ckpt-path']),
    ('siren_cfg_path', 'siren_cfg_path', ['--siren-cfg-path']),
    ('sirentv_src', 'sirentv_src', ['--sirentv-src']),
    ('file_index_offset', 'file_index_offset', ['--file-index-offset']),
    ('workers', 'workers', ['--workers']),
    ('seed', 'seed', ['--seed']),
]


def _option_present(argv, options):
    for token in argv:
        if not token.startswith('--'):
            continue
        opt = token.split('=', 1)[0]
        if opt in options:
            return True
    return False


def _collect_cli_overrides(args, argv):
    overrides = {}
    for attr, key, options in CLI_OVERRIDE_SPECS:
        if _option_present(argv, options):
            overrides[key] = getattr(args, attr)

    if _option_present(argv, ['--no-digitize']):
        overrides['no_digitize'] = True
    elif _option_present(argv, ['--digitize']):
        overrides['digitize'] = True

    if _option_present(argv, ['--dark-noise', '--no-dark-noise']):
        overrides['dark_noise'] = args.dark_noise
        if args.dark_noise:
            overrides['dark_noise_rate'] = args.dark_noise_rate

    if _option_present(argv, ['--sampler-lazy', '--no-sampler-lazy']):
        overrides['sampler_lazy'] = args.sampler_lazy
    if _option_present(argv, ['--sampler-interpolate', '--no-sampler-interpolate']):
        overrides['sampler_interpolate'] = args.sampler_interpolate

    if _option_present(argv, ['--align', '--no-align']):
        overrides['align'] = args.align
    if _option_present(argv, ['--deterministic', '--no-deterministic']):
        overrides['deterministic'] = args.deterministic
    if _option_present(argv, ['--overwrite', '--no-overwrite']):
        overrides['overwrite'] = args.overwrite
    if _option_present(argv, ['--skip-existing', '--resume', '--no-skip-existing']):
        overrides['skip_existing'] = args.skip_existing

    return overrides


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--run-config', '--run-yml', '--run-yaml',
                               dest='run_config')
    known, _ = config_parser.parse_known_args(argv)

    run_config = load_run_config(known.run_config)
    parser_defaults = flatten_config_for_argparse(run_config)

    parser = build_parser(parser_defaults)
    args = parser.parse_args(argv)
    args.run_config = known.run_config

    overrides = _collect_cli_overrides(args, argv)
    args.resolved_config = apply_flat_overrides(run_config, overrides)
    for key, value in flatten_config_for_argparse(args.resolved_config).items():
        setattr(args, key, value)
    return args


# =============================================================================
# MAIN
# =============================================================================

def main(argv=None):
    args = parse_args(argv)
    run_config = args.resolved_config

    digitization = resolve_digitization(run_config)
    include_digitize = digitization['enabled']
    n_bits = digitization['n_bits']
    pedestal = digitization['pedestal']
    gain = digitization['gain']
    start_event = args.start_event
    events_per_file = args.events_per_file
    file_index_offset = args.file_index_offset
    dataset_name = args.dataset
    label_key = args.label_key
    label_dist = args.label_dist
    should_align = args.align
    time_window_ns = args.time_window_ns
    use_time_window = time_window_enabled(time_window_ns)

    if args.deterministic:
        # must precede the first cuBLAS call and the (lazy) jax import
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_deterministic_ops=true').strip()
        # warn_only: an op with no deterministic kernel warns in the log instead of stopping production
        torch.use_deterministic_algorithms(True, warn_only=True)

    if start_event < 0:
        raise ValueError(f'--start-event must be >= 0, got {start_event}')
    if events_per_file <= 0:
        raise ValueError(f'--events-per-file must be > 0, got {events_per_file}')
    if file_index_offset < 0:
        raise ValueError(f'--file-index-offset must be >= 0, got {file_index_offset}')
    if args.overwrite and args.skip_existing:
        raise ValueError('--overwrite and --skip-existing are mutually exclusive')

    step_input = args.step_deposit is None and is_step_file(args.data)
    if step_input and label_key != 'volume':
        raise ValueError('jaxtpc step files carry no interaction/track ids; '
                         'use --label-key volume')
    total_events = get_num_events(args.data)
    if start_event > total_events:
        raise ValueError(
            f'--start-event {start_event} is beyond input size {total_events}')
    remaining_events = total_events - start_event
    if args.events is None:
        num_events = remaining_events
    else:
        if args.events < 0:
            raise ValueError(f'--events must be >= 0, got {args.events}')
        num_events = min(args.events, remaining_events)
    num_files = (num_events + events_per_file - 1) // events_per_file

    if num_events == 0:
        print(f'No events to process: start_event={start_event}, '
              f'requested_events={args.events}, total_events={total_events}')
        return


    if label_dist == 'All':
        label_dist = None
    elif label_dist == 'Uniform':
        label_dist = Uniform(low=1, high=15)
    elif label_dist == 'Poisson':
        label_dist = Poisson(lam=10)
    elif label_dist == 'HalfNormal':
        label_dist = HalfNormal(scale=10)
    elif label_dist == 'Fixed':
        label_dist = 10
    else:
        raise ValueError(f'Invalid label distribution: {label_dist}')
    
    N_labels = get_num_labels(label_dist)

    # Output directory
    optical_dir = os.path.join(args.outdir, 'sensor_optical')
    os.makedirs(optical_dir, exist_ok=True)

    print('=' * 60)
    print(' GOOP Batch Optical Simulation')
    print('=' * 60)
    if args.run_config:
        print(f'  Run config:     {args.run_config}')
    print(f'  Data:           {args.data} ({num_events}/{total_events} events)')
    print(f'  Event range:    {start_event}-{start_event + num_events - 1}')
    print(f'  Dataset:        {dataset_name}')
    print(f'  Label key:      {label_key}')
    print(f'  Events/file:    {events_per_file}')
    print(f'  Num files:      {num_files}')
    print(f'  File index base:{file_index_offset:>5}')
    print(f'  Existing files: {"overwrite" if args.overwrite else "skip complete" if args.skip_existing else "fail"}')
    print(f'  Digitization:   {"ON" if include_digitize else "OFF"}')
    if include_digitize:
        print(f'    n_bits:       {n_bits}')
        print(f'    pedestal:     {pedestal:.0f}')
        print(f'    gain:         {gain:.6f}')
    sampler_meta = sampler_config(run_config)
    delay_meta = delay_chain_config(run_config)
    aux_meta = aux_photon_sources_config(run_config)
    print(f'  Sampler:        {sampler_meta.get("type", args.sampler).upper()}')
    print(f'  Sampler config: {json.dumps(sampler_meta, sort_keys=True)}')
    print(f'  Delays:         {json.dumps(delay_meta, sort_keys=True)}')
    print(f'  Aux sources:    {json.dumps(aux_meta, sort_keys=True)}')
    print(f'  Baseline noise: {args.baseline_noise_std}')
    print(f'  Tick:           {args.tick_ns} ns')
    print(f'  Oversample:     {args.oversample}x')
    print(f'  Voxel dx:       {args.voxel_dx} mm'
          + ('  (disabled)' if args.voxel_dx <= 0 else ''))
    print(f'  Total pad:      {args.total_pad:,}')
    print(f'  Workers:        {args.workers} {"(serial)" if args.workers == 0 else "(threaded)"}')
    print(f'  Input format:   {"format 3 (step + step_deposit)" if args.step_deposit else "jaxtpc step (no jaxtpc light sim)" if step_input else "edep-sim"}')
    print(f'  Deterministic:  {"ON" if args.deterministic else "off"}')
    print(f'  CUDA device:    {torch.cuda.get_device_name(0)}')
    print(f'  Output:         {optical_dir}/')
    print(f'  Label dist:     {label_dist}')
    print(f'  Time window:    {f"{time_window_ns} ns" if use_time_window else "disabled"}')
    print()

    def to_cuda(inputs):
        """GOOP inputs (numpy) -> CUDA tensors; the last item is the segment count."""
        return tuple(None if x is None else torch.as_tensor(x, device='cuda')
                     for x in inputs[:-1]) + (inputs[-1],)

    event_ids = event_table = None  # dprod ids per input event, when the input has them
    if args.step_deposit:
        import hdf5plugin  # noqa: F401
        mctruth_path = args.data.replace('_step.h5', '_mctruth.h5')
        with h5py.File(args.step_deposit, 'r') as f:
            deposit_entry = {int(f[k].attrs['event_id']): k for k in f if k.startswith('entry_')}
            n_volumes = int(f[next(iter(deposit_entry.values()))].attrs['n_volumes'])
        with h5py.File(args.data, 'r') as f:
            entries = sorted(k for k in f if k.startswith('entry_'))
            event_table = np.array([tuple(int(f[k].attrs[a]) for a in ('job_id', 'job_event', 'event_id'))
                                    for k in entries],
                                   dtype=[('job_id', 'i8'), ('job_event', 'i8'), ('event_id', 'i8')])
        event_ids = event_table['event_id']

        def prefetch_load(evt_idx):
            return load_format3_event(args.data, mctruth_path, args.step_deposit, entries[evt_idx],
                                      deposit_entry[int(event_ids[evt_idx])], label_key)

        def light_inputs(loaded):
            return to_cuda(loaded)
    elif step_input:
        with h5py.File(args.data, 'r') as f:
            n_volumes = int(f['entry_000000'].attrs.get('n_volumes', 2))

        def prefetch_load(evt_idx):
            """Load event from HDF5 (CPU-only, no GPU work)."""
            return load_step_event(args.data, evt_idx)

        def light_inputs(loaded):
            """Step files already hold photons: just move the arrays to the GPU."""
            return to_cuda(loaded)
    else:
        if args.step_photons:  # JAX then only wraps the loader's arrays; keep it off the GPU
            os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        import jax
        from tools.geometry import generate_detector
        from tools.simulation import DetectorSimulator
        from tools.loader import load_event
        print(f'  JAX device:     {jax.devices()[0]}')

        # ---- Create jaxtpc simulator (light-only) ----
        t_create = time.time()
        detector_config = generate_detector(args.config)
        jaxtpc_sim = DetectorSimulator(
            detector_config,
            total_pad=args.total_pad,
            response_chunk_size=args.response_chunk_size,
            include_track_hits=False,
        )
        cfg = jaxtpc_sim.config
        n_volumes = cfg.n_volumes
        t_create = time.time() - t_create
        print(f'  jaxtpc creation:  {t_create:.1f}s')

        step_entry = {}
        if args.step_photons:
            # The step file holds jaxtpc's photons per segment, in the loader's segment order.
            import hdf5plugin  # noqa: F401  blosc filter of jaxtpc step files
            print(f'  Photons from:   {args.step_photons}')
            with h5py.File(args.step_photons, 'r') as f:
                step_entry = {int(f[k].attrs['event_id']): k for k in f if k.startswith('entry_')}
            if not step_entry:
                raise ValueError(f'{args.step_photons} has no entry_* groups')
            with h5py.File(args.data, 'r') as f:
                event_ids = f['dprod/events/event_id'][:]

        def prefetch_load(evt_idx):
            """Load event from HDF5 (CPU-only, no GPU work)."""
            deposits = load_event(args.data, cfg, event_idx=evt_idx)
            if not step_entry:
                return deposits
            with h5py.File(args.step_photons, 'r') as f:
                g = f[step_entry[int(event_ids[evt_idx])]]
                # jaxtpc writes no datasets for a volume without deposits
                return deposits, [g[f'volume_{v}/photons'][:] if 'photons' in g[f'volume_{v}']
                                  else np.zeros(0, np.float32) for v in range(n_volumes)]

        def light_inputs(loaded):
            """jaxtpc light generation (GPU, main thread), or the step file's photons -> GOOP inputs."""
            if not step_entry:
                filled = jaxtpc_sim.process_event_light(loaded)
                jax.block_until_ready(filled.volumes[0].charge)
                return to_cuda(extract_goop_inputs(filled, cfg, label_key))
            deposits, photons = loaded
            for vol, ph in zip(deposits.volumes, photons):
                if len(ph) != int(vol.n_actual):
                    raise ValueError(f'step file has {len(ph)} segments where edep-sim has {int(vol.n_actual)}; '
                                     'is it the same event and jaxtpc configuration?')
            volumes = [vol._replace(photons=ph) for vol, ph in zip(deposits.volumes, photons)]
            return to_cuda(extract_goop_inputs(deposits._replace(volumes=volumes), cfg, label_key))

    # ---- Create GOOP simulator ----
    t_goop = time.time()
    goop_config = build_optical_config(run_config, gain=gain, n_labels=N_labels)
    goop_sim = OpticalSimulator(goop_config)
    t_goop = time.time() - t_goop
    print(f'  GOOP creation:    {t_goop:.1f}s')

    # ---- Warmup ----
    print('  Warmup...', end='', flush=True)
    t_warmup = time.time()
    warmup_idx = min(start_event, total_events - 1)
    seed_for_event(args.seed, warmup_idx if event_ids is None else int(event_ids[warmup_idx]))
    pos, nph, tns, lbl, pdg, des, _ = light_inputs(prefetch_load(warmup_idx))
    if use_time_window:
        rand_time_tpcs_ns = throw_in_time_window(pos, nph, tns, lbl, time_window_ns=args.time_window_ns, pdgs=pdg, de=des)
        pos = rand_time_tpcs_ns["pos_mm"]
        nph = rand_time_tpcs_ns["n_photons"]
        tns = rand_time_tpcs_ns["t_step"]
        lbl = rand_time_tpcs_ns["labels"]
        pdg = rand_time_tpcs_ns["pdgs"]
        des = rand_time_tpcs_ns["de"]
    if args.voxel_dx > 0:
        pos_vox, nph_vox, tns_vox, lbl_vox = voxelize_labeled(pos, nph, tns, lbl, args.voxel_dx)
        warmup_wfs = goop_sim.simulate(
            pos_vox, nph_vox, tns_vox, labels=lbl_vox, stitched=True, subtract_t0=not use_time_window
        )
        del warmup_wfs, pos, pos_vox, nph, nph_vox, tns, tns_vox, lbl, lbl_vox, pdg, des
    else:
        warmup_wfs = goop_sim.simulate(
            pos, nph, tns, labels=lbl, stitched=True, subtract_t0=not use_time_window
        )
        del warmup_wfs, pos, nph, tns, lbl, pdg, des
    gc.collect()
    torch.cuda.empty_cache()
    t_warmup = time.time() - t_warmup
    print(f' {t_warmup:.1f}s\n')

    # ---- Save helpers ----
    num_workers = args.workers
    file_lock = threading.Lock()
    save_errors = []  # raised by the main thread; a worker that died would hang save_queue.join()

    def save_one_event(f, item):
        """Save a single event to HDF5. Thread-safe via file_lock."""
        event_key, waveforms_cpu, source_idx = item
        with file_lock:
            save_event_light(f, event_key, waveforms_cpu,
                             source_event_idx=source_idx, digitized=include_digitize)

    def save_worker(f, q):
        """Worker thread: pull items from queue, save to HDF5."""
        while True:
            item = q.get()
            try:
                if item is None:
                    break
                save_one_event(f, item)
            except Exception as exc:
                save_errors.append(exc)
            finally:
                q.task_done()

    def waveforms_to_cpu(waveforms):
        """Transfer all waveform tensors to CPU, freeing GPU memory."""
        for wf in waveforms:
            wf.adc = wf.adc.cpu()
            wf.offsets = wf.offsets.cpu()
            wf.t0_ns = wf.t0_ns.cpu()
            wf.pmt_id = wf.pmt_id.cpu()
            pe = wf.attrs.get('pe_counts')
            if pe is not None and isinstance(pe, torch.Tensor):
                wf.attrs['pe_counts'] = pe.cpu()
        return waveforms

    # ---- Process events ----
    total_start = time.time()
    processed_events = 0
    skipped_files = 0

    for file_idx in range(num_files):
        output_file_idx = file_index_offset + file_idx
        event_start = start_event + file_idx * events_per_file
        event_end = min(event_start + events_per_file, start_event + num_events)
        n_in_file = event_end - event_start

        optical_path = os.path.join(
            optical_dir, f'{dataset_name}_sensor_optical_{output_file_idx:04d}.h5')

        print(f'File {output_file_idx:04d}: events {event_start}\u2013{event_end-1} '
              f'({n_in_file} events)')

        if os.path.exists(optical_path):
            if args.skip_existing:
                if output_file_complete(
                    optical_path, n_in_file,
                    expected_event_offset=event_start,
                    expected_source_file=args.data,
                ):
                    print(f'  skipping complete existing file: {optical_path}')
                    skipped_files += 1
                    continue
                raise RuntimeError(
                    f'Existing output is incomplete or unreadable: {optical_path}. '
                    'Remove it or rerun with --overwrite.')
            if not args.overwrite:
                raise RuntimeError(
                    f'Output already exists: {optical_path}. '
                    'Use --skip-existing to resume or --overwrite to replace it.')

        tmp_path = f'{optical_path}.tmp.{os.getpid()}.{int(time.time())}'
        try:
            with h5py.File(tmp_path, 'w') as f:
                write_config_light(
                    f, goop_config,
                    label_key=label_key,
                    n_labels=n_volumes if label_key == 'volume' else 0,
                    dataset_name=dataset_name,
                    file_index=output_file_idx,
                    source_file=args.data,
                    pca_lut_path=pca_lut_path(run_config),
                    sampler_type=sampler_meta.get('type', ''),
                    sampler_config=sampler_meta,
                    delay_chain=delay_meta,
                    aux_photon_sources=aux_meta,
                    n_events=n_in_file,
                    global_event_offset=event_start,
                )
                if event_table is not None:  # dprod's event_table id reader
                    f.create_dataset('events', data=event_table[event_start:event_end])

                # Start workers
                save_queue = None
                workers = []
                if num_workers > 0:
                    save_queue = queue.Queue(maxsize=num_workers + 2)
                    for _ in range(num_workers):
                        t = threading.Thread(target=save_worker,
                                             args=(f, save_queue), daemon=True)
                        t.start()
                        workers.append(t)

                print(f"  {'Evt':>4} {'Segs':>16} {'Photons':>12} "
                      f"{'Labels':>6} {'PEs':>10} {'Chunks':>7} "
                      f"{'t_load':>6} {'t_light':>7} {'t_vox':>6} "
                      f"{'t_goop':>6} {'t_save':>6} {'total':>6}")
                print(f"  {'-' * 110}")

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch:
                    # Submit first load immediately
                    future = prefetch.submit(prefetch_load, event_start)

                    for evt_idx in range(event_start, event_end):
                        # seeded by the dprod event id when there is one: unique across a campaign's files
                        seed_for_event(args.seed, evt_idx if event_ids is None else int(event_ids[evt_idx]))
                        local_idx = evt_idx - event_start
                        event_key = f'event_{local_idx:03d}'

                        n_labels = get_num_labels(label_dist)
                        goop_config.n_labels_to_simulate = n_labels
                        goop_sim = OpticalSimulator(goop_config)
                        # if n_labels is None:
                        #     print("  simulating all interactions")
                        # else:
                        #     print(f"  sampled {n_labels} interactions from {label_dist}")
                        # 1. Collect prefetched deposits
                        t0 = time.time()
                        deposits = future.result()
                        t_load = time.time() - t0

                        # 2. Submit prefetch for next event
                        if evt_idx + 1 < event_end:
                            future = prefetch.submit(prefetch_load, evt_idx + 1)

                        # 3. Light generation (jaxtpc on GPU, or step-file passthrough)
                        t0 = time.time()
                        pos_mm, n_ph, t_ns, labels, pdgs, des, total_segs = light_inputs(deposits)
                        t_light = time.time() - t0

                        # 4. Run GOOP

                        n_after = total_segs
                        if use_time_window:
                            rand_time_tpcs_ns = throw_in_time_window(pos_mm, n_ph, t_ns, labels, time_window_ns=args.time_window_ns, pdgs=pdgs, de=des)
                            pos_mm = rand_time_tpcs_ns["pos_mm"]
                            n_ph = rand_time_tpcs_ns["n_photons"]
                            t_ns = rand_time_tpcs_ns["t_step"]
                            labels = rand_time_tpcs_ns["labels"]
                            pdgs = rand_time_tpcs_ns["pdgs"]
                            des = rand_time_tpcs_ns["de"]
                            n_after = pos_mm.shape[0]

                        sim_pos, sim_nph, sim_tns, sim_labels = pos_mm, n_ph, t_ns, labels
                        t_vox = 0.0
                        if args.voxel_dx > 0:
                            tv0 = time.time()
                            sim_pos, sim_nph, sim_tns, sim_labels = voxelize_labeled(
                                pos_mm, n_ph, t_ns, labels, args.voxel_dx,
                            )
                            t_vox = time.time() - tv0
                            n_after = sim_pos.shape[0]
                        # Re-anchor t0 so t_goop_elapsed measures only goop_sim.simulate.
                        t0 = time.time()
                        # one waveform per label (interaction, track, ...)
                        waveforms = goop_sim.simulate(
                            sim_pos, sim_nph, sim_tns, labels=sim_labels,
                            stitched=True, subtract_t0=not use_time_window)
                        if should_align:
                            waveforms = [wf.align() for wf in waveforms]

                        t_goop_elapsed = time.time() - t0

                        # Collect stats before CPU transfer
                        n_labels_evt = len(waveforms)
                        total_pe = sum(
                            wvfm.attrs['pe_counts'].sum().item()
                            for wvfm in waveforms)
                        total_chunks = sum(wvfm.n_chunks for wvfm in waveforms)
                        total_photons = int(sim_nph.sum())

                        # 4. GPU → CPU transfer + save (serial or queued)
                        t0 = time.time()
                        waveforms_cpu = waveforms_to_cpu(waveforms)
                        item = (event_key, waveforms_cpu, evt_idx)

                        if num_workers > 0:
                            if save_errors:
                                raise save_errors[0]
                            save_queue.put(item)
                        else:
                            save_one_event(f, item)
                        t_save = time.time() - t0

                        t_total = t_load + t_light + t_vox + t_goop_elapsed + t_save

                        segs_str = (f'{total_segs:,}->{n_after:,}'
                                    if args.voxel_dx > 0 else f'{total_segs:,}')
                        print(f"  {evt_idx:>4} {segs_str:>16} "
                              f"{total_photons:>12,} "
                              f"{n_labels_evt:>6} {total_pe:>10,} "
                              f"{total_chunks:>7,} "
                              f"{t_load:>5.2f}s {t_light:>6.2f}s "
                              f"{t_vox:>5.2f}s "
                              f"{t_goop_elapsed:>5.2f}s {t_save:>5.2f}s "
                              f"{t_total:>5.1f}s")

                        del deposits, waveforms, waveforms_cpu
                        del pos_mm, n_ph, t_ns, labels, pdgs, des
                        del sim_pos, sim_nph, sim_tns, sim_labels
                        gc.collect()

                # Wait for workers to finish
                if num_workers > 0:
                    save_queue.join()
                    if save_errors:
                        raise save_errors[0]
                    for _ in range(num_workers):
                        save_queue.put(None)
                    for t in workers:
                        t.join()

            os.replace(tmp_path, optical_path)
            processed_events += n_in_file
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # File size
        optical_mb = os.path.getsize(optical_path) / (1024 * 1024)
        print(f'  \u2192 optical: {optical_mb:.1f} MB '
              f'({optical_mb / n_in_file * 1024:.1f} KB/event)')
        print()

    total_elapsed = time.time() - total_start
    print(f'{"=" * 60}')
    print(f'  Done. planned={num_events} processed={processed_events} '
          f'skipped_files={skipped_files} in {total_elapsed:.1f}s')
    if processed_events:
        print(f'  Average: {total_elapsed/processed_events:.2f}s/event processed')
    print(f'  Files:   {num_files} planned in {optical_dir}/')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
