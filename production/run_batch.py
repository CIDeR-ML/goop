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
from production.inputs import LABEL_KEYS, open_source


sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# HELPERS
# =============================================================================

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

#: issues/ code of an event JAXTPC skipped (pysupera's Issue.NO_JAXTPC_ENTRY)
NO_JAXTPC_ENTRY = 5
_NO_JAXTPC_ENTRY_TEXT = 'the event has no JAXTPC entry (the simulation skipped it); left out'


def write_skip_records(f, source, indices):
    """Record the events of this file that were not simulated, in two places:

    * ``skipped/`` (job_id, job_event, event_id, reason, detail): the events GOOP
      itself could not simulate. dprod checks that every input event is written or
      listed here. Written (empty) for every dprod input, so that an empty table
      means "nothing skipped".
    * ``issues/`` (pysupera's layout: event, code, message, codes/code|name|description):
      the events JAXTPC skipped. They are no input of this stage in dprod's
      bookkeeping (not in step_deposit), so they are reported, not skipped again.
    """
    if source.event_table is None:
        return
    str_dt = h5py.string_dtype()
    own = [i for i in indices if source.skips.get(i, ('',))[0] == 'own']
    up = [i for i in indices if source.skips.get(i, ('',))[0] == 'upstream']
    g = f.create_group('skipped')
    for k in ('job_id', 'job_event', 'event_id'):
        g.create_dataset(k, data=np.array([int(source.event_table[k][i]) for i in own], dtype=np.int64))
    g.create_dataset('reason', data=[source.skips[i][1] for i in own], dtype=str_dt)
    g.create_dataset('detail', data=[source.skips[i][2] for i in own], dtype=str_dt)
    if up:
        g = f.create_group('issues')
        g.create_dataset('event', data=np.array(up, dtype=np.int64))  # event index in the source file
        g.create_dataset('code', data=np.full(len(up), NO_JAXTPC_ENTRY, dtype=np.int32))
        g.create_dataset('message', dtype=str_dt, data=[
            'event_id %d (job %d, event %d): JAXTPC skipped it (%s: %s)' % (
                int(source.event_table['event_id'][i]), int(source.event_table['job_id'][i]),
                int(source.event_table['job_event'][i]), source.skips[i][1], source.skips[i][2])
            for i in up])
        c = g.create_group('codes')
        c.create_dataset('code', data=np.array([NO_JAXTPC_ENTRY], dtype=np.int32))
        c.create_dataset('name', data=['NO_JAXTPC_ENTRY'], dtype=str_dt)
        c.create_dataset('description', data=[_NO_JAXTPC_ENTRY_TEXT], dtype=str_dt)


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

def voxelize_labeled(pos_mm, n_photons, t_step_ns, labels, dx,
                     device='cuda'):
    """Voxelize each label's segments independently and concatenate.

    Per-label voxelization preserves the label semantics that drive the
    OpticalSimulator's per-waveform split — segments from different labels
    cannot be merged into the same voxel.

    Inputs (from ``production.inputs``, already on the GPU) are zero-copied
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
    parser.add_argument('--data', nargs='+', default=defaults['data'],
                        help='Input HDF5 file(s), told apart by content: an edep-sim file (photons from '
                             "jaxtpc's light step, or from a format-2 jaxtpc step file given with it), or a "
                             "format-3 edep-sim *_step.h5 with its JAXTPC step_deposit file (no jaxtpc needed)")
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
                        choices=LABEL_KEYS,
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

    source = open_source([args.data] if isinstance(args.data, str) else args.data, label_key,
                         args.config, args.total_pad, args.response_chunk_size)
    total_events = source.n_events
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
    print(f'  Data:           {source.path} ({num_events}/{total_events} events)')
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
    print(f'  Input format:   {source.description}')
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

    def event_seed(i):
        """The dprod event id when the input has one: unique across a campaign's files."""
        return i if source.event_table is None else int(source.event_table['event_id'][i])

    # ---- Create GOOP simulator ----
    t_goop = time.time()
    goop_config = build_optical_config(run_config, gain=gain, n_labels=N_labels)
    goop_sim = OpticalSimulator(goop_config)
    t_goop = time.time() - t_goop
    print(f'  GOOP creation:    {t_goop:.1f}s')

    # ---- Warmup ----
    to_simulate = [i for i in range(start_event, start_event + num_events) if i not in source.skips]
    if source.skips:
        n_up = sum(1 for i in range(start_event, start_event + num_events)
                   if source.skips.get(i, ('',))[0] == 'upstream')
        print(f'  Not simulated:  {n_up} event(s) JAXTPC skipped, '
              f'{num_events - len(to_simulate) - n_up} without deposits')
    print('  Warmup...', end='', flush=True)
    t_warmup = time.time()
    if not to_simulate:
        print(' no event to simulate', end='')
    else:
        warmup_idx = to_simulate[0]
        seed_for_event(args.seed, event_seed(warmup_idx))
        pos, nph, tns, lbl, pdg, des, _ = to_cuda(source.light(source.load(warmup_idx)))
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
        # the source events of this file that are simulated (skips: recorded, not simulated)
        file_events = [i for i in range(event_start, event_end) if i not in source.skips]
        n_written = len(file_events)

        optical_path = os.path.join(
            optical_dir, f'{dataset_name}_sensor_optical_{output_file_idx:04d}.h5')

        print(f'File {output_file_idx:04d}: events {event_start}\u2013{event_end-1} '
              f'({n_in_file} events' + (f', {n_in_file - n_written} not simulated)' if n_written < n_in_file else ')'))

        if os.path.exists(optical_path):
            if args.skip_existing:
                if output_file_complete(
                    optical_path, n_written,
                    expected_event_offset=event_start,
                    expected_source_file=source.path,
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
                    n_labels=source.n_volumes if label_key == 'volume' else 0,
                    dataset_name=dataset_name,
                    file_index=output_file_idx,
                    source_file=source.path,
                    pca_lut_path=pca_lut_path(run_config),
                    sampler_type=sampler_meta.get('type', ''),
                    sampler_config=sampler_meta,
                    delay_chain=delay_meta,
                    aux_photon_sources=aux_meta,
                    n_events=n_written,
                    global_event_offset=event_start,
                )
                if source.event_table is not None:  # dprod's event_table id reader
                    # row k <-> group event_{k:03d}: the events written, in source order
                    f.create_dataset('events', data=source.event_table[file_events])
                write_skip_records(f, source, range(event_start, event_end))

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
                    if file_events:
                        future = prefetch.submit(source.load, file_events[0])

                    for local_idx, evt_idx in enumerate(file_events):
                        seed_for_event(args.seed, event_seed(evt_idx))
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
                        if local_idx + 1 < n_written:
                            future = prefetch.submit(source.load, file_events[local_idx + 1])

                        # 3. Light generation (jaxtpc on GPU, or step-file passthrough)
                        t0 = time.time()
                        pos_mm, n_ph, t_ns, labels, pdgs, des, total_segs = to_cuda(source.light(deposits))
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
            processed_events += n_written
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # File size
        optical_mb = os.path.getsize(optical_path) / (1024 * 1024)
        print(f'  \u2192 optical: {optical_mb:.1f} MB '
              f'({optical_mb / max(n_written, 1) * 1024:.1f} KB/event)')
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
