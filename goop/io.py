"""HDF5 I/O for GOOP SlicedWaveform results."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, List

import numpy as np
import torch

if TYPE_CHECKING:
    import h5py

from .waveform import SlicedWaveform

if TYPE_CHECKING:
    from .simulator import OpticalSimConfig


def write_config_light(
    f: h5py.File,
    config: OpticalSimConfig,
    label_key: str = "volume",
    n_labels: int = 2,
    dataset_name: str = "",
    file_index: int = 0,
    source_file: str = "",
    pca_lut_path: str = "",
    sampler_type: str = "",
    sampler_config: dict | None = None,
    delay_chain: list | None = None,
    aux_photon_sources: list | None = None,
    n_events: int = 0,
    global_event_offset: int = 0,
) -> None:
    """Write file-level config to ``/config/`` group. Idempotent."""
    if "config" in f:
        return
    g = f.create_group("config")
    a = g.attrs

    # Simulator parameters
    a["tick_ns"] = config.tick_ns
    a["n_channels"] = config.n_channels
    a["label_key"] = label_key
    a["n_labels"] = n_labels
    a["gain"] = config.gain
    a["oversample"] = config.oversample
    a["ser_jitter_std"] = config.ser_jitter_std
    a["baseline_noise_std"] = config.baseline_noise_std

    # Digitization
    digitized = config.digitization is not None
    a["digitized"] = digitized
    if digitized:
        a["n_bits"] = config.digitization.n_bits
        a["pedestal"] = config.digitization.pedestal

    # Kernel
    kernel = config.kernel
    a["kernel_type"] = type(kernel).__name__
    if hasattr(kernel, "duration_ns"):
        a["kernel_duration_ns"] = kernel.duration_ns

    # Caller-supplied
    a["dataset_name"] = dataset_name
    a["file_index"] = file_index
    a["source_file"] = source_file
    a["pca_lut_path"] = pca_lut_path
    a["sampler_type"] = sampler_type
    a["sampler_config"] = json.dumps(sampler_config or {}, sort_keys=True)
    a["delay_chain"] = json.dumps(delay_chain or [], sort_keys=True)
    a["aux_photon_sources"] = json.dumps(aux_photon_sources or [], sort_keys=True)
    a["n_events"] = n_events
    a["global_event_offset"] = global_event_offset

def _write_sliced_waveform(
    group: h5py.Group,
    waveform: SlicedWaveform,
    digitized: bool,
) -> None:
    """Write a single SlicedWaveform to *group*."""
    adc_np = waveform.adc.cpu().numpy()
    if digitized:
        adc_np = adc_np.clip(0, 65535).round().astype(np.uint16)
    group.create_dataset("adc", data=adc_np, compression="gzip", shuffle=True)
    group.create_dataset("offsets", data=waveform.offsets.cpu().numpy().astype(np.int64), compression="gzip")
    group.create_dataset("t0_ns", data=waveform.t0_ns.cpu().numpy().astype(np.float32), compression="gzip")
    group.create_dataset("pmt_id", data=waveform.pmt_id.cpu().numpy().astype(np.int32), compression="gzip")

def _to_numpy(x) -> np.ndarray:
    """Convert a PyTorch tensor or array-like to a numpy array."""
    import torch as _torch
    if isinstance(x, _torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _write_tpc_data(
    group: h5py.Group,
    positions,
    n_photons,
    t_step,
    label_val: int,
    de=None,
    pdg=None,
) -> None:
    gz = dict(compression="gzip", shuffle=True)  # shuffle: a third smaller on doraemon segments
    group.create_dataset("tpc_positions", data=_to_numpy(positions).astype(np.float32), **gz)
    group.create_dataset("tpc_n_photons", data=_to_numpy(n_photons).astype(np.int32), **gz)
    group.create_dataset("tpc_t_step", data=_to_numpy(t_step).astype(np.float32), **gz)
    group.create_dataset("tpc_labels", data=np.array([label_val], dtype=np.int32), **gz)
    if de is not None:
        group.create_dataset("tpc_de", data=_to_numpy(de).astype(np.float32), **gz)
    if pdg is not None:
        group.create_dataset("tpc_pdg", data=_to_numpy(pdg).astype(np.int32), **gz)

def save_event_light_w_tpc(
    f: h5py.File,
    event_key: str,
    waveforms: List[SlicedWaveform],
    positions: np.ndarray,
    n_photons: np.ndarray,
    t_step: np.ndarray,
    labels: np.ndarray,
    de: np.ndarray = None,
    pdg: np.ndarray = None,
    source_event_idx: int = 0,
    digitized: bool = False,
    n_bits: int = 0,
) -> None:
    """Save per-volume :class:`SlicedWaveform` objects for one event.

    Parameters
    ----------
    waveforms : list[SlicedWaveform]
        One waveform per detector volume (from separate GOOP runs).
    n_bits : int
        Unused, kept for existing callers: ``adc`` is stored as uint16 with
        shuffle + gzip, which compresses better than ``scaleoffset``.
    positions : np.ndarray
        (N, 3) array of interaction positions
    n_photons : np.ndarray
        (N,) array of interaction photon counts
    t_step : np.ndarray
        (N,) array of interaction time steps
    labels : np.ndarray
        (N,) array of interaction labels
    de : np.ndarray, optional
        (N,) array of energy deposits in MeV (dE per step, from jaxtpc).
    pdg : np.ndarray, optional
        (N,) array of PDG particle species codes (int32, from jaxtpc).
    """
    evt = f.create_group(event_key)
    evt.attrs["source_event_idx"] = source_event_idx
    evt.attrs["n_labels"] = len(waveforms)

    for v, wvfm in enumerate(waveforms):
        label_val = wvfm.attrs.get("label", v)
        vol_grp = evt.create_group(f"label_{label_val}")

        # PE counts
        pe = wvfm.attrs.get("pe_counts")
        if pe is not None:
            pe_np = pe.cpu().numpy() if isinstance(pe, torch.Tensor) else np.asarray(pe)
            vol_grp.create_dataset("pe_counts", data=pe_np.astype(np.int32), compression="gzip")

        # Waveform data
        _write_sliced_waveform(vol_grp, wvfm, digitized)
        # TPC data
        mask = labels == label_val
        _write_tpc_data(
            vol_grp,
            positions[mask], n_photons[mask], t_step[mask], label_val,
            de=de[mask] if de is not None else None,
            pdg=pdg[mask] if pdg is not None else None,
        )

def save_event_light(
    f: h5py.File,
    event_key: str,
    waveforms: List[SlicedWaveform],
    source_event_idx: int = 0,
    digitized: bool = False,
    n_bits: int = 0,
) -> None:
    """Save per-volume :class:`SlicedWaveform` objects for one event.

    Parameters
    ----------
    waveforms : list[SlicedWaveform]
        One waveform per detector volume (from separate GOOP runs).
    n_bits : int
        Unused, kept for existing callers: ``adc`` is stored as uint16 with
        shuffle + gzip, which compresses better than ``scaleoffset``.
    """
    evt = f.create_group(event_key)
    evt.attrs["source_event_idx"] = source_event_idx
    evt.attrs["n_labels"] = len(waveforms)

    for v, wvfm in enumerate(waveforms):
        label_val = wvfm.attrs.get("label", v)
        vol_grp = evt.create_group(f"label_{label_val}")

        # PE counts
        pe = wvfm.attrs.get("pe_counts")
        if pe is not None:
            pe_np = pe.cpu().numpy() if isinstance(pe, torch.Tensor) else np.asarray(pe)
            vol_grp.create_dataset("pe_counts", data=pe_np.astype(np.int32), compression="gzip")

        # Waveform data
        _write_sliced_waveform(vol_grp, wvfm, digitized)


def save_event_light_combined(
    f: h5py.File,
    event_key: str,
    waveform: SlicedWaveform,
    positions: np.ndarray,
    n_photons: np.ndarray,
    t_step: np.ndarray,
    labels: np.ndarray,
    de: np.ndarray = None,
    pdg: np.ndarray = None,
    source_event_idx: int = 0,
    digitized: bool = False,
) -> None:
    """Save one event from ``simulate(..., combine_labels=True)``.

    The combined waveform (``adc``, ``offsets``, ``t0_ns``, ``pmt_id``,
    ``pe_counts``) goes at event level. Each simulated label gets a
    ``label_<id>`` group with its PEs per output sample (``pe_index`` into
    ``adc``, ``pe_count``), its per-channel ``pe_counts`` and its TPC data.
    """
    evt = f.create_group(event_key)
    evt.attrs["source_event_idx"] = source_event_idx
    label_pe = waveform.attrs["label_pe"]
    evt.attrs["n_labels"] = len(label_pe)
    evt.create_dataset("pe_counts", data=_to_numpy(waveform.attrs["pe_counts"]).astype(np.int32), compression="gzip")
    _write_sliced_waveform(evt, waveform, digitized)
    for lbl, (index, count, pe_counts) in label_pe.items():
        g = evt.create_group(f"label_{lbl}")
        g.create_dataset("pe_index", data=_to_numpy(index).astype(np.uint32), compression="gzip", shuffle=True)
        g.create_dataset("pe_count", data=_to_numpy(count).astype(np.uint32), compression="gzip", shuffle=True)
        g.create_dataset("pe_counts", data=_to_numpy(pe_counts).astype(np.int32), compression="gzip")
        mask = labels == lbl
        _write_tpc_data(
            g, positions[mask], n_photons[mask], t_step[mask], lbl,
            de=de[mask] if de is not None else None,
            pdg=pdg[mask] if pdg is not None else None,
        )


def _read_combined(evt, label_keys, tick_ns, n_channels, pedestal, device) -> SlicedWaveform:
    """The event-level waveform of a combined-layout event, with ``attrs["label_pe"]``."""
    def t(d):
        return torch.tensor(d[:].astype(np.int64), device=device)
    label_pe = {
        int(k.split("_", 1)[1]): (t(evt[k]["pe_index"]), t(evt[k]["pe_count"]), t(evt[k]["pe_counts"]))
        for k in label_keys
    }
    return SlicedWaveform(
        adc=torch.tensor(evt["adc"][:], dtype=torch.float32, device=device),
        offsets=t(evt["offsets"]),
        t0_ns=torch.tensor(evt["t0_ns"][:], dtype=torch.float32, device=device),
        pmt_id=t(evt["pmt_id"]),
        tick_ns=tick_ns,
        n_channels=n_channels,
        attrs={"pedestal": pedestal, "pe_counts": t(evt["pe_counts"]), "label_pe": label_pe},
    )


def load_event_light_w_tpc(
    f: h5py.File,
    event_key: str,
    device: str = "cpu",
):
    """Load per-label :class:`SlicedWaveform` and TPC data for one event.

    Returns
    -------
    wf_result : list[SlicedWaveform]
        One waveform per label group.
    tpc_result : list[dict]
        One dict per label group with keys:
        ``"positions"`` (N,3), ``"n_photons"`` (N,), ``"t_step"`` (N,),
        ``"label"`` (int).
    """
    cfg = f["config"].attrs
    tick_ns = float(cfg["tick_ns"])
    n_channels = int(cfg["n_channels"])
    pedestal = float(cfg["pedestal"]) if cfg.get("digitized", False) else 0.0

    evt = f[event_key]

    # Discover label groups (label_0, label_1, ...) sorted by label value
    label_keys = sorted(
        [k for k in evt.keys() if k.startswith("label_")],
        key=lambda k: int(k.split("_", 1)[1]),
    )

    wf_result = []
    tpc_result = []
    if "adc" in evt:  # combined layout: one event-level waveform; label groups hold PEs + TPC data
        wf_result.append(_read_combined(evt, label_keys, tick_ns, n_channels, pedestal, device))
    for lk in label_keys:
        g = evt[lk]
        label_val = int(lk.split("_", 1)[1])

        # Waveform (per-label layout)
        if "adc" in g:
            attrs: dict = {"label": label_val, "pedestal": pedestal}
            if "pe_counts" in g:
                attrs["pe_counts"] = torch.tensor(g["pe_counts"][:], dtype=torch.long, device=device)
            wf_result.append(SlicedWaveform(
                adc=torch.tensor(g["adc"][:], dtype=torch.float32, device=device),
                offsets=torch.tensor(g["offsets"][:], dtype=torch.long, device=device),
                t0_ns=torch.tensor(g["t0_ns"][:], dtype=torch.float32, device=device),
                pmt_id=torch.tensor(g["pmt_id"][:], dtype=torch.long, device=device),
                tick_ns=tick_ns,
                n_channels=n_channels,
                attrs=attrs,
            ))

        # TPC
        tpc_positions = torch.tensor(g["tpc_positions"][:], dtype=torch.float32, device=device)
        tpc_n_photons = torch.tensor(g["tpc_n_photons"][:], dtype=torch.int32, device=device)
        tpc_t_step = torch.tensor(g["tpc_t_step"][:], dtype=torch.float32, device=device)
        tpc_label = torch.tensor(g["tpc_labels"][:], dtype=torch.int32, device=device)
        if "tpc_de" in g:
            tpc_de = torch.tensor(g["tpc_de"][:], dtype=torch.float32, device=device)
        if "tpc_pdg" in g:
            tpc_pdg = torch.tensor(g["tpc_pdg"][:], dtype=torch.int32, device=device)
        tpc_entry: dict = {
            "positions": tpc_positions,
            "n_photons": tpc_n_photons,
            "t_step":    tpc_t_step,
            "label":     tpc_label,
            "de":        tpc_de if "tpc_de" in g else None,
            "pdg":       tpc_pdg if "tpc_pdg" in g else None,
        }
        tpc_result.append(tpc_entry)

    return wf_result, tpc_result

def load_event_light(
    f: h5py.File,
    event_key: str,
    device: str = "cpu",
) -> List[SlicedWaveform]:
    """Load per-label :class:`SlicedWaveform` objects for one event.

    Returns a list of SlicedWaveforms (one per label). To get the combined
    signal, deslice each and sum the resulting dense waveforms. A combined-
    layout event (``save_event_light_combined``) returns its one waveform,
    with ``attrs["label_pe"]``.
    """
    cfg = f["config"].attrs
    tick_ns = float(cfg["tick_ns"])
    n_channels = int(cfg["n_channels"])
    pedestal = float(cfg["pedestal"]) if cfg.get("digitized", False) else 0.0

    evt = f[event_key]

    # Discover label groups (label_0, label_1, ...) sorted by label value
    label_keys = sorted(
        [k for k in evt.keys() if k.startswith("label_")],
        key=lambda k: int(k.split("_", 1)[1]),
    )

    if "adc" in evt:  # combined layout (save_event_light_combined)
        return [_read_combined(evt, label_keys, tick_ns, n_channels, pedestal, device)]

    result = []
    for lk in label_keys:
        g = evt[lk]
        adc = torch.tensor(g["adc"][:], dtype=torch.float32, device=device)
        offsets = torch.tensor(g["offsets"][:], dtype=torch.long, device=device)
        t0_ns = torch.tensor(g["t0_ns"][:], dtype=torch.float32, device=device)
        pmt_id = torch.tensor(g["pmt_id"][:], dtype=torch.long, device=device)

        label_val = int(lk.split("_", 1)[1])
        attrs: dict = {"label": label_val, "pedestal": pedestal}
        if "pe_counts" in g:
            attrs["pe_counts"] = torch.tensor(g["pe_counts"][:], dtype=torch.long, device=device)

        result.append(SlicedWaveform(
            adc=adc,
            offsets=offsets,
            t0_ns=t0_ns,
            pmt_id=pmt_id,
            tick_ns=tick_ns,
            n_channels=n_channels,
            attrs=attrs,
        ))

    return result
