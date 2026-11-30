"""
Voxel-LUT TOF sampler.

Reads a compressed photon library h5 and looks up ``(vis, t0, coeffs)`` per
voxel via trilinear (or nearest-neighbor) interpolation.
"""

from __future__ import annotations

import h5py
import numpy as np
import torch

from .. import sites
from ..base import TOFSamplerBase
from .base import (
    DEFAULT_N_SIMULATED,
    DEFAULT_PLIB_PATH,
    PCATOFSampler,
    QuantileReconMixin,
)

__all__ = [
    "TOFSampler",
    "DifferentiableTOFSampler",
    "QuantileTOFSampler",
    "create_default_tof_sampler",
    "create_quantile_tof_sampler",
]

EAGER_SLAB_BYTES = 1 << 30   # host memory per slab when an eager LUT is copied to the device


def _load_to_device(dset, device, slab_bytes=EAGER_SLAB_BYTES):
    """h5py dataset -> float32 tensor on ``device``, read in slabs along axis 0.

    Same result as ``torch.from_numpy(dset[:]).float().to(device)``, but host memory peaks
    at one slab instead of the whole array -- for the b05 PCA ``coeffs`` (24 GiB) that is
    the difference between fitting in a 32 GB job and being OOM-killed.
    """
    row_bytes = max(1, int(np.prod(dset.shape[1:])) * dset.dtype.itemsize)
    step = max(1, int(slab_bytes) // row_bytes)
    out = torch.empty(dset.shape, dtype=torch.float32, device=device)
    for i in range(0, dset.shape[0], step):
        out[i:i + step] = torch.from_numpy(dset[i:i + step]).float()
    return out


def create_default_tof_sampler(**kwargs) -> TOFSamplerBase:
    """Create a TOFSampler with the standard photon library.

    Note: ``differentiable`` is accepted for backward compatibility but is a no-op —
    every ``PCATOFSampler`` exposes both ``sample`` and ``sample_pdf``.
    """
    plib_path = kwargs.pop("plib_path", kwargs.pop("filepath", DEFAULT_PLIB_PATH))
    default_kwargs = {
        "n_simulated": DEFAULT_N_SIMULATED,
        "lazy": False,
        "device": "cuda:0",
        "interpolate": True,
        "pmt_qe": 0.12,  # incl. TPB reemission, see https://link.springer.com/article/10.1140/epjc/s10052-024-13306-3
    }
    default_kwargs.update(kwargs)
    default_kwargs.pop("differentiable", None)  # back-compat no-op
    return TOFSampler(plib_path, **default_kwargs)


class TOFSampler(PCATOFSampler):
    """
    Monte Carlo photon time-of-flight sampler from a compressed photon library.

    Reads a half-detector (P PMT) compressed plib and produces full 2P-PMT
    results via x-reflection symmetry. Entirely GPU-native when lazy=False
    and device="cuda".
    """

    def __init__(self, filepath, n_simulated=1.5e7, lazy=True, device="cpu", interpolate=True, pmt_qe=None):
        dev = torch.device(device)
        self._lazy = lazy
        self._interpolate = interpolate
        self._file = None  # set below or kept None for eager mode

        with h5py.File(filepath, "r") as f:
            # Populate shared PCA fields via base helper
            basis = PCATOFSampler._read_h5_basis(filepath)
            # h5py re-open below is avoided by reading LUT tensors in this same block
            self._init_common(
                device=dev,
                n_simulated=n_simulated,
                pmt_qe=float(pmt_qe) if pmt_qe is not None else 1.0,
                n_pmts=basis["n_pmts"],
                n_components=basis["n_components"],
                log_quantile_C=basis["log_quantile_C"],
                t_max_ns=basis["t_max_ns"],
                mode=basis["mode"],
                pca_mean=basis["pca_mean"],
                pca_components=basis["pca_components"],
                u_grid=basis["u_grid"],
                numvox=basis["numvox"],
                min_xyz=basis["min_xyz"],
                max_xyz=basis["max_xyz"],
            )
            self._n_voxels = basis["n_voxels"]
            # A lookup reads row _coord_to_voxel(pos), so the rows must be every grid voxel in that order.
            if "pos" in f and not torch.equal(self._coord_to_voxel(torch.from_numpy(f["pos"][:])).cpu(),
                                              torch.arange(self._n_voxels)):
                raise ValueError("%s: rows are not one per grid voxel in lookup order" % filepath)

            if not lazy:
                self.vis = _load_to_device(f["vis"], self._device)
                self.t0 = _load_to_device(f["t0"], self._device)
                self.coeffs = _load_to_device(f["coeffs"], self._device)
            else:
                self.vis = self.t0 = self.coeffs = None

        self._file = h5py.File(filepath, "r", swmr=True) if lazy else None

    @classmethod
    def from_arrays(
        cls,
        *,
        vis: torch.Tensor,
        t0: torch.Tensor,
        coeffs: torch.Tensor,
        pca_mean: torch.Tensor,
        pca_components: torch.Tensor,
        u_grid: torch.Tensor,
        numvox: torch.Tensor,
        min_xyz: torch.Tensor,
        max_xyz: torch.Tensor,
        log_quantile_C: float = 1e-2,
        t_max_ns: float = 600.0,
        mode: str = "log_quantile",
        n_simulated: float = DEFAULT_N_SIMULATED,
        device: str = "cpu",
        interpolate: bool = True,
        pmt_qe: float = 1.0,
    ) -> "TOFSampler":
        """Construct a TOFSampler from in-memory arrays, bypassing h5 file loading.

        Useful for tests and synthetic libraries.  Shapes:
          vis: (n_voxels, n_pmts), t0: (n_voxels, n_pmts),
          coeffs: (n_voxels, n_pmts, n_components),
          pca_mean: (Q,), pca_components: (K, Q), u_grid: (Q,),
          numvox: (3,), min_xyz: (3,), max_xyz: (3,)
        """
        inst = cls.__new__(cls)
        dev = torch.device(device)
        inst._lazy = False
        inst._interpolate = interpolate
        inst._file = None
        inst._init_common(
            device=dev,
            n_simulated=n_simulated,
            pmt_qe=pmt_qe,
            n_pmts=vis.shape[1],
            n_components=coeffs.shape[2],
            log_quantile_C=log_quantile_C,
            t_max_ns=t_max_ns,
            mode=mode,
            pca_mean=pca_mean,
            pca_components=pca_components,
            u_grid=u_grid,
            numvox=numvox,
            min_xyz=min_xyz,
            max_xyz=max_xyz,
        )
        inst._n_voxels = int(vis.shape[0])
        inst.vis = vis.to(dtype=torch.float32, device=dev)
        inst.t0 = t0.to(dtype=torch.float32, device=dev)
        inst.coeffs = coeffs.to(dtype=torch.float32, device=dev)
        return inst

    # LUT fetch (trilinear or nearest-neighbor)

    def _coord_to_voxel(self, pos):
        """pos: (N, 3) -> (N,) voxel indices via flat raveled index."""
        pos = pos.to(dtype=torch.float64, device=self._device)  # (N, 3)
        frac = (pos - self._min_xyz) / (self._max_xyz - self._min_xyz + 1e-12)  # (N, 3) normalized [0,1]
        idx = (frac * self._numvox.double()).long().clamp(min=0)  # (N, 3) integer grid coords
        for d in range(3):
            idx[:, d] = idx[:, d].clamp(max=self._numvox[d] - 1)
        nx, ny, nz = self._numvox
        return idx[:, 0] + nx * (idx[:, 1] + ny * idx[:, 2])  # (N,) flat voxel id

    def _fetch(self, voxel_ids):
        """Fetch vis, t0, coeffs for voxel_ids.
        voxel_ids: (N,) -> vis: (N, P), t0: (N, P), coeffs: (N, P, K)
        """
        if self.vis is not None:
            return self.vis[voxel_ids], self.t0[voxel_ids], self.coeffs[voxel_ids]
        ids_np = voxel_ids.cpu().numpy()
        uniq, inv = np.unique(ids_np, return_inverse=True)
        v = torch.from_numpy(self._file["vis"][uniq]).float()      # (U, P)
        t = torch.from_numpy(self._file["t0"][uniq]).float()       # (U, P)
        c = torch.from_numpy(self._file["coeffs"][uniq]).float()   # (U, P, K)
        inv_t = torch.from_numpy(inv).long()                       # (N,) maps back to uniq
        return v[inv_t].to(self._device), t[inv_t].to(self._device), c[inv_t].to(self._device)

    def _trilinear_fetch(self, pos):
        """pos: (N, 3) -> interpolated (vis, t0, coeffs) via trilinear blending of 8 corner voxels."""
        pos = pos.to(dtype=torch.float64, device=self._device)
        frac = (pos - self._min_xyz) / (self._max_xyz - self._min_xyz + 1e-12)
        cont = frac * self._numvox.double() - 0.5  # continuous index, voxel-center-aligned

        idx0 = cont.long().clamp(min=0)  # floor corner (N, 3)
        idx1 = idx0 + 1                  # ceil corner (N, 3)
        for d in range(3):
            idx0[:, d].clamp_(max=self._numvox[d] - 1)
            idx1[:, d].clamp_(max=self._numvox[d] - 1)

        w = (cont - idx0.double()).clamp(0, 1).float()  # (N, 3) fractional weights

        # 8 corners: compute voxel IDs and trilinear weights
        corners = []   # list of 8 (N,) voxel ID tensors
        weights = []   # list of 8 (N,) scalar weight tensors
        nx, ny, nz = self._numvox
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    ix = idx1[:, 0] if dx else idx0[:, 0]
                    iy = idx1[:, 1] if dy else idx0[:, 1]
                    iz = idx1[:, 2] if dz else idx0[:, 2]
                    corners.append(ix + nx * (iy + ny * iz))
                    wx = w[:, 0] if dx else (1 - w[:, 0])
                    wy = w[:, 1] if dy else (1 - w[:, 1])
                    wz = w[:, 2] if dz else (1 - w[:, 2])
                    weights.append(wx * wy * wz)

        # Batch fetch all 8*N voxel IDs (dedup inside _fetch)
        N = pos.shape[0]
        all_vox = torch.cat(corners)  # (8N,)
        all_vis, all_t0, all_coeffs = self._fetch(all_vox)

        # Reshape to (8, N, ...) and blend with weights (8, N, 1)
        w8 = torch.stack(weights).unsqueeze(-1)                  # (8, N, 1)
        vis = (w8 * all_vis.view(8, N, -1)).sum(0)               # (N, P)
        t0 = (w8 * all_t0.view(8, N, -1)).sum(0)                 # (N, P)
        coeffs = (w8.unsqueeze(-1) * all_coeffs.view(8, N, self._n_pmts, -1)).sum(0)  # (N, P, K)

        return vis, t0, coeffs

    def _lookup(self, pos):
        """Dispatch to trilinear or nearest-neighbor fetch based on self._interpolate."""
        if self._interpolate:
            return self._trilinear_fetch(pos)
        vox = self._coord_to_voxel(pos)
        return self._fetch(vox)

    # ---- lifecycle override: close h5 handle -----------------------------

    def close(self):
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None


# Back-compat alias: ``sample_pdf`` is now available on every ``PCATOFSampler``
# (including the regular ``TOFSampler``). External callers that reference
# ``DifferentiableTOFSampler`` continue to work unchanged.
DifferentiableTOFSampler = TOFSampler


class QuantileTOFSampler(QuantileReconMixin, TOFSampler):
    """Voxel-LUT sampler over a QUANTILE-native photon library.

    The third leg of the SIREN-vs-LUT comparison: where ``TOFSampler`` reads a
    PCA-compressed plib (`coeffs` + `pca_components`) and reconstructs the quantile
    function from 50 components, this reads the stored quantile function directly.

    Differences from the parent, all forced by the quantile file layout:
      * the per-voxel tensor is ``quantiles`` (n_voxels, P, 512), not ``coeffs``
      * t0 lives in ``analytical_t0`` and may be stored as integer TICKS rather than ns
        it is converted here using tick = t_max_ns / n_bins
      * the quantile axis is strided by ``combine_every_quantile``

    Stored vs working domain: the quantile file holds ABSOLUTE arrival times (linear ns,
    no ``mode`` attr -- sirentv's QuantilePLib default ``mode="quantile"``), while the PCA
    plib holds t0-RELATIVE log10(q - t0 + C). ``_fetch`` converts every voxel to the PCA
    form before anything else sees it, so trilinear blending happens in the same domain
    for both LUT legs and the shared ``_raw_to_abs`` (10**x - C, then + t0) decodes both
    identically. What is left between the two legs is PCA truncation only.

    (voxel, PMT) pairs with no quantile function -- NaN in the file, which happens for
    zero-visibility pairs -- or with ``vis < vis_threshold`` are replaced by
    ``fill_quantiles``. The PCA plib zeroes the coefficients below its own
    ``vis_threshold`` (100 for b05), i.e. reconstructs ``pca_mean`` there; pass
    ``fill_quantiles=pca_mean, vis_threshold=100`` to reproduce that exactly. The
    default fill is log10(C), i.e. all quantiles at t0.

    ``cache_voxels`` (default 0 = off) keeps up to that many voxels in memory on ``device``
    after their first read, already strided and in the working domain, so repeat requests
    skip the file. Every lookup otherwise re-reads its trilinear corners from disk (~100 ms
    for ~120 voxels), and a position scan re-requests nearly the same corners at every
    point (a 1 mm fine scan of a 50-voxel track asks for ~30x more voxels than it touches).
    Each voxel costs P x Q x 4 B -- 166 KB at 81 PMTs x 512 -- plus vis/t0. When full the
    cache is cleared and refilled; ``clear_cache()`` drops it. Cached values are
    bit-identical to uncached reads.
    """

    def __init__(
        self,
        filepath,
        n_simulated=DEFAULT_N_SIMULATED,
        device="cpu",
        interpolate=True,
        pmt_qe=None,
        combine_every_quantile=1,
        log_quantile_C=1e-2,
        vis_threshold=0,
        fill_quantiles=None,
        cache_voxels=0,
        verbose=True,
    ):
        dev = torch.device(device)
        self._lazy = True          # not negotiable, see class docstring
        self._interpolate = interpolate
        self._file = None
        self._cq = max(1, int(combine_every_quantile))

        basis = PCATOFSampler._read_h5_basis(filepath, combine_every_quantile=self._cq)
        # the stored representation, read with sirentv's default -- NOT the working one
        with h5py.File(filepath, "r") as f:
            self._stored_mode = str(f.attrs.get("mode", "quantile"))
            stored_C = float(f.attrs.get("log_quantile_C", log_quantile_C))
        if basis["has_pca"]:
            # Not an error -- a PCA plib also carries `quantiles` in some productions --
            # but the user probably wanted the PCA leg, so say which one they got.
            if verbose:
                print(
                    "[QuantileTOFSampler] note: this file also has a PCA basis; reading "
                    "the raw `quantiles` dataset and ignoring it. Use TOFSampler for the "
                    "PCA-reconstructed leg."
                )
        self._init_common(
            device=dev,
            n_simulated=n_simulated,
            pmt_qe=float(pmt_qe) if pmt_qe is not None else 1.0,
            n_pmts=basis["n_pmts"],
            n_components=basis["n_components"],   # = Q after striding
            log_quantile_C=log_quantile_C,
            t_max_ns=basis["t_max_ns"],
            mode="log_quantile",    # working domain, see class docstring
            pca_mean=None,          # quantile-native: no basis to expand against
            pca_components=None,
            u_grid=basis["u_grid"],
            numvox=basis["numvox"],
            min_xyz=basis["min_xyz"],
            max_xyz=basis["max_xyz"],
        )
        self._n_voxels = basis["n_voxels"]
        self.vis = self.t0 = self.coeffs = None   # lazy: always fetched from the file
        self._cache_max = max(0, int(cache_voxels))
        self.clear_cache()
        self._stored_C = stored_C
        self._vis_threshold = float(vis_threshold)
        Q = basis["n_components"]
        if fill_quantiles is None:
            fill = torch.full((Q,), float(np.log10(log_quantile_C)))
        else:
            fill = torch.as_tensor(np.asarray(fill_quantiles), dtype=torch.float32)
            if fill.shape[-1] == Q * self._cq:     # full-resolution vector, e.g. pca_mean
                fill = fill[::self._cq]
            if fill.shape != (Q,):
                raise ValueError(f"fill_quantiles has shape {tuple(fill.shape)}, expected ({Q},)")
        self._fill = fill.float()

        self._file = h5py.File(filepath, "r", swmr=True, libver="latest")
        if "quantiles" not in self._file:
            raise KeyError(f"{filepath} has no 'quantiles' dataset")
        self._t0_dset = "analytical_t0" if "analytical_t0" in self._file else "t0"

        # t0 units: sirentv treats t0 as ns when the `t0_in_ns` attr is set, when mode is
        # "quantile", or when the stored dtype is floating point; otherwise it is an
        # integer tick index that must be scaled by the bin width.
        n_bins = int(self._file.attrs.get("n_bins", 1000))
        self._tick_ns = float(basis["t_max_ns"]) / max(1, n_bins)
        self._t0_in_ns = bool(
            self._file.attrs.get("t0_in_ns", False)
            or self._stored_mode == "quantile"
            or self._file[self._t0_dset].dtype.kind == "f"
        )
        if verbose:
            print(
                f"[QuantileTOFSampler] Q={basis['n_components']} "
                f"(combine_every_quantile={self._cq}), stored mode={self._stored_mode} -> "
                f"working log10(q - t0 + {self._log_quantile_C:g}), "
                f"t0 from '{self._t0_dset}' in "
                f"{'ns' if self._t0_in_ns else f'ticks x {self._tick_ns:.4g} ns'}"
            )

    def _to_working(self, q, t0, vis):
        """Stored quantiles (U, P, Q) -> PCA-form log10(clamp(q_abs - t0, 0) + C), with
        missing / below-threshold pairs replaced by the fill vector."""
        if self._stored_mode == "log_quantile":
            q = torch.pow(10.0, q) - self._stored_C
        q_rel = (q.clamp(min=0) - t0.unsqueeze(-1)).clamp(min=0)
        raw = torch.log10(q_rel + self._log_quantile_C)
        bad = ~torch.isfinite(raw).all(-1)
        if self._vis_threshold > 0:
            bad |= vis < self._vis_threshold
        return torch.where(bad.unsqueeze(-1), self._fill, raw)

    def clear_cache(self):
        """Drop every cached voxel (see ``cache_voxels`` in the class docstring)."""
        self._cache_slot = {}                    # voxel id -> row of the cache tensors
        self._cache_v = self._cache_t = self._cache_q = None

    def _read_voxels(self, uniq):
        """Sorted unique voxel ids (U,) -> vis (U, P), t0_ns (U, P), quantiles (U, P, Q) on
        the device: read from the file, strided, t0 converted to ns and the quantiles to
        the working domain (see class docstring)."""
        v = torch.from_numpy(self._file["vis"][uniq]).float()                 # (U, P)
        t_raw = self._file[self._t0_dset][uniq]                               # (U, P)
        q = torch.from_numpy(
            self._file["quantiles"][uniq][:, :, ::self._cq]
        ).float()                                                             # (U, P, Q)

        t = torch.from_numpy(np.asarray(t_raw)).float()
        if not self._t0_in_ns:
            t = t.clamp(min=0) * self._tick_ns
        q = self._to_working(q, t, v)
        return v.to(self._device), t.to(self._device), q.to(self._device)

    def _cache_store(self, ids, v, t, q):
        n0, n = len(self._cache_slot), len(ids)
        cap = 0 if self._cache_q is None else self._cache_q.shape[0]
        if n0 + n > cap:
            # grow geometrically, so filling the cache copies it O(log n) times, never past the bound
            cap = min(self._cache_max, max(n0 + n, 2 * cap, 256))

            def grow(old, new):
                out = torch.empty((cap, *new.shape[1:]), dtype=new.dtype, device=new.device)
                if old is not None:
                    out[:n0] = old[:n0]
                return out

            self._cache_v = grow(self._cache_v, v)
            self._cache_t = grow(self._cache_t, t)
            self._cache_q = grow(self._cache_q, q)
        self._cache_v[n0:n0 + n] = v
        self._cache_t[n0:n0 + n] = t
        self._cache_q[n0:n0 + n] = q
        for i, u in enumerate(ids.tolist()):
            self._cache_slot[u] = n0 + i

    def _fetch(self, voxel_ids):
        """voxel_ids: (N,) -> vis (N, P), t0_ns (N, P), quantiles (N, P, Q).

        Mirrors the parent's lazy path (unique + fancy-index + invert); the read itself is
        ``_read_voxels``. With ``cache_voxels > 0``, voxels already read come from memory.
        """
        ids_np = voxel_ids.cpu().numpy()
        uniq, inv = np.unique(ids_np, return_inverse=True)
        inv_t = torch.from_numpy(inv).long().to(self._device)
        if self._cache_max == 0 or len(uniq) > self._cache_max:
            v, t, q = self._read_voxels(uniq)
            return v[inv_t], t[inv_t], q[inv_t]

        missing = np.array([u for u in uniq.tolist() if u not in self._cache_slot], dtype=uniq.dtype)
        if len(missing):
            if len(self._cache_slot) + len(missing) > self._cache_max:
                self.clear_cache()               # full: start over, simpler than LRU; a scan refills it once
                missing = uniq
            self._cache_store(missing, *self._read_voxels(missing))
        rows = torch.tensor([self._cache_slot[u] for u in uniq.tolist()], dtype=torch.long,
                            device=self._device)[inv_t]
        return self._cache_v[rows], self._cache_t[rows], self._cache_q[rows]


def create_quantile_tof_sampler(siren=None, **kwargs) -> QuantileTOFSampler:
    """Factory for the quantile-LUT leg. `plib_path` defaults to the site's quantile
    library. The quantile stride must match the SIREN this leg is compared with: pass that
    sampler as `siren=` (its stride is used), or `combine_every_quantile` explicitly. With
    neither, the site's default (t0-aligned) q3 training config decides (1 for b05); the
    official q3 needs 2."""
    plib_path = kwargs.pop("plib_path", kwargs.pop("filepath", None))
    if not plib_path:
        plib_path = sites.paths()["quantile_plib"]
        if not plib_path:
            raise ValueError(
                "no quantile library configured for this site -- pass plib_path= or add "
                "one to goop/sites.py"
            )
    defaults = {
        "n_simulated": DEFAULT_N_SIMULATED,
        "device": "cuda:0",
        "interpolate": True,
        "pmt_qe": 0.12,
    }
    defaults.update(kwargs)
    if siren is not None:
        if kwargs.get("combine_every_quantile", siren._cq) != siren._cq:
            raise ValueError(f"combine_every_quantile={kwargs['combine_every_quantile']} but the "
                             f"SIREN uses {siren._cq}: the two legs would sit on different u-grids")
        defaults["combine_every_quantile"] = siren._cq
    elif "combine_every_quantile" not in kwargs:
        defaults["combine_every_quantile"] = _q3_stride_or_1()
    return QuantileTOFSampler(plib_path, **defaults)


def _q3_stride_or_1():
    """photonlib.combine_every_quantile from the site's default q3 train_cfg.yaml, else 1."""
    import yaml

    cfg_path = sites.get("q3_t0align_cfg")
    if not cfg_path:
        return 1
    try:
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
    except OSError:
        return 1
    plib_cfg = cfg.get("compressed_plib", cfg.get("photonlib", {})) or {}
    return int(plib_cfg.get("combine_every_quantile", 1))
