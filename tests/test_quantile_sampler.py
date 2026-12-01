"""QuantileTOFSampler (quantile-native LUT), its factory, goop.sites and _latest_ckpt.

A tiny quantile library is written to tmp_path, so nothing here needs the real b05 files.
"""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from goop import sites
from goop.sampler.lut import QuantileTOFSampler, create_quantile_tof_sampler
from goop.sampler.siren import _latest_ckpt

N, P, Q = 4, 3, 8                       # 4^3 voxels in [-50, 50]^3 mm, 3 PMTs, 8 quantiles
C = 1e-2
T_MAX, N_BINS = 600.0, 1000             # tick = 0.6 ns
CENTERS = np.array([-37.5, -12.5, 12.5, 37.5])


def _flat(ix, iy, iz):
    return ix + N * (iy + N * iz)


def _arrays(seed=0):
    rng = np.random.default_rng(seed)
    V = N ** 3
    vis = rng.uniform(1.0, 50.0, (V, P)).astype(np.float32)
    t0_ticks = rng.integers(10, 60, (V, P)).astype(np.int32)
    t0_ns = t0_ticks * (T_MAX / N_BINS)
    q_abs = (t0_ns[..., None] + np.cumsum(rng.uniform(0.5, 5.0, (V, P, Q)), -1)).astype(np.float32)
    return vis, t0_ticks, t0_ns.astype(np.float32), q_abs


def _write(path, vis, t0, quantiles, **attrs):
    with h5py.File(path, "w") as f:
        f["vis"], f["analytical_t0"], f["quantiles"] = vis, t0, quantiles
        f["u_grid"] = np.linspace(0.05, 0.95, Q).astype(np.float32)
        f["numvox"], f["min"], f["max"] = [N, N, N], [-50.0] * 3, [50.0] * 3
        f["pmt_pos"] = np.zeros((P, 3), np.float32)
        f.attrs.update(t_max_ns=T_MAX, n_bins=N_BINS, **attrs)
    return str(path)


def _decoded(s, pos):
    vis, t0, raw = s._lookup(torch.tensor(pos, dtype=torch.float32))
    return vis, t0, s._raw_to_abs(raw.reshape(-1, raw.shape[-1]), t0.reshape(-1)).reshape(raw.shape)


@pytest.fixture
def lib(tmp_path):
    vis, _, t0_ns, q_abs = _arrays()
    return _write(tmp_path / "q.h5", vis, t0_ns, q_abs), vis, t0_ns, q_abs   # float t0 -> ns


def test_decode_recovers_stored_quantiles(lib):
    path, vis, t0_ns, q_abs = lib
    s = QuantileTOFSampler(path, interpolate=False, verbose=False)
    ids = [_flat(0, 0, 0), _flat(3, 1, 2)]
    v, t0, q = _decoded(s, [[CENTERS[0]] * 3, [CENTERS[3], CENTERS[1], CENTERS[2]]])
    assert torch.equal(v, torch.from_numpy(vis[ids]))
    assert torch.equal(t0, torch.from_numpy(t0_ns[ids]))
    torch.testing.assert_close(q, torch.from_numpy(q_abs[ids]), rtol=0, atol=1e-3)


def test_integer_t0_ticks_scaled_to_ns(tmp_path):
    vis, t0_ticks, t0_ns, q_abs = _arrays()
    # integer t0 + a log_quantile file (no "quantile" mode) -> tick index, scaled by t_max/n_bins
    path = _write(tmp_path / "q.h5", vis, t0_ticks, np.log10(q_abs + C).astype(np.float32),
                  mode="log_quantile", log_quantile_C=C)
    s = QuantileTOFSampler(path, interpolate=False, verbose=False)
    assert not s._t0_in_ns
    i = _flat(2, 2, 1)
    _, t0, q = _decoded(s, [[CENTERS[2], CENTERS[2], CENTERS[1]]])
    torch.testing.assert_close(t0[0], torch.from_numpy(t0_ns[i]))
    torch.testing.assert_close(q[0], torch.from_numpy(q_abs[i]), rtol=0, atol=1e-3)


def test_stride_takes_every_other_quantile(lib):
    path, _, _, q_abs = lib
    s = QuantileTOFSampler(path, interpolate=False, combine_every_quantile=2, verbose=False)
    assert s.u_grid.shape == (Q // 2,)
    _, _, q = _decoded(s, [[CENTERS[0]] * 3])
    torch.testing.assert_close(q[0], torch.from_numpy(q_abs[0, :, ::2]), rtol=0, atol=1e-3)


def test_nan_and_low_vis_pairs_get_the_fill(tmp_path):
    vis, _, t0_ns, q_abs = _arrays()
    q_abs[0, 0] = np.nan
    vis[0, 1] = 0.5
    s = QuantileTOFSampler(_write(tmp_path / "q.h5", vis, t0_ns, q_abs), interpolate=False,
                           vis_threshold=1.0, verbose=False)
    _, _, raw = s._lookup(torch.tensor([[CENTERS[0]] * 3]))
    assert torch.equal(raw[0, 0], s._fill) and torch.equal(raw[0, 1], s._fill)
    assert not torch.equal(raw[0, 2], s._fill)


def test_cache_is_bit_identical_including_overflow(lib):
    path = lib[0]
    g = torch.Generator().manual_seed(1)
    # 3 points -> at most 24 corner voxels, under both caps; 8 scans together exceed 30
    scans = [torch.rand(3, 3, generator=g) * 100 - 50 for _ in range(8)]
    plain = QuantileTOFSampler(path, verbose=False)
    for cap in (64, 30):                 # 64 holds every voxel; 30 forces clear-and-refill
        cached = QuantileTOFSampler(path, cache_voxels=cap, verbose=False)
        for pos in scans + scans:        # second pass is served from the cache
            for a, b in zip(plain._lookup(pos), cached._lookup(pos)):
                assert torch.equal(a, b)
        assert 0 < len(cached._cache_slot) <= cap


def test_factory_takes_stride_from_siren(lib):
    path = lib[0]
    s = create_quantile_tof_sampler(plib_path=path, device="cpu", siren=SimpleNamespace(_cq=2), verbose=False)
    assert s._cq == 2
    with pytest.raises(ValueError, match="different u-grids"):
        create_quantile_tof_sampler(plib_path=path, device="cpu", siren=SimpleNamespace(_cq=2),
                                    combine_every_quantile=1, verbose=False)


def test_sites_env_override_and_fallback(monkeypatch):
    monkeypatch.setenv("GOOP_SITE", "s3df")
    monkeypatch.setenv("GOOP_Q3_CKPT_DIR", "/my/run")
    assert sites.paths()["q3_ckpt_dir"] == "/my/run"
    assert sites.paths("nersc")["q3_ckpt_dir"] == "/my/run"
    assert sites.get("quantile_plib").startswith("/sdf/")
    assert sites.get("no_such_key", "fb") == "fb"
    monkeypatch.setenv("GOOP_SITE", "mars")
    with pytest.raises(ValueError):
        sites.paths()
    assert sites.get("quantile_plib", "fb") == "fb"     # unknown site never breaks an import
    with pytest.raises(ValueError):
        sites.set_site("mars")


def test_latest_ckpt(tmp_path):
    for name in ("iteration-1-epoch-900.ckpt", "iteration-2-epoch-1000.ckpt", "other.ckpt"):
        (tmp_path / name).touch()
    assert _latest_ckpt(str(tmp_path)).endswith("epoch-1000.ckpt")     # numeric, not lexical
    f = str(tmp_path / "other.ckpt")
    assert _latest_ckpt(f) == f
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        _latest_ckpt(str(tmp_path / "empty"))
    with pytest.raises(ValueError):
        _latest_ckpt(None)
