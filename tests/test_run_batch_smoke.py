"""Smoke test for ``production/run_batch.py``.

Catches the kind of merge artifacts that pytest-without-this-file lets through:
  * undefined-name bugs in print format strings (``t_vox``, ``n_after``, ...)
  * missing imports (``create_siren_tof_sampler``)
  * stale references to removed kwargs (``do_voxelize``)

Two layers:
  1. ``test_imports``: load ``production/run_batch.py`` as a module — checks
     all imports resolve and module-level code is well-formed. Catches
     missing-import / NameError bugs without any GPU.
  2. ``test_main_subprocess``: run ``run_batch.main()`` as a subprocess on the
     real ``out.h5`` fixture if it exists. Catches print-format-string bugs
     and any other runtime issues that only surface on a real event loop.
     Skipped automatically when the fixture or a GPU isn't available.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_BATCH = REPO_ROOT / "production" / "run_batch.py"
DEFAULT_FIXTURE_H5 = "/sdf/home/y/youngsam/sw/dune/sirentv/data/out.h5"


@pytest.fixture
def out_h5_path():
    """Resolves the real out.h5 fixture; skips the test if not on this cluster."""
    p = os.environ.get("GOOP_TEST_OUT_H5", DEFAULT_FIXTURE_H5)
    if not Path(p).exists():
        pytest.skip(f"out.h5 fixture not found at {p}")
    return p


def test_imports():
    """``run_batch.py`` should load as a module without exceptions.

    Catches:
      * missing imports (``create_siren_tof_sampler`` was the latest one),
      * stale kwargs in argparse / function bodies that no longer exist
        upstream (``do_voxelize`` / ``cfg.voxel_size_mm``),
      * syntax breakage from merge artifacts.
    """
    spec = importlib.util.spec_from_file_location("run_batch_smoke_mod", str(RUN_BATCH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Module-level code lives inside `def main():`, so loading it doesn't
    # parse argv or hit GPU. We just need to know it imports cleanly.
    spec.loader.exec_module(module)
    # Spot-checks: helpers production callers depend on must be present.
    assert hasattr(module, "open_source")
    assert hasattr(module, "voxelize_labeled")
    assert hasattr(module, "main")
    # Distribution sentinels imported by the script must resolve.
    assert hasattr(module, "Poisson")
    assert hasattr(module, "Uniform")
    assert hasattr(module, "HalfNormal")


def test_run_config_yaml_defaults(tmp_path):
    """YAML run configs should populate argparse defaults and remain overrideable."""
    spec = importlib.util.spec_from_file_location("run_batch_smoke_mod", str(RUN_BATCH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run_config = tmp_path / "run.yml"
    run_config.write_text(
        "\n".join([
            "data: /tmp/input.h5",
            "detector_config: jaxtpc/config/cubic_wireplane_config.yaml",
            "dataset: yaml_dataset",
            "outdir: /tmp/out",
            "start_event: 20",
            "events: null",
            "events_per_file: 7",
            "file_index_offset: 3",
            "skip_existing: true",
            "digitize: false",
            "dark_noise: true",
            "align: true",
            "plib_path: /tmp/plib.h5",
            "voxel_dx: 10.0",
        ]),
        encoding="utf-8",
    )

    args = module.parse_args([
        "--run-config", str(run_config),
        "--start-event", "8",
        "--events", "3",
        "--file-index-offset", "9",
        "--no-skip-existing",
        "--digitize",
        "--no-dark-noise",
        "--no-align",
    ])

    assert args.run_config == str(run_config)
    assert args.data == "/tmp/input.h5"
    assert args.config == "jaxtpc/config/cubic_wireplane_config.yaml"
    assert args.dataset == "yaml_dataset"
    assert args.start_event == 8
    assert args.events == 3
    assert args.events_per_file == 7
    assert args.file_index_offset == 9
    assert args.skip_existing is False
    assert args.no_digitize is False
    assert args.dark_noise is False
    assert args.align is False
    assert args.pca_lut_path == "/tmp/plib.h5"
    assert args.voxel_dx == 10.0


def test_sampler_chroma_replaces_yaml_lut(tmp_path):
    """``--sampler chroma`` drops the YAML's photon-library keys and takes the seeded chroma defaults."""
    spec = importlib.util.spec_from_file_location("run_batch_smoke_mod", str(RUN_BATCH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run_config = tmp_path / "run.yml"
    run_config.write_text("sampler:\n  type: lut\n  plib_path: /tmp/plib.h5\n  lazy: true\n", encoding="utf-8")

    args = module.parse_args(["--run-config", str(run_config), "--sampler", "chroma", "--pmt-qe", "0.2"])
    assert args.resolved_config["sampler"] == {
        "type": "chroma",
        "detector_config": "detector_config_reflect_reflect3wires",
        "wavelength": 450.0,
        "pmt_qe": 0.2,
        "seed": 0,
        "photons_per_batch": 50_000_000,
        "max_steps": 1000,
        "device": "cuda:0",
    }


@pytest.mark.skipif(
    shutil.which("python") is None,
    reason="No python available for subprocess smoke",
)
@pytest.mark.parametrize("sampler, min_free_mb", [("lut", 28_000), ("chroma", 9_000)])
def test_main_subprocess_one_event(out_h5_path, tmp_path, sampler, min_free_mb):
    """End-to-end production smoke: 1 event per sampler, --voxel-dx 10, interaction labels.

    This is the only test that catches print-format-string bugs (``t_vox``,
    ``n_after``) and other run-time issues introduced by merges. Skipped
    when out.h5 isn't available (so the suite still passes off-cluster).
    """
    import torch
    if not torch.cuda.is_available():
        pytest.skip("smoke test needs a GPU")
    free_mb = (torch.cuda.mem_get_info()[0] // (1024 * 1024)
               if hasattr(torch.cuda, "mem_get_info") else 0)
    if free_mb < min_free_mb:
        pytest.skip(f"need ~{min_free_mb // 1000} GB free GPU for {sampler}; have {free_mb} MB")

    out = tmp_path / "out"
    out.mkdir()

    cmd = [
        sys.executable, str(RUN_BATCH),
        "--data", out_h5_path,
        "--config", str(REPO_ROOT / "jaxtpc" / "config" / "cubic_wireplane_config.yaml"),
        "--dataset", "smoke",
        "--outdir", str(out),
        "--events", "1",
        "--events-per-file", "1",
        "--workers", "0",
        "--label-key", "interaction",
        "--sampler", sampler,
        "--voxel-dx", "10",
    ]
    if sampler == "chroma":
        # smaller TriChroma batches than the default 50M, so the event fits on 11 GB GPUs
        run_config = tmp_path / "run.yml"
        run_config.write_text("sampler:\n  type: chroma\n  photons_per_batch: 5000000\n", encoding="utf-8")
        cmd += ["--run-config", str(run_config)]
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, (
        f"run_batch.main() failed:\n"
        f"--- stdout (tail) ---\n{res.stdout[-2000:]}\n"
        f"--- stderr (tail) ---\n{res.stderr[-2000:]}"
    )
    # Output file should exist and be non-empty.
    opticals = list((out / "sensor_optical").glob("*.h5"))
    assert len(opticals) == 1, f"expected one optical file, got {opticals}"
    assert opticals[0].stat().st_size > 0
    import h5py
    with h5py.File(opticals[0], "r") as f:
        assert f["config"].attrs["sampler_type"] == sampler
        labels = [k for k in f["event_000"] if k.startswith("label_")]
        assert labels and all("adc" in f["event_000"][k] for k in labels)  # one ADC waveform per label
    # Print sanity: the per-event timing row must include the t_vox column.
    assert "t_vox" in res.stdout
    assert "Average:" in res.stdout


def test_format3_source(tmp_path):
    """Format 3, recognized by content: steps from the edep-sim step file, photons from
    step_deposit's row deltas, interactions through mctruth (track -> ancestor primary
    -> interaction), and the dprod ids of each event."""
    import h5py
    import numpy as np
    from production.inputs import open_source

    step, mctruth, deposit = tmp_path / "e_step.h5", tmp_path / "e_mctruth.h5", tmp_path / "deposit.h5"
    with h5py.File(step, "w") as f:
        f.create_group("schema").attrs["role"] = "step"
        g = f.create_group("entry_000000")
        g.attrs.update(job_id=3, job_event=0, event_id=600)
        g["positions"] = np.arange(12, dtype=np.float32).reshape(4, 3)
        g["t"] = np.array([10, 20, 30, 40], dtype=np.float32)
        g["de"] = np.ones(4, dtype=np.float32)
        g["track_id"] = np.array([0, 1, 2, 2], dtype=np.int32)  # rows of the particle table
    with h5py.File(mctruth, "w") as f:
        g = f.create_group("entry_000000")
        g["particle"] = np.array([(0, 0), (1, 1), (2, 1)], dtype=[("track_id", "i4"), ("ancestor_track_id", "i4")])
        g["primary"] = np.array([(0, 7), (1, 9)], dtype=[("track_id", "i4"), ("interaction_id", "i4")])
    with h5py.File(deposit, "w") as f:
        f.create_group("config").attrs.update(role="step_deposit", n_volumes=2)
        e = f.create_group("entry_000005")
        e.attrs["event_id"] = 600
        e.create_group("volume_0")  # no deposits
        v = e.create_group("volume_1")
        v["step_index"] = np.array([1, 2], dtype=np.uint32)  # rows 1 and 3
        v["photons"] = np.array([2.5, 4.0], dtype=np.float32)

    src = open_source([str(deposit), str(step)], "interaction")
    assert src.n_events == 1 and src.n_volumes == 2 and src.path == str(step)
    assert src.event_table.tolist() == [(3, 0, 600)]
    pos, nph, tns, lbl, pdg, de, n = src.light(src.load(0))
    np.testing.assert_array_equal(pos, [[3, 4, 5], [9, 10, 11]])
    np.testing.assert_array_equal(nph, [3, 4])
    np.testing.assert_array_equal(tns, [20, 40])
    np.testing.assert_array_equal(lbl, [9, 9])
    assert pdg is None and n == 2
    np.testing.assert_array_equal(open_source([str(step), str(deposit)], "volume").load(0)[3], [1, 1])
    np.testing.assert_array_equal(open_source([str(step), str(deposit)], "track").load(0)[3], [1, 2])


def _format3_files(tmp_path, deposit_events, skipped=(), empty=()):
    """A format-3 step + mctruth pair with events 600, 601, 602 (job 3), and a
    step_deposit file holding `deposit_events` (`empty` ones without deposits) and
    listing `skipped` in its skipped/ table, as JAXTPC writes them."""
    import h5py
    import numpy as np

    step, mctruth, deposit = tmp_path / "e_step.h5", tmp_path / "e_mctruth.h5", tmp_path / "deposit.h5"
    with h5py.File(step, "w") as f, h5py.File(mctruth, "w") as m:
        f.create_group("schema").attrs["role"] = "step"
        for k in range(3):
            g = f.create_group(f"entry_{k:06d}")
            g.attrs.update(job_id=3, job_event=k, event_id=600 + k)
            g["positions"] = np.arange(6, dtype=np.float32).reshape(2, 3)
            g["t"] = np.array([10, 20], dtype=np.float32)
            g["de"] = np.ones(2, dtype=np.float32)
            g["track_id"] = np.array([0, 0], dtype=np.int32)
            g = m.create_group(f"entry_{k:06d}")
            g["particle"] = np.array([(0, 0)], dtype=[("track_id", "i4"), ("ancestor_track_id", "i4")])
            g["primary"] = np.array([(0, 7)], dtype=[("track_id", "i4"), ("interaction_id", "i4")])
    s = h5py.string_dtype()
    with h5py.File(deposit, "w") as f:
        f.create_group("config").attrs.update(role="step_deposit", n_volumes=1)
        for n, eid in enumerate(deposit_events):
            e = f.create_group(f"entry_{n:06d}")
            e.attrs["event_id"] = eid
            v = e.create_group("volume_0")
            if eid not in empty:
                v["step_index"] = np.array([0, 1], dtype=np.uint32)
                v["photons"] = np.array([2.0, 3.0], dtype=np.float32)
        g = f.create_group("skipped")
        g["job_id"] = np.array([3] * len(skipped), dtype=np.int64)
        g["job_event"] = np.array([e - 600 for e in skipped], dtype=np.int64)
        g["event_id"] = np.array(list(skipped), dtype=np.int64)
        g["entry"] = np.array([-1] * len(skipped), dtype=np.int64)
        g.create_dataset("reason", data=["capacity_overflow"] * len(skipped), dtype=s)
        g.create_dataset("detail", data=["total_pad"] * len(skipped), dtype=s)
    return step, deposit


def test_format3_source_skips(tmp_path):
    """An event JAXTPC skipped (no step_deposit entry, listed in its skipped/) and an
    entry without deposits are not simulated; an event missing with no skip record
    is an error (wrong file pair), not a silent skip."""
    import pytest
    from production.inputs import NO_DEPOSITS, open_source

    step, deposit = _format3_files(tmp_path, [600, 602], skipped=[601], empty=[602])
    src = open_source([str(step), str(deposit)], "interaction")
    assert src.n_events == 3
    assert src.skips == {1: ("upstream", "capacity_overflow", "total_pad"),
                         2: ("own", NO_DEPOSITS, "step_deposit entry entry_000001 has no deposits")}
    assert src.load(0)[3].tolist() == [7, 7]

    step, deposit = _format3_files(tmp_path, [600, 602])  # 601 missing, not in skipped/
    with pytest.raises(ValueError, match="does not list it in skipped/"):
        open_source([str(step), str(deposit)], "interaction")

    step, deposit = _format3_files(tmp_path, [600, 601, 602])
    assert open_source([str(step), str(deposit)], "interaction").skips == {}


def test_skip_records(tmp_path):
    """run_batch's records of the events not simulated, in the layouts dprod reads:
    skipped/ (equal-length job_id, job_event, reason, detail) for GOOP's own skips,
    issues/ (pysupera's event, code, message, codes/code|name) for JAXTPC's."""
    import h5py
    import numpy as np
    from production.inputs import NO_DEPOSITS, open_source

    spec = importlib.util.spec_from_file_location("run_batch_skip_mod", str(RUN_BATCH))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    step, deposit = _format3_files(tmp_path, [600, 602], skipped=[601], empty=[602])
    src = open_source([str(step), str(deposit)], "interaction")
    out = tmp_path / "optical.h5"
    with h5py.File(out, "w") as f:
        rb.write_skip_records(f, src, range(3))
    dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
    with h5py.File(out, "r") as f:
        g = f["skipped"]
        assert g["job_id"][()].tolist() == [3] and g["job_event"][()].tolist() == [2]
        assert g["event_id"][()].tolist() == [602] and dec(g["reason"][()]) == [NO_DEPOSITS]
        assert len(g["detail"]) == 1
        g = f["issues"]
        assert g["event"][()].tolist() == [1] and g["code"][()].tolist() == [rb.NO_JAXTPC_ENTRY]
        assert "event_id 601" in dec(g["message"][()])[0]
        assert dec(g["codes/name"][()]) == ["NO_JAXTPC_ENTRY"] and g["codes/code"][()].tolist() == [5]

    # nothing skipped: an empty skipped/ table ("none"), no issues/ group
    step, deposit = _format3_files(tmp_path, [600, 601, 602])
    src = open_source([str(step), str(deposit)], "interaction")
    with h5py.File(out, "w") as f:
        rb.write_skip_records(f, src, range(3))
    with h5py.File(out, "r") as f:
        assert len(f["skipped/job_id"]) == 0 and len(f["skipped/reason"]) == 0 and "issues" not in f
