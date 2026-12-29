"""goop_cuda's tests, scripts of tests/cuda, each in a process of its own. They need a GPU with 11 GB, nvcc and g++. Each script's first lines say what it can do beyond this."""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent / "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc") or not shutil.which("g++"), reason="needs a GPU, nvcc and g++")
SCENES = "wire,pixel,blobs,wires,mirrors,tank,odds,windows,random0-3"  # and, with TriChroma's sources, the two that need its PMT profiles
CALLS = ["test_optics.py", "test_noise.py gpu", "test_files.py", "test_waveform.py", "test_light.py laws", "test_simulator.py edges", "test_simulator.py goop wire 0 20", "test_physical.py wire", "test_physical.py pixel", "test_quenching.py wire",
         "test_run.py", f"exact_transport.py --photons 3e5 --events 1 --scene {SCENES}" + ",water,scintillator" * ("TRICHROMA" in os.environ)]


@pytest.mark.parametrize("call", CALLS, ids=lambda call: " ".join(call.split()[:2]))
def test(call):
    script, *arguments = call.split()
    done = subprocess.run([sys.executable, HERE / script, *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert done.returncode == 0, done.stdout[-5000:]
