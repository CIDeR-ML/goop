"""Compile a .cu file with nvcc into a shared library, once per content, options and GPU architecture, and load it with ctypes."""
import ctypes
import hashlib
import os
import pathlib
import subprocess

import torch

HERE = pathlib.Path(__file__).parent
CACHE = pathlib.Path(os.environ.get("GOOP_CUDA_BUILD", HERE.parent / "build"))


def load(source, defines=(), flags=(), include=()):
    """`source`: a .cu file with extern "C" functions. Every header next to it counts as part of it."""
    source = pathlib.Path(source).resolve()
    major, minor = torch.cuda.get_device_capability()
    command = ["nvcc", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-arch=sm_{major}{minor}", *flags, *(f"-I{p}" for p in (source.parent, *include)),
               *(f"-D{d}" for d in defines)]
    text = b"".join(p.read_bytes() for p in sorted({source, *source.parent.glob("*.h"), *(h for p in include for h in pathlib.Path(p).glob("*.h"))}))
    out = CACHE / f"{source.stem}-{hashlib.sha1(text + ' '.join(command).encode()).hexdigest()[:16]}.so"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(f".{os.uname().nodename}.{os.getpid()}")  # several jobs may build it at once
        done = subprocess.run([*command, str(source), "-o", str(part)], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"nvcc failed on {source}:\n{done.stderr}")
        os.replace(part, out)
    return ctypes.CDLL(str(out))


def ptr(tensor):
    """The address of a contiguous tensor for a ctypes call. The caller keeps the tensor alive until the kernel is done."""
    assert tensor.is_contiguous()
    return ctypes.c_void_p(tensor.data_ptr())
