"""
check_gpu.py

Run this ONCE on a new machine, inside the activated environment, to find out whether
the GPU stack works before you start a long job:

    conda activate tem-autofocus
    python check_gpu.py

It checks, in order: the NVIDIA driver, PyTorch (is it a CUDA build, can it see the GPU),
CuPy, and a small abTEM multislice on CPU vs GPU. Every check prints what it found and,
if something is wrong, the most likely fix. Nothing here changes your system.
"""

from __future__ import annotations

import platform
import subprocess
import sys
import time


def section(title):
    print(f"\n=== {title} ===")


section("Python / OS")
print(sys.version.split()[0], "|", platform.platform())

section("NVIDIA driver")
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30)
    if out.returncode == 0 and out.stdout.strip():
        print("GPU(s):", out.stdout.strip())
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        line = next((l for l in full.splitlines() if "CUDA Version" in l), "")
        print("nvidia-smi header:", " ".join(line.split()))
        print("-> 'CUDA Version' is the newest CUDA this driver supports. The environment's cuda-version "
              "pin (12.1 in environment.yml) must not be higher than that.")
    else:
        print("nvidia-smi ran but reported no GPU:", (out.stderr or out.stdout).strip())
except FileNotFoundError:
    print("nvidia-smi not found: no NVIDIA driver on this machine (or it is not on PATH). "
          "This stack (PyTorch CUDA, CuPy, abTEM GPU) needs an NVIDIA GPU.")
except Exception as e:                                   # pragma: no cover
    print("could not run nvidia-smi:", e)

section("PyTorch")
try:
    import torch
    print("torch", torch.__version__, "| built with CUDA:", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
    if torch.version.cuda is None:
        print("PROBLEM: this is a CPU-only PyTorch build. Training would silently run on the CPU.\n"
              "  Fix: conda install \"pytorch=*=cuda*\" -c conda-forge   (then re-run this script)")
    elif not torch.cuda.is_available():
        print("PROBLEM: PyTorch has CUDA support but cannot see a GPU: driver missing/too old for this CUDA "
              "version, or no GPU attached.")
    else:
        print("device:", torch.cuda.get_device_name(0))
        a = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize(); t = time.time()
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
        print(f"10 matrix multiplies (4096x4096) on the GPU: {time.time() - t:.2f} s   -> OK")
except Exception as e:
    print("PyTorch problem:", repr(e))

section("CuPy")
try:
    import cupy
    n = cupy.cuda.runtime.getDeviceCount()
    print("cupy", cupy.__version__, "| devices:", n)
    if n:
        x = cupy.random.rand(2048, 2048, dtype=cupy.float32)
        cupy.fft.fft2(x); cupy.cuda.Stream.null.synchronize()
        print("GPU FFT ran                                   -> OK")
except ImportError:
    print("cupy is not installed (abTEM would then run on the CPU only).")
except Exception as e:
    print("CuPy cannot use the GPU:", repr(e)[:300])
    print("  Usually: the driver is too old for the CUDA version CuPy was built against, or no GPU is attached.")

section("abTEM multislice, CPU vs GPU")
try:
    import abtem
    import ase.build
    abtem.config.set({"diagnostics.progress_bar": False})
    atoms = ase.build.bulk("Au", "fcc", a=4.078, cubic=True) * (4, 4, 10)

    def run(device):
        abtem.config.set({"device": device})
        t = time.time()
        abtem.PlaneWave(energy=80e3, sampling=0.05).multislice(abtem.Potential(atoms, sampling=0.05, slice_thickness=2)).compute()
        return time.time() - t

    cpu = run("cpu")
    print(f"CPU: {cpu:.1f} s")
    try:
        run("gpu")                                       # first GPU call includes start-up cost
        gpu = run("gpu")
        print(f"GPU: {gpu:.1f} s  (~{cpu / gpu:.0f}x faster)   -> OK, use:  python generate_dataset.py ... --device gpu")
    except Exception as e:
        print("abTEM could not use the GPU:", repr(e)[:300])
    finally:
        abtem.config.set({"device": "cpu"})
except Exception as e:
    print("abTEM problem:", repr(e)[:300])

print("\nDone. Anything marked PROBLEM or 'cannot' above needs fixing before a long run.")
