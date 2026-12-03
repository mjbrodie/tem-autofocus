"""
compare_hardware.py

Run this on EACH machine (laptop, desktop) inside the activated environment, then compare the
two reports. It measures, separately, the things that decide whether a GPU beats a CPU for the
abTEM simulation:

  1. System facts: CPU model and core count, RAM, GPU model/memory/clocks/power, library versions.
  2. Memory bandwidth (copying a large array): the FFTs in multislice are limited by this.
  3. Raw arithmetic speed (matrix multiply, GFLOPS): CPU vs GPU.
  4. FFT speed at the size used by the real simulation (about 261 x 261), small and large batches.
  5. A small version of the REAL workload (your SrTiO3 scan with the project's own code), CPU vs GPU.

Usage (about 2-4 minutes; close other programs, laptop plugged in):

    python compare_hardware.py
    python compare_hardware.py --skip-abtem          # sections 1-4 only (about 30 s)

It prints a report and saves it as hardware_report_<computer name>.json. Paste the printed
report from each machine into the chat.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def sh(cmd, timeout=20):
    """Run a command, return its stdout or None if it failed."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def best_of(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def section(title):
    print(f"\n=== {title} ===")


def safe(name, fn, report):
    """Run one section; a failure is recorded and printed, never fatal."""
    try:
        report[name] = fn()
    except Exception as e:                                  # noqa: BLE001
        report[name] = {"error": repr(e)[:300]}
        print(f"  {name} failed: {repr(e)[:300]}")


# ----------------------------------------------------------------------
# 1. system facts
# ----------------------------------------------------------------------

def system_info():
    info = {"computer": socket.gethostname(), "os": platform.platform(), "python": sys.version.split()[0]}

    cpu = None
    if platform.system() == "Windows":
        out = sh(["wmic", "cpu", "get", "name"]) or sh(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if out:
            cpu = " ".join(l.strip() for l in out.splitlines() if l.strip() and l.strip().lower() != "name")
    elif platform.system() == "Linux":
        try:
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        except Exception:
            pass
    info["cpu"] = cpu or platform.processor()
    info["logical_cores"] = os.cpu_count()
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        freq = psutil.cpu_freq()
        if freq:
            info["cpu_max_mhz"] = round(freq.max or freq.current)
    except Exception:
        out = sh(["wmic", "computersystem", "get", "totalphysicalmemory"])
        if out:
            digits = [l.strip() for l in out.splitlines() if l.strip().isdigit()]
            if digits:
                info["ram_gb"] = round(int(digits[0]) / 1e9, 1)

    q = "name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max"
    out = sh(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"]) or sh(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    info["gpu"] = out
    header = sh(["nvidia-smi"])
    if header:
        info["nvidia_smi_cuda"] = next((" ".join(l.split()) for l in header.splitlines() if "CUDA Version" in l), None)

    libs = {}
    for name in ("numpy", "scipy", "abtem", "cupy", "torch", "ase", "dask", "pyfftw"):
        try:
            mod = __import__(name)
            libs[name] = getattr(mod, "__version__", "?")
        except Exception:
            libs[name] = None
    info["libraries"] = libs
    try:
        import abtem
        cfg = abtem.config.config
        info["abtem_config"] = {k: cfg.get(k) for k in ("device", "fft", "precision", "dask", "mkl", "fftw", "cupy")}
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------
# 2-4. micro-benchmarks
# ----------------------------------------------------------------------

def gpu_module():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception:
        return None


def bench_bandwidth(cp):
    n = 32 * 1024 * 1024                                   # 128 MB of float32
    a = np.ones(n, np.float32)
    b = np.empty_like(a)
    t = best_of(lambda: np.copyto(b, a), 5)
    res = {"cpu_gb_per_s": round(2 * a.nbytes / t / 1e9, 1)}
    if cp is not None:
        ga = cp.ones(n, cp.float32)
        gb = cp.empty_like(ga)
        def run():
            cp.copyto(gb, ga)
            cp.cuda.Stream.null.synchronize()
        run()
        t = best_of(run, 10)
        res["gpu_gb_per_s"] = round(2 * ga.nbytes / t / 1e9, 1)
    return res


def bench_matmul(cp):
    n = 2048
    flops = 2 * n ** 3
    a = np.random.rand(n, n).astype(np.float32)
    b = np.random.rand(n, n).astype(np.float32)
    a @ b
    t = best_of(lambda: a @ b, 3)
    res = {"cpu_gflops": round(flops / t / 1e9)}
    if cp is not None:
        ga, gb = cp.asarray(a), cp.asarray(b)
        def run():
            ga @ gb
            cp.cuda.Stream.null.synchronize()
        run()
        t = best_of(run, 5)
        res["gpu_gflops"] = round(flops / t / 1e9)
    return res


def bench_fft(cp):
    import scipy.fft
    size = 261                                              # grid size of the real simulation
    flops_each = 5 * size * size * np.log2(size * size)
    res = {}
    for batch in (20, 200):
        x = (np.random.rand(batch, size, size) + 1j * np.random.rand(batch, size, size)).astype(np.complex64)
        scipy.fft.fft2(x, workers=-1)
        t = best_of(lambda: scipy.fft.fft2(x, workers=-1), 3)
        row = {"cpu_ms_per_fft": round(1000 * t / batch, 3), "cpu_gflops": round(batch * flops_each / t / 1e9, 1)}
        if cp is not None:
            gx = cp.asarray(x)
            def run():
                cp.fft.fft2(gx)
                cp.cuda.Stream.null.synchronize()
            run()
            t = best_of(run, 5)
            row["gpu_ms_per_fft"] = round(1000 * t / batch, 3)
            row["gpu_gflops"] = round(batch * flops_each / t / 1e9, 1)
        res[f"batch_{batch}_of_{size}x{size}"] = row
    return res


# ----------------------------------------------------------------------
# 5. a small version of the real workload
# ----------------------------------------------------------------------

def bench_abtem(n_focus):
    import abtem
    from abtem_haadf_save import SimConfig, build_structure, make_potential, simulate_haadf_series
    from generate_dataset import _srtio3

    abtem.config.set({"diagnostics.progress_bar": False})
    defoci = np.linspace(-6, 6, n_focus)                    # nm
    res = {"workload": f"SrTiO3 4x4x5 cells, sampling 0.06, 1 phonon config, {n_focus} focus values"}

    def one(device):
        abtem.config.set({"device": device})
        cfg = SimConfig(sampling=0.06, num_configs=1, repetitions=(4, 4, 5), sigma=0.08, use_frozen_phonons=True)
        t = time.perf_counter()
        potential = make_potential(build_structure(cfg, unit_cell=_srtio3()), cfg)
        raw = simulate_haadf_series(potential, defoci, cfg)
        _ = np.asarray(raw.array)
        return time.perf_counter() - t

    try:
        res["cpu_s_first"] = round(one("cpu"), 1)
        res["cpu_s_second"] = round(one("cpu"), 1)
        if gpu_module() is not None:
            res["gpu_s_first"] = round(one("gpu"), 1)
            res["gpu_s_second"] = round(one("gpu"), 1)
    finally:
        abtem.config.set({"device": "cpu"})
    return res


# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-abtem", action="store_true", help="skip the small real-workload test")
    p.add_argument("--focus-values", type=int, default=3, help="focus values in the abTEM test (default 3)")
    args = p.parse_args()

    report = {}
    section("1. System")
    safe("system", system_info, report)
    for k, v in report["system"].items():
        print(f"  {k}: {v}")

    cp = gpu_module()
    if cp is None:
        print("\n(no usable CuPy/GPU found: GPU timings will be skipped)")

    for key, title, fn in (("bandwidth", "2. Memory bandwidth (GB/s, higher is faster)", lambda: bench_bandwidth(cp)),
                           ("matmul", "3. Raw arithmetic: float32 matrix multiply (GFLOPS)", lambda: bench_matmul(cp)),
                           ("fft", "4. FFT at the real simulation's size (ms per transform, lower is faster)", lambda: bench_fft(cp))):
        section(title)
        safe(key, fn, report)
        print(json.dumps(report[key], indent=2))

    if not args.skip_abtem:
        section("5. Small real workload with the project's own code (seconds, lower is faster)")
        print("  (the GPU 'first' run includes start-up cost; 'second' is the steady state)")
        safe("abtem_workload", lambda: bench_abtem(args.focus_values), report)
        print(json.dumps(report["abtem_workload"], indent=2))

    out = f"hardware_report_{socket.gethostname()}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved {out}. Paste the report above (from both machines) into the chat.")


if __name__ == "__main__":
    main()
