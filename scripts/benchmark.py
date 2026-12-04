"""Benchmark the public Gaia XP DataFrame APIs on matched inputs and outputs.

Install the development dependencies, then run from the repository root:
    python scripts/benchmark.py 1024 cpu --threads 2
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="?", type=int, default=1000)
    parser.add_argument("device", nargs="?", default="cpu")
    parser.add_argument("--release", choices=("dr3", "dr4"), default="dr3")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.sources, args.threads, args.warmup, args.repeats) < 1:
        parser.error("sources, threads, warmup and repeats must be positive")

    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[variable] = str(args.threads)

    import gaiaxpy
    import numpy as np
    import pandas as pd
    import torch

    import torchgaiaxp

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from conftest import frame, make_batch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type == "mps" and dtype == torch.float64:
        parser.error("use --dtype float32 for MPS")

    data = frame(make_batch(args.sources, realistic=False))
    if args.release == "dr4":
        n_bp = 51
        data["bp_n_parameters"] = n_bp
        data["bp_n_relevant_bases"] = data["bp_n_relevant_bases"].clip(upper=n_bp)
        for column, width in (
            ("bp_coefficients", n_bp),
            ("bp_coefficient_errors", n_bp),
            ("bp_coefficient_correlations", n_bp * (n_bp - 1) // 2),
        ):
            data[column] = [values[:width] for values in data[column]]
        data = data.drop(columns=["bp_basis_function_id", "rp_basis_function_id"])
    solution_ids = {"dr3": 4545469030156206080, "dr4": 4545785689505005568}
    data["solution_id"] = solution_ids[args.release]
    common = {"release": args.release, "save_file": False, "disable_info": True}
    torch_options = {**common, "device": device, "dtype": dtype}
    system = f"{args.release.upper()}_SDSS_Std"
    correlation_options = {"with_correlation": True}
    cases = (
        ("calibrate", gaiaxpy.calibrate, torchgaiaxp.calibrate, {}),
        ("convert", gaiaxpy.convert, torchgaiaxp.convert, {}),
        (
            "calibrate + correlations (64 samples)",
            gaiaxpy.calibrate,
            torchgaiaxp.calibrate,
            {**correlation_options, "sampling": np.linspace(336, 1020, 64)},
        ),
        (
            "convert + correlations (64 samples)",
            gaiaxpy.convert,
            torchgaiaxp.convert,
            {**correlation_options, "sampling": np.linspace(0, 60, 64)},
        ),
        (f"generate {system}", gaiaxpy.generate, torchgaiaxp.generate, {}),
    )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    print(
        f"GaiaXPy {gaiaxpy.__version__} (CPU float64) | PyTorch {torch.__version__} "
        f"({device} {args.dtype}) | NumPy {np.__version__} | pandas {pd.__version__}\n"
        f"{platform.system()} {platform.machine()} | {args.sources:,} {args.release.upper()} sources | "
        f"{args.threads} threads | {args.warmup} warmups | {args.repeats} measured runs",
        flush=True,
    )
    for name, upstream, local, options in cases:
        gaia_options = {**common, **options}
        local_options = {**torch_options, **options}
        if upstream is gaiaxpy.generate:
            gaia_options["photometric_system"] = getattr(gaiaxpy.PhotometricSystem, system)
            local_options["photometric_system"] = system
        runners = ((upstream, gaia_options), (local, local_options))
        timings = ([], [])
        for iteration in range(args.warmup + args.repeats):
            # Alternate engine order to reduce the impact of drift.
            for index in (0, 1) if iteration % 2 == 0 else (1, 0):
                run, kwargs = runners[index]
                start = perf_counter()
                result = run(data, **kwargs)
                if index == 1:
                    sync()
                elapsed = (perf_counter() - start) * 1000
                if iteration >= args.warmup:
                    timings[index].append(elapsed)
                else:
                    output = result[0] if isinstance(result, tuple) else result
                    count = 2 * args.sources if upstream is gaiaxpy.convert else args.sources
                    if len(output) != count:
                        raise RuntimeError(f"{name} returned {len(output)} rows, expected {count}")
                    del output
                del result
        upstream_ms, local_ms = map(median, timings)
        measurements = (
            f"{engine} {median(values):.2f} [{min(values):.2f}–{max(values):.2f}] ms"
            for engine, values in zip(("GaiaXPy", "torchgaiaxp"), timings)
        )
        print(f"{name}: {' | '.join(measurements)} | {upstream_ms / local_ms:.2f}×", flush=True)


if __name__ == "__main__":
    main()
