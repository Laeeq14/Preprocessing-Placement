#!/usr/bin/env python3
"""
run_phase_b_matrix.py
---------------------
Runs Phase B sweeps across multiple images and CPU quotas (e.g. 0.1 and 0.2 cores)
using `docker update --cpus=<quota> source`, restoring the original quota on exit.

Usage
-----
  py scripts/run_phase_b_matrix.py --cpus 0.1 0.2 --n 20
  py scripts/run_phase_b_matrix.py --images data/phase_b/*.jpg --cpus 0.1 --n 20 --preset localized
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SWEEP_SCRIPT = REPO_ROOT / "scripts" / "phase_b_sweep.py"


def set_source_cpus(cpus: float) -> str:
    res = subprocess.run(
        ["docker", "update", f"--cpus={cpus}", "source"],
        capture_output=True, text=True, timeout=15,
    )
    if res.returncode != 0:
        raise RuntimeError(f"docker update --cpus={cpus} failed: {res.stderr.strip()}")
    q = subprocess.run(
        ["docker", "exec", "source", "cat", "/sys/fs/cgroup/cpu.max"],
        capture_output=True, text=True, timeout=5,
    )
    return q.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-image, multi-CPU-quota Phase B runner")
    parser.add_argument("--images", nargs="+", default=["data/phase_b/*.jpg"],
                        help="Image paths or globs (default: data/phase_b/*.jpg)")
    parser.add_argument("--cpus", nargs="+", type=float, default=[0.1, 0.2],
                        help="CPU quotas to sweep (default: 0.1 0.2)")
    parser.add_argument("--n", type=int, default=20, help="Trials per (bw, mode)")
    parser.add_argument("--bandwidths", nargs="+", type=int,
                        help="Optional explicit bandwidths in Kbps (overrides preset)")
    parser.add_argument("--out", default="results/phase_b_matrix.csv")
    parser.add_argument("--append", action="store_true", help="Append to existing --out file")
    args = parser.parse_args()

    out_path = REPO_ROOT / args.out
    if out_path.exists() and not args.append:
        out_path.unlink()

    try:
        for cpu in args.cpus:
            quota = set_source_cpus(cpu)
            preset = "localized" if cpu <= 0.15 else "high_quota"
            print(f"\n>>> Running matrix slice: cpus={cpu} (cpu.max={quota}), preset={preset}, n={args.n}")
            cmd = [
                sys.executable,
                str(SWEEP_SCRIPT),
                "--images", *args.images,
                "--n", str(args.n),
                "--out", str(out_path),
                "--append",
            ]
            if args.bandwidths:
                cmd.extend(["--bandwidths", *[str(b) for b in args.bandwidths]])
            else:
                cmd.extend(["--preset", preset])
            res = subprocess.run(cmd, cwd=REPO_ROOT)
            if res.returncode != 0:
                sys.exit(res.returncode)
    finally:
        try:
            set_source_cpus(0.1)
            print("\nRestored source container to --cpus=0.1")
        except Exception as exc:
            print(f"\nWARN: Could not restore source container --cpus=0.1: {exc}")


if __name__ == "__main__":
    main()

