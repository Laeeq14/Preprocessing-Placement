#!/usr/bin/env python3
"""
characterize_phase_b_dataset.py
-------------------------------
Runs isolated timing across all images in data/phase_b/ at one or more CPU
quotas (e.g. 0.1 and 0.2) by reusing one container per role/quota (avoiding
repeated PyTorch cold-starts), computes BW* for each (image, cpu_quota), and
writes results/phase_b_characterization.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from compute_bw_star import compute_bw_star  # noqa: E402


IN_CONTAINER_BATCH = r"""
import io, json, os, statistics, sys, time
import torch
from PIL import Image

sys.path.insert(0, "/app/scripts")
sys.path.insert(0, "/app/shared")
import measure_timing as mt

role = sys.argv[1]
trials = int(sys.argv[2])
label = sys.argv[3]
images = sorted(p for p in os.listdir("/data/phase_b") if p.lower().endswith(".jpg"))

torch.set_num_threads(1)
cgroup = mt.read_cgroup_cpu()

for fname in images:
    stem = os.path.splitext(fname)[0]
    fpath = f"/data/phase_b/{fname}"
    out_path = f"/data/timing/{stem}_{label}.json"
    with open(fpath, "rb") as f:
        image_bytes = f.read()
    w, h = Image.open(io.BytesIO(image_bytes)).size

    res = {
        "role": role,
        "image_path": fpath,
        "image_size_px": [w, h],
        "image_bytes": len(image_bytes),
        "tensor_bytes": mt.T.TENSOR_BYTES,
        "n_trials": trials,
        "torch_threads": torch.get_num_threads(),
        "cpu_quota_cgroup": cgroup,
    }
    if role == "source":
        ts, thumb_bytes = mt.measure_source(image_bytes, trials)
        res.update({
            "thumb_bytes": thumb_bytes,
            "t_src_median_s": statistics.median(ts),
            "t_src_mean_s": statistics.mean(ts),
            "t_src_cv": mt.cv(ts),
            "trials_src_s": ts,
        })
        print(f"  [src {label}] {fname}: med={res['t_src_median_s']*1000:.1f}ms CV={res['t_src_cv']:.3f}", flush=True)
    else:
        tf, tr, thumb_bytes = mt.measure_destination(image_bytes, trials)
        res.update({
            "thumb_bytes": thumb_bytes,
            "t_dst_full_median_s": statistics.median(tf),
            "t_dst_full_mean_s": statistics.mean(tf),
            "t_dst_full_cv": mt.cv(tf),
            "t_dst_remain_median_s": statistics.median(tr),
            "t_dst_remain_mean_s": statistics.mean(tr),
            "t_dst_remain_cv": mt.cv(tr),
            "trials_dst_full_s": tf,
            "trials_dst_remain_s": tr,
        })
        print(f"  [dst] {fname}: full={res['t_dst_full_median_s']*1000:.1f}ms remain={res['t_dst_remain_median_s']*1000:.2f}ms", flush=True)

    with open(out_path, "w") as out_f:
        json.dump(res, out_f, indent=2)
"""


def run_batch(image_tag: str, role: str, trials: int, label: str, cpus: float | None) -> None:
    cmd = ["docker", "run", "--rm"]
    if cpus is not None:
        cmd.append(f"--cpus={cpus}")
    cmd.extend([
        "-v", f"{REPO_ROOT / 'data'}:/data",
        "-v", f"{REPO_ROOT / 'shared'}:/app/shared",
        "-v", f"{REPO_ROOT / 'scripts'}:/app/scripts",
        image_tag,
        "python", "-c", IN_CONTAINER_BATCH, role, str(trials), label,
    ])
    res = subprocess.run(cmd, timeout=900)
    if res.returncode != 0:
        raise RuntimeError(f"Batch measure_timing failed ({role}, cpus={cpus})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Characterize BW* across Phase B images & CPU quotas")
    parser.add_argument("--cpus", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--src-image", default="preprocessing-placement-source")
    parser.add_argument("--dst-image", default="preprocessing-placement-destination")
    parser.add_argument("--out", default="results/phase_b_characterization.csv")
    args = parser.parse_args()

    timing_dir = REPO_ROOT / "data" / "timing"
    timing_dir.mkdir(parents=True, exist_ok=True)
    images = sorted((REPO_ROOT / "data" / "phase_b").glob("*.jpg"))

    print("=== Measuring destination (unthrottled) across all images ===")
    run_batch(args.dst_image, "destination", args.trials, "dst", None)

    for cpu in args.cpus:
        print(f"\n=== Measuring source (--cpus={cpu}) across all images ===")
        run_batch(args.src_image, "source", args.trials, f"src_{cpu}", cpu)

    rows = []
    print(f"\n{'Image':<18} {'Res':>10} {'Raw (B)':>10} {'CPUs':>5} {'t_src(ms)':>10} {'CV':>6} {'t_dst(ms)':>10} {'BW* (Kbps)':>11}")
    print("-" * 92)
    for img_path in images:
        stem = img_path.stem
        with open(timing_dir / f"{stem}_dst.json") as f:
            dst = json.load(f)
        for cpu in args.cpus:
            with open(timing_dir / f"{stem}_src_{cpu}.json") as f:
                src = json.load(f)
            r = compute_bw_star(src, dst)
            row = {
                "image_name": img_path.name,
                "resolution": f"{r['image_size_px'][0]}x{r['image_size_px'][1]}",
                "raw_bytes": r["B_tensor_bytes"],
                "thumb_bytes": r["B_raw_bytes"],
                "delta_B_bytes": -r["delta_B_bytes"],
                "cpus": cpu,
                "cpu_quota_cgroup": r["cpu_quota_cgroup"],
                "t_src_ms": round(r["t_src_s"] * 1000, 2),
                "t_src_cv": round(src["t_src_cv"], 3),
                "t_dst_full_ms": round(r["t_dst_full_s"] * 1000, 2),
                "t_dst_remain_ms": round(r["t_dst_remain_s"] * 1000, 2),
                "delta_t_ms": round(r["delta_t_s"] * 1000, 2),
                "bw_star_kbps": round(r["bw_star_kbps"], 1) if r["bw_star_kbps"] else None,
            }
            rows.append(row)
            bw_str = f"{row['bw_star_kbps']:,.0f}" if row["bw_star_kbps"] else "UNDEF"
            print(
                f"{row['image_name']:<18} {row['resolution']:>10} {row['raw_bytes']:>10,} "
                f"{cpu:>5.1f} {row['t_src_ms']:>10.1f} {row['t_src_cv']:>6.3f} "
                f"{row['t_dst_full_ms']:>10.1f} {bw_str:>11}"
            )

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved characterization table to {out_path}")


if __name__ == "__main__":
    main()
