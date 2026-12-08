"""
phase_b_sweep.py — Phase B end-to-end bandwidth sweep bracketing and localizing BW*.

Runs three modes at each configured bandwidth:
  source_thumbnail : source encodes thumbnail, destination decodes + preprocesses
  destination      : source sends full raw JPEG, destination preprocesses
  adaptive         : dynamic placement policy deciding between thumbnail and destination

Default bandwidth grid ("localized", n=20):
  Includes the original brackets plus dense points in 14–20 Mbps around
  BW* = 15,271 Kbps (--cpus=0.1) to localize the empirical crossover:
    3,196  6,393  12,786  14,000  15,000  16,000  18,000  20,000  25,572  51,144 Kbps

Usage
-----
  py scripts/phase_b_sweep.py --image data/phase_b/medium.jpg
  py scripts/phase_b_sweep.py --images data/phase_b/*.jpg --n 20 --preset crossover
  py scripts/phase_b_sweep.py --image data/phase_b/medium.jpg --bandwidths 14000 15000 16000 18000 20000 --n 20

Output
------
  results/phase_b_sweep.csv   — raw per-trial rows
  Console table               — median, IQR, mean, CV, and estimated empirical BW*
"""

import argparse
import csv
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import requests

SOURCE_URL = "http://localhost:8000"
PROCESS_EP = "/process"
RESET_EP = "/reset"
DEFAULT_BW_STAR_KBPS = 15_271  # from compute_bw_star.py (1.41 MB raw vs 20.5 KB thumb at --cpus=0.1)

PRESETS = {
    "localized": [3196, 6393, 12786, 14000, 15000, 16000, 18000, 20000, 25572, 51144],
    "crossover": [12786, 14000, 15000, 16000, 18000, 20000, 25572],
    "legacy": [1598, 3196, 6393, 12786, 25572, 51144],
    "high_quota": [12786, 20000, 28000, 34010, 40000, 51144, 68000],
}

DEFAULT_MODES = ["source_thumbnail", "destination", "adaptive"]
N_WARMUP = 2  # discarded warmup requests per (bw, mode) combination


def set_bandwidth(bw_kbps: int) -> None:
    """Apply tc-tbf shaping via shape_network.sh inside the source container."""
    result = subprocess.run(
        ["docker", "exec", "source", "bash", "/scripts/shape_network.sh",
         "set", str(bw_kbps), "0", "0"],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode != 0:
        raise RuntimeError(f"shape_network.sh failed:\n  {result.stderr.strip()}")


def clear_bandwidth() -> None:
    """Remove all tc shaping."""
    subprocess.run(
        ["docker", "exec", "source", "bash", "/scripts/shape_network.sh", "clear"],
        capture_output=True, text=True, timeout=10,
    )


def get_source_cpu_quota() -> str:
    """Read /sys/fs/cgroup/cpu.max from the running source container."""
    result = subprocess.run(
        ["docker", "exec", "source", "cat", "/sys/fs/cgroup/cpu.max"],
        capture_output=True, text=True, timeout=5,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def reset_policy() -> None:
    """Reset source EMA state."""
    requests.post(f"{SOURCE_URL}{RESET_EP}", timeout=10).raise_for_status()


def send(mode: str, image_name: str, image_bytes: bytes) -> tuple[float, dict]:
    """Send one image through the source /process endpoint, return (latency_s, resp_json)."""
    t0 = time.perf_counter()
    r = requests.post(
        f"{SOURCE_URL}{PROCESS_EP}",
        files={"file": (image_name, image_bytes, "image/jpeg")},
        params={"mode": mode},
        timeout=180,
    )
    r.raise_for_status()
    latency = time.perf_counter() - t0
    return latency, r.json()


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile for q in [0, 1]."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_bw_star_from_jsons(src_json_path: str, dst_json_path: str) -> float:
    with open(src_json_path) as f:
        src = json.load(f)
    with open(dst_json_path) as f:
        dst = json.load(f)
    delta_t = (src["t_src_median_s"] + dst["t_dst_remain_median_s"]) - dst["t_dst_full_median_s"]
    delta_b = src["thumb_bytes"] - src["image_bytes"]
    if delta_t <= 0 or delta_b >= 0:
        return DEFAULT_BW_STAR_KBPS
    return (-delta_b * 8.0) / (1000.0 * delta_t)


def estimate_empirical_crossover(
    bandwidths: list[int],
    summary_lat: dict[tuple[int, str], list[float]],
) -> float | None:
    """Fit margin(BW) = A / BW - c across all points and return A / c in Kbps."""
    pts = []
    for bw in bandwidths:
        src_vals = summary_lat.get((bw, "source_thumbnail"))
        dst_vals = summary_lat.get((bw, "destination"))
        if src_vals and dst_vals:
            margin_ms = (statistics.median(dst_vals) - statistics.median(src_vals)) * 1000.0
            pts.append((1.0 / bw, margin_ms))
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return None
    slope_a = sum((x - mean_x) * (y - mean_y) for x, y in pts) / denom
    intercept = mean_y - slope_a * mean_x  # intercept = -delta_t_ms
    if slope_a <= 0 or intercept >= 0:
        return None
    return slope_a / (-intercept)


def resolve_images(image_arg: str | None, images_arg: list[str] | None) -> list[Path]:
    raw_paths: list[str] = []
    if image_arg:
        raw_paths.append(image_arg)
    if images_arg:
        for pattern in images_arg:
            matches = sorted(glob.glob(pattern))
            raw_paths.extend(matches if matches else [pattern])
    seen = set()
    paths = []
    for p in raw_paths:
        rp = Path(p)
        if not rp.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        key = str(rp.resolve())
        if key not in seen:
            seen.add(key)
            paths.append(rp)
    return paths


def run_sweep_for_image(
    image_path: Path,
    bandwidths: list[int],
    bw_star_kbps: float,
    cpu_quota: str,
    n_trials: int,
    modes: list[str],
) -> tuple[list[dict], dict, dict]:
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    image_name = image_path.name
    image_size = len(image_bytes)
    print(f"\n{'#'*82}")
    print(f"  Image: {image_name} ({image_size:,} bytes) | CPU quota: {cpu_quota} | BW* ref: {bw_star_kbps:,.0f} Kbps")
    print(f"{'#'*82}")

    rows: list[dict] = []
    summary_lat: dict[tuple[int, str], list[float]] = {}
    summary_decisions: dict[tuple[int, str], list[str]] = {}

    for bw_kbps in bandwidths:
        bw_label = f"{bw_kbps / bw_star_kbps:.2f}xBW*"
        print(f"\n{'='*76}")
        print(f"  Bandwidth: {bw_kbps:,} Kbps  ({bw_label})")
        print(f"{'='*76}")
        set_bandwidth(bw_kbps)

        for mode in modes:
            reset_policy()
            print(f"\n  Mode: {mode}")

            for _ in range(N_WARMUP):
                send(mode, image_name, image_bytes)

            latencies = []
            decisions = []
            for i in range(n_trials):
                t, data = send(mode, image_name, image_bytes)
                latencies.append(t)
                decision = data.get("decision", mode)
                decisions.append(decision)

                pol = data.get("policy", {})
                probed = bool(data.get("probed", False))
                rows.append({
                    "image_name": image_name,
                    "image_bytes": image_size,
                    "cpu_quota": cpu_quota,
                    "bw_kbps": bw_kbps,
                    "bw_label": bw_label,
                    "mode_requested": mode,
                    "decision": decision,
                    "trial": i + 1,
                    "latency_s": t,
                    "wire_time_s": data.get("wire_time_s", 0.0),
                    "bytes_sent": data.get("bytes_transferred", 0),
                    "src_prep_s": data.get("src_preprocess_time_s", 0.0),
                    "probed": probed,
                    "probe_time_s": data.get("probe_time_s", 0.0),
                    "pred_decision": pol.get("pred_decision", ""),
                    "bw_est_kbps": pol.get("bw_kbps", 0.0),
                    "src_cost_s": pol.get("src_cost_s", 0.0),
                    "dst_cost_s": pol.get("dst_cost_s", 0.0),
                })
                dec_tag = f" [{decision}]" if mode == "adaptive" else ""
                probe_tag = " [PROBE]" if probed else ""
                print(f"    trial {i+1:2d}: {t*1000:7.1f} ms{dec_tag}{probe_tag}")

            s_lats = sorted(latencies)
            med = statistics.median(s_lats) * 1000
            p25 = quantile(s_lats, 0.25) * 1000
            p75 = quantile(s_lats, 0.75) * 1000
            mean = statistics.mean(s_lats) * 1000
            cv = statistics.stdev(s_lats) / statistics.mean(s_lats) if len(s_lats) > 1 else 0.0
            summary_lat[(bw_kbps, mode)] = latencies
            summary_decisions[(bw_kbps, mode)] = decisions
            print(f"    -> median={med:.1f} ms (IQR {p25:.1f}-{p75:.1f})  mean={mean:.1f} ms  CV={cv:.3f}")

    # Summary tables for this image
    print(f"\n{'='*94}")
    print(f"PHASE B SWEEP SUMMARY ({image_name}, quota={cpu_quota}, n={n_trials}) — Median latency (ms)")
    print(f"Reference BW* = {bw_star_kbps:,.0f} Kbps")
    print(f"{'BW (Kbps)':>10}  {'Label':>9}  {'src_thumb':>11}  {'destination':>11}  {'adaptive':>11}  {'dst-src':>9}  {'Winner':>13}  {'Adapt Pick':>12}")
    print("-" * 94)

    for bw_kbps in bandwidths:
        bw_label = f"{bw_kbps / bw_star_kbps:.2f}xBW*"
        m_src = statistics.median(summary_lat[(bw_kbps, "source_thumbnail")]) * 1000 if (bw_kbps, "source_thumbnail") in summary_lat else float("nan")
        m_dst = statistics.median(summary_lat[(bw_kbps, "destination")]) * 1000 if (bw_kbps, "destination") in summary_lat else float("nan")
        m_adp = statistics.median(summary_lat[(bw_kbps, "adaptive")]) * 1000 if (bw_kbps, "adaptive") in summary_lat else float("nan")
        diff = m_dst - m_src if not (math.isnan(m_src) or math.isnan(m_dst)) else float("nan")
        winner = "src_thumbnail" if m_src <= m_dst else "destination"

        adapt_picks = summary_decisions.get((bw_kbps, "adaptive"), [])
        if adapt_picks:
            thumb_cnt = sum(1 for d in adapt_picks if d == "source_thumbnail")
            pick_str = (
                f"{thumb_cnt}/{len(adapt_picks)} thumb"
                if thumb_cnt not in (0, len(adapt_picks))
                else ("thumbnail" if thumb_cnt == len(adapt_picks) else "destination")
            )
        else:
            pick_str = "N/A"

        print(f"{bw_kbps:>10,}  {bw_label:>9}  {m_src:>11.1f}  {m_dst:>11.1f}  {m_adp:>11.1f}  {diff:>+9.1f}  {winner:>13}  {pick_str:>12}")

    emp_bw = estimate_empirical_crossover(bandwidths, summary_lat)
    if emp_bw is not None:
        print(f"\n  Empirical 1/BW fit crossover: ~{emp_bw:,.0f} Kbps ({emp_bw/1000:.2f} Mbps)")
    print()

    return rows, summary_lat, summary_decisions


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B bandwidth sweep with adaptive mode")
    parser.add_argument("--image", help="Path to a single test JPEG (720p+)")
    parser.add_argument("--images", nargs="+", help="One or more test JPEG paths or globs")
    parser.add_argument("--n", type=int, default=20, help="Trials per (bw, mode) [default: 20]")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="localized",
                        help="Bandwidth grid preset (default: localized)")
    parser.add_argument("--bandwidths", nargs="+", type=int,
                        help="Explicit bandwidth list in Kbps (overrides --preset)")
    parser.add_argument("--bw-star", type=float, default=None,
                        help="Reference BW* in Kbps for labels")
    parser.add_argument("--src-json", help="Source timing JSON to compute reference BW*")
    parser.add_argument("--dst-json", help="Destination timing JSON to compute reference BW*")
    parser.add_argument("--expected-cpus", type=str, default=None,
                        help="Optional expected cgroup cpu.max string (e.g. '10000 100000')")
    parser.add_argument("--out", default="results/phase_b_sweep.csv")
    parser.add_argument("--append", action="store_true",
                        help="Append rows to --out instead of overwriting")
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES, help="Modes to run")
    args = parser.parse_args()

    if not args.image and not args.images:
        parser.error("Provide --image or --images")

    images = resolve_images(args.image, args.images)
    bandwidths = sorted(args.bandwidths) if args.bandwidths else PRESETS[args.preset]

    if args.bw_star is not None:
        bw_star_kbps = args.bw_star
    elif args.src_json and args.dst_json:
        bw_star_kbps = compute_bw_star_from_jsons(args.src_json, args.dst_json)
    else:
        bw_star_kbps = DEFAULT_BW_STAR_KBPS

    # Quick health check
    try:
        r = requests.get(f"{SOURCE_URL}/health", timeout=5)
        r.raise_for_status()
        print(f"Source service ready: {r.json()}")
    except Exception as exc:
        print(f"ERROR: Source container not reachable at {SOURCE_URL}: {exc}")
        sys.exit(1)

    cpu_quota = get_source_cpu_quota()
    print(f"Source cgroup cpu.max: {cpu_quota}")
    if args.expected_cpus and cpu_quota != args.expected_cpus:
        print(f"WARNING: Expected cpu.max '{args.expected_cpus}', got '{cpu_quota}'.")

    print(f"Images ({len(images)}): {[p.name for p in images]}")
    print(f"Bandwidths ({len(bandwidths)}): {bandwidths} Kbps")
    print(f"Modes: {args.modes} | Trials/cell: {args.n} (+ {N_WARMUP} warmup)")

    all_rows: list[dict] = []
    try:
        for img_path in images:
            rows, _, _ = run_sweep_for_image(
                img_path, bandwidths, bw_star_kbps, cpu_quota, args.n, args.modes
            )
            all_rows.extend(rows)
    finally:
        clear_bandwidth()

    if all_rows:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not (args.append and out_path.exists() and out_path.stat().st_size > 0)
        mode = "a" if args.append else "w"
        with open(out_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            if write_header:
                writer.writeheader()
            writer.writerows(all_rows)
        print(f"Results written to {out_path} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
