#!/usr/bin/env python3
"""
prepare_phase_b_dataset.py
--------------------------
Prepares a multi-resolution, multi-quality Phase B image dataset in data/phase_b/
from medium.jpg (3000x1686) and any user-supplied high-resolution photos.

Why this exists:
  Phase A COCO images (~640x480, ~157 KB) are too small for Phase B.
  This script ensures you immediately have 720p, 1080p, 3K (Q60/Q85/Q95) variants
  for controlled resolution/compressibility sweeps, and lets you ingest or
  download additional 4K/camera photos for scene diversity.

Usage
-----
  py scripts/prepare_phase_b_dataset.py
  py scripts/prepare_phase_b_dataset.py --from-dir C:/path/to/camera_photos
  py scripts/prepare_phase_b_dataset.py --download
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE_B_DIR = REPO_ROOT / "data" / "phase_b"
RESIZE_SIZE = 256
THUMBNAIL_QUALITY = 85

# Public high-res sample photos (Wikimedia Commons, CC0/Public Domain) for optional download
SAMPLE_URLS = {
    "scene_4k_landscape.jpg": "https://upload.wikimedia.org/wikipedia/commons/3/3f/Fronalpstock_big.jpg",
    "scene_architecture.jpg": "https://upload.wikimedia.org/wikipedia/commons/a/a9/Example.jpg",
}


def compute_thumb_bytes(raw: bytes) -> bytes:
    """Mirror shared/phase_b_transforms.run_source_path without needing torch on host."""
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w <= h:
            new_w, new_h = RESIZE_SIZE, int(h * RESIZE_SIZE / w)
        else:
            new_h, new_w = RESIZE_SIZE, int(w * RESIZE_SIZE / h)
        resized = rgb.resize((new_w, new_h), Image.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=THUMBNAIL_QUALITY)
        return buf.getvalue()


def inspect_image(path: Path) -> dict:
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as img:
        w, h = img.size
    thumb = compute_thumb_bytes(raw)
    return {
        "name": path.name,
        "w": w,
        "h": h,
        "raw_bytes": len(raw),
        "thumb_bytes": len(thumb),
        "ratio": len(raw) / len(thumb),
    }


def generate_variants(base_path: Path, out_dir: Path) -> None:
    if not base_path.exists():
        print(f"Base image not found at {base_path}; skipping derivative variants.")
        return

    with Image.open(base_path) as base:
        rgb = base.convert("RGB")
        w, h = rgb.size

        targets = [
            ("res_720p.jpg", (1280, int(1280 * h / w)), 85),
            ("res_1080p.jpg", (1920, int(1920 * h / w)), 85),
            ("medium_q60.jpg", (w, h), 60),
            ("medium_q95.jpg", (w, h), 95),
        ]

        for fname, size, q in targets:
            dest = out_dir / fname
            if dest.exists():
                continue
            resized = rgb if size == (w, h) else rgb.resize(size, Image.LANCZOS)
            resized.save(dest, format="JPEG", quality=q)
            print(f"  Created {fname} ({size[0]}x{size[1]}, Q{q})")


def ingest_from_dir(src_dir: Path, out_dir: Path, min_short_side: int = 720) -> None:
    if not src_dir.exists():
        print(f"ERROR: Source directory not found: {src_dir}", file=sys.stderr)
        sys.exit(1)

    exts = {".jpg", ".jpeg", ".png"}
    copied = 0
    for p in sorted(src_dir.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        with Image.open(p) as img:
            w, h = img.size
            if min(w, h) < min_short_side:
                print(f"  Skipping {p.name} ({w}x{h} < {min_short_side}px short side)")
                continue
            dest = out_dir / f"{p.stem}.jpg"
            if p.suffix.lower() in {".jpg", ".jpeg"}:
                shutil.copy2(p, dest)
            else:
                img.convert("RGB").save(dest, format="JPEG", quality=90)
            copied += 1
            print(f"  Ingested {dest.name} ({w}x{h})")
    print(f"Ingested {copied} high-res image(s) from {src_dir}")


def download_samples(out_dir: Path) -> None:
    for fname, url in SAMPLE_URLS.items():
        dest = out_dir / fname
        if dest.exists():
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CSCI5144-Research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            with Image.open(io.BytesIO(data)) as img:
                w, h = img.size
            if min(w, h) < 720:
                print(f"  Skipped {fname} ({w}x{h} too small)")
                continue
            dest.write_bytes(data)
            print(f"  Downloaded {fname} ({w}x{h}, {len(data):,} bytes)")
        except Exception as exc:
            print(f"  WARN: Could not download {fname}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Phase B multi-resolution/image dataset")
    parser.add_argument("--out-dir", default=str(PHASE_B_DIR), help="Output directory")
    parser.add_argument("--from-dir", help="Optional folder of local high-res photos to ingest")
    parser.add_argument("--download", action="store_true", help="Attempt to download open-license 4K samples")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating controlled resolution & JPEG-quality variants from medium.jpg...")
    generate_variants(out_dir / "medium.jpg", out_dir)

    if args.from_dir:
        print(f"\nIngesting high-resolution photos from {args.from_dir}...")
        ingest_from_dir(Path(args.from_dir), out_dir)

    if args.download:
        print("\nDownloading open-license high-resolution sample photos...")
        download_samples(out_dir)

    print("\nPhase B dataset summary:")
    print(f"{'File':<24} {'Resolution':>12} {'Raw (B)':>11} {'Thumb (B)':>11} {'Ratio':>8}")
    print("-" * 72)
    for p in sorted(out_dir.glob("*.jpg")):
        info = inspect_image(p)
        res = f"{info['w']}x{info['h']}"
        print(f"{info['name']:<24} {res:>12} {info['raw_bytes']:>11,} {info['thumb_bytes']:>11,} {info['ratio']:>7.1f}x")


if __name__ == "__main__":
    main()
