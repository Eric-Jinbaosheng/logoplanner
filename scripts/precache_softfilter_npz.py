"""
Pre-cache all InternData-N1 episodes to NPZ files with soft height/pitch weights.

Usage:
    python precache_softfilter_npz.py \
        --data /path/to/tars/3dfront_d435i \
        --out-dir /path/to/npz_cache \
        --target-height 0.8 --height-sigma 0.15 \
        --workers 8

Each tar.gz is processed independently. For each episode, the script saves:
    {scene_uuid}_episode_{idx:06d}.npz
containing:
    rgb          uint8   [seq_len, 168, 308, 3]
    depth        float16 [seq_len, 168, 308, 1]
    poses        float32 [seq_len, 4]           (x, y, z, yaw)
    intrinsics   float32 [seq_len, 3, 3]
    extrinsics   float32 [seq_len, 4, 4]
    soft_weights float32 [seq_len]              Gaussian soft filter weight per step

After all tars are done a manifest (manifest.pkl) is written with the full
sample index so that the training Dataset can load it instantly.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import tarfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


TARGET_H = 168
TARGET_W = 308


# ── helpers (same as dataset_interndata_n1.py) ────────────────────────────

def resize_rgb_u8(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)


def resize_depth(image: np.ndarray, depth_scale: float) -> np.ndarray:
    resized = cv2.resize(image, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    return (resized.astype(np.float32) / depth_scale)[..., np.newaxis]


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode RGB frame.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_depth(image_bytes: bytes) -> np.ndarray:
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode depth frame.")
    return img


def yaw_from_rotation(rotation: np.ndarray) -> float:
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def pitch_from_rotation(rotation: np.ndarray) -> float:
    return float(np.arctan2(-rotation[2, 0], np.sqrt(rotation[2, 1] ** 2 + rotation[2, 2] ** 2)))


def pose_summary(extrinsic: np.ndarray) -> np.ndarray:
    rotation = extrinsic[:3, :3]
    translation = extrinsic[:3, 3]
    yaw = yaw_from_rotation(rotation)
    return np.asarray([translation[0], translation[1], translation[2], yaw], dtype=np.float32)


def read_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    f = archive.extractfile(member)
    if f is None:
        raise FileNotFoundError(name)
    try:
        return f.read()
    finally:
        f.close()


# ── soft weight ───────────────────────────────────────────────────────────

def compute_soft_weights(
    extrinsics: np.ndarray,
    target_height: float | None,
    height_sigma: float,
    target_pitch_deg: float | None,
    pitch_sigma_deg: float,
) -> np.ndarray:
    """
    Gaussian soft weight for each step.

    w = exp( -0.5 * ((h - target_h) / sigma_h)^2 )
      * exp( -0.5 * ((pitch - target_p) / sigma_p)^2 )

    Returns array of shape [seq_len] in [0, 1].
    If no target is given, all weights are 1.0.
    """
    seq_len = extrinsics.shape[0]
    weights = np.ones(seq_len, dtype=np.float32)

    if target_height is not None and height_sigma > 0:
        heights = extrinsics[:, 2, 3].astype(np.float32)
        weights *= np.exp(-0.5 * ((heights - target_height) / height_sigma) ** 2)

    if target_pitch_deg is not None and pitch_sigma_deg > 0:
        pitches = np.array(
            [np.degrees(pitch_from_rotation(extrinsics[i, :3, :3])) for i in range(seq_len)],
            dtype=np.float32,
        )
        weights *= np.exp(-0.5 * ((pitches - target_pitch_deg) / pitch_sigma_deg) ** 2)

    return weights


# ── per-tar worker ────────────────────────────────────────────────────────

def _entries_from_npz(npz_path: str, step_stride: int, min_weight: float) -> list[dict]:
    """Build index entries from an already-cached NPZ."""
    entries = []
    stem = Path(npz_path).stem
    episode_index = int(stem.rsplit("_", 1)[-1])
    with np.load(npz_path, allow_pickle=False) as cached:
        sw = cached["soft_weights"]
        seq_len = len(sw)
    for step in range(0, seq_len, step_stride):
        w = float(sw[step])
        if w >= min_weight:
            entries.append({
                "npz_path": npz_path,
                "episode_index": episode_index,
                "step_index": step,
                "soft_weight": w,
                "seq_len": seq_len,
            })
    return entries


def _parse_episode_frame(name: str):
    """Parse episode_NNNNNN_FFF from a filename stem. Returns (ep_idx, frame_idx) or None."""
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) >= 3:
        try:
            return int(parts[-2]), int(parts[-1])
        except ValueError:
            pass
    return None


def process_one_tar(
    tar_path: str,
    out_dir: str,
    depth_scale: float,
    target_height: float | None,
    height_sigma: float,
    target_pitch_deg: float | None,
    pitch_sigma_deg: float,
    step_stride: int,
    min_weight: float,
) -> list[dict]:
    """Process one tar.gz in a SINGLE sequential pass, save episode NPZs."""
    tar_path_p = Path(tar_path)
    out_dir_p = Path(out_dir)
    tar_stem = tar_path_p.name.replace(".tar.gz", "")
    entries: list[dict] = []

    try:
        with tarfile.open(tar_path, "r:gz") as archive:
            # Single sequential pass: bucket raw bytes by episode
            # ep_idx -> {"parquet": bytes, "rgb": {frame: bytes}, "depth": {frame: bytes}}
            # ep_idx -> None means already cached (skip)
            ep_data: dict[int, dict | None] = {}

            for member in archive:
                name = member.name
                if member.isdir():
                    continue

                # Parquet
                if name.endswith(".parquet") and "/data/chunk-" in name:
                    ep_idx = int(Path(name).stem.split("_")[-1])
                    npz_path = out_dir_p / f"{tar_stem}_episode_{ep_idx:06d}.npz"
                    if npz_path.is_file():
                        if ep_idx not in ep_data:
                            ep_data[ep_idx] = None
                            try:
                                entries.extend(_entries_from_npz(str(npz_path), step_stride, min_weight))
                            except Exception:
                                ep_data[ep_idx] = {"parquet": None, "rgb": {}, "depth": {}}
                        continue
                    ep_data.setdefault(ep_idx, {"parquet": None, "rgb": {}, "depth": {}})
                    if ep_data[ep_idx] is not None:
                        f = archive.extractfile(member)
                        if f:
                            ep_data[ep_idx]["parquet"] = f.read()
                            f.close()
                    continue

                # RGB jpg
                if "observation.images.rgb" in name and name.endswith(".jpg"):
                    parsed = _parse_episode_frame(name)
                    if parsed:
                        ep_idx, frame_idx = parsed
                        if ep_idx not in ep_data:
                            # Check if already cached before allocating memory
                            npz_chk = out_dir_p / f"{tar_stem}_episode_{ep_idx:06d}.npz"
                            if npz_chk.is_file():
                                ep_data[ep_idx] = None
                                try:
                                    entries.extend(_entries_from_npz(str(npz_chk), step_stride, min_weight))
                                except Exception:
                                    ep_data[ep_idx] = {"parquet": None, "rgb": {}, "depth": {}}
                            else:
                                ep_data[ep_idx] = {"parquet": None, "rgb": {}, "depth": {}}
                        d = ep_data[ep_idx]
                        if d is not None:
                            f = archive.extractfile(member)
                            if f:
                                d["rgb"][frame_idx] = f.read()
                                f.close()
                    continue

                # Depth png
                if "observation.images.depth" in name and name.endswith(".png"):
                    parsed = _parse_episode_frame(name)
                    if parsed:
                        ep_idx, frame_idx = parsed
                        if ep_idx not in ep_data:
                            npz_chk = out_dir_p / f"{tar_stem}_episode_{ep_idx:06d}.npz"
                            if npz_chk.is_file():
                                ep_data[ep_idx] = None
                                try:
                                    entries.extend(_entries_from_npz(str(npz_chk), step_stride, min_weight))
                                except Exception:
                                    ep_data[ep_idx] = {"parquet": None, "rgb": {}, "depth": {}}
                            else:
                                ep_data[ep_idx] = {"parquet": None, "rgb": {}, "depth": {}}
                        d = ep_data[ep_idx]
                        if d is not None:
                            f = archive.extractfile(member)
                            if f:
                                d["depth"][frame_idx] = f.read()
                                f.close()
                    continue

        # Phase 2: decode and save each episode
        for ep_idx in sorted(ep_data.keys()):
            data = ep_data[ep_idx]
            if data is None:
                continue

            npz_path = out_dir_p / f"{tar_stem}_episode_{ep_idx:06d}.npz"
            parquet_bytes = data.get("parquet")
            if parquet_bytes is None:
                continue

            df = pd.read_parquet(io.BytesIO(parquet_bytes))
            seq_len = len(df)
            if seq_len < 2:
                continue

            rgb_dict = data["rgb"]
            depth_dict = data["depth"]
            if len(rgb_dict) < seq_len or len(depth_dict) < seq_len:
                print(f"[WARN] {tar_stem} ep{ep_idx}: incomplete frames, skipping", flush=True)
                continue

            extrinsics = (
                np.stack(df["observation.camera_extrinsic"].to_list(), axis=0)
                .astype(np.float32).reshape(seq_len, 4, 4)
            )
            intrinsics = (
                np.stack(df["observation.camera_intrinsic"].to_list(), axis=0)
                .astype(np.float32).reshape(seq_len, 3, 3)
            )
            poses = np.stack([pose_summary(extrinsics[i]) for i in range(seq_len)], axis=0)
            soft_weights = compute_soft_weights(
                extrinsics, target_height, height_sigma, target_pitch_deg, pitch_sigma_deg,
            )

            rgb_frames = [resize_rgb_u8(decode_rgb(rgb_dict[i])) for i in range(seq_len)]
            depth_frames = [resize_depth(decode_depth(depth_dict[i]), depth_scale) for i in range(seq_len)]

            rgb = np.stack(rgb_frames, axis=0).astype(np.uint8)
            depth = np.stack(depth_frames, axis=0).astype(np.float16)

            np.savez_compressed(
                npz_path, rgb=rgb, depth=depth, poses=poses,
                intrinsics=intrinsics, extrinsics=extrinsics, soft_weights=soft_weights,
            )

            for step in range(0, seq_len, step_stride):
                w = float(soft_weights[step])
                if w >= min_weight:
                    entries.append({
                        "npz_path": str(npz_path),
                        "episode_index": ep_idx,
                        "step_index": step,
                        "soft_weight": w,
                        "seq_len": seq_len,
                    })

            # Free memory
            del rgb, depth, rgb_frames, depth_frames
            ep_data[ep_idx] = None

    except (tarfile.TarError, OSError, EOFError) as exc:
        print(f"[SKIP] {tar_path}: {exc}", flush=True)

    return entries


# ── main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pre-cache InternData-N1 to NPZ with soft filter weights.")
    parser.add_argument("--data", nargs="+", required=True, help="Dirs or tar.gz files to process.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for NPZ files.")
    parser.add_argument("--depth-scale", type=float, default=1000.0)
    parser.add_argument("--step-stride", type=int, default=1)
    parser.add_argument("--target-height", type=float, default=None, help="Target camera height (m). None=no height weighting.")
    parser.add_argument("--height-sigma", type=float, default=0.15, help="Gaussian sigma for height soft filter (m).")
    parser.add_argument("--target-pitch-deg", type=float, default=None, help="Target camera pitch (deg). None=no pitch weighting.")
    parser.add_argument("--pitch-sigma-deg", type=float, default=5.0, help="Gaussian sigma for pitch soft filter (deg).")
    parser.add_argument("--min-weight", type=float, default=0.01, help="Drop steps with soft weight below this threshold.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for tar extraction.")
    parser.add_argument("--manifest-name", type=str, default="manifest.pkl")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover tar files
    tar_files: list[Path] = []
    for item in args.data:
        p = Path(item).expanduser().resolve()
        if p.is_dir():
            tar_files.extend(sorted(p.rglob("*.tar.gz")))
        elif p.is_file():
            tar_files.append(p)
    tar_files = sorted(set(tar_files))
    print(f"Found {len(tar_files)} tar files to process.", flush=True)

    # Save config
    config = {
        "target_height": args.target_height,
        "height_sigma": args.height_sigma,
        "target_pitch_deg": args.target_pitch_deg,
        "pitch_sigma_deg": args.pitch_sigma_deg,
        "min_weight": args.min_weight,
        "step_stride": args.step_stride,
        "depth_scale": args.depth_scale,
        "num_tars": len(tar_files),
    }
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    all_entries: list[dict] = []
    completed = 0

    worker_kwargs = dict(
        out_dir=str(out_dir),
        depth_scale=args.depth_scale,
        target_height=args.target_height,
        height_sigma=args.height_sigma,
        target_pitch_deg=args.target_pitch_deg,
        pitch_sigma_deg=args.pitch_sigma_deg,
        step_stride=args.step_stride,
        min_weight=args.min_weight,
    )

    if args.workers <= 1:
        for tar_path in tar_files:
            entries = process_one_tar(tar_path=str(tar_path), **worker_kwargs)
            all_entries.extend(entries)
            completed += 1
            if completed % 10 == 0:
                print(f"  [{completed}/{len(tar_files)}] entries so far: {len(all_entries)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_one_tar, tar_path=str(tp), **worker_kwargs): tp
                for tp in tar_files
            }
            for future in as_completed(futures):
                completed += 1
                try:
                    entries = future.result()
                    all_entries.extend(entries)
                except Exception as exc:
                    print(f"[ERROR] {futures[future]}: {exc}", flush=True)
                    traceback.print_exc()
                if completed % 10 == 0:
                    print(f"  [{completed}/{len(tar_files)}] entries so far: {len(all_entries)}", flush=True)

    # Sort for reproducibility
    all_entries.sort(key=lambda e: (e["npz_path"], e["step_index"]))

    # Collect weight statistics
    weights = np.array([e["soft_weight"] for e in all_entries], dtype=np.float32)
    stats = {
        "total_samples": len(all_entries),
        "unique_npz": len(set(e["npz_path"] for e in all_entries)),
        "weight_mean": float(weights.mean()) if len(weights) > 0 else 0.0,
        "weight_median": float(np.median(weights)) if len(weights) > 0 else 0.0,
        "weight_min": float(weights.min()) if len(weights) > 0 else 0.0,
        "weight_max": float(weights.max()) if len(weights) > 0 else 0.0,
        "weight_gt_0.5": int((weights > 0.5).sum()),
        "weight_gt_0.9": int((weights > 0.9).sum()),
    }
    print(f"\n=== Manifest Statistics ===", flush=True)
    for k, v in stats.items():
        print(f"  {k}: {v}", flush=True)

    # Save manifest
    manifest = {"entries": all_entries, "config": config, "stats": stats}
    manifest_path = out_dir / args.manifest_name
    with open(manifest_path, "wb") as f:
        pickle.dump(manifest, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nSaved manifest to {manifest_path} ({len(all_entries)} samples)", flush=True)


if __name__ == "__main__":
    main()
