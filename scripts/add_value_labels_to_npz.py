"""
Add target_value labels to existing NPZ episode files for critic training.

Value is computed from the 'action' field in the original InternData-N1 tar files.
action[:, 0:2] = (dx, dy) per step. Cumulative sum gives the trajectory.
For each step t, value = -distance_to_goal_from_t.

This script:
1. Reads the original tar to extract action -> trajectory -> distances
2. Maps each npz episode back to its tar episode
3. Saves a companion *_value.npy file alongside each npz

Usage:
    python add_value_labels_to_npz.py \
        --tar-dir /path/to/interndata_tars \
        --npz-dir /path/to/npz_cache \
        --workers 4
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import pickle
import tarfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np


def extract_trajectories_from_tar(tar_path: str) -> dict[str, np.ndarray]:
    """
    Extract per-episode trajectories from a tar file.
    Returns: {episode_key: cumulative_xy_positions} where episode_key = "tarname_episode_XXXXXX"
    """
    import pyarrow.parquet as pq

    tar_stem = Path(tar_path).stem.replace(".tar", "")
    trajectories = {}

    with tarfile.open(tar_path, "r:gz") as tf:
        parquet_names = sorted([m for m in tf.getnames() if m.endswith(".parquet")])
        for pq_name in parquet_names:
            f = tf.extractfile(pq_name)
            if f is None:
                continue
            table = pq.read_table(io.BytesIO(f.read()))
            actions = np.array(table["action"].to_pylist(), dtype=np.float32)

            # action[:, 0:2] = (dx, dy) per step
            xy = actions[:, :2]
            traj = np.cumsum(xy, axis=0)  # absolute positions (T, 2)

            # Extract episode index from parquet name
            # e.g. "uuid/data/chunk-000/episode_000017.parquet" -> "episode_000017"
            ep_name = Path(pq_name).stem  # "episode_000017"
            ep_key = f"{tar_stem}_{ep_name}"
            trajectories[ep_key] = traj

    return trajectories


def compute_value_for_episode(traj: np.ndarray) -> np.ndarray:
    """
    Compute value label for each step.
    value[t] = -distance_from_step_t_to_goal (goal = last position)
    Normalized by initial distance so values are roughly in [-1, 0].
    """
    goal = traj[-1]  # (2,)
    dists = np.linalg.norm(traj - goal, axis=1)  # (T,)

    # Normalize by initial distance to keep values in a reasonable range
    initial_dist = dists[0] if dists[0] > 1e-3 else 1.0
    values = -dists / initial_dist  # in [-1, 0], where 0 = at goal

    return values.astype(np.float32)


def process_tar(tar_path: str, npz_dir: Path, output_dir: Path) -> int:
    """Process one tar file: extract trajectories and save value labels."""
    tar_stem = Path(tar_path).stem.replace(".tar", "")
    trajectories = extract_trajectories_from_tar(tar_path)

    saved = 0
    for ep_key, traj in trajectories.items():
        # Find corresponding npz file
        npz_name = f"{ep_key}.npz"
        npz_path = npz_dir / npz_name
        if not npz_path.is_file():
            continue

        values = compute_value_for_episode(traj)

        # Save value as separate npy file
        value_path = output_dir / f"{ep_key}_value.npy"
        np.save(value_path, values)
        saved += 1

    return saved


def update_manifest(npz_dir: Path, value_dir: Path) -> None:
    """Update the manifest to include value_path for each entry."""
    manifest_path = npz_dir / "manifest.pkl"
    if not manifest_path.is_file():
        print(f"No manifest found at {manifest_path}, skipping manifest update")
        return

    with open(manifest_path, "rb") as f:
        manifest = pickle.load(f)

    entries = manifest["entries"]
    updated = 0
    for entry in entries:
        npz_path = entry["npz_path"]
        ep_key = Path(npz_path).stem  # e.g. "uuid_episode_000017"
        value_path = str(value_dir / f"{ep_key}_value.npy")
        if os.path.isfile(value_path):
            entry["value_path"] = value_path
            updated += 1

    manifest["entries"] = entries

    out_path = npz_dir / "manifest_with_values.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(manifest, f)

    print(f"Updated manifest: {updated}/{len(entries)} entries have value labels")
    print(f"Saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar-dir", type=str, required=True,
                        help="Directory containing InternData-N1 tar.gz files")
    parser.add_argument("--npz-dir", type=str, required=True,
                        help="Directory containing cached NPZ episode files")
    parser.add_argument("--output-dir", type=str, default="",
                        help="Directory to save value .npy files (default: npz_dir/values)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    npz_dir = Path(args.npz_dir)
    tar_files = sorted(glob.glob(os.path.join(args.tar_dir, "*.tar.gz")))
    if not tar_files:
        print(f"No tar.gz files found in {args.tar_dir}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else npz_dir / "values"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(tar_files)} tar files -> {output_dir}")
    print(f"NPZ dir: {npz_dir}")

    total_saved = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_tar, tar_path, npz_dir, output_dir): tar_path
            for tar_path in tar_files
        }
        for i, future in enumerate(as_completed(futures)):
            tar_path = futures[future]
            try:
                saved = future.result()
                total_saved += saved
                if (i + 1) % 10 == 0 or (i + 1) == len(tar_files):
                    print(f"  [{i+1}/{len(tar_files)}] {Path(tar_path).name}: {saved} episodes, total={total_saved}")
            except Exception as exc:
                print(f"  ERROR {Path(tar_path).name}: {exc}")

    print(f"\nDone. Saved {total_saved} value label files to {output_dir}")

    # Update manifest
    update_manifest(npz_dir, output_dir)


if __name__ == "__main__":
    main()
