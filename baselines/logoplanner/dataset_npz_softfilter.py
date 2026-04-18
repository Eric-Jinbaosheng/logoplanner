"""
Dataset that reads pre-cached NPZ episode files with soft height/pitch weights.

Drop-in replacement for InternDataN1TarDataset -- produces the same __getitem__
output dict so train_logoplanner_stage1.py needs no changes.

Usage:
    dataset = NpzSoftFilterDataset(
        npz_dir="/path/to/npz_cache",
        memory_size=8, context_size=12, predict_size=24,
    )
    sampler = dataset.weighted_sampler()  # WeightedRandomSampler biased toward target height
    loader = DataLoader(dataset, batch_size=4, sampler=sampler, ...)
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from dataset_interndata_n1 import (
    TARGET_H,
    TARGET_W,
    DEPTH_MIN,
    DEPTH_MAX,
    clip_depth,
    clip_depth_map,
    depth_to_local_points,
    get_context_indices,
    local_to_world_points,
    pose4_to_model_camera_target,
    positions_to_model_actions,
    relative_pose_2d,
)


class NpzSoftFilterDataset(Dataset):
    """
    Reads episode-level NPZ files produced by ``precache_softfilter_npz.py``.

    Each NPZ stores:
        rgb          uint8   [T, 168, 308, 3]
        depth        float16 [T, 168, 308, 1]
        poses        float32 [T, 4]
        intrinsics   float32 [T, 3, 3]
        extrinsics   float32 [T, 4, 4]
        soft_weights float32 [T]

    The manifest (manifest.pkl) pre-built by the cache script contains a list
    of (npz_path, step_index, soft_weight, ...) entries so __init__ is instant.
    """

    def __init__(
        self,
        npz_dir: str | Path,
        memory_size: int = 8,
        context_size: int = 12,
        predict_size: int = 24,
        manifest_name: str = "manifest.pkl",
        weight_exponent: float = 1.0,
    ):
        self.npz_dir = Path(npz_dir)
        self.memory_size = memory_size
        self.context_size = context_size
        self.predict_size = predict_size
        self.weight_exponent = weight_exponent

        manifest_path = self.npz_dir / manifest_name
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        with open(manifest_path, "rb") as f:
            manifest = pickle.load(f)

        self.index: list[dict] = manifest["entries"]
        self.config: dict = manifest.get("config", {})
        self.stats: dict = manifest.get("stats", {})

        # Pre-compute sample weights for WeightedRandomSampler
        self._weights = np.array(
            [e["soft_weight"] for e in self.index], dtype=np.float32
        )
        if self.weight_exponent != 1.0:
            self._weights = np.power(self._weights, self.weight_exponent)

        # Episode cache: keep recently loaded episodes in memory
        self._episode_cache: dict[str, dict[str, np.ndarray]] = {}
        self._cache_max = 64

        print(
            f"[NpzSoftFilterDataset] loaded manifest: {len(self.index)} samples, "
            f"{self.stats.get('unique_npz', '?')} episodes",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.index)

    def weighted_sampler(self, replacement: bool = True) -> WeightedRandomSampler:
        """Return a WeightedRandomSampler using the soft filter weights."""
        return WeightedRandomSampler(
            weights=self._weights.tolist(),
            num_samples=len(self),
            replacement=replacement,
        )

    def get_sample_weights(self) -> np.ndarray:
        """Raw sample weight array (for custom sampler construction)."""
        return self._weights.copy()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = self.index[index]
        npz_path = item["npz_path"]
        step_index = int(item["step_index"])

        episode = self._load_episode(npz_path)

        rgb = episode["rgb"]        # uint8 [T, H, W, 3]
        depth = episode["depth"]    # float16 [T, H, W, 1]
        poses = episode["poses"]    # float32 [T, 4]
        intrinsics = episode["intrinsics"]  # float32 [T, 3, 3]
        extrinsics = episode["extrinsics"]  # float32 [T, 4, 4]

        # Convert rgb uint8 -> float32 [0,1]
        rgb_f32 = rgb.astype(np.float32) / 255.0
        depth_f32 = depth.astype(np.float32)

        # Memory indices: last `memory_size` frames up to step_index
        memory_indices = list(range(max(step_index + 1 - self.memory_size, 0), step_index + 1))
        if len(memory_indices) < self.memory_size:
            memory_indices = [0] * (self.memory_size - len(memory_indices)) + memory_indices

        # Context indices: evenly spaced across [0, step_index]
        context_indices = get_context_indices(step_index, self.context_size)

        memory_rgbd = clip_depth(
            np.concatenate([rgb_f32[memory_indices], depth_f32[memory_indices]], axis=-1)
        )
        context_rgbd = clip_depth(
            np.concatenate([rgb_f32[context_indices], depth_f32[context_indices]], axis=-1)
        )

        start_goal = relative_pose_2d(poses[step_index], poses[-1])
        target_positions = np.stack(
            [
                relative_pose_2d(
                    poses[step_index],
                    poses[min(step_index + offset + 1, len(poses) - 1)],
                )
                for offset in range(self.predict_size)
            ],
            axis=0,
        ).astype(np.float32)
        target_traj = positions_to_model_actions(target_positions)
        target_camera_pose = pose4_to_model_camera_target(poses[context_indices])

        target_local_points = np.stack(
            [
                depth_to_local_points(
                    clip_depth_map(depth_f32[idx, ..., 0]), intrinsics[idx]
                )
                for idx in context_indices
            ],
            axis=0,
        ).astype(np.float32)
        target_world_points = np.stack(
            [
                local_to_world_points(target_local_points[i], extrinsics[idx])
                for i, idx in enumerate(context_indices)
            ],
            axis=0,
        ).astype(np.float32)

        result = {
            "memory_rgbd": torch.from_numpy(memory_rgbd).float(),
            "context_rgbd": torch.from_numpy(context_rgbd).float(),
            "start_goal": torch.from_numpy(start_goal).float(),
            "target_traj": torch.from_numpy(target_traj).float(),
            "target_camera_pose": torch.from_numpy(target_camera_pose).float(),
            "target_local_points": torch.from_numpy(target_local_points).float(),
            "target_world_points": torch.from_numpy(target_world_points).float(),
            "camera_intrinsic": torch.from_numpy(intrinsics[step_index]).float(),
            "sample_path": f"{npz_path}::step_{step_index:06d}",
        }

        # Load value label if available
        value_path = item.get("value_path")
        if value_path and os.path.isfile(value_path):
            values = np.load(value_path)
            if step_index < len(values):
                result["target_value"] = torch.tensor(values[step_index], dtype=torch.float32)

        return result

    def _load_episode(self, npz_path: str) -> dict[str, np.ndarray]:
        if npz_path in self._episode_cache:
            return self._episode_cache[npz_path]

        # Evict oldest if cache full
        if len(self._episode_cache) >= self._cache_max:
            oldest_key = next(iter(self._episode_cache))
            del self._episode_cache[oldest_key]

        with np.load(npz_path, allow_pickle=False) as data:
            episode = {
                "rgb": data["rgb"],                              # uint8
                "depth": data["depth"],                          # float16
                "poses": data["poses"].astype(np.float32),
                "intrinsics": data["intrinsics"].astype(np.float32),
                "extrinsics": data["extrinsics"].astype(np.float32),
            }

        self._episode_cache[npz_path] = episode
        return episode
