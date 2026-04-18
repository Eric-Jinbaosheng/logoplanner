from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset_interndata_n1 import (
    TARGET_H,
    TARGET_W,
    clip_depth,
    depth_to_local_points,
    get_context_indices,
    local_to_world_points,
    pitch_from_rotation,
    pose4_to_model_camera_target,
    relative_pose_2d,
)


def _quat_xyzw_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in quat_xyzw]
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return np.asarray(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _yaw_from_rotation(rotation: np.ndarray) -> float:
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def _build_extrinsic_from_pose7(pose7: np.ndarray) -> np.ndarray:
    extrinsic = np.eye(4, dtype=np.float32)
    extrinsic[:3, :3] = _quat_xyzw_to_rotmat(pose7[3:7])
    extrinsic[:3, 3] = pose7[:3].astype(np.float32)
    return extrinsic


def _pose4_from_pose7(pose7: np.ndarray) -> np.ndarray:
    rotation = _quat_xyzw_to_rotmat(pose7[3:7])
    yaw = _yaw_from_rotation(rotation)
    return np.asarray([pose7[0], pose7[1], pose7[2], yaw], dtype=np.float32)


def _resize_rgb_bgr_to_float_rgb(image_bgr: np.ndarray) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32) / 255.0


def _decode_depth_from_rgba_float(png_bytes: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Failed to decode depth image.")
    if decoded.ndim == 3 and decoded.shape[2] == 4:
        h, w, _ = decoded.shape
        depth = np.frombuffer(np.ascontiguousarray(decoded).tobytes(), dtype="<f4").reshape(h, w)
    elif decoded.ndim == 2:
        depth = decoded.astype(np.float32)
    else:
        raise ValueError(f"Unexpected depth image shape: {decoded.shape}")
    depth = cv2.resize(depth, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    return depth.astype(np.float32)[..., np.newaxis]


def _discover_trajectory_dirs(inputs: Iterable[str]) -> list[Path]:
    required = ("image_lcam_front.zip", "depth_lcam_front.zip", "metadata.zip")
    found: list[Path] = []
    for item in inputs:
        root = Path(item).expanduser().resolve(strict=False)
        if not root.exists():
            raise FileNotFoundError(f"Input path not found: {root}")
        if root.is_file():
            continue
        candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
        for traj_dir in candidates:
            if all((traj_dir / name).is_file() for name in required):
                found.append(traj_dir)
    found = sorted(set(found))
    if not found:
        raise FileNotFoundError("No TartanGround trajectory dirs found with image/depth/metadata zip files.")
    return found


class TartanGroundDataset(Dataset):
    def __init__(
        self,
        inputs: Iterable[str],
        memory_size: int = 8,
        context_size: int = 12,
        predict_size: int = 24,
        step_stride: int = 1,
        max_episodes_per_tar: int = 0,
        episode_cache_dir: str | Path | None = None,
        target_camera_height: float | None = None,
        target_camera_pitch_deg: float | None = None,
        camera_height_tol: float = 0.05,
        camera_pitch_tol_deg: float = 3.0,
        fx: float = 320.0,
        fy: float = 320.0,
        cx: float = 320.0,
        cy: float = 320.0,
    ):
        self.traj_dirs = _discover_trajectory_dirs(inputs)
        if max_episodes_per_tar > 0:
            self.traj_dirs = self.traj_dirs[:max_episodes_per_tar]
        self.memory_size = memory_size
        self.context_size = context_size
        self.predict_size = predict_size
        self.step_stride = step_stride
        self.target_camera_height = target_camera_height
        self.target_camera_pitch_deg = target_camera_pitch_deg
        self.camera_height_tol = camera_height_tol
        self.camera_pitch_tol_deg = camera_pitch_tol_deg
        self.episode_cache_dir = Path(episode_cache_dir).expanduser().resolve(strict=False) if episode_cache_dir else None
        if self.episode_cache_dir is not None:
            self.episode_cache_dir.mkdir(parents=True, exist_ok=True)

        self._intrinsic_resized = np.asarray(
            [
                [fx * (TARGET_W / 640.0), 0.0, cx * (TARGET_W / 640.0)],
                [0.0, fy * (TARGET_H / 640.0), cy * (TARGET_H / 640.0)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.index: list[dict[str, object]] = []
        self._episode_cache: dict[str, dict[str, object]] = {}

        for traj_dir in self.traj_dirs:
            poses = self._load_pose7_sequence(traj_dir / "metadata.zip")
            seq_len = len(poses)
            if seq_len == 0:
                continue
            valid_steps = range(0, seq_len, self.step_stride)
            if self._use_camera_pose_filter():
                extrinsics = np.stack([_build_extrinsic_from_pose7(p) for p in poses], axis=0)
                valid_steps = [
                    step
                    for step in range(0, seq_len, self.step_stride)
                    if self._camera_pose_matches_filter(extrinsics[step])
                ]
            for step in valid_steps:
                self.index.append({"traj_dir": str(traj_dir), "step_index": int(step)})
        if not self.index:
            raise ValueError("No training samples remain after scanning/filtering TartanGround data.")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = self.index[index]
        traj_dir = str(item["traj_dir"])
        step_index = int(item["step_index"])
        episode = self._load_episode(traj_dir)

        rgb = episode["rgb"]
        depth = episode["depth"]
        poses = episode["poses"]
        intrinsics = episode["intrinsics"]
        extrinsics = episode["extrinsics"]

        memory_indices = list(range(max(step_index + 1 - self.memory_size, 0), step_index + 1))
        if len(memory_indices) < self.memory_size:
            memory_indices = [0] * (self.memory_size - len(memory_indices)) + memory_indices
        context_indices = get_context_indices(step_index, self.context_size)

        memory_rgbd = clip_depth(np.concatenate([rgb[memory_indices], depth[memory_indices]], axis=-1))
        context_rgbd = clip_depth(np.concatenate([rgb[context_indices], depth[context_indices]], axis=-1))

        start_goal = relative_pose_2d(poses[step_index], poses[-1])
        target_positions = np.stack(
            [
                relative_pose_2d(poses[step_index], poses[min(step_index + offset + 1, len(poses) - 1)])
                for offset in range(self.predict_size)
            ],
            axis=0,
        ).astype(np.float32)
        deltas = np.empty_like(target_positions, dtype=np.float32)
        deltas[0] = target_positions[0]
        deltas[1:] = target_positions[1:] - target_positions[:-1]
        target_traj = deltas * 4.0

        target_camera_pose = pose4_to_model_camera_target(poses[context_indices])
        target_local_points = np.stack(
            [depth_to_local_points(depth[idx, ..., 0], intrinsics[idx]) for idx in context_indices],
            axis=0,
        ).astype(np.float32)
        target_world_points = np.stack(
            [local_to_world_points(target_local_points[i], extrinsics[idx]) for i, idx in enumerate(context_indices)],
            axis=0,
        ).astype(np.float32)

        return {
            "memory_rgbd": torch.from_numpy(memory_rgbd).float(),
            "context_rgbd": torch.from_numpy(context_rgbd).float(),
            "start_goal": torch.from_numpy(start_goal).float(),
            "target_traj": torch.from_numpy(target_traj).float(),
            "target_camera_pose": torch.from_numpy(target_camera_pose).float(),
            "target_local_points": torch.from_numpy(target_local_points).float(),
            "target_world_points": torch.from_numpy(target_world_points).float(),
            "camera_intrinsic": torch.from_numpy(intrinsics[step_index]).float(),
            "sample_path": f"{traj_dir}::step_{step_index:06d}",
        }

    def _load_episode(self, traj_dir: str) -> dict[str, object]:
        if traj_dir in self._episode_cache:
            return self._episode_cache[traj_dir]

        cache_path = self._episode_cache_path(traj_dir)
        if cache_path is not None and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as data:
                episode = {
                    "rgb": data["rgb"].astype(np.float32),
                    "depth": data["depth"].astype(np.float32),
                    "poses": data["poses"].astype(np.float32),
                    "intrinsics": data["intrinsics"].astype(np.float32),
                    "extrinsics": data["extrinsics"].astype(np.float32),
                }
            self._episode_cache[traj_dir] = episode
            return episode

        traj = Path(traj_dir)
        pose7 = self._load_pose7_sequence(traj / "metadata.zip")
        poses = np.stack([_pose4_from_pose7(p) for p in pose7], axis=0).astype(np.float32)
        extrinsics = np.stack([_build_extrinsic_from_pose7(p) for p in pose7], axis=0).astype(np.float32)
        intrinsics = np.repeat(self._intrinsic_resized[None, ...], repeats=len(pose7), axis=0).astype(np.float32)

        rgb_by_idx = self._load_rgb_frames(traj / "image_lcam_front.zip")
        depth_by_idx = self._load_depth_frames(traj / "depth_lcam_front.zip")
        frame_indices = sorted(set(rgb_by_idx.keys()) & set(depth_by_idx.keys()))
        max_len = min(len(frame_indices), len(poses))
        if max_len <= 0:
            raise ValueError(f"No valid frames in trajectory: {traj_dir}")
        frame_indices = frame_indices[:max_len]

        rgb = np.stack([rgb_by_idx[i] for i in frame_indices], axis=0).astype(np.float32)
        depth = np.stack([depth_by_idx[i] for i in frame_indices], axis=0).astype(np.float32)
        poses = poses[:max_len]
        intrinsics = intrinsics[:max_len]
        extrinsics = extrinsics[:max_len]

        episode = {
            "rgb": rgb,
            "depth": depth,
            "poses": poses,
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
        }
        if cache_path is not None:
            np.savez_compressed(
                cache_path,
                rgb=episode["rgb"],
                depth=episode["depth"],
                poses=episode["poses"],
                intrinsics=episode["intrinsics"],
                extrinsics=episode["extrinsics"],
            )
        self._episode_cache[traj_dir] = episode
        return episode

    @staticmethod
    def _load_pose7_sequence(metadata_zip: Path) -> np.ndarray:
        with zipfile.ZipFile(metadata_zip, "r") as archive:
            text = archive.read("pose_lcam_front.txt").decode("utf-8").strip().splitlines()
        rows = [[float(x) for x in line.split()] for line in text if line.strip()]
        if not rows:
            return np.zeros((0, 7), dtype=np.float32)
        arr = np.asarray(rows, dtype=np.float32)
        if arr.shape[1] != 7:
            raise ValueError(f"Unexpected pose_lcam_front format: shape={arr.shape}")
        return arr

    @staticmethod
    def _load_rgb_frames(image_zip: Path) -> dict[int, np.ndarray]:
        pattern = re.compile(r"/(\d+)_lcam_front\.png$")
        frames: dict[int, np.ndarray] = {}
        with zipfile.ZipFile(image_zip, "r") as archive:
            for name in archive.namelist():
                match = pattern.search(name)
                if match is None:
                    continue
                frame_idx = int(match.group(1))
                image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                frames[frame_idx] = _resize_rgb_bgr_to_float_rgb(image)
        return frames

    @staticmethod
    def _load_depth_frames(depth_zip: Path) -> dict[int, np.ndarray]:
        pattern = re.compile(r"/(\d+)_lcam_front_depth\.png$")
        frames: dict[int, np.ndarray] = {}
        with zipfile.ZipFile(depth_zip, "r") as archive:
            for name in archive.namelist():
                match = pattern.search(name)
                if match is None:
                    continue
                frame_idx = int(match.group(1))
                frames[frame_idx] = _decode_depth_from_rgba_float(archive.read(name))
        return frames

    def _episode_cache_path(self, traj_dir: str) -> Path | None:
        if self.episode_cache_dir is None:
            return None
        safe = Path(traj_dir).as_posix().replace("/", "__")
        return self.episode_cache_dir / f"tg_{safe}.npz"

    def _use_camera_pose_filter(self) -> bool:
        return self.target_camera_height is not None or self.target_camera_pitch_deg is not None

    def _camera_pose_matches_filter(self, extrinsic: np.ndarray) -> bool:
        translation = extrinsic[:3, 3]
        rotation = extrinsic[:3, :3]
        if self.target_camera_height is not None:
            if abs(float(translation[2]) - self.target_camera_height) > self.camera_height_tol:
                return False
        if self.target_camera_pitch_deg is not None:
            pitch_deg = float(np.degrees(pitch_from_rotation(rotation)))
            if abs(pitch_deg - self.target_camera_pitch_deg) > self.camera_pitch_tol_deg:
                return False
        return True
