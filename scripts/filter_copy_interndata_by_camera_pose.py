#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def pitch_from_rotation(rotation: np.ndarray) -> np.ndarray:
    # vectorized pitch from rotation matrices
    return np.arctan2(-rotation[..., 2, 0], np.sqrt(rotation[..., 2, 1] ** 2 + rotation[..., 2, 2] ** 2))


def tar_has_matching_pose(
    tar_path: Path,
    target_height: float,
    height_tol: float,
    target_pitch_deg: float,
    pitch_tol_deg: float,
) -> bool:
    with tarfile.open(tar_path, "r:gz") as archive:
        parquet_members = sorted(
            m.name for m in archive.getmembers() if m.name.endswith(".parquet") and "/data/chunk-" in m.name
        )
        for member_name in parquet_members:
            member = archive.getmember(member_name)
            fobj = archive.extractfile(member)
            if fobj is None:
                continue
            try:
                df = pd.read_parquet(BytesIO(fobj.read()), columns=["observation.camera_extrinsic"])
            finally:
                fobj.close()
            if len(df) == 0:
                continue
            extr = np.stack(df["observation.camera_extrinsic"].to_list(), axis=0).astype(np.float32).reshape(-1, 4, 4)
            z = extr[:, 2, 3]
            rot = extr[:, :3, :3]
            pitch_deg = np.degrees(pitch_from_rotation(rot))
            mask = (np.abs(z - target_height) <= height_tol) & (np.abs(pitch_deg - target_pitch_deg) <= pitch_tol_deg)
            if np.any(mask):
                return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Filter InternData-N1 traj tar files by camera pose and copy matches.")
    p.add_argument("--src-root", type=Path, required=True)
    p.add_argument("--dst-root", type=Path, required=True)
    p.add_argument("--glob", type=str, default="vln_n1/traj_data/*d435i/*.tar.gz")
    p.add_argument("--target-height", type=float, default=0.8)
    p.add_argument("--height-tol", type=float, default=0.05)
    p.add_argument("--target-pitch-deg", type=float, default=0.0)
    p.add_argument("--pitch-tol-deg", type=float, default=3.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--manifest-out", type=Path, default=None)
    args = p.parse_args()

    src_root = args.src_root.resolve(strict=False)
    dst_root = args.dst_root.resolve(strict=False)
    dst_root.mkdir(parents=True, exist_ok=True)

    files = sorted(src_root.glob(args.glob))
    checked = 0
    kept = 0
    kept_paths: list[str] = []

    for tar_path in files:
        checked += 1
        try:
            keep = tar_has_matching_pose(
                tar_path,
                target_height=args.target_height,
                height_tol=args.height_tol,
                target_pitch_deg=args.target_pitch_deg,
                pitch_tol_deg=args.pitch_tol_deg,
            )
        except Exception as exc:
            print(f"[WARN] failed {tar_path}: {exc}", flush=True)
            continue

        if not keep:
            continue

        rel = tar_path.relative_to(src_root)
        out = dst_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not args.overwrite:
            pass
        else:
            shutil.copy2(tar_path, out)
        kept += 1
        kept_paths.append(str(rel))
        print(f"[KEEP {kept}] {rel}", flush=True)

    summary = {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "glob": args.glob,
        "checked": checked,
        "kept": kept,
        "target_height": args.target_height,
        "height_tol": args.height_tol,
        "target_pitch_deg": args.target_pitch_deg,
        "pitch_tol_deg": args.pitch_tol_deg,
    }
    print(json.dumps(summary, ensure_ascii=True), flush=True)

    if args.manifest_out is not None:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text("\n".join(kept_paths) + ("\n" if kept_paths else ""))


if __name__ == "__main__":
    main()
