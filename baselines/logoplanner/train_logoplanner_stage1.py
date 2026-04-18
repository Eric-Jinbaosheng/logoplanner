from __future__ import annotations

import argparse
import json
import math
import os
import signal
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from checkpoint_utils import load_checkpoint_payload, load_weights_into_model
from dataset_interndata_n1 import InternDataN1TarDataset
from dataset_npz_softfilter import NpzSoftFilterDataset
from dataset_tartanground import TartanGroundDataset
from policy_network import LoGoPlanner_Policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoGoPlanner Stage1 (geometry-only) training.")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--dataset-format", type=str, default="interndata_n1", choices=["interndata_n1", "tartanground", "npz_softfilter"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--memory-size", type=int, default=8)
    parser.add_argument("--context-size", type=int, default=12)
    parser.add_argument("--predict-size", type=int, default=24)
    parser.add_argument("--step-stride", type=int, default=1)
    parser.add_argument("--max-episodes-per-tar", type=int, default=0)
    parser.add_argument("--depth-scale", type=float, default=1000.0)
    parser.add_argument("--episode-cache-dir", type=str, default="")
    parser.add_argument("--index-cache-dir", type=str, default="")
    parser.add_argument("--target-camera-height", type=float, default=None)
    parser.add_argument("--target-camera-pitch-deg", type=float, default=None)
    parser.add_argument("--camera-height-tol", type=float, default=0.05)
    parser.add_argument("--camera-pitch-tol-deg", type=float, default=3.0)
    parser.add_argument("--npz-dir", type=str, default="", help="NPZ cache directory (for npz_softfilter format).")
    parser.add_argument("--weight-exponent", type=float, default=1.0, help="Raise soft weights to this power (>1 = sharper bias toward target height).")

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)

    parser.add_argument("--lambda-camera", type=float, default=1.0)
    parser.add_argument("--lambda-local", type=float, default=0.1)
    parser.add_argument("--lambda-world", type=float, default=0.1)
    parser.add_argument("--local-loss-clip", type=float, default=20.0)
    parser.add_argument("--local-loss-beta", type=float, default=0.05)
    parser.add_argument("--local-loss-backprop-cap", type=float, default=20.0)
    parser.add_argument("--world-loss-clip", type=float, default=20.0)
    parser.add_argument("--world-loss-beta", type=float, default=0.05)
    parser.add_argument("--world-loss-backprop-cap", type=float, default=20.0)
    parser.add_argument("--world-warmup-start-step", type=int, default=0)
    parser.add_argument("--world-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--stage1-train-scope",
        type=str,
        default="paper",
        choices=["paper", "full_state_encoder"],
        help="paper: tune geometry decoder + task heads only; full_state_encoder: tune the whole geometry model.",
    )
    parser.add_argument("--train-rgbd-encoder", action="store_true", help="Also train rgbd encoder in stage1.")

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="logoplanner-stage1")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-run-name", type=str, default="")
    parser.add_argument("--wandb-mode", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260320)
    return parser.parse_args()


def collate_fn(samples: list[dict]) -> dict:
    batch = {}
    tensor_keys = [key for key, value in samples[0].items() if torch.is_tensor(value)]
    for key in tensor_keys:
        batch[key] = torch.stack([sample[key] for sample in samples], dim=0)
    batch["sample_path"] = [sample["sample_path"] for sample in samples]
    return batch


def move_to_device(batch: dict, device: str) -> dict:
    return {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in batch.items()}


def build_model(args: argparse.Namespace) -> LoGoPlanner_Policy:
    return LoGoPlanner_Policy(
        memory_size=args.memory_size,
        context_size=args.context_size,
        predict_size=args.predict_size,
        device=args.device,
    ).to(args.device)


def build_dataset(args: argparse.Namespace):
    if args.dataset_format == "npz_softfilter":
        npz_dir = args.npz_dir or (args.data[0] if args.data else "")
        return NpzSoftFilterDataset(
            npz_dir=npz_dir,
            memory_size=args.memory_size,
            context_size=args.context_size,
            predict_size=args.predict_size,
            weight_exponent=args.weight_exponent,
        )
    if args.dataset_format == "interndata_n1":
        return InternDataN1TarDataset(
            args.data,
            memory_size=args.memory_size,
            context_size=args.context_size,
            predict_size=args.predict_size,
            depth_scale=args.depth_scale,
            step_stride=args.step_stride,
            max_episodes_per_tar=args.max_episodes_per_tar,
            episode_cache_dir=args.episode_cache_dir or None,
            index_cache_dir=args.index_cache_dir or None,
            target_camera_height=args.target_camera_height,
            target_camera_pitch_deg=args.target_camera_pitch_deg,
            camera_height_tol=args.camera_height_tol,
            camera_pitch_tol_deg=args.camera_pitch_tol_deg,
        )
    return TartanGroundDataset(
        args.data,
        memory_size=args.memory_size,
        context_size=args.context_size,
        predict_size=args.predict_size,
        step_stride=args.step_stride,
        max_episodes_per_tar=args.max_episodes_per_tar,
        episode_cache_dir=args.episode_cache_dir or None,
        target_camera_height=args.target_camera_height,
        target_camera_pitch_deg=args.target_camera_pitch_deg,
        camera_height_tol=args.camera_height_tol,
        camera_pitch_tol_deg=args.camera_pitch_tol_deg,
    )


def freeze_for_stage1(model: LoGoPlanner_Policy, train_rgbd_encoder: bool, stage1_train_scope: str) -> int:
    for p in model.parameters():
        p.requires_grad_(False)

    if stage1_train_scope == "full_state_encoder":
        for p in model.state_encoder.parameters():
            p.requires_grad_(True)
    else:
        # Paper-style Stage1: tune geometry decoder + task-specific heads.
        state_encoder = model.state_encoder
        train_module_names = [
            "decoder",
            "point_decoder",
            "camera_decoder",
            "world_point_decoder",
            "point_head",
            "camera_head",
            "world_point_head",
            "fusion_head",
            "wp_head",
            "former_query",
            "former_pe",
            "former_net",
            "state_layer",
            "state_compressor",
            "scene_layer",
            "scene_compressor",
        ]
        for module_name in train_module_names:
            module = getattr(state_encoder, module_name, None)
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad_(True)

    if train_rgbd_encoder:
        for p in model.rgbd_encoder.parameters():
            p.requires_grad_(True)

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def world_lambda_for_step(args: argparse.Namespace, global_step: int) -> float:
    base = float(args.lambda_world)
    warmup_steps = max(int(args.world_warmup_steps), 0)
    if base <= 0.0 or warmup_steps <= 0:
        return base
    start = max(int(args.world_warmup_start_step), 0)
    if global_step < start:
        return 0.0
    progress = min(1.0, float(global_step - start + 1) / float(warmup_steps))
    return base * progress


def forward_stage1_loss(model: LoGoPlanner_Policy, batch: dict, args: argparse.Namespace, global_step: int) -> dict[str, torch.Tensor]:
    def safe_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        finite_mask = torch.isfinite(pred) & torch.isfinite(target)
        if not finite_mask.any():
            return torch.zeros((), device=pred.device, dtype=pred.dtype)
        diff = (pred - target)[finite_mask]
        return torch.mean(diff * diff)

    _, geom_outputs = model.state_encoder(batch["context_rgbd"][..., :3], batch["context_rgbd"][..., 3:4])
    camera_poses, local_points, world_points = geom_outputs

    total_loss = torch.zeros((), device=batch["context_rgbd"].device)
    losses: dict[str, torch.Tensor] = {}

    if args.lambda_camera > 0.0 and "target_camera_pose" in batch:
        loss_camera = safe_mse(camera_poses, batch["target_camera_pose"])
        total_loss = total_loss + args.lambda_camera * loss_camera
        losses["loss_camera"] = loss_camera

    if args.lambda_local > 0.0 and "target_local_points" in batch:
        local_pred = local_points
        local_target = batch["target_local_points"]
        local_scale = float(args.local_loss_clip) if args.local_loss_clip > 0.0 else 20.0
        local_scale = max(local_scale, 1e-6)
        local_pred = torch.clamp(local_pred, min=-local_scale, max=local_scale)
        local_target = torch.clamp(local_target, min=-local_scale, max=local_scale)
        local_pred_n = local_pred / local_scale
        local_target_n = local_target / local_scale
        loss_local = F.smooth_l1_loss(local_pred_n, local_target_n, beta=max(args.local_loss_beta, 1e-6))
        if args.local_loss_backprop_cap > 0.0:
            loss_local = torch.clamp(loss_local, max=float(args.local_loss_backprop_cap))
        total_loss = total_loss + args.lambda_local * loss_local
        losses["loss_local"] = loss_local

    lambda_world_eff = world_lambda_for_step(args, global_step)
    losses["lambda_world_eff"] = torch.tensor(lambda_world_eff, device=total_loss.device)
    if lambda_world_eff > 0.0 and "target_world_points" in batch:
        world_pred = world_points
        world_target = batch["target_world_points"]
        scale = float(args.world_loss_clip) if args.world_loss_clip > 0.0 else 20.0
        scale = max(scale, 1e-6)
        # Keep prediction/target in the same bounded metric range.
        # Clipping only target can leave extreme predictions (e.g., expm1 saturation)
        # dominating world loss and pinning loss_world_used at cap.
        world_pred = torch.clamp(world_pred, min=-scale, max=scale)
        world_target = torch.clamp(world_target, min=-scale, max=scale)
        # Normalize then use SmoothL1 so large residuals keep non-zero gradient.
        world_pred_n = world_pred / scale
        world_target_n = world_target / scale
        loss_world = F.smooth_l1_loss(world_pred_n, world_target_n, beta=max(args.world_loss_beta, 1e-6))
        if args.world_loss_backprop_cap > 0.0:
            loss_world_used = torch.clamp(loss_world, max=float(args.world_loss_backprop_cap))
        else:
            loss_world_used = loss_world
        total_loss = total_loss + lambda_world_eff * loss_world_used
        losses["loss_world"] = loss_world
        losses["loss_world_used"] = loss_world_used

    losses["loss"] = total_loss
    return losses


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = build_dataset(args)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "drop_last": False,
        "pin_memory": args.device.startswith("cuda"),
    }
    if isinstance(dataset, NpzSoftFilterDataset):
        loader_kwargs["sampler"] = dataset.weighted_sampler()
    else:
        loader_kwargs["shuffle"] = True
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(**loader_kwargs)

    model = build_model(args)
    print(
        json.dumps(
            {
                "stage1_config": {
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "stage1_train_scope": args.stage1_train_scope,
                    "lambda_camera": args.lambda_camera,
                    "lambda_local": args.lambda_local,
                    "lambda_world": args.lambda_world,
                    "local_loss_clip": args.local_loss_clip,
                    "local_loss_beta": args.local_loss_beta,
                    "local_loss_backprop_cap": args.local_loss_backprop_cap,
                    "world_loss_clip": args.world_loss_clip,
                    "world_loss_beta": args.world_loss_beta,
                    "world_loss_backprop_cap": args.world_loss_backprop_cap,
                    "world_warmup_start_step": args.world_warmup_start_step,
                    "world_warmup_steps": args.world_warmup_steps,
                }
            }
        ),
        flush=True,
    )

    if args.init_checkpoint:
        missing_keys, unexpected_keys = load_weights_into_model(model, args.init_checkpoint, map_location=args.device, strict=False)
        if missing_keys or unexpected_keys:
            print(json.dumps({"init_checkpoint": args.init_checkpoint, "missing_keys": missing_keys, "unexpected_keys": unexpected_keys}), flush=True)

    trainable_params = freeze_for_stage1(
        model,
        train_rgbd_encoder=args.train_rgbd_encoder,
        stage1_train_scope=args.stage1_train_scope,
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.device.startswith("cuda"))

    wandb_run = None
    if args.wandb:
        if args.wandb_mode:
            os.environ["WANDB_MODE"] = args.wandb_mode
        try:
            import wandb

            wandb_kwargs = {"project": args.wandb_project, "config": vars(args)}
            if args.wandb_entity:
                wandb_kwargs["entity"] = args.wandb_entity
            if args.wandb_run_name:
                wandb_kwargs["name"] = args.wandb_run_name
            wandb_run = wandb.init(**wandb_kwargs)
        except Exception as exc:
            print(json.dumps({"wandb_init_error": str(exc)}), flush=True)
            wandb_run = None

    start_step = 0
    if args.resume:
        missing_keys, unexpected_keys = load_weights_into_model(model, args.resume, map_location=args.device, strict=False)
        state = load_checkpoint_payload(args.resume, map_location=args.device)
        resume_lrs = []
        if isinstance(state, dict) and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
            resume_lrs = [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups]
            for pg in optimizer.param_groups:
                pg["lr"] = float(args.lr)
                pg["weight_decay"] = float(args.weight_decay)
        start_step = int(state.get("step", 0)) if isinstance(state, dict) else 0
        if resume_lrs:
            print(
                json.dumps(
                    {
                        "resume_optimizer_lrs_before_override": resume_lrs,
                        "resume_optimizer_lrs_after_override": [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups],
                        "resume_weight_decay_after_override": [float(pg.get("weight_decay", 0.0)) for pg in optimizer.param_groups],
                    }
                ),
                flush=True,
            )
        if missing_keys or unexpected_keys:
            print(json.dumps({"resume": args.resume, "missing_keys": missing_keys, "unexpected_keys": unexpected_keys}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    global_step = start_step
    stop_training = False
    terminate_requested = {"flag": False}
    signal_checkpoint_saved = False

    def save_checkpoint(path: Path) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step, "args": vars(args), "stage": "stage1"}, path)
        print(f"saved checkpoint to {path}", flush=True)

    def handle_termination(_signum: int, _frame) -> None:
        terminate_requested["flag"] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handle_termination)
        except Exception:
            pass

    try:
        for epoch in range(args.epochs):
            model.train()
            for batch in loader:
                if terminate_requested["flag"]:
                    stop_training = True
                    break
                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop_training = True
                    break

                batch = move_to_device(batch, args.device)
                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=args.device.startswith("cuda")):
                    loss_dict = forward_stage1_loss(model, batch, args, global_step)
                    loss = loss_dict["loss"]

                if not torch.isfinite(loss):
                    if global_step % args.log_every == 0:
                        print(json.dumps({"step": global_step, "stage": 1, "skip_reason": "non_finite_loss"}), flush=True)
                    global_step += 1
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.grad_clip)
                grad_norm_tensor = grad_norm if torch.is_tensor(grad_norm) else torch.tensor(float(grad_norm), device=args.device)
                if not torch.isfinite(grad_norm_tensor):
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    if global_step % args.log_every == 0:
                        print(json.dumps({"step": global_step, "stage": 1, "skip_reason": "non_finite_grad_norm"}), flush=True)
                    global_step += 1
                    continue
                scaler.step(optimizer)
                scaler.update()

                if global_step % args.log_every == 0:
                    metrics = {"step": global_step, "epoch": epoch, "stage": 1, "trainable_params": float(trainable_params)}
                    metrics.update({k: float(v.detach().item()) for k, v in loss_dict.items()})
                    metrics["lr"] = float(optimizer.param_groups[0]["lr"])
                    metrics["grad_norm"] = float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)

                    with torch.no_grad():
                        param_sq = 0.0
                        param_count = 0
                        max_abs = 0.0
                        for p in model.parameters():
                            if p.numel() == 0:
                                continue
                            d = p.detach().float()
                            param_sq += float((d * d).sum().item())
                            param_count += int(d.numel())
                            max_abs = max(max_abs, float(d.abs().max().item()))
                        if param_count > 0:
                            metrics["weight_rms"] = math.sqrt(param_sq / param_count)
                            metrics["weight_abs_max"] = max_abs

                    print(json.dumps(metrics), flush=True)
                    if wandb_run is not None:
                        wandb_run.log(metrics, step=global_step)

                if global_step > 0 and global_step % args.save_every == 0:
                    save_checkpoint(args.output.with_name(f"{args.output.stem}_step{global_step}{args.output.suffix}"))

                global_step += 1

                if terminate_requested["flag"] and not signal_checkpoint_saved:
                    save_checkpoint(args.output.with_name(f"{args.output.stem}_signal_step{global_step}{args.output.suffix}"))
                    signal_checkpoint_saved = True
                    stop_training = True
                    break

            if stop_training:
                break
    except KeyboardInterrupt:
        terminate_requested["flag"] = True

    if terminate_requested["flag"] and not signal_checkpoint_saved:
        save_checkpoint(args.output.with_name(f"{args.output.stem}_signal_step{global_step}{args.output.suffix}"))

    save_checkpoint(args.output)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
