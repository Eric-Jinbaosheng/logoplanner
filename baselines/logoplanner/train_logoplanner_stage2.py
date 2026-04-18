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
from Pi3.pi3.models.layers.transformer_head import TransformerDecoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoGoPlanner Stage2 (diffusion) training.")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--dataset-format", type=str, default="interndata_n1", choices=["interndata_n1", "tartanground", "npz_softfilter"])
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--stage1-checkpoint", type=str, default="", help="Checkpoint from stage1 geometry training.")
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
    parser.add_argument("--manifest-name", type=str, default="manifest.pkl", help="Manifest file name in npz_dir.")
    parser.add_argument("--weight-exponent", type=float, default=1.0)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)

    parser.add_argument("--lambda-noise", type=float, default=1.0)
    parser.add_argument("--lambda-camera", type=float, default=0.0)
    parser.add_argument("--lambda-local", type=float, default=0.0)
    parser.add_argument("--lambda-world", type=float, default=0.0)
    parser.add_argument("--lambda-value", type=float, default=0.0)
    parser.add_argument("--lact-inner-steps", type=int, default=1)

    parser.add_argument("--distill-teacher-checkpoint", type=str, default="")
    parser.add_argument("--lambda-distill-camera", type=float, default=0.0)
    parser.add_argument("--lambda-distill-local", type=float, default=0.0)
    parser.add_argument("--lambda-distill-world", type=float, default=0.0)
    parser.add_argument("--lambda-distill-state", type=float, default=0.0)
    parser.add_argument("--lambda-distill-unify", type=float, default=0.0)

    parser.add_argument("--freeze-state-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-rgbd-encoder", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="logoplanner-stage2")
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


def set_lact_inner_steps(model: LoGoPlanner_Policy, inner_steps: int) -> None:
    for module in model.modules():
        if hasattr(module, "set_inner_steps"):
            module.set_inner_steps(inner_steps)


def build_dataset(args: argparse.Namespace):
    if args.dataset_format == "npz_softfilter":
        npz_dir = args.npz_dir or (args.data[0] if args.data else "")
        return NpzSoftFilterDataset(
            npz_dir=npz_dir,
            memory_size=args.memory_size,
            context_size=args.context_size,
            predict_size=args.predict_size,
            manifest_name=args.manifest_name,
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


def build_transformer_teacher(args: argparse.Namespace) -> LoGoPlanner_Policy | None:
    if not args.distill_teacher_checkpoint:
        return None

    teacher = build_model(args)
    state_encoder = teacher.state_encoder
    state_encoder.point_decoder = TransformerDecoder(
        in_dim=2 * state_encoder.dec_embed_dim,
        dec_embed_dim=1024,
        dec_num_heads=16,
        out_dim=1024,
        rope=state_encoder.rope,
    )
    state_encoder.camera_decoder = TransformerDecoder(
        in_dim=2 * state_encoder.dec_embed_dim,
        dec_embed_dim=1024,
        dec_num_heads=16,
        out_dim=512,
        rope=state_encoder.rope,
    )
    missing_keys, unexpected_keys = load_weights_into_model(
        teacher,
        args.distill_teacher_checkpoint,
        map_location=args.device,
        strict=False,
    )
    if missing_keys or unexpected_keys:
        print(
            json.dumps(
                {
                    "distill_teacher_checkpoint": args.distill_teacher_checkpoint,
                    "missing_keys": missing_keys,
                    "unexpected_keys": unexpected_keys,
                }
            ),
            flush=True,
        )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def freeze_for_stage2(model: LoGoPlanner_Policy, freeze_state_encoder: bool, freeze_rgbd_encoder: bool) -> int:
    if freeze_state_encoder:
        for p in model.state_encoder.parameters():
            p.requires_grad_(False)
    if freeze_rgbd_encoder:
        for p in model.rgbd_encoder.parameters():
            p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def encode_condition(model: LoGoPlanner_Policy, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    memory_rgbd = batch["memory_rgbd"]
    context_rgbd = batch["context_rgbd"]
    start_goal = batch["start_goal"]

    rgbd_embed = model.rgbd_encoder(memory_rgbd[..., :3], memory_rgbd[:, -1, ..., 3:4])
    state_outputs, geom_outputs = model.state_encoder(context_rgbd[..., :3], context_rgbd[..., 3:4])
    _, state_token, scene_token = state_outputs
    camera_poses, local_points, world_points = geom_outputs

    startgoal_embed = model.start_encoder(start_goal).unsqueeze(1)
    unify_token = torch.cat([state_token, scene_token], dim=1)
    state_embed = model.state_decoder(torch.cat([state_token, startgoal_embed], dim=1))

    aux = {
        "camera_poses": camera_poses,
        "local_points": local_points,
        "world_points": world_points,
    }
    return rgbd_embed, state_embed, unify_token, aux


def forward_stage2_loss(
    model: LoGoPlanner_Policy,
    batch: dict,
    args: argparse.Namespace,
    teacher_model: LoGoPlanner_Policy | None = None,
) -> dict[str, torch.Tensor]:
    rgbd_embed, state_embed, unify_token, aux = encode_condition(model, batch)
    target_traj = batch["target_traj"]

    timestep = torch.randint(
        low=0,
        high=model.noise_scheduler.config.num_train_timesteps,
        size=(1,),
        device=target_traj.device,
    )
    noise = torch.randn_like(target_traj)
    noisy_traj = model.noise_scheduler.add_noise(target_traj, noise, timestep.repeat(target_traj.shape[0]))
    pred_noise = model.predict_noise(noisy_traj, timestep, state_embed, rgbd_embed, unify_token)
    loss_noise = F.mse_loss(pred_noise, noise)

    total_loss = args.lambda_noise * loss_noise
    losses: dict[str, torch.Tensor] = {
        "loss": total_loss,
        "loss_noise": loss_noise,
    }

    if args.lambda_camera > 0.0 and "target_camera_pose" in batch:
        loss_camera = F.mse_loss(aux["camera_poses"], batch["target_camera_pose"])
        total_loss = total_loss + args.lambda_camera * loss_camera
        losses["loss_camera"] = loss_camera

    if args.lambda_local > 0.0 and "target_local_points" in batch:
        loss_local = F.mse_loss(aux["local_points"], batch["target_local_points"])
        total_loss = total_loss + args.lambda_local * loss_local
        losses["loss_local"] = loss_local

    if args.lambda_world > 0.0 and "target_world_points" in batch:
        loss_world = F.mse_loss(aux["world_points"], batch["target_world_points"])
        total_loss = total_loss + args.lambda_world * loss_world
        losses["loss_world"] = loss_world

    if args.lambda_value > 0.0 and "target_value" in batch:
        pred_value = model.predict_critic(target_traj, rgbd_embed, unify_token)
        loss_value = F.mse_loss(pred_value, batch["target_value"].view_as(pred_value))
        total_loss = total_loss + args.lambda_value * loss_value
        losses["loss_value"] = loss_value

    if teacher_model is not None and (
        args.lambda_distill_camera > 0.0
        or args.lambda_distill_local > 0.0
        or args.lambda_distill_world > 0.0
        or args.lambda_distill_state > 0.0
        or args.lambda_distill_unify > 0.0
    ):
        with torch.no_grad():
            _, teacher_state_embed, teacher_unify_token, teacher_aux = encode_condition(teacher_model, batch)

        if args.lambda_distill_camera > 0.0:
            loss_distill_camera = F.mse_loss(aux["camera_poses"], teacher_aux["camera_poses"])
            total_loss = total_loss + args.lambda_distill_camera * loss_distill_camera
            losses["loss_distill_camera"] = loss_distill_camera

        if args.lambda_distill_local > 0.0:
            loss_distill_local = F.mse_loss(aux["local_points"], teacher_aux["local_points"])
            total_loss = total_loss + args.lambda_distill_local * loss_distill_local
            losses["loss_distill_local"] = loss_distill_local

        if args.lambda_distill_world > 0.0:
            loss_distill_world = F.mse_loss(aux["world_points"], teacher_aux["world_points"])
            total_loss = total_loss + args.lambda_distill_world * loss_distill_world
            losses["loss_distill_world"] = loss_distill_world

        if args.lambda_distill_state > 0.0:
            loss_distill_state = F.mse_loss(state_embed, teacher_state_embed)
            total_loss = total_loss + args.lambda_distill_state * loss_distill_state
            losses["loss_distill_state"] = loss_distill_state

        if args.lambda_distill_unify > 0.0:
            loss_distill_unify = F.mse_loss(unify_token, teacher_unify_token)
            total_loss = total_loss + args.lambda_distill_unify * loss_distill_unify
            losses["loss_distill_unify"] = loss_distill_unify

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
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(**loader_kwargs)

    model = build_model(args)
    set_lact_inner_steps(model, args.lact_inner_steps)

    init_ckpt = args.init_checkpoint or args.stage1_checkpoint
    if init_ckpt:
        missing_keys, unexpected_keys = load_weights_into_model(model, init_ckpt, map_location=args.device, strict=False)
        if missing_keys or unexpected_keys:
            print(json.dumps({"init_checkpoint": init_ckpt, "missing_keys": missing_keys, "unexpected_keys": unexpected_keys}), flush=True)

    trainable_params = freeze_for_stage2(
        model,
        freeze_state_encoder=args.freeze_state_encoder,
        freeze_rgbd_encoder=args.freeze_rgbd_encoder,
    )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.device.startswith("cuda"))
    teacher_model = build_transformer_teacher(args)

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
        if isinstance(state, dict) and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0)) if isinstance(state, dict) else 0
        if missing_keys or unexpected_keys:
            print(json.dumps({"resume": args.resume, "missing_keys": missing_keys, "unexpected_keys": unexpected_keys}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    global_step = start_step
    stop_training = False
    terminate_requested = {"flag": False}
    signal_checkpoint_saved = False

    def save_checkpoint(path: Path) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step, "args": vars(args), "stage": "stage2"}, path)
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
                    loss_dict = forward_stage2_loss(model, batch, args, teacher_model=teacher_model)
                    loss = loss_dict["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                if global_step % args.log_every == 0:
                    metrics = {
                        "step": global_step,
                        "epoch": epoch,
                        "stage": 2,
                        "trainable_params": float(trainable_params),
                        "freeze_state_encoder": int(args.freeze_state_encoder),
                        "freeze_rgbd_encoder": int(args.freeze_rgbd_encoder),
                    }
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
