#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from fluo_seg_training.common import (
    DEFAULT_DATA_ROOT,
    configure_torch_threads,
    parse_csv,
    parse_patch_size,
    pick_device,
    seed_everything,
)
from fluo_seg_training.data import FluoPatchDataset, collect_records, collate_patches
from fluo_seg_training.model import UNet3D, dice_score, segmentation_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train foreground/contour U-Net for Fluo-N3DH-CE.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-positions", default="01")
    parser.add_argument("--val-positions", default="02")
    parser.add_argument("--output-dir", type=Path, default=Path("fluo_segmentation_training/runs/fluo_01_to_02"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patch-size", default="16,128,128")
    parser.add_argument("--samples-per-epoch", type=int, default=2048)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--boundary-dilation", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="Resume model and optimizer state from a checkpoint.")
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="When resuming, load model weights but start a fresh optimizer.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    threads = configure_torch_threads(args.torch_threads or None)
    device = pick_device(args.device)
    patch_size = parse_patch_size(args.patch_size)

    train_records = collect_records(args.data_root, parse_csv(args.train_positions))
    val_records = collect_records(args.data_root, parse_csv(args.val_positions))

    train_dataset = FluoPatchDataset(
        train_records,
        patch_size=patch_size,
        samples_per_epoch=args.samples_per_epoch,
        boundary_dilation=args.boundary_dilation,
    )
    val_dataset = FluoPatchDataset(
        val_records,
        patch_size=patch_size,
        samples_per_epoch=max(args.val_batches * args.batch_size, args.batch_size),
        boundary_dilation=args.boundary_dilation,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_patches,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_patches,
        pin_memory=device.type == "cuda",
    )

    model = UNet3D(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    start_step = 0

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint.get("step", 0))
        if not args.reset_optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
            move_optimizer_state(optimizer, device)
        if start_step >= args.steps:
            raise SystemExit(
                f"Resume checkpoint is already at step {start_step}; "
                f"--steps must be larger than that."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "data_root": str(args.data_root),
        "train_positions": parse_csv(args.train_positions),
        "val_positions": parse_csv(args.val_positions),
        "patch_size": patch_size,
        "base_channels": args.base_channels,
        "boundary_dilation": args.boundary_dilation,
        "device": str(device),
        "torch_threads": threads,
        "train_frames": len(train_records),
        "val_frames": len(val_records),
        "resume_from": str(args.resume) if args.resume else None,
        "resume_step": start_step,
        "reset_optimizer": args.reset_optimizer,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"device={device} torch_threads={threads}")
    print(f"train frames={len(train_records)} val frames={len(val_records)} output={args.output_dir}")
    if args.resume is not None:
        print(f"resumed from {args.resume} at step {start_step}")

    train_iter = iter(train_loader)
    progress = tqdm(range(start_step + 1, args.steps + 1), desc="training")
    best_val_loss = float("inf")
    best_boundary_dice = float("-inf")
    for step in progress:
        try:
            images, targets = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, targets = next(train_iter)

        model.train()
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        if device.type == "mps":
            loss = segmentation_loss(logits.cpu(), targets.cpu())
        else:
            loss = segmentation_loss(logits, targets)
        loss.backward()
        optimizer.step()

        progress.set_postfix(loss=f"{loss.item():.4f}")

        if step % args.val_every == 0 or step == args.steps:
            val_loss, val_dice = validate(model, val_loader, device, args.val_batches)
            print(
                f"step={step} val_loss={val_loss:.4f} "
                f"foreground_dice={val_dice[0]:.4f} boundary_dice={val_dice[1]:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metadata = {
                    **metadata,
                    "best_step": step,
                    "best_val_loss": val_loss,
                    "best_foreground_dice": val_dice[0],
                    "best_boundary_dice": val_dice[1],
                }
                save_checkpoint(
                    args.output_dir / "checkpoint_best.pt",
                    model,
                    optimizer,
                    step,
                    best_metadata,
                )
            if val_dice[1] > best_boundary_dice:
                best_boundary_dice = val_dice[1]
                best_boundary_metadata = {
                    **metadata,
                    "best_step": step,
                    "best_val_loss": val_loss,
                    "best_foreground_dice": val_dice[0],
                    "best_boundary_dice": val_dice[1],
                    "best_metric": "boundary_dice",
                }
                save_checkpoint(
                    args.output_dir / "checkpoint_best_boundary.pt",
                    model,
                    optimizer,
                    step,
                    best_boundary_metadata,
                )

        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:06d}.pt", model, optimizer, step, metadata)
            save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, step, metadata)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    batches: int,
) -> tuple[float, list[float]]:
    model.eval()
    total_loss = 0.0
    total_dice = torch.zeros(2, device=device)
    used = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        # MPS can produce unstable reductions for validation metrics on some
        # PyTorch/macOS combinations. The model still runs on the selected
        # device; only cheap metrics move to CPU.
        logits_cpu = logits.detach().cpu()
        targets_cpu = targets.detach().cpu()
        total_loss += float(segmentation_loss(logits_cpu, targets_cpu).item())
        total_dice += dice_score(logits_cpu, targets_cpu).to(device)
        used += 1
        if used >= batches:
            break
    if used == 0:
        return 0.0, [0.0, 0.0]
    dice = (total_dice / used).detach().cpu().tolist()
    return total_loss / used, [float(dice[0]), float(dice[1])]


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    metadata: dict,
) -> None:
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metadata": metadata,
        },
        path,
    )
    print(f"wrote {path}")


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


if __name__ == "__main__":
    main()
