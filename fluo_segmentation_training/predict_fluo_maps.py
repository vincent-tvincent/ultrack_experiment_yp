#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch
from tqdm import tqdm

from fluo_seg_training.common import (
    DEFAULT_DATA_ROOT,
    configure_torch_threads,
    list_frames,
    normalize_raw,
    pad_to_shape,
    parse_csv,
    parse_frames,
    parse_patch_size,
    pick_device,
)
from fluo_seg_training.model import UNet3D


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Fluo-N3DH-CE foreground/contour maps.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--positions", default="01")
    parser.add_argument("--frames", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fluo_unet_maps"))
    parser.add_argument("--patch-size", default=None)
    parser.add_argument("--overlap", default="4,32,32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()

    threads = configure_torch_threads(args.torch_threads or None)
    device = pick_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    metadata = checkpoint.get("metadata", {})
    patch_size = parse_patch_size(args.patch_size) if args.patch_size else tuple(metadata.get("patch_size", (16, 128, 128)))
    overlap = parse_patch_size(args.overlap)
    base_channels = int(metadata.get("base_channels", 16))

    model = UNet3D(base_channels=base_channels)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    print(f"device={device} torch_threads={threads} patch_size={patch_size} overlap={overlap}")

    for position in parse_csv(args.positions):
        raw_dir = args.data_root / position
        frames = parse_frames(args.frames, list_frames(raw_dir))
        foreground_dir = args.output_dir / position / "foreground"
        contours_dir = args.output_dir / position / "contours"
        foreground_dir.mkdir(parents=True, exist_ok=True)
        contours_dir.mkdir(parents=True, exist_ok=True)

        for frame in tqdm(frames, desc=f"predict {position}"):
            raw = tifffile.imread(raw_dir / f"t{frame:03d}.tif")
            foreground, contours = predict_volume(model, raw, patch_size, overlap, device)
            imwrite_float(foreground_dir / f"t{frame:03d}.tif", foreground, args.compress)
            imwrite_float(contours_dir / f"t{frame:03d}.tif", contours, args.compress)


@torch.no_grad()
def predict_volume(
    model: torch.nn.Module,
    raw: np.ndarray,
    patch_size: tuple[int, int, int],
    overlap: tuple[int, int, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    original_shape = raw.shape
    raw = pad_to_shape(raw, patch_size, mode="edge")
    padded_shape = raw.shape

    sums = np.zeros((2, *padded_shape), dtype=np.float32)
    counts = np.zeros(padded_shape, dtype=np.float32)

    for slices in iter_slices(padded_shape, patch_size, overlap):
        patch = normalize_raw(raw[slices])[None, None, ...]
        tensor = torch.from_numpy(patch).to(device)
        probs = torch.sigmoid(model(tensor))[0].detach().cpu().numpy().astype(np.float32, copy=False)
        sums[(slice(None), *slices)] += probs
        counts[slices] += 1.0

    counts = np.maximum(counts, 1.0)
    probs = sums / counts[None, ...]
    crop = tuple(slice(0, size) for size in original_shape)
    foreground = probs[(0, *crop)]
    contours = probs[(1, *crop)]
    return foreground, contours


def iter_slices(
    shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    overlap: tuple[int, int, int],
) -> list[tuple[slice, slice, slice]]:
    starts_by_axis = []
    for size, patch, ov in zip(shape, patch_size, overlap, strict=True):
        if ov >= patch:
            raise ValueError("--overlap values must be smaller than --patch-size values")
        stride = patch - ov
        starts = list(range(0, max(size - patch, 0) + 1, stride))
        last = max(size - patch, 0)
        if starts[-1] != last:
            starts.append(last)
        starts_by_axis.append(starts)

    return [
        (slice(z, z + patch_size[0]), slice(y, y + patch_size[1]), slice(x, x + patch_size[2]))
        for z in starts_by_axis[0]
        for y in starts_by_axis[1]
        for x in starts_by_axis[2]
    ]


def imwrite_float(path: Path, image: np.ndarray, compress: bool) -> None:
    kwargs = {"compression": "zlib"} if compress else {}
    tifffile.imwrite(path, image.astype(np.float32, copy=False), **kwargs)


if __name__ == "__main__":
    main()
