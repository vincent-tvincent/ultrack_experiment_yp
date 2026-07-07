from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


DEFAULT_DATA_ROOT = Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE")


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_frames(value: str | None, available: list[int] | None = None) -> list[int]:
    if value is None:
        if available is None:
            raise ValueError("available frames are required when --frames is omitted")
        return available

    frames: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            frames.update(range(int(start_s), int(end_s) + 1))
        else:
            frames.add(int(part))
    return sorted(frames)


def list_frames(position_dir: Path) -> list[int]:
    frames = []
    for path in position_dir.glob("t*.tif"):
        if path.name.startswith("._"):
            continue
        frames.append(int(path.stem[1:]))
    return sorted(frames)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_threads(num_threads: int | None = None) -> int:
    threads = num_threads or os.cpu_count() or 1
    torch.set_num_threads(threads)
    return threads


def pick_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_patch_size(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part) for part in value.split(","))
    if len(parts) != 3:
        raise ValueError("--patch-size must be formatted as z,y,x")
    return parts


def normalize_raw(raw: np.ndarray, lower: float = 1.0, upper: float = 99.8) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    lo, hi = np.percentile(raw, [lower, upper])
    if hi <= lo:
        return np.zeros_like(raw, dtype=np.float32)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)


def pad_to_shape(array: np.ndarray, shape: tuple[int, int, int], mode: str = "constant") -> np.ndarray:
    pad_width = []
    for current, target in zip(array.shape, shape, strict=True):
        missing = max(0, target - current)
        before = missing // 2
        after = missing - before
        pad_width.append((before, after))
    if not any(before or after for before, after in pad_width):
        return array
    return np.pad(array, pad_width, mode=mode)
