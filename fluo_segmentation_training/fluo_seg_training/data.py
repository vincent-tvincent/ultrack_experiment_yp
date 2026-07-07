from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from .common import list_frames, normalize_raw, pad_to_shape
from .targets import make_targets


@dataclass(frozen=True)
class FrameRecord:
    position: str
    frame: int
    raw_path: Path
    seg_path: Path


def collect_records(data_root: Path, positions: list[str]) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    for position in positions:
        raw_dir = data_root / position
        seg_dir = data_root / f"{position}_ST" / "SEG"
        if not raw_dir.exists():
            raise FileNotFoundError(f"raw directory not found: {raw_dir}")
        if not seg_dir.exists():
            raise FileNotFoundError(f"SEG directory not found: {seg_dir}")
        for frame in list_frames(raw_dir):
            raw_path = raw_dir / f"t{frame:03d}.tif"
            seg_path = seg_dir / f"man_seg{frame:03d}.tif"
            if seg_path.exists():
                records.append(FrameRecord(position, frame, raw_path, seg_path))
    if not records:
        raise RuntimeError(f"no raw/SEG frame pairs found in {data_root} for {positions}")
    return records


class FluoPatchDataset(Dataset):
    def __init__(
        self,
        records: list[FrameRecord],
        patch_size: tuple[int, int, int],
        samples_per_epoch: int,
        foreground_probability: float = 0.85,
        boundary_dilation: int = 1,
    ) -> None:
        self.records = records
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.foreground_probability = foreground_probability
        self.boundary_dilation = boundary_dilation

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = random.choice(self.records)
        raw = tifffile.imread(record.raw_path)
        seg = tifffile.imread(record.seg_path)

        raw = pad_to_shape(raw, self.patch_size, mode="edge")
        seg = pad_to_shape(seg, self.patch_size, mode="constant")

        slices = self._sample_slices(seg)
        raw_patch = raw[slices]
        seg_patch = seg[slices]

        image = normalize_raw(raw_patch)[None, ...]
        target = make_targets(seg_patch, boundary_dilation=self.boundary_dilation)

        return torch.from_numpy(image), torch.from_numpy(target)

    def _sample_slices(self, seg: np.ndarray) -> tuple[slice, slice, slice]:
        shape = seg.shape
        patch = self.patch_size
        if random.random() < self.foreground_probability and np.any(seg > 0):
            coords = np.argwhere(seg > 0)
            center = coords[random.randrange(len(coords))]
        else:
            center = np.array([random.randrange(size) for size in shape])

        starts = []
        for coord, size, patch_size in zip(center, shape, patch, strict=True):
            low = max(0, int(coord) - patch_size // 2)
            high = min(low, size - patch_size)
            starts.append(max(0, high))
        return tuple(slice(start, start + size) for start, size in zip(starts, patch, strict=True))


def collate_patches(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    images, targets = zip(*batch, strict=True)
    return torch.stack(images, dim=0), torch.stack(targets, dim=0)
