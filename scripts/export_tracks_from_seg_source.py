#!/usr/bin/env python3
"""Export persistent tracks directly from CTC-style SEG label volumes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm


def parse_lineage(path: Path | None) -> dict[int, dict[str, int]]:
    if path is None or not path.exists():
        return {}
    rows: dict[int, dict[str, int]] = {}
    with path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            track_id, start, end, parent = map(int, stripped.split())
            rows[track_id] = {"start": start, "end": end, "parent": parent}
    return rows


def label_centroids(labels: np.ndarray) -> pd.DataFrame:
    flat = labels.ravel()
    ids = np.unique(flat)
    ids = ids[ids != 0].astype(np.int64)
    if ids.size == 0:
        return pd.DataFrame(columns=["track_id", "z", "y", "x", "area"])

    z, y, x = np.indices(labels.shape, sparse=False)
    max_id = int(ids.max())
    counts = np.bincount(flat, minlength=max_id + 1).astype(np.float64)
    sums_z = np.bincount(flat, weights=z.ravel(), minlength=max_id + 1)
    sums_y = np.bincount(flat, weights=y.ravel(), minlength=max_id + 1)
    sums_x = np.bincount(flat, weights=x.ravel(), minlength=max_id + 1)

    return pd.DataFrame(
        {
            "track_id": ids.astype(int),
            "z": sums_z[ids] / counts[ids],
            "y": sums_y[ids] / counts[ids],
            "x": sums_x[ids] / counts[ids],
            "area": counts[ids].astype(int),
        }
    )


def export_tracks(
    seg_dir: Path,
    output_dir: Path,
    frames: list[int],
    lineage: dict[int, dict[str, int]],
    z_scale: float,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    previous_detection_id: dict[int, int] = {}

    for t in tqdm(frames, desc="Exporting SEG centroids"):
        path = seg_dir / f"man_seg{t:03d}.tif"
        labels = tifffile.imread(path)
        frame = label_centroids(labels)
        frame.insert(1, "t", t)
        frame["id"] = frame["track_id"].astype(int) * 1_000_000 + t
        frame["parent_track_id"] = frame["track_id"].map(
            lambda track_id: lineage.get(int(track_id), {}).get("parent", 0)
        )
        frame["parent_id"] = frame["track_id"].map(
            lambda track_id: previous_detection_id.get(int(track_id), -1)
        )
        for track_id, detection_id in zip(frame["track_id"], frame["id"]):
            previous_detection_id[int(track_id)] = int(detection_id)
        parts.append(frame)

    tracks = pd.concat(parts, ignore_index=True)
    tracks = tracks[
        ["track_id", "t", "z", "y", "x", "id", "parent_track_id", "parent_id", "area"]
    ].sort_values(["t", "track_id"])

    output_dir.mkdir(parents=True, exist_ok=True)
    tracks.to_csv(output_dir / "tracks.csv", index=False)

    tracks_iso = tracks.copy()
    tracks_iso["z"] = tracks_iso["z"] * z_scale
    tracks_iso.to_csv(output_dir / "tracks_isotropic_z7.csv", index=False)

    graph = {
        int(track_id): info["parent"]
        for track_id, info in lineage.items()
        if info.get("parent", 0) > 0 and track_id in set(tracks["track_id"].astype(int))
    }
    with (output_dir / "graph.json").open("w") as fh:
        json.dump({str(k): int(v) for k, v in graph.items()}, fh, indent=2)

    metadata = {
        "seg_dir": str(seg_dir),
        "frames": [min(frames), max(frames)],
        "frame_count": len(frames),
        "coordinate_space": "raw z,y,x pixels",
        "isotropic_z_scale": z_scale,
        "tracks_csv": "tracks.csv",
        "tracks_isotropic_csv": "tracks_isotropic_z7.csv",
        "lineage_source": "provided" if lineage else "none",
    }
    with (output_dir / "run_metadata.json").open("w") as fh:
        json.dump(metadata, fh, indent=2)

    return tracks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seg-dir",
        type=Path,
        default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG"),
    )
    parser.add_argument(
        "--lineage",
        type=Path,
        default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/TRA/man_track.txt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fluo-n3dh-ce-train-st-seg/01"))
    parser.add_argument("--frames", default="0-190")
    parser.add_argument("--z-scale", type=float, default=7.0)
    args = parser.parse_args()

    if "-" in args.frames:
        start_s, end_s = args.frames.split("-", 1)
        frames = list(range(int(start_s), int(end_s) + 1))
    else:
        frames = [int(x) for x in args.frames.split(",") if x]

    lineage = parse_lineage(args.lineage)
    tracks = export_tracks(args.seg_dir, args.output_dir, frames, lineage, args.z_scale)

    print(f"wrote {args.output_dir / 'tracks.csv'}")
    print(f"wrote {args.output_dir / 'tracks_isotropic_z7.csv'}")
    print(f"wrote {args.output_dir / 'graph.json'}")
    print(f"detections={len(tracks):,}")
    print(f"tracks={tracks['track_id'].nunique():,}")
    print(f"frames={tracks['t'].min()}..{tracks['t'].max()} ({tracks['t'].nunique()})")


if __name__ == "__main__":
    main()
