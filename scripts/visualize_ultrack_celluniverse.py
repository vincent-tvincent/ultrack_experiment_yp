#!/usr/bin/env python3
"""Visualize Ultrack CellUniverse outputs on raw TIFF projections."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.animation import FFMpegWriter

matplotlib.use("Agg", force=True)


def parse_frame_range(value: str | None, available: int) -> list[int]:
    if value is None or value == "all":
        return list(range(available))

    frames: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            frames.update(range(start, end + 1))
        else:
            frames.add(int(part))

    return [frame for frame in sorted(frames) if 0 <= frame < available]


def read_projection(path: Path, projection: str) -> np.ndarray:
    image = tifffile.imread(path)
    if image.ndim == 2:
        projected = image
    elif projection == "mean":
        projected = image.mean(axis=0)
    else:
        projected = image.max(axis=0)
    return np.asarray(projected, dtype=np.float32)


def normalize_image(image: np.ndarray, lower: float, upper: float) -> np.ndarray:
    lo, hi = np.percentile(image, [lower, upper])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / (hi - lo), 0, 1)


def color_for_track(track_id: int) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(int(track_id) * 2654435761 % (2**32))
    return (*rng.uniform(0.15, 1.0, size=3), 1.0)


def tracks_by_frame(tracks: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {int(t): frame.copy() for t, frame in tracks.groupby("t", sort=True)}


def write_summary(tracks: pd.DataFrame, output_path: Path) -> None:
    counts = tracks.groupby("t").size()
    durations = tracks.groupby("track_id")["t"].agg(lambda s: int(s.max() - s.min() + 1))
    starts = tracks.groupby("track_id")["t"].min()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(counts.index, counts.values, color="#1f77b4", linewidth=1.8)
    axes[0, 0].set_title("Detections per frame")
    axes[0, 0].set_xlabel("frame")
    axes[0, 0].set_ylabel("selected detections")

    axes[0, 1].hist(durations.values, bins=40, color="#2ca02c")
    axes[0, 1].set_title("Track duration")
    axes[0, 1].set_xlabel("frames")
    axes[0, 1].set_ylabel("tracks")

    axes[1, 0].hist(starts.values, bins=40, color="#ff7f0e")
    axes[1, 0].set_title("Track start frame")
    axes[1, 0].set_xlabel("frame")
    axes[1, 0].set_ylabel("new tracks")

    xy = tracks[["x", "y"]].to_numpy()
    axes[1, 1].scatter(xy[:, 0], xy[:, 1], s=1, alpha=0.18, color="#9467bd")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("All selected centroids")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("y")

    fig.suptitle(f"{len(tracks):,} detections across {tracks['t'].nunique()} frames")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def render_frame(
    ax: plt.Axes,
    image_path: Path,
    frame: int,
    by_frame: dict[int, pd.DataFrame],
    tracks: pd.DataFrame,
    projection: str,
    trail_length: int,
    lower: float,
    upper: float,
) -> None:
    image = normalize_image(read_projection(image_path, projection), lower, upper)
    ax.clear()
    ax.imshow(image, cmap="gray", interpolation="nearest")

    trail_start = max(0, frame - trail_length)
    visible = tracks[(tracks["t"] >= trail_start) & (tracks["t"] <= frame)]
    for track_id, group in visible.groupby("track_id", sort=False):
        group = group.sort_values("t")
        color = color_for_track(int(track_id))
        if len(group) > 1:
            ax.plot(group["x"], group["y"], color=color, linewidth=1.0, alpha=0.55)

    active = by_frame.get(frame)
    if active is not None and not active.empty:
        colors = [color_for_track(int(track_id)) for track_id in active["track_id"]]
        ax.scatter(
            active["x"],
            active["y"],
            s=18,
            c=colors,
            edgecolors="white",
            linewidths=0.25,
            alpha=0.95,
        )

    ax.set_title(f"frame {frame:03d} | {0 if active is None else len(active)} detections")
    ax.set_axis_off()


def render_snapshots(
    output_dir: Path,
    timepoints: list[Path],
    tracks: pd.DataFrame,
    frames: Iterable[int],
    projection: str,
    trail_length: int,
    lower: float,
    upper: float,
) -> list[Path]:
    by_frame = tracks_by_frame(tracks)
    snapshot_dir = output_dir / "visualization_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    for frame in frames:
        render_frame(
            ax,
            timepoints[frame],
            frame,
            by_frame,
            tracks,
            projection,
            trail_length,
            lower,
            upper,
        )
        out = snapshot_dir / f"frame_{frame:03d}.png"
        fig.savefig(out, dpi=140)
        paths.append(out)
    plt.close(fig)
    return paths


def render_movie(
    output_path: Path,
    timepoints: list[Path],
    tracks: pd.DataFrame,
    frames: list[int],
    projection: str,
    trail_length: int,
    lower: float,
    upper: float,
    fps: int,
) -> None:
    by_frame = tracks_by_frame(tracks)
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    writer = FFMpegWriter(fps=fps, metadata={"title": output_path.stem})

    with writer.saving(fig, str(output_path), dpi=130):
        for frame in frames:
            render_frame(
                ax,
                timepoints[frame],
                frame,
                by_frame,
                tracks,
                projection,
                trail_length,
                lower,
                upper,
            )
            writer.grab_frame()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/fluo-n3dh-ce-train/01"),
        help="Directory containing tracks.csv and run_metadata.json.",
    )
    parser.add_argument("--frames", default="all", help="Frame range, e.g. all, 0-50, 0,10,20.")
    parser.add_argument("--snapshot-frames", default="0,50,100,150,190")
    parser.add_argument("--projection", choices=["max", "mean"], default="max")
    parser.add_argument("--trail-length", type=int, default=8)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--lower-percentile", type=float, default=1.0)
    parser.add_argument("--upper-percentile", type=float, default=99.8)
    parser.add_argument("--skip-movie", action="store_true")
    args = parser.parse_args()

    metadata_path = args.output_dir / "run_metadata.json"
    tracks_path = args.output_dir / "tracks.csv"
    with metadata_path.open() as f:
        metadata = json.load(f)

    timepoints = [Path(path) for path in metadata["timepoints"]]
    tracks = pd.read_csv(tracks_path)
    tracks = tracks.sort_values(["t", "track_id"]).reset_index(drop=True)

    frames = parse_frame_range(args.frames, len(timepoints))
    snapshot_frames = parse_frame_range(args.snapshot_frames, len(timepoints))

    viz_dir = args.output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    summary_path = viz_dir / "track_summary.png"
    write_summary(tracks, summary_path)
    print(f"wrote {summary_path}")

    snapshot_paths = render_snapshots(
        viz_dir,
        timepoints,
        tracks,
        snapshot_frames,
        args.projection,
        args.trail_length,
        args.lower_percentile,
        args.upper_percentile,
    )
    for path in snapshot_paths:
        print(f"wrote {path}")

    if not args.skip_movie:
        movie_path = viz_dir / f"tracks_{args.projection}_projection.mp4"
        render_movie(
            movie_path,
            timepoints,
            tracks,
            frames,
            args.projection,
            args.trail_length,
            args.lower_percentile,
            args.upper_percentile,
            args.fps,
        )
        print(f"wrote {movie_path}")


if __name__ == "__main__":
    main()
