#!/usr/bin/env python3
"""Render SEG-source tracks as napari 3D screenshots and movies."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("NAPARI_ASYNC", "0")
if sys.platform != "darwin":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import imageio.v2 as imageio
import napari
import numpy as np
import pandas as pd
import tifffile
import vispy.app.canvas as vispy_canvas
from qtpy.QtWidgets import QApplication
from scipy.ndimage import zoom

vispy_canvas.get_dpi = lambda raise_error=True: 96.0


def parse_frames(value: str) -> list[int]:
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


def normalize_raw(raw: np.ndarray, lower: float, upper: float) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    lo, hi = np.percentile(raw, [lower, upper])
    if hi <= lo:
        return np.zeros_like(raw, dtype=np.float32)
    return np.clip((raw - lo) / (hi - lo), 0, 1).astype(np.float32, copy=False)


def downsample_volume(volume: np.ndarray, yx_factor: int, order: int) -> np.ndarray:
    if yx_factor <= 1:
        return volume
    return zoom(
        volume,
        zoom=(1.0, 1.0 / yx_factor, 1.0 / yx_factor),
        order=order,
        mode="nearest",
        prefilter=order > 1,
    )


def load_frame(
    raw_dir: Path,
    seg_dir: Path,
    tracks: pd.DataFrame,
    frame: int,
    yx_downsample: int,
    lower: float,
    upper: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = tifffile.imread(raw_dir / f"t{frame:03d}.tif")
    seg = tifffile.imread(seg_dir / f"man_seg{frame:03d}.tif")
    raw = downsample_volume(normalize_raw(raw, lower, upper), yx_downsample, order=1)
    seg = downsample_volume(seg, yx_downsample, order=0).astype(np.uint16, copy=False)

    points = tracks.loc[tracks["t"] == frame, ["z", "y", "x"]].to_numpy(dtype=np.float32)
    if yx_downsample > 1 and len(points):
        points[:, 1:] /= yx_downsample
    return raw, seg, points


def configure_viewer(
    raw: np.ndarray,
    seg: np.ndarray,
    points: np.ndarray,
    scale: tuple[float, float, float],
) -> napari.Viewer:
    viewer = napari.Viewer(show=True, ndisplay=3)
    viewer.window.resize(1400, 1000)

    viewer.add_image(
        raw,
        name="raw",
        scale=scale,
        rendering="mip",
        contrast_limits=(0, 1),
        colormap="gray",
        opacity=0.72,
    )
    viewer.add_labels(
        seg,
        name="SEG labels",
        scale=scale,
        opacity=0.42,
    )
    viewer.add_points(
        points,
        name="centroids",
        scale=scale,
        size=8,
        face_color="yellow",
        opacity=0.95,
        ndim=3,
    )

    viewer.camera.angles = (62, 0, 135)
    viewer.camera.zoom = 0.72
    viewer.window._qt_viewer.canvas._scene_canvas.update()
    pump_events()
    return viewer


def pump_events(seconds: float = 0.6) -> None:
    app = QApplication.instance()
    if app is None:
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.03)


def update_layers(
    viewer: napari.Viewer,
    raw: np.ndarray,
    seg: np.ndarray,
    points: np.ndarray,
    title: str,
) -> None:
    viewer.layers["raw"].data = raw
    viewer.layers["SEG labels"].data = seg
    viewer.layers["centroids"].data = points
    viewer.text_overlay.visible = True
    viewer.text_overlay.text = title
    viewer.text_overlay.position = "top_left"
    viewer.text_overlay.color = "white"
    viewer.reset_view()
    viewer.camera.angles = (62, 0, 135)
    viewer.camera.zoom = 0.72
    viewer.window._qt_viewer.canvas._scene_canvas.update()
    pump_events()


def capture_canvas(viewer: napari.Viewer) -> np.ndarray:
    viewer.window._qt_viewer.canvas._scene_canvas.update()
    pump_events()
    return viewer.window._qt_viewer.canvas._scene_canvas.render(alpha=True)


def screenshot(viewer: napari.Viewer, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = capture_canvas(viewer)
    imageio.imwrite(path, image)


def render_snapshots(
    viewer: napari.Viewer,
    raw_dir: Path,
    seg_dir: Path,
    tracks: pd.DataFrame,
    frames: list[int],
    out_dir: Path,
    yx_downsample: int,
    lower: float,
    upper: float,
) -> None:
    for frame in frames:
        raw, seg, points = load_frame(raw_dir, seg_dir, tracks, frame, yx_downsample, lower, upper)
        update_layers(viewer, raw, seg, points, f"Fluo-N3DH-CE 01 | frame {frame:03d} | {len(points)} cells")
        screenshot(viewer, out_dir / f"frame_{frame:03d}_napari3d.png")
        print(f"wrote {out_dir / f'frame_{frame:03d}_napari3d.png'}")


def encode_png_sequence(frame_dir: Path, fps: int, out_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
    )


def render_rotation_movie(
    viewer: napari.Viewer,
    raw_dir: Path,
    seg_dir: Path,
    tracks: pd.DataFrame,
    frame: int,
    out_path: Path,
    yx_downsample: int,
    lower: float,
    upper: float,
    frames: int,
    fps: int,
) -> None:
    raw, seg, points = load_frame(raw_dir, seg_dir, tracks, frame, yx_downsample, lower, upper)
    update_layers(viewer, raw, seg, points, f"Fluo-N3DH-CE 01 | frame {frame:03d} | {len(points)} cells")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="napari_frames_", dir=out_path.parent) as tmp:
        frame_dir = Path(tmp)
        for i, azimuth in enumerate(np.linspace(0, 360, frames, endpoint=False)):
            viewer.camera.angles = (62, 0, float(azimuth))
            image = capture_canvas(viewer)
            imageio.imwrite(frame_dir / f"frame_{i:04d}.png", image)
            if (i + 1) % 20 == 0 or i + 1 == frames:
                print(f"rendered {i + 1}/{frames} movie frames")

        encode_png_sequence(frame_dir, fps, out_path)
    print(f"wrote {out_path}")


def render_time_movie(
    viewer: napari.Viewer,
    raw_dir: Path,
    seg_dir: Path,
    tracks: pd.DataFrame,
    frames: list[int],
    out_path: Path,
    yx_downsample: int,
    lower: float,
    upper: float,
    fps: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="napari_time_frames_", dir=out_path.parent) as tmp:
        frame_dir = Path(tmp)
        for i, frame in enumerate(frames):
            raw, seg, points = load_frame(raw_dir, seg_dir, tracks, frame, yx_downsample, lower, upper)
            update_layers(
                viewer,
                raw,
                seg,
                points,
                f"Fluo-N3DH-CE 01 | frame {frame:03d} | {len(points)} cells",
            )
            image = capture_canvas(viewer)
            imageio.imwrite(frame_dir / f"frame_{i:04d}.png", image)
            if (i + 1) % 10 == 0 or i + 1 == len(frames):
                print(f"rendered {i + 1}/{len(frames)} time frames")

        encode_png_sequence(frame_dir, fps, out_path)
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01"))
    parser.add_argument("--seg-dir", type=Path, default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG"))
    parser.add_argument("--tracks", type=Path, default=Path("outputs/fluo-n3dh-ce-train-st-seg/01/tracks.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fluo-n3dh-ce-train-st-seg/01/napari_3d"))
    parser.add_argument("--snapshot-frames", default="0,50,100,150,190")
    parser.add_argument("--movie-frame", type=int, default=190)
    parser.add_argument("--movie-frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--time-frames", default=None, help="Frame list/range for a fixed-camera time movie, e.g. 0-190.")
    parser.add_argument("--time-fps", type=int, default=10)
    parser.add_argument("--time-output", type=Path, default=None)
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument("--yx-downsample", type=int, default=2)
    parser.add_argument("--lower-percentile", type=float, default=1.0)
    parser.add_argument("--upper-percentile", type=float, default=99.8)
    parser.add_argument("--skip-movie", action="store_true")
    args = parser.parse_args()

    tracks = pd.read_csv(args.tracks)
    raw, seg, points = load_frame(
        args.raw_dir,
        args.seg_dir,
        tracks,
        parse_frames(args.snapshot_frames)[0],
        args.yx_downsample,
        args.lower_percentile,
        args.upper_percentile,
    )
    scale = (args.z_scale, float(args.yx_downsample), float(args.yx_downsample))
    viewer = configure_viewer(raw, seg, points, scale)

    try:
        render_snapshots(
            viewer,
            args.raw_dir,
            args.seg_dir,
            tracks,
            parse_frames(args.snapshot_frames),
            args.output_dir / "snapshots",
            args.yx_downsample,
            args.lower_percentile,
            args.upper_percentile,
        )
        if not args.skip_movie:
            render_rotation_movie(
                viewer,
                args.raw_dir,
                args.seg_dir,
                tracks,
                args.movie_frame,
                args.output_dir / f"frame_{args.movie_frame:03d}_rotation_napari3d.mp4",
                args.yx_downsample,
                args.lower_percentile,
                args.upper_percentile,
                args.movie_frames,
                args.fps,
            )
        if args.time_frames is not None:
            time_frames = parse_frames(args.time_frames)
            time_output = args.time_output
            if time_output is None:
                time_output = args.output_dir / f"tracking_frames_{time_frames[0]:03d}_{time_frames[-1]:03d}_napari3d.mp4"
            render_time_movie(
                viewer,
                args.raw_dir,
                args.seg_dir,
                tracks,
                time_frames,
                time_output,
                args.yx_downsample,
                args.lower_percentile,
                args.upper_percentile,
                args.time_fps,
            )
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
