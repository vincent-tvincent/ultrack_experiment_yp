#!/usr/bin/env python3
"""Run a basic Ultrack pipeline on CellUniverse SPIMA TIFF stacks."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import sqlite3
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass(frozen=True)
class PositionInput:
    name: str
    root: Path
    timepoints: list[Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Basic 3D+t Ultrack runner for ../celluniverse SPIMA stacks."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/celluniverse_2026.toml"))
    parser.add_argument("--position", help="Position name such as Pos0.")
    parser.add_argument("--all-positions", action="store_true", help="Run every discovered position.")
    parser.add_argument("--max-timepoints", type=int, help="Limit each position to the first N timepoints.")
    parser.add_argument(
        "--time-start",
        type=int,
        default=0,
        help="Zero-based index into the sorted timepoint list.",
    )
    parser.add_argument(
        "--crop",
        help="Optional crop as z0:z1,y0:y1,x0:x1. Empty endpoints are allowed.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs and exit.")
    parser.add_argument("--overwrite", action="store_true", help="Remove previous output for the position.")
    parser.add_argument(
        "--stop-after",
        choices=("segment", "link", "solve"),
        default="solve",
        help="Stop after an intermediate Ultrack stage. Useful for tuning graph size.",
    )
    parser.add_argument(
        "--start-at",
        choices=("segment", "link", "solve"),
        default="segment",
        help="Start at an intermediate Ultrack stage. Use solve to resume an existing linked database.",
    )
    parser.add_argument(
        "--solve-batches",
        help="Solve only selected batch indices, for example 0,1,2 or 0-20. Default solves all batches sequentially.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def resolve_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def discover_positions(config: dict[str, Any], config_path: Path) -> list[PositionInput]:
    data = config["data"]
    root = resolve_path(data["root"], config_path.parent.parent)
    position_glob = data.get("position_glob", "Pos*")
    timepoint_glob = data.get("timepoint_glob", "SPIMA/SPIMA_t*.tif")

    positions: list[PositionInput] = []
    for pos_root in sorted(p for p in root.glob(position_glob) if p.is_dir()):
        timepoints = sorted(
            p for p in pos_root.glob(timepoint_glob) if p.is_file() and not p.name.startswith("._")
        )
        if timepoints:
            positions.append(PositionInput(pos_root.name, pos_root, timepoints))
    return positions


def select_positions(
    positions: list[PositionInput],
    name: str | None,
    all_positions: bool,
    time_start: int,
    max_timepoints: int | None,
) -> list[PositionInput]:
    if name and all_positions:
        raise SystemExit("Use either --position or --all-positions, not both.")
    if not name and not all_positions:
        raise SystemExit("Specify --position PosN, --all-positions, or --dry-run.")

    selected = positions if all_positions else [p for p in positions if p.name == name]
    if not selected:
        available = ", ".join(p.name for p in positions) or "none"
        raise SystemExit(f"Position {name!r} not found. Available positions: {available}")

    trimmed: list[PositionInput] = []
    for pos in selected:
        stop = None if max_timepoints is None else time_start + max_timepoints
        timepoints = pos.timepoints[time_start:stop]
        if not timepoints:
            raise SystemExit(f"No timepoints selected for {pos.name}.")
        trimmed.append(PositionInput(pos.name, pos.root, timepoints))
    return trimmed


def import_runtime_dependencies() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    missing = [
        name
        for name in ("ultrack", "tifffile", "dask", "skimage", "scipy")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(
            f"Missing runtime dependencies: {joined}. "
            "Install them with `python -m pip install -r requirements.txt`."
        )

    import numpy as np
    import dask.array as da
    import scipy.ndimage as ndi
    import skimage.filters as filters
    import tifffile
    from dask.delayed import delayed
    from ultrack import MainConfig, Tracker

    return da, delayed, np, tifffile, filters, ndi, (MainConfig, Tracker)


def import_learned_segmentation_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    training_root = PROJECT_ROOT / "fluo_segmentation_training"
    if str(training_root) not in sys.path:
        sys.path.insert(0, str(training_root))

    missing = [
        name
        for name in ("torch", "tifffile")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(
            f"Missing learned-segmentation dependencies: {joined}. "
            "Install them with `python -m pip install -r fluo_segmentation_training/requirements.txt`."
        )

    import torch
    import tifffile
    from fluo_seg_training.common import configure_torch_threads, parse_patch_size, pick_device
    from fluo_seg_training.model import UNet3D
    from predict_fluo_maps import imwrite_float, predict_volume

    return torch, tifffile, configure_torch_threads, parse_patch_size, pick_device, (UNet3D, predict_volume, imwrite_float)


def parse_crop(crop: str | None) -> tuple[slice, slice, slice] | None:
    if not crop:
        return None
    parts = crop.split(",")
    if len(parts) != 3:
        raise SystemExit("Crop must have three dimensions: z0:z1,y0:y1,x0:x1")

    slices: list[slice] = []
    for part in parts:
        bounds = part.split(":")
        if len(bounds) != 2:
            raise SystemExit("Each crop dimension must be start:stop")
        start = int(bounds[0]) if bounds[0] else None
        stop = int(bounds[1]) if bounds[1] else None
        slices.append(slice(start, stop))
    return tuple(slices)  # type: ignore[return-value]


def tiff_shape(path: Path) -> tuple[int, ...]:
    import tifffile

    with tifffile.TiffFile(path) as tf:
        return tuple(tf.series[0].shape)


def parse_frame_number(path: Path) -> int:
    stem = path.stem
    if not stem.startswith("t"):
        raise ValueError(f"Expected Fluo frame filename like t000.tif, got {path.name}")
    return int(stem[1:])


def print_discovery(positions: list[PositionInput], selected: list[PositionInput] | None = None) -> None:
    selected_names = {p.name for p in selected or []}
    rows = selected if selected is not None else positions
    for pos in rows:
        marker = "*" if pos.name in selected_names else "-"
        first = pos.timepoints[0].name
        last = pos.timepoints[-1].name
        print(f"{marker} {pos.name}: {len(pos.timepoints)} timepoints ({first} .. {last})")


def set_config_values(target: Any, values: dict[str, Any], auto_workers: int) -> None:
    for key, value in values.items():
        if value == 0 and key in {"n_workers", "n_threads"}:
            value = auto_workers
        if hasattr(target, key):
            setattr(target, key, value)
        else:
            print(f"warning: ignoring unknown ultrack config field {target.__class__.__name__}.{key}")


def patch_ultrack_solver_array_inputs(np: Any) -> None:
    """Make Ultrack's CBC solver robust to read-only pandas-backed arrays."""
    mip_solver = importlib.import_module("ultrack.core.solve.solver.mip_solver")
    solver_cls = mip_solver.MIPSolver
    if getattr(solver_cls, "_celluniverse_writable_array_patch", False):
        return

    def int_copy(values: Any) -> Any:
        return np.array(values, dtype=int, copy=True)

    def bool_copy(values: Any) -> Any:
        if isinstance(values, bool):
            return values
        return np.array(values, dtype=bool, copy=True)

    def optional_copy(values: Any) -> Any:
        if values is None:
            return None
        return np.array(values, copy=True)

    add_nodes_orig = solver_cls.add_nodes

    def add_nodes(
        self: Any,
        indices: Any,
        is_first_t: Any,
        is_last_t: Any,
        is_border: Any = False,
        nodes_prob: Any = None,
    ) -> None:
        return add_nodes_orig(
            self,
            int_copy(indices),
            bool_copy(is_first_t),
            bool_copy(is_last_t),
            bool_copy(is_border),
            optional_copy(nodes_prob),
        )

    add_edges_orig = solver_cls.add_edges

    def add_edges(self: Any, sources: Any, targets: Any, weights: Any) -> None:
        return add_edges_orig(
            self,
            int_copy(sources),
            int_copy(targets),
            np.array(weights, copy=True),
        )

    add_overlap_constraints_orig = solver_cls.add_overlap_constraints

    def add_overlap_constraints(self: Any, sources: Any, targets: Any) -> None:
        return add_overlap_constraints_orig(self, int_copy(sources), int_copy(targets))

    enforce_nodes_solution_value_orig = solver_cls.enforce_nodes_solution_value

    def enforce_nodes_solution_value(
        self: Any, indices: Any, variable: str, value: bool
    ) -> None:
        return enforce_nodes_solution_value_orig(self, int_copy(indices), variable, value)

    enforce_edges_solution_value_orig = solver_cls.enforce_edges_solution_value

    def enforce_edges_solution_value(
        self: Any, sources: Any, targets: Any, value: bool
    ) -> None:
        return enforce_edges_solution_value_orig(
            self, int_copy(sources), int_copy(targets), value
        )

    set_nodes_sum_orig = solver_cls.set_nodes_sum

    def set_nodes_sum(self: Any, indices: Any, total_sum: int) -> None:
        return set_nodes_sum_orig(self, int_copy(indices), total_sum)

    solver_cls.add_nodes = add_nodes
    solver_cls.add_edges = add_edges
    solver_cls.add_overlap_constraints = add_overlap_constraints
    solver_cls.enforce_nodes_solution_value = enforce_nodes_solution_value
    solver_cls.enforce_edges_solution_value = enforce_edges_solution_value
    solver_cls.set_nodes_sum = set_nodes_sum
    solver_cls._celluniverse_writable_array_patch = True


def read_tiff(
    path: str,
    crop: tuple[slice, slice, slice] | None,
    tifffile: Any,
    np: Any,
    ndi: Any,
    z_upsample_factor: float,
    z_upsample_order: int,
) -> Any:
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF stack at {path}, got shape {arr.shape}")
    if crop is not None:
        arr = arr[crop]
    arr = arr.astype(np.float32, copy=False)

    if z_upsample_factor != 1:
        arr = ndi.zoom(
            arr,
            zoom=(z_upsample_factor, 1.0, 1.0),
            order=z_upsample_order,
            mode="nearest",
            prefilter=z_upsample_order > 1,
        ).astype(np.float32, copy=False)
    return arr


def normalize_block(block: Any, lower: float, upper: float, invert: bool, np: Any) -> Any:
    out = np.empty(block.shape, dtype=np.float32)
    for t in range(block.shape[0]):
        frame = block[t].astype(np.float32, copy=False)
        lo, hi = np.percentile(frame, [lower, upper])
        if hi <= lo:
            out[t] = 0.0
            continue
        norm = np.clip((frame - lo) / (hi - lo), 0.0, 1.0)
        out[t] = 1.0 - norm if invert else norm
    return out


def contour_block(block: Any, sigma: float, percentile: float, filters: Any, np: Any) -> Any:
    out = np.empty(block.shape, dtype=np.float32)
    for t in range(block.shape[0]):
        frame = filters.gaussian(block[t], sigma=sigma, preserve_range=True)
        edges = filters.sobel(frame).astype(np.float32, copy=False)
        high = np.percentile(edges, percentile)
        out[t] = 0.0 if high <= 0 else np.clip(edges / high, 0.0, 1.0)
    return out


def build_lazy_inputs(
    position: PositionInput,
    preprocess: dict[str, Any],
    crop: tuple[slice, slice, slice] | None,
    deps: tuple[Any, Any, Any, Any, Any, Any, Any],
) -> tuple[Any, Any]:
    da, delayed, np, tifffile, filters, ndi, _ = deps
    z_upsample_factor = float(preprocess.get("z_upsample_factor", 1.0))
    z_upsample_order = int(preprocess.get("z_upsample_order", 1))
    if z_upsample_factor <= 0:
        raise ValueError("preprocess.z_upsample_factor must be positive")
    sample = read_tiff(
        str(position.timepoints[0]),
        crop,
        tifffile,
        np,
        ndi,
        z_upsample_factor,
        z_upsample_order,
    )
    spatial_shape = sample.shape

    delayed_frames = [
        da.from_delayed(
            delayed(read_tiff)(
                str(path),
                crop,
                tifffile,
                np,
                ndi,
                z_upsample_factor,
                z_upsample_order,
            ),
            shape=spatial_shape,
            dtype=np.float32,
        )
        for path in position.timepoints
    ]
    raw = da.stack(delayed_frames, axis=0).rechunk((1,) + spatial_shape)

    norm = raw.map_blocks(
        normalize_block,
        preprocess["lower_percentile"],
        preprocess["upper_percentile"],
        preprocess.get("invert_intensity", False),
        np,
        dtype=np.float32,
    )
    contours = norm.map_blocks(
        contour_block,
        preprocess["contour_sigma"],
        preprocess["contour_percentile"],
        filters,
        np,
        dtype=np.float32,
    )
    return norm, contours


def learned_maps_config(config: dict[str, Any]) -> dict[str, Any] | None:
    learned = config.get("learned_segmentation")
    if not learned or not learned.get("enabled", False):
        return None
    return learned


def learned_maps_root(config: dict[str, Any], config_path: Path) -> Path:
    learned = learned_maps_config(config)
    if learned is None:
        raise ValueError("learned_segmentation is not enabled")
    return resolve_path(learned.get("maps_dir", "outputs/fluo_unet_maps"), config_path.parent.parent)


def selected_frame_numbers(position: PositionInput) -> list[int]:
    return [parse_frame_number(path) for path in position.timepoints]


def expected_map_paths(maps_root: Path, position: PositionInput) -> list[tuple[Path, Path]]:
    pairs = []
    for frame in selected_frame_numbers(position):
        pairs.append(
            (
                maps_root / position.name / "foreground" / f"t{frame:03d}.tif",
                maps_root / position.name / "contours" / f"t{frame:03d}.tif",
            )
        )
    return pairs


def ensure_learned_maps(
    position: PositionInput,
    config: dict[str, Any],
    config_path: Path,
) -> None:
    learned = learned_maps_config(config)
    if learned is None:
        return

    maps_root = learned_maps_root(config, config_path)
    missing = [
        path
        for pair in expected_map_paths(maps_root, position)
        for path in pair
        if not path.exists()
    ]
    if not missing and not learned.get("overwrite_maps", False):
        print(f"using learned maps from {maps_root / position.name}")
        return

    torch, tifffile, configure_torch_threads, parse_patch_size, pick_device, model_helpers = (
        import_learned_segmentation_dependencies()
    )
    UNet3D, predict_volume, imwrite_float = model_helpers

    checkpoint_path = resolve_path(learned["checkpoint"], config_path.parent.parent)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint.get("metadata", {})
    patch_size = (
        parse_patch_size(learned["patch_size"])
        if "patch_size" in learned
        else tuple(metadata.get("patch_size", (16, 128, 128)))
    )
    overlap = parse_patch_size(learned.get("overlap", "4,32,32"))
    base_channels = int(metadata.get("base_channels", learned.get("base_channels", 16)))
    device = pick_device(learned.get("device", "auto"))
    threads = configure_torch_threads(int(learned.get("torch_threads", 0)) or None)
    compress = bool(learned.get("compress", False))

    model = UNet3D(base_channels=base_channels)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    frames = selected_frame_numbers(position)
    print(
        "predicting learned maps: "
        f"position={position.name} frames={frames[0]}..{frames[-1]} "
        f"checkpoint={checkpoint_path} device={device} torch_threads={threads}"
    )

    foreground_dir = maps_root / position.name / "foreground"
    contours_dir = maps_root / position.name / "contours"
    foreground_dir.mkdir(parents=True, exist_ok=True)
    contours_dir.mkdir(parents=True, exist_ok=True)

    for raw_path, frame in zip(position.timepoints, frames, strict=True):
        foreground_path = foreground_dir / f"t{frame:03d}.tif"
        contours_path = contours_dir / f"t{frame:03d}.tif"
        if (
            foreground_path.exists()
            and contours_path.exists()
            and not learned.get("overwrite_maps", False)
        ):
            continue
        raw = tifffile.imread(raw_path)
        foreground, contours = predict_volume(model, raw, patch_size, overlap, device)
        imwrite_float(foreground_path, foreground, compress)
        imwrite_float(contours_path, contours, compress)


def read_map_tiff(
    path: str,
    crop: tuple[slice, slice, slice] | None,
    tifffile: Any,
    np: Any,
) -> Any:
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF map at {path}, got shape {arr.shape}")
    if crop is not None:
        arr = arr[crop]
    return arr.astype(np.float32, copy=False)


def build_lazy_learned_map_inputs(
    position: PositionInput,
    config: dict[str, Any],
    config_path: Path,
    crop: tuple[slice, slice, slice] | None,
    deps: tuple[Any, Any, Any, Any, Any, Any, Any],
) -> tuple[Any, Any]:
    da, delayed, np, tifffile, _, _, _ = deps
    maps_root = learned_maps_root(config, config_path)
    pairs = expected_map_paths(maps_root, position)
    if not pairs:
        raise ValueError(f"No learned-map paths for {position.name}")

    sample = read_map_tiff(str(pairs[0][0]), crop, tifffile, np)
    spatial_shape = sample.shape

    foreground_frames = [
        da.from_delayed(
            delayed(read_map_tiff)(str(foreground_path), crop, tifffile, np),
            shape=spatial_shape,
            dtype=np.float32,
        )
        for foreground_path, _ in pairs
    ]
    contour_frames = [
        da.from_delayed(
            delayed(read_map_tiff)(str(contour_path), crop, tifffile, np),
            shape=spatial_shape,
            dtype=np.float32,
        )
        for _, contour_path in pairs
    ]
    foreground = da.stack(foreground_frames, axis=0).rechunk((1,) + spatial_shape)
    contours = da.stack(contour_frames, axis=0).rechunk((1,) + spatial_shape)
    return foreground, contours


def write_run_metadata(
    output_dir: Path,
    position: PositionInput,
    config: dict[str, Any],
    shape: tuple[int, ...],
    input_source: str,
) -> None:
    metadata = {
        "position": position.name,
        "timepoints": [str(p) for p in position.timepoints],
        "shape_tzyx": shape,
        "input_source": input_source,
        "voxel_size": config.get("voxel_size", {}),
        "config": config,
    }
    with (output_dir / "run_metadata.json").open("w") as fh:
        json.dump(metadata, fh, indent=2)


def database_counts(database_path: Path) -> dict[str, int]:
    database_path = str(database_path)
    if database_path.startswith("sqlite:///"):
        database_path = database_path.removeprefix("sqlite:///")
    database_path = Path(database_path)
    counts: dict[str, int] = {}
    if not database_path.exists():
        return counts
    with sqlite3.connect(database_path) as conn:
        for table in ("nodes", "links", "overlaps"):
            try:
                value = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            except sqlite3.Error:
                continue
            counts[table] = int(value[0])
    return counts


def print_database_counts(database_path: Path, stage: str) -> None:
    counts = database_counts(database_path)
    if not counts:
        print(f"{stage}: no database counts available")
        return
    joined = ", ".join(f"{name}={value}" for name, value in counts.items())
    print(f"{stage}: {joined}")


def parse_solve_batches(spec: str | None, num_batches: int) -> list[int]:
    if spec is None or spec == "all":
        return list(range(num_batches))
    batches: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise SystemExit(f"Invalid descending batch range: {part}")
            batches.update(range(start, end + 1))
        else:
            batches.add(int(part))
    invalid = [b for b in sorted(batches) if b < 0 or b >= num_batches]
    if invalid:
        raise SystemExit(
            f"Invalid solve batch index/indices {invalid}; expected 0 through {num_batches - 1}."
        )
    return sorted(batches)


def solve_batches_sequentially(
    tracker: Any,
    main_config: Any,
    solve_batches: str | None,
) -> None:
    sqltracking_mod = importlib.import_module("ultrack.core.solve.sqltracking")
    sqltracking = sqltracking_mod.SQLTracking(main_config)
    batches = parse_solve_batches(solve_batches, sqltracking.num_batches)
    print(
        "solving batches sequentially: "
        f"{batches[0]}..{batches[-1]} ({len(batches)} of {sqltracking.num_batches})"
        if batches
        else "solving batches sequentially: none"
    )
    for batch_index in batches:
        start, end = sqltracking._window_limits(batch_index, with_overlap=False)
        print(f"solving batch {batch_index}/{sqltracking.num_batches - 1}: frames {start}..{end}")
        tracker.solve(batch_index=batch_index)
        print_database_counts(main_config.data_config.database_path, f"after solve batch {batch_index}")


def run_position(
    position: PositionInput,
    config: dict[str, Any],
    config_path: Path,
    crop: tuple[slice, slice, slice] | None,
    overwrite: bool,
    stop_after: str,
    start_at: str,
    solve_batches: str | None,
) -> None:
    deps = import_runtime_dependencies()
    da, _, np, _, _, _, ultrack_classes = deps
    MainConfig, Tracker = ultrack_classes
    patch_ultrack_solver_array_inputs(np)

    dataset_name = config["data"].get("dataset_name", config_path.stem)
    output_root = resolve_path(config["data"]["output_dir"], config_path.parent.parent)
    output_dir = output_root / dataset_name / position.name
    work_dir = output_dir / "ultrack_workdir"

    if output_dir.exists() and overwrite and start_at == "segment":
        shutil.rmtree(output_dir, ignore_errors=True)
    elif overwrite and start_at != "segment":
        print(f"warning: ignoring --overwrite because --start-at {start_at} reuses existing data")
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    main_config = MainConfig()
    main_config.data_config.working_dir = work_dir
    auto_workers = os.cpu_count() or 1
    set_config_values(main_config.data_config, config["ultrack"].get("data", {}), auto_workers)
    set_config_values(main_config.segmentation_config, config["ultrack"].get("segmentation", {}), auto_workers)
    set_config_values(main_config.linking_config, config["ultrack"].get("linking", {}), auto_workers)
    set_config_values(main_config.tracking_config, config["ultrack"].get("tracking", {}), auto_workers)

    tracker = Tracker(config=main_config)

    print(f"running {position.name}: {len(position.timepoints)} timepoints, output {output_dir}")
    print(f"using {auto_workers} CPU workers where config values are 0")

    if start_at == "segment":
        learned = learned_maps_config(config)
        if learned is None:
            foreground, contours = build_lazy_inputs(position, config["preprocess"], crop, deps)
            input_source = "raw_preprocess"
        else:
            ensure_learned_maps(position, config, config_path)
            foreground, contours = build_lazy_learned_map_inputs(position, config, config_path, crop, deps)
            input_source = "learned_segmentation_maps"
        write_run_metadata(output_dir, position, config, tuple(foreground.shape), input_source)
        print(f"input shape {tuple(foreground.shape)}")
        tracker.segment(foreground=foreground, contours=contours)
        print_database_counts(main_config.data_config.database_path, "after segment")
        if stop_after == "segment":
            return
    else:
        print_database_counts(main_config.data_config.database_path, f"before {start_at}")

    if start_at in ("segment", "link"):
        tracker.link()
        print_database_counts(main_config.data_config.database_path, "after link")
        if stop_after == "link":
            return

    solve_batches_sequentially(tracker, main_config, solve_batches)
    print_database_counts(main_config.data_config.database_path, "after solve")

    tracks, graph = tracker.to_tracks_layer()
    tracks_csv = output_dir / "tracks.csv"
    tracks.to_csv(tracks_csv, index=False)
    with (output_dir / "graph.json").open("w") as fh:
        json.dump({str(k): v for k, v in graph.items()}, fh, indent=2)

    # Force pending dask cleanup now, before the next position starts.
    da.asarray([0]).compute()
    print(f"wrote {tracks_csv}")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)

    positions = discover_positions(config, config_path)
    if not positions:
        raise SystemExit("No positions found. Check data.root and timepoint_glob in the config.")

    if args.dry_run and not args.position and not args.all_positions:
        print_discovery(positions)
        return

    selected = select_positions(
        positions,
        name=args.position,
        all_positions=args.all_positions,
        time_start=args.time_start,
        max_timepoints=args.max_timepoints,
    )

    if args.dry_run:
        print_discovery(positions, selected=selected)
        if importlib.util.find_spec("tifffile") is not None:
            for pos in selected:
                print(f"{pos.name} first stack shape: {tiff_shape(pos.timepoints[0])}")
        else:
            print("tifffile is not installed; skipping TIFF shape inspection.")
        return

    crop = parse_crop(args.crop)
    for position in selected:
        run_position(
            position,
            config,
            config_path,
            crop,
            overwrite=args.overwrite,
            stop_after=args.stop_after,
            start_at=args.start_at,
            solve_batches=args.solve_batches,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
