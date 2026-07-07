# CellUniverse Ultrack Pipeline

Basic 3D+t cell tracking scaffold for the SPIMA TIFF stacks in `../celluniverse`.

For the Fluo-N3DH-CE work, including the annotation-based tracking export,
napari 3D visualization, neural-network segmentation training scaffold, and
recommended commands, see [docs/fluo_n3dh_ce_runbook.md](docs/fluo_n3dh_ce_runbook.md).

The observed primary dataset layout is:

```text
../celluniverse/2026/Pos0/SPIMA/SPIMA_t001.tif
../celluniverse/2026/Pos1/SPIMA/SPIMA_t001.tif
...
../celluniverse/2026/Pos8/SPIMA/SPIMA_t149.tif
```

Each timepoint is an ImageJ TIFF stack. The SPIMA parameter files record
`xyres=.1625` and `zres=.65`, so the default config keeps those values as
metadata and uses conservative pixel-space linking defaults.

## Install

This workspace is configured for a local Python 3.12 virtual environment:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

VS Code/Pylance should use `.venv/bin/python`; the workspace setting is in
`.vscode/settings.json`.

## Inspect Without Running Tracking

```bash
python scripts/run_ultrack_celluniverse.py --config configs/celluniverse_2026.toml --dry-run
```

Inspect one position and its first few timepoints:

```bash
python scripts/run_ultrack_celluniverse.py --config configs/celluniverse_2026.toml --position Pos0 --max-timepoints 5 --dry-run
```

## Run A Small Smoke Test

Start with a short time window. This avoids spending hours on poor defaults.

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/celluniverse_2026.toml \
  --position Pos0 \
  --max-timepoints 5 \
  --overwrite
```

Outputs are written to:

```text
outputs/2026/Pos0/tracks.csv
outputs/2026/Pos0/graph.json
outputs/2026/Pos0/ultrack_workdir/data.db
```

## Run The Fluo-N3DH-CE Dataset

The Fluo configs target only the Fluo raw image sequences:

```bash
source .venv/bin/activate
python scripts/run_ultrack_celluniverse.py \
  --config configs/fluo_n3dh_ce_train.toml \
  --position 01 \
  --overwrite
```

For a short verified test:

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/fluo_n3dh_ce_train.toml \
  --position 01 \
  --max-timepoints 5 \
  --overwrite
```

To check graph size without launching the solver:

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/fluo_n3dh_ce_train.toml \
  --position 01 \
  --max-timepoints 10 \
  --overwrite \
  --stop-after link
```

The tuned Fluo defaults use smaller five-frame solve windows for CBC. Gurobi is
still preferred if available, but CBC now works on the verified five-frame test.

## Run All 2026 Positions

After the smoke test looks reasonable:

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/celluniverse_2026.toml \
  --all-positions \
  --overwrite
```

The runner uses all local CPU cores by default when config worker counts are
set to `0`.

## Tuning Notes

- `ultrack.segmentation.threshold` controls how much normalized signal becomes
  candidate cell foreground. Lower it if cells disappear; raise it if too much
  background is tracked.
- `preprocess.contour_sigma` smooths each 3D frame before computing boundary
  strength from Sobel gradients.
- `ultrack.segmentation.min_area` and `max_area` prune implausible candidate
  segments in voxel counts.
- `ultrack.linking.max_distance` is in pixel units. Increase it if valid cells
  move farther between adjacent frames.
- `ultrack.tracking.window_size` keeps large runs more manageable by solving
  partially overlapping temporal windows.
