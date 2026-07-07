# Fluo-N3DH-CE Runbook

This document records the Fluo-N3DH-CE work in this repository and the commands
for reproducing each stage.

## What Happened

The first raw-threshold Ultrack run on Fluo-N3DH-CE was not reliable. It used
simple intensity/connected-component style preprocessing and produced poor
location and shape agreement with the provided annotations. The important
lesson is that Ultrack contains the tracking and segmentation-hypothesis
selection logic, but it still needs good image-derived inputs.

For a reliable baseline, we exported tracks directly from the CTC silver-truth
segmentation masks:

```text
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG
```

That result is annotation-based, not a raw-image automatic segmenter. It is
useful for visualization, sanity checks, and downstream format tests.

We also added a separate neural-network training scaffold:

```text
fluo_segmentation_training/
```

That scaffold is the practical reproduction target for the preprocessing
described in the Ultrack publication:

```text
raw 3D frame -> foreground probability + contour/boundary probability -> Ultrack
```

## Data Layout

Expected local data:

```text
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01/t000.tif
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG/man_seg000.tif
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/TRA/man_track.txt
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/02/t000.tif
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/02_ST/SEG/man_seg000.tif
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/02_GT/TRA/man_track.txt
```

The z spacing is strongly anisotropic. For visualization and coordinate export,
we use `z_scale=7`.

## Environment

From the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r fluo_segmentation_training/requirements.txt
```

If `python` is not found, activate the venv first:

```bash
source .venv/bin/activate
```

## Annotation-Based Track Export

Export tracks from the provided `ST/SEG` source for sequence `01`:

```bash
python scripts/export_tracks_from_seg_source.py \
  --seg-dir /home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG \
  --lineage /home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/TRA/man_track.txt \
  --frames 0-190 \
  --z-scale 7 \
  --output-dir outputs/fluo-n3dh-ce-train-st-seg/01
```

Current important outputs:

```text
outputs/fluo-n3dh-ce-train-st-seg/01/tracks.csv
outputs/fluo-n3dh-ce-train-st-seg/01/tracks_isotropic_z7.csv
outputs/fluo-n3dh-ce-train-st-seg/01/graph.json
outputs/fluo-n3dh-ce-train-st-seg/01/run_metadata.json
```

`tracks.csv` keeps raw `(z, y, x)` coordinates. `tracks_isotropic_z7.csv`
multiplies z by 7 for isotropic-ish visualization and distance checks.

## 3D Napari Visualization

Render fixed snapshots:

```bash
python scripts/render_seg_source_napari_3d.py \
  --snapshot-frames 0,50,100,150,190 \
  --skip-movie \
  --output-dir outputs/fluo-n3dh-ce-train-st-seg/01/napari_3d \
  --yx-downsample 2
```

Render the complete time-lapse from frame 0 to frame 190:

```bash
python scripts/render_seg_source_napari_3d.py \
  --snapshot-frames 0 \
  --skip-movie \
  --time-frames 0-190 \
  --time-fps 10 \
  --output-dir outputs/fluo-n3dh-ce-train-st-seg/01/napari_3d \
  --yx-downsample 2
```

Current verified movie:

```text
outputs/fluo-n3dh-ce-train-st-seg/01/napari_3d/tracking_frames_000_190_napari3d.mp4
```

It contains 191 frames at 10 fps.

Napari needs native macOS Qt/OpenGL access. In this Codex environment, that may
require elevated execution. Running the command directly from your terminal is
usually simpler.

## Neural Network Segmentation Training

The training scaffold lives in:

```text
fluo_segmentation_training/
```

It trains a 3D U-Net with two output channels:

```text
channel 0: foreground probability, learned from ST/SEG > 0
channel 1: contour/boundary probability, learned from instance boundaries
```

Run a tiny smoke test:

```bash
python fluo_segmentation_training/train_fluo_unet.py \
  --steps 2 \
  --val-every 1 \
  --save-every 2 \
  --batch-size 1 \
  --patch-size 8,64,64 \
  --base-channels 4 \
  --val-batches 1 \
  --samples-per-epoch 4 \
  --output-dir fluo_segmentation_training/runs/smoke
```

Recommended first real local MPS run:

```bash
python fluo_segmentation_training/train_fluo_unet.py \
  --device mps \
  --train-positions 01 \
  --val-positions 02 \
  --steps 1000 \
  --batch-size 1 \
  --patch-size 16,128,128 \
  --base-channels 8 \
  --val-every 250 \
  --save-every 500 \
  --output-dir fluo_segmentation_training/runs/fluo_01_to_02_mps
```

Expected local runtime for that command is roughly 1.8 to 2.0 hours. In this
workspace, PyTorch MPS is visible outside the sandbox. If `--device auto` falls
back to CPU inside Codex, run the command directly in a normal terminal or pass
`--device mps`.

For higher-quality training, run cross-validation:

```bash
python fluo_segmentation_training/train_fluo_unet.py \
  --device mps \
  --train-positions 01 \
  --val-positions 02 \
  --steps 5000 \
  --batch-size 1 \
  --patch-size 16,128,128 \
  --base-channels 16 \
  --learning-rate 5e-4 \
  --val-every 250 \
  --save-every 1000 \
  --output-dir fluo_segmentation_training/runs/fluo_01_to_02_mps_b16
```

Then reverse the fold:

```bash
python fluo_segmentation_training/train_fluo_unet.py \
  --device mps \
  --train-positions 02 \
  --val-positions 01 \
  --steps 5000 \
  --batch-size 1 \
  --patch-size 16,128,128 \
  --base-channels 16 \
  --learning-rate 5e-4 \
  --val-every 250 \
  --save-every 1000 \
  --output-dir fluo_segmentation_training/runs/fluo_02_to_01_mps_b16
```

On this Mac, expect many hours for the stronger run. On an RTX 3080 10GB, a
5000-step run with `base_channels=16` is likely closer to tens of minutes to a
couple of hours, depending on batch size and patch size.

## Predict Foreground and Contour Maps

After training, or when using the saved best checkpoint from the CUDA recovery
run:

```bash
python fluo_segmentation_training/predict_fluo_maps.py \
  --checkpoint fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k/checkpoint_best_boundary.pt \
  --positions 01 \
  --frames 0-190 \
  --output-dir outputs/fluo_unet_maps_best_boundary \
  --device cuda \
  --compress
```

This writes:

```text
outputs/fluo_unet_maps_best_boundary/01/foreground/t000.tif
outputs/fluo_unet_maps_best_boundary/01/contours/t000.tif
```

The maps are `float32` probabilities in `[0, 1]`.

## Pair Predicted Maps With Ultrack

`scripts/run_ultrack_celluniverse.py` can now read learned foreground and
contour probability maps instead of constructing them from raw thresholding.
The dedicated config is:

```text
configs/fluo_n3dh_ce_train_learned_best.toml
```

It points at:

```text
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k/checkpoint_best_boundary.pt
```

When maps are missing, the runner predicts them into:

```text
outputs/fluo_unet_maps_best_boundary
```

Start with one short validation window before a full solve:

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/fluo_n3dh_ce_train_learned_best.toml \
  --position 01 \
  --max-timepoints 10 \
  --overwrite \
  --stop-after link
```

Then solve a short window. CBC is available but slow; Gurobi is preferred if
available.

The one-frame integration smoke test produced learned maps and completed
Ultrack segmentation:

```text
input shape (1, 35, 512, 708)
after segment: nodes=451, links=0, overlaps=521
```

## What Not To Confuse

- `ST/SEG` export is not an automatic segmentation model. It is an
  annotation-based baseline.
- The neural network pipeline is not the exact private Ultrack paper training
  implementation. It reproduces the same practical input interface: learned
  foreground and contour maps.
- Simple raw thresholding was useful for smoke tests, but it was not good enough
  for accurate Fluo-N3DH-CE tracking.
