# Fluo-N3DH-CE Segmentation Training

This directory contains a small, self-contained PyTorch pipeline for training
the segmentation preprocessing used before Ultrack:

```text
raw 3D frame -> foreground probability + contour/boundary probability
```

It uses the Cell Tracking Challenge Fluo-N3DH-CE training data:

```text
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_ST/SEG
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/02
/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/02_ST/SEG
```

The model is intentionally direct: a 3D U-Net with two output channels. Channel
0 learns foreground (`seg > 0`), and channel 1 learns dilated instance
boundaries derived from `ST/SEG` masks. The output maps can then be passed to
Ultrack as `foreground` and `contours`.

## Install

Use the existing project environment:

```bash
source .venv/bin/activate
python -m pip install -r fluo_segmentation_training/requirements.txt
```

The current `.venv` already has most requirements installed.

## Smoke Test

Run two training steps to verify data loading, target generation, model forward,
validation, and checkpoint writing:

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

## Train 01 -> Validate 02

For a first local MPS run:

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

For a stronger run:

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

To run the opposite fold:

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

For final inference, train on both annotated sequences:

```bash
python fluo_segmentation_training/train_fluo_unet.py \
  --device mps \
  --train-positions 01,02 \
  --val-positions 02 \
  --steps 10000 \
  --batch-size 1 \
  --patch-size 16,128,128 \
  --base-channels 16 \
  --learning-rate 5e-4 \
  --output-dir fluo_segmentation_training/runs/fluo_01_02_mps_b16
```

## Predict Ultrack Maps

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
...
```

The TIFFs are `float32` probabilities in `[0, 1]`.

The Ultrack runner can also predict missing maps automatically through:

```bash
python scripts/run_ultrack_celluniverse.py \
  --config configs/fluo_n3dh_ce_train_learned_best.toml \
  --position 01 \
  --max-timepoints 10 \
  --overwrite \
  --stop-after link
```

## Notes

- This is not the exact private Ultrack paper training code. It reproduces the
  practical interface they describe: learned foreground and contour maps for
  Ultrack.
- The default patch size keeps memory moderate. Increase it if you have enough
  RAM.
- In this Codex sandbox, PyTorch may report MPS as unavailable. Outside the
  sandbox on this Mac, MPS is available and the trainer has been adjusted for
  stable MPS runs (`AdamW(..., foreach=False)` plus CPU-side loss/metric
  reductions). Run MPS jobs directly in a normal terminal if needed.
- On this Mac, `1000` MPS steps with `base_channels=8` and
  `patch-size=16,128,128` is roughly a 2 hour run. A stronger
  `base_channels=16`, `5000` step run can take many hours.
