# Fluo CUDA Training Run Notes

Updated: 2026-07-07T14:13:57-07:00

## Dataset And Environment

- Dataset root: `/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE`
- Training split: Fluo-N3DH-CE `01`
- Validation split: Fluo-N3DH-CE `02`
- GPU: NVIDIA GeForce RTX 3080
- Python environment: `.venv`, Python 3.12.13
- PyTorch: `2.11.0+cu128`
- Ultrack: `0.7.2`

## Original 10k Run

Output directory:

```text
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_10k
```

Command profile:

```text
--device cuda
--train-positions 01
--val-positions 02
--steps 10000
--batch-size 2
--patch-size 16,128,128
--base-channels 16
--learning-rate 5e-4
--val-every 500
--save-every 2000
--val-batches 8
```

Observed runtime was about 47 minutes, around 3.5 steps/sec.

Best observed validation points from the terminal log:

| Step | Val Loss | Foreground Dice | Boundary Dice | Saved? |
| ---: | ---: | ---: | ---: | :--- |
| 2000 | 0.3664 | 0.8896 | 0.8275 | yes |
| 5500 | 0.3448 | 0.8860 | 0.8203 | no |
| 7500 | 0.2785 | 0.9047 | 0.8272 | no |
| 9000 | 0.3001 | 0.8927 | 0.8304 | no |
| 9500 | 0.3307 | 0.8966 | 0.8442 | no |
| 10000 | 0.3623 | 0.8436 | 0.7898 | yes |

The old trainer only saved every 2000 steps, so it missed the best observed
validation-loss state at step 7500 and the best observed boundary-Dice state at
step 9500.

Saved checkpoints in the original run:

```text
checkpoint_step_002000.pt
checkpoint_step_004000.pt
checkpoint_step_006000.pt
checkpoint_step_008000.pt
checkpoint_step_010000.pt
checkpoint_last.pt
```

## Trainer Fix

The trainer was updated to support:

- `checkpoint_best.pt`: saved whenever validation loss improves.
- `checkpoint_best_boundary.pt`: saved whenever boundary Dice improves.
- `--resume`: resume model and optimizer state from a checkpoint.
- `--reset-optimizer`: resume model weights while starting a fresh optimizer.

This prevents future runs from losing good validation states between periodic
checkpoint saves.

## Recovery Run

Output directory:

```text
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k
```

Recovery strategy:

- Resume from the original run's `checkpoint_step_006000.pt`.
- Validate and save every 250 steps.
- Use more validation batches to reduce validation noise.

Best saved recovery checkpoints:

```text
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k/checkpoint_best.pt
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k/checkpoint_best_boundary.pt
```

Both currently point to step 8750:

| Checkpoint | Step | Val Loss | Foreground Dice | Boundary Dice |
| --- | ---: | ---: | ---: | ---: |
| `checkpoint_best.pt` | 8750 | 0.315236 | 0.890934 | 0.837819 |
| `checkpoint_best_boundary.pt` | 8750 | 0.315236 | 0.890934 | 0.837819 |

For downstream Ultrack map generation, prefer:

```text
fluo_segmentation_training/runs/fluo_01_to_02_cuda_b16_recover_from_6k/checkpoint_best_boundary.pt
```

The boundary checkpoint is the safer first choice because boundary quality is
important for separating crowded C. elegans embryo nuclei.

## Disk Usage

Checkpoint files under `fluo_segmentation_training/runs` currently occupy about
94.66 MiB total.

Main run checkpoint usage:

```text
fluo_01_to_02_cuda_b16_10k              6 checkpoint files, 23.67 MiB
fluo_01_to_02_cuda_b16_recover_from_6k 15 checkpoint files, 59.19 MiB
```
