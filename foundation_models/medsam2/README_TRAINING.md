# MedSAM2 2D Training and Testing Guide

## Files

1. **`training/dataset/medsam2_2d_dataset.py`**: dataset class; supports both 'middle' and 'neighbor' reference-slice modes.
2. **`train_medsam2_2d.py`**: training script.
3. **`test_medsam2_2d.py`**: test script.

## Training

The training script drives the SAM2 model directly (no image predictor).
Loss: 20 x focal + Dice, applied to the best-of-three mask at each iteration.
Config: `sam2/configs/sam2.1_hiera_t512.yaml` (512 x 512 input).

```bash
cd <repo>/foundation_models/medsam2

# Baseline MedSAM2 on Colon — neighbor box prompt
python train_medsam2_2d.py \
    --data colon \
    --ref_type neighbor \
    --checkpoint checkpoints/MedSAM2_latest.pt \
    --batch_size 8 \
    --num_epochs 70 \
    --lr 5e-5 \
    --device cuda:0

# MedSAM2 + TRACE on Colon — neighbor reference
python train_medsam2_2d.py \
    --data colon \
    --ref_type neighbor \
    --use_trace \
    --checkpoint checkpoints/MedSAM2_latest.pt \
    --batch_size 8 \
    --num_epochs 70 \
    --lr 5e-5 \
    --device cuda:0
```

The image encoder uses a lower learning rate (`3e-5` by default) than the other components.

### Training outputs

```
work_dir/
└── MedSAM2-2D-baseline-{dataset}-{ref_type}/    # or MedSAM2-2D-with_TRACE-...
    └── {timestamp}/
        ├── latest.pth
        ├── best.pth
        ├── loss_curves.png
        ├── args.json
        └── train_script.py
```

## Testing

```bash
cd <repo>/foundation_models/medsam2

# Baseline MedSAM2 on Colon test set
python test_medsam2_2d.py --data colon --ref_type neighbor \
    --checkpoint work_dir/MedSAM2-2D-baseline-colon-neighbor/<timestamp>/best.pth

# MedSAM2 + TRACE on Colon test set
python test_medsam2_2d.py --data colon --ref_type neighbor --use_trace \
    --checkpoint checkpoints/MedSAM2_latest.pt \
    --model_ckpt work_dir/MedSAM2-2D-with_TRACE-colon-neighbor/<timestamp>/best.pth
```

Both arms are scored via `MedSAM2_2D_Dataset` and report mean Dice and IoU over the test slices.

## Troubleshooting

1. **Module not found**: run the script from the MedSAM2 directory or set PYTHONPATH correctly.
2. **CUDA OOM**: reduce `--batch_size`.
3. **Annotation file missing**: make sure the data directory contains `annotation_dict_middle.json` or `annotation_dict_neighbor.json` (see `data_preparation/data_and_weights.md`).
