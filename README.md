# MambaFusion

Official implementation of **MambaFusion: Lightweight State Space Model Fusion for 3T-to-7T MRI Translation**.

## Structure

- `model.py` — MambaSynthCore model
- `train_core.py` — Training script (DDP + AMP)
- `data_core_enhanced.py` — Data loader with augmentation
- `check_params.py` — Parameter count verification
- `test_unc_t1w.py`, `test_unc_t2w.py`, `test_bnu_t1w.py`, `test_bnu_t2w.py` — Ensemble inference
- `data/` — Dataset root (not included)
- `weights/` — Trained checkpoints (not included)
- `results/` — Output images (not included)

## Environment

    pip install -r requirements.txt

## Training

    python -m torch.distributed.run --nproc_per_node=2 train_core.py \
      --train_pair data/UNC/train_pairing_t1w.txt \
      --val_pair data/UNC/test_pairing_t1w.txt \
      --train_input_root data/UNC/train/input \
      --train_target_root data/UNC/train/target \
      --val_input_root data/UNC/test/input \
      --val_target_root data/UNC/test/target \
      --embed_dim 40 --batch_size 2 --lr 2e-4 \
      --val_every 5 --epochs 200 --save_dir weights/UNC_T1w_RUN1

## Testing

    python test_unc_t1w.py

## Key Results

| Dataset | PSNR (dB) | SSIM | Ensemble | Params |
|---------|-----------|------|----------|--------|
| UNC T1w | 21.25 | 0.7172 | 4 models, d=40 | 4.36M |
| UNC T2w | 25.29 | 0.7666 | 3 models, d=40 | 4.36M |
| BNU T1w | 23.30 | 0.8105 | 3 models, d=48 | 6.27M |
| BNU T2w | 28.02 | 0.8353 | 4 models, d=48 | 6.27M |