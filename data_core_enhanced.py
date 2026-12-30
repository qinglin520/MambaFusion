import random
import numpy as np
from pathlib import Path
import albumentations as A
from PIL import Image
import torch
from torch.utils.data import Dataset


class PairedMRIDatasetEnhanced(Dataset):
    def __init__(self, pair_txt, input_root, target_root, resize_to=256, patch_size=256,
                 train=True, random_hflip=0.5, random_vflip=0.5, random_rot90=True,
                 use_mixup=True, mix_prob=0.3):
        self.input_root = Path(input_root)
        self.target_root = Path(target_root)
        self.img_size = resize_to
        self.train = train
        self.use_mixup = use_mixup
        self.mix_prob = mix_prob
        self.pairs = []
        with open(pair_txt) as f:
            for line in f:
                if line.strip():
                    src, tgt = line.strip().split()
                    self.pairs.append((src, tgt))

        if train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.3),
                A.Rotate(limit=45, p=0.3),
                A.Transpose(p=0.3),
                A.Resize(height=self.img_size, width=self.img_size)
            ], additional_targets={'target': 'image'})
        else:
            self.transform = A.Compose([A.Resize(height=self.img_size, width=self.img_size)],
                                       additional_targets={'target': 'image'})

    def __len__(self):
        return len(self.pairs)

    def _load(self, path):
        return np.array(Image.open(path).convert('L'))

    def _mixup(self, src1, tgt1, src2, tgt2, mode='mixup'):
        # 对 input(src) 与 target(tgt) 分别混合，但使用同一个 lam / 同一块 cutmix 区域，
        # 保证输入与标签在空间上一一对应。
        lam = np.random.beta(0.2, 0.2)
        if mode == 'mixup':
            mixed_src = lam * src1 + (1 - lam) * src2
            mixed_tgt = lam * tgt1 + (1 - lam) * tgt2
            return mixed_src, mixed_tgt
        else:
            _, h, w = src1.shape
            cx, cy = np.random.uniform(0, w), np.random.uniform(0, h)
            cw, ch = int(w * np.sqrt(1 - lam)), int(h * np.sqrt(1 - lam))
            x0, y0 = max(int(cx - cw / 2), 0), max(int(cy - ch / 2), 0)
            x1, y1 = min(int(cx + cw / 2), w), min(int(cy + ch / 2), h)
            mixed_src = src1.clone()
            mixed_tgt = tgt1.clone()
            mixed_src[:, y0:y1, x0:x1] = src2[:, y0:y1, x0:x1]
            mixed_tgt[:, y0:y1, x0:x1] = tgt2[:, y0:y1, x0:x1]
            return mixed_src, mixed_tgt

    def __getitem__(self, idx):
        src_n, tgt_n = self.pairs[idx]
        src = self._load(self.input_root / src_n)
        tgt = self._load(self.target_root / tgt_n)
        trans = self.transform(image=src, target=tgt)
        src, tgt = trans['image'], trans['target']
        src_t = torch.from_numpy(src).float().unsqueeze(0) / 255.0
        tgt_t = torch.from_numpy(tgt).float().unsqueeze(0) / 255.0
        if self.train and self.use_mixup and random.random() < self.mix_prob:
            mix_idx = random.randint(0, len(self) - 1)
            mix_src_n, mix_tgt_n = self.pairs[mix_idx]
            mix_src = self._load(self.input_root / mix_src_n)
            mix_tgt = self._load(self.target_root / mix_tgt_n)
            mix_trans = self.transform(image=mix_src, target=mix_tgt)
            mix_src_t = torch.from_numpy(mix_trans['image']).float().unsqueeze(0) / 255.0
            mix_tgt_t = torch.from_numpy(mix_trans['target']).float().unsqueeze(0) / 255.0
            mode = 'mixup' if random.random() < 0.5 else 'cutmix'
            src_t, tgt_t = self._mixup(src_t, tgt_t, mix_src_t, mix_tgt_t, mode)
        return src_t, tgt_t
