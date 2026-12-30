import os, torch, numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from model import MambaSynthCore

TEST_PAIR = "data/BNU/test_pairing_t2w.txt"
INPUT_DIR = "data/BNU/test/input"
TARGET_DIR = "data/BNU/test/target"
SAVE_DIR = "results/BNU_T2w"
MODEL_PATHS = [
    "weights/BNU_T2w_RUN1/best.pt",
    "weights/BNU_T2w_RUN2/best.pt",
    "weights/BNU_T2w_RUN3/best.pt",
    "weights/BNU_T2w_RUN4/best.pt",
]
EMBED_DIM = 48
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def psnr_torch(p, t):
    return 10 * torch.log10(1.0 / (torch.nn.functional.mse_loss(p, t) + 1e-8))


def ssim_torch(x, y, ws=11, sigma=1.5):
    def gw(ws, sigma, ch, device):
        c = torch.arange(ws, device=device) - ws // 2
        g = torch.exp(-(c ** 2) / (2 * sigma * sigma))
        g /= g.sum()
        k = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
        return k.repeat(ch, 1, 1, 1)
    c = x.shape[1]
    w = gw(ws, sigma, c, x.device)
    mu_x = torch.nn.functional.conv2d(x, w, padding=ws // 2, groups=c)
    mu_y = torch.nn.functional.conv2d(y, w, padding=ws // 2, groups=c)
    mu_xy = mu_x * mu_y
    sx2 = torch.nn.functional.conv2d(x * x, w, padding=ws // 2, groups=c) - mu_x * mu_x
    sy2 = torch.nn.functional.conv2d(y * y, w, padding=ws // 2, groups=c) - mu_y * mu_y
    sxy = torch.nn.functional.conv2d(x * y, w, padding=ws // 2, groups=c) - mu_xy
    c1, c2 = 0.0001, 0.0009
    s = ((2 * mu_xy + c1) * (2 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2) + 1e-8)
    return s.mean()


def rmse_torch(p, t):
    return torch.sqrt(torch.nn.functional.mse_loss(p, t))


class TestDataset(Dataset):
    def __init__(self, pair_txt, input_root, target_root):
        self.pairs = []
        with open(pair_txt) as f:
            for line in f:
                if line.strip():
                    s, t = line.strip().split()
                    self.pairs.append((s, t))
        self.inp = Path(input_root)
        self.tgt = Path(target_root)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        s, t = self.pairs[idx]
        src = np.array(Image.open(self.inp / s).convert('L'))
        tgt = np.array(Image.open(self.tgt / t).convert('L'))
        src = np.array(Image.fromarray(src).resize((256, 256), Image.BILINEAR))
        tgt = np.array(Image.fromarray(tgt).resize((256, 256), Image.BILINEAR))
        return (torch.from_numpy(src).float().unsqueeze(0) / 255.0,
                torch.from_numpy(tgt).float().unsqueeze(0) / 255.0, s)


def main():
    models = []
    for p in MODEL_PATHS:
        m = MambaSynthCore(embed_dim=EMBED_DIM).to(DEVICE)
        m.load_state_dict(torch.load(p, map_location=DEVICE)['model'])
        m.eval()
        models.append(m)
    os.makedirs(SAVE_DIR, exist_ok=True)
    loader = DataLoader(TestDataset(TEST_PAIR, INPUT_DIR, TARGET_DIR), batch_size=1)
    ps, ss, rs = [], [], []
    with torch.no_grad():
        for src, tgt, name in loader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            pred = torch.stack([m(src) for m in models]).mean(0).clamp(0, 1)
            ps.append(psnr_torch(pred, tgt).item())
            ss.append(ssim_torch(pred, tgt).item())
            rs.append(rmse_torch(pred, tgt).item())
            sp = os.path.join(SAVE_DIR, name[0])
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            out = (pred.squeeze().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(out, mode='L').save(sp)
    print(f"Images: {len(ps)}")
    print(f"PSNR: {np.mean(ps):.4f} dB")
    print(f"SSIM: {np.mean(ss):.4f}")
    print(f"RMSE: {np.mean(rs):.4f}")


if __name__ == '__main__':
    main()