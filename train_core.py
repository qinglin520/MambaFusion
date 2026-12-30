import argparse, os
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from data_core_enhanced import PairedMRIDatasetEnhanced as PairedMRIDataset
from model import MambaSynthCore, count_parameters


def gaussian_window(ws, sigma, ch, device):
    coords = torch.arange(ws, device=device) - ws // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    kernel = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel.repeat(ch, 1, 1, 1)


def ssim_torch(x, y, ws=11, sigma=1.5):
    c = x.shape[1]
    window = gaussian_window(ws, sigma, c, x.device)
    mu_x = F.conv2d(x, window, padding=ws // 2, groups=c)
    mu_y = F.conv2d(y, window, padding=ws // 2, groups=c)
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=ws // 2, groups=c) - mu_x * mu_x
    sigma_y2 = F.conv2d(y * y, window, padding=ws // 2, groups=c) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, window, padding=ws // 2, groups=c) - mu_xy
    c1, c2 = 0.0001, 0.0009
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-8)
    return ssim_map.mean()


def sobel_edges(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=x.device).view(1, 1, 3, 3)
    return torch.sqrt(F.conv2d(x, kx, padding=1) ** 2 + F.conv2d(x, ky, padding=1) ** 2 + 1e-8)


class TotalLoss(nn.Module):
    def __init__(self, l1=0.5, ssim=1.0, edge=0.5):
        super().__init__()
        self.lambda_l1 = float(l1)
        self.lambda_ssim = float(ssim)
        self.lambda_edge = float(edge)
        self.l1 = nn.SmoothL1Loss()

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_ssim = 1.0 - ssim_torch(pred, target)
        loss_edge = F.l1_loss(sobel_edges(pred), sobel_edges(target))
        total = self.lambda_l1 * loss_l1 + self.lambda_ssim * loss_ssim + self.lambda_edge * loss_edge
        return total, {}


def psnr_torch(pred, target):
    mse = F.mse_loss(pred, target)
    return 10 * torch.log10(1.0 / (mse + 1e-8))


def setup_dist():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world = int(os.environ['WORLD_SIZE'])
        local = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local)
        return True, rank, world, local
    return False, 0, 1, 0


def cleanup(use_ddp):
    if use_ddp and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    model.float()
    psnr_sum = ssim_sum = rmse_sum = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).clamp(0, 1)
        mse = F.mse_loss(pred, y)
        psnr_sum += psnr_torch(pred, y).item()
        ssim_sum += ssim_torch(pred, y).item()
        rmse_sum += torch.sqrt(mse).item()
        n += 1
    if n == 0:
        return {'psnr': 0, 'ssim': 0, 'rmse': 0}
    return {'psnr': psnr_sum / n, 'ssim': ssim_sum / n, 'rmse': rmse_sum / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_pair', required=True)
    parser.add_argument('--val_pair', required=True)
    parser.add_argument('--data_root', default='')
    parser.add_argument('--train_input_root', default='')
    parser.add_argument('--train_target_root', default='')
    parser.add_argument('--val_input_root', default='')
    parser.add_argument('--val_target_root', default='')
    parser.add_argument('--save_dir', default='runs/core')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--embed_dim', type=int, default=40)
    parser.add_argument('--val_every', type=int, default=5)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    args = parser.parse_args()

    use_ddp, rank, world, local = setup_dist()
    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')

    train_set = PairedMRIDataset(
        pair_txt=args.train_pair, input_root=args.train_input_root, target_root=args.train_target_root,
        resize_to=256, patch_size=256, train=True)
    val_set = PairedMRIDataset(
        pair_txt=args.val_pair, input_root=args.val_input_root, target_root=args.val_target_root,
        resize_to=256, patch_size=256, train=False,
        random_hflip=0, random_vflip=0, random_rot90=False)
    sampler = DistributedSampler(train_set, num_replicas=world, rank=rank) if use_ddp else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=(sampler is None),
                              sampler=sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True) if rank == 0 else None

    model = MambaSynthCore(embed_dim=args.embed_dim).to(device)
    if use_ddp:
        model = DDP(model, device_ids=[local], output_device=local, find_unused_parameters=False)
    if rank == 0:
        print(f"Model params: {count_parameters(model.module if use_ddp else model) / 1e6:.3f}M")

    criterion = TotalLoss(l1=0.5, ssim=1.0, edge=0.5)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)

    best_psnr = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if sampler:
            sampler.set_epoch(epoch)
        if epoch <= args.warmup_epochs:
            lr_scale = epoch / max(args.warmup_epochs, 1)
            for pg in optimizer.param_groups:
                pg['lr'] = args.lr * lr_scale

        run_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch:03d}', disable=(rank != 0))
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=args.use_amp):
                pred = model(x)
                loss, _ = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item()
            if rank == 0:
                pbar.set_postfix(loss=f'{loss.item():.4f}')

        if epoch > args.warmup_epochs:
            scheduler.step()
        if epoch >= 100:
            criterion.lambda_l1, criterion.lambda_ssim, criterion.lambda_edge = 0.1, 2.0, 1.0

        if use_ddp:
            loss_t = torch.tensor([run_loss], device=device)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            run_loss = loss_t.item() / world

        if rank == 0:
            avg_loss = run_loss / len(train_loader)
            if (epoch % args.val_every == 0) or (epoch == args.epochs):
                val_m = validate(model.module if use_ddp else model, val_loader, device)
                print(f'Epoch {epoch:03d} | loss={avg_loss:.4f} | PSNR={val_m["psnr"]:.4f} | SSIM={val_m["ssim"]:.4f}')
                if val_m['psnr'] > best_psnr:
                    best_psnr = val_m['psnr']
                    torch.save({'model': (model.module if use_ddp else model).state_dict()}, save_dir / 'best.pt')
            else:
                print(f'Epoch {epoch:03d} | loss={avg_loss:.4f}')

            ckpt_model = model.module if use_ddp else model
            torch.save({'model': ckpt_model.state_dict()}, save_dir / 'last.pt')
            if epoch >= args.epochs - 20:
                torch.save(ckpt_model.state_dict(), save_dir / f'epoch_{epoch:03d}.pt')

        if use_ddp:
            dist.barrier()
    cleanup(use_ddp)


if __name__ == '__main__':
    main()