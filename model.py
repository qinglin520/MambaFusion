import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        ca = self.channel_att(x)
        x = x * ca
        sa = self.spatial_att(torch.cat([x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True)[0]], dim=1))
        return x * sa


class WaveletSkipEnhance(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = 0.1
        self.gamma_lh = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma_hl = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma_hh = nn.Parameter(torch.zeros(1, channels, 1, 1))
        ll = torch.tensor([[1., 1.], [1., 1.]]) / 2
        lh = torch.tensor([[1., -1.], [1., -1.]]) / 2
        hl = torch.tensor([[1., 1.], [-1., -1.]]) / 2
        hh = torch.tensor([[1., -1.], [-1., 1.]]) / 2
        self.register_buffer('ll', ll[None, None])
        self.register_buffer('lh', lh[None, None])
        self.register_buffer('hl', hl[None, None])
        self.register_buffer('hh', hh[None, None])

    def forward(self, x):
        b, c, h, w = x.shape
        ll = F.conv2d(x, self.ll.expand(c, 1, 2, 2), stride=2, groups=c)
        lh = F.conv2d(x, self.lh.expand(c, 1, 2, 2), stride=2, groups=c) * torch.tanh(self.gamma_lh)
        hl = F.conv2d(x, self.hl.expand(c, 1, 2, 2), stride=2, groups=c) * torch.tanh(self.gamma_hl)
        hh = F.conv2d(x, self.hh.expand(c, 1, 2, 2), stride=2, groups=c) * torch.tanh(self.gamma_hh)
        rec = (F.conv_transpose2d(ll, self.ll.expand(c, 1, 2, 2), stride=2, groups=c) +
               F.conv_transpose2d(lh, self.lh.expand(c, 1, 2, 2), stride=2, groups=c) +
               F.conv_transpose2d(hl, self.hl.expand(c, 1, 2, 2), stride=2, groups=c) +
               F.conv_transpose2d(hh, self.hh.expand(c, 1, 2, 2), stride=2, groups=c))
        if rec.shape[-2:] != (h, w):
            rec = rec[..., :h, :w]
        return x + self.alpha * rec


class ConvMambaBlock(nn.Module):
    def __init__(self, dim, expand=2):
        super().__init__()
        inner = dim * expand
        self.norm1 = LayerNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, inner, 3, padding=1, groups=dim)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(inner, dim, 1)
        self.norm2 = LayerNorm2d(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1)
        )
        self.cbam = CBAM(dim)

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + shortcut
        x = self.cbam(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, bias=False)

    def forward(self, x):
        return self.deconv(x)


class MambaSynthCore(nn.Module):
    def __init__(self, in_chans=1, out_chans=1, embed_dim=28, depths=(2, 2, 2, 2)):
        super().__init__()
        dims = [embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
        self.stem = nn.Conv2d(in_chans, dims[0], 3, padding=1, bias=False)
        self.enc1 = nn.Sequential(*[ConvMambaBlock(dims[0]) for _ in range(depths[0])])
        self.down1 = Downsample(dims[0], dims[1])
        self.enc2 = nn.Sequential(*[ConvMambaBlock(dims[1]) for _ in range(depths[1])])
        self.down2 = Downsample(dims[1], dims[2])
        self.enc3 = nn.Sequential(*[ConvMambaBlock(dims[2]) for _ in range(depths[2])])
        self.down3 = Downsample(dims[2], dims[3])
        self.bottleneck = nn.Sequential(*[ConvMambaBlock(dims[3]) for _ in range(depths[3])])
        self.wes1 = WaveletSkipEnhance(dims[0])
        self.wes2 = WaveletSkipEnhance(dims[1])
        self.wes3 = WaveletSkipEnhance(dims[2])
        self.up3 = Upsample(dims[3], dims[2])
        self.dec3 = nn.Sequential(*[ConvMambaBlock(dims[2]) for _ in range(depths[2])])
        self.up2 = Upsample(dims[2], dims[1])
        self.dec2 = nn.Sequential(*[ConvMambaBlock(dims[1]) for _ in range(depths[1])])
        self.up1 = Upsample(dims[1], dims[0])
        self.dec1 = nn.Sequential(*[ConvMambaBlock(dims[0]) for _ in range(depths[0])])
        self.out_proj = nn.Conv2d(dims[0], out_chans, 3, padding=1, bias=True)

    def forward(self, x):
        identity = x
        x0 = self.stem(x)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))
        d3 = self.dec3(self.up3(b) + self.wes3(e3))
        d2 = self.dec2(self.up2(d3) + self.wes2(e2))
        d1 = self.dec1(self.up1(d2) + self.wes1(e1))
        out = self.out_proj(d1)
        return torch.clamp(out + identity, 0.0, 1.0)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
