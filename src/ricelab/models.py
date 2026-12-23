"""Every architecture in the project: custom CNN with attention, autoencoder,
CNN-plus-transformer hybrid, and ImageNet backbones."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Which feature maps matter: pooled descriptors through a bottleneck MLP."""

    def __init__(self, channels: int, squeeze: int = 8):
        super().__init__()
        hidden = max(4, channels // squeeze)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))

    def forward(self, x):
        b, c, _, _ = x.shape
        weight = self.fc(x.mean((2, 3))) + self.fc(x.amax((2, 3)))
        return x * torch.sigmoid(weight).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """Where on the leaf to look."""

    def __init__(self, kernel: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x):
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(pooled))


class CBAM(nn.Module):
    """Channel attention then spatial attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.channel, self.spatial = ChannelAttention(channels), SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


class Stage(nn.Module):
    """Two convolutions, attention, then halve the resolution."""

    def __init__(self, a: int, b: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU(),
            CBAM(b), nn.MaxPool2d(2))

    def forward(self, x):
        return self.body(x)


class CustomCNN(nn.Module):
    """Four attention stages and a pooled classifier, about 1.3M parameters.

    With ``heads=2`` it returns ``(disease logits, healthy-or-not logits)`` for the
    multitask experiment.
    """

    def __init__(self, classes: int, widths=(32, 64, 128, 192), heads: int = 1):
        super().__init__()
        chans = [3, *widths]
        self.features = nn.Sequential(*[Stage(chans[i], chans[i + 1]) for i in range(len(widths))])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(widths[-1], classes)
        self.healthy_head = nn.Linear(widths[-1], 2) if heads > 1 else None

    def embed(self, x):
        return self.drop(self.pool(self.features(x)).flatten(1))

    def forward(self, x):
        z = self.embed(x)
        if self.healthy_head is not None:
            return self.head(z), self.healthy_head(z)
        return self.head(z)


class ConvAutoencoder(nn.Module):
    """Squeezes a photo to ``latent`` numbers and rebuilds it, using no labels."""

    def __init__(self, latent: int = 128):
        super().__init__()

        def down(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.GELU())

        def up(a, b):
            return nn.Sequential(nn.ConvTranspose2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.GELU())

        self.encoder = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256))
        self.to_latent = nn.Linear(256, latent)
        self.from_latent = nn.Linear(latent, 256)
        self.decoder = nn.Sequential(up(256, 128), up(128, 64), up(64, 32),
                                     nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def encode(self, x):
        f = self.encoder(x)
        return self.to_latent(f.mean((2, 3))), f.shape[-2:]

    def forward(self, x):
        z, size = self.encode(x)
        f = self.from_latent(z)[:, :, None, None].expand(-1, -1, *size)
        return torch.tanh(self.decoder(f)), z


def corrupt(x, noise: float = 0.25, holes: float = 0.2):
    """Noise plus random cut-outs: the input of the denoising autoencoder."""
    out = x + noise * torch.randn_like(x)
    if holes > 0:
        mask = (torch.rand(x.shape[0], 1, x.shape[2] // 8, x.shape[3] // 8,
                           device=x.device) > holes).float()
        out = out * F.interpolate(mask, size=x.shape[-2:], mode="nearest")
    return out


class CNNTransformer(nn.Module):
    """Convolutions for lesion texture, then self-attention across the whole leaf."""

    def __init__(self, classes: int, img_size: int = 160, width: int = 160,
                 depth: int = 2, heads: int = 4):
        super().__init__()
        self.stem = nn.Sequential(Stage(3, 32), Stage(32, 64), Stage(64, width))   # /8
        patches = (img_size // 8) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.zeros(1, patches + 1, width))
        layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout=0.1,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        f = self.stem(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), f], 1) + self.pos[:, : f.shape[1] + 1]
        return self.head(self.norm(self.encoder(tokens)[:, 0]))


def pretrained(arch: str, classes: int, frozen: bool = False):
    """An ImageNet backbone from timm, optionally with only the head trainable."""
    import timm

    model = timm.create_model(arch, pretrained=True, num_classes=classes)
    if frozen:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model
