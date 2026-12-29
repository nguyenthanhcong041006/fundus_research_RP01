"""Self-contained UNet, AttentionUNet, and Gaussian sliding-window inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = "batch", num_groups: int = 8):
        super().__init__()
        if norm_type == "group":
            g = num_groups if out_channels % num_groups == 0 else (4 if out_channels % 4 == 0 else 1)
            norm1: nn.Module = nn.GroupNorm(g, out_channels)
            norm2: nn.Module = nn.GroupNorm(g, out_channels)
        else:
            norm1 = nn.BatchNorm2d(out_channels)
            norm2 = nn.BatchNorm2d(out_channels)

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm1,
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm2,
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = "batch", num_groups: int = 8):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, norm_type=norm_type, num_groups=num_groups),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        norm_type: str = "batch",
        num_groups: int = 8,
    ):
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, norm_type=norm_type, num_groups=num_groups)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        bilinear: bool = True,
        norm_type: str = "batch",
        num_groups: int = 8,
    ):
        super().__init__()
        factor = 2 if bilinear else 1
        self.inc = DoubleConv(in_channels, 64, norm_type=norm_type, num_groups=num_groups)
        self.down1 = Down(64, 128, norm_type=norm_type, num_groups=num_groups)
        self.down2 = Down(128, 256, norm_type=norm_type, num_groups=num_groups)
        self.down3 = Down(256, 512, norm_type=norm_type, num_groups=num_groups)
        self.down4 = Down(512, 1024 // factor, norm_type=norm_type, num_groups=num_groups)
        self.up1 = Up(1024, 512 // factor, bilinear, norm_type=norm_type, num_groups=num_groups)
        self.up2 = Up(512, 256 // factor, bilinear, norm_type=norm_type, num_groups=num_groups)
        self.up3 = Up(256, 128 // factor, bilinear, norm_type=norm_type, num_groups=num_groups)
        self.up4 = Up(128, 64, bilinear, norm_type=norm_type, num_groups=num_groups)
        self.outc = OutConv(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(f_g, f_int, kernel_size=1, bias=True), nn.BatchNorm2d(f_int))
        self.w_x = nn.Sequential(nn.Conv2d(f_l, f_int, kernel_size=1, bias=True), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, kernel_size=1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x * self.psi(self.relu(self.w_g(g) + self.w_x(x)))


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 4):
        super().__init__()
        f = [64, 128, 256, 512, 1024]
        self.conv1 = ConvBlock(in_channels, f[0])
        self.maxpool1 = nn.MaxPool2d(2)
        self.conv2 = ConvBlock(f[0], f[1])
        self.maxpool2 = nn.MaxPool2d(2)
        self.conv3 = ConvBlock(f[1], f[2])
        self.maxpool3 = nn.MaxPool2d(2)
        self.conv4 = ConvBlock(f[2], f[3])
        self.maxpool4 = nn.MaxPool2d(2)
        self.conv5 = ConvBlock(f[3], f[4])

        self.up5 = nn.ConvTranspose2d(f[4], f[3], kernel_size=2, stride=2)
        self.att5 = AttentionGate(f[3], f[3], f[2])
        self.up_conv5 = ConvBlock(f[4], f[3])

        self.up4 = nn.ConvTranspose2d(f[3], f[2], kernel_size=2, stride=2)
        self.att4 = AttentionGate(f[2], f[2], f[1])
        self.up_conv4 = ConvBlock(f[3], f[2])

        self.up3 = nn.ConvTranspose2d(f[2], f[1], kernel_size=2, stride=2)
        self.att3 = AttentionGate(f[1], f[1], f[0])
        self.up_conv3 = ConvBlock(f[2], f[1])

        self.up2 = nn.ConvTranspose2d(f[1], f[0], kernel_size=2, stride=2)
        self.att2 = AttentionGate(f[0], f[0], f[0] // 2)
        self.up_conv2 = ConvBlock(f[1], f[0])

        self.outc = nn.Conv2d(f[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(self.maxpool1(x1))
        x3 = self.conv3(self.maxpool2(x2))
        x4 = self.conv4(self.maxpool3(x3))
        x5 = self.conv5(self.maxpool4(x4))

        u5 = self.up5(x5)
        d5 = self.up_conv5(torch.cat((self.att5(u5, x4), u5), dim=1))
        u4 = self.up4(d5)
        d4 = self.up_conv4(torch.cat((self.att4(u4, x3), u4), dim=1))
        u3 = self.up3(d4)
        d3 = self.up_conv3(torch.cat((self.att3(u3, x2), u3), dim=1))
        u2 = self.up2(d3)
        d2 = self.up_conv2(torch.cat((self.att2(u2, x1), u2), dim=1))
        return self.outc(d2)


def create_gaussian_weight_window(patch_size: int = 512, sigma_scale: float = 0.25) -> torch.Tensor:
    sigma = patch_size * sigma_scale
    y = torch.linspace(-patch_size / 2.0, patch_size / 2.0, patch_size)
    x = torch.linspace(-patch_size / 2.0, patch_size / 2.0, patch_size)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    w = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    w = w / w.max()
    return w.float().unsqueeze(0).unsqueeze(0)


def sliding_window_inference(
    model: nn.Module,
    image_tensor: torch.Tensor,
    patch_size: int = 512,
    stride: int = 512,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    use_amp: bool = False,
) -> torch.Tensor:
    model.eval()
    dev = torch.device(device)
    b, _, h, w = image_tensor.shape
    assert b == 1, "sliding_window_inference expects batch size 1."

    weight_window = create_gaussian_weight_window(patch_size).to(dev)
    y_steps = list(range(0, h - patch_size + 1, stride))
    if y_steps[-1] != h - patch_size:
        y_steps.append(h - patch_size)
    x_steps = list(range(0, w - patch_size + 1, stride))
    if x_steps[-1] != w - patch_size:
        x_steps.append(w - patch_size)
    coords = [(ys, xs) for ys in y_steps for xs in x_steps]

    accum_probs: torch.Tensor | None = None
    accum_weights = torch.zeros((1, 1, h, w), device=dev, dtype=torch.float32)
    amp_enabled = use_amp and dev.type == "cuda"

    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            patches = torch.cat(
                [image_tensor[:, :, ys : ys + patch_size, xs : xs + patch_size] for ys, xs in batch_coords],
                dim=0,
            ).to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                probs = torch.sigmoid(model(patches))
            probs = probs.float()
            if accum_probs is None:
                accum_probs = torch.zeros((1, probs.shape[1], h, w), device=dev, dtype=torch.float32)
            for j, (ys, xs) in enumerate(batch_coords):
                accum_probs[:, :, ys : ys + patch_size, xs : xs + patch_size] += probs[j : j + 1] * weight_window
                accum_weights[:, :, ys : ys + patch_size, xs : xs + patch_size] += weight_window

    assert accum_probs is not None
    return accum_probs / torch.clamp(accum_weights, min=1e-6)
