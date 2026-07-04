import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ChannelShuffle(nn.Module):
    def __init__(self, groups=4):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c, h, w = x.shape
        if c % self.groups != 0:
            return x
        x = x.view(b, self.groups, c // self.groups, h, w)
        x = x.transpose(1, 2).contiguous()
        return x.view(b, c, h, w)


class GroupWiseAttention(nn.Module):
    """
    Lightweight group-wise attention for local height-map morphology features.
    """
    def __init__(self, channels, groups=4):
        super().__init__()
        assert channels % groups == 0, "channels must be divisible by groups"
        self.groups = groups
        self.fc = nn.Sequential(
            nn.Linear(groups, groups, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_group = x.view(b, self.groups, c // self.groups, h, w)
        weights = x_group.mean(dim=(2, 3, 4))
        weights = self.fc(weights).view(b, self.groups, 1, 1, 1)
        return (x_group * weights).view(b, c, h, w)


class GroupDepthWiseConv(nn.Module):
    """
    Grouped depth-wise convolution with different kernels per group.
    """
    def __init__(self, channels, groups=4, kernels=(3, 5, 7, 3)):
        super().__init__()
        assert channels % groups == 0, "channels must be divisible by groups"
        split_channels = channels // groups
        self.groups = groups
        self.convs = nn.ModuleList()
        for idx in range(groups):
            kernel = kernels[idx % len(kernels)]
            self.convs.append(
                nn.Conv2d(
                    split_channels,
                    split_channels,
                    kernel_size=kernel,
                    padding=kernel // 2,
                    groups=split_channels,
                    bias=False,
                )
            )

    def forward(self, x):
        chunks = torch.chunk(x, self.groups, dim=1)
        return torch.cat([conv(chunk) for conv, chunk in zip(self.convs, chunks)], dim=1)


class FixedHeightGeometryExtractor(nn.Module):
    """
    Fixed Sobel-x, Sobel-y and Laplacian filters for height-cloud geometry cues.
    """
    def __init__(self):
        super().__init__()
        kernels = torch.tensor(
            [
                [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
                [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
                [[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("kernels", kernels, persistent=False)

    def forward(self, x):
        if x.size(1) != 1:
            x = x.mean(dim=1, keepdim=True)
        return F.conv2d(x, self.kernels.to(dtype=x.dtype, device=x.device), padding=1)


class HeightDifferentialStem(nn.Module):
    """
    Height-map stem guided by fixed surface primitives.

    The learnable stem is calibrated by grayscale height, Sobel-x, Sobel-y,
    Laplacian and local contrast maps, making the first stage explicitly
    sensitive to height-cloud discontinuities.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        alpha_init=0.1,
        beta_init=0.05,
        input_mean=(0.485, 0.456, 0.406),
        input_std=(0.229, 0.224, 0.225),
    ):
        super().__init__()
        mid_channels = out_channels // 2
        self.conv_stem = nn.Sequential(
            ConvBNAct(in_channels, mid_channels, kernel_size=3, stride=2),
            ConvBNAct(mid_channels, out_channels, kernel_size=3, stride=2),
        )
        self.geometry = FixedHeightGeometryExtractor()
        self.primitive_gate = nn.Sequential(
            nn.Conv2d(5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )
        self.primitive_bias = nn.Sequential(
            nn.Conv2d(5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        self.register_buffer("input_mean", torch.tensor(input_mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(input_std).view(1, -1, 1, 1), persistent=False)

    def _surface_input(self, x):
        if x.size(1) == self.input_mean.size(1):
            mean = self.input_mean.to(dtype=x.dtype, device=x.device)
            std = self.input_std.to(dtype=x.dtype, device=x.device)
            return x * std + mean
        return x

    def _surface_primitives(self, x):
        surface = self._surface_input(x)
        gray = surface.mean(dim=1, keepdim=True) if surface.size(1) != 1 else surface
        geometry = self.geometry(surface)
        local_mean = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
        contrast = gray - local_mean
        return torch.cat([gray, geometry, contrast], dim=1)

    def forward(self, x):
        feat = self.conv_stem(x)
        primitives = self._surface_primitives(x)
        primitives = F.interpolate(primitives, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gate = self.primitive_gate(primitives)
        bias = self.primitive_bias(primitives)
        return feat * (1.0 + self.alpha * gate) + self.beta * bias


class HeightCloudGeometricStem(nn.Module):
    """
    Two-step convolutional stem calibrated by fixed height derivative cues.

    The derivative path only gates the learnable stem output, so HMCT-Net remains
    a single-stream classifier rather than a dual-branch model.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        alpha_init=0.1,
        input_mean=(0.485, 0.456, 0.406),
        input_std=(0.229, 0.224, 0.225),
    ):
        super().__init__()
        mid_channels = out_channels // 2
        self.conv_stem = nn.Sequential(
            ConvBNAct(in_channels, mid_channels, kernel_size=3, stride=2),
            ConvBNAct(mid_channels, out_channels, kernel_size=3, stride=2),
        )
        self.geometry = FixedHeightGeometryExtractor()
        self.geometry_gate = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.register_buffer("input_mean", torch.tensor(input_mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(input_std).view(1, -1, 1, 1), persistent=False)

    def _geometry_input(self, x):
        if x.size(1) == self.input_mean.size(1):
            mean = self.input_mean.to(dtype=x.dtype, device=x.device)
            std = self.input_std.to(dtype=x.dtype, device=x.device)
            return x * std + mean
        return x

    def forward(self, x):
        feat = self.conv_stem(x)
        geometry = self.geometry(self._geometry_input(x))
        geometry = F.interpolate(geometry, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gate = self.geometry_gate(geometry)
        return feat * (1.0 + self.alpha * gate)


class EfficientCNNBlock(nn.Module):
    """
    ECB-style local block:
    point-wise expansion -> grouped depth-wise conv -> group attention ->
    channel shuffle -> point-wise projection -> residual.
    """
    def __init__(self, channels, expand_ratio=2, groups=4, drop=0.0):
        super().__init__()
        hidden = channels * expand_ratio
        if hidden % groups != 0:
            hidden = math.ceil(hidden / groups) * groups
        self.pre = ConvBNAct(channels, hidden, kernel_size=1)
        self.gdc = GroupDepthWiseConv(hidden, groups=groups)
        self.att = GroupWiseAttention(hidden, groups=groups)
        self.shuffle = ChannelShuffle(groups=groups)
        self.post = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.pre(x)
        y = self.gdc(y)
        y = self.att(y)
        y = self.shuffle(y)
        y = self.post(y)
        y = self.drop(y)
        return self.act(x + y)


class CoordinateAttention(nn.Module):
    """
    Direction-aware coordinate attention for narrow leak traces.
    """
    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.transpose(2, 3)
        return x * self.conv_h(x_h).sigmoid() * self.conv_w(x_w).sigmoid()


class CoordinateAttentionResidual(nn.Module):
    def __init__(self, channels, drop=0.0):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.attn = CoordinateAttention(channels)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.res_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.res_scale * self.drop(self.proj(self.attn(self.norm(x))))


class ModularEfficientCNNBlock(nn.Module):
    """
    ECB decomposition block for local component ablations.
    """
    def __init__(
        self,
        channels,
        expand_ratio=2,
        groups=4,
        drop=0.0,
        use_group_attention=False,
        use_channel_shuffle=False,
        use_coordinate_attention=False,
    ):
        super().__init__()
        hidden = channels * expand_ratio
        if hidden % groups != 0:
            hidden = math.ceil(hidden / groups) * groups
        self.pre = ConvBNAct(channels, hidden, kernel_size=1)
        self.gdc = GroupDepthWiseConv(hidden, groups=groups)
        self.att = GroupWiseAttention(hidden, groups=groups) if use_group_attention else nn.Identity()
        self.shuffle = ChannelShuffle(groups=groups) if use_channel_shuffle else nn.Identity()
        self.post = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.coord = (
            CoordinateAttentionResidual(channels, drop=drop)
            if use_coordinate_attention
            else nn.Identity()
        )

    def forward(self, x):
        y = self.pre(x)
        y = self.gdc(y)
        y = self.att(y)
        y = self.shuffle(y)
        y = self.post(y)
        y = self.drop(y)
        y = self.act(x + y)
        return self.coord(y)


class CoordinateGuidedGDCBlock(nn.Module):
    """
    CG-GDC block:
    point-wise expansion -> GDC -> residual coordinate guidance ->
    point-wise projection -> residual.

    The coordinate path is applied on the expanded hidden feature and starts
    from zero residual scale, so the block begins as a GDC block and learns
    direction-aware refinement only when useful.
    """
    def __init__(self, channels, expand_ratio=2, groups=4, drop=0.0, coord_reduction=64):
        super().__init__()
        hidden = channels * expand_ratio
        if hidden % groups != 0:
            hidden = math.ceil(hidden / groups) * groups
        self.pre = ConvBNAct(channels, hidden, kernel_size=1)
        self.gdc = GroupDepthWiseConv(hidden, groups=groups)
        self.coord_norm = nn.BatchNorm2d(hidden)
        self.coord = CoordinateAttention(hidden, reduction=coord_reduction)
        self.coord_scale = nn.Parameter(torch.zeros(1))
        self.post = nn.Sequential(
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.pre(x)
        y = self.gdc(y)
        y = y + self.coord_scale * self.coord(self.coord_norm(y))
        y = self.post(y)
        y = self.drop(y)
        return self.act(x + y)


class LargeKernelAttentionResidual(nn.Module):
    """
    VAN-style large-kernel spatial attention attached after the stable ECB block.
    """
    def __init__(self, channels, drop=0.0):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
        )
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.dw7 = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=9,
            dilation=3,
            groups=channels,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.post = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.res_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        y = self.pre(self.norm(x))
        y = y * self.pw(self.dw7(self.dw5(y))).sigmoid()
        return x + self.res_scale * self.drop(self.post(y))


class MSCASpatialAttentionResidual(nn.Module):
    """
    SegNeXt-style multi-scale convolutional spatial attention as a baseline add-on.
    """
    def __init__(self, channels, expand_ratio=2, drop=0.0):
        super().__init__()
        hidden = channels * expand_ratio
        self.norm = nn.BatchNorm2d(channels)
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.conv0_1 = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels)
        self.conv0_2 = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels)
        self.conv1_1 = nn.Conv2d(channels, channels, (1, 11), padding=(0, 5), groups=channels)
        self.conv1_2 = nn.Conv2d(channels, channels, (11, 1), padding=(5, 0), groups=channels)
        self.conv2_1 = nn.Conv2d(channels, channels, (1, 21), padding=(0, 10), groups=channels)
        self.conv2_2 = nn.Conv2d(channels, channels, (21, 1), padding=(10, 0), groups=channels)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.ffn = nn.Sequential(
            ConvBNAct(channels, hidden, kernel_size=1),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.attn_scale = nn.Parameter(torch.zeros(1))
        self.ffn_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        y = self.norm(x)
        attn = self.conv0(y)
        attn = attn + self.conv0_2(self.conv0_1(attn))
        attn = attn + self.conv1_2(self.conv1_1(attn))
        attn = attn + self.conv2_2(self.conv2_1(attn))
        x = x + self.attn_scale * self.drop(self.proj(attn).sigmoid() * y)
        return x + self.ffn_scale * self.drop(self.ffn(x))


class AxisContextRecalibration(nn.Module):
    """
    Residual axis-context recalibration for surface-like height maps.
    """
    def __init__(self, channels, reduction=32, drop=0.0):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.norm = nn.BatchNorm2d(channels)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.gate_h = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.gate_w = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.scale = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        y = self.norm(x)
        _, _, h, w = y.shape
        y_h = y.mean(dim=3, keepdim=True)
        y_w = y.mean(dim=2, keepdim=True).transpose(2, 3)
        context = self.reduce(torch.cat([y_h, y_w], dim=2))
        y_h, y_w = torch.split(context, [h, w], dim=2)
        y_w = y_w.transpose(2, 3)
        guided = y * self.gate_h(y_h).sigmoid() * self.gate_w(y_w).sigmoid()
        return x + self.scale * self.drop(self.proj(guided))


class HeightCloudMorphologyBlock(nn.Module):
    """
    HC-Morph block for height-cloud morphology extraction.

    It uses local, large-square, horizontal-band, vertical-band and
    center-surround depth-wise branches, then adaptively selects the branch
    mixture and applies residual axis-context recalibration.
    """
    def __init__(
        self,
        channels,
        band_kernel=11,
        square_kernel=7,
        expand_ratio=2,
        drop=0.0,
        selective_gate=True,
        use_center_surround=True,
        use_axis_context=True,
    ):
        super().__init__()
        if band_kernel % 2 == 0 or square_kernel % 2 == 0:
            raise ValueError("HC-Morph kernels must be odd.")
        self.selective_gate = selective_gate
        self.use_center_surround = use_center_surround
        self.norm = nn.BatchNorm2d(channels)
        self.dw_local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw_square = nn.Conv2d(
            channels,
            channels,
            square_kernel,
            padding=square_kernel // 2,
            groups=channels,
            bias=False,
        )
        self.dw_h = nn.Conv2d(
            channels,
            channels,
            (1, band_kernel),
            padding=(0, band_kernel // 2),
            groups=channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            channels,
            channels,
            (band_kernel, 1),
            padding=(band_kernel // 2, 0),
            groups=channels,
            bias=False,
        )
        self.dw_contrast = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        branch_count = 5 if use_center_surround else 4
        if selective_gate:
            hidden = max(channels // 4, 4)
            self.branch_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * branch_count, hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, branch_count, kernel_size=1),
            )
        else:
            self.branch_gate = None
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.axis_context = AxisContextRecalibration(channels, drop=drop) if use_axis_context else nn.Identity()
        hidden_channels = channels * expand_ratio
        self.ffn = nn.Sequential(
            ConvBNAct(channels, hidden_channels, kernel_size=1),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.norm(x)
        local = self.dw_local(y)
        square = self.dw_square(y)
        horizontal = self.dw_h(y)
        vertical = self.dw_v(y)
        branches = [local, square, horizontal, vertical]
        if self.use_center_surround:
            center_surround = self.dw_contrast(y - F.avg_pool2d(y, kernel_size=3, stride=1, padding=1))
            branches.append(center_surround)
        if self.branch_gate is not None:
            weights = torch.softmax(self.branch_gate(torch.cat(branches, dim=1)), dim=1)
            y = sum(weights[:, idx:idx + 1] * branch for idx, branch in enumerate(branches))
        else:
            y = sum(branches) / float(len(branches))
        x = self.act(x + self.drop(self.mix(y)))
        x = self.axis_context(x)
        return self.act(x + self.drop(self.ffn(x)))


class MorphologySelectiveLargeKernelBlock(nn.Module):
    """
    Height-cloud morphology block with local, square large-kernel, horizontal
    band and vertical band depth-wise branches.
    """
    def __init__(
        self,
        channels,
        band_kernel=11,
        square_kernel=7,
        expand_ratio=2,
        drop=0.0,
        selective_gate=True,
    ):
        super().__init__()
        if band_kernel % 2 == 0 or square_kernel % 2 == 0:
            raise ValueError("Morphology kernels must be odd.")
        self.selective_gate = selective_gate
        self.norm = nn.BatchNorm2d(channels)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw_square = nn.Conv2d(
            channels,
            channels,
            square_kernel,
            padding=square_kernel // 2,
            groups=channels,
            bias=False,
        )
        self.dw_h = nn.Conv2d(
            channels,
            channels,
            (1, band_kernel),
            padding=(0, band_kernel // 2),
            groups=channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            channels,
            channels,
            (band_kernel, 1),
            padding=(band_kernel // 2, 0),
            groups=channels,
            bias=False,
        )
        if selective_gate:
            hidden = max(channels // 4, 4)
            self.branch_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * 4, hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, 4, kernel_size=1),
            )
        else:
            self.branch_gate = None
        self.mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        hidden_channels = channels * expand_ratio
        self.ffn = nn.Sequential(
            ConvBNAct(channels, hidden_channels, kernel_size=1),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.norm(x)
        local = self.dw3(y)
        square = self.dw_square(y)
        horizontal = self.dw_h(y)
        vertical = self.dw_v(y)
        if self.branch_gate is not None:
            weights = torch.softmax(
                self.branch_gate(torch.cat([local, square, horizontal, vertical], dim=1)),
                dim=1,
            )
            y = (
                weights[:, 0:1] * local
                + weights[:, 1:2] * square
                + weights[:, 2:3] * horizontal
                + weights[:, 3:4] * vertical
            )
        else:
            y = 0.25 * (local + square + horizontal + vertical)
        x = self.act(x + self.drop(self.mix(y)))
        return self.act(x + self.drop(self.ffn(x)))


def build_local_cnn_block(
    local_block,
    channels,
    groups=4,
    drop=0.0,
    band_kernel=11,
    square_kernel=7,
):
    if local_block == "efficient":
        return EfficientCNNBlock(channels, groups=groups, drop=drop)
    if local_block == "gdc":
        return ModularEfficientCNNBlock(channels, groups=groups, drop=drop)
    if local_block == "gdc_ga":
        return ModularEfficientCNNBlock(
            channels,
            groups=groups,
            drop=drop,
            use_group_attention=True,
        )
    if local_block == "gdc_cs":
        return ModularEfficientCNNBlock(
            channels,
            groups=groups,
            drop=drop,
            use_channel_shuffle=True,
        )
    if local_block == "gdc_coord":
        return ModularEfficientCNNBlock(
            channels,
            groups=groups,
            drop=drop,
            use_coordinate_attention=True,
        )
    if local_block == "gdc_ga_coord":
        return ModularEfficientCNNBlock(
            channels,
            groups=groups,
            drop=drop,
            use_group_attention=True,
            use_coordinate_attention=True,
        )
    if local_block == "gdc_ga_cs_coord":
        return ModularEfficientCNNBlock(
            channels,
            groups=groups,
            drop=drop,
            use_group_attention=True,
            use_channel_shuffle=True,
            use_coordinate_attention=True,
        )
    if local_block == "cg_gdc":
        return CoordinateGuidedGDCBlock(
            channels,
            groups=groups,
            drop=drop,
        )
    if local_block == "hc_morph":
        return HeightCloudMorphologyBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
        )
    if local_block == "hc_morph_avg":
        return HeightCloudMorphologyBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
            selective_gate=False,
        )
    if local_block == "hc_morph_no_center":
        return HeightCloudMorphologyBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
            use_center_surround=False,
        )
    if local_block == "hc_morph_no_gate":
        return HeightCloudMorphologyBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
            selective_gate=False,
        )
    if local_block == "hc_morph_no_axis":
        return HeightCloudMorphologyBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
            use_axis_context=False,
        )
    if local_block == "efficient_lka":
        return nn.Sequential(
            EfficientCNNBlock(channels, groups=groups, drop=drop),
            LargeKernelAttentionResidual(channels, drop=drop),
        )
    if local_block == "efficient_msca":
        return nn.Sequential(
            EfficientCNNBlock(channels, groups=groups, drop=drop),
            MSCASpatialAttentionResidual(channels, drop=drop),
        )
    if local_block == "efficient_coord":
        return nn.Sequential(
            EfficientCNNBlock(channels, groups=groups, drop=drop),
            CoordinateAttentionResidual(channels, drop=drop),
        )
    if local_block == "heightcloud":
        return MorphologySelectiveLargeKernelBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
        )
    if local_block == "heightcloud_avg":
        return MorphologySelectiveLargeKernelBlock(
            channels,
            band_kernel=band_kernel,
            square_kernel=square_kernel,
            drop=drop,
            selective_gate=False,
        )
    raise ValueError(f"Unknown local_block: {local_block}")


class MCHFusionNeck(nn.Module):
    """
    Lightweight top-down and bottom-up multi-scale fusion neck.
    """
    def __init__(self, channels=160, groups=4, local_block="efficient", drop=0.0):
        super().__init__()
        self.p4_td = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p3_td = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p2_td = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p3_out = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p4_out = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)

    def forward(self, p2, p3, p4):
        p4_td = self.p4_td(p4)
        p3_td = self.p3_td(
            p3 + F.interpolate(p4_td, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2_td = self.p2_td(
            p2 + F.interpolate(p3_td, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3_out = self.p3_out(p3_td + F.interpolate(p2_td, size=p3_td.shape[-2:], mode="area"))
        p4_out = self.p4_out(p4_td + F.interpolate(p3_out, size=p4_td.shape[-2:], mode="area"))
        return p2_td, p3_out, p4_out


class SurfacePyramidFusionNeck(nn.Module):
    """
    Surface-aware pyramid fusion neck.

    Besides top-down and bottom-up fusion, it injects absolute inter-scale
    residuals so the neck can emphasize height discontinuities that appear or
    disappear across pyramid levels.
    """
    def __init__(self, channels=160, groups=4, local_block="hc_morph", drop=0.0):
        super().__init__()
        self.p4_refine = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p3_td = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p2_td = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p3_out = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.p4_out = build_local_cnn_block(local_block, channels, groups=groups, drop=drop)
        self.diff3_td = self._diff_proj(channels)
        self.diff2_td = self._diff_proj(channels)
        self.diff3_bu = self._diff_proj(channels)
        self.diff4_bu = self._diff_proj(channels)
        self.diff3_td_scale = nn.Parameter(torch.zeros(1))
        self.diff2_td_scale = nn.Parameter(torch.zeros(1))
        self.diff3_bu_scale = nn.Parameter(torch.zeros(1))
        self.diff4_bu_scale = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _diff_proj(channels):
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    @staticmethod
    def _resize(x, size, mode):
        return F.interpolate(x, size=size, mode=mode, align_corners=False) if mode == "bilinear" else F.interpolate(x, size=size, mode=mode)

    def forward(self, p2, p3, p4):
        p4_td = self.p4_refine(p4)

        p4_to_p3 = self._resize(p4_td, p3.shape[-2:], mode="bilinear")
        p3_delta = self.diff3_td(torch.abs(p3 - p4_to_p3))
        p3_td = self.p3_td(p3 + p4_to_p3 + self.diff3_td_scale * p3_delta)

        p3_to_p2 = self._resize(p3_td, p2.shape[-2:], mode="bilinear")
        p2_delta = self.diff2_td(torch.abs(p2 - p3_to_p2))
        p2_td = self.p2_td(p2 + p3_to_p2 + self.diff2_td_scale * p2_delta)

        p2_to_p3 = self._resize(p2_td, p3_td.shape[-2:], mode="area")
        p3_delta_bu = self.diff3_bu(torch.abs(p3_td - p2_to_p3))
        p3_out = self.p3_out(p3_td + p2_to_p3 + self.diff3_bu_scale * p3_delta_bu)

        p3_to_p4 = self._resize(p3_out, p4_td.shape[-2:], mode="area")
        p4_delta_bu = self.diff4_bu(torch.abs(p4_td - p3_to_p4))
        p4_out = self.p4_out(p4_td + p3_to_p4 + self.diff4_bu_scale * p4_delta_bu)
        return p2_td, p3_out, p4_out


class SPPClassificationHead(nn.Module):
    """
    SPP-lite classification head over three pyramid maps.
    """
    def __init__(self, channels=160, num_classes=2, bins=(1, 2), dropout=0.2):
        super().__init__()
        pooled_dim = channels * 3 * sum(bin_size * bin_size for bin_size in bins) * 2
        self.bins = bins
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def _pool_one(self, x):
        pooled = []
        for bin_size in self.bins:
            pooled.append(F.adaptive_avg_pool2d(x, bin_size).flatten(1))
            pooled.append(F.adaptive_max_pool2d(x, bin_size).flatten(1))
        return torch.cat(pooled, dim=1)

    def forward(self, pyramid):
        return self.classifier(torch.cat([self._pool_one(x) for x in pyramid], dim=1))


class GatedPyramidClassificationHead(nn.Module):
    """
    Multi-level gated pooling head over the fused pyramid maps.
    """
    def __init__(self, channels=160, num_classes=2, embed_dim=None, dropout=0.2):
        super().__init__()
        embed_dim = embed_dim or channels
        self.proj = nn.ModuleList([nn.Linear(channels, embed_dim) for _ in range(3)])
        hidden = max(embed_dim // 2, 32)
        self.level_gate = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 3),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _pool_one(x):
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_value = F.adaptive_max_pool2d(x, 1).flatten(1)
        return avg + max_value

    def forward(self, pyramid):
        if len(pyramid) != 3:
            raise ValueError(f"Expected three pyramid maps, got {len(pyramid)}")
        pooled = [proj(self._pool_one(x)) for proj, x in zip(self.proj, pyramid)]
        weights = torch.softmax(self.level_gate(torch.cat(pooled, dim=1)), dim=1)
        fused = sum(weights[:, idx:idx + 1] * pooled[idx] for idx in range(3))
        return self.classifier(fused)


class PathMerging(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.downsample(x)


class EfficientMHSA(nn.Module):
    """
    Efficient multi-head self-attention on serialized feature-map tokens.
    """
    def __init__(self, dim, num_heads=4, kv_grid=8, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.kv_grid = kv_grid
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(proj_drop),
        )

    def _reduce_kv(self, x):
        b, n, c = x.shape
        side = int(math.sqrt(n))
        if side * side != n or side <= self.kv_grid:
            return x
        x_map = x.transpose(1, 2).contiguous().view(b, c, side, side)
        x_map = F.adaptive_avg_pool2d(x_map, (self.kv_grid, self.kv_grid))
        return x_map.flatten(2).transpose(1, 2).contiguous()

    def forward(self, x):
        b, n, c = x.shape
        kv_tokens = self._reduce_kv(x)
        q = self.q(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(kv_tokens).view(b, kv_tokens.size(1), 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, c)
        return self.proj(out)


class Top2MoEFeedForward(nn.Module):
    """
    Small Top-2 MoE feed-forward layer used inside the MViTB encoder.
    """
    def __init__(self, dim, hidden_dim=None, num_experts=4, drop=0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.num_experts = num_experts
        self.gate = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden_dim, dim),
            )
            for _ in range(num_experts)
        ])
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        gate_scores = torch.softmax(self.gate(x), dim=-1)
        top_values, top_indices = torch.topk(gate_scores, k=2, dim=-1)
        top_values = top_values / (top_values.sum(dim=-1, keepdim=True) + 1e-6)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-2)
        gathered = torch.gather(
            expert_outputs,
            dim=-2,
            index=top_indices.unsqueeze(-1).expand(-1, -1, -1, x.size(-1)),
        )
        out = (gathered * top_values.unsqueeze(-1)).sum(dim=-2)
        return self.drop(out)


class MViTEncoderLayer(nn.Module):
    def __init__(self, dim, num_heads=4, kv_grid=8, mlp_ratio=3.0, num_experts=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientMHSA(dim, num_heads=num_heads, kv_grid=kv_grid, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.moe = Top2MoEFeedForward(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            num_experts=num_experts,
            drop=drop,
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x


class MultiScaleViTBlock(nn.Module):
    """
    MViTB-style block:
    multi-scale token serialization -> E-MHSA + Top-2 MoE -> spatial restoration.
    """
    def __init__(
        self,
        channels,
        num_heads=4,
        kernels=(2, 3, 5),
        kv_grid=8,
        num_experts=4,
        mlp_ratio=3.0,
        drop=0.0,
    ):
        super().__init__()
        self.serializers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=k, stride=k, padding=0, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            )
            for k in kernels
        ])
        self.encoders = nn.ModuleList([
            MViTEncoderLayer(
                dim=channels,
                num_heads=num_heads,
                kv_grid=kv_grid,
                mlp_ratio=mlp_ratio,
                num_experts=num_experts,
                drop=drop,
            )
            for _ in kernels
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(kernels), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            EfficientCNNBlock(channels, expand_ratio=1, groups=4, drop=drop),
        )
        self.out_scale = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _tokens_to_map(tokens, height, width):
        b, _, c = tokens.shape
        return tokens.transpose(1, 2).contiguous().view(b, c, height, width)

    def forward(self, x):
        target_size = x.shape[-2:]
        restored_maps = []
        for serializer, encoder in zip(self.serializers, self.encoders):
            token_map = serializer(x)
            h, w = token_map.shape[-2:]
            tokens = token_map.flatten(2).transpose(1, 2).contiguous()
            tokens = encoder(tokens)
            token_map = self._tokens_to_map(tokens, h, w)
            token_map = F.interpolate(token_map, size=target_size, mode="bilinear", align_corners=False)
            restored_maps.append(token_map)
        fused = self.fuse(torch.cat(restored_maps, dim=1))
        return x + self.out_scale * fused


def _window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size * window_size, c)


def _window_reverse(windows, window_size, height, width, batch_size):
    x = windows.view(batch_size, height // window_size, width // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch_size, height, width, -1)


class SwinWindowAttention(nn.Module):
    """
    Window self-attention with relative position bias, following the Swin-T
    shifted-window design but operating directly on feature maps.
    """
    def __init__(
        self,
        dim,
        window_size=7,
        num_heads=4,
        attn_drop=0.0,
        proj_drop=0.0,
        use_relative_position_bias=True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_relative_position_bias = use_relative_position_bias
        if use_relative_position_bias:
            table_size = (2 * window_size - 1) * (2 * window_size - 1)
            self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, num_heads))
            coords = torch.stack(torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            ))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += window_size - 1
            relative_coords[:, :, 1] += window_size - 1
            relative_coords[:, :, 0] *= 2 * window_size - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index, persistent=False)
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        else:
            self.register_parameter("relative_position_bias_table", None)
            self.register_buffer("relative_position_index", torch.empty(0, dtype=torch.long), persistent=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(proj_drop),
        )

    def forward(self, x, mask=None):
        b_windows, n_tokens, channels = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(b_windows, n_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.use_relative_position_bias:
            bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
            bias = bias.view(self.window_size * self.window_size, self.window_size * self.window_size, -1)
            attn = attn + bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            n_windows = mask.size(0)
            attn = attn.view(b_windows // n_windows, n_windows, self.num_heads, n_tokens, n_tokens)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n_tokens, n_tokens)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).contiguous().view(b_windows, n_tokens, channels)
        return self.proj(x)


class SwinTransformerMapBlock(nn.Module):
    """
    Swin-T style shifted-window Transformer block for CNN feature maps.
    """
    def __init__(
        self,
        channels,
        num_heads=4,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        use_relative_position_bias=True,
    ):
        super().__init__()
        if shift_size >= window_size:
            raise ValueError("shift_size must be smaller than window_size")
        self.channels = channels
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(channels)
        self.attn = SwinWindowAttention(
            dim=channels,
            window_size=window_size,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_relative_position_bias=use_relative_position_bias,
        )
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, channels),
            nn.Dropout(drop),
        )

    def _attention_mask(self, height, width, device):
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, height, width, 1), device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        count = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                img_mask[:, h_slice, w_slice, :] = count
                count += 1
        mask_windows = _window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x):
        b, c, h, w = x.shape
        shortcut = x
        x_map = x.permute(0, 2, 3, 1).contiguous()
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        if pad_h or pad_w:
            x_map = F.pad(x_map, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = x_map.shape[1], x_map.shape[2]
        y = self.norm1(x_map)
        if self.shift_size > 0:
            y = torch.roll(y, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        windows = _window_partition(y, self.window_size)
        attn_windows = self.attn(windows, mask=self._attention_mask(hp, wp, x.device))
        y = _window_reverse(attn_windows, self.window_size, hp, wp, b)
        if self.shift_size > 0:
            y = torch.roll(y, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        if pad_h or pad_w:
            y = y[:, :h, :w, :].contiguous()
            x_map = x_map[:, :h, :w, :].contiguous()
        x_map = x_map + y
        x_map = x_map + self.mlp(self.norm2(x_map))
        return x_map.permute(0, 3, 1, 2).contiguous()


class MCHybridStage(nn.Module):
    def __init__(
        self,
        channels,
        cnn_depth=2,
        vit_depth=1,
        num_heads=4,
        kv_grid=8,
        num_experts=4,
        drop=0.0,
        local_block="heightcloud",
        band_kernel=11,
        square_kernel=7,
        token_block="mvit",
        swin_window_size=7,
        swin_shift=True,
        swin_relative_position_bias=True,
    ):
        super().__init__()
        blocks = []
        for idx in range(max(cnn_depth, vit_depth)):
            if idx < cnn_depth:
                blocks.append(
                    build_local_cnn_block(
                        local_block,
                        channels,
                        drop=drop,
                        band_kernel=band_kernel,
                        square_kernel=square_kernel,
                    )
                )
            if idx < vit_depth:
                if token_block == "mvit":
                    blocks.append(
                        MultiScaleViTBlock(
                            channels=channels,
                            num_heads=num_heads,
                            kv_grid=kv_grid,
                            num_experts=num_experts,
                            drop=drop,
                        )
                    )
                elif token_block == "swin":
                    blocks.append(
                        SwinTransformerMapBlock(
                            channels=channels,
                            num_heads=num_heads,
                            window_size=swin_window_size,
                            shift_size=(0 if (idx % 2 == 0 or not swin_shift) else swin_window_size // 2),
                            drop=drop,
                            use_relative_position_bias=swin_relative_position_bias,
                        )
                    )
                else:
                    raise ValueError(f"Unknown token_block: {token_block}")
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)


class HMCTBackbone(nn.Module):
    """
    Classification-oriented CNN-Transformer backbone for height maps.
    """
    def __init__(
        self,
        in_channels=3,
        dims=(64, 128, 256, 512),
        cnn_depths=(2, 2, 5, 2),
        vit_depths=(1, 1, 2, 1),
        num_heads=(2, 4, 8, 8),
        kv_grids=(8, 8, 6, 4),
        num_experts=4,
        drop=0.0,
        stem_type="heightcloud",
        local_block="heightcloud",
        band_kernels=(7, 9, 11, 11),
        square_kernels=(5, 7, 7, 7),
        token_block="mvit",
        swin_window_size=7,
        swin_shift=True,
        swin_relative_position_bias=True,
    ):
        super().__init__()
        if stem_type == "heightcloud":
            self.stem = HeightCloudGeometricStem(in_channels, dims[0])
        elif stem_type == "height_differential":
            self.stem = HeightDifferentialStem(in_channels, dims[0])
        elif stem_type == "conv":
            self.stem = nn.Sequential(
                ConvBNAct(in_channels, dims[0] // 2, kernel_size=3, stride=2),
                ConvBNAct(dims[0] // 2, dims[0], kernel_size=3, stride=2),
            )
        else:
            raise ValueError(f"Unknown stem_type: {stem_type}")
        self.stages = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for idx, dim in enumerate(dims):
            self.stages.append(
                MCHybridStage(
                    channels=dim,
                    cnn_depth=cnn_depths[idx],
                    vit_depth=vit_depths[idx],
                    num_heads=num_heads[idx],
                    kv_grid=kv_grids[idx],
                    num_experts=num_experts,
                    drop=drop,
                    local_block=local_block,
                    band_kernel=band_kernels[idx],
                    square_kernel=square_kernels[idx],
                    token_block=token_block,
                    swin_window_size=swin_window_size,
                    swin_shift=swin_shift,
                    swin_relative_position_bias=swin_relative_position_bias,
                )
            )
            if idx < len(dims) - 1:
                self.transitions.append(PathMerging(dim, dims[idx + 1]))

    def forward(self, x):
        features = []
        x = self.stem(x)
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            features.append(x)
            if idx < len(self.transitions):
                x = self.transitions[idx](x)
        return features


class HMCTNet(nn.Module):
    """
    HMCT-Net: Height-Map CNN-Transformer Network.

    height-map image -> geometry-calibrated CNN-Transformer backbone ->
    multi-scale neck -> gated pyramid classification head.
    """
    def __init__(
        self,
        num_classes=2,
        dims=(64, 128, 256, 512),
        neck_dim=160,
        cnn_depths=(2, 2, 5, 2),
        vit_depths=(1, 1, 2, 1),
        drop=0.2,
        stem_type="heightcloud",
        local_block="heightcloud",
        neck_local_block="efficient",
        neck_type="mch",
        neck_drop=0.0,
        head_type="spp",
        band_kernels=(7, 9, 11, 11),
        square_kernels=(5, 7, 7, 7),
        num_heads=(2, 4, 8, 8),
        token_block="mvit",
        swin_window_size=7,
        swin_shift=True,
        swin_relative_position_bias=True,
    ):
        super().__init__()
        self.backbone = HMCTBackbone(
            dims=dims,
            cnn_depths=cnn_depths,
            vit_depths=vit_depths,
            num_heads=num_heads,
            drop=drop,
            stem_type=stem_type,
            local_block=local_block,
            band_kernels=band_kernels,
            square_kernels=square_kernels,
            token_block=token_block,
            swin_window_size=swin_window_size,
            swin_shift=swin_shift,
            swin_relative_position_bias=swin_relative_position_bias,
        )
        self.proj2 = ConvBNAct(dims[1], neck_dim, kernel_size=1)
        self.proj3 = ConvBNAct(dims[2], neck_dim, kernel_size=1)
        self.proj4 = ConvBNAct(dims[3], neck_dim, kernel_size=1)
        if neck_type == "mch":
            self.neck = MCHFusionNeck(
                channels=neck_dim,
                groups=4,
                local_block=neck_local_block,
                drop=neck_drop,
            )
        elif neck_type == "surface":
            self.neck = SurfacePyramidFusionNeck(
                channels=neck_dim,
                groups=4,
                local_block=neck_local_block,
                drop=neck_drop,
            )
        else:
            raise ValueError(f"Unknown neck_type: {neck_type}")
        if head_type == "gated":
            self.head = GatedPyramidClassificationHead(channels=neck_dim, num_classes=num_classes, dropout=drop)
        elif head_type == "spp":
            self.head = SPPClassificationHead(channels=neck_dim, num_classes=num_classes, dropout=drop)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def forward_features(self, x):
        features = self.backbone(x)
        p2 = self.proj2(features[1])
        p3 = self.proj3(features[2])
        p4 = self.proj4(features[3])
        pyramid = self.neck(p2, p3, p4)
        return pyramid, features

    def forward(self, x, return_features=False):
        pyramid, features = self.forward_features(x)
        logits = self.head(pyramid)
        if return_features:
            return logits, {
                "pyramid": pyramid,
                "features": features,
            }
        return logits


class HMCTNetBaseline(HMCTNet):
    """
    Frozen reference structure used as the Stage2 baseline for comparisons.
    """
    def __init__(self, num_classes=2, dims=(64, 128, 256, 512), neck_dim=160, drop=0.2):
        super().__init__(
            num_classes=num_classes,
            dims=dims,
            neck_dim=neck_dim,
            drop=drop,
            stem_type="conv",
            local_block="efficient",
            head_type="spp",
        )


class HMCTNetCNNBaseline(HMCTNet):
    """
    Simplified engineering baseline without the MViT fusion blocks.
    """
    def __init__(self, num_classes=2, dims=(64, 128, 256, 512), neck_dim=160, drop=0.2):
        super().__init__(
            num_classes=num_classes,
            dims=dims,
            neck_dim=neck_dim,
            cnn_depths=(2, 2, 5, 2),
            vit_depths=(0, 0, 0, 0),
            drop=drop,
            stem_type="conv",
            local_block="efficient",
            head_type="spp",
        )


class HCMorphNetCNN(HMCTNet):
    """
    HC-MorphNet-CNN: height-cloud morphology-aware CNN backbone.
    """
    def __init__(self, num_classes=2, dims=(64, 128, 256, 512), neck_dim=160, drop=0.2):
        super().__init__(
            num_classes=num_classes,
            dims=dims,
            neck_dim=neck_dim,
            cnn_depths=(2, 2, 5, 2),
            vit_depths=(0, 0, 0, 0),
            drop=drop,
            stem_type="height_differential",
            local_block="hc_morph",
            neck_local_block="hc_morph",
            neck_type="surface",
            head_type="spp",
            band_kernels=(7, 9, 11, 13),
            square_kernels=(5, 7, 7, 9),
        )


class HCMorphNet(HMCTNet):
    """
    HC-MorphNet with the existing MViT token-mixing blocks kept optional.
    """
    def __init__(self, num_classes=2, dims=(64, 128, 256, 512), neck_dim=160, drop=0.2):
        super().__init__(
            num_classes=num_classes,
            dims=dims,
            neck_dim=neck_dim,
            cnn_depths=(2, 2, 5, 2),
            vit_depths=(1, 1, 2, 1),
            drop=drop,
            stem_type="height_differential",
            local_block="hc_morph",
            neck_local_block="hc_morph",
            neck_type="surface",
            head_type="spp",
            band_kernels=(7, 9, 11, 13),
            square_kernels=(5, 7, 7, 9),
        )


class HCMorphSwinT(HMCTNet):
    """
    HC-MorphSwin-T: HC-Morph local morphology extraction with Swin-T style
    shifted-window Transformer mixing inside the stage backbone.
    """
    def __init__(
        self,
        num_classes=2,
        dims=(96, 192, 384, 768),
        neck_dim=192,
        cnn_depths=(1, 1, 2, 1),
        vit_depths=(0, 0, 6, 0),
        num_heads=(3, 6, 12, 24),
        local_block="hc_morph",
        neck_local_block="hc_morph",
        swin_window_size=5,
        swin_shift=True,
        swin_relative_position_bias=True,
        drop=0.2,
    ):
        super().__init__(
            num_classes=num_classes,
            dims=dims,
            neck_dim=neck_dim,
            cnn_depths=cnn_depths,
            vit_depths=vit_depths,
            num_heads=num_heads,
            drop=drop,
            stem_type="height_differential",
            local_block=local_block,
            neck_local_block=neck_local_block,
            neck_type="surface",
            head_type="spp",
            band_kernels=(7, 9, 11, 13),
            square_kernels=(5, 7, 7, 9),
            token_block="swin",
            swin_window_size=swin_window_size,
            swin_shift=swin_shift,
            swin_relative_position_bias=swin_relative_position_bias,
        )


def build_model(num_classes=2):
    return HCMorphSwinT(num_classes=num_classes)
