import math

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmseg.models.backbones.hrnet import HRNet
from mmseg.registry import MODELS


class LoGFilter(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=7,
        sigma=1.0,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
    ):
        super().__init__()
        self.conv_init = nn.Conv2d(
            in_channels, out_channels, kernel_size=7, stride=1, padding=3)
        self.bn_init = build_norm_layer(norm_cfg, out_channels)[1]

        ax = torch.arange(
            -(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = (xx**2 + yy**2 - 2 * sigma**2) / (
            2 * math.pi * sigma**4) * torch.exp(
                -(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel - kernel.mean()
        if kernel.sum() != 0:
            kernel = kernel / kernel.sum()

        log_kernel = kernel.unsqueeze(0).unsqueeze(0)
        self.log_conv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=out_channels,
            bias=False)
        self.log_conv.weight.data = log_kernel.repeat(out_channels, 1, 1, 1)
        self.log_conv.weight.requires_grad = False

        self.act = nn.ReLU(inplace=True)
        self.norm_log = build_norm_layer(norm_cfg, out_channels)[1]
        self.norm_out = build_norm_layer(norm_cfg, out_channels)[1]

    def forward(self, x):
        x = self.bn_init(self.conv_init(x))
        log_response = self.log_conv(x)
        log_response = self.act(self.norm_log(log_response))
        return self.norm_out(x + log_response)


@MODELS.register_module()
class LoGHRNet(HRNet):
    def __init__(self, extra, use_log_stem=True, **kwargs):
        self.use_log_stem = use_log_stem
        super().__init__(extra, **kwargs)

        if self.use_log_stem:
            self.log_stem = LoGFilter(
                in_channels=3,
                out_channels=64,
                kernel_size=7,
                sigma=1.0,
                norm_cfg=self.norm_cfg)
            self.downsample_conv1 = nn.Conv2d(
                64, 64, kernel_size=3, stride=2, padding=1, bias=False)
            self.downsample_bn1 = build_norm_layer(self.norm_cfg, 64)[1]
            self.downsample_conv2 = nn.Conv2d(
                64, 64, kernel_size=3, stride=2, padding=1, bias=False)
            self.downsample_bn2 = build_norm_layer(self.norm_cfg, 64)[1]

    def _forward_stem(self, x):
        if self.use_log_stem:
            x = self.log_stem(x)
            x = self.relu(self.downsample_bn1(self.downsample_conv1(x)))
            x = self.relu(self.downsample_bn2(self.downsample_conv2(x)))
            return x

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        return x

    def forward(self, x):
        x = self._forward_stem(x)
        x = self.layer1(x)

        x_list = []
        for i in range(self.stage2_cfg['num_branches']):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2(x_list)

        x_list = []
        for i in range(self.stage3_cfg['num_branches']):
            if self.transition2[i] is not None:
                if i < self.stage2_cfg['num_branches']:
                    x_list.append(self.transition2[i](y_list[i]))
                else:
                    x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)

        x_list = []
        for i in range(self.stage4_cfg['num_branches']):
            if self.transition3[i] is not None:
                if i < self.stage3_cfg['num_branches']:
                    x_list.append(self.transition3[i](y_list[i]))
                else:
                    x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        return self.stage4(x_list)
