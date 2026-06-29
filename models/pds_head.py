import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.registry import MODELS


class ASAM(nn.Module):
    def __init__(self, channels, gate_bias=1.5):
        super().__init__()
        self.gate_bias = gate_bias
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.context_fc = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1, bias=False))
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid())
        self.boundary_gate = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.region_gate = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

    def forward(self, x):
        context = self.context_fc(self.global_pool(x))
        x_ctx = x + context
        avg_map = torch.mean(x_ctx, dim=1, keepdim=True)
        max_map, _ = torch.max(x_ctx, dim=1, keepdim=True)
        routing_mask = self.spatial_conv(torch.cat([avg_map, max_map], dim=1))
        boundary_logit = self.boundary_gate(x_ctx)
        region_logit = self.region_gate(x_ctx)
        boundary_gate = torch.sigmoid(boundary_logit + self.gate_bias) * (
            1.0 - routing_mask + 1e-6)
        region_gate = torch.sigmoid(region_logit + self.gate_bias) * routing_mask
        return boundary_gate, region_gate


class SGPM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.boundary_prior = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1, bias=False),
            nn.Sigmoid())

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        self.region_prior = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid())
        self.asam = ASAM(channels)

    def forward(self, x):
        smoothed = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        boundary_response = x - smoothed
        f_bound = self.boundary_prior(boundary_response)

        channel_mean = torch.mean(x, dim=1, keepdim=True)
        grad_x = F.conv2d(channel_mean, self.sobel_x, padding=1)
        grad_y = F.conv2d(channel_mean, self.sobel_y, padding=1)
        gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)
        f_reg = self.region_prior(gradient_magnitude)

        g_bound, g_reg = self.asam(x)
        return x * (1 + f_bound * g_bound + f_reg * g_reg)


class MRFB(nn.Module):
    def __init__(self, in_channels, out_channels, norm_cfg=dict(type='SyncBN')):
        super().__init__()
        self.branch_rate1 = ConvModule(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            dilation=1,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))
        self.branch_rate2 = ConvModule(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=2,
            dilation=2,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))
        self.branch_rate3 = ConvModule(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=3,
            dilation=3,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))
        self.context_fusion = ConvModule(
            out_channels * 3,
            out_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))
        self.sgpm = SGPM(out_channels)
        self.residual_conv = ConvModule(
            in_channels,
            out_channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=None)

    def forward(self, x):
        feat1 = self.branch_rate1(x)
        feat2 = self.branch_rate2(x)
        feat3 = self.branch_rate3(x)
        x_ctx = self.context_fusion(torch.cat([feat1, feat2, feat3], dim=1))
        x_ctx = self.sgpm(x_ctx)
        return x_ctx + self.residual_conv(x)


@MODELS.register_module()
class PDSHead(BaseDecodeHead):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if isinstance(self.in_channels, (list, tuple)):
            in_concat_channels = sum(self.in_channels)
        else:
            in_concat_channels = self.in_channels
        self.mrfb = MRFB(in_concat_channels, self.channels, self.norm_cfg)

    def forward(self, inputs):
        inputs = self._transform_inputs(inputs)
        output = self.mrfb(inputs)
        return self.cls_seg(output)
