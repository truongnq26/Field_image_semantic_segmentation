"""U-Net decoder head for the four feature stages of a ResNet encoder."""

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.utils import resize
from mmseg.registry import MODELS


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, norm_cfg):
        super().__init__()
        self.conv1 = ConvModule(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))
        self.conv2 = ConvModule(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))

    def forward(self, x, skip=None):
        target_size = skip.shape[2:] if skip is not None else (
            x.shape[2] * 2, x.shape[3] * 2)
        x = resize(x, size=target_size, mode='bilinear', align_corners=False)
        if skip is not None:
            x = torch.cat((x, skip), dim=1)
        return self.conv2(self.conv1(x))


@MODELS.register_module()
class ResNetUNetHead(BaseDecodeHead):
    """Classic skip-connected U-Net decoder on a ResNet-34 encoder.

    Expected encoder features have channels ``[64, 128, 256, 512]`` and
    output strides ``[4, 8, 16, 32]``. The decoder produces full crop-size
    logits, which helps retain narrow corridor boundaries.
    """

    def __init__(self, decoder_channels=(256, 128, 64, 32), **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        if len(self.in_channels) != 4 or len(decoder_channels) != 4:
            raise ValueError('ResNetUNetHead requires four encoder stages')
        c1, c2, c3, c4 = self.in_channels
        d3, d2, d1, d0 = decoder_channels
        self.decoder3 = DecoderBlock(c4, c3, d3, self.norm_cfg)
        self.decoder2 = DecoderBlock(d3, c2, d2, self.norm_cfg)
        self.decoder1 = DecoderBlock(d2, c1, d1, self.norm_cfg)
        self.decoder0 = DecoderBlock(d1, 0, d0, self.norm_cfg)
        if self.channels != d0:
            raise ValueError('channels must equal the last decoder channel')

    def forward(self, inputs):
        c1, c2, c3, c4 = self._transform_inputs(inputs)
        x = self.decoder3(c4, c3)
        x = self.decoder2(x, c2)
        x = self.decoder1(x, c1)
        x = self.decoder0(x)
        x = resize(
            x,
            size=(x.shape[2] * 2, x.shape[3] * 2),
            mode='bilinear',
            align_corners=False)
        return self.cls_seg(x)
