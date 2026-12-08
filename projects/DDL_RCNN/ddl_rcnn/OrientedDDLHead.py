from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmengine.config import ConfigDict
from torch import Tensor 
from mmrotate.registry import MODELS

@MODELS.register_module()
class OrientedDDLHead(nn.Module):
    """Oriented DDL Head for object detection."""
    def __init__(self, cls_num, in_channels, out_channels):
        super().__init__()
        self.cls_num = cls_num
        self.in_channels = in_channels
        self.out_channels = out_channels

    

