from typing import Tuple, Dict, Optional, Union
import torch
import torch.nn as nn
from mmengine.model import BaseModule, ModuleList
from mmdet.models.layers.transformer.detr_layers import DetrTransformerEncoderLayer
from mmdet.utils import ConfigType, OptConfigType
from mmcv.cnn.bricks.transformer import MultiheadAttention

class Modulator(BaseModule):
    def __init__(self, init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)

    #def foward(self, feats)

class DDLDetrEncoder(BaseModule):
    def __init__(self, num_layers: int, num_classes: int, transformer_dim: int, query_ratio: float,init_cfg: OptConfigType = None)->None:
        super().__init__(init_cfg=init_cfg)
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.transformer_dim = transformer_dim
        self.qr = query_ratio

    def _init_layers(self) -> None:
        self.class_basic_embeding = torch.nn.Embedding(self.num_classes, self.transformer_dim)
        self.toke_mlp = nn.Linear(self.transformer_dim, self.qr * self.transformer_dim)
        #self.encoder_layers = ModuleList(
        #    [for ]
        #)

    def forward(self, query_weights):
        bs = query_weights.size(0)



