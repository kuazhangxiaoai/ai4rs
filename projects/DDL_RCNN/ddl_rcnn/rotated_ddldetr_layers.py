from typing import Tuple, Dict, Optional, Union
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from mmengine.model import BaseModule, ModuleList
from mmdet.models.layers.transformer.detr_layers import DetrTransformerEncoderLayer
from mmdet.utils import ConfigType, OptConfigType
from mmdet.registry import MODELS

class Modulator(BaseModule):
    def __init__(self, init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)

    #def foward(self, feats)

class DDLDetrEncoder(BaseModule):
    def __init__(self, 
                 num_layers: int=1, 
                 num_classes: int=15, 
                 transformer_dim: int=256, 
                 query_ratio: float=0.4,
                 layer_cfg: ConfigType=None,
                 fpn_cfg: OptConfigType = None,
                 init_cfg: OptConfigType = None)->None:
        super().__init__(init_cfg=init_cfg)
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.transformer_dim = transformer_dim
        self.qr = query_ratio
        self.layer_cfg = layer_cfg

        self.fpn = MODELS.build(fpn_cfg) if fpn_cfg is not None else nn.Identity()

    def _init_layers(self) -> None:
        self.class_basic_embeding = torch.nn.Embedding(self.num_classes, self.transformer_dim)
        self.toke_mlp = nn.Linear(self.transformer_dim, self.qr * self.transformer_dim)
        self.encoder_layers = ModuleList(
            [DetrTransformerEncoderLayer(**self.layer_cfg) for _ in range(self.num_layers)]
        )

    def forward(self, query_weights, query_weights_pos, key_padding_mask)->Tensor:
        bs = query_weights.size(0)
        basic_queries = self.class_basic_embeding.weight.unsqueeze(0)
        query_embedding = self.toke_mlp(basic_queries)
        for layer in self.encoder_layers:
            query_weights = layer(
                query_weights,
                key=query_weights_pos,
                key_padding_mask=key_padding_mask
            )
        dynamic_querys = []
        for b in range(bs):
            weighted_queries = F.conv1d(
                query_embedding.unsqueeze(0),
                weight=query_weights[b].unsqueeze(-1),
                groups=self.num_classes
            )
            dynamic_querys.append(weighted_queries)
        dynamic_querys = torch.cat(dynamic_querys, dim=0)
        

        return dynamic_querys.squeeze(1), basic_queries.expand(bs, -1, -1)



