from typing import Tuple, Dict, Optional, Union
import torch
from functools import lru_cache
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from mmengine.model import BaseModule, ModuleList
from mmdet.models.layers.transformer.detr_layers import DetrTransformerEncoderLayer
from mmdet.utils import ConfigType, OptConfigType
from mmdet.registry import MODELS
from mmcv.cnn.bricks.transformer import MultiheadAttention, FFN

class FeatureMLP(BaseModule):
    def __init__(self, in_channels, hidden_channels, out_channels, init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels)
        )
    def forward(self, x: Tensor) -> Tensor:
        x = x.flatten(2).transpose(1, 2)  # (B, N, C) where N = H*W
        return self.mlp(x)
    
class Modulator(BaseModule):
    def __init__(self, in_channels, out_channels, window_size, init_cfg: OptConfigType = None) -> None:
        """
            Modulator for hierarchical window attention, aiming to capture the global context within each window.
            Args:
                in_channels (int): Number of input channels.
                out_channels (int): Number of output channels.
                window_size (int): Size of the window for attention.
                init_cfg (OptConfigType, optional): Initialization config. Defaults to None.
        """
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.window_size = window_size
        # self.mlp = FeatureMLP(in_channels, in_channels // 2, in_channels)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, out_channels)
        )
        self.gmp_branch = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(out_channels//2, out_channels//2, kernel_size=1)
        )
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels//2, out_channels//2, kernel_size=1)
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels // 2),
            nn.ReLU(),
            nn.Linear(out_channels // 2, out_channels)
        )

    def forward(self, feats: Tensor, h:int, w:int) -> Tensor:
        """
            Forward pass for the Modulator.

        Args:
            feats (Tensor): Input feature map of shape (B, C, H, W).

        Returns:
            Tensor: Modulated attention map of shape (B, out_channels, 1, 1).
        """
        B, N, C = feats.shape
        x = self.mlp(feats)
        x = x.permute(0, 2, 1).reshape(B, -1, h, w)
        x1, x2 = x.chunk(2, dim=1)
        gmp = self.gmp_branch(x1)
        gap = self.gap_branch(x2)
        attn = torch.cat([gmp, gap], dim=1)
        attn = attn.flatten(1)
        out = self.out_mlp(attn)
        out = F.softmax(out, dim=-1)
        return out[:,:, None, None]


class HierarchicalWindowAttention(BaseModule):
    """
        Hierarchical Window Attention for DDL-DETR.
    """
    def __init__(self, in_channels, out_channels, window_size, num_head=8, init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.window_size = window_size
        self.num_head = num_head
        
        self.modulator = Modulator(in_channels, out_channels, window_size)
        self.multi_head_attention = MultiheadAttention(embed_dims=in_channels, num_heads=num_head)
        

    def forward(self, query: Tensor, query_pos: Tensor, key_padding_mask=None) -> Tensor:
        b, c, h, w = query.shape
        query_pos = query_pos.expand(b, -1, h, w)
        windowed_x = self.window_partion(query.permute(0, 2, 3, 1), self.window_size)
        windowed_pos = self.window_partion(query_pos.permute(0, 2, 3, 1), self.window_size)
        num_windows = windowed_x.size(0) // query.size(0)
        flatten_windowed_x = windowed_x.view(num_windows * b, self.window_size * self.window_size, c)
        flatten_windowed_pos = windowed_pos.view(num_windows * b, self.window_size * self.window_size, c)
        flattent_windowed_attention = self.multi_head_attention(
            query=flatten_windowed_x,
            key=flatten_windowed_x,
            value=flatten_windowed_x,
            query_pos=flatten_windowed_pos,
            key_padding_mask=key_padding_mask
        ) # [B*num_windows, window_size*window_size, C]
        modulated_windowed_global_attention = self.modulator(flattent_windowed_attention, h=self.window_size, w=self.window_size)   #[B*num_windows, out_channels, 1, 1]
        
        
        flatten_attention = self.window_reverse(flattent_windowed_attention, self.window_size, h, w, with_window=True)
        modulation = self.window_reverse(modulated_windowed_global_attention.permute(0, 2, 3, 1), 1, h//self.window_size, w//self.window_size)
        for i in range(b):
            _local = flatten_attention[i, :, :, :].view(num_windows, self.window_size*self.window_size, -1)
            _global = modulation[i, :, :, :].unsqueeze(0).expand(num_windows, -1, -1, -1)
        
        
        return self.window_reverse(windowed_x, self.window_size, h, w)

    def window_partion(self, x: Tensor, window_size: int) -> Tensor:
        """
        Partition the input tensor into non-overlapping windows.

        Args:
            x (Tensor): Input tensor of shape (B, H, W, C).
            window_size (int): Size of the window.

        Returns:
            Tensor: Windows of shape (num_windows*B, window_size, window_size, C).
        """
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        return windows

    def window_reverse(self, windows: Tensor, window_size: int, H: int, W: int, with_window=False) -> Tensor:
        """
        Reverse the window partitioning to reconstruct the original tensor.

        Args:
            windows (Tensor): Windows of shape (num_windows*B, window_size, window_size, C).
            window_size (int): Size of the window.
            H (int): Height of the original tensor.
            W (int): Width of the original tensor.

        Returns:
            Tensor: Reconstructed tensor of shape (B, H, W, C).
        """
        B = int(windows.size(0) / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        return x if with_window else x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
            


class DDLDetrHWAEncoder(BaseModule):
    """
        Hierarchical Window Attention Encoder for DDL-DETR.
    """
    def __init__(self, 
                 num_layers: int=1,
                 num_features: int=3, 
                 num_classes: int=15, 
                 in_channels: tuple[int]=(256, 256, 256),
                 transformer_dim: int=256, 
                 query_ratio: float=0.4,
                 layer_cfg: ConfigType=None,
                 fpn_cfg: OptConfigType = None,
                 init_cfg: OptConfigType = None)->None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.num_features = num_features
        self.num_classes = num_classes
        self.transformer_dim = transformer_dim
        self.qr = query_ratio
        self.layer_cfg = layer_cfg

        self.fpn = MODELS.build(fpn_cfg) if fpn_cfg is not None else nn.Identity()

        self._init_layers()

    def _init_layers(self) -> None:
        self.class_basic_embeding = torch.nn.Embedding(self.num_classes, self.transformer_dim)
        self.toke_mlp = nn.Linear(self.transformer_dim, int(self.qr * self.transformer_dim))
        self.encoder_layers = ModuleList(
            [HierarchicalWindowAttention(**self.layer_cfg) for _ in range(self.num_layers)]
        )
        self.down_list = ModuleList(
            [nn.Conv2d(self.in_channels[i], self.in_channels[i+1], kernel_size=3, stride=2, padding=1) for i in range(self.num_features-1)]
        )

    def forward(self, query_weights, query_weights_pos=None, key_padding_mask=None)->Tensor:   
        basic_queries = self.class_basic_embeding.weight.unsqueeze(0)
        query_embedding = self.toke_mlp(basic_queries)
        
        for i, layer in enumerate(self.encoder_layers):         
            bs,c, h, w = query_weights[i].shape
            if i == 0 and query_weights_pos is None:
                query_weights_pos = self.build_2d_sincos_position_embedding(
                    w=w,
                    h=h,
                    embed_dim=self.transformer_dim,
                    flatten=False,
                    device=query_weights[i].device
                )
            else:
                query_weights_pos = self.down_list[i-1](query_weights_pos)
            query_weights[i] = layer(
                query_weights[i],
                query_pos=query_weights_pos,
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

    @staticmethod
    @lru_cache
    def build_2d_sincos_position_embedding(
        w: int,
        h: int,
        embed_dim: int = 256,
        temperature: float = 10000.,
        flatten: bool = True,
        device: Optional[str] = None,
    ) -> Tensor:
        grid_w = torch.arange(w, dtype=torch.float32, device=device)
        grid_h = torch.arange(h, dtype=torch.float32, device=device)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h)
        assert embed_dim % 4 == 0, ('Embed dimension must be divisible by 4 '
                                                'for 2D sin-cos position embedding')
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32, device=device)
        omega = temperature**(omega / -pos_dim)
            
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
            
        pos_embd = [
            torch.sin(out_w),
            torch.cos(out_w),
            torch.sin(out_h),
            torch.cos(out_h)
        ]
        pos_embd = torch.cat(pos_embd, axis=1)[None, :, :]
        
        return pos_embd if flatten else pos_embd.view(1, h, w, embed_dim).permute(0, 3, 1, 2)
        
           

    



