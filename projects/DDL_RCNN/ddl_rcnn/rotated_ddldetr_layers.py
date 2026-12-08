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
        self.mlp = FeatureMLP(in_channels, in_channels // 2, in_channels)
        self.gmp_branch = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(in_channels//2, in_channels//2, kernel_size=1)
        )
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels//2, in_channels//2, kernel_size=1)
        )
        self.out_mlp = FeatureMLP(in_channels, in_channels // 2, out_channels)

    def forward(self, feats: Tensor) -> Tensor:
        """
            Forward pass for the Modulator.

        Args:
            feats (Tensor): Input feature map of shape (B, C, H, W).

        Returns:
            Tensor: Modulated attention map of shape (B, out_channels, 1, 1).
        """
        bs, c, h, w = feats.shape
        x = self.mlp(feats)
        x = x.permute(0, 2, 1).reshape(bs, -1, h, w)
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
        

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        windowed_x = self.window_partion(x, self.window_size)
        num_windows = windowed_x.size(0) // x.size(0)
        flatten_windowed_x = windowed_x.view(num_windows * b, self.window_size * self.window_size, c)
        flattent_windowed_attention = self.multi_head_attention(flatten_windowed_x).permute(0, 2, 1) # [B*num_windows,C, window_size*window_size]
        modulated_windowed_attention = self.modulator(windowed_x)   #[B*num_windows, out_channels, 1, 1]
                
        return self.window_reverse(windowed_x, self.window_size, x.size(1), x.size(2))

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

    def window_reverse(self, windows: Tensor, window_size: int, H: int, W: int) -> Tensor:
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
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x


class DDLDetrHWAEncoder(BaseModule):
    """
        Hierarchical Window Attention Encoder for DDL-DETR.
    """
    def __init__(self, 
                 num_layers: int=1,
                 num_features: int=5, 
                 num_classes: int=15, 
                 in_channels: tuple[int]=(256, 256, 256),
                 transformer_dim: int=256, 
                 query_ratio: float=0.4,
                 layer_cfg: ConfigType=None,
                 fpn_cfg: OptConfigType = None,
                 init_cfg: OptConfigType = None)->None:
        super().__init__(init_cfg=init_cfg)
        self.num_layers = num_layers
        self.num_features = num_features
        self.num_classes = num_classes
        self.transformer_dim = transformer_dim
        self.qr = query_ratio
        self.layer_cfg = layer_cfg

        self.fpn = MODELS.build(fpn_cfg) if fpn_cfg is not None else nn.Identity()

    def _init_layers(self) -> None:
        self.class_basic_embeding = torch.nn.Embedding(self.num_classes, self.transformer_dim)
        self.toke_mlp = nn.Linear(self.transformer_dim, self.qr * self.transformer_dim)
        self.encoder_layers = ModuleList(
            [HierarchicalWindowAttention(**self.layer_cfg) for _ in range(self.num_layers)]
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

    @staticmethod
    @lru_cache
    def build_2d_sincos_position_embedding(
        w: int,
        h: int,
        embed_dim: int = 256,
        temperature: float = 10000.,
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
        return torch.cat(pos_embd, axis=1)[None, :, :]



