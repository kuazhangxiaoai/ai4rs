from typing import Tuple, Dict, Optional, Union
import torch
from functools import lru_cache
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from mmengine.model import BaseModule, ModuleList, Sequential
from mmdet.models.layers.transformer.detr_layers import DetrTransformerEncoderLayer
from mmdet.utils import ConfigType, OptConfigType
from mmdet.registry import MODELS
from mmcv.cnn.bricks.transformer import MultiheadAttention
from mmcv.cnn.bricks import Linear
from mmcv.cnn import build_norm_layer, build_activation_layer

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
    def __init__(self, in_channels, hidden_channels, out_channels, window_size, init_cfg: OptConfigType = None) -> None:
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
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.window_size = window_size
       
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels)
        )
        self.gmp_branch = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(hidden_channels//2, hidden_channels//2, kernel_size=1)
        )
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_channels//2, hidden_channels//2, kernel_size=1)
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.LayerNorm(hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, out_channels)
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

class MLP(BaseModule):
    def __init__(self, in_channels, hidden_channels, out_channels, init_cfg: OptConfigType = None):
        super().__init__(init_cfg=init_cfg)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)

class HierarchicalWindowAttention(BaseModule):
    """
        Hierarchical Window Attention for DDL-DETR.
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            window_size (int): Size of the window for attention.
            num_head (int, optional): Number of attention heads. Defaults to 8.
            init_cfg (OptConfigType, optional): Initialization config. Defaults to None.
    """
    def __init__(self, 
                 in_channels, 
                 hidden_channels, 
                 out_channels, 
                 window_size, 
                 num_head=8, 
                 init_cfg: OptConfigType = None, 
                 norm_cfg=dict(type='LN', eps=1e-6) ,
                 act_cfg=dict(type='ReLU')) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.window_size = window_size
        self.num_head = num_head
        
        self.modulator = Modulator(
            self.hidden_channels, 
            self.hidden_channels * 2,
            self.hidden_channels,
            self.window_size
        )
        self.windowed_multi_head_attention = MultiheadAttention(embed_dims=in_channels, num_heads=num_head, batch_first=True)
        self.windowed_proj = MLP(in_channels, hidden_channels * 2, hidden_channels)
        
        self.cross_multi_head_attention = MultiheadAttention(embed_dims=hidden_channels, num_heads=num_head, batch_first=True)
        self.cross_proj = MLP(hidden_channels, hidden_channels * 2, out_channels)
                
        
    def forward(self, query: Tensor, query_pos: Tensor, key_padding_mask:Tensor=None) -> Tensor:
        """
        Forward pass for the Hierarchical Window Attention.

        Args:
            query (Tensor): Input query tensor of shape (B, C, H, W).
            query_pos (Tensor): Positional encoding for the query tensor of shape (B, C, H, W).
            key_padding_mask (Tensor, optional): Mask for the attention mechanism. Defaults to None.

        Returns:
            Tensor: Output tensor after hierarchical window attention of shape (B, C, H, W).
        """
        b, _, h, w = query.shape
        windowed_x = self.window_partion(query.permute(0, 2, 3, 1).contiguous(), self.window_size)
        num_windows = windowed_x.size(0) // query.size(0)
        flatten_windowed_x = windowed_x.view(num_windows * b, self.window_size * self.window_size, -1)
        
        if query_pos is not None:
            query_pos = query_pos.expand(b, -1, h, w)
            windowed_pos = self.window_partion(query_pos.permute(0, 2, 3, 1).contiguous(), self.window_size)
            flatten_windowed_pos = windowed_pos.view(num_windows * b, self.window_size * self.window_size, -1)
        else:
            flatten_windowed_pos = None

        flattent_windowed_attention = self.windowed_multi_head_attention(
            query=flatten_windowed_x,
            key=flatten_windowed_x,
            value=flatten_windowed_x,
            query_pos=flatten_windowed_pos,
            key_padding_mask=key_padding_mask
        ) # [B*num_windows, window_size*window_size, C]
        flattent_windowed_attention = self.windowed_proj(flattent_windowed_attention)
        
        modulated_windowed_global_attention = self.modulator(
            flattent_windowed_attention, 
            h=self.window_size, 
            w=self.window_size
        ) # [B*num_windows, hidden_channels, 1, 1]
        flatten_attention = self.window_reverse(
            flattent_windowed_attention, 
            self.window_size, 
            h, 
            w, 
            with_window=True
        )
        modulation = self.window_reverse(
            modulated_windowed_global_attention.permute(0, 2, 3, 1), 
            1, 
            h//self.window_size, 
            w//self.window_size
        )
        outs = []
        for i in range(b):
            _local = flatten_attention[i, :, :, :].view(num_windows, self.window_size*self.window_size, -1)
            _global = modulation[i, :, :, :].view(num_windows,-1).unsqueeze(0).expand(num_windows, -1, -1)
            _global_attn = self.cross_multi_head_attention(
                query = _local,
                key = _global,
                value = _global,
                query_pos = None,
                key_padding_mask = None
            )

            #align channel
            _global_attn = self.cross_proj(_global_attn).view(num_windows, self.window_size, self.window_size, -1)
            _global_attn = self.window_reverse(_global_attn, self.window_size, h, w, with_window=False)
            
            outs.append(_global_attn.permute(0, 3, 1, 2).contiguous())
        
        return torch.concatenate(outs, dim=0)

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
            with_window (bool): Whether returning the tensor with window dimensions.
        Returns:
            Tensor: Reconstructed tensor of shape (B, H, W, C).
        """
        B = int(windows.size(0) / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        return x if with_window else x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)

class HWALayer(BaseModule):
    def __init__(self, 
                 in_channels: int,
                 hidden_channels: Tuple[int],
                 out_channels: int,
                 window_size: int,
                 num_head: int = 8,
                 init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.window_size = window_size
        self.num_head = num_head
        self.hidden_channels = hidden_channels
        layers = []
        self.num_block = len(hidden_channels) + 1
        if self.num_block >= 2:
            layers += [
                HierarchicalWindowAttention(
                    self.in_channels,
                    self.in_channels, 
                    self.hidden_channels[0], 
                    self.window_size, 
                    self.num_head, 
                    init_cfg
                )
            ]
            for index in range(self.num_block-2):
                layers.append(
                    HierarchicalWindowAttention(
                        self.hidden_channels[index],
                        self.hidden_channels[index],
                        self.hidden_channels[index+1], 
                        self.window_size, 
                        self.num_head, 
                        init_cfg
                    )
                )
            layers += [
                HierarchicalWindowAttention(
                    self.hidden_channels[-1], 
                    self.hidden_channels[-1],
                    self.out_channels, 
                    self.window_size, 
                    self.num_head, 
                    init_cfg
                )
            ]
        elif self.num_block == 1:
            layers = [
                HierarchicalWindowAttention(
                    self.in_channels,
                    self.in_channels, 
                    self.out_channels, 
                    self.window_size, 
                    self.num_head, 
                    init_cfg
                )
            ]
        else:
            raise ValueError("num_block must be at least 1")

        self.layers = ModuleList(layers)

    def forward(self, x: Tensor, position_embeding: Tensor, key_padding_mask=None) -> Tensor:
        for i in range(self.num_block):
            if i == 0:
                x = self.layers[i](x, position_embeding, key_padding_mask=key_padding_mask)
            else:
                x = self.layers[i](x, None, None)

        return x


class DDLDetrHWAEncoder(BaseModule):
    """
        Hierarchical Window Attention Encoder for DDL-DETR.
    """
    def __init__(self, 
                 num_layers: int=2,
                 num_classes: int=15, 
                 in_channels: tuple[int]=(256, 256, 256),
                 query_ratio: float=0.4,
                 encode_before_fpn: bool=True,
                 layer_cfg: ConfigType=None,
                 fpn_cfg: OptConfigType = None,
                 init_cfg: OptConfigType = None)->None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.num_features = len(in_channels)
        self.num_classes = num_classes
        #self.transformer_dim = transformer_dim
        self.qr = query_ratio
        self.encode_before_fpn = encode_before_fpn
        self.layer_cfg = layer_cfg

        self.fpn = MODELS.build(fpn_cfg) if fpn_cfg is not None else nn.Identity()

        self._init_layers()

    def _init_layers(self) -> None:
        self.encoder_layers = ModuleList(
            [HWALayer(in_channels=in_channel, **self.layer_cfg) for in_channel in self.in_channels]
        )
        self.down_list = ModuleList(
            [nn.Conv2d(self.in_channels[i], self.in_channels[i+1], kernel_size=3, stride=2, padding=1) for i in range(self.num_features-1)]
        )

    def forward(self, inputs: Tuple[Tensor])->Tuple[Tensor]:
        if self.encode_before_fpn:
            return self.fpn(self.forward_encode(inputs))
        else:
            return self.forward_encode(self.fpn(inputs))

    def forward_encode(self, inputs: Tuple[Tensor])->Tuple[Tensor]:
        outputs = []
        for i, layer in enumerate(self.encoder_layers):         
            bs, c, h, w = inputs[i].shape
            if i == 0:
                position_embeding = self.build_2d_sincos_position_embedding(
                    w=w,
                    h=h,
                    embed_dim=c,
                    flatten=False,
                    device=inputs[i].device
                )
            else:
                position_embeding = self.down_list[i-1](position_embeding)
            outputs.append(
                layer(
                    inputs[i],
                    position_embeding=position_embeding,
                    key_padding_mask=None
                )
            )       

        return tuple(outputs)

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
        
           

    



