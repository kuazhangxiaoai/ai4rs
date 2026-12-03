import math
from functools import lru_cache
from typing import Dict, Optional, Tuple
from torch import Tensor, nn
import torch
from mmengine.config import Config, DictAction
from mmengine.dist import get_world_size
from mmengine.logging import print_log
from mmdet.models.detectors.deformable_detr import DeformableDETR
from mmdet.structures import OptSampleList
from projects.rotated_dino.rotated_dino import RotatedDINO, RotatedMultiScaleDeformableAttention
from projects.rotated_rtdetr.rotated_rtdetr.rtdetr_layers import RTDETRHybridEncoder
from projects.rotated_rtdetr.rotated_rtdetr.rotated_rtdetr_layers import RotatedRTDETRTransformerDecoder

class OrientedDDLDETR(RotatedDINO):
    def __init__(self, *args, 
                 eval_idx: int = -1, 
                 spatial_shapes:Optional[Tuple[Tuple[int, int]]] = None,
                 use_syncbn:bool=True,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.eval_idx = eval_idx

        if spatial_shapes is not None:
            spatial_shapes = tuple(map(tuple, spatial_shapes))
            proposal, proposals_vaild = self.gen_proposals(spatial_shapes)

    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        self.encoder = RTDETRHybridEncoder(**self.encoder)
        self.decoder = RotatedRTDETRTransformerDecoder(**self.decoder)
        self.embed_dims = self.decoder.embed_dims
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
    
    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        for p in self.decoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, RotatedMultiScaleDeformableAttention):
                m.init_weights()
        nn.init.xavier_uniform_(self.memory_trans_fc.weight)

    @staticmethod
    @lru_cache
    def gen_proposals(spatial_shapes: Tuple[Tuple[int, int]], 
                      batch_size:int=1, 
                      device:Optional[str]=None, 
                      dtype: torch.dtype=torch.float32)->Tuple[Tensor, Tensor]:
        proposals = []
        for level_id, HW in enumerate(spatial_shapes):
            H, W = HW
            HW = torch.tensor(HW, dtype=torch.float32, device=device)
            scale = HW.unsqueeze(0).flip(dims=[0,1]).view(1,1,1,2)


if __name__ == '__main__':
    import os.path as osp
    from mmdet.utils import register_all_modules as register_all_modules_mmdet
    from mmengine.config import Config, DictAction
    from mmengine.logging import print_log
    from mmengine.registry import RUNNERS
    from mmengine.runner import Runner

    from mmrotate.utils import register_all_modules
    register_all_modules_mmdet(init_default_scope=False)
    register_all_modules(init_default_scope=False)
    
    # load config
    cfg = Config.fromfile("projects/DDL_RCNN/config/ddl_rtdetr_fpn_1x_dota_le90.py")
    cfg.launcher = "none"
    cfg.work_dir = osp.join('./work_dirs',"ddl_rtdetr_fpn_1x_dota_le90")
    runner = Runner.from_cfg(cfg)
    
    print('done')




