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
from projects.DDL_RCNN.ddl_rcnn.rotated_ddldetr_layers import DDLDetrHWAEncoder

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
            self.register_buffer('proposal', proposal, persistent=False)
            self.register_buffer('proposals_vaild', proposals_vaild, persistent=False)
        else:
            self.proposal = None
            self.proposals_vaild = None

        if use_syncbn and get_world_size() > 1:
            torch.nn.SyncBatchNorm.convert_sync_batchnorm(self)
            print_log('Using SyncBatchNorm()', 'current')

    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        #self.encoder = RTDETRHybridEncoder(**self.encoder)
        self.encoder = DDLDetrHWAEncoder(**self.encoder)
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

    def pre_transformer(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList=None)->Tuple[Dict, Dict]:
        """Process image features before feeding them to the transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            mlvl_feats (tuple[Tensor]): Multi-level features that may have
                different resolutions, output from neck. Each feature has
                shape (bs, dim, h_lvl, w_lvl), where 'lvl' means 'layer'.
            batch_data_samples (list[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict]: The first dict contains the inputs of encoder and the
            second dict contains the inputs of decoder.

            - encoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_encoder()`, which includes 'mlvl_feats' and
              'spatial_shapes'.
            - decoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_decoder()`, which includes 'spatial_shapes' and
              `level_start_index`.
        """
        spatial_shapes = torch.cat([torch._shape_as_tensor(f)[2:].to(f.device) for f in feats]).view(-1,2)
        level_start_index = torch.cat([
            spatial_shapes.new_zeros((1,)),
            spatial_shapes.prod(1).cumsum(0)[:-1]
        ])

        encoder_inputs_dict = dict(
            mlvl_feats=feats,
            spatial_shapes=spatial_shapes
        )

        decoder_inputs_dict = dict(
            memory_mask=None,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=None
        )

        return encoder_inputs_dict, decoder_inputs_dict

    def forward_encoder(self, mlvl_feats: Tuple[Tensor], spatial_shapes: Tensor)->Dict:
        mlvl_feats = self.encoder(mlvl_feats)
        feats_flatten = []
        for feat in mlvl_feats:
            batch_size, c, h, w = feat.shape
            # [bs, c, h_lvl, w_lvl] -> [bs, h_lvl*w_lvl, c]
            feat = feat.view(batch_size, c, -1).permute(0, 2, 1)
            feats_flatten.append(feat)
        memory = torch.cat(feats_flatten, 1)
        encoder_outputs_dict = dict(
            memory=memory, memory_mask=None, spatial_shapes=spatial_shapes)
        return encoder_outputs_dict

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
            grid_y, grid_x = torch.meshgrid(
                torch.linspace(0, H-1, H, dtype=torch.float32, device=device),
                torch.linspace(0, W-1, W, dtype=torch.float32, device=device)
            )
            gird = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], dim=-1)
            grid = grid.unsqueeze(0).expand(batch_size, -1, -1, -1) + 0.5 / scale #make grid unified to (0-1)
            wh = torch.ones_like(grid) * 0.5 * (2 ** level_id)
            rad = torch.ones_like(grid_x).expand(batch_size, -1, -1).unsqueeze(-1) * 0.5
            proposal = torch.cat((grid, wh, rad), -1).view(batch_size, -1, 5)
            proposals.append(proposal)
        output_proposals = torch.cat(proposals, dim=1)
        valid = (
            (output_proposals > 0.01) & (output_proposals < 0.99)
            ).sum(dim=-1, keepdim=True) == output_proposals.shape[-1]
        output_proposals = torch.log(output_proposals / (1 - output_proposals))  #???
        output_proposals = output_proposals.masked_fill(~valid, float('-inf'))

        return output_proposals.to(dtype), valid.to(dtype)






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
    runner.train()


    print('done')




