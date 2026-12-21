"""     
DEIM: DETR with Improved Matching for Fast Convergence 
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE/)     
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
"""  

import math

import torch  
import torch.nn as nn
import torch.distributed 
import torch.nn.functional as F    
import torchvision

import copy
import numpy as np

from .utils import DensityMapGenerator, visualize_density_map, point_sample, \
    get_uncertain_point_coords_with_randomness, calculate_uncertainty, sigmoid_ce_loss_jit, dice_loss_jit, \
    MaskVisualizer
from .dfine_utils import bbox2distance   
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou, bbox_iou_aligned_xyxy, normalize_bbox_iou_type  
from ..misc.dist_utils import get_world_size, is_dist_available_and_initialized
from ..core import register  

from ..logger_module import get_logger    
logger = get_logger(__name__)    

RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"     
SEG_MASK_LOSS_VIS = False
SEG_MASK_STEP_VIS = 200    
 
@register()   
class DEIMCriterion(nn.Module):    
    """ This class computes the loss for DEIM.
    """
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]
   
    def __init__(self, \
        matcher,    
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,   
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,     
        boxes_iou_type='giou',    
        share_matched_indices=False,
        mal_alpha=None,  
        use_uni_set=True,
        no_weight_vfl_epoch=-1,     
        no_weight_vfl_warmup_iter=500,     
        ccm_params=None,   
        density_recall_penalty=1.1,
        density_precision_penalty=1.3,
        mask_point_sample_ratio=8,
        depth_loc_start_epoch=0,
        depth_loc_warmup_epochs=0,
        depth_loc_num_samples=16,
        depth_loc_edge_eps=1e-6,
        dbqc_start_epoch=0,
        dbqc_warmup_epochs=0,
        dbqc_num_samples=16,
        dbqc_min_reliability=0.25,
        dbqc_side_aggregation='mean',
        dbqc_topk_fraction=0.25,
        dbqc_use_local_contrast=False,
        dbqc_num_candidates=11,
        dbqc_search_radius=0.05,
        dbqc_alignment_tolerance=0.03,
        dbqc_contrast_margin=0.05,
        dbqc_contrast_temperature=0.05,
        dgbal_start_epoch=58,
        dgbal_warmup_epochs=12,
        dgbal_num_samples=16,
        dgbal_num_candidates=9,
        dgbal_search_radius=0.04,
        dgbal_temperature=0.10,
        dgbal_min_confidence=0.10,
        ):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals.
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            num_classes: number of object categories, omitting the special no-object category. 
            reg_max (int): Max number of the discrete bins in D-FINE.  
            boxes_weight_format: format for boxes weight (iou, giou, diou, ciou, eiou, siou, shapeiou, piou, piou2).
            boxes_iou_type: IoU type for loss_boxes (iou, giou, diou, ciou, eiou, siou, shapeiou, piou, piou2). 
        """ 
        super().__init__()
        self.num_classes = num_classes 
        self.matcher = matcher    
        self.weight_dict = weight_dict
        self.losses = losses 
        self.boxes_weight_format = None if boxes_weight_format is None else normalize_bbox_iou_type(boxes_weight_format)
        self.boxes_iou_type = normalize_bbox_iou_type(boxes_iou_type)   
        self.share_matched_indices = share_matched_indices    
        self.alpha = alpha
        self.gamma = gamma    
        self.fgl_targets, self.fgl_targets_dn = None, None
        self.own_targets, self.own_targets_dn = None, None  
        self.reg_max = reg_max  
        self.num_pos, self.num_neg = None, None     
        self.mal_alpha = mal_alpha
        self.use_uni_set = use_uni_set
        self.no_weight_vfl_epoch = no_weight_vfl_epoch
        self.no_weight_vfl_warmup_iter = no_weight_vfl_warmup_iter
        if hasattr(self.matcher, 'no_weight_vfl_epoch'):    
            self.matcher.no_weight_vfl_epoch = no_weight_vfl_epoch
        self.epoch = 0
        self.ccm_params = ccm_params
        self.density_recall_penalty = density_recall_penalty
        self.density_precision_penalty = density_precision_penalty
        self.mask_point_sample_ratio = mask_point_sample_ratio  
        self.depth_loc_start_epoch = depth_loc_start_epoch
        self.depth_loc_warmup_epochs = depth_loc_warmup_epochs
        self.depth_loc_num_samples = depth_loc_num_samples
        self.depth_loc_edge_eps = depth_loc_edge_eps
        self._depth_loc_missing_depth_logged = False
        self.dbqc_start_epoch = dbqc_start_epoch
        self.dbqc_warmup_epochs = dbqc_warmup_epochs
        self.dbqc_num_samples = int(dbqc_num_samples)
        if self.dbqc_num_samples < 2:
            raise ValueError(
                f"dbqc_num_samples must be at least 2, got {self.dbqc_num_samples}"
            )
        self.dbqc_min_reliability = float(dbqc_min_reliability)
        if not 0.0 <= self.dbqc_min_reliability < 1.0:
            raise ValueError(
                "dbqc_min_reliability must be in [0, 1), "
                f"got {self.dbqc_min_reliability}"
            )
        self.dbqc_side_aggregation = str(dbqc_side_aggregation).lower()
        if self.dbqc_side_aggregation not in {'mean', 'topk'}:
            raise ValueError(
                "dbqc_side_aggregation must be 'mean' or 'topk', "
                f"got {dbqc_side_aggregation!r}"
            )
        self.dbqc_topk_fraction = float(dbqc_topk_fraction)
        if not 0.0 < self.dbqc_topk_fraction <= 1.0:
            raise ValueError(
                "dbqc_topk_fraction must be in (0, 1], "
                f"got {self.dbqc_topk_fraction}"
            )
        self.dbqc_use_local_contrast = bool(dbqc_use_local_contrast)
        self.dbqc_num_candidates = int(dbqc_num_candidates)
        if self.dbqc_num_candidates < 3 or self.dbqc_num_candidates % 2 == 0:
            raise ValueError(
                "dbqc_num_candidates must be an odd integer of at least 3, "
                f"got {self.dbqc_num_candidates}"
            )
        self.dbqc_search_radius = float(dbqc_search_radius)
        self.dbqc_alignment_tolerance = float(dbqc_alignment_tolerance)
        if self.dbqc_search_radius <= 0.0:
            raise ValueError(
                f"dbqc_search_radius must be positive, got {self.dbqc_search_radius}"
            )
        if not 0.0 <= self.dbqc_alignment_tolerance < self.dbqc_search_radius:
            raise ValueError(
                "dbqc_alignment_tolerance must be in [0, dbqc_search_radius), "
                f"got {self.dbqc_alignment_tolerance}"
            )
        self.dbqc_contrast_margin = float(dbqc_contrast_margin)
        if self.dbqc_contrast_margin < 0.0:
            raise ValueError(
                "dbqc_contrast_margin must be non-negative, "
                f"got {self.dbqc_contrast_margin}"
            )
        self.dbqc_contrast_temperature = float(dbqc_contrast_temperature)
        if self.dbqc_contrast_temperature <= 0.0:
            raise ValueError(
                "dbqc_contrast_temperature must be positive, "
                f"got {self.dbqc_contrast_temperature}"
            )
        self._dbqc_missing_depth_logged = False
        self._dbqc_stats_epoch = None
        self.dgbal_start_epoch = int(dgbal_start_epoch)
        self.dgbal_warmup_epochs = int(dgbal_warmup_epochs)
        self.dgbal_num_samples = int(dgbal_num_samples)
        self.dgbal_num_candidates = int(dgbal_num_candidates)
        self.dgbal_search_radius = float(dgbal_search_radius)
        self.dgbal_temperature = float(dgbal_temperature)
        self.dgbal_min_confidence = float(dgbal_min_confidence)
        if self.dgbal_num_samples < 2:
            raise ValueError("dgbal_num_samples must be at least 2")
        if self.dgbal_num_candidates < 3 or self.dgbal_num_candidates % 2 == 0:
            raise ValueError("dgbal_num_candidates must be an odd integer >= 3")
        if self.dgbal_search_radius <= 0.0:
            raise ValueError("dgbal_search_radius must be positive")
        if self.dgbal_temperature <= 0.0:
            raise ValueError("dgbal_temperature must be positive")
        if not 0.0 <= self.dgbal_min_confidence < 1.0:
            raise ValueError("dgbal_min_confidence must be in [0, 1)")
        self._dgbal_missing_depth_logged = False
        self._dgbal_stats_epoch = None
        self.model = None 
        self._loss_config_logged = False

        if SEG_MASK_LOSS_VIS:
            self.visualizer = MaskVisualizer()
        else:    
            self.visualizer = None
        self.vis_counter = 0
   
        if self.no_weight_vfl_epoch != -1:   
            logger.info(RED + f"no_weight_vfl_epoch set {self.no_weight_vfl_epoch}" + RESET)
            logger.info(RED + f"no_weight_vfl_warmup_iter set {self.no_weight_vfl_warmup_iter}" + RESET)

    def _log_loss_config_once(self):
        if self._loss_config_logged:
            return   
 
        dbqc_config = ""
        if 'dbqc' in self.losses:
            dbqc_config = (
                ", dbqc=(aggregation="
                f"{self.dbqc_side_aggregation}, topk_fraction={self.dbqc_topk_fraction}, "
                f"local_contrast={self.dbqc_use_local_contrast}, "
                f"candidates={self.dbqc_num_candidates}, "
                f"search_radius={self.dbqc_search_radius}, "
                f"alignment_tolerance={self.dbqc_alignment_tolerance})"
            )
        dgbal_config = ""
        if 'depth_boundary_align' in self.losses:
            dgbal_config = (
                ", dgbal=(candidates="
                f"{self.dgbal_num_candidates}, samples={self.dgbal_num_samples}, "
                f"search_radius={self.dgbal_search_radius}, "
                f"temperature={self.dgbal_temperature}, "
                f"min_confidence={self.dgbal_min_confidence})"
            )

        logger.info( 
            ORANGE 
            + (     
                f"Loss Config | losses={self.losses}, "
                f"weight_dict={self.weight_dict}, "
                f"boxes_iou_type={self.boxes_iou_type}"
                f"{dbqc_config}"
                f"{dgbal_config}"
            )  
            + RESET  
        )   
        self._loss_config_logged = True    
 
    def loss_moe(self, outputs, targets, indices, num_boxes):
        assert self.model is not None
        assert 'pred_logits' in outputs 
        device = outputs['pred_logits'].device
        loss_moe = torch.tensor(0.0, device=device)
        for m in self.model.modules():
            if hasattr(m, 'aux_loss'):    
                loss_moe += m.aux_loss
        return {'loss_moe': loss_moe}

    def loss_task_depth_adapter(self, outputs, targets, indices, num_boxes):
        """Collect GT-box task-alignment losses cached by RGB-D adapters.

        The adapters run in the backbone and therefore cannot receive targets
        without changing the model interface. They cache dense predictions for
        the current batch; this criterion owns the model reference and supplies
        the targets once, only for the final detector output.
        """
        assert self.model is not None
        assert 'pred_logits' in outputs
        device = outputs['pred_logits'].device
        collected = {}
        for module in self.model.modules():
            loss_fn = getattr(module, 'task_depth_losses', None)
            if loss_fn is None or not callable(loss_fn):
                continue
            for name, value in loss_fn(targets).items():
                collected[name] = collected.get(name, torch.zeros((), device=device)) + value

        # The zero fallbacks make diagnostic criterion calls robust while the
        # configured weight_dict still determines which terms are optimized.
        if not collected:
            zero = outputs['pred_logits'].sum() * 0.0
            collected = {
                'loss_tada_center': zero,
                'loss_tada_boundary': zero,
                'loss_tada_distill': zero,
                'loss_tada_balance': zero,
            }
        return collected
  
    @torch.no_grad()  
    def loss_cardinality(self, outputs, targets, indices, num_boxes):  
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        assert 'pred_logits' in outputs  
        pred_logits = outputs['pred_logits']    
        device = pred_logits.device  
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)     
        # Count the number of predictions that are NOT "no-object" (which is the last class) 
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float()) 
    
        return {'loss_cardinality': card_err}   
   
    def loss_densitymap(self, outputs, targets, indices, num_boxes):    
        assert 'pred_densitymap' in outputs  
        pred_densitymap = outputs['pred_densitymap'] # bs, 1, h, w  
        bs, c, h, w = pred_densitymap.size()  
        dmg = DensityMapGenerator([h, w])     
        density_loss = []
        for b in range(bs):
            boxes = targets[b]["boxes"].cpu().detach().numpy()
            boxes[:, [0, 2]] *= w
            boxes[:, [1, 3]] *= h
    
            gt_densitymap = torch.from_numpy(dmg.generate_from_boxes(boxes, method='gaussian')).to(pred_densitymap.device)
            gt_densitymap /= (gt_densitymap.max() + 1e-6) # 归一化策略修正
    
            density_map = pred_densitymap[b].squeeze() / (pred_densitymap.max() + 1e-6) # 归一化策略修正
            diff = density_map - gt_densitymap   
            underestimation_mask = (density_map < gt_densitymap).float()   
            overestimation_mask = (density_map > gt_densitymap).float()    
            penalty_weight = 1 + self.density_recall_penalty * gt_densitymap * underestimation_mask + self.density_precision_penalty * gt_densitymap * overestimation_mask 
            density_loss.append((penalty_weight * (diff ** 2)).mean())   

            # image = np.zeros((h, w, 3), dtype=np.uint8)
            # visualize_density_map(image, gt_densitymap.cpu().detach().numpy(), boxes, save_path=f'result_{b}.png')
   
        return {'loss_densitymap': sum(density_loss) / len(density_loss)}
    
    def loss_densitycount(self, outputs, targets, indices, num_boxes):    
        assert 'pred_densitymap' in outputs
        pred_densitymap = outputs['pred_densitymap'].sum(dim=[1,2,3]) / 300 # bs    
     
        targets_count = [targets[i]['labels'].shape[0] / 300 for i in range(len(targets))]  
        targets_count = torch.tensor(targets_count, dtype=torch.float).to(pred_densitymap.device)  

        return {'loss_densitycount': F.smooth_l1_loss(pred_densitymap, targets_count)}
   
    def loss_ccm(self, outputs, targets, indices, num_boxes):
        assert 'pred_bbox_number' in outputs    
        ccm_targets = []
        for i in range(len(targets)):
            tgt_num = targets[i]['labels'].shape[0]
            t = 0
            for j in range(len(self.ccm_params)):  
                if tgt_num >= self.ccm_params[j]:     
                    t = j + 1    
            ccm_targets.append(t)  
        ccm_targets = torch.tensor(ccm_targets, dtype=torch.int64).to(outputs['pred_bbox_number'].device)
        
        loss = torch.nn.CrossEntropyLoss()(outputs['pred_bbox_number'], ccm_targets)

        return {'loss_ccm': loss}    

    def _get_vfl_weight_warmup_factor(self):   
        if self.no_weight_vfl_epoch == -1:   
            return 1.0
        if self.epoch < self.no_weight_vfl_epoch:    
            return 0.0
        if self.no_weight_vfl_warmup_iter <= 0:
            return 1.0
    
        step = getattr(self, 'step', None)    
        epoch_step = getattr(self, 'epoch_step', None)
        if step is None or epoch_step is None:    
            return 1.0  
     
        epoch_step = max(int(epoch_step), 1)
        transition_iter = (self.epoch - self.no_weight_vfl_epoch) * epoch_step + int(step)
        transition_iter = max(transition_iter, 0)
        return min(transition_iter / float(self.no_weight_vfl_warmup_iter), 1.0)

    def _vfl_weighted_bce_loss(self, src_logits, target_score, weight):  
        warmup_factor = self._get_vfl_weight_warmup_factor()
        if warmup_factor <= 0:
            return F.binary_cross_entropy_with_logits(src_logits, target_score, reduction='none')
        loss_weighted = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
        if warmup_factor >= 1:
            return loss_weighted    

        loss_no_weight = F.binary_cross_entropy_with_logits(src_logits, target_score, reduction='none')     
        return loss_no_weight * (1 - warmup_factor) + loss_weighted * warmup_factor

    def loss_labels_focal(self, outputs, targets, indices, num_boxes):
        assert 'pred_logits' in outputs   
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices) 
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])    
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes+1)[..., :-1]
        loss = torchvision.ops.sigmoid_focal_loss(src_logits, target, self.alpha, self.gamma, reduction='none')
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes     
   
        return {'loss_focal': loss}   

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None): 
        assert 'pred_boxes' in outputs    
        idx = self._get_src_permutation_idx(indices)  
        if values is None:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))    
            ious = torch.diag(ious).detach() 
        else:
            ious = values

        src_logits = outputs['pred_logits']
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])     
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)     
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]    

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)  
        target_score_o[idx] = ious.to(target_score_o.dtype)  
        target_score = target_score_o.unsqueeze(-1) * target   
     
        pred_score = F.sigmoid(src_logits).detach()   
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score     
    
        loss = self._vfl_weighted_bce_loss(src_logits, target_score, weight)
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_vfl': loss}     
 
    def loss_labels_mal(self, outputs, targets, indices, num_boxes, values=None): 
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)   
        if values is None:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            ious, _ = box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))     
            ious = torch.diag(ious).detach()
        else:     
            ious = values

        src_logits = outputs['pred_logits']
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)     
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]     
    
        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)    
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach() 
        target_score = target_score.pow(self.gamma)  
        if self.mal_alpha != None:    
            weight = self.mal_alpha * pred_score.pow(self.gamma) * (1 - target) + target  
        else:
            weight = pred_score.pow(self.gamma) * (1 - target) + target

        # print(" ### DEIM-gamma{}-alpha{} ### ".format(self.gamma, self.mal_alpha))   
        loss = self._vfl_weighted_bce_loss(src_logits, target_score, weight)
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes    
        return {'loss_mal': loss} 

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):    
        """Compute the losses related to the bounding boxes, the L1 regression loss and IoU-type loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size. 
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)   
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)     
        losses = {} 
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')     
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
        target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes)     
        if self.boxes_iou_type == 'iou':    
            iou, _ = box_iou(src_boxes_xyxy, target_boxes_xyxy)    
            iou = torch.diag(iou)    
        elif self.boxes_iou_type == 'giou':    
            # Keep historical numeric behavior for default path.    
            iou = torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy))   
        else:
            iou = bbox_iou_aligned_xyxy(src_boxes_xyxy, target_boxes_xyxy, iou_type=self.boxes_iou_type)    
        loss_iou = 1 - iou     
        loss_iou = loss_iou if boxes_weight is None else loss_iou * boxes_weight
        losses[f'loss_{self.boxes_iou_type}'] = loss_iou.sum() / num_boxes
   
        return losses

    def _depth_loc_warmup_scale(self):
        if self.epoch < self.depth_loc_start_epoch:
            return 0.0

        warmup_epochs = max(int(self.depth_loc_warmup_epochs), 0)
        if warmup_epochs == 0:
            return 1.0

        progress = (self.epoch - self.depth_loc_start_epoch + 1) / float(warmup_epochs)
        return float(min(max(progress, 0.0), 1.0))

    def _depth_edge_map(self, depth_maps, dtype):
        if depth_maps.ndim == 3:
            depth_maps = depth_maps.unsqueeze(1)

        depth_maps = depth_maps[:, :1].to(dtype=torch.float32)
        device = depth_maps.device
        kernel_x = depth_maps.new_tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
        ).unsqueeze(0)
        kernel_y = depth_maps.new_tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
        ).unsqueeze(0)

        grad_x = F.conv2d(depth_maps, kernel_x.to(device=device), padding=1)
        grad_y = F.conv2d(depth_maps, kernel_y.to(device=device), padding=1)
        edge = torch.sqrt(grad_x.square() + grad_y.square() + self.depth_loc_edge_eps)

        flat = edge.flatten(1)
        mean = flat.mean(dim=1).view(-1, 1, 1, 1)
        std = flat.std(dim=1, unbiased=False).view(-1, 1, 1, 1)
        edge = edge / (mean + std + self.depth_loc_edge_eps)
        return edge.clamp_(0.0, 1.0).to(dtype=dtype)

    def _aggregate_depth_side_samples(
        self,
        sampled,
        aggregation='mean',
        topk_fraction=None,
    ):
        if aggregation == 'mean':
            return sampled.mean(dim=-1)

        if aggregation != 'topk':
            raise ValueError(f"unsupported depth-side aggregation: {aggregation!r}")
        if topk_fraction is None:
            topk_fraction = self.dbqc_topk_fraction
        num_samples = sampled.shape[-1]
        topk = max(
            1,
            min(num_samples, int(math.ceil(num_samples * topk_fraction))),
        )
        return sampled.topk(topk, dim=-1).values.mean(dim=-1)

    def _sample_depth_box_sides(
        self,
        edge_maps,
        batch_idx,
        boxes_xyxy,
        num_samples,
        aggregation='mean',
        topk_fraction=None,
    ):
        num_boxes = boxes_xyxy.shape[0]
        if num_boxes == 0:
            return boxes_xyxy.new_zeros((0, 4))

        num_samples = max(int(num_samples), 2)
        t = torch.linspace(
            0.0, 1.0, steps=num_samples, device=boxes_xyxy.device, dtype=boxes_xyxy.dtype
        ).view(1, -1)

        x0, y0, x1, y1 = boxes_xyxy.unbind(dim=-1)
        xs = x0[:, None] + (x1 - x0)[:, None] * t
        ys = y0[:, None] + (y1 - y0)[:, None] * t

        top = torch.stack([xs, y0[:, None].expand_as(xs)], dim=-1)
        bottom = torch.stack([xs, y1[:, None].expand_as(xs)], dim=-1)
        left = torch.stack([x0[:, None].expand_as(ys), ys], dim=-1)
        right = torch.stack([x1[:, None].expand_as(ys), ys], dim=-1)
        coords = torch.cat([top, bottom, left, right], dim=1).clamp_(0.0, 1.0)

        grid = coords.mul(2.0).sub(1.0).view(num_boxes, -1, 1, 2)
        sampled = F.grid_sample(
            edge_maps[batch_idx],
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )
        sampled = sampled.flatten(1).view(num_boxes, 4, num_samples)
        return self._aggregate_depth_side_samples(
            sampled,
            aggregation=aggregation,
            topk_fraction=topk_fraction,
        )

    def _sample_depth_box_side_candidates(
        self,
        edge_maps,
        batch_idx,
        boxes_xyxy,
        num_samples,
    ):
        """Sample parallel candidate lines around each box side.

        The returned side order is top, bottom, left, right and the candidate
        order runs from ``-search_radius`` to ``+search_radius``. Along-side
        samples use the same mean/Top-k aggregation as the exact-side path.
        """
        num_boxes = boxes_xyxy.shape[0]
        if num_boxes == 0:
            return boxes_xyxy.new_zeros((0, 4, self.dbqc_num_candidates))

        num_samples = max(int(num_samples), 2)
        num_candidates = self.dbqc_num_candidates
        t = torch.linspace(
            0.0,
            1.0,
            steps=num_samples,
            device=boxes_xyxy.device,
            dtype=boxes_xyxy.dtype,
        )
        offsets = torch.linspace(
            -self.dbqc_search_radius,
            self.dbqc_search_radius,
            steps=num_candidates,
            device=boxes_xyxy.device,
            dtype=boxes_xyxy.dtype,
        )

        x0, y0, x1, y1 = boxes_xyxy.unbind(dim=-1)
        width = (x1 - x0).clamp_min(self.depth_loc_edge_eps)
        height = (y1 - y0).clamp_min(self.depth_loc_edge_eps)
        xs = x0[:, None] + width[:, None] * t[None, :]
        ys = y0[:, None] + height[:, None] * t[None, :]
        x_offsets = width[:, None] * offsets[None, :]
        y_offsets = height[:, None] * offsets[None, :]

        horizontal_x = xs[:, None, :].expand(-1, num_candidates, -1)
        vertical_y = ys[:, None, :].expand(-1, num_candidates, -1)
        top = torch.stack(
            [
                horizontal_x,
                (y0[:, None] + y_offsets)[:, :, None].expand(-1, -1, num_samples),
            ],
            dim=-1,
        )
        bottom = torch.stack(
            [
                horizontal_x,
                (y1[:, None] + y_offsets)[:, :, None].expand(-1, -1, num_samples),
            ],
            dim=-1,
        )
        left = torch.stack(
            [
                (x0[:, None] + x_offsets)[:, :, None].expand(-1, -1, num_samples),
                vertical_y,
            ],
            dim=-1,
        )
        right = torch.stack(
            [
                (x1[:, None] + x_offsets)[:, :, None].expand(-1, -1, num_samples),
                vertical_y,
            ],
            dim=-1,
        )
        coords = torch.stack([top, bottom, left, right], dim=1).clamp_(0.0, 1.0)

        grid = coords.mul(2.0).sub(1.0).view(
            num_boxes,
            4 * num_candidates * num_samples,
            1,
            2,
        )
        sampled = F.grid_sample(
            edge_maps[batch_idx],
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )
        sampled = sampled.flatten(1).view(
            num_boxes,
            4,
            num_candidates,
            num_samples,
        )
        return self._aggregate_depth_side_samples(
            sampled,
            aggregation=self.dbqc_side_aggregation,
            topk_fraction=self.dbqc_topk_fraction,
        )

    def _dbqc_target_side_reliability(self, edge_maps, batch_idx, target_boxes_xyxy):
        if not self.dbqc_use_local_contrast:
            target_side_scores = self._sample_depth_box_sides(
                edge_maps,
                batch_idx,
                target_boxes_xyxy,
                self.dbqc_num_samples,
                aggregation=self.dbqc_side_aggregation,
                topk_fraction=self.dbqc_topk_fraction,
            ).detach()
            contrast = None
        else:
            candidate_scores = self._sample_depth_box_side_candidates(
                edge_maps,
                batch_idx,
                target_boxes_xyxy,
                self.dbqc_num_samples,
            ).detach()
            offsets = torch.linspace(
                -self.dbqc_search_radius,
                self.dbqc_search_radius,
                steps=self.dbqc_num_candidates,
                device=target_boxes_xyxy.device,
                dtype=target_boxes_xyxy.dtype,
            )
            center_index = self.dbqc_num_candidates // 2
            target_side_scores = candidate_scores[:, :, center_index]
            aligned_mask = offsets.abs() <= (
                self.dbqc_alignment_tolerance + self.depth_loc_edge_eps
            )
            context_mask = ~aligned_mask
            aligned_peak = candidate_scores[:, :, aligned_mask].max(dim=-1).values
            context_mean = candidate_scores[:, :, context_mask].mean(dim=-1)
            contrast = aligned_peak - context_mean

        threshold = self.dbqc_min_reliability
        side_reliability = (
            (target_side_scores - threshold)
            / (1.0 - threshold + self.depth_loc_edge_eps)
        ).clamp(0.0, 1.0)
        if contrast is not None:
            contrast_gate = torch.sigmoid(
                (contrast - self.dbqc_contrast_margin)
                / self.dbqc_contrast_temperature
            )
            side_reliability = side_reliability * contrast_gate

        return target_side_scores, side_reliability, contrast

    def _maybe_log_dbqc_stats(
        self,
        target_side_scores,
        side_reliability,
        contrast,
        loss_boundary,
        warmup_scale,
    ):
        if self._dbqc_stats_epoch == self.epoch:
            return
        if is_dist_available_and_initialized() and torch.distributed.get_rank() != 0:
            return

        boundary_weight = float(self.weight_dict.get('loss_dbqc_boundary', 1.0))
        active_rate = (side_reliability > self.depth_loc_edge_eps).float().mean()
        contrast_text = "n/a"
        if contrast is not None:
            contrast_text = f"{contrast.detach().float().mean().item():.6f}"
        logger.info(
            BLUE
            + (
                f"DBQC Audit | epoch={self.epoch}, "
                f"aggregation={self.dbqc_side_aggregation}, "
                f"topk_fraction={self.dbqc_topk_fraction}, "
                f"local_contrast={self.dbqc_use_local_contrast}, "
                f"active_side_rate={active_rate.detach().item():.6f}, "
                "mean_reliability="
                f"{side_reliability.detach().float().mean().item():.6f}, "
                "mean_target_score="
                f"{target_side_scores.detach().float().mean().item():.6f}, "
                f"mean_contrast={contrast_text}, "
                f"raw_boundary={loss_boundary.detach().float().item():.6f}, "
                "weighted_boundary="
                f"{(loss_boundary.detach().float() * warmup_scale * boundary_weight).item():.6f}"
            )
            + RESET
        )
        self._dbqc_stats_epoch = self.epoch

    def _sample_depth_box_edges(self, edge_maps, batch_idx, boxes_xyxy):
        side_scores = self._sample_depth_box_sides(
            edge_maps,
            batch_idx,
            boxes_xyxy,
            self.depth_loc_num_samples,
        )
        return side_scores.mean(dim=1)

    def _get_matched_mixup_weights(self, targets, indices, device, dtype):
        weights = []
        for target, (_, target_idx) in zip(targets, indices):
            if len(target_idx) == 0:
                continue

            if 'mixup' in target:
                weights.append(target['mixup'][target_idx].to(device=device, dtype=dtype))
            else:
                weights.append(torch.ones(len(target_idx), device=device, dtype=dtype))

        if not weights:
            return torch.empty(0, device=device, dtype=dtype)

        return torch.cat(weights, dim=0).clamp_(0.0, 1.0)

    def loss_depth_loc(self, outputs, targets, indices, num_boxes, depth_maps=None):
        """Encourage matched box borders to align with reliable pseudo-depth edges."""
        assert 'pred_boxes' in outputs
        device = outputs['pred_boxes'].device
        dtype = outputs['pred_boxes'].dtype
        zero_loss = outputs['pred_boxes'].sum() * 0.0

        scale = self._depth_loc_warmup_scale()
        if scale <= 0.0:
            return {'loss_depth_loc': zero_loss}

        if depth_maps is None or not torch.is_tensor(depth_maps):
            if not self._depth_loc_missing_depth_logged:
                logger.warning(
                    "loss_depth_loc is enabled but no depth_maps tensor was provided; "
                    "returning zero loss for this batch."
                )
                self._depth_loc_missing_depth_logged = True
            return {'loss_depth_loc': zero_loss}

        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {'loss_depth_loc': zero_loss}

        src_boxes = outputs['pred_boxes'][idx]
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes).clamp(0.0, 1.0)
        edge_maps = self._depth_edge_map(depth_maps, dtype=dtype)
        edge_scores = self._sample_depth_box_edges(edge_maps, idx[0], src_boxes_xyxy)
        mixup_weights = self._get_matched_mixup_weights(targets, indices, device, dtype)

        if mixup_weights.numel() == edge_scores.numel():
            depth_loc = ((1.0 - edge_scores) * mixup_weights).sum() / num_boxes
        else:
            depth_loc = (1.0 - edge_scores).sum() / num_boxes

        return {'loss_depth_loc': depth_loc * scale}

    def _dbqc_warmup_scale(self):
        if self.epoch < self.dbqc_start_epoch:
            return 0.0

        warmup_epochs = max(int(self.dbqc_warmup_epochs), 0)
        if warmup_epochs == 0:
            return 1.0

        progress = (self.epoch - self.dbqc_start_epoch + 1) / float(warmup_epochs)
        return float(min(max(progress, 0.0), 1.0))

    def loss_dbqc(self, outputs, targets, indices, num_boxes, depth_maps=None):
        """Depth Boundary Quality Calibration for matched decoder predictions.

        Ground-truth box sides with clear pseudo-depth edges are treated as
        reliable. They weight a side-specific box regression term. The matched
        class logit is additionally calibrated to detached IoU multiplied by
        predicted depth-boundary agreement, improving score/localization
        consistency without changing inference code.
        """
        assert 'pred_boxes' in outputs
        assert 'pred_logits' in outputs
        zero_loss = (outputs['pred_boxes'].sum() + outputs['pred_logits'].sum()) * 0.0
        zero_losses = {
            'loss_dbqc_boundary': zero_loss,
            'loss_dbqc_quality': zero_loss,
        }

        scale = self._dbqc_warmup_scale()
        if scale <= 0.0:
            return zero_losses

        if depth_maps is None or not torch.is_tensor(depth_maps):
            if not self._dbqc_missing_depth_logged:
                logger.warning(
                    "loss_dbqc is enabled but no depth_maps tensor was provided; "
                    "returning zero losses for this batch."
                )
                self._dbqc_missing_depth_logged = True
            return zero_losses

        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return zero_losses

        device = outputs['pred_boxes'].device
        dtype = outputs['pred_boxes'].dtype
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat(
            [target['boxes'][target_idx] for target, (_, target_idx) in zip(targets, indices)],
            dim=0,
        )
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes).clamp(0.0, 1.0)
        target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes).clamp(0.0, 1.0)

        edge_maps = self._depth_edge_map(depth_maps, dtype=dtype)
        target_side_scores, side_reliability, side_contrast = (
            self._dbqc_target_side_reliability(
                edge_maps,
                idx[0],
                target_boxes_xyxy,
            )
        )
        predicted_side_scores = self._sample_depth_box_sides(
            edge_maps,
            idx[0],
            src_boxes_xyxy,
            self.dbqc_num_samples,
            aggregation=self.dbqc_side_aggregation,
            topk_fraction=self.dbqc_topk_fraction,
        )

        # Sample order is top, bottom, left, right. xyxy coordinate order is
        # left, top, right, bottom.
        coordinate_reliability = side_reliability[:, [2, 0, 3, 1]]
        reliable_sum = coordinate_reliability.sum(dim=1)
        boundary_per_box = (
            (src_boxes_xyxy - target_boxes_xyxy).abs() * coordinate_reliability
        ).sum(dim=1) / reliable_sum.clamp_min(self.depth_loc_edge_eps)
        boundary_per_box = torch.where(
            reliable_sum > self.depth_loc_edge_eps,
            boundary_per_box,
            torch.zeros_like(boundary_per_box),
        )

        mixup_weights = self._get_matched_mixup_weights(targets, indices, device, dtype)
        if mixup_weights.numel() != boundary_per_box.numel():
            mixup_weights = torch.ones_like(boundary_per_box)
        loss_boundary = (boundary_per_box * mixup_weights).sum() / num_boxes
        self._maybe_log_dbqc_stats(
            target_side_scores,
            side_reliability,
            side_contrast,
            loss_boundary,
            scale,
        )

        side_reliable_sum = side_reliability.sum(dim=1)
        depth_agreement = (
            predicted_side_scores * side_reliability
        ).sum(dim=1) / side_reliable_sum.clamp_min(self.depth_loc_edge_eps)
        depth_agreement = torch.where(
            side_reliable_sum > self.depth_loc_edge_eps,
            depth_agreement,
            torch.ones_like(depth_agreement),
        )
        iou = torch.diag(box_iou(src_boxes_xyxy, target_boxes_xyxy)[0]).detach()
        quality_target = (
            iou.clamp(0.0, 1.0) * (0.5 + 0.5 * depth_agreement.detach().clamp(0.0, 1.0))
        ).clamp(0.0, 1.0)

        target_classes = torch.cat(
            [target['labels'][target_idx] for target, (_, target_idx) in zip(targets, indices)],
            dim=0,
        )
        matched_logits = outputs['pred_logits'][idx]
        matched_logits = matched_logits.gather(1, target_classes.unsqueeze(1)).squeeze(1)
        quality_per_box = F.binary_cross_entropy_with_logits(
            matched_logits,
            quality_target.to(dtype=matched_logits.dtype),
            reduction='none',
        )
        loss_quality = (quality_per_box * mixup_weights).sum() / num_boxes

        return {
            'loss_dbqc_boundary': loss_boundary * scale,
            'loss_dbqc_quality': loss_quality * scale,
        }

    def _dgbal_warmup_scale(self):
        if self.epoch < self.dgbal_start_epoch:
            return 0.0
        if self.dgbal_warmup_epochs <= 0:
            return 1.0
        progress = (
            self.epoch - self.dgbal_start_epoch + 1
        ) / float(self.dgbal_warmup_epochs)
        return float(min(max(progress, 0.0), 1.0))

    def _sample_dgbal_profiles(self, edge_maps, batch_idx, boxes_xyxy):
        """Sample parallel DA3 edge profiles around four target-box sides."""
        num_boxes = boxes_xyxy.shape[0]
        if num_boxes == 0:
            return boxes_xyxy.new_zeros(
                (0, 4, self.dgbal_num_candidates)
            )

        along = torch.linspace(
            0.0,
            1.0,
            self.dgbal_num_samples,
            device=boxes_xyxy.device,
            dtype=boxes_xyxy.dtype,
        )
        offsets = torch.linspace(
            -self.dgbal_search_radius,
            self.dgbal_search_radius,
            self.dgbal_num_candidates,
            device=boxes_xyxy.device,
            dtype=boxes_xyxy.dtype,
        )
        x0, y0, x1, y1 = boxes_xyxy.unbind(dim=-1)
        width = (x1 - x0).clamp_min(self.depth_loc_edge_eps)
        height = (y1 - y0).clamp_min(self.depth_loc_edge_eps)
        xs = x0[:, None] + width[:, None] * along[None, :]
        ys = y0[:, None] + height[:, None] * along[None, :]
        x_offsets = width[:, None] * offsets[None, :]
        y_offsets = height[:, None] * offsets[None, :]

        horizontal_x = xs[:, None, :].expand(-1, self.dgbal_num_candidates, -1)
        vertical_y = ys[:, None, :].expand(-1, self.dgbal_num_candidates, -1)
        top = torch.stack(
            [
                horizontal_x,
                (y0[:, None] + y_offsets)[:, :, None].expand(
                    -1, -1, self.dgbal_num_samples
                ),
            ],
            dim=-1,
        )
        bottom = torch.stack(
            [
                horizontal_x,
                (y1[:, None] + y_offsets)[:, :, None].expand(
                    -1, -1, self.dgbal_num_samples
                ),
            ],
            dim=-1,
        )
        left = torch.stack(
            [
                (x0[:, None] + x_offsets)[:, :, None].expand(
                    -1, -1, self.dgbal_num_samples
                ),
                vertical_y,
            ],
            dim=-1,
        )
        right = torch.stack(
            [
                (x1[:, None] + x_offsets)[:, :, None].expand(
                    -1, -1, self.dgbal_num_samples
                ),
                vertical_y,
            ],
            dim=-1,
        )
        coords = torch.stack([top, bottom, left, right], dim=1).clamp(0.0, 1.0)
        grid = coords.mul(2.0).sub(1.0).reshape(
            num_boxes,
            4 * self.dgbal_num_candidates * self.dgbal_num_samples,
            1,
            2,
        )
        sampled = F.grid_sample(
            edge_maps[batch_idx],
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=False,
        )
        return sampled.flatten(1).reshape(
            num_boxes,
            4,
            self.dgbal_num_candidates,
            self.dgbal_num_samples,
        ).mean(dim=-1)

    def loss_depth_boundary_align(
        self,
        outputs,
        targets,
        indices,
        num_boxes,
        depth_maps=None,
    ):
        """Align predicted coordinates to reliable DA3 boundary distributions.

        Unlike the earlier DBQC weighting term, this loss constructs a soft
        depth-derived coordinate target from parallel edge samples and applies
        gradients directly to each matched predicted box side.
        """
        assert 'pred_boxes' in outputs
        zero_loss = outputs['pred_boxes'].sum() * 0.0
        scale = self._dgbal_warmup_scale()
        if scale <= 0.0:
            return {'loss_depth_boundary_align': zero_loss}
        if depth_maps is None or not torch.is_tensor(depth_maps):
            if not self._dgbal_missing_depth_logged:
                logger.warning(
                    "loss_depth_boundary_align is enabled but depth_maps is "
                    "missing; returning a zero loss for this batch."
                )
                self._dgbal_missing_depth_logged = True
            return {'loss_depth_boundary_align': zero_loss}

        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {'loss_depth_boundary_align': zero_loss}

        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat(
            [
                target['boxes'][target_idx]
                for target, (_, target_idx) in zip(targets, indices)
            ],
            dim=0,
        )
        src_xyxy = box_cxcywh_to_xyxy(src_boxes).clamp(0.0, 1.0)
        target_xyxy = box_cxcywh_to_xyxy(target_boxes).clamp(0.0, 1.0)
        edge_maps = self._depth_edge_map(depth_maps, dtype=src_boxes.dtype)
        profiles = self._sample_dgbal_profiles(
            edge_maps, idx[0], target_xyxy
        ).detach()

        offsets = torch.linspace(
            -self.dgbal_search_radius,
            self.dgbal_search_radius,
            self.dgbal_num_candidates,
            device=src_boxes.device,
            dtype=src_boxes.dtype,
        )
        probability = F.softmax(profiles / self.dgbal_temperature, dim=-1)
        expected_offset = (probability * offsets).sum(dim=-1)
        uniform_probability = 1.0 / self.dgbal_num_candidates
        confidence = (
            (probability.max(dim=-1).values - uniform_probability)
            / (1.0 - uniform_probability)
        ).clamp(0.0, 1.0)
        center_agreement = torch.exp(
            -expected_offset.abs()
            / max(self.dgbal_search_radius * 0.5, self.depth_loc_edge_eps)
        )
        reliability = confidence * center_agreement
        reliability = (
            (reliability - self.dgbal_min_confidence)
            / (1.0 - self.dgbal_min_confidence)
        ).clamp(0.0, 1.0)

        x0, y0, x1, y1 = target_xyxy.unbind(dim=-1)
        width = (x1 - x0).clamp_min(self.depth_loc_edge_eps)
        height = (y1 - y0).clamp_min(self.depth_loc_edge_eps)
        depth_sides = torch.stack(
            [
                y0 + expected_offset[:, 0] * height,
                y1 + expected_offset[:, 1] * height,
                x0 + expected_offset[:, 2] * width,
                x1 + expected_offset[:, 3] * width,
            ],
            dim=-1,
        )
        # Convert top,bottom,left,right to xyxy coordinate order.
        depth_target_xyxy = depth_sides[:, [2, 0, 3, 1]].clamp(0.0, 1.0)
        coordinate_reliability = reliability[:, [2, 0, 3, 1]]
        per_coordinate = F.smooth_l1_loss(
            src_xyxy,
            depth_target_xyxy,
            beta=0.02,
            reduction='none',
        )
        reliable_sum = coordinate_reliability.sum(dim=1)
        per_box = (
            per_coordinate * coordinate_reliability
        ).sum(dim=1) / reliable_sum.clamp_min(self.depth_loc_edge_eps)
        per_box = torch.where(
            reliable_sum > self.depth_loc_edge_eps,
            per_box,
            torch.zeros_like(per_box),
        )

        mixup_weights = self._get_matched_mixup_weights(
            targets, indices, src_boxes.device, src_boxes.dtype
        )
        if mixup_weights.numel() != per_box.numel():
            mixup_weights = torch.ones_like(per_box)
        loss = (per_box * mixup_weights).sum() / num_boxes

        if self._dgbal_stats_epoch != self.epoch and (
            not is_dist_available_and_initialized()
            or torch.distributed.get_rank() == 0
        ):
            logger.info(
                BLUE
                + (
                    f"DGBAL Audit | epoch={self.epoch}, "
                    f"active_side_rate="
                    f"{(reliability > 0).float().mean().item():.6f}, "
                    f"mean_reliability={reliability.mean().item():.6f}, "
                    f"mean_abs_offset={expected_offset.abs().mean().item():.6f}, "
                    f"raw_loss={loss.detach().float().item():.6f}, "
                    f"warmup_scale={scale:.6f}"
                )
                + RESET
            )
            self._dgbal_stats_epoch = self.epoch

        return {'loss_depth_boundary_align': loss * scale}
   
    def loss_local(self, outputs, targets, indices, num_boxes, T=5):     
        """Compute Fine-Grained Localization (FGL) Loss 
            and Decoupled Distillation Focal (DDF) Loss. """ 
     
        losses = {}    
        if 'pred_corners' in outputs:
            idx = self._get_src_permutation_idx(indices)
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)  

            pred_corners = outputs['pred_corners'][idx].reshape(-1, (self.reg_max+1))     
            ref_points = outputs['ref_points'][idx].detach()
            with torch.no_grad():    
                if self.fgl_targets_dn is None and 'is_dn' in outputs:
                        self.fgl_targets_dn= bbox2distance(ref_points, box_cxcywh_to_xyxy(target_boxes),  
                                                        self.reg_max, outputs['reg_scale'], outputs['up'])
                if self.fgl_targets is None and 'is_dn' not in outputs: 
                        self.fgl_targets = bbox2distance(ref_points, box_cxcywh_to_xyxy(target_boxes),  
                                                        self.reg_max, outputs['reg_scale'], outputs['up'])

            target_corners, weight_right, weight_left = self.fgl_targets_dn if 'is_dn' in outputs else self.fgl_targets  

            ious = torch.diag(box_iou(\
                        box_cxcywh_to_xyxy(outputs['pred_boxes'][idx]), box_cxcywh_to_xyxy(target_boxes))[0]) 
            weight_targets = ious.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach() 
   
            losses['loss_fgl'] = self.unimodal_distribution_focal_loss(     
                pred_corners, target_corners, weight_right, weight_left, weight_targets, avg_factor=num_boxes)

            if 'teacher_corners' in outputs:    
                pred_corners = outputs['pred_corners'].reshape(-1, (self.reg_max+1)) 
                target_corners = outputs['teacher_corners'].reshape(-1, (self.reg_max+1))    
                if not torch.equal(pred_corners, target_corners):
                    weight_targets_local = outputs['teacher_logits'].sigmoid().max(dim=-1)[0]    
     
                    mask = torch.zeros_like(weight_targets_local, dtype=torch.bool)
                    mask[idx] = True
                    mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)    

                    weight_targets_local[idx] = ious.reshape_as(weight_targets_local[idx]).to(weight_targets_local.dtype)
                    weight_targets_local = weight_targets_local.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

                    loss_match_local = weight_targets_local * (T ** 2) * (nn.KLDivLoss(reduction='none')
                    (F.log_softmax(pred_corners / T, dim=1), F.softmax(target_corners.detach() / T, dim=1))).sum(-1)
                    if 'is_dn' not in outputs:     
                        batch_scale = 8 / outputs['pred_boxes'].shape[0]  # Avoid the influence of batch size per GPU   
                        self.num_pos, self.num_neg = (mask.sum() * batch_scale) ** 0.5, ((~mask).sum() * batch_scale) ** 0.5 
                    loss_match_local1 = loss_match_local[mask].mean() if mask.any() else 0   
                    loss_match_local2 = loss_match_local[~mask].mean() if (~mask).any() else 0
                    losses['loss_ddf'] = (loss_match_local1 * self.num_pos + loss_match_local2 * self.num_neg) / (self.num_pos + self.num_neg)

        return losses

    def loss_class_prior(self, outputs, targets, indices, num_boxes):
        """Supervise the soft image-level category prior used by SRQM."""
        logits = outputs.get('class_prior_logits')
        if logits is None:
            zero = outputs['pred_logits'].sum() * 0.0
            return {'loss_class_prior': zero}

        target = torch.zeros_like(logits)
        for batch_index, item in enumerate(targets):
            labels = item.get('labels')
            if labels is None or labels.numel() == 0:
                continue
            target[batch_index, labels.unique()] = 1.0

        probability = logits.sigmoid()
        cross_entropy = F.binary_cross_entropy_with_logits(
            logits, target, reduction='none'
        )
        probability_t = probability * target + (1.0 - probability) * (1.0 - target)
        alpha_t = 0.75 * target + 0.25 * (1.0 - target)
        loss = alpha_t * (1.0 - probability_t).square() * cross_entropy
        return {'loss_class_prior': loss.mean()}

    def loss_query_relation_rank(self, outputs, targets, indices, num_boxes):
        """Rank each matched leader above overlapping unmatched competitors."""
        relation_bias = outputs.get('query_relation_bias')
        if relation_bias is None:
            zero = outputs['pred_logits'].sum() * 0.0
            return {'loss_query_relation_rank': zero}
        if relation_bias.ndim == 3 and relation_bias.shape[-1] == 1:
            relation_bias = relation_bias.squeeze(-1)

        boxes = outputs['pred_boxes'].detach()
        probabilities = outputs['pred_logits'].detach().sigmoid()
        losses = []
        margin = 0.05
        iou_threshold = 0.50

        for batch_index, ((src_indices, target_indices), target) in enumerate(
            zip(indices, targets)
        ):
            if src_indices.numel() == 0:
                continue
            pair_iou, _ = box_iou(
                box_cxcywh_to_xyxy(boxes[batch_index]),
                box_cxcywh_to_xyxy(boxes[batch_index]),
            )
            unmatched = torch.ones(
                boxes.shape[1], device=boxes.device, dtype=torch.bool
            )
            unmatched[src_indices] = False

            for source_index, target_index in zip(src_indices, target_indices):
                label = target['labels'][target_index]
                candidates = unmatched & (pair_iou[source_index] >= iou_threshold)
                if not candidates.any():
                    continue
                candidate_indices = candidates.nonzero(as_tuple=False).squeeze(1)
                candidate_scores = probabilities[batch_index, candidate_indices, label]
                competitor = candidate_indices[candidate_scores.argmax()]
                losses.append(
                    F.relu(
                        relation_bias.new_tensor(margin)
                        - relation_bias[batch_index, source_index]
                        + relation_bias[batch_index, competitor]
                    )
                )

        if not losses:
            return {'loss_query_relation_rank': relation_bias.sum() * 0.0}
        return {'loss_query_relation_rank': torch.stack(losses).mean()}
     
    def loss_masks_ps(self, outputs, targets, indices, num_boxes):
        """Compute BCE-with-logits and Dice losses for segmentation masks on matched pairs.
        Expects outputs to contain 'pred_masks' of shape [B, Q, H, W] and targets with key 'masks'.
        """
        assert 'pred_masks' in outputs, "pred_masks missing in model outputs"     
        pred_masks = outputs['pred_masks']  # [B, Q, H, W]     
        # gather matched prediction masks 
        idx = self._get_src_permutation_idx(indices)     
        src_masks = pred_masks[idx]  # [N, H, W] 
        # handle no matches   
        if src_masks.numel() == 0:
            return {     
                'loss_mask_ps_ce': src_masks.sum(),
                'loss_mask_ps_dice': src_masks.sum(),
            }  
        # gather matched target masks 
        target_masks = torch.cat([t['masks'][j] for t, (_, j) in zip(targets, indices)], dim=0)  # [N, Ht, Wt] 
 
        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W  
        src_masks = src_masks.unsqueeze(1)
        target_masks = target_masks.unsqueeze(1).float()    

        num_points = max(src_masks.shape[-2], src_masks.shape[-2] * src_masks.shape[-1] // self.mask_point_sample_ratio)     
    
        with torch.no_grad():
            # sample point_coords    
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                num_points,   
                3,
                0.75,     
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,   
                align_corners=False,    
                mode="nearest",   
            ).squeeze(1)
     
        point_logits = point_sample(  
            src_masks,
            point_coords,
            align_corners=False,     
        ).squeeze(1)
   
        if self.visualizer and self.vis_counter % SEG_MASK_STEP_VIS == 0:  
            target_masks = target_masks.squeeze(1) 
            N, H, W = target_masks.shape   
    
            # 上采样target masks  
            src_masks = F.interpolate( 
                src_masks,  # [N, 1, Ht, Wt]
                size=(H, W),  # 下采样到预测mask的尺寸
                mode='nearest'    
            ).squeeze(1)  # [N, H, W]   
     
            # 创建边界框mask，只保留box内的区域  
            box_masks = torch.zeros_like(target_masks)  # [N, Ht, Wt]   
 
            target_boxes = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)], dim=0)  # [N, 4] (cx, cy, w, h)
            for i in range(N):   
                cx, cy, w_box, h_box = target_boxes[i]
                # 转换归一化坐标到像素坐标（在预测mask的尺寸上）    
                x1 = int((cx - w_box / 2) * W)  
                y1 = int((cy - h_box / 2) * H)
                x2 = int((cx + w_box / 2) * W)
                y2 = int((cy + h_box / 2) * H)
    
                # 确保坐标在有效范围内  
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(0, min(x2, W))
                y2 = max(0, min(y2, H))  
                
                # 在box区域内设置为1 
                box_masks[i, y1:y2, x1:x2] = 1.0

            with torch.no_grad():
                self.visualizer.visualize_batch(
                    src_masks,  
                    target_masks, 
                    box_masks,
                    target_boxes,
                    max_samples=16
                )
        self.vis_counter += 1
 
        losses = { 
            "loss_mask_ps_ce": sigmoid_ce_loss_jit(point_logits, point_labels, num_boxes),
            "loss_mask_ps_dice": dice_loss_jit(point_logits, point_labels, num_boxes),
        }   
    
        del src_masks   
        del target_masks   
        return losses   
    
    def _get_src_permutation_idx(self, indices):    
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])    
        return batch_idx, src_idx 

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])  
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx
    
    def _get_go_indices(self, indices, indices_aux_list):   
        """Get a matching union set across all decoder layers. """  
        results = []
        for indices_aux in indices_aux_list:     
            indices = [(torch.cat([idx1[0], idx2[0]]), torch.cat([idx1[1], idx2[1]])) 
                        for idx1, idx2 in zip(indices.copy(), indices_aux.copy())]
 
        for ind in [torch.cat([idx[0][:, None], idx[1][:, None]], 1) for idx in indices]:
            unique, counts = torch.unique(ind, return_counts=True, dim=0)     
            count_sort_indices = torch.argsort(counts, descending=True)
            unique_sorted = unique[count_sort_indices]
            column_to_row = {}
            for idx in unique_sorted:
                row_idx, col_idx = idx[0].item(), idx[1].item() 
                if row_idx not in column_to_row:  
                    column_to_row[row_idx] = col_idx    
            final_rows = torch.tensor(list(column_to_row.keys()), device=ind.device) 
            final_cols = torch.tensor(list(column_to_row.values()), device=ind.device)
            results.append((final_rows.long(), final_cols.long()))    
        return results

    def _clear_cache(self):
        self.fgl_targets, self.fgl_targets_dn = None, None
        self.own_targets, self.own_targets_dn = None, None  
        self.num_pos, self.num_neg = None, None
 
    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'boxes': self.loss_boxes,    
            'focal': self.loss_labels_focal,    
            'vfl': self.loss_labels_vfl,
            'mal': self.loss_labels_mal,    
            'local': self.loss_local,
            'cardinality': self.loss_cardinality,  
            'ccm': self.loss_ccm,
            'densitymap': self.loss_densitymap,
            'densitycount': self.loss_densitycount,
            'mask_ps': self.loss_masks_ps, 
            'moe': self.loss_moe,
            'task_depth_adapter': self.loss_task_depth_adapter,
            'depth_loc': self.loss_depth_loc,
            'dbqc': self.loss_dbqc,
            'depth_boundary_align': self.loss_depth_boundary_align,
            'class_prior': self.loss_class_prior,
            'query_relation_rank': self.loss_query_relation_rank,
        }    
        assert loss in loss_map, f'do you really want to compute {loss} loss?'     
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)     
   
    def forward(self, outputs, targets, **kwargs): 
        """ This performs the loss computation.   
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format 
             targets: list of dicts, such that len(targets) == batch_size.     
                      The expected keys in each dict depends on the losses applied, see each loss' doc 
        """   
        epoch = kwargs.get('epoch', 0)
        self.step = kwargs.get('step', 0)
        self.global_step = kwargs.get('global_step', None)   
        self.epoch_step = kwargs.get('epoch_step', 1)
     
        # 处理Dynamic-Query的多batch问题
        num_queries_list = outputs.get('num_queries_list', None)
        loss_filter = [
            'ccm', 'densitymap', 'densitycount', 'moe', 'task_depth_adapter',
            'depth_loc', 'dbqc', 'depth_boundary_align', 'class_prior',
            'query_relation_rank'
        ]
        
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets, epoch=epoch, num_queries_list=num_queries_list)['indices']     
        self._clear_cache()    

        # Get the matching union set across all decoder layers.
        if 'aux_outputs' in outputs:    
            indices_aux_list, cached_indices, cached_indices_enc = [], [], []
            aux_outputs_list = outputs['aux_outputs']
            if 'pre_outputs' in outputs:
                aux_outputs_list = outputs['aux_outputs'] + [outputs['pre_outputs']]   
            for i, aux_outputs in enumerate(aux_outputs_list):     
                indices_aux = self.matcher(aux_outputs, targets, epoch=epoch, num_queries_list=num_queries_list)['indices']
                cached_indices.append(indices_aux)  
                indices_aux_list.append(indices_aux) 
            for i, aux_outputs in enumerate(outputs['enc_aux_outputs']):
                indices_enc = self.matcher(aux_outputs, targets, epoch=epoch, num_queries_list=num_queries_list)['indices'] 
                cached_indices_enc.append(indices_enc)
                indices_aux_list.append(indices_enc)
            indices_go = self._get_go_indices(indices, indices_aux_list)

            num_boxes_go = sum(len(x[0]) for x in indices_go)
            num_boxes_go = torch.as_tensor([num_boxes_go], dtype=torch.float, device=next(iter(outputs.values())).device)
            if is_dist_available_and_initialized():
                torch.distributed.all_reduce(num_boxes_go)
            num_boxes_go = torch.clamp(num_boxes_go / get_world_size(), min=1).item()    
        else:
            assert 'aux_outputs' in outputs, ''
    
        # Compute the average number of target boxes accross all nodes, for normalization purposes   
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device) 
        if is_dist_available_and_initialized(): 
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item() 

        # Compute all the requested losses, main loss 
        losses = {}
        for loss in self.losses: 
            # TODO, indices and num_box are different from RT-DETRv2    
            use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])
            indices_in = indices_go if use_uni_set else indices
            num_boxes_in = num_boxes_go if use_uni_set else num_boxes  
            meta = self.get_loss_meta_info(loss, outputs, targets, indices_in)     
            if loss in ('depth_loc', 'dbqc', 'depth_boundary_align'):
                meta['depth_maps'] = kwargs.get('depth_maps', None)
            l_dict = self.get_loss(loss, outputs, targets, indices_in, num_boxes_in, **meta)  
            l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}    
            losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.   
        if 'aux_outputs' in outputs:  
            for i, aux_outputs in enumerate(outputs['aux_outputs']):    
                if 'local' in self.losses:      # only work for local loss
                    aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']
                for loss in self.losses:
                    if loss in loss_filter and 'mask' not in loss:
                        continue
                    # TODO, indices and num_box are different from RT-DETRv2
                    use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])  
                    indices_in = indices_go if use_uni_set else cached_indices[i]     
                    num_boxes_in = num_boxes_go if use_uni_set else num_boxes 
                    meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices_in)
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices_in, num_boxes_in, **meta)
     
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_aux_{i}': v for k, v in l_dict.items()}     
                    losses.update(l_dict)
 
        # In case of auxiliary traditional head output at first decoder layer. just for dfine
        if 'pre_outputs' in outputs:
            aux_outputs = outputs['pre_outputs']
            for loss in self.losses: 
                if loss in loss_filter or 'mask' in loss:
                    continue
                # TODO, indices and num_box are different from RT-DETRv2   
                use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])
                indices_in = indices_go if use_uni_set else cached_indices[-1]  
                num_boxes_in = num_boxes_go if use_uni_set else num_boxes    
                meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices_in)
                l_dict = self.get_loss(loss, aux_outputs, targets, indices_in, num_boxes_in, **meta)   
 
                l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                l_dict = {k + '_pre': v for k, v in l_dict.items()}
                losses.update(l_dict)    
   
        # In case of encoder auxiliary losses.    
        if 'enc_aux_outputs' in outputs:
            assert 'enc_meta' in outputs, ''    
            class_agnostic = outputs['enc_meta']['class_agnostic']
            if class_agnostic:
                orig_num_classes = self.num_classes
                self.num_classes = 1
                enc_targets = copy.deepcopy(targets)
                for t in enc_targets:    
                    t['labels'] = torch.zeros_like(t["labels"])  
            else:   
                enc_targets = targets 

            for i, aux_outputs in enumerate(outputs['enc_aux_outputs']):
                for loss in self.losses:
                    if loss in loss_filter:
                        continue
                    # TODO, indices and num_box are different from RT-DETRv2 
                    use_uni_set = self.use_uni_set and (loss == 'boxes')
                    indices_in = indices_go if use_uni_set else cached_indices_enc[i]
                    num_boxes_in = num_boxes_go if use_uni_set else num_boxes
                    meta = self.get_loss_meta_info(loss, aux_outputs, enc_targets, indices_in)
                    l_dict = self.get_loss(loss, aux_outputs, enc_targets, indices_in, num_boxes_in, **meta) 
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict} 
                    l_dict = {k + f'_enc_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)  

            if class_agnostic:  
                self.num_classes = orig_num_classes     

        # In case of cdn auxiliary losses.
        if 'dn_outputs' in outputs:    
            assert 'dn_meta' in outputs, ''
            indices_dn = self.get_cdn_matched_indices(outputs['dn_meta'], targets)
            dn_num_boxes = num_boxes * outputs['dn_meta']['dn_num_group']   
    
            for i, aux_outputs in enumerate(outputs['dn_outputs']):
                if 'local' in self.losses:      # only work for local loss
                    aux_outputs['is_dn'] = True
                    aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']  
                for loss in self.losses:
                    if loss in loss_filter:
                        continue     
                    meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices_dn)     
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices_dn, dn_num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}   
                    l_dict = {k + f'_dn_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

            # In case of auxiliary traditional head output at first decoder layer, just for dfine 
            if 'dn_pre_outputs' in outputs: 
                aux_outputs = outputs['dn_pre_outputs']   
                for loss in self.losses:
                    if loss in loss_filter or 'mask' in loss:  
                        continue
                    meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices_dn)
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices_dn, dn_num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}  
                    l_dict = {k + '_dn_pre': v for k, v in l_dict.items()}
                    losses.update(l_dict)     

        # For debugging Objects365 pre-train. 
        losses = {k:torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}
        return losses 
   
    def get_loss_meta_info(self, loss, outputs, targets, indices):    
        if self.boxes_weight_format is None:  
            return {}
  
        src_boxes = outputs['pred_boxes'][self._get_src_permutation_idx(indices)]     
        target_boxes = torch.cat([t['boxes'][j] for t, (_, j) in zip(targets, indices)], dim=0)
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes.detach())    
        target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes) 
        if self.boxes_weight_format == 'iou':
            iou, _ = box_iou(src_boxes_xyxy, target_boxes_xyxy)    
            iou = torch.diag(iou)
        elif self.boxes_weight_format == 'giou':  
            # Keep historical numeric behavior for existing configs.
            iou = torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy))   
        else:   
            iou = bbox_iou_aligned_xyxy(     
                src_boxes_xyxy,
                target_boxes_xyxy, 
                iou_type=self.boxes_weight_format)     
   
        if loss in ('boxes', ):
            meta = {'boxes_weight': iou}     
        elif loss in ('vfl', 'mal'): 
            meta = {'values': iou} 
        else:  
            meta = {}
    
        return meta   

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):   
        """get_cdn_matched_indices
        """
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t['labels']) for t in targets]    
        device = targets[0]['labels'].device   

        dn_match_indices = []   
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)    
                dn_match_indices.append((dn_positive_idx[i], gt_idx))    
            else:
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64, device=device), \
                    torch.zeros(0, dtype=torch.int64,  device=device)))     
  
        return dn_match_indices    


    def feature_loss_function(self, fea, target_fea):
        loss = (fea - target_fea) ** 2 * ((fea > 0) | (target_fea > 0)).float()
        return torch.abs(loss) 

    
    def unimodal_distribution_focal_loss(self, pred, label, weight_right, weight_left, weight=None, reduction='sum', avg_factor=None):   
        dis_left = label.long()
        dis_right = dis_left + 1     

        loss = F.cross_entropy(pred, dis_left, reduction='none') * weight_left.reshape(-1) \
             + F.cross_entropy(pred, dis_right, reduction='none') * weight_right.reshape(-1) 

        if weight is not None:    
            weight = weight.float()
            loss = loss * weight  
     
        if avg_factor is not None:     
            loss = loss.sum() / avg_factor
        elif reduction == 'mean':
            loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()

        return loss
   
    def get_gradual_steps(self, outputs):  
        num_layers = len(outputs['aux_outputs']) + 1 if 'aux_outputs' in outputs else 1
        step = .5 / (num_layers - 1)
        opt_list = [.5  + step * i for i in range(num_layers)] if num_layers > 1 else [1]
        return opt_list

    def set_epoch(self, epoch):     
        self.matcher.set_epoch(epoch)
        self.epoch = epoch
        self._log_loss_config_once()
        if self.no_weight_vfl_epoch != -1 and self.epoch == self.no_weight_vfl_epoch:     
            logger.info( 
                RED   
                + (    
                    f"Epoch:[{self.epoch}]>=[{self.no_weight_vfl_epoch}] "  
                    f"warming up weight in vfl/mal for {self.no_weight_vfl_warmup_iter} iters."
                ) 
                + RESET  
            )     
 
    def set_model(self, model): 
        self.model = model
    
    def reset_model(self):    
        self.model = None
