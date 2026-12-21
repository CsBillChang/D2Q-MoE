"""
Shared query-relation calibration for the SRQM decoder.

This decoder keeps candidate selection unchanged and calibrates decoder logits
with a lightweight relation signal derived from predicted query boxes.
"""

import torch
import torch.nn as nn

from .denoising import get_contrastive_denoising_training_group
from .dfine_decoder import DFINETransformer, MLP
from ..core import register

__all__ = ['QueryRelationDFINETransformer']


@register()
class QueryRelationDFINETransformer(DFINETransformer):
    __share__ = ['num_classes', 'eval_spatial_size']

    def __init__(
        self,
        *args,
        gqrc_scale=0.20,
        gqrc_hidden_dim=64,
        gqrc_detach_boxes=True,
        gqrc_ablation='full',
        **kwargs,
    ):
        mlp_act = kwargs.get('mlp_act', 'relu')
        super().__init__(*args, **kwargs)

        self.gqrc_detach_boxes = bool(gqrc_detach_boxes)
        self.gqrc_ablation = str(gqrc_ablation)
        if self.gqrc_ablation not in {'full', 'score_only', 'without_iou', 'without_shape_density'}:
            raise ValueError(
                'gqrc_ablation must be one of '
                '"full", "score_only", "without_iou", "without_shape_density".'
            )
        self.gqrc_head = MLP(7, gqrc_hidden_dim, 1, 3, act=mlp_act)
        self.gqrc_scale = nn.Parameter(torch.tensor(float(gqrc_scale)))

        nn.init.constant_(self.gqrc_head.layers[-1].weight, 0)
        nn.init.constant_(self.gqrc_head.layers[-1].bias, 0)

    @staticmethod
    def _box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        cx, cy, w, h = boxes.unbind(dim=-1)
        half_w, half_h = w * 0.5, h * 0.5
        return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1)

    def _relation_features(self, logits: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        boxes_for_relation = boxes.detach() if self.gqrc_detach_boxes else boxes
        boxes_for_relation = boxes_for_relation.clamp(min=1e-4, max=1.0 - 1e-4)
        scores = logits.sigmoid().max(dim=-1).values.detach()

        xyxy = self._box_cxcywh_to_xyxy(boxes_for_relation)
        box_i = xyxy.unsqueeze(-2)
        box_j = xyxy.unsqueeze(-3)

        lt = torch.maximum(box_i[..., :2], box_j[..., :2])
        rb = torch.minimum(box_i[..., 2:], box_j[..., 2:])
        wh = (rb - lt).clamp_min(0)
        inter = wh[..., 0] * wh[..., 1]

        area = (boxes_for_relation[..., 2] * boxes_for_relation[..., 3]).clamp_min(1e-6)
        union = area.unsqueeze(-1) + area.unsqueeze(-2) - inter
        pair_iou = inter / union.clamp_min(1e-6)

        query_num = boxes_for_relation.shape[-2]
        eye = torch.eye(query_num, device=boxes_for_relation.device, dtype=torch.bool)
        not_self = ~eye.view(*([1] * (pair_iou.ndim - 2)), query_num, query_num)

        score_i = scores.unsqueeze(-1)
        score_j = scores.unsqueeze(-2)
        higher_score = score_j > score_i

        overlap = pair_iou.masked_fill(~not_self, 0)
        max_overlap = overlap.max(dim=-1).values
        max_higher_overlap = pair_iou.masked_fill(~(not_self & higher_score), 0).max(dim=-1).values

        centers = boxes_for_relation[..., :2]
        center_delta = centers.unsqueeze(-2) - centers.unsqueeze(-3)
        center_dist = center_delta.square().sum(dim=-1).sqrt()
        near_weight = torch.exp(-center_dist / 0.15).masked_fill(~not_self, 0)
        near_density = near_weight.sum(dim=-1) / max(query_num - 1, 1)

        ratio = (boxes_for_relation[..., 2] / boxes_for_relation[..., 3].clamp_min(1e-4)).clamp_min(1e-4)
        log_ratio = torch.log(ratio)
        log_area = torch.log(area)
        duplicate_pressure = max_higher_overlap * scores

        return torch.stack(
            [
                scores,
                max_overlap,
                max_higher_overlap,
                near_density,
                log_area,
                log_ratio,
                duplicate_pressure,
            ],
            dim=-1,
        )

    def _ablate_relation_features(self, relation_features: torch.Tensor) -> torch.Tensor:
        if self.gqrc_ablation == 'full':
            return relation_features

        relation_features = relation_features.clone()
        if self.gqrc_ablation == 'score_only':
            relation_features[..., 1:] = 0
        elif self.gqrc_ablation == 'without_iou':
            relation_features[..., [1, 2, 6]] = 0
        elif self.gqrc_ablation == 'without_shape_density':
            relation_features[..., [3, 4, 5]] = 0
        return relation_features

    def _apply_gqrc(self, logits: torch.Tensor, boxes: torch.Tensor, depth_context=None) -> torch.Tensor:
        relation_features = self._relation_features(logits, boxes)
        relation_features = self._ablate_relation_features(relation_features)
        reliability_bias = self.gqrc_head(relation_features)
        return logits + self.gqrc_scale.to(dtype=logits.dtype) * reliability_bias

    def _split_decoder_feats(self, feats):
        return feats, None

    def forward(self, feats, targets=None):
        feats, depth_context = self._split_decoder_feats(feats)
        memory, spatial_shapes = self._get_encoder_input(feats)

        if self.training and self.num_denoising > 0:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = \
                get_contrastive_denoising_training_group(
                    targets,
                    self.num_classes,
                    self.num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=1.0,
                )
        else:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        init_ref_contents, init_ref_points_unact, enc_topk_bboxes_list, enc_topk_logits_list, enc_outputs_logits = \
            self._get_decoder_input(memory, spatial_shapes, denoising_logits, denoising_bbox_unact)

        out_bboxes, out_logits, out_corners, out_refs, pre_bboxes, pre_logits = self.decoder(
            init_ref_contents,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            self.pre_bbox_head,
            self.integral,
            self.up,
            self.reg_scale,
            attn_mask=attn_mask,
            dn_meta=dn_meta,
        )

        if self.training and dn_meta is not None:
            dn_pre_logits, pre_logits = torch.split(pre_logits, dn_meta['dn_num_split'], dim=1)
            dn_pre_bboxes, pre_bboxes = torch.split(pre_bboxes, dn_meta['dn_num_split'], dim=1)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta['dn_num_split'], dim=2)
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_out_corners, out_corners = torch.split(out_corners, dn_meta['dn_num_split'], dim=2)
            dn_out_refs, out_refs = torch.split(out_refs, dn_meta['dn_num_split'], dim=2)
            out_logits = self._apply_gqrc(out_logits, out_bboxes, depth_context)
        else:
            out_logits = self._apply_gqrc(out_logits, out_bboxes, depth_context)

        if self.training:
            out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1], 'pred_corners': out_corners[-1],
                   'ref_points': out_refs[-1], 'up': self.up, 'reg_scale': self.reg_scale}
        else:
            out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1]}

        if self.training and self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss2(out_logits[:-1], out_bboxes[:-1], out_corners[:-1], out_refs[:-1],
                                                     out_corners[-1], out_logits[-1])
            out['enc_aux_outputs'] = self._set_aux_loss(enc_topk_logits_list, enc_topk_bboxes_list)
            out['pre_outputs'] = {'pred_logits': pre_logits, 'pred_boxes': pre_bboxes}
            out['enc_meta'] = {'class_agnostic': self.query_select_method == 'agnostic'}

            if dn_meta is not None:
                out['dn_outputs'] = self._set_aux_loss2(dn_out_logits, dn_out_bboxes, dn_out_corners, dn_out_refs,
                                                        dn_out_corners[-1], dn_out_logits[-1])
                out['dn_pre_outputs'] = {'pred_logits': dn_pre_logits, 'pred_boxes': dn_pre_bboxes}
                out['dn_meta'] = dn_meta

            out['enc_outputs_logits'] = enc_outputs_logits

        return out
