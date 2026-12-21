"""SRQM score calibration with a query-relation and a class-prior branch."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dfine_decoder import MLP
from .query_relation_decoder import QueryRelationDFINETransformer
from ..core import register


__all__ = ['SRQMDFINETransformer']


def _zero_last_layer(head: MLP) -> None:
    nn.init.constant_(head.layers[-1].weight, 0)
    nn.init.constant_(head.layers[-1].bias, 0)


class _AdvancedGQRCMixin:
    """Attach calibration diagnostics without changing the public inference API."""

    gqrc_mode = "advanced"

    def _start_calibration_forward(self) -> None:
        self._last_query_relation_bias = None
        self._last_class_prior_logits = None

    def _record_relation_bias(self, bias: torch.Tensor) -> None:
        self._last_query_relation_bias = bias[-1] if bias.ndim == 4 else bias

    def forward(self, feats, targets=None):
        self._start_calibration_forward()
        output = super().forward(feats, targets)
        if self.training and self._last_query_relation_bias is not None:
            output["query_relation_bias"] = self._last_query_relation_bias
        if self.training and self._last_class_prior_logits is not None:
            output["class_prior_logits"] = self._last_class_prior_logits
        return output


@register()
class SRQMDFINETransformer(_AdvancedGQRCMixin, QueryRelationDFINETransformer):
    """Semantic-relational query modulation for D-FINE classification logits."""

    __share__ = ["num_classes", "eval_spatial_size"]
    gqrc_mode = "class_prior"

    def __init__(
        self,
        *args,
        class_prior_hidden_dim=128,
        class_prior_scale=0.10,
        gqrc_hidden_dim=64,
        prior_levels=None,
        relation_enabled=True,
        prior_enabled=True,
        **kwargs,
    ):
        mlp_act = kwargs.get("mlp_act", "relu")
        super().__init__(*args, gqrc_hidden_dim=gqrc_hidden_dim, **kwargs)
        if prior_levels is None:
            prior_levels = tuple(range(self.num_levels))
        self.prior_levels = tuple(int(level) for level in prior_levels)
        if not self.prior_levels or any(
            level < 0 or level >= self.num_levels for level in self.prior_levels
        ):
            raise ValueError(
                f"prior_levels must select [0, {self.num_levels}), got "
                f"{self.prior_levels}"
            )
        self.relation_enabled = bool(relation_enabled)
        self.prior_enabled = bool(prior_enabled)
        prior_input_dim = self.hidden_dim * len(self.prior_levels)
        self.class_prior_head = nn.Sequential(
            nn.Linear(prior_input_dim, int(class_prior_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(class_prior_hidden_dim), self.num_classes),
        )
        self.class_prior_gate = MLP(7, gqrc_hidden_dim, 1, 2, act=mlp_act)
        _zero_last_layer(self.class_prior_gate)
        self.class_prior_scale = nn.Parameter(torch.tensor(float(class_prior_scale)))

    def _split_decoder_feats(self, feats):
        regular_feats = feats[: self.num_levels]
        pooled = [
            regular_feats[level].mean(dim=(-2, -1))
            for level in self.prior_levels
        ]
        class_prior_logits = self.class_prior_head(torch.cat(pooled, dim=-1))
        return regular_feats, {"class_prior_logits": class_prior_logits}

    def _apply_gqrc(self, logits: torch.Tensor, boxes: torch.Tensor, depth_context=None):
        relation_features = self._ablate_relation_features(
            self._relation_features(logits, boxes)
        )
        if self.relation_enabled:
            relation_bias = self.gqrc_head(relation_features)
            scaled_relation_bias = self.gqrc_scale.to(logits.dtype) * relation_bias
        else:
            scaled_relation_bias = torch.zeros_like(logits[..., :1])

        class_prior_logits = depth_context["class_prior_logits"]
        prior_signal = torch.tanh(class_prior_logits / 2.0)
        query_gate = torch.tanh(self.class_prior_gate(relation_features))
        if logits.ndim == 4:
            prior_signal = prior_signal.unsqueeze(0).unsqueeze(2)
        else:
            prior_signal = prior_signal.unsqueeze(1)
        class_bias = (
            self.class_prior_scale.to(logits.dtype) * query_gate * prior_signal
            if self.prior_enabled
            else torch.zeros_like(logits)
        )
        total_bias = scaled_relation_bias + class_bias
        self._record_relation_bias(total_bias.mean(dim=-1, keepdim=True))
        self._last_class_prior_logits = class_prior_logits
        return logits + total_bias
