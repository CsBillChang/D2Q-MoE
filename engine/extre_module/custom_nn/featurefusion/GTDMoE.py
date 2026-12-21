"""GTDMoE geometry and task guided mixture of depth experts.

The module caches lightweight dense predictions during a
training forward pass. DEIMCriterion
then asks the module to build center and box-boundary targets from the current
GT boxes and returns the auxiliary losses. No target is needed by the backbone
forward itself, so existing DEIM_MG execution and inference remain compatible.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .RADF import RADF


def _normalise01(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    flat = x.flatten(1)
    lower = flat.amin(dim=1).view(-1, 1, 1, 1)
    upper = flat.amax(dim=1).view(-1, 1, 1, 1)
    return (x - lower) / (upper - lower + eps)


def _prepare_depth_prior(
    depth_feature: torch.Tensor,
    raw_depth: Optional[torch.Tensor],
    size: Tuple[int, int],
) -> torch.Tensor:
    prior = depth_feature.mean(dim=1, keepdim=True) if raw_depth is None else raw_depth
    if prior.ndim == 3:
        prior = prior.unsqueeze(1)
    prior = prior[:, :1]
    if prior.shape[-2:] != size:
        prior = F.interpolate(prior, size=size, mode="bilinear", align_corners=False)
    return _normalise01(prior.detach())


def _depth_geometry(prior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sobel_x = prior.new_tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
    ).unsqueeze(0)
    sobel_y = prior.new_tensor(
        [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]
    ).unsqueeze(0)
    grad_x = F.conv2d(prior, sobel_x, padding=1)
    grad_y = F.conv2d(prior, sobel_y, padding=1)
    edge = _normalise01(torch.sqrt(grad_x.square() + grad_y.square() + 1e-6))

    local_mean = F.avg_pool2d(prior, kernel_size=3, stride=1, padding=1)
    local_sq_mean = F.avg_pool2d(prior.square(), kernel_size=3, stride=1, padding=1)
    variance = _normalise01((local_sq_mean - local_mean.square()).clamp_min(0.0))
    return edge, variance


def _make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(16, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _zero_last_conv(module: nn.Sequential) -> None:
    last = module[-1]
    if not isinstance(last, nn.Conv2d):
        raise TypeError("The residual branch must end with Conv2d")
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


def _init_task_head(head: nn.Conv2d) -> None:
    nn.init.normal_(head.weight, std=0.01)
    if head.bias is not None:
        nn.init.constant_(head.bias, -2.0)


def _build_box_task_targets(
    targets: Sequence[Dict[str, torch.Tensor]],
    size: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build soft object-center and box-edge maps from normalized cxcywh boxes."""

    height, width = int(size[0]), int(size[1])
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    center_maps = torch.zeros((len(targets), 1, height, width), device=device, dtype=dtype)
    boundary_maps = torch.zeros_like(center_maps)

    band_x = 1.5 / width
    band_y = 1.5 / height
    for batch_index, target in enumerate(targets):
        boxes = target.get("boxes")
        if boxes is None or boxes.numel() == 0:
            continue
        boxes = boxes.detach().to(device=device, dtype=dtype)
        # All project configs provide normalized cxcywh boxes. This fallback is
        # useful for direct unit tests and custom dataloaders using absolute boxes.
        if boxes.amax() > 1.5:
            image_size = target.get("size", target.get("orig_size"))
            if image_size is None:
                raise ValueError("Absolute task-adapter boxes require target['size']")
            image_size = image_size.to(device=device, dtype=dtype)
            scale = torch.stack(
                [image_size[1], image_size[0], image_size[1], image_size[0]]
            )
            boxes = boxes / scale

        for cx, cy, box_w, box_h in boxes:
            box_w = box_w.clamp(min=1.0 / width, max=1.0)
            box_h = box_h.clamp(min=1.0 / height, max=1.0)
            x1 = (cx - 0.5 * box_w).clamp(0.0, 1.0)
            y1 = (cy - 0.5 * box_h).clamp(0.0, 1.0)
            x2 = (cx + 0.5 * box_w).clamp(0.0, 1.0)
            y2 = (cy + 0.5 * box_h).clamp(0.0, 1.0)

            sigma_x = torch.maximum(box_w / 6.0, box_w.new_tensor(1.0 / width))
            sigma_y = torch.maximum(box_h / 6.0, box_h.new_tensor(1.0 / height))
            gaussian = torch.exp(
                -0.5
                * (
                    ((grid_x - cx) / sigma_x).square()
                    + ((grid_y - cy) / sigma_y).square()
                )
            )
            center_maps[batch_index, 0] = torch.maximum(
                center_maps[batch_index, 0], gaussian
            )

            vertical_span = ((grid_y >= y1 - band_y) & (grid_y <= y2 + band_y)).to(dtype)
            horizontal_span = ((grid_x >= x1 - band_x) & (grid_x <= x2 + band_x)).to(dtype)
            vertical = torch.maximum(
                torch.exp(-0.5 * ((grid_x - x1) / band_x).square()),
                torch.exp(-0.5 * ((grid_x - x2) / band_x).square()),
            ) * vertical_span
            horizontal = torch.maximum(
                torch.exp(-0.5 * ((grid_y - y1) / band_y).square()),
                torch.exp(-0.5 * ((grid_y - y2) / band_y).square()),
            ) * horizontal_span
            boundary_maps[batch_index, 0] = torch.maximum(
                boundary_maps[batch_index, 0], torch.maximum(vertical, horizontal)
            )

    return center_maps, boundary_maps


def _balanced_focal_map_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    probability = logits.sigmoid()
    positive = target * F.softplus(-logits) * (1.0 - probability).pow(gamma)
    negative = (1.0 - target) * F.softplus(logits) * probability.pow(gamma)
    positive_mass = target.sum().clamp_min(1.0)
    negative_mass = (1.0 - target).sum().clamp_min(1.0)
    return 0.5 * positive.sum() / positive_mass + 0.5 * negative.sum() / negative_mass


class _TaskStateMixin:
    _task_state: Optional[List[Dict[str, torch.Tensor]]]

    def _save_task_state(self, state: List[Dict[str, torch.Tensor]]) -> None:
        self._task_state = state if self.training else None

    def _take_task_state(self) -> Optional[List[Dict[str, torch.Tensor]]]:
        state = self._task_state
        self._task_state = None
        return state

    def task_depth_outputs(self) -> Optional[List[Dict[str, torch.Tensor]]]:
        """Expose cached tensors so DDP can discover every auxiliary graph."""
        return self._task_state


class GTDMoE(_TaskStateMixin, nn.Module):
    """Geometry and task guided depth mixture of experts before P4 RADF."""

    def __init__(
        self,
        inc: Sequence[int],
        ouc: int,
        hidden_channels: int = 96,
        num_experts: int = 3,
        top_k: int = 2,
        rel_channels: int = 32,
        max_gain: float = 0.5,
        routing_mode: str = "geometry_topk",
        expert_mode: str = "all",
        enable_depth_residual: bool = True,
    ):
        super().__init__()
        if len(inc) < 2:
            raise ValueError("GTDMoE expects RGB-P4 and Depth-P4")
        if num_experts != 3:
            raise ValueError("GTDMoE currently defines exactly three experts")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        routing_mode = str(routing_mode).lower()
        if routing_mode not in {"geometry_topk", "uniform"}:
            raise ValueError(
                "routing_mode must be 'geometry_topk' or 'uniform', "
                f"got {routing_mode!r}"
            )
        expert_mode = str(expert_mode).lower()
        if expert_mode not in {"all", "local", "dilated", "context"}:
            raise ValueError(
                "expert_mode must be one of 'all', 'local', 'dilated', or "
                f"'context', got {expert_mode!r}"
            )
        rgb_channels, depth_channels = int(inc[0]), int(inc[1])
        hidden = int(hidden_channels)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routing_mode = routing_mode
        self.expert_mode = expert_mode
        self.enable_depth_residual = bool(enable_depth_residual)
        self.rgb_proj = nn.Conv2d(rgb_channels, hidden, kernel_size=1, bias=False)
        self.depth_proj = nn.Conv2d(depth_channels, hidden, kernel_size=1, bias=False)
        self.rgb_rel = nn.Conv2d(rgb_channels, 16, kernel_size=1, bias=False)
        self.depth_rel = nn.Conv2d(depth_channels, 16, kernel_size=1, bias=False)
        self.router = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1, bias=False),
            _make_group_norm(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, num_experts, kernel_size=1),
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
                    _make_group_norm(hidden),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden, hidden, 1, bias=False),
                ),
                nn.Sequential(
                    nn.Conv2d(
                        hidden,
                        hidden,
                        3,
                        padding=2,
                        dilation=2,
                        groups=hidden,
                        bias=False,
                    ),
                    _make_group_norm(hidden),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden, hidden, 1, bias=False),
                ),
                nn.Sequential(
                    nn.AvgPool2d(kernel_size=5, stride=1, padding=2),
                    nn.Conv2d(hidden, hidden, 1, bias=False),
                    _make_group_norm(hidden),
                    nn.SiLU(inplace=True),
                ),
            ]
        )
        self.task_head = nn.Conv2d(hidden, 2, kernel_size=1)
        self.depth_residual = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            _make_group_norm(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, depth_channels, kernel_size=1),
        )
        _init_task_head(self.task_head)
        _zero_last_conv(self.depth_residual)
        self.fusion = RADF(
            [rgb_channels, depth_channels], ouc, rel_channels=rel_channels, max_gain=max_gain
        )
        self._task_state = None

    def _mixture_weights(self, router_logits: torch.Tensor) -> torch.Tensor:
        if self.expert_mode != "all":
            expert_index = {"local": 0, "dilated": 1, "context": 2}[
                self.expert_mode
            ]
            weights = torch.zeros_like(router_logits)
            weights[:, expert_index] = 1.0
            return weights
        if self.routing_mode == "uniform":
            return torch.full_like(router_logits, 1.0 / self.num_experts)

        top_values, top_indices = router_logits.topk(self.top_k, dim=1)
        top_weights = top_values.softmax(dim=1)
        return torch.zeros_like(router_logits).scatter(1, top_indices, top_weights)

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        if not isinstance(x, (list, tuple)) or len(x) < 2:
            raise ValueError(
                "GTDMoE expects [RGB-P4, Depth-P4, optional raw depth]"
            )
        rgb, depth = x[0], x[1]
        raw_depth = x[2] if len(x) > 2 else None
        size = rgb.shape[-2:]
        if depth.shape[-2:] != size:
            depth = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
        prior = _prepare_depth_prior(depth, raw_depth, size)
        edge, variance = _depth_geometry(prior)
        consistency = 1.0 - _normalise01(
            (self.rgb_rel(rgb) - self.depth_rel(depth)).abs().mean(dim=1, keepdim=True)
        )
        router_logits = self.router(torch.cat([prior, edge, variance, consistency], dim=1))
        router_probabilities = router_logits.softmax(dim=1)
        mixture_weights = self._mixture_weights(router_logits)

        shared_feature = self.rgb_proj(rgb) + self.depth_proj(depth)
        expert_outputs = torch.stack(
            [expert(shared_feature) for expert in self.experts], dim=1
        )
        mixture = (expert_outputs * mixture_weights.unsqueeze(2)).sum(dim=1)
        center_logits, boundary_logits = self.task_head(mixture).chunk(2, dim=1)
        adapted_depth = (
            depth + self.depth_residual(mixture)
            if self.enable_depth_residual
            else depth
        )
        self._save_task_state(
            [
                {
                    "center": center_logits,
                    "boundary": boundary_logits,
                    "router_probabilities": router_probabilities,
                    "mixture_weights": mixture_weights,
                }
            ]
        )
        return self.fusion([rgb, adapted_depth, raw_depth])

    def task_depth_losses(
        self, targets: Sequence[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        state = self._take_task_state()
        if not state:
            return {}
        prediction = state[0]
        center_target, boundary_target = _build_box_task_targets(
            targets,
            prediction["center"].shape[-2:],
            prediction["center"].device,
            prediction["center"].dtype,
        )
        importance = prediction["router_probabilities"].mean(dim=(0, 2, 3))
        balance = self.num_experts * importance.square().sum() - 1.0
        return {
            "loss_tada_center": _balanced_focal_map_loss(
                prediction["center"], center_target
            ),
            "loss_tada_boundary": _balanced_focal_map_loss(
                prediction["boundary"], boundary_target
            ),
            "loss_tada_balance": balance.clamp_min(0.0),
        }


__all__ = ['GTDMoE']
