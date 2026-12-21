import torch
import torch.nn as nn
import torch.nn.functional as F


class RADF(nn.Module):
    """Reliability-gated depth residual fusion with an RGB-preserving start.

    The residual scale is initialized to zero, so the module initially returns
    the RGB feature exactly. This prevents pseudo-depth noise from perturbing a
    pretrained RGB representation before the reliability branch has learned.
    """

    def __init__(
        self,
        inc,
        ouc,
        rel_channels=32,
        max_gain=0.5,
        eps=1e-6,
        use_edge=True,
        use_stability=True,
        use_consistency=True,
        use_reliability=True,
        initial_gain=0.0,
    ):
        super().__init__()
        if len(inc) < 2:
            raise ValueError(f"RADF expects at least two input channels, got {len(inc)}")

        main_channels, depth_channels = int(inc[0]), int(inc[1])
        if int(ouc) != main_channels:
            raise ValueError(
                f"RADF preserves RGB channels, so ouc ({ouc}) must equal {main_channels}"
            )

        hidden = max(16, int(rel_channels))
        self.eps = float(eps)
        self.max_gain = float(max_gain)
        self.use_edge = bool(use_edge)
        self.use_stability = bool(use_stability)
        self.use_consistency = bool(use_consistency)
        self.use_reliability = bool(use_reliability)
        self.main_rel = nn.Conv2d(main_channels, hidden, kernel_size=1, bias=False)
        self.depth_rel = nn.Conv2d(depth_channels, hidden, kernel_size=1, bias=False)
        self.depth_residual = nn.Sequential(
            nn.Conv2d(depth_channels, main_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(main_channels),
            nn.SiLU(inplace=True),
        )
        self.reliability_head = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.residual_gain = nn.Parameter(torch.tensor([float(initial_gain)]))

        kernel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            dtype=torch.float32,
        ).unsqueeze(0)
        kernel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            dtype=torch.float32,
        ).unsqueeze(0)
        self.register_buffer("sobel_x", kernel_x, persistent=False)
        self.register_buffer("sobel_y", kernel_y, persistent=False)

    def _normalize01(self, x):
        flat = x.flatten(1)
        min_v = flat.min(dim=1).values.view(-1, 1, 1, 1)
        max_v = flat.max(dim=1).values.view(-1, 1, 1, 1)
        return (x - min_v) / (max_v - min_v + self.eps)

    def _depth_cues(self, depth_feature, raw_depth, size):
        prior = depth_feature.mean(dim=1, keepdim=True) if raw_depth is None else raw_depth
        if prior.ndim == 3:
            prior = prior.unsqueeze(1)
        prior = prior[:, :1]
        if prior.shape[-2:] != size:
            prior = F.interpolate(prior, size=size, mode="bilinear", align_corners=False)
        prior = self._normalize01(prior.detach())

        sobel_x = self.sobel_x.to(device=prior.device, dtype=prior.dtype)
        sobel_y = self.sobel_y.to(device=prior.device, dtype=prior.dtype)
        grad_x = F.conv2d(prior, sobel_x, padding=1)
        grad_y = F.conv2d(prior, sobel_y, padding=1)
        edge = self._normalize01(torch.sqrt(grad_x.square() + grad_y.square() + self.eps))
        mean = F.avg_pool2d(prior, kernel_size=3, stride=1, padding=1)
        mean_sq = F.avg_pool2d(prior.square(), kernel_size=3, stride=1, padding=1)
        variance = (mean_sq - mean.square()).clamp_min_(0.0)
        inv_variance = 1.0 - self._normalize01(variance)
        return edge, inv_variance

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) < 2:
            raise ValueError("RADF expects [main_feature, depth_feature, optional_raw_depth]")

        main_feature, depth_feature = x[0], x[1]
        raw_depth = x[2] if len(x) > 2 else None
        size = main_feature.shape[-2:]
        if depth_feature.shape[-2:] != size:
            depth_feature = F.interpolate(depth_feature, size=size, mode="bilinear", align_corners=False)

        edge, inv_variance = self._depth_cues(depth_feature, raw_depth, size)
        main_rel = self.main_rel(main_feature)
        depth_rel = self.depth_rel(depth_feature)
        consistency = 1.0 - self._normalize01((main_rel - depth_rel).abs().mean(dim=1, keepdim=True))
        if not self.use_edge:
            edge = torch.zeros_like(edge)
        if not self.use_stability:
            inv_variance = torch.zeros_like(inv_variance)
        if not self.use_consistency:
            consistency = torch.zeros_like(consistency)

        if self.use_reliability:
            reliability = self.reliability_head(
                torch.cat([edge, inv_variance, consistency], dim=1)
            )
        else:
            reliability = torch.ones_like(edge)

        residual = self.depth_residual(depth_feature)
        gain = self.max_gain * torch.tanh(self.residual_gain)
        return main_feature + gain * reliability * residual
