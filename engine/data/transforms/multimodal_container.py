"""   
Multimodal transform container for RGB + NPY samples.
"""
 
import random
from pathlib import Path
from typing import Any  

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torchvision
import torchvision.transforms.v2 as T   

from ._transforms import EmptyTransform
from .._misc import Image as TVImage   
from ...misc.modality_utils import normalize_tensor_minmax_per_sample
from ...core import GLOBAL_CONFIG, register
from ...logger_module import get_logger

logger = get_logger(__name__)
torchvision.disable_beta_transforms_warning()
  
_COLOR_ONLY_TRANSFORMS = {
    "RandomPhotometricDistort",   
    "ColorJitter",
    "RandomAutocontrast",
    "RandomEqualize",   
    "RandomPosterize",
    "RandomSolarize",     
    "RandomAdjustSharpness",    
    "RandomGrayscale",
    "Normalize", 
    "ConvertPILImage",
}   

_MOSAIC_NAMES = {"Mosaic", "MultimodalMosaic"}  
  

@register()
class NormalizeNPYMinMax(nn.Module):  
    def __init__(self, eps: float = 1e-6) -> None: 
        super().__init__()     
        self.eps = eps   
 
    def _normalize_sample(self, sample):     
        if not isinstance(sample, dict) or "npy" not in sample:
            return sample 
   
        npy = sample["npy"] 
        if not torch.is_tensor(npy):  
            return sample     

        sample = dict(sample)  
        sample["npy"] = normalize_tensor_minmax_per_sample(npy, eps=self.eps) 
        return sample
     
    def forward(self, *inputs: Any):
        if len(inputs) == 1:
            inputs = inputs[0]

        if isinstance(inputs, tuple) and len(inputs) == 3:
            sample, target, dataset = inputs
            return self._normalize_sample(sample), target, dataset
    
        if isinstance(inputs, tuple) and len(inputs) == 2:   
            sample, target = inputs
            return self._normalize_sample(sample), target 
    
        raise ValueError("NormalizeNPYMinMax expects (sample, target) or (sample, target, dataset)")  


class _NormalizeNPYBase(nn.Module):
    """Shared input/output handling for NPY-only normalization transforms."""

    def _normalize_tensor(self, npy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _normalize_sample(self, sample):
        if not isinstance(sample, dict) or "npy" not in sample:
            return sample

        npy = sample["npy"]
        if not torch.is_tensor(npy):
            return sample

        sample = dict(sample)
        sample["npy"] = self._normalize_tensor(npy)
        return sample

    def forward(self, *inputs: Any):
        if len(inputs) == 1:
            inputs = inputs[0]

        if isinstance(inputs, tuple) and len(inputs) == 3:
            sample, target, dataset = inputs
            return self._normalize_sample(sample), target, dataset

        if isinstance(inputs, tuple) and len(inputs) == 2:
            sample, target = inputs
            return self._normalize_sample(sample), target

        raise ValueError(
            f"{type(self).__name__} expects (sample, target) or (sample, target, dataset)"
        )


@register()
class NormalizeNPYRobust(_NormalizeNPYBase):
    """Percentile-clipped per-image normalization for noisy pseudo depth."""

    def __init__(self, lower: float = 0.02, upper: float = 0.98, eps: float = 1e-6) -> None:
        super().__init__()
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError("NormalizeNPYRobust requires 0 <= lower < upper <= 1")
        self.lower = float(lower)
        self.upper = float(upper)
        self.eps = float(eps)

    def _normalize_tensor(self, npy: torch.Tensor) -> torch.Tensor:
        dtype = npy.dtype if torch.is_floating_point(npy) else torch.float32
        depth = npy.to(dtype=torch.float32)
        finite = torch.isfinite(depth)
        values = depth[finite]
        if values.numel() == 0:
            return torch.zeros_like(depth, dtype=dtype)

        quantiles = torch.tensor([self.lower, self.upper], device=depth.device)
        low, high = torch.quantile(values, quantiles)
        scale = high - low
        if not torch.isfinite(scale) or scale <= self.eps:
            return torch.zeros_like(depth, dtype=dtype)

        depth = torch.where(finite, depth, low)
        depth = ((depth - low) / scale).clamp_(0.0, 1.0)
        return depth.to(dtype=dtype)


@register()
class NormalizeNPYRank(_NormalizeNPYBase):
    """Fast histogram-CDF approximation of per-image ordinal depth ranks."""

    def __init__(self, bins: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        if bins < 2:
            raise ValueError("NormalizeNPYRank requires bins >= 2")
        self.bins = int(bins)
        self.eps = float(eps)

    def _normalize_tensor(self, npy: torch.Tensor) -> torch.Tensor:
        dtype = npy.dtype if torch.is_floating_point(npy) else torch.float32
        depth = npy.to(dtype=torch.float32)
        finite = torch.isfinite(depth)
        values = depth[finite]
        if values.numel() == 0:
            return torch.zeros_like(depth, dtype=dtype)

        low, high = values.min(), values.max()
        scale = high - low
        if not torch.isfinite(scale) or scale <= self.eps:
            return torch.zeros_like(depth, dtype=dtype)

        depth = torch.where(finite, depth, low)
        normalized = ((depth - low) / scale).clamp_(0.0, 1.0)
        indices = torch.clamp((normalized * self.bins).long(), max=self.bins - 1)
        counts = torch.bincount(indices.reshape(-1), minlength=self.bins).to(depth.dtype)
        cdf_mid = counts.cumsum(dim=0) - 0.5 * counts
        ranked = cdf_mid[indices] / counts.sum().clamp_min(1.0)
        return ranked.to(dtype=dtype)


@register()
class PseudoDepthControl(_NormalizeNPYBase):
    """Replace or perturb pseudo depth for controlled modality experiments."""

    def __init__(
        self,
        mode: str,
        value: float = 0.5,
        offset: int = 1,
        noise_std: float = 0.10,
        blur_kernel: int = 9,
        shift_x: int = 0,
        shift_y: int = 0,
        quantization_levels: int = 16,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.mode = str(mode).lower()
        allowed = {
            "constant",
            "zero",
            "grayscale",
            "cyclic",
            "noise",
            "blur",
            "shift",
            "quantize",
        }
        if self.mode not in allowed:
            raise ValueError(f"Unsupported pseudo-depth control mode: {mode!r}")
        self.value = float(value)
        self.offset = int(offset)
        self.noise_std = float(noise_std)
        self.blur_kernel = int(blur_kernel)
        self.shift_x = int(shift_x)
        self.shift_y = int(shift_y)
        self.quantization_levels = int(quantization_levels)
        self.eps = float(eps)

    def _normalize_tensor(self, npy: torch.Tensor) -> torch.Tensor:
        flat = npy.float().flatten()
        finite = torch.isfinite(flat)
        if not finite.any():
            return torch.zeros_like(npy, dtype=torch.float32)
        values = flat[finite]
        low, high = values.min(), values.max()
        if high - low <= self.eps:
            return torch.zeros_like(npy, dtype=torch.float32)
        return ((npy.float() - low) / (high - low + self.eps)).clamp(0.0, 1.0)

    @staticmethod
    def _as_chw(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        return tensor[:1]

    def _cyclic_depth(self, target, dataset, size, device):
        image_id = int(torch.as_tensor(target["image_id"]).reshape(-1)[0])
        positions = getattr(dataset, "_pseudo_depth_id_to_index", None)
        if positions is None:
            positions = {int(value): index for index, value in enumerate(dataset.ids)}
            dataset._pseudo_depth_id_to_index = positions
        index = positions[image_id]
        other_id = dataset.ids[(index + self.offset) % len(dataset.ids)]
        path = Path(dataset._resolve_npy_path(other_id))
        raw = np.load(path, allow_pickle=False)
        if isinstance(raw, np.lib.npyio.NpzFile):
            try:
                key = "arr_0" if "arr_0" in raw.files else raw.files[0]
                array = raw[key]
            finally:
                raw.close()
        else:
            array = raw
        depth = torch.from_numpy(np.asarray(array).squeeze()).float()
        depth = self._as_chw(depth).unsqueeze(0)
        depth = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
        return self._normalize_tensor(depth.squeeze(0)).to(device=device)

    def _apply(self, sample, target, dataset):
        if not isinstance(sample, dict) or "npy" not in sample:
            return sample
        sample = dict(sample)
        depth = self._as_chw(torch.as_tensor(sample["npy"])).float()

        if self.mode == "zero":
            depth = torch.zeros_like(depth)
        elif self.mode == "constant":
            depth = torch.full_like(depth, self.value)
        elif self.mode == "grayscale":
            rgb = torch.as_tensor(sample["rgb"]).float()
            if rgb.ndim == 3 and rgb.shape[0] >= 3:
                depth = (
                    0.2989 * rgb[0:1]
                    + 0.5870 * rgb[1:2]
                    + 0.1140 * rgb[2:3]
                )
                depth = self._normalize_tensor(depth)
            else:
                raise ValueError("grayscale control expects CHW RGB tensor")
        elif self.mode == "cyclic":
            depth = self._cyclic_depth(
                target, dataset, depth.shape[-2:], depth.device
            )
        elif self.mode == "noise":
            depth = (depth + torch.randn_like(depth) * self.noise_std).clamp(0, 1)
        elif self.mode == "blur":
            kernel = max(1, self.blur_kernel | 1)
            depth = F.avg_pool2d(
                depth.unsqueeze(0), kernel, stride=1, padding=kernel // 2
            ).squeeze(0)
        elif self.mode == "shift":
            depth = torch.roll(
                depth, shifts=(self.shift_y, self.shift_x), dims=(-2, -1)
            )
        elif self.mode == "quantize":
            levels = max(2, self.quantization_levels)
            depth = torch.round(depth * (levels - 1)) / (levels - 1)

        sample["npy"] = depth.to(dtype=torch.float32)
        return sample

    def forward(self, *inputs: Any):
        if len(inputs) == 1:
            inputs = inputs[0]
        if isinstance(inputs, tuple) and len(inputs) == 3:
            sample, target, dataset = inputs
            return self._apply(sample, target, dataset), target, dataset
        if isinstance(inputs, tuple) and len(inputs) == 2:
            sample, target = inputs
            if self.mode == "cyclic":
                raise ValueError("cyclic control requires dataset context")
            return self._apply(sample, target, None), target
        raise ValueError("PseudoDepthControl expects two or three inputs")
   

@register()
class MultimodalCompose(T.Compose):   
    def __init__(self, ops, policy=None, mosaic_prob=-0.1) -> None:    
        transforms = []    
        if ops is not None:  
            for op in ops:    
                if isinstance(op, dict):
                    name = op.pop("type")
                    transform = getattr(GLOBAL_CONFIG[name]["_pymodule"], GLOBAL_CONFIG[name]["_name"])(**op)   
                    transforms.append(transform)    
                    op["type"] = name
                    logger.info("     ### Transform @{} ###    ".format(type(transform).__name__))
                elif isinstance(op, nn.Module):
                    transforms.append(op)
                else:
                    raise ValueError("Unsupported transform config in MultimodalCompose")
        else:
            transforms = [EmptyTransform()]     
    
        super().__init__(transforms=transforms)
    
        self.mosaic_prob = mosaic_prob    
        if policy is None:    
            policy = {"name": "default"}
        else:  
            if self.mosaic_prob > 0:
                logger.info("     ### Mosaic with Prob.@{} and ZoomOut/IoUCrop existed ### ".format(self.mosaic_prob))
            if "epoch" in policy:     
                logger.info("     ### ImgTransforms Epochs: {} ### ".format(policy["epoch"]))    
            if "ops" in policy:
                logger.info("     ### Policy_ops@{} ###".format(policy["ops"]))
        self.global_samples = 0
        self.policy = policy 

    def forward(self, *inputs: Any) -> Any: 
        return self.get_forward(self.policy["name"])(*inputs)    

    def get_forward(self, name):
        forwards = {  
            "default": self.default_forward,   
            "stop_epoch": self.stop_epoch_forward,
            "stop_sample": self.stop_sample_forward,    
        }
        return forwards[name]
 
    def default_forward(self, *inputs: Any) -> Any:
        sample, target, dataset = self._normalize_inputs(*inputs)  
        for transform in self.transforms:
            sample, target, dataset = self._apply_transform(transform, sample, target, dataset)    
        return sample, target, dataset    

    def stop_epoch_forward(self, *inputs: Any):
        sample, target, dataset = self._normalize_inputs(*inputs)    
        cur_epoch = dataset.epoch
        policy_ops = self.policy["ops"]
        policy_epoch = self.policy["epoch"]
     
        if isinstance(policy_epoch, list) and len(policy_epoch) == 3: 
            if policy_epoch[0] <= cur_epoch < policy_epoch[1]:     
                with_mosaic = random.random() <= self.mosaic_prob    
            else:
                with_mosaic = False

            for transform in self.transforms:   
                t_name = type(transform).__name__ 
                if t_name in policy_ops and cur_epoch < policy_epoch[0]: 
                    continue  
                if t_name in policy_ops and cur_epoch >= policy_epoch[-1]:
                    continue
                if t_name in _MOSAIC_NAMES and not with_mosaic:
                    continue     
                if t_name in {"RandomZoomOut", "RandomIoUCrop"} and with_mosaic:
                    continue
                sample, target, dataset = self._apply_transform(transform, sample, target, dataset)
        else:
            for transform in self.transforms:
                t_name = type(transform).__name__  
                if t_name in policy_ops and cur_epoch >= policy_epoch:     
                    continue
                sample, target, dataset = self._apply_transform(transform, sample, target, dataset)

        return sample, target, dataset
   
    def stop_sample_forward(self, *inputs: Any):  
        sample, target, dataset = self._normalize_inputs(*inputs)  
        policy_ops = self.policy["ops"]    
        policy_sample = self.policy["sample"]    

        for transform in self.transforms:
            if type(transform).__name__ in policy_ops and self.global_samples >= policy_sample:
                continue 
            sample, target, dataset = self._apply_transform(transform, sample, target, dataset)  
   
        self.global_samples += 1
        return sample, target, dataset    

    @staticmethod
    def _normalize_inputs(*inputs):
        sample = inputs if len(inputs) > 1 else inputs[0]
        if isinstance(sample, tuple) and len(sample) == 3:    
            return sample 
        raise ValueError("MultimodalCompose expects (sample, target, dataset)") 
 
    def _apply_transform(self, transform, sample, target, dataset): 
        if type(transform).__name__ in _COLOR_ONLY_TRANSFORMS:  
            rgb, target = self._apply_color_only(transform, sample["rgb"], target)   
            sample = dict(sample)
            sample["rgb"] = rgb    
            return sample, target, dataset
 
        sample = self._ensure_npy_image(sample)
        transformed = self._apply_spatial_transform(transform, sample, target, dataset)
        if not isinstance(transformed, tuple):   
            return transformed, target, dataset
   
        if len(transformed) == 3: 
            return transformed
        if len(transformed) == 2:  
            sample, target = transformed     
            return sample, target, dataset   

        sample = transformed[0]    
        return sample, target, dataset 

    @staticmethod 
    def _apply_color_only(transform, rgb, target):
        transformed = transform((rgb, target))     
        if not isinstance(transformed, tuple): 
            return transformed, target  

        if len(transformed) >= 2:
            return transformed[0], transformed[1]

        return transformed[0], target     

    @staticmethod   
    def _apply_spatial_transform(transform, sample, target, dataset): 
        # Most transforms in this repo accept (sample, target, dataset). 
        # RandomIoUCrop is strict and expects only (sample, target).
        try:    
            return transform((sample, target, dataset))  
        except TypeError:     
            if type(transform).__name__ != "RandomIoUCrop":   
                raise
            return transform((sample, target))
     
    @staticmethod
    def _ensure_npy_image(sample):
        if not isinstance(sample, dict) or "npy" not in sample:  
            return sample
     
        npy = sample["npy"] 
        if type(npy).__name__ == "Image":
            return sample

        if isinstance(npy, torch.Tensor):
            if npy.ndim == 2:
                npy = npy.unsqueeze(0)
            sample = dict(sample)
            sample["npy"] = TVImage(npy)
   
        return sample
