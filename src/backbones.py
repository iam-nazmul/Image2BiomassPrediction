"""Backbone registry (timm). Names verified with timm 1.0.22 list_pretrained()."""
from __future__ import annotations

import timm
import torch

BACKBONES = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",
    "dinov3_b": "vit_base_patch16_dinov3.lvd1689m",
    "clip_b": "vit_base_patch16_clip_224.openai",
    "siglip_b": "vit_base_patch16_siglip_224.webli",
    "eva02_b": "eva02_base_patch14_224.mim_in22k",
    "convnext_b": "convnext_base.fb_in22k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b3": "efficientnet_b3.ra2_in1k",
    # tiny, for tests only (random weights)
    "test_tiny": "resnet18",
}


def create_backbone(name: str, pretrained: bool = True, img_size: int | None = None,
                    weights_path: str | None = None) -> tuple[torch.nn.Module, dict]:
    """Returns (model with pooled-feature output, data config with mean/std/input_size).
    weights_path loads a local checkpoint (offline Kaggle inference)."""
    model_id = BACKBONES.get(name, name)
    kwargs = {"num_classes": 0}
    if img_size and model_id.startswith(("vit_", "eva02_")):
        kwargs.update(img_size=img_size, dynamic_img_size=True)
    model = timm.create_model(model_id, pretrained=pretrained and not weights_path, **kwargs)
    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=False)
    cfg = timm.data.resolve_data_config({}, model=model)
    if img_size:
        cfg["input_size"] = (3, img_size, img_size)
    return model, cfg


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
