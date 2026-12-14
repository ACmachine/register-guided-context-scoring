"""Connect the Qwen evaluation adapter to the comparison implementations."""

from importlib import import_module
import os
from pathlib import Path
from types import MethodType

from qwen25vl import Qwen2_5_VLForConditionalGeneration

from . import __path__ as compression_paths
from .model import Qwen2_5_VLForConditionalGeneration_RegisterGuided


MODEL_CLASSES = {
    "visionzip_official": ("visionzip_official", "Qwen2_5_VLForConditionalGeneration_VisionZip"),
    "selector": ("selector_model", "Qwen2_5_VLForConditionalGeneration_Selector"),
    "dynamic": ("dynamic_model", "Qwen2_5_VLForConditionalGeneration_Dynamic"),
}

VISION_METHODS = {
    "visionzip": ("visionzip", "visionzip"),
    "prumerge+": ("prumerge", "prumerge_plus"),
    "divprune": ("divprune", "divprune"),
    "apet": ("apet", "apet"),
    "prunesid": ("prunesid", "prunesid"),
    "random": ("random_pruning", "random"),
    "gots": ("gots", "gots"),
    "zoo_prune": ("zoo_prune", "zoo_prune"),
}

FLASH_METHODS = {"fastv", "dart", "prumerge+", "visionzip", "visionzip_official"}


def _set_forward(module, forward):
    if hasattr(module, "_hf_hook"):
        # Keep Accelerate's device placement wrapper around the replacement.
        module._old_forward = MethodType(forward, module)
    else:
        module.forward = MethodType(forward, module)


def _load_module(name):
    external = os.environ.get("RGCS_BASELINE_SOURCE")
    if external:
        path = Path(external).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"RGCS_BASELINE_SOURCE is not a directory: {path}")
        if str(path) not in compression_paths:
            compression_paths.append(str(path))
    qualified_name = f"{__package__}.{name}"
    try:
        return import_module(qualified_name)
    except ModuleNotFoundError as error:
        if error.name == qualified_name:
            raise ValueError(f"Missing {name}.py. Set RGCS_BASELINE_SOURCE to the baseline source directory.") from error
        raise


def load_baseline(method, pretrained, model_kwargs, options):
    supported = MODEL_CLASSES.keys() | VISION_METHODS.keys() | {"fastv", "dart"}
    if method not in supported:
        choices = ", ".join(sorted(supported | {"register_guided", "full"}))
        raise ValueError(f"Unknown Qwen compression method {method!r}. Choose from {choices}.")

    budget = float(options.get("budgets", 1.0))
    if not 0 < budget <= 1:
        raise ValueError("The token retention budget must be in (0, 1].")
    if method in FLASH_METHODS:
        if model_kwargs.get("attn_implementation", "flash_attention_2") != "flash_attention_2":
            raise ValueError(f"{method} requires attn_implementation=flash_attention_2.")
        model_kwargs = {**model_kwargs, "attn_implementation": "flash_attention_2"}

    if method in MODEL_CLASSES:
        name, class_name = MODEL_CLASSES[method]
        module = _load_module(name)
        if method == "dynamic":
            # The historical Qwen port refers to these Transformers helpers without importing them.
            from transformers.cache_utils import DynamicCache
            from transformers.utils import logging

            module.DynamicCache = DynamicCache
            module.logger = logging.get_logger(module.__name__)
        model = getattr(module, class_name).from_pretrained(pretrained, **model_kwargs).eval()
        if method == "visionzip_official":
            model.budget = budget
        elif method == "selector":
            model.visual.budgets = budget
        else:
            model.model.budgets = budget
        return model

    if method in {"fastv", "dart"}:
        module = _load_module(method)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(pretrained, **model_kwargs).eval()
        target_layer = int(options.get("target_layer_idx", 2))
        if not 1 <= target_layer < len(model.model.layers):
            raise ValueError(f"target_layer_idx must be between 1 and {len(model.model.layers) - 1}.")
        _set_forward(model.model, getattr(module, f"qwen25vl_model_forward_{method}"))
        model.model.target_layer_idx = target_layer
        model.model.budgets = budget
        if method == "fastv":
            model.model.origin = options.get("origin", False)
        for layer in model.model.layers:
            attention = layer.self_attn
            _set_forward(attention, getattr(module, f"qwen25vl_flash_attention_forward_{method}"))
            if method == "fastv":
                attention.target_layer_idx = target_layer
            else:
                _set_forward(layer, module.qwen25vl_decoder_layer_forward_dart)
        return model

    name, suffix = VISION_METHODS[method]
    module = _load_module(name)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(pretrained, **model_kwargs).eval()
    visual = model.visual
    _set_forward(visual, getattr(module, f"qwen25vl_vision_tower_forward_{suffix}"))
    visual.budgets = budget
    if method in {"visionzip", "prumerge+"}:
        block_forward = getattr(module, f"qwen25vl_vision_block_forward_{suffix}")
        attention_forward = getattr(module, f"qwen25vl_vision_flash_attention2_forward_{suffix}")
        for block in visual.blocks:
            _set_forward(block, block_forward)
            _set_forward(block.attn, attention_forward)
        if method == "visionzip":
            visual.contextual_ratio = float(options.get("contextual_ratio", 0.05))

    forward = getattr(module, f"qwen25vl_generation_forward_{suffix}",
                      Qwen2_5_VLForConditionalGeneration_RegisterGuided.forward)
    _set_forward(model, forward)
    if method == "apet":
        stage2 = float(options.get("apet_stage2_ratio", 1 / 3))
        if not 0 < stage2 <= 1:
            raise ValueError("apet_stage2_ratio must be in (0, 1].")
        stage1 = float(options.get("apet_stage1_ratio", min(1.0, budget / stage2)))
        if not 0 < stage1 <= 1:
            raise ValueError("apet_stage1_ratio must be in (0, 1].")
        target_layer = int(options.get("apet_target_layer", 14))
        basis_count = int(options.get("apet_basis_token_num", 10))
        if not 1 <= target_layer <= len(model.model.layers) or basis_count < 1:
            raise ValueError("ApET requires a one-based decoder layer number and a positive basis size.")
        visual.apet_stage1_ratio = stage1
        visual.apet_basis_token_num = basis_count
        _set_forward(model.model, module.qwen25vl_model_forward_apet)
        model.model.apet_stage2_ratio = stage2
        model.model.apet_target_layer = target_layer
        model.model.apet_basis_token_num = basis_count
    return model
