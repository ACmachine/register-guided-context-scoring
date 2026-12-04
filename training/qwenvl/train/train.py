"""
Training script for Register-Guided Context Scoring on Qwen2.5-VL

This script trains the register-guided scorer with register tokens and token-wise adaptive lambda.
Only the RegisterGuidedScorer module is trained (including registers and lambda predictor).

Key features:
1. RegisterGuidedScorer with learnable registers and adaptive lambda
2. Token-wise λ prediction via lightweight MLP
3. Curriculum annealing for regularization weight
4. Multiplicative modulation: Mean(I) × (1 + Σ λ[i,m] · softmax(attn_to_reg)[m])

Usage:
    bash scripts/train_7b.sh

"""

import os
import logging
import pathlib
import torch
import transformers
import json
from typing import Dict
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import qwenvl.train.trainer
from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

from qwenvl.data.data_qwen import make_supervised_data_module
from qwenvl.data.data_qwen_packed import make_supervised_data_module_packed
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2RMSNorm, Qwen2_5_VLVisionFlashAttention2, Qwen2_5_VLVisionBlock
import torch.nn as nn

# ========== Import Register-Guided Context Scoring Components ==========
from compression_method.scorer import RegisterGuidedScorer
from compression_method.model import (
   qwen25vl_vision_tower_forward_register_guided,
   qwen25vl_generation_forward_register_guided
)
import types
import hashlib
import random
import numpy as np
from dataclasses import dataclass, field

local_rank = None


# ========== Extended Arguments for Registers + Adaptive Lambda ==========
@dataclass
class ModelArgumentsRegisterGuided(ModelArguments):
    """Extended model arguments with register and adaptive lambda parameters."""
    num_registers: int = field(
        default=4,
        metadata={"help": "Number of learnable register tokens"}
    )
    register_init_scale: float = field(
        default=0.5,
        metadata={"help": "Initialization scale for register tokens"}
    )
    lambda_hidden_dim: int = field(
        default=256,
        metadata={"help": "Hidden dimension for lambda predictor MLP"}
    )
    lambda_init_scale: float = field(
        default=0.01,
        metadata={"help": "Initialization scale for lambda predictor weights"}
    )
    softmax_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for softmax weighting of registers"}
    )
    diversity_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for lambda diversity loss (0 = disabled)"}
    )
    register_lr_multiplier: float = field(
        default=1.0,
        metadata={"help": "LR multiplier for register and lambda parameters"}
    )
    score_aware_modulation: bool = field(
        default=False,
        metadata={"help": "Scale modulation by detached normalized mean_I importance"}
    )
    margin_gating: bool = field(
        default=False,
        metadata={"help": "Apply symmetric z-score margin gate on modulation"}
    )
    margin_sigma: float = field(
        default=2.0,
        metadata={"help": "Sigma threshold for margin gate saturation"}
    )
    freeze_registers: bool = field(
        default=False,
        metadata={"help": "Freeze the register embeddings while training the projections and gating MLP"}
    )


class ScheduledWeightTrainer(Trainer):
    """Trainer with curriculum annealing for regularization weight and separate LR for register/lambda."""

    def __init__(self, *args, reg_weight_start=0.1, reg_weight_end=3.0, register_lr_multiplier=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_weight_start = reg_weight_start
        self.reg_weight_end = reg_weight_end
        self.register_lr_multiplier = register_lr_multiplier

    def create_optimizer(self):
        model = self.model
        actual_model = model.module if hasattr(model, 'module') else model

        base_lr = self.args.learning_rate
        high_lr = base_lr * self.register_lr_multiplier

        high_lr_params = []
        base_lr_params = []
        high_lr_names = []

        for name, param in actual_model.named_parameters():
            if not param.requires_grad:
                continue
            if 'registers' in name or 'lambda_predictor' in name:
                high_lr_params.append(param)
                high_lr_names.append(name)
            else:
                base_lr_params.append(param)

        optimizer_grouped_parameters = [
            {"params": base_lr_params, "lr": base_lr},
            {"params": high_lr_params, "lr": high_lr},
        ]

        if self.is_world_process_zero():
            print(f"\n[Optimizer] base_lr={base_lr}, register/lambda_lr={high_lr} ({self.register_lr_multiplier}x)")
            print(f"[Optimizer] high_lr params: {high_lr_names}")

        from torch.optim import AdamW
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
            weight_decay=self.args.weight_decay,
        )
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Overrides compute_loss to dynamically calculate regularization_weight
        and log lambda statistics.
        """
        total_steps = self.state.max_steps
        current_step = self.state.global_step

        if total_steps > 0:
            progress = min(current_step / total_steps, 1.0)
            current_weight = self.reg_weight_start + (self.reg_weight_end - self.reg_weight_start) * progress
        else:
            current_weight = self.reg_weight_start

        actual_model = model.module if hasattr(model, 'module') else model
        actual_model.regularization_weight = current_weight

        # Log regularization weight and lambda statistics
        if self.state.global_step > 0 and self.state.global_step % self.args.logging_steps == 0:
            if self.is_world_process_zero():
                # Get lambda statistics from the last forward pass
                try:
                    # We can't easily get stats here without a forward pass
                    # Just log the regularization weight
                    print(f"\n[Step {self.state.global_step}] reg_weight: {current_weight:.4f}")
                except Exception as e:
                    print(f"\n[Step {self.state.global_step}] reg_weight: {current_weight:.4f}")

        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def set_model(model_args, model):
    """Configure which parameters to train."""
    # Freeze Vision Tower
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    # Freeze MLP/Merger
    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    # Freeze LLM
    if model_args.tune_mm_llm:
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        for n, p in model.lm_head.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        for n, p in model.lm_head.named_parameters():
            p.requires_grad = False

    # ========== Train Register-Guided Context Scoring ==========
    scorer = model.visual.importance_scorer
    if model_args.tune_compressor:
        for n, p in scorer.named_parameters():
            p.requires_grad = True
    else:
        for n, p in scorer.named_parameters():
            p.requires_grad = False

    if model_args.freeze_registers:
        if not model_args.tune_compressor:
            raise ValueError("--freeze_registers requires --tune_compressor True")
        scorer.registers.requires_grad_(False)

    total = sum(p.numel() for p in scorer.parameters())
    trainable = sum(p.numel() for p in scorer.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "registers": scorer.registers.numel()}


def _tensor_sha256(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArgumentsRegisterGuided, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    print('seed:', training_args.seed)
    print('data_seed:', training_args.data_seed)
    set_seed(training_args.seed)

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
        ).image_processor

        data_args.model_type = "qwen2.5vl"
    else:
        raise ValueError("Model not currently supported")

    # ========== Setup Register-Guided Context Scoring ==========
    model.visual.budgets = model_args.budget

    # Replace forward with adaptive registers version
    model.visual.forward = types.MethodType(qwen25vl_vision_tower_forward_register_guided, model.visual)

    # Create RegisterGuidedScorer
    if "3b" in model_args.model_name_or_path.lower():
        rank0_print("Setting up Register-Guided Context Scoring for 3B model")
        model.visual.importance_scorer = RegisterGuidedScorer(
            in_features=2048,
            hidden_dim=1024,
            num_registers=model_args.num_registers,
            lambda_hidden_dim=model_args.lambda_hidden_dim,
            register_init_scale=model_args.register_init_scale,
            lambda_init_scale=model_args.lambda_init_scale,
            softmax_temperature=model_args.softmax_temperature,
            score_aware_modulation=model_args.score_aware_modulation,
            margin_gating=model_args.margin_gating,
            margin_sigma=model_args.margin_sigma
        )
    elif "7b" in model_args.model_name_or_path.lower():
        rank0_print("Setting up Register-Guided Context Scoring for 7B model")
        model.visual.importance_scorer = RegisterGuidedScorer(
            in_features=3584,
            hidden_dim=1792,
            num_registers=model_args.num_registers,
            lambda_hidden_dim=model_args.lambda_hidden_dim,
            register_init_scale=model_args.register_init_scale,
            lambda_init_scale=model_args.lambda_init_scale,
            softmax_temperature=model_args.softmax_temperature,
            score_aware_modulation=model_args.score_aware_modulation,
            margin_gating=model_args.margin_gating,
            margin_sigma=model_args.margin_sigma
        )
    else:
        raise ValueError("Model size not currently supported (use 3b or 7b)")

    model.forward = types.MethodType(qwen25vl_generation_forward_register_guided, model)

    model.diversity_weight = model_args.diversity_weight

    # Save the random register initialization for later comparison with the trained registers.
    register_initial = model.visual.importance_scorer.registers.detach().cpu().clone()
    register_initial_sha256 = _tensor_sha256(register_initial)
    register_initial_path = pathlib.Path(training_args.output_dir) / "register_initial.pt"
    if local_rank in (-1, 0):
        if register_initial_path.exists():
            saved = torch.load(register_initial_path, map_location="cpu", weights_only=True)
            if not torch.equal(saved, register_initial):
                raise RuntimeError("Existing register_initial.pt does not match this run's initialization.")
        else:
            torch.save(register_initial, register_initial_path)

    # Persist scorer hyperparameters into config so evaluation can reload them.
    vision_config = model.config.vision_config
    vision_config.num_registers = model_args.num_registers
    vision_config.register_init_scale = model_args.register_init_scale
    vision_config.lambda_hidden_dim = model_args.lambda_hidden_dim
    vision_config.lambda_init_scale = model_args.lambda_init_scale
    vision_config.softmax_temperature = model_args.softmax_temperature
    vision_config.modulation_scale = 1.0
    vision_config.score_aware_modulation = model_args.score_aware_modulation
    vision_config.margin_gating = model_args.margin_gating
    vision_config.margin_sigma = model_args.margin_sigma
    vision_config.scorer_train_budget = model_args.budget
    vision_config.scorer_init_seed = training_args.seed
    vision_config.freeze_registers = model_args.freeze_registers
    vision_config.register_initial_sha256 = register_initial_sha256
    vision_config.register_initial_file = register_initial_path.name

    rank0_print(f"Register-Guided Context Scoring Configuration:")
    rank0_print(f"  - num_registers: {model_args.num_registers}")
    rank0_print(f"  - register_init_scale: {model_args.register_init_scale}")
    rank0_print(f"  - lambda_hidden_dim: {model_args.lambda_hidden_dim}")
    rank0_print(f"  - lambda_init_scale: {model_args.lambda_init_scale}")
    rank0_print(f"  - softmax_temperature: {model_args.softmax_temperature}")
    rank0_print(f"  - diversity_weight: {model_args.diversity_weight}")
    rank0_print(f"  - register_lr_multiplier: {model_args.register_lr_multiplier}")
    rank0_print(f"  - score_aware_modulation: {model_args.score_aware_modulation}")
    rank0_print(f"  - margin_gating: {model_args.margin_gating}")
    rank0_print(f"  - margin_sigma: {model_args.margin_sigma}")
    rank0_print(f"  - freeze_registers: {model_args.freeze_registers}")
    rank0_print(f"  - budget: {model_args.budget}")

    if data_args.data_flatten:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    scorer_parameter_stats = set_model(model_args, model)

    # ========== Print Trainable Parameters ==========
    if local_rank == 0:
        print("=" * 80)
        print("Trainable parameters (Register-Guided Context Scoring):")
        trainable_param_names = []
        total_trainable = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable_param_names.append(name)
                total_trainable += param.numel()

        for name in trainable_param_names:
            print(f"  - {name}")
        print(f"\nTotal trainable parameters: {total_trainable:,}")
        print(
            f"Scorer parameters: total={scorer_parameter_stats['total']:,}, "
            f"trainable={scorer_parameter_stats['trainable']:,} "
            f"(registers={scorer_parameter_stats['registers']:,})"
        )

        # Print lambda predictor params
        lambda_params = sum(p.numel() for p in model.visual.importance_scorer.lambda_predictor.parameters())
        print(f"Lambda predictor parameters: {lambda_params:,}")
        print("=" * 80)

    if torch.distributed.get_rank() == 0:
        model.visual.print_trainable_parameters()
        model.model.print_trainable_parameters()

    if data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    trainer = ScheduledWeightTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        reg_weight_start=training_args.reg_weight_start,
        reg_weight_end=training_args.reg_weight_end,
        register_lr_multiplier=model_args.register_lr_multiplier,
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    data_args.image_processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)

    # Copy config files
    if local_rank == 0:
        source_dir = pathlib.Path(model_args.model_name_or_path)
        dest_dir = pathlib.Path(training_args.output_dir)

        for config_file in ["preprocessor_config.json", "chat_template.json"]:
            source_path = source_dir / config_file
            dest_path = dest_dir / config_file
            if source_path.exists():
                shutil.copy(source_path, dest_path)
                rank0_print(f"Copied {source_path} to {dest_path}")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
