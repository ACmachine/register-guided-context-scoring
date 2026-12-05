"""
Training script for Register-Guided Context Scoring on LLaVA-OneVision-1.5.

Only the register-guided scorer (registers, K/Q projections and the gating MLP) is
trained; the vision encoder, merger and language model stay frozen. The constraint
loss weight is annealed linearly from reg_weight_start to reg_weight_end.

Usage:
    bash scripts/train_8b.sh
"""

import os
import torch
from peft import LoraConfig, get_peft_model
import ast
from transformers import AutoProcessor, BitsAndBytesConfig, HfArgumentParser
from llavaonevision1_5.modeling_llavaonevision1_5 import LLaVAOneVision1_5_ForConditionalGeneration
from src.trainer import QwenSFTTrainer
from src.dataset import make_supervised_data_module
from src.params import DataArguments, ModelArguments, TrainingArguments
from src.train.train_utils import get_peft_state_maybe_zero_3, get_peft_state_non_lora_maybe_zero_3, safe_save_model_for_hf_trainer
import pathlib

# ========== Register-Guided Context Scoring Components ==========
from compression_method.model import (
    llavaov15_vision_tower_forward_register_guided,
    llavaov15_vlmodel_forward_register_guided,
    llavaov15_generation_forward_register_guided,
)
from compression_method.scorer import RegisterGuidedScorer

import types
import random
import numpy as np
from dataclasses import dataclass, field

local_rank = None


# ========== Extended Training Arguments ==========
@dataclass
class TrainingArgumentsRegisterGuided(TrainingArguments):
    """Training arguments with register and gating parameters."""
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
    register_lr_multiplier: float = field(
        default=1.0,
        metadata={"help": "LR multiplier for register and lambda parameters"}
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ScheduledWeightTrainer(QwenSFTTrainer):
    """Trainer with curriculum annealing for regularization weight and separate LR for register/lambda."""

    def __init__(self, *args, reg_weight_start=0.1, reg_weight_end=3.0, register_lr_multiplier=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_weight_start = reg_weight_start
        self.reg_weight_end = reg_weight_end
        self.register_lr_multiplier = register_lr_multiplier

    def create_optimizer(self):
        """Create optimizer with separate LR for register and lambda params."""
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
        with curriculum annealing.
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

        if self.state.global_step > 0 and self.state.global_step % self.args.logging_steps == 0:
            if self.is_world_process_zero():
                print(f"\n[Step {self.state.global_step}] Set regularization_weight to: {current_weight:.4f}")

        result = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

        return result


def rank0_print(*args):
    if local_rank == 0 or local_rank == '0' or local_rank is None:
        print(*args)


def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=[], verbose=True):
    linear_cls = torch.nn.modules.Linear
    embedding_cls = torch.nn.modules.Embedding
    lora_module_names = []

    for name, module in model.named_modules():
        if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
            continue
        if isinstance(module, (linear_cls, embedding_cls)):
            lora_module_names.append(name)

    if num_lora_modules > 0:
        lora_module_names = lora_module_names[-num_lora_modules:]
    if verbose:
        rank0_print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
    return lora_module_names


def set_requires_grad(parameters, requires_grad):
    for p in parameters:
        p.requires_grad = requires_grad


def configure_vision_tower(model, training_args, compute_dtype, device):
    # NOTE: For LLaVA-OV-1.5, visual tower is at model.model.visual (not model.visual)
    vision_tower = model.model.visual
    vision_tower.to(dtype=compute_dtype, device=device)

    vision_model_params = model.model.visual.parameters()
    set_requires_grad(vision_model_params, not training_args.freeze_vision_tower)

    # Handle merger specifically
    merger_params = model.model.visual.merger.parameters()
    set_requires_grad(merger_params, not training_args.freeze_merger)

    # Register-guided scorer
    scorer_params = model.model.visual.importance_scorer.parameters()
    set_requires_grad(scorer_params, not training_args.freeze_scorer)

    if not training_args.freeze_vision_tower:
        rank0_print("Vision tower parameters are set to trainable")
    else:
        rank0_print("Vision tower parameters are frozen")

    if not training_args.freeze_merger:
        rank0_print("Merger parameters are set to trainable")
    else:
        rank0_print("Merger parameters are frozen")

    if not training_args.freeze_scorer:
        rank0_print("Scorer parameters are set to trainable")
    else:
        rank0_print("Scorer parameters are frozen")


def configure_llm(model, training_args):
    lm_head = model.lm_head.parameters()
    set_requires_grad(lm_head, not training_args.freeze_llm)

    llm_params = model.model.parameters()
    set_requires_grad(llm_params, not training_args.freeze_llm)

    if not training_args.freeze_llm:
        rank0_print("LLM parameters are set to trainable")
    else:
        rank0_print("LLM parameters are frozen")


def train():
    global local_rank

    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArgumentsRegisterGuided))

    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    print('seed:', training_args.seed)
    print('data_seed:', training_args.data_seed)
    set_seed(training_args.seed)

    if training_args.lora_enable and not training_args.freeze_llm:
        raise ValueError("If `lora_enable` is True, `freeze_llm` must also be True.")

    if not training_args.lora_enable:
        assert not training_args.vision_lora, \
            "Error: training_args.lora_enable is not enabled, but training_args.vision_lora is enabled."

    if training_args.vision_lora and not training_args.freeze_vision_tower:
        raise ValueError("If `vision_lora` is True, `freeze_vision_tower` must also be True.")

    else:
        if training_args.lora_namespan_exclude is not None:
            training_args.lora_namespan_exclude = ast.literal_eval(training_args.lora_namespan_exclude)
        else:
            training_args.lora_namespan_exclude = []

        if not training_args.vision_lora:
            training_args.lora_namespan_exclude += ["visual"]

    local_rank = training_args.local_rank
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        bnb_model_from_pretrained_args.update(dict(
            device_map={"": training_args.device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_skip_modules=["visual", "lm_head"],
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type,
            )
        ))

    rank0_print(f"Loading model from: {model_args.model_id}")
    rank0_print(f"Compute dtype: {compute_dtype}")
    rank0_print(f"BnB args: {bnb_model_from_pretrained_args}")

    try:
        rank0_print("Loading LLaVAOneVision-1.5 model...")
        model = LLaVAOneVision1_5_ForConditionalGeneration.from_pretrained(
            model_args.model_id,
            torch_dtype=compute_dtype,
            attn_implementation="flash_attention_2" if not training_args.disable_flash_attn2 else "sdpa",
            **bnb_model_from_pretrained_args
        )

        # ========== Setup Register-Guided Context Scoring ==========
        rank0_print("Setting up Register-Guided Context Scoring...")

        # Replace forward methods
        model.forward = types.MethodType(llavaov15_generation_forward_register_guided, model)
        model.model.forward = types.MethodType(llavaov15_vlmodel_forward_register_guided, model.model)
        model.model.visual.forward = types.MethodType(llavaov15_vision_tower_forward_register_guided, model.model.visual)

        # LLaVA-OV-1.5-8B: text_hidden_size=4096
        model.model.visual.importance_scorer = RegisterGuidedScorer(
            in_features=4096,
            hidden_dim=2048,
            num_registers=training_args.num_registers,
            lambda_hidden_dim=training_args.lambda_hidden_dim,
            register_init_scale=training_args.register_init_scale,
            lambda_init_scale=training_args.lambda_init_scale,
            softmax_temperature=training_args.softmax_temperature
        )
        model.model.visual.budgets = training_args.budgets

        # Persist scorer hyperparameters so the inference model rebuilds the same scorer.
        model.model.visual.config.num_registers = training_args.num_registers
        model.model.visual.config.lambda_hidden_dim = training_args.lambda_hidden_dim
        model.model.visual.config.softmax_temperature = training_args.softmax_temperature

        rank0_print(f"Register-Guided Context Scoring Configuration:")
        rank0_print(f"  - num_registers: {training_args.num_registers}")
        rank0_print(f"  - register_init_scale: {training_args.register_init_scale}")
        rank0_print(f"  - lambda_hidden_dim: {training_args.lambda_hidden_dim}")
        rank0_print(f"  - lambda_init_scale: {training_args.lambda_init_scale}")
        rank0_print(f"  - softmax_temperature: {training_args.softmax_temperature}")
        rank0_print(f"  - budgets: {training_args.budgets}")
        rank0_print(f"  - reg_weight_start: {training_args.reg_weight_start}")
        rank0_print(f"  - reg_weight_end: {training_args.reg_weight_end}")

    except Exception as e:
        rank0_print(f"ERROR loading model: {e}")
        raise

    rank0_print(f"Model loaded successfully: {type(model)}")

    # Quick parameter count to verify model
    try:
        quick_param_count = sum(1 for _ in model.named_parameters())
        rank0_print(f"Model has {quick_param_count} named parameters")
    except Exception as e:
        rank0_print(f"Warning: Could not count named parameters: {e}")

    # Check model components
    if hasattr(model, 'visual') or hasattr(model, 'model'):
        rank0_print("Model has visual component")
    if hasattr(model, 'model'):
        rank0_print("Model has language model component")
    if hasattr(model, 'lm_head'):
        rank0_print("Model has lm_head component")

    model.config.use_cache = False
    model_to_configure = model

    rank0_print("Configuring model parameters...")
    rank0_print(f"freeze_llm: {training_args.freeze_llm}")
    rank0_print(f"freeze_vision_tower: {training_args.freeze_vision_tower}")
    rank0_print(f"freeze_merger: {training_args.freeze_merger}")
    rank0_print(f"freeze_scorer: {training_args.freeze_scorer}")

    configure_llm(model_to_configure, training_args)
    configure_vision_tower(model_to_configure, training_args, compute_dtype, training_args.device)

    if training_args.bits in [4, 8]:
        model.config.torch_dtype = (torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing, gradient_checkpointing_kwargs={"use_reentrant": False})

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}

    if training_args.lora_enable:
        lora_namespan_exclude = training_args.lora_namespan_exclude
        peft_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_target_linear_names(model, lora_namespan_exclude=lora_namespan_exclude, num_lora_modules=training_args.num_lora_modules),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA to the model...")
        model = get_peft_model(model, peft_config)

        if not training_args.freeze_vision_tower:
            for name, param in model.named_parameters():
                if "visual" in name:
                    param.requires_grad = True

        if not training_args.freeze_merger:
            for name, param in model.named_parameters():
                if "merger" in name:
                    param.requires_grad = True

    processor = AutoProcessor.from_pretrained(model_args.model_id)

    # ========== Print Trainable Parameters ==========
    trainable_params = 0
    total_params = 0
    trainable_param_names = []

    rank0_print("Checking model parameters...")
    param_iter_test = list(model.named_parameters())
    rank0_print(f"Parameters iterator length: {len(param_iter_test)}")

    if len(param_iter_test) > 0:
        for name, param in param_iter_test:
            if param is not None and hasattr(param, 'numel'):
                param_size = param.numel()
                total_params += param_size
                if param.requires_grad:
                    trainable_params += param_size
                    trainable_param_names.append(name)

    rank0_print(f"Trainable parameters: {trainable_params:,}")
    rank0_print(f"Total parameters: {total_params:,}")

    if total_params > 0:
        trainable_percentage = 100 * trainable_params / total_params
        rank0_print(f"Trainable percentage: {trainable_percentage:.2f}%")

    if len(trainable_param_names) > 0:
        rank0_print(f"Trainable params: {trainable_param_names}")

    # Scorer parameter breakdown
    try:
        scorer_module = model.model.visual.importance_scorer if hasattr(model, 'model') else None
        if scorer_module is None and hasattr(model, 'base_model'):
            scorer_module = model.base_model.model.model.visual.importance_scorer
        if scorer_module is not None:
            register_params = scorer_module.registers.numel()
            lambda_params = sum(p.numel() for p in scorer_module.lambda_predictor.parameters())
            kq_params = sum(p.numel() for p in scorer_module.k_proj.parameters()) + sum(p.numel() for p in scorer_module.q_proj.parameters())
            rank0_print(f"\nScorer parameter breakdown:")
            rank0_print(f"  Register parameters: {register_params:,}")
            rank0_print(f"  Lambda predictor parameters: {lambda_params:,}")
            rank0_print(f"  K/Q projection parameters: {kq_params:,}")
    except Exception as e:
        rank0_print(f"Warning: Could not print scorer parameter breakdown: {e}")

    if trainable_params == 0 and len(param_iter_test) > 0:
        rank0_print("WARNING: No trainable parameters found!")

    data_module = make_supervised_data_module(model_id=model_args.model_id,
                                              processor=processor,
                                              data_args=data_args)

    train_dataset = data_module['train_dataset']
    rank0_print(f"Training dataset size: {len(train_dataset)}")

    trainer = ScheduledWeightTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        reg_weight_start=training_args.reg_weight_start,
        reg_weight_end=training_args.reg_weight_end,
        register_lr_multiplier=training_args.register_lr_multiplier,
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )

        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters(), require_grad_only=True
        )

        if local_rank == 0 or local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            processor.save_pretrained(training_args.output_dir)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, "non_lora_state_dict.bin"))
    else:
        safe_save_model_for_hf_trainer(trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
