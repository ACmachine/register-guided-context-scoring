# Adapted from LMMs-Eval (https://github.com/EvolvingLMMs-Lab/lmms-eval).
# Copyright (c) 2024 LMMs-Lab. Licensed under the Apache License, Version 2.0.
# Modified to add Register-Guided Context Scoring.

import base64
import re
from io import BytesIO
from typing import List, Optional, Tuple, Union

import decord
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, AutoConfig
from qwen25vl import Qwen2_5_VLForConditionalGeneration
from token_compression.model import Qwen2_5_VLForConditionalGeneration_RegisterGuided
from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.load_video import read_video_pyav_base64

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    eval_logger.warning("Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`")
import argparse
import os


@register_model("qwen2_5_vl_with_token_compression")
class Qwen2_5_VL_with_token_compression(lmms):
    """
    Qwen2.5_VL Model
    "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache=True,
        attn_implementation: Optional[str] = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        max_num_frames: int = 32,
        use_custom_video_loader: Optional[bool] = False,
        fps: Optional[float] = None,  # Only applicable if use_custom_video_loader is True
        max_image_size: Optional[int] = None,  # Only applicable if use_custom_video_loader is True
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        reasoning_prompt: Optional[str] = None,
        method: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        # assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        if kwargs != {}:
            defined_params = {
            "pretrained", "device", "batch_size", "attn_implementation",
            "use_flash_attention_2", "device_map", "max_pixels", "use_cache",
            "min_pixels", "max_num_frames", "method", "score_aware_modulation",
            "margin_gating", "margin_sigma", "modulation_scale"
            }

            extra_kwargs = {k: v for k, v in kwargs.items() if k not in defined_params}

            self.args = argparse.Namespace(**extra_kwargs)
        # Validate attention implementation
        valid_attn_implementations = [None, "flash_attention_2", "sdpa", "eager"]
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(f"attn_implementation must be one of {valid_attn_implementations}, got {attn_implementation}")

        self.use_custom_video_loader = use_custom_video_loader
        self.fps = fps
        # if self.fps and not self.use_custom_video_loader:
        #     raise ValueError("FPS is only applicable if use_custom_video_loader is True")
        self.max_image_size = max_image_size
        if self.max_image_size and not self.use_custom_video_loader:
            raise ValueError("max_image_size is only applicable if use_custom_video_loader is True")

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        # Prepare model loading arguments
        model_kwargs = {
            "torch_dtype": "auto",
            "device_map": self.device_map,
        }

        # Add attention implementation if specified
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self.method = method
        lambda_hidden_dim = kwargs.get("lambda_hidden_dim", None)
        num_registers = kwargs.get("num_registers", None)
        register_init_scale = kwargs.get("register_init_scale", None)
        softmax_temperature = kwargs.get("softmax_temperature", None)
        score_aware_modulation = kwargs.get("score_aware_modulation", None)
        margin_gating = kwargs.get("margin_gating", None)
        margin_sigma = kwargs.get("margin_sigma", None)
        modulation_scale = kwargs.get("modulation_scale", None)
        if isinstance(score_aware_modulation, str):
            score_aware_modulation = score_aware_modulation.lower() in ("true", "1", "yes")
        if isinstance(margin_gating, str):
            margin_gating = margin_gating.lower() in ("true", "1", "yes")
        if isinstance(margin_sigma, str):
            margin_sigma = float(margin_sigma)
        if isinstance(modulation_scale, str):
            modulation_scale = float(modulation_scale)

        def _apply_register_config(
            config,
            set_lambda: bool = False,
            set_score_aware: bool = False,
            set_margin: bool = False,
            set_mod_scale: bool = False,
        ):
            if hasattr(config, "vision_config"):
                vision_config = config.vision_config
            else:
                vision_config = config
            if num_registers is not None:
                vision_config.num_registers = num_registers
            if register_init_scale is not None:
                vision_config.register_init_scale = register_init_scale
            if softmax_temperature is not None:
                vision_config.softmax_temperature = softmax_temperature
            if set_lambda and lambda_hidden_dim is not None:
                vision_config.lambda_hidden_dim = lambda_hidden_dim
            if set_score_aware and score_aware_modulation is not None:
                vision_config.score_aware_modulation = score_aware_modulation
            if set_margin and margin_gating is not None:
                vision_config.margin_gating = margin_gating
            if set_margin and margin_sigma is not None:
                vision_config.margin_sigma = margin_sigma
            if set_mod_scale and modulation_scale is not None:
                vision_config.modulation_scale = modulation_scale
            return config
        if self.method == 'register_guided':
            print('using register_guided (Register-Guided Context Scoring)')
            if any(v is not None for v in (
                lambda_hidden_dim, num_registers, register_init_scale,
                softmax_temperature, score_aware_modulation, margin_gating, margin_sigma,
                modulation_scale
            )):
                config = AutoConfig.from_pretrained(pretrained)
                config = _apply_register_config(
                    config,
                    set_lambda=True,
                    set_score_aware=True,
                    set_margin=True,
                    set_mod_scale=True,
                )
                self._model = Qwen2_5_VLForConditionalGeneration_RegisterGuided.from_pretrained(
                    pretrained, config=config, **model_kwargs
                ).eval()
            else:
                self._model = Qwen2_5_VLForConditionalGeneration_RegisterGuided.from_pretrained(pretrained, **model_kwargs).eval()
            self._model.visual.budgets = float(kwargs['budgets'])

            adaptive_budget = kwargs.get("adaptive_budget", False)
            if isinstance(adaptive_budget, str):
                adaptive_budget = adaptive_budget.lower() in ("true", "1", "yes")
            if adaptive_budget:
                self._model.visual.adaptive_budget = True
                self._model.visual.min_budget = float(kwargs.get("min_budget", 0.05))
                self._model.visual.max_budget = float(kwargs.get("max_budget", 0.3))
                print(f'[Adaptive Budget] Score Entropy mode: min={self._model.visual.min_budget}, '
                      f'max={self._model.visual.max_budget}')
        elif self.method in (None, "full"):
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(pretrained, **model_kwargs).eval()
        else:
            from token_compression.baselines import load_baseline

            self._model = load_baseline(self.method, pretrained, model_kwargs, kwargs)

        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_num_frames = max_num_frames

        if reasoning_prompt:
            self.reasoning_prompt = reasoning_prompt.replace("\\n", "\n")
        else:
            self.reasoning_prompt = None
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.system_prompt = system_prompt
        self.interleave_visuals = interleave_visuals

        self._config = self.model.config
        self._max_length = kwargs.get("max_length", 2048)
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5_VL")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        # print(len(requests))
        cal_num = 0
        input_len = 0
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visual_list = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            gen_kwargs = all_gen_kwargs[0]

            # Set default until or update values from gen_kwargs if present
            until = gen_kwargs.get("until", [self.tokenizer.decode(self.eot_token_id)])

            if isinstance(until, str):
                until = [until]
            elif not isinstance(until, list):
                raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str, list], but got {type(until)}")

            # Avoid using '\n\n' as a stopper for Qwen2.5VL to prevent truncation, which can lead to incorrect results
            until = [item for item in until if item != "\n\n"]

            if isinstance(contexts, tuple):
                contexts = list(contexts)

            for i in range(len(contexts)):
                if "<image>" in contexts[i]:
                    contexts[i] = contexts[i].replace("<image>", "")

            batched_messages = []
            for i, context in enumerate(contexts):
                if "<image>" in context:
                    context = context.replace("<image>", "")

                message = [{"role": "system", "content": self.system_prompt}]
                if self.reasoning_prompt:
                    context = context.strip() + self.reasoning_prompt
                    contexts[i] = context

                processed_visuals = []
                for visual in visual_list[i]:
                    if isinstance(visual, str) and visual.endswith((".mp4", ".avi", ".mov")):  # Video file
                        vr = decord.VideoReader(visual)
                        first_frame = vr[0].asnumpy()
                        height, width = first_frame.shape[:2]
                        # max_pixels = height * width
                        processed_visuals.append({"type": "video", "video": visual, "max_pixels": self.max_pixels, "min_pixels": self.min_pixels})
                    elif isinstance(visual, Image.Image):  # Handle both single and multiple images
                        base64_image = visual.convert("RGB")
                        buffer = BytesIO()
                        base64_image.save(buffer, format="JPEG")
                        base64_bytes = base64.b64encode(buffer.getvalue())
                        base64_string = base64_bytes.decode("utf-8")
                        processed_visuals.append({"type": "image", "image": f"data:image/jpeg;base64,{base64_string}", "max_pixels": self.max_pixels, "min_pixels": self.min_pixels})

                if self.interleave_visuals is False:
                    message.append(
                        {
                            "role": "user",
                            "content": processed_visuals + [{"type": "text", "text": context}],
                        }
                    )
                else:  # currently support find <image x> in the context
                    image_placeholders = re.findall(r"<image \d+>", context)
                    content_parts = []
                    text_parts = re.split(r"<image \d+>", context)
                    if text_parts[0]:
                        content_parts.append({"type": "text", "text": text_parts[0]})

                    for i, placeholder in enumerate(image_placeholders):
                        img_idx = int(re.search(r"<image (\d+)>", placeholder).group(1)) - 1
                        image_idx = min(img_idx, len(processed_visuals) - 1) if processed_visuals else 0
                        if processed_visuals and image_idx < len(processed_visuals):
                            content_parts.append(processed_visuals[image_idx])
                        if i + 1 < len(text_parts) and text_parts[i + 1]:
                            content_parts.append({"type": "text", "text": text_parts[i + 1]})

                    message.append(
                        {
                            "role": "user",
                            "content": content_parts,
                        }
                    )

                batched_messages.append(message)

            texts = [self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batched_messages]
            image_inputs, video_inputs = process_vision_info(batched_messages)
            if video_inputs is not None:
                total_frames = video_inputs[0].shape[0]
                indices = np.linspace(0, total_frames - 1, self.max_num_frames, dtype=int)
                # Append the last frame index if not already included
                if total_frames - 1 not in indices:
                    indices = np.append(indices, total_frames - 1)
                video_inputs[0] = video_inputs[0][indices]
            inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")

            if self.device_map == "auto":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self.device)

            # Set default generation kwargs
            default_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,  # Set to 0 for greedy default
                "top_p": None,
                "num_beams": 1,
            }
            # Update with provided kwargs
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
            pad_token_id = self.tokenizer.pad_token_id

            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None



            # cont = self.model.generate(
            #     **inputs,
            #     eos_token_id=self.tokenizer.eos_token_id,
            #     pad_token_id=pad_token_id,
            #     do_sample=current_gen_kwargs["do_sample"],
            #     temperature=current_gen_kwargs["temperature"],
            #     top_p=current_gen_kwargs["top_p"],
            #     num_beams=current_gen_kwargs["num_beams"],
            #     max_new_tokens=current_gen_kwargs["max_new_tokens"],
            #     use_cache=self.use_cache,
            # )
            try:
                has_eval_time = os.environ['EVAL_TIME']
            except:
                has_eval_time = None
            if has_eval_time and os.environ['EVAL_TIME'].lower() == 'true':
                # current_gen_kwargs['max_new_tokens'] = 1
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                cont = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=current_gen_kwargs["do_sample"],
                    temperature=current_gen_kwargs["temperature"],
                    top_p=current_gen_kwargs["top_p"],
                    num_beams=current_gen_kwargs["num_beams"],
                    max_new_tokens=current_gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                )
                end.record()
                torch.cuda.synchronize()
                print(f"Generation latency time is: {start.elapsed_time(end)}")
                print("after generation memory:", (torch.cuda.max_memory_allocated(self.device)))
                torch.cuda.reset_peak_memory_stats(self.device)

            else:
                cont = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=current_gen_kwargs["do_sample"],
                    temperature=current_gen_kwargs["temperature"],
                    top_p=current_gen_kwargs["top_p"],
                    num_beams=current_gen_kwargs["num_beams"],
                    max_new_tokens=current_gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                )

            input_len += inputs.input_ids.shape[1]

            generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            for i, gen_ids in enumerate(generated_ids_trimmed):
                cal_num += len(gen_ids)
                # print(f"Sample {i}: Generated {len(gen_ids)} tokens")
            answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for i, ans in enumerate(answers):
                for term in until:
                    if len(term) > 0:
                        ans = ans.split(term)[0]
                answers[i] = ans

            # if task.lower().strip() != "mmvet" and task.lower().strip() != "llava_wilder_small" and task.lower().strip() != "mathvision_reason_test2mini":
            #     for i, ans in enumerate(answers):
            #         for term in until:
            #             if len(term) > 0:
            #                 ans = ans.split(term)[0]
            #         answers[i] = ans

            for ans, context in zip(answers, contexts):
                res.append(ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                pbar.update(1)
            # reorder this group of results back to original unsorted form
        res = re_ords.get_original(res)

        pbar.close()
        avg_input_token = input_len / len(requests)
        print(f"Generated Iutput Average {avg_input_token} tokens ===========")
        avg_output_token = cal_num / len(requests)
        print(f"Generated Output Average {avg_output_token} tokens")
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
