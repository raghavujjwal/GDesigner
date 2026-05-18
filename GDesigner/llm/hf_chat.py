import asyncio
import os
from typing import List, Optional, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from GDesigner.llm.format import Message
from GDesigner.llm.llm import LLM
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.utils.globals import CompletionTokens, PromptTokens


_MODEL_CACHE = {}
_GENERATION_LOCK = asyncio.Lock()


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _torch_dtype():
    dtype = os.getenv("GDESIGNER_HF_DTYPE", "auto").lower()
    if dtype == "auto":
        return "auto"
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype in {"fp16", "float16", "half"}:
        return torch.float16
    if dtype in {"fp32", "float32"}:
        return torch.float32
    return "auto"


def _messages_to_dicts(messages: List[Message]) -> List[dict]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    output = []
    for message in messages:
        if isinstance(message, dict):
            output.append(message)
        else:
            output.append({"role": message.role, "content": message.content})
    return output


def _format_prompt(tokenizer, messages: List[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return "\n".join(f"{item['role']}: {item['content']}" for item in messages) + "\nassistant:"


def _load_model(model_name: str):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    local_files_only = _as_bool(os.getenv("GDESIGNER_HF_LOCAL_FILES_ONLY"), False)
    trust_remote_code = _as_bool(os.getenv("GDESIGNER_HF_TRUST_REMOTE_CODE"), False)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=os.getenv("GDESIGNER_HF_DEVICE_MAP", "auto"),
        torch_dtype=_torch_dtype(),
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    model.eval()
    _MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model


@LLMRegistry.register("HFChat")
class HFChat(LLM):
    def __init__(self, model_name: str):
        self.model_name = model_name.removeprefix("hf:")

    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        if max_tokens is None:
            max_tokens = int(os.getenv("GDESIGNER_HF_MAX_NEW_TOKENS", self.DEFAULT_MAX_TOKENS))
        if temperature is None:
            temperature = float(os.getenv("GDESIGNER_HF_TEMPERATURE", self.DEFAULT_TEMPERATURE))
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        tokenizer, model = _load_model(self.model_name)
        prompt = _format_prompt(tokenizer, _messages_to_dicts(messages))
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[-1])

        generate_kwargs = {
            "max_new_tokens": max_tokens,
            "num_return_sequences": num_comps,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": float(os.getenv("GDESIGNER_HF_TOP_P", "0.95")),
                }
            )
        else:
            generate_kwargs["do_sample"] = False

        with torch.inference_mode():
            generated = model.generate(**inputs, **generate_kwargs)

        responses = []
        completion_tokens = 0
        for output_ids in generated:
            new_ids = output_ids[prompt_len:]
            completion_tokens += int(new_ids.shape[-1])
            responses.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())

        PromptTokens.instance().value += prompt_len
        CompletionTokens.instance().value += completion_tokens
        return responses if num_comps and num_comps > 1 else responses[0]

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        async with _GENERATION_LOCK:
            return self.gen(messages, max_tokens, temperature, num_comps)
