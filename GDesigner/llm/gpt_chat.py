from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI, OpenAI

from GDesigner.llm.format import Message
from GDesigner.llm.price import cost_count
from GDesigner.llm.llm import LLM
from GDesigner.llm.llm_registry import LLMRegistry

load_dotenv()
OPENAI_BASE_URL = os.getenv('BASE_URL') or os.getenv('OPENAI_BASE_URL')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY') or os.getenv('API_KEY')

_sync_client = None
_async_client = None


def _get_sync_client():
    global _sync_client
    if _sync_client is None:
        _sync_client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    return _sync_client


def _get_async_client():
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    return _async_client


def _normalize_messages(messages: List[Message] | str):
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    normalized = []
    for message in messages:
        if isinstance(message, dict):
            normalized.append(message)
        else:
            normalized.append({"role": message.role, "content": message.content})
    return normalized


def _collect_text(response):
    outputs = []
    for choice in response.choices:
        message = choice.message
        if message is None or message.content is None:
            outputs.append("")
        elif isinstance(message.content, str):
            outputs.append(message.content)
        else:
            text_parts = []
            for item in message.content:
                text = getattr(item, "text", None)
                if text:
                    text_parts.append(text)
            outputs.append("".join(text_parts))
    return outputs


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(
    model: str,
    msg: List[Message] | str,
    max_tokens: int,
    temperature: float,
    num_comps: int,
):
    messages = _normalize_messages(msg)
    response = await _get_async_client().chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        n=num_comps,
    )
    outputs = _collect_text(response)
    prompt = "".join(item["content"] for item in messages)
    completion = "".join(outputs)
    cost_count(prompt, completion, model)
    return outputs if num_comps > 1 else outputs[0]

@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        return await achat(self.model_name, messages, max_tokens, temperature, num_comps)
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        messages = _normalize_messages(messages)
        response = _get_sync_client().chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            n=num_comps,
        )
        outputs = _collect_text(response)
        prompt = "".join(item["content"] for item in messages)
        completion = "".join(outputs)
        cost_count(prompt, completion, self.model_name)
        return outputs if num_comps > 1 else outputs[0]
