from __future__ import annotations

import base64
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")


class LLMNotConfiguredError(RuntimeError):
    pass


def has_api_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def _client() -> OpenAI:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise LLMNotConfiguredError(
            "Add your Groq API key to the .env file to enable LLM-powered generation, evaluation, and RAG."
        )
    return OpenAI(api_key=key, base_url=API_BASE_URL, timeout=60.0, max_retries=1)


def ask_llm(
    prompt: str,
    system_prompt: str = "You are a helpful, accurate assistant.",
    few_shots: list[dict[str, str]] | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1500,
) -> str:
    """Call LLM with few-shot prompting support.

    few_shots is an optional list of user/assistant exchange dicts:
    [
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]
    """
    client = _client()

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    if few_shots:
        for example in few_shots:
            messages.append({"role": example["role"], "content": example["content"]})

    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model or TEXT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def analyze_image(question: str, image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Analyze an uploaded image with Groq's OpenAI-compatible Responses API."""
    client = _client()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{encoded}"
    response = client.responses.create(
        model=VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": question or "Describe this chart and explain the visible trend. Do not invent unreadable values.",
                    },
                    {"type": "input_image", "image_url": data_url, "detail": "auto"},
                ],
            }
        ],
    )
    answer = getattr(response, "output_text", "")
    if not answer:
        raise RuntimeError("The vision model returned an empty response.")
    return answer.strip()
