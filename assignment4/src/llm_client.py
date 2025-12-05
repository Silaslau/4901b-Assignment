import os
from typing import Any, Dict, List, Optional

from openai import OpenAI


class LLMClient:
    """
    Simple OpenAI-compatible client wrapper (DeepSeek-compatible).
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self.model = model
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not resolved_api_key:
            raise RuntimeError(
                "API key not found. Set OPENAI_API_KEY or DEEPSEEK_API_KEY in environment."
            )

        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com/v1"
        
        # 默认超时设置为120秒，避免长时间等待
        resolved_timeout = timeout if timeout is not None else 120.0

        self.client = OpenAI(api_key=resolved_api_key, base_url=resolved_base_url, timeout=resolved_timeout)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.6,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Call Chat Completions API.
        """
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        resp = self.client.chat.completions.create(**kwargs)
        # Convert to dict-like structure for downstream processing
        return resp.model_dump()


