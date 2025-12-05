from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .llm_client import LLMClient
from .tools import execute_python_code, tool_schema


SYSTEM_PROMPT_WITH_TOOL = """You are solving AIME (American Invitational Mathematics Examination) problems.

You have access to Python code execution via the execute_python_code tool. Use it to perform calculations, verify solutions, or explore patterns.

Put your final answer in \\boxed{} format.

Available Python modules: math, fractions, itertools, sympy, numpy"""

SYSTEM_PROMPT_BASELINE = """You are solving AIME (American Invitational Mathematics Examination) problems. Put your final answer in \\boxed{} format."""


class AIMEAgent:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def solve_without_tool(
        self, problem: str, temperature: float = 0.6, max_tokens: Optional[int] = None
    ) -> str:
        """
        Single-turn generation, no tool usage.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_BASELINE},
            {"role": "user", "content": problem},
        ]
        resp = self.client.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
        content = resp["choices"][0]["message"].get("content", "")
        return content or ""

    def solve_with_tool(
        self,
        problem: str,
        temperature: float = 0.6,
        max_steps: int = 20,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Multi-step reasoning with Python tool calling.
        """
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT_WITH_TOOL},
            {"role": "user", "content": problem},
        ]
        tools = [tool_schema()]
        final_response = ""

        for _ in range(max_steps):
            resp = self.client.chat(
                messages=messages, temperature=temperature, tools=tools, max_tokens=max_tokens
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason")

            # If model returns a tool call
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                for tool_call in tool_calls:
                    if tool_call.get("type") != "function":
                        continue
                    fn = tool_call["function"]["name"]
                    args_json = tool_call["function"].get("arguments") or "{}"
                    try:
                        args = json.loads(args_json)
                    except Exception:
                        args = {}

                    if fn == "execute_python_code":
                        code = args.get("code", "")
                        result = execute_python_code(code)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.get("id"),
                                "name": fn,
                                "content": json.dumps(result, ensure_ascii=False),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.get("id"),
                                "name": fn,
                                "content": json.dumps(
                                    {
                                        "ok": False,
                                        "error": f"Unknown tool: {fn}",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                # Continue loop for model to consume tool results
                continue

            # No tool call; check if assistant content is final
            content = msg.get("content") or ""
            final_response = content
            # If finish_reason is 'stop' or None, we treat it as final
            break

        return final_response


