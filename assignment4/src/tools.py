import contextlib
import io
import sys
import traceback
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Optional


@dataclass
class ExecutionResult:
    ok: bool
    stdout: str
    stderr: str
    result_repr: Optional[str]
    error: Optional[str]


def _build_safe_globals() -> Dict[str, Any]:
    """
    Construct a restricted globals dict for code execution.
    Only whitelisted modules and safe builtins are exposed.
    """
    # Whitelisted modules
    import math
    import fractions
    import itertools
    import sympy
    import numpy as np

    # Very restricted builtins
    safe_builtins = {
        "abs": abs,
        "min": min,
        "max": max,
        "range": range,
        "len": len,
        "print": print,
        "sum": sum,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        # Do NOT expose __import__, open, eval, exec, compile, globals, locals, etc.
    }

    safe_globals: Dict[str, Any] = {
        "__builtins__": MappingProxyType(safe_builtins),
        "math": math,
        "fractions": fractions,
        "itertools": itertools,
        "sympy": sympy,
        "np": np,
        "numpy": np,
    }
    return safe_globals


def execute_python_code(code: str) -> Dict[str, Any]:
    """
    Execute Python code in a restricted environment.
    Returns dict with stdout, stderr, and result representation.
    """
    if not isinstance(code, str):
        return {
            "ok": False,
            "stdout": "",
            "stderr": "",
            "result": None,
            "error": "Code must be a string.",
        }

    safe_globals = _build_safe_globals()
    safe_locals: Dict[str, Any] = {}

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()

    # We support capturing the final expression value by wrapping the code:
    wrapped_code = code
    try:
        compiled = compile(wrapped_code, "<exec>", "exec")
    except Exception as compile_err:
        return {
            "ok": False,
            "stdout": "",
            "stderr": "",
            "result": None,
            "error": f"Compile error: {compile_err}",
        }

    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(
            stderr_buffer
        ):
            # Execute user code
            exec(compiled, safe_globals, safe_locals)
            # If user set a variable named _result, we treat it as return value
            result_value = safe_locals.get("_result", None)
            result_repr = repr(result_value) if result_value is not None else None
        return {
            "ok": True,
            "stdout": stdout_buffer.getvalue(),
            "stderr": stderr_buffer.getvalue(),
            "result": result_repr,
            "error": None,
        }
    except Exception as e:
        tb = traceback.format_exc()
        return {
            "ok": False,
            "stdout": stdout_buffer.getvalue(),
            "stderr": stderr_buffer.getvalue() + tb,
            "result": None,
            "error": str(e),
        }


def tool_schema() -> Dict[str, Any]:
    """
    Return OpenAI function-calling compatible tool schema for execute_python_code.
    """
    return {
        "type": "function",
        "function": {
            "name": "execute_python_code",
            "description": "Execute Python code to perform calculations and verify solutions",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute",
                    }
                },
                "required": ["code"],
            },
        },
    }


