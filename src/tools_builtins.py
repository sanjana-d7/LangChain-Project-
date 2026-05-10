"""General-purpose LangChain tools (calculator + time)."""

import math

from langchain_core.tools import tool

from safe_math import safe_eval_math


@tool
def calculator(expression: str) -> str:
    """Evaluate (+, -, *, /, **, parentheses).

    Supports integers and decimals. Examples: `(2 + 3) * 4`, `2 ** 10`.
    For sqrt use: `sqrt(16)`.
    """
    trimmed = expression.strip()
    lowered = trimmed.lower()
    if lowered.startswith("sqrt(") and trimmed.endswith(")"):
        inner = trimmed[5:-1].strip()
        try:
            inner_val = safe_eval_math(inner)
            return str(math.sqrt(float(inner_val)))
        except Exception as exc:  # noqa: BLE001
            return f"Error: sqrt could not evaluate — {exc}"
    try:
        return str(safe_eval_math(trimmed))
    except Exception as exc:  # noqa: BLE001
        return f"Error: invalid expression — {exc}"


@tool
def local_time_iso() -> str:
    """Return the current machine local date and time (ISO format)."""
    from datetime import datetime

    return datetime.now().astimezone().isoformat(timespec="seconds")
