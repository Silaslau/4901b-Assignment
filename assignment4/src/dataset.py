import json
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple


BOXED_PATTERN = re.compile(r"\\boxed\\{([^}]*)\\}")
FRAC_PATTERN = re.compile(r"\\frac\\{([^}]*)\\}\\{([^}]*)\\}")
SQRT_PATTERN = re.compile(r"\\sqrt\\{([^}]*)\\}")


def _latex_to_expr(latex: str) -> str:
    """
    Convert a limited subset of LaTeX into a simple expression string.
    - \frac{a}{b} -> (a)/(b)
    - \sqrt{n} -> sqrt(n)
    - remove whitespace and \; \, etc.
    - keep integers/rationals as-is
    """
    s = latex.strip()
    # Replace common latex spacing
    s = re.sub(r"\\\\,", "", s)
    s = re.sub(r"\\\\;", "", s)
    s = re.sub(r"\\\\:", "", s)
    s = s.replace(" ", "")
    # Replace \sqrt{...}
    s = SQRT_PATTERN.sub(r"sqrt(\1)", s)
    # Replace \frac{a}{b}
    s = FRAC_PATTERN.sub(r"(\1)/(\2)", s)
    # Remove outer braces if present
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return s


def _extract_answer_from_solution(solution: str) -> Optional[str]:
    """
    Heuristic: extract the content inside the last \boxed{...}.
    If not found, return None.
    """
    if not solution:
        return None
    # Find all boxed occurrences; use the last one
    matches = list(BOXED_PATTERN.finditer(solution))
    if not matches:
        return None
    content = matches[-1].group(1)
    expr = _latex_to_expr(content)
    return expr or None


def load_aime_dataset(jsonl_path: str) -> List[Dict]:
    """
    Load AIME jsonl dataset, extracting id, problem, and gold answer (if possible).
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Dataset not found: {jsonl_path}")
    items: List[Dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("id")
            problem = obj.get("problem", "")
            # First try to use the "answer" field directly
            gold = obj.get("answer", "")
            # If not available, try to extract from solution
            if not gold:
                solution_text = obj.get("solution", "")
                gold = _extract_answer_from_solution(solution_text) or ""
            items.append({"id": pid, "problem": problem, "gold_answer": gold})
    return items


