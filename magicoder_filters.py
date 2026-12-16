# Magicoder SFT filtering: retain compact, syntactically valid Python solutions.
import ast
import re


def quality_python(document, record):
    messages = document.get("messages", [])

    answers = [
        m["content"]
        for m in messages
        if m["role"] == "assistant"
    ]

    if not answers:
        return False

    solution = answers[-1]

    # Extract Python code blocks for inspection only.
    blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        solution,
        flags=re.DOTALL | re.IGNORECASE
    )

    candidates = blocks if blocks else [solution]

    for code in candidates:
        code = code.strip()

        # Reject extremely long or empty solutions.
        if not code or len(code.splitlines()) > 60:
            continue

        if "<|python_start|>" in code:
            continue

        # Check Python syntax without executing code.
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            continue

        # Require at least one function with a return.
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if any(
                    isinstance(n, ast.Return)
                    for n in ast.walk(node)
                ):
                    return True

    # Reject the example if no candidate satisfies the structural quality criteria.
    return False
