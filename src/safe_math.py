"""Safe numeric arithmetic (AST-validated — no arbitrary ``eval`` on user strings)."""

import ast
from typing import Union


def safe_eval_math(expr: str) -> Union[int, float]:
    tree = ast.parse(expr, mode="eval")

    class Visitor(ast.NodeVisitor):
        def visit(self, node: ast.AST) -> Union[int, float]:
            if isinstance(node, ast.Expression):
                return self.visit(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value) if isinstance(node.value, float) else int(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -self.visit(node.operand)
            if isinstance(node, ast.BinOp):
                left = self.visit(node.left)
                right = self.visit(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.Pow):
                    return left**right
            raise ValueError(f"disallowed syntax: {type(node).__name__}")

        def generic_visit(self, node: ast.AST) -> None:
            raise ValueError(f"disallowed node: {type(node).__name__}")

    result = Visitor().visit(tree)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result
