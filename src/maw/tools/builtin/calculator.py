from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

from pydantic import Field

from maw.schemas.base import StrictModel
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext, ToolError, ToolSpec

type Number = int | float

MAX_EXPONENT = 1_000
MAX_DIGITS_BASE = 10**50

_BINARY: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


class CalculatorInput(StrictModel):
    expression: str = Field(min_length=1, max_length=200, description="For example: (1250 * 1.08) / 12")


class CalculatorOutput(StrictModel):
    result: int | float


class Calculator:
    spec = ToolSpec(
        name="calculator",
        description=(
            "Evaluate an arithmetic expression exactly. Supports + - * / // % ** and parentheses on numbers. "
            "Use it for any calculation instead of working it out yourself. It has no variables or functions."
        ),
        input_model=CalculatorInput,
        output_model=CalculatorOutput,
        risk=RiskLevel.SAFE,
        timeout_s=2.0,
    )

    def run(self, args: CalculatorInput, context: ToolContext) -> CalculatorOutput:
        try:
            result = _evaluate(ast.parse(args.expression.strip(), mode="eval").body)
        except (SyntaxError, ValueError, ArithmeticError, RecursionError, MemoryError) as exc:
            raise ToolError(f"cannot evaluate: {exc}") from exc
        if isinstance(result, float) and not math.isfinite(result):
            raise ToolError("cannot evaluate: the result is not a finite number")
        return CalculatorOutput(result=result)


def _evaluate(node: ast.expr) -> Number:
    """Walks a whitelist of syntax. Nothing is ever passed to ``eval``."""
    match node:
        case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand)
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return _evaluate(operand)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            return _power(_evaluate(left), _evaluate(right))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            return _BINARY[type(op)](_evaluate(left), _evaluate(right))
    raise ValueError("only numbers, parentheses, and + - * / // % ** are allowed")


def _power(base: Number, exponent: Number) -> Number:
    if abs(exponent) > MAX_EXPONENT or abs(base) > MAX_DIGITS_BASE:
        raise ValueError("power is too large")
    result = base**exponent
    if isinstance(result, complex):
        raise ValueError("the result is not a real number")
    return result
